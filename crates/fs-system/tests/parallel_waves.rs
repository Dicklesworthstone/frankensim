//! Parallel wave planning, concurrent independent-block execution, fixed-shape
//! account reduction, and thread-count bit-determinism tests (bead `3gc12.15.2`,
//! Do 1).

use core::num::NonZeroUsize;
use std::time::Instant;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, PoolConfig, StreamKey, TilePool};
use fs_ports::StableId;
use fs_ports::component::{Class, Component, PortRole, PortSpec, Proposal, Receipt};
use fs_system::elements::{
    Damper, Force, HeatCapacity, Mass, Motion, SourceAccount, Spring, Waveform,
};
use fs_system::{AccountStepReduction, System, SystemBuilder, SystemError};

fn with_cx<R>(mode: ExecMode, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let key = StreamKey {
            seed: 152,
            kernel_id: 1,
            tile: 0,
            iteration: 0,
        };
        f(&Cx::new(&gate, arena, key, Budget::INFINITE, mode))
    })
}

/// Real 2D implicit finite-volume thermal diffusion plate (`nx x ny` cells)
/// solved via deterministic Conjugate Gradient with exact conservation of
/// thermal energy (`sum C_cell * dT = dt * q_in`).
///
/// Exposes one heat power port (`heat`: receives heat rate [W], returns
/// step-mean boundary temperature [K]) and one signal output (`t_mean`: mean
/// plate temperature [K]) so downstream waves can depend on independent plates.
#[derive(Clone)]
struct ThermalPlate2d {
    nx: usize,
    ny: usize,
    c_cell_j_per_k: f64,
    g_link_w_per_k: f64,
    cg_tol: f64,
    cg_max_iters: usize,
    ports: [PortSpec; 2],
}

#[derive(Clone, Debug)]
struct PlateState {
    temps_k: Vec<f64>,
}

#[derive(Debug)]
struct PlateErr(#[allow(dead_code)] &'static str);

impl ThermalPlate2d {
    fn new(nx: usize, ny: usize, c_cell_j_per_k: f64, g_link_w_per_k: f64) -> Self {
        Self {
            nx,
            ny,
            c_cell_j_per_k,
            g_link_w_per_k,
            cg_tol: 1.0e-14,
            cg_max_iters: 400,
            ports: [
                PortSpec::heat(StableId::new("heat").unwrap(), PortRole::FlowIn).unwrap(),
                PortSpec::signal_out(StableId::new("t_mean").unwrap(), NonZeroUsize::MIN),
            ],
        }
    }

    fn apply_operator(&self, dt_s: f64, x: &[f64], y: &mut [f64]) {
        let nx = self.nx;
        let ny = self.ny;
        let c = self.c_cell_j_per_k;
        let g = dt_s * self.g_link_w_per_k;
        for j in 0..ny {
            let row = j * nx;
            for i in 0..nx {
                let idx = row + i;
                let t = x[idx];
                let mut flux = 0.0;
                if i > 0 {
                    flux += t - x[idx - 1];
                }
                if i + 1 < nx {
                    flux += t - x[idx + 1];
                }
                if j > 0 {
                    flux += t - x[idx - nx];
                }
                if j + 1 < ny {
                    flux += t - x[idx + nx];
                }
                y[idx] = c * t + g * flux;
            }
        }
    }
}

impl Component for ThermalPlate2d {
    type State = PlateState;
    type Error = PlateErr;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::ExactLinear
    }

    fn stored_energy_j(&self, state: &PlateState) -> Result<f64, PlateErr> {
        let mut sum = 0.0;
        for &t in &state.temps_k {
            if !(t.is_finite() && t > 0.0) {
                return Err(PlateErr("non-positive plate temperature"));
            }
            sum += self.c_cell_j_per_k * t;
        }
        Ok(sum)
    }

    fn propose(
        &self,
        old: &PlateState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut PlateState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, PlateErr> {
        cx.checkpoint().map_err(|_| PlateErr("cancelled"))?;
        let n = self.nx * self.ny;
        let q_in = inputs[0];
        if !q_in.is_finite() {
            return Err(PlateErr("non-finite heat input"));
        }

        // Solve in increment form `(C * I + dt * L) dT = dt * q_edge - dt * L T_old`
        // so thermal energy balance `sum C * dT == dt * q_in` avoids 300 K
        // baseline cancellation and holds to ~1e-13 J.
        let mut l_old = vec![0.0_f64; n];
        self.apply_operator(dt_s, &old.temps_k, &mut l_old);
        let mut rhs = vec![0.0_f64; n];
        for i in 0..n {
            // `apply_operator(T_old) = C * T_old + dt * L T_old`, so
            // `-dt * L T_old = C * T_old - apply_operator(T_old)`.
            rhs[i] = self.c_cell_j_per_k * old.temps_k[i] - l_old[i];
        }
        let edge_energy = dt_s * q_in / (self.nx as f64);
        for cell in rhs.iter_mut().take(self.nx) {
            *cell += edge_energy;
        }

        // Deterministic Conjugate Gradient for `dT` starting from 0.
        let mut dt_vec = vec![0.0_f64; n];
        let mut r = rhs.clone();
        let mut rr = 0.0_f64;
        for &ri in &r {
            rr += ri * ri;
        }
        let mut p = r.clone();
        let mut ap = vec![0.0_f64; n];
        let tol2 = self.cg_tol * self.cg_tol * rr.max(1.0e-30);

        for iter in 0..self.cg_max_iters {
            if rr <= tol2 {
                break;
            }
            if iter % 16 == 0 {
                cx.checkpoint().map_err(|_| PlateErr("cancelled"))?;
            }
            self.apply_operator(dt_s, &p, &mut ap);
            let mut pap = 0.0_f64;
            for i in 0..n {
                pap += p[i] * ap[i];
            }
            if pap <= 0.0 {
                break;
            }
            let alpha = rr / pap;
            let mut rr_next = 0.0_f64;
            for i in 0..n {
                dt_vec[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
                rr_next += r[i] * r[i];
            }
            let beta = rr_next / rr;
            for i in 0..n {
                p[i] = r[i] + beta * p[i];
            }
            rr = rr_next;
        }

        let mut stored_change = 0.0_f64;
        let mut t_sum = 0.0_f64;
        let mut x = vec![0.0_f64; n];
        for i in 0..n {
            x[i] = old.temps_k[i] + dt_vec[i];
            if !(x[i].is_finite() && x[i] > 0.0) {
                return Err(PlateErr("temperature left positive domain"));
            }
            stored_change += self.c_cell_j_per_k * dt_vec[i];
            t_sum += x[i];
        }
        let edge_t_mean: f64 = (0..self.nx)
            .map(|i| 0.5 * (old.temps_k[i] + x[i]))
            .sum::<f64>()
            / (self.nx as f64);
        new.temps_k.clone_from(&x);
        outputs[0] = edge_t_mean;
        outputs[1] = t_sum / (n as f64);

        let e_scale = (dt_s * q_in).abs() + self.c_cell_j_per_k * t_sum;
        Ok(Proposal::Step(Receipt {
            stored_change_j: stored_change,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: 0.0,
            energy_tolerance_j: 1.0e-9 * e_scale.max(1.0),
            residual: rr.sqrt(),
            tolerance: tol2.sqrt(),
        }))
    }
}

/// Signal-domain downstream collector that sums `k` upstream signal inputs and
/// tracks the running integral as its accepted state (Wave 1 consumer).
struct SignalCollector {
    ports: Vec<PortSpec>,
}

impl SignalCollector {
    fn new(width: usize) -> Self {
        let mut ports = Vec::with_capacity(width + 1);
        for i in 0..width {
            ports.push(PortSpec::signal_in(
                StableId::new(format!("in{i}")).unwrap(),
                NonZeroUsize::MIN,
            ));
        }
        ports.push(PortSpec::signal_out(
            StableId::new("avg").unwrap(),
            NonZeroUsize::MIN,
        ));
        Self { ports }
    }
}

impl Component for SignalCollector {
    type State = f64;
    type Error = PlateErr;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::ExactLinear
    }

    fn stored_energy_j(&self, _: &f64) -> Result<f64, PlateErr> {
        Ok(0.0)
    }

    fn propose(
        &self,
        old: &f64,
        dt_s: f64,
        inputs: &[f64],
        new: &mut f64,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, PlateErr> {
        cx.checkpoint().map_err(|_| PlateErr("cancelled"))?;
        let avg = inputs.iter().sum::<f64>() / (inputs.len().max(1) as f64);
        *new = *old + dt_s * avg;
        outputs[0] = avg;
        Ok(Proposal::Step(Receipt::lossless(0.0, 1.0e-12)))
    }
}

/// Helper component that requests `Proposal::Shorten` once when `dt_s > cap_s`.
struct ShorteningProbe {
    ports: [PortSpec; 1],
    cap_s: f64,
    gain: f64,
}

impl ShorteningProbe {
    fn new(cap_s: f64, gain: f64) -> Self {
        Self {
            ports: [PortSpec::signal_out(
                StableId::new("y").unwrap(),
                NonZeroUsize::MIN,
            )],
            cap_s,
            gain,
        }
    }
}

impl Component for ShorteningProbe {
    type State = f64;
    type Error = PlateErr;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, _: &f64) -> Result<f64, PlateErr> {
        Ok(0.0)
    }

    fn propose(
        &self,
        old: &f64,
        dt_s: f64,
        _: &[f64],
        new: &mut f64,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, PlateErr> {
        cx.checkpoint().map_err(|_| PlateErr("cancelled"))?;
        if dt_s > self.cap_s {
            return Ok(Proposal::Shorten { dt_s: self.cap_s });
        }
        *new = *old + dt_s * self.gain;
        outputs[0] = *new;
        Ok(Proposal::Step(Receipt::lossless(0.0, 1.0e-12)))
    }
}

fn build_plate_field_assembly(
    block_count: usize,
    nx: usize,
    ny: usize,
) -> (System, Vec<fs_system::NodeId>, fs_system::NodeId) {
    let mut b = SystemBuilder::new();
    let mut plates = Vec::with_capacity(block_count);
    for idx in 0..block_count {
        let plate =
            ThermalPlate2d::new(nx, ny, 4.0 + 0.25 * (idx as f64), 12.0 + 0.7 * (idx as f64));
        let init_t = 300.0 + 2.0 * (idx as f64);
        let mut temps = vec![init_t; nx * ny];
        for j in 0..ny {
            for i in 0..nx {
                temps[j * nx + i] += 0.1 * ((i + j) as f64) / ((nx + ny) as f64);
            }
        }
        let id = b
            .add_parallel(&format!("plate{idx}"), plate, PlateState { temps_k: temps })
            .unwrap();
        let q_w = 50.0 + 15.0 * (idx as f64);
        let heat_port = b.port(id, "heat").unwrap();
        b.boundary(
            heat_port,
            Box::new(move |t0, dt, out| {
                out[0] = q_w * (1.0 + 0.1 * (t0 + 0.5 * dt));
            }),
        )
        .unwrap();
        plates.push(id);
    }
    let collector = b
        .add_parallel("collector", SignalCollector::new(block_count), 0.0)
        .unwrap();
    for (idx, &plate) in plates.iter().enumerate() {
        b.signal(
            b.port(plate, "t_mean").unwrap(),
            b.port(collector, &format!("in{idx}")).unwrap(),
        )
        .unwrap();
    }
    (b.seal().unwrap(), plates, collector)
}

fn build_parallel_oscillators(
    osc_count: usize,
) -> (
    System,
    Vec<fs_system::NodeId>,
    Vec<fs_system::NodeId>,
    fs_system::NodeId,
) {
    let mut b = SystemBuilder::new();
    let mut masses = Vec::with_capacity(osc_count);
    let mut bodies = Vec::with_capacity(osc_count);
    let mut heat_ports = Vec::with_capacity(osc_count);

    for i in 0..osc_count {
        let mass = b
            .add_parallel_with_tangent(
                &format!("mass{i}"),
                Mass::new(0.5 + 0.1 * (i as f64)).unwrap(),
                Motion {
                    position_m: 0.01 * ((i + 1) as f64),
                    velocity_m_s: -0.2 + 0.07 * (i as f64),
                },
            )
            .unwrap();
        let spring = b
            .add_parallel_with_tangent(
                &format!("spring{i}"),
                Spring::new(400.0 + 35.0 * (i as f64), 0.0).unwrap(),
                0.01 * ((i + 1) as f64),
            )
            .unwrap();
        let damper = b
            .add_parallel_with_tangent(
                &format!("damper{i}"),
                Damper::new(1.2 + 0.15 * (i as f64)).unwrap(),
                (),
            )
            .unwrap();
        let push = b
            .add_parallel_with_tangent(
                &format!("force{i}"),
                Force::new(
                    Waveform::sine(
                        1.5 + 0.2 * (i as f64),
                        3.0 + 0.4 * (i as f64),
                        0.1 * (i as f64),
                        0.0,
                    )
                    .unwrap(),
                ),
                SourceAccount::default(),
            )
            .unwrap();
        let body = b
            .add_parallel_with_tangent(
                &format!("body{i}"),
                HeatCapacity::new(40.0 + 3.0 * (i as f64))
                    .unwrap()
                    .publishing(),
                300.0 + 1.5 * (i as f64),
            )
            .unwrap();

        b.common_flow(
            b.port(mass, "p").unwrap(),
            &[
                b.port(spring, "a").unwrap(),
                b.port(damper, "a").unwrap(),
                b.port(push, "p").unwrap(),
            ],
        )
        .unwrap();
        b.boundary(b.port(spring, "b").unwrap(), Box::new(|_, _, v| v[0] = 0.0))
            .unwrap();
        b.boundary(b.port(damper, "b").unwrap(), Box::new(|_, _, v| v[0] = 0.0))
            .unwrap();
        let damper_heat = b.port(damper, "heat").unwrap();
        b.common_effort(b.port(body, "heat").unwrap(), &[damper_heat])
            .unwrap();
        heat_ports.push((damper_heat, 300.0 + 1.5 * (i as f64)));
        masses.push(mass);
        bodies.push(body);
    }

    let collector = b
        .add_parallel("collector", SignalCollector::new(osc_count), 0.0)
        .unwrap();
    for (i, &body) in bodies.iter().enumerate() {
        b.signal(
            b.port(body, "temperature").unwrap(),
            b.port(collector, &format!("in{i}")).unwrap(),
        )
        .unwrap();
    }

    let mut sys = b.seal().unwrap();
    for (hp, t0) in heat_ports {
        assert!(sys.guess(hp, &[t0]));
    }
    (sys, masses, bodies, collector)
}

#[test]
fn wave_plan_independence_and_exec_mode_recorded_in_plan() {
    let mut b = SystemBuilder::new();
    let p0 = b
        .add_parallel(
            "p0",
            ThermalPlate2d::new(4, 4, 2.0, 5.0),
            PlateState {
                temps_k: vec![300.0; 16],
            },
        )
        .unwrap();
    let p1 = b
        .add_parallel(
            "p1",
            ThermalPlate2d::new(4, 4, 2.0, 5.0),
            PlateState {
                temps_k: vec![305.0; 16],
            },
        )
        .unwrap();
    // Third block registered as Local (`add`, not `add_parallel`) to verify
    // `independent` vs `parallel_blocks` distinction.
    let p2 = b
        .add(
            "p2_local",
            ThermalPlate2d::new(4, 4, 2.0, 5.0),
            PlateState {
                temps_k: vec![310.0; 16],
            },
        )
        .unwrap();
    for p in [p0, p1, p2] {
        b.boundary(b.port(p, "heat").unwrap(), Box::new(|_, _, v| v[0] = 10.0))
            .unwrap();
    }
    let sink = b
        .add_parallel("sink", SignalCollector::new(3), 0.0)
        .unwrap();
    for (i, p) in [p0, p1, p2].into_iter().enumerate() {
        b.signal(
            b.port(p, "t_mean").unwrap(),
            b.port(sink, &format!("in{i}")).unwrap(),
        )
        .unwrap();
    }

    let mut sys = b.seal().unwrap();
    let plan_det_1 = sys.execution_plan();
    assert_eq!(plan_det_1.waves, vec![vec![0, 1, 2], vec![3]]);
    assert_eq!(plan_det_1.wave_plans.len(), 2);
    assert!(plan_det_1.wave_plans[0].independent);
    assert!(plan_det_1.wave_plans[0].parallel_eligible);
    assert_eq!(plan_det_1.wave_plans[0].parallel_blocks.len(), 2);
    let mut par_names: Vec<&str> = plan_det_1.wave_plans[0]
        .parallel_blocks
        .iter()
        .flat_map(|&b| plan_det_1.blocks[b].nodes.iter().map(String::as_str))
        .collect();
    par_names.sort_unstable();
    assert_eq!(par_names, vec!["p0", "p1"]);
    assert_eq!(plan_det_1.wave_plans[0].acyclic_count, 3);
    assert_eq!(plan_det_1.wave_plans[0].looped_count, 0);
    assert!(!plan_det_1.wave_plans[1].independent);
    assert!(!plan_det_1.wave_plans[1].parallel_eligible);

    // Every pair of blocks in the same wave must have zero dependency edges
    // between them and strictly disjoint node sets.
    for wp in &plan_det_1.wave_plans {
        for &bi in &wp.blocks {
            for &bj in &wp.blocks {
                if bi != bj {
                    assert!(!plan_det_1.blocks[bi].dependencies.contains(&bj));
                    assert!(!plan_det_1.blocks[bi].dependents.contains(&bj));
                    for n in &plan_det_1.blocks[bi].nodes {
                        assert!(!plan_det_1.blocks[bj].nodes.contains(n));
                    }
                }
            }
        }
    }

    assert_eq!(plan_det_1.exec_mode, ExecMode::Deterministic);
    assert_eq!(plan_det_1.parallel_workers, 1);

    // Changing worker count in Deterministic mode MUST NOT alter plan_hash.
    for workers in [2, 4, 8] {
        sys.set_parallel_workers(workers);
        let plan_w = sys.execution_plan();
        assert_eq!(plan_w.parallel_workers, workers);
        assert_eq!(plan_w.plan_hash, plan_det_1.plan_hash);
    }

    // Switching to Fast mode MUST be explicitly recorded in plan, JSON,
    // explain(), and plan_hash.
    sys.set_exec_mode(ExecMode::Fast);
    let plan_fast = sys.execution_plan();
    assert_eq!(plan_fast.exec_mode, ExecMode::Fast);
    assert_ne!(plan_fast.plan_hash, plan_det_1.plan_hash);
    assert!(plan_fast.explain().contains("exec_mode=fast"));
    let json_fast = plan_fast.to_canonical_json();
    assert!(json_fast.contains("\"exec_mode\":\"fast\""));
    assert!(json_fast.contains("\"wave_plans\":["));
    assert!(json_fast.contains("\"parallel_eligible\":true"));

    // Switching back restores exact Deterministic plan_hash.
    sys.set_exec_mode(ExecMode::Deterministic);
    assert_eq!(sys.execution_plan().plan_hash, plan_det_1.plan_hash);
}

#[test]
#[allow(clippy::too_many_lines)]
fn parallel_2d_thermal_field_assembly_bit_identical_across_worker_counts() {
    let block_count = 8;
    let nx = 24;
    let ny = 24;
    let dt_s = 0.05;
    let steps = 4;

    let mut ref_plate_bits: Vec<Vec<u64>> = Vec::new();
    let mut ref_collector_bits = 0_u64;
    let mut ref_reduction_words = [0_u64; 15];
    let mut ref_diag_jsonl = Vec::new();
    let mut ref_ledger_energy_bits = (0_u64, 0_u64);

    // Sweep w = 1, 2, 4, 8 on both TilePool (`set_parallel_workers`) and
    // ParkedTilePool (`step_with_runner`).
    for &workers in &[1_usize, 2, 4, 8] {
        // Path A: System::set_parallel_workers (TilePool).
        let (mut sys_pool, plates, collector) = build_plate_field_assembly(block_count, nx, ny);
        let plan = sys_pool.execution_plan();
        assert_eq!(plan.wave_plans.len(), 2);
        assert!(plan.wave_plans[0].independent);
        assert!(plan.wave_plans[0].parallel_eligible);
        assert_eq!(plan.wave_plans[0].parallel_blocks.len(), block_count);

        sys_pool.set_parallel_workers(workers);
        let mut diag_lines = Vec::with_capacity(steps);
        with_cx(ExecMode::Deterministic, |cx| {
            for _ in 0..steps {
                let (_rep, diag) = sys_pool.step_diagnosed(dt_s, cx).unwrap();
                diag_lines.push(diag.to_jsonl());
            }
        });

        let plate_bits: Vec<Vec<u64>> = plates
            .iter()
            .map(|&p| {
                sys_pool
                    .state::<PlateState>(p)
                    .unwrap()
                    .temps_k
                    .iter()
                    .map(|v| v.to_bits())
                    .collect()
            })
            .collect();
        let coll_bits = sys_pool.state::<f64>(collector).unwrap().to_bits();
        let red = sys_pool
            .last_account_reduction()
            .expect("step must populate fixed-shape AccountStepReduction");
        assert_eq!(red.node_count, block_count + 1);
        assert!(
            sys_pool.ledger().energy_residual_j().abs() < 1.0e-10,
            "first-law residual too large: {}",
            sys_pool.ledger().energy_residual_j()
        );
        let red_words = red.to_words();
        let led_dd = sys_pool.ledger().nodes[0].stored_change_j.dd();
        let led_bits = (led_dd.hi.to_bits(), led_dd.lo.to_bits());

        if workers == 1 {
            ref_plate_bits = plate_bits;
            ref_collector_bits = coll_bits;
            ref_reduction_words = red_words;
            ref_diag_jsonl = diag_lines;
            ref_ledger_energy_bits = led_bits;
        } else {
            assert_eq!(
                plate_bits, ref_plate_bits,
                "TilePool w={workers} field drift"
            );
            assert_eq!(
                coll_bits, ref_collector_bits,
                "TilePool w={workers} wave-1 collector drift"
            );
            assert_eq!(
                red_words, ref_reduction_words,
                "TilePool w={workers} AccountStepReduction drift"
            );
            assert_eq!(
                diag_lines, ref_diag_jsonl,
                "TilePool w={workers} StepDiagnostic JSONL drift"
            );
            assert_eq!(
                led_bits, ref_ledger_energy_bits,
                "TilePool w={workers} ledger DD drift"
            );
        }

        // Path B: Reusable ParkedTilePool (`step_diagnosed_with_runner`).
        let (mut sys_parked, plates_p, collector_p) =
            build_plate_field_assembly(block_count, nx, ny);
        let pool = TilePool::new(PoolConfig::for_host(workers, 152));
        let mut parked_diag = Vec::with_capacity(steps);
        pool.with_parked_crew_local(|parked| {
            with_cx(ExecMode::Deterministic, |cx| {
                for _ in 0..steps {
                    let (_rep, diag) = sys_parked
                        .step_diagnosed_with_runner(dt_s, cx, parked)
                        .unwrap();
                    parked_diag.push(diag.to_jsonl());
                }
            });
        });
        let parked_bits: Vec<Vec<u64>> = plates_p
            .iter()
            .map(|&p| {
                sys_parked
                    .state::<PlateState>(p)
                    .unwrap()
                    .temps_k
                    .iter()
                    .map(|v| v.to_bits())
                    .collect()
            })
            .collect();
        assert_eq!(
            parked_bits, ref_plate_bits,
            "ParkedTilePool w={workers} field drift"
        );
        assert_eq!(
            sys_parked.state::<f64>(collector_p).unwrap().to_bits(),
            ref_collector_bits,
            "ParkedTilePool w={workers} wave-1 collector drift"
        );
        assert_eq!(
            sys_parked.last_account_reduction().unwrap().to_words(),
            ref_reduction_words,
            "ParkedTilePool w={workers} AccountStepReduction drift"
        );
        assert_eq!(
            parked_diag, ref_diag_jsonl,
            "ParkedTilePool w={workers} StepDiagnostic JSONL drift"
        );
    }
}

#[test]
fn parallel_looped_coupled_oscillators_bit_identical_across_worker_counts() {
    let osc_count = 8;
    let dt_s = 1.0e-3;
    let steps = 10;

    let mut ref_motions: Vec<(u64, u64)> = Vec::new();
    let mut ref_temps: Vec<u64> = Vec::new();
    let mut ref_collector = 0_u64;
    let mut ref_reduction = [0_u64; 15];
    let mut ref_jsonl = Vec::new();

    for &workers in &[1_usize, 2, 4, 8] {
        let (mut sys, masses, bodies, collector) = build_parallel_oscillators(osc_count);
        let plan = sys.execution_plan();
        assert_eq!(plan.wave_plans.len(), 2);
        assert!(plan.wave_plans[0].independent);
        assert!(plan.wave_plans[0].parallel_eligible);
        assert_eq!(plan.wave_plans[0].looped_count, osc_count);
        assert_eq!(plan.wave_plans[0].parallel_blocks.len(), osc_count);

        let pool = TilePool::new(PoolConfig::for_host(workers, 152));
        let mut diag_lines = Vec::with_capacity(steps);
        pool.with_parked_crew_local(|parked| {
            with_cx(ExecMode::Deterministic, |cx| {
                for _ in 0..steps {
                    let (_rep, diag) = sys.step_diagnosed_with_runner(dt_s, cx, parked).unwrap();
                    diag_lines.push(diag.to_jsonl());
                }
            });
        });

        let motions: Vec<(u64, u64)> = masses
            .iter()
            .map(|&m| {
                let s = sys.state::<Motion>(m).unwrap();
                (s.position_m.to_bits(), s.velocity_m_s.to_bits())
            })
            .collect();
        let temps: Vec<u64> = bodies
            .iter()
            .map(|&t| sys.state::<f64>(t).unwrap().to_bits())
            .collect();
        let coll = sys.state::<f64>(collector).unwrap().to_bits();
        let red = sys.last_account_reduction().unwrap().to_words();
        assert!(
            sys.ledger().energy_residual_j().abs() < 1.0e-9,
            "oscillator energy residual {}",
            sys.ledger().energy_residual_j()
        );

        if workers == 1 {
            ref_motions = motions;
            ref_temps = temps;
            ref_collector = coll;
            ref_reduction = red;
            ref_jsonl = diag_lines;
        } else {
            assert_eq!(motions, ref_motions, "looped w={workers} motion bits drift");
            assert_eq!(
                temps, ref_temps,
                "looped w={workers} temperature bits drift"
            );
            assert_eq!(coll, ref_collector, "looped w={workers} collector drift");
            assert_eq!(red, ref_reduction, "looped w={workers} reduction drift");
            assert_eq!(diag_lines, ref_jsonl, "looped w={workers} JSONL drift");
        }
    }
}

#[test]
fn parallel_wave_cancellation_shorten_and_checkpoint_preserve_invariants() {
    // 1. Pre-cancelled gate leaves accepted state untouched AND restores
    //    moved candidate slots + BlockWork so a subsequent uncancelled step works.
    let (mut sys, masses, _, _) = build_parallel_oscillators(4);
    sys.set_parallel_workers(4);
    let before_motion = *sys.state::<Motion>(masses[0]).unwrap();
    {
        let gate = CancelGate::new_clock_free();
        gate.request();
        let pool = ArenaPool::new(ArenaConfig::default());
        pool.scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 1,
                    kernel_id: 2,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            let err = sys.step(1.0e-3, &cx).unwrap_err();
            assert!(matches!(err, SystemError::Cancelled));
        });
    }
    assert_eq!(sys.steps(), 0);
    assert_eq!(sys.last_account_reduction(), None);
    let after_cancel = *sys.state::<Motion>(masses[0]).unwrap();
    assert_eq!(
        before_motion.position_m.to_bits(),
        after_cancel.position_m.to_bits()
    );
    assert_eq!(
        before_motion.velocity_m_s.to_bits(),
        after_cancel.velocity_m_s.to_bits()
    );

    // Subsequent uncancelled step must succeed cleanly and remain parallel-eligible.
    let cp = sys.checkpoint().unwrap();
    let rep_first = with_cx(ExecMode::Deterministic, |cx| sys.step(1.0e-3, cx).unwrap());
    let motion_after_first = *sys.state::<Motion>(masses[0]).unwrap();
    let red_after_first = sys.last_account_reduction().unwrap();

    // 2. Checkpoint restore must preserve Shared slots and replay bit-identically.
    sys.restore(&cp).unwrap();
    assert!(sys.execution_plan().wave_plans[0].parallel_eligible);
    assert_eq!(sys.last_account_reduction(), None);
    let rep_replay = with_cx(ExecMode::Deterministic, |cx| sys.step(1.0e-3, cx).unwrap());
    assert_eq!(rep_first, rep_replay);
    assert_eq!(
        sys.state::<Motion>(masses[0]).unwrap().position_m.to_bits(),
        motion_after_first.position_m.to_bits()
    );
    assert_eq!(
        sys.last_account_reduction().unwrap().to_words(),
        red_after_first.to_words()
    );

    // 3. Deterministic Proposal::Shorten ordering across worker counts.
    let mut ref_dt_bits = 0_u64;
    let mut ref_shortenings = 0_u32;
    let mut ref_state_bits = Vec::new();
    for &workers in &[1_usize, 2, 4, 8] {
        let mut b = SystemBuilder::new();
        let mut ids = Vec::new();
        // Put the larger cap (0.25) on a higher node index so Tarjan puts it
        // earlier in wave 0 than the tighter cap (0.10), forcing two sequential
        // shortenings (0.50 -> 0.25 -> 0.10) consistently across all w = 1,2,4,8.
        for (idx, cap) in [1.0, 0.10, 1.0, 1.0, 0.25, 1.0].into_iter().enumerate() {
            ids.push(
                b.add_parallel(
                    &format!("probe{idx}"),
                    ShorteningProbe::new(cap, 1.5 + idx as f64),
                    0.0,
                )
                .unwrap(),
            );
        }
        let mut s = b.seal().unwrap();
        s.set_parallel_workers(workers);
        let rep = with_cx(ExecMode::Deterministic, |cx| s.step(0.5, cx).unwrap());
        let vals: Vec<u64> = ids
            .iter()
            .map(|&id| s.state::<f64>(id).unwrap().to_bits())
            .collect();
        if workers == 1 {
            ref_dt_bits = rep.dt_s.to_bits();
            ref_shortenings = rep.shortenings;
            ref_state_bits = vals;
            assert!((rep.dt_s - 0.10).abs() < 1.0e-15);
            assert_eq!(rep.shortenings, 2);
        } else {
            assert_eq!(
                rep.dt_s.to_bits(),
                ref_dt_bits,
                "shorten dt drift w={workers}"
            );
            assert_eq!(
                rep.shortenings, ref_shortenings,
                "shorten count drift w={workers}"
            );
            assert_eq!(vals, ref_state_bits, "shorten state drift w={workers}");
        }
    }
}

#[test]
fn account_step_reduction_fixed_shape_matches_manual_pairwise_tree() {
    // 5 non-trivial values chosen so left-to-right vs pairwise tree order
    // exercises non-zero double-double tails.
    let receipts = [
        Receipt::lossless(1.0e12, 1.0e-3),
        Receipt::lossless(1.0e-4, 1.0e-12),
        Receipt::lossless(-1.0e12, 1.0e-3),
        Receipt::lossless(3.5e-4, 1.0e-12),
        Receipt::lossless(7.25e-5, 1.0e-12),
    ];
    let leaves: Vec<AccountStepReduction> = receipts
        .iter()
        .enumerate()
        .map(|(i, r)| AccountStepReduction::single_node(r.stored_change_j, r, (i as f64) * 1.0e-12))
        .collect();
    let folded = fs_exec::reduce::pairwise_fold(leaves);
    assert_eq!(folded.node_count, 5);
    // Double-double preserves the 5.225e-4 residual after +/- 1e12 cancellation!
    let expected = 1.0e-4 + 3.5e-4 + 7.25e-5;
    assert!(
        (folded.stored_change_f64() - expected).abs() < 1.0e-18,
        "dd reduction lost precision: got {}, expected {}",
        folded.stored_change_f64(),
        expected
    );
}

/// Release scaling proof on an 8-block 2D implicit finite-volume thermal field
/// assembly (`128x128` = 16,384 DOFs/block, 131,072 DOFs total) across
/// `1, 2, 4, 8` workers on a reusable `ParkedTilePool` (strictly <= 8 cores per
/// Rule 1.1).
///
/// Run with:
/// `cargo test --release -p fs-system --test parallel_waves release_scaling_multi_block_field_assembly_1_2_4_8_workers -- --ignored --nocapture --test-threads=1`
#[test]
#[ignore = "release scaling proof; run with --release -- --ignored --nocapture --test-threads=1"]
fn release_scaling_multi_block_field_assembly_1_2_4_8_workers() {
    let block_count = 8;
    let nx = 128;
    let ny = 128;
    let dt_s = 2.0;
    let steps = 5;

    let mut ref_plate_bits: Vec<Vec<u64>> = Vec::new();
    let mut ref_reduction = [0_u64; 15];
    let mut t1_ms = 0.0_f64;
    let mut speedups = Vec::new();

    for &workers in &[1_usize, 2, 4, 8] {
        let (mut sys, plates, _collector) = build_plate_field_assembly(block_count, nx, ny);
        let pool = TilePool::new(PoolConfig::for_host(workers, 152));
        let elapsed_ms = pool.with_parked_crew_local(|parked| {
            // Warm up parked workers and OS pages on step 0 before timing.
            with_cx(ExecMode::Deterministic, |cx| {
                sys.step_with_runner(dt_s, cx, parked).unwrap();
            });
            let t0 = Instant::now();
            with_cx(ExecMode::Deterministic, |cx| {
                for _ in 0..steps {
                    sys.step_with_runner(dt_s, cx, parked).unwrap();
                }
            });
            t0.elapsed().as_secs_f64() * 1000.0
        });

        let bits: Vec<Vec<u64>> = plates
            .iter()
            .map(|&p| {
                sys.state::<PlateState>(p)
                    .unwrap()
                    .temps_k
                    .iter()
                    .map(|v| v.to_bits())
                    .collect()
            })
            .collect();
        let red = sys.last_account_reduction().unwrap().to_words();
        if workers == 1 {
            t1_ms = elapsed_ms;
            ref_plate_bits = bits;
            ref_reduction = red;
        } else {
            assert_eq!(
                bits, ref_plate_bits,
                "release scaling w={workers} field drift"
            );
            assert_eq!(
                red, ref_reduction,
                "release scaling w={workers} account drift"
            );
        }
        let speedup = t1_ms / elapsed_ms;
        speedups.push((workers, elapsed_ms, speedup));
        println!(
            "parallel_waves_scaling: blocks={block_count} grid={nx}x{ny} dofs={} steps={steps} workers={workers} wall_ms={elapsed_ms:.2} speedup={speedup:.2}x",
            block_count * nx * ny
        );
    }

    let sp4 = speedups.iter().find(|&&(w, _, _)| w == 4).unwrap().2;
    let sp8 = speedups.iter().find(|&&(w, _, _)| w == 8).unwrap().2;
    assert!(
        sp4 >= 2.0,
        "expected >= 2.0x speedup at 4 workers, measured {sp4:.2}x ({speedups:?})"
    );
    assert!(
        sp8 >= 3.0,
        "expected >= 3.0x speedup at 8 workers, measured {sp8:.2}x ({speedups:?})"
    );
}
