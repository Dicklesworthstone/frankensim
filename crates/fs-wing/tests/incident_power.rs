//! Reciprocal strip-wash forces, physical work, and exact input derivatives.

#![cfg(feature = "component")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ports::component::conformance::{
    Case, check_component, check_port_tangent, check_zero_alloc_propose,
};
use fs_ports::component::{Component, PortLayout, PortRole, PortTangent, Proposal};
use fs_wing::component::{
    ControlSurfaceMap, LiftingSurfaceComponent, LiftingSurfaceConfig, LiftingSurfaceError,
    SectionModel, SectionSample, ThinAirfoilSection,
};
use fs_wing::nonlinear::StripSpec;
use fs_wing::prepared::{GenericPanel, GenericSurface, PreparedLattice, PreparedSolution};
use fs_wing::{Panel, SurfaceId, induced_velocity_free};

const STRIPS: usize = 4;
const RHO: f64 = 1.225;
const CD: f64 = 0.04;

struct CountingAllocator;

thread_local! {
    static TRACK: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}

#[allow(unsafe_code)]
// SAFETY: Delegates unchanged allocation arguments to System; counters are thread-local.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK.with(Cell::get) {
            ALLOCS.with(|count| count.set(count.get() + 1));
        }
        // SAFETY: Forwarded unchanged to System.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarded unchanged to System.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACK.with(Cell::get) {
            ALLOCS.with(|count| count.set(count.get() + 1));
        }
        // SAFETY: Forwarded unchanged to System.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

fn measure_allocs(f: &mut dyn FnMut()) -> usize {
    ALLOCS.with(|count| count.set(0));
    TRACK.with(|track| track.set(true));
    f();
    TRACK.with(|track| track.set(false));
    ALLOCS.with(Cell::get)
}

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 2026,
                kernel_id: 2031,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn geometry() -> (Vec<GenericSurface>, Vec<GenericPanel>, Vec<StripSpec>) {
    let mut panels = Vec::new();
    let mut strips = Vec::new();
    for s in 0..STRIPS {
        let y = s as f64 - 2.0;
        let mut panel_indices = Vec::new();
        for row in 0..2 {
            let x = 0.325 - 0.5 * row as f64;
            panel_indices.push(panels.len());
            panels.push(GenericPanel {
                surface_index: 0,
                a: [x, y, 0.0],
                b: [x, y + 1.0, 0.0],
                ctrl: [x - 0.25, y + 0.5, 0.0],
                normal: [0.0, 0.0, -1.0],
                width_m: 1.0,
            });
        }
        strips.push(StripSpec {
            panel_indices,
            chord_m: 1.0,
            twist_rad: 0.0,
        });
    }
    (vec![GenericSurface::new(0, "washed-wing")], panels, strips)
}

fn wing<S: SectionModel>(section: S, config: LiftingSurfaceConfig) -> LiftingSurfaceComponent<S> {
    let (surfaces, panels, strips) = geometry();
    LiftingSurfaceComponent::new(surfaces, panels, &strips, section, config).unwrap()
}

fn config(power: bool, signal: bool) -> LiftingSurfaceConfig {
    let mut config = LiftingSurfaceConfig::new(RHO, 1.789e-5);
    config.enable_incident_power_port = power;
    config.enable_incident_port = signal;
    config
}

fn identity<S: SectionModel>(wing: &LiftingSurfaceComponent<S>) -> Vec<u64> {
    let mut words = Vec::new();
    wing.identity_words(&mut words);
    words
}

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
        "actual={actual:e}, expected={expected:e}"
    );
}

#[derive(Clone, Copy, Debug)]
struct DragOnly;

impl SectionModel for DragOnly {
    fn eval(&self, _: usize, _: f64, _: f64) -> Result<SectionSample, fs_wing::Refusal> {
        Ok(SectionSample {
            cl: 0.0,
            cd: CD,
            cm: 0.0,
            dcl_dalpha: 0.0,
            dcl_dre: 0.0,
            dcd_dalpha: 0.0,
            dcd_dre: 0.0,
            dcm_dalpha: 0.0,
            dcm_dre: 0.0,
        })
    }

    fn append_identity_words(&self, words: &mut Vec<u64>) {
        words.push(0x4452_4147_4F4E_4C59);
    }
}

#[derive(Clone, Copy, Debug)]
struct ConstantLift;

impl SectionModel for ConstantLift {
    fn eval(
        &self,
        strip: usize,
        alpha: f64,
        reynolds: f64,
    ) -> Result<SectionSample, fs_wing::Refusal> {
        let mut sample = DragOnly.eval(strip, alpha, reynolds)?;
        sample.cl = 0.35;
        Ok(sample)
    }

    fn append_identity_words(&self, words: &mut Vec<u64>) {
        words.push(0x5741_5348_4C49_4654);
    }
}

#[derive(Clone, Copy, Debug)]
struct SmoothSection;

impl SectionModel for SmoothSection {
    fn eval(&self, _: usize, alpha: f64, reynolds: f64) -> Result<SectionSample, fs_wing::Refusal> {
        let ratio = reynolds / 1.0e6;
        let slope = 2.0 * std::f64::consts::PI * (1.0 + 0.02 * ratio.ln());
        Ok(SectionSample {
            cl: slope * (alpha + 0.03),
            cd: 0.02 + 0.004 / ratio.sqrt() + 0.25 * alpha * alpha,
            cm: -0.05 * (1.0 + 0.01 * ratio.ln()) - 0.04 * alpha,
            dcl_dalpha: slope,
            dcl_dre: 2.0 * std::f64::consts::PI * 0.02 * (alpha + 0.03) / reynolds,
            dcd_dalpha: 0.5 * alpha,
            dcd_dre: -0.002 / (ratio * ratio.sqrt() * 1.0e6),
            dcm_dalpha: -0.04,
            dcm_dre: -0.0005 / reynolds,
        })
    }

    fn append_identity_words(&self, words: &mut Vec<u64>) {
        words.push(0x5741_5348_504F_4C52);
    }
}

#[test]
fn power_mode_preserves_fixed_outputs_and_binds_effective_identity() {
    let plain = wing(DragOnly, config(false, false));
    let signal = wing(DragOnly, config(false, true));
    let power = wing(DragOnly, config(true, false));
    let both = wing(DragOnly, config(true, true));
    assert_eq!(PortLayout::new(plain.ports()).unwrap().output_len(), 14);
    assert_eq!(signal.ports()[4].role(), PortRole::SignalIn);
    assert_eq!(power.ports()[4].id().as_str(), "loads");
    assert_eq!(power.ports()[5].id().as_str(), "incident");
    assert_eq!(power.ports()[5].role(), PortRole::FlowIn);
    assert_eq!(power.ports()[5].width(), 3 * STRIPS);
    let layout = PortLayout::new(power.ports()).unwrap();
    assert_eq!(layout.input_range(5), 10..10 + 3 * STRIPS);
    assert_eq!(layout.output_range(4), 10..14);
    assert_eq!(layout.output_range(5), 14..14 + 3 * STRIPS);
    assert_ne!(identity(&plain), identity(&signal));
    assert_ne!(identity(&signal), identity(&power));
    assert_eq!(identity(&power), identity(&both));
}

#[test]
fn strip_drag_and_local_work_match_independent_analytic_oracle() {
    let power = wing(DragOnly, config(true, false));
    let signal = wing(DragOnly, config(false, true));
    let state = power
        .initial_state([0.0; 3], [1.0, 0.0, 0.0, 0.0], None)
        .unwrap();
    let mut next = state.clone();
    let mut signal_next = state.clone();
    let mut inputs = vec![-18.0, -1.0, -0.8, 0.0, 0.0, 0.0, 1.2, -0.3, 0.2, 290.0];
    let incident = [
        [2.0, -0.4, 0.3],
        [4.0, 0.2, -0.1],
        [1.5, -0.2, 0.5],
        [3.0, 0.5, 0.1],
    ];
    for wash in incident {
        inputs.extend_from_slice(&wash);
    }
    let mut out = vec![0.0; 14 + 3 * STRIPS];
    let mut signal_out = [0.0; 14];
    let dt = 0.025;
    with_cx(|cx| {
        let Proposal::Step(receipt) = power
            .propose(&state, dt, &inputs, &mut next, &mut out, cx)
            .unwrap()
        else {
            panic!("unexpected shorter step")
        };
        signal
            .propose(&state, dt, &inputs, &mut signal_next, &mut signal_out, cx)
            .unwrap();
        let mut expected_force = [0.0; 3];
        let mut expected_heat = 0.0;
        let mut wash_work = 0.0;
        for (s, wash) in incident.iter().enumerate() {
            // Unit strip area, zero circulation: F = -rho A Cd |u| u / 2.
            let local = [16.8 + wash[0], 1.3 + wash[1], 0.6 + wash[2]];
            let speed = local.iter().map(|x| x * x).sum::<f64>().sqrt();
            let drag_scale = 0.5 * RHO * CD * speed;
            for k in 0..3 {
                let effort = drag_scale * local[k];
                close(out[14 + 3 * s + k], effort, 2.0e-13);
                expected_force[k] -= effort;
                wash_work += effort * wash[k];
            }
            expected_heat += 0.5 * RHO * CD * speed * speed * speed;
        }
        for k in 0..3 {
            close(out[k], expected_force[k], 2.0e-13);
        }
        close(-out[9], expected_heat, 2.0e-13);
        close(receipt.dissipated_j, expected_heat * dt, 2.0e-13);
        close(
            receipt.entropy_generated_j_per_k,
            expected_heat * dt / inputs[9],
            2.0e-13,
        );
        close(signal_out[9] - out[9], wash_work, 2.0e-13);
        assert_eq!(&out[..9], &signal_out[..9]);
        assert_eq!(&out[10..14], &signal_out[10..14]);
        assert_eq!(next, signal_next);
        assert!(next.gamma_anchor.iter().all(|g| *g == 0.0));
        let layout = PortLayout::new(power.ports()).unwrap();
        let energy: f64 = power
            .ports()
            .iter()
            .enumerate()
            .map(|(p, port)| {
                port.energy_in_j(
                    dt,
                    &inputs[layout.input_range(p)],
                    &out[layout.output_range(p)],
                )
            })
            .sum();
        assert!(
            energy.abs() <= receipt.energy_tolerance_j,
            "unbalanced incident work {energy:e}"
        );
        check_component(
            &power,
            &Case {
                state: &state,
                stale: &next,
                dt_s: dt,
                inputs: &inputs,
            },
            cx,
        )
        .unwrap();
    });
}

#[test]
fn each_strip_reaction_includes_all_of_its_physical_vortex_forces() {
    let comp = wing(ConstantLift, config(true, false));
    let state = comp
        .initial_state([0.0; 3], [1.0, 0.0, 0.0, 0.0], None)
        .unwrap();
    let mut next = state.clone();
    let mut out = vec![0.0; 14 + 3 * STRIPS];
    let mut inputs = vec![-18.0, -0.4, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 290.0];
    let wash = [
        [2.0, -0.4, 0.3],
        [4.0, 0.2, -0.1],
        [1.5, -0.2, 0.5],
        [3.0, 0.5, 0.1],
    ];
    for incident in wash {
        inputs.extend_from_slice(&incident);
    }

    // Independent native geometry solve supplies only the chordwise shares.
    // Constant Cl makes strip Gamma = -V_eff c Cl / 2 an analytic root, so
    // this oracle does not reuse the component's nonlinear force assembly.
    let (surfaces, panels, strips) = geometry();
    let legacy: Vec<_> = panels
        .iter()
        .map(|p| Panel {
            surface: SurfaceId::WingLower,
            a: p.a,
            b: p.b,
            ctrl: p.ctrl,
            normal: p.normal,
            width_m: p.width_m,
        })
        .collect();
    let mut lattice =
        PreparedLattice::new(surfaces, panels, &strips, [1.0, 0.0, 0.0], None).unwrap();
    let mut unit = PreparedSolution::for_lattice(&lattice);
    lattice
        .solve_linear_into([1.0, 0.0, 1.0], RHO, &mut unit)
        .unwrap();
    let local: Vec<[f64; 3]> = wash
        .iter()
        .map(|w| [18.0 + w[0], 0.4 + w[1], 1.0 + w[2]])
        .collect();
    let mut gamma = vec![0.0; legacy.len()];
    let mut analytic_gamma = [0.0; STRIPS];
    for s in 0..STRIPS {
        let v = local[s];
        analytic_gamma[s] = -0.5 * 0.35 * (v[0] * v[0] + v[2] * v[2]).sqrt();
        let total: f64 = strips[s].panel_indices.iter().map(|&i| unit.gamma[i]).sum();
        for &i in &strips[s].panel_indices {
            gamma[i] = analytic_gamma[s] * unit.gamma[i] / total;
        }
    }
    let mut force = [[0.0; 3]; STRIPS];
    for s in 0..STRIPS {
        for &i in &strips[s].panel_indices {
            let p = legacy[i];
            let midpoint = std::array::from_fn(|k| 0.5 * (p.a[k] + p.b[k]));
            let induced = induced_velocity_free(midpoint, &legacy, &gamma, [1.0, 0.0, 0.0]);
            // Every bound segment is [0,1,0], so u cross dl = [-u_z,0,u_x].
            force[s][0] -= RHO * gamma[i] * (local[s][2] + induced[2]);
            force[s][2] += RHO * gamma[i] * (local[s][0] + induced[0]);
        }
        let speed = local[s].iter().map(|x| x * x).sum::<f64>().sqrt();
        for k in 0..3 {
            force[s][k] -= 0.5 * RHO * CD * speed * local[s][k];
        }
    }
    with_cx(|cx| {
        comp.propose(&state, 0.02, &inputs, &mut next, &mut out, cx)
            .unwrap();
        let mut expected_heat = 0.0;
        for s in 0..STRIPS {
            close(next.gamma_anchor[s], analytic_gamma[s], 2.0e-13);
            for k in 0..3 {
                close(out[14 + 3 * s + k], -force[s][k], 2.0e-13);
                expected_heat -= force[s][k] * local[s][k];
            }
        }
        for k in 0..3 {
            close(out[k], force.iter().map(|f| f[k]).sum(), 2.0e-13);
        }
        close(-out[9], expected_heat, 2.0e-13);
    });
}

#[test]
fn nonuniform_wash_has_exact_tangents_and_allocation_free_warm_calls() {
    let mut cfg = config(true, false);
    cfg.cg_m = [0.05, 0.0, 0.02];
    cfg.controls = vec![ControlSurfaceMap {
        name: "aileron".into(),
        strip_gains: vec![(0, -0.8), (1, -0.4), (2, 0.4), (3, 0.8)],
    }];
    let comp = wing(SmoothSection, cfg);
    let state = comp
        .initial_state([1.0, -0.2, -3.0], [0.999, 0.01, -0.015, 0.005], None)
        .unwrap();
    let stale = comp
        .initial_state(
            [4.0, 2.0, -6.0],
            [1.0, 0.0, 0.0, 0.0],
            Some(vec![1.5; STRIPS]),
        )
        .unwrap();
    let mut inputs = vec![
        -22.0, -0.4, -1.0, -0.01, -0.02, 0.015, 1.0, -0.3, 0.1, 288.15, 0.025,
    ];
    for s in 0..STRIPS {
        inputs.extend_from_slice(&[
            1.0 + 0.6 * s as f64,
            0.1 - 0.08 * s as f64,
            0.3 - 0.12 * s as f64,
        ]);
    }
    let layout = PortLayout::new(comp.ports()).unwrap();
    assert_eq!(layout.input_range(6), 11..11 + 3 * STRIPS);
    assert_eq!(layout.output_range(5), 10..14);
    let n_out = layout.output_len();
    let case = Case {
        state: &state,
        stale: &stale,
        dt_s: 0.02,
        inputs: &inputs,
    };
    with_cx(|cx| {
        check_component(&comp, &case, cx).unwrap();
        check_port_tangent(&comp, &case, 1.0e-5, 1.0e-7, cx).unwrap();
        check_zero_alloc_propose(&comp, &case, 3, 20, measure_allocs, cx).unwrap();

        let mut next = state.clone();
        let mut plus_out = vec![0.0; n_out];
        let mut minus_out = vec![0.0; n_out];
        let mut direction = vec![0.0; inputs.len()];
        let mut tangent = vec![0.0; n_out];
        // Perturb each strip's wash separately: a uniform-field test cannot
        // detect misplaced panel contributions or omitted per-strip work.
        for axis in 11..inputs.len() {
            direction.fill(0.0);
            direction[axis] = 1.0;
            let mut plus = inputs.clone();
            let mut minus = inputs.clone();
            let eps = 1.0e-5;
            plus[axis] += eps;
            minus[axis] -= eps;
            comp.propose(&state, case.dt_s, &plus, &mut next, &mut plus_out, cx)
                .unwrap();
            comp.propose(&state, case.dt_s, &minus, &mut next, &mut minus_out, cx)
                .unwrap();
            comp.jvp(&state, case.dt_s, &inputs, &direction, &mut tangent, cx)
                .unwrap();
            for k in 0..n_out {
                let fd = (plus_out[k] - minus_out[k]) / (2.0 * eps);
                close(tangent[k], fd, 2.0e-6);
            }
        }
        for (i, value) in direction.iter_mut().enumerate() {
            *value = (0.3 + 0.71 * i as f64).sin();
        }
        let mut cotangent = vec![0.0; n_out];
        let mut adjoint = vec![0.0; inputs.len()];
        // Isolate the heat and incident-effort pullbacks, then mix every output.
        for seed in 0..3 {
            cotangent.fill(0.0);
            if seed == 0 {
                cotangent[9] = 1.0;
            } else {
                let first = if seed == 1 { 14 } else { 0 };
                for (i, value) in cotangent.iter_mut().enumerate().skip(first) {
                    *value = (0.2 + 0.91 * i as f64).cos();
                }
            }
            comp.jvp(&state, case.dt_s, &inputs, &direction, &mut tangent, cx)
                .unwrap();
            comp.vjp(&state, case.dt_s, &inputs, &cotangent, &mut adjoint, cx)
                .unwrap();
            let lhs: f64 = tangent.iter().zip(&cotangent).map(|(a, b)| a * b).sum();
            let rhs: f64 = direction.iter().zip(&adjoint).map(|(a, b)| a * b).sum();
            close(lhs, rhs, 2.0e-12);
        }
        assert_eq!(
            measure_allocs(&mut || {
                comp.jvp(&state, case.dt_s, &inputs, &direction, &mut tangent, cx)
                    .unwrap();
            }),
            0,
            "warm incident-power JVP allocated"
        );
        assert_eq!(
            measure_allocs(&mut || {
                comp.vjp(&state, case.dt_s, &inputs, &cotangent, &mut adjoint, cx)
                    .unwrap();
            }),
            0,
            "warm incident-power VJP allocated"
        );
    });
}

#[test]
fn power_port_keeps_existing_flow_and_section_admission() {
    let comp = wing(
        ThinAirfoilSection::inviscid_symmetric(100.0, 1.0e8),
        config(true, false),
    );
    let state = comp
        .initial_state([0.0; 3], [1.0, 0.0, 0.0, 0.0], None)
        .unwrap();
    let mut next = state.clone();
    let mut out = vec![0.0; 14 + 3 * STRIPS];
    let mut inputs = vec![0.0; 10 + 3 * STRIPS];
    inputs[9] = 290.0;
    with_cx(|cx| {
        // The global wind-axis diagnostic still requires nonzero freestream,
        // even if all strips have a supplied positive wash.
        for s in 0..STRIPS {
            inputs[10 + 3 * s] = 5.0;
        }
        assert!(matches!(
            comp.propose(&state, 0.01, &inputs, &mut next, &mut out, cx),
            Err(LiftingSurfaceError::Invalid(_))
        ));
        inputs[0] = -20.0;
        inputs[10] = -21.0;
        assert!(matches!(
            comp.propose(&state, 0.01, &inputs, &mut next, &mut out, cx),
            Err(LiftingSurfaceError::ReversedChordwiseFlow { strip: 0, .. })
        ));
        inputs[0] = -0.001;
        inputs[10..].fill(0.0);
        assert!(matches!(
            comp.propose(&state, 0.01, &inputs, &mut next, &mut out, cx),
            Err(LiftingSurfaceError::Wing(_))
        ));
    });
}

