//! Gauntlet G0 parity tests for Revolve binomial checkpointing inside
//! `System::trajectory_adjoint` (bead `frankensim-mujoco-robotics-k6d9k.34`).
//!
//! Runs on default `fs-system` features (no optional owner slices required):
//! - `T = 200`, `max_snapshots = 8` matches full-memory checkpointing to
//!   `<= 1e-13` (and exact IEEE-754 bit identity) while holding at most 8 live
//!   snapshots and hitting the Griewank–Walther binomial optimum (635 forward
//!   recomputations vs 200 stored checkpoints).
//! - `T = 100`, `max_snapshots = 7` matches `fs_ad::revolve`'s pinned optimum
//!   (`280` forward recomputations).
//! - Budget sweep `[2, 3, 4, 6, 8, 23, 24, 32]` over `T = 24` hits the exact
//!   binomial optimum and passes `fs_adjoint::verify_gradient` against central FD.
//! - Single-step `max_snapshots = 1`, invalid budgets (`0`, and `1` when `steps > 1`),
//!   and cancellation return typed errors and restore the initial checkpoint.

#![forbid(unsafe_code)]

use fs_adjoint::verify_gradient;
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::det;
use fs_ports::PortKind;
use fs_system::elements::{
    Conductance, ControlledSource, Damper, HeatCapacity, Mass, Motion, SourceAccount, Spring,
};
use fs_system::{
    AnalysisError, NodeId, PortRef, SensitivityConfig, StateMap, System, SystemBuilder,
    TrajectoryAdjointResult, TrajectoryObservation, TrajectoryStepPartials,
};

fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 2026,
                kernel_id: 34,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

struct ThermoMechMap {
    spring: NodeId,
    mass: NodeId,
    body: NodeId,
}

impl StateMap for ThermoMechMap {
    fn dim(&self) -> usize {
        3
    }

    fn read(&self, system: &System, out: &mut [f64]) -> Result<(), AnalysisError> {
        out[0] = *system
            .state::<f64>(self.spring)
            .ok_or(AnalysisError::Invalid {
                what: "missing Spring state",
            })?;
        out[1] = system
            .state::<Motion>(self.mass)
            .ok_or(AnalysisError::Invalid {
                what: "missing Mass state",
            })?
            .velocity_m_s;
        out[2] = *system
            .state::<f64>(self.body)
            .ok_or(AnalysisError::Invalid {
                what: "missing HeatCapacity state",
            })?;
        Ok(())
    }

    fn write(&self, system: &mut System, state: &[f64]) -> Result<(), AnalysisError> {
        if !(state[2].is_finite() && state[2] > 0.0) {
            return Err(AnalysisError::Invalid {
                what: "temperature state must stay positive",
            });
        }
        system.set_accepted_state(self.spring, state[0])?;
        let mut motion = *system
            .state::<Motion>(self.mass)
            .ok_or(AnalysisError::Invalid {
                what: "missing Mass state",
            })?;
        motion.velocity_m_s = state[1];
        system.set_accepted_state(self.mass, motion)?;
        system.set_accepted_state(self.body, state[2])?;
        Ok(())
    }
}

fn build_nonlinear_thermo_oscillator(
    initial_x: f64,
    initial_v: f64,
    initial_t: f64,
) -> (System, ThermoMechMap, PortRef, PortRef) {
    let mass_kg = 1.4;
    let stiffness_n_m = 18.0;
    let cubic_n_m3 = 25.0;
    let damping_n_s_m = 1.1;
    let heat_cap_j_k = 12.0;
    let conductance_w_k = 0.8;
    let t_amb_k = 300.0;

    let mut b = SystemBuilder::new();
    let mass = b
        .add_with_tangent(
            "mass",
            Mass::new(mass_kg).expect("mass"),
            Motion {
                position_m: 0.0,
                velocity_m_s: initial_v,
            },
        )
        .expect("add mass");
    let spring = b
        .add_with_tangent(
            "spring",
            Spring::new(stiffness_n_m, cubic_n_m3).expect("spring"),
            initial_x,
        )
        .expect("add spring");
    let damper = b
        .add_with_tangent("damper", Damper::new(damping_n_s_m).expect("damper"), ())
        .expect("add damper");
    let force_src = b
        .add_with_tangent(
            "ext_force",
            ControlledSource::effort(PortKind::MechanicalForceVelocity),
            SourceAccount::default(),
        )
        .expect("add ext_force");
    let body = b
        .add_with_tangent(
            "body",
            HeatCapacity::new(heat_cap_j_k).expect("heat cap"),
            initial_t,
        )
        .expect("add body");
    let cond = b
        .add_with_tangent("cond", Conductance::new(conductance_w_k).expect("cond"), ())
        .expect("add cond");

    let m_p = b.port(mass, "p").expect("m.p");
    let s_a = b.port(spring, "a").expect("s.a");
    let s_b = b.port(spring, "b").expect("s.b");
    let d_a = b.port(damper, "a").expect("d.a");
    let d_b = b.port(damper, "b").expect("d.b");
    let d_h = b.port(damper, "heat").expect("d.heat");
    let f_p = b.port(force_src, "p").expect("f.p");
    let f_cmd = b.port(force_src, "command").expect("f.cmd");
    let b_h = b.port(body, "heat").expect("b.heat");
    let c_a = b.port(cond, "a").expect("c.a");
    let c_b = b.port(cond, "b").expect("c.b");

    b.common_flow(m_p, &[s_b, d_b, f_p]).expect("common flow");
    b.boundary(s_a, Box::new(|_, _, out| out[0] = 0.0))
        .expect("anchor s_a");
    b.boundary(d_a, Box::new(|_, _, out| out[0] = 0.0))
        .expect("anchor d_a");
    b.boundary(
        f_cmd,
        Box::new(|t0, dt, out| {
            let t_mid = t0 + 0.5 * dt;
            out[0] = 2.5 + 1.4 * det::sin(4.0 * t_mid + 0.2);
        }),
    )
    .expect("drive f_cmd");

    b.common_effort(b_h, &[d_h, c_a]).expect("common effort");
    b.boundary(c_b, Box::new(move |_, _, out| out[0] = t_amb_k))
        .expect("ambient");

    let mut sys = b.seal().expect("seal thermo-mech oscillator");
    sys.guess(d_h, &[initial_t]);
    sys.guess(c_a, &[initial_t]);
    (sys, ThermoMechMap { spring, mass, body }, f_cmd, c_b)
}

fn expected_binomial_reevals(steps: usize, max_snapshots: usize) -> u64 {
    if steps <= 1 || max_snapshots >= steps {
        return 0;
    }
    let s = max_snapshots - 1;
    let beta = |slots: usize, reps: usize| -> u64 {
        let k = slots.min(reps) as u64;
        let n = (slots + reps) as u64;
        let mut acc = 1_u128;
        for i in 1..=k {
            acc = acc * u128::from(n - k + i) / u128::from(i);
        }
        u64::try_from(acc).expect("fits u64")
    };
    let l = steps as u64;
    let mut r = 0_usize;
    while beta(s, r) < l {
        r += 1;
    }
    (r as u64) * l - beta(s + 1, r - 1)
}

fn assert_adjoint_parity(
    label: &str,
    full: &TrajectoryAdjointResult,
    revolve: &TrajectoryAdjointResult,
    tol: f64,
) {
    assert_eq!(full.steps, revolve.steps, "{label}: step count");
    assert_eq!(full.step_dts_s.len(), revolve.step_dts_s.len());
    assert_eq!(full.step_reports.len(), revolve.step_reports.len());

    let mut max_err = 0.0_f64;
    for (i, (&a, &b)) in full.step_dts_s.iter().zip(&revolve.step_dts_s).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{label}: dt[{i}] differs");
    }
    for (i, (&a, &b)) in full
        .final_state
        .iter()
        .zip(&revolve.final_state)
        .enumerate()
    {
        max_err = max_err.max((a - b).abs());
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{label}: final_state[{i}] differs"
        );
    }
    for (i, (&a, &b)) in full
        .grad_initial_state
        .iter()
        .zip(&revolve.grad_initial_state)
        .enumerate()
    {
        let err = (a - b).abs() / a.abs().max(1.0);
        max_err = max_err.max(err);
        assert!(
            err <= tol,
            "{label}: grad_initial_state[{i}] full={a} revolve={b} err={err:.3e}"
        );
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{label}: grad_initial_state[{i}] must be bitwise identical"
        );
    }
    for (i, (&a, &b)) in full
        .grad_boundary_total
        .iter()
        .zip(&revolve.grad_boundary_total)
        .enumerate()
    {
        let err = (a - b).abs() / a.abs().max(1.0);
        max_err = max_err.max(err);
        assert!(
            err <= tol,
            "{label}: grad_boundary_total[{i}] full={a} revolve={b} err={err:.3e}"
        );
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{label}: grad_boundary_total[{i}] must be bitwise identical"
        );
    }
    for (k, (row_f, row_r)) in full
        .grad_boundary_per_step
        .iter()
        .zip(&revolve.grad_boundary_per_step)
        .enumerate()
    {
        for (j, (&a, &b)) in row_f.iter().zip(row_r).enumerate() {
            let err = (a - b).abs() / a.abs().max(1.0);
            max_err = max_err.max(err);
            assert!(
                err <= tol,
                "{label}: grad_boundary_per_step[{k}][{j}] full={a} revolve={b} err={err:.3e}"
            );
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{label}: grad_boundary_per_step[{k}][{j}] must be bitwise identical"
            );
        }
    }
    assert!(
        max_err <= tol,
        "{label}: worst error {max_err:.3e} exceeded {tol:.3e}"
    );
}

#[test]
fn terminal_time_replays_the_short_step_and_restores_on_exhaustion() {
    // G3/G5. Start away from zero. The absolute endpoint requires four
    // full steps and a half step after the already accepted step.
    let (mut sys, map, _, _) = build_nonlinear_thermo_oscillator(0.15, -0.4, 308.0);
    let gate = CancelGate::new();
    with_cx(&gate, |cx| {
        let dt = 1.0 / 256.0;
        let end = 5.5 * dt;
        sys.step(dt, cx).unwrap();
        let term = TrajectoryObservation::Terminal(&[1.0, 0.5, -0.2]);
        let config = SensitivityConfig::default();
        let mut initial = [0.0; 3];
        map.read(&sys, &mut initial).unwrap();
        let err = sys
            .trajectory_adjoint_to(&map, end, None, dt, 4, term, config, cx)
            .unwrap_err();
        assert!(matches!(err, AnalysisError::Invalid { .. }));
        let mut restored = [0.0; 3];
        map.read(&sys, &mut restored).unwrap();
        assert_eq!(initial.map(f64::to_bits), restored.map(f64::to_bits));
        assert_eq!(sys.time_s().to_bits(), dt.to_bits());
        let full = sys
            .trajectory_adjoint_to(&map, end, None, dt, 5, term, config, cx)
            .unwrap();
        assert_eq!(full.step_dts_s, [dt, dt, dt, dt, dt / 2.0]);
        for slots in [2, 5] {
            let rev = sys
                .trajectory_adjoint_to(
                    &map,
                    end,
                    None,
                    dt,
                    20,
                    term,
                    config.with_checkpoint_budget(slots),
                    cx,
                )
                .unwrap();
            assert_eq!(
                rev.forward_recomputations,
                expected_binomial_reevals(5, slots)
            );
            assert_adjoint_parity("terminal time", &full, &rev, 1.0e-15);
            assert_eq!(sys.time_s().to_bits(), dt.to_bits());
        }
        while sys.time_s() < end {
            sys.step_toward(end, dt, cx).unwrap();
        }
        let mut expected = [0.0; 3];
        map.read(&sys, &mut expected).unwrap();
        assert_eq!(full.final_state, expected);
    });
}

#[test]
fn terminal_time_observation_cannot_change_the_step_grid() {
    // G3. The nominal third tick rounds above the accepted time. Using
    // the tick as a step cap would split the last step to avoid roundoff.
    let (mut sys, map, _, _) = build_nonlinear_thermo_oscillator(0.15, -0.4, 308.0);
    with_cx(&CancelGate::new(), |cx| {
        let dt = 0.01;
        let term = [1.0, 0.5, -0.2];
        let obs = TrajectoryObservation::Terminal(&term);
        let config = SensitivityConfig::default().with_checkpoint_budget(5);
        let tick = 3.0 * (5.0 * dt);
        assert!(tick > 15.0 * dt);
        let on_grid = sys
            .trajectory_adjoint_to(&map, 0.17, Some((tick, 1e-6)), dt, 15, obs, config, cx)
            .unwrap();
        assert_eq!(on_grid.step_dts_s, [dt; 15]);
        let whole = sys
            .trajectory_adjoint(&map, dt, 15, &term, &[], config, cx)
            .unwrap();
        assert_adjoint_parity("observed tick", &whole, &on_grid, 1e-15);
        let err = sys
            .trajectory_adjoint_to(&map, 0.17, Some((0.015, 1e-6)), dt, 15, obs, config, cx)
            .unwrap_err();
        assert!(matches!(err, AnalysisError::Invalid { .. }));
        assert_eq!(sys.time_s(), 0.0);
    });
}

#[test]
fn terminal_time_derived_reading_seeds_once_and_restores_on_invalid_gradient() {
    // G3. The product rule must use the accepted sample, before any replay.
    let (mut sys, map, _, _) = build_nonlinear_thermo_oscillator(0.15, -0.4, 308.0);
    with_cx(&CancelGate::new(), |cx| {
        let cfg = SensitivityConfig::default().with_checkpoint_budget(2);
        let calls = std::cell::Cell::new(0);
        let product = |sys: &System, seed: &mut [f64]| {
            calls.set(calls.get() + 1);
            let mut x = [0.0; 3];
            map.read(sys, &mut x)?;
            seed[0] = x[2];
            seed[2] = x[0];
            Ok(x[0] * x[2])
        };
        let run = |sys: &mut System, obs| {
            sys.trajectory_adjoint_to(&map, 0.08, Some((0.05, 1e-9)), 0.01, 8, obs, cfg, cx)
        };
        let result = run(&mut sys, TrajectoryObservation::Derived(&product)).unwrap();
        assert_eq!(calls.get(), 1);
        assert_eq!(result.steps, 5);
        let x = &result.final_state;
        assert_eq!(result.observed_value, Some(x[0] * x[2]));
        let seed = [x[2], 0.0, x[0]];
        let direct = run(&mut sys, TrajectoryObservation::Terminal(&seed)).unwrap();
        assert_adjoint_parity("terminal product", &result, &direct, 1e-15);
        let invalid = TrajectoryObservation::Derived(&|_, seed| {
            seed[0] = f64::NAN;
            Ok(1.0)
        });
        assert!(matches!(
            run(&mut sys, invalid),
            Err(AnalysisError::Invalid { .. })
        ));
        assert_eq!(sys.time_s(), 0.0);
    });
}

#[test]
fn terminal_time_first_order_observation_includes_initial_state() {
    // G3/G5. Hold each interval's *end* temperature over the interval.
    // Check the weighted sum independently of the sensor recurrence.
    let (mut sys, map, _, _) = build_nonlinear_thermo_oscillator(0.15, -0.4, 308.0);
    with_cx(&CancelGate::new(), |cx| {
        let (dt, end, tau_s) = (0.01, 0.045, 0.03);
        let sensor = TrajectoryObservation::FirstOrder { slot: 2, tau_s };
        let cfg = SensitivityConfig::default();
        let full = sys
            .trajectory_adjoint_to(&map, end, None, dt, 5, sensor, cfg, cx)
            .unwrap();
        let two = cfg.with_checkpoint_budget(2);
        let limited = sys
            .trajectory_adjoint_to(&map, end, None, dt, 5, sensor, two, cx)
            .unwrap();
        assert_adjoint_parity("lagged temperature", &full, &limited, 1e-15);
        assert_eq!(limited.observed_value, full.observed_value);
        assert_eq!(sys.time_s(), 0.0);
        let measure = |initial| {
            let (mut body, map, _, _) = build_nonlinear_thermo_oscillator(0.15, -0.4, initial);
            let mut y = initial * (-end / tau_s).exp();
            let mut raw = [0.0; 3];
            while body.time_s() < end {
                let start = body.time_s();
                body.step_toward(end, dt, cx).unwrap();
                map.read(&body, &mut raw).unwrap();
                y += raw[2]
                    * (((body.time_s() - end) / tau_s).exp() - ((start - end) / tau_s).exp());
            }
            (y, raw[2])
        };
        let (expected, raw) = measure(308.0);
        assert_eq!(full.final_state[2], raw);
        assert!((full.observed_value.unwrap() - expected).abs() < 1e-12);
        let fd = (measure(308.01).0 - measure(307.99).0) / 0.02;
        assert!((fd - full.grad_initial_state[2]).abs() < 1e-7);
    });
}

#[test]
#[allow(clippy::too_many_lines)]
fn revolve_t200_max_snapshots_8_matches_full_checkpointing() {
    let steps = 200;
    let dt = 0.005;
    let max_snapshots = 8;
    let (mut sys, map, f_cmd, _c_b) = build_nonlinear_thermo_oscillator(0.18, 0.65, 315.0);

    let mass_p = sys.port(map.mass, "p").expect("mass.p");
    let spring_b = sys.port(map.spring, "b").expect("spring.b");
    let body_h = sys.port(map.body, "heat").expect("body.heat");
    let idx_v = sys.output_index(mass_p, 0).expect("idx_v");
    let idx_fs = sys.output_index(spring_b, 0).expect("idx_fs");
    let idx_tb = sys.output_index(body_h, 0).expect("idx_tb");
    let idx_ucmd = sys.input_index(f_cmd, 0).expect("idx_ucmd");

    let mut step_partials = vec![TrajectoryStepPartials::default(); steps];
    for k in [12_usize, 57, 103, 149, 194] {
        let mut dj_dy = vec![0.0_f64; sys.output_len()];
        dj_dy[idx_v] = 0.8;
        dj_dy[idx_fs] = -0.35;
        dj_dy[idx_tb] = 0.15;
        let mut dj_du = vec![0.0_f64; sys.input_len()];
        dj_du[idx_ucmd] = 0.05;
        step_partials[k].dj_dy = dj_dy;
        step_partials[k].dj_du = dj_du;
        step_partials[k].dj_ds = vec![0.25, -0.15, 0.04];
    }
    let mut dj_db = vec![0.0_f64; sys.boundary_scalar_count()];
    dj_db[2] = 0.12;
    step_partials[80].dj_db = dj_db;

    let terminal_dj_ds = [1.8_f64, -1.2_f64, 0.35_f64];

    let gate = CancelGate::new();
    with_cx(&gate, |cx| {
        let init_cp = sys.checkpoint().expect("initial checkpoint");

        let full = sys
            .trajectory_adjoint(
                &map,
                dt,
                steps,
                &terminal_dj_ds,
                &step_partials,
                SensitivityConfig::default(),
                cx,
            )
            .expect("full-memory trajectory_adjoint");
        assert_eq!(full.peak_checkpoints, steps);
        assert_eq!(full.forward_recomputations, 0);
        assert_eq!(sys.steps(), 0);

        let rev = sys
            .trajectory_adjoint(
                &map,
                dt,
                steps,
                &terminal_dj_ds,
                &step_partials,
                SensitivityConfig::default().with_checkpoint_budget(max_snapshots),
                cx,
            )
            .expect("revolve binomial trajectory_adjoint");
        assert!(
            rev.peak_checkpoints <= max_snapshots,
            "peak {} exceeded max_snapshots {max_snapshots}",
            rev.peak_checkpoints
        );
        assert_eq!(rev.peak_checkpoints, max_snapshots);
        // For L=200, s=max_snapshots-1=7: r=4 (beta(7,4)=330 >= 200), optimum = 4*200 - beta(8,3) = 800 - 165 = 635.
        assert_eq!(rev.forward_recomputations, 635);
        assert_eq!(
            rev.forward_recomputations,
            expected_binomial_reevals(steps, max_snapshots)
        );
        assert_eq!(sys.steps(), 0);

        // Verify non-vacuous gradient signal (fail-closed against silent zeros).
        let g_init_norm = full
            .grad_initial_state
            .iter()
            .copied()
            .map(f64::abs)
            .fold(0.0_f64, f64::max);
        let g_bnd_norm = full
            .grad_boundary_total
            .iter()
            .copied()
            .map(f64::abs)
            .fold(0.0_f64, f64::max);
        assert!(
            g_init_norm > 1.0e-2,
            "non-vacuous grad_initial_state: {g_init_norm}"
        );
        assert!(
            g_bnd_norm > 1.0e-2,
            "non-vacuous grad_boundary_total: {g_bnd_norm}"
        );

        assert_adjoint_parity("T=200,max_snapshots=8", &full, &rev, 1.0e-13);

        // Initial accepted state restored bit-for-bit.
        assert_eq!(
            sys.state::<f64>(map.spring).expect("spring").to_bits(),
            init_cp
                .state::<f64>(map.spring)
                .expect("init spring")
                .to_bits()
        );
        assert_eq!(
            sys.state::<Motion>(map.mass)
                .expect("mass")
                .velocity_m_s
                .to_bits(),
            init_cp
                .state::<Motion>(map.mass)
                .expect("init mass")
                .velocity_m_s
                .to_bits()
        );
        assert_eq!(
            sys.state::<f64>(map.body).expect("body").to_bits(),
            init_cp.state::<f64>(map.body).expect("init body").to_bits()
        );
    });
}

#[test]
fn revolve_t100_max_snapshots_7_matches_fs_ad_binomial_optimum() {
    let steps = 100;
    let dt = 0.005;
    let max_snapshots = 7; // s = 6 parked + 1 live == 280 re-evals (pinned in fs-ad/src/revolve.rs).
    let (mut sys, map, _f_cmd, _c_b) = build_nonlinear_thermo_oscillator(0.15, -0.4, 308.0);
    let terminal_dj_ds = [1.0_f64, 0.5_f64, -0.2_f64];

    let gate = CancelGate::new();
    with_cx(&gate, |cx| {
        let full = sys
            .trajectory_adjoint(
                &map,
                dt,
                steps,
                &terminal_dj_ds,
                &[],
                SensitivityConfig::default(),
                cx,
            )
            .expect("full T=100");
        let rev = sys
            .trajectory_adjoint(
                &map,
                dt,
                steps,
                &terminal_dj_ds,
                &[],
                SensitivityConfig::default().with_checkpoint_budget(max_snapshots),
                cx,
            )
            .expect("revolve T=100");
        assert_eq!(rev.peak_checkpoints, max_snapshots);
        assert_eq!(rev.forward_recomputations, 280);
        assert_adjoint_parity("T=100,max_snapshots=7", &full, &rev, 1.0e-13);
    });
}

#[test]
#[allow(clippy::too_many_lines)]
fn revolve_budget_sweep_matches_full_and_passes_verify_gradient() {
    let steps = 24;
    let dt = 0.006;
    let (mut sys, map, f_cmd, _c_b) = build_nonlinear_thermo_oscillator(0.22, 0.55, 312.0);
    let mass_p = sys.port(map.mass, "p").expect("mass.p");
    let body_h = sys.port(map.body, "heat").expect("body.heat");
    let idx_v = sys.output_index(mass_p, 0).expect("idx_v");
    let idx_tb = sys.output_index(body_h, 0).expect("idx_tb");
    let idx_ucmd = sys.input_index(f_cmd, 0).expect("idx_ucmd");

    let mut step_partials = vec![TrajectoryStepPartials::default(); steps];
    let mut dj_dy = vec![0.0_f64; sys.output_len()];
    dj_dy[idx_v] = 0.9;
    dj_dy[idx_tb] = 0.2;
    let mut dj_du = vec![0.0_f64; sys.input_len()];
    dj_du[idx_ucmd] = 0.1;
    step_partials[11].dj_dy = dj_dy;
    step_partials[11].dj_du = dj_du;
    step_partials[17].dj_ds = vec![0.4, -0.3, 0.08];
    let terminal_dj_ds = [1.5_f64, -0.9_f64, 0.3_f64];

    let gate = CancelGate::new();
    with_cx(&gate, |cx| {
        let full = sys
            .trajectory_adjoint(
                &map,
                dt,
                steps,
                &terminal_dj_ds,
                &step_partials,
                SensitivityConfig::default(),
                cx,
            )
            .expect("full T=24");

        for max_snapshots in [2_usize, 3, 4, 6, 8, 23, 24, 32] {
            let rev = sys
                .trajectory_adjoint(
                    &map,
                    dt,
                    steps,
                    &terminal_dj_ds,
                    &step_partials,
                    SensitivityConfig::default().with_checkpoint_budget(max_snapshots),
                    cx,
                )
                .expect("revolve budget sweep");
            assert!(rev.peak_checkpoints <= max_snapshots.min(steps));
            assert_eq!(
                rev.forward_recomputations,
                expected_binomial_reevals(steps, max_snapshots),
                "max_snapshots={max_snapshots}"
            );
            assert_adjoint_parity("T=24 sweep", &full, &rev, 1.0e-13);
        }

        // Cross-check checkpointed gradient directly against central FD via fs_adjoint::verify_gradient.
        let rev4 = sys
            .trajectory_adjoint(
                &map,
                dt,
                steps,
                &terminal_dj_ds,
                &step_partials,
                SensitivityConfig::default().with_checkpoint_budget(4),
                cx,
            )
            .expect("revolve budget 4");
        let grad = vec![
            rev4.grad_initial_state[0],
            rev4.grad_initial_state[1],
            rev4.grad_initial_state[2],
            rev4.grad_boundary_total[2],
            rev4.grad_boundary_total[3],
        ];
        let eval_j = |q: &[f64]| -> f64 {
            let (mut se, me, fce, cbe) = build_nonlinear_thermo_oscillator(q[0], q[1], q[2]);
            se.set_boundary_bias(fce, 0, q[3]).expect("bias f");
            se.set_boundary_bias(cbe, 0, q[4]).expect("bias t");
            let mp = se.port(me.mass, "p").expect("mp");
            let bh = se.port(me.body, "heat").expect("bh");
            let mut total = 0.0_f64;
            with_cx(&CancelGate::new(), |cx2| {
                for k in 0..steps {
                    if k == 17 {
                        let mut xk = [0.0_f64; 3];
                        me.read(&se, &mut xk).expect("read xk");
                        total += 0.4 * xk[0] - 0.3 * xk[1] + 0.08 * xk[2];
                    }
                    se.step(dt, cx2).expect("step");
                    if k == 11 {
                        total += 0.9 * se.last_output(mp)[0]
                            + 0.2 * se.last_output(bh)[0]
                            + 0.1 * se.last_input(fce)[0];
                    }
                }
            });
            let mut xf = [0.0_f64; 3];
            me.read(&se, &mut xf).expect("read xf");
            total + 1.5 * xf[0] - 0.9 * xf[1] + 0.3 * xf[2]
        };
        let dirs = vec![
            vec![1.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.0, 1.0, 0.0],
            vec![0.0, 0.0, 0.0, 0.0, 1.0],
            vec![0.5, -0.7, 0.3, 0.6, -0.4],
        ];
        let verdict = verify_gradient(
            &eval_j,
            &[0.22, 0.55, 312.0, 0.0, 0.0],
            &grad,
            &dirs,
            1.0e-5,
            1.0e-5,
        );
        assert!(
            verdict.pass,
            "revolve trajectory_adjoint failed verify_gradient: {verdict:?}"
        );
        assert_eq!(verdict.informative_directions, dirs.len());
    });
}

#[test]
fn revolve_single_step_invalid_budgets_and_cancellation() {
    let dt = 0.005;
    let (mut sys, map, _f_cmd, _c_b) = build_nonlinear_thermo_oscillator(0.1, 0.2, 305.0);
    let term = [1.0_f64, -0.5_f64, 0.25_f64];

    let gate = CancelGate::new();
    with_cx(&gate, |cx| {
        // Single step with max_snapshots = 1 is valid (only root snapshot needed).
        let full1 = sys
            .trajectory_adjoint(&map, dt, 1, &term, &[], SensitivityConfig::default(), cx)
            .expect("full 1-step");
        let rev1 = sys
            .trajectory_adjoint(
                &map,
                dt,
                1,
                &term,
                &[],
                SensitivityConfig::default().with_checkpoint_budget(1),
                cx,
            )
            .expect("revolve 1-step budget 1");
        assert_eq!(rev1.peak_checkpoints, 1);
        assert_eq!(rev1.forward_recomputations, 0);
        assert_adjoint_parity("T=1,max_snapshots=1", &full1, &rev1, 1.0e-15);

        // max_snapshots = 0 refused.
        let err0 = sys
            .trajectory_adjoint(
                &map,
                dt,
                4,
                &term,
                &[],
                SensitivityConfig::default().with_checkpoint_budget(0),
                cx,
            )
            .expect_err("budget 0 must fail");
        assert!(matches!(err0, AnalysisError::Invalid { .. }));
        assert_eq!(sys.steps(), 0);

        // max_snapshots = 1 with steps > 1 refused (need root + active step).
        let err1 = sys
            .trajectory_adjoint(
                &map,
                dt,
                5,
                &term,
                &[],
                SensitivityConfig::default().with_checkpoint_budget(1),
                cx,
            )
            .expect_err("budget 1 for 5 steps must fail");
        assert!(matches!(err1, AnalysisError::Invalid { .. }));
        assert_eq!(sys.steps(), 0);
    });

    // Pre-cancelled gate returns AnalysisError::Cancelled without mutating state.
    let cancelled_gate = CancelGate::new();
    cancelled_gate.request();
    with_cx(&cancelled_gate, |cx| {
        let err_c = sys
            .trajectory_adjoint(
                &map,
                dt,
                10,
                &term,
                &[],
                SensitivityConfig::default().with_checkpoint_budget(4),
                cx,
            )
            .expect_err("cancelled must fail");
        assert!(matches!(err_c, AnalysisError::Cancelled));
        assert_eq!(sys.steps(), 0);
    });
}
