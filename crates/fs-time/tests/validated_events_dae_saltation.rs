//! End-to-end no-mock verification for `frankensim-ext-time-validated-step-ow2o`:
//! 1. True-flow tube containment vs high-precision RK45 reference on stiff & nonstiff ODEs
//!    plus defect-plus-Lipschitz Gronwall a-posteriori enclosure.
//! 2. Constrained DAE consistent initialization (Index-1 & Index-2), manifold-residual tubes,
//!    and adversarial injected-drift detection (fail-closed refusal).
//! 3. Multi-guard certified event accounting: Krawczyk isolation of unique crossings,
//!    grazing/even-multiplicity tangency classification, simultaneous overlapping guards,
//!    nonsmooth contact lane refusal, R5 RK45 `EstimatedFallback` lane transition + PO-4 logs,
//!    and L1 `fs-ad::saltation` schedule bridge + reverse-sweep vs central FD.

use fs_ad::saltation::{
    EventTransitionKind, HybridAdjointCallbacks, ResetTimeConvention, SaltationError,
    reverse_hybrid_sweep,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ivl::Interval;
use fs_time::{
    AdaptiveState, CertifiedEventError, CertifiedGuard, ClassifiedEventWindow, DaeIndex,
    DaeRegularityAssumptions, DaeValidatedError, DynamicsSmoothnessClass, EnclosureMethod,
    EventCaptureAuthority, GuardBounds, GuardOptions, IsolatedEventDerivatives, PiController,
    Rk45FallbackConfig, StepAuthorityClass, TrajectoryOptions, ValidatedDaeTrajectory,
    ValidatedOptions, build_hybrid_adjoint_schedule, certify_dae_consistent_init,
    defect_lipschitz_step, ensure_smooth_ode_admissible, integrate_certified_with_fallback,
    rk45_adaptive, scan_guards_certified, validated_dae_step, validated_trajectory,
};

fn with_cx<R>(cancelled: bool, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    if cancelled {
        gate.request();
    }
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 9,
                kernel_id: 1,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

#[test]
fn true_flow_tubes_enclose_stiff_and_nonstiff_reference_plus_defect_lipschitz() {
    with_cx(false, |cx| {
        // 1. Nonstiff harmonic oscillator x' = v, v' = -omega^2 x on [0, 1.0].
        let omega = 2.0_f64;
        let omega2 = Interval::point(omega * omega);
        let init = [Interval::point(1.0), Interval::point(0.0)];
        let traj_opts = TrajectoryOptions {
            initial_step: 0.05,
            min_step: 1.0e-5,
            ..TrajectoryOptions::default()
        };
        let tube = validated_trajectory(
            cx,
            0.0,
            1.0,
            &init,
            &mut |_t, x, out, _cx| {
                out[0] = x[1];
                out[1] = Interval::point(0.0) - omega2 * x[0];
                Ok(())
            },
            &traj_opts,
        )
        .expect("harmonic oscillator true-flow tube");

        // Compare against high-precision RK45 reference at every step endpoint (falsifier oracle).
        let mut ref_state = AdaptiveState::new(0.0, &[1.0, 0.0], 1.0e-4);
        let pi = PiController::default();
        for step in tube.steps() {
            let t_end = step.interval()[1];
            rk45_adaptive(
                &mut ref_state,
                &|_t, u, du| {
                    du[0] = u[1];
                    du[1] = -(omega * omega) * u[0];
                },
                t_end,
                1.0e-12,
                1.0e-13,
                &pi,
                100_000,
            );
            assert!(
                step.endpoint()[0].contains(ref_state.u[0]),
                "tube x missed RK45 reference at t={t_end}: {:?} vs {}",
                step.endpoint()[0],
                ref_state.u[0]
            );
            assert!(
                step.endpoint()[1].contains(ref_state.u[1]),
                "tube v missed RK45 reference at t={t_end}: {:?} vs {}",
                step.endpoint()[1],
                ref_state.u[1]
            );
        }

        // 2. Stiff decay y' = -50 * (y - cos(t)) on [0, 0.2] (small steps adaptively subdivided).
        let lambda_stiff = Interval::point(50.0);
        let stiff_opts = TrajectoryOptions {
            initial_step: 0.02,
            min_step: 1.0e-5,
            max_steps: 2_000,
            ..TrajectoryOptions::default()
        };
        let stiff_tube = validated_trajectory(
            cx,
            0.0,
            0.2,
            &[Interval::point(2.0)],
            &mut |t, y, out, _cx| {
                // On [0, 0.2], cos(t) is strictly decreasing from cos(lo) to cos(hi).
                let c_lo = fs_math::det::cos(t.hi());
                let c_hi = fs_math::det::cos(t.lo());
                let cos_t = Interval::new(c_lo - 1.0e-14, c_hi + 1.0e-14);
                out[0] = Interval::point(0.0) - lambda_stiff * (y[0] - cos_t);
                Ok(())
            },
            &stiff_opts,
        )
        .expect("stiff decay validated tube");
        let mut stiff_ref = AdaptiveState::new(0.0, &[2.0], 1.0e-5);
        rk45_adaptive(
            &mut stiff_ref,
            &|t, u, du| {
                du[0] = -50.0 * (u[0] - fs_math::det::cos(t));
            },
            0.2,
            1.0e-12,
            1.0e-13,
            &pi,
            100_000,
        );
        assert!(
            stiff_tube.endpoint()[0].contains(stiff_ref.u[0]),
            "stiff tube missed RK45 ref: {:?} vs {}",
            stiff_tube.endpoint()[0],
            stiff_ref.u[0]
        );

        // 3. Defect-plus-Lipschitz a-posteriori Gronwall tube for y' = -y, y(0) = 1 on [0, 0.1]
        //    using linear approximation y_hat(t) = 1 - t (defect |y_hat' + y_hat| = |t| <= 0.1, L = 1).
        let dl = defect_lipschitz_step(
            cx,
            0.0,
            0.1,
            &[Interval::point(1.0)],
            &[Interval::point(1.0)],
            &[Interval::new(0.9, 1.0)],
            &[Interval::point(0.9)],
            0.1,
            1.0,
            &ValidatedOptions::default(),
        )
        .expect("defect+Lipschitz enclosure");
        let exact_end = (-0.1_f64).exp();
        assert!(
            dl.endpoint[0].contains(exact_end),
            "defect+Lipschitz endpoint {:?} must contain exp(-0.1) = {exact_end}",
            dl.endpoint[0]
        );
        assert!(dl.gronwall_radius > 0.01 && dl.gronwall_radius < 0.012);
    });
}

#[test]
fn dae_consistent_init_manifold_tubes_and_injected_drift_detection() {
    with_cx(false, |cx| {
        // Index-1 semi-explicit DAE:
        //   x' = -z,   0 = g(x, z) = z - x  (exact solution x(t) = z(t) = x0 * exp(-t)).
        let assumptions = DaeRegularityAssumptions {
            index: DaeIndex::Index1,
            algebraic_jacobian_nonsingular_assumed: true,
            max_init_residual: 1.0e-9,
            max_manifold_residual: 0.05,
            assumption_note: "dg/dz = 1 != 0 globally",
        };
        let x0 = [Interval::point(1.0)];
        let z0 = [Interval::point(1.0)];
        let init_rcpt = certify_dae_consistent_init(
            cx,
            0.0,
            &x0,
            &z0,
            1,
            |_t, x, z, out, _cx| {
                out[0] = z[0] - x[0];
                Ok(())
            },
            None,
            None::<fn(Interval, &[Interval], &[Interval], &mut [Interval], &Cx<'_>) -> Result<(), &'static str>>,
            &assumptions,
        )
        .expect("consistent Index-1 initialization certifies");
        assert!(init_rcpt.max_abs_residual <= 1.0e-15);

        // Inconsistent initial algebraic state z0 = 1.1 -> MUST refuse fail-closed!
        let bad_init = certify_dae_consistent_init(
            cx,
            0.0,
            &x0,
            &[Interval::point(1.1)],
            1,
            |_t, x, z, out, _cx| {
                out[0] = z[0] - x[0];
                Ok(())
            },
            None,
            None::<fn(Interval, &[Interval], &[Interval], &mut [Interval], &Cx<'_>) -> Result<(), &'static str>>,
            &assumptions,
        )
        .expect_err("inconsistent init must fail closed");
        assert!(matches!(
            bad_init,
            DaeValidatedError::InconsistentInitialization {
                constraint_index: 0,
                is_hidden_constraint: false,
                ..
            }
        ));

        // Index-2 DAE without hidden-constraint check MUST refuse!
        let idx2_assumptions = DaeRegularityAssumptions {
            index: DaeIndex::Index2,
            ..assumptions.clone()
        };
        let missing_hidden = certify_dae_consistent_init(
            cx,
            0.0,
            &x0,
            &z0,
            1,
            |_t, x, z, out, _cx| {
                out[0] = z[0] - x[0];
                Ok(())
            },
            None,
            None::<fn(Interval, &[Interval], &[Interval], &mut [Interval], &Cx<'_>) -> Result<(), &'static str>>,
            &idx2_assumptions,
        )
        .expect_err("Index-2 init without hidden constraint check must refuse");
        assert!(matches!(
            missing_hidden,
            DaeValidatedError::MissingHiddenConstraintCheck {
                index: DaeIndex::Index2
            }
        ));

        // Honest DAE step with algebraic enclosure Z = [0.98, 1.0] over [0, 0.02].
        let step_opts = ValidatedOptions::default();
        let step = validated_dae_step(
            cx,
            0.0,
            0.02,
            &x0,
            &[Interval::new(0.98, 1.0)],
            1,
            |_t, _x, z, out, _cx| {
                out[0] = Interval::point(0.0) - z[0];
                Ok(())
            },
            |_t, x, z, out, _cx| {
                out[0] = z[0] - x[0];
                Ok(())
            },
            &step_opts,
            &assumptions,
        )
        .expect("honest DAE step stays within manifold tolerance");
        assert!(step.max_abs_manifold_residual <= assumptions.max_manifold_residual);
        assert!(step.differential.endpoint()[0].contains((-0.02_f64).exp()));

        let traj = ValidatedDaeTrajectory::from_parts(init_rcpt.clone(), vec![step.clone()]).expect("compose DAE");
        assert_eq!(traj.interval(), [0.0, 0.02]);

        // Tampered init residual exceeding declared limit MUST be rejected by from_parts.
        let mut bad_init = init_rcpt;
        bad_init.max_abs_residual = assumptions.max_init_residual * 2.0 + 1.0;
        assert!(matches!(
            ValidatedDaeTrajectory::from_parts(bad_init, vec![step]),
            Err(DaeValidatedError::InvalidParameter {
                field: "init.max_abs_residual",
                ..
            })
        ));

        // Adversarial injected drift: shift algebraic box by +0.2 -> MUST be caught & refused!
        let drifted = validated_dae_step(
            cx,
            0.0,
            0.02,
            &x0,
            &[Interval::new(1.18, 1.2)],
            1,
            |_t, _x, z, out, _cx| {
                out[0] = Interval::point(0.0) - z[0];
                Ok(())
            },
            |_t, x, z, out, _cx| {
                out[0] = z[0] - x[0];
                Ok(())
            },
            &step_opts,
            &assumptions,
        )
        .expect_err("injected manifold drift must be caught");
        assert!(matches!(
            drifted,
            DaeValidatedError::ManifoldDriftExceeded {
                constraint_index: 0,
                observed_max_abs,
                ..
            } if observed_max_abs > 0.15
        ));
    });
}

#[test]
fn certified_events_krawczyk_grazing_simultaneous_fallback_and_saltation_bridge() {
    with_cx(false, |cx| {
        // 1. Nonsmooth contact/complementarity dynamics MUST be refused from smooth ODE lane.
        assert!(matches!(
            ensure_smooth_ode_admissible(DynamicsSmoothnessClass::NonsmoothComplementarityInclusion),
            Err(CertifiedEventError::NonsmoothLaneRequired { .. })
        ));

        // 2. Ballistic motion y' = v, v' = -g with y(0) = 1.0, v(0) = 2.0, g = 4.0:
        //    Exact trajectory: y(t) = 1 + 2t - 2t^2 = 1.5 - 2(t - 0.5)^2, v(t) = 2 - 4t.
        //    - Guard 1 (transverse isolated crossing): g1(x) = y - 1.25 = 0 has simple roots at
        //      t = 0.5 - sqrt(0.125) ≈ 0.1464466 (rising) and t = 0.5 + sqrt(0.125) ≈ 0.8535534 (falling).
        //    - Guard 2 (grazing tangency at apex t = 0.5): g2(x) = y - 1.5 <= 0, g2(0.5) = 0, g2'(0.5) = v(0.5) = 0!
        let g = Interval::point(4.0);
        let traj_opts = TrajectoryOptions {
            initial_step: 0.004,
            min_step: 1.0e-5,
            ..TrajectoryOptions::default()
        };
        let tube = validated_trajectory(
            cx,
            0.0,
            1.0,
            &[Interval::point(1.0), Interval::point(2.0)],
            &mut |_t, x, out, _cx| {
                out[0] = x[1];
                out[1] = Interval::point(0.0) - g;
                Ok(())
            },
            &traj_opts,
        )
        .expect("ballistic tube");

        let guard_opts = GuardOptions {
            min_width: 1.0 / 256.0,
            ..GuardOptions::default()
        };
        let mut g1_fn = |_t: Interval, x: &[Interval], _cx: &Cx<'_>| {
            Ok(GuardBounds::with_derivative(
                x[0] - Interval::point(1.25),
                x[1],
            ))
        };
        let mut g2_fn = |_t: Interval, x: &[Interval], _cx: &Cx<'_>| {
            Ok(GuardBounds::with_derivative(
                x[0] - Interval::point(1.5),
                x[1],
            ))
        };
        let mut guards = [
            CertifiedGuard {
                id: 1,
                name: "transverse_height_1_25",
                eval: &mut g1_fn,
            },
            CertifiedGuard {
                id: 2,
                name: "apex_grazing_1_5",
                eval: &mut g2_fn,
            },
        ];
        let report = scan_guards_certified(cx, &tube, &mut guards, &guard_opts, 1.0e-3)
            .expect("multi-guard certified scan");
        assert!(!report.no_events_proved);

        let isolated: Vec<_> = report
            .windows
            .iter()
            .filter(|w| matches!(w, ClassifiedEventWindow::IsolatedUniqueCrossing { guard_id: 1, .. }))
            .collect();
        let grazing: Vec<_> = report
            .windows
            .iter()
            .filter(|w| matches!(w, ClassifiedEventWindow::GrazingOrHigherMultiplicity { guard_id: 2, .. }))
            .collect();
        assert_eq!(isolated.len(), 2, "expected 2 isolated transverse crossings for g1: {:?}", report.windows);
        assert!(
            !grazing.is_empty(),
            "apex tangency g2 MUST be classified GrazingOrHigherMultiplicity, got {:?}",
            report.windows
        );
        // Verify certified brackets strictly enclose the exact roots!
        let r1 = 0.5 - 0.125_f64.sqrt();
        let r2 = 0.5 + 0.125_f64.sqrt();
        let t_first = isolated[0].time_interval();
        let t_second = isolated[1].time_interval();
        assert!(t_first[0] <= r1 && r1 <= t_first[1], "first root {r1} not in {t_first:?}");
        assert!(t_second[0] <= r2 && r2 <= t_second[1], "second root {r2} not in {t_second:?}");
        assert!(
            t_first[1] - t_first[0] < 0.02 && t_second[1] - t_second[0] < 0.02,
            "ballistic crossing brackets should stay tight: {t_first:?}, {t_second:?}"
        );

        // Verify Krawczyk self-mapping tightening shrinks a single-step linear root well below min_width!
        let lin_tube = validated_trajectory(
            cx,
            0.0,
            1.0,
            &[Interval::point(0.0)],
            &mut |_t, _x, out, _cx| {
                out[0] = Interval::point(1.0);
                Ok(())
            },
            &TrajectoryOptions {
                initial_step: 1.0,
                ..TrajectoryOptions::default()
            },
        )
        .expect("linear tube");
        let mut g_lin = |_t: Interval, x: &[Interval], _cx: &Cx<'_>| {
            Ok(GuardBounds::with_derivative(
                x[0] - Interval::point(1.0 / 3.0),
                Interval::point(1.0),
            ))
        };
        let mut lin_guards = [CertifiedGuard {
            id: 77,
            name: "exact_third",
            eval: &mut g_lin,
        }];
        let lin_report = scan_guards_certified(
            cx,
            &lin_tube,
            &mut lin_guards,
            &GuardOptions {
                min_width: 1.0 / 64.0,
                ..GuardOptions::default()
            },
            1.0e-6,
        )
        .expect("linear Krawczyk scan");
        assert_eq!(lin_report.windows.len(), 1);
        match &lin_report.windows[0] {
            ClassifiedEventWindow::IsolatedUniqueCrossing {
                time_interval,
                krawczyk_certified,
                ..
            } => {
                assert!(*krawczyk_certified, "1D interval Krawczyk must certify strict inclusion");
                assert!(time_interval[0] <= 1.0 / 3.0 && 1.0 / 3.0 <= time_interval[1]);
                assert!(
                    time_interval[1] - time_interval[0] < 1.0e-12,
                    "Krawczyk should tighten exact linear guard to machine precision: {time_interval:?}"
                );
            }
            other => panic!("expected IsolatedUniqueCrossing, got {other:?}"),
        }

        // 3. Bridge into L1 fs-ad::saltation schedule: presence of grazing g2 MUST refuse smooth sweep!
        let sched_with_grazing = build_hybrid_adjoint_schedule(
            &tube,
            &report.windows,
            1,
            1.0e-3,
            |_gid, t_ev, _x| {
                let v = 2.0 - 4.0 * t_ev;
                Ok(IsolatedEventDerivatives {
                    convention: ResetTimeConvention::Continuing,
                    f_minus: vec![v, -4.0],
                    f_plus: vec![v, -4.0],
                    guard_x: vec![1.0, 0.0],
                    guard_t: 0.0,
                    guard_p: vec![0.0],
                    reset_t: vec![0.0, 0.0],
                })
            },
        )
        .expect("bridge builds schedule with explicit non-smooth grazing record");
        assert!(!sched_with_grazing.all_events_smooth());
        struct DummyCb;
        impl HybridAdjointCallbacks for DummyCb {
            fn smooth_step_vjp(&mut self, _: usize, l: &[f64], o: &mut [f64], gp: &mut [f64]) -> Result<(), String> {
                o.copy_from_slice(l);
                gp.fill(0.0);
                Ok(())
            }
            fn reset_vjp(&mut self, _: u64, lp: &[f64], mx: &mut [f64], mp: &mut [f64]) -> Result<(), String> {
                mx.copy_from_slice(lp);
                mp.fill(0.0);
                Ok(())
            }
        }
        assert!(matches!(
            reverse_hybrid_sweep(&sched_with_grazing, &[1.0, 0.0], &mut DummyCb, || false),
            Err(SaltationError::NoClaimGeneralizedRequired {
                kind: EventTransitionKind::Grazing,
                ..
            })
        ));

        // 4. Simultaneous guards: gA = y - 1.25 and gB = t - r1 cross at the exact same instant!
        let mut ga_fn = |_t: Interval, x: &[Interval], _cx: &Cx<'_>| {
            Ok(GuardBounds::with_derivative(
                x[0] - Interval::point(1.25),
                x[1],
            ))
        };
        let mut gb_fn = |t: Interval, _x: &[Interval], _cx: &Cx<'_>| {
            Ok(GuardBounds::with_derivative(
                t - Interval::point(r1),
                Interval::point(1.0),
            ))
        };
        let mut sim_guards = [
            CertifiedGuard {
                id: 10,
                name: "height_1_25",
                eval: &mut ga_fn,
            },
            CertifiedGuard {
                id: 20,
                name: "clock_at_r1",
                eval: &mut gb_fn,
            },
        ];
        let sim_report = scan_guards_certified(cx, &tube, &mut sim_guards, &guard_opts, 1.0e-3)
            .expect("simultaneous scan");
        assert!(
            sim_report.windows.iter().any(|w| matches!(
                w,
                ClassifiedEventWindow::SimultaneousOrOverlapping { guard_ids, .. }
                    if guard_ids == &vec![10, 20]
            )),
            "simultaneous crossing of guards 10 & 20 must merge into SimultaneousOrOverlapping: {:?}",
            sim_report.windows
        );

        // 5. Risk Card R5 fallback test: force tiny max_steps so validated Picard cannot reach
        //    t_end=1.0 -> transitions explicitly to RK45 EstimatedFallback (NEVER Verified) + PO-4 log!
        let tight_traj = TrajectoryOptions {
            initial_step: 0.05,
            min_step: 1.0e-4,
            max_steps: 2, // stops at t = 0.1 < 1.0!
            ..TrajectoryOptions::default()
        };
        let mut g_fb = |_t: Interval, x: &[Interval], _cx: &Cx<'_>| {
            Ok(GuardBounds::with_derivative(
                x[0] - Interval::point(1.25),
                x[1],
            ))
        };
        let mut fb_guards = [CertifiedGuard {
            id: 1,
            name: "g1",
            eval: &mut g_fb,
        }];
        let cert_fb = integrate_certified_with_fallback(
            cx,
            DynamicsSmoothnessClass::SmoothOde,
            0.0,
            1.0,
            &[Interval::point(1.0), Interval::point(2.0)],
            |_t, x, out, _cx| {
                out[0] = x[1];
                out[1] = Interval::point(0.0) - g;
                Ok(())
            },
            &|_t, u, du| {
                du[0] = u[1];
                du[1] = -4.0;
            },
            &mut fb_guards,
            &tight_traj,
            &guard_opts,
            1.0e-3,
            Some(&Rk45FallbackConfig::default()),
        )
        .expect("R5 fallback succeeds with explicit EstimatedFallback authority");
        match &cert_fb.authority {
            EventCaptureAuthority::EstimatedFallback {
                validated_prefix_end,
                rk45_accepted_steps,
                fallback_endpoint,
                ..
            } => {
                assert!((*validated_prefix_end - 0.1).abs() < 1.0e-12);
                assert!(*rk45_accepted_steps > 0);
                // Exact y(1.0) = 1 + 2 - 2 = 1.0, v(1.0) = 2 - 4 = -2.0.
                assert!((fallback_endpoint[0] - 1.0).abs() < 1.0e-7);
                assert!((fallback_endpoint[1] - (-2.0)).abs() < 1.0e-7);
            }
            other => panic!("expected EstimatedFallback, got {other:?}"),
        }
        assert!(cert_fb.step_logs.len() == 3);
        assert_eq!(cert_fb.step_logs[0].method, EnclosureMethod::IntervalPicard);
        assert_eq!(cert_fb.step_logs[0].authority, StepAuthorityClass::VerifiedTrueFlow);
        assert_eq!(cert_fb.step_logs[2].method, EnclosureMethod::Rk45EstimatedFallback);
        assert_eq!(cert_fb.step_logs[2].authority, StepAuthorityClass::EstimatedFallback);

        // 6. Full Verified event-capture certificate when budgets cover [0, 1.0] cleanly!
        let mut g_ver = |_t: Interval, x: &[Interval], _cx: &Cx<'_>| {
            Ok(GuardBounds::with_derivative(
                x[0] - Interval::point(1.25),
                x[1],
            ))
        };
        let mut ver_guards = [CertifiedGuard {
            id: 1,
            name: "g1",
            eval: &mut g_ver,
        }];
        let cert_ok = integrate_certified_with_fallback(
            cx,
            DynamicsSmoothnessClass::SmoothOde,
            0.0,
            1.0,
            &[Interval::point(1.0), Interval::point(2.0)],
            |_t, x, out, _cx| {
                out[0] = x[1];
                out[1] = Interval::point(0.0) - g;
                Ok(())
            },
            &|_t, u, du| {
                du[0] = u[1];
                du[1] = -4.0;
            },
            &mut ver_guards,
            &traj_opts,
            &guard_opts,
            1.0e-3,
            Some(&Rk45FallbackConfig::default()),
        )
        .expect("full validated run returns Verified authority");
        assert_eq!(cert_ok.authority, EventCaptureAuthority::Verified);
        assert!(cert_ok.guard_report.is_some());
        assert_eq!(cert_ok.step_logs.len(), cert_ok.validated_tube.as_ref().unwrap().steps().len());
    });

    // 7. Cancellation boundary: cancelled Cx refuses immediately with Cancelled.
    with_cx(true, |cancelled_cx| {
        let mut g_c = |_t: Interval, x: &[Interval], _cx: &Cx<'_>| Ok(GuardBounds::value(x[0]));
        let mut gs = [CertifiedGuard {
            id: 1,
            name: "g",
            eval: &mut g_c,
        }];
        let err = integrate_certified_with_fallback(
            cancelled_cx,
            DynamicsSmoothnessClass::SmoothOde,
            0.0,
            1.0,
            &[Interval::point(1.0)],
            |_t, x, out, _cx| {
                out[0] = x[0];
                Ok(())
            },
            &|_t, u, du| du[0] = u[0],
            &mut gs,
            &TrajectoryOptions::default(),
            &GuardOptions::default(),
            1.0e-3,
            Some(&Rk45FallbackConfig::default()),
        )
        .expect_err("cancelled Cx must fail closed");
        assert!(matches!(err, CertifiedEventError::Cancelled));
    });

    // 8. RK45 fallback hitting StepLimit (unable to reach end) and invalid inputs MUST fail closed!
    with_cx(false, |cx| {
        let mut g_dummy = |_t: Interval, x: &[Interval], _cx: &Cx<'_>| {
            Ok(GuardBounds::with_derivative(x[0] - Interval::point(0.5), x[1]))
        };
        let mut gs = [CertifiedGuard {
            id: 1,
            name: "g",
            eval: &mut g_dummy,
        }];
        let err_time = integrate_certified_with_fallback(
            cx,
            DynamicsSmoothnessClass::SmoothOde,
            1.0,
            0.0, // invalid reversed horizon!
            &[Interval::point(1.0), Interval::point(0.0)],
            |_t, x, out, _cx| {
                out[0] = x[1];
                out[1] = Interval::point(-4.0);
                Ok(())
            },
            &|_t, u, du| {
                du[0] = u[1];
                du[1] = -4.0;
            },
            &mut gs,
            &TrajectoryOptions::default(),
            &GuardOptions::default(),
            1.0e-3,
            Some(&Rk45FallbackConfig::default()),
        )
        .expect_err("invalid reversed horizon must surface Validated error, not fallback");
        assert!(matches!(err_time, CertifiedEventError::Validated(_)));

        let err_step_limit = integrate_certified_with_fallback(
            cx,
            DynamicsSmoothnessClass::SmoothOde,
            0.0,
            10.0,
            &[Interval::point(1.0), Interval::point(2.0)],
            |_t, x, out, _cx| {
                out[0] = x[1];
                out[1] = Interval::point(-4.0);
                Ok(())
            },
            &|_t, u, du| {
                du[0] = u[1];
                du[1] = -4.0;
            },
            &mut gs,
            &TrajectoryOptions {
                initial_step: 0.05,
                max_steps: 1,
                ..TrajectoryOptions::default()
            },
            &GuardOptions::default(),
            1.0e-3,
            Some(&Rk45FallbackConfig {
                initial_step: 1.0e-3,
                rtol: 1.0e-9,
                atol: 1.0e-12,
                max_steps: 1, // cannot cover [0.05, 10.0] in 1 step!
            }),
        )
        .expect_err("incomplete RK45 StepLimit must fail closed with FallbackFailed");
        assert!(matches!(err_step_limit, CertifiedEventError::FallbackFailed { .. }));
    });
}
