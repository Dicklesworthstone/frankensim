//! Canonical Phase E2 release gate for `e2.validated_step_events`
//! (bead `frankensim-ext-time-validated-step-ow2o`).
//!
//! Exercises the real production `fs_time::validated::{trajectory, certified, dae}`
//! and L1 `fs_ad::saltation` pipelines with zero mocks:
//! 1. True-flow validated Picard tube enclosing an independent high-precision
//!    RK45 reference at every step endpoint + Gronwall `defect_lipschitz_step`
//!    a-posteriori enclosure containing exact `exp(-0.1)`.
//! 2. Multi-guard certified event accounting: Krawczyk self-mapping contraction
//!    to `< 1e-12` width on an exact linear root, 2 isolated transverse roots +
//!    apex grazing classification, and simultaneous overlapping guard merging.
//! 3. Index-1 DAE consistent initialization + manifold-residual certified step +
//!    R5 RK45 `EstimatedFallback` transition with PO-4 per-step authority logs.
//! 4. Bitwise deterministic replay across independent runs and 4/4 hostile-twin
//!    refusals (nonsmooth inclusion refusal, Index-2 missing hidden constraint /
//!    injected DAE drift, grazing saltation smooth-sweep refusal, cancellation).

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
                seed: 0,
                kernel_id: 201,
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
fn e2_validated_step_events_end_to_end_gate() {
    let (tube_steps, krawczyk_width, dae_res, fb_err, replay_exact, hostile_refused) =
        with_cx(false, |cx| {
            // 1. True-flow validated tube on harmonic oscillator vs independent RK45 reference.
            let omega = 2.0_f64;
            let omega2 = Interval::point(omega * omega);
            let init = [Interval::point(1.0), Interval::point(0.0)];
            let traj_opts = TrajectoryOptions {
                initial_step: 0.05,
                min_step: 1.0e-5,
                ..TrajectoryOptions::default()
            };
            let run_tube = || {
                validated_trajectory(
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
                .expect("harmonic validated tube")
            };
            let tube1 = run_tube();
            let tube2 = run_tube();
            assert_eq!(tube1.steps().len(), tube2.steps().len());
            let mut replay_exact = true;
            for (s1, s2) in tube1.steps().iter().zip(tube2.steps().iter()) {
                if s1.interval() != s2.interval()
                    || s1.endpoint()[0].lo().to_bits() != s2.endpoint()[0].lo().to_bits()
                    || s1.endpoint()[0].hi().to_bits() != s2.endpoint()[0].hi().to_bits()
                    || s1.endpoint()[1].lo().to_bits() != s2.endpoint()[1].lo().to_bits()
                    || s1.endpoint()[1].hi().to_bits() != s2.endpoint()[1].hi().to_bits()
                {
                    replay_exact = false;
                }
            }
            assert!(replay_exact, "validated tube replay must be bitwise identical");

            let mut ref_state = AdaptiveState::new(0.0, &[1.0, 0.0], 1.0e-4);
            let pi = PiController::default();
            for step in tube1.steps() {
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
                assert!(step.endpoint()[0].contains(ref_state.u[0]));
                assert!(step.endpoint()[1].contains(ref_state.u[1]));
            }

            // Defect + Lipschitz Gronwall enclosure check against exact exp(-0.1).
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
            .expect("defect+Lipschitz Gronwall tube");
            assert!(dl.endpoint[0].contains(fs_math::det::exp(-0.1)));

            // 2. Krawczyk self-mapping root contraction (< 1e-12) + ballistic multi-guard scan.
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
            .expect("Krawczyk linear scan");
            let krawczyk_width = match &lin_report.windows[0] {
                ClassifiedEventWindow::IsolatedUniqueCrossing {
                    time_interval,
                    krawczyk_certified,
                    ..
                } => {
                    assert!(*krawczyk_certified);
                    assert!(time_interval[0] <= 1.0 / 3.0 && 1.0 / 3.0 <= time_interval[1]);
                    time_interval[1] - time_interval[0]
                }
                other => panic!("expected IsolatedUniqueCrossing, got {other:?}"),
            };
            assert!(krawczyk_width < 1.0e-12);

            // Ballistic trajectory: isolated transverse roots + apex grazing + simultaneous merge.
            let g_acc = Interval::point(4.0);
            let ball_tube = validated_trajectory(
                cx,
                0.0,
                1.0,
                &[Interval::point(1.0), Interval::point(2.0)],
                &mut |_t, x, out, _cx| {
                    out[0] = x[1];
                    out[1] = Interval::point(0.0) - g_acc;
                    Ok(())
                },
                &TrajectoryOptions {
                    initial_step: 0.004,
                    min_step: 1.0e-5,
                    ..TrajectoryOptions::default()
                },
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
                    name: "transverse_1_25",
                    eval: &mut g1_fn,
                },
                CertifiedGuard {
                    id: 2,
                    name: "apex_grazing_1_5",
                    eval: &mut g2_fn,
                },
            ];
            let ball_report = scan_guards_certified(cx, &ball_tube, &mut guards, &guard_opts, 1.0e-3)
                .expect("ballistic multi-guard scan");
            assert_eq!(
                ball_report
                    .windows
                    .iter()
                    .filter(|w| matches!(w, ClassifiedEventWindow::IsolatedUniqueCrossing { guard_id: 1, .. }))
                    .count(),
                2
            );
            assert!(
                ball_report
                    .windows
                    .iter()
                    .any(|w| matches!(w, ClassifiedEventWindow::GrazingOrHigherMultiplicity { guard_id: 2, .. }))
            );

            // Simultaneous crossing merge check at r1 = 0.5 - sqrt(0.125).
            let r1 = 0.5 - fs_math::det::sqrt(0.125);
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
                    name: "clock_r1",
                    eval: &mut gb_fn,
                },
            ];
            let sim_report = scan_guards_certified(cx, &ball_tube, &mut sim_guards, &guard_opts, 1.0e-3)
                .expect("simultaneous scan");
            assert!(sim_report.windows.iter().any(|w| matches!(
                w,
                ClassifiedEventWindow::SimultaneousOrOverlapping { guard_ids, .. }
                    if guard_ids == &vec![10, 20]
            )));

            // 3. Index-1 DAE consistent initialization + certified step + R5 RK45 EstimatedFallback.
            let dae_assumptions = DaeRegularityAssumptions {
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
                &dae_assumptions,
            )
            .expect("consistent Index-1 init");
            let dae_step = validated_dae_step(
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
                &ValidatedOptions::default(),
                &dae_assumptions,
            )
            .expect("honest DAE step");
            let dae_res = dae_step.max_abs_manifold_residual;
            assert!(dae_res <= dae_assumptions.max_manifold_residual);
            assert!(dae_step.differential.endpoint()[0].contains(fs_math::det::exp(-0.02)));
            let dae_traj = ValidatedDaeTrajectory::from_parts(init_rcpt, vec![dae_step])
                .expect("compose DAE trajectory");
            assert_eq!(dae_traj.interval(), [0.0, 0.02]);

            // R5 fallback lane transition with PO-4 step log.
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
                    out[1] = Interval::point(0.0) - g_acc;
                    Ok(())
                },
                &|_t, u, du| {
                    du[0] = u[1];
                    du[1] = -4.0;
                },
                &mut fb_guards,
                &TrajectoryOptions {
                    initial_step: 0.05,
                    min_step: 1.0e-4,
                    max_steps: 2,
                    ..TrajectoryOptions::default()
                },
                &guard_opts,
                1.0e-3,
                Some(&Rk45FallbackConfig::default()),
            )
            .expect("R5 fallback transition");
            let fb_err = match &cert_fb.authority {
                EventCaptureAuthority::EstimatedFallback {
                    fallback_endpoint, ..
                } => (fallback_endpoint[0] - 1.0)
                    .abs()
                    .max((fallback_endpoint[1] - (-2.0)).abs()),
                other => panic!("expected EstimatedFallback, got {other:?}"),
            };
            assert!(fb_err < 1.0e-7);
            assert_eq!(cert_fb.step_logs[0].authority, StepAuthorityClass::VerifiedTrueFlow);
            assert_eq!(cert_fb.step_logs[2].method, EnclosureMethod::Rk45EstimatedFallback);
            assert_eq!(cert_fb.step_logs[2].authority, StepAuthorityClass::EstimatedFallback);

            // 4. Hostile twin refusals (3 inside active Cx + 1 cancelled Cx = 4/4).
            let mut hostile = 0usize;

            // H1: Nonsmooth complementarity inclusion refused from smooth ODE lane.
            assert!(matches!(
                ensure_smooth_ode_admissible(DynamicsSmoothnessClass::NonsmoothComplementarityInclusion),
                Err(CertifiedEventError::NonsmoothLaneRequired { .. })
            ));
            hostile += 1;

            // H2: Index-2 missing hidden constraint + injected DAE manifold drift refused.
            let idx2_assumptions = DaeRegularityAssumptions {
                index: DaeIndex::Index2,
                ..dae_assumptions.clone()
            };
            assert!(matches!(
                certify_dae_consistent_init(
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
                ),
                Err(DaeValidatedError::MissingHiddenConstraintCheck {
                    index: DaeIndex::Index2
                })
            ));
            assert!(matches!(
                validated_dae_step(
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
                    &ValidatedOptions::default(),
                    &dae_assumptions,
                ),
                Err(DaeValidatedError::ManifoldDriftExceeded { .. })
            ));
            hostile += 1;

            // H3: Grazing event bridged into L1 fs-ad::saltation refuses smooth reverse sweep.
            let sched_grazing = build_hybrid_adjoint_schedule(
                &ball_tube,
                &ball_report.windows,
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
            .expect("build saltation schedule");
            struct NoopCb;
            impl HybridAdjointCallbacks for NoopCb {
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
                reverse_hybrid_sweep(&sched_grazing, &[1.0, 0.0], &mut NoopCb, || false),
                Err(SaltationError::NoClaimGeneralizedRequired {
                    kind: EventTransitionKind::Grazing,
                    ..
                })
            ));
            hostile += 1;

            (tube1.steps().len(), krawczyk_width, dae_res, fb_err, replay_exact, hostile)
        });

    // H4: Cooperative cancellation via CancelGate refuses immediately.
    let h4 = with_cx(true, |cancelled_cx| {
        let mut g_c = |_t: Interval, x: &[Interval], _cx: &Cx<'_>| Ok(GuardBounds::value(x[0]));
        let mut gs = [CertifiedGuard {
            id: 1,
            name: "g",
            eval: &mut g_c,
        }];
        matches!(
            integrate_certified_with_fallback(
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
            ),
            Err(CertifiedEventError::Cancelled)
        )
    });
    assert!(h4);
    let total_hostile = hostile_refused + usize::from(h4);
    assert_eq!(total_hostile, 4);

    println!(
        "E2_VALIDATED_STEP_EVENTS_OK case=e2.validated_step_events seed=0 tube_steps={tube_steps} krawczyk_width={krawczyk_width:.3e} dae_res={dae_res:.3e} fb_err={fb_err:.3e} replay_exact={replay_exact} hostile_refused={total_hostile}/4"
    );
}
