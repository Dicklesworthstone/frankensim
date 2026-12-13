//! No-mock integration tests for `fs-adjoint::compose`
//! (bead `frankensim-ext-adjoint-composition-easb`):
//! 1. Composed hybrid-trajectory gradient + saltation vs independent central FD
//!    through the merge-blocking gradient evidence gate.
//! 2. Grazing / simultaneous non-smooth event refusal (never silent zero gradient).
//! 3. Operator-family VJP completeness lint & exact adjoint dot-product checks
//!    for weighted Hodge star, fixed-mesh winding pairing, and linear transfer.
//! 4. Cancellation boundary test.

use fs_ad::saltation::{
    EventTransitionKind, HybridAdjointCallbacks, HybridAdjointSchedule, ResetTimeConvention,
    SaltationTransition,
};
use fs_adjoint::{
    AdjointCompositionError, DerivativeFreeFallback, HybridAdjointOutcome, OperatorFamilyRegistry,
    OperatorVjpStatus, compose_hybrid_adjoint, run_gradient_evidence_gate,
    sparse_linear_operator_vjp, weighted_hodge_star_vjp,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};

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
                seed: 7,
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
fn hybrid_gradient_evidence_gate_passes_isolated_bounce_and_refuses_grazing() {
    with_cx(false, |cx| {
        // Hybrid bouncing ball: y' = v, v' = -g, guard y - h_floor = 0, reset v+ = -e * v-.
        let y0 = 1.6_f64;
        let v0 = 0.0_f64;
        let t_end = 1.1_f64;
        let params = [9.81_f64, 0.8_f64, 0.15_f64]; // [g, e, h_floor]
        let lambda_terminal = [1.5_f64, -0.4_f64];

        let eval_obj = |p: &[f64]| -> f64 {
            let (g, e, hf) = (p[0], p[1], p[2]);
            let t_hit = (v0 + (v0 * v0 + 2.0 * g * (y0 - hf)).sqrt()) / g;
            let v_minus = v0 - g * t_hit;
            let v_plus = -e * v_minus;
            let dt2 = t_end - t_hit;
            let y_f = hf + v_plus * dt2 - 0.5 * g * dt2 * dt2;
            let v_f = v_plus - g * dt2;
            lambda_terminal[0] * y_f + lambda_terminal[1] * v_f
        };

        let (g, e, hf) = (params[0], params[1], params[2]);
        let t_hit = (v0 + (v0 * v0 + 2.0 * g * (y0 - hf)).sqrt()) / g;
        let v_minus = v0 - g * t_hit;
        let v_plus = -e * v_minus;

        let mut schedule = HybridAdjointSchedule::new(2, 3).unwrap();
        schedule.push_smooth_step(0, 0.0, t_hit).unwrap();
        schedule
            .push_event(
                SaltationTransition::regular(
                    42,
                    t_hit,
                    ResetTimeConvention::Continuing,
                    vec![v_minus, -g],
                    vec![v_plus, -g],
                    vec![1.0, 0.0],
                    0.0,
                    vec![0.0, 0.0, -1.0],
                    vec![0.0, 0.0],
                    1.0e-6,
                )
                .unwrap(),
            )
            .unwrap();
        schedule.push_smooth_step(1, t_hit, t_end).unwrap();

        struct BounceCb {
            dt1: f64,
            dt2: f64,
            e: f64,
            v_minus: f64,
        }
        impl HybridAdjointCallbacks for BounceCb {
            fn smooth_step_vjp(
                &mut self,
                step_id: usize,
                la: &[f64],
                lb: &mut [f64],
                gp: &mut [f64],
            ) -> Result<(), String> {
                let dt = if step_id == 0 { self.dt1 } else { self.dt2 };
                lb[0] = la[0];
                lb[1] = dt * la[0] + la[1];
                gp[0] = -0.5 * dt * dt * la[0] - dt * la[1];
                gp[1] = 0.0;
                gp[2] = 0.0;
                Ok(())
            }
            fn reset_vjp(
                &mut self,
                _: u64,
                lp: &[f64],
                mx: &mut [f64],
                mp: &mut [f64],
            ) -> Result<(), String> {
                mx[0] = lp[0];
                mx[1] = -self.e * lp[1];
                mp[0] = 0.0;
                mp[1] = -self.v_minus * lp[1];
                mp[2] = 0.0;
                Ok(())
            }
        }

        let reg = OperatorFamilyRegistry::with_e2_defaults();
        let ancestry = fs_blake3::hash_bytes(b"primal:bounce:seed0");
        let dirs = vec![
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
            vec![0.5, -0.7, 0.3],
        ];
        let mut cb = BounceCb {
            dt1: t_hit,
            dt2: t_end - t_hit,
            e,
            v_minus,
        };
        let gate = run_gradient_evidence_gate(
            cx,
            &reg,
            &[
                ("weighted_hodge_star", "state"),
                ("transfer_operator", "source_field"),
            ],
            &schedule,
            &lambda_terminal,
            ancestry,
            &mut cb,
            &eval_obj,
            &params,
            &dirs,
            1.0e-6,
            1.0e-6,
        )
        .expect("evidence gate runs");
        assert!(gate.gate_passed, "expected gate pass: {}", gate.summary);
        assert!(gate.fd_verdict.as_ref().unwrap().max_rel_err < 1.0e-7);
        assert!(gate.regularity_checks.len() == 3);

        // Adversarial grazing fixture: crossing speed 0 -> gate refuses with explicit excuse & fallback!
        let mut grazing_sched = HybridAdjointSchedule::new(2, 3).unwrap();
        grazing_sched.push_smooth_step(0, 0.0, 0.5).unwrap();
        grazing_sched
            .push_event(
                SaltationTransition::regular(
                    99,
                    0.5,
                    ResetTimeConvention::Continuing,
                    vec![0.0, -9.81], // tangent to y = const guard!
                    vec![0.0, -9.81],
                    vec![1.0, 0.0],
                    0.0,
                    vec![0.0, 0.0, -1.0],
                    vec![0.0, 0.0],
                    1.0e-6,
                )
                .unwrap(),
            )
            .unwrap();
        let grazing_gate = run_gradient_evidence_gate(
            cx,
            &reg,
            &[("weighted_hodge_star", "state")],
            &grazing_sched,
            &lambda_terminal,
            ancestry,
            &mut cb,
            &eval_obj,
            &params,
            &dirs,
            1.0e-6,
            1.0e-6,
        )
        .expect("grazing gate returns structured refusal receipt");
        assert!(!grazing_gate.gate_passed);
        assert!(grazing_gate.fd_verdict.is_none());
        assert!(matches!(
            grazing_gate.adjoint_outcome,
            HybridAdjointOutcome::RefusedNonSmooth {
                event_id: 99,
                kind: EventTransitionKind::Grazing,
                recommended_fallback: DerivativeFreeFallback::GeneralizedSetValued,
                ..
            }
        ));

        // 3. Invalid gate FD parameters and tampered SmoothVerified transition fail closed.
        assert!(matches!(
            run_gradient_evidence_gate(
                cx,
                &reg,
                &[("weighted_hodge_star", "state")],
                &schedule,
                &lambda_terminal,
                ancestry,
                &mut cb,
                &eval_obj,
                &params,
                &dirs,
                0.0, // invalid fd_eps!
                1.0e-6,
            ),
            Err(AdjointCompositionError::InvalidInput { field: "fd_eps", .. })
        ));
        assert!(matches!(
            run_gradient_evidence_gate(
                cx,
                &reg,
                &[("weighted_hodge_star", "state")],
                &schedule,
                &lambda_terminal,
                ancestry,
                &mut cb,
                &eval_obj,
                &params,
                &[], // empty directions!
                1.0e-6,
                1.0e-6,
            ),
            Err(AdjointCompositionError::InvalidInput {
                field: "directions",
                ..
            })
        ));
        let mut tampered_ev = SaltationTransition::regular(
            105,
            0.5,
            ResetTimeConvention::Continuing,
            vec![-2.0, -9.81],
            vec![1.5, -9.81],
            vec![1.0, 0.0],
            0.0,
            vec![0.0, 0.0, -1.0],
            vec![0.0, 0.0],
            1.0e-6,
        )
        .unwrap();
        tampered_ev.f_minus[0] = 0.0;
        let mut tampered_sched = HybridAdjointSchedule::new(2, 3).unwrap();
        tampered_sched.push_smooth_step(0, 0.0, 0.5).unwrap();
        tampered_sched.push_event(tampered_ev).unwrap();
        let tampered_out = compose_hybrid_adjoint(
            cx,
            &tampered_sched,
            &lambda_terminal,
            ancestry,
            &mut cb,
        )
        .expect("tampered SmoothVerified routes cleanly to RefusedNonSmooth");
        assert!(matches!(
            tampered_out,
            HybridAdjointOutcome::RefusedNonSmooth {
                event_id: 105,
                kind: EventTransitionKind::Grazing,
                ..
            }
        ));
    });
}

#[test]
fn operator_family_vjp_exactness_completeness_lint_and_cancellation() {
    // 1. Exact VJP adjoint dot-product checks for weighted Hodge star & fixed-mesh winding/transfer.
    let w = [1.5, 2.25, 0.75, 4.0];
    let x = [0.4, -1.1, 2.0, 0.8];
    let dx = [-0.3, 0.7, -0.5, 1.2];
    let dw = [0.2, -0.4, 0.9, -0.1];
    let bar_y = [1.1, -0.6, 0.8, 2.3];
    let (bar_x, bar_w) = weighted_hodge_star_vjp(&w, &x, &bar_y).unwrap();
    let dy: Vec<f64> = (0..4).map(|i| w[i] * dx[i] + dw[i] * x[i]).collect();
    let lhs: f64 = bar_y.iter().zip(&dy).map(|(a, b)| a * b).sum();
    let rhs: f64 = bar_x
        .iter()
        .zip(&dx)
        .map(|(a, b)| a * b)
        .sum::<f64>()
        + bar_w.iter().zip(&dw).map(|(a, b)| a * b).sum::<f64>();
    assert!((lhs - rhs).abs() < 1.0e-13);

    let triplets = vec![(0, 0, 1.0), (0, 2, -0.5), (1, 1, 2.0), (1, 3, 0.75), (2, 0, 0.25), (2, 3, -1.25)];
    let bar_y3 = [0.9, -1.4, 0.6];
    let bar_x4 = sparse_linear_operator_vjp(3, 4, &triplets, &bar_y3).unwrap();
    let mut ax = [0.0; 3];
    for &(r, c, v) in &triplets {
        ax[r] += v * dx[c];
    }
    let lhs_sp: f64 = bar_y3.iter().zip(&ax).map(|(a, b)| a * b).sum();
    let rhs_sp: f64 = bar_x4.iter().zip(&dx).map(|(a, b)| a * b).sum();
    assert!((lhs_sp - rhs_sp).abs() < 1.0e-14);

    // 2. Registry completeness lint catches:
    //    (a) unregistered operator,
    //    (b) explicitly non-free exclusion (winding_pairing geometry_motion!),
    //    (c) declared non-smooth operator.
    let mut reg = OperatorFamilyRegistry::with_e2_defaults();
    reg.register(
        "contact_impulse_lcp",
        OperatorVjpStatus::UnsupportedNonSmooth {
            excuse: "nonsmooth complementarity impulse map",
            fallback: DerivativeFreeFallback::GeneralizedSetValued,
        },
    );
    assert!(matches!(
        reg.lint_differentiability_claim(&[("unregistered_solver_op", "state")]),
        Err(AdjointCompositionError::RegistryIncomplete { .. })
    ));
    assert!(matches!(
        reg.lint_differentiability_claim(&[("winding_pairing", "geometry_motion")]),
        Err(AdjointCompositionError::RegistryIncomplete { .. })
    ));
    assert!(matches!(
        reg.lint_differentiability_claim(&[("contact_impulse_lcp", "state")]),
        Err(AdjointCompositionError::RegistryIncomplete { .. })
    ));
    assert!(
        reg.lint_differentiability_claim(&[
            ("weighted_hodge_star", "weights"),
            ("winding_pairing", "state_cochain"),
            ("transfer_operator", "source_field"),
        ])
        .is_ok()
    );

    // 3. Cancellation boundary test.
    with_cx(true, |cancelled_cx| {
        let mut sched = HybridAdjointSchedule::new(1, 0).unwrap();
        sched.push_smooth_step(0, 0.0, 1.0).unwrap();
        struct NoopCb;
        impl HybridAdjointCallbacks for NoopCb {
            fn smooth_step_vjp(&mut self, _: usize, l: &[f64], o: &mut [f64], _: &mut [f64]) -> Result<(), String> {
                o.copy_from_slice(l);
                Ok(())
            }
            fn reset_vjp(&mut self, _: u64, _: &[f64], _: &mut [f64], _: &mut [f64]) -> Result<(), String> {
                Ok(())
            }
        }
        assert!(matches!(
            compose_hybrid_adjoint(
                cancelled_cx,
                &sched,
                &[1.0],
                fs_blake3::hash_bytes(b"cancel"),
                &mut NoopCb
            ),
            Err(AdjointCompositionError::Cancelled)
        ));
    });
}
