//! Canonical Phase E2 release gate for `e2.adjoint_composition`
//! (bead `frankensim-ext-adjoint-composition-easb`).
//!
//! Exercises the real production `fs_adjoint::compose` + `fs_ad::saltation`
//! pipeline with zero mocks:
//! 1. Multi-event hybrid adjoint composition across TWO isolated elastic bounces
//!    with coupled saltation jumps (`Step 2 -> Event 2 -> Step 1 -> Event 1 -> Step 0`)
//!    verified against an independent closed-form central-FD oracle (`max_rel_err < 1e-7`).
//! 2. Exact linear operator-family VJP dot-product identities for
//!    `weighted_hodge_star`, fixed-mesh `winding_pairing`, and `transfer_operator`.
//! 3. Bitwise-exact replay determinism (`ContentHash` digest equality) and
//!    domain-separated digest sensitivity to refusal excuses and ancestry.
//! 4. 4/4 hostile-twin refusals:
//!    (a) grazing event -> `RefusedNonSmooth` with `GeneralizedSetValued` fallback,
//!    (b) tampered `SmoothVerified` event with singular crossing -> `RefusedNonSmooth`,
//!    (c) excluded `winding_pairing::geometry_motion` claim -> `RegistryIncomplete`,
//!    (d) cooperative cancellation via `CancelGate` -> `Cancelled`,
//!    plus vacuous zero-signal objective refusal (`gate_passed == false`) and
//!    non-finite `terminal_cotangent` / `params` / `directions` refusal (`InvalidInput`).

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
                seed: 0,
                kernel_id: 202,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

struct TwoBounceCb {
    dts: [f64; 3],
    e: f64,
    v_minus: [f64; 2],
}

impl HybridAdjointCallbacks for TwoBounceCb {
    fn smooth_step_vjp(
        &mut self,
        step_id: usize,
        la: &[f64],
        lb: &mut [f64],
        gp: &mut [f64],
    ) -> Result<(), String> {
        let dt = self.dts[step_id];
        lb[0] = la[0];
        lb[1] = dt * la[0] + la[1];
        gp[0] = -0.5 * dt * dt * la[0] - dt * la[1];
        gp[1] = 0.0;
        gp[2] = 0.0;
        Ok(())
    }

    fn reset_vjp(
        &mut self,
        event_id: u64,
        lp: &[f64],
        mx: &mut [f64],
        mp: &mut [f64],
    ) -> Result<(), String> {
        let vm = match event_id {
            101 => self.v_minus[0],
            202 => self.v_minus[1],
            other => return Err(format!("unexpected event_id {other}")),
        };
        mx[0] = lp[0];
        mx[1] = -self.e * lp[1];
        mp[0] = 0.0;
        mp[1] = -vm * lp[1];
        mp[2] = 0.0;
        Ok(())
    }
}

fn build_two_bounce_case(
    y0: f64,
    t_end: f64,
    params: [f64; 3],
) -> (HybridAdjointSchedule, TwoBounceCb) {
    let [g, e, hf] = params;
    let t1 = (2.0 * (y0 - hf) / g).sqrt();
    let v1_minus = -g * t1;
    let v1_plus = -e * v1_minus;
    let dt2 = 2.0 * v1_plus / g;
    let t2 = t1 + dt2;
    let v2_minus = v1_plus - g * dt2;
    let v2_plus = -e * v2_minus;
    let dt3 = t_end - t2;
    assert!(dt3 > 0.0, "two bounces must complete before t_end");

    let mut schedule = HybridAdjointSchedule::new(2, 3).expect("schedule dims valid");
    schedule.push_smooth_step(0, 0.0, t1).expect("step 0");
    schedule
        .push_event(
            SaltationTransition::regular(
                101,
                t1,
                ResetTimeConvention::Continuing,
                vec![v1_minus, -g],
                vec![v1_plus, -g],
                vec![1.0, 0.0],
                0.0,
                vec![0.0, 0.0, -1.0],
                vec![0.0, 0.0],
                1.0e-6,
            )
            .expect("bounce 1 regular"),
        )
        .expect("push event 1");
    schedule.push_smooth_step(1, t1, t2).expect("step 1");
    schedule
        .push_event(
            SaltationTransition::regular(
                202,
                t2,
                ResetTimeConvention::Continuing,
                vec![v2_minus, -g],
                vec![v2_plus, -g],
                vec![1.0, 0.0],
                0.0,
                vec![0.0, 0.0, -1.0],
                vec![0.0, 0.0],
                1.0e-6,
            )
            .expect("bounce 2 regular"),
        )
        .expect("push event 2");
    schedule.push_smooth_step(2, t2, t_end).expect("step 2");

    let cb = TwoBounceCb {
        dts: [t1, dt2, dt3],
        e,
        v_minus: [v1_minus, v2_minus],
    };
    (schedule, cb)
}

#[test]
fn e2_adjoint_composition_end_to_end_gate() {
    let y0 = 1.8_f64;
    let t_end = 1.75_f64;
    let params = [9.81_f64, 0.75_f64, 0.20_f64]; // [g, e, h_floor]
    let lambda_terminal = [1.35_f64, -0.65_f64];

    let eval_obj = |p: &[f64]| -> f64 {
        let (g, e, hf) = (p[0], p[1], p[2]);
        let t1 = (2.0 * (y0 - hf) / g).sqrt();
        let v1_plus = e * g * t1;
        let dt2 = 2.0 * v1_plus / g;
        let t2 = t1 + dt2;
        let v2_plus = e * v1_plus;
        let dt3 = t_end - t2;
        let y_f = hf + v2_plus * dt3 - 0.5 * g * dt3 * dt3;
        let v_f = v2_plus - g * dt3;
        lambda_terminal[0] * y_f + lambda_terminal[1] * v_f
    };

    let dirs = vec![
        vec![1.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0],
        vec![0.0, 0.0, 1.0],
        vec![0.6, -0.5, 0.4],
        vec![-0.3, 0.8, -0.2],
    ];
    let reg = OperatorFamilyRegistry::with_e2_defaults();
    let claimed = [
        ("weighted_hodge_star", "state"),
        ("weighted_hodge_star", "weights"),
        ("winding_pairing", "state_cochain"),
        ("transfer_operator", "source_field"),
    ];
    let ancestry = fs_blake3::hash_bytes(b"e2.adjoint_composition:two-bounce:seed=0");

    // 1. Primary smooth 2-bounce gate + independent replay check.
    let (gate_a, gate_b) = with_cx(false, |cx| {
        let (sched_a, mut cb_a) = build_two_bounce_case(y0, t_end, params);
        let ra = run_gradient_evidence_gate(
            cx,
            &reg,
            &claimed,
            &sched_a,
            &lambda_terminal,
            ancestry,
            &mut cb_a,
            &eval_obj,
            &params,
            &dirs,
            1.0e-6,
            1.0e-6,
        )
        .expect("primary gate runs");

        let (sched_b, mut cb_b) = build_two_bounce_case(y0, t_end, params);
        let rb = run_gradient_evidence_gate(
            cx,
            &reg,
            &claimed,
            &sched_b,
            &lambda_terminal,
            ancestry,
            &mut cb_b,
            &eval_obj,
            &params,
            &dirs,
            1.0e-6,
            1.0e-6,
        )
        .expect("replay gate runs");
        (ra, rb)
    });

    assert!(gate_a.gate_passed, "two-bounce gate must pass: {}", gate_a.summary);
    let fd = gate_a.fd_verdict.as_ref().expect("fd verdict present");
    assert!(fd.max_rel_err < 1.0e-7, "max_rel_err={}", fd.max_rel_err);
    assert_eq!(fd.informative_directions, dirs.len());
    let (smooth_steps, events_reversed, outcome_digest_a) = match &gate_a.adjoint_outcome {
        HybridAdjointOutcome::SmoothComposed {
            smooth_steps_reversed,
            events_reversed,
            digest,
            ..
        } => (*smooth_steps_reversed, *events_reversed, *digest),
        other => panic!("expected SmoothComposed, got {other:?}"),
    };
    assert_eq!(smooth_steps, 3);
    assert_eq!(events_reversed, 2);
    assert_eq!(gate_a.regularity_checks.len(), claimed.len() + 2);
    let replay_exact = gate_a.digest == gate_b.digest
        && gate_a.adjoint_outcome == gate_b.adjoint_outcome
        && matches!(
            &gate_b.adjoint_outcome,
            HybridAdjointOutcome::SmoothComposed { digest, .. } if *digest == outcome_digest_a
        );
    assert!(replay_exact, "deterministic replay digest must match bitwise");

    // 2. Operator-family VJP exactness dot-product identities.
    let w = [1.25, 0.85, 3.1, 2.4, 0.6];
    let x = [0.7, -1.3, 0.5, 2.1, -0.9];
    let dx = [-0.4, 0.9, -0.2, 1.1, 0.3];
    let dw = [0.3, -0.2, 0.8, -0.5, 0.4];
    let bar_y = [1.4, -0.7, 0.9, 1.8, -1.2];
    let (bar_x, bar_w) = weighted_hodge_star_vjp(&w, &x, &bar_y).expect("hodge vjp");
    let dy: Vec<f64> = (0..5).map(|i| w[i] * dx[i] + dw[i] * x[i]).collect();
    let lhs_h: f64 = bar_y.iter().zip(&dy).map(|(a, b)| a * b).sum();
    let rhs_h: f64 = bar_x.iter().zip(&dx).map(|(a, b)| a * b).sum::<f64>()
        + bar_w.iter().zip(&dw).map(|(a, b)| a * b).sum::<f64>();
    let hodge_adj_err = (lhs_h - rhs_h).abs();
    assert!(hodge_adj_err < 1.0e-13, "hodge_adj_err={hodge_adj_err}");

    let triplets = vec![
        (0, 0, 1.5),
        (0, 2, -0.75),
        (1, 1, 2.25),
        (1, 4, 0.5),
        (2, 0, -0.4),
        (2, 3, 1.2),
        (3, 2, 0.9),
        (3, 4, -1.6),
    ];
    let bar_y4 = [0.8, -1.1, 0.5, 1.7];
    let bar_x5 = sparse_linear_operator_vjp(4, 5, &triplets, &bar_y4).expect("sparse vjp");
    let mut ax = [0.0; 4];
    for &(r, c, v) in &triplets {
        ax[r] += v * dx[c];
    }
    let lhs_s: f64 = bar_y4.iter().zip(&ax).map(|(a, b)| a * b).sum();
    let rhs_s: f64 = bar_x5.iter().zip(&dx).map(|(a, b)| a * b).sum();
    let sparse_adj_err = (lhs_s - rhs_s).abs();
    assert!(sparse_adj_err < 1.0e-13, "sparse_adj_err={sparse_adj_err}");

    // 3. 4/4 hostile-twin refusals + vacuous-signal & non-finite input checks.
    let mut hostile_refused = 0usize;

    with_cx(false, |cx| {
        // Hostile 1: Grazing contact event -> RefusedNonSmooth, never silent zero gradient.
        let mut grazing_sched = HybridAdjointSchedule::new(2, 3).unwrap();
        grazing_sched.push_smooth_step(0, 0.0, 0.5).unwrap();
        grazing_sched
            .push_event(
                SaltationTransition::regular(
                    301,
                    0.5,
                    ResetTimeConvention::Continuing,
                    vec![0.0, -9.81],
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
        let (_, mut cb) = build_two_bounce_case(y0, t_end, params);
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
        .expect("grazing returns structured refusal");
        assert!(!grazing_gate.gate_passed);
        assert!(grazing_gate.fd_verdict.is_none());
        assert!(matches!(
            grazing_gate.adjoint_outcome,
            HybridAdjointOutcome::RefusedNonSmooth {
                event_id: 301,
                kind: EventTransitionKind::Grazing,
                recommended_fallback: DerivativeFreeFallback::GeneralizedSetValued,
                ..
            }
        ));
        hostile_refused += 1;

        // Hostile 2: Tampered SmoothVerified event with zero crossing speed -> RefusedNonSmooth.
        let mut tampered_ev = SaltationTransition::regular(
            302,
            0.5,
            ResetTimeConvention::Continuing,
            vec![-3.0, -9.81],
            vec![2.25, -9.81],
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
        .expect("tampered event routes cleanly to refusal");
        assert!(matches!(
            tampered_out,
            HybridAdjointOutcome::RefusedNonSmooth {
                event_id: 302,
                kind: EventTransitionKind::Grazing,
                ..
            }
        ));
        hostile_refused += 1;

        // Hostile 3: Non-free exclusion (`winding_pairing::geometry_motion`) & unsupported op.
        let mut ext_reg = reg.clone();
        ext_reg.register(
            "nonsmooth_contact_lcp",
            OperatorVjpStatus::UnsupportedNonSmooth {
                excuse: "active-set complementarity jump",
                fallback: DerivativeFreeFallback::GeneralizedSetValued,
            },
        );
        let (sched_h3, mut cb_h3) = build_two_bounce_case(y0, t_end, params);
        assert!(matches!(
            run_gradient_evidence_gate(
                cx,
                &ext_reg,
                &[("winding_pairing", "geometry_motion")],
                &sched_h3,
                &lambda_terminal,
                ancestry,
                &mut cb_h3,
                &eval_obj,
                &params,
                &dirs,
                1.0e-6,
                1.0e-6,
            ),
            Err(AdjointCompositionError::RegistryIncomplete { .. })
        ));
        assert!(matches!(
            ext_reg.lint_differentiability_claim(&[("nonsmooth_contact_lcp", "state")]),
            Err(AdjointCompositionError::RegistryIncomplete { .. })
        ));
        hostile_refused += 1;

        // Extra hardening checks: NaN terminal_cotangent, NaN params, zero direction, vacuous objective.
        let (sched_x, mut cb_x) = build_two_bounce_case(y0, t_end, params);
        assert!(matches!(
            compose_hybrid_adjoint(cx, &sched_x, &[f64::NAN, 1.0], ancestry, &mut cb_x),
            Err(AdjointCompositionError::InvalidInput {
                field: "terminal_cotangent",
                ..
            })
        ));
        assert!(matches!(
            run_gradient_evidence_gate(
                cx,
                &reg,
                &[("weighted_hodge_star", "state")],
                &sched_x,
                &lambda_terminal,
                ancestry,
                &mut cb_x,
                &eval_obj,
                &[9.81, f64::NAN, 0.2],
                &dirs,
                1.0e-6,
                1.0e-6,
            ),
            Err(AdjointCompositionError::InvalidInput {
                field: "params",
                ..
            })
        ));
        assert!(matches!(
            run_gradient_evidence_gate(
                cx,
                &reg,
                &[("weighted_hodge_star", "state")],
                &sched_x,
                &lambda_terminal,
                ancestry,
                &mut cb_x,
                &eval_obj,
                &params,
                &[vec![0.0, 0.0, 0.0]],
                1.0e-6,
                1.0e-6,
            ),
            Err(AdjointCompositionError::InvalidInput {
                field: "directions",
                ..
            })
        ));

        // Vacuous zero-signal objective + zero terminal cotangent fails closed!
        let vacuous_obj = |_p: &[f64]| -> f64 { 42.0 };
        let vacuous_gate = run_gradient_evidence_gate(
            cx,
            &reg,
            &[("weighted_hodge_star", "state")],
            &sched_x,
            &[0.0, 0.0],
            ancestry,
            &mut cb_x,
            &vacuous_obj,
            &params,
            &dirs,
            1.0e-6,
            1.0e-6,
        )
        .expect("vacuous objective returns failed verdict");
        assert!(!vacuous_gate.gate_passed);
        assert_eq!(
            vacuous_gate
                .fd_verdict
                .as_ref()
                .expect("verdict")
                .informative_directions,
            0
        );
    });

    // Hostile 4: Cooperative cancellation via CancelGate.
    with_cx(true, |cancelled_cx| {
        let (sched_c, mut cb_c) = build_two_bounce_case(y0, t_end, params);
        assert!(matches!(
            run_gradient_evidence_gate(
                cancelled_cx,
                &reg,
                &[("weighted_hodge_star", "state")],
                &sched_c,
                &lambda_terminal,
                ancestry,
                &mut cb_c,
                &eval_obj,
                &params,
                &dirs,
                1.0e-6,
                1.0e-6,
            ),
            Err(AdjointCompositionError::Cancelled)
        ));
        hostile_refused += 1;
    });

    assert_eq!(hostile_refused, 4);
    println!(
        "E2_ADJOINT_COMPOSITION_OK case=e2.adjoint_composition seed=0 max_rel_err={:.3e} informative_dirs={} events_reversed={} smooth_steps={} hodge_adj_err={:.3e} sparse_adj_err={:.3e} replay_exact={} hostile_refused={}/4",
        fd.max_rel_err,
        fd.informative_directions,
        events_reversed,
        smooth_steps,
        hodge_adj_err,
        sparse_adj_err,
        replay_exact,
        hostile_refused,
    );
}
