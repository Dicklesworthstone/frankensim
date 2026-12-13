//! Focused unit, analytic, FD-comparison, and adversarial tests for the
//! solver-agnostic L1 saltation & hybrid adjoint protocol (`fs-ad::saltation`,
//! bead `frankensim-ext-time-validated-step-ow2o`).

use fs_ad::saltation::{
    DerivativeApplicability, EventTransitionKind, HybridAdjointCallbacks, HybridAdjointSchedule,
    ResetTimeConvention, SaltationError, SaltationTransition, reverse_hybrid_sweep, saltation_jvp,
    saltation_state_matrix, saltation_vjp,
};

#[test]
fn saltation_jvp_vjp_adjoint_identity_and_dense_matrix_exact() {
    // 2D state, 2D parameters, with non-zero g_t, g_p, R_t, R_x, R_p, and lambda_t.
    let f_minus = vec![1.3, -2.7];
    let f_plus = vec![0.8, 1.9];
    let guard_x = vec![0.4, 1.1];
    let guard_t = -0.35;
    let guard_p = vec![0.6, -0.25];
    let reset_t = vec![0.15, -0.4];

    // Linear reset map R(t, x, p) = R_x x + R_p p + R_t t (around event point).
    let rx = [[0.9, -0.2], [0.35, -0.75]];
    let rp = [[0.2, 0.5], [-0.3, 0.4]];

    for convention in [ResetTimeConvention::Continuing, ResetTimeConvention::Terminal] {
        let tr = SaltationTransition::regular(
            7,
            1.25,
            convention,
            f_minus.clone(),
            f_plus.clone(),
            guard_x.clone(),
            guard_t,
            guard_p.clone(),
            reset_t.clone(),
            1.0e-9,
        )
        .expect("transverse transition must certify SmoothVerified");
        assert!(tr.is_smooth());

        let dx_minus = [0.7, -0.45];
        let dp = [-0.8, 1.2];
        let lambda_plus = [1.4, -0.6];
        let lambda_t = 0.9;

        let jvp = saltation_jvp(&tr, &dx_minus, &dp, |dx_ev, dpar, out| {
            for i in 0..2 {
                out[i] = rx[i][0] * dx_ev[0]
                    + rx[i][1] * dx_ev[1]
                    + rp[i][0] * dpar[0]
                    + rp[i][1] * dpar[1];
            }
            Ok(())
        })
        .expect("JVP succeeds");

        let vjp = saltation_vjp(&tr, &lambda_plus, lambda_t, |lp, mu_x, mu_p| {
            for j in 0..2 {
                mu_x[j] = rx[0][j] * lp[0] + rx[1][j] * lp[1];
                mu_p[j] = rp[0][j] * lp[0] + rp[1][j] * lp[1];
            }
            Ok(())
        })
        .expect("VJP succeeds");

        let lhs = lambda_plus[0] * jvp.delta_x_plus[0]
            + lambda_plus[1] * jvp.delta_x_plus[1]
            + lambda_t * jvp.delta_event_time;
        let rhs = vjp.lambda_minus[0] * dx_minus[0]
            + vjp.lambda_minus[1] * dx_minus[1]
            + vjp.grad_p[0] * dp[0]
            + vjp.grad_p[1] * dp[1];
        assert!(
            (lhs - rhs).abs() < 1.0e-13,
            "adjoint dot-product identity failed for {convention:?}: lhs={lhs} rhs={rhs}"
        );

        // Dense state saltation matrix matches JVP with dp = 0 column by column.
        let s_mat = saltation_state_matrix(&tr, &[rx[0][0], rx[0][1], rx[1][0], rx[1][1]])
            .expect("dense saltation matrix");
        for col in 0..2 {
            let mut e = [0.0; 2];
            e[col] = 1.0;
            let j_col = saltation_jvp(&tr, &e, &[0.0, 0.0], |dx_ev, _, out| {
                for i in 0..2 {
                    out[i] = rx[i][0] * dx_ev[0] + rx[i][1] * dx_ev[1];
                }
                Ok(())
            })
            .unwrap();
            for row in 0..2 {
                assert!(
                    (s_mat[row * 2 + col] - j_col.delta_x_plus[row]).abs() < 1.0e-13,
                    "dense matrix mismatch at ({row}, {col}) for {convention:?}"
                );
            }
        }
    }
}

#[test]
fn hybrid_bouncing_ball_reverse_sweep_matches_central_fd_and_analytic() {
    // Analytic 1-bounce ball:
    //   State x = [height y, velocity v], Parameters p = [gravity g, restitution e, floor h_floor].
    //   Dynamics: y' = v, v' = -g.
    //   Guard: g_ev(t, x, p) = y - h_floor = 0 (falling).
    //   Reset: R(x, p) = [y, -e * v].
    //   Fixed clock horizon T = 1.2 s after one isolated bounce.
    let y0 = 1.5_f64;
    let v0 = 0.0_f64;
    let t_end = 1.2_f64;
    let params = [9.81_f64, 0.75_f64, 0.2_f64]; // [g, e, h_floor]

    let eval_terminal = |y_init: f64, v_init: f64, p: [f64; 3]| -> ([f64; 2], f64) {
        let (g, e, h_floor) = (p[0], p[1], p[2]);
        // y_init + v_init * t - 0.5 * g * t^2 = h_floor
        let disc = v_init * v_init + 2.0 * g * (y_init - h_floor);
        let t_hit = (v_init + disc.sqrt()) / g;
        let v_minus = v_init - g * t_hit;
        let v_plus = -e * v_minus;
        let dt2 = t_end - t_hit;
        let y_final = h_floor + v_plus * dt2 - 0.5 * g * dt2 * dt2;
        let v_final = v_plus - g * dt2;
        ([y_final, v_final], t_hit)
    };

    let (x_final, t_hit) = eval_terminal(y0, v0, params);
    assert!(t_hit > 0.1 && t_hit < t_end - 0.1);
    let g = params[0];
    let e = params[1];
    let v_minus = v0 - g * t_hit;
    let v_plus = -e * v_minus;
    let dt1 = t_hit;
    let dt2 = t_end - t_hit;

    // Objective J = 2.0 * y(T) - 0.5 * v(T) + 1.5 * t_hit
    let lambda_terminal = [2.0_f64, -0.5_f64];
    let lambda_t_hit = 1.5_f64;

    let mut schedule = HybridAdjointSchedule::new(2, 3).unwrap();
    schedule.push_smooth_step(0, 0.0, t_hit).unwrap();
    let tr = SaltationTransition::regular(
        101,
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
    .unwrap();
    schedule.push_event(tr).unwrap();
    schedule.push_smooth_step(1, t_hit, t_end).unwrap();
    assert!(schedule.all_events_smooth());

    struct BallCallbacks {
        dt1: f64,
        dt2: f64,
        e: f64,
        v_minus: f64,
        lambda_t_hit: f64,
    }
    impl HybridAdjointCallbacks for BallCallbacks {
        fn smooth_step_vjp(
            &mut self,
            step_id: usize,
            lambda_after: &[f64],
            out_lambda_before: &mut [f64],
            out_grad_p: &mut [f64],
        ) -> Result<(), String> {
            let dt = if step_id == 0 { self.dt1 } else { self.dt2 };
            // Flow map for constant acceleration -g over duration dt:
            //   y_end = y + v * dt - 0.5 * g * dt^2
            //   v_end = v - g * dt
            // Jacobian wrt (y, v): [[1, dt], [0, 1]]; transpose: [[1, 0], [dt, 1]].
            out_lambda_before[0] = lambda_after[0];
            out_lambda_before[1] = dt * lambda_after[0] + lambda_after[1];
            // Partial wrt p = [g, e, h_floor]:
            out_grad_p[0] = -0.5 * dt * dt * lambda_after[0] - dt * lambda_after[1];
            out_grad_p[1] = 0.0;
            out_grad_p[2] = 0.0;
            Ok(())
        }

        fn reset_vjp(
            &mut self,
            event_id: u64,
            lambda_plus: &[f64],
            out_mu_x: &mut [f64],
            out_mu_p: &mut [f64],
        ) -> Result<(), String> {
            assert_eq!(event_id, 101);
            // R(y, v; g, e, h_floor) = [y, -e * v]
            out_mu_x[0] = lambda_plus[0];
            out_mu_x[1] = -self.e * lambda_plus[1];
            out_mu_p[0] = 0.0;
            out_mu_p[1] = -self.v_minus * lambda_plus[1];
            out_mu_p[2] = 0.0;
            Ok(())
        }

        fn event_time_cotangent(&self, event_id: u64) -> f64 {
            if event_id == 101 {
                self.lambda_t_hit
            } else {
                0.0
            }
        }
    }

    let mut cb = BallCallbacks {
        dt1,
        dt2,
        e,
        v_minus,
        lambda_t_hit,
    };
    let rev = reverse_hybrid_sweep(&schedule, &lambda_terminal, &mut cb, || false)
        .expect("reverse hybrid sweep must succeed");
    assert_eq!(rev.smooth_steps_reversed, 2);
    assert_eq!(rev.events_reversed, 1);

    let obj = |yi: f64, vi: f64, p: [f64; 3]| -> f64 {
        let (xf, th) = eval_terminal(yi, vi, p);
        lambda_terminal[0] * xf[0] + lambda_terminal[1] * xf[1] + lambda_t_hit * th
    };
    let eps = 1.0e-6;
    let fd_y0 = (obj(y0 + eps, v0, params) - obj(y0 - eps, v0, params)) / (2.0 * eps);
    let fd_v0 = (obj(y0, v0 + eps, params) - obj(y0, v0 - eps, params)) / (2.0 * eps);
    assert!(
        (rev.lambda_initial[0] - fd_y0).abs() < 1.0e-8,
        "dJ/dy0 mismatch: rev={} fd={fd_y0} (x_final={x_final:?})",
        rev.lambda_initial[0]
    );
    assert!(
        (rev.lambda_initial[1] - fd_v0).abs() < 1.0e-8,
        "dJ/dv0 mismatch: rev={} fd={fd_v0}",
        rev.lambda_initial[1]
    );
    for k in 0..3 {
        let mut p_hi = params;
        let mut p_lo = params;
        p_hi[k] += eps;
        p_lo[k] -= eps;
        let fd_pk = (obj(y0, v0, p_hi) - obj(y0, v0, p_lo)) / (2.0 * eps);
        assert!(
            (rev.grad_p[k] - fd_pk).abs() < 1.0e-8,
            "dJ/dp[{k}] mismatch: rev={} fd={fd_pk}",
            rev.grad_p[k]
        );
    }
}

#[test]
fn non_smooth_grazing_simultaneous_zeno_and_fault_refusals_fail_closed() {
    // 1. Grazing event automatically downgrades to GeneralizedNoClaim (never divides by ~0).
    let grazing = SaltationTransition::regular(
        1,
        0.5,
        ResetTimeConvention::Continuing,
        vec![0.0, -9.81], // v = 0 at apex -> g_x . f_- = 0!
        vec![0.0, -9.81],
        vec![1.0, 0.0],
        0.0,
        vec![0.0],
        vec![0.0, 0.0],
        1.0e-6,
    )
    .expect("grazing constructs honestly with GeneralizedNoClaim");
    assert!(!grazing.is_smooth());
    assert_eq!(grazing.kind, EventTransitionKind::Grazing);
    assert!(matches!(
        grazing.applicability,
        DerivativeApplicability::GeneralizedNoClaim {
            kind: EventTransitionKind::Grazing,
            ..
        }
    ));
    assert!(matches!(
        saltation_jvp(&grazing, &[1.0, 0.0], &[0.0], |_, _, _| Ok(())),
        Err(SaltationError::NoClaimGeneralizedRequired {
            kind: EventTransitionKind::Grazing,
            ..
        })
    ));

    // 2. Simultaneous, ActiveSetSwitch, Zeno, Unresolved, and SetValued all refuse smooth sweep.
    for kind in [
        EventTransitionKind::Simultaneous,
        EventTransitionKind::ActiveSetSwitch,
        EventTransitionKind::ZenoAccumulation,
        EventTransitionKind::UnresolvedGuard,
    ] {
        let mut sched = HybridAdjointSchedule::new(2, 1).unwrap();
        sched.push_smooth_step(0, 0.0, 0.5).unwrap();
        let ev = SaltationTransition::non_smooth(
            22,
            0.5,
            2,
            1,
            ResetTimeConvention::Continuing,
            kind,
            "multi-regime non-smooth event",
        )
        .unwrap();
        sched.push_event(ev).unwrap();
        assert!(!sched.all_events_smooth());

        struct PanicIfCalled;
        impl HybridAdjointCallbacks for PanicIfCalled {
            fn smooth_step_vjp(&mut self, _: usize, _: &[f64], _: &mut [f64], _: &mut [f64]) -> Result<(), String> {
                panic!("preflight must reject non-smooth schedule before calling callbacks")
            }
            fn reset_vjp(&mut self, _: u64, _: &[f64], _: &mut [f64], _: &mut [f64]) -> Result<(), String> {
                panic!("preflight must reject non-smooth schedule before calling callbacks")
            }
        }
        let err = reverse_hybrid_sweep(&sched, &[1.0, 0.0], &mut PanicIfCalled, || false)
            .expect_err("non-smooth schedule must fail closed");
        assert!(matches!(
            err,
            SaltationError::NoClaimGeneralizedRequired {
                segment_index: 1,
                event_id: 22,
                kind: observed_kind,
                ..
            } if observed_kind == kind
        ));
    }

    // 3. Set-valued bounded record preserves bounds but refuses smooth point VJP.
    let sv = SaltationTransition::set_valued(
        99,
        0.4,
        2,
        ResetTimeConvention::Terminal,
        EventTransitionKind::Grazing,
        vec![[-0.2, 0.5]],
        "interval envelope around grazing tangency",
    )
    .unwrap();
    assert!(!sv.is_smooth());
    assert!(matches!(
        saltation_vjp(&sv, &[1.0, 0.0], 0.0, |_, _, _| Ok(())),
        Err(SaltationError::NoClaimGeneralizedRequired { .. })
    ));

    // 4. Malformed / NaN / negative floor / cancellation refusals.
    assert!(matches!(
        SaltationTransition::regular(
            1,
            0.0,
            ResetTimeConvention::Continuing,
            vec![1.0],
            vec![1.0],
            vec![1.0],
            0.0,
            vec![],
            vec![0.0],
            -1.0e-3
        ),
        Err(SaltationError::InvalidCrossingFloor { .. })
    ));
    assert!(matches!(
        SaltationTransition::regular(
            1,
            f64::NAN,
            ResetTimeConvention::Continuing,
            vec![1.0],
            vec![1.0],
            vec![1.0],
            0.0,
            vec![],
            vec![0.0],
            0.0
        ),
        Err(SaltationError::NonFiniteInput { field: "event_time" })
    ));

    let mut cancel_sched = HybridAdjointSchedule::new(1, 0).unwrap();
    cancel_sched.push_smooth_step(0, 0.0, 1.0).unwrap();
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
        reverse_hybrid_sweep(&cancel_sched, &[1.0], &mut NoopCb, || true),
        Err(SaltationError::Cancelled)
    ));

    // 5. Mutated/tampered SmoothVerified transition fails closed via recomputed crossing speed.
    let mut tampered = SaltationTransition::regular(
        7,
        0.5,
        ResetTimeConvention::Continuing,
        vec![-2.0, -9.81],
        vec![1.5, -9.81],
        vec![1.0, 0.0],
        0.0,
        vec![0.0],
        vec![0.0, 0.0],
        1.0e-6,
    )
    .expect("initially smooth");
    assert!(tampered.is_smooth());
    tampered.f_minus[0] = 0.0; // makes recomputed crossing speed 0 (grazing & inconsistent!)
    assert!(!tampered.is_smooth());
    assert!(matches!(
        saltation_jvp(&tampered, &[1.0, 0.0], &[0.0], |_, _, _| Ok(())),
        Err(SaltationError::NoClaimGeneralizedRequired {
            kind: EventTransitionKind::Grazing,
            ..
        })
    ));
    assert!(matches!(
        saltation_state_matrix(&tampered, &[1.0, 0.0, 0.0, 1.0]),
        Err(SaltationError::NoClaimGeneralizedRequired {
            kind: EventTransitionKind::Grazing,
            ..
        })
    ));
}
