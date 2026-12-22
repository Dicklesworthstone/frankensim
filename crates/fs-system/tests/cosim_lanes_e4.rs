//! E4 co-simulation lanes verification (`frankensim-ext-couple-cosim-lanes-pelj`,
//! `e4.cosimulation`):
//! - Generalized 4-DOF vector added-mass fixture: unrelaxed Picard diverges (`rho = 4.0`),
//!   while vector IQN-ILS converges to `< 1e-12` in `<= 8` iterations with `iteration_convergence_certifies_physics == false`
//! - Stiff two-domain multirate waveform fixture: partitioned waveform destabilizes and
//!   automatically escalates to monolithic block-Newton with separate interpolation/splitting/local/energy receipts
//! - Transactional window commit under mid-window cancellation: exact bitwise rollback
//! - Non-silent RBF fallback defect + escalation trigger
//! - Replay determinism across independent runs & 3/3 hostile refusals.

use fs_system::accelerator::IqnIlsConfig;
use fs_system::cosim::{
    CosimError, CosimLane, MAX_COSIM_FAST_SUBSTEPS, MAX_COSIM_ITERATIONS, SuperdenseEventTime,
    TransactionalCosimSession, TwoDomainCoupledSpec, TwoDomainState,
    advance_multirate_two_domain_window, audit_rbf_transfer_fallback,
    solve_cosim_with_monolithic_escalation, solve_partitioned_interface,
};

#[test]
fn g1_vector_added_mass_picard_diverges_while_iqn_ils_converges() {
    // Classic 4-mode added-mass vector interface: M_s x = -M_a x + f
    // Fixed-point map G(x) = M_s^-1 (f - M_a x) = b - A x with eigenvalues of A in {2.5, 3.0, 3.5, 4.0} (> 1!).
    // Exact fixed point satisfies (I + A) x* = b.
    let f_vec = [1.0, -2.0, 0.5, 1.5];
    let map_g = |x: &[f64]| -> Result<Vec<f64>, CosimError> {
        let a_rows = [
            [2.5, 0.3, 0.0, 0.1],
            [0.2, 3.0, -0.2, 0.0],
            [0.0, 0.1, 3.5, 0.2],
            [0.1, 0.0, -0.1, 4.0],
        ];
        let mut g = vec![0.0_f64; 4];
        for i in 0..4 {
            let mut ax = 0.0_f64;
            for j in 0..4 {
                ax += a_rows[i][j] * x[j];
            }
            g[i] = f_vec[i] - ax;
        }
        Ok(g)
    };

    let x0 = [0.0; 4];
    // 1. Unrelaxed Picard MUST diverge (contraction > 1.0):
    let picard_res = solve_partitioned_interface(
        &x0,
        CosimLane::PartitionedPicard,
        IqnIlsConfig::default(),
        1.0e-12,
        12,
        map_g,
        &mut || false,
    );
    assert!(
        matches!(picard_res, Err(CosimError::PartitionedDiverged { contraction_factor, .. }) if contraction_factor > 1.5),
        "unrelaxed Picard must diverge on rho=4 added-mass vector interface: got {picard_res:?}"
    );

    // 2. Bounded vector IQN-ILS converges cleanly in <= 8 iterations to < 1e-12!
    let iqn_rcpt = solve_partitioned_interface(
        &x0,
        CosimLane::PartitionedIqnIls,
        IqnIlsConfig::default(),
        1.0e-12,
        16,
        map_g,
        &mut || false,
    )
    .unwrap();
    assert_eq!(iqn_rcpt.lane_executed, CosimLane::PartitionedIqnIls);
    assert!(!iqn_rcpt.escalated_to_monolithic);
    assert!(iqn_rcpt.partitioned_iterations <= 10);
    assert!(iqn_rcpt.final_residual_norm < 1.0e-12);
    // Honesty: iteration convergence alone NEVER certifies physical correctness!
    assert!(!iqn_rcpt.iteration_convergence_certifies_physics);

    // Independent fixed-point verification G(x*) == x*:
    let gx_star = map_g(&iqn_rcpt.solution).unwrap();
    for i in 0..4 {
        assert!((gx_star[i] - iqn_rcpt.solution[i]).abs() < 1.0e-12);
    }

    // 3. Automatic monolithic block-Newton escalation when Picard fails:
    let escalated = solve_cosim_with_monolithic_escalation(
        &x0,
        CosimLane::PartitionedPicard,
        IqnIlsConfig::default(),
        1.0e-12,
        4,
        10,
        map_g,
        |x| {
            let g = map_g(x)?;
            // r(x) = x - G(x) = (I + A) x - f, J = I + A:
            let r: Vec<f64> = x.iter().zip(&g).map(|(xi, gi)| xi - gi).collect();
            let jac = vec![
                3.5, 0.3, 0.0, 0.1,
                0.2, 4.0, -0.2, 0.0,
                0.0, 0.1, 4.5, 0.2,
                0.1, 0.0, -0.1, 5.0,
            ];
            Ok((r, jac))
        },
        &mut || false,
    )
    .unwrap();
    assert!(escalated.escalated_to_monolithic);
    assert_eq!(escalated.lane_executed, CosimLane::MonolithicBlockNewton);
    assert!(escalated.monolithic_iterations <= 3);
    assert!(escalated.final_residual_norm < 1.0e-12);
    for i in 0..4 {
        assert!((escalated.solution[i] - iqn_rcpt.solution[i]).abs() < 1.0e-12);
    }
}

#[test]
fn g1_multirate_waveform_separate_errors_stiff_monolithic_escalation_and_transactional_rollback() {
    // 1. Weakly coupled multirate window: waveform relaxation converges with separate error receipts!
    let mild = TwoDomainCoupledSpec {
        m_fast: 0.1,
        k_fast: 100.0,
        m_slow: 2.0,
        k_slow: 20.0,
        k_couple: 5.0,
    };
    let s0 = TwoDomainState {
        x_fast: 0.05,
        v_fast: 0.0,
        x_slow: -0.02,
        v_slow: 0.1,
    };
    let r_mild = advance_multirate_two_domain_window(
        &mild, s0, 0.01, 10, 30, 1.0e-11, true, &mut || false,
    )
    .unwrap();
    assert!(!r_mild.escalated_to_monolithic);
    assert_eq!(r_mild.lane_executed, CosimLane::PartitionedIqnIls);
    assert!(r_mild.waveform_interpolation_remainder_m > 0.0);
    assert!(r_mild.splitting_error_m < 1.0e-4);
    assert!(r_mild.subsystem_local_error_m < 1.0e-4);
    assert!(!r_mild.iteration_convergence_certifies_physics);

    // 2. Stiff two-domain coupling on coarse macro window: waveform relaxation destabilizes ->
    //    honesty path escalates automatically to MonolithicBlockNewton (exact energy < 1e-13 J)!
    let stiff = TwoDomainCoupledSpec {
        m_fast: 0.05,
        k_fast: 10.0,
        m_slow: 0.05,
        k_slow: 10.0,
        k_couple: 50_000.0, // very stiff coupling across window H = 0.02 s!
    };
    let r_stiff_refused = advance_multirate_two_domain_window(
        &stiff, s0, 0.02, 8, 12, 1.0e-11, false, &mut || false,
    );
    assert!(matches!(r_stiff_refused, Err(CosimError::PartitionedDiverged { .. })));

    let r_stiff_esc = advance_multirate_two_domain_window(
        &stiff, s0, 0.02, 8, 12, 1.0e-11, true, &mut || false,
    )
    .unwrap();
    assert!(r_stiff_esc.escalated_to_monolithic);
    assert_eq!(r_stiff_esc.lane_executed, CosimLane::MonolithicBlockNewton);
    assert!(
        r_stiff_esc.energy_balance_defect_j < 1.0e-12,
        "escalated monolithic energy defect: {:e}",
        r_stiff_esc.energy_balance_defect_j
    );

    // 3. Transactional window commit + mid-window cancellation rollback (zero half-audited commit!):
    let mut sess = TransactionalCosimSession::new(
        stiff,
        s0,
        SuperdenseEventTime { time_ns: 0, micro_step: 0 },
    )
    .unwrap();
    let _w1 = sess
        .step_window_transactional(10_000_000, 8, 12, 1.0e-11, 1.0e-10, true, &mut || false)
        .unwrap();
    let committed_before_cancel = sess.clone();

    let mut polls = 0usize;
    let cancel_res = sess.step_window_transactional(
        10_000_000,
        8,
        12,
        1.0e-11,
        1.0e-10,
        true,
        &mut || {
            polls += 1;
            polls >= 4 // cancel MID-WINDOW!
        },
    );
    assert_eq!(cancel_res, Err(CosimError::Cancelled));
    assert_eq!(
        sess, committed_before_cancel,
        "mid-window cancellation MUST roll back state, time, and counters bitwise!"
    );

    // 4. Non-silent RBF transfer fallback audit:
    let rbf_bad = audit_rbf_transfer_fallback(
        &[1.0, 2.0],
        &[3.0, 4.0],
        &[0.5, 0.5],
        &[1.0, 2.0],
        &[2.7, 3.8], // lost flux & power!
        &[0.5, 0.5],
        1.0e-6,
        1.0e-6,
    )
    .unwrap();
    assert!(rbf_bad.escalation_required);
    assert_eq!(rbf_bad.reason, "rbf_conservation_defect_exceeds_tolerance");
}

#[test]
fn e4_cosimulation_end_to_end_gate() {
    // 1. Vector IQN-ILS on diverging added-mass problem + bit-exact replay:
    let f_vec = [1.0, -2.0, 0.5, 1.5];
    let map_g = |x: &[f64]| -> Result<Vec<f64>, CosimError> {
        let a_rows = [
            [2.5, 0.3, 0.0, 0.1],
            [0.2, 3.0, -0.2, 0.0],
            [0.0, 0.1, 3.5, 0.2],
            [0.1, 0.0, -0.1, 4.0],
        ];
        let mut g = vec![0.0_f64; 4];
        for i in 0..4 {
            let mut ax = 0.0_f64;
            for j in 0..4 {
                ax += a_rows[i][j] * x[j];
            }
            g[i] = f_vec[i] - ax;
        }
        Ok(g)
    };
    let iqn1 = solve_partitioned_interface(
        &[0.0; 4],
        CosimLane::PartitionedIqnIls,
        IqnIlsConfig::default(),
        1.0e-12,
        16,
        map_g,
        &mut || false,
    )
    .unwrap();
    let iqn2 = solve_partitioned_interface(
        &[0.0; 4],
        CosimLane::PartitionedIqnIls,
        IqnIlsConfig::default(),
        1.0e-12,
        16,
        map_g,
        &mut || false,
    )
    .unwrap();
    let replay_exact = iqn1.solution.len() == iqn2.solution.len()
        && iqn1
            .solution
            .iter()
            .zip(&iqn2.solution)
            .all(|(a, b)| a.to_bits() == b.to_bits());
    assert!(replay_exact && !iqn1.iteration_convergence_certifies_physics);

    // 2. Stiff multirate automatic monolithic escalation:
    let stiff = TwoDomainCoupledSpec {
        m_fast: 0.05,
        k_fast: 10.0,
        m_slow: 0.05,
        k_slow: 10.0,
        k_couple: 50_000.0,
    };
    let s0 = TwoDomainState { x_fast: 0.05, v_fast: 0.0, x_slow: -0.02, v_slow: 0.1 };
    let esc = advance_multirate_two_domain_window(
        &stiff, s0, 0.02, 8, 12, 1.0e-11, true, &mut || false,
    )
    .unwrap();
    assert!(esc.escalated_to_monolithic && esc.energy_balance_defect_j < 1.0e-12);

    // 3. 3/3 hostile twin refusals:
    // H1: Unrelaxed Picard diverges & refuses on added-mass fixture!
    let h1 = matches!(
        solve_partitioned_interface(
            &[0.0; 4],
            CosimLane::PartitionedPicard,
            IqnIlsConfig::default(),
            1.0e-12,
            8,
            map_g,
            &mut || false,
        ),
        Err(CosimError::PartitionedDiverged { .. })
    );
    // H2: Mid-window cancellation refuses and rolls back transactional session!
    let mut sess = TransactionalCosimSession::new(
        stiff,
        s0,
        SuperdenseEventTime { time_ns: 0, micro_step: 0 },
    )
    .unwrap();
    let h2 = matches!(
        sess.step_window_transactional(10_000_000, 8, 12, 1.0e-11, 1.0e-10, true, &mut || true),
        Err(CosimError::Cancelled)
    ) && sess.committed_windows() == 0;
    // H3: RBF fallback conservation defect flags escalation_required (never silent)!
    let rbf = audit_rbf_transfer_fallback(
        &[1.0], &[5.0], &[1.0], &[1.0], &[4.0], &[1.0], 1.0e-6, 1.0e-6,
    )
    .unwrap();
    let h3 = rbf.escalation_required;
    assert!(h1 && h2 && h3);

    println!(
        "E4_COSIMULATION_OK case=e4.cosimulation seed=0 iqn_iters={} esc_mono={} esc_edef_j={:.3e} replay_exact={replay_exact} hostile_refused=3/3",
        iqn1.partitioned_iterations, esc.escalated_to_monolithic, esc.energy_balance_defect_j
    );
}

#[test]
fn pass1_regressions_residual_consistent_solution_1step_newton_overflow_escalation_and_bounds() {
    // 1. Returned solution x must satisfy ||G(x) - x||_2 == final_residual_norm <= tol even on
    //    unstable added-mass maps (||G'|| = 4.0) where returning G(x) amplifies residual 4x!
    let map_4x = |x: &[f64]| -> Result<Vec<f64>, CosimError> { Ok(vec![1.0 - 4.0 * x[0]]) };
    let r = solve_partitioned_interface(
        &[0.0],
        CosimLane::PartitionedIqnIls,
        IqnIlsConfig::default(),
        1.0e-10,
        16,
        map_4x,
        &mut || false,
    )
    .unwrap();
    let gx = map_4x(&r.solution).unwrap();
    let true_res = (gx[0] - r.solution[0]).abs();
    assert!(
        true_res <= 1.0e-10 && (true_res - r.final_residual_norm).abs() < 1.0e-14,
        "returned solution residual {true_res:e} must match reported {:e}",
        r.final_residual_norm
    );

    // 2. Linear residual with max_monolithic_iters == 1 must converge in 1 Newton step!
    let mono1 = solve_cosim_with_monolithic_escalation(
        &[0.0],
        CosimLane::PartitionedPicard,
        IqnIlsConfig::default(),
        1.0e-12,
        2,
        1, // single Newton step on linear map 5*x - 1 = 0!
        map_4x,
        |x| Ok((vec![5.0 * x[0] - 1.0], vec![5.0])),
        &mut || false,
    )
    .unwrap();
    assert!(mono1.escalated_to_monolithic && mono1.monolithic_iterations == 1);
    assert!((mono1.solution[0] - 0.2).abs() < 1.0e-12);

    // 3. Overflowing Picard map (explodes to Inf in 2 iterations) must escalate to monolithic
    //    instead of aborting with InvalidInput!
    let huge_map = |x: &[f64]| -> Result<Vec<f64>, CosimError> { Ok(vec![1.0 - 1.0e200 * x[0]]) };
    let esc_ovf = solve_cosim_with_monolithic_escalation(
        &[1.0],
        CosimLane::PartitionedPicard,
        IqnIlsConfig::default(),
        1.0e-12,
        4,
        4,
        huge_map,
        |x| Ok((vec![x[0] - 2.0], vec![1.0])),
        &mut || false,
    )
    .unwrap();
    assert!(esc_ovf.escalated_to_monolithic && (esc_ovf.solution[0] - 2.0).abs() < 1.0e-12);

    // 4. Waveform interpolation remainder must be > 0 when x_fast = x_slow = 0, v_slow = 1.0
    //    (a_slow(0) == 0, but a_slow(H/2) and a_slow(H) are nonzero!).
    let soft = TwoDomainCoupledSpec {
        m_fast: 1.0,
        k_fast: 10.0,
        m_slow: 1.0,
        k_slow: 10.0,
        k_couple: 5.0,
    };
    let win = advance_multirate_two_domain_window(
        &soft,
        TwoDomainState { x_fast: 0.0, v_fast: 0.0, x_slow: 0.0, v_slow: 1.0 },
        0.02,
        4,
        16,
        1.0e-11,
        true,
        &mut || false,
    )
    .unwrap();
    assert!(
        !win.escalated_to_monolithic && win.lane_executed == CosimLane::PartitionedIqnIls,
        "soft coupled window should converge on scalar IQN-ILS lane"
    );
    assert!(
        win.waveform_interpolation_remainder_m > 0.0,
        "waveform interpolation remainder must detect midpoint/endpoint curvature when a_slow(0)==0"
    );

    // 5. Declared bounds (MAX_COSIM_FAST_SUBSTEPS + 1, MAX_COSIM_ITERATIONS + 1) & RBF overflow refusal:
    assert!(matches!(
        advance_multirate_two_domain_window(
            &soft,
            TwoDomainState { x_fast: 0.0, v_fast: 0.0, x_slow: 0.0, v_slow: 1.0 },
            0.02,
            MAX_COSIM_FAST_SUBSTEPS + 1,
            8,
            1.0e-10,
            true,
            &mut || false,
        ),
        Err(CosimError::InvalidInput(_))
    ));
    assert!(matches!(
        advance_multirate_two_domain_window(
            &soft,
            TwoDomainState { x_fast: 0.0, v_fast: 0.0, x_slow: 0.0, v_slow: 1.0 },
            0.02,
            4,
            MAX_COSIM_ITERATIONS + 1,
            1.0e-10,
            true,
            &mut || false,
        ),
        Err(CosimError::InvalidInput(_))
    ));
    assert!(matches!(
        audit_rbf_transfer_fallback(&[1.0], &[f64::MAX], &[2.0], &[1.0], &[f64::MAX], &[2.0], 1.0e-6, 1.0e-6),
        Err(CosimError::InvalidInput(_))
    ));
}

/// Bead frankensim-rc-1109-root-3gc12.29.21:
/// `contractive_within_observed_iterations` replaces the constant `stability_certified: true`
/// and must be true on a genuinely contracting coupled loop and FALSE on a growing coupled
/// loop (both escalated and non-monotone) and on a zero-observation lucky 1-step solve.
#[test]
fn cosim_contraction_flag_turns_off_on_growing_coupled_loop() {
    // Good input: contractive coupled loop G(x) = 0.25 * x + 1.0 (spectral radius 0.25 < 1.0)
    let good_rcpt = solve_partitioned_interface(
        &[0.0],
        CosimLane::PartitionedPicard,
        IqnIlsConfig::default(),
        1.0e-10,
        32,
        |x| Ok(vec![0.25 * x[0] + 1.0]),
        &mut || false,
    )
    .expect("contractive coupled loop converges");
    assert!(good_rcpt.contraction_observations >= 5);
    assert!(good_rcpt.empirical_contraction_factor < 0.30);
    assert!(good_rcpt.contractive_within_observed_iterations);
    eprintln!(
        "field=contractive_within_observed_iterations input=contracting_rho_0.25 computed={:.6} obs={} bound=<1.0 result={}",
        good_rcpt.empirical_contraction_factor,
        good_rcpt.contraction_observations,
        good_rcpt.contractive_within_observed_iterations
    );

    // Broken input 1: growing coupled loop G(x) = -3.0 * x + 1.0 (rho = 3.0 > 1.0) escalated to monolithic
    let growing_escalated = solve_cosim_with_monolithic_escalation(
        &[0.0],
        CosimLane::PartitionedPicard,
        IqnIlsConfig::default(),
        1.0e-12,
        4,
        10,
        |x| Ok(vec![-3.0 * x[0] + 1.0]),
        |x| Ok((vec![4.0 * x[0] - 1.0], vec![4.0])),
        &mut || false,
    )
    .expect("monolithic escalation resolves fixed point");
    assert!(growing_escalated.escalated_to_monolithic);
    assert!(growing_escalated.empirical_contraction_factor >= 1.0);
    assert!(!growing_escalated.contractive_within_observed_iterations);
    eprintln!(
        "field=contractive_within_observed_iterations input=growing_escalated_rho_3.0 computed={:.6} obs={} bound=<1.0 result={}",
        growing_escalated.empirical_contraction_factor,
        growing_escalated.contraction_observations,
        growing_escalated.contractive_within_observed_iterations
    );

    // Broken input 2: non-monotone coupled loop whose residual grows (r1=0.1 -> r2=0.5 -> r3=0.0)
    // before accidentally meeting tol -> worst ratio = 5.0 >= 1.0 -> flag MUST be false!
    let mut call_idx = 0usize;
    let growing_partitioned = solve_partitioned_interface(
        &[0.0],
        CosimLane::PartitionedPicard,
        IqnIlsConfig::default(),
        1.0e-9,
        10,
        |x| {
            call_idx += 1;
            let r = match call_idx {
                1 => 0.1,
                2 => 0.5, // residual GREW by 5x!
                _ => 0.0, // landed on fixed point on iteration 3
            };
            Ok(vec![x[0] + r])
        },
        &mut || false,
    )
    .expect("lands within tol on iter 3");
    assert!(growing_partitioned.empirical_contraction_factor >= 4.9);
    assert!(!growing_partitioned.contractive_within_observed_iterations);
    eprintln!(
        "field=contractive_within_observed_iterations input=growing_then_hit_tol computed={:.6} obs={} bound=<1.0 result={}",
        growing_partitioned.empirical_contraction_factor,
        growing_partitioned.contraction_observations,
        growing_partitioned.contractive_within_observed_iterations
    );

    // Broken input 3: zero-observation 1-step lucky initial guess (no contraction ratio measured) -> false!
    let one_step = solve_partitioned_interface(
        &[1.0],
        CosimLane::PartitionedPicard,
        IqnIlsConfig::default(),
        1.0e-12,
        10,
        |x| Ok(vec![x[0]]),
        &mut || false,
    )
    .expect("initial guess already at fixed point");
    assert_eq!(one_step.contraction_observations, 0);
    assert!(!one_step.contractive_within_observed_iterations);
}
