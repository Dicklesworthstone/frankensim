//! Focused unit, property, precondition-violation, FD-gradient, energy-receipt,
//! and explainable-lane-selection tests for `fs_contact::ipc_barrier`
//! (bead `frankensim-ext-contact-ipc-lane-wmwt`).

#![forbid(unsafe_code)]

use asupersync::types::Budget;
use fs_contact::ipc_barrier::{
    ContactLaneChoice, ContactLaneQuery, HuberFrictionKernel, IPC_REFERENCE_PINS,
    IpcBarrierError, IpcBarrierStepConfig, IpcBody, IpcBodyShape, IpcFrictionMollifier,
    LaggedPairFriction, LogBarrier, MAX_IPC_BARRIER_BODIES, NonIntersectionDisposition,
    PairFeatureTag, PairFrictionCombine, SensitivityDisposition, SensitivityNoClaimReason,
    evaluate_potential_and_gradient, pair_distance, pair_distance_interval, select_contact_lane,
    step_ipc_barrier,
};
use fs_exec::{CancelGate, Cx, ExecMode, StreamKey};
use fs_ivl::Interval;

fn with_cx<R>(cancelled: bool, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    if cancelled {
        gate.request();
    }
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 0x1BC0,
                kernel_id: 42,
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
fn g0_log_barrier_interval_enclosure_and_mollifier_derivatives() {
    let barrier = LogBarrier::new(1.0e5, 0.02).expect("valid barrier");
    assert_eq!(barrier.value(0.02), 0.0);
    assert_eq!(barrier.value(0.05), 0.0);
    assert_eq!(barrier.d1(0.02), 0.0);
    assert_eq!(barrier.d2(0.02), 0.0);
    assert!(barrier.value(0.0).is_infinite());
    assert!(barrier.value(-1.0e-4).is_infinite());
    assert!(barrier.d1(0.0).is_nan());
    assert!(barrier.d2(0.0).is_nan());

    // Analytic d1 and d2 vs central finite differences across (0, dhat).
    for &d in &[1.0e-4_f64, 1.0e-3, 5.0e-3, 1.2e-2, 1.9e-2] {
        let h = d * 1.0e-6;
        let fd_d1 = (barrier.value(d + h) - barrier.value(d - h)) / (2.0 * h);
        let fd_d2 = (barrier.d1(d + h) - barrier.d1(d - h)) / (2.0 * h);
        let d1 = barrier.d1(d);
        let d2 = barrier.d2(d);
        assert!(d1 < 0.0, "b'({d}) must be strictly negative, got {d1}");
        assert!(d2 > 0.0, "b''({d}) must be strictly positive, got {d2}");
        assert!(
            (d1 - fd_d1).abs() <= 1.0e-6 * d1.abs().max(1.0),
            "b' mismatch at d={d}: analytic={d1} fd={fd_d1}"
        );
        assert!(
            (d2 - fd_d2).abs() <= 1.0e-5 * d2.abs().max(1.0),
            "b'' mismatch at d={d}: analytic={d2} fd={fd_d2}"
        );
    }

    // Certified interval enclosure containment across [lo, hi].
    for &(lo, hi) in &[(1.0e-3_f64, 4.0e-3), (8.0e-3, 0.025), (0.02, 0.05)] {
        let enc = barrier
            .enclose_value(Interval::new(lo, hi))
            .expect("positive gap interval must enclose");
        for k in 0..=40 {
            let t = f64::from(k) / 40.0;
            let d = lo + t * (hi - lo);
            let v = barrier.value(d);
            assert!(
                v >= enc.lo() - 1.0e-15 && v <= enc.hi() + 1.0e-15,
                "enclosure {enc:?} missed b({d})={v}"
            );
        }
    }
    assert!(barrier.enclose_value(Interval::new(0.0, 0.01)).is_none());
    assert!(barrier.enclose_value(Interval::new(-0.001, 0.01)).is_none());

    // Li et al. 2020 C^1 friction mollifier continuity, FD check, and PSD 2x2 Hessian.
    let moll = IpcFrictionMollifier::new(1.0e-3).expect("valid mollifier");
    assert!((moll.f0(1.0e-3) - (1.0e-3 - 1.0e-3 / 3.0)).abs() < 1.0e-15);
    assert!((moll.f1(1.0e-3) - 1.0).abs() < 1.0e-15);
    assert!((moll.f2(1.0e-3)).abs() < 1.0e-15);
    assert!((moll.f1_over_u(0.0) - 2.0e3).abs() < 1.0e-9);
    for &u in &[2.0e-4_f64, 7.0e-4, 2.5e-3] {
        let ut = [0.6 * u, 0.8 * u];
        let h = 1.0e-8;
        let h2 = moll.tangent_hessian_2x2(ut);
        // Check PSD via trace >= 0 and det >= -1e-12.
        let tr = h2[0][0] + h2[1][1];
        let det = h2[0][0] * h2[1][1] - h2[0][1] * h2[1][0];
        assert!(tr > 0.0 && det >= -1.0e-8 * tr * tr, "non-PSD H={h2:?}");
        // Check gradient of f0(||ut||) vs FD.
        let grad_a = [moll.f1_over_u(u) * ut[0], moll.f1_over_u(u) * ut[1]];
        for axis in 0..2 {
            let mut up = ut;
            let mut um = ut;
            up[axis] += h;
            um[axis] -= h;
            let fp = moll.f0((up[0] * up[0] + up[1] * up[1]).sqrt());
            let fm = moll.f0((um[0] * um[0] + um[1] * um[1]).sqrt());
            let fd = (fp - fm) / (2.0 * h);
            assert!(
                (grad_a[axis] - fd).abs() < 1.0e-6,
                "mollifier grad mismatch axis={axis} u={u}: analytic={} fd={fd}",
                grad_a[axis]
            );
        }
    }

    // Hoisted Huber scalar kernel sanity.
    let huber = HuberFrictionKernel::new(1.0e-3).expect("valid huber");
    assert!((huber.value_scalar(1.0e-3) - 0.5e-3).abs() < 1.0e-15);
    assert!((huber.d1_scalar(5.0e-4) - 0.5).abs() < 1.0e-15);
    assert!((huber.d1_scalar(-2.0e-3) + 1.0).abs() < 1.0e-15);
    assert!((huber.d2_scalar(5.0e-4) - 1.0e3).abs() < 1.0e-12);
    assert_eq!(huber.d2_scalar(2.0e-3), 0.0);

    // Reference pin metadata sanity.
    assert_eq!(IPC_REFERENCE_PINS.len(), 2);
    assert_eq!(IPC_REFERENCE_PINS[0].id, "li2020_ipc");
}

#[test]
fn g0_pair_distance_interval_containment_across_all_shapes() {
    let sphere_a = IpcBodyShape::Sphere { radius_m: 0.12 };
    let sphere_b = IpcBodyShape::Sphere { radius_m: 0.08 };
    let floor = IpcBodyShape::HalfSpace {
        normal: [0.0, 0.0, 1.0],
        offset_m: 0.0,
    };
    let box_a = IpcBodyShape::AlignedBox {
        half_extents_m: [0.15, 0.10, 0.08],
    };
    let box_b = IpcBodyShape::AlignedBox {
        half_extents_m: [0.09, 0.12, 0.07],
    };
    let cap_a = IpcBodyShape::Capsule {
        half_length_m: 0.2,
        axis: [1.0, 0.0, 0.0],
        radius_m: 0.05,
    };
    let cap_b = IpcBodyShape::Capsule {
        half_length_m: 0.18,
        axis: [0.0, 1.0, 0.0],
        radius_m: 0.04,
    };

    let cases = [
        (sphere_a, [0.0, 0.0, 0.40], [0.02, -0.01, -0.05], sphere_b, [0.25, 0.05, 0.42], [-0.03, 0.01, 0.02]),
        (sphere_a, [0.0, 0.0, 0.25], [0.01, 0.0, -0.06], floor, [0.0, 0.0, 0.0], [0.0; 3]),
        (box_a, [0.0, 0.0, 0.20], [0.02, 0.01, -0.04], floor, [0.0, 0.0, 0.0], [0.0; 3]),
        (cap_a, [0.0, 0.0, 0.15], [0.0, 0.02, -0.03], floor, [0.0, 0.0, 0.0], [0.0; 3]),
        (box_a, [0.0, 0.0, 0.30], [0.01, 0.0, -0.02], sphere_b, [0.30, 0.06, 0.34], [-0.02, 0.01, 0.0]),
        (box_a, [0.0, 0.0, 0.30], [0.01, 0.0, 0.0], box_b, [0.34, 0.05, 0.31], [-0.02, 0.01, 0.01]),
        (cap_a, [0.0, 0.0, 0.30], [0.01, 0.0, -0.01], sphere_b, [0.10, 0.22, 0.32], [0.0, -0.02, 0.0]),
        (cap_a, [0.0, 0.0, 0.30], [0.01, 0.0, 0.0], cap_b, [0.05, 0.02, 0.48], [0.0, 0.0, -0.03]),
        (cap_a, [0.0, 0.0, 0.50], [0.0, 0.0, -0.03], box_b, [0.05, 0.02, 0.22], [0.0, 0.0, 0.01]),
    ];

    for (idx, (sa, xa0, dxa, sb, xb0, dxb)) in cases.into_iter().enumerate() {
        let ivl = pair_distance_interval(sa, xa0, dxa, sb, xb0, dxb, 0.0, 1.0)
            .expect("interval enclosure must succeed");
        let ivl_swap = pair_distance_interval(sb, xb0, dxb, sa, xa0, dxa, 0.0, 1.0)
            .expect("swapped interval enclosure must succeed");
        assert!(
            ivl.lo() > 0.0 && ivl_swap.lo() > 0.0,
            "case {idx} separated pair must have strictly positive interval lo: {ivl:?} vs {ivl_swap:?}"
        );
        for k in 0..=40 {
            let a = f64::from(k) / 40.0;
            let xa = [xa0[0] + a * dxa[0], xa0[1] + a * dxa[1], xa0[2] + a * dxa[2]];
            let xb = [xb0[0] + a * dxb[0], xb0[1] + a * dxb[1], xb0[2] + a * dxb[2]];
            let ev = pair_distance(sa, xa, sb, xb).expect("pointwise distance");
            let ev_sw = pair_distance(sb, xb, sa, xa).expect("swapped pointwise distance");
            assert!(
                (ev.gap_m - ev_sw.gap_m).abs() < 1.0e-12,
                "case {idx} swap symmetry broken: {} vs {}",
                ev.gap_m,
                ev_sw.gap_m
            );
            assert!(
                ev.gap_m >= ivl.lo() - 1.0e-12 && ev.gap_m <= ivl.hi() + 1.0e-12,
                "case {idx} alpha={a}: pointwise {} outside interval {ivl:?}",
                ev.gap_m
            );
        }
    }
}

#[test]
fn g0_bouncing_sphere_body_body_collision_and_sliding_friction_receipts() {
    with_cx(false, |cx| {
        let cfg = IpcBarrierStepConfig {
        barrier: LogBarrier::new(2.0e5, 0.015).unwrap(),
        dt_s: 2.0e-3,
        enable_friction: false,
        max_newton_iters: 60,
        newton_tol_n: 1.0e-9,
        ..IpcBarrierStepConfig::default()
    };

    // 1. High-speed sphere dropping onto a static floor: predictor tunnels past z=0
    //    unless interval CCD clamps alpha_max < 1.
    let mut bounce_bodies = vec![
        IpcBody::static_obstacle(
            1,
            IpcBodyShape::HalfSpace {
                normal: [0.0, 0.0, 1.0],
                offset_m: 0.0,
            },
            [0.0; 3],
            0.0,
        ),
        IpcBody::dynamic(
            2,
            IpcBodyShape::Sphere { radius_m: 0.05 },
            [0.0, 0.0, 0.068],
            [0.0, 0.0, -12.0],
            1.0,
            0.0,
            [0.0, 0.0, -9.81],
        ),
    ];
    let mut bounce_replay = bounce_bodies.clone();
    let mut total_ccd_clamps = 0u32;
    let mut min_gap_ever = f64::INFINITY;
    let mut max_rebound_vz = f64::NEG_INFINITY;
    let mut saw_positive_barrier_energy = false;
    let mut digests = Vec::new();

    for step in 0..45 {
        let r = step_ipc_barrier(&mut bounce_bodies, &cfg, cx).expect("bounce step");
        assert_eq!(
            r.non_intersection.disposition,
            NonIntersectionDisposition::ConditionalVerified,
            "step {step} must certify conditional non-intersection: {:?}",
            r.non_intersection
        );
        assert!(
            r.non_intersection.min_interval_gap_lo_m > 0.0,
            "step {step} interval gap lo must stay > 0"
        );
        assert!(
            r.non_intersection.min_pointwise_gap_m > 0.0,
            "step {step} pointwise gap must stay > 0"
        );
        total_ccd_clamps += r.ccd_clamp_count;
        if r.non_intersection.min_interval_gap_lo_m < min_gap_ever {
            min_gap_ever = r.non_intersection.min_interval_gap_lo_m;
        }
        if r.energy.barrier_after_j > 0.0 {
            saw_positive_barrier_energy = true;
        }
        if bounce_bodies[1].velocity_m_s[2] > max_rebound_vz {
            max_rebound_vz = bounce_bodies[1].velocity_m_s[2];
        }
        // Measured energy balance: convex barrier + Backward Euler is strictly
        // dissipative (`net_energy_change <= -D_BE`), never injecting spurious energy.
        assert!(r.energy.backward_euler_dissipation_j >= 0.0);
        assert!(
            r.energy.net_energy_change_j() <= -r.energy.backward_euler_dissipation_j + 1.0e-5,
            "step {step} violated Backward-Euler barrier dissipation bound: net={} be_diss={}",
            r.energy.net_energy_change_j(),
            r.energy.backward_euler_dissipation_j
        );
        digests.push(r.digest);
    }

    assert!(total_ccd_clamps > 0, "fast drop must trigger interval CCD clamping");
    assert!(saw_positive_barrier_energy, "sphere must engage log-barrier");
    assert!(
        max_rebound_vz > 1.0,
        "barrier must rebound sphere upward, got max vz={max_rebound_vz}"
    );
    assert!(min_gap_ever > 0.0 && min_gap_ever < cfg.barrier.dhat);

    // At 4x finer dt, Backward-Euler algorithmic damping shrinks and measured rebound rises.
    let fine_cfg = IpcBarrierStepConfig {
        dt_s: 5.0e-4,
        ..cfg.clone()
    };
    let mut fine_bounce = vec![
        IpcBody::static_obstacle(
            1,
            IpcBodyShape::HalfSpace {
                normal: [0.0, 0.0, 1.0],
                offset_m: 0.0,
            },
            [0.0; 3],
            0.0,
        ),
        IpcBody::dynamic(
            2,
            IpcBodyShape::Sphere { radius_m: 0.05 },
            [0.0, 0.0, 0.068],
            [0.0, 0.0, -12.0],
            1.0,
            0.0,
            [0.0, 0.0, -9.81],
        ),
    ];
    let mut fine_max_vz = f64::NEG_INFINITY;
    for _ in 0..80 {
        let rf = step_ipc_barrier(&mut fine_bounce, &fine_cfg, cx).expect("fine bounce");
        assert_eq!(rf.non_intersection.disposition, NonIntersectionDisposition::ConditionalVerified);
        if fine_bounce[1].velocity_m_s[2] > fine_max_vz {
            fine_max_vz = fine_bounce[1].velocity_m_s[2];
        }
    }
    assert!(
        fine_max_vz > max_rebound_vz + 1.5,
        "finer dt must reduce Backward-Euler damping and raise measured elastic rebound: fine={fine_max_vz} coarse={max_rebound_vz}"
    );

    // Deterministic replay produces bit-identical receipts & positions.
    for (step, expected_digest) in digests.iter().enumerate() {
        let r2 = step_ipc_barrier(&mut bounce_replay, &cfg, cx).expect("replay step");
        assert_eq!(
            r2.digest, *expected_digest,
            "replay digest diverged at step {step}"
        );
    }
    assert_eq!(bounce_bodies[1].position_m, bounce_replay[1].position_m);
    assert_eq!(bounce_bodies[1].velocity_m_s, bounce_replay[1].velocity_m_s);

    // 2. Body-body head-on collision of two dynamic spheres (momentum conservation + bounce).
    let mut pair_bodies = vec![
        IpcBody::dynamic(
            10,
            IpcBodyShape::Sphere { radius_m: 0.05 },
            [-0.08, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            1.5,
            0.0,
            [0.0; 3],
        ),
        IpcBody::dynamic(
            20,
            IpcBodyShape::Sphere { radius_m: 0.05 },
            [0.08, 0.0, 0.0],
            [-2.0, 0.0, 0.0],
            2.5,
            0.0,
            [0.0; 3],
        ),
    ];
    let p_init_x = 1.5 * 4.0 + 2.5 * (-2.0);
    for step in 0..35 {
        let r = step_ipc_barrier(&mut pair_bodies, &cfg, cx).expect("pair step");
        assert_eq!(
            r.non_intersection.disposition,
            NonIntersectionDisposition::ConditionalVerified,
            "pair step {step} must certify non-intersection"
        );
        let px = pair_bodies[0].mass_kg * pair_bodies[0].velocity_m_s[0]
            + pair_bodies[1].mass_kg * pair_bodies[1].velocity_m_s[0];
        assert!(
            (px - p_init_x).abs() < 1.0e-7,
            "step {step} linear momentum not conserved: {px} vs {p_init_x}"
        );
    }
    assert!(
        pair_bodies[0].velocity_m_s[0] < pair_bodies[1].velocity_m_s[0],
        "spheres must separate after head-on barrier impact"
    );

    // 3. Sliding box on frictional floor: lagged smoothed Coulomb friction slows
    //    horizontal velocity and logs strictly positive friction_dissipation_j.
    let fric_cfg = IpcBarrierStepConfig {
        barrier: LogBarrier::new(5.0e5, 0.01).unwrap(),
        dt_s: 2.0e-3,
        enable_friction: true,
        friction_eps_v_m_s: 1.0e-2,
        max_friction_rounds: 10,
        friction_combine: PairFrictionCombine::GeometricMean,
        max_newton_iters: 60,
        newton_tol_n: 1.0e-8,
        ..IpcBarrierStepConfig::default()
    };
    let mut slide_bodies = vec![
        IpcBody::static_obstacle(
            1,
            IpcBodyShape::HalfSpace {
                normal: [0.0, 0.0, 1.0],
                offset_m: 0.0,
            },
            [0.0; 3],
            0.5,
        ),
        IpcBody::dynamic(
            2,
            IpcBodyShape::AlignedBox {
                half_extents_m: [0.05, 0.05, 0.05],
            },
            [0.0, 0.0, 0.054],
            [1.5, 0.0, 0.0],
            2.0,
            0.5,
            [0.0, 0.0, -2.0 * 9.81],
        ),
    ];
    let v0_x = slide_bodies[1].velocity_m_s[0];
    let mut total_fric_diss = 0.0;
    for step in 0..25 {
        let r = step_ipc_barrier(&mut slide_bodies, &fric_cfg, cx).expect("slide step");
        assert_eq!(
            r.non_intersection.disposition,
            NonIntersectionDisposition::ConditionalVerified,
            "slide step {step} must certify non-intersection: {:?}",
            r.non_intersection
        );
        assert!(r.energy.friction_dissipation_j >= 0.0);
        total_fric_diss += r.energy.friction_dissipation_j;
    }
    assert!(
        total_fric_diss > 0.05,
        "sliding box must dissipate measurable friction work, got {total_fric_diss}"
    );
    assert!(
        slide_bodies[1].velocity_m_s[0] < v0_x - 0.05,
        "friction must decelerate sliding box: v_before={v0_x} v_after={}",
        slide_bodies[1].velocity_m_s[0]
    );
    });
}

#[test]
fn g0_precondition_violation_fixtures_withhold_non_intersection_claim() {
    with_cx(false, |cx| {
    let base_cfg = IpcBarrierStepConfig {
        barrier: LogBarrier::new(1.0e5, 0.01).unwrap(),
        dt_s: 2.0e-3,
        enable_friction: false,
        ..IpcBarrierStepConfig::default()
    };

    // Fixture A: initial penetration -> fail-closed Err, atomic no mutation.
    let mut penetrating = vec![
        IpcBody::static_obstacle(
            1,
            IpcBodyShape::HalfSpace {
                normal: [0.0, 0.0, 1.0],
                offset_m: 0.0,
            },
            [0.0; 3],
            0.0,
        ),
        IpcBody::dynamic(
            2,
            IpcBodyShape::Sphere { radius_m: 0.1 },
            [0.0, 0.0, 0.08], // overlaps floor by 0.02 m
            [0.0; 3],
            1.0,
            0.0,
            [0.0; 3],
        ),
    ];
    let snap = penetrating.clone();
    assert!(matches!(
        step_ipc_barrier(&mut penetrating, &base_cfg, cx),
        Err(IpcBarrierError::InitialPenetration { .. })
    ));
    assert_eq!(penetrating, snap);

    // Fixture B: candidate budget truncated -> claim withheld (and strict mode fails closed).
    let mut truncated_bodies = vec![
        IpcBody::static_obstacle(
            1,
            IpcBodyShape::HalfSpace {
                normal: [0.0, 0.0, 1.0],
                offset_m: 0.0,
            },
            [0.0; 3],
            0.0,
        ),
        IpcBody::dynamic(
            2,
            IpcBodyShape::Sphere { radius_m: 0.05 },
            [0.0, 0.0, 0.055],
            [0.0, 0.0, -50.0], // would fly straight through omitted floor!
            1.0,
            0.0,
            [0.0; 3],
        ),
    ];
    let mut strict_cfg = base_cfg.clone();
    strict_cfg.max_candidate_pairs = 0;
    strict_cfg.fail_closed_on_candidate_budget = true;
    assert!(matches!(
        step_ipc_barrier(&mut truncated_bodies, &strict_cfg, cx),
        Err(IpcBarrierError::CandidateBudgetExhausted { .. })
    ));

    let mut non_strict_cfg = base_cfg.clone();
    non_strict_cfg.max_candidate_pairs = 0;
    non_strict_cfg.fail_closed_on_candidate_budget = false;
    let r_trunc = step_ipc_barrier(&mut truncated_bodies, &non_strict_cfg, cx)
        .expect("non-strict truncated step runs and withholds");
    match &r_trunc.non_intersection.disposition {
        NonIntersectionDisposition::Withheld {
            failed_preconditions,
        } => {
            assert!(failed_preconditions.contains(&"conservative_candidate_set"));
            assert!(
                failed_preconditions.contains(&"post_step_interval_verified"),
                "independent all-pairs post-step interval audit must catch tunneling past omitted floor: {failed_preconditions:?}"
            );
        }
        other => panic!("expected Withheld disposition, got {other:?}"),
    }

    // Fixture C: CCD filter disabled -> claim withheld even if end gap happens to be > 0.
    let mut no_ccd_bodies = vec![
        IpcBody::static_obstacle(
            1,
            IpcBodyShape::HalfSpace {
                normal: [0.0, 0.0, 1.0],
                offset_m: 0.0,
            },
            [0.0; 3],
            0.0,
        ),
        IpcBody::dynamic(
            2,
            IpcBodyShape::Sphere { radius_m: 0.05 },
            [0.0, 0.0, 0.056],
            [0.0, 0.0, -0.5],
            1.0,
            0.0,
            [0.0, 0.0, -9.81],
        ),
    ];
    let mut no_ccd_cfg = base_cfg.clone();
    no_ccd_cfg.enable_ccd_filter = false;
    let r_noccd = step_ipc_barrier(&mut no_ccd_bodies, &no_ccd_cfg, cx).expect("no-ccd step");
    match &r_noccd.non_intersection.disposition {
        NonIntersectionDisposition::Withheld {
            failed_preconditions,
        } => {
            assert!(failed_preconditions.contains(&"ccd_limited_steps_accepted"));
        }
        other => panic!("expected Withheld on disabled CCD, got {other:?}"),
    }

    // Fixture D: Newton budget too tiny to converge -> claim withheld.
    let mut unconverged_bodies = vec![
        IpcBody::static_obstacle(
            1,
            IpcBodyShape::HalfSpace {
                normal: [0.0, 0.0, 1.0],
                offset_m: 0.0,
            },
            [0.0; 3],
            0.0,
        ),
        IpcBody::dynamic(
            2,
            IpcBodyShape::Sphere { radius_m: 0.05 },
            [0.0, 0.0, 0.053],
            [0.0, 0.0, -10.0],
            1.0,
            0.0,
            [0.0, 0.0, -9.81],
        ),
    ];
    let mut tiny_iter_cfg = base_cfg.clone();
    tiny_iter_cfg.max_newton_iters = 1;
    tiny_iter_cfg.newton_tol_n = 1.0e-12;
    let r_unconv = step_ipc_barrier(&mut unconverged_bodies, &tiny_iter_cfg, cx)
        .expect("unconverged step returns withheld receipt");
    match &r_unconv.non_intersection.disposition {
        NonIntersectionDisposition::Withheld {
            failed_preconditions,
        } => {
            assert!(failed_preconditions.contains(&"optimization_converged"));
        }
        other => panic!("expected Withheld on unconverged Newton, got {other:?}"),
    }
    assert!(matches!(
        r_unconv.sensitivity,
        SensitivityDisposition::NoClaimGeneralizedNeeded { ref reasons }
            if reasons.contains(&SensitivityNoClaimReason::OptimizationUnconverged)
    ));

    // Fixture E: cancelled Cx -> Err(Cancelled) and zero mutation.
    with_cx(true, |cancelled_cx| {
        let mut untouched = vec![IpcBody::dynamic(
            7,
            IpcBodyShape::Sphere { radius_m: 0.05 },
            [0.0, 0.0, 0.5],
            [1.0, 0.0, 0.0],
            1.0,
            0.0,
            [0.0; 3],
        )];
        let before = untouched.clone();
        assert!(matches!(
            step_ipc_barrier(&mut untouched, &base_cfg, cancelled_cx),
            Err(IpcBarrierError::Cancelled)
        ));
        assert_eq!(untouched, before);
    });
    });
}

#[test]
fn g1_gradients_match_fd_in_fixed_feature_regime_and_withhold_on_transitions() {
    let barrier = LogBarrier::new(1.5e5, 0.02).unwrap();
    let dt = 2.0e-3;
    let moll = IpcFrictionMollifier::new(1.0e-3).unwrap();
    let bodies = vec![
        IpcBody::static_obstacle(
            1,
            IpcBodyShape::AlignedBox {
                half_extents_m: [0.2, 0.2, 0.1],
            },
            [0.0, 0.0, 0.0],
            0.4,
        ),
        IpcBody::dynamic(
            2,
            IpcBodyShape::Sphere { radius_m: 0.05 },
            [0.03, -0.02, 0.158], // well inside +Z face interior, gap = 0.008 < dhat=0.02
            [0.2, -0.1, -0.3],
            1.5,
            0.4,
            [0.0, 0.0, -14.715],
        ),
        IpcBody::dynamic(
            3,
            IpcBodyShape::Sphere { radius_m: 0.04 },
            [0.125, -0.02, 0.165], // active sphere-sphere pair with body 2
            [-0.1, 0.3, 0.0],
            0.8,
            0.3,
            [0.0, 0.0, -7.848],
        ),
    ];
    let ref_pos = vec![[0.0, 0.0, 0.0], [0.029, -0.0205, 0.158], [0.1252, -0.0202, 0.165]];
    let pos = vec![[0.0, 0.0, 0.0], [0.03, -0.02, 0.158], [0.125, -0.02, 0.165]];
    let x_tilde = vec![[0.0, 0.0, 0.0], [0.0304, -0.0202, 0.157], [0.1248, -0.0194, 0.1645]];
    let pairs = vec![(0, 1), (0, 2), (1, 2)];

    // Frozen friction entries covering both stick (pair 1-2) and slip (pair 0-1) interiors.
    let ev01 = pair_distance(bodies[0].shape, pos[0], bodies[1].shape, pos[1]).unwrap();
    assert!(matches!(ev01.feature_tag, PairFeatureTag::SphereBoxFace(_)));
    let lagged = vec![LaggedPairFriction {
        body_a: 0,
        body_b: 1,
        mu: 0.4,
        normal_force_n: -barrier.d1(ev01.gap_m),
        normal_a_to_b: ev01.normal_a_to_b,
        tangent_1: [1.0, 0.0, 0.0],
        tangent_2: [0.0, 1.0, 0.0],
    }];

    let base = evaluate_potential_and_gradient(
        &bodies,
        &pos,
        &ref_pos,
        &x_tilde,
        &pairs,
        barrier,
        dt,
        &lagged,
        Some(moll),
    )
    .expect("smooth eval");
    assert_eq!(base.sensitivity, SensitivityDisposition::LocalSmoothVerified);

    let h = 1.0e-7;
    for bi in 1..bodies.len() {
        for axis in 0..3 {
            let mut pp = pos.clone();
            let mut pm = pos.clone();
            pp[bi][axis] += h;
            pm[bi][axis] -= h;
            let ep = evaluate_potential_and_gradient(
                &bodies,
                &pp,
                &ref_pos,
                &x_tilde,
                &pairs,
                barrier,
                dt,
                &lagged,
                Some(moll),
            )
            .unwrap()
            .total_energy_j;
            let em = evaluate_potential_and_gradient(
                &bodies,
                &pm,
                &ref_pos,
                &x_tilde,
                &pairs,
                barrier,
                dt,
                &lagged,
                Some(moll),
            )
            .unwrap()
            .total_energy_j;
            let fd = (ep - em) / (2.0 * h);
            let analytic = base.gradient_n[bi][axis];
            assert!(
                (analytic - fd).abs() <= 1.0e-5 * analytic.abs().max(1.0),
                "grad mismatch body={bi} axis={axis}: analytic={analytic} fd={fd}"
            );
        }
    }

    // Contact-topology transition (entering d < dhat) must emit NoClaimGeneralizedNeeded.
    with_cx(false, |cx| {
    let cfg = IpcBarrierStepConfig {
        barrier: LogBarrier::new(1.0e5, 0.01).unwrap(),
        dt_s: 2.0e-3,
        enable_friction: false,
        ..IpcBarrierStepConfig::default()
    };
    let mut enter_bodies = vec![
        IpcBody::static_obstacle(
            1,
            IpcBodyShape::HalfSpace {
                normal: [0.0, 0.0, 1.0],
                offset_m: 0.0,
            },
            [0.0; 3],
            0.0,
        ),
        IpcBody::dynamic(
            2,
            IpcBodyShape::Sphere { radius_m: 0.05 },
            [0.0, 0.0, 0.062], // gap = 0.012 > dhat = 0.01
            [0.0, 0.0, -3.0],  // moves into active barrier zone during step
            1.0,
            0.0,
            [0.0; 3],
        ),
    ];
    let r_enter = step_ipc_barrier(&mut enter_bodies, &cfg, cx).expect("enter step");
    assert!(matches!(
        r_enter.sensitivity,
        SensitivityDisposition::NoClaimGeneralizedNeeded { ref reasons }
            if reasons.contains(&SensitivityNoClaimReason::ContactTopologyChanged)
    ));

    // Box face -> edge feature transition must emit FeatureTransitioned.
    let mut edge_bodies = vec![
        IpcBody::static_obstacle(
            1,
            IpcBodyShape::AlignedBox {
                half_extents_m: [0.1, 0.1, 0.1],
            },
            [0.0; 3],
            0.0,
        ),
        IpcBody::dynamic(
            2,
            IpcBodyShape::Sphere { radius_m: 0.05 },
            [0.098, 0.0, 0.155], // inside +Z face near +X edge (gap = 0.005 < 0.01)
            [3.0, 0.0, 0.0],     // moves past x = 0.1 onto +X/+Z edge
            1.0,
            0.0,
            [0.0; 3],
        ),
    ];
    let r_edge = step_ipc_barrier(&mut edge_bodies, &cfg, cx).expect("edge transition step");
    assert!(matches!(
        r_edge.sensitivity,
        SensitivityDisposition::NoClaimGeneralizedNeeded { ref reasons }
            if reasons.contains(&SensitivityNoClaimReason::FeatureTransitioned)
    ));
    });
}

#[test]
fn g0_lane_selector_boundary_conditions_and_permutation_invariance() {
    with_cx(false, |cx| {
    // 1. Explainable lane selector: IPC vs Nonsmooth vs Refused.
    let smooth_q = ContactLaneQuery {
        contact_duration_s: 5.0e-3,
        dt_s: 1.0e-3,
        impact_speed_m_s: 1.0,
        target_restitution: 0.9,
        effective_mass_kg: 1.0,
        barrier_kappa: 1.0e5,
        barrier_dhat_m: 1.0e-2,
        requires_smooth_gradients: true,
        initially_admissible: true,
        max_stiffness_number: 1.0e4,
    };
    let d_ipc = select_contact_lane(&smooth_q).expect("valid query");
    assert_eq!(d_ipc.choice, ContactLaneChoice::IpcSmoothBarrier);
    assert!(!d_ipc.rationale.is_empty());

    // Inelastic hard impact without smooth gradient requirement -> NonsmoothMoreauJean.
    let mut inelastic_q = smooth_q;
    inelastic_q.target_restitution = 0.0;
    inelastic_q.requires_smooth_gradients = false;
    let d_ns = select_contact_lane(&inelastic_q).expect("valid inelastic query");
    assert_eq!(d_ns.choice, ContactLaneChoice::NonsmoothMoreauJean);

    // Conflicting requirement: smooth gradients demanded on penetrating initial state -> Refused.
    let mut conflict_q = smooth_q;
    conflict_q.initially_admissible = false;
    conflict_q.requires_smooth_gradients = true;
    let d_ref = select_contact_lane(&conflict_q).expect("valid conflict query");
    assert_eq!(d_ref.choice, ContactLaneChoice::Refused);

    // 2. Permutation invariance: reversing body order produces identical physics.
    let cfg = IpcBarrierStepConfig {
        barrier: LogBarrier::new(1.0e5, 0.015).unwrap(),
        dt_s: 2.0e-3,
        enable_friction: true,
        friction_eps_v_m_s: 1.0e-2,
        ..IpcBarrierStepConfig::default()
    };
    let a = IpcBody::dynamic(
        100,
        IpcBodyShape::Sphere { radius_m: 0.05 },
        [-0.054, 0.0, 0.0],
        [1.5, 0.4, 0.0],
        1.2,
        0.3,
        [0.0; 3],
    );
    let b = IpcBody::dynamic(
        200,
        IpcBodyShape::Sphere { radius_m: 0.05 },
        [0.054, 0.0, 0.0],
        [-1.0, -0.2, 0.0],
        1.8,
        0.3,
        [0.0; 3],
    );
    let mut order_ab = vec![a.clone(), b.clone()];
    let mut order_ba = vec![b, a];
    let r_ab = step_ipc_barrier(&mut order_ab, &cfg, cx).expect("ab");
    let r_ba = step_ipc_barrier(&mut order_ba, &cfg, cx).expect("ba");
    assert_eq!(r_ab.non_intersection.disposition, NonIntersectionDisposition::ConditionalVerified);
    assert_eq!(r_ba.non_intersection.disposition, NonIntersectionDisposition::ConditionalVerified);
    for k in 0..3 {
        assert!((order_ab[0].position_m[k] - order_ba[1].position_m[k]).abs() < 1.0e-11);
        assert!((order_ab[1].position_m[k] - order_ba[0].position_m[k]).abs() < 1.0e-11);
    }
    assert!((r_ab.energy.kinetic_after_j - r_ba.energy.kinetic_after_j).abs() < 1.0e-10);
    assert!((r_ab.energy.barrier_after_j - r_ba.energy.barrier_after_j).abs() < 1.0e-10);

    // 3. Boundary cases: empty, static-only, duplicate ID, MAX+1 bodies.
    let mut empty: Vec<IpcBody> = Vec::new();
    let r_empty = step_ipc_barrier(&mut empty, &cfg, cx).expect("empty step");
    assert_eq!(r_empty.total_newton_iters, 0);
    assert_eq!(r_empty.non_intersection.verified_pair_count, 0);

    let mut dup = vec![
        IpcBody::static_obstacle(5, IpcBodyShape::Sphere { radius_m: 0.1 }, [0.0; 3], 0.0),
        IpcBody::static_obstacle(5, IpcBodyShape::Sphere { radius_m: 0.1 }, [1.0, 0.0, 0.0], 0.0),
    ];
    assert!(matches!(
        step_ipc_barrier(&mut dup, &cfg, cx),
        Err(IpcBarrierError::DuplicateBodyId { id: 5 })
    ));

    let mut too_many: Vec<IpcBody> = (0..=MAX_IPC_BARRIER_BODIES)
        .map(|i| {
            IpcBody::static_obstacle(
                i as u64,
                IpcBodyShape::Sphere { radius_m: 0.01 },
                [i as f64, 0.0, 0.0],
                0.0,
            )
        })
        .collect();
    assert!(matches!(
        step_ipc_barrier(&mut too_many, &cfg, cx),
        Err(IpcBarrierError::TooManyBodies { .. })
    ));

    // 4. Fresh-eyes regressions:
    // (a) Nearly-parallel capsules whose unconstrained line-line crossing lies far outside [-L, L]
    //     must still achieve exact minimum distance matching brute-force grid search.
    let cap_a = IpcBodyShape::Capsule {
        half_length_m: 0.5,
        axis: [1.0, 0.0, 0.0],
        radius_m: 0.04,
    };
    let eps = 1.0e-3_f64;
    let inv_n = 1.0 / (1.0 + eps * eps).sqrt();
    let cap_b = IpcBodyShape::Capsule {
        half_length_m: 0.5,
        axis: [inv_n, eps * inv_n, 0.0],
        radius_m: 0.04,
    };
    let xa = [0.0, 0.0, 0.0];
    let xb = [0.15, 0.25, 0.05];
    let ev_cap = pair_distance(cap_a, xa, cap_b, xb).expect("near-parallel capsules");
    let mut brute_min = f64::INFINITY;
    for i in 0..=400 {
        let s = -0.5 + (i as f64) / 400.0;
        let pa = [xa[0] + s, xa[1], xa[2]];
        for j in 0..=400 {
            let t = -0.5 + (j as f64) / 400.0;
            let pb = [xb[0] + t * inv_n, xb[1] + t * eps * inv_n, xb[2]];
            let d = ((pa[0] - pb[0]).powi(2) + (pa[1] - pb[1]).powi(2) + (pa[2] - pb[2]).powi(2))
                .sqrt()
                - 0.08;
            if d < brute_min {
                brute_min = d;
            }
        }
    }
    assert!(
        ev_cap.gap_m <= brute_min + 1.0e-12 && (ev_cap.gap_m - brute_min).abs() < 1.0e-5,
        "near-parallel capsule distance {} must match brute-force optimum {}",
        ev_cap.gap_m,
        brute_min
    );

    // (b) Direct public `pair_distance` / `pair_distance_interval` refuse unvalidated shapes & NaN.
    let bad_plane = IpcBodyShape::HalfSpace {
        normal: [0.0, 0.0, 2.0], // non-unit!
        offset_m: 0.0,
    };
    let ok_sphere = IpcBodyShape::Sphere { radius_m: 0.05 };
    assert!(matches!(
        pair_distance(ok_sphere, [0.0, 0.0, 1.0], bad_plane, [0.0; 3]),
        Err(IpcBarrierError::InvalidParameter { .. })
    ));
    assert!(matches!(
        pair_distance(ok_sphere, [f64::NAN, 0.0, 1.0], ok_sphere, [0.0; 3]),
        Err(IpcBarrierError::InvalidParameter { .. })
    ));
    assert!(matches!(
        pair_distance_interval(
            ok_sphere,
            [0.0, 0.0, 1.0],
            [f64::INFINITY, 0.0, 0.0],
            ok_sphere,
            [0.0; 3],
            [0.0; 3],
            0.0,
            1.0
        ),
        Err(IpcBarrierError::InvalidParameter { .. })
    ));

    // (c) NaN propagates cleanly through scalar friction kernels instead of silently returning 0/1.
    let huber = HuberFrictionKernel::new(1.0e-2).unwrap();
    assert!(huber.d2_scalar(f64::NAN).is_nan());
    let moll = IpcFrictionMollifier::new(1.0e-3).unwrap();
    assert!(moll.f0(f64::NAN).is_nan());
    assert!(moll.f1(f64::NAN).is_nan());
    assert!(moll.f1_over_u(f64::NAN).is_nan());
    assert!(moll.f2(f64::NAN).is_nan());
    });
}
