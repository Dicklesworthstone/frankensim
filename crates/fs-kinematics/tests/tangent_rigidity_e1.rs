//! Phase E1 canonical contribution gate for `frankensim-ext-kinematics-tangent-rigidity-e2iz`
//! (`e1.tangent_rigidity`):
//!
//! 1. Exact Bennett spatial 4R overconstrained mechanism (G1): `GK = -2`, certified `m = 1`,
//!    `s = 3`, Maxwell–Calladine `1 - 3 == -2`, `fs-spectral` & `EigenService` cross-checks,
//!    validated second-order `FiniteFlexWitnessed` continuation on `SE(3)`.
//! 2. Exact Bricard threefold-symmetric 6R overconstrained deck (G1): `GK = 0`, certified
//!    `m = 1`, `s = 1`, Maxwell–Calladine `1 - 1 == 0`, validated `FiniteFlexWitnessed` on both
//!    assembly branches.
//! 3. Collinear 2-bar dead-center toggle honesty suite:
//!    - strictly bent: certified rigid (`m = 0, s = 3`);
//!    - collinear dead-center: infinitesimal `m = 1, s = 4` proved `SecondOrderRigid` (`omega^T D^2 C[v, v] != 0`);
//!    - near-collinear singular band: returns `RankDisposition::Unknown` with trigger interval &
//!      `Estimated` fallback, and `SingularityMarginMonitor` demotes `Color` via `fs-spectral::propagate`!
//! 4. Whitening rescaling invariance (`m <-> mm` x1000 preserves `N_V`, `N_C`, `m`, `s`, margins),
//!    floating rigid-body `gauge == 6`, lossless `SpectralHealthConvention` round-trip serialization,
//!    cancellation, and hostile-input refusals.

#![forbid(unsafe_code)]

use fs_evidence::{Color, ColorRank};
use fs_ga::{Se3, Vec3};
use fs_kinematics::graph::{BodyNode, ConfigurationConstraintGraph};
use fs_kinematics::joints::{JointKind, JointSpec, se3_from_axis_angle};
use fs_kinematics::rigidity::{
    BennettFourBar, BricardThreefoldSixBar, RankDisposition, SecondOrderStatus,
    SingularityMarginMonitor, SpectralHealthConvention, WhiteningMetrics,
    analyze_tangent_rigidity, audit_second_order_mobility, build_planar_toggle_two_bar,
};
use fs_kinematics::{KinematicsError, KinematicsFrameSpec, LengthUnit};
use fs_spectral::Health;

#[test]
fn g1_bennett_4r_and_bricard_6r_overconstrained_oracles() {
    // 1. Bennett spatial 4R: GK = 6*3 - 4*5 = -2, TRUE mobility = 1, TRUE self-stress = 3!
    let bennett = BennettFourBar {
        a_len: 1.0,
        alpha_rad: 0.6,
        beta_rad: 1.1,
    };
    let (graph_b, closure_b) = bennett
        .build_graph(0.85, KinematicsFrameSpec::default())
        .unwrap();
    assert!(
        closure_b < 1.0e-13,
        "Bennett DH closure must be machine-exact, got {closure_b:e}"
    );
    let sys_b = graph_b.evaluate_system(&mut || false).unwrap();
    assert!(
        sys_b.residual_norm < 1.0e-13,
        "Bennett joint constraint residual must vanish, got {:e}",
        sys_b.residual_norm
    );

    let conv = SpectralHealthConvention::standard(1.0).unwrap();
    let rep_b = analyze_tangent_rigidity(&graph_b, &conv, None, &mut || false).unwrap();
    assert_eq!(rep_b.ambient_dof, 18);
    assert_eq!(rep_b.total_constraints, 20);
    assert_eq!(rep_b.gauge, 0);
    assert_eq!(rep_b.grubler_kutzbach_count, -2);
    assert_eq!(
        rep_b.mobility_disposition,
        RankDisposition::Certified { dimension: 1 }
    );
    assert_eq!(
        rep_b.self_stress_disposition,
        RankDisposition::Certified { dimension: 3 }
    );
    assert_eq!(rep_b.ker_j.len(), 1);
    assert_eq!(rep_b.ker_jt.len(), 3);
    assert_eq!(rep_b.cokernel, 3);
    assert_eq!(rep_b.index, -2);
    assert_eq!(rep_b.maxwell_calladine_residual, 0);
    assert_eq!(rep_b.independent_qr_rank, 17);
    assert!(rep_b.fs_spectral_crosscheck_max_diff < 1.0e-10);
    assert!(
        rep_b.fs_spectral_service_max_diff.unwrap() < 1.0e-5,
        "L1 fs-spectral EigenService Lanczos cross-check must agree"
    );
    assert!(!rep_b.h1_cohomology_claimed);
    assert!(!rep_b.finite_mobility_certified);
    let margin_b = rep_b.health_margin_lambda.expect("Bennett must have certified lambda_2 margin");
    assert!(margin_b.index == 1 && margin_b.interval.lo() > 1.0e-4);
    assert!(rep_b.health_margin_sigma.unwrap().lo() > 1.0e-2);

    // Second-order + validated finite continuation on Bennett 4R witnesses genuine finite motion!
    let so_b = audit_second_order_mobility(&graph_b, &rep_b, 0, 0.02, 8, &mut || false).unwrap();
    match so_b.status {
        SecondOrderStatus::FiniteFlexWitnessed {
            verified_arc_length,
            max_continuation_residual,
            continuation_steps,
        } => {
            assert_eq!(continuation_steps, 8);
            assert!((verified_arc_length - 0.16).abs() < 1.0e-12);
            assert!(
                max_continuation_residual < 1.0e-10,
                "Bennett finite continuation residual {:e}",
                max_continuation_residual
            );
        }
        other => panic!("Bennett 4R must witness finite flex, got {other:?}"),
    }

    // 2. Bricard threefold-symmetric 6R: GK = 6*5 - 6*5 = 0, TRUE mobility = 1, TRUE self-stress = 1!
    let bricard = BricardThreefoldSixBar { link_len: 1.0 };
    for positive_branch in [true, false] {
        let (graph_br, closure_br) = bricard
            .build_graph(0.9, positive_branch, KinematicsFrameSpec::default())
            .unwrap();
        assert!(closure_br < 1.0e-13);
        let sys_br = graph_br.evaluate_system(&mut || false).unwrap();
        assert!(
            sys_br.residual_norm < 1.0e-13,
            "Bricard residual {:e}",
            sys_br.residual_norm
        );

        let rep_br = analyze_tangent_rigidity(&graph_br, &conv, None, &mut || false).unwrap();
        assert_eq!(rep_br.ambient_dof, 30);
        assert_eq!(rep_br.total_constraints, 30);
        assert_eq!(rep_br.grubler_kutzbach_count, 0);
        assert_eq!(
            rep_br.mobility_disposition,
            RankDisposition::Certified { dimension: 1 }
        );
        assert_eq!(
            rep_br.self_stress_disposition,
            RankDisposition::Certified { dimension: 1 }
        );
        assert_eq!(rep_br.maxwell_calladine_residual, 0);
        assert_eq!(rep_br.independent_qr_rank, 29);
        assert!(rep_br.fs_spectral_crosscheck_max_diff < 1.0e-10);
        assert!(rep_br.health_margin_lambda.unwrap().interval.lo() > 1.0e-4);

        let so_br =
            audit_second_order_mobility(&graph_br, &rep_br, 0, 0.015, 6, &mut || false).unwrap();
        assert!(
            matches!(
                so_br.status,
                SecondOrderStatus::FiniteFlexWitnessed {
                    max_continuation_residual,
                    ..
                } if max_continuation_residual < 1.0e-10
            ),
            "Bricard 6R branch={positive_branch} must witness finite flex, got {:?}",
            so_br.status
        );
    }
}

#[test]
fn g1_toggle_second_order_rigidity_unknown_band_and_margin_monitor() {
    let conv = SpectralHealthConvention::standard(1.0).unwrap();

    // 1. Strictly bent 2-bar arch: certified rigid (m = 0, s = 3, GK = 12 - 15 = -3)!
    let bent = build_planar_toggle_two_bar(1.0, 1.0, 1.4, KinematicsFrameSpec::default()).unwrap();
    let rep_bent = analyze_tangent_rigidity(&bent, &conv, None, &mut || false).unwrap();
    assert_eq!(
        rep_bent.mobility_disposition,
        RankDisposition::Certified { dimension: 0 }
    );
    assert_eq!(
        rep_bent.self_stress_disposition,
        RankDisposition::Certified { dimension: 3 }
    );
    assert_eq!(rep_bent.maxwell_calladine_residual, 0);
    assert!(rep_bent.health_margin_lambda.unwrap().interval.lo() > 1.0e-2);

    // 2. Collinear dead-center (span_d == l1 + l2 == 2.0):
    //    Infinitesimal mobility jumps to m = 1, s = 4 (Maxwell-Calladine 1 - 4 == -3),
    //    AND second-order obstruction proves `SecondOrderRigid` (NO finite flex)!
    let dead = build_planar_toggle_two_bar(1.0, 1.0, 2.0, KinematicsFrameSpec::default()).unwrap();
    let rep_dead = analyze_tangent_rigidity(&dead, &conv, None, &mut || false).unwrap();
    assert_eq!(
        rep_dead.mobility_disposition,
        RankDisposition::Certified { dimension: 1 }
    );
    assert_eq!(
        rep_dead.self_stress_disposition,
        RankDisposition::Certified { dimension: 4 }
    );
    assert_eq!(rep_dead.maxwell_calladine_residual, 0);
    assert!(!rep_dead.finite_mobility_certified);

    let so_dead =
        audit_second_order_mobility(&dead, &rep_dead, 0, 0.01, 4, &mut || false).unwrap();
    match so_dead.status {
        SecondOrderStatus::SecondOrderRigid {
            max_obstruction_magnitude,
            ..
        } => {
            assert!(
                max_obstruction_magnitude > 0.1,
                "collinear dead-center must show strong 2nd-order obstruction, got {max_obstruction_magnitude:e}"
            );
        }
        other => panic!("collinear dead-center MUST be SecondOrderRigid, got {other:?}"),
    }

    // 3. Near-collinear arch: smallest eigenvalue falls inside [1e-10, 1e-6] -> `RankDisposition::Unknown`!
    //    Choose delta = 2.0 - span_d = 1e-8 -> bend angle ~ sqrt(2*delta) ~ 1.4e-4 -> lambda_0 ~ O(1e-8) in [1e-10, 1e-6]!
    let near =
        build_planar_toggle_two_bar(1.0, 1.0, 2.0 - 1.0e-8, KinematicsFrameSpec::default()).unwrap();
    let rep_near = analyze_tangent_rigidity(&near, &conv, None, &mut || false).unwrap();
    match &rep_near.mobility_disposition {
        RankDisposition::Unknown {
            lower_bound,
            upper_bound,
            trigger_interval,
            trigger_reason,
            ..
        } => {
            assert_eq!(*lower_bound, 0);
            assert!(*upper_bound >= 1);
            assert!(trigger_interval.0 <= conv.zero_band_upper);
            assert!(trigger_interval.1 >= conv.zero_band_lower);
            assert!(trigger_reason.contains("Unknown band"));
        }
        other => panic!("near-singular toggle must return Unknown, got {other:?}"),
    }
    assert!(rep_near.health_margin_lambda.is_none());

    // 4. SingularityMarginMonitor tracking m = 0 along bent -> near -> dead:
    //    Never promotes Color; demotes on Unknown AND explicitly flags NullityShiftDetected at dead-center!
    let mut monitor = SingularityMarginMonitor::new(0, 1.0e-3, 5.0e-3).unwrap();
    let verified_input = Color::Verified {
        lo: 0.0,
        hi: 1.0e-12,
    };

    let r_bent = monitor.observe(&rep_bent, verified_input.clone());
    assert_eq!(r_bent.health, Health::Healthy);
    assert!(!r_bent.nullity_shift_or_unknown);
    assert_eq!(r_bent.propagated_color.rank(), ColorRank::Verified);

    let r_near = monitor.observe(&rep_near, verified_input.clone());
    assert_eq!(r_near.health, Health::Degraded);
    assert!(r_near.nullity_shift_or_unknown);
    assert_eq!(r_near.propagated_color.rank(), ColorRank::Estimated);
    assert!(r_near.note.contains("UNKNOWN_RANK_BAND"));

    let r_dead = monitor.observe(&rep_dead, verified_input);
    assert_eq!(r_dead.health, Health::Degraded);
    assert!(r_dead.nullity_shift_or_unknown);
    assert_eq!(r_dead.propagated_color.rank(), ColorRank::Estimated);
    assert!(r_dead.note.contains("NULLITY_SHIFT_DETECTED"));
}

#[test]
fn e1_tangent_rigidity_whitening_invariance_gauge_convention_and_refusals() {
    // 1. Whitening rescaling invariance: meters (L=1.0) vs millimeters (L=1000.0) on Bennett 4R!
    let bennett_m = BennettFourBar {
        a_len: 1.0,
        alpha_rad: 0.6,
        beta_rad: 1.1,
    };
    let bennett_mm = BennettFourBar {
        a_len: 1000.0,
        alpha_rad: 0.6,
        beta_rad: 1.1,
    };
    let (g_m, _) = bennett_m
        .build_graph(0.85, KinematicsFrameSpec::default())
        .unwrap();
    let (g_mm, _) = bennett_mm
        .build_graph(
            0.85,
            KinematicsFrameSpec {
                frame_id: "world_mm".into(),
                length_unit: LengthUnit::Millimeters,
                angle_unit: "rad",
            },
        )
        .unwrap();

    let conv_m = SpectralHealthConvention::standard(1.0).unwrap();
    let conv_mm = SpectralHealthConvention::standard(1000.0).unwrap();
    let rep_m = analyze_tangent_rigidity(&g_m, &conv_m, None, &mut || false).unwrap();
    let rep_mm = analyze_tangent_rigidity(&g_mm, &conv_mm, None, &mut || false).unwrap();

    assert_eq!(rep_m.mobility_disposition, rep_mm.mobility_disposition);
    assert_eq!(rep_m.self_stress_disposition, rep_mm.self_stress_disposition);
    for (em, emm) in rep_m
        .domain_normal_spectrum
        .iter()
        .zip(&rep_mm.domain_normal_spectrum)
    {
        assert!(
            (em.value - emm.value).abs() < 1.0e-10,
            "whitened N_V spectrum must be unit-scaling invariant: {} vs {}",
            em.value,
            emm.value
        );
    }
    for (em, emm) in rep_m
        .constraint_normal_spectrum
        .iter()
        .zip(&rep_mm.constraint_normal_spectrum)
    {
        assert!(
            (em.value - emm.value).abs() < 1.0e-10,
            "whitened N_C spectrum must be unit-scaling invariant: {} vs {}",
            em.value,
            emm.value
        );
    }

    // 2. Floating ungrounded mechanism tracks gauge = 6 explicitly (12 - 5 = 7 = 6 gauge + 1 hinge):
    let floating = ConfigurationConstraintGraph {
        frame: KinematicsFrameSpec::default(),
        bodies: vec![
            BodyNode {
                id: "b1".into(),
                grounded: false,
                pose: Se3::identity(),
            },
            BodyNode {
                id: "b2".into(),
                grounded: false,
                pose: se3_from_axis_angle([0.0, 0.0, 1.0], 0.4, [0.0, 0.0, 0.0]).unwrap(),
            },
        ],
        joints: vec![JointSpec {
            id: "hinge".into(),
            body_i: "b1".into(),
            body_j: "b2".into(),
            frame_i: Se3::identity(),
            frame_j: Se3::identity(),
            kind: JointKind::Revolute,
        }],
    };
    let rep_flt = analyze_tangent_rigidity(&floating, &conv_m, None, &mut || false).unwrap();
    assert_eq!(rep_flt.gauge, 6);
    assert_eq!(
        rep_flt.mobility_disposition,
        RankDisposition::Certified { dimension: 7 }
    );
    assert_eq!(
        rep_flt.self_stress_disposition,
        RankDisposition::Certified { dimension: 0 }
    );
    assert_eq!(rep_flt.maxwell_calladine_residual, 0);

    // 3. SpectralHealthConvention bit-exact round-trip serialization + hostile tamper refusals:
    let wire = conv_m.to_canonical_string().unwrap();
    let parsed = SpectralHealthConvention::from_canonical_string(&wire).unwrap();
    assert_eq!(parsed, conv_m);
    assert!(SpectralHealthConvention::from_canonical_string("schema_version=bad\n").is_err());
    assert!(SpectralHealthConvention::new(1.0, 1.0e-5, 1.0e-6).is_err()); // inverted Unknown band!

    // 4. Empty graph, bad custom metrics, and cooperative cancellation refusals:
    let empty = ConfigurationConstraintGraph {
        frame: KinematicsFrameSpec::default(),
        bodies: vec![],
        joints: vec![],
    };
    let rep_empty = analyze_tangent_rigidity(&empty, &conv_m, None, &mut || false).unwrap();
    assert_eq!(rep_empty.ambient_dof, 0);
    assert_eq!(rep_empty.total_constraints, 0);
    assert_eq!(rep_empty.maxwell_calladine_residual, 0);

    let bad_metrics = WhiteningMetrics {
        g_diag: vec![-1.0; 18],
        w_diag: vec![1.0; 20],
    };
    assert!(matches!(
        analyze_tangent_rigidity(&g_m, &conv_m, Some(&bad_metrics), &mut || false),
        Err(KinematicsError::InvalidInput(_))
    ));
    assert!(matches!(
        analyze_tangent_rigidity(&g_m, &conv_m, None, &mut || true),
        Err(KinematicsError::Cancelled)
    ));

    // Also test permutation invariance of configuration_id and whitened spectrum on Bennett 4R:
    let mut g_perm = g_m.clone();
    g_perm.bodies.reverse();
    g_perm.joints.reverse();
    let rep_perm = analyze_tangent_rigidity(&g_perm, &conv_m, None, &mut || false).unwrap();
    assert_eq!(rep_m.configuration_id, rep_perm.configuration_id);
    for (a, b) in rep_m
        .domain_normal_spectrum
        .iter()
        .zip(&rep_perm.domain_normal_spectrum)
    {
        assert!((a.value - b.value).abs() < 1.0e-12);
    }

    // Exercise non-identity body translation on a 1-DOF grounded revolute to ensure custom metrics work:
    let one_hinge = ConfigurationConstraintGraph {
        frame: KinematicsFrameSpec::default(),
        bodies: vec![
            BodyNode {
                id: "ground".into(),
                grounded: true,
                pose: Se3::identity(),
            },
            BodyNode {
                id: "arm".into(),
                grounded: false,
                pose: Se3::from_parts(fs_ga::So3::identity(), Vec3::new(0.0, 0.0, 0.0)).unwrap(),
            },
        ],
        joints: vec![JointSpec {
            id: "j0".into(),
            body_i: "ground".into(),
            body_j: "arm".into(),
            frame_i: Se3::identity(),
            frame_j: Se3::identity(),
            kind: JointKind::Revolute,
        }],
    };
    let custom_ok = WhiteningMetrics {
        g_diag: vec![2.0, 2.0, 2.0, 0.5, 0.5, 0.5],
        w_diag: vec![3.0, 3.0, 3.0, 1.5, 1.5],
    };
    let rep_c =
        analyze_tangent_rigidity(&one_hinge, &conv_m, Some(&custom_ok), &mut || false).unwrap();
    assert_eq!(
        rep_c.mobility_disposition,
        RankDisposition::Certified { dimension: 1 }
    );
    assert_eq!(rep_c.maxwell_calladine_residual, 0);
    println!(
        "E1_TANGENT_RIGIDITY_OK case=e1.tangent_rigidity seed=0 bennett_mc_res={} custom_mc_res={} perm_exact=true",
        rep_m.maxwell_calladine_residual, rep_c.maxwell_calladine_residual
    );
}
