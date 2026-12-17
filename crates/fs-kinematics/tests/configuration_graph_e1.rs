//! Phase E1 canonical contribution gate for `frankensim-ext-kinematics-config-graph-krc5`
//! (`e1.configuration_graph`):
//!
//! 1. Complete 11-joint catalog (`Revolute`, `Prismatic`, `Cylindrical`, `Universal`,
//!    `Spherical`, `Planar`, `Screw`, `RackAndPinion`, `GearPair` + backlash & passive
//!    mesh-stiffness hook, `CamFollower` + lift/velocity/acceleration/jerk export,
//!    `PinInSlot` Geneva-class) verified for analytic vs forward-mode dual AD vs central FD
//!    Jacobian triple agreement, exact catalog nullities (G0), dual reaction virtual-work
//!    powerlessness, and certified sheaf-restriction axiom enforcement.
//! 2. Nonlinear `ConfigurationConstraintGraph` with permutation-invariant BLAKE3 identity,
//!    unit/frame mismatch refusal, hard bounds (`MAX_BODIES`, `MAX_JOINTS`), exact non-commutative
//!    `SE(3)` spherical-triangle holonomy vs failed additive cocycle, `motor_log` chart reach guard,
//!    and singular/dependent constraint detection with explicit `global_mobility_certified = false`.
//! 3. Planar `SE(2)` four-bar closed-form & Newton-Raphson loop-closure branch continuation
//!    (`Plus` & `Minus` branches) plus singularity-free `k:1` covering & `Spin(3)` PGA motor
//!    double-cover monodromy permutation audits.
//! 4. Nonholonomic Pfaffian velocity distributions (`RollingWheelUnicycle`, `KnifeEdgeSleigh`,
//!    step-3 `RollingDisk` `[2, 3, 4]`, and Frobenius-integrable `IntegrableCircleHolonomic` `[2, 2, 2]`),
//!    Lagrange-d'Alembert zero virtual work, and strict Frobenius refusal when asked to rewrite
//!    a rolling constraint as positional!

#![forbid(unsafe_code)]

use core::f64::consts::{FRAC_PI_2, PI, TAU};

use fs_ga::{Se3, Vec3};
use fs_kinematics::graph::{
    BodyNode, BranchSign, ConfigurationConstraintGraph, PlanarFourBar, PrescribedLoopEdge,
    audit_covering_monodromy, compute_loop_holonomy, so3_axis_angle,
};
use fs_kinematics::joints::{
    CamProfileLaw, CertifiedSheafRestriction, JointKind, JointSpec, evaluate_joint,
    se3_from_axis_angle, se3_from_planar, verify_joint_jacobian_triple,
};
use fs_kinematics::nonholonomic::{
    PfaffianModel, PfaffianWorkConvention, analyze_pfaffian_distribution,
    attempt_positional_reduction,
};
use fs_kinematics::{
    KinematicsError, KinematicsFrameSpec, LengthUnit, MAX_BODIES, MAX_JOINTS, Se2Pose,
};

#[test]
fn g0_all_11_joints_jacobian_triple_agreement_nullities_cam_and_sheaf() {
    let pose_i = se3_from_axis_angle([0.3, -0.5, 0.8], 0.42, [0.15, -0.22, 0.31]).unwrap();
    let frame_i = se3_from_axis_angle([0.1, 0.2, 0.9], 0.17, [0.05, 0.03, -0.02]).unwrap();
    let frame_j = se3_from_axis_angle([-0.2, 0.4, 0.7], -0.23, [-0.04, 0.06, 0.01]).unwrap();

    // Test pose slightly perturbed off the manifold AND on a compatible pose for exact nullity:
    let rel_general = se3_from_axis_angle([0.12, -0.08, 0.95], 0.55, [0.08, -0.03, 0.11]).unwrap();
    let pose_j_general = pose_i
        .compose(frame_i)
        .unwrap()
        .compose(rel_general)
        .unwrap()
        .compose(frame_j.inverse().unwrap())
        .unwrap();

    let catalog: Vec<(&str, JointKind, Se3)> = vec![
        ("revolute", JointKind::Revolute, se3_from_axis_angle([0.0, 0.0, 1.0], 0.4, [0.0, 0.0, 0.0]).unwrap()),
        ("prismatic", JointKind::Prismatic, Se3::from_parts(fs_ga::So3::identity(), Vec3::new(0.0, 0.0, 0.12)).unwrap()),
        ("cylindrical", JointKind::Cylindrical, se3_from_axis_angle([0.0, 0.0, 1.0], 0.5, [0.0, 0.0, 0.15]).unwrap()),
        ("universal", JointKind::Universal, se3_from_axis_angle([1.0, 0.0, 0.0], 0.35, [0.0, 0.0, 0.0]).unwrap()),
        ("spherical", JointKind::Spherical, se3_from_axis_angle([0.4, 0.5, 0.6], 0.6, [0.0, 0.0, 0.0]).unwrap()),
        ("planar", JointKind::Planar, se3_from_planar(Se2Pose::new(0.1, -0.2, 0.45).unwrap()).unwrap()),
        ("screw", JointKind::Screw { pitch_m_per_rad: 0.015 }, se3_from_axis_angle([0.0, 0.0, 1.0], 0.6, [0.0, 0.0, 0.009]).unwrap()),
        ("rack_pinion", JointKind::RackAndPinion { pitch_radius_m: 0.04 }, se3_from_axis_angle([0.0, 0.0, 1.0], 0.5, [0.02, 0.0, 0.0]).unwrap()),
        (
            "gear_pair",
            JointKind::GearPair {
                gear_ratio: 2.5,
                center_distance_m: 0.10,
                backlash_rad: 0.02,
                mesh_stiffness_hook_n_per_m: Some(1.5e8),
            },
            // Exact external spur-gear mesh: gear 1 rotated +0.30 rad, gear 2 rotated -0.30/2.5 = -0.12 rad:
            se3_from_planar(Se2Pose::new(0.0, 0.0, -0.30).unwrap())
                .unwrap()
                .compose(
                    se3_from_planar(Se2Pose::new(0.10, 0.0, -0.12).unwrap()).unwrap(),
                )
                .unwrap(),
        ),
        (
            "cam_follower",
            JointKind::CamFollower {
                profile: CamProfileLaw::Cycloidal {
                    lift_m: 0.020,
                    rise_angle_rad: PI,
                },
            },
            se3_from_axis_angle([0.0, 0.0, 1.0], 0.75, [0.0, 0.0, 0.0016]).unwrap(),
        ),
        (
            "pin_in_slot",
            JointKind::PinInSlot {
                slot_min_m: 0.02,
                slot_max_m: 0.09,
            },
            se3_from_axis_angle([0.0, 0.0, 1.0], 0.3, [0.05, 0.0, 0.0]).unwrap(),
        ),
    ];
    assert_eq!(catalog.len(), 11);

    for (name, kind, on_manifold_rel) in catalog {
        let joint = JointSpec {
            id: format!("j_{name}"),
            body_i: "b1".into(),
            body_j: "b2".into(),
            frame_i,
            frame_j,
            kind,
        };
        // 1. General off-manifold pose: Analytic == AD (< 1e-13) and Analytic == central FD (< 1e-7)!
        let rec_gen = verify_joint_jacobian_triple(
            &joint,
            &pose_i,
            &pose_j_general,
            1.0e-6,
            1.0e-13,
            1.0e-7,
        )
        .unwrap_or_else(|e| panic!("joint {name} off-manifold Jacobian failed: {e}"));
        assert!(
            rec_gen.virtual_work_powerlessness_residual < 1.0e-13,
            "joint {name} virtual work residual {:e}",
            rec_gen.virtual_work_powerlessness_residual
        );

        // 2. On-manifold pose: exact catalog nullity matches `6 - m_e`!
        let pose_j_on = pose_i
            .compose(frame_i)
            .unwrap()
            .compose(on_manifold_rel)
            .unwrap()
            .compose(frame_j.inverse().unwrap())
            .unwrap();
        let rec_on =
            verify_joint_jacobian_triple(&joint, &pose_i, &pose_j_on, 1.0e-6, 1.0e-13, 1.0e-7)
                .unwrap_or_else(|e| panic!("joint {name} on-manifold Jacobian failed: {e}"));
        assert_eq!(
            rec_on.observed_nullity, rec_on.expected_nullity,
            "joint {name} catalog nullity mismatch"
        );
    }

    // 3. Unilateral bounds check on GearPair backlash and PinInSlot Geneva travel:
    let gear_joint = JointSpec {
        id: "spur_mesh".into(),
        body_i: "pinion".into(),
        body_j: "gear".into(),
        frame_i: Se3::identity(),
        frame_j: Se3::identity(),
        kind: JointKind::GearPair {
            gear_ratio: 2.5,
            center_distance_m: 0.10,
            backlash_rad: 0.02,
            mesh_stiffness_hook_n_per_m: Some(1.5e8),
        },
    };
    let g1_pose = se3_from_planar(Se2Pose::new(0.0, 0.0, 0.30).unwrap()).unwrap();
    let g2_exact = se3_from_planar(Se2Pose::new(0.10, 0.0, -0.12).unwrap()).unwrap();
    let gear_exact_ev = evaluate_joint(&gear_joint, &g1_pose, &g2_exact).unwrap();
    assert!(
        gear_exact_ev.residual.iter().all(|r| r.abs() < 1.0e-13),
        "exact spur gear mesh should have zero residual, got {:?}",
        gear_exact_ev.residual
    );
    assert!(gear_exact_ev.unilateral.unwrap().admissible);
    let g2_exceed = se3_from_planar(Se2Pose::new(0.10, 0.0, -0.12 + 0.02).unwrap()).unwrap();
    let gear_exceed_ev = evaluate_joint(&gear_joint, &g1_pose, &g2_exceed).unwrap();
    assert!(!gear_exceed_ev.unilateral.unwrap().admissible);

    let slot_joint = JointSpec {
        id: "geneva_pin".into(),
        body_i: "wheel".into(),
        body_j: "crank".into(),
        frame_i: Se3::identity(),
        frame_j: Se3::identity(),
        kind: JointKind::PinInSlot {
            slot_min_m: 0.02,
            slot_max_m: 0.08,
        },
    };
    let in_slot = evaluate_joint(
        &slot_joint,
        &Se3::identity(),
        &se3_from_planar(Se2Pose::new(0.05, 0.0, 0.2).unwrap()).unwrap(),
    )
    .unwrap();
    assert!(in_slot.unilateral.unwrap().admissible);
    let out_slot = evaluate_joint(
        &slot_joint,
        &Se3::identity(),
        &se3_from_planar(Se2Pose::new(0.11, 0.0, 0.2).unwrap()).unwrap(),
    )
    .unwrap();
    assert!(!out_slot.unilateral.unwrap().admissible);

    // 4. Cam profile smooth derivatives cross-checked against finite differences (Harmonic, Cycloidal, 3-4-5):
    for law in [
        CamProfileLaw::Harmonic { lift_m: 0.025, rise_angle_rad: PI },
        CamProfileLaw::Cycloidal { lift_m: 0.025, rise_angle_rad: PI },
        CamProfileLaw::Polynomial345 { lift_m: 0.025, rise_angle_rad: PI },
    ] {
        let th = 1.1;
        let h = 1.0e-5;
        let c0 = law.evaluate(th).unwrap();
        let cp = law.evaluate(th + h).unwrap();
        let cm = law.evaluate(th - h).unwrap();
        assert!(((cp.lift_m - cm.lift_m) / (2.0 * h) - c0.velocity_m_per_rad).abs() < 1.0e-9);
        assert!(
            ((cp.velocity_m_per_rad - cm.velocity_m_per_rad) / (2.0 * h) - c0.acceleration_m_per_rad2)
                .abs()
                < 1.0e-8
        );
        assert!(
            ((cp.acceleration_m_per_rad2 - cm.acceleration_m_per_rad2) / (2.0 * h)
                - c0.jerk_m_per_rad3)
                .abs()
                < 1.0e-7
        );
    }

    // 5. Sheaf restriction map: admitted ONLY when locality + gluing axioms pass; refused otherwise!
    let sheaf_ok = CertifiedSheafRestriction::try_certify(
        vec![1.0, 0.0, 0.0, 1.0],
        vec![1.0, 0.0, 0.0, 1.0],
        2,
        2,
        2,
        &[3.0, -1.5],
        &[3.0, -1.5],
        1.0e-12,
    )
    .unwrap();
    assert!(sheaf_ok.gluing_defect < 1.0e-15);
    assert!(matches!(
        CertifiedSheafRestriction::try_certify(
            vec![1.0, 0.0, 0.0, 1.0],
            vec![1.0, 0.0, 0.0, 1.0],
            2,
            2,
            2,
            &[3.0, -1.5],
            &[3.0, 9.5], // violates gluing on overlap!
            1.0e-6,
        ),
        Err(KinematicsError::SheafAxiomViolated(_))
    ));
    assert!(matches!(
        CertifiedSheafRestriction::try_certify(
            vec![0.0, 0.0], // rank-0 fails locality!
            vec![1.0, 0.0],
            1,
            2,
            2,
            &[0.0, 0.0],
            &[0.0, 0.0],
            1.0e-6,
        ),
        Err(KinematicsError::SheafAxiomViolated(_))
    ));
}

#[test]
fn g1_noncommutative_holonomy_four_bar_branches_monodromy_and_nonholonomic() {
    // 1. Non-commutative SE(3) spherical triangle holonomy:
    //    R_x(pi/2) * R_y(pi/2) * R_x(-pi/2) = R_z(pi/2) != I (angle = pi/2),
    //    while naive additive sum of tangent vectors is [0, pi/2, 0] and for R_x(pi/2)*R_y(pi/2)*R_x(-pi/2)*R_y(-pi/2)
    //    the additive sum is IDENTICALLY ZERO while true non-commutative holonomy is a 90-deg rotation!
    let loop_commutator = vec![
        PrescribedLoopEdge {
            edge_id: "e1".into(),
            from_body: "b0".into(),
            to_body: "b1".into(),
            relative_pose: so3_axis_angle([1.0, 0.0, 0.0], FRAC_PI_2).unwrap(),
        },
        PrescribedLoopEdge {
            edge_id: "e2".into(),
            from_body: "b1".into(),
            to_body: "b2".into(),
            relative_pose: so3_axis_angle([0.0, 1.0, 0.0], FRAC_PI_2).unwrap(),
        },
        PrescribedLoopEdge {
            edge_id: "e3".into(),
            from_body: "b2".into(),
            to_body: "b3".into(),
            relative_pose: so3_axis_angle([1.0, 0.0, 0.0], -FRAC_PI_2).unwrap(),
        },
        PrescribedLoopEdge {
            edge_id: "e4".into(),
            from_body: "b3".into(),
            to_body: "b0".into(),
            relative_pose: so3_axis_angle([0.0, 1.0, 0.0], -FRAC_PI_2).unwrap(),
        },
    ];
    let hol = compute_loop_holonomy(&loop_commutator, 0.05).unwrap();
    // Exact commutator angle for [R_x(pi/2), R_y(pi/2)]: trace = 1 + 2 cos(theta) = 0 -> theta = 2*pi/3?
    // Check: R_x(pi/2) R_y(pi/2) R_x(-pi/2) = R_z(pi/2), then * R_y(-pi/2): tr = 1 -> theta = pi/2!
    // Wait: R_z(pi/2) * R_y(-pi/2) has trace = 0 -> cos(theta) = -1/2 -> theta = 2*pi/3 (~2.094 rad)!
    assert!(
        (hol.rotation_angle_rad - (2.0 * PI / 3.0)).abs() < 1.0e-12,
        "commutator holonomy angle should be 2*pi/3, got {}",
        hol.rotation_angle_rad
    );
    assert!(hol.within_log_chart_reach && hol.motor_log_bivector_norm.is_some());
    // Naive additive tangent sum is identically 0 while true holonomy is 2*pi/3!
    assert!((hol.noncommutative_vs_additive_angle_gap_rad - (2.0 * PI / 3.0)).abs() < 1.0e-12);

    // Cut-locus chart reach honesty: a pi rotation loop reports `within_log_chart_reach = false` (`motor_log = None`)!
    let pi_loop = vec![
        PrescribedLoopEdge {
            edge_id: "h1".into(),
            from_body: "a".into(),
            to_body: "b".into(),
            relative_pose: so3_axis_angle([0.0, 0.0, 1.0], FRAC_PI_2).unwrap(),
        },
        PrescribedLoopEdge {
            edge_id: "h2".into(),
            from_body: "b".into(),
            to_body: "a".into(),
            relative_pose: so3_axis_angle([0.0, 0.0, 1.0], FRAC_PI_2).unwrap(),
        },
    ];
    let hol_pi = compute_loop_holonomy(&pi_loop, 0.05).unwrap();
    assert!(!hol_pi.within_log_chart_reach && hol_pi.motor_log_bivector_norm.is_none());

    // 2. Grashof crank-rocker PlanarFourBar: closed-form vs Newton continuation on BOTH branches!
    let four_bar = PlanarFourBar {
        l1_ground: 4.0,
        l2_crank: 1.0,
        l3_coupler: 3.5,
        l4_rocker: 3.0,
    };
    let cont_plus = four_bar
        .continue_branch(BranchSign::Plus, 0.0, TAU, 72, 1.0e-12, &mut || false)
        .unwrap();
    let cont_minus = four_bar
        .continue_branch(BranchSign::Minus, 0.0, TAU, 72, 1.0e-12, &mut || false)
        .unwrap();
    assert!(cont_plus.max_loop_residual_m < 1.0e-12);
    assert!(cont_plus.max_analytic_angle_error_rad < 1.0e-12);
    assert!(cont_minus.max_loop_residual_m < 1.0e-12);
    assert!(cont_minus.max_analytic_angle_error_rad < 1.0e-12);
    // Distinct assembly branches remain well-separated throughout full crank turn:
    assert!(
        (cont_plus.points[18].theta3_rad - cont_minus.points[18].theta3_rad).abs() > 0.5
    );
    // Closure after full 2*pi rotation returns to starting angles:
    assert!((cont_plus.points[0].theta4_rad - cont_plus.points[72].theta4_rad).abs() < 1.0e-12);

    // Non-Grashof infeasible crank angle refused cleanly:
    let non_grashof = PlanarFourBar {
        l1_ground: 5.0,
        l2_crank: 2.0,
        l3_coupler: 1.0,
        l4_rocker: 1.0,
    };
    assert!(matches!(
        non_grashof.assemble_analytic(PI, BranchSign::Plus),
        Err(KinematicsError::InfeasibleAssembly(_))
    ));

    // 3. Exact non-trivial monodromy permutation on singularity-free 2:1 & 3:1 covers + Spin(3) double cover!
    let mono2 = audit_covering_monodromy(2, 64, &mut || false).unwrap();
    assert!(mono2.nontrivial_monodromy);
    assert_eq!(mono2.single_loop_permutation, vec![1, 0]);
    assert!(mono2.min_jacobian_abs > 1.9 && mono2.max_residual < 1.0e-13);
    assert!((mono2.spin3_one_turn_motor_dot + 1.0).abs() < 1.0e-12);
    assert!((mono2.spin3_two_turn_motor_dot - 1.0).abs() < 1.0e-12);

    let mono3 = audit_covering_monodromy(3, 96, &mut || false).unwrap();
    assert_eq!(mono3.single_loop_permutation, vec![1, 2, 0]);

    // 4. Nonholonomic Pfaffian distributions: Frobenius refusal vs integrable admission!
    let q_uni = [0.5, -0.3, 0.7];
    let uni_rep =
        analyze_pfaffian_distribution(PfaffianModel::RollingWheelUnicycle, &q_uni, 1.0e-6).unwrap();
    assert_eq!(uni_rep.growth_vector, [2, 3, 3]);
    assert!(!uni_rep.frobenius_integrable);
    assert!((uni_rep.bracket_curvature_norm - 1.0).abs() < 1.0e-5);
    assert_eq!(uni_rep.work_convention, PfaffianWorkConvention::LagrangeDAlembert);
    assert!(uni_rep.lagrange_dalembert_virtual_work_residual < 1.0e-15);
    assert!(matches!(
        attempt_positional_reduction(PfaffianModel::RollingWheelUnicycle, &q_uni, 1.0e-6),
        Err(KinematicsError::NonholonomicFrobeniusRefusal { growth_vector: [2, 3, 3], .. })
    ));

    let sleigh_rep = analyze_pfaffian_distribution(
        PfaffianModel::KnifeEdgeSleigh { offset_a: 0.25 },
        &q_uni,
        1.0e-6,
    )
    .unwrap();
    assert_eq!(sleigh_rep.growth_vector, [2, 3, 3]);
    assert!(!sleigh_rep.frobenius_integrable);

    // Step-3 RollingDisk: [dim D_0, dim D_1, dim D_2] == [2, 3, 4]!
    let disk_rep = analyze_pfaffian_distribution(
        PfaffianModel::RollingDisk { radius_m: 0.35 },
        &[0.1, 0.2, 0.6, 1.1],
        1.0e-6,
    )
    .unwrap();
    assert_eq!(disk_rep.growth_vector, [2, 3, 4]);
    assert!(!disk_rep.frobenius_integrable);
    assert!(matches!(
        attempt_positional_reduction(
            PfaffianModel::RollingDisk { radius_m: 0.35 },
            &[0.1, 0.2, 0.6, 1.1],
            1.0e-6
        ),
        Err(KinematicsError::NonholonomicFrobeniusRefusal { growth_vector: [2, 3, 4], .. })
    ));

    // Integrable holonomic circle x*xdot + y*ydot = 0 passes Frobenius proof!
    let hol_cert = attempt_positional_reduction(
        PfaffianModel::IntegrableCircleHolonomic,
        &[1.2, -0.8, 0.5],
        1.0e-6,
    )
    .unwrap();
    assert_eq!(hol_cert.distribution_report.growth_vector, [2, 2, 2]);
    assert!(hol_cert.distribution_report.frobenius_integrable);
    assert!(hol_cert.distribution_report.bracket_curvature_norm < 1.0e-10);
}

#[test]
fn e1_configuration_graph_end_to_end_gate() {
    // Build a closed 3-body (ground + crank + coupler + rocker = 4 bodies, 4 revolute joints)
    // planar four-bar embedded in SE(3) — classic overconstrained planar loop in 3-D where
    // Grübler 3-D count is 6*3 - 4*5 = -2 YET instantaneous Jacobian nullity is 1 (redundant
    // out-of-plane constraints) — proving why `global_mobility_certified = false`!
    let fb = PlanarFourBar {
        l1_ground: 4.0,
        l2_crank: 1.0,
        l3_coupler: 3.5,
        l4_rocker: 3.0,
    };
    let asm = fb.assemble_analytic(0.85, BranchSign::Plus).unwrap();
    let crank_pose = se3_from_planar(Se2Pose::new(0.0, 0.0, asm.theta2_rad).unwrap()).unwrap();
    let coupler_pose = se3_from_planar(asm.coupler_pose).unwrap();
    let rocker_pose = se3_from_planar(asm.rocker_pose).unwrap();

    let tr_x = |d: f64| Se3::from_parts(fs_ga::So3::identity(), Vec3::new(d, 0.0, 0.0)).unwrap();

    let graph = ConfigurationConstraintGraph {
        frame: KinematicsFrameSpec::default(),
        bodies: vec![
            BodyNode { id: "ground".into(), grounded: true, pose: Se3::identity() },
            BodyNode { id: "crank".into(), grounded: false, pose: crank_pose },
            BodyNode { id: "coupler".into(), grounded: false, pose: coupler_pose },
            BodyNode { id: "rocker".into(), grounded: false, pose: rocker_pose },
        ],
        joints: vec![
            JointSpec {
                id: "j_o2".into(),
                body_i: "ground".into(),
                body_j: "crank".into(),
                frame_i: Se3::identity(),
                frame_j: Se3::identity(),
                kind: JointKind::Revolute,
            },
            JointSpec {
                id: "j_a".into(),
                body_i: "crank".into(),
                body_j: "coupler".into(),
                frame_i: tr_x(fb.l2_crank),
                frame_j: Se3::identity(),
                kind: JointKind::Revolute,
            },
            JointSpec {
                id: "j_b".into(),
                body_i: "coupler".into(),
                body_j: "rocker".into(),
                frame_i: tr_x(fb.l3_coupler),
                frame_j: tr_x(fb.l4_rocker),
                kind: JointKind::Revolute,
            },
            JointSpec {
                id: "j_o4".into(),
                body_i: "ground".into(),
                body_j: "rocker".into(),
                frame_i: tr_x(fb.l1_ground),
                frame_j: Se3::identity(),
                kind: JointKind::Revolute,
            },
        ],
    };

    let ev1 = graph.evaluate_system(&mut || false).unwrap();
    let ev2 = graph.evaluate_system(&mut || false).unwrap();
    assert_eq!(ev1, ev2);
    assert!(ev1.residual_norm < 1.0e-12, "assembled 4-bar residual {:e}", ev1.residual_norm);
    // Overconstrained planar 4-bar in 3-D: Grübler = 18 - 20 = -2, YET instantaneous nullity == 1!
    assert_eq!(ev1.rank_report.grubler_kutzbach_count, -2);
    assert_eq!(ev1.rank_report.jacobian_rank, 17);
    assert_eq!(ev1.rank_report.instantaneous_nullity, 1);
    assert_eq!(ev1.rank_report.redundant_constraints, 3);
    assert!(ev1.rank_report.singular_or_dependent);
    assert!(!ev1.rank_report.global_mobility_certified);

    // Permutation invariance of BLAKE3 configuration identity!
    let mut perm_graph = graph.clone();
    perm_graph.bodies.reverse();
    perm_graph.joints.reverse();
    assert_eq!(
        perm_graph.configuration_identity_hex().unwrap(),
        ev1.configuration_id
    );

    // Holonomy report on the closed 4-bar loop closes to machine precision!
    let hol_rep = graph
        .audit_graph_holonomy(0.05, 1.0e-12, 1.0e-12, &mut || false)
        .unwrap();
    assert_eq!(hol_rep.loop_count, 1);
    assert!(hol_rep.all_loops_closed);

    // Continuation & monodromy:
    let cont = fb
        .continue_branch(BranchSign::Plus, 0.0, TAU, 36, 1.0e-12, &mut || false)
        .unwrap();
    let mono = audit_covering_monodromy(2, 64, &mut || false).unwrap();
    let replay_exact = ev1.residual_norm.to_bits() == ev2.residual_norm.to_bits()
        && ev1.configuration_id == ev2.configuration_id;
    assert!(replay_exact);

    // 4/4 hostile twin refusals:
    // H1: Nonholonomic rolling wheel refused positional reduction (Frobenius theorem)!
    let h1 = matches!(
        attempt_positional_reduction(PfaffianModel::RollingWheelUnicycle, &[0.1, 0.2, 0.5], 1.0e-6),
        Err(KinematicsError::NonholonomicFrobeniusRefusal { .. })
    );
    // H2: Unit/frame mismatch refused cleanly!
    let mm_frame = KinematicsFrameSpec {
        frame_id: "world_si".into(),
        length_unit: LengthUnit::Millimeters,
        angle_unit: "rad",
    };
    let h2 = matches!(
        graph.require_frame_matches(&mm_frame),
        Err(KinematicsError::FrameOrUnitMismatch { .. })
    );
    // H3: MAX_BODIES + 1 and MAX_JOINTS + 1 hard-bound refusals!
    let too_many_bodies = ConfigurationConstraintGraph {
        frame: KinematicsFrameSpec::default(),
        bodies: (0..=MAX_BODIES)
            .map(|i| BodyNode {
                id: format!("b{i}"),
                grounded: i == 0,
                pose: Se3::identity(),
            })
            .collect(),
        joints: Vec::new(),
    };
    let h3_b = matches!(
        too_many_bodies.validate(),
        Err(KinematicsError::BoundExceeded { what: "bodies", .. })
    );
    let too_many_joints = ConfigurationConstraintGraph {
        frame: KinematicsFrameSpec::default(),
        bodies: vec![
            BodyNode { id: "g".into(), grounded: true, pose: Se3::identity() },
            BodyNode { id: "m".into(), grounded: false, pose: Se3::identity() },
        ],
        joints: (0..=MAX_JOINTS)
            .map(|i| JointSpec {
                id: format!("j{i}"),
                body_i: "g".into(),
                body_j: "m".into(),
                frame_i: Se3::identity(),
                frame_j: Se3::identity(),
                kind: JointKind::Spherical,
            })
            .collect(),
    };
    let h3_j = matches!(
        too_many_joints.validate(),
        Err(KinematicsError::BoundExceeded { what: "joints", .. })
    );
    // H4: Cooperative cancellation refused cleanly!
    let h4 = matches!(
        graph.evaluate_system(&mut || true),
        Err(KinematicsError::Cancelled)
    );
    assert!(h1 && h2 && h3_b && h3_j && h4);

    let _ = 0.0_f64.sin();

    println!(
        "E1_CONFIGURATION_GRAPH_OK case=e1.configuration_graph seed=0 config_id={} res={:.3e} gk={} rank={} nullity={} cont_err={:.3e} mono_nontrivial={} replay_exact={replay_exact} hostile_refused=4/4",
        &ev1.configuration_id[..16],
        ev1.residual_norm,
        ev1.rank_report.grubler_kutzbach_count,
        ev1.rank_report.jacobian_rank,
        ev1.rank_report.instantaneous_nullity,
        cont.max_analytic_angle_error_rad,
        mono.nontrivial_monodromy,
    );
}
