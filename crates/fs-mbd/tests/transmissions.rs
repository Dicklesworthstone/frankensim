#![forbid(unsafe_code)]
//! Gauntlet G0/G1 verification for articulated actuator transmissions,
//! `TreeSparseFactor`-backed `reflected_mass` / `dampratio`, `BodyAdhesion`
//! suction grasping, and canonical MuJoCo 4.1.1 actuation clamping order.

use core::f64::consts::TAU;

use fs_ga::{Mat3, Se3, So3, So3Tangent, Vec3, Wrench, so3_right_jacobian_inverse};
use fs_math::det;
use fs_mbd::articulated::contact_geometry::{
    ArticulatedNormalContact, ContactCounterpart, LinkContactPoint, prepare_normal_contact,
};
use fs_mbd::articulated::joint_dynamics::evaluate_gravcomp;
use fs_mbd::articulated::transmission::{
    ActuatorClampDescriptor, AdhesionContact, BrokenRodPolicy, JointGear, SiteSpec, So3Target,
    SpatialGear, TendonSnapshot, Transmission, TransmissionContext, TransmissionError,
    TransmissionEval, TransmissionKinematics, actuator_acc0_from_factor,
    apply_canonical_clamping_pipeline, clamp_and_project_forces_into, dampratio_kv,
    evaluate_transmission, evaluate_transmission_into, expmap_to_so3, reflected_mass_at,
    reflected_mass_from_factor, so3_geodesic_error,
};
use fs_mbd::articulated::tree_sparse::{
    TreeBoundary, TreeSparseFactor, TreeSparseMatrix, crba_into,
};
use fs_mbd::articulated::workspace::ArticulatedWorkspace;
use fs_mbd::articulated::{
    ArticulatedModel, BaseState, JointLimits, JointModel, Link, SpatialInertia, forward_dynamics,
    forward_kinematics, integrate_pos,
};

const FD_EPS: f64 = 6.0e-6;
const ZERO_VEC: Vec3 = Vec3 {
    x: 0.0,
    y: 0.0,
    z: 0.0,
};

fn iso_inertia(mass: f64, i_diag: f64, com: Vec3) -> SpatialInertia {
    SpatialInertia::new(
        mass,
        com,
        Mat3 {
            m: [i_diag, 0.0, 0.0, 0.0, i_diag, 0.0, 0.0, 0.0, i_diag],
        },
    )
    .expect("valid isotropic inertia")
}

fn pose(rot_vec: Vec3, trans: Vec3) -> Se3 {
    let rot = So3::exp(So3Tangent::new(rot_vec)).expect("valid rotation");
    Se3::from_parts(rot, trans).expect("valid SE(3)")
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0, |acc, (x, y)| acc + x * y)
}

fn build_branched_3dof_tree() -> ArticulatedModel {
    // Link 0: common-ancestor revolute about Z.
    // Link 1: child of 0, revolute about Y (crank / target branch).
    // Link 2: child of 0, revolute about X (slider / ref branch).
    let l0 = Link::new(
        "trunk",
        None,
        pose(Vec3::new(0.05, -0.04, 0.02), Vec3::new(0.1, -0.2, 0.05)),
        JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
        iso_inertia(2.0, 0.4, ZERO_VEC),
    );
    let l1 = Link::new(
        "branch_a",
        Some(0),
        pose(Vec3::new(0.0, 0.1, -0.05), Vec3::new(0.3, 0.1, 0.0)),
        JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).unwrap(),
        iso_inertia(1.2, 0.2, Vec3::new(0.15, 0.0, 0.0)),
    );
    let l2 = Link::new(
        "branch_b",
        Some(0),
        pose(Vec3::new(-0.08, 0.0, 0.12), Vec3::new(-0.2, -0.1, 0.2)),
        JointModel::revolute(Vec3::new(1.0, 0.0, 0.0), None).unwrap(),
        iso_inertia(1.5, 0.25, Vec3::new(0.0, 0.0, 0.1)),
    );
    ArticulatedModel::new(vec![l0, l1, l2]).unwrap()
}

#[test]
fn g0_slider_crank_jacobian_fd_virtual_work_and_broken_rod() {
    let model = build_branched_3dof_tree();
    let base = BaseState::stationary(Se3::identity());
    let crank_site =
        SiteSpec::on_link(1, pose(Vec3::new(0.2, -0.1, 0.3), Vec3::new(0.4, 0.2, 0.1)));
    let slider_site = SiteSpec::on_link(
        2,
        pose(Vec3::new(-0.15, 0.25, -0.1), Vec3::new(0.1, -0.05, 0.3)),
    );
    let trn = Transmission::SliderCrank {
        crank_site,
        slider_site,
        crank_length_m: 1.35,
        gear: 2.5,
        broken_rod: BrokenRodPolicy::Clamp,
    };
    let qpos = [0.42, -0.31, 0.53];
    let qvel = [1.1, -0.7, 0.45];
    let ctx = TransmissionContext::default();

    let eval = evaluate_transmission(&model, base, &qpos, &qvel, &trn, &ctx).unwrap();
    assert_eq!(eval.out_dim, 1);
    assert!(!eval.broken_rod);
    let row = eval.row(0);
    // Rigid rotation of the common ancestor leaves both `a·v` and `||v||` invariant.
    assert!(
        row[0].abs() <= 1.0e-13,
        "common ancestor Jacobian should vanish, got {}",
        row[0]
    );

    // Central finite difference check <= 1e-9.
    for j in 0..model.dof_count() {
        let mut qp = qpos;
        let mut qm = qpos;
        qp[j] += FD_EPS;
        qm[j] -= FD_EPS;
        let ep = evaluate_transmission(&model, base, &qp, &qvel, &trn, &ctx).unwrap();
        let em = evaluate_transmission(&model, base, &qm, &qvel, &trn, &ctx).unwrap();
        let fd = (ep.length[0] - em.length[0]) / (2.0 * FD_EPS);
        let err = (fd - row[j]).abs();
        assert!(
            err <= 1.0e-9,
            "SliderCrank dof {j}: analytic={} fd={} err={err}",
            row[j],
            fd
        );
    }

    // Virtual work: tau · qdot == force * ldot.
    let force = 17.25;
    let mut tau = vec![0.0; model.dof_count()];
    eval.accumulate_transpose_into(&[force], &mut tau).unwrap();
    let power_joint = dot(&tau, &qvel);
    let power_act = force * eval.velocity[0];
    assert!(
        (power_joint - power_act).abs() <= 1.0e-13 * power_act.abs().max(1.0),
        "virtual work mismatch: {power_joint} vs {power_act}"
    );

    // Broken-rod guard: rod too short (`det <= 0`) clamps under Clamp and refuses under Refuse.
    let short_clamp = Transmission::SliderCrank {
        crank_site,
        slider_site,
        crank_length_m: 0.05,
        gear: 2.0,
        broken_rod: BrokenRodPolicy::Clamp,
    };
    let clamped = evaluate_transmission(&model, base, &qpos, &qvel, &short_clamp, &ctx).unwrap();
    assert!(clamped.broken_rod);
    assert!(clamped.length[0].is_finite());
    assert!(clamped.row(0).iter().all(|x| x.is_finite()));

    let short_refuse = Transmission::SliderCrank {
        crank_site,
        slider_site,
        crank_length_m: 0.05,
        gear: 2.0,
        broken_rod: BrokenRodPolicy::Refuse,
    };
    let refused = evaluate_transmission(&model, base, &qpos, &qvel, &short_refuse, &ctx);
    assert!(matches!(
        refused,
        Err(TransmissionError::BrokenSliderCrankRod {
            determinant,
            crank_length_m
        }) if determinant <= 0.0 && (crank_length_m - 0.05).abs() == 0.0
    ));
}

#[test]
fn g0_so3_geodesic_site_pair_and_ball_jacobian_fd_and_virtual_work() {
    let ctx = TransmissionContext::default();
    let base = BaseState::stationary(Se3::identity());

    // 1. Site + ref_site on branched 3-DOF tree (tests common-ancestor zeroing).
    let model = build_branched_3dof_tree();
    let site = SiteSpec::on_link(
        1,
        pose(Vec3::new(0.18, -0.22, 0.31), Vec3::new(0.2, 0.0, 0.0)),
    );
    let ref_site = SiteSpec::on_link(
        2,
        pose(Vec3::new(-0.14, 0.27, -0.09), Vec3::new(0.0, 0.15, 0.0)),
    );
    let trn_site = Transmission::So3Geodesic {
        target: So3Target::SitePair { site, ref_site },
    };
    let qpos = [0.35, -0.48, 0.61];
    let qvel = [-0.9, 0.65, -0.4];
    let eval = evaluate_transmission(&model, base, &qpos, &qvel, &trn_site, &ctx).unwrap();
    assert_eq!(eval.out_dim, 3);

    // Common ancestor DOF 0 must be identically 0.0 on all 3 rows.
    for r in 0..3 {
        assert_eq!(eval.row(r)[0], 0.0, "common ancestor row {r} not zeroed");
    }

    // Verify BOTH right Lie-group central FD (exact match to J) AND chart FD (J_r^{-1}(phi) * J).
    let phi0 = Vec3::new(eval.length[0], eval.length[1], eval.length[2]);
    let jr_inv = so3_right_jacobian_inverse(So3Tangent::new(phi0)).unwrap();
    for j in 0..model.dof_count() {
        let mut qp = qpos;
        let mut qm = qpos;
        qp[j] += FD_EPS;
        qm[j] -= FD_EPS;
        let kp = TransmissionKinematics::prepare(&model, base, &qp, &qvel).unwrap();
        let km = TransmissionKinematics::prepare(&model, base, &qm, &qvel).unwrap();
        let rp = kp
            .site_pose(ref_site)
            .unwrap()
            .rotation()
            .inverse()
            .compose(kp.site_pose(site).unwrap().rotation())
            .unwrap();
        let rm = km
            .site_pose(ref_site)
            .unwrap()
            .rotation()
            .inverse()
            .compose(km.site_pose(site).unwrap().rotation())
            .unwrap();
        let fd_lie = rp.body_minus(rm).unwrap().angular.scale(0.5 / FD_EPS);
        let fd_chart = (rp.log().angular - rm.log().angular).scale(0.5 / FD_EPS);

        let col = Vec3::new(eval.row(0)[j], eval.row(1)[j], eval.row(2)[j]);
        let col_chart = jr_inv.apply(col);
        assert!(
            (fd_lie - col).norm() <= 1.0e-9,
            "So3 site pair Lie FD dof {j}: analytic={col:?} fd={fd_lie:?}"
        );
        assert!(
            (fd_chart - col_chart).norm() <= 1.0e-9,
            "So3 site pair chart FD dof {j}: analytic={col_chart:?} fd={fd_chart:?}"
        );
    }

    // Virtual work: tau · qdot == force · ldot.
    let force = [4.5, -2.25, 3.75];
    let mut tau = vec![0.0; model.dof_count()];
    eval.accumulate_transpose_into(&force, &mut tau).unwrap();
    let p_jnt = dot(&tau, &qvel);
    let p_act = dot(&force, eval.velocities());
    assert!((p_jnt - p_act).abs() <= 1.0e-13 * p_act.abs().max(1.0));

    // 2. Ball joint target (includes manifold perturbation via `integrate_pos`).
    let ball_model = ArticulatedModel::new(vec![Link::new(
        "wrist",
        None,
        Se3::identity(),
        JointModel::ball(),
        iso_inertia(1.0, 0.15, ZERO_VEC),
    )])
    .unwrap();
    let q_so3 = expmap_to_so3(Vec3::new(0.3, -0.45, 0.25)).unwrap();
    let qq = q_so3.as_quat();
    let q_ball = [qq.w, qq.x, qq.y, qq.z];
    let v_ball = [0.7, -0.3, 1.2];
    let trn_ball = Transmission::So3Geodesic {
        target: So3Target::BallJoint { link: 0 },
    };
    let eb = evaluate_transmission(&ball_model, base, &q_ball, &v_ball, &trn_ball, &ctx).unwrap();
    let q_rec = expmap_to_so3(Vec3::new(eb.length[0], eb.length[1], eb.length[2])).unwrap();
    assert!(so3_geodesic_error(q_so3, q_rec).unwrap().norm() <= 1.0e-14);
    for j in 0..3 {
        let mut ej = [0.0; 3];
        ej[j] = 1.0;
        let qp = integrate_pos(&ball_model, &q_ball, &ej, FD_EPS).unwrap();
        let qm = integrate_pos(&ball_model, &q_ball, &ej, -FD_EPS).unwrap();
        let ep = evaluate_transmission(&ball_model, base, &qp, &v_ball, &trn_ball, &ctx).unwrap();
        let em = evaluate_transmission(&ball_model, base, &qm, &v_ball, &trn_ball, &ctx).unwrap();
        let rp = expmap_to_so3(Vec3::new(ep.length[0], ep.length[1], ep.length[2])).unwrap();
        let rm = expmap_to_so3(Vec3::new(em.length[0], em.length[1], em.length[2])).unwrap();
        let fd = rp.body_minus(rm).unwrap().angular.scale(0.5 / FD_EPS);
        let col = Vec3::new(eb.row(0)[j], eb.row(1)[j], eb.row(2)[j]);
        assert!(
            (fd - col).norm() <= 1.0e-9,
            "ball dof {j}: {col:?} vs {fd:?}"
        );
    }
    let mut tau_b = [0.0; 3];
    eb.accumulate_transpose_into(&force, &mut tau_b).unwrap();
    assert!((dot(&tau_b, &v_ball) - dot(&force, eb.velocities())).abs() <= 1.0e-13);
}

#[test]
fn g0_joint_in_parent_site_tendon_and_wrap_period() {
    let base = BaseState::stationary(Se3::identity());
    let ctx = TransmissionContext::default();

    // Ball joint: JointInParent rotates parent-frame gear axis by q^{-1} into child frame.
    let ball = ArticulatedModel::new(vec![Link::new(
        "ball",
        None,
        Se3::identity(),
        JointModel::ball(),
        iso_inertia(1.0, 0.2, ZERO_VEC),
    )])
    .unwrap();
    let rot = expmap_to_so3(Vec3::new(0.4, -0.3, 0.5)).unwrap();
    let q = rot.as_quat();
    let qpos = [q.w, q.x, q.y, q.z];
    let qvel = [0.2, -0.5, 0.8];
    let g_parent = Vec3::new(1.0, 2.0, -0.5);
    let trn_j = Transmission::Joint {
        link: 0,
        gear: JointGear::Ball(g_parent),
    };
    let trn_jp = Transmission::JointInParent {
        link: 0,
        gear: JointGear::Ball(g_parent),
    };
    let ej = evaluate_transmission(&ball, base, &qpos, &qvel, &trn_j, &ctx).unwrap();
    let ejp = evaluate_transmission(&ball, base, &qpos, &qvel, &trn_jp, &ctx).unwrap();
    let expected_jp = rot.inverse().rotate(g_parent).unwrap();
    assert!(
        (Vec3::new(ejp.row(0)[0], ejp.row(0)[1], ejp.row(0)[2]) - expected_jp).norm() <= 1.0e-14
    );
    // Expmap is fixed by q, so length = axis · gear == axis · (q^{-1} gear).
    assert!((ej.length[0] - ejp.length[0]).abs() <= 1.0e-14);
    assert!(
        (trn_j.rotational_wrap_period(&ball).unwrap() - TAU * g_parent.norm()).abs() <= 1.0e-13
    );

    // Free joint: linear unchanged, angular rotated by q^{-1} under JointInParent.
    let free = ArticulatedModel::new(vec![Link::new(
        "free",
        None,
        Se3::identity(),
        JointModel::free(),
        iso_inertia(2.0, 0.5, ZERO_VEC),
    )])
    .unwrap();
    let q_free = [0.5, -0.2, 1.0, q.w, q.x, q.y, q.z];
    let v_free = [0.1, 0.2, 0.3, 0.4, -0.2, 0.6];
    let sg = SpatialGear::new(Vec3::new(2.0, -1.0, 0.5), g_parent);
    let trn_fp = Transmission::JointInParent {
        link: 0,
        gear: JointGear::Free(sg),
    };
    let efp = evaluate_transmission(&free, base, &q_free, &v_free, &trn_fp, &ctx).unwrap();
    assert_eq!(efp.length[0], 0.0);
    assert_eq!(&efp.row(0)[0..3], &[2.0, -1.0, 0.5]);
    assert!(
        (Vec3::new(efp.row(0)[3], efp.row(0)[4], efp.row(0)[5]) - expected_jp).norm() <= 1.0e-14
    );

    // Site with ref_site zeros common-ancestor DOF and checks rotational wrap period.
    let tree = build_branched_3dof_tree();
    let s1 = SiteSpec::on_link(
        1,
        pose(Vec3::new(0.1, 0.2, -0.1), Vec3::new(0.25, 0.1, 0.0)),
    );
    let s2 = SiteSpec::on_link(2, pose(Vec3::new(-0.1, 0.1, 0.2), Vec3::new(0.0, 0.1, 0.2)));
    let trn_site = Transmission::Site {
        site: s1,
        ref_site: Some(s2),
        gear: SpatialGear::new(Vec3::new(1.0, -0.5, 0.25), Vec3::new(0.0, 0.0, 2.0)),
    };
    let qt = [0.2, -0.3, 0.4];
    let vt = [0.9, -0.4, 0.2];
    let es = evaluate_transmission(&tree, base, &qt, &vt, &trn_site, &ctx).unwrap();
    assert_eq!(es.row(0)[0], 0.0);
    assert!(trn_site.rotational_wrap_period(&tree).is_none());

    let trn_site_rot = Transmission::Site {
        site: s1,
        ref_site: Some(s2),
        gear: SpatialGear::angular_only(Vec3::new(0.0, 3.0, 4.0)),
    };
    assert!((trn_site_rot.rotational_wrap_period(&tree).unwrap() - TAU * 5.0).abs() <= 1.0e-13);

    // Tendon hook scaling.
    let ten_jac = [0.5, -1.25, 0.75];
    let ten_snap = [TendonSnapshot {
        length: 0.4,
        jacobian: &ten_jac,
        act_force_range: None,
    }];
    let tctx = TransmissionContext {
        tendons: &ten_snap,
        contacts: &[],
    };
    let trn_ten = Transmission::Tendon {
        tendon_index: 0,
        gear: 3.0,
    };
    let et = evaluate_transmission(&tree, base, &qt, &vt, &trn_ten, &tctx).unwrap();
    assert!((et.length[0] - 1.2).abs() <= 1.0e-15);
    assert_eq!(et.row(0), &[1.5, -3.75, 2.25]);

    // Limited revolute joint has no continuous wrap period; unlimited has 2*pi*|gear|.
    let lim = JointLimits::new(-1.0, 1.0, 10.0, 20.0).unwrap();
    let rev_model = ArticulatedModel::new(vec![
        Link::new(
            "cont",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
            iso_inertia(1.0, 0.1, ZERO_VEC),
        ),
        Link::new(
            "limited",
            Some(0),
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), Some(lim)).unwrap(),
            iso_inertia(1.0, 0.1, ZERO_VEC),
        ),
    ])
    .unwrap();
    assert!(
        (Transmission::scalar_joint(0, -2.5)
            .rotational_wrap_period(&rev_model)
            .unwrap()
            - TAU * 2.5)
            .abs()
            <= 1.0e-13
    );
    assert!(
        Transmission::scalar_joint(1, 2.5)
            .rotational_wrap_period(&rev_model)
            .is_none()
    );
}

#[test]
fn g1_body_adhesion_holds_box_against_gravity_and_releases() {
    // Two disjoint trees in one forest:
    // - Link 0: vertical suction gripper on a Prismatic(+Z) rail at z = 1.0 m.
    // - Link 1: dynamic payload box (m = 1.5 kg) on a Free joint hanging below gripper.
    let box_mass = 1.5;
    let g = 9.81;
    let gravity = Vec3::new(0.0, 0.0, -g);
    let model = ArticulatedModel::new(vec![
        Link::new(
            "gripper",
            None,
            pose(ZERO_VEC, Vec3::new(0.0, 0.0, 1.0)),
            JointModel::prismatic(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
            iso_inertia(5.0, 0.5, ZERO_VEC),
        ),
        Link::new(
            "box",
            None,
            Se3::identity(),
            JointModel::free(),
            iso_inertia(box_mass, 0.1, ZERO_VEC),
        ),
    ])
    .unwrap();
    let base = BaseState::stationary(Se3::identity());
    let qpos = [0.0, 0.0, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0];
    let qvel = vec![0.0; model.dof_count()];
    let trn = Transmission::BodyAdhesion { link: 0 };
    let gain = 25.0; // F_adh = 25 N > m * g = 14.715 N when ctrl = 1.0.
    let margin = 0.005;

    // 4-corner suction pad contacts (normal points from box -> gripper = +Z).
    // Include one out-of-gap contact and one non-rigid contact that must be ignored!
    let corners = [
        (0.05, 0.05, 0.0),    // touching (active)
        (-0.05, 0.05, 0.0),   // touching (active)
        (0.05, -0.05, 0.003), // in-gap (<= margin)
        (-0.05, -0.05, 0.004),
    ];
    let mut contacts: Vec<AdhesionContact> = corners
        .iter()
        .map(|&(x, y, gap)| AdhesionContact {
            link_a: 0,
            link_b: Some(1),
            point_world: Vec3::new(x, y, 0.95),
            normal_world: Vec3::new(0.0, 0.0, 1.0),
            gap_m: gap,
            margin_m: margin,
            is_rigid: true,
        })
        .collect();
    // Ignored: outside gap.
    contacts.push(AdhesionContact {
        link_a: 0,
        link_b: Some(1),
        point_world: Vec3::new(0.0, 0.0, 0.95),
        normal_world: Vec3::new(0.0, 0.0, 1.0),
        gap_m: 0.02,
        margin_m: margin,
        is_rigid: true,
    });
    // Ignored: flex / non-rigid.
    contacts.push(AdhesionContact {
        link_a: 0,
        link_b: Some(1),
        point_world: Vec3::new(0.0, 0.0, 0.95),
        normal_world: Vec3::new(0.0, 0.0, 1.0),
        gap_m: 0.0,
        margin_m: margin,
        is_rigid: false,
    });

    let ctx = TransmissionContext {
        tendons: &[],
        contacts: &contacts,
    };
    let eval = evaluate_transmission(&model, base, &qpos, &qvel, &trn, &ctx).unwrap();
    assert_eq!(eval.active_contact_count, 4);
    // Averaging -1/4 * sum(J_n) yields -1 on gripper_z (dof 0), +1 on box_z (dof 3), zero net moment!
    assert!((eval.row(0)[0] - (-1.0)).abs() <= 1.0e-14);
    assert!((eval.row(0)[3] - 1.0).abs() <= 1.0e-14);
    for &dof in &[1usize, 2, 4, 5, 6] {
        assert!(
            eval.row(0)[dof].abs() <= 1.0e-14,
            "dof {dof} = {}",
            eval.row(0)[dof]
        );
    }

    // With ctrl = 1.0, box accelerates upward (F_adh > m * g) and gripper feels equal & opposite.
    let f_adh = gain * 1.0;
    let mut qfrc = vec![0.0; model.dof_count()];
    eval.accumulate_transpose_into(&[f_adh], &mut qfrc).unwrap();
    assert!(
        (qfrc[0] + qfrc[3]).abs() <= 1.0e-14,
        "Newton 3rd law violated"
    );
    let zero_ext = vec![Wrench::default(); model.link_count()];
    let fd_held = forward_dynamics(&model, base, &qpos, &qvel, &qfrc, gravity, &zero_ext).unwrap();
    let expected_box_az = f_adh / box_mass - g;
    assert!(expected_box_az > 0.0);
    assert!((fd_held.generalized_acceleration[3] - expected_box_az).abs() <= 1.0e-12);

    // Release when ctrl = 0 -> box free-falls at -g.
    let qfrc_zero = vec![0.0; model.dof_count()];
    let fd_zero =
        forward_dynamics(&model, base, &qpos, &qvel, &qfrc_zero, gravity, &zero_ext).unwrap();
    assert!((fd_zero.generalized_acceleration[3] - (-g)).abs() <= 1.0e-12);

    // Release when all contacts move outside gap -> Jacobian is zero even with ctrl = 1.0.
    let far_contacts = [AdhesionContact {
        link_a: 0,
        link_b: Some(1),
        point_world: Vec3::new(0.0, 0.0, 0.95),
        normal_world: Vec3::new(0.0, 0.0, 1.0),
        gap_m: 0.01,
        margin_m: margin,
        is_rigid: true,
    }];
    let far_ctx = TransmissionContext {
        tendons: &[],
        contacts: &far_contacts,
    };
    let eval_far = evaluate_transmission(&model, base, &qpos, &qvel, &trn, &far_ctx).unwrap();
    assert_eq!(eval_far.active_contact_count, 0);
    assert!(eval_far.row(0).iter().all(|&x| x == 0.0));
    let mut qfrc_far = vec![0.0; model.dof_count()];
    eval_far
        .accumulate_transpose_into(&[f_adh], &mut qfrc_far)
        .unwrap();
    let fd_far =
        forward_dynamics(&model, base, &qpos, &qvel, &qfrc_far, gravity, &zero_ext).unwrap();
    assert!((fd_far.generalized_acceleration[3] - (-g)).abs() <= 1.0e-12);

    // Verify helper constructor `AdhesionContact::from_normal_geometry`.
    let kin = forward_kinematics(&model, base, &qpos, &qvel).unwrap();
    let nc = ArticulatedNormalContact {
        point: LinkContactPoint {
            system_index: 0,
            link_index: 0,
            point_body: Vec3::new(0.0, 0.0, -0.05),
        },
        other: ContactCounterpart::Body(LinkContactPoint {
            system_index: 0,
            link_index: 1,
            point_body: Vec3::new(0.0, 0.0, 0.048),
        }),
        normal_world: Vec3::new(0.0, 0.0, 1.0),
        activation_tolerance: margin,
        restitution: 0.0,
    };
    let geom = prepare_normal_contact(&nc, 0, &[&kin]).unwrap();
    let from_geom = AdhesionContact::from_normal_geometry(&geom, margin);
    assert!(from_geom.engages(0));
    assert!((from_geom.gap_m - 0.002).abs() <= 1.0e-14);
}

#[test]
fn g1_position_dampratio_critically_damped_across_10x_inertia() {
    let base = BaseState::stationary(Se3::identity());
    let ctx = TransmissionContext::default();
    let kp = 36.0;
    let gear = 2.5;
    let q_target = 0.8;
    let u_target = q_target * gear;
    let dt = 2.0e-4;

    for &(i_link, armature) in &[(0.15, 0.05), (0.60, 0.0), (1.80, 0.20)] {
        let i_eff = i_link + armature; // spans 0.2 -> 2.0 kg*m^2 (exact 10x!)
        let joint = JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None)
            .unwrap()
            .with_armature(armature)
            .unwrap();
        let model = ArticulatedModel::new(vec![Link::new(
            "pendulum",
            None,
            Se3::identity(),
            joint,
            iso_inertia(1.0, i_link, ZERO_VEC),
        )])
        .unwrap();
        let qpos0 = model.neutral_qpos();
        let trn = Transmission::scalar_joint(0, gear);

        // Reflected mass from `qpos0` via CRBA + TreeSparseFactor.
        let m_refl = reflected_mass_at(&model, base, &qpos0, &trn, &ctx).unwrap();
        let expected_m_refl = i_eff / (gear * gear);
        assert!(
            (m_refl - expected_m_refl).abs() <= 1.0e-13 * expected_m_refl,
            "m_refl={m_refl} expected={expected_m_refl}"
        );

        // Also verify `actuator_acc0_from_factor` = |gear| / i_eff.
        let pat = model.tree_sparsity(TreeBoundary::Prescribed, 1).unwrap();
        let mut ws = ArticulatedWorkspace::new(&model);
        let mut mass_mat = TreeSparseMatrix::new(&pat);
        crba_into(&model, &qpos0, &mut ws, &mut mass_mat).unwrap();
        let mut factor = TreeSparseFactor::new(&pat);
        factor.factor_into(&mass_mat).unwrap();
        let eval0 = evaluate_transmission(&model, base, &qpos0, &[0.0], &trn, &ctx).unwrap();
        assert!((reflected_mass_from_factor(&factor, &eval0).unwrap() - m_refl).abs() <= 1.0e-15);
        let mut scratch = [0.0; 1];
        let mut acc0 = [0.0; 1];
        actuator_acc0_from_factor(&factor, &eval0, &mut scratch, &mut acc0).unwrap();
        assert!((acc0[0] - gear / i_eff).abs() <= 1.0e-13);

        // Compute critically damped gain (zeta = 1.0) without hand-tuning kv!
        let kv = dampratio_kv(kp, 1.0, m_refl).unwrap();
        let wn = det::sqrt(kp * gear * gear / i_eff);

        // Integrate step response using RK4 over `fs-mbd`'s `forward_dynamics`.
        let mut q = 0.0_f64;
        let mut v = 0.0_f64;
        let mut max_q = 0.0_f64;
        let ext = [Wrench::default()];
        let accel = |qp: f64, qv: f64| -> f64 {
            let f = kp * (u_target - gear * qp) - kv * (gear * qv);
            let tau = gear * f;
            forward_dynamics(&model, base, &[qp], &[qv], &[tau], ZERO_VEC, &ext)
                .unwrap()
                .generalized_acceleration[0]
        };

        // 2% settling time for critical damping: (1 + wn * t_s) * exp(-wn * t_s) = 0.02 => wn * t_s ≈ 5.8339.
        let total_steps = ((6.0 / wn) / dt).round() as usize;
        let mut t_settle_2pct: Option<f64> = None;
        for step in 0..total_steps {
            let k1q = v;
            let k1v = accel(q, v);
            let k2q = v + 0.5 * dt * k1v;
            let k2v = accel(q + 0.5 * dt * k1q, v + 0.5 * dt * k1v);
            let k3q = v + 0.5 * dt * k2v;
            let k3v = accel(q + 0.5 * dt * k2q, v + 0.5 * dt * k2v);
            let k4q = v + dt * k3v;
            let k4v = accel(q + dt * k3q, v + dt * k3v);
            q += (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q);
            v += (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
            max_q = max_q.max(q);
            let t = (step + 1) as f64 * dt;
            if t_settle_2pct.is_none() && (q_target - q).abs() <= 0.02 * q_target {
                t_settle_2pct = Some(t);
            }
            if step % 200 == 0 {
                let exact = q_target * (1.0 - (1.0 + wn * t) * det::exp(-wn * t));
                assert!(
                    (q - exact).abs() <= 1.0e-7,
                    "i_eff={i_eff} t={t}: q={q} exact={exact}"
                );
            }
        }

        // Strict 0% overshoot.
        assert!(
            max_q <= q_target + 1.0e-12,
            "overshoot detected for i_eff={i_eff}: max_q={max_q} target={q_target}"
        );
        // Exact analytical 2% settling time: wn * t_s ≈ 5.833918.
        let ts = t_settle_2pct.expect("settled within 6 / wn");
        let expected_ts = 5.833_918_48 / wn;
        assert!(
            (ts - expected_ts).abs() <= 2.0 * dt,
            "i_eff={i_eff}: t_s={ts} expected={expected_ts}"
        );
    }
}

#[test]
fn canonical_clamping_order_incl_tendon_so3_and_preclamp_actgravcomp() {
    // Link 0: horizontal arm (m = 2 kg, COM at x = 0.5 m) with revolute about Y,
    // gravcomp = 1.0, act_gravcomp = true, effort limit = 15 N*m.
    // Under g = (0, 0, -10), weight force is (0, 0, -20), compensation force is
    // (0, 0, +20) at x = 0.5 => torque = r × F = (0.5, 0, 0) × (0, 0, +20) = (0, -10, 0) N*m!
    // Link 1: Ball joint for SO(3) norm-preserving torque clamp test.
    let lim0 = JointLimits::new(-3.0, 3.0, 10.0, 15.0).unwrap();
    let l0 = Link::new(
        "arm",
        None,
        Se3::identity(),
        JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), Some(lim0))
            .unwrap()
            .with_act_gravcomp(true),
        iso_inertia(2.0, 0.4, Vec3::new(0.5, 0.0, 0.0)),
    )
    .with_gravcomp(1.0)
    .unwrap();
    let l1 = Link::new(
        "wrist",
        Some(0),
        pose(ZERO_VEC, Vec3::new(1.0, 0.0, 0.0)),
        JointModel::ball(),
        iso_inertia(0.5, 0.1, ZERO_VEC),
    );
    let model = ArticulatedModel::new(vec![l0, l1]).unwrap();
    let base = BaseState::stationary(Se3::identity());
    let qpos = model.neutral_qpos();
    let qvel = vec![0.0; model.dof_count()];
    let gravity = Vec3::new(0.0, 0.0, -10.0);

    let gc = evaluate_gravcomp(&model, base, &qpos, gravity).unwrap();
    assert!((gc[0] - (-10.0)).abs() <= 1.0e-13, "gc[0] = {}", gc[0]);

    // Two tendon actuators sharing tendon 0 (pulling link 0 with negative torque: J = [-1, 0, 0, 0]).
    // Raw forces after ctrl clamp & delay: 30 N and 10 N -> sum = 40 N > tendon limit 20 N
    // -> proportional scale 0.5x => 15 N and 5 N.
    // Actuator 0 has force_range [0, 12] -> clamped to 12 N; actuator 1 stays 5 N.
    // Total projected torque on link 0: (-1) * (12 + 5) = -17 N*m.
    // Wait: test negative ctrl = -20 clamped to [-10, 10] -> -10? Better:
    // Use act0 raw_ctrl = 25 clamped to [0, 15] -> delayed halves? Let delay inject known value:
    // keep delay multiplying by 1.0 except recording shift so every stage is asserted explicitly!
    let ten_jac = [-1.0, 0.0, 0.0, 0.0];
    let ten_snap = [TendonSnapshot {
        length: 0.0,
        jacobian: &ten_jac,
        act_force_range: Some([-20.0, 20.0]),
    }];
    let ctx = TransmissionContext {
        tendons: &ten_snap,
        contacts: &[],
    };
    let trn_t0 = Transmission::Tendon {
        tendon_index: 0,
        gear: 1.0,
    };
    let trn_t1 = Transmission::Tendon {
        tendon_index: 0,
        gear: 1.0,
    };
    let trn_so3 = Transmission::So3Geodesic {
        target: So3Target::BallJoint { link: 1 },
    };
    let prepared = TransmissionKinematics::prepare(&model, base, &qpos, &qvel).unwrap();
    let mut ev_t0 = TransmissionEval::new(1, model.dof_count());
    let mut ev_t1 = TransmissionEval::new(1, model.dof_count());
    let mut ev_so3 = TransmissionEval::new(3, model.dof_count());
    evaluate_transmission_into(&model, &prepared, &qpos, &qvel, &trn_t0, &ctx, &mut ev_t0).unwrap();
    evaluate_transmission_into(&model, &prepared, &qpos, &qvel, &trn_t1, &ctx, &mut ev_t1).unwrap();
    evaluate_transmission_into(&model, &prepared, &qpos, &qvel, &trn_so3, &ctx, &mut ev_so3)
        .unwrap();

    let descs = [
        ActuatorClampDescriptor {
            ctrl_dim: 1,
            ctrl_range: Some([0.0, 30.0]),
            force_range: Some([0.0, 8.0]), // will clip 15 -> 8 AFTER tendon scaling!
            transmission: &trn_t0,
            eval: &ev_t0,
        },
        ActuatorClampDescriptor {
            ctrl_dim: 1,
            ctrl_range: Some([0.0, 20.0]),
            force_range: Some([0.0, 10.0]),
            transmission: &trn_t1,
            eval: &ev_t1,
        },
        ActuatorClampDescriptor {
            ctrl_dim: 3,
            ctrl_range: None,
            force_range: Some([0.0, 5.0]), // norm-preserving clamp on [6, 8, 0] (norm 10 -> 5)!
            transmission: &trn_so3,
            eval: &ev_so3,
        },
    ];
    // raw_ctrl: act0 = 50 (clamped to 30), act1 = 10 (kept), so3 = [6, 8, 0]
    let raw_ctrl = [50.0, 10.0, 6.0, 8.0, 0.0];
    let tendon_ranges = [Some([-20.0, 20.0])];

    let res = apply_canonical_clamping_pipeline::<TransmissionError, _, _>(
        &model,
        base,
        &qpos,
        gravity,
        &descs,
        &raw_ctrl,
        &tendon_ranges,
        None,
        |_idx, clamped, delayed| {
            delayed.copy_from_slice(clamped);
            Ok(())
        },
        |_idx, delayed, _eval, force_out| {
            force_out.copy_from_slice(delayed);
            Ok(())
        },
    )
    .unwrap();

    // Stage 1: ctrl clamped: [30, 10, 6, 8, 0]
    assert_eq!(res.ctrl_clamped, vec![30.0, 10.0, 6.0, 8.0, 0.0]);
    // Stage 4: tendon total = 40 > 20 -> scaled by 0.5 => [15, 5]
    assert!((res.force_post_tendon[0] - 15.0).abs() <= 1.0e-14);
    assert!((res.force_post_tendon[1] - 5.0).abs() <= 1.0e-14);
    // Stage 5: actuator_force_range clips act0: 15 -> 8, keeps act1: 5, SO3 [6, 8, 0] -> [3, 4, 0]
    assert!((res.force_clamped[0] - 8.0).abs() <= 1.0e-14);
    assert!((res.force_clamped[1] - 5.0).abs() <= 1.0e-14);
    assert!((res.force_clamped[2] - 3.0).abs() <= 1.0e-14);
    assert!((res.force_clamped[3] - 4.0).abs() <= 1.0e-14);
    assert!(res.force_clamped[4].abs() <= 1.0e-14);
    assert_eq!(res.actuator_saturated, vec![true, false, true]);

    // Stage 6: qfrc_projected[0] = -(8 + 5) = -13 (INSIDE [-15, 15] BEFORE gravcomp!).
    assert!((res.qfrc_projected[0] - (-13.0)).abs() <= 1.0e-14);
    // Stage 7: add jnt_actgravcomp (-10) BEFORE clamping => -23!
    assert!((res.qfrc_actuator_unclamped[0] - (-23.0)).abs() <= 1.0e-13);
    // Stage 8: jnt_actfrcrange [-15, 15] clamps -23 -> -15 (NOT -13 + (-10) = -23!).
    assert!((res.qfrc_actuator[0] - (-15.0)).abs() <= 1.0e-14);
    assert!(res.joint_saturated[0]);
    // Wrist SO3 torque passed through direction-preserving [3, 4, 0].
    assert!((res.qfrc_actuator[1] - 3.0).abs() <= 1.0e-14);
    assert!((res.qfrc_actuator[2] - 4.0).abs() <= 1.0e-14);
    assert!(res.qfrc_actuator[3].abs() <= 1.0e-14);

    // Zero-alloc tail helper matches bit-for-bit.
    let mut forces_buf = res.force_raw.clone();
    let mut ten_scratch = [0.0; 1];
    let mut qfrc_buf = vec![0.0; model.dof_count()];
    clamp_and_project_forces_into(
        &model,
        &descs,
        &tendon_ranges,
        &mut ten_scratch,
        &gc,
        None,
        &mut forces_buf,
        &mut qfrc_buf,
    )
    .unwrap();
    assert_eq!(forces_buf, res.force_clamped);
    assert_eq!(qfrc_buf, res.qfrc_actuator);
}

#[test]
fn transmission_refusals_are_typed_and_strict() {
    let model = ArticulatedModel::new(vec![
        Link::new(
            "base_fixed",
            None,
            Se3::identity(),
            JointModel::FIXED,
            iso_inertia(1.0, 0.1, ZERO_VEC),
        ),
        Link::new(
            "hinge",
            Some(0),
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
            iso_inertia(1.0, 0.1, ZERO_VEC),
        ),
    ])
    .unwrap();
    let base = BaseState::stationary(Se3::identity());
    let qpos = [0.0];
    let qvel = [0.0];
    let ctx = TransmissionContext::default();

    assert!(matches!(
        Transmission::scalar_joint(0, 1.0).validate(&model),
        Err(TransmissionError::FixedJointTarget { link: 0 })
    ));
    assert!(matches!(
        Transmission::scalar_joint(9, 1.0).validate(&model),
        Err(TransmissionError::InvalidLinkIndex {
            link: 9,
            link_count: 2
        })
    ));
    assert!(matches!(
        Transmission::Joint {
            link: 1,
            gear: JointGear::Ball(Vec3::new(1.0, 0.0, 0.0)),
        }
        .validate(&model),
        Err(TransmissionError::IncompatibleJointKind { link: 1, .. })
    ));
    assert!(matches!(
        Transmission::So3Geodesic {
            target: So3Target::BallJoint { link: 1 }
        }
        .validate(&model),
        Err(TransmissionError::IncompatibleJointKind { link: 1, .. })
    ));
    assert!(matches!(
        evaluate_transmission(
            &model,
            base,
            &qpos,
            &qvel,
            &Transmission::Tendon {
                tendon_index: 0,
                gear: 1.0
            },
            &ctx,
        ),
        Err(TransmissionError::InvalidTendonIndex {
            tendon: 0,
            tendon_count: 0
        })
    ));
    // Zero gear -> zero reflected mobility refusal.
    assert!(matches!(
        reflected_mass_at(
            &model,
            base,
            &qpos,
            &Transmission::scalar_joint(1, 0.0),
            &ctx
        ),
        Err(TransmissionError::ZeroReflectedMobility { .. })
    ));
    // Negative dampratio refused.
    assert!(matches!(
        dampratio_kv(10.0, -0.5, 1.0),
        Err(TransmissionError::InvalidParameter { .. })
    ));
    // Degenerate zero contact normal refused when contact engages.
    let bad_contact = [AdhesionContact {
        link_a: 1,
        link_b: None,
        point_world: ZERO_VEC,
        normal_world: ZERO_VEC,
        gap_m: 0.0,
        margin_m: 0.01,
        is_rigid: true,
    }];
    let bad_ctx = TransmissionContext {
        tendons: &[],
        contacts: &bad_contact,
    };
    assert!(matches!(
        evaluate_transmission(
            &model,
            base,
            &qpos,
            &qvel,
            &Transmission::BodyAdhesion { link: 1 },
            &bad_ctx,
        ),
        Err(TransmissionError::DegenerateContactNormal { contact: 0 })
    ));
}
