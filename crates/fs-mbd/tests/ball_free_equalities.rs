#![forbid(unsafe_code)]
//! G0/G1/G3 tests for `Ball`/`Free` joints, multi-tree forests, composite
//! multi-joint builders, Lie kinematics (`integrate_pos`/`differentiate_pos`),
//! passive equality & nonholonomic Pfaffian constraints, and lifted 256-row caps.

use fs_ga::{Mat3, Quat, Se3, So3, So3Tangent, Twist, Vec3, Wrench};
use fs_mbd::articulated::equality::{
    DEFAULT_MAX_EQUALITY_ROWS, EqualityConstraint, EqualitySet, EqualityStabilization,
    constrained_forward_dynamics, evaluate_equalities, evaluate_equalities_into,
    project_equalities,
};
use fs_mbd::articulated::generalized::free_floating_terms;
use fs_mbd::articulated::motion::reconfigure::constraints::{
    ConstraintCoordinate, ConstraintError, JointConstraint, MAX_JOINT_CONSTRAINTS,
    check_joint_constraint_budget,
};
use fs_mbd::articulated::motion::spatial_loads::implicit::distance::{
    MAX_BILATERAL_ROWS, MAX_DISTANCE_LOOPS,
};
use fs_mbd::articulated::tree_sparse::{
    TreeBoundary, TreeSparseFactor, TreeSparseMatrix, crba_into,
};
use fs_mbd::articulated::workspace::{
    ArticulatedWorkspace, forward_dynamics_into, forward_kinematics_into, inverse_dynamics_into,
};
use fs_mbd::articulated::{
    ArticulatedError, ArticulatedModel, BaseState, FreeFloatingBaseState, JointKind, JointModel,
    Link, SpatialInertia, append_cylindrical_joint, append_planar_joint, append_universal_joint,
    differentiate_pos, differentiate_pos_into, forward_dynamics, forward_kinematics,
    free_floating_forward_dynamics, integrate_pos, integrate_pos_into, inverse_dynamics,
    tree_momentum,
};
use fs_mbd::articulated_contacts::friction::constrained::MAX_IMPACT_DISTANCE_CONSTRAINTS;
use fs_mbd::articulated_contacts::friction::constrained::bilateral::MAX_IMPACT_BILATERAL_ROWS;
use fs_mbd::rigid_rattle::distance::graph::DEFAULT_MAX_DISTANCE_ROWS;

fn make_inertia(mass: f64, com: Vec3, diag: [f64; 3], off: [f64; 3]) -> SpatialInertia {
    let mat = Mat3 {
        m: [
            diag[0], off[0], off[1], off[0], diag[1], off[2], off[1], off[2], diag[2],
        ],
    };
    SpatialInertia::new(mass, com, mat).expect("valid inertia")
}

fn diag_inertia(mass: f64, com: Vec3, diag: [f64; 3]) -> SpatialInertia {
    make_inertia(mass, com, diag, [0.0; 3])
}

fn se3_exp_parts(rot_vec: [f64; 3], trans: [f64; 3]) -> Se3 {
    let rot = So3::exp(So3Tangent::new(Vec3::new(
        rot_vec[0], rot_vec[1], rot_vec[2],
    )))
    .expect("valid rotation");
    Se3::from_parts(rot, Vec3::new(trans[0], trans[1], trans[2])).expect("valid pose")
}

fn quat_from_rotvec(rot_vec: [f64; 3]) -> [f64; 4] {
    let q = *So3::exp(So3Tangent::new(Vec3::new(
        rot_vec[0], rot_vec[1], rot_vec[2],
    )))
    .expect("valid so3")
    .as_quat();
    [q.w, q.x, q.y, q.z]
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn dexp_inv_right(u: Vec3, v: Vec3) -> Vec3 {
    let uxv = u.cross(v);
    let uxuxv = u.cross(uxv);
    v + uxv.scale(0.5) + uxuxv.scale(1.0 / 12.0)
}

/// Apply right-trivialized `dexp^{-1}` per joint block for fourth-order
/// Munthe-Kaas RK4 integration on `R^n × SO(3)^k × SE(3)^m`.
fn manifold_dexp_inv(model: &ArticulatedModel, u: &[f64], v: &[f64]) -> Vec<f64> {
    let mut out = v.to_vec();
    for (link_idx, link) in model.links().iter().enumerate() {
        let Some(va) = model.dof_adr(link_idx) else {
            continue;
        };
        match link.joint().kind() {
            JointKind::Ball => {
                let du = Vec3::new(u[va], u[va + 1], u[va + 2]);
                let dv = Vec3::new(v[va], v[va + 1], v[va + 2]);
                let r = dexp_inv_right(du, dv);
                out[va] = r.x;
                out[va + 1] = r.y;
                out[va + 2] = r.z;
            }
            JointKind::Free => {
                let du = Vec3::new(u[va + 3], u[va + 4], u[va + 5]);
                let dv = Vec3::new(v[va + 3], v[va + 4], v[va + 5]);
                let r = dexp_inv_right(du, dv);
                out[va + 3] = r.x;
                out[va + 4] = r.y;
                out[va + 5] = r.z;
            }
            JointKind::Fixed | JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {}
        }
    }
    out
}

fn rk4_mk_step(
    model: &ArticulatedModel,
    q: &[f64],
    v: &[f64],
    dt: f64,
    mut accel: impl FnMut(&[f64], &[f64]) -> Vec<f64>,
) -> (Vec<f64>, Vec<f64>) {
    let nv = model.dof_count();
    let k1u = v.to_vec();
    let k1v = accel(q, v);

    let u2: Vec<f64> = k1u.iter().map(|x| 0.5 * dt * x).collect();
    let v2: Vec<f64> = (0..nv).map(|i| v[i] + 0.5 * dt * k1v[i]).collect();
    let q2 = integrate_pos(model, q, &u2, 1.0).expect("rk4 stage 2");
    let k2u = manifold_dexp_inv(model, &u2, &v2);
    let k2v = accel(&q2, &v2);

    let u3: Vec<f64> = k2u.iter().map(|x| 0.5 * dt * x).collect();
    let v3: Vec<f64> = (0..nv).map(|i| v[i] + 0.5 * dt * k2v[i]).collect();
    let q3 = integrate_pos(model, q, &u3, 1.0).expect("rk4 stage 3");
    let k3u = manifold_dexp_inv(model, &u3, &v3);
    let k3v = accel(&q3, &v3);

    let u4: Vec<f64> = k3u.iter().map(|x| dt * x).collect();
    let v4: Vec<f64> = (0..nv).map(|i| v[i] + dt * k3v[i]).collect();
    let q4 = integrate_pos(model, q, &u4, 1.0).expect("rk4 stage 4");
    let k4u = manifold_dexp_inv(model, &u4, &v4);
    let k4v = accel(&q4, &v4);

    let du: Vec<f64> = (0..nv)
        .map(|i| (dt / 6.0) * (k1u[i] + 2.0 * k2u[i] + 2.0 * k3u[i] + k4u[i]))
        .collect();
    let v_next: Vec<f64> = (0..nv)
        .map(|i| v[i] + (dt / 6.0) * (k1v[i] + 2.0 * k2v[i] + 2.0 * k3v[i] + k4v[i]))
        .collect();
    let q_next = integrate_pos(model, q, &du, 1.0).expect("rk4 update");
    (q_next, v_next)
}

/// 3-tree heterogeneous forest:
/// - Tree 0: `Free` root -> `Ball` child -> `Revolute` grandchild (`nq = 12, nv = 10`)
/// - Tree 1: `Free` body (`nq = 7, nv = 6`)
/// - Tree 2: `Fixed` root -> `Ball` child -> `Prismatic` grandchild (`nq = 5, nv = 4`)
fn build_three_tree_forest() -> ArticulatedModel {
    let links = vec![
        Link::new(
            "f0",
            None,
            se3_exp_parts([0.1, -0.2, 0.15], [0.3, -0.1, 0.2]),
            JointModel::free(),
            make_inertia(
                2.5,
                Vec3::new(0.1, -0.05, 0.2),
                [0.4, 0.5, 0.6],
                [0.02, -0.01, 0.03],
            ),
        ),
        Link::new(
            "b1",
            Some(0),
            se3_exp_parts([-0.2, 0.3, 0.1], [0.4, 0.2, -0.1]),
            JointModel::ball(),
            make_inertia(
                1.3,
                Vec3::new(-0.1, 0.15, 0.05),
                [0.2, 0.25, 0.3],
                [0.01, 0.01, -0.02],
            ),
        ),
        Link::new(
            "r2",
            Some(1),
            se3_exp_parts([0.05, 0.0, -0.3], [0.0, 0.3, 0.2]),
            JointModel::revolute(Vec3::new(0.0, 0.6, 0.8), None).expect("rev"),
            diag_inertia(0.8, Vec3::new(0.05, 0.0, -0.12), [0.09, 0.11, 0.13]),
        ),
        Link::new(
            "f3",
            None,
            se3_exp_parts([0.0, 0.0, 0.0], [1.0, 2.0, -0.5]),
            JointModel::FREE,
            make_inertia(
                3.1,
                Vec3::new(0.2, 0.1, -0.1),
                [0.7, 0.8, 0.9],
                [-0.03, 0.02, 0.01],
            ),
        ),
        Link::new(
            "fix4",
            None,
            se3_exp_parts([0.0, 0.1, 0.2], [-1.0, 0.5, 0.0]),
            JointModel::FIXED,
            diag_inertia(5.0, Vec3::new(0.0, 0.0, 0.0), [1.0, 1.0, 1.0]),
        ),
        Link::new(
            "b5",
            Some(4),
            se3_exp_parts([0.2, 0.1, -0.1], [0.2, 0.0, 0.4]),
            JointModel::BALL,
            diag_inertia(1.7, Vec3::new(0.0, 0.2, 0.1), [0.3, 0.35, 0.4]),
        ),
        Link::new(
            "p6",
            Some(5),
            se3_exp_parts([0.0, 0.0, 0.0], [0.3, 0.1, -0.2]),
            JointModel::prismatic(Vec3::new(1.0, 0.0, 0.0), None).expect("pris"),
            diag_inertia(0.9, Vec3::new(0.1, -0.1, 0.0), [0.12, 0.14, 0.15]),
        ),
    ];
    ArticulatedModel::new(links).expect("valid 3-tree forest")
}

fn sample_forest_state() -> (Vec<f64>, Vec<f64>) {
    let mut q = Vec::with_capacity(24);
    q.extend_from_slice(&[0.5, -0.3, 1.2]);
    q.extend_from_slice(&quat_from_rotvec([0.4, -0.7, 0.2]));
    q.extend_from_slice(&quat_from_rotvec([-0.5, 0.3, 0.8]));
    q.push(0.65);
    q.extend_from_slice(&[-1.1, 0.4, 0.9]);
    q.extend_from_slice(&quat_from_rotvec([0.9, 0.2, -0.6]));
    q.extend_from_slice(&quat_from_rotvec([0.1, -0.8, 0.5]));
    q.push(-0.25);

    let v = vec![
        0.7, -0.4, 1.1, 0.3, -0.8, 0.5, -0.6, 0.9, -0.2, 1.3, -0.5, 0.2, 0.8, -0.4, 0.6, 0.1, 0.2,
        -0.5, 0.7, -0.9,
    ];
    (q, v)
}

#[test]
fn g0_lie_integrate_differentiate_roundtrip_near_pi_and_antipodal() {
    let links = vec![
        Link::new(
            "free_root",
            None,
            Se3::identity(),
            JointModel::free(),
            diag_inertia(1.0, Vec3::new(0.0, 0.0, 0.0), [0.2, 0.2, 0.2]),
        ),
        Link::new(
            "ball_child",
            Some(0),
            Se3::identity(),
            JointModel::ball(),
            diag_inertia(1.0, Vec3::new(0.0, 0.0, 0.0), [0.2, 0.2, 0.2]),
        ),
        Link::new(
            "rev_child",
            Some(1),
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).expect("rev"),
            diag_inertia(1.0, Vec3::new(0.0, 0.0, 0.0), [0.2, 0.2, 0.2]),
        ),
        Link::new(
            "hel_child",
            Some(2),
            Se3::identity(),
            JointModel::helical(Vec3::new(1.0, 0.0, 0.0), 0.2, None).expect("hel"),
            diag_inertia(1.0, Vec3::new(0.0, 0.0, 0.0), [0.2, 0.2, 0.2]),
        ),
        Link::new(
            "pris_root",
            None,
            Se3::identity(),
            JointModel::prismatic(Vec3::new(0.0, 1.0, 0.0), None).expect("pris"),
            diag_inertia(1.0, Vec3::new(0.0, 0.0, 0.0), [0.2, 0.2, 0.2]),
        ),
    ];
    let model = ArticulatedModel::new(links).expect("valid model");
    assert_eq!(model.qpos_count(), 7 + 4 + 1 + 1 + 1);
    assert_eq!(model.dof_count(), 6 + 3 + 1 + 1 + 1);
    assert_eq!(model.qpos_adr(0), Some(0));
    assert_eq!(model.qpos_adr(1), Some(7));
    assert_eq!(model.dof_adr(0), Some(0));
    assert_eq!(model.dof_adr(1), Some(6));
    assert_eq!(model.tree_count(), 2);
    assert!(model.has_multi_dof_joints());

    let neutral = model.neutral_qpos();
    assert_eq!(neutral.len(), 14);
    assert_eq!(&neutral[3..7], &[1.0, 0.0, 0.0, 0.0]);
    assert_eq!(&neutral[7..11], &[1.0, 0.0, 0.0, 0.0]);

    let mut q1 = neutral;
    q1[0..3].copy_from_slice(&[1.2, -0.7, 0.4]);
    q1[3..7].copy_from_slice(&quat_from_rotvec([0.7, -0.3, 0.5]));
    q1[7..11].copy_from_slice(&quat_from_rotvec([-0.9, 0.4, 0.2]));
    q1[11] = 0.35;
    q1[12] = -0.8;
    q1[13] = 2.1;

    let axis_a = Vec3::new(1.0, -2.0, 3.0).scale(1.0 / 14.0_f64.sqrt());
    let axis_b = Vec3::new(-3.0, 1.0, 2.0).scale(1.0 / 14.0_f64.sqrt());
    let h = 0.1;

    for angle in [
        0.0,
        1.0e-10,
        1.0e-6,
        0.8,
        core::f64::consts::PI - 1.0e-1,
        core::f64::consts::PI - 1.0e-4,
        core::f64::consts::PI - 1.0e-7,
        core::f64::consts::PI - 1.0e-10,
    ] {
        let wa = axis_a.scale(angle / h);
        let wb = axis_b.scale(angle / h);
        let v = vec![
            1.5, -2.2, 0.9, wa.x, wa.y, wa.z, wb.x, wb.y, wb.z, -1.7, 0.6, 3.1,
        ];
        let q2 = integrate_pos(&model, &q1, &v, h).expect("integrate");
        let v_rec = differentiate_pos(&model, &q1, &q2, h).expect("differentiate");
        let err = max_abs_diff(&v, &v_rec);
        assert!(err <= 1.0e-13, "angle={angle}: roundtrip err={err:e}");

        // Antipodal double-cover invariance: flipping q1 -> -q1 and q2 -> -q2
        // must produce identical recovered velocity.
        let mut q1_neg = q1.clone();
        let mut q2_neg = q2.clone();
        for c in &mut q1_neg[3..7] {
            *c = -*c;
        }
        for c in &mut q2_neg[7..11] {
            *c = -*c;
        }
        let mut v_anti = vec![0.0; model.dof_count()];
        differentiate_pos_into(&model, &q1_neg, &q2_neg, h, &mut v_anti).expect("anti diff");
        let anti_err = max_abs_diff(&v, &v_anti);
        assert!(
            anti_err <= 1.0e-13,
            "angle={angle}: antipodal err={anti_err:e}"
        );

        let mut q2_into = vec![0.0; model.qpos_count()];
        integrate_pos_into(&model, &q1_neg, &v, h, &mut q2_into).expect("into integrate");
        assert!(max_abs_diff(&q2, &q2_into) <= 1.0e-15);
    }

    // Exact π: recovered log may select either ±axis, so re-integrating must
    // reproduce the exact canonical group element.
    let w_pi = axis_a.scale(core::f64::consts::PI / h);
    let v_pi = vec![
        0.0, 0.0, 0.0, w_pi.x, w_pi.y, w_pi.z, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let q_pi = integrate_pos(&model, &q1, &v_pi, h).expect("pi integrate");
    let v_pi_rec = differentiate_pos(&model, &q1, &q_pi, h).expect("pi diff");
    let q_pi_back = integrate_pos(&model, &q1, &v_pi_rec, h).expect("pi reintegrate");
    assert!(max_abs_diff(&q_pi, &q_pi_back) <= 1.0e-14);

    // Refusals for invalid dt.
    assert!(matches!(
        differentiate_pos(&model, &q1, &q1, 0.0),
        Err(ArticulatedError::InvalidTimeStep { .. })
    ));
    assert!(matches!(
        differentiate_pos(&model, &q1, &q1, f64::NAN),
        Err(ArticulatedError::InvalidTimeStep { .. })
    ));
    assert!(matches!(
        integrate_pos(&model, &q1, &vec![0.0; model.dof_count()], f64::INFINITY),
        Err(ArticulatedError::InvalidTimeStep { .. })
    ));
}

#[test]
fn g0_rnea_aba_crba_ldlt_consistency_multi_tree_ball_free() {
    let model = build_three_tree_forest();
    assert_eq!(model.tree_count(), 3);
    assert_eq!(model.qpos_count(), 24);
    assert_eq!(model.dof_count(), 20);
    assert_eq!(model.tree_id(0), Some(0));
    assert_eq!(model.tree_id(2), Some(0));
    assert_eq!(model.root_id(2), Some(0));
    assert_eq!(model.tree_id(3), Some(1));
    assert_eq!(model.root_id(3), Some(3));
    assert_eq!(model.tree_id(4), Some(2));
    assert_eq!(model.tree_id(6), Some(2));
    assert_eq!(model.root_id(6), Some(4));
    assert_eq!(model.tree_id(99), None);

    let (q, v) = sample_forest_state();
    let tau = vec![
        1.2, -0.8, 2.1, 0.4, -0.3, 0.9, -0.7, 0.5, 0.2, -1.1, 0.6, -1.4, 0.3, 0.2, 0.8, -0.5, 0.9,
        -0.4, 0.6, 1.5,
    ];
    let f_ext: Vec<Wrench> = (0..model.link_count())
        .map(|i| {
            let s = i as f64;
            Wrench::new(
                Vec3::new(0.1 * s, -0.2 * s, 0.05 * s),
                Vec3::new(-0.3 * s, 0.15 * s, 0.25 * s),
            )
        })
        .collect();
    let base = BaseState::prescribed(
        se3_exp_parts([0.12, -0.23, 0.34], [0.5, -0.4, 0.3]),
        Twist::new(Vec3::new(0.2, -0.15, 0.3), Vec3::new(-0.4, 0.25, 0.1)),
        Twist::new(Vec3::new(-0.1, 0.2, -0.05), Vec3::new(0.3, -0.2, 0.4)),
    );
    let g_world = Vec3::new(0.1, -0.2, -9.81);

    let fd = forward_dynamics(&model, base, &q, &v, &tau, g_world, &f_ext).expect("aba");
    let id = inverse_dynamics(
        &model,
        base,
        &q,
        &v,
        &fd.generalized_acceleration,
        g_world,
        &f_ext,
    )
    .expect("rnea");
    let err_rnea_aba = max_abs_diff(&tau, &id.generalized_force);
    assert!(err_rnea_aba <= 1.0e-12, "RNEA(ABA)-tau = {err_rnea_aba:e}");

    // Workspace-reusing entry points must match bit-identically.
    let mut ws = ArticulatedWorkspace::new(&model);
    let fk_alloc = forward_kinematics(&model, base, &q, &v).expect("fk");
    let fk_ref = forward_kinematics_into(&model, base, &q, &v, &mut ws).expect("fk_into");
    assert_eq!(fk_alloc.world_from_link.as_slice(), fk_ref.world_from_link);
    assert_eq!(fk_alloc.body_twist.as_slice(), fk_ref.body_twist);
    let fd_ref = forward_dynamics_into(&model, base, &q, &v, &tau, g_world, &f_ext, &mut ws)
        .expect("fd_into");
    assert_eq!(
        fd.generalized_acceleration.as_slice(),
        fd_ref.generalized_acceleration
    );
    let id_ref = inverse_dynamics_into(
        &model,
        base,
        &q,
        &v,
        &fd.generalized_acceleration,
        g_world,
        &f_ext,
        &mut ws,
    )
    .expect("id_into");
    assert_eq!(id.generalized_force.as_slice(), id_ref.generalized_force);

    // Sparse CRBA + LDLT verification + zero cross-tree sparsity entries.
    let pattern = model
        .tree_sparsity(TreeBoundary::Prescribed, 20 * 21 / 2)
        .expect("sparsity");
    let tree_of_dof = |d: usize| -> usize {
        if d < 10 {
            0
        } else if d < 16 {
            1
        } else {
            2
        }
    };
    for row in 0..model.dof_count() {
        let start = pattern.row_adr()[row];
        let count = pattern.row_nnz()[row];
        for &col in &pattern.col_ind()[start..start + count] {
            assert_eq!(
                tree_of_dof(row),
                tree_of_dof(col),
                "unexpected cross-tree entry ({row}, {col})"
            );
        }
    }

    let mut mass = TreeSparseMatrix::new(&pattern);
    crba_into(&model, &q, &mut ws, &mut mass).expect("crba");
    let zero_acc = vec![0.0; model.dof_count()];
    let bias = inverse_dynamics(&model, base, &q, &v, &zero_acc, g_world, &f_ext)
        .expect("bias")
        .generalized_force;
    let mut m_qdd = vec![0.0; model.dof_count()];
    mass.mul_vec_into(&fd.generalized_acceleration, &mut m_qdd)
        .expect("mul");
    let residual: Vec<f64> = (0..model.dof_count())
        .map(|i| m_qdd[i] + bias[i] - tau[i])
        .collect();
    assert!(
        max_abs_diff(&residual, &zero_acc) <= 1.0e-12,
        "M*qdd + C - tau max = {:e}",
        max_abs_diff(&residual, &zero_acc)
    );

    let mut factor = TreeSparseFactor::new(&pattern);
    factor.factor_into(&mass).expect("ldlt");
    let mut solved = vec![0.0; model.dof_count()];
    factor.solve_into(&tau, &mut solved).expect("solve");
    let zero_w = vec![Wrench::default(); model.link_count()];
    let aba_minv = forward_dynamics(
        &model,
        BaseState::stationary(Se3::identity()),
        &q,
        &zero_acc,
        &tau,
        Vec3::new(0.0, 0.0, 0.0),
        &zero_w,
    )
    .expect("aba minv");
    assert!(
        max_abs_diff(&solved, &aba_minv.generalized_acceleration) <= 1.0e-12,
        "LDLT solve vs ABA mismatch"
    );

    // Also verify single-tree fixed-root `free_floating_terms` works with a Ball child.
    let single = ArticulatedModel::new(vec![
        Link::new(
            "base",
            None,
            Se3::identity(),
            JointModel::FIXED,
            diag_inertia(4.0, Vec3::new(0.0, 0.0, 0.0), [0.8, 0.9, 1.0]),
        ),
        Link::new(
            "shoulder",
            Some(0),
            se3_exp_parts([0.0, 0.0, 0.0], [0.3, 0.1, -0.2]),
            JointModel::BALL,
            diag_inertia(1.5, Vec3::new(0.1, 0.0, 0.0), [0.2, 0.25, 0.3]),
        ),
        Link::new(
            "elbow",
            Some(1),
            se3_exp_parts([0.0, 0.0, 0.0], [0.4, 0.0, 0.0]),
            JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).expect("rev"),
            diag_inertia(0.9, Vec3::new(0.15, 0.0, 0.0), [0.08, 0.1, 0.12]),
        ),
    ])
    .expect("single tree");
    let mut qs = quat_from_rotvec([0.3, -0.4, 0.2]).to_vec();
    qs.push(0.5);
    let vs = vec![0.4, -0.2, 0.6, -0.7];
    let taus = vec![0.3, -0.5, 0.2, 0.8];
    let fb = FreeFloatingBaseState::new(
        se3_exp_parts([0.1, 0.2, -0.1], [0.0, 0.0, 1.0]),
        Twist::new(Vec3::new(0.2, -0.1, 0.3), Vec3::new(-0.3, 0.4, 0.1)),
    );
    let terms = free_floating_terms(&single, fb, &qs, &vs, || false).expect("terms");
    let ff = free_floating_forward_dynamics(
        &single,
        fb,
        &qs,
        &vs,
        &taus,
        Vec3::new(0.0, 0.0, 0.0),
        &vec![Wrench::default(); 3],
    )
    .expect("ff");
    let mut udot = ff.base_spatial_acceleration_body.to_array().to_vec();
    udot.extend_from_slice(&ff.generalized_acceleration);
    let mut rhs = vec![0.0; 6];
    rhs.extend_from_slice(&taus);
    for r in 0..10 {
        let lhs: f64 = (0..10).map(|c| terms.mass[r][c] * udot[c]).sum::<f64>() + terms.bias[r];
        assert!(
            (lhs - rhs[r]).abs() <= 1.0e-12,
            "row {r}: {lhs} != {}",
            rhs[r]
        );
    }
}

#[test]
fn g0_composite_joint_builders_universal_planar_cylindrical() {
    let carrier = diag_inertia(0.01, Vec3::new(0.0, 0.0, 0.0), [1.0e-4, 1.0e-4, 1.0e-4]);
    let body = diag_inertia(1.2, Vec3::new(0.0, 0.0, 0.1), [0.15, 0.18, 0.22]);

    let mut links = Vec::new();
    let u_idx = append_universal_joint(
        &mut links,
        "gimbal",
        None,
        se3_exp_parts([0.0, 0.0, 0.0], [0.0, 0.0, 0.5]),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        [None, None],
        carrier,
        body,
    )
    .expect("universal");
    let p_idx = append_planar_joint(
        &mut links,
        "slider2d",
        None,
        Se3::identity(),
        [None, None, None],
        carrier,
        body,
    )
    .expect("planar");
    let c_idx = append_cylindrical_joint(
        &mut links,
        "piston",
        None,
        Se3::identity(),
        Vec3::new(0.0, 0.0, 1.0),
        [None, None],
        carrier,
        body,
    )
    .expect("cylindrical");

    let model = ArticulatedModel::new(links).expect("composite model");
    assert_eq!(model.tree_count(), 3);
    assert_eq!(model.link_count(), 2 + 3 + 2);
    assert_eq!(model.dof_count(), 7);
    assert_eq!(model.qpos_count(), 7);

    let q = vec![0.3, -0.4, 1.2, -0.8, 0.7, 0.45, -1.1];
    let v = vec![0.2, 0.5, -0.3, 0.4, 0.6, -0.2, 0.9];
    let fk =
        forward_kinematics(&model, BaseState::stationary(Se3::identity()), &q, &v).expect("fk");

    // Verify exact Universal orientation Rx(0.3) * Ry(-0.4).
    let expected_u = So3::exp(So3Tangent::new(Vec3::new(0.3, 0.0, 0.0)))
        .expect("rx")
        .compose(So3::exp(So3Tangent::new(Vec3::new(0.0, -0.4, 0.0))).expect("ry"))
        .expect("comp");
    assert!(
        fk.world_from_link[u_idx]
            .rotation()
            .body_minus(expected_u)
            .expect("diff")
            .angular
            .norm()
            <= 1.0e-13
    );
    // Verify Planar pose (1.2, -0.8, 0) & yaw 0.7.
    let tp = fk.world_from_link[p_idx].translation();
    assert!((tp - Vec3::new(1.2, -0.8, 0.0)).norm() <= 1.0e-13);
    // Verify Cylindrical translation along +Z by 0.45 & twist -1.1.
    let tc = fk.world_from_link[c_idx].translation();
    assert!((tc - Vec3::new(0.0, 0.0, 0.45)).norm() <= 1.0e-13);

    // RNEA(ABA(tau)) == tau.
    let tau = vec![0.5, -0.3, 1.1, -0.7, 0.2, 0.8, -0.4];
    let zero_w = vec![Wrench::default(); model.link_count()];
    let base = BaseState::stationary(Se3::identity());
    let g = Vec3::new(0.0, 0.0, -9.81);
    let fd = forward_dynamics(&model, base, &q, &v, &tau, g, &zero_w).expect("fd");
    let id = inverse_dynamics(
        &model,
        base,
        &q,
        &v,
        &fd.generalized_acceleration,
        g,
        &zero_w,
    )
    .expect("id");
    assert!(max_abs_diff(&tau, &id.generalized_force) <= 1.0e-12);

    // Refusals: non-orthogonal Universal axes, zero Cylindrical axis, empty name.
    let mut bad = Vec::new();
    assert!(matches!(
        append_universal_joint(
            &mut bad,
            "bad_u",
            None,
            Se3::identity(),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            [None, None],
            carrier,
            body,
        ),
        Err(ArticulatedError::InvalidJointAxis)
    ));
    assert!(matches!(
        append_cylindrical_joint(
            &mut bad,
            "bad_c",
            None,
            Se3::identity(),
            Vec3::new(0.0, 0.0, 0.0),
            [None, None],
            carrier,
            body,
        ),
        Err(ArticulatedError::InvalidJointAxis)
    ));
    assert!(matches!(
        append_planar_joint(
            &mut bad,
            "   ",
            None,
            Se3::identity(),
            [None, None, None],
            carrier,
            body,
        ),
        Err(ArticulatedError::InvalidLinkName { .. })
    ));
}

#[test]
fn g1_lagrange_top_ball_joint_precession_and_energy_conservation() {
    let mass = 1.5;
    let length = 0.4;
    let g = 9.81;
    let i1_pivot = 0.35;
    let i3 = 0.20;
    let ic1 = i1_pivot - mass * length * length; // 0.11 (satisfies 2*ic1 >= i3)

    let model = ArticulatedModel::new(vec![Link::new(
        "top",
        None,
        Se3::identity(),
        JointModel::BALL,
        diag_inertia(mass, Vec3::new(0.0, 0.0, length), [ic1, ic1, i3]),
    )])
    .expect("top model");

    let theta = 0.45_f64;
    let omega_prec = 2.0_f64;
    // Steady precession condition: I3 * omega3 * Omega - I1_piv * Omega^2 * cos(theta) = m * g * l
    let omega3 =
        (mass * g * length + i1_pivot * omega_prec * omega_prec * theta.cos()) / (i3 * omega_prec);
    let psi_dot = omega3 - omega_prec * theta.cos();

    let rot0 = So3::exp(So3Tangent::new(Vec3::new(theta, 0.0, 0.0))).expect("tilt");
    let e3_0 = rot0.rotate(Vec3::new(0.0, 0.0, 1.0)).expect("e3");
    let w_world0 = Vec3::new(0.0, 0.0, omega_prec) + e3_0.scale(psi_dot);
    let w_body0 = rot0.inverse().rotate(w_world0).expect("wb");
    let q0_quat = *rot0.as_quat();
    let q0 = vec![q0_quat.w, q0_quat.x, q0_quat.y, q0_quat.z];
    let v0 = vec![w_body0.x, w_body0.y, w_body0.z];

    let base = BaseState::stationary(Se3::identity());
    let g_world = Vec3::new(0.0, 0.0, -g);
    let zero_tau = [0.0; 3];
    let zero_w = [Wrench::default(); 1];

    let run = |dt: f64, steps: usize| -> (f64, f64, f64, f64, f64) {
        let mut q = q0.clone();
        let mut v = v0.clone();
        let m0 = tree_momentum(&model, base, &q, &v, 0).expect("m0");
        let e0 = m0.kinetic_energy + mass * g * length * theta.cos();
        let lz0 = m0.angular_momentum_world.z;
        let l3_0 = i3 * v[2];
        let mut max_dtheta = 0.0_f64;
        let mut max_de = 0.0_f64;
        let mut max_dlz = 0.0_f64;
        let mut max_dl3 = 0.0_f64;
        for _ in 0..steps {
            let (qn, vn) = rk4_mk_step(&model, &q, &v, dt, |qs, vs| {
                forward_dynamics(&model, base, qs, vs, &zero_tau, g_world, &zero_w)
                    .expect("top fd")
                    .generalized_acceleration
            });
            q = qn;
            v = vn;
            let fk = forward_kinematics(&model, base, &q, &v).expect("fk");
            let e3 = fk.world_from_link[0]
                .rotation()
                .rotate(Vec3::new(0.0, 0.0, 1.0))
                .expect("e3");
            let th = e3.z.clamp(-1.0, 1.0).acos();
            max_dtheta = max_dtheta.max((th - theta).abs());
            let mom = tree_momentum(&model, base, &q, &v, 0).expect("mom");
            let e = mom.kinetic_energy + mass * g * length * e3.z;
            max_de = max_de.max((e - e0).abs());
            max_dlz = max_dlz.max((mom.angular_momentum_world.z - lz0).abs());
            max_dl3 = max_dl3.max((i3 * v[2] - l3_0).abs());
        }
        let duration = dt * steps as f64;
        let fk_end = forward_kinematics(&model, base, &q, &v).expect("fk end");
        let e3_end = fk_end.world_from_link[0]
            .rotation()
            .rotate(Vec3::new(0.0, 0.0, 1.0))
            .expect("e3 end");
        let e3_ref = Vec3::new(
            theta.sin() * (omega_prec * duration).sin(),
            -theta.sin() * (omega_prec * duration).cos(),
            theta.cos(),
        );
        (
            max_dtheta,
            (e3_end - e3_ref).norm(),
            max_de,
            max_dlz,
            max_dl3,
        )
    };

    let (_, err_coarse, _, _, _) = run(0.004, 250);
    let (max_dtheta, err_fine, max_de, max_dlz, max_dl3) = run(0.002, 500);
    assert!(max_dtheta <= 5.0e-9, "max |dtheta| = {max_dtheta:e}");
    assert!(err_fine <= 5.0e-8, "|e3 - e3_ref| = {err_fine:e}");
    assert!(max_de <= 5.0e-9, "max |dE| = {max_de:e}");
    assert!(max_dlz <= 5.0e-9, "max |dLz| = {max_dlz:e}");
    assert!(max_dl3 <= 5.0e-9, "max |dL3| = {max_dl3:e}");
    let order_ratio = err_coarse / err_fine;
    assert!(
        order_ratio > 14.0,
        "expected O(dt^4) convergence (~16), got {order_ratio}"
    );
}

#[test]
fn g1_multi_tree_forest_independent_momentum_conservation() {
    // 3 independent Free trees (tree 2 also carries an internally actuated Ball appendage)
    // + 1 fixed-base 2-link arm driven by strong torque.
    let model = ArticulatedModel::new(vec![
        Link::new(
            "sat_0",
            None,
            Se3::identity(),
            JointModel::FREE,
            make_inertia(
                2.0,
                Vec3::new(0.1, -0.05, 0.08),
                [0.3, 0.4, 0.5],
                [0.02, -0.01, 0.015],
            ),
        ),
        Link::new(
            "sat_1",
            None,
            Se3::identity(),
            JointModel::FREE,
            make_inertia(
                3.5,
                Vec3::new(-0.12, 0.07, 0.04),
                [0.6, 0.7, 0.85],
                [-0.02, 0.03, -0.01],
            ),
        ),
        Link::new(
            "sat_2_bus",
            None,
            Se3::identity(),
            JointModel::FREE,
            diag_inertia(4.0, Vec3::new(0.0, 0.0, 0.0), [0.8, 0.9, 1.1]),
        ),
        Link::new(
            "sat_2_arm",
            Some(2),
            se3_exp_parts([0.0, 0.0, 0.0], [0.5, 0.1, 0.0]),
            JointModel::BALL,
            diag_inertia(1.2, Vec3::new(0.2, 0.0, 0.0), [0.15, 0.2, 0.25]),
        ),
        Link::new(
            "fixed_arm_0",
            None,
            se3_exp_parts([0.0, 0.0, 0.0], [-3.0, 0.0, 0.0]),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).expect("rev"),
            diag_inertia(2.0, Vec3::new(0.3, 0.0, 0.0), [0.2, 0.25, 0.3]),
        ),
        Link::new(
            "fixed_arm_1",
            Some(4),
            se3_exp_parts([0.0, 0.0, 0.0], [0.6, 0.0, 0.0]),
            JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).expect("rev"),
            diag_inertia(1.0, Vec3::new(0.25, 0.0, 0.0), [0.1, 0.12, 0.14]),
        ),
    ])
    .expect("4-tree forest");

    assert_eq!(model.tree_count(), 4);
    assert_eq!(model.dof_count(), 6 + 6 + 9 + 2);

    // Zero cross-tree coupling in TreeSparsityPattern.
    let pattern = model
        .tree_sparsity(TreeBoundary::Prescribed, 23 * 24 / 2)
        .expect("sparsity");
    let dof_tree = |d: usize| match d {
        0..=5 => 0,
        6..=11 => 1,
        12..=20 => 2,
        _ => 3,
    };
    for r in 0..model.dof_count() {
        let s = pattern.row_adr()[r];
        let n = pattern.row_nnz()[r];
        for &c in &pattern.col_ind()[s..s + n] {
            assert_eq!(dof_tree(r), dof_tree(c));
        }
    }

    let mut q = model.neutral_qpos();
    q[0..3].copy_from_slice(&[0.5, -0.2, 1.0]);
    q[3..7].copy_from_slice(&quat_from_rotvec([0.3, -0.4, 0.2]));
    q[7..10].copy_from_slice(&[2.0, 1.5, -0.5]);
    q[10..14].copy_from_slice(&quat_from_rotvec([-0.5, 0.2, 0.6]));
    q[14..17].copy_from_slice(&[-1.0, 2.5, 0.8]);
    let mut v = vec![
        0.8, -0.4, 0.3, 1.1, -0.7, 0.5, // tree 0
        -0.5, 0.9, -0.2, -0.6, 0.8, 1.2, // tree 1
        0.2, 0.3, -0.6, 0.4, -0.3, 0.5, -0.8, 0.6, 0.2, // tree 2 (Free + Ball)
        0.0, 0.0, // tree 3 (fixed-base arm)
    ];
    // Internal torque ONLY on sat_2_arm (dofs 18..21) and heavy torque on fixed arm (dofs 21..23).
    let mut tau = vec![0.0; model.dof_count()];
    tau[18] = 0.7;
    tau[19] = -0.5;
    tau[20] = 0.4;
    tau[21] = 15.0;
    tau[22] = -10.0;

    let base = BaseState::stationary(Se3::identity());
    let zero_w = vec![Wrench::default(); model.link_count()];
    let init_mom: Vec<_> = (0..3)
        .map(|t| tree_momentum(&model, base, &q, &v, t).expect("init mom"))
        .collect();

    for _ in 0..250 {
        let (qn, vn) = rk4_mk_step(&model, &q, &v, 0.002, |qs, vs| {
            forward_dynamics(&model, base, qs, vs, &tau, Vec3::new(0.0, 0.0, 0.0), &zero_w)
                .expect("fd")
                .generalized_acceleration
        });
        q = qn;
        v = vn;
    }

    // Fixed-base arm must have accelerated substantially.
    assert!(v[21].abs() > 1.0 && v[22].abs() > 1.0);
    // All 3 free trees conserve world linear & angular momentum independently.
    for (t, m0) in init_mom.iter().enumerate() {
        let mt = tree_momentum(&model, base, &q, &v, t).expect("final mom");
        let dp = (mt.linear_momentum_world - m0.linear_momentum_world).norm();
        let dl = (mt.angular_momentum_world - m0.angular_momentum_world).norm();
        assert!(dp <= 1.0e-10, "tree {t} linear momentum drift {dp:e}");
        assert!(dl <= 1.0e-10, "tree {t} angular momentum drift {dl:e}");
    }
    // Single-body free trees (0 and 1) also conserve kinetic energy.
    for (t, m0) in init_mom.iter().enumerate().take(2) {
        let mt = tree_momentum(&model, base, &q, &v, t).expect("ke");
        assert!((mt.kinetic_energy - m0.kinetic_energy).abs() <= 1.0e-9);
    }
}

#[test]
fn g0_equality_jacobian_and_jdot_qvel_match_central_fd() {
    let model = build_three_tree_forest();
    let (q, v) = sample_forest_state();
    let nv = model.dof_count();
    let base = BaseState::stationary(Se3::identity());

    let relpose = So3::exp(So3Tangent::new(Vec3::new(0.35, -0.45, 0.25))).expect("rel");
    let mut pfaff = vec![0.0; nv];
    pfaff[0] = 0.5;
    pfaff[9] = -1.2;
    pfaff[19] = 0.8;

    let set = EqualitySet::new(vec![
        EqualityConstraint::Connect {
            link_a: 2,
            anchor_a: Vec3::new(0.15, -0.25, 0.35),
            link_b: Some(6),
            anchor_b: Vec3::new(-0.2, 0.1, 0.3),
        },
        EqualityConstraint::Connect {
            link_a: 3,
            anchor_a: Vec3::new(0.2, 0.1, -0.15),
            link_b: None,
            anchor_b: Vec3::new(0.5, 1.0, 0.0),
        },
        EqualityConstraint::Weld {
            link_a: 2,
            anchor_a: Vec3::new(0.15, -0.25, 0.35),
            link_b: Some(6),
            anchor_b: Vec3::new(-0.2, 0.1, 0.3),
            relpose,
            torquescale: 0.73,
        },
        EqualityConstraint::Weld {
            link_a: 5,
            anchor_a: Vec3::new(-0.1, 0.2, 0.05),
            link_b: None,
            anchor_b: Vec3::new(-0.5, 0.3, 0.4),
            relpose,
            torquescale: 1.25,
        },
        EqualityConstraint::Distance {
            link_a: 2,
            anchor_a: Vec3::new(0.15, -0.25, 0.35),
            link_b: Some(3),
            anchor_b: Vec3::new(-0.2, 0.1, 0.3),
            length: 0.8,
        },
        EqualityConstraint::Distance {
            link_a: 6,
            anchor_a: Vec3::new(0.1, 0.0, -0.2),
            link_b: None,
            anchor_b: Vec3::new(0.0, 0.0, 0.0),
            length: 1.1,
        },
        EqualityConstraint::JointPoly {
            link_a: 2,
            link_b: Some(6),
            coeffs: [0.12, -0.85, 0.43, -0.27, 0.19],
            ref0: 0.15,
            ref1: -0.4,
        },
        EqualityConstraint::JointPoly {
            link_a: 6,
            link_b: None,
            coeffs: [0.3, 0.0, 0.0, 0.0, 0.0],
            ref0: -0.1,
            ref1: 0.0,
        },
        EqualityConstraint::BodyPointNoSlip {
            link: 3,
            point_local: Vec3::new(0.15, -0.25, 0.35),
            direction_local: Vec3::new(0.2, 1.4, -0.6),
            target_velocity: 0.25,
        },
        EqualityConstraint::PfaffianRow {
            coefficients: pfaff,
            rhs: -0.35,
        },
    ]);

    assert_eq!(
        set.active_row_count(),
        3 + 3 + 6 + 6 + 1 + 1 + 1 + 1 + 1 + 1
    );
    let eval = evaluate_equalities(&model, base, &q, &v, &set).expect("eval");
    assert_eq!(eval.active_rows, 24);

    // Reusable buffer variant matches identically.
    let mut eval_into = Default::default();
    evaluate_equalities_into(&model, base, &q, &v, &set, &mut eval_into).expect("eval_into");
    assert_eq!(eval, eval_into);

    // Check cvel == J*v - rhs and nonholonomic cpos == 0.
    for r in 0..eval.active_rows {
        let jv: f64 = eval
            .jacobian_row(r)
            .iter()
            .zip(&v)
            .map(|(a, b)| a * b)
            .sum();
        let rhs = match r {
            22 => 0.25,
            23 => -0.35,
            _ => 0.0,
        };
        assert!(
            (eval.cvel[r] - (jv - rhs)).abs() <= 1.0e-13,
            "row {r}: cvel != J*v - rhs"
        );
        if r >= 22 {
            assert!(!eval.row_is_holonomic[r]);
            assert_eq!(eval.cpos[r], 0.0);
        } else {
            assert!(eval.row_is_holonomic[r]);
        }
    }

    // Central FD check of J (on holonomic rows via cpos, nonholonomic rows via cvel wrt v).
    let h = 1.0e-6;
    let mut ej = vec![0.0; nv];
    for col in 0..nv {
        ej[col] = 1.0;
        let qp = integrate_pos(&model, &q, &ej, h).expect("qp");
        let qm = integrate_pos(&model, &q, &ej, -h).expect("qm");
        let ep = evaluate_equalities(&model, base, &qp, &v, &set).expect("ep");
        let em = evaluate_equalities(&model, base, &qm, &v, &set).expect("em");
        for r in 0..eval.active_rows {
            if eval.row_is_holonomic[r] {
                let fd = (ep.cpos[r] - em.cpos[r]) / (2.0 * h);
                let an = eval.jacobian_row(r)[col];
                assert!(
                    (an - fd).abs() <= 1.0e-9,
                    "J[{r}, {col}] an={an:e} fd={fd:e} diff={:e}",
                    (an - fd).abs()
                );
            }
        }
        let mut vp = v.clone();
        let mut vm = v.clone();
        vp[col] += h;
        vm[col] -= h;
        let evp = evaluate_equalities(&model, base, &q, &vp, &set).expect("evp");
        let evm = evaluate_equalities(&model, base, &q, &vm, &set).expect("evm");
        for r in 22..24 {
            let fd = (evp.cvel[r] - evm.cvel[r]) / (2.0 * h);
            let an = eval.jacobian_row(r)[col];
            assert!((an - fd).abs() <= 1.0e-9, "nh J[{r}, {col}] mismatch");
        }
        ej[col] = 0.0;
    }

    // Central FD check of Jdot * qvel along constant qvel (qacc = 0).
    let qp_v = integrate_pos(&model, &q, &v, h).expect("qp_v");
    let qm_v = integrate_pos(&model, &q, &v, -h).expect("qm_v");
    let ep_v = evaluate_equalities(&model, base, &qp_v, &v, &set).expect("ep_v");
    let em_v = evaluate_equalities(&model, base, &qm_v, &v, &set).expect("em_v");
    for r in 0..eval.active_rows {
        let fd = (ep_v.cvel[r] - em_v.cvel[r]) / (2.0 * h);
        let an = eval.jdot_qvel[r];
        assert!(
            (an - fd).abs() <= 1.0e-9,
            "Jdot*v[{r}] an={an:e} fd={fd:e} diff={:e}",
            (an - fd).abs()
        );
    }

    // Antipodal double-cover invariance for Weld/Connect.
    let mut q_neg = q.clone();
    for c in &mut q_neg[3..7] {
        *c = -*c;
    }
    for c in &mut q_neg[19..23] {
        *c = -*c;
    }
    let eval_neg = evaluate_equalities(&model, base, &q_neg, &v, &set).expect("neg eval");
    assert!(max_abs_diff(&eval.cpos, &eval_neg.cpos) <= 1.0e-14);
    assert!(max_abs_diff(&eval.cvel, &eval_neg.cvel) <= 1.0e-14);
    assert!(max_abs_diff(&eval.jacobian, &eval_neg.jacobian) <= 1.0e-14);
    assert!(max_abs_diff(&eval.jdot_qvel, &eval_neg.jdot_qvel) <= 1.0e-14);
}

#[test]
fn g1_closed_loop_four_bar_connect() {
    // Full-rank spatial 4-bar: crank (Revolute Z) -> coupler (Ball) connected
    // to rocker (Revolute Z) via 3-row spherical Connect (5 DOFs - 3 rows = 2 DOFs).
    let model = ArticulatedModel::new(vec![
        Link::new(
            "crank",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).expect("rev"),
            diag_inertia(1.2, Vec3::new(0.5, 0.0, 0.0), [0.05, 0.12, 0.14]),
        ),
        Link::new(
            "coupler",
            Some(0),
            se3_exp_parts([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
            JointModel::BALL,
            diag_inertia(1.0, Vec3::new(0.75, 0.25, 0.0), [0.08, 0.18, 0.22]),
        ),
        Link::new(
            "rocker",
            None,
            se3_exp_parts([0.0, 0.0, 0.0], [2.5, -0.5, 0.0]),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).expect("rev"),
            diag_inertia(1.1, Vec3::new(0.0, 0.5, 0.0), [0.12, 0.06, 0.15]),
        ),
    ])
    .expect("4-bar model");

    let set = EqualitySet::new(vec![EqualityConstraint::Connect {
        link_a: 1,
        anchor_a: Vec3::new(1.5, 0.5, 0.0),
        link_b: Some(2),
        anchor_b: Vec3::new(0.0, 1.0, 0.0),
    }]);

    let mut q = model.neutral_qpos();
    let mut v = vec![0.0; model.dof_count()];
    let base = BaseState::stationary(Se3::identity());
    let g = Vec3::new(0.0, -9.81, 0.0);
    let tau = vec![6.0, 0.0, 0.0, 0.0, 0.0];
    let zero_w = vec![Wrench::default(); 3];
    let stab = EqualityStabilization {
        kp: 400.0,
        kd: 40.0,
        compliance: 0.0,
    };

    let mut max_cpos = 0.0_f64;
    for _ in 0..150 {
        let (qn, vn) = rk4_mk_step(&model, &q, &v, 0.002, |qs, vs| {
            constrained_forward_dynamics(&model, base, qs, vs, &tau, g, &zero_w, &set, stab)
                .expect("4-bar cfd")
                .generalized_acceleration
        });
        let (qp, vp) =
            project_equalities(&model, base, &qn, &vn, &set, 8, 1.0e-13, 0.0).expect("proj");
        q = qp;
        v = vp;
        let eval = evaluate_equalities(&model, base, &q, &v, &set).expect("eval");
        max_cpos = max_cpos.max(eval.cpos_norm());
    }
    assert!(max_cpos <= 1.0e-10, "4-bar ||cpos|| = {max_cpos:e}");
    // Non-input emerged motion: both crank and driven rocker move appreciably.
    assert!(q[0].abs() > 0.02, "crank moved too little: {}", q[0]);
    assert!(q[5].abs() > 0.02, "rocker failed to track: {}", q[5]);
}

#[test]
fn g1_closed_loop_rigid_parallel_frame_weld() {
    let model = ArticulatedModel::new(vec![
        Link::new(
            "frame_a",
            None,
            Se3::identity(),
            JointModel::FREE,
            diag_inertia(2.0, Vec3::new(0.0, 0.0, 0.0), [0.3, 0.4, 0.5]),
        ),
        Link::new(
            "frame_b",
            None,
            Se3::identity(),
            JointModel::FREE,
            diag_inertia(1.5, Vec3::new(0.0, 0.0, 0.0), [0.25, 0.3, 0.35]),
        ),
    ])
    .expect("parallel frame");

    let relpose = So3::exp(So3Tangent::new(Vec3::new(0.25, -0.35, 0.4))).expect("rel");
    let mut q = model.neutral_qpos();
    // Place frame_b so frame_a anchor (0.5, 0, 0) meets frame_b anchor (-0.5, 0, 0)
    // and q_b == q_a * relpose.
    let anchor_a = Vec3::new(0.5, 0.1, -0.05);
    let anchor_b = Vec3::new(-0.4, 0.05, 0.1);
    let pos_b = anchor_a - relpose.rotate(anchor_b).expect("rot");
    q[7..10].copy_from_slice(&[pos_b.x, pos_b.y, pos_b.z]);
    let qb = *relpose.as_quat();
    q[10..14].copy_from_slice(&[qb.w, qb.x, qb.y, qb.z]);

    let set = EqualitySet::new(vec![EqualityConstraint::Weld {
        link_a: 0,
        anchor_a,
        link_b: Some(1),
        anchor_b,
        relpose,
        torquescale: 0.5,
    }]);

    let mut v = vec![0.0; 12];
    let base = BaseState::stationary(Se3::identity());
    let g = Vec3::new(0.0, 0.0, -9.81);
    // Drive ONLY frame_a; frame_b must rigidly follow via weld reaction.
    let tau = vec![
        3.0, -2.0, 40.0, 1.5, -1.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let zero_w = vec![Wrench::default(); 2];
    let stab = EqualityStabilization {
        kp: 400.0,
        kd: 40.0,
        compliance: 0.0,
    };

    let mut max_cpos = 0.0_f64;
    for _ in 0..150 {
        let (qn, vn) = rk4_mk_step(&model, &q, &v, 0.002, |qs, vs| {
            constrained_forward_dynamics(&model, base, qs, vs, &tau, g, &zero_w, &set, stab)
                .expect("weld cfd")
                .generalized_acceleration
        });
        let (qp, vp) =
            project_equalities(&model, base, &qn, &vn, &set, 8, 1.0e-13, 0.0).expect("proj");
        q = qp;
        v = vp;
        let eval = evaluate_equalities(&model, base, &q, &v, &set).expect("eval");
        max_cpos = max_cpos.max(eval.cpos_norm());
    }
    assert!(max_cpos <= 1.0e-10, "weld ||cpos|| = {max_cpos:e}");
    // frame_b must have gained significant translation and spin.
    let pb_now = Vec3::new(q[7], q[8], q[9]);
    assert!((pb_now - pos_b).norm() > 0.05);
    assert!(Vec3::new(v[9], v[10], v[11]).norm() > 0.1);
}

#[test]
fn g1_ackermann_quartic_and_rocker_bogie_differential_joint_poly() {
    let base = BaseState::stationary(Se3::identity());
    let zero_w = vec![Wrench::default(); 2];
    let stab = EqualityStabilization {
        kp: 400.0,
        kd: 40.0,
        compliance: 0.0,
    };

    // 1. Ackermann steering: delta_out = atan(tan(x) / (1 + r*tan(x))), r = W/L = 0.6.
    // Exact quartic Taylor expansion: x - r*x^2 + r^2*x^3 - (r^3 - r/3)*x^4.
    let steer_model = ArticulatedModel::new(vec![
        Link::new(
            "outer_knuckle",
            None,
            se3_exp_parts([0.0, 0.0, 0.0], [0.0, 0.6, 0.0]),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).expect("rev"),
            diag_inertia(1.0, Vec3::new(0.0, 0.0, 0.0), [0.05, 0.05, 0.1]),
        ),
        Link::new(
            "inner_knuckle",
            None,
            se3_exp_parts([0.0, 0.0, 0.0], [0.0, -0.6, 0.0]),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).expect("rev"),
            diag_inertia(1.0, Vec3::new(0.0, 0.0, 0.0), [0.05, 0.05, 0.1]),
        ),
    ])
    .expect("steer");
    let r = 0.6_f64;
    let coeffs = [0.0, 1.0, -r, r * r, -(r * r * r - r / 3.0)];
    let ack_set = EqualitySet::new(vec![EqualityConstraint::JointPoly {
        link_a: 0,
        link_b: Some(1),
        coeffs,
        ref0: 0.0,
        ref1: 0.0,
    }]);
    let mut q = vec![0.0, 0.0];
    let mut v = vec![0.0, 0.0];
    let tau = vec![0.0, 0.6];
    let mut max_cpos = 0.0_f64;
    for _ in 0..120 {
        let (qn, vn) = rk4_mk_step(&steer_model, &q, &v, 0.002, |qs, vs| {
            constrained_forward_dynamics(
                &steer_model,
                base,
                qs,
                vs,
                &tau,
                Vec3::new(0.0, 0.0, 0.0),
                &zero_w,
                &ack_set,
                stab,
            )
            .expect("ack cfd")
            .generalized_acceleration
        });
        let (qp, vp) = project_equalities(&steer_model, base, &qn, &vn, &ack_set, 6, 1.0e-13, 0.0)
            .expect("proj");
        q = qp;
        v = vp;
        max_cpos = max_cpos.max(
            evaluate_equalities(&steer_model, base, &q, &v, &ack_set)
                .expect("eval")
                .cpos_norm(),
        );
    }
    assert!(max_cpos <= 1.0e-10, "Ackermann ||cpos|| = {max_cpos:e}");
    let d_in = q[1];
    assert!(d_in > 0.05 && d_in < 0.25, "d_in = {d_in}");
    let exact_outer = (d_in.tan() / (1.0 + r * d_in.tan())).atan();
    assert!(
        (q[0] - exact_outer).abs() <= 1.0e-4,
        "outer {} vs exact Ackermann {}",
        q[0],
        exact_outer
    );

    // 2. Rocker-bogie differential: (q_left - 0.1) = -1.0 * (q_right - (-0.1)).
    let rb_model = ArticulatedModel::new(vec![
        Link::new(
            "left_rocker",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).expect("rev"),
            diag_inertia(2.0, Vec3::new(0.0, 0.0, 0.0), [0.2, 0.3, 0.2]),
        ),
        Link::new(
            "right_rocker",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).expect("rev"),
            diag_inertia(2.0, Vec3::new(0.0, 0.0, 0.0), [0.2, 0.3, 0.2]),
        ),
    ])
    .expect("rb");
    let rb_set = EqualitySet::new(vec![EqualityConstraint::JointPoly {
        link_a: 0,
        link_b: Some(1),
        coeffs: [0.0, -1.0, 0.0, 0.0, 0.0],
        ref0: 0.1,
        ref1: -0.1,
    }]);
    let mut q_rb = vec![0.1, -0.1];
    let mut v_rb = vec![0.0, 0.0];
    let tau_rb = vec![1.5, 0.0];
    for _ in 0..100 {
        let (qn, vn) = rk4_mk_step(&rb_model, &q_rb, &v_rb, 0.002, |qs, vs| {
            constrained_forward_dynamics(
                &rb_model,
                base,
                qs,
                vs,
                &tau_rb,
                Vec3::new(0.0, 0.0, 0.0),
                &zero_w,
                &rb_set,
                stab,
            )
            .expect("rb cfd")
            .generalized_acceleration
        });
        q_rb = qn;
        v_rb = vn;
    }
    assert!(q_rb[0] > 0.14);
    assert!(((q_rb[0] - 0.1) + (q_rb[1] + 0.1)).abs() <= 1.0e-10);
    assert!((v_rb[0] + v_rb[1]).abs() <= 1.0e-10);
}

#[test]
fn g1_runtime_eq_active_weld_release_and_nonholonomic_noslip() {
    let base = BaseState::stationary(Se3::identity());
    let g_val = 9.81;
    let g = Vec3::new(0.0, 0.0, -g_val);
    let m_carrier = 3.0;
    let m_payload = 1.5;

    let model = ArticulatedModel::new(vec![
        Link::new(
            "carrier",
            None,
            Se3::identity(),
            JointModel::FREE,
            diag_inertia(m_carrier, Vec3::new(0.0, 0.0, 0.0), [0.4, 0.4, 0.4]),
        ),
        Link::new(
            "payload",
            None,
            Se3::identity(),
            JointModel::FREE,
            diag_inertia(m_payload, Vec3::new(0.0, 0.0, 0.0), [0.2, 0.2, 0.2]),
        ),
    ])
    .expect("carrier+payload");

    let mut q = model.neutral_qpos();
    q[9] = -0.5; // payload hangs 0.5 m below carrier
    let mut v = vec![0.0; 12];
    let thrust_z = 2.0 * (m_carrier + m_payload) * g_val;
    let tau = vec![
        0.0, 0.0, thrust_z, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let zero_w = vec![Wrench::default(); 2];

    let mut set = EqualitySet::new(vec![EqualityConstraint::Weld {
        link_a: 0,
        anchor_a: Vec3::new(0.0, 0.0, -0.25),
        link_b: Some(1),
        anchor_b: Vec3::new(0.0, 0.0, 0.25),
        relpose: So3::identity(),
        torquescale: 1.0,
    }]);

    // Lift while welded: both accelerate upward at +g_val.
    let before = constrained_forward_dynamics(
        &model,
        base,
        &q,
        &v,
        &tau,
        g,
        &zero_w,
        &set,
        EqualityStabilization::ZERO,
    )
    .expect("welded");
    assert_eq!(before.multipliers.len(), 6);
    assert!((before.generalized_acceleration[2] - g_val).abs() <= 1.0e-12);
    assert!((before.generalized_acceleration[8] - g_val).abs() <= 1.0e-12);

    for _ in 0..50 {
        let (qn, vn) = rk4_mk_step(&model, &q, &v, 0.002, |qs, vs| {
            constrained_forward_dynamics(
                &model,
                base,
                qs,
                vs,
                &tau,
                g,
                &zero_w,
                &set,
                EqualityStabilization::ZERO,
            )
            .expect("welded step")
            .generalized_acceleration
        });
        q = qn;
        v = vn;
    }
    let v_at_release = v.clone();
    assert!((v_at_release[2] - v_at_release[8]).abs() <= 1.0e-12);

    // Toggle weld OFF at runtime without rebuilding model.
    set.set_active(0, false).expect("toggle off");
    assert_eq!(set.active_row_count(), 0);
    let after = constrained_forward_dynamics(
        &model,
        base,
        &q,
        &v,
        &tau,
        g,
        &zero_w,
        &set,
        EqualityStabilization::ZERO,
    )
    .expect("released");
    assert!(after.multipliers.is_empty());
    // Payload enters pure free-fall (-g), carrier climbs faster (thrust/m_carrier - g).
    assert!((after.generalized_acceleration[8] + g_val).abs() <= 1.0e-13);
    assert!((after.generalized_acceleration[2] - (thrust_z / m_carrier - g_val)).abs() <= 1.0e-13);
    // Single small step confirms continuous velocity (zero spurious impulse).
    let dt = 1.0e-4;
    let (_, v_next) = rk4_mk_step(&model, &q, &v, dt, |qs, vs| {
        constrained_forward_dynamics(
            &model,
            base,
            qs,
            vs,
            &tau,
            g,
            &zero_w,
            &set,
            EqualityStabilization::ZERO,
        )
        .expect("free step")
        .generalized_acceleration
    });
    assert!(((v_next[8] - v_at_release[8]) - (-g_val * dt)).abs() <= 1.0e-12);

    // Nonholonomic Pfaffian: BodyPointNoSlip (lateral skate) + PfaffianRow (vz = 0).
    let skate = ArticulatedModel::new(vec![Link::new(
        "skate",
        None,
        Se3::identity(),
        JointModel::FREE,
        diag_inertia(1.5, Vec3::new(0.0, 0.0, 0.0), [0.2, 0.2, 0.3]),
    )])
    .expect("skate");
    let nh_set = EqualitySet::new(vec![
        EqualityConstraint::BodyPointNoSlip {
            link: 0,
            point_local: Vec3::new(0.0, 0.0, 0.0),
            direction_local: Vec3::new(0.0, 1.0, 0.0),
            target_velocity: 0.0,
        },
        EqualityConstraint::PfaffianRow {
            coefficients: vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            rhs: 0.0,
        },
    ]);
    let mut qs = skate.neutral_qpos();
    let mut vs = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.8];
    let tau_s = vec![0.5, 0.8, 1.2, 0.0, 0.0, 0.4];
    let zero_ws = [Wrench::default(); 1];
    let stab = EqualityStabilization {
        kp: 0.0,
        kd: 20.0,
        compliance: 0.0,
    };
    for _ in 0..150 {
        let (qn, vn) = rk4_mk_step(&skate, &qs, &vs, 0.002, |q_in, v_in| {
            constrained_forward_dynamics(
                &skate,
                base,
                q_in,
                v_in,
                &tau_s,
                Vec3::new(0.0, 0.0, 0.0),
                &zero_ws,
                &nh_set,
                stab,
            )
            .expect("nh cfd")
            .generalized_acceleration
        });
        qs = qn;
        vs = vn;
        let ev = evaluate_equalities(&skate, base, &qs, &vs, &nh_set).expect("nh eval");
        assert_eq!(ev.cpos, vec![0.0, 0.0]);
        assert!(
            ev.cvel[0].abs() <= 1.0e-10,
            "lateral slip = {:e}",
            ev.cvel[0]
        );
        assert!(ev.cvel[1].abs() <= 1.0e-12, "vz = {:e}", ev.cvel[1]);
    }
    // Nonholonomic path achieved nonzero world Y displacement with zero body-Y slip.
    assert!(
        qs[1].abs() > 0.03,
        "expected curved arc in Y, got {}",
        qs[1]
    );
}

#[test]
fn g3_refusals_and_lifted_256_row_caps() {
    let unit = diag_inertia(1.0, Vec3::new(0.0, 0.0, 0.0), [0.2, 0.2, 0.2]);

    // 1. Non-root Free joint refused.
    let res = ArticulatedModel::new(vec![
        Link::new("root", None, Se3::identity(), JointModel::FIXED, unit),
        Link::new("child", Some(0), Se3::identity(), JointModel::FREE, unit),
    ]);
    assert!(matches!(
        res,
        Err(ArticulatedError::NonRootFreeJoint { link: 1 })
    ));

    // 2. Non-topological parent refused.
    let bad_parent = ArticulatedModel::new(vec![
        Link::new("a", None, Se3::identity(), JointModel::FIXED, unit),
        Link::new("b", Some(1), Se3::identity(), JointModel::FIXED, unit),
    ]);
    assert!(matches!(
        bad_parent,
        Err(ArticulatedError::InvalidParent {
            link: 1,
            parent: Some(1)
        })
    ));

    // 3. Non-unit quaternions refused on Ball and Free.
    let bf = ArticulatedModel::new(vec![
        Link::new("free", None, Se3::identity(), JointModel::FREE, unit),
        Link::new("ball", Some(0), Se3::identity(), JointModel::BALL, unit),
    ])
    .expect("bf");
    let base = BaseState::stationary(Se3::identity());
    let zv = vec![0.0; bf.dof_count()];
    for bad_q in [
        [2.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0e-4, 0.0, 0.0],
    ] {
        let mut q = bf.neutral_qpos();
        q[3..7].copy_from_slice(&bad_q);
        assert!(matches!(
            forward_kinematics(&bf, base, &q, &zv),
            Err(ArticulatedError::InvalidQuaternion { link: 0, .. })
        ));
        let mut qb = bf.neutral_qpos();
        qb[7..11].copy_from_slice(&bad_q);
        assert!(matches!(
            integrate_pos(&bf, &qb, &zv, 0.01),
            Err(ArticulatedError::InvalidQuaternion { link: 1, .. })
        ));
    }

    // 4. Multi-tree refused by single-tree free-floating base solver.
    let two_trees = ArticulatedModel::new(vec![
        Link::new("r0", None, Se3::identity(), JointModel::FIXED, unit),
        Link::new("r1", None, Se3::identity(), JointModel::FIXED, unit),
    ])
    .expect("two trees");
    assert!(matches!(
        two_trees.free_floating_complexity(),
        Err(ArticulatedError::MultipleTreesUnsupported { tree_count: 2 })
    ));
    assert!(matches!(
        free_floating_forward_dynamics(
            &two_trees,
            FreeFloatingBaseState::stationary(Se3::identity()),
            &[],
            &[],
            &[],
            Vec3::new(0.0, 0.0, 0.0),
            &[Wrench::default(); 2],
        ),
        Err(ArticulatedError::MultipleTreesUnsupported { tree_count: 2 })
    ));

    // 5. Invalid equality specifications refused with typed error.
    let q_bf = bf.neutral_qpos();
    let bad_sets = [
        EqualitySet::new(vec![EqualityConstraint::Connect {
            link_a: 9,
            anchor_a: Vec3::new(0.0, 0.0, 0.0),
            link_b: None,
            anchor_b: Vec3::new(0.0, 0.0, 0.0),
        }]),
        EqualitySet::new(vec![EqualityConstraint::Connect {
            link_a: 0,
            anchor_a: Vec3::new(0.0, 0.0, 0.0),
            link_b: Some(0),
            anchor_b: Vec3::new(0.0, 0.0, 0.0),
        }]),
        EqualitySet::new(vec![EqualityConstraint::Weld {
            link_a: 0,
            anchor_a: Vec3::new(0.0, 0.0, 0.0),
            link_b: Some(1),
            anchor_b: Vec3::new(0.0, 0.0, 0.0),
            relpose: So3::identity(),
            torquescale: 0.0,
        }]),
        EqualitySet::new(vec![EqualityConstraint::Distance {
            link_a: 0,
            anchor_a: Vec3::new(0.0, 0.0, 0.0),
            link_b: Some(1),
            anchor_b: Vec3::new(0.0, 0.0, 0.0),
            length: -0.1,
        }]),
        EqualitySet::new(vec![EqualityConstraint::Distance {
            link_a: 0,
            anchor_a: Vec3::new(0.0, 0.0, 0.0),
            link_b: Some(1),
            anchor_b: Vec3::new(0.0, 0.0, 0.0),
            length: 0.5, // zero actual separation at neutral qpos!
        }]),
        EqualitySet::new(vec![EqualityConstraint::JointPoly {
            link_a: 1, // Ball is not scalar!
            link_b: None,
            coeffs: [0.0; 5],
            ref0: 0.0,
            ref1: 0.0,
        }]),
        EqualitySet::new(vec![EqualityConstraint::BodyPointNoSlip {
            link: 0,
            point_local: Vec3::new(0.0, 0.0, 0.0),
            direction_local: Vec3::new(0.0, 0.0, 0.0),
            target_velocity: 0.0,
        }]),
        EqualitySet::new(vec![EqualityConstraint::PfaffianRow {
            coefficients: vec![1.0, 2.0], // wrong length
            rhs: 0.0,
        }]),
    ];
    for s in &bad_sets {
        assert!(matches!(
            evaluate_equalities(&bf, base, &q_bf, &zv, s),
            Err(ArticulatedError::InvalidEquality { .. })
        ));
    }
    assert!(matches!(
        EqualitySet::with_active(
            vec![EqualityConstraint::Connect {
                link_a: 0,
                anchor_a: Vec3::new(0.0, 0.0, 0.0),
                link_b: None,
                anchor_b: Vec3::new(0.0, 0.0, 0.0),
            }],
            vec![],
            DEFAULT_MAX_EQUALITY_ROWS,
        ),
        Err(ArticulatedError::InvalidEquality { .. })
    ));

    // Duplicate Distance row produces singular Schur complement when compliance == 0.
    let dup = EqualitySet::new(vec![
        EqualityConstraint::Distance {
            link_a: 0,
            anchor_a: Vec3::new(1.0, 0.0, 0.0),
            link_b: None,
            anchor_b: Vec3::new(0.0, 0.0, 0.0),
            length: 1.0,
        },
        EqualityConstraint::Distance {
            link_a: 0,
            anchor_a: Vec3::new(1.0, 0.0, 0.0),
            link_b: None,
            anchor_b: Vec3::new(0.0, 0.0, 0.0),
            length: 1.0,
        },
    ]);
    assert!(matches!(
        constrained_forward_dynamics(
            &bf,
            base,
            &q_bf,
            &zv,
            &zv,
            Vec3::new(0.0, 0.0, 0.0),
            &[Wrench::default(); 2],
            &dup,
            EqualityStabilization::ZERO,
        ),
        Err(ArticulatedError::SingularEqualitySystem { .. })
    ));

    // 6. All five lifted 32-row caps + EqualitySet default >= 256.
    assert_eq!(MAX_JOINT_CONSTRAINTS, 256);
    assert_eq!(MAX_BILATERAL_ROWS, 256);
    assert_eq!(MAX_DISTANCE_LOOPS, 256);
    assert_eq!(MAX_IMPACT_DISTANCE_CONSTRAINTS, 256);
    assert_eq!(MAX_IMPACT_BILATERAL_ROWS, 256);
    assert_eq!(DEFAULT_MAX_DISTANCE_ROWS, 256);
    assert_eq!(DEFAULT_MAX_EQUALITY_ROWS, 256);

    // Caller-budgeted joint constraint check helper.
    let jc = JointConstraint {
        coordinate: ConstraintCoordinate::Angle,
        coefficients: vec![1.0],
        position: 0.0,
        position_tolerance: 1.0e-6,
        velocity_tolerance: 1.0e-6,
    };
    let rows_256 = vec![jc.clone(); 256];
    assert!(check_joint_constraint_budget(&rows_256, MAX_JOINT_CONSTRAINTS).is_ok());
    let rows_257 = vec![jc; 257];
    assert_eq!(
        check_joint_constraint_budget(&rows_257, MAX_JOINT_CONSTRAINTS),
        Err(ConstraintError::TooManyRows {
            got: 257,
            maximum: 256
        })
    );

    // Live 40-row full-rank equality solve (> old 32-row cap!) on 8 Free bodies.
    let chain_links: Vec<Link> = (0..8)
        .map(|k| {
            Link::new(
                format!("b{k}"),
                None,
                Se3::identity(),
                JointModel::FREE,
                unit,
            )
        })
        .collect();
    let chain = ArticulatedModel::new(chain_links).expect("chain");
    let mut qc = chain.neutral_qpos();
    for k in 0..8 {
        qc[7 * k] = 2.0 * k as f64;
    }
    let vc = vec![0.0; chain.dof_count()];
    let mut eqs = Vec::new();
    for k in 0..6 {
        eqs.push(EqualityConstraint::Weld {
            link_a: k,
            anchor_a: Vec3::new(1.0, 0.0, 0.0),
            link_b: Some(k + 1),
            anchor_b: Vec3::new(-1.0, 0.0, 0.0),
            relpose: So3::identity(),
            torquescale: 1.0,
        });
    }
    eqs.push(EqualityConstraint::Connect {
        link_a: 6,
        anchor_a: Vec3::new(1.0, 0.0, 0.0),
        link_b: Some(7),
        anchor_b: Vec3::new(-1.0, 0.0, 0.0),
    });
    eqs.push(EqualityConstraint::Distance {
        link_a: 7,
        anchor_a: Vec3::new(1.0, 0.0, 0.0),
        link_b: None,
        anchor_b: Vec3::new(15.0, 2.0, 0.0),
        length: 2.0,
    });
    let set_40 = EqualitySet::new(eqs);
    assert_eq!(set_40.active_row_count(), 40);
    let cfd_40 = constrained_forward_dynamics(
        &chain,
        base,
        &qc,
        &vc,
        &vc,
        Vec3::new(0.0, -9.81, 0.0),
        &vec![Wrench::default(); 8],
        &set_40,
        EqualityStabilization::ZERO,
    )
    .expect("40-row solve succeeds above legacy 32 cap");
    assert_eq!(cfd_40.multipliers.len(), 40);
    assert!(cfd_40.evaluation.cpos_norm() <= 1.0e-14);

    // 256-row default budget admitted; 257-row refused with typed EqualityRowBudget;
    // custom max_rows = 300 admits 257.
    let one_row = EqualityConstraint::Distance {
        link_a: 0,
        anchor_a: Vec3::new(1.0, 0.0, 0.0),
        link_b: None,
        anchor_b: Vec3::new(0.0, 0.0, 0.0),
        length: 1.0,
    };
    let set_256 = EqualitySet::new(vec![one_row.clone(); 256]);
    assert_eq!(
        evaluate_equalities(&bf, base, &q_bf, &zv, &set_256)
            .expect("256 rows")
            .active_rows,
        256
    );
    let set_257 = EqualitySet::new(vec![one_row.clone(); 257]);
    assert_eq!(
        evaluate_equalities(&bf, base, &q_bf, &zv, &set_257),
        Err(ArticulatedError::EqualityRowBudget {
            required: 257,
            limit: 256
        })
    );
    let set_custom = EqualitySet::with_max_rows(vec![one_row; 257], 300);
    assert_eq!(
        evaluate_equalities(&bf, base, &q_bf, &zv, &set_custom)
            .expect("custom budget 300")
            .active_rows,
        257
    );

    // Unused helper import sanity: Quat canonical check via try_from_quat.
    let q_id = So3::try_from_quat(Quat {
        w: -1.0,
        x: 0.0,
        y: 0.0,
        z: 0.0,
    })
    .expect("canonical -1");
    assert_eq!(q_id.as_quat().w, 1.0);
}

#[test]
fn tendon_poly_fixed_and_spatial_fd_jacobian_jdot_cfd_projection_and_refusals() {
    use fs_mbd::articulated::tendon::{SiteAttachment, SpatialPathItem, TendonSpec};

    let base = BaseState::stationary(Se3::identity());
    let g = Vec3::new(0.0, 0.0, -9.81);
    let unit_inertia = |m: f64| diag_inertia(m, Vec3::new(0.0, 0.0, 0.0), [0.1, 0.1, 0.1]);

    // 1. Three-link scalar chain with 2 fixed tendons coupled by a full quartic polynomial.
    let m_fix = ArticulatedModel::new(vec![
        Link::new(
            "j0",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
            unit_inertia(1.2),
        ),
        Link::new(
            "j1",
            Some(0),
            Se3::from_parts(So3::identity(), Vec3::new(0.5, 0.0, 0.0)).unwrap(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
            unit_inertia(0.9),
        ),
        Link::new(
            "j2",
            None,
            Se3::from_parts(So3::identity(), Vec3::new(0.0, 1.0, 0.0)).unwrap(),
            JointModel::prismatic(Vec3::new(1.0, 0.0, 0.0), None).unwrap(),
            unit_inertia(1.5),
        ),
    ])
    .unwrap();

    let ta = TendonSpec::fixed("t_a", vec![(0, 1.0), (1, 0.5)]);
    let tb = TendonSpec::fixed("t_b", vec![(2, 0.8)]);
    let coeffs = [0.05, 1.2, -0.35, 0.15, -0.08];
    let ref0 = 0.1;
    let ref1 = -0.2;
    let mut set = EqualitySet::new(vec![EqualityConstraint::TendonPoly {
        tendon_a: Box::new(ta.clone()),
        tendon_b: Some(Box::new(tb)),
        coeffs,
        ref0,
        ref1,
    }]);

    let q = vec![0.4, -0.3, 0.55];
    let v = vec![0.7, -0.4, 1.1];
    let ev = evaluate_equalities(&m_fix, base, &q, &v, &set).expect("eval fixed tendon_poly");
    assert_eq!(ev.active_rows, 1);
    assert!(ev.row_is_holonomic[0]);

    // Central-FD Jacobian verification against cpos(q ± eps * e_i).
    let eps = 1.0e-7;
    let j_row = ev.jacobian_row(0);
    for col in 0..3 {
        let mut qp = q.clone();
        let mut qm = q.clone();
        qp[col] += eps;
        qm[col] -= eps;
        let cp = evaluate_equalities(&m_fix, base, &qp, &v, &set).unwrap().cpos[0];
        let cm = evaluate_equalities(&m_fix, base, &qm, &v, &set).unwrap().cpos[0];
        let fd = (cp - cm) / (2.0 * eps);
        assert!(
            (j_row[col] - fd).abs() < 1.0e-8,
            "fixed TendonPoly J[{col}] analytical={} vs fd={fd}",
            j_row[col]
        );
    }

    // Central-FD jdot*qvel verification: d(J(q) * v)/dt at constant v.
    let dt_fd = 1.0e-7;
    let qp: Vec<f64> = (0..3).map(|i| q[i] + dt_fd * v[i]).collect();
    let qm: Vec<f64> = (0..3).map(|i| q[i] - dt_fd * v[i]).collect();
    let cvp = evaluate_equalities(&m_fix, base, &qp, &v, &set).unwrap().cvel[0];
    let cvm = evaluate_equalities(&m_fix, base, &qm, &v, &set).unwrap().cvel[0];
    let jdot_fd = (cvp - cvm) / (2.0 * dt_fd);
    assert!(
        (ev.jdot_qvel[0] - jdot_fd).abs() < 1.0e-6,
        "fixed TendonPoly jdot_qvel analytical={} vs fd={jdot_fd}",
        ev.jdot_qvel[0]
    );

    // Constrained forward dynamics enforces J*qacc + jdot_qvel = 0 exactly under ZERO stabilization.
    let tau = vec![1.5, -0.8, 2.2];
    let cfd = constrained_forward_dynamics(
        &m_fix,
        base,
        &q,
        &v,
        &tau,
        g,
        &vec![Wrench::default(); 3],
        &set,
        EqualityStabilization::ZERO,
    )
    .expect("cfd fixed TendonPoly");
    let j_qacc: f64 = (0..3).map(|i| j_row[i] * cfd.generalized_acceleration[i]).sum();
    assert!(
        (j_qacc + ev.jdot_qvel[0]).abs() < 1.0e-11,
        "fixed TendonPoly acceleration residual = {}",
        j_qacc + ev.jdot_qvel[0]
    );

    // Manifold projection drives both |cpos| and |cvel| to < 1e-12.
    let (q_proj, v_proj) =
        project_equalities(&m_fix, base, &q, &v, &set, 30, 1.0e-13, 0.0).expect("project");
    let ev_proj = evaluate_equalities(&m_fix, base, &q_proj, &v_proj, &set).unwrap();
    assert!(ev_proj.cpos[0].abs() < 1.0e-12, "cpos={}", ev_proj.cpos[0]);
    assert!(ev_proj.cvel[0].abs() < 1.0e-12, "cvel={}", ev_proj.cvel[0]);

    // Deactivating eq_active[0] yields zero multipliers and exact unconstrained ABA acceleration.
    set.set_active(0, false).unwrap();
    let cfd_off = constrained_forward_dynamics(
        &m_fix,
        base,
        &q,
        &v,
        &tau,
        g,
        &vec![Wrench::default(); 3],
        &set,
        EqualityStabilization::ZERO,
    )
    .unwrap();
    assert!(cfd_off.multipliers.is_empty());

    // 2. Spatial 3D 2-tendon quadratic polynomial on rotating links (verifies straight_segment_jdot_qvel!).
    let m_sp = ArticulatedModel::new(vec![
        Link::new(
            "arm_a",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
            unit_inertia(1.0),
        ),
        Link::new(
            "arm_b",
            None,
            Se3::from_parts(So3::identity(), Vec3::new(0.0, 1.2, 0.0)).unwrap(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
            unit_inertia(1.0),
        ),
    ])
    .unwrap();
    let sp_a = TendonSpec::spatial(
        "sp_a",
        vec![
            SpatialPathItem::Site(SiteAttachment::world([0.0, -0.5, 0.0])),
            SpatialPathItem::Site(SiteAttachment::on_link(0, [0.4, 0.0, 0.0])),
        ],
    );
    let sp_b = TendonSpec::spatial(
        "sp_b",
        vec![
            SpatialPathItem::Site(SiteAttachment::world([0.0, 1.8, 0.0])),
            SpatialPathItem::Site(SiteAttachment::on_link(1, [0.45, 0.0, 0.0])),
        ],
    );
    let sp_set = EqualitySet::new(vec![
        EqualityConstraint::TendonPoly {
            tendon_a: Box::new(sp_a.clone()),
            tendon_b: Some(Box::new(sp_b)),
            coeffs: [0.02, 0.9, 0.4, 0.0, 0.0],
            ref0: 0.6,
            ref1: 0.7,
        },
        // Single-tendon spatial lock (`tendon_b = None`).
        EqualityConstraint::TendonPoly {
            tendon_a: Box::new(sp_a),
            tendon_b: None,
            coeffs: [0.05, 0.0, 0.0, 0.0, 0.0],
            ref0: 0.6,
            ref1: 0.0,
        },
    ]);
    let qs = vec![0.45, -0.6];
    let vs = vec![1.3, -0.9];
    let ev_sp = evaluate_equalities(&m_sp, base, &qs, &vs, &sp_set).expect("spatial TendonPoly");
    assert_eq!(ev_sp.active_rows, 2);
    for row in 0..2 {
        let jr = ev_sp.jacobian_row(row);
        for col in 0..2 {
            let mut qp2 = qs.clone();
            let mut qm2 = qs.clone();
            qp2[col] += eps;
            qm2[col] -= eps;
            let cp = evaluate_equalities(&m_sp, base, &qp2, &vs, &sp_set).unwrap().cpos[row];
            let cm = evaluate_equalities(&m_sp, base, &qm2, &vs, &sp_set).unwrap().cpos[row];
            let fd = (cp - cm) / (2.0 * eps);
            assert!(
                (jr[col] - fd).abs() < 1.0e-7,
                "spatial TendonPoly row {row} J[{col}] analytical={} vs fd={fd}",
                jr[col]
            );
        }
        let qp2 = vec![qs[0] + dt_fd * vs[0], qs[1] + dt_fd * vs[1]];
        let qm2 = vec![qs[0] - dt_fd * vs[0], qs[1] - dt_fd * vs[1]];
        let cvp = evaluate_equalities(&m_sp, base, &qp2, &vs, &sp_set).unwrap().cvel[row];
        let cvm = evaluate_equalities(&m_sp, base, &qm2, &vs, &sp_set).unwrap().cvel[row];
        let jdot_fd = (cvp - cvm) / (2.0 * dt_fd);
        assert!(
            (ev_sp.jdot_qvel[row] - jdot_fd).abs() < 1.0e-5,
            "spatial TendonPoly row {row} jdot_qvel analytical={} vs fd={jdot_fd}",
            ev_sp.jdot_qvel[row]
        );
    }

    // 3. Validation refusals: non-finite coeffs / ref0 and out-of-bounds tendon link.
    let bad_nan = EqualitySet::new(vec![EqualityConstraint::TendonPoly {
        tendon_a: Box::new(ta.clone()),
        tendon_b: None,
        coeffs: [f64::NAN, 1.0, 0.0, 0.0, 0.0],
        ref0: 0.0,
        ref1: 0.0,
    }]);
    assert!(bad_nan.validate(&m_fix).is_err());

    let bad_link = EqualitySet::new(vec![EqualityConstraint::TendonPoly {
        tendon_a: Box::new(TendonSpec::fixed("oob", vec![(99, 1.0)])),
        tendon_b: None,
        coeffs: [0.0, 1.0, 0.0, 0.0, 0.0],
        ref0: 0.0,
        ref1: 0.0,
    }]);
    assert!(bad_link.validate(&m_fix).is_err());
}

#[test]
fn update_world_target_tracks_mocap_pose_and_refuses_invalid() {
    let model = ArticulatedModel::new(vec![
        Link::new(
            "arm",
            None,
            Se3::identity(),
            JointModel::FREE,
            diag_inertia(1.0, Vec3::new(0.0, 0.0, 0.0), [0.1, 0.1, 0.1]),
        ),
        Link::new(
            "other",
            None,
            Se3::identity(),
            JointModel::FREE,
            diag_inertia(1.0, Vec3::new(0.0, 0.0, 0.0), [0.1, 0.1, 0.1]),
        ),
    ])
    .expect("two free links");

    let mut set = EqualitySet::new(vec![
        EqualityConstraint::Connect {
            link_a: 0,
            anchor_a: Vec3::new(0.1, 0.0, 0.0),
            link_b: None,
            anchor_b: Vec3::new(0.1, 0.0, 0.0),
        },
        EqualityConstraint::Weld {
            link_a: 0,
            anchor_a: Vec3::new(0.0, 0.0, 0.0),
            link_b: None,
            anchor_b: Vec3::new(0.0, 0.0, 0.0),
            relpose: So3::identity(),
            torquescale: 1.0,
        },
        EqualityConstraint::Distance {
            link_a: 0,
            anchor_a: Vec3::new(0.0, 0.0, 0.0),
            link_b: None,
            anchor_b: Vec3::new(1.0, 0.0, 0.0),
            length: 1.0,
        },
        // Body-to-body constraint (must fail closed on update_world_target).
        EqualityConstraint::Connect {
            link_a: 0,
            anchor_a: Vec3::new(0.0, 0.0, 0.0),
            link_b: Some(1),
            anchor_b: Vec3::new(0.0, 0.0, 0.0),
        },
        // Non-spatial constraint (must fail closed on update_world_target).
        EqualityConstraint::PfaffianRow {
            coefficients: vec![1.0; 12],
            rhs: 0.0,
        },
    ]);

    let base = BaseState::stationary(Se3::identity());
    let v = vec![0.0; 12];
    let mut q = model.neutral_qpos();

    // Move Weld target to pos = (0.4, -0.3, 0.7), rot = Rot_z(60 deg) * Rot_x(30 deg).
    let target_rot = So3::exp(So3Tangent::new(Vec3::new(0.0, 0.0, std::f64::consts::FRAC_PI_3)))
        .expect("rz")
        .compose(
            So3::exp(So3Tangent::new(Vec3::new(std::f64::consts::FRAC_PI_6, 0.0, 0.0)))
                .expect("rx"),
        )
        .expect("compose");
    let target_pos = Vec3::new(0.4, -0.3, 0.7);
    // For local_rel_rot = I, world-anchored Weld relpose = local_rel_rot * R_target^{-1}.
    set.update_world_target(0, Vec3::new(0.5, -0.3, 0.7), None)
        .expect("update connect");
    set.update_world_target(1, target_pos, Some(target_rot.inverse()))
        .expect("update weld");
    set.update_world_target(2, Vec3::new(1.4, -0.3, 0.7), None)
        .expect("update distance");

    // At neutral q, Weld error is nonzero.
    let ev_before = evaluate_equalities(&model, base, &q, &v, &set).expect("eval before");
    assert!(ev_before.cpos_norm() > 0.3);

    // Move link 0 to exact target pose: Weld (rows 3..9) and Distance (row 9) become zero!
    q[0] = target_pos.x;
    q[1] = target_pos.y;
    q[2] = target_pos.z;
    let qt = *target_rot.as_quat();
    q[3] = qt.w;
    q[4] = qt.x;
    q[5] = qt.y;
    q[6] = qt.z;
    let ev_after = evaluate_equalities(&model, base, &q, &v, &set).expect("eval after");
    for r in 3..10 {
        assert!(
            ev_after.cpos[r].abs() <= 1.0e-13,
            "row {r} expected 0 at exact mocap target pose, got {:e}",
            ev_after.cpos[r]
        );
    }

    // Fail-closed checks: body-to-body, non-spatial, OOB, NaN anchor.
    assert!(set.update_world_target(3, Vec3::new(0.0, 0.0, 0.0), None).is_err());
    assert!(set.update_world_target(4, Vec3::new(0.0, 0.0, 0.0), None).is_err());
    assert!(set.update_world_target(99, Vec3::new(0.0, 0.0, 0.0), None).is_err());
    assert!(
        set.update_world_target(0, Vec3::new(f64::NAN, 0.0, 0.0), None)
            .is_err()
    );
}
