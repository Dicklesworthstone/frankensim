#![forbid(unsafe_code)]
//! Gauntlet G0/G1 integration tests for bead `frankensim-mujoco-robotics-k6d9k.12`:
//! - reflected rotor `armature` (`dof_armature` + inherited `actuator_armature * gear^2`)
//!   in ABA, RNEA, free-floating dynamics, and tree-sparse CRBA + `Lᵀ D L`,
//! - unilateral joint-limit stops (scalar lower/upper + `Ball` cone `max_angle - ||log(q)||`,
//!   elastic `e = 1`, inelastic `e = 0`, partial `e = 0.5`, compliant cushion, and legacy `Refuse`),
//! - dry bearing `frictionloss` (exact bitwise `qdot == 0` zero-creep sticking at `0.9 * tau_loss`,
//!   breakaway `(tau - tau_loss) / (I + armature)` at `1.5 * tau_loss`, sliding arrest, coupled
//!   2-link active-set sticking),
//! - passive springs (scalar, `Ball` quaternion `spring_ref`, `Free` translation + rotation,
//!   `qpos_spring`) and odd-polynomial damping `[d1, d2]`,
//! - per-body `gravcomp` and pre-clamp `act_gravcomp` actuator headroom saturation,
//! - double-double first-law energy-ledger closure (`source_j`, `dissipated_j`,
//!   `stored_change_j`, `numerical_loss_j`, `fs_ports::component::Receipt`), and
//! - refusal of negative, out-of-range, kind-mismatched, or non-finite parameters.

use core::f64::consts::PI;
use fs_ga::{Mat3, Quat, Se3, So3, So3Tangent, Twist, Vec3, Wrench};
use fs_math::det;
use fs_mbd::articulated::generalized::free_floating_terms;
use fs_mbd::articulated::joint_dynamics::{
    JointDynamicsParams, JointDynamicsSolverConfig, JointLimitPolicy, JointPlasticState, LimitSide,
    apply_joint_plastic_return_map, collect_active_joint_limits, collect_frictionloss_rows,
    evaluate_gravcomp, evaluate_passive_forces, evaluate_passive_forces_with_plastic,
    forward_dynamics_crba_ldlt, forward_dynamics_with_joint_dynamics,
    joint_spring_potential_with_plastic, mechanical_energy, mechanical_energy_with_plastic,
    odd_poly_damping_coeff, odd_poly_damping_derivative, poly_spring_force_coeff,
    poly_spring_potential, poly_spring_tangent_stiffness, reflected_actuator_armature,
    resolve_limit_impacts, route_actuation_and_passive, step_joint_dynamics,
    step_joint_dynamics_with_plastic,
};
use fs_mbd::articulated::tree_sparse::{
    TreeBoundary, TreeSparseFactor, TreeSparseMatrix, crba_into,
};
use fs_mbd::articulated::workspace::{
    ArticulatedWorkspace, forward_dynamics_into, inverse_dynamics_into,
};
use fs_mbd::articulated::{
    ArticulatedError, ArticulatedModel, BaseState, FreeFloatingBaseState, JointLimits, JointModel,
    Link, SpatialInertia, apply_free_floating_impulses, forward_dynamics, forward_kinematics,
    free_floating_forward_dynamics, inverse_dynamics, stationary_base_joint_momentum,
    stationary_base_joint_velocity,
};

fn diag_inertia(mass: f64, com: Vec3, diag: [f64; 3]) -> SpatialInertia {
    SpatialInertia::new(
        mass,
        com,
        Mat3 {
            m: [diag[0], 0.0, 0.0, 0.0, diag[1], 0.0, 0.0, 0.0, diag[2]],
        },
    )
    .expect("valid diagonal inertia")
}

fn quat_from_rotvec(rx: f64, ry: f64, rz: f64) -> [f64; 4] {
    let q = *So3::exp(So3Tangent::new(Vec3::new(rx, ry, rz)))
        .expect("valid rotation vector")
        .as_quat();
    [q.w, q.x, q.y, q.z]
}

fn ball_angle(q_slice: &[f64]) -> f64 {
    So3::try_from_quat(Quat {
        w: q_slice[0],
        x: q_slice[1],
        y: q_slice[2],
        z: q_slice[3],
    })
    .expect("unit quaternion")
    .log()
    .angular
    .norm()
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: expected {expected:.15e}, got {actual:.15e}, diff={:.3e} > tol={tol:.3e}",
        (actual - expected).abs()
    );
}

fn hermite_zero_crossing(q0: f64, v0: f64, q1: f64, v1: f64, dt: f64) -> f64 {
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    for _ in 0..52 {
        let s = 0.5 * (lo + hi);
        let s2 = s * s;
        let s3 = s2 * s;
        let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
        let h10 = s3 - 2.0 * s2 + s;
        let h01 = -2.0 * s3 + 3.0 * s2;
        let h11 = s3 - s2;
        let qs = h00 * q0 + h10 * dt * v0 + h01 * q1 + h11 * dt * v1;
        if qs > 0.0 {
            lo = s;
        } else {
            hi = s;
        }
    }
    0.5 * (lo + hi) * dt
}

fn measure_pendulum_period_rk4(
    theta0: f64,
    dt: f64,
    mut accel_fn: impl FnMut(f64, f64) -> f64,
) -> f64 {
    let mut q = theta0;
    let mut v = 0.0;
    let mut t = 0.0;
    let mut crossings = Vec::new();
    let max_steps = 5000;
    for _ in 0..max_steps {
        let k1q = v;
        let k1v = accel_fn(q, v);
        let k2q = v + 0.5 * dt * k1v;
        let k2v = accel_fn(q + 0.5 * dt * k1q, k2q);
        let k3q = v + 0.5 * dt * k2v;
        let k3v = accel_fn(q + 0.5 * dt * k2q, k3q);
        let k4q = v + dt * k3v;
        let k4v = accel_fn(q + dt * k3q, k4q);
        let qn = q + (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q);
        let vn = v + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
        if q > 0.0 && qn <= 0.0 {
            crossings.push(t + hermite_zero_crossing(q, v, qn, vn, dt));
            if crossings.len() == 2 {
                return crossings[1] - crossings[0];
            }
        }
        q = qn;
        v = vn;
        t += dt;
    }
    panic!("did not observe two descending zero crossings within {max_steps} steps");
}

/// G1: Geared pendulum with `I_pivot = 0.01 kg*m^2` and `armature = 0.99 kg*m^2`
/// (`100:1` gearbox `9.9e-5 * 100^2`) matches `2*pi*sqrt(1.0 / (m*g*L))` to `<= 1e-6`
/// in both ABA and CRBA+`Lᵀ D L`, plus `step_joint_dynamics`.
#[test]
fn g1_geared_pendulum_period_matches_aba_crba_and_stepper() {
    let mass = 4.0;
    let length = 0.04;
    let gravity_mag = 9.81;
    // I_pivot = I_com_zz + m * L^2 = 0.0036 + 4.0 * 0.0016 = 0.01 kg*m^2 exactly.
    let inertia = diag_inertia(mass, Vec3::new(0.0, -length, 0.0), [0.0025, 0.0025, 0.0036]);

    let direct_joint = JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None)
        .unwrap()
        .with_armature(0.99)
        .unwrap();
    let geared_joint = JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None)
        .unwrap()
        .with_actuator_armature(9.9e-5, 100.0)
        .unwrap();
    let multi_act_joint = JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None)
        .unwrap()
        .with_armature(0.19)
        .unwrap()
        .add_actuator_armature(5.0e-5, 100.0)
        .unwrap()
        .add_actuator_armature(3.0e-5, -100.0)
        .unwrap();

    assert_close(
        direct_joint.effective_armature(),
        0.99,
        1.0e-15,
        "direct armature",
    );
    assert_close(
        geared_joint.effective_armature(),
        0.99,
        1.0e-15,
        "100:1 inherited armature",
    );
    assert_close(
        multi_act_joint.effective_armature(),
        0.99,
        1.0e-15,
        "stacked armature + dual actuators",
    );
    assert_close(
        reflected_actuator_armature(9.9e-5, 100.0).unwrap(),
        0.99,
        1.0e-15,
        "reflected_actuator_armature",
    );

    let model_direct = ArticulatedModel::new(vec![Link::new(
        "pendulum",
        None,
        Se3::identity(),
        direct_joint,
        inertia,
    )])
    .unwrap();
    let model_geared = ArticulatedModel::new(vec![Link::new(
        "pendulum",
        None,
        Se3::identity(),
        geared_joint,
        inertia,
    )])
    .unwrap();
    assert_eq!(model_direct.dof_armature(), vec![0.99]);

    let base = BaseState::stationary(Se3::identity());
    let gravity = Vec3::new(0.0, -gravity_mag, 0.0);
    let ext = [Wrench::default()];
    let t_analytic = 2.0 * PI * det::sqrt(1.0 / (mass * gravity_mag * length));

    // Verify CRBA matrix diagonal and L^T D L factor equal 0.01 + 0.99 = 1.0 kg*m^2 exactly.
    let pattern = model_geared
        .tree_sparsity(TreeBoundary::Prescribed, 1)
        .unwrap();
    let mut ws = ArticulatedWorkspace::new(&model_geared);
    let mut mass_mat = TreeSparseMatrix::new(&pattern);
    let mut factor = TreeSparseFactor::new(&pattern);
    crba_into(&model_geared, &[0.23], &mut ws, &mut mass_mat).unwrap();
    assert_close(mass_mat.entry(0, 0), 1.0, 1.0e-15, "CRBA M(0,0)");
    factor.factor_into(&mass_mat).unwrap();
    let mut solved = [0.0];
    factor.solve_into(&[1.5], &mut solved).unwrap();
    assert_close(
        solved[0],
        1.5,
        1.0e-15,
        "TreeSparseFactor M^-1 * 1.5 with armature",
    );

    // Measure period via ABA (direct armature).
    let t_aba = measure_pendulum_period_rk4(5.0e-4, 0.01, |q, v| {
        forward_dynamics(&model_direct, base, &[q], &[v], &[0.0], gravity, &ext)
            .unwrap()
            .generalized_acceleration[0]
    });
    // Measure period via CRBA + L^T D L (100:1 inherited actuator armature).
    let t_crba = measure_pendulum_period_rk4(5.0e-4, 0.01, |q, v| {
        forward_dynamics_crba_ldlt(&model_geared, base, &[q], &[v], &[0.0], gravity, &ext).unwrap()
            [0]
    });

    assert_close(t_aba, t_analytic, 1.0e-6, "ABA geared pendulum period abs");
    assert_close(
        t_crba,
        t_analytic,
        1.0e-6,
        "CRBA+LDLT geared pendulum period abs",
    );
    assert!(
        (t_aba - t_analytic).abs() / t_analytic <= 1.0e-6,
        "ABA rel err too large"
    );
    assert!(
        (t_crba - t_analytic).abs() / t_analytic <= 1.0e-6,
        "CRBA+LDLT rel err too large"
    );
    assert_close(t_aba, t_crba, 1.0e-13, "ABA vs CRBA+LDLT period agreement");

    // Verify step_joint_dynamics (Verlet) also reproduces period <= 1e-6 and conserves energy.
    let cfg = JointDynamicsSolverConfig::default();
    let dt = 0.001;
    let mut q = vec![5.0e-4];
    let mut v = vec![0.0];
    let mut t = 0.0;
    let mut crossings = Vec::new();
    let e0 = mechanical_energy(&model_geared, base, &q, &v, gravity)
        .unwrap()
        .total_stored_j;
    for _ in 0..7000 {
        let res = step_joint_dynamics(
            &model_geared,
            base,
            &q,
            &v,
            &[0.0],
            &[0.0],
            gravity,
            &ext,
            dt,
            cfg,
        )
        .unwrap();
        if q[0] > 0.0 && res.qpos_after[0] <= 0.0 {
            let s = q[0] / (q[0] - res.qpos_after[0]);
            crossings.push(t + s * dt);
            if crossings.len() == 2 {
                break;
            }
        }
        q = res.qpos_after;
        v = res.qvel_after;
        t += dt;
    }
    assert_eq!(crossings.len(), 2);
    let t_verlet = crossings[1] - crossings[0];
    assert_close(
        t_verlet,
        t_analytic,
        1.0e-6,
        "step_joint_dynamics Verlet period",
    );
    let e1 = mechanical_energy(&model_geared, base, &q, &v, gravity)
        .unwrap()
        .total_stored_j;
    assert_close(e1, e0, 1.0e-11, "geared pendulum energy drift");
}

/// G1: Multi-link mixed tree (Revolute + Prismatic + Helical + Ball) and
/// free-floating tree with reflected `armature`: ABA == CRBA+LDLT == RNEA inverse,
/// momentum/velocity inverse, and free-floating impulse kinetic-work closure.
#[test]
fn g1_armature_consistency_across_aba_crba_rnea_and_free_floating() {
    let links = vec![
        Link::new(
            "root_rev",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None)
                .unwrap()
                .with_armature(0.45)
                .unwrap(),
            diag_inertia(1.8, Vec3::new(0.15, -0.05, 0.02), [0.2, 0.25, 0.3]),
        ),
        Link::new(
            "child_prism",
            Some(0),
            Se3::from_parts(So3::identity(), Vec3::new(0.4, 0.0, 0.0)).unwrap(),
            JointModel::prismatic(Vec3::new(1.0, 0.0, 0.0), None)
                .unwrap()
                .with_armature(1.25)
                .unwrap()
                .add_actuator_armature(0.01, 10.0)
                .unwrap(),
            diag_inertia(0.9, Vec3::new(0.05, 0.08, 0.0), [0.12, 0.14, 0.16]),
        ),
        Link::new(
            "child_ball",
            Some(1),
            Se3::from_parts(So3::identity(), Vec3::new(0.25, 0.1, -0.05)).unwrap(),
            JointModel::ball().with_armature(0.35).unwrap(),
            diag_inertia(0.7, Vec3::new(0.0, 0.12, 0.04), [0.09, 0.11, 0.13]),
        ),
        Link::new(
            "branch_helical",
            Some(0),
            Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.3, 0.1)).unwrap(),
            JointModel::helical(Vec3::new(0.0, 1.0, 0.0), 0.05, None)
                .unwrap()
                .with_actuator_armature(2.0e-4, 50.0)
                .unwrap(),
            diag_inertia(0.6, Vec3::new(0.03, 0.0, -0.02), [0.07, 0.08, 0.09]),
        ),
    ];
    let model = ArticulatedModel::new(links).unwrap();
    let qb = quat_from_rotvec(0.25, -0.18, 0.31);
    let qpos = vec![0.42, -0.15, qb[0], qb[1], qb[2], qb[3], 0.27];
    let qvel = vec![0.7, -0.4, 0.5, -0.3, 0.8, -0.2];
    let tau = vec![2.3, -1.7, 0.9, -0.6, 1.1, 0.8];
    let base = BaseState::stationary(Se3::identity());
    let gravity = Vec3::new(0.2, -9.81, -0.5);
    let ext = vec![
        Wrench::new(Vec3::new(0.1, -0.2, 0.3), Vec3::new(-0.4, 0.5, -0.1)),
        Wrench::default(),
        Wrench::new(Vec3::new(-0.05, 0.08, 0.02), Vec3::new(0.3, -0.2, 0.4)),
        Wrench::default(),
    ];

    let mut ws = ArticulatedWorkspace::new(&model);
    let aba = forward_dynamics_into(&model, base, &qpos, &qvel, &tau, gravity, &ext, &mut ws)
        .unwrap()
        .generalized_acceleration
        .to_vec();
    let crba = forward_dynamics_crba_ldlt(&model, base, &qpos, &qvel, &tau, gravity, &ext).unwrap();
    for d in 0..model.dof_count() {
        assert_close(aba[d], crba[d], 1.0e-12, "mixed-tree ABA vs CRBA+LDLT");
    }

    let rnea = inverse_dynamics_into(&model, base, &qpos, &qvel, &aba, gravity, &ext, &mut ws)
        .unwrap()
        .generalized_force
        .to_vec();
    for d in 0..model.dof_count() {
        assert_close(rnea[d], tau[d], 1.0e-12, "mixed-tree RNEA(ABA(tau)) == tau");
    }

    let momentum = stationary_base_joint_momentum(&model, &qpos, &qvel).unwrap();
    let recovered_vel = stationary_base_joint_velocity(&model, &qpos, &momentum).unwrap();
    for d in 0..model.dof_count() {
        assert_close(recovered_vel[d], qvel[d], 1.0e-12, "M^-1 (M qvel) == qvel");
    }

    // Free-floating tree with geared child joint.
    let ff_model = ArticulatedModel::new(vec![
        Link::new(
            "base",
            None,
            Se3::identity(),
            JointModel::FIXED,
            diag_inertia(3.0, Vec3::new(0.0, 0.0, 0.0), [0.5, 0.6, 0.7]),
        ),
        Link::new(
            "arm",
            Some(0),
            Se3::from_parts(So3::identity(), Vec3::new(0.5, 0.0, 0.0)).unwrap(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None)
                .unwrap()
                .with_armature(0.85)
                .unwrap(),
            diag_inertia(1.2, Vec3::new(0.3, 0.0, 0.0), [0.1, 0.12, 0.15]),
        ),
    ])
    .unwrap();
    let ff_base = FreeFloatingBaseState::new(
        Se3::identity(),
        Twist::new(Vec3::new(0.2, -0.1, 0.3), Vec3::new(0.4, 0.1, -0.2)),
    );
    let ff_q = [0.35];
    let ff_v = [-0.6];
    let ff_tau = [1.8];
    let ff_ext = [Wrench::default(); 2];
    let ff_aba = free_floating_forward_dynamics(
        &ff_model,
        ff_base,
        &ff_q,
        &ff_v,
        &ff_tau,
        Vec3::new(0.0, 0.0, 0.0),
        &ff_ext,
    )
    .unwrap();
    let terms = free_floating_terms(&ff_model, ff_base, &ff_q, &ff_v, || false).unwrap();
    let mut udot = ff_aba.base_spatial_acceleration_body.to_array().to_vec();
    udot.push(ff_aba.generalized_acceleration[0]);
    let rhs_expected = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ff_tau[0]];
    for row in 0..7 {
        let mut lhs = terms.bias[row];
        for col in 0..7 {
            lhs += terms.mass[row][col] * udot[col];
        }
        assert_close(
            lhs,
            rhs_expected[row],
            1.0e-12,
            "free-floating M udot + b = tau",
        );
    }

    // Free-floating impulse with nonzero armature closes kinetic work residual.
    let imp = apply_free_floating_impulses(
        &ff_model,
        ff_base,
        &ff_q,
        &ff_v,
        &[0.75],
        &[Wrench::default(); 2],
    )
    .unwrap();
    assert_close(
        imp.kinetic_work_residual,
        0.0,
        1.0e-13,
        "free-floating impulse work residual with armature",
    );
    // Double-check RNEA base wrench is unaffected by armature.
    let id_res = inverse_dynamics(
        &ff_model,
        BaseState::stationary(Se3::identity()),
        &ff_q,
        &[0.0],
        &[2.0],
        Vec3::new(0.0, 0.0, 0.0),
        &ff_ext,
    )
    .unwrap();
    let no_arm_model = ArticulatedModel::new(vec![
        ff_model.links()[0].clone(),
        Link::new(
            "arm",
            Some(0),
            Se3::from_parts(So3::identity(), Vec3::new(0.5, 0.0, 0.0)).unwrap(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
            diag_inertia(1.2, Vec3::new(0.3, 0.0, 0.0), [0.1, 0.12, 0.15]),
        ),
    ])
    .unwrap();
    let id_no_arm = inverse_dynamics(
        &no_arm_model,
        BaseState::stationary(Se3::identity()),
        &ff_q,
        &[0.0],
        &[2.0],
        Vec3::new(0.0, 0.0, 0.0),
        &ff_ext,
    )
    .unwrap();
    assert_close(
        id_res.generalized_force[0] - id_no_arm.generalized_force[0],
        0.85 * 2.0,
        1.0e-14,
        "RNEA adds armature * qacc strictly on joint DOF",
    );
    for (a, b) in id_res.body_wrench[0]
        .to_array()
        .into_iter()
        .zip(id_no_arm.body_wrench[0].to_array())
    {
        assert_close(
            a,
            b,
            1.0e-14,
            "RNEA parent body wrench unchanged by armature",
        );
    }
}

/// G1: Unilateral scalar hard stop `q_max = 0.5 rad` reverses cleanly for `e = 1`
/// (energy conserved, zero dissipation), arrests for `e = 0` (exact KE logged in
/// `dissipated_j` and `fs_ports::component::Receipt::dissipated_j`), and handles
/// partial restitution `e = 0.5` and lower limit stops.
#[test]
fn g1_unilateral_scalar_hard_stop_elastic_inelastic_and_partial() {
    let limits = JointLimits::new(-0.4, 0.5, 100.0, 100.0).unwrap();
    let inertia = diag_inertia(1.0, Vec3::new(0.0, -0.5, 0.0), [0.04, 0.04, 0.05]);
    let armature = 0.1; // I_eff = 0.05 + 0.25 + 0.1 = 0.40 kg*m^2
    let i_eff = 0.40;
    let base = BaseState::stationary(Se3::identity());
    let gravity = Vec3::new(0.0, -9.81, 0.0);
    let zero_g = Vec3::new(0.0, 0.0, 0.0);
    let ext = [Wrench::default()];
    let cfg = JointDynamicsSolverConfig::default();

    // --- 1. Zero-gravity exact TOI & energy checks for e = 1.0, 0.0, 0.5 ---
    for (e, label) in [(1.0, "e=1"), (0.0, "e=0"), (0.5, "e=0.5")] {
        let policy = JointLimitPolicy::unilateral(0.0, e, 0.0).unwrap();
        let joint = JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), Some(limits))
            .unwrap()
            .with_armature(armature)
            .unwrap()
            .with_limit_policy(policy)
            .unwrap();
        let model = ArticulatedModel::new(vec![Link::new(
            "pend",
            None,
            Se3::identity(),
            joint,
            inertia,
        )])
        .unwrap();

        let v0 = 3.0;
        let ke0 = 0.5 * i_eff * v0 * v0;
        let res = step_joint_dynamics(
            &model,
            base,
            &[0.0],
            &[v0],
            &[0.0],
            &[0.0],
            zero_g,
            &ext,
            0.2,
            cfg,
        )
        .unwrap();
        assert!(
            res.qpos_after[0] <= 0.5 + 1.0e-15,
            "{label}: penetrated upper stop"
        );
        assert_eq!(
            res.receipt.limit_impact_count, 1,
            "{label}: expected 1 impact"
        );
        assert_close(res.qvel_after[0], -e * v0, 1.0e-13, label);
        let expected_diss = (1.0 - e * e) * ke0;
        assert_close(
            res.receipt.limit_dissipated_j,
            expected_diss,
            1.0e-13,
            label,
        );
        assert_close(res.receipt.dissipated_j, expected_diss, 1.0e-13, label);
        assert_close(res.receipt.numerical_loss_j, 0.0, 1.0e-13, label);
        assert_close(res.receipt.energy_residual_j, 0.0, 1.0e-14, label);
        assert!(
            !res.receipt.restitution_energy_anomaly,
            "{label}: unexpected anomaly"
        );

        let ports_receipt = res.receipt.to_ports_receipt(1.0e-12, 1.0e-13);
        assert_close(
            ports_receipt.dissipated_j,
            expected_diss,
            1.0e-13,
            "ports receipt",
        );
        if e == 0.0 {
            assert_eq!(
                res.qvel_after[0], 0.0,
                "inelastic stop must arrest to exact 0.0"
            );
            assert_close(
                res.qpos_after[0],
                0.5,
                1.0e-13,
                "arrested right at q_max=0.5",
            );
        }
    }

    // --- 2. Gravity-driven pendulum swinging into q_max = 0.5 with e = 1.0 ---
    let elastic_model = ArticulatedModel::new(vec![Link::new(
        "pend",
        None,
        Se3::identity(),
        JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), Some(limits))
            .unwrap()
            .with_armature(armature)
            .unwrap()
            .with_limit_policy(JointLimitPolicy::unilateral(0.01, 1.0, 0.0).unwrap())
            .unwrap(),
        inertia,
    )])
    .unwrap();
    let mut q = vec![0.0];
    let mut v = vec![4.0];
    let e_init = mechanical_energy(&elastic_model, base, &q, &v, gravity)
        .unwrap()
        .total_stored_j;
    let mut total_impacts = 0usize;
    let mut total_diss = 0.0;
    for _ in 0..800 {
        let r = step_joint_dynamics(
            &elastic_model,
            base,
            &q,
            &v,
            &[0.0],
            &[0.0],
            gravity,
            &ext,
            0.002,
            cfg,
        )
        .unwrap();
        assert!(
            r.qpos_after[0] >= -0.4 - 1.0e-14 && r.qpos_after[0] <= 0.5 + 1.0e-14,
            "elastic pendulum stayed in [-0.4, 0.5], got {}",
            r.qpos_after[0]
        );
        total_impacts += r.receipt.limit_impact_count;
        total_diss += r.receipt.dissipated_j;
        assert_close(
            r.receipt.energy_residual_j,
            0.0,
            1.0e-14,
            "elastic residual",
        );
        q = r.qpos_after;
        v = r.qvel_after;
    }
    assert!(
        total_impacts >= 2,
        "expected bounces off upper and lower stops, got {total_impacts}"
    );
    assert_close(total_diss, 0.0, 1.0e-14, "elastic stop zero dissipation");
    let e_end = mechanical_energy(&elastic_model, base, &q, &v, gravity)
        .unwrap()
        .total_stored_j;
    assert_close(
        e_end,
        e_init,
        2.0e-5,
        "elastic pendulum energy conserved across bounces",
    );

    // --- 3. Gravity-driven pendulum into q_max = 0.5 with e = 0.0 ---
    let inelastic_model = ArticulatedModel::new(vec![Link::new(
        "pend",
        None,
        Se3::identity(),
        JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), Some(limits))
            .unwrap()
            .with_armature(armature)
            .unwrap()
            .with_limit_policy(JointLimitPolicy::unilateral(0.0, 0.0, 0.0).unwrap())
            .unwrap(),
        inertia,
    )])
    .unwrap();
    let mut qi = vec![0.0];
    let mut vi = vec![4.0];
    let ei0 = mechanical_energy(&inelastic_model, base, &qi, &vi, gravity)
        .unwrap()
        .total_stored_j;
    let mut diss_i = 0.0;
    let mut hit_count = 0usize;
    for _ in 0..120 {
        let r = step_joint_dynamics(
            &inelastic_model,
            base,
            &qi,
            &vi,
            &[0.0],
            &[0.0],
            gravity,
            &ext,
            0.002,
            cfg,
        )
        .unwrap();
        assert!(r.qpos_after[0] <= 0.5 + 1.0e-14);
        diss_i += r.receipt.limit_dissipated_j;
        hit_count += r.receipt.limit_impact_count;
        qi = r.qpos_after;
        vi = r.qvel_after;
    }
    assert_eq!(hit_count, 1, "single inelastic hit on q_max");
    let ei1 = mechanical_energy(&inelastic_model, base, &qi, &vi, gravity)
        .unwrap()
        .total_stored_j;
    assert!(
        diss_i > 2.0,
        "substantial KE dissipated at impact: {diss_i}"
    );
    assert_close(
        ei0 - ei1,
        diss_i,
        2.0e-5,
        "inelastic energy drop matches dissipated_j",
    );
    // After arrest at q_max = 0.5, gravity pulls pendulum back downward (no sticky ghost stop).
    assert!(
        vi[0] < 0.0 && qi[0] < 0.5,
        "pendulum detaches cleanly under gravity"
    );

    // --- 4. Direct fixed-config resolve_limit_impacts & margin activation ---
    let rows_margin = collect_active_joint_limits(&elastic_model, &[0.495], &[0.0]).unwrap();
    assert_eq!(rows_margin.len(), 1);
    assert_eq!(rows_margin[0].side, LimitSide::Upper);
    assert_close(rows_margin[0].dist, 0.005, 1.0e-15, "margin dist");
    assert_eq!(rows_margin[0].jacobian_local, [-1.0, 0.0, 0.0]);

    let direct_imp = resolve_limit_impacts(&inelastic_model, base, &[0.5], &[2.5], cfg).unwrap();
    assert_eq!(direct_imp.joint_velocity_after[0], 0.0);
    assert_close(
        direct_imp.dissipated_j,
        0.5 * i_eff * 6.25,
        1.0e-14,
        "exact direct impact KE",
    );
    assert_close(
        direct_imp.energy_residual_j,
        0.0,
        1.0e-15,
        "direct impact residual",
    );
}

/// G1: Compliant unilateral stop cushion (`compliance > 0`, `margin > 0`) settles
/// to exact static equilibrium `pen = F * compliance` with elastic potential energy.
#[test]
fn g1_unilateral_compliant_stop_static_equilibrium() {
    let limits = JointLimits::new(-1.0, 0.5, 100.0, 100.0).unwrap();
    let comp = 0.01;
    let margin = 0.05;
    let push_torque = 4.0;
    let joint = JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), Some(limits))
        .unwrap()
        .with_armature(0.2)
        .unwrap()
        .with_damping(8.0)
        .unwrap()
        .with_limit_policy(JointLimitPolicy::unilateral(margin, 0.0, comp).unwrap())
        .unwrap();
    let model = ArticulatedModel::new(vec![Link::new(
        "rotor",
        None,
        Se3::identity(),
        joint,
        diag_inertia(1.0, Vec3::new(0.0, 0.0, 0.0), [0.2, 0.2, 0.3]),
    )])
    .unwrap();
    let base = BaseState::stationary(Se3::identity());
    let zero_g = Vec3::new(0.0, 0.0, 0.0);
    let ext = [Wrench::default()];
    let cfg = JointDynamicsSolverConfig::default();

    let mut q = vec![0.45];
    let mut v = vec![0.0];
    for _ in 0..1500 {
        let r = step_joint_dynamics(
            &model,
            base,
            &q,
            &v,
            &[push_torque],
            &[0.0],
            zero_g,
            &ext,
            0.002,
            cfg,
        )
        .unwrap();
        q = r.qpos_after;
        v = r.qvel_after;
    }
    let pen = margin - (0.5 - q[0]);
    assert_close(
        pen,
        push_torque * comp,
        1.0e-9,
        "compliant stop equilibrium penetration",
    );
    assert_close(v[0], 0.0, 1.0e-9, "compliant stop settled");

    let snap = mechanical_energy(&model, base, &q, &v, zero_g).unwrap();
    assert_close(
        snap.limit_elastic_potential_j,
        0.5 * pen * pen / comp,
        1.0e-12,
        "compliant stop stored elastic energy",
    );
    // Acceleration-level solve also reports exact equilibrium qacc == 0 at pen = F * comp.
    let fwd = forward_dynamics_with_joint_dynamics(
        &model,
        base,
        &[0.5 - margin + push_torque * comp],
        &[0.0],
        &[push_torque],
        &[0.0],
        zero_g,
        &ext,
        cfg,
    )
    .unwrap();
    assert_close(
        fwd.generalized_acceleration[0],
        0.0,
        1.0e-13,
        "compliant equilibrium qacc",
    );
    assert_close(
        fwd.limit_forces[0],
        -push_torque,
        1.0e-13,
        "compliant limit restoring force",
    );
}

/// G1: `Ball` joint cone limit (`dist = theta_max - ||axisAngle||`, `J = -axisAngle_hat`):
/// verifies Jacobian, `jdot_qvel`, antipodal invariance `q -> -q`, elastic bounce (`e = 1`),
/// oblique inelastic arrest (`e = 0`) preserving tangential spin & logging exact radial KE,
/// and strict `||axisAngle|| <= theta_max` during cone-rim orbiting.
#[test]
fn g1_ball_cone_limit_jacobian_bounce_arrest_and_orbit() {
    let theta_max = 0.5;
    let inertia = diag_inertia(1.0, Vec3::new(0.0, 0.0, 0.0), [0.2, 0.2, 0.2]);
    let armature = 0.05; // I_eff = 0.25 isotropic
    let i_eff = 0.25;
    let base = BaseState::stationary(Se3::identity());
    let zero_g = Vec3::new(0.0, 0.0, 0.0);
    let ext = [Wrench::default()];
    let cfg = JointDynamicsSolverConfig::default();

    let elastic_ball = ArticulatedModel::new(vec![Link::new(
        "ball",
        None,
        Se3::identity(),
        JointModel::ball()
            .with_armature(armature)
            .unwrap()
            .with_ball_cone_limit(theta_max)
            .unwrap()
            .with_limit_policy(JointLimitPolicy::unilateral(0.05, 1.0, 0.0).unwrap())
            .unwrap(),
        inertia,
    )])
    .unwrap();

    // Check active row geometry and antipodal double-cover invariance q <-> -q.
    let q_pos = quat_from_rotvec(0.3, -0.32, 0.2); // norm ~ 0.48208 > 0.45
    let q_neg = [-q_pos[0], -q_pos[1], -q_pos[2], -q_pos[3]];
    let w = [0.8, -0.5, 1.3];
    let rows_p = collect_active_joint_limits(&elastic_ball, &q_pos, &w).unwrap();
    let rows_n = collect_active_joint_limits(&elastic_ball, &q_neg, &w).unwrap();
    assert_eq!(rows_p.len(), 1);
    assert_eq!(rows_p[0].side, LimitSide::BallCone);
    assert_close(rows_p[0].dist, rows_n[0].dist, 1.0e-14, "antipodal dist");
    for k in 0..3 {
        assert_close(
            rows_p[0].jacobian_local[k],
            rows_n[0].jacobian_local[k],
            1.0e-14,
            "antipodal Jacobian",
        );
    }
    assert_close(
        rows_p[0].jdot_qvel,
        rows_n[0].jdot_qvel,
        1.0e-13,
        "antipodal jdot_qvel",
    );

    // Verify Jacobian and jdot_qvel against central finite difference on SO(3).
    let dist_at = |t: f64| -> f64 {
        let q0 = So3::try_from_quat(Quat {
            w: q_pos[0],
            x: q_pos[1],
            y: q_pos[2],
            z: q_pos[3],
        })
        .unwrap();
        let dq = So3::exp(So3Tangent::new(Vec3::new(w[0] * t, w[1] * t, w[2] * t))).unwrap();
        let qt = q0.compose(dq).unwrap();
        theta_max - qt.log().angular.norm()
    };
    let e1 = 1.0e-7;
    let dd_fd = (dist_at(e1) - dist_at(-e1)) / (2.0 * e1);
    assert_close(rows_p[0].velocity(&w), dd_fd, 1.0e-8, "Ball cone J*w vs FD");
    let e2 = 1.0e-5;
    let d2d_fd = (dist_at(e2) - 2.0 * dist_at(0.0) + dist_at(-e2)) / (e2 * e2);
    assert_close(
        rows_p[0].jdot_qvel,
        d2d_fd,
        1.0e-5,
        "Ball cone jdot*w vs FD",
    );

    // Elastic oblique impact into cone: KE conserved, angle <= theta_max.
    let mut qe = quat_from_rotvec(0.4, 0.0, 0.0).to_vec();
    let mut ve = vec![1.5, 2.0, 0.0];
    let ke0 = 0.5 * i_eff * (1.5 * 1.5 + 2.0 * 2.0);
    let mut impacts_e = 0usize;
    for _ in 0..80 {
        let r = step_joint_dynamics(
            &elastic_ball,
            base,
            &qe,
            &ve,
            &[0.0; 3],
            &[0.0; 3],
            zero_g,
            &ext,
            0.002,
            cfg,
        )
        .unwrap();
        let ang = ball_angle(&r.qpos_after);
        assert!(
            ang <= theta_max + 1.0e-13,
            "elastic Ball cone exceeded: {ang}"
        );
        assert_close(
            r.receipt.dissipated_j,
            0.0,
            1.0e-14,
            "elastic Ball zero dissipation",
        );
        impacts_e += r.receipt.limit_impact_count;
        qe = r.qpos_after;
        ve = r.qvel_after;
    }
    assert!(impacts_e >= 1, "expected elastic Ball cone bounce");
    let ke_after = mechanical_energy(&elastic_ball, base, &qe, &ve, zero_g)
        .unwrap()
        .total_kinetic_j;
    assert_close(ke_after, ke0, 1.0e-12, "elastic Ball KE conserved");

    // Inelastic oblique impact at cone boundary with anisotropic inertia.
    let aniso_inertia = diag_inertia(1.2, Vec3::new(0.0, 0.0, 0.0), [0.15, 0.22, 0.28]);
    let inelastic_ball = ArticulatedModel::new(vec![Link::new(
        "ball",
        None,
        Se3::identity(),
        JointModel::ball()
            .with_armature(armature)
            .unwrap()
            .with_ball_cone_limit(theta_max)
            .unwrap()
            .with_limit_policy(JointLimitPolicy::unilateral(0.0, 0.0, 0.0).unwrap())
            .unwrap(),
        aniso_inertia,
    )])
    .unwrap();
    let q_rim = quat_from_rotvec(0.3, 0.4, 0.0); // norm == 0.5 exactly
    let v_oblique = [1.8, 1.1, -0.9];
    let imp = resolve_limit_impacts(&inelastic_ball, base, &q_rim, &v_oblique, cfg).unwrap();
    let v_n_post = imp.active_limits[0].velocity(&imp.joint_velocity_after);
    assert_close(
        v_n_post,
        0.0,
        1.0e-13,
        "anisotropic Ball radial velocity arrested",
    );
    assert_close(
        imp.kinetic_before_j - imp.kinetic_after_j,
        imp.dissipated_j,
        1.0e-14,
        "anisotropic Ball exact KE -> dissipated_j",
    );

    // Multi-step cone-rim orbiting stays strictly within ||axisAngle|| <= theta_max.
    let mut qo = q_rim.to_vec();
    let mut vo = imp.joint_velocity_after;
    for _ in 0..100 {
        let r = step_joint_dynamics(
            &inelastic_ball,
            base,
            &qo,
            &vo,
            &[0.0; 3],
            &[0.0; 3],
            zero_g,
            &ext,
            0.002,
            cfg,
        )
        .unwrap();
        let ang = ball_angle(&r.qpos_after);
        assert!(
            ang <= theta_max + 1.0e-15,
            "orbiting Ball cone exceeded: {ang}"
        );
        qo = r.qpos_after;
        vo = r.qvel_after;
    }
}

/// G0: `JointLimitPolicy::Refuse` retains existing `JointLimitViolation` refusal
/// on both scalar joints and `Ball` cone limits (including during stepping).
#[test]
fn g0_refuse_limit_policy_preserves_legacy_refusal() {
    let limits = JointLimits::new(-0.5, 0.5, 20.0, 20.0).unwrap();
    let scalar_model = ArticulatedModel::new(vec![Link::new(
        "hinge",
        None,
        Se3::identity(),
        JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), Some(limits)).unwrap(),
        diag_inertia(1.0, Vec3::new(0.0, 0.0, 0.0), [0.1, 0.1, 0.1]),
    )])
    .unwrap();
    assert_eq!(
        scalar_model.links()[0].joint().dynamics().limit_policy(),
        JointLimitPolicy::Refuse
    );
    let base = BaseState::stationary(Se3::identity());
    let zero_g = Vec3::new(0.0, 0.0, 0.0);
    let ext = [Wrench::default()];
    let cfg = JointDynamicsSolverConfig::default();

    assert!(matches!(
        forward_kinematics(&scalar_model, base, &[0.51], &[0.0]),
        Err(ArticulatedError::JointLimitViolation { link: 0, .. })
    ));
    assert!(matches!(
        step_joint_dynamics(
            &scalar_model,
            base,
            &[0.48],
            &[5.0],
            &[0.0],
            &[0.0],
            zero_g,
            &ext,
            0.01,
            cfg
        ),
        Err(ArticulatedError::JointLimitViolation { link: 0, .. })
    ));

    let ball_model = ArticulatedModel::new(vec![Link::new(
        "ball",
        None,
        Se3::identity(),
        JointModel::ball().with_ball_cone_limit(0.5).unwrap(),
        diag_inertia(1.0, Vec3::new(0.0, 0.0, 0.0), [0.1, 0.1, 0.1]),
    )])
    .unwrap();
    let q_out = quat_from_rotvec(0.6, 0.0, 0.0);
    assert!(matches!(
        forward_kinematics(&ball_model, base, &q_out, &[0.0; 3]),
        Err(ArticulatedError::JointLimitViolation { link: 0, .. })
    ));
}

/// G1: Dry bearing `frictionloss`:
/// - `|tau| = 0.9 * tau_loss` stays at exact bitwise `qdot == 0.0` (zero creep over 500 steps),
/// - `|tau| = 1.5 * tau_loss` accelerates at exact `(tau - sign(tau) * tau_loss) / (I + armature)`,
/// - sliding joint under zero torque arrests cleanly at exact `qdot == 0.0` with total
///   `frictionloss_dissipated_j == initial KE`, and
/// - coupled 2-link arm holds proximal joint static while distal joint slides.
#[test]
fn g1_dry_frictionloss_zero_creep_breakaway_arrest_and_coupled_chain() {
    let tau_loss = 2.4;
    let i_body = 0.3;
    let armature = 0.5;
    let i_eff = i_body + armature; // 0.8
    let joint = JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None)
        .unwrap()
        .with_armature(armature)
        .unwrap()
        .with_frictionloss(tau_loss)
        .unwrap();
    let model = ArticulatedModel::new(vec![Link::new(
        "bearing",
        None,
        Se3::identity(),
        joint,
        diag_inertia(1.0, Vec3::new(0.0, 0.0, 0.0), [0.2, 0.2, i_body]),
    )])
    .unwrap();
    assert_eq!(collect_frictionloss_rows(&model).len(), 1);

    let base = BaseState::stationary(Se3::identity());
    let zero_g = Vec3::new(0.0, 0.0, 0.0);
    let ext = [Wrench::default()];
    let cfg = JointDynamicsSolverConfig::default();

    // 1. Static holding at ±0.9 * tau_loss: exact bitwise zero creep!
    for sign in [1.0, -1.0] {
        let tau = sign * 0.9 * tau_loss;
        let fwd = forward_dynamics_with_joint_dynamics(
            &model,
            base,
            &[0.123],
            &[0.0],
            &[tau],
            &[0.0],
            zero_g,
            &ext,
            cfg,
        )
        .unwrap();
        assert_eq!(
            fwd.generalized_acceleration[0], 0.0,
            "exact zero qacc while sticking"
        );
        assert!(fwd.friction_sticking[0]);
        assert_close(
            fwd.frictionloss_forces[0],
            -tau,
            1.0e-14,
            "static holding force",
        );

        let mut q = vec![0.123];
        let mut v = vec![0.0];
        for _ in 0..500 {
            let r = step_joint_dynamics(
                &model,
                base,
                &q,
                &v,
                &[tau],
                &[0.0],
                zero_g,
                &ext,
                0.005,
                cfg,
            )
            .unwrap();
            assert_eq!(r.qvel_after[0], 0.0, "zero creep qdot == 0.0 bitwise");
            assert_eq!(r.qpos_after[0], 0.123, "zero creep qpos unchanged bitwise");
            assert_eq!(r.receipt.frictionloss_dissipated_j, 0.0);
            assert_eq!(r.receipt.source_j, 0.0);
            q = r.qpos_after;
            v = r.qvel_after;
        }
    }

    // 2. Breakaway at ±1.5 * tau_loss: exact (tau - sign * tau_loss) / (I + armature).
    for sign in [1.0, -1.0] {
        let tau = sign * 1.5 * tau_loss;
        let expected_acc = (tau - sign * tau_loss) / i_eff;
        let fwd = forward_dynamics_with_joint_dynamics(
            &model,
            base,
            &[0.0],
            &[0.0],
            &[tau],
            &[0.0],
            zero_g,
            &ext,
            cfg,
        )
        .unwrap();
        assert!(!fwd.friction_sticking[0]);
        assert_close(
            fwd.generalized_acceleration[0],
            expected_acc,
            1.0e-14,
            "breakaway qacc",
        );
        assert_close(
            fwd.frictionloss_forces[0],
            -sign * tau_loss,
            1.0e-14,
            "kinetic friction",
        );

        let dt = 0.01;
        let step = step_joint_dynamics(
            &model,
            base,
            &[0.0],
            &[0.0],
            &[tau],
            &[0.0],
            zero_g,
            &ext,
            dt,
            cfg,
        )
        .unwrap();
        assert_close(
            step.qvel_after[0],
            expected_acc * dt,
            1.0e-14,
            "breakaway velocity",
        );
        assert_close(
            step.qpos_after[0],
            0.5 * expected_acc * dt * dt,
            1.0e-14,
            "breakaway displacement",
        );
        let dq = step.qpos_after[0];
        assert_close(
            step.receipt.actuator_source_j,
            tau * dq,
            1.0e-14,
            "actuator work",
        );
        assert_close(
            step.receipt.frictionloss_dissipated_j,
            tau_loss * dq.abs(),
            1.0e-14,
            "frictionloss dissipation",
        );
        assert_close(
            step.receipt.numerical_loss_j,
            0.0,
            1.0e-14,
            "exact first-law closure",
        );
        assert_close(step.receipt.energy_residual_j, 0.0, 1.0e-15, "dd residual");
    }

    // 3. Free sliding deceleration to exact arrest qdot == 0.0.
    let v_init = 1.8;
    let ke_init = 0.5 * i_eff * v_init * v_init;
    let mut q = vec![0.0];
    let mut v = vec![v_init];
    let mut total_fric_diss = 0.0;
    for _ in 0..100 {
        let r = step_joint_dynamics(
            &model,
            base,
            &q,
            &v,
            &[0.0],
            &[0.0],
            zero_g,
            &ext,
            0.01,
            cfg,
        )
        .unwrap();
        total_fric_diss += r.receipt.frictionloss_dissipated_j;
        q = r.qpos_after;
        v = r.qvel_after;
    }
    assert_eq!(v[0], 0.0, "sliding joint arrests cleanly to exact 0.0");
    assert_close(
        total_fric_diss,
        ke_init,
        1.0e-13,
        "all initial KE dissipated into frictionloss",
    );

    // 4. Coupled 2-link arm: distal slides while proximal holds static against coupling torque.
    let two_link = ArticulatedModel::new(vec![
        Link::new(
            "shoulder",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None)
                .unwrap()
                .with_armature(0.2)
                .unwrap()
                .with_frictionloss(5.0)
                .unwrap(),
            diag_inertia(1.0, Vec3::new(0.5, 0.0, 0.0), [0.08, 0.08, 0.10]),
        ),
        Link::new(
            "elbow",
            Some(0),
            Se3::from_parts(So3::identity(), Vec3::new(1.0, 0.0, 0.0)).unwrap(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None)
                .unwrap()
                .with_armature(0.1)
                .unwrap()
                .with_frictionloss(1.0)
                .unwrap(),
            diag_inertia(1.0, Vec3::new(0.5, 0.0, 0.0), [0.08, 0.08, 0.10]),
        ),
    ])
    .unwrap();
    let ext2 = [Wrench::default(); 2];
    let fwd2 = forward_dynamics_with_joint_dynamics(
        &two_link,
        base,
        &[0.0, 0.0],
        &[0.0, 0.0],
        &[0.0, 3.0],
        &[0.0, 0.0],
        zero_g,
        &ext2,
        cfg,
    )
    .unwrap();
    // M11 = 0.10 + 0.25 + 0.10 = 0.45, M01 = 0.10 + 0.75 = 0.85
    let qdd1_expected = 2.0 / 0.45;
    let f0_expected = 0.85 * qdd1_expected;
    assert_eq!(
        fwd2.generalized_acceleration[0], 0.0,
        "shoulder stays locked"
    );
    assert!(fwd2.friction_sticking[0]);
    assert!(!fwd2.friction_sticking[1]);
    assert_close(
        fwd2.generalized_acceleration[1],
        qdd1_expected,
        1.0e-12,
        "elbow accel",
    );
    assert_close(
        fwd2.frictionloss_forces[0],
        f0_expected,
        1.0e-12,
        "shoulder holding torque",
    );
    assert_close(
        fwd2.frictionloss_forces[1],
        -1.0,
        1.0e-12,
        "elbow sliding friction",
    );
}

/// G0: Gravity compensation pre-clamp check (`act_gravcomp = true` vs `false`):
/// - Arm requiring `15 N*m` holding torque with `10 N*m` motor limit clamps at `10 N*m`
///   when `act_gravcomp = true` (sags physically at `-5 / I_eff`),
/// - When `act_gravcomp = false`, passive counterweight routes to `qfrc_passive`
///   (not clamped by motor budget) and holds exact equilibrium `qacc == 0`,
/// - Pre-clamp headroom summation & opposing command relief work as in MuJoCo,
/// - `gravcomp` work is booked into `receipt.gravcomp_source_j` & `receipt.source_j`, and
/// - Multi-link backward wrench projection propagates distal `body_gravcomp` to proximal joints.
#[test]
fn g0_gravcomp_pre_clamp_headroom_and_source_ledger() {
    let mass = 1.5;
    let length = 1.0;
    let gravity = Vec3::new(0.0, -10.0, 0.0); // tau_hold = 1.5 * 10.0 * 1.0 = 15.0 N*m
    let inertia = diag_inertia(mass, Vec3::new(length, 0.0, 0.0), [0.15, 0.15, 0.20]);
    let armature = 0.3; // I_eff = 0.20 + 1.5 + 0.3 = 2.0 kg*m^2
    let i_eff = 2.0;
    let limits_10 = JointLimits::new(-PI, PI, 100.0, 10.0).unwrap();
    let base = BaseState::stationary(Se3::identity());
    let ext = [Wrench::default()];
    let cfg = JointDynamicsSolverConfig::default();

    // 1. act_gravcomp = true, motor limit = 10 N*m < 15 N*m required -> clamps & sags!
    let act_model = ArticulatedModel::new(vec![
        Link::new(
            "arm",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), Some(limits_10))
                .unwrap()
                .with_armature(armature)
                .unwrap()
                .with_act_gravcomp(true),
            inertia,
        )
        .with_gravcomp(1.0)
        .unwrap(),
    ])
    .unwrap();

    let gc_raw = evaluate_gravcomp(&act_model, base, &[0.0], gravity).unwrap();
    assert_close(gc_raw[0], 15.0, 1.0e-14, "raw holding torque = 15 N*m");

    let routed =
        route_actuation_and_passive(&act_model, base, &[0.0], &[0.0], &[0.0], &[0.0], gravity)
            .unwrap();
    assert_close(
        routed.qfrc_actuator_unclamped[0],
        15.0,
        1.0e-14,
        "unclamped = 15 N*m",
    );
    assert_close(routed.qfrc_actuator[0], 10.0, 1.0e-14, "clamped at 10 N*m");
    assert_close(
        routed.qfrc_passive_gravcomp[0],
        0.0,
        1.0e-15,
        "not duplicated in passive",
    );
    assert!(routed.actuator_saturated[0], "motor must report saturation");

    let fwd_sag = forward_dynamics_with_joint_dynamics(
        &act_model,
        base,
        &[0.0],
        &[0.0],
        &[0.0],
        &[0.0],
        gravity,
        &ext,
        cfg,
    )
    .unwrap();
    assert_close(
        fwd_sag.generalized_acceleration[0],
        (10.0 - 15.0) / i_eff,
        1.0e-14,
        "arm sags at -5 / I_eff",
    );

    // Step forward: arm physically sags downward and closes first-law energy ledger.
    let mut q = vec![0.0];
    let mut v = vec![0.0];
    let mut total_src = 0.0;
    let mut total_gc_src = 0.0;
    let e0 = mechanical_energy(&act_model, base, &q, &v, gravity)
        .unwrap()
        .total_stored_j;
    for _ in 0..50 {
        let r = step_joint_dynamics(
            &act_model,
            base,
            &q,
            &v,
            &[0.0],
            &[0.0],
            gravity,
            &ext,
            0.002,
            cfg,
        )
        .unwrap();
        assert!(r.receipt.any_actuator_saturated);
        assert_close(r.receipt.energy_residual_j, 0.0, 1.0e-14, "sag residual");
        total_src += r.receipt.source_j;
        total_gc_src += r.receipt.gravcomp_source_j;
        q = r.qpos_after;
        v = r.qvel_after;
    }
    assert!(
        q[0] < -0.01 && v[0] < -0.2,
        "arm physically sagged: q={}, v={}",
        q[0],
        v[0]
    );
    assert!(
        total_gc_src < 0.0,
        "holding torque opposes sag (negative regenerative source work)"
    );
    assert_close(
        total_src,
        total_gc_src,
        1.0e-14,
        "all source work from gravcomp",
    );
    let e1 = mechanical_energy(&act_model, base, &q, &v, gravity)
        .unwrap()
        .total_stored_j;
    assert_close(
        e1 - e0,
        total_src,
        1.0e-5,
        "first-law closure under saturated act_gravcomp",
    );

    // Opposing command (-5 N*m) relieves pre-clamp sum: -5 + 15 = 10 N*m (not saturated).
    let relieved =
        route_actuation_and_passive(&act_model, base, &[0.0], &[0.0], &[-5.0], &[0.0], gravity)
            .unwrap();
    assert!(!relieved.actuator_saturated[0]);
    assert_close(
        relieved.qfrc_actuator[0],
        10.0,
        1.0e-14,
        "opposing command relief",
    );

    // 2. act_gravcomp = false -> passive counterweight NOT clamped by 10 N*m motor limit.
    let passive_model = ArticulatedModel::new(vec![
        Link::new(
            "arm",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), Some(limits_10))
                .unwrap()
                .with_armature(armature)
                .unwrap()
                .with_act_gravcomp(false),
            inertia,
        )
        .with_gravcomp(1.0)
        .unwrap(),
    ])
    .unwrap();
    let fwd_hold = forward_dynamics_with_joint_dynamics(
        &passive_model,
        base,
        &[0.0],
        &[0.0],
        &[0.0],
        &[0.0],
        gravity,
        &ext,
        cfg,
    )
    .unwrap();
    assert!(!fwd_hold.routed_forces.actuator_saturated[0]);
    assert_close(
        fwd_hold.routed_forces.qfrc_passive_gravcomp[0],
        15.0,
        1.0e-14,
        "passive gc",
    );
    assert_close(
        fwd_hold.generalized_acceleration[0],
        0.0,
        1.0e-14,
        "holds equilibrium",
    );

    // 3. Lifting with sufficient headroom (25 N*m limit, cmd = +3 N*m): positive gravcomp_source_j!
    let limits_25 = JointLimits::new(-PI, PI, 100.0, 25.0).unwrap();
    let lift_model = ArticulatedModel::new(vec![
        Link::new(
            "arm",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), Some(limits_25))
                .unwrap()
                .with_armature(armature)
                .unwrap()
                .with_act_gravcomp(true),
            inertia,
        )
        .with_gravcomp(1.0)
        .unwrap(),
    ])
    .unwrap();
    // Positive headroom clamping check on 20 N*m limit (8 + 15 = 23 -> 20).
    let limits_20 = JointLimits::new(-PI, PI, 100.0, 20.0).unwrap();
    let headroom_model = ArticulatedModel::new(vec![
        Link::new(
            "arm",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), Some(limits_20))
                .unwrap()
                .with_act_gravcomp(true),
            inertia,
        )
        .with_gravcomp(1.0)
        .unwrap(),
    ])
    .unwrap();
    let r_head = route_actuation_and_passive(
        &headroom_model,
        base,
        &[0.0],
        &[0.0],
        &[8.0],
        &[0.0],
        gravity,
    )
    .unwrap();
    assert!(r_head.actuator_saturated[0]);
    assert_close(
        r_head.qfrc_actuator[0],
        20.0,
        1.0e-14,
        "8 + 15 clamps to 20 N*m",
    );

    let mut ql = vec![0.0];
    let mut vl = vec![0.0];
    let mut gc_work = 0.0;
    let mut act_work = 0.0;
    let snap0 = mechanical_energy(&lift_model, base, &ql, &vl, gravity).unwrap();
    for _ in 0..60 {
        let r = step_joint_dynamics(
            &lift_model,
            base,
            &ql,
            &vl,
            &[3.0],
            &[0.0],
            gravity,
            &ext,
            0.002,
            cfg,
        )
        .unwrap();
        assert!(!r.receipt.any_actuator_saturated);
        gc_work += r.receipt.gravcomp_source_j;
        act_work += r.receipt.actuator_source_j;
        ql = r.qpos_after;
        vl = r.qvel_after;
    }
    let snap1 = mechanical_energy(&lift_model, base, &ql, &vl, gravity).unwrap();
    assert!(gc_work > 0.0 && act_work > 0.0);
    assert_close(
        gc_work,
        snap1.gravity_potential_j - snap0.gravity_potential_j,
        1.0e-5,
        "gravcomp work equals dU_grav",
    );
    assert_close(
        act_work,
        snap1.total_kinetic_j - snap0.total_kinetic_j,
        1.0e-12,
        "commanded actuator work equals dT",
    );

    // 4. Two-link backward wrench projection for per-body gravcomp.
    let two_link = ArticulatedModel::new(vec![
        Link::new(
            "l0",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
            diag_inertia(1.5, Vec3::new(0.4, 0.0, 0.0), [0.1, 0.1, 0.12]),
        )
        .with_gravcomp(1.0)
        .unwrap(),
        Link::new(
            "l1",
            Some(0),
            Se3::from_parts(So3::identity(), Vec3::new(1.0, 0.0, 0.0)).unwrap(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
            diag_inertia(0.8, Vec3::new(0.3, 0.0, 0.0), [0.05, 0.05, 0.06]),
        )
        .with_gravcomp(0.5)
        .unwrap(),
    ])
    .unwrap();
    let gc2 = evaluate_gravcomp(&two_link, base, &[0.0, 0.0], gravity).unwrap();
    // l0: 1.5 * 1.0 * 10 * 0.4 = 6.0; l1: 0.8 * 0.5 * 10 = 4.0 at x=1.3 -> tau0 += 5.2, tau1 = 1.2
    assert_close(gc2[0], 11.2, 1.0e-14, "proximal propagated gravcomp");
    assert_close(gc2[1], 1.2, 1.0e-14, "distal gravcomp");
}

/// G1: Passive scalar spring, `Ball` quaternion spring (`qpos_spring`, antipodal invariance,
/// exact gradient `-k * log(q_ref^-1 * q)`), `Free` spring, and odd-polynomial damping `[d1, d2]`.
#[test]
fn g1_passive_springs_quaternion_ref_and_odd_poly_damping() {
    let q_ref_arr = quat_from_rotvec(0.4, -0.3, 0.6);
    let q_ref = Quat {
        w: q_ref_arr[0],
        x: q_ref_arr[1],
        y: q_ref_arr[2],
        z: q_ref_arr[3],
    };
    let q_ref_neg = Quat {
        w: -q_ref.w,
        x: -q_ref.x,
        y: -q_ref.y,
        z: -q_ref.z,
    };
    let k_ball = 12.5;
    let ball_model = ArticulatedModel::new(vec![Link::new(
        "ball",
        None,
        Se3::identity(),
        JointModel::ball()
            .with_stiffness(k_ball)
            .unwrap()
            .with_spring_ref_quat(q_ref)
            .unwrap(),
        diag_inertia(1.0, Vec3::new(0.0, 0.0, 0.0), [0.2, 0.2, 0.2]),
    )])
    .unwrap();
    let ball_model_neg = ArticulatedModel::new(vec![Link::new(
        "ball",
        None,
        Se3::identity(),
        JointModel::ball()
            .with_stiffness(k_ball)
            .unwrap()
            .with_spring_ref_quat(q_ref_neg)
            .unwrap(),
        diag_inertia(1.0, Vec3::new(0.0, 0.0, 0.0), [0.2, 0.2, 0.2]),
    )])
    .unwrap();
    assert_eq!(ball_model.qpos_spring(), ball_model_neg.qpos_spring());

    let base = BaseState::stationary(Se3::identity());
    let zero_g = Vec3::new(0.0, 0.0, 0.0);

    // At rest orientation, torque and spring potential are zero.
    let at_rest =
        evaluate_passive_forces(&ball_model, base, &q_ref_arr, &[0.0; 3], zero_g).unwrap();
    for c in at_rest.qfrc_spring {
        assert_close(c, 0.0, 1.0e-14, "zero Ball spring torque at q_ref");
    }
    assert_close(
        at_rest.spring_potential_j,
        0.0,
        1.0e-15,
        "zero Ball spring PE at q_ref",
    );

    // At finite displaced orientation, torque matches -dU/dtheta_body via central FD & antipodal.
    let q_disp = quat_from_rotvec(-0.2, 0.7, -0.5);
    let q_disp_neg = [-q_disp[0], -q_disp[1], -q_disp[2], -q_disp[3]];
    let pf_pos = evaluate_passive_forces(&ball_model, base, &q_disp, &[0.0; 3], zero_g).unwrap();
    let pf_neg =
        evaluate_passive_forces(&ball_model_neg, base, &q_disp_neg, &[0.0; 3], zero_g).unwrap();
    assert_close(
        pf_pos.spring_potential_j,
        pf_neg.spring_potential_j,
        1.0e-14,
        "antipodal PE",
    );
    let eps = 1.0e-7;
    let r_disp = So3::try_from_quat(Quat {
        w: q_disp[0],
        x: q_disp[1],
        y: q_disp[2],
        z: q_disp[3],
    })
    .unwrap();
    for axis in 0..3 {
        assert_close(
            pf_pos.qfrc_spring[axis],
            pf_neg.qfrc_spring[axis],
            1.0e-13,
            "antipodal tau",
        );
        let mut e = [0.0; 3];
        e[axis] = eps;
        let qp = *r_disp
            .compose(So3::exp(So3Tangent::new(Vec3::new(e[0], e[1], e[2]))).unwrap())
            .unwrap()
            .as_quat();
        let qm = *r_disp
            .compose(So3::exp(So3Tangent::new(Vec3::new(-e[0], -e[1], -e[2]))).unwrap())
            .unwrap()
            .as_quat();
        let up = evaluate_passive_forces(
            &ball_model,
            base,
            &[qp.w, qp.x, qp.y, qp.z],
            &[0.0; 3],
            zero_g,
        )
        .unwrap()
        .spring_potential_j;
        let um = evaluate_passive_forces(
            &ball_model,
            base,
            &[qm.w, qm.x, qm.y, qm.z],
            &[0.0; 3],
            zero_g,
        )
        .unwrap()
        .spring_potential_j;
        let tau_fd = -(up - um) / (2.0 * eps);
        assert_close(
            pf_pos.qfrc_spring[axis],
            tau_fd,
            1.0e-7,
            "Ball spring gradient vs FD",
        );
    }

    // Odd-polynomial damping symmetry, exact derivative, and dissipative step closure.
    let d0 = 0.8;
    let dpoly = [0.4, 0.15];
    for v_val in [0.0, 0.3, 1.7, 3.2] {
        let f_pos = -v_val * odd_poly_damping_coeff(d0, dpoly, v_val);
        let f_neg = -(-v_val) * odd_poly_damping_coeff(d0, dpoly, -v_val);
        assert_close(f_pos, -f_neg, 1.0e-14, "odd damping symmetry");
        if v_val > 0.0 {
            let h = 1.0e-7;
            let g_p = (v_val + h) * odd_poly_damping_coeff(d0, dpoly, v_val + h);
            let g_m = (v_val - h) * odd_poly_damping_coeff(d0, dpoly, v_val - h);
            assert_close(
                odd_poly_damping_derivative(d0, dpoly, v_val),
                (g_p - g_m) / (2.0 * h),
                1.0e-7,
                "odd_poly_damping_derivative vs FD",
            );
        }
    }

    let osc_model = ArticulatedModel::new(vec![Link::new(
        "osc",
        None,
        Se3::identity(),
        JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None)
            .unwrap()
            .with_armature(0.4)
            .unwrap()
            .with_stiffness(6.0)
            .unwrap()
            .with_spring_ref(0.25)
            .unwrap()
            .with_damping(d0)
            .unwrap()
            .with_damping_poly(dpoly)
            .unwrap(),
        diag_inertia(1.0, Vec3::new(0.0, 0.0, 0.0), [0.1, 0.1, 0.1]),
    )])
    .unwrap();
    assert_eq!(osc_model.qpos_spring(), vec![0.25]);
    let mut q = vec![1.05];
    let mut v = vec![-1.2];
    let e_start = mechanical_energy(&osc_model, base, &q, &v, zero_g)
        .unwrap()
        .total_stored_j;
    let mut total_damp_diss = 0.0;
    let ext = [Wrench::default()];
    let cfg = JointDynamicsSolverConfig::default();
    for _ in 0..400 {
        let r = step_joint_dynamics(
            &osc_model,
            base,
            &q,
            &v,
            &[0.0],
            &[0.0],
            zero_g,
            &ext,
            0.002,
            cfg,
        )
        .unwrap();
        assert!(r.receipt.damper_dissipated_j >= 0.0);
        assert_close(
            r.receipt.energy_residual_j,
            0.0,
            1.0e-14,
            "damped osc residual",
        );
        total_damp_diss += r.receipt.damper_dissipated_j;
        q = r.qpos_after;
        v = r.qvel_after;
    }
    let e_stop = mechanical_energy(&osc_model, base, &q, &v, zero_g)
        .unwrap()
        .total_stored_j;
    assert!(
        total_damp_diss > 1.0,
        "damper dissipated significant energy"
    );
    assert_close(
        e_start - e_stop,
        total_damp_diss,
        5.0e-4,
        "damped osc first-law closure",
    );

    // Free joint spring rest layout (`qpos_spring`).
    let t_ref = Vec3::new(1.0, -2.0, 3.0);
    let free_model = ArticulatedModel::new(vec![Link::new(
        "free",
        None,
        Se3::identity(),
        JointModel::free()
            .with_stiffness(4.0)
            .unwrap()
            .with_spring_ref_translation(t_ref)
            .unwrap()
            .with_spring_ref_quat(q_ref)
            .unwrap(),
        diag_inertia(1.0, Vec3::new(0.0, 0.0, 0.0), [0.2, 0.2, 0.2]),
    )])
    .unwrap();
    let qs = free_model.qpos_spring();
    assert_eq!(qs.len(), 7);
    assert_eq!(&qs[0..3], &[1.0, -2.0, 3.0]);
    assert_close(qs[3], q_ref.w, 1.0e-15, "free spring quat w");
    let pf_free = evaluate_passive_forces(&free_model, base, &qs, &[0.0; 6], zero_g).unwrap();
    assert_close(
        pf_free.spring_potential_j,
        0.0,
        1.0e-15,
        "free spring PE at rest",
    );
}

/// G0: Strict refusal of negative, out-of-range, non-finite, overflowing, and
/// joint-kind-mismatched dynamics parameters, plus invalid step durations & solver configs.
#[test]
fn g0_refuses_negative_nonfinite_and_invalid_joint_dynamics() {
    let rev = JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap();
    let ball = JointModel::ball();
    let inertia = diag_inertia(1.0, Vec3::new(0.0, 0.0, 0.0), [0.1, 0.1, 0.1]);

    // Negative scalars
    assert!(matches!(
        rev.with_armature(-0.01),
        Err(ArticulatedError::InvalidJointDynamics { .. })
    ));
    assert!(matches!(
        rev.with_actuator_armature(-1.0e-5, 50.0),
        Err(ArticulatedError::InvalidJointDynamics { .. })
    ));
    assert!(matches!(
        rev.with_damping(-0.1),
        Err(ArticulatedError::InvalidJointDynamics { .. })
    ));
    assert!(matches!(
        rev.with_damping_poly([-0.1, 0.0]),
        Err(ArticulatedError::InvalidJointDynamics { .. })
    ));
    assert!(matches!(
        rev.with_damping_poly([0.0, -0.1]),
        Err(ArticulatedError::InvalidJointDynamics { .. })
    ));
    assert!(matches!(
        rev.with_stiffness(-1.0),
        Err(ArticulatedError::InvalidJointDynamics { .. })
    ));
    assert!(matches!(
        rev.with_frictionloss(-0.5),
        Err(ArticulatedError::InvalidJointDynamics { .. })
    ));

    // Non-finite scalars and overflow
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(rev.with_armature(bad).is_err());
        assert!(rev.with_actuator_armature(bad, 10.0).is_err());
        assert!(rev.with_actuator_armature(1.0, bad).is_err());
        assert!(rev.with_damping(bad).is_err());
        assert!(rev.with_damping_poly([bad, 0.0]).is_err());
        assert!(rev.with_damping_poly([0.0, bad]).is_err());
        assert!(rev.with_stiffness(bad).is_err());
        assert!(rev.with_spring_ref(bad).is_err());
        assert!(rev.with_frictionloss(bad).is_err());
        assert!(ball.with_ball_cone_limit(bad).is_err());
        assert!(
            Link::new("l", None, Se3::identity(), rev, inertia)
                .with_gravcomp(bad)
                .is_err()
        );
        assert!(JointLimitPolicy::unilateral(bad, 0.5, 0.0).is_err());
        assert!(JointLimitPolicy::unilateral(0.0, bad, 0.0).is_err());
        assert!(JointLimitPolicy::unilateral(0.0, 0.5, bad).is_err());
    }
    assert!(reflected_actuator_armature(1.0e200, 1.0e100).is_err());
    assert!(
        JointDynamicsParams::ZERO
            .with_armature(f64::MAX)
            .unwrap()
            .add_actuator_armature(f64::MAX, 1.0)
            .is_err()
    );

    // Non-unit or non-finite spring_ref_quat
    assert!(
        ball.with_spring_ref_quat(Quat {
            w: 2.0,
            x: 0.0,
            y: 0.0,
            z: 0.0,
        })
        .is_err()
    );
    assert!(
        ball.with_spring_ref_quat(Quat {
            w: f64::NAN,
            x: 0.0,
            y: 0.0,
            z: 0.0,
        })
        .is_err()
    );
    assert!(
        JointModel::free()
            .with_spring_ref_translation(Vec3::new(0.0, f64::INFINITY, 0.0))
            .is_err()
    );

    // Out-of-range limit policy & cone limit
    assert!(JointLimitPolicy::unilateral(-0.01, 0.5, 0.0).is_err());
    assert!(JointLimitPolicy::unilateral(0.0, -0.1, 0.0).is_err());
    assert!(JointLimitPolicy::unilateral(0.0, 1.01, 0.0).is_err());
    assert!(JointLimitPolicy::unilateral(0.0, 0.5, -1.0e-4).is_err());
    assert!(ball.with_ball_cone_limit(-0.01).is_err());
    assert!(ball.with_ball_cone_limit(PI + 0.01).is_err());

    // Direct enum literal with invalid fields is still rejected by with_limit_policy
    let bad_policy = JointLimitPolicy::UnilateralConstraint {
        margin: -1.0,
        restitution: 0.5,
        compliance: 0.0,
    };
    assert!(rev.with_limit_policy(bad_policy).is_err());

    // Joint-kind mismatches
    assert!(rev.with_ball_cone_limit(0.5).is_err());
    assert!(JointModel::FIXED.with_armature(0.1).is_err());
    assert!(JointModel::FIXED.with_damping(0.1).is_err());
    assert!(JointModel::FIXED.with_stiffness(0.1).is_err());
    assert!(JointModel::FIXED.with_frictionloss(0.1).is_err());
    assert!(
        JointModel::FIXED
            .with_limits(Some(JointLimits::new(-1.0, 1.0, 1.0, 1.0).unwrap()))
            .is_err()
    );
    assert!(
        ball.with_limits(Some(JointLimits::new(-0.1, 0.5, 10.0, 10.0).unwrap()))
            .is_err()
    );
    assert!(
        ball.with_limits(Some(JointLimits::new(0.0, PI + 0.1, 10.0, 10.0).unwrap()))
            .is_err()
    );

    // Invalid dt & solver configs
    let model =
        ArticulatedModel::new(vec![Link::new("l", None, Se3::identity(), rev, inertia)]).unwrap();
    let base = BaseState::stationary(Se3::identity());
    let zero_g = Vec3::new(0.0, 0.0, 0.0);
    let ext = [Wrench::default()];
    let cfg = JointDynamicsSolverConfig::default();
    for bad_dt in [0.0, -0.01, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            step_joint_dynamics(
                &model,
                base,
                &[0.0],
                &[0.0],
                &[0.0],
                &[0.0],
                zero_g,
                &ext,
                bad_dt,
                cfg
            ),
            Err(ArticulatedError::InvalidTimeStep { .. })
        ));
    }
    assert!(
        JointDynamicsSolverConfig {
            max_pgs_iters: 0,
            ..cfg
        }
        .validate()
        .is_err()
    );
    assert!(
        JointDynamicsSolverConfig {
            kkt_tolerance: 0.0,
            ..cfg
        }
        .validate()
        .is_err()
    );
    assert!(
        JointDynamicsSolverConfig {
            max_limit_substeps: 0,
            ..cfg
        }
        .validate()
        .is_err()
    );
}

/// G0: Also verify `Ball` cone limit via MuJoCo-style `JointModel::with_limits([0, theta_max])`
/// and `Fixed`-only (`nv == 0`) model no-op handling in `step_joint_dynamics` & forward dynamics.
#[test]
fn g0_ball_limits_compat_and_zero_dof_model() {
    let ball = JointModel::ball()
        .with_limits(Some(JointLimits::new(0.0, 0.4, 50.0, 50.0).unwrap()))
        .unwrap()
        .with_limit_policy(JointLimitPolicy::unilateral(0.02, 0.0, 0.0).unwrap())
        .unwrap();
    assert_eq!(ball.effective_ball_cone_limit(), Some(0.4));
    let tighter = ball.with_ball_cone_limit(0.3).unwrap();
    assert_eq!(tighter.effective_ball_cone_limit(), Some(0.3));

    let fixed_model = ArticulatedModel::new(vec![Link::new(
        "statue",
        None,
        Se3::identity(),
        JointModel::FIXED,
        diag_inertia(2.0, Vec3::new(0.0, 0.0, 0.0), [0.3, 0.3, 0.3]),
    )])
    .unwrap();
    let base = BaseState::stationary(Se3::identity());
    let g = Vec3::new(0.0, -9.81, 0.0);
    let ext = [Wrench::default()];
    let cfg = JointDynamicsSolverConfig::default();
    let fwd =
        forward_dynamics_with_joint_dynamics(&fixed_model, base, &[], &[], &[], &[], g, &ext, cfg)
            .unwrap();
    assert!(fwd.generalized_acceleration.is_empty());
    let step =
        step_joint_dynamics(&fixed_model, base, &[], &[], &[], &[], g, &ext, 0.01, cfg).unwrap();
    assert!(step.qpos_after.is_empty());
    assert!(step.qvel_after.is_empty());
    assert_eq!(step.receipt.dissipated_j, 0.0);
    assert_eq!(step.receipt.source_j, 0.0);
}

/// K1: Higher-order polynomial spring stiffness (`stiffness_poly = [k1, k2]`, MuJoCo
/// `jnt_stiffnesspoly`) matches `-dU/dq` via central FD across `Revolute`, `Prismatic`,
/// `Ball` (Lie tangent), and `Free` joints, including pure nonlinear (`k0 == 0`) springs.
#[test]
fn k1_polynomial_stiffness_matches_potential_fd_across_scalar_ball_and_free_joints() {
    let eps = 1.0e-6;
    let base = BaseState::stationary(Se3::identity());
    let zero_g = Vec3::new(0.0, 0.0, 0.0);
    let inertia = diag_inertia(1.0, Vec3::new(0.0, 0.0, 0.0), [0.2, 0.25, 0.3]);

    // 1. Direct scalar helper derivative oracles.
    let (k0, spoly) = (4.5, [-1.2, 3.8]);
    for &x in &[-0.85, -0.2, 0.0, 0.35, 1.1] {
        let f = x * poly_spring_force_coeff(k0, spoly, x);
        let du_dx = (poly_spring_potential(k0, spoly, x + eps)
            - poly_spring_potential(k0, spoly, x - eps))
            / (2.0 * eps);
        assert_close(f, du_dx, 1.0e-8, "x * poly_spring_force_coeff == dU/dx");
        let df_dx = ((x + eps) * poly_spring_force_coeff(k0, spoly, x + eps)
            - (x - eps) * poly_spring_force_coeff(k0, spoly, x - eps))
            / (2.0 * eps);
        assert_close(
            poly_spring_tangent_stiffness(k0, spoly, x),
            df_dx,
            1.0e-7,
            "poly_spring_tangent_stiffness == d(x*k(x))/dx",
        );
    }

    // 2. Multi-joint model: Free (stiffening), Revolute (pure Duffing k0=0), Prismatic (asymmetric), Ball (cubic).
    let q_ref_arr = quat_from_rotvec(0.25, -0.4, 0.3);
    let q_ref = Quat {
        w: q_ref_arr[0],
        x: q_ref_arr[1],
        y: q_ref_arr[2],
        z: q_ref_arr[3],
    };
    let model = ArticulatedModel::new(vec![
        Link::new(
            "free_base",
            None,
            Se3::identity(),
            JointModel::free()
                .with_stiffness(3.0)
                .unwrap()
                .with_stiffness_poly([1.5, 4.0])
                .unwrap()
                .with_spring_ref_translation(Vec3::new(0.1, -0.2, 0.3))
                .unwrap()
                .with_spring_ref_quat(q_ref)
                .unwrap(),
            inertia,
        ),
        Link::new(
            "duffing_hinge",
            Some(0),
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None)
                .unwrap()
                .with_stiffness(0.0)
                .unwrap()
                .with_stiffness_poly([0.0, 6.0])
                .unwrap()
                .with_spring_ref(0.2)
                .unwrap(),
            inertia,
        ),
        Link::new(
            "asym_slide",
            Some(1),
            Se3::identity(),
            JointModel::prismatic(Vec3::new(1.0, 0.0, 0.0), None)
                .unwrap()
                .with_stiffness(5.0)
                .unwrap()
                .with_stiffness_poly([-1.8, 2.4])
                .unwrap()
                .with_spring_ref(-0.15)
                .unwrap(),
            inertia,
        ),
        Link::new(
            "ball_poly",
            Some(2),
            Se3::identity(),
            JointModel::ball()
                .with_stiffness(2.5)
                .unwrap()
                .with_stiffness_poly([1.1, 3.2])
                .unwrap()
                .with_spring_ref_quat(q_ref)
                .unwrap(),
            inertia,
        ),
    ])
    .unwrap();

    let q_free = quat_from_rotvec(-0.35, 0.5, -0.2);
    let q_ball = quat_from_rotvec(0.65, 0.25, -0.45);
    let qpos = vec![
        0.42, -0.51, 0.77, q_free[0], q_free[1], q_free[2], q_free[3], // Free (7)
        -0.55, // Revolute (1)
        0.48,  // Prismatic (1)
        q_ball[0], q_ball[1], q_ball[2], q_ball[3], // Ball (4)
    ];
    let qvel = vec![0.0; model.dof_count()];
    let pas = evaluate_passive_forces(&model, base, &qpos, &qvel, zero_g).unwrap();
    let u0 = joint_spring_potential_with_plastic(&model, &qpos, None).unwrap();
    assert_close(pas.spring_potential_j, u0, 1.0e-14, "potential consistency");

    // Verify pure nonlinear Duffing hinge torque analytically: -x * (6 * x^2) = -6 * x^3.
    let x_duff = -0.55 - 0.2;
    assert_close(
        pas.qfrc_spring[6],
        -6.0 * x_duff * x_duff * x_duff,
        1.0e-14,
        "pure Duffing torque (k0 == 0)",
    );

    // Check every generalized force component against central FD of U(qpos ⊕ eps * e_d) on SO(3)/R^n.
    let nv = model.dof_count();
    let mut dq = vec![0.0; nv];
    let mut qp = vec![0.0; qpos.len()];
    let mut qm = vec![0.0; qpos.len()];
    for d in 0..nv {
        dq[d] = 1.0;
        fs_mbd::articulated::integrate_pos_into(&model, &qpos, &dq, eps, &mut qp).unwrap();
        fs_mbd::articulated::integrate_pos_into(&model, &qpos, &dq, -eps, &mut qm).unwrap();
        dq[d] = 0.0;
        let up = joint_spring_potential_with_plastic(&model, &qp, None).unwrap();
        let um = joint_spring_potential_with_plastic(&model, &qm, None).unwrap();
        let fd_force = -(up - um) / (2.0 * eps);
        // Note: on SO(3), -dU/dtheta = -k(r) * (J_r^-1(dif))^T * dif = -k(r) * dif
        // identically because J_r^-1(dif)^T * dif == dif (collinear with axis)!
        assert_close(
            pas.qfrc_spring[d],
            fd_force,
            1.0e-6,
            "qfrc_spring == -grad_tangent U",
        );
    }

    // Validation refusals for stiffness_poly and spring_yield.
    let rev = JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap();
    assert!(rev.with_stiffness_poly([f64::NAN, 0.0]).is_err());
    assert!(rev.with_stiffness_poly([0.0, f64::INFINITY]).is_err());
    assert!(rev.with_spring_yield(-0.01).is_err());
    assert!(rev.with_spring_yield(f64::NAN).is_err());
    assert!(JointModel::FIXED.with_stiffness_poly([1.0, 0.0]).is_err());
    assert!(JointModel::FIXED.with_stiffness_poly([0.0, -1.0]).is_err());
    assert!(JointModel::FIXED.with_spring_yield(0.1).is_err());
    assert!(JointModel::free().with_spring_yield(0.1).is_err());
}

/// K1: `JointPlasticState` (`StateMask::PLASTIC` codec), scalar & `SO(3)` geodesic
/// `Ball` return mapping (`apply_joint_plastic_return_map`), sleep-filter skip, and
/// zero-yield pure plasticity.
#[test]
fn k1_scalar_and_ball_spring_yield_return_map_and_state_mask_codec() {
    let inertia = diag_inertia(1.0, Vec3::new(0.0, 0.0, 0.0), [0.2, 0.2, 0.2]);
    let yield_rev = 0.25;
    let yield_ball = 0.30;
    let k_rev = 40.0;
    let spoly_rev = [0.0, 12.0];
    let k_ball = 25.0;
    let spoly_ball = [4.0, 8.0];

    // Two independent trees so we can also test tree_awake sleep filtering.
    let model = ArticulatedModel::new(vec![
        Link::new(
            "rev_plastic",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None)
                .unwrap()
                .with_stiffness(k_rev)
                .unwrap()
                .with_stiffness_poly(spoly_rev)
                .unwrap()
                .with_spring_ref(0.1)
                .unwrap()
                .with_spring_yield(yield_rev)
                .unwrap(),
            inertia,
        ),
        Link::new(
            "ball_plastic",
            None,
            Se3::from_parts(So3::identity(), Vec3::new(1.0, 0.0, 0.0)).unwrap(),
            JointModel::ball()
                .with_stiffness(k_ball)
                .unwrap()
                .with_stiffness_poly(spoly_ball)
                .unwrap()
                .with_spring_yield(yield_ball)
                .unwrap(),
            inertia,
        ),
    ])
    .unwrap();

    let mut plastic = JointPlasticState::from_model(&model);
    assert_eq!(plastic.len(), 5); // 1 scalar + 4 Ball quat
    assert_eq!(plastic.link_adr(0), Some(0));
    assert_eq!(plastic.link_adr(1), Some(1));
    assert_close(plastic.scalar_spring_ref(0).unwrap(), 0.1, 1.0e-15, "init rev");
    assert_eq!(
        plastic.ball_spring_ref_quat(1).unwrap(),
        Quat {
            w: 1.0,
            x: 0.0,
            y: 0.0,
            z: 0.0
        }
    );

    // 1. Sub-yield deformation -> zero yielding, zero dissipation.
    let q_sub_ball = quat_from_rotvec(0.12, -0.08, 0.10); // norm ≈ 0.175 < 0.30
    let qpos_sub = vec![0.30, q_sub_ball[0], q_sub_ball[1], q_sub_ball[2], q_sub_ball[3]];
    let rec_sub = apply_joint_plastic_return_map(&model, &qpos_sub, &mut plastic, None).unwrap();
    assert_eq!(rec_sub.yielded_joints, 0);
    assert_eq!(rec_sub.plastic_dissipated_j, 0.0);
    assert_eq!(rec_sub.max_plastic_slip, 0.0);

    // 2. Super-yield deformation with tree 1 asleep -> only tree 0 yields!
    let q_big_ball = quat_from_rotvec(0.45, -0.35, 0.50); // norm ≈ 0.758 > 0.30
    let r_big = det::sqrt(0.45 * 0.45 + 0.35 * 0.35 + 0.50 * 0.50);
    let qpos_big = vec![0.80, q_big_ball[0], q_big_ball[1], q_big_ball[2], q_big_ball[3]];
    let rec_sleep =
        apply_joint_plastic_return_map(&model, &qpos_big, &mut plastic, Some(&[true, false]))
            .unwrap();
    assert_eq!(rec_sleep.yielded_joints, 1);
    assert_close(
        plastic.scalar_spring_ref(0).unwrap(),
        0.80 - yield_rev,
        1.0e-14,
        "scalar yielded onto upper surface",
    );
    assert_eq!(
        plastic.ball_spring_ref_quat(1).unwrap(),
        Quat {
            w: 1.0,
            x: 0.0,
            y: 0.0,
            z: 0.0
        },
        "sleeping tree ball joint must not yield",
    );
    let expected_rev_diss = poly_spring_potential(k_rev, spoly_rev, 0.80 - 0.1)
        - poly_spring_potential(k_rev, spoly_rev, yield_rev);
    assert_close(
        rec_sleep.plastic_dissipated_j,
        expected_rev_diss,
        1.0e-12,
        "exact scalar plastic dissipation",
    );

    // 3. Now wake tree 1 -> Ball joint yields along exact SO(3) geodesic onto radius yield_ball!
    let rec_ball =
        apply_joint_plastic_return_map(&model, &qpos_big, &mut plastic, Some(&[true, true]))
            .unwrap();
    assert_eq!(rec_ball.yielded_joints, 1);
    assert_close(
        rec_ball.max_plastic_slip,
        r_big - yield_ball,
        1.0e-13,
        "ball geodesic plastic slip",
    );
    let expected_ball_diss = poly_spring_potential(k_ball, spoly_ball, r_big)
        - poly_spring_potential(k_ball, spoly_ball, yield_ball);
    assert_close(
        rec_ball.plastic_dissipated_j,
        expected_ball_diss,
        1.0e-12,
        "exact ball plastic dissipation",
    );

    // Verify post-return elastic rotation angle equals yield_ball to machine precision!
    let q_s_new = plastic.ball_spring_ref_quat(1).unwrap();
    let q_cur = Quat {
        w: q_big_ball[0],
        x: q_big_ball[1],
        y: q_big_ball[2],
        z: q_big_ball[3],
    };
    let rel = So3::try_from_quat(q_s_new.conjugate() * q_cur).unwrap();
    assert_close(
        rel.log().angular.norm(),
        yield_ball,
        1.0e-13,
        "post-return ball elastic angle == yield_ball",
    );

    // 4. StateMask::PLASTIC encode/decode round-trip and atomic refusal on corrupt quat.
    let mut packed = vec![0.0; plastic.len()];
    assert_eq!(plastic.encode_into(&mut packed).unwrap(), 5);
    let mut restored = JointPlasticState::from_model(&model);
    restored.decode_from(&model, &packed).unwrap();
    assert_eq!(restored, plastic);

    let saved = restored.clone();
    let mut bad = packed.clone();
    bad[0] = 99.0;
    bad[1] = 2.0; // invalid non-unit quaternion for Ball slot
    assert!(restored.decode_from(&model, &bad).is_err());
    assert_eq!(restored, saved, "failed decode must not partially mutate");

    // Reset restores undeformed model references without changing length.
    restored.reset_to_model(&model).unwrap();
    assert_close(
        restored.scalar_spring_ref(0).unwrap(),
        0.1,
        1.0e-15,
        "reset scalar ref",
    );
    assert_eq!(
        restored.ball_spring_ref_quat(1).unwrap(),
        Quat {
            w: 1.0,
            x: 0.0,
            y: 0.0,
            z: 0.0
        }
    );
}

/// K1: Full multi-step cyclic loading/unloading hysteresis loop via
/// `step_joint_dynamics_with_plastic` on a mixed `Revolute` + `Ball` model with
/// polynomial stiffness + `spring_yield`: proves permanent plastic set after
/// unloading and double-double First-Law energy closure (`dStored + D_plastic + D_damp == W_ext`).
#[test]
fn k1_cyclic_plastic_hysteresis_loop_and_double_double_first_law_closure() {
    let inertia = diag_inertia(1.0, Vec3::new(0.0, 0.0, 0.0), [0.12, 0.12, 0.12]);
    let yield_rev = 0.20;
    let yield_ball = 0.25;
    let model = ArticulatedModel::new(vec![
        Link::new(
            "hinge",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None)
                .unwrap()
                .with_stiffness(30.0)
                .unwrap()
                .with_stiffness_poly([0.0, 15.0])
                .unwrap()
                .with_damping(1.2)
                .unwrap()
                .with_spring_yield(yield_rev)
                .unwrap(),
            inertia,
        ),
        Link::new(
            "wrist",
            Some(0),
            Se3::from_parts(So3::identity(), Vec3::new(0.3, 0.0, 0.0)).unwrap(),
            JointModel::ball()
                .with_stiffness(20.0)
                .unwrap()
                .with_stiffness_poly([3.0, 10.0])
                .unwrap()
                .with_damping(0.8)
                .unwrap()
                .with_spring_yield(yield_ball)
                .unwrap(),
            inertia,
        ),
    ])
    .unwrap();

    let base = BaseState::stationary(Se3::identity());
    let zero_g = Vec3::new(0.0, 0.0, 0.0);
    let ext = vec![Wrench::default(); model.link_count()];
    let cfg = JointDynamicsSolverConfig::default();

    let mut q = model.neutral_qpos();
    let mut v = vec![0.0; model.dof_count()];
    let mut plastic = JointPlasticState::from_model(&model);

    let snap0 = mechanical_energy_with_plastic(&model, base, &q, &v, zero_g, Some(&plastic))
        .unwrap();
    assert_close(snap0.total_stored_j, 0.0, 1.0e-15, "starts at zero energy");

    let dt = 0.002;
    let mut total_source = 0.0_f64;
    let mut total_plastic_diss = 0.0_f64;
    let mut total_damper_diss = 0.0_f64;
    let mut total_num_loss = 0.0_f64;

    // Phase 1 (200 steps = 0.4 s): strong torque drives both joints well past yield.
    // Phase 2 (300 steps = 0.6 s): release external torque and let joints relax to permanent plastic set.
    for step_idx in 0..500 {
        let applied = if step_idx < 200 {
            [18.0, 8.0, -6.0, 7.0]
        } else {
            [0.0, 0.0, 0.0, 0.0]
        };
        let res = step_joint_dynamics_with_plastic(
            &model,
            base,
            &q,
            &v,
            &[0.0; 4],
            &applied,
            zero_g,
            &ext,
            dt,
            cfg,
            &mut plastic,
        )
        .unwrap();
        assert!(
            res.receipt.energy_residual_j.abs() < 1.0e-12,
            "step {step_idx} double-double residual too large: {}",
            res.receipt.energy_residual_j
        );
        assert!(res.receipt.plastic_dissipated_j >= 0.0);
        total_source += res.receipt.source_j;
        total_plastic_diss += res.receipt.plastic_dissipated_j;
        total_damper_diss += res.receipt.damper_dissipated_j;
        total_num_loss += res.receipt.numerical_loss_j;
        q = res.qpos_after;
        v = res.qvel_after;
    }

    let snap_end = mechanical_energy_with_plastic(&model, base, &q, &v, zero_g, Some(&plastic))
        .unwrap();

    // Permanent plastic deformation survived unloading!
    let final_q_spring_rev = plastic.scalar_spring_ref(0).unwrap();
    assert!(
        final_q_spring_rev > 0.25,
        "hinge must retain permanent plastic set, got {final_q_spring_rev}"
    );
    let ball_plastic_angle = So3::try_from_quat(plastic.ball_spring_ref_quat(1).unwrap())
        .unwrap()
        .log()
        .angular
        .norm();
    assert!(
        ball_plastic_angle > 0.25,
        "ball joint must retain permanent SO(3) plastic set, got {ball_plastic_angle}"
    );

    // Strictly positive irreversible plastic dissipation + tight cumulative First-Law closure.
    assert!(
        total_plastic_diss > 1.0,
        "expected substantial plastic dissipation (> 1 J), got {total_plastic_diss}"
    );
    let balance = total_source
        - (snap_end.total_stored_j - snap0.total_stored_j)
        - (total_plastic_diss + total_damper_diss)
        - total_num_loss;
    assert!(
        balance.abs() < 1.0e-11,
        "cumulative First-Law balance must close to ~1e-12, got {balance}"
    );
    assert!(
        total_num_loss.abs() < 1.0e-2 * total_plastic_diss,
        "numerical quadrature error ({total_num_loss}) must be tiny vs plastic dissipation ({total_plastic_diss})"
    );
    // Receipt to_ports_receipt carries total dissipation including plastic_dissipated_j.
    let final_pas = evaluate_passive_forces_with_plastic(&model, base, &q, &v, zero_g, Some(&plastic))
        .unwrap();
    assert_close(
        final_pas.spring_potential_j,
        snap_end.spring_potential_j,
        1.0e-13,
        "passive spring potential matches energy snapshot",
    );
}
