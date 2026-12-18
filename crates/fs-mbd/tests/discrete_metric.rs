//! Gauntlet G0/G1/G2/G5 conformance tests for MuJoCo 4.1.1 discrete effective-metric
//! integration (`M + h D + h² K`), standalone 6×6 unsymmetric free-body gyro patch,
//! `refsafe` unilateral anti-rebound clamping, SPD clamping of negative gains,
//! contact-consistent discrete inverse dynamics (`fwdinv` oracle), `ImplicitFast`,
//! `ExplicitLieMidpoint`, `Rkmk4` delegation to `fs-time`, first-law energy ledger,
//! and zero warm heap allocations (bead `frankensim-mujoco-robotics-k6d9k.18`).

#![forbid(unsafe_code)]

use fs_ga::{Mat3, Quat, Se3, So3, Vec3, Wrench};
use fs_mbd::articulated::discrete_metric::{
    ArticulatedIntegrator, CompliantConstraintRow, CrossBranchCoupling, DEFAULT_CONSTRAINT_TOL,
    DiscreteMetricError, DiscreteMetricInputs, DiscreteMetricWorkspace, FactorBackend,
    MAX_IMPEDANCE, MetricStage, RefsafeInput, UnifiedStepParams, compute_refsafe_factor,
    discover_standalone_free_subtrees, free_bias_vel_jacobian_6x6, rkmk4_free_rigid_body_step,
    step_discrete_metric_into, step_integrator_into, step_rkmk4_into,
};
use fs_mbd::articulated::inverse_discrete::{
    InverseDiscreteWorkspace, check_fwdinv, discrete_qacc_from_velocities,
    forward_inverse_check_into, inverse_discrete_step, inverse_discrete_step_into,
};
use fs_mbd::articulated::tree_sparse::crba_into;
use fs_mbd::articulated::{
    ArticulatedModel, ArticulatedWorkspace, BaseState, JointModel, Link, SpatialInertia,
    differentiate_pos_into, inverse_dynamics_into,
};

fn zero_vec3() -> Vec3 {
    Vec3::new(0.0, 0.0, 0.0)
}

fn zero_wrench() -> Wrench {
    Wrench::new(zero_vec3(), zero_vec3())
}

fn diag_mat3(ix: f64, iy: f64, iz: f64) -> Mat3 {
    Mat3 {
        m: [ix, 0.0, 0.0, 0.0, iy, 0.0, 0.0, 0.0, iz],
    }
}

fn se3_translate(x: f64, y: f64, z: f64) -> Se3 {
    Se3::from_parts(So3::identity(), Vec3::new(x, y, z)).expect("valid translation SE(3)")
}

fn unit_quat_from_raw(w: f64, x: f64, y: f64, z: f64) -> [f64; 4] {
    let n = (w * w + x * x + y * y + z * z).sqrt();
    [w / n, x / n, y / n, z / n]
}

fn build_single_revolute_arm(inertia_zz: f64) -> ArticulatedModel {
    let inertia = SpatialInertia::new(
        1.0,
        zero_vec3(),
        diag_mat3(inertia_zz, inertia_zz, inertia_zz),
    )
    .expect("valid inertia");
    let link = Link::new(
        "arm0",
        None,
        Se3::identity(),
        JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).expect("z axis"),
        inertia,
    );
    ArticulatedModel::new(vec![link]).expect("valid 1-DoF model")
}

fn build_serial_revolute_arm(n_links: usize) -> ArticulatedModel {
    let axes = [
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
    ];
    let mut links = Vec::with_capacity(n_links);
    for i in 0..n_links {
        let parent = (i > 0).then(|| i - 1);
        let tf = if i == 0 {
            Se3::identity()
        } else {
            se3_translate(0.25, 0.0, 0.05 * ((i % 2) as f64))
        };
        let inertia = SpatialInertia::new(
            0.8 + 0.1 * (i as f64),
            Vec3::new(0.10, 0.0, 0.0),
            diag_mat3(0.015, 0.02, 0.018),
        )
        .expect("valid link inertia");
        links.push(Link::new(
            format!("link_{i}"),
            parent,
            tf,
            JointModel::revolute(axes[i % axes.len()], None).expect("valid axis"),
            inertia,
        ));
    }
    ArticulatedModel::new(links).expect("valid serial arm")
}

fn build_free_body(mass: f64, com: Vec3, inertia_com: Mat3) -> ArticulatedModel {
    let inertia = SpatialInertia::new(mass, com, inertia_com).expect("valid free inertia");
    let root = Link::new(
        "free_body",
        None,
        Se3::identity(),
        JointModel::free(),
        inertia,
    );
    ArticulatedModel::new(vec![root]).expect("valid free body model")
}

/// Build a 35-DoF G1-style standing humanoid on tree 0 (6 Free pelvis + 6 L-leg +
/// 6 R-leg + 3 waist + 7 L-arm + 7 R-arm = 35 DoFs) PLUS a standalone 6-DoF Free
/// prop with a fixed end-cap link on tree 1 (41 total DoFs across 2 trees).
fn build_g1_35dof_plus_free_prop() -> ArticulatedModel {
    let mut links: Vec<Link> = Vec::with_capacity(32);

    // Tree 0 root: 6-DoF Free pelvis (DoFs 0..6).
    let pelvis_inertia =
        SpatialInertia::new(8.5, Vec3::new(0.0, 0.0, 0.02), diag_mat3(0.14, 0.11, 0.16))
            .expect("pelvis inertia");
    links.push(Link::new(
        "pelvis",
        None,
        Se3::identity(),
        JointModel::free(),
        pelvis_inertia,
    ));

    let push_rev = |links: &mut Vec<Link>,
                    name: &str,
                    parent: usize,
                    offset: Vec3,
                    axis: Vec3,
                    mass: f64,
                    com: Vec3,
                    ixyz: (f64, f64, f64)|
     -> usize {
        let idx = links.len();
        let inertia =
            SpatialInertia::new(mass, com, diag_mat3(ixyz.0, ixyz.1, ixyz.2)).expect("inertia");
        links.push(Link::new(
            name,
            Some(parent),
            Se3::from_parts(So3::identity(), offset).expect("se3"),
            JointModel::revolute(axis, None).expect("rev"),
            inertia,
        ));
        idx
    };

    let ax_x = Vec3::new(1.0, 0.0, 0.0);
    let ax_y = Vec3::new(0.0, 1.0, 0.0);
    let ax_z = Vec3::new(0.0, 0.0, 1.0);

    // Left & right legs: 6 DoFs each (12 DoFs total, indices 6..18).
    for (side, sign_y) in [("l", 1.0_f64), ("r", -1.0_f64)] {
        let hip_p = push_rev(
            &mut links,
            &format!("{side}_hip_pitch"),
            0,
            Vec3::new(0.0, 0.10 * sign_y, -0.05),
            ax_y,
            1.4,
            Vec3::new(0.0, 0.0, -0.04),
            (0.012, 0.012, 0.010),
        );
        let hip_r = push_rev(
            &mut links,
            &format!("{side}_hip_roll"),
            hip_p,
            Vec3::new(0.0, 0.02 * sign_y, -0.04),
            ax_x,
            1.2,
            Vec3::new(0.0, 0.0, -0.05),
            (0.011, 0.011, 0.009),
        );
        let hip_y = push_rev(
            &mut links,
            &format!("{side}_hip_yaw"),
            hip_r,
            Vec3::new(0.0, 0.0, -0.10),
            ax_z,
            3.1,
            Vec3::new(0.0, 0.0, -0.14),
            (0.032, 0.031, 0.014),
        );
        let knee = push_rev(
            &mut links,
            &format!("{side}_knee"),
            hip_y,
            Vec3::new(0.0, 0.0, -0.32),
            ax_y,
            2.4,
            Vec3::new(0.0, 0.0, -0.14),
            (0.025, 0.025, 0.010),
        );
        let ankle_p = push_rev(
            &mut links,
            &format!("{side}_ankle_pitch"),
            knee,
            Vec3::new(0.0, 0.0, -0.30),
            ax_y,
            0.6,
            Vec3::new(0.01, 0.0, -0.02),
            (0.005, 0.006, 0.005),
        );
        let _ankle_r = push_rev(
            &mut links,
            &format!("{side}_ankle_roll"),
            ankle_p,
            Vec3::new(0.0, 0.0, -0.03),
            ax_x,
            0.9,
            Vec3::new(0.04, 0.0, -0.02),
            (0.006, 0.012, 0.012),
        );
    }

    // Torso waist: 3 DoFs (yaw, roll, pitch -> DoFs 18..21).
    let waist_y = push_rev(
        &mut links,
        "waist_yaw",
        0,
        Vec3::new(0.0, 0.0, 0.08),
        ax_z,
        1.5,
        Vec3::new(0.0, 0.0, 0.04),
        (0.018, 0.018, 0.016),
    );
    let waist_r = push_rev(
        &mut links,
        "waist_roll",
        waist_y,
        Vec3::new(0.0, 0.0, 0.06),
        ax_x,
        1.5,
        Vec3::new(0.0, 0.0, 0.04),
        (0.018, 0.018, 0.016),
    );
    let torso = push_rev(
        &mut links,
        "waist_pitch",
        waist_r,
        Vec3::new(0.0, 0.0, 0.06),
        ax_y,
        9.2,
        Vec3::new(0.01, 0.0, 0.16),
        (0.18, 0.15, 0.14),
    );

    // Left & right arms: 7 DoFs each (14 DoFs total -> DoFs 21..35).
    for (side, sign_y) in [("l", 1.0_f64), ("r", -1.0_f64)] {
        let sh_p = push_rev(
            &mut links,
            &format!("{side}_shoulder_pitch"),
            torso,
            Vec3::new(0.0, 0.18 * sign_y, 0.28),
            ax_y,
            0.9,
            Vec3::new(0.0, 0.02 * sign_y, 0.0),
            (0.008, 0.008, 0.007),
        );
        let sh_r = push_rev(
            &mut links,
            &format!("{side}_shoulder_roll"),
            sh_p,
            Vec3::new(0.0, 0.04 * sign_y, 0.0),
            ax_x,
            0.8,
            Vec3::new(0.0, 0.0, -0.05),
            (0.007, 0.007, 0.006),
        );
        let sh_y = push_rev(
            &mut links,
            &format!("{side}_shoulder_yaw"),
            sh_r,
            Vec3::new(0.0, 0.0, -0.10),
            ax_z,
            1.1,
            Vec3::new(0.0, 0.0, -0.09),
            (0.011, 0.011, 0.006),
        );
        let elbow = push_rev(
            &mut links,
            &format!("{side}_elbow"),
            sh_y,
            Vec3::new(0.0, 0.0, -0.18),
            ax_y,
            0.85,
            Vec3::new(0.06, 0.0, 0.0),
            (0.006, 0.009, 0.009),
        );
        let wr_r = push_rev(
            &mut links,
            &format!("{side}_wrist_roll"),
            elbow,
            Vec3::new(0.14, 0.0, 0.0),
            ax_x,
            0.35,
            Vec3::new(0.02, 0.0, 0.0),
            (0.003, 0.003, 0.003),
        );
        let wr_p = push_rev(
            &mut links,
            &format!("{side}_wrist_pitch"),
            wr_r,
            Vec3::new(0.04, 0.0, 0.0),
            ax_y,
            0.30,
            Vec3::new(0.02, 0.0, 0.0),
            (0.0025, 0.0025, 0.0025),
        );
        let _wr_y = push_rev(
            &mut links,
            &format!("{side}_wrist_yaw"),
            wr_p,
            Vec3::new(0.04, 0.0, 0.0),
            ax_z,
            0.40,
            Vec3::new(0.03, 0.0, 0.0),
            (0.003, 0.004, 0.004),
        );
    }

    // Tree 1: Standalone 6-DoF Free spinning prop + fixed cap (DoFs 35..41).
    let prop_root_idx = links.len();
    let prop_inertia = SpatialInertia::new(
        1.4,
        Vec3::new(0.02, -0.015, 0.01),
        Mat3 {
            m: [
                0.012, 0.0015, -0.001, 0.0015, 0.022, 0.001, -0.001, 0.001, 0.029,
            ],
        },
    )
    .expect("prop inertia");
    links.push(Link::new(
        "free_prop",
        None,
        Se3::identity(),
        JointModel::free(),
        prop_inertia,
    ));
    let cap_rot = So3::try_from_quat(Quat {
        w: 0.8,
        x: 0.36,
        y: -0.48,
        z: 0.0,
    })
    .expect("cap quat");
    let cap_inertia = SpatialInertia::new(
        0.45,
        Vec3::new(0.01, 0.02, -0.01),
        diag_mat3(0.004, 0.006, 0.008),
    )
    .expect("cap inertia");
    links.push(Link::new(
        "free_prop_cap",
        Some(prop_root_idx),
        Se3::from_parts(cap_rot, Vec3::new(0.05, -0.03, 0.04)).expect("cap se3"),
        JointModel::FIXED,
        cap_inertia,
    ));

    let model = ArticulatedModel::new(links).expect("valid 35-DoF G1 + 6-DoF prop model");
    assert_eq!(model.tree_count(), 2);
    assert_eq!(model.dof_count(), 41); // 35 humanoid + 6 free prop
    model
}

#[test]
fn g2_stiff_pd_servo_5000_and_50000_converges_without_overshoot() {
    let h = 0.002;
    let model = build_single_revolute_arm(0.01);
    let mut art_ws = ArticulatedWorkspace::new(&model);
    let mut ws = DiscreteMetricWorkspace::new(&model, 0).expect("ws");
    let q_ref = [0.0];
    let q_des = [0.0];
    let zeros = [0.0];

    for (kp, kd) in [(5000.0, 50.0), (50_000.0, 500.0), (50_000.0, 50.0)] {
        let mut q = [1.0_f64];
        let mut v = [0.0_f64];
        let mut q_next = [0.0_f64];
        let mut v_next = [0.0_f64];
        let mut min_q = q[0];
        let mut max_abs_q = q[0].abs();

        for step in 0..500 {
            let params = UnifiedStepParams {
                integrator: ArticulatedIntegrator::DiscreteMetric,
                time: (step as f64) * h,
                timestep: h,
                base: BaseState::stationary(Se3::identity()),
                gravity_world: zero_vec3(),
                qpos_ref: &q_ref,
                qpos_des: &q_des,
                qfrc_applied: &zeros,
                passive_stiffness: &zeros,
                passive_damping: &zeros,
                act_stiffness: &[kp],
                act_damping: &[kd],
                constraints: &[],
                refsafe_enabled: true,
            };
            let receipt = step_integrator_into(
                &model,
                &q,
                &v,
                &params,
                &mut art_ws,
                &mut ws,
                &mut q_next,
                &mut v_next,
            )
            .expect("discrete metric step succeeds");
            assert!(receipt.numerical_loss_j >= -1e-15);
            assert!(q_next[0].is_finite() && v_next[0].is_finite());
            q = q_next;
            v = v_next;
            min_q = min_q.min(q[0]);
            max_abs_q = max_abs_q.max(q[0].abs());
        }
        assert!(
            min_q >= 0.0,
            "stiff PD servo kp={kp}, kd={kd} overshot zero: min_q={min_q}"
        );
        assert!(
            max_abs_q <= 1.0 + 1e-12,
            "stiff PD servo kp={kp}, kd={kd} grew above initial amplitude: {max_abs_q}"
        );
        assert!(
            q[0].abs() < 1e-12 && v[0].abs() < 1e-9,
            "stiff PD servo kp={kp}, kd={kd} failed to converge: q={}, v={}",
            q[0],
            v[0]
        );
    }

    // Contrast: ExplicitLieMidpoint explodes on both kp=5000 (kd=50) and kp=50_000 (kd=50).
    for (kp, kd) in [(5000.0, 50.0), (50_000.0, 50.0)] {
        let mut q = [1.0_f64];
        let mut v = [0.0_f64];
        let mut q_next = [0.0_f64];
        let mut v_next = [0.0_f64];
        let mut exploded = false;
        for step in 0..100 {
            let params = UnifiedStepParams {
                integrator: ArticulatedIntegrator::ExplicitLieMidpoint,
                time: (step as f64) * h,
                timestep: h,
                base: BaseState::stationary(Se3::identity()),
                gravity_world: zero_vec3(),
                qpos_ref: &q_ref,
                qpos_des: &q_des,
                qfrc_applied: &zeros,
                passive_stiffness: &zeros,
                passive_damping: &zeros,
                act_stiffness: &[kp],
                act_damping: &[kd],
                constraints: &[],
                refsafe_enabled: true,
            };
            match step_integrator_into(
                &model,
                &q,
                &v,
                &params,
                &mut art_ws,
                &mut ws,
                &mut q_next,
                &mut v_next,
            ) {
                Ok(_) if q_next[0].is_finite() && q_next[0].abs() <= 1.0e6 => {
                    q = q_next;
                    v = v_next;
                }
                _ => {
                    exploded = true;
                    break;
                }
            }
        }
        assert!(
            exploded,
            "ExplicitLieMidpoint expected to explode at kp={kp}, kd={kd}"
        );
    }

    // Coupled 3-link grounded serial robot arm under kp=5000 / 50_000 at h=2 ms.
    let arm3 = build_serial_revolute_arm(3);
    let mut art_ws3 = ArticulatedWorkspace::new(&arm3);
    let mut ws3 = DiscreteMetricWorkspace::new(&arm3, 0).expect("ws3");
    let q_ref3 = [0.0; 3];
    let q_des3 = [0.4, -0.3, 0.25];
    let z3 = [0.0; 3];
    for (kp, kd) in [(5000.0, 50.0), (50_000.0, 500.0)] {
        let mut q = [0.0; 3];
        let mut v = [0.0; 3];
        let mut qn = [0.0; 3];
        let mut vn = [0.0; 3];
        for step in 0..400 {
            let params = UnifiedStepParams {
                integrator: ArticulatedIntegrator::DiscreteMetric,
                time: (step as f64) * h,
                timestep: h,
                base: BaseState::stationary(Se3::identity()),
                gravity_world: zero_vec3(),
                qpos_ref: &q_ref3,
                qpos_des: &q_des3,
                qfrc_applied: &z3,
                passive_stiffness: &z3,
                passive_damping: &z3,
                act_stiffness: &[kp; 3],
                act_damping: &[kd; 3],
                constraints: &[],
                refsafe_enabled: true,
            };
            step_integrator_into(
                &arm3,
                &q,
                &v,
                &params,
                &mut art_ws3,
                &mut ws3,
                &mut qn,
                &mut vn,
            )
            .expect("3-DoF stiff arm step succeeds");
            q = qn;
            v = vn;
        }
        for i in 0..3 {
            assert!(
                (q[i] - q_des3[i]).abs() < 1e-6,
                "3-DoF arm dof {i} failed to reach target at kp={kp}: q={}, des={}",
                q[i],
                q_des3[i]
            );
        }
    }
}

#[test]
fn g1_dzhanibekov_asymmetric_spinner_200_rads_bounded_via_6x6_gyro() {
    let h = 0.002;
    let i_diag = [0.01, 0.02, 0.026];
    let mass = 1.5;
    let model = build_free_body(
        mass,
        zero_vec3(),
        diag_mat3(i_diag[0], i_diag[1], i_diag[2]),
    );
    let mut art_ws = ArticulatedWorkspace::new(&model);
    let mut ws = DiscreteMetricWorkspace::new(&model, 0).expect("ws");
    assert_eq!(ws.standalone_free_subtrees().len(), 1);

    let zeros6 = [0.0; 6];
    let zero_w = [zero_wrench()];

    for integrator in [
        ArticulatedIntegrator::DiscreteMetric,
        ArticulatedIntegrator::ImplicitFast,
    ] {
        let mut q = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0];
        let mut v = [1.0, -0.5, 0.25, 0.5, 200.0, 0.5];
        let mut q_next = [0.0; 7];
        let mut v_next = [0.0; 6];

        let rot_ke = |vel: &[f64; 6]| -> f64 {
            0.5 * (i_diag[0] * vel[3] * vel[3]
                + i_diag[1] * vel[4] * vel[4]
                + i_diag[2] * vel[5] * vel[5])
        };
        let t0 = rot_ke(&v);
        let mut t_prev = t0;
        let mut min_wy = v[4];
        let mut bias = [0.0; 6];

        for _ in 0..500 {
            let inv = inverse_dynamics_into(
                &model,
                BaseState::stationary(Se3::identity()),
                &q,
                &v,
                &zeros6,
                zero_vec3(),
                &zero_w,
                &mut art_ws,
            )
            .expect("RNEA");
            bias.copy_from_slice(inv.generalized_force);

            let inputs = DiscreteMetricInputs {
                timestep: h,
                integrator,
                qfrc_applied: &zeros6,
                qfrc_bias: &bias,
                qfrc_passive_other: &zeros6,
                qfrc_act_other: &zeros6,
                passive_stiffness: &zeros6,
                passive_displacement: &zeros6,
                passive_damping: &zeros6,
                act_stiffness: &zeros6,
                act_displacement: &zeros6,
                act_damping: &zeros6,
                cross_couplings: &[],
                constraints: &[],
                tree_awake: None,
                refsafe_enabled: true,
                constraint_tolerance: DEFAULT_CONSTRAINT_TOL,
            };
            let receipt = step_discrete_metric_into(
                &model,
                &q,
                &v,
                &inputs,
                &mut art_ws,
                &mut ws,
                &mut q_next,
                &mut v_next,
            )
            .expect("gyro step succeeds");

            assert_eq!(receipt.gyro_patches_applied, 1);
            assert_eq!(receipt.backend, FactorBackend::TreeSparseLdlt);
            assert!(
                receipt.energy.energy_residual_j.abs() <= 1e-11,
                "energy residual too large: {}",
                receipt.energy.energy_residual_j
            );

            // Global qH stays equal to raw symmetric M on the decoupled free block.
            assert_eq!(ws.metric_sparse().values(), ws.raw_mass().values());

            let t_cur = rot_ke(&v_next);
            assert!(
                t_cur <= t_prev + 1e-10,
                "{integrator:?} gained rotational kinetic energy: {t_cur} > {t_prev}"
            );
            assert!(t_cur <= t0 + 1e-10);
            let qnorm = (q_next[3] * q_next[3]
                + q_next[4] * q_next[4]
                + q_next[5] * q_next[5]
                + q_next[6] * q_next[6])
                .sqrt();
            assert!((qnorm - 1.0).abs() <= 1e-14);
            for k in 0..3 {
                assert!((v_next[k] - v[k]).abs() <= 1e-12);
            }
            min_wy = min_wy.min(v_next[4]);
            t_prev = t_cur;
            q = q_next;
            v = v_next;
        }
        assert!(
            min_wy < -50.0,
            "{integrator:?} expected intermediate-axis Dzhanibekov flip (min_wy={min_wy})"
        );
    }

    // Contrast: naive explicit Euler without the 6x6 gyro patch blows up catastrophically.
    let mut w = [0.5_f64, 200.0, 0.5];
    let t0 = 0.5 * (i_diag[0] * w[0] * w[0] + i_diag[1] * w[1] * w[1] + i_diag[2] * w[2] * w[2]);
    let mut blew_up = false;
    for _ in 0..500 {
        let iw = [i_diag[0] * w[0], i_diag[1] * w[1], i_diag[2] * w[2]];
        let bias = [
            w[1] * iw[2] - w[2] * iw[1],
            w[2] * iw[0] - w[0] * iw[2],
            w[0] * iw[1] - w[1] * iw[0],
        ];
        for k in 0..3 {
            w[k] -= h * bias[k] / i_diag[k];
        }
        let tk =
            0.5 * (i_diag[0] * w[0] * w[0] + i_diag[1] * w[1] * w[1] + i_diag[2] * w[2] * w[2]);
        if !tk.is_finite() || tk > 2.0 * t0 {
            blew_up = true;
            break;
        }
    }
    assert!(
        blew_up,
        "unpatched explicit Euler expected to gain unbounded energy"
    );
}

#[test]
fn g0_free_bias_jacobian_6x6_matches_central_fd_of_rnea_on_composite_subtree() {
    let root_inertia = SpatialInertia::new(
        1.9,
        Vec3::new(0.04, -0.06, 0.03),
        Mat3 {
            m: [0.06, 0.008, -0.005, 0.008, 0.11, 0.006, -0.005, 0.006, 0.16],
        },
    )
    .expect("root inertia");
    let child_rot = So3::try_from_quat(Quat {
        w: 0.6,
        x: -0.48,
        y: 0.64,
        z: 0.0,
    })
    .expect("child rot");
    let child_inertia = SpatialInertia::new(
        0.85,
        Vec3::new(-0.03, 0.05, 0.02),
        diag_mat3(0.015, 0.024, 0.031),
    )
    .expect("child inertia");
    let model = ArticulatedModel::new(vec![
        Link::new(
            "root",
            None,
            Se3::identity(),
            JointModel::free(),
            root_inertia,
        ),
        Link::new(
            "fixed_child",
            Some(0),
            Se3::from_parts(child_rot, Vec3::new(0.09, -0.07, 0.05)).expect("se3"),
            JointModel::FIXED,
            child_inertia,
        ),
    ])
    .expect("composite free model");

    let mut subtrees = Vec::new();
    discover_standalone_free_subtrees(&model, &mut subtrees).expect("discover");
    assert_eq!(subtrees.len(), 1);
    let sub = &subtrees[0];
    assert!((sub.total_mass - 2.75).abs() <= 1e-14);

    let quat = unit_quat_from_raw(0.55, -0.35, 0.45, 0.61);
    let qpos = [0.2, -0.4, 1.3, quat[0], quat[1], quat[2], quat[3]];
    let qvel = [2.3, -1.7, 0.9, 14.2, -23.5, 9.8];
    let rot = So3::try_from_quat(Quat {
        w: quat[0],
        x: quat[1],
        y: quat[2],
        z: quat[3],
    })
    .expect("rot");
    let b_ana = free_bias_vel_jacobian_6x6(sub, rot.matrix(), Vec3::new(qvel[3], qvel[4], qvel[5]));

    let mut art_ws = ArticulatedWorkspace::new(&model);
    let zero_acc = [0.0; 6];
    let zero_w = [zero_wrench(); 2];
    let gravity = Vec3::new(0.0, 0.0, -9.81);
    let eps = 1.0e-6;
    let mut max_err = 0.0_f64;

    for col in 0..6 {
        let mut vp = qvel;
        let mut vm = qvel;
        vp[col] += eps;
        vm[col] -= eps;
        let fp = inverse_dynamics_into(
            &model,
            BaseState::stationary(Se3::identity()),
            &qpos,
            &vp,
            &zero_acc,
            gravity,
            &zero_w,
            &mut art_ws,
        )
        .expect("fp")
        .generalized_force
        .to_vec();
        let fm = inverse_dynamics_into(
            &model,
            BaseState::stationary(Se3::identity()),
            &qpos,
            &vm,
            &zero_acc,
            gravity,
            &zero_w,
            &mut art_ws,
        )
        .expect("fm")
        .generalized_force
        .to_vec();
        for row in 0..6 {
            let fd = (fp[row] - fm[row]) / (2.0 * eps);
            let err = (fd - b_ana[6 * row + col]).abs();
            max_err = max_err.max(err);
        }
    }
    assert!(
        max_err <= 1.0e-7,
        "analytical 6x6 free bias Jacobian disagrees with RNEA central FD: max_err={max_err:.3e}"
    );
}

#[test]
fn g0_fwdinv_35_dof_g1_standing_with_contacts_pd_damping_and_free_prop() {
    let model = build_g1_35dof_plus_free_prop();
    let nv = model.dof_count(); // 35 (G1 humanoid) + 6 (standalone spinning free prop) = 41
    let nq = model.qpos_count();
    let h = 0.002;

    let mut qpos = model.neutral_qpos();
    // Pelvis standing pose at z = 0.80 m with slight tilt.
    qpos[2] = 0.80;
    let pelvis_q = unit_quat_from_raw(0.996, 0.03, -0.05, 0.06);
    qpos[3..7].copy_from_slice(&pelvis_q);
    for i in 7..36 {
        qpos[i] = 0.03 * ((i as f64) * 0.73).sin();
    }
    // Standalone free prop pose & orientation.
    let prop_qa = model
        .qpos_adr(model.link_count() - 2)
        .expect("prop qpos adr");
    qpos[prop_qa] = 1.2;
    qpos[prop_qa + 1] = -0.5;
    qpos[prop_qa + 2] = 1.1;
    let prop_q = unit_quat_from_raw(0.72, -0.31, 0.44, 0.43);
    qpos[prop_qa + 3..prop_qa + 7].copy_from_slice(&prop_q);

    let mut qvel = vec![0.0; nv];
    for (i, slot) in qvel.iter_mut().enumerate().take(35) {
        *slot = 0.45 * ((i as f64) * 0.61 + 0.2).cos();
    }
    // High spin on decoupled standalone prop (DoFs 35..41).
    qvel[35] = 0.8;
    qvel[36] = -0.6;
    qvel[37] = 0.3;
    qvel[38] = 4.0;
    qvel[39] = 65.0;
    qvel[40] = -3.5;

    let q_ref = model.neutral_qpos();
    let mut q_des = model.neutral_qpos();
    for i in 7..36 {
        q_des[i] = qpos[i] - 0.005 * ((i as f64) * 0.37).cos();
    }
    let mut disp_p = vec![0.0; nv];
    let mut disp_a = vec![0.0; nv];
    differentiate_pos_into(&model, &q_ref, &qpos, 1.0, &mut disp_p).expect("disp_p");
    differentiate_pos_into(&model, &q_des, &qpos, 1.0, &mut disp_a).expect("disp_a");

    let mut art_ws = ArticulatedWorkspace::new(&model);
    let zero_acc = vec![0.0; nv];
    let zero_w = vec![zero_wrench(); model.link_count()];
    let bias = inverse_dynamics_into(
        &model,
        BaseState::stationary(Se3::identity()),
        &qpos,
        &qvel,
        &zero_acc,
        Vec3::new(0.0, 0.0, -9.81),
        &zero_w,
        &mut art_ws,
    )
    .expect("RNEA bias")
    .generalized_force
    .to_vec();

    let mut qfrc_applied = vec![0.0; nv];
    let mut qfrc_passive_other = vec![0.0; nv];
    let mut qfrc_act_other = vec![0.0; nv];
    let mut k_passive = vec![0.0; nv];
    let mut d_passive = vec![0.0; nv];
    let mut kp_act = vec![0.0; nv];
    let mut kd_act = vec![0.0; nv];
    for i in 0..nv {
        qfrc_applied[i] = 3.5 * ((i as f64) * 1.13 - 0.4).sin();
        qfrc_passive_other[i] = 0.25 * ((i as f64) * 0.41).cos();
        qfrc_act_other[i] = if i >= 6 && i < 35 {
            1.2 * ((i as f64) * 0.87).sin()
        } else {
            0.0
        };
        if i >= 6 && i < 35 {
            k_passive[i] = 18.0 + (i % 5) as f64 * 4.0;
            d_passive[i] = 1.4 + (i % 4) as f64 * 0.3;
            kp_act[i] = 900.0 + (i % 6) as f64 * 180.0;
            kd_act[i] = 22.0 + (i % 5) as f64 * 3.5;
        }
    }
    // Slight damping on standalone free prop + two negative gains to exercise SPD clamping in fwdinv.
    d_passive[38] = 0.08;
    d_passive[39] = 0.08;
    d_passive[40] = 0.08;
    k_passive[9] = -12.0;
    d_passive[15] = -0.4;
    kp_act[24] = -25.0;

    // 8 unilateral ground foot contacts (4 left foot + 4 right foot, with stiff refsafe clamping)
    // plus 2 bilateral posture equality rows on the humanoid (tree 0, DoFs 0..35).
    let foot_dofs: [&[usize]; 10] = [
        &[2, 6, 9, 10],
        &[2, 6, 9, 11],
        &[2, 7, 10, 11],
        &[0, 2, 6, 10],
        &[2, 12, 15, 16],
        &[2, 12, 15, 17],
        &[2, 13, 16, 17],
        &[1, 2, 12, 16],
        &[18, 19],
        &[21, 28],
    ];
    let foot_jacs: [&[f64]; 10] = [
        &[1.0, -0.35, -0.28, 0.14],
        &[1.0, -0.30, -0.22, -0.11],
        &[1.0, 0.18, 0.15, 0.09],
        &[0.12, 1.0, -0.25, 0.10],
        &[1.0, -0.34, -0.27, 0.13],
        &[1.0, -0.29, -0.21, -0.12],
        &[1.0, -0.17, 0.16, -0.08],
        &[-0.10, 1.0, -0.24, 0.11],
        &[1.0, -0.5],
        &[0.6, -0.6],
    ];
    let mut constraints = Vec::with_capacity(10);
    for r in 0..10 {
        let is_unil = r < 8;
        constraints.push(CompliantConstraintRow {
            dof_indices: foot_dofs[r],
            jacobian: foot_jacs[r],
            // Mix active (pushing into ground) and inactive (lifting off) unilateral contacts.
            reference_accel: if r % 3 == 0 { -60.0 } else { 40.0 },
            resistance: 0.05 + 0.004 * (r as f64),
            stiffness: if r < 4 { 1.5e6 } else { 5.0e3 },
            damping: 120.0,
            impedance: 0.9,
            timeconst: 0.002,
            min_resistance: 1.0e-4,
            is_unilateral: is_unil,
            force_lower: if is_unil { 0.0 } else { f64::NEG_INFINITY },
            force_upper: f64::INFINITY,
        });
    }

    // Cross-branch tendon couplings bridging left leg <-> right leg and waist <-> arms.
    let couplings = [
        CrossBranchCoupling {
            dof_indices: &[9, 15],
            jacobian: &[0.75, -0.75],
            displacement: 0.025,
            armature: 0.0,
            stiffness: 650.0,
            damping: 9.0,
            is_actuation: false,
        },
        CrossBranchCoupling {
            dof_indices: &[20, 24, 31],
            jacobian: &[0.5, -0.4, 0.4],
            displacement: -0.018,
            armature: 0.0,
            stiffness: 420.0,
            damping: 6.5,
            is_actuation: true,
        },
    ];

    let mut metric_ws = DiscreteMetricWorkspace::new(&model, 16).expect("metric_ws");
    let mut inv_ws = InverseDiscreteWorkspace::for_model(&model, 16);
    let mut qpos_next = vec![0.0; nq];
    let mut qvel_next = vec![0.0; nv];
    let mut qacc_buf = vec![0.0; nv];
    let mut qfrc_inv = vec![0.0; nv];

    for integrator in [
        ArticulatedIntegrator::DiscreteMetric,
        ArticulatedIntegrator::ImplicitFast,
    ] {
        // Case A: pure tree-sparse backbone (zero fill-in).
        let inputs_tree = DiscreteMetricInputs {
            timestep: h,
            integrator,
            qfrc_applied: &qfrc_applied,
            qfrc_bias: &bias,
            qfrc_passive_other: &qfrc_passive_other,
            qfrc_act_other: &qfrc_act_other,
            passive_stiffness: &k_passive,
            passive_displacement: &disp_p,
            passive_damping: &d_passive,
            act_stiffness: &kp_act,
            act_displacement: &disp_a,
            act_damping: &kd_act,
            cross_couplings: &[],
            constraints: &constraints,
            tree_awake: None,
            refsafe_enabled: true,
            constraint_tolerance: 1.0e-12,
        };
        let (fwd, inv, fi) = forward_inverse_check_into(
            &model,
            &qpos,
            &qvel,
            &inputs_tree,
            1.0e-11,
            &mut art_ws,
            &mut metric_ws,
            &mut inv_ws,
            &mut qpos_next,
            &mut qvel_next,
            &mut qacc_buf,
            &mut qfrc_inv,
        )
        .expect("tree-sparse fwdinv");
        assert_eq!(fwd.backend, FactorBackend::TreeSparseLdlt);
        assert_eq!(inv.backend, FactorBackend::TreeSparseLdlt);
        assert_eq!(fwd.gyro_patches_applied, 1);
        assert_eq!(inv.gyro_patches_applied, 1);
        assert_eq!(fwd.refsafe_clamped_rows, 4);
        assert!(fwd.active_constraints >= 3);
        assert!(fwd.active_constraints < constraints.len());
        assert_eq!(fwd.active_constraints, inv.active_constraints);
        assert_eq!(fwd.spd_clamps.total(), 3);
        assert!(
            fi.passed && fi.linf_abs_err <= 1.0e-11,
            "tree-sparse {integrator:?} fwdinv failed: err={:.3e} at dof {}",
            fi.linf_abs_err,
            fi.max_dof_index
        );

        // Case B: cross-branch tendons trigger dense Cholesky fallback.
        let inputs_cross = DiscreteMetricInputs {
            cross_couplings: &couplings,
            ..inputs_tree
        };
        let (fwd_c, inv_c, fi_c) = forward_inverse_check_into(
            &model,
            &qpos,
            &qvel,
            &inputs_cross,
            1.0e-11,
            &mut art_ws,
            &mut metric_ws,
            &mut inv_ws,
            &mut qpos_next,
            &mut qvel_next,
            &mut qacc_buf,
            &mut qfrc_inv,
        )
        .expect("cross-branch fwdinv");
        assert_eq!(fwd_c.backend, FactorBackend::DenseCholesky);
        assert_eq!(inv_c.backend, FactorBackend::DenseCholesky);
        assert_eq!(fwd_c.gyro_patches_applied, 1);
        assert_eq!(inv_c.gyro_patches_applied, 1);
        assert!(
            fi_c.passed && fi_c.linf_abs_err <= 1.0e-11,
            "cross-branch {integrator:?} fwdinv failed: err={:.3e} at dof {}",
            fi_c.linf_abs_err,
            fi_c.max_dof_index
        );

        // Verify velocity-differenced discrete_qacc_from_velocities + owning inverse_discrete_step.
        let mut qacc_fd = vec![0.0; nv];
        discrete_qacc_from_velocities(&qvel, &qvel_next, h, &mut qacc_fd).expect("discrete_qacc");
        let (qfrc_owned, inv_owned) =
            inverse_discrete_step(&model, &qpos, &qvel, &qacc_buf, &inputs_cross).expect("owned");
        assert_eq!(inv_owned.gyro_patches_applied, 1);
        let fi_owned = check_fwdinv(&qfrc_owned, &qfrc_applied, 1.0e-11).expect("check_fwdinv");
        assert!(fi_owned.passed);
    }

    // Case C: constraint touching the standalone free prop disables its local gyro overwrite cleanly.
    let mut constraints_with_prop = constraints.clone();
    constraints_with_prop.push(CompliantConstraintRow {
        dof_indices: &[37],
        jacobian: &[1.0],
        reference_accel: 2.0,
        resistance: 0.05,
        stiffness: 1.0e4,
        damping: 20.0,
        impedance: 0.9,
        timeconst: 0.002,
        min_resistance: 1.0e-4,
        is_unilateral: true,
        force_lower: 0.0,
        force_upper: f64::INFINITY,
    });
    let inputs_coupled_prop = DiscreteMetricInputs {
        timestep: h,
        integrator: ArticulatedIntegrator::DiscreteMetric,
        qfrc_applied: &qfrc_applied,
        qfrc_bias: &bias,
        qfrc_passive_other: &qfrc_passive_other,
        qfrc_act_other: &qfrc_act_other,
        passive_stiffness: &k_passive,
        passive_displacement: &disp_p,
        passive_damping: &d_passive,
        act_stiffness: &kp_act,
        act_displacement: &disp_a,
        act_damping: &kd_act,
        cross_couplings: &[],
        constraints: &constraints_with_prop,
        tree_awake: None,
        refsafe_enabled: true,
        constraint_tolerance: 1.0e-12,
    };
    let (fwd_p, inv_p, fi_p) = forward_inverse_check_into(
        &model,
        &qpos,
        &qvel,
        &inputs_coupled_prop,
        1.0e-11,
        &mut art_ws,
        &mut metric_ws,
        &mut inv_ws,
        &mut qpos_next,
        &mut qvel_next,
        &mut qacc_buf,
        &mut qfrc_inv,
    )
    .expect("coupled prop fwdinv");
    assert_eq!(fwd_p.gyro_patches_applied, 0);
    assert_eq!(inv_p.gyro_patches_applied, 0);
    assert!(fi_p.passed && fi_p.linf_abs_err <= 1.0e-11);

    // Case D: explicit multi-stage integrators are cleanly refused by inverse_discrete_step.
    for bad in [
        ArticulatedIntegrator::ExplicitLieMidpoint,
        ArticulatedIntegrator::Rkmk4,
    ] {
        let bad_inputs = DiscreteMetricInputs {
            integrator: bad,
            ..inputs_coupled_prop
        };
        let err = inverse_discrete_step_into(
            &model,
            &qpos,
            &qvel,
            &qacc_buf,
            &bad_inputs,
            &mut art_ws,
            &mut metric_ws,
            &mut inv_ws,
            &mut qfrc_inv,
        )
        .expect_err("explicit integrator must refuse discrete inverse");
        assert_eq!(
            err,
            DiscreteMetricError::UnsupportedIntegrator { integrator: bad }
        );
    }
}

#[test]
fn g0_first_law_energy_ledger_exact_closure_and_oh_numerical_loss() {
    let model = build_serial_revolute_arm(3);
    let nv = 3;
    let mut art_ws = ArticulatedWorkspace::new(&model);
    let mut ws = DiscreteMetricWorkspace::new(&model, 2).expect("ws");
    let zeros = [0.0; 3];
    let k_passive = [120.0, 80.0, 50.0];
    let d_passive = [0.4, 0.3, 0.2];
    let kp_act = [40.0, 30.0, 20.0];
    let kd_act = [0.15, 0.1, 0.08];
    let horizon = 0.16;

    let mut cumulative_losses = Vec::new();
    for n_steps in [160usize, 320, 640, 1280] {
        let h = horizon / (n_steps as f64);
        let mut q = [0.35, -0.25, 0.20];
        let mut v = [-0.9, 1.1, -0.7];
        let mut q_next = [0.0; 3];
        let mut v_next = [0.0; 3];
        let mut total_num_loss = 0.0_f64;
        let mut max_residual = 0.0_f64;

        for _ in 0..n_steps {
            let coupling_disp = 0.6 * q[0] - 0.5 * q[2];
            let couplings = [CrossBranchCoupling {
                dof_indices: &[0, 2],
                jacobian: &[0.6, -0.5],
                displacement: coupling_disp,
                armature: 0.0,
                stiffness: 35.0,
                damping: 0.2,
                is_actuation: false,
            }];
            let inputs = DiscreteMetricInputs {
                timestep: h,
                integrator: ArticulatedIntegrator::DiscreteMetric,
                qfrc_applied: &zeros,
                qfrc_bias: &zeros,
                qfrc_passive_other: &zeros,
                qfrc_act_other: &zeros,
                passive_stiffness: &k_passive,
                passive_displacement: &q,
                passive_damping: &d_passive,
                act_stiffness: &kp_act,
                act_displacement: &q,
                act_damping: &kd_act,
                cross_couplings: &couplings,
                constraints: &[],
                tree_awake: None,
                refsafe_enabled: true,
                constraint_tolerance: DEFAULT_CONSTRAINT_TOL,
            };
            let receipt = step_discrete_metric_into(
                &model,
                &q,
                &v,
                &inputs,
                &mut art_ws,
                &mut ws,
                &mut q_next,
                &mut v_next,
            )
            .expect("step");

            let e = receipt.energy;
            assert!(e.physical_dissipation_j >= 0.0);
            assert!(
                e.numerical_loss_j >= 0.0,
                "DiscreteMetric numerical loss must be >= 0, got {}",
                e.numerical_loss_j
            );
            assert!(
                e.energy_residual_j.abs() <= 1.0e-12,
                "energy residual {} exceeded 1e-12 J",
                e.energy_residual_j
            );
            assert_eq!(e.external_work_j, 0.0);
            // Honest booking into frozen Component v1 Receipt.
            assert_eq!(
                receipt.port_receipt.numerical_loss_j.to_bits(),
                e.numerical_loss_j.to_bits()
            );
            assert_eq!(
                receipt.port_receipt.dissipated_j.to_bits(),
                e.physical_dissipation_j.to_bits()
            );
            assert_eq!(
                receipt.port_receipt.stored_change_j.to_bits(),
                e.stored_change_j.to_bits()
            );

            max_residual = max_residual.max(e.energy_residual_j.abs());
            total_num_loss += e.numerical_loss_j;
            q = q_next;
            v = v_next;
        }
        assert!(max_residual <= 1.0e-12);
        assert!(total_num_loss > 0.0);
        cumulative_losses.push(total_num_loss);
    }

    // Halving h halves cumulative numerical dissipation -> O(h) ratio near 2.0.
    for pair in cumulative_losses.windows(2) {
        let ratio = pair[0] / pair[1];
        assert!(
            ratio > 1.75 && ratio < 2.25,
            "expected O(h) halving ratio ~2.0, got {ratio:.4} ({:.6e} -> {:.6e})",
            pair[0],
            pair[1]
        );
    }

    // Also verify exact first-law closure under ImplicitFast with active contact & negative gain.
    let q = [0.2, -0.15, 0.1];
    let v = [0.5, -0.4, 0.3];
    let mut qn = [0.0; 3];
    let mut vn = [0.0; 3];
    let k_mixed = [120.0, -15.0, 80.0];
    let d_mixed = [0.5, 0.4, -0.1];
    let tau = [1.5, -0.8, 0.6];
    let con = [CompliantConstraintRow {
        dof_indices: &[0, 1],
        jacobian: &[1.0, -0.5],
        reference_accel: -4.0,
        resistance: 0.03,
        stiffness: 1.0e5,
        damping: 50.0,
        impedance: 0.9,
        timeconst: 0.002,
        min_resistance: 1.0e-4,
        is_unilateral: true,
        force_lower: 0.0,
        force_upper: f64::INFINITY,
    }];
    let zero_w = vec![zero_wrench(); nv];
    let bias = inverse_dynamics_into(
        &model,
        BaseState::stationary(Se3::identity()),
        &q,
        &v,
        &zeros,
        Vec3::new(0.0, 0.0, -9.81),
        &zero_w,
        &mut art_ws,
    )
    .expect("bias")
    .generalized_force
    .to_vec();
    let inputs_if = DiscreteMetricInputs {
        timestep: 0.002,
        integrator: ArticulatedIntegrator::ImplicitFast,
        qfrc_applied: &tau,
        qfrc_bias: &bias,
        qfrc_passive_other: &zeros,
        qfrc_act_other: &zeros,
        passive_stiffness: &k_mixed,
        passive_displacement: &q,
        passive_damping: &d_mixed,
        act_stiffness: &zeros,
        act_displacement: &zeros,
        act_damping: &zeros,
        cross_couplings: &[],
        constraints: &con,
        tree_awake: None,
        refsafe_enabled: true,
        constraint_tolerance: DEFAULT_CONSTRAINT_TOL,
    };
    let rec_if = step_discrete_metric_into(
        &model,
        &q,
        &v,
        &inputs_if,
        &mut art_ws,
        &mut ws,
        &mut qn,
        &mut vn,
    )
    .expect("ImplicitFast ledger step");
    assert!(
        rec_if.energy.energy_residual_j.abs() <= 1.0e-12,
        "ImplicitFast energy residual {} exceeded 1e-12 J",
        rec_if.energy.energy_residual_j
    );
}

#[test]
fn g0_refsafe_unilateral_anti_rebound_clamps_spurious_bounce() {
    let h = 0.002;
    let k0 = 2.0e6;
    let b0 = 200.0;
    let imp = 0.9;
    let r0 = (1.0 - imp) / imp;

    let clamped = compute_refsafe_factor(RefsafeInput {
        timestep: h,
        stiffness_k: k0,
        damping_b: b0,
        impedance: imp,
        timeconst: 0.002,
        resistance_r: r0,
        min_resistance: 1.0e-9,
        is_unilateral: true,
        refsafe_enabled: true,
    })
    .expect("refsafe clamped");
    assert!(clamped.clamped);
    assert!(clamped.unclamped_restitution > 0.7);
    assert_eq!(clamped.effective_restitution, 0.0);
    assert!(
        h * h * clamped.stiffness_eff * imp <= 1.0,
        "strict IEEE-754 anti-rebound bound violated: {}",
        h * h * clamped.stiffness_eff * imp
    );
    let fmax = MAX_IMPEDANCE * (1.0 - imp) / (imp * (1.0 - MAX_IMPEDANCE));
    assert!(clamped.damping_eff <= (fmax - 2.0) / h + 1e-12);

    // Bilateral, refsafe_enabled=false, and direct timeconst<=0 stay unclamped.
    for (is_unil, enabled, tc) in [
        (false, true, 0.002),
        (true, false, 0.002),
        (true, true, -2000.0),
    ] {
        let res = compute_refsafe_factor(RefsafeInput {
            timestep: h,
            stiffness_k: k0,
            damping_b: b0,
            impedance: imp,
            timeconst: tc,
            resistance_r: r0,
            min_resistance: 1.0e-9,
            is_unilateral: is_unil,
            refsafe_enabled: enabled,
        })
        .expect("refsafe unclamped");
        assert!(!res.clamped);
        assert_eq!(res.stiffness_eff, k0);
        assert_eq!(res.damping_eff, b0);
        assert!(res.effective_restitution > 0.7);
    }

    // Dynamical 1-DoF prismatic impact against a stiff unilateral floor:
    // mass m=1, v0=-2 m/s, penetration pos = h * v0 = -0.004 m after one free step.
    let slider = ArticulatedModel::new(vec![Link::new(
        "block",
        None,
        Se3::identity(),
        JointModel::prismatic(Vec3::new(0.0, 0.0, 1.0), None).expect("z prism"),
        SpatialInertia::new(1.0, zero_vec3(), diag_mat3(0.1, 0.1, 0.1)).expect("inertia"),
    )])
    .expect("slider");
    let mut art_ws = ArticulatedWorkspace::new(&slider);
    let mut ws = DiscreteMetricWorkspace::new(&slider, 1).expect("ws");
    let q0 = [-0.004]; // 4 mm penetration (d = -0.004)
    let v0 = [-2.0];
    let z1 = [0.0];

    let step_impact = |refsafe_enabled: bool,
                       art_ws: &mut ArticulatedWorkspace,
                       ws: &mut DiscreteMetricWorkspace|
     -> f64 {
        let rs = compute_refsafe_factor(RefsafeInput {
            timestep: h,
            stiffness_k: k0,
            damping_b: 10.0,
            impedance: imp,
            timeconst: 0.002,
            resistance_r: r0,
            min_resistance: 1.0e-9,
            is_unilateral: true,
            refsafe_enabled,
        })
        .expect("rs");
        // MuJoCo reference acceleration: aref = -B_eff * v - K_eff * imp * pos
        let aref = -rs.damping_eff * v0[0] - rs.stiffness_eff * imp * q0[0];
        let con = [CompliantConstraintRow {
            dof_indices: &[0],
            jacobian: &[1.0],
            reference_accel: aref,
            resistance: r0,
            stiffness: k0,
            damping: 10.0,
            impedance: imp,
            timeconst: 0.002,
            min_resistance: 1.0e-9,
            is_unilateral: true,
            force_lower: 0.0,
            force_upper: f64::INFINITY,
        }];
        let inputs = DiscreteMetricInputs {
            timestep: h,
            integrator: ArticulatedIntegrator::DiscreteMetric,
            qfrc_applied: &z1,
            qfrc_bias: &z1,
            qfrc_passive_other: &z1,
            qfrc_act_other: &z1,
            passive_stiffness: &z1,
            passive_displacement: &z1,
            passive_damping: &z1,
            act_stiffness: &z1,
            act_displacement: &z1,
            act_damping: &z1,
            cross_couplings: &[],
            constraints: &con,
            tree_awake: None,
            refsafe_enabled,
            constraint_tolerance: DEFAULT_CONSTRAINT_TOL,
        };
        let mut qn = [0.0];
        let mut vn = [0.0];
        step_discrete_metric_into(&slider, &q0, &v0, &inputs, art_ws, ws, &mut qn, &mut vn)
            .expect("impact step");
        vn[0]
    };

    let v_unclamped = step_impact(false, &mut art_ws, &mut ws);
    let v_clamped = step_impact(true, &mut art_ws, &mut ws);
    assert!(
        v_unclamped > 1.0,
        "unclamped stiff contact expected strong spurious rebound, got v={v_unclamped}"
    );
    assert!(
        v_clamped <= 0.0,
        "refsafe must suppress spurious upward rebound: v_clamped={v_clamped}, v_unclamped={v_unclamped}"
    );
}

#[test]
fn g0_spd_clamping_keeps_metric_positive_definite_and_preserves_explicit_force() {
    let model = build_serial_revolute_arm(2);
    let mut art_ws = ArticulatedWorkspace::new(&model);
    let mut ws = DiscreteMetricWorkspace::new(&model, 0).expect("ws");
    let mut inv_ws = InverseDiscreteWorkspace::for_model(&model, 0);

    let q = [0.15, -0.22];
    let v = [0.4, -0.35];
    let z2 = [0.0; 2];
    let tau = [1.2, -0.7];
    // Strongly negative stiffness/damping that would make un-clamped M + hD + h^2K indefinite.
    let k_neg = [-1.0e5, -8.0e4];
    let d_neg = [-500.0, -400.0];
    let kp_neg = [-6.0e4, -5.0e4];
    let kd_neg = [-300.0, -250.0];
    let neg_coupling = [CrossBranchCoupling {
        dof_indices: &[0, 1],
        jacobian: &[1.0, -1.0],
        displacement: q[0] - q[1],
        armature: 0.0,
        stiffness: -4.0e4,
        damping: -150.0,
        is_actuation: false,
    }];

    let inputs = DiscreteMetricInputs {
        timestep: 0.002,
        integrator: ArticulatedIntegrator::DiscreteMetric,
        qfrc_applied: &tau,
        qfrc_bias: &z2,
        qfrc_passive_other: &z2,
        qfrc_act_other: &z2,
        passive_stiffness: &k_neg,
        passive_displacement: &q,
        passive_damping: &d_neg,
        act_stiffness: &kp_neg,
        act_displacement: &q,
        act_damping: &kd_neg,
        cross_couplings: &neg_coupling,
        constraints: &[],
        tree_awake: None,
        refsafe_enabled: true,
        constraint_tolerance: DEFAULT_CONSTRAINT_TOL,
    };
    let mut qn = [0.0; 2];
    let mut vn = [0.0; 2];
    let mut qacc = [0.0; 2];
    let mut qfrc_inv = [0.0; 2];

    let (fwd, _inv, fi) = forward_inverse_check_into(
        &model,
        &q,
        &v,
        &inputs,
        1.0e-10,
        &mut art_ws,
        &mut ws,
        &mut inv_ws,
        &mut qn,
        &mut vn,
        &mut qacc,
        &mut qfrc_inv,
    )
    .expect("clamped SPD system succeeds");

    assert_eq!(fwd.spd_clamps.passive_stiffness, 2);
    assert_eq!(fwd.spd_clamps.passive_damping, 2);
    assert_eq!(fwd.spd_clamps.actuation_stiffness, 2);
    assert_eq!(fwd.spd_clamps.actuation_damping, 2);
    assert_eq!(fwd.spd_clamps.coupling_stiffness, 1);
    assert_eq!(fwd.spd_clamps.coupling_damping, 1);
    assert_eq!(fwd.spd_clamps.total(), 10);
    // All negative terms clamped -> metric equals raw SPD mass matrix M, shifts are 0.
    assert_eq!(ws.metric_sparse().values(), ws.raw_mass().values());
    assert_eq!(ws.efm_c(), &[0.0, 0.0]);
    assert_eq!(ws.efm_ca(), &[0.0, 0.0]);

    // Verify full signed explicit forces actually drove M * qacc.
    let mut ma = [0.0; 2];
    ws.raw_mass().mul_vec_into(&qacc, &mut ma).expect("mul");
    let jv = v[0] - v[1];
    let f_coup = -neg_coupling[0].stiffness * (q[0] - q[1]) - neg_coupling[0].damping * jv;
    let f_exp = [
        tau[0] - (k_neg[0] + kp_neg[0]) * q[0] - (d_neg[0] + kd_neg[0]) * v[0] + f_coup,
        tau[1] - (k_neg[1] + kp_neg[1]) * q[1] - (d_neg[1] + kd_neg[1]) * v[1] - f_coup,
    ];
    for i in 0..2 {
        assert!(
            (ma[i] - f_exp[i]).abs() <= 1.0e-10,
            "negative force not retained explicitly at dof {i}: ma={}, expected={}",
            ma[i],
            f_exp[i]
        );
    }
    assert!(fi.passed);
}

#[test]
fn g1_all_four_integrators_rkmk4_fourth_order_and_fs_time_parity() {
    // 1. Harmonic oscillator convergence across all 4 ArticulatedIntegrator variants:
    //    I = 1.0, k = 16.0 (omega = 4 rad/s), q(0) = 1.0, v(0) = 0.0 -> q(T) = cos(4 T).
    let osc = build_single_revolute_arm(1.0);
    let mut art_ws = ArticulatedWorkspace::new(&osc);
    let mut ws = DiscreteMetricWorkspace::new(&osc, 0).expect("ws");
    let t_end = 0.25_f64;
    let q_exact = (4.0_f64 * t_end).cos();
    let z1 = [0.0];
    let k1 = [16.0];

    let run_osc = |integrator: ArticulatedIntegrator,
                   n_steps: usize,
                   art_ws: &mut ArticulatedWorkspace,
                   ws: &mut DiscreteMetricWorkspace|
     -> f64 {
        let h = t_end / (n_steps as f64);
        let mut q = [1.0];
        let mut v = [0.0];
        let mut qn = [0.0];
        let mut vn = [0.0];
        for s in 0..n_steps {
            let params = UnifiedStepParams {
                integrator,
                time: (s as f64) * h,
                timestep: h,
                base: BaseState::stationary(Se3::identity()),
                gravity_world: zero_vec3(),
                qpos_ref: &z1,
                qpos_des: &z1,
                qfrc_applied: &z1,
                passive_stiffness: &k1,
                passive_damping: &z1,
                act_stiffness: &z1,
                act_damping: &z1,
                constraints: &[],
                refsafe_enabled: true,
            };
            step_integrator_into(&osc, &q, &v, &params, art_ws, ws, &mut qn, &mut vn)
                .expect("osc step");
            q = qn;
            v = vn;
        }
        (q[0] - q_exact).abs()
    };

    let err_dm_1 = run_osc(
        ArticulatedIntegrator::DiscreteMetric,
        80,
        &mut art_ws,
        &mut ws,
    );
    let err_dm_2 = run_osc(
        ArticulatedIntegrator::DiscreteMetric,
        160,
        &mut art_ws,
        &mut ws,
    );
    assert!(err_dm_1 / err_dm_2 > 1.8 && err_dm_1 / err_dm_2 < 2.2);

    let err_if_1 = run_osc(
        ArticulatedIntegrator::ImplicitFast,
        80,
        &mut art_ws,
        &mut ws,
    );
    let err_if_2 = run_osc(
        ArticulatedIntegrator::ImplicitFast,
        160,
        &mut art_ws,
        &mut ws,
    );
    assert!(err_if_2 < err_if_1);

    let err_em_1 = run_osc(
        ArticulatedIntegrator::ExplicitLieMidpoint,
        40,
        &mut art_ws,
        &mut ws,
    );
    let err_em_2 = run_osc(
        ArticulatedIntegrator::ExplicitLieMidpoint,
        80,
        &mut art_ws,
        &mut ws,
    );
    assert!(err_em_1 / err_em_2 > 3.7 && err_em_1 / err_em_2 < 4.3);

    let err_rk_1 = run_osc(ArticulatedIntegrator::Rkmk4, 16, &mut art_ws, &mut ws);
    let err_rk_2 = run_osc(ArticulatedIntegrator::Rkmk4, 32, &mut art_ws, &mut ws);
    assert!(
        err_rk_1 / err_rk_2 > 15.0 && err_rk_1 / err_rk_2 < 17.0,
        "RKMK4 expected 4th-order ratio ~16, got {:.3}",
        err_rk_1 / err_rk_2
    );

    // 2. Direct parity between step_rkmk4_into on a JointKind::Free body and fs-time's
    //    rkmk4_rigid_body_step (Bortz-corrected SO(3) stepper from bead .7).
    let inertia_diag = Vec3::new(0.015, 0.028, 0.038);
    let free = build_free_body(
        2.0,
        zero_vec3(),
        diag_mat3(inertia_diag.x, inertia_diag.y, inertia_diag.z),
    );
    let mut free_art_ws = ArticulatedWorkspace::new(&free);
    let mut free_ws = DiscreteMetricWorkspace::new(&free, 0).expect("free_ws");

    let q0_quat = unit_quat_from_raw(0.7, -0.3, 0.5, 0.412_310_562_561_766);
    let mut r_ref = So3::try_from_quat(Quat {
        w: q0_quat[0],
        x: q0_quat[1],
        y: q0_quat[2],
        z: q0_quat[3],
    })
    .expect("r0");
    let mut w_ref = Vec3::new(11.0, -17.5, 8.3);

    let mut q_free = [
        0.0, 0.0, 0.0, q0_quat[0], q0_quat[1], q0_quat[2], q0_quat[3],
    ];
    let mut v_free = [0.0, 0.0, 0.0, w_ref.x, w_ref.y, w_ref.z];
    let mut qn_free = [0.0; 7];
    let mut vn_free = [0.0; 6];
    let h_rot = 0.005;
    let z6 = [0.0; 6];
    let q_neutral = free.neutral_qpos();

    for step in 0..40 {
        (r_ref, w_ref) =
            rkmk4_free_rigid_body_step(r_ref, w_ref, inertia_diag, h_rot).expect("fs-time rkmk4");
        let params = UnifiedStepParams {
            integrator: ArticulatedIntegrator::Rkmk4,
            time: (step as f64) * h_rot,
            timestep: h_rot,
            base: BaseState::stationary(Se3::identity()),
            gravity_world: zero_vec3(),
            qpos_ref: &q_neutral,
            qpos_des: &q_neutral,
            qfrc_applied: &z6,
            passive_stiffness: &z6,
            passive_damping: &z6,
            act_stiffness: &z6,
            act_damping: &z6,
            constraints: &[],
            refsafe_enabled: true,
        };
        step_integrator_into(
            &free,
            &q_free,
            &v_free,
            &params,
            &mut free_art_ws,
            &mut free_ws,
            &mut qn_free,
            &mut vn_free,
        )
        .expect("articulated rkmk4");
        q_free = qn_free;
        v_free = vn_free;
    }

    let q_ref = *r_ref.as_quat();
    let dot_q =
        (q_ref.w * q_free[3] + q_ref.x * q_free[4] + q_ref.y * q_free[5] + q_ref.z * q_free[6])
            .abs();
    assert!(
        (1.0 - dot_q) <= 1.0e-13,
        "RKMK4 SO(3) attitude diverged from fs-time rkmk4_rigid_body_step: 1 - |q.q_ref| = {:.3e}",
        1.0 - dot_q
    );
    assert!((v_free[3] - w_ref.x).abs() <= 1.0e-11);
    assert!((v_free[4] - w_ref.y).abs() <= 1.0e-11);
    assert!((v_free[5] - w_ref.z).abs() <= 1.0e-11);

    // 3. Chart radius guard rejects single steps >= pi rad.
    let huge_v = [0.0, 0.0, 0.0, 1000.0, 0.0, 0.0];
    let err = step_rkmk4_into(
        &free,
        0.0,
        0.01, // 10 rad >> pi
        &q_neutral,
        &huge_v,
        &mut free_ws,
        &mut qn_free,
        &mut vn_free,
        |_t, _q, _v, a_out| {
            a_out.fill(0.0);
            Ok(())
        },
    )
    .expect_err("must reject >= pi rotation vector inside chart");
    assert!(matches!(
        err,
        DiscreteMetricError::Rkmk4ChartRadiusExceeded { .. }
    ));
}

#[test]
fn g5_zero_warm_heap_allocations_stage_guards_and_determinism() {
    let model = build_g1_35dof_plus_free_prop();
    let nv = model.dof_count();
    let nq = model.qpos_count();
    let mut art_ws = ArticulatedWorkspace::new(&model);
    let mut metric_ws = DiscreteMetricWorkspace::new(&model, 8).expect("metric_ws");
    let mut inv_ws = InverseDiscreteWorkspace::for_model(&model, 8);

    // Stage ordering guards.
    let z = vec![0.0; nv];
    let q0 = model.neutral_qpos();
    let err_vel = metric_ws
        .stage_velocity(&z, &z, &z, &z, &z, &[])
        .expect_err("stage_velocity before stage_position");
    assert_eq!(
        err_vel,
        DiscreteMetricError::InvalidStageOrder {
            expected: "Position",
            actual: MetricStage::Idle,
        }
    );
    metric_ws
        .stage_position(0.002, ArticulatedIntegrator::DiscreteMetric, &z)
        .expect("pos");
    let err_act = metric_ws
        .stage_actuation(
            &q0,
            &z,
            &z,
            &z,
            &z,
            &z,
            &[],
            &[],
            None,
            model.tree_count(),
            false,
        )
        .expect_err("stage_actuation before stage_velocity");
    assert_eq!(
        err_act,
        DiscreteMetricError::InvalidStageOrder {
            expected: "Velocity",
            actual: MetricStage::Position,
        }
    );
    crba_into(&model, &q0, &mut art_ws, metric_ws.raw_mass_mut()).expect("crba");
    metric_ws
        .stage_velocity(&z, &z, &z, &z, &z, &[])
        .expect("vel");
    metric_ws
        .stage_actuation(
            &q0,
            &z,
            &z,
            &z,
            &z,
            &z,
            &[],
            &[],
            None,
            model.tree_count(),
            false,
        )
        .expect("act unfactored");
    let mut solve_out = vec![0.0; nv];
    let err_solve = metric_ws
        .solve_symmetric_into(&z, &mut solve_out)
        .expect_err("solve_symmetric_into on unfactored metric");
    assert_eq!(
        err_solve,
        DiscreteMetricError::InvalidStageOrder {
            expected: "ActuationFactored",
            actual: MetricStage::ActuationUnfactored,
        }
    );

    // Prepare warm inputs.
    let mut v0 = vec![0.0; nv];
    let mut tau = vec![0.0; nv];
    let mut kp = vec![0.0; nv];
    let mut kd = vec![0.0; nv];
    for i in 0..nv {
        v0[i] = 0.2 * ((i as f64) * 0.5).sin();
        tau[i] = 1.1 * ((i as f64) * 0.8).cos();
        if i >= 6 && i < 35 {
            kp[i] = 500.0;
            kd[i] = 12.0;
        }
    }
    let couplings = [CrossBranchCoupling {
        dof_indices: &[9, 15],
        jacobian: &[0.5, -0.5],
        displacement: 0.01,
        armature: 0.0,
        stiffness: 200.0,
        damping: 4.0,
        is_actuation: false,
    }];
    let con = [CompliantConstraintRow {
        dof_indices: &[2, 9],
        jacobian: &[1.0, -0.25],
        reference_accel: -5.0,
        resistance: 0.03,
        stiffness: 5.0e5,
        damping: 40.0,
        impedance: 0.9,
        timeconst: 0.002,
        min_resistance: 1.0e-4,
        is_unilateral: true,
        force_lower: 0.0,
        force_upper: f64::INFINITY,
    }];
    let mut qn = vec![0.0; nq];
    let mut vn = vec![0.0; nv];
    let mut qacc = vec![0.0; nv];
    let mut qfrc_inv = vec![0.0; nv];
    let zero_w = vec![zero_wrench(); model.link_count()];
    let mut bias = vec![0.0; nv];

    let inv_ptr_before = {
        let r = inverse_dynamics_into(
            &model,
            BaseState::stationary(Se3::identity()),
            &q0,
            &v0,
            &z,
            Vec3::new(0.0, 0.0, -9.81),
            &zero_w,
            &mut art_ws,
        )
        .expect("warmup rnea");
        bias.copy_from_slice(r.generalized_force);
        r.generalized_force.as_ptr() as usize
    };
    let metric_snap_before = metric_ws.allocation_snapshot();
    let inv_snap_before = inv_ws.allocation_snapshot();

    let inputs = DiscreteMetricInputs {
        timestep: 0.002,
        integrator: ArticulatedIntegrator::DiscreteMetric,
        qfrc_applied: &tau,
        qfrc_bias: &bias,
        qfrc_passive_other: &z,
        qfrc_act_other: &z,
        passive_stiffness: &z,
        passive_displacement: &z,
        passive_damping: &z,
        act_stiffness: &kp,
        act_displacement: &z,
        act_damping: &kd,
        cross_couplings: &couplings,
        constraints: &con,
        tree_awake: None,
        refsafe_enabled: true,
        constraint_tolerance: DEFAULT_CONSTRAINT_TOL,
    };

    let mut first_q_bits = Vec::new();
    let mut first_v_bits = Vec::new();
    for iter in 0..25 {
        let (_fwd, _inv, fi) = forward_inverse_check_into(
            &model,
            &q0,
            &v0,
            &inputs,
            1.0e-11,
            &mut art_ws,
            &mut metric_ws,
            &mut inv_ws,
            &mut qn,
            &mut vn,
            &mut qacc,
            &mut qfrc_inv,
        )
        .expect("warm fwdinv");
        assert!(fi.passed);
        if iter == 0 {
            first_q_bits = qn.iter().map(|x| x.to_bits()).collect();
            first_v_bits = vn.iter().map(|x| x.to_bits()).collect();
        } else {
            let qb: Vec<u64> = qn.iter().map(|x| x.to_bits()).collect();
            let vb: Vec<u64> = vn.iter().map(|x| x.to_bits()).collect();
            assert_eq!(qb, first_q_bits, "bit-exact determinism violated on qpos");
            assert_eq!(vb, first_v_bits, "bit-exact determinism violated on qvel");
        }

        // Also run all 4 integrators via step_integrator_into without any reallocation.
        for lane in [
            ArticulatedIntegrator::DiscreteMetric,
            ArticulatedIntegrator::ImplicitFast,
            ArticulatedIntegrator::ExplicitLieMidpoint,
            ArticulatedIntegrator::Rkmk4,
        ] {
            let params = UnifiedStepParams {
                integrator: lane,
                time: 0.0,
                timestep: 0.0005,
                base: BaseState::stationary(Se3::identity()),
                gravity_world: Vec3::new(0.0, 0.0, -9.81),
                qpos_ref: &q0,
                qpos_des: &q0,
                qfrc_applied: &tau,
                passive_stiffness: &z,
                passive_damping: &z,
                act_stiffness: &z,
                act_damping: &z,
                constraints: &[],
                refsafe_enabled: true,
            };
            step_integrator_into(
                &model,
                &q0,
                &v0,
                &params,
                &mut art_ws,
                &mut metric_ws,
                &mut qn,
                &mut vn,
            )
            .expect("warm unified step");
        }
    }

    let inv_ptr_after = inverse_dynamics_into(
        &model,
        BaseState::stationary(Se3::identity()),
        &q0,
        &v0,
        &z,
        Vec3::new(0.0, 0.0, -9.81),
        &zero_w,
        &mut art_ws,
    )
    .expect("after rnea")
    .generalized_force
    .as_ptr() as usize;

    assert_eq!(metric_ws.allocation_snapshot(), metric_snap_before);
    assert_eq!(inv_ws.allocation_snapshot(), inv_snap_before);
    assert_eq!(inv_ptr_after, inv_ptr_before);
}

#[test]
fn discrete_metric_refuses_oversized_dual_alloc_and_grows_cleanly() {
    let inertia = SpatialInertia::new(
        1.0,
        Vec3::new(0.0, 0.0, 0.0),
        Mat3 {
            m: [0.1, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.1],
        },
    )
    .expect("inertia");
    let model = ArticulatedModel::new(vec![Link::new(
        "link",
        None,
        Se3::identity(),
        JointModel::free(),
        inertia,
    )])
    .expect("model");

    // 24,576 constraint rows would allocate ~9.66 GiB dense dual matrices; must fail closed.
    let err = DiscreteMetricWorkspace::new(&model, 24_576).err();
    assert!(matches!(
        err,
        Some(DiscreteMetricError::CapacityExceeded {
            field: "dual_a",
            required: 24_576,
            ..
        })
    ));

    // Dynamic growth doubles cleanly up to caller cap and stays zero-alloc once sized.
    let mut ws = DiscreteMetricWorkspace::new(&model, 16).expect("small ws");
    assert!(!ws.ensure_constraint_capacity(12, 256).expect("no grow"));
    assert!(ws.ensure_constraint_capacity(70, 256).expect("grows"));
    assert_eq!(ws.max_constraints(), 128);
    let snap = ws.allocation_snapshot();
    assert!(!ws.ensure_constraint_capacity(100, 256).expect("warm"));
    assert_eq!(ws.allocation_snapshot(), snap);
    assert!(matches!(
        ws.ensure_constraint_capacity(300, 256),
        Err(DiscreteMetricError::CapacityExceeded {
            field: "constraints",
            required: 300,
            capacity: 256,
        })
    ));
}

#[test]
fn discrete_metric_tree_awake_freezes_sleeping_tree_and_steps_awake_tree() {
    let inertia = SpatialInertia::new(
        2.0,
        Vec3::new(0.0, 0.0, 0.0),
        Mat3 {
            m: [0.2, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.2],
        },
    )
    .expect("inertia");
    let model = ArticulatedModel::new(vec![
        Link::new("t0", None, Se3::identity(), JointModel::free(), inertia),
        Link::new("t1", None, Se3::identity(), JointModel::free(), inertia),
    ])
    .expect("two-tree forest");
    let q0 = [
        0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, // tree 0 (awake)
        2.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, // tree 1 (asleep)
    ];
    let v0 = [0.0; 12];
    let mut qfrc_applied = [0.0; 12];
    qfrc_applied[2] = -19.62;
    qfrc_applied[8] = -19.62; // gravity on sleeping tree must be skipped
    let z = [0.0; 12];
    let awake = [true, false];
    let inputs = DiscreteMetricInputs {
        timestep: 0.002,
        integrator: ArticulatedIntegrator::DiscreteMetric,
        qfrc_applied: &qfrc_applied,
        qfrc_bias: &z,
        qfrc_passive_other: &z,
        qfrc_act_other: &z,
        passive_stiffness: &z,
        passive_displacement: &z,
        passive_damping: &z,
        act_stiffness: &z,
        act_displacement: &z,
        act_damping: &z,
        cross_couplings: &[],
        constraints: &[],
        tree_awake: Some(&awake),
        refsafe_enabled: true,
        constraint_tolerance: 1.0e-12,
    };
    let mut art_ws = ArticulatedWorkspace::new(&model);
    let mut ws = DiscreteMetricWorkspace::new(&model, 16).expect("ws");
    let mut qn = [0.0; 14];
    let mut vn = [0.0; 12];
    let rec = step_discrete_metric_into(&model, &q0, &v0, &inputs, &mut art_ws, &mut ws, &mut qn, &mut vn)
        .expect("masked step");
    assert!(vn[2] < -0.01 && qn[2] < 1.0, "awake tree falls under gravity");
    assert_eq!(&vn[6..12], &[0.0; 6], "sleeping tree velocity frozen");
    assert_eq!(&qn[7..14], &q0[7..14], "sleeping tree pose frozen verbatim");
    assert!(rec.energy.energy_residual_j.abs() <= 1.0e-12);
}

#[test]
fn discrete_metric_primal_solves_coupled_elliptic_cone_in_one_pass() {
    use fs_contact::primal_proximal::{ConeEncoding, ContactDim, PrimalContact, PrimalSolverConfig};
    use fs_mbd::articulated::discrete_metric::step_discrete_metric_primal_into;

    let inertia = SpatialInertia::new(
        1.0,
        Vec3::new(0.0, 0.0, 0.0),
        Mat3 {
            m: [0.1, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.1],
        },
    )
    .expect("inertia");
    let model = ArticulatedModel::new(vec![Link::new(
        "free_box",
        None,
        Se3::identity(),
        JointModel::free(),
        inertia,
    )])
    .expect("model");
    let q0 = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    let v0 = [0.0; 6];
    let applied = [15.0, 0.0, -10.0, 0.0, 0.0, 0.0]; // Fx=15 > mu*Fn=0.5*10=5 -> sliding!
    let z = [0.0; 6];
    let inputs = DiscreteMetricInputs {
        timestep: 0.002,
        integrator: ArticulatedIntegrator::DiscreteMetric,
        qfrc_applied: &applied,
        qfrc_bias: &z,
        qfrc_passive_other: &z,
        qfrc_act_other: &z,
        passive_stiffness: &z,
        passive_displacement: &z,
        passive_damping: &z,
        act_stiffness: &z,
        act_displacement: &z,
        act_damping: &z,
        cross_couplings: &[],
        constraints: &[],
        tree_awake: None,
        refsafe_enabled: true,
        constraint_tolerance: 1.0e-10,
    };
    let contact = PrimalContact {
        dim: ContactDim::Slide3,
        encoding: ConeEncoding::Elliptic,
        friction: [0.5, 0.5, 0.0, 0.0, 0.0],
        normal_compliance: 1.0e-6,
        impratio: 1.0,
        // Rows: normal (+z), tangent1 (+x), tangent2 (+y) in [vx,vy,vz,wx,wy,wz].
        jacobian: vec![
            0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
        ],
        aref: [0.0; 6],
        adhesion: 0.0,
    };
    let mut art_ws = ArticulatedWorkspace::new(&model);
    let mut ws = DiscreteMetricWorkspace::new(&model, 0).expect("zero dual rows needed");
    let mut qn = [0.0; 7];
    let mut vn = [0.0; 6];
    let (rec, sol) = step_discrete_metric_primal_into(
        &model,
        &q0,
        &v0,
        &inputs,
        &[],
        &[],
        &[contact],
        PrimalSolverConfig::default(),
        None,
        &mut art_ws,
        &mut ws,
        &mut qn,
        &mut vn,
    )
    .expect("coupled primal step");
    assert!(sol.receipt.converged);
    let cf = sol.contact_forces[0];
    assert!(cf[0] > 9.0, "positive normal force, got {}", cf[0]);
    assert!(
        (cf[1].hypot(cf[2]) - 0.5 * cf[0]).abs() <= 1.0e-3 * cf[0],
        "sliding contact sits on elliptic Coulomb cone: fn={}, ft=({}, {})",
        cf[0],
        cf[1],
        cf[2]
    );
    assert!(rec.energy.energy_residual_j.abs() <= 1.0e-10);
}

#[test]
fn ensure_constraint_capacity_clamps_small_caps_below_64() {
    let model = build_single_revolute_arm(0.5);

    // Case 1: tight byte budget smaller than the 64-row initial growth step.
    let tight_budget = 2 * 16 * 16 * core::mem::size_of::<f64>();
    let mut tight_ws = DiscreteMetricWorkspace::with_budget(&model, 0, tight_budget, true)
        .expect("zero-row workspace under tight budget");
    assert!(
        tight_ws
            .ensure_constraint_capacity(10, 32)
            .expect("10 <= 16 budget rows must succeed")
    );
    assert_eq!(tight_ws.max_constraints(), 16);
    assert!(tight_ws.ensure_constraint_capacity(17, 32).is_err());

    // Case 2: generous byte budget, tight caller max_rows < 64.
    let mut capped_ws = DiscreteMetricWorkspace::new(&model, 0).expect("default budget ws");
    assert!(
        capped_ws
            .ensure_constraint_capacity(10, 16)
            .expect("10 <= 16 max_rows must succeed")
    );
    assert_eq!(capped_ws.max_constraints(), 16);
    assert!(
        !capped_ws
            .ensure_constraint_capacity(16, 16)
            .expect("already at capacity")
    );
    assert!(capped_ws.ensure_constraint_capacity(17, 16).is_err());
}

#[test]
fn box_qp_projected_newton_warmstart_report_and_zero_warm_alloc() {
    let model = build_serial_revolute_arm(4);
    let nv = model.dof_count();
    let nq = model.qpos_count();
    let mut art_ws = ArticulatedWorkspace::new(&model);
    let mut ws = DiscreteMetricWorkspace::new(&model, 8).expect("ws");
    assert!(ws.last_box_qp_report().is_none());

    let q0 = vec![0.1, -0.2, 0.15, -0.05];
    let v0 = vec![0.4, -0.3, 0.25, -0.15];
    let z = vec![0.0; nv];
    let tau = vec![2.5, -1.8, 1.2, -0.9];
    let kp = vec![40.0; nv];
    let kd = vec![4.0; nv];

    // Mix bilateral equality + unilateral active/inactive + finite box friction rows.
    let constraints = [
        CompliantConstraintRow {
            dof_indices: &[0, 1],
            jacobian: &[1.0, -0.5],
            reference_accel: -1.5,
            resistance: 0.02,
            stiffness: 2.0e4,
            damping: 30.0,
            impedance: 0.9,
            timeconst: 0.01,
            min_resistance: 1.0e-4,
            is_unilateral: false,
            force_lower: f64::NEG_INFINITY,
            force_upper: f64::INFINITY,
        },
        CompliantConstraintRow {
            dof_indices: &[1, 2],
            jacobian: &[0.8, 0.6],
            reference_accel: -3.0,
            resistance: 0.01,
            stiffness: 5.0e4,
            damping: 40.0,
            impedance: 0.9,
            timeconst: 0.008,
            min_resistance: 1.0e-4,
            is_unilateral: true,
            force_lower: 0.0,
            force_upper: f64::INFINITY,
        },
        CompliantConstraintRow {
            dof_indices: &[2, 3],
            jacobian: &[1.0, -1.0],
            reference_accel: 25.0, // strongly separating -> clamps to 0
            resistance: 0.02,
            stiffness: 1.0e4,
            damping: 20.0,
            impedance: 0.9,
            timeconst: 0.01,
            min_resistance: 1.0e-4,
            is_unilateral: true,
            force_lower: 0.0,
            force_upper: f64::INFINITY,
        },
        CompliantConstraintRow {
            dof_indices: &[3],
            jacobian: &[1.0],
            reference_accel: -12.0,
            resistance: 0.015,
            stiffness: 3.0e4,
            damping: 25.0,
            impedance: 0.9,
            timeconst: 0.01,
            min_resistance: 1.0e-4,
            is_unilateral: false,
            force_lower: -0.25,
            force_upper: 0.25,
        },
    ];

    let inputs = DiscreteMetricInputs {
        timestep: 0.002,
        integrator: ArticulatedIntegrator::DiscreteMetric,
        qfrc_applied: &tau,
        qfrc_bias: &z,
        qfrc_passive_other: &z,
        qfrc_act_other: &z,
        passive_stiffness: &z,
        passive_displacement: &z,
        passive_damping: &z,
        act_stiffness: &kp,
        act_displacement: &q0,
        act_damping: &kd,
        cross_couplings: &[],
        constraints: &constraints,
        tree_awake: None,
        refsafe_enabled: true,
        constraint_tolerance: 1.0e-11,
    };

    let mut qn = vec![0.0; nq];
    let mut vn = vec![0.0; nv];
    let snap_before = ws.allocation_snapshot();

    // Cold step: projected-Newton solves mixed bilateral/unilateral/box QP cleanly.
    let rec_cold =
        step_discrete_metric_into(&model, &q0, &v0, &inputs, &mut art_ws, &mut ws, &mut qn, &mut vn)
            .expect("cold box_qp step");
    let rep_cold = ws
        .last_box_qp_report()
        .expect("constrained step records BoxQpReport");
    assert!(
        rep_cold.status.is_converged(),
        "expected converged BoxQpStatus, got {:?}",
        rep_cold.status
    );
    assert!(rec_cold.constraint_residual <= 1.0e-10);
    assert!(rec_cold.energy.energy_residual_j.abs() <= 1.0e-11);
    let qn_cold = qn.clone();
    let vn_cold = vn.clone();

    // Rejected checkpoint inputs must not
    // turn the following solve into a cold start or discard its diagnostics.
    let forces = ws.constraint_warmstart().to_vec();
    assert_eq!(forces.len(), constraints.len());
    assert!(forces.iter().any(|&f| f != 0.0));
    assert!(matches!(
        ws.restore_constraint_warmstart(&[1.0, f64::NAN]),
        Err(DiscreteMetricError::NonFinite { index: 1, .. })
    ));
    assert!(matches!(
        ws.restore_constraint_warmstart(&[0.0; 9]),
        Err(DiscreteMetricError::CapacityExceeded { required: 9, .. })
    ));
    assert_eq!(ws.constraint_warmstart(), forces);
    assert_eq!(ws.last_box_qp_report(), Some(rep_cold));

    // Warm step on identical state starts at the exact optimal iterate -> converges in <= 1 iter.
    let rec_warm =
        step_discrete_metric_into(&model, &q0, &v0, &inputs, &mut art_ws, &mut ws, &mut qn, &mut vn)
            .expect("warm box_qp step");
    let rep_warm = ws
        .last_box_qp_report()
        .expect("warm constrained step records BoxQpReport");
    assert!(
        rep_warm.status.is_converged(),
        "warm-started box_qp should converge cleanly, got {:?}",
        rep_warm.status
    );
    assert!(
        rep_warm.iterations <= 1,
        "warm-started box_qp should converge in <= 1 iteration on identical problem, got {}",
        rep_warm.iterations
    );
    assert!(rec_warm.constraint_residual <= 1.0e-10);
    for i in 0..nv {
        assert!((vn[i] - vn_cold[i]).abs() <= 1.0e-11);
    }
    for i in 0..nq {
        assert!((qn[i] - qn_cold[i]).abs() <= 1.0e-11);
    }

    let mut restored = DiscreteMetricWorkspace::new(&model, 8).expect("fresh workspace");
    let fresh = restored.allocation_snapshot();
    restored.restore_constraint_warmstart(&forces).unwrap();
    assert!(restored.last_box_qp_report().is_none());
    let mut qr = vec![0.0; nq];
    let mut vr = vec![0.0; nv];
    let resumed = step_discrete_metric_into(
        &model,
        &q0,
        &v0,
        &inputs,
        &mut ArticulatedWorkspace::new(&model),
        &mut restored,
        &mut qr,
        &mut vr,
    )
    .expect("restored box_qp step");
    assert_eq!(resumed, rec_warm);
    assert_eq!(restored.last_box_qp_report(), Some(rep_warm));
    for (a, b) in qr.iter().chain(&vr).zip(qn.iter().chain(&vn)) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    // Inactive rows are part of the iterate even at either signed zero.
    let sparse = [-0.0, 0.25, 0.0];
    restored.restore_constraint_warmstart(&sparse).unwrap();
    assert_eq!(restored.constraint_warmstart().len(), sparse.len());
    for (saved, loaded) in sparse.iter().zip(restored.constraint_warmstart()) {
        assert_eq!(saved.to_bits(), loaded.to_bits());
    }
    restored.restore_constraint_warmstart(&[]).unwrap();
    assert!(restored.constraint_warmstart().is_empty());
    assert!(restored.last_box_qp_report().is_none());
    assert_eq!(restored.allocation_snapshot(), fresh);

    // Unconstrained step clears last_box_qp_report cleanly.
    let unconstrained = DiscreteMetricInputs {
        constraints: &[],
        ..inputs
    };
    step_discrete_metric_into(
        &model,
        &q0,
        &v0,
        &unconstrained,
        &mut art_ws,
        &mut ws,
        &mut qn,
        &mut vn,
    )
    .expect("unconstrained step");
    assert!(ws.last_box_qp_report().is_none());
    assert!(ws.constraint_warmstart().is_empty());

    // Zero heap allocations across cold + warm + unconstrained steps (including BoxQpWorkspace).
    assert_eq!(ws.allocation_snapshot(), snap_before);
}

#[test]
fn h3_qacc_smooth_skip_guard_enforces_der_rod_rule_and_matches_primal_step() {
    use fs_contact::primal_proximal::{
        ConeEncoding, ContactDim, PrimalContact, PrimalSolverConfig, PrimalSolverMode,
    };
    use fs_mbd::articulated::discrete_metric::{
        FlexRodDescriptor, PrimalSolveFlavor, QaccSmoothSkipQuery, QaccSmoothSkipReason,
        can_skip_qacc_smooth, step_discrete_metric_primal_into,
    };

    // 1. Guard predicate unit matrix (exact MuJoCo `mj_effSkipQaccSmooth` contract).
    let base_query = QaccSmoothSkipQuery {
        effective_metric_active: true,
        solver: PrimalSolveFlavor::ConjugateGradient,
        warmstart_enabled: true,
        has_warmstart_vector: true,
        ipc_enabled: false,
        max_iterations: 50,
        num_constraints: 4,
        dual_noslip_enabled: false,
        flex_bodies: &[],
        nv_total: 12,
        nv_awake: 12,
        sleep_enabled: false,
        island_dof_count: 12,
        island_constraint_counts: &[2, 2],
        cg_monolithic: false,
    };
    assert_eq!(can_skip_qacc_smooth(&base_query), QaccSmoothSkipReason::Eligible);
    assert!(can_skip_qacc_smooth(&base_query).is_eligible());

    // 1D non-rigid DER bending rod under CG MUST refuse skip (O(N^4) CG conditioning guard!).
    let der_rod = [FlexRodDescriptor {
        flex_dim: 1,
        has_bending: true,
        rigid: false,
    }];
    assert_eq!(
        can_skip_qacc_smooth(&QaccSmoothSkipQuery {
            flex_bodies: &der_rod,
            ..base_query
        }),
        QaccSmoothSkipReason::CgWithNonRigid1dBendingRod { flex_index: 0 }
    );
    // Same DER rod under Newton (or rigid 1D rod or 2D cloth under CG) IS eligible!
    assert!(
        can_skip_qacc_smooth(&QaccSmoothSkipQuery {
            solver: PrimalSolveFlavor::Newton,
            flex_bodies: &der_rod,
            ..base_query
        })
        .is_eligible()
    );
    let rigid_rod_and_cloth = [
        FlexRodDescriptor {
            flex_dim: 1,
            has_bending: true,
            rigid: true,
        },
        FlexRodDescriptor {
            flex_dim: 2,
            has_bending: true,
            rigid: false,
        },
    ];
    assert!(
        can_skip_qacc_smooth(&QaccSmoothSkipQuery {
            flex_bodies: &rigid_rod_and_cloth,
            ..base_query
        })
        .is_eligible()
    );
    // Dual solver, IPC, dual noslip, unconstrained island, and partial monolithic sleep refuse.
    assert_eq!(
        can_skip_qacc_smooth(&QaccSmoothSkipQuery {
            solver: PrimalSolveFlavor::Dual,
            ..base_query
        }),
        QaccSmoothSkipReason::UnsupportedSolver
    );
    assert_eq!(
        can_skip_qacc_smooth(&QaccSmoothSkipQuery {
            ipc_enabled: true,
            ..base_query
        }),
        QaccSmoothSkipReason::IpcEnabled
    );
    assert_eq!(
        can_skip_qacc_smooth(&QaccSmoothSkipQuery {
            dual_noslip_enabled: true,
            ..base_query
        }),
        QaccSmoothSkipReason::DualNoSlipEnabled
    );
    assert_eq!(
        can_skip_qacc_smooth(&QaccSmoothSkipQuery {
            island_constraint_counts: &[2, 0],
            ..base_query
        }),
        QaccSmoothSkipReason::UnconstrainedOrUncoveredIslandDofs
    );
    assert_eq!(
        can_skip_qacc_smooth(&QaccSmoothSkipQuery {
            sleep_enabled: true,
            nv_awake: 6,
            cg_monolithic: true,
            ..base_query
        }),
        QaccSmoothSkipReason::PartialSleepInMonolithicSolve
    );

    // 2. End-to-end `step_discrete_metric_primal_into` parity: skip_qacc_smooth=true vs false
    //    on a constrained 1-DoF revolute arm with elliptic Slide3 contact (both Newton and CG).
    let model = build_single_revolute_arm(0.4);
    let q0 = [0.25_f64];
    let v0 = [-0.6_f64];
    let bias = [0.15_f64];
    let applied = [-2.0_f64];
    let k_pas = [10.0_f64];
    let d_pas = [0.5_f64];
    let disp = [0.25_f64];
    let zeros = [0.0_f64];
    let inputs = DiscreteMetricInputs {
        integrator: ArticulatedIntegrator::DiscreteMetric,
        timestep: 0.01,
        qfrc_applied: &applied,
        qfrc_bias: &bias,
        passive_stiffness: &k_pas,
        passive_displacement: &disp,
        passive_damping: &d_pas,
        qfrc_passive_other: &zeros,
        act_stiffness: &zeros,
        act_displacement: &zeros,
        act_damping: &zeros,
        qfrc_act_other: &zeros,
        cross_couplings: &[],
        constraints: &[],
        refsafe_enabled: true,
        constraint_tolerance: DEFAULT_CONSTRAINT_TOL,
        tree_awake: None,
    };
    let contacts = [PrimalContact {
        dim: ContactDim::Normal1,
        encoding: ConeEncoding::Elliptic,
        friction: [0.5, 0.5, 0.005, 0.0001, 0.0001],
        normal_compliance: 1.0e-3,
        impratio: 1.0,
        jacobian: vec![1.0],
        aref: [0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
        adhesion: 0.0,
    }];

    for mode in [PrimalSolverMode::Newton, PrimalSolverMode::ConjugateGradient] {
        let mut art_ws = ArticulatedWorkspace::new(&model);
        let mut ws = DiscreteMetricWorkspace::new(&model, 4).expect("ws");
        let mut qn_ref = [0.0_f64];
        let mut vn_ref = [0.0_f64];
        let cfg_ref = PrimalSolverConfig {
            mode,
            tolerance: 1.0e-12,
            skip_qacc_smooth: false,
            ..PrimalSolverConfig::default()
        };
        let (_rec_ref, sol_ref) = step_discrete_metric_primal_into(
            &model,
            &q0,
            &v0,
            &inputs,
            &[],
            &[],
            &contacts,
            cfg_ref,
            None,
            &mut art_ws,
            &mut ws,
            &mut qn_ref,
            &mut vn_ref,
        )
        .expect("reference primal step");
        assert!(!sol_ref.receipt.qacc_smooth_skipped);

        let warm = [sol_ref.qacc[0] * 0.85];
        let cfg_skip = PrimalSolverConfig {
            skip_qacc_smooth: true,
            ..cfg_ref
        };
        let mut qn_skip = [0.0_f64];
        let mut vn_skip = [0.0_f64];
        let (_rec_skip, sol_skip) = step_discrete_metric_primal_into(
            &model,
            &q0,
            &v0,
            &inputs,
            &[],
            &[],
            &contacts,
            cfg_skip,
            Some(&warm),
            &mut art_ws,
            &mut ws,
            &mut qn_skip,
            &mut vn_skip,
        )
        .expect("skipped primal step");
        assert!(sol_skip.receipt.qacc_smooth_skipped);
        assert!(sol_skip.receipt.warmstart_accepted);
        assert!(sol_skip.receipt.converged);
        assert!(
            (sol_skip.qacc[0] - sol_ref.qacc[0]).abs() <= 1.0e-10,
            "mode={mode:?}: qacc mismatch {} vs {}",
            sol_skip.qacc[0],
            sol_ref.qacc[0]
        );
        assert!((vn_skip[0] - vn_ref[0]).abs() <= 1.0e-11);
        assert!((qn_skip[0] - qn_ref[0]).abs() <= 1.0e-11);
    }
}

#[test]
fn step_discrete_metric_dual_pgs_matches_primal_and_balances_energy_ledger() {
    use fs_contact::primal_proximal::{
        ConeEncoding, ContactDim, PrimalContact, PrimalSolverConfig,
    };
    use fs_mbd::articulated::discrete_metric::{
        PgsNesterovConfig, step_discrete_metric_dual_pgs_into, step_discrete_metric_primal_into,
    };

    let model = build_single_revolute_arm(0.4);
    let q0 = [0.25_f64];
    let v0 = [-0.6_f64];
    let bias = [0.15_f64];
    let applied = [-2.0_f64];
    let k_pas = [10.0_f64];
    let d_pas = [0.5_f64];
    let disp = [0.25_f64];
    let zeros = [0.0_f64];
    let inputs = DiscreteMetricInputs {
        integrator: ArticulatedIntegrator::DiscreteMetric,
        timestep: 0.01,
        qfrc_applied: &applied,
        qfrc_bias: &bias,
        passive_stiffness: &k_pas,
        passive_displacement: &disp,
        passive_damping: &d_pas,
        qfrc_passive_other: &zeros,
        act_stiffness: &zeros,
        act_displacement: &zeros,
        act_damping: &zeros,
        qfrc_act_other: &zeros,
        cross_couplings: &[],
        constraints: &[],
        refsafe_enabled: true,
        constraint_tolerance: DEFAULT_CONSTRAINT_TOL,
        tree_awake: None,
    };
    let contacts = [PrimalContact {
        dim: ContactDim::Normal1,
        encoding: ConeEncoding::Elliptic,
        friction: [0.5, 0.5, 0.005, 0.0001, 0.0001],
        normal_compliance: 1.0e-3,
        impratio: 1.0,
        jacobian: vec![1.0],
        aref: [0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
        adhesion: 0.0,
    }];

    let mut art_ws = ArticulatedWorkspace::new(&model);
    let mut ws = DiscreteMetricWorkspace::new(&model, 4).expect("ws");
    let mut qn_primal = [0.0_f64];
    let mut vn_primal = [0.0_f64];
    let (_rec_p, sol_p) = step_discrete_metric_primal_into(
        &model,
        &q0,
        &v0,
        &inputs,
        &[],
        &[],
        &contacts,
        PrimalSolverConfig {
            tolerance: 1.0e-13,
            ..PrimalSolverConfig::default()
        },
        None,
        &mut art_ws,
        &mut ws,
        &mut qn_primal,
        &mut vn_primal,
    )
    .expect("primal step");

    let mut qn_pgs = [0.0_f64];
    let mut vn_pgs = [0.0_f64];
    let (rec_d, sol_d, pgs_rec) = step_discrete_metric_dual_pgs_into(
        &model,
        &q0,
        &v0,
        &inputs,
        &[],
        &[],
        &contacts,
        PgsNesterovConfig {
            tolerance: 1.0e-14,
            ..PgsNesterovConfig::default()
        },
        None,
        &mut art_ws,
        &mut ws,
        &mut qn_pgs,
        &mut vn_pgs,
    )
    .expect("dual PGS step");

    assert!(pgs_rec.converged);
    assert!(sol_d.receipt.converged);
    assert!(
        rec_d.energy.energy_residual_j.abs() <= rec_d.energy.energy_tolerance_j,
        "discrete energy ledger residual {} > tol {}",
        rec_d.energy.energy_residual_j,
        rec_d.energy.energy_tolerance_j
    );
    assert!((sol_d.qacc[0] - sol_p.qacc[0]).abs() <= 1.0e-9);
    assert!((vn_pgs[0] - vn_primal[0]).abs() <= 1.0e-10);
    assert!((qn_pgs[0] - qn_primal[0]).abs() <= 1.0e-11);
}

#[test]
fn cross_branch_tendon_armature_exact_acceleration_energy_and_fwdinv() {
    // Three independent slide links (3 trees):
    // - trees 0 & 1 are coupled by a cross-branch tendon with nonzero reflected inertia `armature`
    // - tree 2 is sleeping (verifies DenseCholesky sleeping-DoF identity diagonal fix too!)
    let inertia_box = Mat3::identity();
    let zero_v = Vec3::new(0.0, 0.0, 0.0);
    let link0 = Link::new(
        "s0",
        None,
        Se3::identity(),
        JointModel::prismatic(Vec3::new(1.0, 0.0, 0.0), None).expect("slide 0"),
        SpatialInertia::new(2.0, zero_v, inertia_box).expect("inertia"),
    );
    let link1 = Link::new(
        "s1",
        None,
        Se3::identity(),
        JointModel::prismatic(Vec3::new(1.0, 0.0, 0.0), None).expect("slide 1"),
        SpatialInertia::new(3.0, zero_v, inertia_box).expect("inertia"),
    );
    let link2 = Link::new(
        "s2_sleep",
        None,
        Se3::identity(),
        JointModel::prismatic(Vec3::new(1.0, 0.0, 0.0), None).expect("slide 2"),
        SpatialInertia::new(1.5, zero_v, inertia_box).expect("inertia"),
    );
    let model = ArticulatedModel::new(vec![link0, link1, link2]).expect("model");

    let q0 = [0.1, -0.2, 0.0];
    let v0 = [0.4, -0.3, 0.0];
    let tau = [5.0, -2.0, 0.0];
    let z3 = [0.0; 3];
    let h = 0.01;
    let j0 = 1.0;
    let j1 = -0.5;
    let arm = 4.0;
    let tree_awake = [true, true, false];

    // Pure-armature coupling (k = 0, d = 0): exact M_tot on awake 2x2 block is
    // [[m0 + a*j0^2, a*j0*j1], [a*j0*j1, m1 + a*j1^2]] = [[6.0, -2.0], [-2.0, 4.0]].
    let couplings = [CrossBranchCoupling {
        dof_indices: &[0, 1],
        jacobian: &[j0, j1],
        displacement: 0.0,
        armature: arm,
        stiffness: 0.0,
        damping: 0.0,
        is_actuation: false,
    }];

    // Exact analytic solution of [[6, -2], [-2, 4]] * [a0, a1] = [5, -2]:
    // det = 24 - 4 = 20; a0 = (4*5 + 2*(-2))/20 = 16/20 = 0.8; a1 = (2*5 + 6*(-2))/20 = -2/20 = -0.1.
    let expected_a0 = 0.8;
    let expected_a1 = -0.1;

    let mut art_ws = ArticulatedWorkspace::new(&model);
    let mut metric_ws = DiscreteMetricWorkspace::new(&model, 4).expect("metric_ws");
    let mut inv_ws = InverseDiscreteWorkspace::for_model(&model, 4);

    for integrator in [
        ArticulatedIntegrator::DiscreteMetric,
        ArticulatedIntegrator::ImplicitFast,
    ] {
        let inputs = DiscreteMetricInputs {
            timestep: h,
            integrator,
            qfrc_applied: &tau,
            qfrc_bias: &z3,
            qfrc_passive_other: &z3,
            qfrc_act_other: &z3,
            passive_stiffness: &z3,
            passive_displacement: &z3,
            passive_damping: &z3,
            act_stiffness: &z3,
            act_displacement: &z3,
            act_damping: &z3,
            cross_couplings: &couplings,
            constraints: &[],
            tree_awake: Some(&tree_awake),
            refsafe_enabled: false,
            constraint_tolerance: DEFAULT_CONSTRAINT_TOL,
        };
        let mut qn = [0.0; 3];
        let mut vn = [0.0; 3];
        let rec = step_discrete_metric_into(
            &model,
            &q0,
            &v0,
            &inputs,
            &mut art_ws,
            &mut metric_ws,
            &mut qn,
            &mut vn,
        )
        .expect("step with cross-branch armature and sleeping tree 2");
        assert_eq!(rec.backend, FactorBackend::DenseCholesky);
        assert!(
            (metric_ws.qacc()[0] - expected_a0).abs() <= 1.0e-13,
            "a0 mismatch: got {}, expected {expected_a0}",
            metric_ws.qacc()[0]
        );
        assert!(
            (metric_ws.qacc()[1] - expected_a1).abs() <= 1.0e-13,
            "a1 mismatch: got {}, expected {expected_a1}",
            metric_ws.qacc()[1]
        );
        assert_eq!(metric_ws.qacc()[2], 0.0, "sleeping tree 2 must stay 0");
        assert!(
            rec.energy.energy_residual_j.abs() <= rec.energy.energy_tolerance_j,
            "energy residual {} > tol {} for {integrator:?}",
            rec.energy.energy_residual_j,
            rec.energy.energy_tolerance_j
        );
        // Verify reflected tendon kinetic energy is counted in kinetic_before_j!
        let jv0 = j0 * v0[0] + j1 * v0[1];
        let expected_ke0 = 0.5 * (2.0 * v0[0] * v0[0] + 3.0 * v0[1] * v0[1] + arm * jv0 * jv0);
        assert!(
            (rec.energy.kinetic_before_j - expected_ke0).abs() <= 1.0e-13,
            "kinetic_before_j {} != expected {expected_ke0}",
            rec.energy.kinetic_before_j
        );

        // Exact fwdinv round-trip with inverse_discrete_step_into.
        let mut qacc_d = [0.0; 3];
        discrete_qacc_from_velocities(&v0, &vn, h, &mut qacc_d).expect("qacc_d");
        let mut qfrc_inv = [0.0; 3];
        inverse_discrete_step_into(
            &model,
            &q0,
            &v0,
            &qacc_d,
            &inputs,
            &mut art_ws,
            &mut metric_ws,
            &mut inv_ws,
            &mut qfrc_inv,
        )
        .expect("inverse_discrete");
        let fwdinv = check_fwdinv(&qfrc_inv, &tau, 1.0e-12).expect("check_fwdinv");
        assert!(
            fwdinv.passed,
            "fwdinv failed for {integrator:?}: linf_abs={}",
            fwdinv.linf_abs_err
        );
    }
}

#[test]
fn parallel_islands_merges_cross_tree_tendons_and_honors_cx_cancellation() {
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_contact::primal_proximal::{ConeEncoding, ContactDim, PrimalContact, PrimalSolverConfig};
    use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
    use fs_mbd::articulated::discrete_metric::{
        CoupledConeIslandSolver, step_discrete_metric_coupled_islands_into,
    };
    use fs_mbd::articulated::parallel_islands::ParallelIslandConfig;

    // 3 independent 1-DoF prismatic trees: trees 0 & 1 coupled by a cross-tree tendon (armature +
    // stiffness + damping); tree 2 independent with its own unilateral contact.
    let model = ArticulatedModel::new(vec![
        Link::new(
            "t0",
            None,
            Se3::identity(),
            JointModel::prismatic(Vec3::new(1.0, 0.0, 0.0), None).expect("j0"),
            SpatialInertia::new(2.0, zero_vec3(), Mat3::identity()).expect("i0"),
        ),
        Link::new(
            "t1",
            None,
            Se3::identity(),
            JointModel::prismatic(Vec3::new(1.0, 0.0, 0.0), None).expect("j1"),
            SpatialInertia::new(3.0, zero_vec3(), Mat3::identity()).expect("i1"),
        ),
        Link::new(
            "t2",
            None,
            Se3::identity(),
            JointModel::prismatic(Vec3::new(1.0, 0.0, 0.0), None).expect("j2"),
            SpatialInertia::new(1.5, zero_vec3(), Mat3::identity()).expect("i2"),
        ),
    ])
    .expect("3-tree model");

    let q0 = [0.2, -0.1, 0.0];
    let v0 = [0.5, -0.3, -1.0];
    let tau = [4.0, -2.0, -5.0];
    let z3 = [0.0; 3];
    let cc_dofs = [0usize, 1usize];
    let cc_jac = [1.0, -0.5];
    let cross = [CrossBranchCoupling {
        dof_indices: &cc_dofs,
        jacobian: &cc_jac,
        armature: 0.8,
        stiffness: 20.0,
        damping: 3.0,
        displacement: 0.25,
        is_actuation: false,
    }];
    let contacts = [
        PrimalContact {
            dim: ContactDim::Normal1,
            encoding: ConeEncoding::Elliptic,
            friction: [0.0; 5],
            normal_compliance: 1.0e-4,
            impratio: 1.0,
            jacobian: vec![1.0, 0.0, 0.0],
            aref: [-2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            adhesion: 0.0,
        },
        PrimalContact {
            dim: ContactDim::Normal1,
            encoding: ConeEncoding::Elliptic,
            friction: [0.0; 5],
            normal_compliance: 1.0e-4,
            impratio: 1.0,
            jacobian: vec![0.0, 0.0, 1.0],
            aref: [-3.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            adhesion: 0.0,
        },
    ];
    let inputs = DiscreteMetricInputs {
        timestep: 0.01,
        integrator: ArticulatedIntegrator::DiscreteMetric,
        qfrc_applied: &tau,
        qfrc_bias: &z3,
        qfrc_passive_other: &z3,
        qfrc_act_other: &z3,
        passive_stiffness: &z3,
        passive_displacement: &z3,
        passive_damping: &z3,
        act_stiffness: &z3,
        act_displacement: &z3,
        act_damping: &z3,
        cross_couplings: &cross,
        constraints: &[],
        tree_awake: None,
        refsafe_enabled: true,
        constraint_tolerance: 1.0e-12,
    };

    let pool = ArenaPool::new(ArenaConfig::default());
    let gate = CancelGate::new_clock_free();
    let mut art_ws = ArticulatedWorkspace::new(&model);
    let mut ws = DiscreteMetricWorkspace::new(&model, 8).expect("ws");
    let solver = CoupledConeIslandSolver::Primal(PrimalSolverConfig {
        tolerance: 1.0e-13,
        ..PrimalSolverConfig::default()
    });

    let mut q_mono = [0.0; 3];
    let mut v_mono = [0.0; 3];
    let mut q_isl1 = [0.0; 3];
    let mut v_isl1 = [0.0; 3];
    let mut q_isl4 = [0.0; 3];
    let mut v_isl4 = [0.0; 3];

    let (_, _, _, rec_isl4) = pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 1,
                kernel_id: 1,
                tile: 0,
                iteration: 0,
            },
            Budget::unlimited(),
            ExecMode::Deterministic,
        );
        let _ = step_discrete_metric_coupled_islands_into(
            &model,
            &q0,
            &v0,
            &inputs,
            &[],
            &[],
            &contacts,
            solver,
            None,
            None,
            false,
            ParallelIslandConfig::with_threads(1),
            false,
            &cx,
            &mut art_ws,
            &mut ws,
            &mut q_mono,
            &mut v_mono,
        )
        .expect("monolithic");
        let _ = step_discrete_metric_coupled_islands_into(
            &model,
            &q0,
            &v0,
            &inputs,
            &[],
            &[],
            &contacts,
            solver,
            None,
            None,
            true,
            ParallelIslandConfig::with_threads(1),
            false,
            &cx,
            &mut art_ws,
            &mut ws,
            &mut q_isl1,
            &mut v_isl1,
        )
        .expect("isl1");
        step_discrete_metric_coupled_islands_into(
            &model,
            &q0,
            &v0,
            &inputs,
            &[],
            &[],
            &contacts,
            solver,
            None,
            None,
            true,
            ParallelIslandConfig::with_threads(4),
            false,
            &cx,
            &mut art_ws,
            &mut ws,
            &mut q_isl4,
            &mut v_isl4,
        )
        .expect("isl4")
    });

    // Trees 0 & 1 MUST be merged into 1 island by the cross-tree tendon; tree 2 is island 2!
    assert_eq!(rec_isl4.island_count, 2);
    assert_eq!(rec_isl4.threads_used, 2);
    assert_eq!(rec_isl4.unconstrained_awake_trees, 0);
    // 0-ULP across 1 vs 4 threads, and < 1e-12 vs monolithic!
    for i in 0..3 {
        assert_eq!(q_isl1[i].to_bits(), q_isl4[i].to_bits());
        assert_eq!(v_isl1[i].to_bits(), v_isl4[i].to_bits());
        assert!(
            (q_mono[i] - q_isl4[i]).abs() < 1.0e-12,
            "q[{i}] mono={} isl={}",
            q_mono[i],
            q_isl4[i]
        );
        assert!(
            (v_mono[i] - v_isl4[i]).abs() < 1.0e-11,
            "v[{i}] mono={} isl={}",
            v_mono[i],
            v_isl4[i]
        );
    }

    // Pre-cancelled Cx must return DiscreteMetricError::Cancelled cleanly!
    gate.request();
    let mut q_c = [0.0; 3];
    let mut v_c = [0.0; 3];
    let err = pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 1,
                kernel_id: 1,
                tile: 0,
                iteration: 0,
            },
            Budget::unlimited(),
            ExecMode::Deterministic,
        );
        step_discrete_metric_coupled_islands_into(
            &model,
            &q0,
            &v0,
            &inputs,
            &[],
            &[],
            &contacts,
            solver,
            None,
            None,
            true,
            ParallelIslandConfig::with_threads(2),
            false,
            &cx,
            &mut art_ws,
            &mut ws,
            &mut q_c,
            &mut v_c,
        )
        .unwrap_err()
    });
    assert!(matches!(err, DiscreteMetricError::Cancelled));
}

#[test]
fn o5_three_mode_qacc_smooth_skip_and_folded_tree_precond() {
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_contact::primal_proximal::{
        ConeEncoding, ContactDim, PrimalContact, PrimalSolverConfig, PrimalSolverMode,
    };
    use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
    use fs_mbd::articulated::discrete_metric::{
        CoupledConeIslandSolver, DiscreteMetricInputs, DiscreteMetricWorkspace, PrimalSolveFlavor,
        QaccSmoothSkipMode, QaccSmoothSkipQuery, QaccSmoothSkipReason,
        fold_effective_tree_precond, select_qacc_smooth_skip_mode,
        step_discrete_metric_coupled_islands_into,
    };
    use fs_mbd::articulated::parallel_islands::ParallelIslandConfig;

    // 1. Unit check of 3-mode `select_qacc_smooth_skip_mode` (MuJoCo 64e3f33).
    let mixed_query = QaccSmoothSkipQuery {
        effective_metric_active: true,
        solver: PrimalSolveFlavor::Newton,
        warmstart_enabled: true,
        has_warmstart_vector: true,
        ipc_enabled: false,
        max_iterations: 50,
        num_constraints: 2,
        dual_noslip_enabled: false,
        flex_bodies: &[],
        nv_total: 4,
        nv_awake: 4,
        sleep_enabled: false,
        island_dof_count: 2,
        island_constraint_counts: &[2],
        cg_monolithic: false,
    };
    assert_eq!(
        select_qacc_smooth_skip_mode(&mixed_query, true),
        (
            QaccSmoothSkipMode::SkipConstrainedSolveUnconstrained,
            QaccSmoothSkipReason::UnconstrainedOrUncoveredIslandDofs
        )
    );
    assert_eq!(
        select_qacc_smooth_skip_mode(&mixed_query, false),
        (
            QaccSmoothSkipMode::Full,
            QaccSmoothSkipReason::UnconstrainedOrUncoveredIslandDofs
        )
    );
    let all_covered_query = QaccSmoothSkipQuery {
        island_dof_count: 4,
        ..mixed_query
    };
    assert_eq!(
        select_qacc_smooth_skip_mode(&all_covered_query, true),
        (QaccSmoothSkipMode::SkipAll, QaccSmoothSkipReason::Eligible)
    );

    // 2. Mixed 4-tree scene: 2 grounded constrained trees + 2 free unconstrained awake trees.
    let mut links = Vec::with_capacity(4);
    for k in 0..4 {
        links.push(Link::new(
            format!("body_{k}"),
            None,
            se3_translate((k as f64) * 2.0, 0.0, 0.0),
            JointModel::prismatic(Vec3::new(0.0, 0.0, 1.0), None).expect("z prismatic"),
            SpatialInertia::new(
                1.5 + 0.3 * (k as f64),
                zero_vec3(),
                diag_mat3(0.2, 0.2, 0.2),
            )
            .expect("inertia"),
        ));
    }
    let model = ArticulatedModel::new(links).expect("4-tree model");
    let mut art_ws = ArticulatedWorkspace::new(&model);
    let mut ws = DiscreteMetricWorkspace::new(&model, 8).expect("metric ws");

    let q0 = [0.0, 0.0, 0.5, 0.8];
    let v0 = [-0.4, -0.6, -1.2, 0.7];
    let qfrc_applied = [-15.0, -18.0, -14.7, -19.6];
    let zero_v = [0.0; 4];
    let kp = [5.0, 4.0, 2.0, 1.0];
    let kd = [0.4, 0.3, 0.2, 0.1];
    let inputs = DiscreteMetricInputs {
        timestep: 0.01,
        integrator: ArticulatedIntegrator::DiscreteMetric,
        qfrc_applied: &qfrc_applied,
        qfrc_bias: &zero_v,
        qfrc_passive_other: &zero_v,
        qfrc_act_other: &zero_v,
        passive_stiffness: &kp,
        passive_displacement: &q0,
        passive_damping: &kd,
        act_stiffness: &zero_v,
        act_displacement: &zero_v,
        act_damping: &zero_v,
        cross_couplings: &[],
        constraints: &[],
        tree_awake: None,
        refsafe_enabled: true,
        constraint_tolerance: 1.0e-12,
    };

    // Only trees 0 and 1 have ground contacts; trees 2 and 3 are completely unconstrained!
    let mut j0 = vec![0.0; 12];
    j0[0] = 1.0;
    let mut j1 = vec![0.0; 12];
    j1[1] = 1.0;
    let contacts = vec![
        PrimalContact {
            dim: ContactDim::Slide3,
            encoding: ConeEncoding::Elliptic,
            friction: [0.5, 0.5, 0.005, 0.0001, 0.0001],
            normal_compliance: 1.0e-3,
            impratio: 1.0,
            jacobian: j0,
            aref: [0.0; 6],
            adhesion: 0.0,
        },
        PrimalContact {
            dim: ContactDim::Slide3,
            encoding: ConeEncoding::Elliptic,
            friction: [0.5, 0.5, 0.005, 0.0001, 0.0001],
            normal_compliance: 1.0e-3,
            impratio: 1.0,
            jacobian: j1,
            aref: [0.0; 6],
            adhesion: 0.0,
        },
    ];
    let warmstart = [0.5, 0.3, -9.8, -9.8];
    let solver = CoupledConeIslandSolver::Primal(PrimalSolverConfig {
        mode: PrimalSolverMode::Newton,
        tolerance: 1.0e-12,
        ..Default::default()
    });
    let pool = ArenaPool::new(ArenaConfig::default());
    let gate = CancelGate::new_clock_free();
    let (mut q_full, mut v_full) = ([0.0; 4], [0.0; 4]);
    let (mut q_skip, mut v_skip) = ([0.0; 4], [0.0; 4]);

    let (_, _, _, rec_skip) = pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 5,
                kernel_id: 5,
                tile: 0,
                iteration: 0,
            },
            Budget::unlimited(),
            ExecMode::Deterministic,
        );
        let _ = step_discrete_metric_coupled_islands_into(
            &model,
            &q0,
            &v0,
            &inputs,
            &[],
            &[],
            &contacts,
            solver,
            Some(&warmstart),
            None,
            true,
            ParallelIslandConfig::with_threads(2),
            false,
            &cx,
            &mut art_ws,
            &mut ws,
            &mut q_full,
            &mut v_full,
        )
        .expect("full step");
        step_discrete_metric_coupled_islands_into(
            &model,
            &q0,
            &v0,
            &inputs,
            &[],
            &[],
            &contacts,
            solver,
            Some(&warmstart),
            None,
            true,
            ParallelIslandConfig::with_threads(2),
            true,
            &cx,
            &mut art_ws,
            &mut ws,
            &mut q_skip,
            &mut v_skip,
        )
        .expect("skip step")
    });

    assert_eq!(rec_skip.island_count, 2);
    assert_eq!(rec_skip.unconstrained_awake_trees, 2);
    assert_eq!(rec_skip.qacc_smooth_skipped_islands, 2);
    assert_eq!(
        rec_skip.skip_mode,
        QaccSmoothSkipMode::SkipConstrainedSolveUnconstrained
    );
    for i in 0..4 {
        assert!(
            (q_full[i] - q_skip[i]).abs() < 1.0e-12,
            "q[{i}] full={} skip={}",
            q_full[i],
            q_skip[i]
        );
        assert!(
            (v_full[i] - v_skip[i]).abs() < 1.0e-11,
            "v[{i}] full={} skip={}",
            v_full[i],
            v_skip[i]
        );
    }

    // 3. Test `fold_effective_tree_precond` (`mj_effPrecFold`):
    //    tree 0: touched uncovered rigid tree (folded Cholesky block)
    //    tree 1: covered flex-like DoF (folded 1 / total_diag)
    //    trees 2, 3: untouched rigid trees (qLD tree-sparse backbone)
    crba_into(&model, &q0, &mut art_ws, ws.raw_mass_mut()).expect("crba");
    ws.stage_position(0.01, ArticulatedIntegrator::DiscreteMetric, &kp)
        .expect("stage_position");
    ws.stage_velocity(&v0, &kp, &q0, &kd, &zero_v, &[])
        .expect("stage_velocity");
    ws.stage_actuation(
        &q0,
        &v0,
        &zero_v,
        &zero_v,
        &zero_v,
        &zero_v,
        &[],
        &[],
        None,
        model.tree_count(),
        true,
    )
    .expect("stage_actuation");

    let covered = [false, true, false, false];
    let efc_d = [1000.0, 2500.0];
    let j_rows: &[(&[usize], &[f64])] = &[(&[0], &[1.0]), (&[1], &[1.0])];
    let precond = fold_effective_tree_precond(&model, &ws, &covered, None, &efc_d, j_rows)
        .expect("fold precond");
    assert_eq!(precond.folded_tree_block_count(), 1);
    assert!(precond.is_tree_block_dof(0));
    assert!(!precond.is_backbone_dof(0));
    assert!(!precond.is_backbone_dof(1));
    assert!(precond.is_backbone_dof(2));
    assert!(precond.is_backbone_dof(3));

    let rhs = [10.0, -25.0, 4.0, -7.0];
    let mut out = [0.0; 4];
    precond
        .apply_into(&ws, &rhs, &mut out)
        .expect("apply folded precond");

    // Verify exact inverse action on each partition!
    let mut m_diag = [0.0; 4];
    for i in 0..4 {
        let mut e = [0.0; 4];
        let mut me = [0.0; 4];
        e[i] = 1.0;
        ws.mul_effective_metric_into(&e, &mut me).expect("mul");
        m_diag[i] = me[i];
    }
    assert!((out[0] - rhs[0] / (m_diag[0] + 1000.0)).abs() < 1.0e-14);
    assert!((out[1] - rhs[1] / (m_diag[1] + 2500.0)).abs() < 1.0e-14);
    assert!((out[2] - rhs[2] / m_diag[2]).abs() < 1.0e-14);
    assert!((out[3] - rhs[3] / m_diag[3]).abs() < 1.0e-14);
}
