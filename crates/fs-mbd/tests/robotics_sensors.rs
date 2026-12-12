#![forbid(unsafe_code)]

use fs_contact::manifold_cache::{FrictionBound, ManifoldKey};
use fs_ga::{Mat3, Quat, Se3, So3, Twist, Vec3, Wrench};
use fs_math::{dd::Dd, det};
use fs_mbd::articulated::equality::{
    EqualityConstraint, EqualitySet, EqualityStabilization, constrained_forward_dynamics,
    evaluate_equalities,
};
use fs_mbd::articulated::{
    ArticulatedModel, BaseState, FreeFloatingBaseState, JointModel, Link, SpatialInertia,
    forward_dynamics, forward_kinematics, free_floating_momentum,
};
use fs_mbd::moreau_jean::PersistentArticulatedContact;
use fs_mbd::robot_models::unitree_g1_29dof;
use fs_mbd::sensors::{
    CameraSpec, CollisionTarget, ContactFieldMask, ContactMatchTarget, ContactReduction,
    ContactSensorConfig, FrameAxis, FrameRef, GeomShape, GeomSpec, PairDistanceSample,
    RangefinderSample, RoboticsSensorKind, SensorBinding, SensorContact, SensorError,
    SensorEvalCache, SensorInputs, SensorScene,
    SensorStage, SiteShape, SiteSpec, SpatialTendonWrench, WrenchExposureIntegrator,
    evaluate_all_stages, evaluate_sensor, evaluate_stage, rne_post_constraint, total_sensor_dim,
    weld_adjoint_torque_world,
};

fn diag_inertia(ix: f64, iy: f64, iz: f64) -> Mat3 {
    Mat3 {
        m: [ix, 0.0, 0.0, 0.0, iy, 0.0, 0.0, 0.0, iz],
    }
}

fn so3_axis_angle(axis: [f64; 3], angle: f64) -> So3 {
    let n = det::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
    let unit = Vec3::new(axis[0] / n, axis[1] / n, axis[2] / n);
    So3::try_from_quat(Quat::from_axis_angle(unit, angle)).expect("unit quat")
}

fn se3(rot: So3, pos: [f64; 3]) -> Se3 {
    Se3::from_parts(rot, Vec3::new(pos[0], pos[1], pos[2])).expect("se3")
}

fn assert_vec3_close(got: &[f64], expected: [f64; 3], tol: f64, label: &str) {
    assert!(got.len() >= 3, "{label}: short slice");
    for k in 0..3 {
        let err = (got[k] - expected[k]).abs();
        assert!(
            err <= tol,
            "{label}[{k}]: got {} expected {} (err {err:e} > tol {tol:e})",
            got[k],
            expected[k]
        );
    }
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn mat3_t_mul(r: Mat3, v: [f64; 3]) -> [f64; 3] {
    let m = r.m;
    [
        m[0] * v[0] + m[3] * v[1] + m[6] * v[2],
        m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
        m[2] * v[0] + m[5] * v[1] + m[8] * v[2],
    ]
}

fn mat3_mul(r: Mat3, v: [f64; 3]) -> [f64; 3] {
    let m = r.m;
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

#[test]
fn g1_imu_static_freefall_and_turntable_oracles() {
    let g = 9.81_f64;
    let gravity = Vec3::new(0.0, 0.0, -g);

    // 1. Static tilted sensor -> reads R_site^T * [0, 0, +g], Magnetometer reads R_site^T * B_world.
    let inertia = SpatialInertia::new(2.0, Vec3::new(0.0, 0.0, 0.0), diag_inertia(0.2, 0.25, 0.3))
        .expect("inertia");
    let static_model = ArticulatedModel::new(vec![Link::new(
        "base_link",
        None,
        Se3::identity(),
        JointModel::FIXED,
        inertia,
    )])
    .expect("static model");
    let r_base = so3_axis_angle([1.0, 2.0, -0.5], 0.73);
    let r_local = so3_axis_angle([-0.3, 1.0, 0.8], -0.41);
    let base_static = BaseState::stationary(se3(r_base, [1.2, -0.4, 0.8]));
    let kin_static = forward_kinematics(&static_model, base_static, &[], &[]).expect("fk");
    let scene_static = SensorScene {
        sites: vec![SiteSpec {
            body: Some(0),
            local_pose: se3(r_local, [0.15, -0.08, 0.22]),
            shape: SiteShape::Point,
        }],
        geoms: Vec::new(),
        cameras: Vec::new(),
    };
    let mut inputs_static =
        SensorInputs::minimal(0.0, base_static, &[], &[], &[], gravity, &kin_static);
    let b_world = [2.1e-5, -0.4e-5, -4.3e-5];
    inputs_static.magnetic_world = b_world;
    let mut cache_static = SensorEvalCache::new(&static_model);
    let bindings = [
        SensorBinding::new(RoboticsSensorKind::Accelerometer { site: 0 }, None, 0),
        SensorBinding::new(RoboticsSensorKind::Gyro { site: 0 }, None, 3),
        SensorBinding::new(RoboticsSensorKind::Velocimeter { site: 0 }, None, 6),
        SensorBinding::new(RoboticsSensorKind::Magnetometer { site: 0 }, None, 9),
    ];
    let mut data = vec![0.0; total_sensor_dim(&bindings)];
    evaluate_all_stages(
        &static_model,
        &scene_static,
        &inputs_static,
        &bindings,
        &mut cache_static,
        &mut data,
    )
    .expect("eval static");
    let r_site = r_base.compose(r_local).expect("compose").matrix();
    assert_vec3_close(
        &data[0..3],
        mat3_t_mul(r_site, [0.0, 0.0, g]),
        1.0e-13,
        "static_accel",
    );
    assert_vec3_close(&data[3..6], [0.0, 0.0, 0.0], 1.0e-15, "static_gyro");
    assert_vec3_close(&data[6..9], [0.0, 0.0, 0.0], 1.0e-15, "static_vel");
    assert_vec3_close(
        &data[9..12],
        mat3_t_mul(r_site, b_world),
        1.0e-15,
        "static_mag",
    );

    // 2. Free-falling AND tumbling 6-DoF Free-joint body -> Accelerometer at COM reads [0, 0, 0] <= 1e-13.
    let free_model = ArticulatedModel::new(vec![Link::new(
        "floater",
        None,
        Se3::identity(),
        JointModel::FREE,
        SpatialInertia::new(
            3.4,
            Vec3::new(0.0, 0.0, 0.0),
            diag_inertia(0.18, 0.27, 0.35),
        )
        .expect("free inertia"),
    )])
    .expect("free model");
    let q_rot = so3_axis_angle([0.4, -0.7, 0.6], 1.15);
    let qq = *q_rot.as_quat();
    let qpos = [2.5, -1.1, 4.0, qq.w, qq.x, qq.y, qq.z];
    let qvel = [1.8, -2.3, -4.1, 0.9, -1.7, 2.2];
    let base_id = BaseState::stationary(Se3::identity());
    let fd = forward_dynamics(
        &free_model,
        base_id,
        &qpos,
        &qvel,
        &[0.0; 6],
        gravity,
        &[Wrench::default()],
    )
    .expect("free fd");
    let kin_free = forward_kinematics(&free_model, base_id, &qpos, &qvel).expect("free fk");
    let scene_free = SensorScene {
        sites: vec![SiteSpec {
            body: Some(0),
            local_pose: se3(so3_axis_angle([1.0, 0.0, 1.0], 0.5), [0.0, 0.0, 0.0]),
            shape: SiteShape::Point,
        }],
        geoms: Vec::new(),
        cameras: Vec::new(),
    };
    let inputs_free = SensorInputs::minimal(
        0.1,
        base_id,
        &qpos,
        &qvel,
        &fd.generalized_acceleration,
        gravity,
        &kin_free,
    );
    let mut cache_free = SensorEvalCache::new(&free_model);
    let mut acc_free = [0.0; 3];
    evaluate_sensor(
        &free_model,
        &scene_free,
        &inputs_free,
        RoboticsSensorKind::Accelerometer { site: 0 },
        None,
        &mut cache_free,
        &mut acc_free,
    )
    .expect("freefall accel");
    assert_vec3_close(
        &acc_free,
        [0.0, 0.0, 0.0],
        1.0e-13,
        "freefall_tumbling_accel",
    );

    // 3. Spinning turntable (constant omega around +Z, qacc = 0) -> centripetal -omega^2 * r!
    let omega = 4.5_f64;
    let radius = 0.35_f64;
    let table_model = ArticulatedModel::new(vec![Link::new(
        "turntable",
        None,
        Se3::identity(),
        JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).expect("rev z"),
        SpatialInertia::new(5.0, Vec3::new(0.0, 0.0, 0.0), diag_inertia(0.5, 0.5, 0.9))
            .expect("table inertia"),
    )])
    .expect("table model");
    let q_t = [0.62];
    let qd_t = [omega];
    let qdd_t = [0.0];
    let kin_t = forward_kinematics(&table_model, base_id, &q_t, &qd_t).expect("table fk");
    let r_yaw = so3_axis_angle([0.0, 0.0, 1.0], 0.7);
    let scene_t = SensorScene {
        sites: vec![
            SiteSpec {
                body: Some(0),
                local_pose: se3(So3::identity(), [radius, 0.0, 0.0]),
                shape: SiteShape::Point,
            },
            SiteSpec {
                body: Some(0),
                local_pose: se3(r_yaw, [radius, 0.0, 0.0]),
                shape: SiteShape::Point,
            },
        ],
        geoms: Vec::new(),
        cameras: Vec::new(),
    };
    let inputs_t = SensorInputs::minimal(0.2, base_id, &q_t, &qd_t, &qdd_t, gravity, &kin_t);
    let mut cache_t = SensorEvalCache::new(&table_model);
    let mut a_aligned = [0.0; 3];
    let mut a_yawed = [0.0; 3];
    let mut gyro_t = [0.0; 3];
    let mut vel_t = [0.0; 3];
    evaluate_sensor(
        &table_model,
        &scene_t,
        &inputs_t,
        RoboticsSensorKind::Accelerometer { site: 0 },
        None,
        &mut cache_t,
        &mut a_aligned,
    )
    .expect("aligned accel");
    evaluate_sensor(
        &table_model,
        &scene_t,
        &inputs_t,
        RoboticsSensorKind::Accelerometer { site: 1 },
        None,
        &mut cache_t,
        &mut a_yawed,
    )
    .expect("yawed accel");
    evaluate_sensor(
        &table_model,
        &scene_t,
        &inputs_t,
        RoboticsSensorKind::Gyro { site: 1 },
        None,
        &mut cache_t,
        &mut gyro_t,
    )
    .expect("gyro");
    evaluate_sensor(
        &table_model,
        &scene_t,
        &inputs_t,
        RoboticsSensorKind::Velocimeter { site: 1 },
        None,
        &mut cache_t,
        &mut vel_t,
    )
    .expect("velocimeter");
    let expected_body = [-(omega * omega) * radius, 0.0, g];
    assert_vec3_close(&a_aligned, expected_body, 1.0e-13, "turntable_aligned");
    assert_vec3_close(
        &a_yawed,
        mat3_t_mul(r_yaw.matrix(), expected_body),
        1.0e-13,
        "turntable_yawed",
    );
    assert_vec3_close(
        &gyro_t,
        mat3_t_mul(r_yaw.matrix(), [0.0, 0.0, omega]),
        1.0e-14,
        "turntable_gyro",
    );
    assert_vec3_close(
        &vel_t,
        mat3_t_mul(r_yaw.matrix(), [0.0, omega * radius, 0.0]),
        1.0e-14,
        "turntable_vel",
    );
    // Lazy guard verified: both accelerometer reads reused the single rne_post_constraint pass.
    assert_eq!(cache_t.rnepost_eval_count, 1);
}

#[test]
fn g1_ft_ankle_wrist_gravity_contact_weld_and_dynamic_oracle() {
    let g = 9.81_f64;
    let gravity = Vec3::new(0.0, 0.0, -g);
    let m_upper = 12.0_f64;
    let m_foot = 2.5_f64;
    let com_foot_local = [0.06, -0.02, -0.05];
    let site_foot_local = [0.01, 0.02, 0.03];
    let r_site_local = so3_axis_angle([0.2, -0.5, 0.8], 0.55);

    // Two-link vertical leg: link 0 = upper (prismatic Z), link 1 = foot (revolute Y ankle at z = -0.8).
    let model = ArticulatedModel::new(vec![
        Link::new(
            "upper",
            None,
            Se3::identity(),
            JointModel::prismatic(Vec3::new(0.0, 0.0, 1.0), None).expect("prism z"),
            SpatialInertia::new(
                m_upper,
                Vec3::new(0.0, 0.0, 0.25),
                diag_inertia(1.1, 1.2, 0.8),
            )
            .expect("upper inertia"),
        ),
        Link::new(
            "foot",
            Some(0),
            se3(So3::identity(), [0.0, 0.0, -0.8]),
            JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).expect("ankle y"),
            SpatialInertia::new(
                m_foot,
                Vec3::new(com_foot_local[0], com_foot_local[1], com_foot_local[2]),
                diag_inertia(0.05, 0.08, 0.06),
            )
            .expect("foot inertia"),
        ),
    ])
    .expect("leg model");

    let base = BaseState::stationary(se3(So3::identity(), [0.0, 0.0, 1.0]));
    let q = [0.0, 0.0];
    let qd = [0.0, 0.0];
    let qdd_zero = [0.0, 0.0];
    let kin = forward_kinematics(&model, base, &q, &qd).expect("fk");
    let foot_origin = [0.0, 0.0, 0.2];
    let site_world = [
        foot_origin[0] + site_foot_local[0],
        foot_origin[1] + site_foot_local[1],
        foot_origin[2] + site_foot_local[2],
    ];
    let com_foot_world = [
        foot_origin[0] + com_foot_local[0],
        foot_origin[1] + com_foot_local[1],
        foot_origin[2] + com_foot_local[2],
    ];
    let scene = SensorScene {
        sites: vec![SiteSpec {
            body: Some(1),
            local_pose: se3(r_site_local, site_foot_local),
            shape: SiteShape::Box {
                half_extents: [0.12, 0.06, 0.04],
            },
        }],
        geoms: Vec::new(),
        cameras: Vec::new(),
    };
    let mut cache = SensorEvalCache::new(&model);

    // Case A: Suspended (no floor contact) -> ankle supports foot weight +m_foot * g.
    let inputs_air = SensorInputs::minimal(0.0, base, &q, &qd, &qdd_zero, gravity, &kin);
    let mut f_air = [0.0; 3];
    let mut t_air = [0.0; 3];
    evaluate_sensor(
        &model,
        &scene,
        &inputs_air,
        RoboticsSensorKind::Force { site: 0 },
        None,
        &mut cache,
        &mut f_air,
    )
    .expect("f air");
    evaluate_sensor(
        &model,
        &scene,
        &inputs_air,
        RoboticsSensorKind::Torque { site: 0 },
        None,
        &mut cache,
        &mut t_air,
    )
    .expect("t air");
    let f_grav_foot = [0.0, 0.0, m_foot * g];
    let arm_com = [
        com_foot_world[0] - site_world[0],
        com_foot_world[1] - site_world[1],
        com_foot_world[2] - site_world[2],
    ];
    let t_grav_foot = cross3(arm_com, f_grav_foot);
    assert_vec3_close(
        &f_air,
        mat3_t_mul(r_site_local.matrix(), f_grav_foot),
        1.0e-12,
        "ankle_air_force",
    );
    assert_vec3_close(
        &t_air,
        mat3_t_mul(r_site_local.matrix(), t_grav_foot),
        1.0e-12,
        "ankle_air_torque",
    );

    // Case B: Standing static with upward floor contact supporting full body weight + shear + twist.
    let p_contact = [0.11, 0.04, 0.12];
    let f_contact_w = [14.0, -7.5, (m_upper + m_foot) * g];
    let t_contact_w = [0.3, -0.2, 1.1];
    let floor_contact = SensorContact {
        contact_id: 7,
        geom_a: Some(0),
        geom_b: Some(1),
        body_a: None,    // floor
        body_b: Some(1), // foot receives +force
        pos_world: p_contact,
        normal_world: [0.0, 0.0, 1.0],
        tangent1_world: [1.0, 0.0, 0.0],
        // tangent2 = n x t1 = [0, 1, 0]
        dist: -0.0005,
        force_local: [f_contact_w[2], f_contact_w[0], f_contact_w[1]],
        torque_local: [t_contact_w[2], t_contact_w[0], t_contact_w[1]],
        linvel_world: None,
        angvel_world: None,
        active: true,
    };
    let mut inputs_stand = SensorInputs::minimal(0.0, base, &q, &qd, &qdd_zero, gravity, &kin);
    inputs_stand.contacts = std::slice::from_ref(&floor_contact);
    cache.begin_step();
    let mut f_stand = [0.0; 3];
    let mut t_stand = [0.0; 3];
    evaluate_sensor(
        &model,
        &scene,
        &inputs_stand,
        RoboticsSensorKind::Force { site: 0 },
        None,
        &mut cache,
        &mut f_stand,
    )
    .expect("f stand");
    evaluate_sensor(
        &model,
        &scene,
        &inputs_stand,
        RoboticsSensorKind::Torque { site: 0 },
        None,
        &mut cache,
        &mut t_stand,
    )
    .expect("t stand");
    let f_exp_w = [
        f_grav_foot[0] - f_contact_w[0],
        f_grav_foot[1] - f_contact_w[1],
        f_grav_foot[2] - f_contact_w[2], // equals -m_upper * g!
    ];
    let arm_c = [
        p_contact[0] - site_world[0],
        p_contact[1] - site_world[1],
        p_contact[2] - site_world[2],
    ];
    let tc_at_site = cross3(arm_c, f_contact_w);
    let t_exp_w = [
        t_grav_foot[0] - tc_at_site[0] - t_contact_w[0],
        t_grav_foot[1] - tc_at_site[1] - t_contact_w[1],
        t_grav_foot[2] - tc_at_site[2] - t_contact_w[2],
    ];
    assert!((f_exp_w[2] + m_upper * g).abs() <= 1.0e-12);
    assert_vec3_close(
        &f_stand,
        mat3_t_mul(r_site_local.matrix(), f_exp_w),
        1.0e-11,
        "ankle_stand_force",
    );
    assert_vec3_close(
        &t_stand,
        mat3_t_mul(r_site_local.matrix(), t_exp_w),
        1.0e-11,
        "ankle_stand_torque",
    );
    // Upper link vertical residual generalized force is zero because floor balances total weight!
    assert!(cache.cfrc_generalized[0].abs() <= 1.0e-11);

    // Case C: Dynamic acceleration a_z = +3.2 m/s^2 (moving wrist/payload -> m * (a - g)).
    let a_z = 3.2_f64;
    let qdd_dyn = [a_z, 0.0];
    let inputs_dyn = SensorInputs::minimal(0.0, base, &q, &qd, &qdd_dyn, gravity, &kin);
    cache.begin_step();
    let mut f_dyn = [0.0; 3];
    evaluate_sensor(
        &model,
        &scene,
        &inputs_dyn,
        RoboticsSensorKind::Force { site: 0 },
        None,
        &mut cache,
        &mut f_dyn,
    )
    .expect("f dyn");
    assert_vec3_close(
        &f_dyn,
        mat3_t_mul(r_site_local.matrix(), [0.0, 0.0, m_foot * (a_z + g)]),
        1.0e-12,
        "dynamic_wrist_force",
    );

    // Case D: Moreau-Jean persistent contact bridge sign check.
    let dt_s = 0.002;
    let mj_contact = PersistentArticulatedContact {
        id: 99,
        key: ManifoldKey::new(11, 22, 3),
        link_a: 1,
        point_link_a: Vec3::new(0.11, 0.04, -0.08),
        link_b: None,
        env_point_world: Vec3::new(0.11, 0.04, 0.12),
        env_velocity_world: Vec3::new(0.0, 0.0, 0.0),
        surface_velocity_tangent: [0.0; 3],
        normal_world: Vec3::new(0.0, 0.0, 1.0),
        tangent1_world: Vec3::new(1.0, 0.0, 0.0),
        signed_gap_m: -0.0005,
        activation_tolerance_m: 1.0e-4,
        friction: FrictionBound::Circular { mu: 0.7 },
        restitution: 0.0,
    };
    let impulse = [
        f_contact_w[2] * dt_s,
        f_contact_w[0] * dt_s,
        f_contact_w[1] * dt_s,
    ];
    let bridged = SensorContact::from_moreau_jean_articulated(&mj_contact, impulse, dt_s, &kin)
        .expect("bridge");
    assert_eq!(bridged.body_a, None);
    assert_eq!(bridged.body_b, Some(1));
    assert_vec3_close(
        &bridged.force_local,
        [f_contact_w[2], f_contact_w[0], f_contact_w[1]],
        1.0e-11,
        "mj_bridge_force",
    );

    // Case E: Weld equality quaternion-adjoint duality + post-constraint RNE generalized recovery.
    let weld_model = ArticulatedModel::new(vec![Link::new(
        "free_body",
        None,
        Se3::identity(),
        JointModel::FREE,
        SpatialInertia::new(
            4.0,
            Vec3::new(0.05, -0.03, 0.02),
            diag_inertia(0.3, 0.4, 0.5),
        )
        .expect("weld inertia"),
    )])
    .expect("weld model");
    let qa = so3_axis_angle([0.5, -0.2, 0.8], 2.3);
    let relpose = so3_axis_angle([-0.4, 0.9, 0.1], 1.7);
    let torquescale = 2.5;
    let qa_q = *qa.as_quat();
    let qpos_w = [0.3, -0.4, 0.7, qa_q.w, qa_q.x, qa_q.y, qa_q.z];
    let qvel_w = [0.2, -0.5, 0.1, 0.7, -0.4, 0.9];
    let tau_w = [1.5, -2.0, 3.0, 0.4, -0.6, 0.8];
    let eq_set = EqualitySet::new(vec![EqualityConstraint::Weld {
        link_a: 0,
        anchor_a: Vec3::new(0.1, -0.2, 0.15),
        link_b: None,
        anchor_b: Vec3::new(0.35, -0.5, 0.8),
        relpose,
        torquescale,
    }]);
    let cfd = constrained_forward_dynamics(
        &weld_model,
        BaseState::stationary(Se3::identity()),
        &qpos_w,
        &qvel_w,
        &tau_w,
        gravity,
        &[Wrench::default()],
        &eq_set,
        EqualityStabilization::ZERO,
    )
    .expect("cfd");
    let eval = evaluate_equalities(
        &weld_model,
        BaseState::stationary(Se3::identity()),
        &qpos_w,
        &qvel_w,
        &eq_set,
    )
    .expect("eval eq");
    // Check exact virtual-work duality: m_rot . (J_rot * qvel) == tau_adj . omega_world.
    let m_rot = [cfd.multipliers[3], cfd.multipliers[4], cfd.multipliers[5]];
    let tau_adj = weld_adjoint_torque_world(qa, So3::identity(), relpose, torquescale, m_rot);
    let omega_world = mat3_mul(qa.matrix(), [qvel_w[3], qvel_w[4], qvel_w[5]]);
    let lhs = m_rot[0] * eval.cvel[3] + m_rot[1] * eval.cvel[4] + m_rot[2] * eval.cvel[5];
    let rhs =
        tau_adj[0] * omega_world[0] + tau_adj[1] * omega_world[1] + tau_adj[2] * omega_world[2];
    assert!(
        (lhs - rhs).abs() <= 1.0e-13,
        "weld adjoint duality: lhs={lhs} rhs={rhs}"
    );
    // And rne_post_constraint recovers the exact applied generalized force `tau_w`!
    let kin_w = forward_kinematics(
        &weld_model,
        BaseState::stationary(Se3::identity()),
        &qpos_w,
        &qvel_w,
    )
    .expect("fk weld");
    let mut inputs_weld = SensorInputs::minimal(
        0.0,
        BaseState::stationary(Se3::identity()),
        &qpos_w,
        &qvel_w,
        &cfd.generalized_acceleration,
        gravity,
        &kin_w,
    );
    inputs_weld.equalities = Some((&eq_set, &cfd.multipliers));
    let mut cache_w = SensorEvalCache::new(&weld_model);
    assert!(rne_post_constraint(&weld_model, &inputs_weld, &mut cache_w).expect("rne weld"));
    for k in 0..6 {
        let err = (cache_w.cfrc_generalized[k] - tau_w[k]).abs();
        assert!(
            err <= 1.0e-11,
            "weld rne_post generalized[{k}]: got {} expected {} (err {err:e})",
            cache_w.cfrc_generalized[k],
            tau_w[k]
        );
    }

    // Spatial tendon wrench also transfers cleanly into cfrc_ext_body.
    let tendon_w = SpatialTendonWrench {
        body: 1,
        point_world: p_contact,
        force_world: [0.0, 0.0, 10.0],
        torque_world: [0.0, 0.0, 0.0],
    };
    let mut inputs_ten = SensorInputs::minimal(0.0, base, &q, &qd, &qdd_zero, gravity, &kin);
    inputs_ten.tendon_wrenches = std::slice::from_ref(&tendon_w);
    cache.begin_step();
    let mut f_ten = [0.0; 3];
    evaluate_sensor(
        &model,
        &scene,
        &inputs_ten,
        RoboticsSensorKind::Force { site: 0 },
        None,
        &mut cache,
        &mut f_ten,
    )
    .expect("tendon force");
    assert_vec3_close(
        &f_ten,
        mat3_t_mul(r_site_local.matrix(), [0.0, 0.0, m_foot * g - 10.0]),
        1.0e-12,
        "tendon_ankle_force",
    );
}

#[test]
fn g0_contact_sensor_netforce_flip_xbody_and_tiebreak() {
    let inertia = SpatialInertia::new(1.0, Vec3::new(0.0, 0.0, 0.0), diag_inertia(0.1, 0.1, 0.1))
        .expect("inertia");
    // 3-link chain: 0 -> 1 -> 2, plus independent branch 3 (child of 0).
    let model = ArticulatedModel::new(vec![
        Link::new("root", None, Se3::identity(), JointModel::FIXED, inertia),
        Link::new(
            "child",
            Some(0),
            se3(So3::identity(), [0.0, 0.0, -0.5]),
            JointModel::FIXED,
            inertia,
        ),
        Link::new(
            "grandchild",
            Some(1),
            se3(So3::identity(), [0.0, 0.0, -0.5]),
            JointModel::FIXED,
            inertia,
        ),
        Link::new(
            "other_branch",
            Some(0),
            se3(So3::identity(), [2.0, 0.0, 0.0]),
            JointModel::FIXED,
            inertia,
        ),
    ])
    .expect("chain");
    let base = BaseState::stationary(Se3::identity());
    let kin = forward_kinematics(&model, base, &[], &[]).expect("fk");
    let scene = SensorScene {
        sites: vec![SiteSpec {
            body: Some(2),
            local_pose: Se3::identity(),
            shape: SiteShape::Box {
                half_extents: [0.5, 0.5, 0.2],
            },
        }],
        geoms: Vec::new(),
        cameras: Vec::new(),
    };

    // Tilted contact normal for c2 to prove nontrivial basis transform & reverse flip.
    let inv_s2 = 1.0 / det::sqrt(2.0);
    let contacts = vec![
        SensorContact {
            contact_id: 30,
            geom_a: Some(100),
            geom_b: Some(200),
            body_a: None,
            body_b: Some(2),
            pos_world: [0.2, 0.1, -1.0],
            normal_world: [0.0, 0.0, 1.0],
            tangent1_world: [1.0, 0.0, 0.0],
            dist: -0.002,
            force_local: [40.0, 6.0, -4.0],
            torque_local: [0.5, -0.2, 0.3],
            linvel_world: Some([0.1, -0.2, 0.3]),
            angvel_world: Some([0.0, 0.0, 0.5]),
            active: true,
        },
        SensorContact {
            contact_id: 10,
            geom_a: Some(100),
            geom_b: Some(201),
            body_a: None,
            body_b: Some(2),
            pos_world: [-0.3, 0.2, -1.0],
            normal_world: [0.0, inv_s2, inv_s2],
            tangent1_world: [1.0, 0.0, 0.0],
            dist: -0.002,                   // exact tie with contact_id 30!
            force_local: [40.0, -6.0, 4.0], // exact ||f||^2 tie with contact_id 30!
            torque_local: [-0.1, 0.4, -0.2],
            linvel_world: Some([0.0, 0.1, -0.1]),
            angvel_world: Some([0.0; 3]),
            active: true,
        },
        SensorContact {
            contact_id: 20,
            geom_a: Some(100),
            geom_b: Some(202),
            body_a: None,
            body_b: Some(2),
            pos_world: [0.1, -0.4, -0.95],
            normal_world: [0.0, 0.0, 1.0],
            tangent1_world: [0.0, 1.0, 0.0],
            dist: -0.0, // tests -0.0 vs +0.0 tie canonicalization
            force_local: [25.0, 0.0, 5.0],
            torque_local: [0.0, 0.0, 0.0],
            linvel_world: None,
            angvel_world: None,
            active: true,
        },
        // Unrelated contact on branch 3 (outside site 0 and outside XBody(1)).
        SensorContact {
            contact_id: 5,
            geom_a: Some(100),
            geom_b: Some(300),
            body_a: None,
            body_b: Some(3),
            pos_world: [2.0, 0.0, 0.0],
            normal_world: [0.0, 0.0, 1.0],
            tangent1_world: [1.0, 0.0, 0.0],
            dist: -0.01,
            force_local: [999.0, 0.0, 0.0],
            torque_local: [0.0; 3],
            linvel_world: None,
            angvel_world: None,
            active: true,
        },
    ];
    let mut inputs =
        SensorInputs::minimal(0.0, base, &[], &[], &[], Vec3::new(0.0, 0.0, -9.81), &kin);
    inputs.contacts = &contacts;
    let mut cache = SensorEvalCache::new(&model);

    // Stage inference checks.
    assert_eq!(
        ContactFieldMask::FOUND
            .union(ContactFieldMask::DIST)
            .union(ContactFieldMask::POS)
            .required_stage(ContactReduction::MinDist),
        SensorStage::Pos
    );
    assert_eq!(
        ContactFieldMask::LINVEL.required_stage(ContactReduction::None),
        SensorStage::Vel
    );
    assert_eq!(
        ContactFieldMask::POS.required_stage(ContactReduction::MaxForce),
        SensorStage::Acc
    );
    assert_eq!(
        ContactFieldMask::POS.required_stage(ContactReduction::NetForce),
        SensorStage::Acc
    );

    // 1. NetForce on (World, XBody(1)) matches grandchild (link 2) contacts 0, 1, 2 (excludes link 3!).
    let mask_all = ContactFieldMask::FOUND
        .union(ContactFieldMask::FORCE)
        .union(ContactFieldMask::TORQUE)
        .union(ContactFieldMask::DIST)
        .union(ContactFieldMask::POS)
        .union(ContactFieldMask::NORMAL)
        .union(ContactFieldMask::TANGENT);
    let cfg_net = ContactSensorConfig {
        obj1: ContactMatchTarget::World,
        obj2: ContactMatchTarget::XBody(1),
        fields: mask_all,
        reduction: ContactReduction::NetForce,
        max_slots: 1,
    };
    let mut out_net = vec![0.0; cfg_net.output_dim()];
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::Contact(cfg_net),
        None,
        &mut cache,
        &mut out_net,
    )
    .expect("netforce");
    // Manual centroid + wrench sum over contacts[0..3].
    let mut w_sum = 0.0;
    let mut c_sum = [0.0; 3];
    for c in &contacts[0..3] {
        let w = det::sqrt(
            c.force_local[0] * c.force_local[0]
                + c.force_local[1] * c.force_local[1]
                + c.force_local[2] * c.force_local[2],
        );
        w_sum += w;
        for k in 0..3 {
            c_sum[k] += w * c.pos_world[k];
        }
    }
    let centroid = [c_sum[0] / w_sum, c_sum[1] / w_sum, c_sum[2] / w_sum];
    let mut f_sum = [0.0; 3];
    let mut t_sum = [0.0; 3];
    for c in &contacts[0..3] {
        let t2 = cross3(c.normal_world, c.tangent1_world);
        let fw = [
            c.normal_world[0] * c.force_local[0]
                + c.tangent1_world[0] * c.force_local[1]
                + t2[0] * c.force_local[2],
            c.normal_world[1] * c.force_local[0]
                + c.tangent1_world[1] * c.force_local[1]
                + t2[1] * c.force_local[2],
            c.normal_world[2] * c.force_local[0]
                + c.tangent1_world[2] * c.force_local[1]
                + t2[2] * c.force_local[2],
        ];
        let tw = [
            c.normal_world[0] * c.torque_local[0]
                + c.tangent1_world[0] * c.torque_local[1]
                + t2[0] * c.torque_local[2],
            c.normal_world[1] * c.torque_local[0]
                + c.tangent1_world[1] * c.torque_local[1]
                + t2[1] * c.torque_local[2],
            c.normal_world[2] * c.torque_local[0]
                + c.tangent1_world[2] * c.torque_local[1]
                + t2[2] * c.torque_local[2],
        ];
        let arm = [
            c.pos_world[0] - centroid[0],
            c.pos_world[1] - centroid[1],
            c.pos_world[2] - centroid[2],
        ];
        let ind = cross3(arm, fw);
        for k in 0..3 {
            f_sum[k] += fw[k];
            t_sum[k] += tw[k] + ind[k];
        }
    }
    assert_eq!(out_net[0], 3.0);
    assert_vec3_close(&out_net[1..4], f_sum, 1.0e-13, "netforce_f");
    assert_vec3_close(&out_net[4..7], t_sum, 1.0e-13, "netforce_t");
    assert_eq!(out_net[7], 0.0);
    assert_vec3_close(&out_net[8..11], centroid, 1.0e-14, "netforce_centroid");
    assert_vec3_close(&out_net[11..14], [1.0, 0.0, 0.0], 0.0, "netforce_normal");
    assert_vec3_close(&out_net[14..17], [0.0, 1.0, 0.0], 0.0, "netforce_tangent");

    // Body(1) (non-subtree) must NOT match grandchild (link 2).
    let cfg_body_only = ContactSensorConfig {
        obj1: ContactMatchTarget::World,
        obj2: ContactMatchTarget::Body(1),
        fields: ContactFieldMask::FOUND,
        reduction: ContactReduction::None,
        max_slots: 1,
    };
    let mut found_body1 = [0.0; 1];
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::Contact(cfg_body_only),
        None,
        &mut cache,
        &mut found_body1,
    )
    .expect("body1");
    assert_eq!(found_body1[0], 0.0);

    // 2. Reverse match (XBody(1), World) flips NetForce wrench cleanly!
    let cfg_net_rev = ContactSensorConfig {
        obj1: ContactMatchTarget::XBody(1),
        obj2: ContactMatchTarget::World,
        ..cfg_net
    };
    let mut out_net_rev = vec![0.0; cfg_net_rev.output_dim()];
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::Contact(cfg_net_rev),
        None,
        &mut cache,
        &mut out_net_rev,
    )
    .expect("netforce rev");
    assert_vec3_close(
        &out_net_rev[1..4],
        [-f_sum[0], -f_sum[1], -f_sum[2]],
        1.0e-13,
        "netforce_rev_f",
    );
    assert_vec3_close(
        &out_net_rev[4..7],
        [-t_sum[0], -t_sum[1], -t_sum[2]],
        1.0e-13,
        "netforce_rev_t",
    );

    // 3. Per-contact reverse match (Geom(201), Geom(100)) flips normal & tangent and z-flips local force
    //    so reconstructed world force R' * f' == -R * f!
    let mask_frame = ContactFieldMask::FORCE
        .union(ContactFieldMask::NORMAL)
        .union(ContactFieldMask::TANGENT)
        .union(ContactFieldMask::LINVEL);
    let cfg_fwd = ContactSensorConfig {
        obj1: ContactMatchTarget::Geom(100),
        obj2: ContactMatchTarget::Geom(201),
        fields: mask_frame,
        reduction: ContactReduction::None,
        max_slots: 1,
    };
    let cfg_rev = ContactSensorConfig {
        obj1: ContactMatchTarget::Geom(201),
        obj2: ContactMatchTarget::Geom(100),
        ..cfg_fwd
    };
    let mut fwd = vec![0.0; cfg_fwd.output_dim()];
    let mut rev = vec![0.0; cfg_rev.output_dim()];
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::Contact(cfg_fwd),
        None,
        &mut cache,
        &mut fwd,
    )
    .expect("fwd");
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::Contact(cfg_rev),
        None,
        &mut cache,
        &mut rev,
    )
    .expect("rev");
    assert_vec3_close(
        &rev[3..6],
        [-fwd[3], -fwd[4], -fwd[5]],
        1.0e-15,
        "flip_normal",
    );
    assert_vec3_close(
        &rev[6..9],
        [-fwd[6], -fwd[7], -fwd[8]],
        1.0e-15,
        "flip_tangent",
    );
    let t2_f = cross3([fwd[3], fwd[4], fwd[5]], [fwd[6], fwd[7], fwd[8]]);
    let t2_r = cross3([rev[3], rev[4], rev[5]], [rev[6], rev[7], rev[8]]);
    let fw_f = [
        fwd[3] * fwd[0] + fwd[6] * fwd[1] + t2_f[0] * fwd[2],
        fwd[4] * fwd[0] + fwd[7] * fwd[1] + t2_f[1] * fwd[2],
        fwd[5] * fwd[0] + fwd[8] * fwd[1] + t2_f[2] * fwd[2],
    ];
    let fw_r = [
        rev[3] * rev[0] + rev[6] * rev[1] + t2_r[0] * rev[2],
        rev[4] * rev[0] + rev[7] * rev[1] + t2_r[1] * rev[2],
        rev[5] * rev[0] + rev[8] * rev[1] + t2_r[2] * rev[2],
    ];
    assert_vec3_close(
        &fw_r,
        [-fw_f[0], -fw_f[1], -fw_f[2]],
        1.0e-13,
        "flip_world_force",
    );

    // 4. Deterministic MinDist and MaxForce tie-breaking by contact_id (10 beats 30 even though 30 came first!).
    let cfg_mindist = ContactSensorConfig {
        obj1: ContactMatchTarget::Site(0),
        obj2: ContactMatchTarget::Wildcard,
        fields: ContactFieldMask::FOUND.union(ContactFieldMask::POS),
        reduction: ContactReduction::MinDist,
        max_slots: 2,
    };
    let mut md = vec![0.0; cfg_mindist.output_dim()];
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::Contact(cfg_mindist),
        None,
        &mut cache,
        &mut md,
    )
    .expect("mindist");
    assert_eq!(md[0], 3.0);
    assert_vec3_close(
        &md[1..4],
        contacts[1].pos_world,
        0.0,
        "mindist_tie_first_id10",
    );
    assert_vec3_close(
        &md[5..8],
        contacts[0].pos_world,
        0.0,
        "mindist_tie_second_id30",
    );

    let cfg_maxf = ContactSensorConfig {
        reduction: ContactReduction::MaxForce,
        ..cfg_mindist
    };
    let mut mf = vec![0.0; cfg_maxf.output_dim()];
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::Contact(cfg_maxf),
        None,
        &mut cache,
        &mut mf,
    )
    .expect("maxforce");
    assert_vec3_close(
        &mf[1..4],
        contacts[1].pos_world,
        0.0,
        "maxforce_tie_first_id10",
    );
    assert_vec3_close(
        &mf[5..8],
        contacts[0].pos_world,
        0.0,
        "maxforce_tie_second_id30",
    );

    // 5. Touch sensor on site 0 sums normal forces of contacts inside site 0 (40 + 40 + 25 = 105 N),
    //    WITHOUT triggering rne_post_constraint!
    let mut touch = [0.0; 1];
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::Touch { site: 0 },
        None,
        &mut cache,
        &mut touch,
    )
    .expect("touch");
    assert!((touch[0] - 105.0).abs() <= 1.0e-13);
    assert_eq!(cache.rnepost_eval_count, 0);
}

#[test]
fn g0_frame_linvel_and_linacc_rotating_ref_coriolis_vs_fd() {
    let inertia = SpatialInertia::new(1.5, Vec3::new(0.0, 0.0, 0.0), diag_inertia(0.2, 0.2, 0.2))
        .expect("inertia");
    // Two independent branches on a fixed base:
    // - link 0: rotating/revolving reference carrier (revolute Z, then revolute X in link 1)
    // - link 2: translating & rotating target arm (prismatic X, then revolute Y in link 3)
    let model = ArticulatedModel::new(vec![
        Link::new(
            "ref_yaw",
            None,
            se3(So3::identity(), [0.2, -0.1, 0.3]),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).expect("z"),
            inertia,
        ),
        Link::new(
            "ref_roll",
            Some(0),
            se3(So3::identity(), [0.4, 0.15, 0.0]),
            JointModel::revolute(Vec3::new(1.0, 0.0, 0.0), None).expect("x"),
            inertia,
        ),
        Link::new(
            "tgt_slide",
            None,
            se3(So3::identity(), [0.0, 0.5, 0.1]),
            JointModel::prismatic(Vec3::new(1.0, 0.0, 0.0), None).expect("px"),
            inertia,
        ),
        Link::new(
            "tgt_pitch",
            Some(2),
            se3(So3::identity(), [0.3, 0.2, 0.4]),
            JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).expect("ry"),
            inertia,
        ),
    ])
    .expect("model");
    let scene = SensorScene {
        sites: vec![
            SiteSpec {
                body: Some(1),
                local_pose: se3(so3_axis_angle([0.3, 0.7, -0.2], 0.4), [0.25, -0.3, 0.12]),
                shape: SiteShape::Point,
            },
            SiteSpec {
                body: Some(3),
                local_pose: se3(so3_axis_angle([-0.5, 0.2, 0.6], -0.6), [0.6, 0.35, -0.22]),
                shape: SiteShape::Point,
            },
        ],
        geoms: Vec::new(),
        cameras: Vec::new(),
    };
    let base = BaseState::stationary(Se3::identity());
    let gravity = Vec3::new(0.0, 0.0, -9.81);
    let q0 = [0.45, -0.32, 0.65, 0.81];
    let qd0 = [2.4, -1.7, 0.9, -2.1];
    let qdd0 = [-1.3, 2.2, 0.7, 1.5];

    let eval_at = |dt: f64| -> ([f64; 3], [f64; 3], [f64; 3], [f64; 3]) {
        let q = [
            q0[0] + qd0[0] * dt + 0.5 * qdd0[0] * dt * dt,
            q0[1] + qd0[1] * dt + 0.5 * qdd0[1] * dt * dt,
            q0[2] + qd0[2] * dt + 0.5 * qdd0[2] * dt * dt,
            q0[3] + qd0[3] * dt + 0.5 * qdd0[3] * dt * dt,
        ];
        let qd = [
            qd0[0] + qdd0[0] * dt,
            qd0[1] + qdd0[1] * dt,
            qd0[2] + qdd0[2] * dt,
            qd0[3] + qdd0[3] * dt,
        ];
        let kin = forward_kinematics(&model, base, &q, &qd).expect("fk");
        let inputs = SensorInputs::minimal(dt, base, &q, &qd, &qdd0, gravity, &kin);
        let mut cache = SensorEvalCache::new(&model);
        let mut pos = [0.0; 3];
        let mut vel = [0.0; 3];
        let mut angvel = [0.0; 3];
        let mut acc = [0.0; 3];
        evaluate_sensor(
            &model,
            &scene,
            &inputs,
            RoboticsSensorKind::FramePos {
                target: FrameRef::Site(1),
                ref_frame: Some(FrameRef::Site(0)),
            },
            None,
            &mut cache,
            &mut pos,
        )
        .expect("pos");
        evaluate_sensor(
            &model,
            &scene,
            &inputs,
            RoboticsSensorKind::FrameLinVel {
                target: FrameRef::Site(1),
                ref_frame: Some(FrameRef::Site(0)),
            },
            None,
            &mut cache,
            &mut vel,
        )
        .expect("vel");
        evaluate_sensor(
            &model,
            &scene,
            &inputs,
            RoboticsSensorKind::FrameAngVel {
                target: FrameRef::Site(1),
                ref_frame: Some(FrameRef::Site(0)),
            },
            None,
            &mut cache,
            &mut angvel,
        )
        .expect("angvel");
        evaluate_sensor(
            &model,
            &scene,
            &inputs,
            RoboticsSensorKind::FrameLinAcc {
                target: FrameRef::Site(1),
                ref_frame: Some(FrameRef::Site(0)),
            },
            None,
            &mut cache,
            &mut acc,
        )
        .expect("acc");
        (pos, vel, angvel, acc)
    };

    let (_, vel0, _, acc0) = eval_at(0.0);
    let h = 1.0e-5;
    let (pm2, vm2, _, _) = eval_at(-2.0 * h);
    let (pm1, vm1, _, _) = eval_at(-h);
    let (pp1, vp1, _, _) = eval_at(h);
    let (pp2, vp2, _, _) = eval_at(2.0 * h);
    let fd_vel = [
        (-pp2[0] + 8.0 * pp1[0] - 8.0 * pm1[0] + pm2[0]) / (12.0 * h),
        (-pp2[1] + 8.0 * pp1[1] - 8.0 * pm1[1] + pm2[1]) / (12.0 * h),
        (-pp2[2] + 8.0 * pp1[2] - 8.0 * pm1[2] + pm2[2]) / (12.0 * h),
    ];
    let fd_acc = [
        (-vp2[0] + 8.0 * vp1[0] - 8.0 * vm1[0] + vm2[0]) / (12.0 * h),
        (-vp2[1] + 8.0 * vp1[1] - 8.0 * vm1[1] + vm2[1]) / (12.0 * h),
        (-vp2[2] + 8.0 * vp1[2] - 8.0 * vm1[2] + vm2[2]) / (12.0 * h),
    ];
    assert_vec3_close(&vel0, fd_vel, 1.0e-10, "frame_linvel_coriolis_vs_fd");
    assert_vec3_close(&acc0, fd_acc, 1.0e-8, "frame_linacc_rel_vs_fd");

    // Ensure the Coriolis term (r x omega_ref) was genuinely large (> 1.0 m/s), not degenerate zero!
    let kin0 = forward_kinematics(&model, base, &q0, &qd0).expect("fk0");
    let inputs0 = SensorInputs::minimal(0.0, base, &q0, &qd0, &qdd0, gravity, &kin0);
    let mut cache0 = SensorEvalCache::new(&model);
    let mut v_tgt_w = [0.0; 3];
    let mut v_ref_w = [0.0; 3];
    evaluate_sensor(
        &model,
        &scene,
        &inputs0,
        RoboticsSensorKind::FrameLinVel {
            target: FrameRef::Site(1),
            ref_frame: None,
        },
        None,
        &mut cache0,
        &mut v_tgt_w,
    )
    .expect("vt");
    evaluate_sensor(
        &model,
        &scene,
        &inputs0,
        RoboticsSensorKind::FrameLinVel {
            target: FrameRef::Site(0),
            ref_frame: None,
        },
        None,
        &mut cache0,
        &mut v_ref_w,
    )
    .expect("vr");
    let naive_norm = det::sqrt(
        (v_tgt_w[0] - v_ref_w[0]) * (v_tgt_w[0] - v_ref_w[0])
            + (v_tgt_w[1] - v_ref_w[1]) * (v_tgt_w[1] - v_ref_w[1])
            + (v_tgt_w[2] - v_ref_w[2]) * (v_tgt_w[2] - v_ref_w[2]),
    );
    let true_norm = det::sqrt(vel0[0] * vel0[0] + vel0[1] * vel0[1] + vel0[2] * vel0[2]);
    assert!(
        (naive_norm - true_norm).abs() > 0.25,
        "Coriolis term must be nontrivial"
    );

    // Also verify FrameAxis & FrameQuat orthogonality and global FrameLinAcc proper gravity shift.
    let mut ax_x = [0.0; 3];
    let mut ax_y = [0.0; 3];
    let mut fq = [0.0; 4];
    let mut a_ang_rel = [0.0; 3];
    evaluate_sensor(
        &model,
        &scene,
        &inputs0,
        RoboticsSensorKind::FrameAxis {
            target: FrameRef::Site(1),
            axis: FrameAxis::X,
            ref_frame: Some(FrameRef::Site(0)),
        },
        None,
        &mut cache0,
        &mut ax_x,
    )
    .expect("ax_x");
    evaluate_sensor(
        &model,
        &scene,
        &inputs0,
        RoboticsSensorKind::FrameAxis {
            target: FrameRef::Site(1),
            axis: FrameAxis::Y,
            ref_frame: Some(FrameRef::Site(0)),
        },
        None,
        &mut cache0,
        &mut ax_y,
    )
    .expect("ax_y");
    evaluate_sensor(
        &model,
        &scene,
        &inputs0,
        RoboticsSensorKind::FrameQuat {
            target: FrameRef::Site(1),
            ref_frame: Some(FrameRef::Site(0)),
        },
        None,
        &mut cache0,
        &mut fq,
    )
    .expect("fq");
    evaluate_sensor(
        &model,
        &scene,
        &inputs0,
        RoboticsSensorKind::FrameAngAcc {
            target: FrameRef::Site(1),
            ref_frame: Some(FrameRef::Site(0)),
        },
        None,
        &mut cache0,
        &mut a_ang_rel,
    )
    .expect("a_ang_rel");
    let dot_xy = ax_x[0] * ax_y[0] + ax_x[1] * ax_y[1] + ax_x[2] * ax_y[2];
    assert!(dot_xy.abs() <= 1.0e-14);
    let q_norm = det::sqrt(fq[0] * fq[0] + fq[1] * fq[1] + fq[2] * fq[2] + fq[3] * fq[3]);
    assert!((q_norm - 1.0).abs() <= 1.0e-14);
    let (_, _, wm2, _) = eval_at(-2.0 * h);
    let (_, _, wm1, _) = eval_at(-h);
    let (_, _, wp1, _) = eval_at(h);
    let (_, _, wp2, _) = eval_at(2.0 * h);
    let fd_ang_acc = [
        (-wp2[0] + 8.0 * wp1[0] - 8.0 * wm1[0] + wm2[0]) / (12.0 * h),
        (-wp2[1] + 8.0 * wp1[1] - 8.0 * wm1[1] + wm2[1]) / (12.0 * h),
        (-wp2[2] + 8.0 * wp1[2] - 8.0 * wm1[2] + wm2[2]) / (12.0 * h),
    ];
    assert_vec3_close(&a_ang_rel, fd_ang_acc, 1.0e-8, "frame_angacc_rel_vs_fd");
}

#[test]
fn g0_subtree_angmom_unitree_g1_29dof_and_lazy_guards() {
    let g1 = unitree_g1_29dof().expect("unitree_g1_29dof");
    let model = g1.model();
    let nv = model.dof_count();
    assert_eq!(nv, 29);

    // Small, safe in-limit joint positions and lively velocities across all 29 DoFs.
    let mut qpos = vec![0.0; model.qpos_count()];
    let mut qvel = vec![0.0; nv];
    let qacc = vec![0.0; nv];
    for i in 0..nv {
        qpos[i] = 0.08 * det::sin((i as f64) * 0.7 + 0.3);
        qvel[i] = 0.45 * det::cos((i as f64) * 1.1 - 0.4);
    }

    let r_base = so3_axis_angle([0.3, -0.5, 0.8], 0.42);
    let base_ff = FreeFloatingBaseState::new(
        se3(r_base, [0.45, -0.35, 0.85]),
        Twist::new(Vec3::new(0.4, -0.6, 0.9), Vec3::new(1.2, -0.8, 0.35)),
    );
    let base = BaseState::prescribed(base_ff.world_from_base, base_ff.twist_body, Twist::zero());
    let kin = forward_kinematics(model, base, &qpos, &qvel).expect("g1 fk");
    let ref_mom = free_floating_momentum(model, base_ff, &qpos, &qvel).expect("g1 momentum");

    let gravity = Vec3::new(0.0, 0.0, -9.81);
    let inputs = SensorInputs::minimal(0.5, base, &qpos, &qvel, &qacc, gravity, &kin);
    let scene = SensorScene {
        sites: vec![SiteSpec {
            body: Some(0),
            local_pose: Se3::identity(),
            shape: SiteShape::Point,
        }],
        geoms: Vec::new(),
        cameras: Vec::new(),
    };
    let mut cache = SensorEvalCache::new(model);

    let bindings = [
        SensorBinding::new(RoboticsSensorKind::SubtreeCom { root_link: 0 }, None, 0),
        SensorBinding::new(RoboticsSensorKind::PotentialEnergy, None, 3),
        SensorBinding::new(RoboticsSensorKind::Clock, None, 4),
        SensorBinding::new(RoboticsSensorKind::SubtreeLinVel { root_link: 0 }, None, 5),
        SensorBinding::new(RoboticsSensorKind::SubtreeAngMom { root_link: 0 }, None, 8),
        SensorBinding::new(RoboticsSensorKind::SubtreeAngMom { root_link: 1 }, None, 11),
        SensorBinding::new(RoboticsSensorKind::KineticEnergy, None, 14),
        SensorBinding::new(RoboticsSensorKind::Accelerometer { site: 0 }, None, 15),
        SensorBinding::new(RoboticsSensorKind::Force { site: 0 }, None, 18),
        SensorBinding::new(RoboticsSensorKind::Torque { site: 0 }, None, 21),
    ];
    let mut out = vec![0.0; total_sensor_dim(&bindings)];

    // Stage Pos: neither subtree_vel nor rne_post_constraint executes.
    let n_pos = evaluate_stage(
        model,
        &scene,
        &inputs,
        &bindings,
        SensorStage::Pos,
        &mut cache,
        &mut out,
    )
    .expect("pos stage");
    assert_eq!(n_pos, 3);
    assert!(cache.flg_subtree_com);
    assert!(!cache.flg_subtree_vel);
    assert!(!cache.flg_rnepost);
    assert_eq!(cache.subtree_vel_eval_count, 0);
    assert_eq!(cache.rnepost_eval_count, 0);

    // Stage Vel: subtree_vel executes ONCE across 3 subtree sensors; rne_post still 0!
    let n_vel = evaluate_stage(
        model,
        &scene,
        &inputs,
        &bindings,
        SensorStage::Vel,
        &mut cache,
        &mut out,
    )
    .expect("vel stage");
    assert_eq!(n_vel, 4);
    assert!(cache.flg_subtree_vel);
    assert!(!cache.flg_rnepost);
    assert_eq!(cache.subtree_vel_eval_count, 1);
    assert_eq!(cache.rnepost_eval_count, 0);

    // Stage Acc: rne_post_constraint executes ONCE across Accelerometer + Force + Torque!
    let n_acc = evaluate_stage(
        model,
        &scene,
        &inputs,
        &bindings,
        SensorStage::Acc,
        &mut cache,
        &mut out,
    )
    .expect("acc stage");
    assert_eq!(n_acc, 3);
    assert!(cache.flg_rnepost);
    assert_eq!(cache.rnepost_eval_count, 1);

    // Verify total linear momentum, kinetic energy, and Koenig-shifted centroidal angular momentum <= 1e-13!
    let m_tot = cache.subtree_mass[0];
    let com = [out[0], out[1], out[2]];
    let v_com = [out[5], out[6], out[7]];
    let l_com = [out[8], out[9], out[10]];
    let p_world = [m_tot * v_com[0], m_tot * v_com[1], m_tot * v_com[2]];
    assert_vec3_close(
        &p_world,
        [
            ref_mom.linear_momentum_world.x,
            ref_mom.linear_momentum_world.y,
            ref_mom.linear_momentum_world.z,
        ],
        1.0e-13,
        "g1_linear_momentum",
    );
    let dd_p = [
        Dd::from_f64(m_tot) * Dd::from_f64(v_com[0]),
        Dd::from_f64(m_tot) * Dd::from_f64(v_com[1]),
        Dd::from_f64(m_tot) * Dd::from_f64(v_com[2]),
    ];
    let dd_c = [
        Dd::from_f64(com[0]),
        Dd::from_f64(com[1]),
        Dd::from_f64(com[2]),
    ];
    let l_origin_reconstructed = [
        (Dd::from_f64(l_com[0]) + (dd_c[1] * dd_p[2] - dd_c[2] * dd_p[1])).to_f64(),
        (Dd::from_f64(l_com[1]) + (dd_c[2] * dd_p[0] - dd_c[0] * dd_p[2])).to_f64(),
        (Dd::from_f64(l_com[2]) + (dd_c[0] * dd_p[1] - dd_c[1] * dd_p[0])).to_f64(),
    ];
    assert_vec3_close(
        &l_origin_reconstructed,
        [
            ref_mom.angular_momentum_world.x,
            ref_mom.angular_momentum_world.y,
            ref_mom.angular_momentum_world.z,
        ],
        1.0e-13,
        "g1_total_angmom",
    );
    // Also verify interior subtree root_link = 1 (left leg) directly against brute-force sum.
    let com1 = cache.subtree_com[1];
    let vel1 = cache.subtree_linvel[1];
    let mut bf_l1 = [Dd::ZERO; 3];
    for (idx, link) in model.links().iter().enumerate() {
        let mut cur = idx;
        while cur > 1 {
            match model.links()[cur].parent() {
                Some(p) => cur = p,
                None => break,
            }
        }
        if cur != 1 {
            continue;
        }
        let inr = link.inertia();
        let m_i = inr.mass();
        let c_i = inr.center_of_mass();
        let pose_i = kin.world_from_link[idx];
        let rot_i = pose_i.rotation().matrix();
        let tw_i = kin.body_twist[idx];
        let om_b = [tw_i.angular.x, tw_i.angular.y, tw_i.angular.z];
        let c_b = [c_i.x, c_i.y, c_i.z];
        let om_x_c = cross3(om_b, c_b);
        let v_com_b = [
            tw_i.linear.x + om_x_c[0],
            tw_i.linear.y + om_x_c[1],
            tw_i.linear.z + om_x_c[2],
        ];
        let r_c = mat3_mul(rot_i, c_b);
        let p_i = pose_i.translation();
        let x_w = [p_i.x + r_c[0], p_i.y + r_c[1], p_i.z + r_c[2]];
        let v_w = mat3_mul(rot_i, v_com_b);
        let spin_w = mat3_mul(rot_i, mat3_mul(inr.inertia_com(), om_b));
        let dx = [x_w[0] - com1[0], x_w[1] - com1[1], x_w[2] - com1[2]];
        let dp = [
            m_i * (v_w[0] - vel1[0]),
            m_i * (v_w[1] - vel1[1]),
            m_i * (v_w[2] - vel1[2]),
        ];
        let orb = cross3(dx, dp);
        for k in 0..3 {
            bf_l1[k] = bf_l1[k] + Dd::from_f64(spin_w[k]) + Dd::from_f64(orb[k]);
        }
    }
    assert_vec3_close(
        &out[11..14],
        [bf_l1[0].to_f64(), bf_l1[1].to_f64(), bf_l1[2].to_f64()],
        1.0e-13,
        "g1_left_leg_subtree_angmom",
    );
    assert!(
        (out[14] - ref_mom.kinetic_energy).abs() <= 1.0e-13,
        "g1 KE mismatch: got {} expected {}",
        out[14],
        ref_mom.kinetic_energy
    );
    // Potential energy equals +m_tot * g * com_z.
    assert!((out[3] - m_tot * 9.81 * com[2]).abs() <= 1.0e-12);
    assert_eq!(out[4], 0.5);

    // begin_step resets lazy guards so a new step recomputes exactly once.
    cache.begin_step();
    assert!(!cache.flg_rnepost);
    assert!(rne_post_constraint(model, &inputs, &mut cache).expect("rne 2"));
    assert!(!rne_post_constraint(model, &inputs, &mut cache).expect("rne cached"));
    assert_eq!(cache.rnepost_eval_count, 2);
}

#[test]
fn g0_joint_ball_collision_camera_cutoff_and_exposure() {
    let inertia = SpatialInertia::new(1.0, Vec3::new(0.0, 0.0, 0.0), diag_inertia(0.1, 0.1, 0.1))
        .expect("inertia");
    let model = ArticulatedModel::new(vec![
        Link::new(
            "hinge",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).expect("rev"),
            inertia,
        ),
        Link::new(
            "ball",
            Some(0),
            se3(So3::identity(), [1.0, 0.0, 0.0]),
            JointModel::BALL,
            inertia,
        ),
    ])
    .expect("model");
    let qb = so3_axis_angle([1.0, 1.0, 0.0], 0.6);
    let qbq = *qb.as_quat();
    let qpos = [0.25, qbq.w, qbq.x, qbq.y, qbq.z];
    let qvel = [-1.5, 0.3, -0.4, 0.5];
    let qacc = [0.0; 4];
    let base = BaseState::stationary(Se3::identity());
    let kin = forward_kinematics(&model, base, &qpos, &qvel).expect("fk");

    let scene = SensorScene {
        sites: vec![SiteSpec {
            body: None,
            local_pose: se3(So3::identity(), [0.5, -0.25, -2.0]),
            shape: SiteShape::Point,
        }],
        geoms: vec![
            // 0: world floor plane z = 0
            GeomSpec {
                body: None,
                local_pose: Se3::identity(),
                shape: GeomShape::Plane,
            },
            // 1: sphere r = 0.25 at (0, 0, 1.0) -> dist to plane = 0.75
            GeomSpec {
                body: None,
                local_pose: se3(So3::identity(), [0.0, 0.0, 1.0]),
                shape: GeomShape::Sphere { radius: 0.25 },
            },
            // 2: sphere r = 0.4 at (0, 0, 0.25) -> penetrating plane by -0.15
            GeomSpec {
                body: None,
                local_pose: se3(So3::identity(), [0.0, 0.0, 0.25]),
                shape: GeomShape::Sphere { radius: 0.4 },
            },
            // 3: oriented box on body 0
            GeomSpec {
                body: Some(0),
                local_pose: se3(So3::identity(), [0.0, 0.0, 2.0]),
                shape: GeomShape::Box {
                    half_extents: [0.2, 0.3, 0.5],
                },
            },
            // 4: capsule along Z
            GeomSpec {
                body: None,
                local_pose: se3(So3::identity(), [3.0, 0.0, 1.0]),
                shape: GeomShape::Capsule {
                    radius: 0.1,
                    half_length: 0.4,
                },
            },
            // 5: ellipsoid at (0, 0, 1.2)
            GeomSpec {
                body: None,
                local_pose: se3(So3::identity(), [0.0, 0.0, 1.2]),
                shape: GeomShape::Ellipsoid {
                    radii: [0.3, 0.4, 0.5],
                },
            },
        ],
        cameras: vec![CameraSpec {
            body: None,
            local_pose: Se3::identity(),
            resolution: [640, 480],
            fovy_deg: 90.0,
            intrinsic: None,
            sensor_size: None,
            principal: None,
            orthographic: false,
            projection: fs_mbd::sensors::SensorCameraProjection::Pinhole,
            distortion: [0.0; 8],
        }],
    };
    scene.validate(&model).expect("scene valid");
    let mut inputs = SensorInputs::minimal(
        3.75,
        base,
        &qpos,
        &qvel,
        &qacc,
        Vec3::new(0.0, 0.0, -9.81),
        &kin,
    );
    let act_pos = [1.2];
    let act_vel = [-3.4];
    let act_frc = [12.5];
    let qfrc_act = [-8.0, 0.0, 0.0, 0.0];
    inputs.actuator_pos = &act_pos;
    inputs.actuator_vel = &act_vel;
    inputs.actuator_frc = &act_frc;
    inputs.qfrc_actuator = &qfrc_act;
    let override_pair = [PairDistanceSample {
        first: CollisionTarget::Geom(3),
        second: CollisionTarget::Geom(4),
        dist: 0.42,
        point_first_world: [1.0, 0.0, 0.0],
        point_second_world: [1.42, 0.0, 0.0],
    }];
    inputs.pair_distance_overrides = &override_pair;
    let mut cache = SensorEvalCache::new(&model);

    // JointPos / BallQuat / BallAngVel / ActuatorFrc / cutoff checks.
    let mut jp = [0.0; 1];
    let mut jv = [0.0; 1];
    let mut bq = [0.0; 4];
    let mut bw = [0.0; 3];
    let mut af = [0.0; 1];
    let mut clk = [0.0; 1];
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::JointPos { link: 0 },
        None,
        &mut cache,
        &mut jp,
    )
    .expect("jp");
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::JointVel { link: 0 },
        Some(1.0),
        &mut cache,
        &mut jv,
    )
    .expect("jv");
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::BallQuat { link: 1 },
        Some(0.1),
        &mut cache,
        &mut bq,
    )
    .expect("bq");
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::BallAngVel { link: 1 },
        None,
        &mut cache,
        &mut bw,
    )
    .expect("bw");
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::ActuatorFrc { actuator: 0 },
        Some(10.0),
        &mut cache,
        &mut af,
    )
    .expect("af");
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::Clock,
        Some(2.0),
        &mut cache,
        &mut clk,
    )
    .expect("clk");
    assert!((jp[0] - 0.25).abs() <= 1.0e-15);
    assert_eq!(jv[0], -1.0); // signed Real clamped to [-1.0, +1.0]
    assert!(
        (det::sqrt(bq[0] * bq[0] + bq[1] * bq[1] + bq[2] * bq[2] + bq[3] * bq[3]) - 1.0).abs()
            <= 1.0e-14
    ); // Quaternion NOT clamped!
    assert_vec3_close(&bw, [0.3, -0.4, 0.5], 1.0e-15, "ball_angvel");
    assert_eq!(af[0], 10.0);
    assert_eq!(clk[0], 2.0); // Positive clamped to [0, 2.0]

    // GeomDist / GeomNormal / GeomFromTo including cutoff radius & negative penetration preservation.
    let mut d = [0.0; 1];
    let mut ft = [0.0; 6];
    let mut gn = [0.0; 3];
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::GeomDist {
            target1: CollisionTarget::Geom(1),
            target2: CollisionTarget::Geom(0),
        },
        Some(0.5), // < 0.75 -> saturates at 0.5!
        &mut cache,
        &mut d,
    )
    .expect("dist cutoff");
    assert_eq!(d[0], 0.5);
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::GeomDist {
            target1: CollisionTarget::Geom(2),
            target2: CollisionTarget::Geom(0),
        },
        Some(0.1), // negative penetration -0.15 preserved!
        &mut cache,
        &mut d,
    )
    .expect("dist pen");
    assert!((d[0] + 0.15).abs() <= 1.0e-14);
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::GeomFromTo {
            target1: CollisionTarget::Geom(1),
            target2: CollisionTarget::Geom(0),
        },
        Some(2.0),
        &mut cache,
        &mut ft,
    )
    .expect("fromto");
    assert_vec3_close(&ft[0..3], [0.0, 0.0, 0.75], 1.0e-14, "fromto_p1");
    assert_vec3_close(&ft[3..6], [0.0, 0.0, 0.0], 1.0e-14, "fromto_p2");
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::GeomNormal {
            target1: CollisionTarget::Geom(1),
            target2: CollisionTarget::Geom(0),
        },
        Some(2.0),
        &mut cache,
        &mut gn,
    )
    .expect("geomnormal");
    assert_vec3_close(&gn, [0.0, 0.0, -1.0], 1.0e-14, "geomnormal_dir");
    // Ellipsoid-Plane (center z=1.2, rz=0.5 -> dist = 0.7) and override pair (0.42).
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::GeomDist {
            target1: CollisionTarget::Geom(5),
            target2: CollisionTarget::Geom(0),
        },
        Some(5.0),
        &mut cache,
        &mut d,
    )
    .expect("ell plane");
    assert!((d[0] - 0.7).abs() <= 1.0e-14);
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::GeomDist {
            target1: CollisionTarget::Body(0),
            target2: CollisionTarget::Geom(4),
        },
        Some(5.0),
        &mut cache,
        &mut d,
    )
    .expect("body override");
    assert!((d[0] - 0.42).abs() <= 1.0e-15);

    // CamProjection (fovy = 90 deg -> fx = fy = 240 px; target at (0.5, -0.25, -2.0)).
    let mut uv = [0.0; 2];
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::CamProjection { site: 0, camera: 0 },
        None,
        &mut cache,
        &mut uv,
    )
    .expect("camproj");
    assert!((uv[0] - (320.0 + 240.0 * 0.25)).abs() <= 1.0e-12);
    assert!((uv[1] - (240.0 + 240.0 * 0.125)).abs() <= 1.0e-12);

    // WrenchExposureIntegrator: exact SE(3) coadjoint transport across 5 moving substeps.
    let mut expo = WrenchExposureIntegrator::new();
    let f_const_world = [10.0, -6.0, 25.0];
    let p_apply = [0.4, 0.2, -0.1];
    let dt = 0.001;
    let mut last_pose = Se3::identity();
    for k in 0..5 {
        let theta = 0.18 * (k as f64);
        let pose = se3(
            so3_axis_angle([0.2, -0.4, 0.9], theta),
            [
                0.05 * (k as f64),
                -0.02 * (k as f64),
                0.1 + 0.01 * (k as f64),
            ],
        );
        // Same physical world wrench expressed in moving site frame `pose`.
        let p_s = pose.translation();
        let arm = [p_apply[0] - p_s.x, p_apply[1] - p_s.y, p_apply[2] - p_s.z];
        let tau_s_w = cross3(arm, f_const_world);
        let r = pose.rotation().matrix();
        let w_site = Wrench::new(
            Vec3::new(
                mat3_t_mul(r, tau_s_w)[0],
                mat3_t_mul(r, tau_s_w)[1],
                mat3_t_mul(r, tau_s_w)[2],
            ),
            Vec3::new(
                mat3_t_mul(r, f_const_world)[0],
                mat3_t_mul(r, f_const_world)[1],
                mat3_t_mul(r, f_const_world)[2],
            ),
        );
        expo.record_substep(pose, w_site, dt).expect("record");
        last_pose = pose;
    }
    assert!((expo.duration_s() - 0.005).abs() <= 1.0e-15);
    let mean = expo.mean_wrench_in_frame(last_pose).expect("mean");
    let p_end = last_pose.translation();
    let arm_end = [
        p_apply[0] - p_end.x,
        p_apply[1] - p_end.y,
        p_apply[2] - p_end.z,
    ];
    let r_end = last_pose.rotation().matrix();
    let exp_f = mat3_t_mul(r_end, f_const_world);
    let exp_t = mat3_t_mul(r_end, cross3(arm_end, f_const_world));
    assert_vec3_close(
        &[mean.force.x, mean.force.y, mean.force.z],
        exp_f,
        1.0e-13,
        "expo_f",
    );
    assert_vec3_close(
        &[mean.torque.x, mean.torque.y, mean.torque.z],
        exp_t,
        1.0e-13,
        "expo_t",
    );
}

#[test]
fn potential_and_kinetic_energy_sensors_include_springs_stops_and_armature() {
    use fs_mbd::articulated::joint_dynamics::{
        JointDynamicsParams, JointLimitPolicy, mechanical_energy,
    };
    use fs_mbd::articulated::JointLimits;

    let dyn0 = JointDynamicsParams::default()
        .with_armature(0.45)
        .expect("armature")
        .with_stiffness(18.0)
        .expect("stiffness")
        .with_spring_ref(0.2)
        .expect("spring_ref")
        .with_limit_policy(
            JointLimitPolicy::unilateral(0.05, 0.0, 0.01).expect("limit policy"),
        )
        .expect("set limit policy");
    let lim0 = JointLimits::new(-1.0, 0.5, 100.0, 100.0).expect("limits");
    let j0 = JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), Some(lim0))
        .expect("rev")
        .with_dynamics(dyn0)
        .expect("dyn0");

    let dyn1 = JointDynamicsParams::default()
        .with_armature(0.25)
        .expect("armature")
        .with_stiffness(12.0)
        .expect("stiffness");
    let j1 = JointModel::ball().with_dynamics(dyn1).expect("dyn1");

    let inertia = SpatialInertia::new(2.0, Vec3::new(0.0, 0.0, -0.3), diag_inertia(0.1, 0.12, 0.08))
        .expect("inertia");
    let model = ArticulatedModel::new(vec![
        Link::new("l0", None, Se3::identity(), j0, inertia),
        Link::new(
            "l1",
            Some(0),
            se3(So3::identity(), [0.0, 0.0, -0.5]),
            j1,
            inertia,
        ),
    ])
    .expect("model");

    // Link 0 enters upper stop cushion (0.48 > 0.5 - 0.05); link 1 rotated ball joint.
    let q_ball = *so3_axis_angle([1.0, 0.0, 0.0], 0.35).as_quat();
    let qpos = [0.48, q_ball.w, q_ball.x, q_ball.y, q_ball.z];
    let qvel = [1.4, -0.6, 0.8, 0.3];
    let qacc = [0.0; 4];
    let base = BaseState::stationary(Se3::identity());
    let gravity = Vec3::new(0.0, 0.0, -9.81);
    let kin = forward_kinematics(&model, base, &qpos, &qvel).expect("fk");
    let snap = mechanical_energy(&model, base, &qpos, &qvel, gravity).expect("mech energy");

    let inputs = SensorInputs::minimal(0.1, base, &qpos, &qvel, &qacc, gravity, &kin);
    let scene = SensorScene::default();
    let mut cache = SensorEvalCache::new(&model);
    let mut pe = [0.0];
    let mut ke = [0.0];
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::PotentialEnergy,
        None,
        &mut cache,
        &mut pe,
    )
    .expect("pe sensor");
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::KineticEnergy,
        None,
        &mut cache,
        &mut ke,
    )
    .expect("ke sensor");

    let expected_pe =
        snap.gravity_potential_j + snap.spring_potential_j + snap.limit_elastic_potential_j;
    let expected_ke = snap.link_kinetic_j + snap.armature_kinetic_j;
    assert!(snap.spring_potential_j > 0.0 && snap.limit_elastic_potential_j > 0.0);
    assert!(snap.armature_kinetic_j > 0.0);
    assert!(
        (pe[0] - expected_pe).abs() <= 1.0e-12,
        "pe sensor {} vs expected {expected_pe}",
        pe[0]
    );
    assert!(
        (ke[0] - expected_ke).abs() <= 1.0e-12,
        "ke sensor {} vs expected {expected_ke}",
        ke[0]
    );
}

#[test]
fn m3_inside_site_rangefinder_and_xbody_proximity_oracles() {
    // Two-link chain: link 0 (prismatic X) -> link 1 (prismatic Z), with child geom on link 1.
    let links = vec![
        Link::new(
            "carriage",
            None,
            Se3::identity(),
            JointModel::prismatic(Vec3::new(1.0, 0.0, 0.0), None).unwrap(),
            SpatialInertia::new(2.0, Vec3::new(0.0, 0.0, 0.0), diag_inertia(0.05, 0.05, 0.05))
                .unwrap(),
        ),
        Link::new(
            "probe",
            Some(0),
            Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, 0.5)).unwrap(),
            JointModel::prismatic(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
            SpatialInertia::new(1.0, Vec3::new(0.0, 0.0, 0.0), diag_inertia(0.02, 0.02, 0.02))
                .unwrap(),
        ),
    ];
    let model = ArticulatedModel::new(links).unwrap();
    let base = BaseState::stationary(Se3::identity());
    let gravity = Vec3::new(0.0, 0.0, -9.81);

    // Sites:
    // 0: World box zone centered at (0, 0, 1.0) half_extents [0.25, 0.25, 0.25]
    // 1: World sphere zone centered at (0, 0, 1.0) radius 0.30
    // 2: Rangefinder mounted on link 0 pointing along +Z (origin at (q0, 0, 0))
    // 3: Rangefinder mounted on link 0 pointing along -Z (rotated pi about X)
    // 4: Rangefinder mounted on link 1 pointing along +X (rotated +pi/2 about Y)
    let rot_neg_z = So3::exp(fs_ga::So3Tangent::new(Vec3::new(
        core::f64::consts::PI,
        0.0,
        0.0,
    )))
    .unwrap();
    let rot_pos_x = So3::exp(fs_ga::So3Tangent::new(Vec3::new(
        0.0,
        core::f64::consts::FRAC_PI_2,
        0.0,
    )))
    .unwrap();
    let scene = SensorScene {
        sites: vec![
            SiteSpec {
                body: None,
                local_pose: Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, 1.0)).unwrap(),
                shape: SiteShape::Box {
                    half_extents: [0.25, 0.25, 0.25],
                },
            },
            SiteSpec {
                body: None,
                local_pose: Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, 1.0)).unwrap(),
                shape: SiteShape::Sphere { radius: 0.30 },
            },
            SiteSpec {
                body: Some(0),
                local_pose: Se3::identity(),
                shape: SiteShape::Point,
            },
            SiteSpec {
                body: Some(0),
                local_pose: Se3::from_parts(rot_neg_z, Vec3::new(0.0, 0.0, 0.0)).unwrap(),
                shape: SiteShape::Point,
            },
            SiteSpec {
                body: Some(1),
                local_pose: Se3::from_parts(rot_pos_x, Vec3::new(0.0, 0.0, 0.0)).unwrap(),
                shape: SiteShape::Point,
            },
        ],
        geoms: vec![
            // 0: Own-body sphere on link 0 (must be excluded by rangefinders on link 0!).
            GeomSpec {
                body: Some(0),
                local_pose: Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, 0.1)).unwrap(),
                shape: GeomShape::Sphere { radius: 0.08 },
            },
            // 1: Child sphere on link 1 at local (0, 0, 0.5) => world (q0, 0, 1.0 + q1), r = 0.10.
            GeomSpec {
                body: Some(1),
                local_pose: Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, 0.5)).unwrap(),
                shape: GeomShape::Sphere { radius: 0.10 },
            },
            // 2: World floor plane at z = -0.4 (outward +Z).
            GeomSpec {
                body: None,
                local_pose: Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, -0.4)).unwrap(),
                shape: GeomShape::Plane,
            },
            // 3: World box at (2.0, 0.0, 0.5) half_extents [0.2, 0.3, 0.4].
            GeomSpec {
                body: None,
                local_pose: Se3::from_parts(So3::identity(), Vec3::new(2.0, 0.0, 0.5)).unwrap(),
                shape: GeomShape::Box {
                    half_extents: [0.2, 0.3, 0.4],
                },
            },
            // 4: World capsule centered at (0.0, 0.0, 3.0), r = 0.2, half_length = 0.5 (bottom cap at z = 2.3).
            GeomSpec {
                body: None,
                local_pose: Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, 3.0)).unwrap(),
                shape: GeomShape::Capsule {
                    radius: 0.2,
                    half_length: 0.5,
                },
            },
            // 5: World cylinder at (4.0, 0.0, 0.5), r = 0.3, half_length = 0.5.
            GeomSpec {
                body: None,
                local_pose: Se3::from_parts(So3::identity(), Vec3::new(4.0, 0.0, 0.5)).unwrap(),
                shape: GeomShape::Cylinder {
                    radius: 0.3,
                    half_length: 0.5,
                },
            },
            // 6: World ellipsoid at (6.0, 0.0, 0.5), radii [0.5, 0.25, 0.25].
            GeomSpec {
                body: None,
                local_pose: Se3::from_parts(So3::identity(), Vec3::new(6.0, 0.0, 0.5)).unwrap(),
                shape: GeomShape::Ellipsoid {
                    radii: [0.5, 0.25, 0.25],
                },
            },
        ],
        cameras: vec![],
    };
    scene.validate(&model).unwrap();

    // State A: link 1 geom at (0, 0, 1.0) -> INSIDE both box site 0 and sphere site 1!
    let qpos_a = [0.0, 0.0];
    let qvel = [0.0, 0.0];
    let qacc = [0.0, 0.0];
    let kin_a = forward_kinematics(&model, base, &qpos_a, &qvel).unwrap();
    let in_a = SensorInputs::minimal(0.0, base, &qpos_a, &qvel, &qacc, gravity, &kin_a);
    let mut cache = SensorEvalCache::new(&model);
    let mut out = [0.0];

    // InsideSite = 1.0 when geom 1 origin (0, 0, 1.0) is inside site 0 box.
    evaluate_sensor(
        &model,
        &scene,
        &in_a,
        RoboticsSensorKind::InsideSite {
            target: FrameRef::Geom(1),
            site: 0,
        },
        None,
        &mut cache,
        &mut out,
    )
    .unwrap();
    assert_eq!(out[0], 1.0);

    // Move link 1 to (0.28, 0, 1.0): OUTSIDE box (hx=0.25) but INSIDE sphere (r=0.30)!
    let qpos_b = [0.28, 0.0];
    let kin_b = forward_kinematics(&model, base, &qpos_b, &qvel).unwrap();
    let in_b = SensorInputs::minimal(0.0, base, &qpos_b, &qvel, &qacc, gravity, &kin_b);
    evaluate_sensor(
        &model,
        &scene,
        &in_b,
        RoboticsSensorKind::InsideSite {
            target: FrameRef::Geom(1),
            site: 0,
        },
        None,
        &mut cache,
        &mut out,
    )
    .unwrap();
    assert_eq!(out[0], 0.0);
    evaluate_sensor(
        &model,
        &scene,
        &in_b,
        RoboticsSensorKind::InsideSite {
            target: FrameRef::Geom(1),
            site: 1,
        },
        None,
        &mut cache,
        &mut out,
    )
    .unwrap();
    assert_eq!(out[0], 1.0);

    // Rangefinder site 2 (+Z from link 0 origin (0,0,0)): must SKIP own-body geom 0 at z=0.1,
    // and hit link 1 sphere (center z=1.0, r=0.10) at exact distance 0.90!
    evaluate_sensor(
        &model,
        &scene,
        &in_a,
        RoboticsSensorKind::Rangefinder { site: 2 },
        None,
        &mut cache,
        &mut out,
    )
    .unwrap();
    assert!((out[0] - 0.90).abs() <= 1.0e-12, "got {}", out[0]);

    // Rangefinder site 3 (-Z from link 0 origin (0,0,0)): hits world floor plane at z = -0.4 -> dist 0.40!
    evaluate_sensor(
        &model,
        &scene,
        &in_a,
        RoboticsSensorKind::Rangefinder { site: 3 },
        None,
        &mut cache,
        &mut out,
    )
    .unwrap();
    assert!((out[0] - 0.40).abs() <= 1.0e-12, "got {}", out[0]);

    // Rangefinder site 4 (+X from link 1 at (0,0,0.5)): hits box front face at x = 2.0 - 0.2 = 1.80;
    // with cutoff = 1.0, upper-caps to 1.0; when moved past all geoms (q0 = 7.0), returns exact -1.0 even WITH cutoff = 1.0!
    evaluate_sensor(
        &model,
        &scene,
        &in_a,
        RoboticsSensorKind::Rangefinder { site: 4 },
        None,
        &mut cache,
        &mut out,
    )
    .unwrap();
    assert!((out[0] - 1.80).abs() <= 1.0e-12, "got {}", out[0]);
    evaluate_sensor(
        &model,
        &scene,
        &in_a,
        RoboticsSensorKind::Rangefinder { site: 4 },
        Some(1.0),
        &mut cache,
        &mut out,
    )
    .unwrap();
    assert!((out[0] - 1.0).abs() <= 1.0e-12, "cutoff cap got {}", out[0]);

    // Place site 4 at (2.5, 0, 0.5) -> hits cylinder at x = 4.0 - 0.3 = 3.7 (dist = 1.2).
    let qpos_cyl = [2.5, 0.0];
    let kin_cyl = forward_kinematics(&model, base, &qpos_cyl, &qvel).unwrap();
    let in_cyl = SensorInputs::minimal(0.0, base, &qpos_cyl, &qvel, &qacc, gravity, &kin_cyl);
    evaluate_sensor(
        &model,
        &scene,
        &in_cyl,
        RoboticsSensorKind::Rangefinder { site: 4 },
        None,
        &mut cache,
        &mut out,
    )
    .unwrap();
    assert!((out[0] - 1.20).abs() <= 1.0e-12, "cyl hit got {}", out[0]);

    // Place site 4 at (4.5, 0, 0.5) -> hits ellipsoid at x = 6.0 - 0.5 = 5.5 (dist = 1.0).
    let qpos_ell = [4.5, 0.0];
    let kin_ell = forward_kinematics(&model, base, &qpos_ell, &qvel).unwrap();
    let in_ell = SensorInputs::minimal(0.0, base, &qpos_ell, &qvel, &qacc, gravity, &kin_ell);
    evaluate_sensor(
        &model,
        &scene,
        &in_ell,
        RoboticsSensorKind::Rangefinder { site: 4 },
        None,
        &mut cache,
        &mut out,
    )
    .unwrap();
    assert!((out[0] - 1.00).abs() <= 1.0e-12, "ellipsoid hit got {}", out[0]);

    // Place site 4 past everything (q0 = 7.0) -> misses cleanly with exact -1.0 (NOT clamped to 0.0!).
    let qpos_miss = [7.0, 0.0];
    let kin_miss = forward_kinematics(&model, base, &qpos_miss, &qvel).unwrap();
    let in_miss = SensorInputs::minimal(0.0, base, &qpos_miss, &qvel, &qacc, gravity, &kin_miss);
    evaluate_sensor(
        &model,
        &scene,
        &in_miss,
        RoboticsSensorKind::Rangefinder { site: 4 },
        Some(5.0),
        &mut cache,
        &mut out,
    )
    .unwrap();
    assert_eq!(out[0], -1.0, "rangefinder miss must preserve -1.0 under positive cutoff");

    // Rangefinder interior capsule exit check: place link 1 at z=3.0 (center of capsule 4: hl=0.5, r=0.2)
    // and aim site 2? Instead put a vertical site on link 1 at (0,0,0) pointing +Z inside capsule 4.
    let mut cap_scene = SensorScene {
        sites: vec![SiteSpec {
            body: Some(1),
            local_pose: Se3::identity(),
            shape: SiteShape::Point,
        }],
        geoms: vec![GeomSpec {
            body: None,
            local_pose: Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, 3.0)).unwrap(),
            shape: GeomShape::Capsule {
                radius: 0.2,
                half_length: 0.5,
            },
        }],
        cameras: vec![],
    };
    cap_scene.validate(&model).unwrap();
    // Link 1 origin is at z = 0.5 + q1; set q1 = 2.5 => world origin (0, 0, 3.0), exact capsule center!
    // Ray along +Z must exit at top hemisphere z = 3.0 + 0.5 + 0.2 = 3.7 (dist = 0.7), NOT interior bottom of top sphere (0.3)!
    let qpos_cap = [0.0, 2.5];
    let kin_cap = forward_kinematics(&model, base, &qpos_cap, &qvel).unwrap();
    let in_cap = SensorInputs::minimal(0.0, base, &qpos_cap, &qvel, &qacc, gravity, &kin_cap);
    evaluate_sensor(
        &model,
        &cap_scene,
        &in_cap,
        RoboticsSensorKind::Rangefinder { site: 0 },
        None,
        &mut cache,
        &mut out,
    )
    .unwrap();
    assert!(
        (out[0] - 0.70).abs() <= 1.0e-12,
        "interior capsule ray must exit outer hemisphere at 0.70, got {}",
        out[0]
    );
    let _ = &mut cap_scene;

    // CollisionTarget::XBody(0) includes descendant link 1's geom 1!
    // With qpos_a = [0, 0], link 0 geom 0 is at z=0.1 (r=0.08, dist to capsule 4 bottom at z=2.3 is 2.12),
    // while descendant link 1 geom 1 is at z=1.0 (r=0.10, dist to capsule 4 bottom at z=2.3 is 1.20!).
    let mut dist_body = [0.0];
    let mut dist_xbody = [0.0];
    evaluate_sensor(
        &model,
        &scene,
        &in_a,
        RoboticsSensorKind::GeomDist {
            target1: CollisionTarget::Body(0),
            target2: CollisionTarget::Geom(4),
        },
        None,
        &mut cache,
        &mut dist_body,
    )
    .unwrap();
    evaluate_sensor(
        &model,
        &scene,
        &in_a,
        RoboticsSensorKind::GeomDist {
            target1: CollisionTarget::XBody(0),
            target2: CollisionTarget::Geom(4),
        },
        None,
        &mut cache,
        &mut dist_xbody,
    )
    .unwrap();
    assert!((dist_body[0] - 2.12).abs() <= 1.0e-12, "Body(0) got {}", dist_body[0]);
    assert!(
        (dist_xbody[0] - 1.20).abs() <= 1.0e-12,
        "XBody(0) must include descendant link 1 geom, got {}",
        dist_xbody[0]
    );
}

#[test]
fn frame_only_geom_and_rangefinder_overrides_work_and_fail_closed() {
    let inertia =
        SpatialInertia::new(1.0, Vec3::new(0.0, 0.0, 0.0), diag_inertia(0.05, 0.05, 0.05)).unwrap();
    let link0 = Link::new(
        "slider",
        None,
        Se3::identity(),
        JointModel::prismatic(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
        inertia,
    );
    let model = ArticulatedModel::new(vec![link0]).unwrap();

    // Site 0: world-fixed box zone around (0, 0, 1.5); Site 1: upward +Z rangefinder at z = 0.0.
    // Geom 0: moving FrameOnly non-primitive geom on link 0 with local offset (0.2, 0.0, 0.3).
    // Geom 1: static FrameOnly non-primitive geom at z = 2.0.
    let scene = SensorScene {
        sites: vec![
            SiteSpec {
                body: None,
                local_pose: Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, 1.5)).unwrap(),
                shape: SiteShape::Box {
                    half_extents: [0.5, 0.5, 0.5],
                },
            },
            SiteSpec {
                body: None,
                local_pose: Se3::identity(),
                shape: SiteShape::Point,
            },
        ],
        geoms: vec![
            GeomSpec {
                body: Some(0),
                local_pose: Se3::from_parts(So3::identity(), Vec3::new(0.2, 0.0, 0.3)).unwrap(),
                shape: GeomShape::FrameOnly,
            },
            GeomSpec {
                body: None,
                local_pose: Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, 2.0)).unwrap(),
                shape: GeomShape::FrameOnly,
            },
        ],
        cameras: vec![],
    };
    scene.validate(&model).unwrap();

    let base = BaseState::stationary(Se3::identity());
    let qpos = [1.0];
    let qvel = [0.75];
    let qacc = [0.0];
    let gravity = Vec3::new(0.0, 0.0, -9.81);
    let kin = forward_kinematics(&model, base, &qpos, &qvel).unwrap();
    let mut cache = SensorEvalCache::new(&model);

    let mut inputs = SensorInputs::minimal(0.0, base, &qpos, &qvel, &qacc, gravity, &kin);

    // 1. FramePos, FrameLinVel, and point InsideSite work on FrameOnly geom 0.
    let mut pos_out = [0.0; 3];
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::FramePos {
            target: FrameRef::Geom(0),
            ref_frame: None,
        },
        None,
        &mut cache,
        &mut pos_out,
    )
    .unwrap();
    assert!((pos_out[0] - 0.2).abs() <= 1.0e-12);
    assert!(pos_out[1].abs() <= 1.0e-12);
    assert!((pos_out[2] - 1.3).abs() <= 1.0e-12);

    let mut vel_out = [0.0; 3];
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::FrameLinVel {
            target: FrameRef::Geom(0),
            ref_frame: None,
        },
        None,
        &mut cache,
        &mut vel_out,
    )
    .unwrap();
    assert!((vel_out[2] - 0.75).abs() <= 1.0e-12);

    let mut inside_out = [0.0];
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::InsideSite {
            target: FrameRef::Geom(0),
            site: 0,
        },
        None,
        &mut cache,
        &mut inside_out,
    )
    .unwrap();
    assert_eq!(inside_out[0], 1.0);

    // 2. InsideSiteEnclosed fails closed on FrameOnly geom.
    let enc_err = evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::InsideSiteEnclosed {
            target: FrameRef::Geom(0),
            site: 0,
        },
        None,
        &mut cache,
        &mut inside_out,
    )
    .unwrap_err();
    assert!(matches!(enc_err, SensorError::InvalidParameter { .. }));

    // 3. GeomDist fails closed without pair_distance_overrides and succeeds with an override.
    let mut dist_out = [0.0];
    let dist_err = evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::GeomDist {
            target1: CollisionTarget::Geom(0),
            target2: CollisionTarget::Geom(1),
        },
        None,
        &mut cache,
        &mut dist_out,
    )
    .unwrap_err();
    assert!(matches!(dist_err, SensorError::InvalidParameter { .. }));

    let pair_ov = [PairDistanceSample {
        first: CollisionTarget::Geom(0),
        second: CollisionTarget::Geom(1),
        dist: 0.42,
        point_first_world: [0.2, 0.0, 1.4],
        point_second_world: [0.2, 0.0, 1.82],
    }];
    inputs.pair_distance_overrides = &pair_ov;
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::GeomDist {
            target1: CollisionTarget::Geom(0),
            target2: CollisionTarget::Geom(1),
        },
        None,
        &mut cache,
        &mut dist_out,
    )
    .unwrap();
    assert!((dist_out[0] - 0.42).abs() <= 1.0e-12);

    // 4. Rangefinder skips FrameOnly geoms natively (-1.0), honors rangefinder_overrides + cutoff,
    //    preserves -1.0 miss under positive cutoff, and rejects invalid/non-finite overrides.
    let mut rf_out = [0.0];
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::Rangefinder { site: 1 },
        Some(5.0),
        &mut cache,
        &mut rf_out,
    )
    .unwrap();
    assert_eq!(rf_out[0], -1.0);

    let rf_hit = [RangefinderSample {
        site: 1,
        distance: 1.85,
    }];
    inputs.rangefinder_overrides = &rf_hit;
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::Rangefinder { site: 1 },
        Some(1.5),
        &mut cache,
        &mut rf_out,
    )
    .unwrap();
    assert!((rf_out[0] - 1.5).abs() <= 1.0e-12, "cutoff must cap hit distance");

    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::Rangefinder { site: 1 },
        Some(5.0),
        &mut cache,
        &mut rf_out,
    )
    .unwrap();
    assert!((rf_out[0] - 1.85).abs() <= 1.0e-12);

    let rf_miss = [RangefinderSample {
        site: 1,
        distance: -1.0,
    }];
    inputs.rangefinder_overrides = &rf_miss;
    evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::Rangefinder { site: 1 },
        Some(5.0),
        &mut cache,
        &mut rf_out,
    )
    .unwrap();
    assert_eq!(rf_out[0], -1.0);

    let rf_bad = [RangefinderSample {
        site: 1,
        distance: -0.25,
    }];
    inputs.rangefinder_overrides = &rf_bad;
    let bad_err = evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::Rangefinder { site: 1 },
        None,
        &mut cache,
        &mut rf_out,
    )
    .unwrap_err();
    assert!(matches!(bad_err, SensorError::InvalidParameter { .. }));

    let rf_nan = [RangefinderSample {
        site: 1,
        distance: f64::NAN,
    }];
    inputs.rangefinder_overrides = &rf_nan;
    let nan_err = evaluate_sensor(
        &model,
        &scene,
        &inputs,
        RoboticsSensorKind::Rangefinder { site: 1 },
        None,
        &mut cache,
        &mut rf_out,
    )
    .unwrap_err();
    assert!(matches!(nan_err, SensorError::NonFinite { .. }));
}
