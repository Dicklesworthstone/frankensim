//! Wave R3-6 (`S3` + `S2`) boundary contract & end-to-end verification tests for
//! the `frankensim` <-> `franken_robotics` integration boundary:
//!
//! 1. `INT-FSIM-01` admitted-crate contract (`fs-ga`, `fs-contact`, `fs-mbd`,
//!    `fs-query`, `fs-time`) + `unitree_g1_29dof` free-floating referee dynamics.
//! 2. `kitchen_world_wasm` target lane: `LoadedRoboticsScene` / `RoboticsWorld`
//!    with `N4` SAH static `BodyBvh` (>64 static geoms), `PrimalCoupledCones`
//!    contact support, `com_frame` CRBA/RNEA whole-body QP (`QpOptions::mujoco_reference`),
//!    and 0-ULP checkpoint replay.
//! 3. `frob-kernels` / Spark GPU (`f32`) <-> CPU (`f64`) parity (`M1`) and
//!    `O6` island-ordered `efc` layout + small-island dense bin-packing.
//! 4. `S2` out-of-process `ADPT-2026-07` quarantined `tools/fs-adapter-usd`
//!    (`decode` BLAKE3 `Estimated` receipt -> `LoadedRoboticsScene` live physics
//!    -> `layer-sink` non-uniform `(2, 1, 1)` shear-free override `.usda`).

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_contact::ballistic::{BallisticContactInput, first_ballistic_contact};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ga::{Se3, So3, Twist, Vec3, Wrench};
use fs_io::parse_mjcf_str;
use fs_mbd::articulated::com_frame::{
    ComFrameWorkspace, com_crba_into, com_pos_into, com_rne_into, com_vel_into,
};
use fs_mbd::articulated::islands::{
    ConstraintCoupling, EfcRowCategory, IslandEfcLayout, IslandWorkspace, TreeDofRange,
    group_small_islands,
};
use fs_mbd::articulated::motion::{
    FreeFloatingMotionLoads, FreeFloatingMotionState, step_free_floating,
};
use fs_mbd::articulated::tree_sparse::{TreeBoundary, TreeSparseMatrix};
use fs_mbd::articulated::{
    BaseState, FreeFloatingBaseState, JointKind, free_floating_forward_dynamics,
    free_floating_momentum,
};
use fs_mbd::robot_models::{unitree_g1_29dof, unitree_g1_29dof_welded};
use fs_query::closest_triangle_point;
use fs_runtime::parity::{
    AffineActuatorBoundSpec, ExtraRoundingBounds, ForwardSnapshot, ForwardTolerances, ParityStage,
    RolloutParityVerdict, actuator_rounding_atol, classify_rollout_parity, compare_forward_stages,
    mass_matrix_scale, mass_rounding_atol, round_slice_f32,
};
use fs_runtime::robotics_import::LoadedRoboticsScene;
use fs_runtime::robotics_world::{RoboticsSolverLane, WorldCommand};
use fs_solver::qp::{QpOptions, QpProblem, QpStart, QpStatus, QpWorkspace, solve_qp_configured};
use fs_time::symplectic::verlet_step;

fn with_deterministic_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let pool = ArenaPool::new(ArenaConfig::default());
    let gate = CancelGate::new_clock_free();
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 2026,
                kernel_id: 36,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

fn vec3_norm(v: Vec3) -> f64 {
    (v.x * v.x + v.y * v.y + v.z * v.z).sqrt()
}

#[test]
fn s3_01_int_fsim_01_admitted_crates_and_g1_free_floating_referee_contract() {
    // 1. Unitree G1 29-DoF base vs welded attachment catalog parity (fs-mbd + fs-ga).
    let g1 = unitree_g1_29dof().expect("build unitree_g1_29dof");
    let g1_welded = unitree_g1_29dof_welded().expect("build unitree_g1_29dof_welded");
    let model = g1.model();
    assert_eq!(model.dof_count(), 29);
    assert_eq!(g1_welded.model().dof_count(), 29);

    let total_mass: f64 = model.links().iter().map(|l| l.inertia().mass()).sum();
    let welded_mass: f64 = g1_welded
        .model()
        .links()
        .iter()
        .map(|l| l.inertia().mass())
        .sum();
    assert!(
        ((welded_mass - total_mass) - 1.377).abs() < 1.0e-9,
        "welded attachments must add exactly 1.377 kg (got {})",
        welded_mass - total_mass
    );

    // Document all 6 JointKind variants (including Ball & Free added post-lock-pin 08e9195c).
    let all_kinds = [
        JointKind::Fixed,
        JointKind::Revolute,
        JointKind::Prismatic,
        JointKind::Helical,
        JointKind::Ball,
        JointKind::Free,
    ];
    let dof_counts: Vec<usize> = all_kinds
        .iter()
        .map(|k| match k {
            JointKind::Fixed => 0,
            JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => 1,
            JointKind::Ball => 3,
            JointKind::Free => 6,
        })
        .collect();
    assert_eq!(dof_counts, vec![0, 1, 1, 1, 3, 6]);

    // 2. Zero-gravity free-floating internal effort: exact linear + angular momentum conservation.
    let nq = model.qpos_count();
    let nv = model.dof_count();
    let base0 = FreeFloatingBaseState::new(
        Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, 1.2)).expect("base0 se3"),
        Twist::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.0)),
    );
    let mut state = FreeFloatingMotionState {
        base: base0,
        joint_position: vec![0.0; nq],
        joint_velocity: vec![0.0; nv],
    };
    let mut tau = vec![0.0; nv];
    tau[0] = 4.0;
    tau[6] = -3.0;
    tau[12] = 2.0;
    let zero_wrenches = vec![
        Wrench::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.0));
        model.link_count()
    ];

    let fd = free_floating_forward_dynamics(
        model,
        state.base,
        &state.joint_position,
        &state.joint_velocity,
        &tau,
        Vec3::new(0.0, 0.0, 0.0),
        &zero_wrenches,
    )
    .expect("free_floating_forward_dynamics");
    assert!(
        fd.generalized_acceleration.iter().any(|a| a.abs() > 1.0e-3),
        "internal actuator torques must produce non-trivial joint acceleration"
    );

    let mom0 = free_floating_momentum(model, state.base, &state.joint_position, &state.joint_velocity)
        .expect("initial momentum");
    let dt = 0.002;
    for _ in 0..10 {
        let step = step_free_floating(
            model,
            &state,
            FreeFloatingMotionLoads {
                generalized_force: &tau,
                external_body_wrench: &zero_wrenches,
                gravity_world: Vec3::new(0.0, 0.0, 0.0),
            },
            dt,
            || false,
        )
        .expect("zero-g step");
        state = step.state_after;
    }
    let mom1 = free_floating_momentum(model, state.base, &state.joint_position, &state.joint_velocity)
        .expect("final momentum");
    assert!(
        vec3_norm(mom1.linear_momentum_world - mom0.linear_momentum_world) < 1.0e-9,
        "internal torques must conserve total linear momentum"
    );
    assert!(
        vec3_norm(mom1.angular_momentum_world - mom0.angular_momentum_world) < 1.0e-9,
        "internal torques must conserve total angular momentum"
    );
    assert!(
        mom1.kinetic_energy > 1.0e-4,
        "internal torques must impart positive internal + recoil kinetic energy"
    );

    // 3. Uniform-gravity free-fall CoM parabola checked against fs-contact ballistic + fs-time Verlet + fs-query triangle!
    let g = 9.81_f64;
    let zero_tau = vec![0.0; nv];
    let mut fall_state = FreeFloatingMotionState {
        base: FreeFloatingBaseState::new(
            Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, 1.5)).expect("fall se3"),
            Twist::zero(),
        ),
        joint_position: vec![0.0; nq],
        joint_velocity: vec![0.0; nv],
    };
    let mut com_z0 = 0.0;
    let mut com_z_end = 0.0;
    let steps = 50usize;
    let horizon = (steps as f64) * dt;
    for k in 0..steps {
        let step = step_free_floating(
            model,
            &fall_state,
            FreeFloatingMotionLoads {
                generalized_force: &zero_tau,
                external_body_wrench: &zero_wrenches,
                gravity_world: Vec3::new(0.0, 0.0, -g),
            },
            dt,
            || false,
        )
        .expect("gravity free-fall step");
        if k == 0 {
            com_z0 = step.center_of_mass_world_before.z;
        }
        com_z_end = step.center_of_mass_world_after.z;
        fall_state = step.state_after;
    }

    // Symplectic Verlet oracle (fs-time).
    let mut q_verlet = [com_z0];
    let mut p_verlet = [0.0];
    let mut scratch = [0.0];
    let grav_force = |_q: &[f64], f: &mut [f64]| {
        f[0] = -g;
    };
    for _ in 0..steps {
        verlet_step(&mut q_verlet, &mut p_verlet, dt, &grav_force, &mut scratch);
    }
    let analytic_z = com_z0 - 0.5 * g * horizon * horizon;
    assert!(
        (com_z_end - analytic_z).abs() < 1.0e-10,
        "free-fall CoM z={com_z_end} must match analytic {analytic_z}"
    );
    assert!(
        (q_verlet[0] - analytic_z).abs() < 1.0e-10,
        "fs-time Verlet z={} must match analytic {analytic_z}",
        q_verlet[0]
    );

    // Analytic ballistic time-of-impact oracle (fs-contact).
    let toi = first_ballistic_contact(BallisticContactInput {
        gap: com_z0,
        relative_normal_speed: 0.0,
        relative_normal_acceleration: -g,
        duration_s: 2.0,
    })
    .expect("ballistic contact")
    .expect("must hit z=0 floor");
    let expected_t = (2.0 * com_z0 / g).sqrt();
    assert!((toi.time_s - expected_t).abs() < 1.0e-12);

    // Closest point to ground floor triangle beneath CoM (fs-query).
    let floor_tri = [[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [0.0, 2.0, 0.0]];
    let cp = closest_triangle_point([0.0, 0.0, com_z_end], floor_tri).expect("triangle query");
    assert!((cp.distance - com_z_end).abs() < 1.0e-12);
    assert!(cp.point[2].abs() < 1.0e-12);
}

#[test]
fn s3_02_kitchen_world_robotics_world_body_bvh_com_frame_wbc_qp_oracle() {
    // Build a multi-body kitchen workspace with 72 static tile/shelf geoms (>64 threshold
    // so N4 static SAH BodyBvh activates), a hinged cabinet door, a 2-link robot arm,
    // and a free kitchen prop resting on the counter.
    let mut static_geoms_xml = String::new();
    for gx in 0..9 {
        for gy in 0..8 {
            let x = -2.0 + 0.5 * (gx as f64);
            let y = 1.5 + 0.3 * (gy as f64);
            static_geoms_xml.push_str(&format!(
                "    <geom name=\"tile_{gx}_{gy}\" type=\"box\" pos=\"{x:.2} {y:.2} -0.05\" size=\"0.18 0.12 0.05\"/>\n"
            ));
        }
    }
    let xml = format!(
        r#"
<mujoco model="s3_kitchen_world">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" solver="Newton"/>
  <worldbody>
    <geom name="counter" type="plane" pos="0 0 0" size="5 5 0.1" friction="0.7 0.005 0.0001"/>
{static_geoms_xml}
    <body name="cabinet_door" pos="-0.6 0.4 0.3">
      <joint name="door_hinge" type="hinge" axis="0 0 1" stiffness="2.0" damping="0.3"/>
      <inertial pos="0.15 0 0" mass="2.0" diaginertia="0.02 0.04 0.04"/>
      <geom name="door_panel" type="box" pos="0.15 0 0" size="0.15 0.02 0.25"/>
    </body>
    <body name="arm_upper" pos="0.0 0.0 0.4">
      <joint name="shoulder" type="hinge" axis="0 1 0" damping="0.2"/>
      <inertial pos="0.15 0 0" mass="1.8" diaginertia="0.02 0.03 0.03"/>
      <geom name="upper_link" type="capsule" fromto="0 0 0 0.30 0 0" size="0.03"/>
      <body name="arm_fore" pos="0.30 0 0">
        <joint name="elbow" type="hinge" axis="0 1 0" damping="0.15"/>
        <inertial pos="0.12 0 0" mass="1.1" diaginertia="0.01 0.015 0.015"/>
        <geom name="fore_link" type="capsule" fromto="0 0 0 0.24 0 0" size="0.025"/>
      </body>
    </body>
    <body name="mug" pos="0.45 0.0 0.065">
      <freejoint name="mug_free"/>
      <inertial pos="0 0 0" mass="0.35" diaginertia="0.0004 0.0004 0.0003"/>
      <geom name="mug_cyl" type="box" size="0.04 0.04 0.06" friction="0.7 0.005 0.0001"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="m_door" joint="door_hinge" gear="1" ctrlrange="-10 10"/>
    <motor name="m_shoulder" joint="shoulder" gear="1" ctrlrange="-30 30"/>
    <motor name="m_elbow" joint="elbow" gear="1" ctrlrange="-20 20"/>
  </actuator>
</mujoco>
"#
    );

    let mut scene = LoadedRoboticsScene::from_mjcf_default(&xml).expect("load kitchen scene");
    assert!(matches!(
        scene.world.config().solver_lane,
        RoboticsSolverLane::PrimalCoupledCones { .. }
    ));

    // Step kitchen scene and verify lazy N4 SAH static BodyBvh build + emergent mug support + 0-ULP replay.
    let mut cp_mid = None;
    let mut saw_contact = false;
    for step in 0..40 {
        if step == 20 {
            cp_mid = Some(scene.checkpoint_full());
        }
        let rep = scene
            .step_ctrl_default(&[0.5, 1.5, -0.4])
            .expect("step kitchen world");
        if rep.contact_count > 0 {
            saw_contact = true;
        }
    }
    assert!(
        scene.world.static_world_bvh_node_count() > 0,
        "72+ static kitchen geoms must build N4 SAH static BodyBvh on first step"
    );
    assert!(saw_contact, "mug must settle into active counter contact");
    let mug_pose = scene.body_pose_by_name("mug").expect("mug pose");
    let mug_z = mug_pose.translation().z;
    assert!(
        mug_z > 0.045 && mug_z < 0.085,
        "mug center must rest near half-height 0.06 m on counter (got z={mug_z})"
    );
    let q_end = scene.world.qpos().to_vec();
    let v_end = scene.world.qvel().to_vec();

    // 0-ULP replay from mid-rollout checkpoint.
    scene
        .restore_full(cp_mid.as_ref().expect("mid checkpoint"))
        .expect("restore kitchen checkpoint");
    for _ in 20..40 {
        let _ = scene
            .step_ctrl_default(&[0.5, 1.5, -0.4])
            .expect("replay kitchen step");
    }
    assert_eq!(scene.world.qpos(), q_end.as_slice(), "0-ULP qpos replay");
    assert_eq!(scene.world.qvel(), v_end.as_slice(), "0-ULP qvel replay");

    // Whole-Body Control (WBC) acceleration QP assembled from com_frame CRBA + RNEA
    // and solved with fs_solver::qp::solve_qp_configured(..., QpOptions::mujoco_reference()).
    let model = scene.world.model().clone();
    let nv = model.dof_count();
    let mut com_ws = ComFrameWorkspace::new(&model);
    let pattern = model
        .tree_sparsity(TreeBoundary::Prescribed, 1024)
        .expect("tree sparsity");
    let mut mass_sparse = TreeSparseMatrix::new(&pattern);
    let mut bias = vec![0.0_f64; nv];

    let fixed_base = BaseState::stationary(Se3::identity());
    com_pos_into(&model, fixed_base, scene.world.qpos(), &mut com_ws)
        .expect("com_pos_into");
    com_vel_into(&model, fixed_base, scene.world.qvel(), &mut com_ws)
        .expect("com_vel_into");
    com_crba_into(&model, &pattern, &mut com_ws, &mut mass_sparse).expect("com_crba_into");
    com_rne_into(
        &model,
        fixed_base,
        scene.world.qvel(),
        None,
        Vec3::new(0.0, 0.0, -9.81),
        None,
        &mut com_ws,
        &mut bias,
    )
    .expect("com_rne_into");

    // Extract dense SPD mass matrix M (nv x nv) for the 3 actuated hinge DOFs (0..3).
    // Minimize 0.5 * (qdd - qdd_des)' M_act (qdd - qdd_des) subject to |M_act qdd + bias_act| <= tau_max.
    let n_act = 3usize;
    let mut h_mat = vec![0.0_f64; n_act * n_act];
    for r in 0..n_act {
        for c in 0..n_act {
            h_mat[r * n_act + c] = mass_sparse.entry(r, c);
        }
    }
    let qdd_des = [1.0_f64, 4.0, -2.5];
    let mut g_vec = vec![0.0_f64; n_act];
    for r in 0..n_act {
        let mut s = 0.0;
        for c in 0..n_act {
            s += h_mat[r * n_act + c] * qdd_des[c];
        }
        g_vec[r] = -s;
    }
    let tau_max = [8.0_f64, 20.0, 12.0];
    let row_lo: Vec<f64> = (0..n_act).map(|i| -tau_max[i] - bias[i]).collect();
    let row_hi: Vec<f64> = (0..n_act).map(|i| tau_max[i] - bias[i]).collect();

    let qp = QpProblem::new(&h_mat, &g_vec).constraints(&h_mat, Some(&row_lo), Some(&row_hi));
    let mut qp_ws = QpWorkspace::new(n_act, n_act).expect("qp workspace");
    with_deterministic_cx(|cx| {
        let rep = solve_qp_configured(&qp, &mut qp_ws, QpStart::Cold, QpOptions::mujoco_reference(), cx)
            .expect("WBC QP solve");
        assert_eq!(rep.status, QpStatus::Optimal, "WBC QP must converge Optimal");
        assert!(rep.residuals.primal < 1.0e-10);
        assert!(rep.residuals.dual < 1.0e-10);

        // Verify computed joint torques tau = M_act * qdd* + bias_act obey strict actuator bounds.
        for r in 0..n_act {
            let mut m_qdd = 0.0;
            for c in 0..n_act {
                m_qdd += h_mat[r * n_act + c] * rep.solution[c];
            }
            let tau_r = m_qdd + bias[r];
            assert!(
                tau_r.abs() <= tau_max[r] + 1.0e-9,
                "WBC torque[{r}]={tau_r} exceeded cap {}",
                tau_max[r]
            );
        }
    });

    // Also verify default stepping with zero command still steps cleanly.
    let _ = scene
        .step_default(&WorldCommand::zero(nv))
        .expect("step_default");
}

#[test]
fn s3_03_m1_parity_and_o6_island_newton_layout_for_frob_kernels() {
    // Part A: M1 three-level f32 <-> f64 forward parity harness on Unitree G1 29-DoF.
    let g1 = unitree_g1_29dof().expect("build g1");
    let model = g1.model();
    let nq = model.qpos_count();
    let nv = model.dof_count();

    let qpos: Vec<f64> = (0..nq).map(|i| 0.05 * ((i as f64) * 0.37).sin()).collect();
    let qvel: Vec<f64> = (0..nv).map(|i| 0.1 * ((i as f64) * 0.21).cos()).collect();
    let mut com_ws = ComFrameWorkspace::new(model);
    let pattern = model
        .tree_sparsity(TreeBoundary::Prescribed, 2048)
        .expect("g1 sparsity");
    let mut mass_sparse = TreeSparseMatrix::new(&pattern);
    let mut qfrc_bias = vec![0.0_f64; nv];

    let fixed_base = BaseState::stationary(Se3::identity());
    com_pos_into(model, fixed_base, &qpos, &mut com_ws).expect("g1 com_pos");
    com_vel_into(model, fixed_base, &qvel, &mut com_ws).expect("g1 com_vel");
    com_crba_into(model, &pattern, &mut com_ws, &mut mass_sparse).expect("g1 com_crba");
    com_rne_into(
        model,
        fixed_base,
        &qvel,
        None,
        Vec3::new(0.0, 0.0, -9.81),
        None,
        &mut com_ws,
        &mut qfrc_bias,
    )
    .expect("g1 com_rne");

    let mut mass_dense = vec![0.0_f64; nv * nv];
    for r in 0..nv {
        for c in 0..nv {
            mass_dense[r * nv + c] = mass_sparse.entry(r, c);
        }
    }
    let scale_dense = mass_matrix_scale(model, &com_ws);

    // High-gain affine servo rounding bound (kp = 1e4).
    let act_specs: Vec<AffineActuatorBoundSpec> = (0..nv)
        .map(|i| AffineActuatorBoundSpec {
            gain_prm: [1.0e4, 0.0, 0.0],
            bias_prm: [0.0, -1.0e4, -50.0],
            clamped_input: 0.02,
            length: qpos[i],
            velocity: qvel[i],
        })
        .collect();
    let mut moment = vec![0.0_f64; nv * nv];
    for i in 0..nv {
        moment[i * nv + i] = 1.0;
    }
    let (act_force_atol, qfrc_act_atol) = actuator_rounding_atol(&act_specs, nv, &moment);

    let act_force: Vec<f64> = act_specs
        .iter()
        .map(|a| a.gain_prm[0] * a.clamped_input + a.bias_prm[1] * a.length + a.bias_prm[2] * a.velocity)
        .collect();
    let qfrc_passive = vec![0.0_f64; nv];
    let qfrc_smooth: Vec<f64> = (0..nv).map(|i| act_force[i] - qfrc_bias[i]).collect();
    let qacc_smooth = vec![0.0_f64; nv];
    let qfrc_constraint = vec![0.0_f64; nv];
    let qacc = vec![0.0_f64; nv];

    let (m_atol, qacc_s_atol, qacc_atol) = mass_rounding_atol(
        nv,
        &mass_dense,
        &scale_dense,
        &qacc_smooth,
        &qfrc_smooth,
        &qacc,
        &qfrc_constraint,
    )
    .expect("G1 mass matrix is SPD and invertible");

    let reference = ForwardSnapshot {
        xpos: (0..model.link_count()).flat_map(|i| [0.1 * (i as f64), 0.0, 0.5]).collect(),
        xquat: (0..model.link_count()).flat_map(|_| [1.0, 0.0, 0.0, 0.0]).collect(),
        site_xpos: vec![0.0, 0.0, 1.0],
        subtree_com: vec![0.0, 0.0, 0.7],
        ten_length: Vec::new(),
        actuator_length: qpos.clone(),
        mass: mass_dense.clone(),
        actuator_force: act_force.clone(),
        qfrc_actuator: act_force.clone(),
        qfrc_bias: qfrc_bias.clone(),
        qfrc_passive,
        qfrc_smooth,
        qacc_smooth,
        qfrc_constraint,
        qacc,
    };

    // Quantize candidate snapshot to IEEE-754 f32 (emulating GPU Spark/MJWarp kernel) and flip
    // antipodal quaternion signs (q ~ -q must still report 0 error).
    let mut candidate = reference.clone();
    round_slice_f32(&mut candidate.xpos);
    round_slice_f32(&mut candidate.mass);
    round_slice_f32(&mut candidate.actuator_force);
    round_slice_f32(&mut candidate.qfrc_actuator);
    round_slice_f32(&mut candidate.qfrc_bias);
    round_slice_f32(&mut candidate.qfrc_smooth);
    for q in candidate.xquat.chunks_exact_mut(4) {
        for c in q.iter_mut() {
            *c = -*c;
        }
    }

    let extra = ExtraRoundingBounds {
        mass: m_atol,
        actuator_force: act_force_atol,
        qfrc_actuator: qfrc_act_atol,
        qacc_smooth: qacc_s_atol,
        qacc: qacc_atol,
    };
    let ok_report = compare_forward_stages(&reference, &candidate, &ForwardTolerances::default(), &extra);
    assert!(
        ok_report.all_passed(),
        "f32-quantized G1 snapshot must pass M1 parity with conditioning bounds: {:?}",
        ok_report.first_failing_stage
    );

    // Inject a genuine stage-4 RNEA bug and verify topological isolation catches it at VelocityAndForces.
    let mut buggy = candidate.clone();
    buggy.qfrc_bias[3] += 0.5;
    let bug_report = compare_forward_stages(&reference, &buggy, &ForwardTolerances::default(), &extra);
    assert_eq!(
        bug_report.first_failing_stage,
        Some(ParityStage::VelocityAndForces)
    );

    // Level-3 rollout classification: noise vs chaotic-after-grazing vs genuine bug.
    assert!(matches!(
        classify_rollout_parity(&[1e-6, 2e-6, 3e-6], &[1e-5, 1e-5, 1e-5], &[false, false, false], 2.0, 1e-6),
        RolloutParityVerdict::WithinF32Noise { .. }
    ));
    assert!(matches!(
        classify_rollout_parity(&[1e-6, 0.5, 1.0], &[1e-5, 1e-5, 1e-5], &[false, true, false], 2.0, 1e-6),
        RolloutParityVerdict::ChaoticAfterAmbiguousStep { first_ambiguous_step: 1, .. }
    ));
    assert!(matches!(
        classify_rollout_parity(&[1e-6, 0.5, 1.0], &[1e-5, 1e-5, 1e-5], &[false, false, true], 2.0, 1e-6),
        RolloutParityVerdict::GenuineParityBug { first_bug_step: 1, .. }
    ));

    // Part B: O6 IslandWorkspace + IslandEfcLayout + FFD small-island bin-packing.
    // 5-tree scene: Tree 0 = G1 humanoid (29 DoFs), Trees 1..4 = four 6-DoF props (total 53 DoFs).
    let tree_dofs = [
        TreeDofRange::new(0, 29),
        TreeDofRange::new(29, 6),
        TreeDofRange::new(35, 6),
        TreeDofRange::new(41, 6),
        TreeDofRange::new(47, 6),
    ];
    let couplings = [
        // G1 foot contact with static floor (-1): rows 0..3 (Other)
        ConstraintCoupling::contact(0, -1, 0, 3),
        // Prop 1 <-> Prop 2 contact: rows 3..6 (Other)
        ConstraintCoupling::contact(1, 2, 3, 3),
        // Prop 3 <-> static counter (-1): rows 6..9 (Other)
        ConstraintCoupling::contact(3, -1, 6, 3),
        // Prop 4 <-> static counter (-1): rows 9..12 (Other)
        ConstraintCoupling::contact(4, -1, 9, 3),
        // Bilateral weld on Prop 1 <-> Prop 2: rows 12..14 (Equality)
        ConstraintCoupling::equality(1, 2, true, 12, 2),
        // FrictionLoss row on G1: row 14 (FrictionLoss)
        ConstraintCoupling::contact(0, -1, 14, 1),
    ];
    let total_dofs = 53;
    let total_efc = 15;
    let mut row_cats = vec![EfcRowCategory::Other; total_efc];
    row_cats[12] = EfcRowCategory::Equality;
    row_cats[13] = EfcRowCategory::Equality;
    row_cats[14] = EfcRowCategory::FrictionLoss;

    let mut ws_fwd = IslandWorkspace::with_capacity(5, total_dofs, total_efc);
    let sum_fwd = ws_fwd
        .discover(&tree_dofs, total_dofs, total_efc, &couplings)
        .expect("discover islands forward");
    assert_eq!(sum_fwd.nisland, 4, "Trees {{0}}, {{1,2}}, {{3}}, {{4}} form 4 islands");

    // Reversed arrival order must yield identical canonical island layout.
    let rev_couplings: Vec<ConstraintCoupling<'_>> = couplings.iter().rev().copied().collect();
    let mut ws_rev = IslandWorkspace::with_capacity(5, total_dofs, total_efc);
    let sum_rev = ws_rev
        .discover(&tree_dofs, total_dofs, total_efc, &rev_couplings)
        .expect("discover islands reversed");
    assert_eq!(sum_fwd.nisland, sum_rev.nisland);

    let layout = IslandEfcLayout::build(&ws_fwd, &row_cats, 18).expect("build IslandEfcLayout");
    let layout_rev = IslandEfcLayout::build(&ws_rev, &row_cats, 18).expect("build reversed layout");
    assert_eq!(layout, layout_rev, "IslandEfcLayout must be strictly arrival-order invariant");
    assert_eq!(layout.island_total_efc, total_efc);

    // Bijective host-readback scatter/gather check.
    for (ic, &global_row) in layout.map_iefc2efc.iter().enumerate() {
        assert_eq!(layout.map_efc2iefc[global_row], Some(ic));
    }
    // Within each island, Equality rows precede FrictionLoss rows which precede Other rows.
    for isl in 0..ws_fwd.nisland() {
        let base = layout.island_iefc_adr[isl];
        let ne = layout.island_ne[isl];
        let nf = layout.island_nf[isl];
        let no = layout.island_nother[isl];
        for r in base..base + ne {
            assert_eq!(row_cats[layout.map_iefc2efc[r]], EfcRowCategory::Equality);
        }
        for r in base + ne..base + ne + nf {
            assert_eq!(row_cats[layout.map_iefc2efc[r]], EfcRowCategory::FrictionLoss);
        }
        for r in base + ne + nf..base + ne + nf + no {
            assert_eq!(row_cats[layout.map_iefc2efc[r]], EfcRowCategory::Other);
        }
    }

    // FFD bin-packing at cap=18: 29-DoF G1 stays sparse (`is_dense_small == false`),
    // while small islands {12 DoFs, 6 DoFs, 6 DoFs} pack into <=2 dense groups with `total_dofs <= 18`.
    let groups = group_small_islands(&ws_fwd, 18);
    assert_eq!(groups.len(), 3, "G1 sparse(29) + dense(12+6=18) + dense(6)");
    assert!(!groups[0].is_dense_small && groups[0].total_dofs == 29);
    assert!(groups[1].is_dense_small && groups[1].total_dofs == 18);
    assert!(groups[2].is_dense_small && groups[2].total_dofs == 6);
}

fn locate_or_build_fs_adapter_usd() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let adapter_dir = manifest_dir.join("../../tools/fs-adapter-usd");
    let bin_name = if cfg!(windows) {
        "fs-adapter-usd.exe"
    } else {
        "fs-adapter-usd"
    };
    let bin_path = adapter_dir.join("target/debug").join(bin_name);
    if bin_path.is_file() {
        return bin_path;
    }
    let status = Command::new("cargo")
        .args([
            "build",
            "--offline",
            "--jobs",
            "4",
            "--manifest-path",
            adapter_dir.join("Cargo.toml").to_str().expect("utf8 path"),
            "--bin",
            "fs-adapter-usd",
        ])
        .status()
        .expect("invoke cargo build for standalone tools/fs-adapter-usd");
    assert!(
        status.success(),
        "standalone ADPT-2026-07 tools/fs-adapter-usd build must succeed"
    );
    assert!(bin_path.is_file(), "expected binary at {}", bin_path.display());
    bin_path
}

#[test]
fn s2_04_out_of_process_fs_adapter_usd_quarantine_to_live_robotics_scene() {
    let bin = locate_or_build_fs_adapter_usd();

    let tmp_dir = std::env::temp_dir().join(format!(
        "fs_s2_s3_usd_boundary_{}",
        std::process::id()
    ));
    fs::create_dir_all(&tmp_dir).expect("create temp dir");
    let in_usda = tmp_dir.join("scaled_pendulum.usda");
    let out_xml = tmp_dir.join("scaled_pendulum.xml");
    let out_rcpt = tmp_dir.join("scaled_pendulum.receipt.json");
    let in_traj = tmp_dir.join("scaled_pendulum.traj.txt");
    let out_override = tmp_dir.join("scaled_pendulum.override.usda");

    // Non-uniformly scaled (2, 1, 1) parent Xform above an articulated pendulum arm,
    // plus a disabled rigid body (`physics:rigidBodyEnabled = false`) that must stay static.
    let stage_text = r#"#usda 1.0
(defaultPrim = "World" timeCodesPerSecond = 500)
def Xform "World" {
    def PhysicsScene "Scene" {
        uniform double newton:timeStepsPerSecond = 500
    }
    def Xform "StaticFixture" (prepend apiSchemas = ["PhysicsRigidBodyAPI"]) {
        bool physics:rigidBodyEnabled = false
        double3 xformOp:translate = (0.0, 0.0, -0.5)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Cube "BasePad" (prepend apiSchemas = ["PhysicsCollisionAPI"]) {
            double size = 0.2
            bool physics:collisionEnabled = true
        }
    }
    def Xform "NonUniform" {
        double3 xformOp:scale = (2.0, 1.0, 1.0)
        uniform token[] xformOpOrder = ["xformOp:scale"]
        def Xform "ArmLink" (prepend apiSchemas = ["PhysicsRigidBodyAPI"]) {
            double3 xformOp:translate = (0.0, 0.0, 0.6)
            uniform token[] xformOpOrder = ["xformOp:translate"]
            float physics:mass = 1.2
            def Cube "ArmBar" (prepend apiSchemas = ["PhysicsCollisionAPI"]) {
                double3 xformOp:translate = (0.15, 0.0, 0.0)
                uniform token[] xformOpOrder = ["xformOp:translate"]
                double size = 0.1
                bool physics:collisionEnabled = true
            }
        }
    }
    def PhysicsRevoluteJoint "Shoulder" {
        rel physics:body1 = </World/NonUniform/ArmLink>
        uniform token physics:axis = "Y"
        uniform double newton:damping = 0.05
    }
}
"#;
    fs::write(&in_usda, stage_text).expect("write stage usda");

    // 1. Out-of-process decode -> MJCF XML + ADPT-2026-07 Estimated BLAKE3 receipt.
    let decode_status = Command::new(&bin)
        .args([
            "decode",
            in_usda.to_str().unwrap(),
            out_xml.to_str().unwrap(),
            out_rcpt.to_str().unwrap(),
        ])
        .status()
        .expect("run out-of-process fs-adapter-usd decode");
    assert!(decode_status.success(), "fs-adapter-usd decode must succeed");

    let mjcf_xml = fs::read_to_string(&out_xml).expect("read emitted mjcf");
    let receipt_json = fs::read_to_string(&out_rcpt).expect("read receipt json");
    let expected_in = fs_blake3::hash_bytes(stage_text.as_bytes()).to_hex();
    let expected_out = fs_blake3::hash_bytes(mjcf_xml.as_bytes()).to_hex();
    assert!(receipt_json.contains("\"adapter_id\": \"fs-adapter-usd\""));
    assert!(receipt_json.contains("\"policy_ruling\": \"ADPT-2026-07\""));
    assert!(receipt_json.contains("\"authority\": \"Estimated\""));
    assert!(receipt_json.contains(&format!("\"input_blake3\": \"{expected_in}\"")));
    assert!(receipt_json.contains(&format!("\"output_mjcf_blake3\": \"{expected_out}\"")));

    // 2. Quarantine parse (fs-io) -> live LoadedRoboticsScene physics step + 0-ULP replay!
    let parsed_doc = parse_mjcf_str(&mjcf_xml).expect("fs-io must parse adapter MJCF");
    assert_eq!(
        parsed_doc.bodies.len(),
        1,
        "only enabled rigid body ArmLink should become a dynamic MJCF body"
    );
    let body_name = parsed_doc.bodies[0].name.clone();

    let mut scene =
        LoadedRoboticsScene::from_mjcf_default(&mjcf_xml).expect("load decoded USD scene");
    assert_eq!(scene.world.model().dof_count(), 1);
    let q0 = scene.world.qpos()[0];

    let mut traj = String::from("bodies /World/NonUniform/ArmLink\n");
    let mut cp_mid = None;
    for step in 0..30 {
        if step == 15 {
            cp_mid = Some(scene.checkpoint_full());
        }
        let pose = scene.body_pose_by_name(&body_name).expect("arm pose");
        let t = pose.translation();
        let rot = pose.rotation();
        let q = *rot.as_quat();
        traj.push_str(&format!(
            "{:.3} {:.9} {:.9} {:.9} {:.9} {:.9} {:.9} {:.9}\n",
            step as f64, t.x, t.y, t.z, q.w, q.x, q.y, q.z
        ));
        let _ = scene.step_ctrl_default(&[]).expect("step decoded USD arm");
    }
    let q_end = scene.world.qpos()[0];
    assert!(
        (q_end - q0).abs() > 1.0e-2,
        "off-axis gravity torque must swing decoded USD pendulum (q0={q0}, q_end={q_end})"
    );

    // 0-ULP replay from mid-rollout checkpoint.
    scene
        .restore_full(cp_mid.as_ref().expect("mid cp"))
        .expect("restore decoded USD checkpoint");
    for _ in 15..30 {
        let _ = scene.step_ctrl_default(&[]).expect("replay decoded USD arm");
    }
    assert_eq!(
        scene.world.qpos()[0].to_bits(),
        q_end.to_bits(),
        "0-ULP checkpoint replay on USD-imported scene"
    );

    // 3. Out-of-process LayerSink override `.usda` preserving shear-free (2, 1, 1) ancestor scale!
    fs::write(&in_traj, &traj).expect("write trajectory");
    let sink_status = Command::new(&bin)
        .args([
            "layer-sink",
            in_usda.to_str().unwrap(),
            in_traj.to_str().unwrap(),
            out_override.to_str().unwrap(),
        ])
        .status()
        .expect("run out-of-process fs-adapter-usd layer-sink");
    assert!(sink_status.success(), "fs-adapter-usd layer-sink must succeed");

    let override_usda = fs::read_to_string(&out_override).expect("read override usda");
    assert!(override_usda.contains("uniform matrix4d xformOp:transform:mujocoParentInv"));
    assert!(override_usda.contains("xformOp:translate:mujoco.timeSamples"));
    assert!(override_usda.contains("xformOp:orient:mujoco.timeSamples"));
    assert!(override_usda.contains("xformOp:scale:mujoco"));
}
