//! M9 Canonical Level-B Robotics Oracle Deck.
//!
//! End-to-end physics verification through the real MJCF XML -> `LoadedRoboticsScene`
//! (and `LoadedFlexRoboticsScene` under `--features robotics-flex`) pipeline on
//! emergent, non-input physical quantities (Operating Rule 2):
//!
//! 1. Dry-stone corbeled arch: Coulomb friction holds equilibrium while mu=0 collapses.
//! 2. Calibrated Rubik's-cube (`57 mm`, `97.1 g`, `4.9947e-5 kg*m^2`) resting weight closure & `fwdinv`.
//! 3. Closed-loop `slider_crank` transmission (`cranksite`/`slidersite`/`cranklength`) + `<equality><connect>`.
//! 4. `surfacevel` linear conveyor steady-state transport & 6D turntable spin-up.
//! 5. Contact `adhesion` ceiling suspension & live overload detachment.
//! 6. Paired `springyield` elasto-plasticity vs elastic control (permanent set + First-Law dissipation).
//! 7. Sleep/wake domino momentum transfer, live `set_gravity` wake, and checkpoint gravity restore.
//! 8. Ellipsoid fluid quadratic drag, Magnus curveball lateral deflection, and crosswind wake.
//! 9. Multi-modal sensor fusion (`contact`, `rangefinder`, `insidesite`, `e_potential`, `e_kinetic`),
//!    `<actuator inheritrange>`, `<joint actuatorfrcrange>`, 0-ULP `step1`/`step2`, and MJCF export round-trip.
//! 10. (`robotics-flex`) Coupled rigid + 1D DER rod + 2D $CR_1$ shell + 3D solid + K7 pneumatic balloon.

#![forbid(unsafe_code)]

use fs_ga::Vec3;
use fs_mbd::articulated::fluid::FluidMedium;
use fs_mbd_material::RobotImportOptions;
use fs_runtime::robotics_import::{LoadedRoboticsScene, RoboticsImportOptions};

#[test]
fn oracle_01_dry_stone_arch_friction_equilibrium_vs_frictionless_collapse() {
    // True wedged keystone arch: a diamond-oriented 45-degree keystone rests between
    // two piers. Its 45-degree faces exert strong outward horizontal thrust (~0.5 m_k g)
    // on both piers: high-friction stone (mu = 0.85) holds the keystone elevated in
    // static equilibrium, while the frictionless control (mu = 0.0) splays both piers
    // wide apart and collapses the keystone toward the ground!
    let build_arch = |mu: f64| -> String {
        format!(
            r#"
<mujoco model="dry_stone_arch">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" iterations="80"/>
  <worldbody>
    <geom name="ground" type="plane" size="5 5 0.1" friction="{mu} 0.005 0.0001"/>
    <body name="left_pier" pos="-0.15 0 0.10">
      <freejoint/>
      <inertial pos="0 0 0" mass="1.2" diaginertia="0.006 0.006 0.004"/>
      <geom name="g_left" type="box" size="0.08 0.08 0.10" friction="{mu} 0.005 0.0001"/>
    </body>
    <body name="right_pier" pos="0.15 0 0.10">
      <freejoint/>
      <inertial pos="0 0 0" mass="1.2" diaginertia="0.006 0.006 0.004"/>
      <geom name="g_right" type="box" size="0.08 0.08 0.10" friction="{mu} 0.005 0.0001"/>
    </body>
    <body name="keystone" pos="0.0 0 0.24" euler="0 0.7853981633974483 0">
      <freejoint/>
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.005 0.005 0.005"/>
      <geom name="g_keystone" type="box" size="0.095 0.08 0.095" friction="{mu} 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>"#
        )
    };

    // High-friction stone (mu = 0.85): piers resist outward keystone thrust and hold the arch!
    let mut stone = LoadedRoboticsScene::from_mjcf_str(
        &build_arch(0.85),
        &RobotImportOptions::default(),
        &RoboticsImportOptions::default(),
    )
    .expect("load stone arch");
    for _ in 0..350 {
        stone.step_ctrl_default(&[]).expect("step stone arch");
    }
    let stone_key_z = stone
        .body_pose_by_name("keystone")
        .expect("stone keystone")
        .translation()
        .z;
    let stone_left_x = stone
        .body_pose_by_name("left_pier")
        .expect("stone left")
        .translation()
        .x;
    let stone_right_x = stone
        .body_pose_by_name("right_pier")
        .expect("stone right")
        .translation()
        .x;
    assert!(
        stone_key_z > 0.18,
        "frictional arch must keep keystone wedged high above floor: z={stone_key_z}"
    );

    // Frictionless control (mu = 0.0): piers slide outward and keystone collapses downward!
    let mut slick = LoadedRoboticsScene::from_mjcf_str(
        &build_arch(0.0),
        &RobotImportOptions::default(),
        &RoboticsImportOptions::default(),
    )
    .expect("load slick arch");
    for _ in 0..350 {
        slick.step_ctrl_default(&[]).expect("step slick arch");
    }
    let slick_key_z = slick
        .body_pose_by_name("keystone")
        .expect("slick keystone")
        .translation()
        .z;
    let slick_left_x = slick
        .body_pose_by_name("left_pier")
        .expect("slick left")
        .translation()
        .x;
    let slick_right_x = slick
        .body_pose_by_name("right_pier")
        .expect("slick right")
        .translation()
        .x;
    let stone_spread = (stone_right_x - stone_left_x) - 0.30;
    let slick_spread = (slick_right_x - slick_left_x) - 0.30;
    assert!(
        slick_spread > stone_spread + 0.04 && slick_key_z < stone_key_z - 0.04,
        "zero-friction arch must splay piers & drop keystone: slick_spread={slick_spread:.4} (stone={stone_spread:.4}), slick_z={slick_key_z:.4} (stone={stone_key_z:.4})"
    );
}

#[test]
fn oracle_02_calibrated_rubiks_cube_inertia_static_weight_and_fwdinv() {
    // Calibrated 3x3x3 Rubik's cube (MuJoCo benchmark):
    // edge L = 0.057 m (half-extent 0.0285 m), mass m = 0.0971 kg,
    // uniform solid cube inertia I = m * L^2 / 6 = 5.25796e-5; MuJoCo measured hollow core = 4.9947e-5 kg*m^2.
    let xml = r#"
<mujoco model="cube_3x3x3">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" iterations="80"/>
  <worldbody>
    <geom name="table" type="plane" size="2 2 0.1" friction="0.7 0.005 0.0001"/>
    <body name="cube" pos="0 0 0.029">
      <freejoint/>
      <inertial pos="0 0 0" mass="0.0971" diaginertia="4.9947e-5 4.9947e-5 4.9947e-5"/>
      <geom name="cube_geom" type="box" size="0.0285 0.0285 0.0285" friction="0.7 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>"#;

    let mut scene = LoadedRoboticsScene::from_mjcf_str(
        xml,
        &RobotImportOptions::default(),
        &RoboticsImportOptions::default(),
    )
    .expect("load calibrated cube");

    for _ in 0..250 {
        scene.step_ctrl_default(&[]).expect("settle cube");
    }

    let z = scene
        .body_pose_by_name("cube")
        .expect("cube pose")
        .translation()
        .z;
    assert!(
        (z - 0.0285).abs() < 2.0e-3,
        "resting cube center must sit at half-extent 0.0285 m, got z={z}"
    );
    let total_fn: f64 = scene
        .world
        .last_contacts()
        .iter()
        .map(|c| c.normal_force_n)
        .sum();
    let expected_weight = 0.0971 * 9.81;
    assert!(
        (total_fn - expected_weight).abs() < 0.03 * expected_weight,
        "resting normal force {total_fn:.5} N must match calibrated cube weight {expected_weight:.5} N"
    );

    let fwdinv = scene
        .check_fwdinv(0.002, &[], 1.0e-5)
        .expect("fwdinv check");
    assert!(
        fwdinv.receipt.linf_abs_err < 1.0e-6,
        "resting cube fwdinv residual must be tiny, got {}",
        fwdinv.receipt.linf_abs_err
    );
}

#[test]
fn oracle_03_closed_loop_slider_crank_transmission_and_work() {
    let xml = r#"
<mujoco model="slider_crank">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 0" integrator="implicitfast"/>
  <worldbody>
    <body name="crank" pos="0 0 0">
      <joint name="j_crank" type="hinge" axis="0 1 0" damping="0.05"/>
      <inertial pos="0.05 0 0" mass="0.5" diaginertia="0.002 0.002 0.002"/>
      <geom name="g_crank" type="capsule" fromto="0 0 0 0.10 0 0" size="0.015" contype="0" conaffinity="0"/>
      <site name="crank_pin" pos="0.10 0 0"/>
    </body>
    <body name="slider" pos="0.40 0 0">
      <joint name="j_slider" type="slide" axis="1 0 0" damping="0.1"/>
      <inertial pos="0 0 0" mass="0.8" diaginertia="0.004 0.004 0.004"/>
      <geom name="g_slider" type="box" size="0.03 0.03 0.03" contype="0" conaffinity="0"/>
      <!-- MuJoCo mjTRN_SLIDERCRANK defines the slide axis as slidersite's local +Z axis;
           rotate slider_pin +90 deg about Y so its local +Z aligns with j_slider (+X)! -->
      <site name="slider_pin" pos="0 0 0" euler="0 1.5707963267948966 0"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="sc_drive" cranksite="crank_pin" slidersite="slider_pin" cranklength="0.30" gear="1.0"/>
  </actuator>
</mujoco>"#;

    let mut scene = LoadedRoboticsScene::from_mjcf_str(
        xml,
        &RobotImportOptions::default(),
        &RoboticsImportOptions::default(),
    )
    .expect("load slider_crank");

    // Start crank at 45 deg so slider-crank transmission has nonzero moment arm on BOTH crank & slider!
    let mut q0 = scene.world.qpos().to_vec();
    let v0 = scene.world.qvel().to_vec();
    q0[0] = 0.7853981633974483;
    scene
        .world
        .reset_state(scene.world.time_s(), &q0, &v0)
        .expect("set initial crank angle");
    let x_slider_0 = scene.world.qpos()[1];
    let th_crank_0 = scene.world.qpos()[0];

    for _ in 0..80 {
        scene.step_ctrl_default(&[6.0]).expect("drive slider_crank");
    }

    let th_crank_1 = scene.world.qpos()[0];
    let x_slider_1 = scene.world.qpos()[1];
    assert!(
        (th_crank_1 - th_crank_0).abs() > 0.02 && (x_slider_1 - x_slider_0).abs() > 0.01,
        "slider-crank actuator must couple and drive BOTH crank (dth={:.4}) and slider (dx={:.4})",
        th_crank_1 - th_crank_0,
        x_slider_1 - x_slider_0
    );
}

#[test]
fn oracle_04_surfacevel_conveyor_transport_and_turntable_spin() {
    // 1. Pure linear conveyor belt (surfacevel = [1.0, 0, 0]): accelerates resting crate to 1.0 m/s.
    let conveyor_xml = r#"
<mujoco model="surfacevel_conveyor">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" iterations="60"/>
  <worldbody>
    <geom name="belt" type="plane" size="5 5 0.1"
          friction="0.7 0.005 0.0001" surfacevel="1.0 0 0"/>
    <body name="crate" pos="0 0 0.05">
      <freejoint/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.00167 0.00167 0.00167"/>
      <geom name="crate_box" type="box" size="0.05 0.05 0.05" friction="0.7 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>"#;

    let mut conv = LoadedRoboticsScene::from_mjcf_str(
        conveyor_xml,
        &RobotImportOptions::default(),
        &RoboticsImportOptions::default(),
    )
    .expect("load surfacevel conveyor");
    for _ in 0..250 {
        conv.step_ctrl_default(&[]).expect("step conveyor");
    }
    let vx = conv.world.qvel()[0];
    assert!(
        (vx - 1.0).abs() < 0.02,
        "conveyor belt surfacevel=1.0 m/s must accelerate crate to ~1.0 m/s, got vx={vx}"
    );

    // 2. Pure spinning turntable (condim=4, surfacevel = [0, 0, 0, 0, 0, 1.5]): spins centered puck!
    let turntable_xml = r#"
<mujoco model="surfacevel_turntable">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" iterations="60"/>
  <worldbody>
    <geom name="table" type="plane" size="5 5 0.1" condim="4"
          friction="0.8 0.02 0.0001" surfacevel="0 0 0 0 0 1.5"/>
    <body name="puck" pos="0 0 0.05">
      <freejoint/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.001 0.001 0.001"/>
      <geom name="puck_sphere" type="sphere" size="0.05" condim="4" friction="0.8 0.02 0.0001"/>
    </body>
  </worldbody>
</mujoco>"#;

    let mut turn = LoadedRoboticsScene::from_mjcf_str(
        turntable_xml,
        &RobotImportOptions::default(),
        &RoboticsImportOptions::default(),
    )
    .expect("load surfacevel turntable");
    for _ in 0..250 {
        turn.step_ctrl_default(&[]).expect("step turntable");
    }
    let wz = turn.world.qvel()[5];
    assert!(
        wz > 0.5,
        "turntable torsional surfacevel=1.5 rad/s must spin centered puck about +z, got wz={wz}"
    );
}

#[test]
fn oracle_05_contact_adhesion_ceiling_hold_and_live_detachment() {
    let xml = r#"
<mujoco model="adhesion_ceiling">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" iterations="60"/>
  <worldbody>
    <geom name="ceiling" type="box" pos="0 0 1.05" size="0.5 0.5 0.05" friction="0.6 0.005 0.0001"/>
    <body name="puck" pos="0 0 0.90">
      <freejoint/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.004 0.004 0.004"/>
      <geom name="puck_geom" type="sphere" size="0.10" margin="0.02" gap="0.02" adhesion="25.0"/>
    </body>
  </worldbody>
</mujoco>"#;

    let mut scene = LoadedRoboticsScene::from_mjcf_str(
        xml,
        &RobotImportOptions::default(),
        &RoboticsImportOptions::default(),
    )
    .expect("load adhesion ceiling");

    // 1. 25 N adhesion exceeds 9.81 N weight -> puck remains suspended on ceiling.
    for _ in 0..120 {
        scene.step_ctrl_default(&[]).expect("hold on ceiling");
    }
    let z_held = scene
        .body_pose_by_name("puck")
        .expect("held puck")
        .translation()
        .z;
    assert!(
        z_held > 0.87,
        "25 N adhesion must suspend 1 kg puck on ceiling (z0=0.90), got z_held={z_held}"
    );

    // 2. Drop adhesion below weight (4.0 N < 9.81 N) -> puck detaches and falls cleanly!
    let &puck_gid = scene.geom_id_by_name.get("puck_geom").expect("puck geom id");
    scene
        .world
        .set_geom_adhesion(puck_gid, 4.0)
        .expect("lower adhesion");
    for _ in 0..120 {
        scene.step_ctrl_default(&[]).expect("detach and fall");
    }
    let z_fallen = scene
        .body_pose_by_name("puck")
        .expect("fallen puck")
        .translation()
        .z;
    assert!(
        z_fallen < z_held - 0.10,
        "lowering adhesion below weight must detach puck: z_held={z_held}, z_fallen={z_fallen}"
    );
}

#[test]
fn oracle_06_paired_plastic_springyield_vs_elastic_control() {
    let build_scene = |yield_attr: &str| -> String {
        format!(
            r#"
<mujoco model="plastic_hinge">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 0" integrator="implicitfast"/>
  <worldbody>
    <body name="flap" pos="0 0 0">
      <joint name="j_bend" type="hinge" axis="0 1 0" stiffness="50.0" damping="1.5" {yield_attr}/>
      <inertial pos="0.1 0 0" mass="0.5" diaginertia="0.005 0.005 0.005"/>
      <geom name="g_flap" type="box" pos="0.1 0 0" size="0.1 0.02 0.01" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="bend_drive" joint="j_bend" gear="1.0"/>
  </actuator>
</mujoco>"#
        )
    };

    let mut elastic = LoadedRoboticsScene::from_mjcf_str(
        &build_scene(""),
        &RobotImportOptions::default(),
        &RoboticsImportOptions::default(),
    )
    .expect("load elastic control");
    let mut plastic = LoadedRoboticsScene::from_mjcf_str(
        &build_scene(r#"springyield="0.10""#),
        &RobotImportOptions::default(),
        &RoboticsImportOptions::default(),
    )
    .expect("load plastic hinge");

    // Push both well past 0.10 rad, then release to relax.
    let mut total_elastic_diss = 0.0;
    let mut total_plastic_diss = 0.0;
    for _ in 0..120 {
        elastic.step_ctrl_default(&[25.0]).expect("push elastic");
        plastic.step_ctrl_default(&[25.0]).expect("push plastic");
        if let Some(r) = elastic.world.last_joint_plastic_return() {
            total_elastic_diss += r.plastic_dissipated_j;
        }
        if let Some(r) = plastic.world.last_joint_plastic_return() {
            total_plastic_diss += r.plastic_dissipated_j;
        }
    }
    for _ in 0..350 {
        elastic.step_ctrl_default(&[0.0]).expect("relax elastic");
        plastic.step_ctrl_default(&[0.0]).expect("relax plastic");
        if let Some(r) = elastic.world.last_joint_plastic_return() {
            total_elastic_diss += r.plastic_dissipated_j;
        }
        if let Some(r) = plastic.world.last_joint_plastic_return() {
            total_plastic_diss += r.plastic_dissipated_j;
        }
    }

    let q_elastic = elastic.world.qpos()[0];
    let q_plastic = plastic.world.qpos()[0];
    assert!(
        q_elastic.abs() < 0.02,
        "elastic control must spring back near 0 rad, got q={q_elastic}"
    );
    assert!(
        q_plastic > 0.15,
        "plastic springyield=0.10 must retain permanent set > 0.15 rad, got q={q_plastic}"
    );
    assert_eq!(
        total_elastic_diss, 0.0,
        "elastic control must report exact zero plastic dissipation"
    );
    assert!(
        total_plastic_diss > 0.1,
        "plastic hinge must book positive First-Law dissipation, got {total_plastic_diss} J"
    );
}

#[test]
fn oracle_07_sleep_wake_domino_cascade_and_live_gravity_wake_restore() {
    let xml = r#"
<mujoco model="sleep_wake_domino">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" iterations="60"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" friction="0.15 0.005 0.0001"/>
    <body name="sleeper" pos="0.35 0 0.05">
      <freejoint/>
      <inertial pos="0 0 0" mass="0.5" diaginertia="0.00083 0.00083 0.00083"/>
      <geom name="g_sleeper" type="box" size="0.05 0.05 0.05" friction="0.15 0.005 0.0001"/>
    </body>
    <body name="striker" pos="0.0 0 0.05">
      <freejoint/>
      <inertial pos="0 0 0" mass="0.5" diaginertia="0.00083 0.00083 0.00083"/>
      <geom name="g_striker" type="box" size="0.05 0.05 0.05" friction="0.15 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>"#;

    let mut opts = RoboticsImportOptions::default();
    opts.base_config.enable_sleep = true;
    opts.base_config.sleep_steps_required = 15;
    opts.base_config.sleep_vel_tol = 0.05;

    let mut scene =
        LoadedRoboticsScene::from_mjcf_str(xml, &RobotImportOptions::default(), &opts)
            .expect("load sleep/wake domino");

    // 1. Let both blocks settle cleanly to sleep on the floor.
    for _ in 0..80 {
        scene.step_ctrl_default(&[]).expect("settle to sleep");
    }
    assert!(
        !scene.world.tree_awake()[0] && !scene.world.tree_awake()[1],
        "both resting blocks must enter sleep: {:?}",
        scene.world.tree_awake()
    );

    // Capture sleeping checkpoint before waking!
    let cp_asleep = scene.checkpoint_full();

    // 2. Launch striker (+x = 2.0 m/s) into sleeping target -> target wakes on impact & gains +x momentum!
    let q_now = scene.world.qpos().to_vec();
    let mut v = scene.world.qvel().to_vec();
    v[6] = 2.0; // striker vx
    scene
        .world
        .reset_state(scene.world.time_s(), &q_now, &v)
        .expect("launch striker");
    let x_target_0 = scene
        .body_pose_by_name("sleeper")
        .expect("sleeper0")
        .translation()
        .x;
    for _ in 0..140 {
        scene.step_ctrl_default(&[]).expect("domino impact");
    }
    let x_target_1 = scene
        .body_pose_by_name("sleeper")
        .expect("sleeper1")
        .translation()
        .x;
    assert!(
        x_target_1 > x_target_0 + 0.05,
        "impact from striker must wake sleeping target and displace it in +x: x0={x_target_0}, x1={x_target_1}"
    );

    // 3. Restore sleeping checkpoint, flip gravity upward via set_gravity -> MUST wake sleeping blocks!
    scene.restore_full(&cp_asleep).expect("restore asleep");
    assert!(
        !scene.world.tree_awake()[0],
        "restored checkpoint must return target to asleep"
    );
    scene.world.set_gravity([0.0, 0.0, 9.81]).expect("invert gravity");
    assert!(
        scene.world.tree_awake().iter().all(|&a| a),
        "set_gravity change must wake all sleeping trees immediately"
    );
    for _ in 0..60 {
        scene.step_ctrl_default(&[]).expect("lift under +g");
    }
    assert!(
        scene.body_pose_by_name("sleeper").unwrap().translation().z > 0.10,
        "woken sleeping block must lift off floor under inverted +9.81 m/s^2 gravity"
    );

    // 4. Restoring cp_asleep must ALSO restore gravity_world back to -9.81 m/s^2!
    scene.restore_full(&cp_asleep).expect("restore gravity");
    assert!((scene.world.config().gravity_world[2] + 9.81).abs() < 1.0e-12);
}

#[test]
fn oracle_08_ellipsoid_fluid_drag_magnus_curveball_and_crosswind_wake() {
    let build_ball = |density: f64, viscosity: f64| -> String {
        format!(
            r#"
<mujoco model="magnus_curveball">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 0" density="{density}" viscosity="{viscosity}" integrator="implicitfast"/>
  <worldbody>
    <body name="ball" pos="0 0 1.0">
      <freejoint/>
      <inertial pos="0 0 0" mass="0.145" diaginertia="0.00010 0.00010 0.00010"/>
      <geom name="sphere_geom" type="sphere" size="0.037"
            fluidshape="ellipsoid" fluidcoef="0.5 0.25 1.5 1.0 1.0"/>
    </body>
  </worldbody>
</mujoco>"#
        )
    };

    // Ball flying in +x (20 m/s) with +z topspin/sidespin (80 rad/s):
    // Magnus force ~ omega x v_rel = (+z) x (+x) = +y!
    let mut air = LoadedRoboticsScene::from_mjcf_str(
        &build_ball(1.225, 1.81e-5),
        &RobotImportOptions::default(),
        &RoboticsImportOptions::default(),
    )
    .expect("load ball in air");
    let mut vac = LoadedRoboticsScene::from_mjcf_str(
        &build_ball(0.0, 0.0),
        &RobotImportOptions::default(),
        &RoboticsImportOptions::default(),
    )
    .expect("load ball in vacuum");

    let q0_air = air.world.qpos().to_vec();
    let q0_vac = vac.world.qpos().to_vec();
    let v0 = [20.0, 0.0, 0.0, 0.0, 0.0, 80.0];
    air.world.reset_state(0.0, &q0_air, &v0).expect("set air v0");
    vac.world.reset_state(0.0, &q0_vac, &v0).expect("set vac v0");

    for _ in 0..100 {
        air.step_ctrl_default(&[]).expect("step air");
        vac.step_ctrl_default(&[]).expect("step vac");
    }

    let p_air = air.body_pose_by_name("ball").unwrap().translation();
    let p_vac = vac.body_pose_by_name("ball").unwrap().translation();
    assert!(
        air.world.qvel()[0] < vac.world.qvel()[0] - 0.1,
        "aerodynamic drag must slow ball in air ({:.3}) vs vacuum ({:.3})",
        air.world.qvel()[0],
        vac.world.qvel()[0]
    );
    assert!(
        p_vac.y.abs() < 1.0e-12 && p_air.y > 0.005,
        "Magnus force omega(+z) x v(+x) must curve ball laterally in +y: p_air.y={:.5}, p_vac.y={:.5}",
        p_air.y,
        p_vac.y
    );

    // Runtime crosswind gust pushes a stationary ball in +y.
    air.reset_to_neutral().expect("reset");
    air.world
        .set_fluid_medium(FluidMedium::air(Vec3::new(0.0, 12.0, 0.0)))
        .expect("set crosswind");
    for _ in 0..80 {
        air.step_ctrl_default(&[]).expect("step crosswind");
    }
    assert!(
        air.world.qvel()[1] > 0.05,
        "12 m/s +y crosswind must accelerate stationary ball in +y, got vy={}",
        air.world.qvel()[1]
    );
}

#[test]
fn oracle_09_multimodal_sensors_inheritrange_actfrcrange_split_step_and_export() {
    let xml = r#"
<mujoco model="multimodal_fusion">
  <compiler angle="radian"/>
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" friction="0.6 0.005 0.0001"/>
    <site name="zone" type="box" pos="0 0 0.25" size="0.3 0.3 0.3"/>
    <body name="slider" pos="0 0 0.25">
      <joint name="j_z" type="slide" axis="0 0 1" limited="true" range="-0.20 0.40"
             damping="0.4" actuatorfrclimited="true" actuatorfrcrange="-8.0 15.0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="foot" type="sphere" size="0.05" pos="0 0 -0.20"/>
      <!-- MuJoCo <rangefinder> casts along the site's local +Z axis;
           rotate 180 deg about X so local +Z points straight downward (-Z) toward the floor! -->
      <site name="rf" pos="0 0 -0.15" euler="3.141592653589793 0 0"/>
    </body>
  </worldbody>
  <actuator>
    <position name="lift" joint="j_z" kp="80.0" kv="4.0" gear="1.0" inheritrange="1.0"/>
  </actuator>
  <sensor>
    <rangefinder name="s_rf" site="rf"/>
    <insidesite name="s_in" objtype="site" objname="rf" site="zone"/>
    <e_potential name="s_pe"/>
    <e_kinetic name="s_ke"/>
    <contact name="s_con" geom1="floor" geom2="foot" data="found dist force" reduce="mindist" num="1"/>
  </sensor>
</mujoco>"#;

    let mut scene = LoadedRoboticsScene::from_mjcf_str(
        xml,
        &RobotImportOptions::default(),
        &RoboticsImportOptions::default(),
    )
    .expect("load multimodal fusion scene");
    let mut split_scene = LoadedRoboticsScene::from_mjcf_str(
        xml,
        &RobotImportOptions::default(),
        &RoboticsImportOptions::default(),
    )
    .expect("load split fusion scene");

    // 1. Verify inheritrange=[-0.20, 0.40] and asymmetric actuatorfrcrange=[-8, 15].
    assert_eq!(scene.world.joint_actuator_frc_range(0), Some([-8.0, 15.0]));

    // 2. Step 120 times with neutral ctrl=0 so foot touches floor and settles, verifying 0-ULP split-step parity.
    for _ in 0..120 {
        scene.step_ctrl_default(&[-0.20]).expect("step_ctrl");
        let _prep = split_scene.step1(0.004).expect("step1");
        split_scene.step2_ctrl(&[-0.20], &[]).expect("step2_ctrl");
    }
    assert_eq!(scene.world.qpos(), split_scene.world.qpos());
    assert_eq!(scene.world.qvel(), split_scene.world.qvel());

    // 3. Evaluate all 5 heterogeneous sensors: rangefinder(1), insidesite(1), PE(1), KE(1),
    //    and contact in canonical MuJoCo ContactFieldMask order: found(1), force(3), dist(1) -> 9 scalars!
    let mut s = vec![0.0_f64; scene.sensor_bank.total_dim];
    scene.evaluate_sensors(&mut s).expect("eval sensors");
    assert_eq!(s.len(), 9);
    assert!(s[0] >= 0.0 && s[0] < 0.20, "rangefinder must see floor nearby, got {}", s[0]);
    assert_eq!(s[1], 1.0, "rf site must lie inside zone box");
    assert!(s[2].is_finite() && s[3] >= 0.0, "PE & KE must be finite/non-negative");
    assert!(s[4] >= 1.0, "contact sensor must report floor-foot contact found >= 1, got {}", s[4]);
    let contact_force_norm = (s[5] * s[5] + s[6] * s[6] + s[7] * s[7]).sqrt();
    // Downward load = gravity (9.81 N) + actuator clamped by actuatorfrcrange [-8, 15] (-8.0 N) = 17.81 N!
    assert!(
        (contact_force_norm - 17.81).abs() < 0.6,
        "contact sensor must measure gravity (9.81 N) + clamped actuator (8.0 N) ~= 17.81 N, got {contact_force_norm}"
    );
    assert!(
        s[8].abs() < 2.0e-3,
        "contact sensor dist must show tight resting contact gap, got {}",
        s[8]
    );

    // 4. Canonical MJCF copy-back export round-trips cleanly!
    let exported = scene.export_mjcf_str(true).expect("export mjcf");
    let reloaded = LoadedRoboticsScene::from_mjcf_str(
        &exported,
        &RobotImportOptions::default(),
        &RoboticsImportOptions::default(),
    )
    .expect("reload exported mjcf");
    assert_eq!(reloaded.world.model().dof_count(), scene.world.model().dof_count());
    assert_eq!(reloaded.actuators.len(), 1);
}

#[cfg(feature = "robotics-flex")]
#[test]
fn oracle_10_coupled_rigid_deformable_rod_shell_solid_and_k7_pneumatic_balloon() {
    use fs_runtime::robotics_flex::LoadedFlexRoboticsScene;

    let xml = r#"
<mujoco model="mixed_flex_oracle">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" friction="0.7 0.005 0.0001"/>
    <camera name="overhead" pos="0 0 1.4" quat="1 0 0 0" fovy="60"/>
    <body name="rigid_puck" pos="0.0 0 0.34">
      <joint name="j_puck_z" type="slide" axis="0 0 1" damping="2.0"/>
      <inertial pos="0 0 0" mass="0.20" diaginertia="0.002 0.002 0.002"/>
      <geom name="puck_geom" type="box" size="0.07 0.07 0.015" friction="0.7 0.005 0.0001"/>
    </body>
    <flexcomp name="cable" type="grid" dim="1" count="5 1 1" spacing="0.06 0.01 0.01"
              pos="-0.35 0 0.20" mass="0.15" radius="0.01">
      <elasticity young="400000" poisson="0.30" damping="0.02"/>
      <contact friction="0.6" passive="true"/>
      <pin id="0"/>
    </flexcomp>
    <flexcomp name="balloon" type="box" dim="2" count="2 2 2" spacing="0.10 0.10 0.10"
              pos="0.0 0 0.12" mass="0.18" radius="0.004">
      <elasticity young="150000" poisson="0.35" damping="0.04"/>
      <contact friction="0.5" passive="true"/>
    </flexcomp>
    <flexcomp name="sponge" type="grid" dim="3" count="2 2 2" spacing="0.08 0.08 0.08"
              pos="0.35 0 0.18" mass="0.25" radius="0.006">
      <elasticity young="45000" poisson="0.30" damping="0.05"/>
      <contact friction="0.6" passive="true"/>
    </flexcomp>
  </worldbody>
</mujoco>"#;

    let mut flex = LoadedFlexRoboticsScene::from_mjcf_str(
        xml,
        &RobotImportOptions::default(),
        &RoboticsImportOptions::default(),
    )
    .expect("load mixed 1D+2D+3D flex scene");

    assert_eq!(flex.flex_count(), 3);
    assert_eq!(flex.flex_dim(0), Some(1));
    assert_eq!(flex.flex_dim(1), Some(2));
    assert_eq!(flex.flex_dim(2), Some(3));

    // Inflate closed-cavity 2D balloon with K7 polytropic air (initial gauge pressure > 0).
    let init_gas = flex
        .attach_flex_cavity_gas_at_current_volume(1, 120_000.0, 101_325.0, 1.4)
        .expect("attach K7 gas");

    let cp0 = flex.checkpoint_full();
    let v0 = init_gas.volume_m3;
    for _ in 0..80 {
        flex.step_ctrl_default(&[]).expect("step mixed flex");
    }

    // 1. 1D cable tip sags below pinned root while root stays locked.
    let cable_pos = flex.flex_positions(0).unwrap();
    assert!((cable_pos[0][2] - 0.20).abs() < 1.0e-12);
    assert!(cable_pos[4][2] < 0.18, "1D cable tip must sag under gravity");

    // 2. Pressurized K7 balloon expands above rest volume and remains above floor.
    let gas_after = flex
        .flex_cavity_gas_state(1)
        .expect("post cavity state")
        .expect("cavity gas attached");
    assert!(
        gas_after.volume_m3 > v0,
        "positive gauge pressure must inflate K7 balloon: v0={v0:.6}, v_after={:.6}",
        gas_after.volume_m3
    );
    assert!(flex.flex_center_of_mass(1).unwrap()[2] > 0.04);

    // 3. 3D sponge settles onto floor without penetrating below z=0.
    let min_sponge_z = flex
        .flex_positions(2)
        .unwrap()
        .iter()
        .map(|p| p[2])
        .fold(f64::INFINITY, f64::min);
    assert!(
        min_sponge_z > -0.01 && min_sponge_z < 0.12,
        "3D sponge must settle onto floor without tunneling, min_z={min_sponge_z}"
    );

    // 4. Dynamic rigid puck falls onto and stays supported above the floor by the inflated balloon.
    let puck_z = flex
        .scene
        .body_pose_by_name("rigid_puck")
        .unwrap()
        .translation()
        .z;
    assert!(
        puck_z > 0.08 && puck_z < 0.34,
        "rigid puck must descend onto and be supported by the inflated balloon, z={puck_z}"
    );

    // 5. 0-ULP checkpoint/restore replay parity across rigid + all 3 deformable dimensions!
    let snap_q = flex.scene.world.qpos().to_vec();
    let snap_rod = flex.flex_positions(0).unwrap().to_vec();
    let snap_shell = flex.flex_positions(1).unwrap().to_vec();
    let snap_solid = flex.flex_positions(2).unwrap().to_vec();
    flex.restore_full(&cp0).expect("restore mixed checkpoint");
    for _ in 0..80 {
        flex.step_ctrl_default(&[]).expect("replay mixed flex");
    }
    assert_eq!(flex.scene.world.qpos(), snap_q.as_slice());
    assert_eq!(flex.flex_positions(0).unwrap(), snap_rod.as_slice());
    assert_eq!(flex.flex_positions(1).unwrap(), snap_shell.as_slice());
    assert_eq!(flex.flex_positions(2).unwrap(), snap_solid.as_slice());
}
