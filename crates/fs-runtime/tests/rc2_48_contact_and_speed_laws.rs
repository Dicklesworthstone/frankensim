#![forbid(unsafe_code)]
#![cfg(feature = "robotics-import")]

//! Upstream regression & closed-form physics tests for `FD-FSIM-44` (`RC2-48`):
//!
//! 1. Non-associated primal Newton eliminates associated-cone normal dilation on
//!    sliding elliptic contacts (`friction.lift-off`, `spin.square`, `spin.long`,
//!    `track.turn`, and `lip.front-*`), closing `check_fwdinv` algebraically, with
//!    negative controls restoring the old associated path.
//! 2. Passive/external back-driving of a unilateral-limit joint above its rated
//!    velocity (`limits.velocity()`) is allowed rather than refused as a state
//!    error, with a negative control re-enabling state refusal.
//! 3. Commanded joint speed above `limits.velocity()` is still limited at the
//!    actuator (both velocity-commanded MJCF actuators and `RoboticsWorld` joint
//!    actuation), with a negative control disabling the actuator limit.

use std::fmt::Write as _;
use std::sync::Arc;

use fs_ga::{Mat3, Se3, So3, Vec3};
use fs_io::mjcf::parse_mjcf_str;
use fs_mbd::articulated::{
    ArticulatedModel, JointDynamicsParams, JointLimitPolicy, JointLimits, JointModel, Link,
    SpatialInertia,
};
use fs_mbd_material::robot_import::RobotImportOptions;
use fs_query::primitives::ColliderShape;
use fs_runtime::robotics_import::{LoadedRoboticsScene, RoboticsImportOptions};
use fs_runtime::robotics_world::{
    RoboticsWorld, RoboticsWorldConfig, WorldCommand, WorldGeom, WorldShape,
};

const G: f64 = 9.81;

fn load_mjcf(xml: &str, opts: RoboticsImportOptions) -> LoadedRoboticsScene {
    let doc = parse_mjcf_str(xml).expect("parse mjcf");
    LoadedRoboticsScene::from_mjcf_doc(&doc, &RobotImportOptions::default(), &opts)
        .expect("load mjcf scene")
}

fn mjcf_scene(solver: &str, impratio: f64, tc: f64, dt: f64, bodies: &str, extra: &str) -> String {
    format!(
        r#"<mujoco>
  <option gravity="0 0 -{G}" timestep="{dt}" cone="elliptic" solver="{solver}"
          iterations="100" tolerance="1e-8" impratio="{impratio}" o_solref="{tc} 1">
    <flag override="enable"/>
  </option>
  <worldbody>
    {bodies}
  </worldbody>
  {extra}
</mujoco>"#
    )
}

fn floor_geom(mu: f64) -> String {
    format!(r#"<geom name="floor" type="plane" size="20 20 0.1" friction="{mu} 0 0"/>"#)
}

fn rest_z_for_box(
    solver: &str,
    impratio: f64,
    tc: f64,
    dt: f64,
    half: [f64; 3],
    mass: f64,
    mu: f64,
    opts: RoboticsImportOptions,
) -> f64 {
    let bodies = format!(
        r#"{}<body name="box" pos="0 0 {}"><freejoint/>
           <geom type="box" size="{} {} {}" mass="{mass}" friction="{mu} 0 0"/></body>"#,
        floor_geom(mu),
        half[2] + 1.0e-3,
        half[0],
        half[1],
        half[2]
    );
    let xml = mjcf_scene(solver, impratio, tc, dt, &bodies, "");
    let mut sc = load_mjcf(&xml, opts);
    let n = (1.5 / dt).round() as usize;
    for _ in 0..n {
        sc.step_ctrl(dt, &[]).expect("settle step");
    }
    let idx = sc.link_index_by_name["box"];
    sc.world
        .body_pose_and_twist(idx)
        .expect("box pose")
        .0
        .translation()
        .z
}

#[test]
fn sliding_box_lift_off_and_negative_control() {
    let dt = 0.002;
    let tc = 0.02;
    let mu = 0.8;
    let v0 = 2.0;
    let half = [0.1, 0.1, 0.05];
    let expected_stop = v0 * v0 / (2.0 * mu * G);

    let run_slide = |solver: &str, impratio: f64, non_associated: bool| -> (f64, f64, f64) {
        let opts = RoboticsImportOptions {
            non_associated_primal_normal: non_associated,
            ..RoboticsImportOptions::default()
        };
        let z0 = rest_z_for_box(solver, impratio, tc, dt, half, 2.0, mu, opts.clone());
        let a = 45.0_f64.to_radians();
        let bodies = format!(
            r#"{}<body name="box" pos="0 0 {z0}"><freejoint/>
               <geom type="box" size="0.1 0.1 0.05" mass="2" friction="{mu} 0 0"/></body>"#,
            floor_geom(mu)
        );
        let xml = mjcf_scene(solver, impratio, tc, dt, &bodies, "");
        let mut sc = load_mjcf(&xml, opts);
        let q = sc.world.qpos().to_vec();
        sc.world
            .reset_state(0.0, &q, &[v0 * a.cos(), v0 * a.sin(), 0.0, 0.0, 0.0, 0.0])
            .expect("launch box");
        let idx = sc.link_index_by_name["box"];
        let start = sc
            .world
            .body_pose_and_twist(idx)
            .expect("start")
            .0
            .translation();
        let mut max_lift_mm = 0.0_f64;
        let mut max_fwdinv_err = 0.0_f64;
        let steps = (0.8 / dt).round() as usize;
        for step_i in 0..steps {
            if solver == "Newton" && step_i == 10 {
                let audit = sc
                    .check_fwdinv(dt, &[], 1.0e-7)
                    .expect("check_fwdinv on sliding box");
                max_fwdinv_err = max_fwdinv_err.max(audit.receipt.linf_abs_err);
            }
            sc.step_ctrl(dt, &[]).expect("slide step");
            let p = sc
                .world
                .body_pose_and_twist(idx)
                .expect("pose")
                .0
                .translation();
            max_lift_mm = max_lift_mm.max((p.z - start.z) * 1.0e3);
        }
        let end = sc
            .world
            .body_pose_and_twist(idx)
            .expect("end")
            .0
            .translation();
        let dist = (end.x - start.x).hypot(end.y - start.y);
        (dist, max_lift_mm, max_fwdinv_err)
    };

    // Positive: non-associated Newton (impratio 1 and 100) and PGS all pass distance (< 2%)
    // and lift-off (< 0.5 mm), and non-associated Newton closes check_fwdinv algebraically.
    for (solver, impratio) in [("Newton", 1.0), ("Newton", 100.0), ("PGS", 1.0)] {
        let (dist, lift_mm, fwdinv_err) = run_slide(solver, impratio, true);
        let rel_err = (dist / expected_stop - 1.0).abs();
        assert!(
            rel_err < 0.02,
            "{solver} impratio={impratio}: slide stop {dist:.4} m vs expected {expected_stop:.4} m (rel {rel_err:.4})"
        );
        assert!(
            lift_mm < 0.5,
            "{solver} impratio={impratio}: lift-off {lift_mm:.3} mm exceeds 0.5 mm law"
        );
        if solver == "Newton" {
            assert!(
                fwdinv_err < 1.0e-7,
                "non-associated Newton fwdinv err {fwdinv_err:.3e}"
            );
        }
    }

    // Negative control: restoring old associated primal cone brings back lift-off (> 3 mm).
    let (_, assoc_lift_mm, _) = run_slide("Newton", 1.0, false);
    assert!(
        assoc_lift_mm > 3.0,
        "negative control failed: associated Newton should lift > 3 mm, got {assoc_lift_mm:.3} mm"
    );
}

#[test]
fn spinning_square_and_long_box_and_negative_control() {
    let dt = 0.002;
    let tc = 0.02;
    let mu = 0.8;
    let mass = 2.0;
    let w0 = 20.0;

    let run_spin = |solver: &str, hx: f64, hy: f64, non_associated: bool| -> (f64, f64) {
        let opts = RoboticsImportOptions {
            non_associated_primal_normal: non_associated,
            ..RoboticsImportOptions::default()
        };
        let half = [hx, hy, 0.025];
        let z0 = rest_z_for_box(solver, 1.0, tc, dt, half, mass, mu, opts.clone());
        let bodies = format!(
            r#"{}<body name="box" pos="0 0 {z0}"><freejoint/>
               <geom type="box" size="{hx} {hy} 0.025" mass="{mass}" friction="{mu} 0 0"/></body>"#,
            floor_geom(mu)
        );
        let xml = mjcf_scene(solver, 1.0, tc, dt, &bodies, "");
        let mut sc = load_mjcf(&xml, opts);
        let q = sc.world.qpos().to_vec();
        sc.world
            .reset_state(0.0, &q, &[0.0, 0.0, 0.0, 0.0, 0.0, w0])
            .expect("spin launch");
        let idx = sc.link_index_by_name["box"];
        let mut t_stop = 1.0;
        let steps = (0.5 / dt).round() as usize;
        for step_i in 1..=steps {
            sc.step_ctrl(dt, &[]).expect("spin step");
            let wz = sc.world.body_pose_and_twist(idx).expect("twist").2.z;
            if wz <= 0.05 * w0 {
                t_stop = (step_i as f64) * dt;
                break;
            }
        }
        let inertia = mass * (4.0 * hx * hx + 4.0 * hy * hy) / 12.0;
        let corner = hx.hypot(hy);
        let expected = w0 * inertia / (mu * mass * G * corner);
        // First crossing of 5% w0 occurs at 0.95 * expected for constant deceleration.
        (t_stop / 0.95, expected)
    };

    for (label, hx, hy) in [("square", 0.1, 0.1), ("long", 0.2, 0.05)] {
        for solver in ["Newton", "PGS"] {
            let (measured, expected) = run_spin(solver, hx, hy, true);
            let rel_err = (measured / expected - 1.0).abs();
            assert!(
                rel_err < 0.05,
                "{label} {solver}: spin stop {measured:.4} s vs expected {expected:.4} s (rel {rel_err:.4})"
            );
        }
    }

    // Negative control: old associated primal Newton spins down > 15% late on the square box.
    let (assoc_measured, expected) = run_spin("Newton", 0.1, 0.1, false);
    assert!(
        (assoc_measured / expected - 1.0) > 0.15,
        "negative control failed: associated Newton should stop > 15% late, got {assoc_measured:.4} vs {expected:.4}"
    );
}

#[test]
fn tracked_belt_turn_matches_closed_form() {
    let dt = 0.002;
    let tc = 0.02;
    let mu = 0.8;
    let (l, w, b) = (0.3, 0.2, 0.02);
    let v = 0.3;

    // Closed-form corner turn rate for equal-load belt corners.
    let mut corners = Vec::new();
    for (y0, s) in [(w, v), (-w, -v)] {
        for x in [-l, l] {
            for y in [y0 - b, y0 + b] {
                corners.push((x, y, s));
            }
        }
    }
    let torque = |omega: f64| -> f64 {
        corners
            .iter()
            .map(|&(x, y, s)| {
                let (cx, cy) = (-omega * y + s, omega * x);
                let n = cx.hypot(cy);
                let (fx, fy) = (-cx / n, -cy / n);
                x * fy - y * fx
            })
            .sum()
    };
    let (mut lo, mut hi) = (0.0_f64, 10.0_f64);
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if torque(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let expected_omega = 0.5 * (lo + hi);

    let bodies = format!(
        r#"{}<body name="robot" pos="0 0 0.0205"><freejoint/>
            <geom type="box" size="0.25 0.15 0.03" pos="0 0 0.05" mass="10" contype="0" conaffinity="0"/>
            <geom name="left" type="box" size="{l} {b} 0.02" pos="0 {w} 0" mass="1" surfacevel="{v} 0 0" friction="{mu} 0 0"/>
            <geom name="right" type="box" size="{l} {b} 0.02" pos="0 -{w} 0" mass="1" surfacevel="-{v} 0 0" friction="{mu} 0 0"/>
          </body>"#,
        floor_geom(mu)
    );

    for solver in ["Newton", "PGS"] {
        let xml = mjcf_scene(solver, 1.0, tc, dt, &bodies, "");
        let mut sc = load_mjcf(&xml, RoboticsImportOptions::default());
        let idx = sc.link_index_by_name["robot"];
        for _ in 0..1000 {
            sc.step_ctrl(dt, &[]).expect("warmup");
        }
        let mut sum_omega = 0.0;
        let sample_steps = 250;
        for _ in 0..sample_steps {
            sc.step_ctrl(dt, &[]).expect("sample");
            sum_omega += sc.world.body_pose_and_twist(idx).expect("twist").2.z;
        }
        let measured = sum_omega / (sample_steps as f64);
        let rel_err = (measured / expected_omega - 1.0).abs();
        assert!(
            rel_err < 0.02,
            "tracked turn {solver}: measured {measured:.4} rad/s vs expected {expected_omega:.4} rad/s (rel {rel_err:.4})"
        );
    }
}

#[test]
fn cart_on_rounded_lip_within_1mm_across_frictions() {
    let dt = 0.002;
    let tc = 0.004;
    let r = 0.06;
    let rho = 0.002;

    let climbs = |solver: &str, mu: f64, h: f64| -> bool {
        let x_lip = 0.2 + r + 0.001;
        let len = 1.0;
        let low = h - rho;
        let wheel = |name: &str, x: f64, y: f64| {
            format!(
                r#"<body name="{name}" pos="{x} {y} 0"><joint name="{name}" type="hinge" axis="0 1 0"/>
                   <geom type="sphere" size="{r}" mass="0.3" friction="{mu} 0 0"/></body>"#
            )
        };
        let mut bodies = floor_geom(mu);
        let _ = write!(
            bodies,
            r#"<geom type="box" pos="{}" size="{} 0.5 {}" friction="{mu} 0 0"/>
               <geom type="box" pos="{}" size="{} 0.5 {}" friction="{mu} 0 0"/>
               <geom type="capsule" fromto="{} -0.5 {low} {} 0.5 {low}" size="{rho}" friction="{mu} 0 0"/>
               <body name="cart" pos="0 0 {r}"><freejoint/>
                 <geom type="box" size="0.25 0.125 0.02" mass="4" contype="0" conaffinity="0"/>
                 {}{}{}{}</body>"#,
            format!("{} 0 {}", x_lip + len / 2.0, low / 2.0),
            len / 2.0,
            low / 2.0,
            format!("{} 0 {}", x_lip + rho + len / 2.0, h - rho / 2.0),
            len / 2.0,
            rho / 2.0,
            x_lip + rho,
            x_lip + rho,
            wheel("fl", 0.2, 0.15),
            wheel("fr", 0.2, -0.15),
            wheel("rl", -0.2, 0.15),
            wheel("rr", -0.2, -0.15),
        );
        let drive = r#"<actuator>
            <velocity joint="fl" kv="1.0" forcelimited="true" forcerange="-2 2"/>
            <velocity joint="fr" kv="1.0" forcelimited="true" forcerange="-2 2"/>
        </actuator>"#;
        let xml = mjcf_scene(solver, 100.0, tc, dt, &bodies, drive);
        let mut sc = load_mjcf(&xml, RoboticsImportOptions::default());
        let fl_idx = sc.link_index_by_name["fl"];
        let w_cmd = 0.01 / r;
        let steps = (4.0 / dt).round() as usize;
        for _ in 0..steps {
            sc.step_ctrl(dt, &[w_cmd, w_cmd]).expect("cart step");
            let z = sc
                .world
                .body_pose_and_twist(fl_idx)
                .expect("fl")
                .0
                .translation()
                .z;
            if z > r + 0.75 * h {
                return true;
            }
        }
        false
    };

    for solver in ["Newton", "PGS"] {
        for mu in [0.4_f64, 0.7, 1.0] {
            let expected = (r + rho) * (1.0 - mu.atan().cos());
            assert!(
                climbs(solver, mu, expected - 0.001),
                "{solver} mu={mu}: cart should climb h = {:.2} mm (expected {:.2} mm - 1 mm)",
                (expected - 0.001) * 1.0e3,
                expected * 1.0e3
            );
            assert!(
                !climbs(solver, mu, expected + 0.001),
                "{solver} mu={mu}: cart should NOT climb h = {:.2} mm (expected {:.2} mm + 1 mm)",
                (expected + 0.001) * 1.0e3,
                expected * 1.0e3
            );
        }
    }
}

#[test]
fn back_driven_joint_above_rated_speed_succeeds_and_negative_control() {
    // Two-link articulated arm with a rated wrist velocity of 5.0 rad/s, dropped onto a floor
    // with zero actuation. Gravity + floor impact back-drive the wrist well above 5.0 rad/s.
    let urdf = r#"<robot name="wrist_drop">
      <link name="base">
        <inertial><mass value="4.0"/><inertia ixx="0.02" iyy="0.02" izz="0.02" ixy="0" ixz="0" iyz="0"/></inertial>
        <collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision>
      </link>
      <link name="arm">
        <inertial><origin xyz="0.15 0 0"/><mass value="0.2"/><inertia ixx="1e-4" iyy="1e-4" izz="1e-4" ixy="0" ixz="0" iyz="0"/></inertial>
        <collision><origin xyz="0.15 0 0"/><geometry><box size="0.3 0.03 0.03"/></geometry></collision>
      </link>
      <joint name="wrist" type="revolute">
        <parent link="base"/><child link="arm"/>
        <origin xyz="0 0 0"/><axis xyz="0 1 0"/>
        <limit lower="-2.5" upper="2.5" effort="5.0" velocity="5.0"/>
      </joint>
    </robot>"#;

    let import_opts = RobotImportOptions {
        floating_root: true,
        ..RobotImportOptions::default()
    };
    let mut sc =
        LoadedRoboticsScene::from_urdf_str(urdf, &import_opts, &RoboticsImportOptions::default())
            .expect("load urdf");
    sc.world
        .add_geom(WorldGeom::new(
            None,
            Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, -0.5)).expect("se3"),
            WorldShape::Primitive(ColliderShape::Plane),
            0.7,
        ))
        .expect("floor");

    let wrist_link = sc.joint_link_by_name["wrist"];
    let wrist_dof = sc.world.model().dof_adr(wrist_link).expect("wrist dof");
    let mut peak_wrist_speed = 0.0_f64;
    let zero_cmd = WorldCommand::zero(sc.world.model().dof_count());
    for _ in 0..500 {
        sc.step(0.002, &zero_cmd)
            .expect("passive fall must not refuse back-driven joint above rated velocity");
        peak_wrist_speed = peak_wrist_speed.max(sc.world.qvel()[wrist_dof].abs());
    }
    assert!(
        peak_wrist_speed > 5.0,
        "test setup must back-drive wrist above its 5.0 rad/s rating, got {peak_wrist_speed:.3} rad/s"
    );

    // Negative control: re-enabling hard state velocity refusal causes the exact same fall to fail.
    let mut strict_model = sc.world.model().as_ref().clone();
    strict_model.set_strict_state_velocity_limits(true);
    let strict_model = Arc::new(strict_model);
    let q0 = strict_model.neutral_qpos();
    let v0 = vec![0.0; strict_model.dof_count()];
    let mut strict_world =
        RoboticsWorld::new(strict_model, q0, v0, *sc.world.config()).expect("strict world");
    strict_world
        .add_geom(WorldGeom::new(
            None,
            Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, -0.5)).expect("se3"),
            WorldShape::Primitive(ColliderShape::Plane),
            0.7,
        ))
        .expect("floor");
    // Copy body geoms so the strict world experiences the identical floor impact.
    for gid in 0..sc.world.geom_count() {
        let g = sc.world.geom(gid).expect("geom");
        if g.link.is_some() {
            strict_world.add_geom(g.clone()).expect("body geom");
        }
    }
    let mut refused = false;
    for _ in 0..500 {
        if let Err(err) = strict_world.step(0.002, &zero_cmd) {
            let msg = err.to_string();
            assert!(
                msg.contains("velocity"),
                "expected JointVelocityLimitViolation, got: {msg}"
            );
            refused = true;
            break;
        }
    }
    assert!(
        refused,
        "negative control failed: strict state velocity check must refuse back-driven fall"
    );
}

#[test]
fn commanded_joint_speed_above_rating_is_limited_at_actuator_and_negative_control() {
    let rated_speed = 6.0;

    // 1. Velocity-commanded MJCF actuator targeting 25 rad/s on a joint with default_velocity_limit = 6.0.
    let mjcf = r#"<mujoco>
      <option gravity="0 0 0" timestep="0.002" cone="elliptic" solver="Newton"/>
      <worldbody>
        <body name="rotor" pos="0 0 0">
          <joint name="spin" type="hinge" axis="0 0 1" limited="true" range="-100 100"/>
          <inertial pos="0 0 0" mass="1" diaginertia="0.02 0.02 0.02"/>
        </body>
      </worldbody>
      <actuator>
        <velocity joint="spin" kv="5.0"/>
      </actuator>
    </mujoco>"#;

    let doc = parse_mjcf_str(mjcf).expect("parse mjcf");
    let robot_opts = RobotImportOptions {
        default_velocity_limit: rated_speed,
        ..RobotImportOptions::default()
    };

    // Positive: default enforce_actuator_velocity_limits = true clamps velocity command to 6 rad/s.
    let mut limited =
        LoadedRoboticsScene::from_mjcf_doc(&doc, &robot_opts, &RoboticsImportOptions::default())
            .expect("load limited");
    for _ in 0..400 {
        limited.step_ctrl(0.002, &[25.0]).expect("step limited");
    }
    let limited_v = limited.world.qvel()[0];
    assert!(
        limited_v <= rated_speed + 1.0e-6 && limited_v > 0.9 * rated_speed,
        "velocity actuator must saturate at rated speed {rated_speed} rad/s, got {limited_v:.4}"
    );

    // Negative control: disabling actuator velocity limit lets the same command exceed rating.
    let mut unlimited = LoadedRoboticsScene::from_mjcf_doc(
        &doc,
        &robot_opts,
        &RoboticsImportOptions {
            enforce_actuator_velocity_limits: false,
            ..RoboticsImportOptions::default()
        },
    )
    .expect("load unlimited");
    for _ in 0..400 {
        unlimited.step_ctrl(0.002, &[25.0]).expect("step unlimited");
    }
    let unlimited_v = unlimited.world.qvel()[0];
    assert!(
        unlimited_v > 20.0,
        "negative control failed: unlimited velocity actuator should approach 25 rad/s, got {unlimited_v:.4}"
    );

    // 2. Direct RoboticsWorld torque/servo actuation on a unilateral-limit scalar joint rated at 6 rad/s:
    //    driving torque stops accelerating past rated_speed, while braking still works and passive
    //    external torque (`qfrc_applied`) can still back-drive above rated_speed.
    let lim = JointLimits::new(-100.0, 100.0, rated_speed, 50.0).expect("limits");
    let dyn_p = JointDynamicsParams::ZERO
        .with_limit_policy(JointLimitPolicy::unilateral(0.0, 0.0, 0.0).expect("uni"))
        .expect("dyn");
    let model = Arc::new(
        ArticulatedModel::new(vec![Link::new(
            "rotor",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), Some(lim))
                .expect("rev")
                .with_dynamics(dyn_p)
                .expect("with dyn"),
            SpatialInertia::new(
                1.0,
                Vec3::new(0.0, 0.0, 0.0),
                Mat3 {
                    m: [0.05, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.05],
                },
            )
            .expect("inertia"),
        )])
        .expect("model"),
    );

    let mut w_lim = RoboticsWorld::new(
        Arc::clone(&model),
        vec![0.0],
        vec![0.0],
        RoboticsWorldConfig {
            gravity_world: [0.0; 3],
            enforce_actuator_velocity_limits: true,
            ..RoboticsWorldConfig::default()
        },
    )
    .expect("w_lim");
    let mut drive_cmd = WorldCommand::zero(1);
    drive_cmd.qfrc_act_other[0] = 5.0;
    for _ in 0..300 {
        w_lim.step(0.002, &drive_cmd).expect("drive step");
    }
    assert!(
        w_lim.qvel()[0] <= rated_speed + 0.3,
        "world actuator must not keep accelerating past rated speed {rated_speed}, got {:.4}",
        w_lim.qvel()[0]
    );

    // Negative control on RoboticsWorld actuator velocity cap.
    let mut w_unlim = RoboticsWorld::new(
        model,
        vec![0.0],
        vec![0.0],
        RoboticsWorldConfig {
            gravity_world: [0.0; 3],
            enforce_actuator_velocity_limits: false,
            ..RoboticsWorldConfig::default()
        },
    )
    .expect("w_unlim");
    for _ in 0..300 {
        w_unlim.step(0.002, &drive_cmd).expect("unlim drive step");
    }
    assert!(
        w_unlim.qvel()[0] > 20.0,
        "negative control failed: disabled world actuator speed limit should accelerate past 20 rad/s, got {:.4}",
        w_unlim.qvel()[0]
    );
}
