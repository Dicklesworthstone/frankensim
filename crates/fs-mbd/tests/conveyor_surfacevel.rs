//! Gauntlet G0/G1/G3 integration tests for rigid and articulated contact
//! surface velocities (`surfacevel[3]` and 6D per-geom `(linear_local, angular_local)`):
//! - G1 conveyor capture oracle (exact `mu * g` slope, exact `t_stick`, stick at `v_belt`)
//! - G0 first-law energy closure (`source == m v^2`, `dKE == 0.5 m v^2`, `diss == 0.5 m v^2`,
//!   `|residual| <= 1e-12 J`)
//! - G3 Galilean invariance (belt vs moving box vs translating `PrescribedPlane`)
//! - 4-corner flat rigid cuboid on conveyor belt (PSD rank-6 redundant contacts)
//! - Powered cylindrical roller and spinning turntable (6D `omega x (p_con - geom_pos)`)
//! - Tracked-tread climb on inclined ramp (`mu * cos(alpha) > sin(alpha)` vs `<`)
//! - Articulated free-floating body on conveyor and turntable via `apply_with_source_work`
//! - Non-finite refusal without state mutation.

use fs_contact::frictional_multicontact::surfacevel::GeomSurfaceVelocity;
use fs_contact::frictional_multicontact::{
    FrictionalContactConfig, FrictionalContactDeterminacy, NormalVelocityLaw,
};
use fs_exec::CancelGate;
use fs_ga::{Mat3, Se3, So3, Twist, Vec3 as GaVec3};
use fs_mbd::articulated::{
    ArticulatedModel, FreeFloatingBaseState, JointModel, Link, SpatialInertia,
};
use fs_mbd::articulated_contacts::friction::ArticulatedFrictionalContact;
use fs_mbd::articulated_contacts::friction::surfacevel::{
    ArticulatedSurfaceFrictionalContact, ArticulatedSurfaceVelocitySource,
    resolve_articulated_surface_frictional_contacts,
};
use fs_mbd::articulated_contacts::{
    ArticulatedContactError, ArticulatedContactSystem, ContactCounterpart, LinkContactPoint,
};
use fs_mbd::frictional_impact::step::surfacevel::{
    GeomSurfacePose, RigidSurfaceFrictionalContact, SurfaceVelocitySource,
    apply_rigid_surface_impacts, step_rigid_surface_contacts,
};
use fs_mbd::frictional_impact::step::{RigidContactStepControls, step_rigid_frictional_contacts};
use fs_mbd::frictional_impact::{
    RigidFrictionalContact, RigidFrictionalImpactError, RigidImpactControls,
    RigidImpactCounterpart, RigidImpactPoint,
};
use fs_mbd::{Gravity, MassProperties, Pose, RigidBodyState, UnitQuaternion, Vec3, Wrench};

const G: f64 = 9.80665;
const CLEARANCE: f64 = 1e-9;

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: actual={actual:.16e}, expected={expected:.16e}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

fn tight_contact_config() -> FrictionalContactConfig {
    let mut cfg = FrictionalContactConfig::default();
    cfg.velocity_tolerance = 1e-13;
    cfg.impulse_tolerance = 1e-13;
    cfg.complementarity_tolerance = 1e-13;
    cfg.energy_tolerance = 1e-13;
    cfg.newton.absolute_tolerance = 1e-14;
    cfg.newton.relative_tolerance = 0.0;
    cfg
}

fn tight_step_controls(max_contacts: usize) -> RigidContactStepControls {
    RigidContactStepControls {
        impact: RigidImpactControls {
            maximum_bodies: 4,
            maximum_contacts: max_contacts,
            geometry_tolerance_m: 1e-10,
            velocity_tolerance_mps: 1e-11,
            linear_momentum_tolerance_ns: 1e-11,
            angular_momentum_tolerance_nms: 1e-11,
            energy_tolerance_j: 1e-11,
            contact: tight_contact_config(),
        },
        drift_energy_tolerance_j: 1e-12,
        drift_angular_momentum_tolerance_nms: 1e-12,
        work_energy_tolerance_j: 1e-11,
        linear_momentum_tolerance_ns: 1e-11,
        angular_momentum_tolerance_nms: 1e-11,
    }
}

fn rigid_state(pos: Vec3, orientation: UnitQuaternion, vel: Vec3, mass: f64) -> RigidBodyState {
    RigidBodyState::new(
        Pose::new(pos, orientation).unwrap(),
        vel.scale(mass),
        Vec3::ZERO,
    )
    .unwrap()
}

fn flat_plane_contact(
    id: u64,
    arm_body: Vec3,
    mu: f64,
    plane_velocity: Vec3,
) -> RigidFrictionalContact {
    RigidFrictionalContact {
        id,
        point: RigidImpactPoint { body: 0, arm_body },
        other: RigidImpactCounterpart::PrescribedPlane {
            point_world: Vec3::ZERO,
            velocity_world: plane_velocity,
        },
        normal_world: Vec3::new(0.0, 0.0, 1.0),
        tangent_world: Vec3::new(1.0, 0.0, 0.0),
        activation_tolerance_m: 1e-6,
        friction_coefficient: mu,
        normal_law: NormalVelocityLaw::NewtonRestitution { coefficient: 0.0 },
    }
}

/// G1 conveyor capture oracle + G0 first-law energy closure:
/// box dropped gently onto a belt moving at `v_belt = 1.5 m/s` (`mu = 0.4`,
/// `g = 9.80665 m/s^2`, `m = 2.5 kg`) accelerates at exact `mu * g` for
/// `t_stick = v_belt / (mu * g)` and sticks at `|v_box - v_belt| <= 1e-12`,
/// with `source_j == m * v_belt^2`, `dKE == 0.5 * m * v_belt^2`,
/// `tangential_dissipated_j == 0.5 * m * v_belt^2`, and `|residual| <= 1e-12 J`.
#[test]
fn g0_g1_conveyor_capture_and_exact_energy_closure() {
    let m = 2.5;
    let mu = 0.4;
    let v_belt = 1.5;
    let t_stick = v_belt / (mu * G);
    let props = [MassProperties::new(m, Vec3::ZERO, Vec3::new(0.4, 0.4, 0.6)).unwrap()];
    let gravity = Gravity::new(Vec3::new(0.0, 0.0, -G)).unwrap();
    let wrenches = [Wrench::ZERO];
    let gate = CancelGate::new();
    let controls = tight_step_controls(4);

    // Pure-translation point contact (arm = 0): exact divisor and non-commensurate dt.
    for (label, dt, steps) in [
        ("exact_divisor", t_stick / 50.0, 80usize),
        ("non_commensurate", 0.005, 110usize),
    ] {
        let mut bodies = [rigid_state(
            Vec3::new(0.0, 0.0, CLEARANCE),
            UnitQuaternion::IDENTITY,
            Vec3::ZERO,
            m,
        )];
        let contact = [RigidSurfaceFrictionalContact::from_body_local(
            flat_plane_contact(1, Vec3::ZERO, mu, Vec3::ZERO),
            GeomSurfaceVelocity::ZERO,
            GeomSurfaceVelocity::linear([v_belt, 0.0, 0.0]),
        )];
        let mut total_surface_work = 0.0_f64;
        let mut total_tan_diss = 0.0_f64;
        let mut total_norm_diss = 0.0_f64;
        let mut total_kick_work = 0.0_f64;
        let mut max_step_residual = 0.0_f64;

        for step in 1..=steps {
            let v_prev = bodies[0].center_of_mass_velocity_world(props[0]).unwrap().x;
            let report = step_rigid_surface_contacts(
                &mut bodies,
                &props,
                &wrenches,
                gravity,
                &contact,
                dt,
                controls,
                |_| Ok::<(), ()>(()),
                &gate,
            )
            .unwrap();
            let v_now = bodies[0].center_of_mass_velocity_world(props[0]).unwrap();
            let t = step as f64 * dt;
            let expected_vx = (mu * G * t).min(v_belt);
            assert_close(v_now.x, expected_vx, 1e-12, label);
            assert_close(v_now.y, 0.0, 1e-13, label);
            assert_close(v_now.z, 0.0, 1e-13, label);
            if t <= t_stick - 1e-12 {
                assert_close((v_now.x - v_prev) / dt, mu * G, 1e-10, "slope == mu*g");
            } else if t >= t_stick + dt {
                assert_close(v_now.x, v_belt, 1e-12, "stuck velocity");
                assert_close(report.surface_drive_work_j, 0.0, 1e-12, "zero stick work");
            }
            max_step_residual = max_step_residual
                .max(report.total_energy_residual_j.abs())
                .max(report.receipt.energy_residual_j.abs())
                .max(report.impact.receipt.energy_residual_j.abs());
            total_surface_work += report.surface_drive_work_j;
            total_tan_diss += report.tangential_dissipated_j;
            total_norm_diss += report.normal_dissipated_j;
            total_kick_work += report.force_impulse_work_j;
        }
        let ke = bodies[0].kinetic_energy(props[0]).unwrap();
        assert!(
            max_step_residual <= 1e-12,
            "{label}: max step residual {max_step_residual:.3e} > 1e-12"
        );
        assert_close(
            total_kick_work,
            total_norm_diss,
            1e-12,
            "kick cancels normal",
        );
        assert_close(
            total_surface_work,
            m * v_belt * v_belt,
            1e-12,
            "source_j == m * v_belt^2",
        );
        assert_close(ke, 0.5 * m * v_belt * v_belt, 1e-12, "dKE == 0.5 m v^2");
        assert_close(
            total_tan_diss,
            0.5 * m * v_belt * v_belt,
            1e-12,
            "diss == 0.5 m v^2",
        );
        assert_close(
            total_surface_work - ke - total_tan_diss,
            0.0,
            1e-12,
            "cumulative energy closure",
        );
    }

    // Real 4-corner flat rigid cuboid (12 rows, rank 6 PSD) on uniform conveyor belt.
    let half_x = 0.5;
    let half_y = 0.5;
    let half_z = 0.25;
    let cuboid_props = [MassProperties::new(m, Vec3::ZERO, Vec3::new(0.6, 0.6, 1.0)).unwrap()];
    let mut cuboid = [rigid_state(
        Vec3::new(0.0, 0.0, half_z + CLEARANCE),
        UnitQuaternion::IDENTITY,
        Vec3::ZERO,
        m,
    )];
    let corners = [
        Vec3::new(half_x, half_y, -half_z),
        Vec3::new(half_x, -half_y, -half_z),
        Vec3::new(-half_x, half_y, -half_z),
        Vec3::new(-half_x, -half_y, -half_z),
    ];
    let four_contacts: Vec<RigidSurfaceFrictionalContact> = corners
        .iter()
        .enumerate()
        .map(|(i, &arm)| {
            RigidSurfaceFrictionalContact::from_body_local(
                flat_plane_contact(i as u64 + 1, arm, mu, Vec3::ZERO),
                GeomSurfaceVelocity::ZERO,
                GeomSurfaceVelocity::linear([v_belt, 0.0, 0.0]),
            )
        })
        .collect();
    let dt = t_stick / 40.0;
    let mut sum_source = 0.0;
    let mut sum_tan_diss = 0.0;
    for step in 1..=60 {
        let rep = step_rigid_surface_contacts(
            &mut cuboid,
            &cuboid_props,
            &wrenches,
            gravity,
            &four_contacts,
            dt,
            controls,
            |_| Ok::<(), ()>(()),
            &gate,
        )
        .unwrap();
        assert!(matches!(
            rep.impact.report.contact.determinacy,
            FrictionalContactDeterminacy::UniqueVelocity(_)
        ));
        assert_close(rep.receipt.energy_residual_j, 0.0, 1e-12, "4-corner res");
        let v = cuboid[0]
            .center_of_mass_velocity_world(cuboid_props[0])
            .unwrap();
        let expected_vx = (mu * G * (step as f64 * dt)).min(v_belt);
        assert_close(v.x, expected_vx, 1e-11, "4-corner v_x");
        assert_close(v.y, 0.0, 1e-11, "4-corner v_y");
        assert_close(v.z, 0.0, 1e-11, "4-corner v_z");
        let omega = cuboid_props[0]
            .angular_velocity_body_checked(cuboid[0].angular_momentum_body())
            .unwrap();
        assert_close(omega.x, 0.0, 1e-11, "4-corner no roll");
        assert_close(omega.y, 0.0, 1e-11, "4-corner no pitch");
        assert_close(omega.z, 0.0, 1e-11, "4-corner no yaw");
        sum_source += rep.surface_drive_work_j;
        sum_tan_diss += rep.tangential_dissipated_j;
    }
    let ke = cuboid[0].kinetic_energy(cuboid_props[0]).unwrap();
    assert_close(sum_source, m * v_belt * v_belt, 1e-11, "4-corner source");
    assert_close(ke, 0.5 * m * v_belt * v_belt, 1e-11, "4-corner dKE");
    assert_close(
        sum_tan_diss,
        0.5 * m * v_belt * v_belt,
        1e-11,
        "4-corner diss",
    );
}

/// G3 Galilean invariance:
/// 1. Stationary box on belt with `surfacevel = -v_belt`
/// 2. Box starting at `-v_belt` on stationary floor shifted by `+v_belt`
/// 3. Stationary box on translating `PrescribedPlane` moving at `+v_belt` with zero `surfacevel`.
#[test]
fn g3_galilean_invariance_matches_moving_box_and_translating_plane() {
    let m = 1.8;
    let mu = 0.35;
    let v_belt = Vec3::new(1.2, -0.5, 0.0);
    let props = [MassProperties::new(m, Vec3::ZERO, Vec3::new(0.3, 0.3, 0.3)).unwrap()];
    let gravity = Gravity::new(Vec3::new(0.0, 0.0, -G)).unwrap();
    let wrenches = [Wrench::ZERO];
    let gate = CancelGate::new();
    let controls = tight_step_controls(1);
    let dt = 0.01;
    let steps = 45;

    let mut b_surface = [rigid_state(
        Vec3::new(0.0, 0.0, CLEARANCE),
        UnitQuaternion::IDENTITY,
        Vec3::ZERO,
        m,
    )];
    let mut b_shifted = [rigid_state(
        Vec3::new(0.0, 0.0, CLEARANCE),
        UnitQuaternion::IDENTITY,
        v_belt.scale(-1.0),
        m,
    )];
    let mut b_plane = [rigid_state(
        Vec3::new(0.0, 0.0, CLEARANCE),
        UnitQuaternion::IDENTITY,
        Vec3::ZERO,
        m,
    )];

    let c_surface = [RigidSurfaceFrictionalContact::from_contact_frame(
        flat_plane_contact(1, Vec3::ZERO, mu, Vec3::ZERO),
        [-v_belt.x, -v_belt.y, 0.0],
    )];
    let c_shifted = [flat_plane_contact(1, Vec3::ZERO, mu, Vec3::ZERO)];
    let c_plane = [flat_plane_contact(1, Vec3::ZERO, mu, v_belt)];

    for step in 1..=steps {
        let rs = step_rigid_surface_contacts(
            &mut b_surface,
            &props,
            &wrenches,
            gravity,
            &c_surface,
            dt,
            controls,
            |_| Ok::<(), ()>(()),
            &gate,
        )
        .unwrap();
        let rf = step_rigid_frictional_contacts(
            &mut b_shifted,
            &props,
            &wrenches,
            gravity,
            &c_shifted,
            dt,
            controls,
            |_| Ok::<(), ()>(()),
            &gate,
        )
        .unwrap();
        let rp = step_rigid_frictional_contacts(
            &mut b_plane,
            &props,
            &wrenches,
            gravity,
            &c_plane,
            dt,
            controls,
            |_| Ok::<(), ()>(()),
            &gate,
        )
        .unwrap();

        let t = step as f64 * dt;
        let vs = b_surface[0]
            .center_of_mass_velocity_world(props[0])
            .unwrap();
        let vf = b_shifted[0]
            .center_of_mass_velocity_world(props[0])
            .unwrap()
            .add(v_belt);
        let vp = b_plane[0].center_of_mass_velocity_world(props[0]).unwrap();

        assert_close(vs.x, vf.x, 1e-12, "vx vs shifted");
        assert_close(vs.y, vf.y, 1e-12, "vy vs shifted");
        assert_close(vs.x, vp.x, 1e-12, "vx vs plane");
        assert_close(vs.y, vp.y, 1e-12, "vy vs plane");

        let xs = b_surface[0].pose().position_world();
        let xf = b_shifted[0].pose().position_world().add(v_belt.scale(t));
        let xp = b_plane[0].pose().position_world();
        assert_close(xs.x, xf.x, 1e-12, "x vs shifted");
        assert_close(xs.y, xf.y, 1e-12, "y vs shifted");
        assert_close(xs.x, xp.x, 1e-12, "x vs plane");
        assert_close(xs.y, xp.y, 1e-12, "y vs plane");

        // External surface-drive work equals translating plane support work!
        assert_close(
            rs.surface_drive_work_j,
            rp.impact.support_work_j,
            1e-12,
            "surface_drive == plane support_work",
        );
        // Slip dissipation is invariant across all three frames!
        assert_close(
            rs.impact.report.contact.dissipated_energy,
            rf.impact.contact.dissipated_energy,
            1e-12,
            "diss vs shifted",
        );
        assert_close(
            rs.impact.report.contact.dissipated_energy,
            rp.impact.contact.dissipated_energy,
            1e-12,
            "diss vs plane",
        );
    }
}

/// Powered cylindrical roller (`omega_w x (p_con - roller_center)`) and spinning
/// turntable using 6D `GeomSurfacePose`.
#[test]
fn powered_roller_and_spinning_turntable_6d_surfacevel() {
    let m = 2.0;
    let mu = 0.5;
    let props = [MassProperties::new(m, Vec3::ZERO, Vec3::new(0.4, 0.4, 0.4)).unwrap()];
    let controls = tight_step_controls(1).impact;
    let gate = CancelGate::new();

    // Roller centered at (0, 0, -0.2), radius R = 0.2 m, spinning around +y at omega = 7.5 rad/s.
    // Top rim moves at +omega * R = +1.5 m/s along +x.
    let mut roller_box = [rigid_state(
        Vec3::ZERO,
        UnitQuaternion::IDENTITY,
        Vec3::new(0.0, 0.0, -8.0),
        m,
    )];
    let roller_geom = GeomSurfacePose {
        pos_world: Vec3::new(0.0, 0.0, -0.2),
        orientation: UnitQuaternion::IDENTITY,
        velocity: GeomSurfaceVelocity::angular([0.0, 7.5, 0.0]),
    };
    let c_roller = [RigidSurfaceFrictionalContact::from_geom_pair(
        flat_plane_contact(1, Vec3::ZERO, mu, Vec3::ZERO),
        GeomSurfacePose::stationary(),
        roller_geom,
    )];
    let r_roller =
        apply_rigid_surface_impacts(&mut roller_box, &props, &c_roller, controls, &gate).unwrap();
    // p_n = 16, mu*p_n = 8 > m*1.5 = 3 => captured to v_x = +1.5 m/s in one impulse.
    let vr = roller_box[0]
        .center_of_mass_velocity_world(props[0])
        .unwrap();
    assert_close(vr.x, 1.5, 1e-12, "roller captured v_x");
    assert_close(vr.y, 0.0, 1e-13, "roller captured v_y");
    assert_close(
        r_roller.surface_drive_work_j,
        m * 1.5 * 1.5,
        1e-12,
        "roller source",
    );
    assert_close(
        r_roller.receipt.energy_residual_j,
        0.0,
        1e-12,
        "roller residual",
    );

    // Spinning turntable centered at origin, omega = [0, 0, 3.0] rad/s, box at (0.4, 0.3, 0).
    // Rim velocity at contact = [0, 0, 3] x [0.4, 0.3, 0] = [-0.9, +1.2, 0] m/s.
    let mut table_box = [rigid_state(
        Vec3::new(0.4, 0.3, 0.0),
        UnitQuaternion::IDENTITY,
        Vec3::new(0.0, 0.0, -8.0),
        m,
    )];
    let c_table = [RigidSurfaceFrictionalContact::from_body_local(
        flat_plane_contact(1, Vec3::ZERO, mu, Vec3::ZERO),
        GeomSurfaceVelocity::ZERO,
        GeomSurfaceVelocity::angular([0.0, 0.0, 3.0]),
    )];
    let r_table =
        apply_rigid_surface_impacts(&mut table_box, &props, &c_table, controls, &gate).unwrap();
    let vt = table_box[0]
        .center_of_mass_velocity_world(props[0])
        .unwrap();
    assert_close(vt.x, -0.9, 1e-12, "turntable v_x");
    assert_close(vt.y, 1.2, 1e-12, "turntable v_y");
    assert_close(
        r_table.surface_velocities_tangent[0][2],
        -3.0,
        1e-14,
        "turntable omega_spin = -omega_a",
    );
    let v_rim_sq = 0.9 * 0.9 + 1.2 * 1.2;
    assert_close(
        r_table.surface_drive_work_j,
        m * v_rim_sq,
        1e-12,
        "table source",
    );
    assert_close(
        r_table.receipt.energy_residual_j,
        0.0,
        1e-12,
        "table residual",
    );
}

/// Tracked-tread climb on an inclined ramp (`alpha = 20 deg`):
/// - When `mu = 0.5 > tan(20 deg) ~= 0.3640`, body propels itself uphill at
///   `g * (mu * cos(alpha) - sin(alpha))` and sticks climbing at steady `v_up == v_tread`
///   with steady surface power `m * g * sin(alpha) * v_tread`.
/// - When `mu = 0.2 < tan(20 deg)`, body slides downhill at `g * (mu * cos(alpha) - sin(alpha))`.
#[test]
fn tracked_tread_climbs_when_traction_exceeds_grade_and_slips_otherwise() {
    let alpha = 20.0_f64.to_radians();
    let (sin_a, cos_a) = alpha.sin_cos();
    let uphill = Vec3::new(cos_a, 0.0, sin_a);
    let normal = Vec3::new(-sin_a, 0.0, cos_a);
    // Rotate body by -alpha around +y so body +x aligns with uphill and body +z with normal.
    let q_ramp = UnitQuaternion::new((-0.5 * alpha).cos(), 0.0, (-0.5 * alpha).sin(), 0.0).unwrap();
    let body_x = q_ramp.rotate_body_to_world(Vec3::new(1.0, 0.0, 0.0));
    let body_z = q_ramp.rotate_body_to_world(Vec3::new(0.0, 0.0, 1.0));
    assert_close(body_x.dot(uphill), 1.0, 1e-14, "body +x == uphill");
    assert_close(body_z.dot(normal), 1.0, 1e-14, "body +z == normal");

    let m = 3.0;
    let v_tread = 0.8;
    let props = [MassProperties::new(m, Vec3::ZERO, Vec3::new(0.5, 0.5, 0.5)).unwrap()];
    let gravity = Gravity::new(Vec3::new(0.0, 0.0, -G)).unwrap();
    let wrenches = [Wrench::ZERO];
    let gate = CancelGate::new();
    let controls = tight_step_controls(1);
    let dt = 0.01;

    let make_ramp_contact = |mu: f64| {
        [RigidSurfaceFrictionalContact::from_body_local(
            RigidFrictionalContact {
                id: 1,
                point: RigidImpactPoint {
                    body: 0,
                    arm_body: Vec3::ZERO,
                },
                other: RigidImpactCounterpart::PrescribedPlane {
                    point_world: Vec3::ZERO,
                    velocity_world: Vec3::ZERO,
                },
                normal_world: normal,
                tangent_world: uphill,
                activation_tolerance_m: 1e-6,
                friction_coefficient: mu,
                normal_law: NormalVelocityLaw::NewtonRestitution { coefficient: 0.0 },
            },
            GeomSurfaceVelocity::linear([-v_tread, 0.0, 0.0]),
            GeomSurfaceVelocity::ZERO,
        )]
    };

    // Climbing case: mu = 0.5 > tan(20 deg).
    let mu_climb = 0.5;
    let a_climb = G * (mu_climb * cos_a - sin_a);
    assert!(a_climb > 0.0);
    let mut climber = [rigid_state(normal.scale(CLEARANCE), q_ramp, Vec3::ZERO, m)];
    let c_climb = make_ramp_contact(mu_climb);
    let mut last_source = 0.0;
    for step in 1..=100 {
        let rep = step_rigid_surface_contacts(
            &mut climber,
            &props,
            &wrenches,
            gravity,
            &c_climb,
            dt,
            controls,
            |_| Ok::<(), ()>(()),
            &gate,
        )
        .unwrap();
        assert_close(rep.receipt.energy_residual_j, 0.0, 1e-12, "climb residual");
        let v_up = climber[0]
            .center_of_mass_velocity_world(props[0])
            .unwrap()
            .dot(uphill);
        let expected = (a_climb * (step as f64 * dt)).min(v_tread);
        assert_close(v_up, expected, 1e-11, "climber v_up");
        last_source = rep.surface_drive_work_j;
    }
    assert!(climber[0].pose().position_world().z > 0.1, "climbed uphill");
    assert_close(
        last_source / dt,
        m * G * sin_a * v_tread,
        1e-11,
        "steady climbing power == m g sin(alpha) v_tread",
    );

    // Slipping-backward case: mu = 0.2 < tan(20 deg).
    let mu_slip = 0.2;
    let a_slip = G * (mu_slip * cos_a - sin_a);
    assert!(a_slip < 0.0);
    let mut slider = [rigid_state(normal.scale(CLEARANCE), q_ramp, Vec3::ZERO, m)];
    let c_slip = make_ramp_contact(mu_slip);
    for step in 1..=40 {
        let rep = step_rigid_surface_contacts(
            &mut slider,
            &props,
            &wrenches,
            gravity,
            &c_slip,
            dt,
            controls,
            |_| Ok::<(), ()>(()),
            &gate,
        )
        .unwrap();
        assert_close(rep.receipt.energy_residual_j, 0.0, 1e-12, "slip residual");
        let v_up = slider[0]
            .center_of_mass_velocity_world(props[0])
            .unwrap()
            .dot(uphill);
        assert_close(v_up, a_slip * (step as f64 * dt), 1e-11, "slider v_up");
    }
    assert!(slider[0].pose().position_world().z < -0.02, "slid downhill");
}

/// Articulated free-floating body landing on a conveyor belt and a spinning
/// turntable through `resolve_articulated_surface_frictional_contacts`
/// (reusing `EventWorkspace::apply_with_source_work`).
#[test]
fn articulated_conveyor_and_turntable_energy_balance() {
    let m = 2.0;
    let inertia = SpatialInertia::new(
        m,
        GaVec3::default(),
        Mat3 {
            m: [0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5],
        },
    )
    .unwrap();
    let model = ArticulatedModel::new(vec![Link::new(
        "box",
        None,
        Se3::identity(),
        JointModel::FIXED,
        inertia,
    )])
    .unwrap();
    let cfg = tight_contact_config();

    // Conveyor belt (+1.5 m/s along +x), single inelastic capture (v_z = -6 m/s, mu = 0.5).
    let sys = [ArticulatedContactSystem {
        model: &model,
        base: FreeFloatingBaseState::new(
            Se3::from_parts(So3::identity(), GaVec3::new(0.0, 0.0, 0.0)).unwrap(),
            Twist::new(GaVec3::default(), GaVec3::new(0.0, 0.0, -6.0)),
        ),
        joint_position: &[],
        joint_velocity: &[],
    }];
    let base_contact = ArticulatedFrictionalContact {
        id: 1,
        point: LinkContactPoint {
            system_index: 0,
            link_index: 0,
            point_body: GaVec3::default(),
        },
        other: ContactCounterpart::PrescribedPlane {
            point_world: GaVec3::default(),
            velocity_world: GaVec3::default(),
        },
        normal_world: GaVec3::new(0.0, 0.0, 1.0),
        tangent_world: GaVec3::new(1.0, 0.0, 0.0),
        activation_tolerance: 1e-8,
        friction_coefficient: 0.5,
        normal_law: NormalVelocityLaw::NewtonRestitution { coefficient: 0.0 },
    };
    let belt_contact = [ArticulatedSurfaceFrictionalContact::from_link_local(
        base_contact,
        GeomSurfaceVelocity::ZERO,
        GeomSurfaceVelocity::linear([1.5, 0.0, 0.0]),
    )];
    let out = resolve_articulated_surface_frictional_contacts(&sys, &belt_contact, cfg, || false)
        .unwrap();
    assert_close(
        out.result.relative_velocities_after[0][0],
        0.0,
        1e-12,
        "v_n",
    );
    assert_close(
        out.result.relative_velocities_after[0][1],
        1.5,
        1e-12,
        "v_x",
    );
    assert_close(out.surface_drive_work_j, m * 1.5 * 1.5, 1e-12, "art source");
    assert_close(
        out.tangential_dissipated_j,
        0.5 * m * 1.5 * 1.5,
        1e-12,
        "art tan diss",
    );
    assert_close(
        out.result.energy_balance_residual,
        0.0,
        1e-12,
        "art apply_with_source_work residual",
    );
    assert_close(
        out.receipt.energy_residual_j,
        0.0,
        1e-12,
        "art receipt residual",
    );

    // Spinning turntable centered at origin, omega = [0, 0, 2.5] rad/s, body at (0.4, 0.0, 0.0).
    // Rim velocity = [0, 0, 2.5] x [0.4, 0, 0] = [0.0, +1.0, 0.0] m/s.
    let table_sys = [ArticulatedContactSystem {
        model: &model,
        base: FreeFloatingBaseState::new(
            Se3::from_parts(So3::identity(), GaVec3::new(0.4, 0.0, 0.0)).unwrap(),
            Twist::new(GaVec3::default(), GaVec3::new(0.0, 0.0, -6.0)),
        ),
        joint_position: &[],
        joint_velocity: &[],
    }];
    let table_contact = [ArticulatedSurfaceFrictionalContact::from_link_local(
        base_contact,
        GeomSurfaceVelocity::ZERO,
        GeomSurfaceVelocity::angular([0.0, 0.0, 2.5]),
    )];
    let table_out =
        resolve_articulated_surface_frictional_contacts(&table_sys, &table_contact, cfg, || false)
            .unwrap();
    assert_close(
        table_out.result.relative_velocities_after[0][1],
        0.0,
        1e-12,
        "tbl v_x",
    );
    assert_close(
        table_out.result.relative_velocities_after[0][2],
        1.0,
        1e-12,
        "tbl v_y",
    );
    assert_close(
        table_out.surface_velocities_tangent[0][2],
        -2.5,
        1e-14,
        "tbl omega_spin",
    );
    assert_close(
        table_out.surface_drive_work_j,
        m * 1.0 * 1.0,
        1e-12,
        "tbl source",
    );
    assert_close(
        table_out.result.energy_balance_residual,
        0.0,
        1e-12,
        "tbl apply_with_source_work residual",
    );

    // Non-finite articulated GeomPair rejected cleanly.
    let bad = [ArticulatedSurfaceFrictionalContact {
        contact: base_contact,
        surface_velocity: ArticulatedSurfaceVelocitySource::GeomPair {
            point_pos_world: GaVec3::default(),
            point_rot_world_from_local: So3::identity(),
            point_velocity: GeomSurfaceVelocity::ZERO,
            other_pos_world: GaVec3::default(),
            other_rot_world_from_local: So3::identity(),
            other_velocity: GeomSurfaceVelocity::angular([0.0, 0.0, f64::NAN]),
        },
    }];
    assert!(matches!(
        resolve_articulated_surface_frictional_contacts(&sys, &bad, cfg, || false),
        Err(ArticulatedContactError::FrictionLaw(_))
    ));
}

/// Non-finite surface velocities in ContactFrame, BodyLocal, and GeomPair refuse
/// cleanly and leave `bodies` bit-identically untouched.
#[test]
fn rejects_non_finite_rigid_surface_velocity_without_mutating_state() {
    let m = 2.0;
    let props = [MassProperties::new(m, Vec3::ZERO, Vec3::new(0.4, 0.4, 0.4)).unwrap()];
    let initial = rigid_state(
        Vec3::new(0.1, -0.2, CLEARANCE),
        UnitQuaternion::IDENTITY,
        Vec3::new(0.3, 0.0, -1.0),
        m,
    );
    let base = flat_plane_contact(1, Vec3::ZERO, 0.4, Vec3::ZERO);
    let controls = tight_step_controls(1);
    let gate = CancelGate::new();

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let sources = [
            SurfaceVelocitySource::ContactFrame([bad, 0.0, 0.0]),
            SurfaceVelocitySource::ContactFrame([0.0, bad, 0.0]),
            SurfaceVelocitySource::ContactFrame([0.0, 0.0, bad]),
            SurfaceVelocitySource::BodyLocal {
                point: GeomSurfaceVelocity::linear([0.0, bad, 0.0]),
                other: GeomSurfaceVelocity::ZERO,
            },
            SurfaceVelocitySource::BodyLocal {
                point: GeomSurfaceVelocity::ZERO,
                other: GeomSurfaceVelocity::angular([0.0, 0.0, bad]),
            },
            SurfaceVelocitySource::GeomPair {
                point_geom: GeomSurfacePose::stationary(),
                other_geom: GeomSurfacePose {
                    pos_world: Vec3::new(bad, 0.0, 0.0),
                    orientation: UnitQuaternion::IDENTITY,
                    velocity: GeomSurfaceVelocity::linear([1.0, 0.0, 0.0]),
                },
            },
        ];
        for src in sources {
            let mut bodies = [initial];
            let contacts = [RigidSurfaceFrictionalContact {
                contact: base,
                surface_velocity: src,
            }];
            let err =
                apply_rigid_surface_impacts(&mut bodies, &props, &contacts, controls.impact, &gate)
                    .unwrap_err();
            assert!(matches!(err, RigidFrictionalImpactError::Contact(_)));
            assert_eq!(
                bodies[0].pose().position_world(),
                initial.pose().position_world()
            );
            assert_eq!(
                bodies[0].linear_momentum_world(),
                initial.linear_momentum_world()
            );
            assert_eq!(
                bodies[0].angular_momentum_body(),
                initial.angular_momentum_body()
            );

            let mut step_bodies = [initial];
            let step_err = step_rigid_surface_contacts(
                &mut step_bodies,
                &props,
                &[Wrench::ZERO],
                Gravity::new(Vec3::new(0.0, 0.0, -G)).unwrap(),
                &contacts,
                0.01,
                controls,
                |_| Ok::<(), ()>(()),
                &gate,
            );
            assert!(step_err.is_err());
            assert_eq!(
                step_bodies[0].linear_momentum_world(),
                initial.linear_momentum_world()
            );
        }
    }
}
