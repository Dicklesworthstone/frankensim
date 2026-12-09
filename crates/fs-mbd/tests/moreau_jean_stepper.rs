//! Gauntlet G0/G1/G2/G4/G5 integration tests for the persistent Moreau--Jean
//! Signorini--Coulomb contact stepper ([`fs_mbd::moreau_jean`]):
//! - G2: 12 mm vertical wheel threshold climb (`R = 0.08 m`, 1,000 steps, 0 witness refusals)
//! - G2: Heel-to-toe 4-corner foot roll (heel -> flat 4-corner PSD -> toe push-off)
//! - G1: Exact Coulomb sliding arrest time `v_0 / (mu * g)` on flat & inclined planes +
//!       zero viscous creep on static incline `tan(alpha) < mu`
//! - G0: `SplitImpulse` strictly separated from velocity restitution (zero bounce energy injection)
//! - G0: Mecanum `45°` & omni `90°` roller exact-zero free-slip axis (`mu = [0.8, 0.0]`)
//! - G0: 32-contact steady stance warmstart zero-iter exit & poisoned warmstart rejection
//! - G0: Articulated Moreau--Jean bridge (`articulated_contacts::step::persistent`)
//! - G4/G5: Retry purity (bit-exact repeated step) & `Cx` cancellation drain.

#![forbid(unsafe_code)]

use core::convert::Infallible;
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_contact::frictional_multicontact::FrictionalContactWorkspace;
use fs_contact::frictional_multicontact::warmstart::{WarmstartDisposition, WarmstartState};
use fs_contact::manifold_cache::{ContactManifoldCache, FrictionBound, ManifoldKey};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ga::{Mat3, Quat, Se3, So3, Vec3 as GaVec3, Wrench as GaWrench};
use fs_mbd::articulated::{
    ArticulatedModel, ArticulatedWorkspace, BaseState, JointModel, Link, SpatialInertia,
};
use fs_mbd::articulated_contacts::step::persistent::{
    PersistentArticulatedContact, step_articulated_moreau_jean,
};
use fs_mbd::moreau_jean::{
    MoreauJeanConfig, MoreauJeanError, PenetrationStabilization, PersistentRigidContact,
    RigidCounterpart, step_rigid_moreau_jean, step_rigid_moreau_jean_cx,
};
use fs_mbd::{Gravity, MassProperties, Pose, RigidBodyState, UnitQuaternion, Vec3, Wrench};

const G: f64 = 9.80665;

fn body_state(pos: Vec3, ori: UnitQuaternion, vel: Vec3, mass: f64) -> RigidBodyState {
    RigidBodyState::new(Pose::new(pos, ori).unwrap(), vel.scale(mass), Vec3::ZERO).unwrap()
}

fn vec_norm(v: Vec3) -> f64 {
    v.x.hypot(v.y).hypot(v.z)
}

/// G2: Rigid wheel (`R = 0.08 m`) driven at constant torque rolls smoothly across
/// a sharp 12 mm vertical curb/threshold over 1,000 steps with **zero
/// witness-migration refusals**, continuous contact impulses, exact rolling
/// kinematics, and clean first-law closure.
#[test]
fn g2_12mm_vertical_wheel_threshold_climb_1000_steps() {
    let radius = 0.08;
    let h_curb = 0.012;
    let x_curb = 0.06;
    let mass = 1.5;
    let ix = 0.25 * mass * radius * radius;
    let iy = 0.5 * mass * radius * radius;
    let props = [MassProperties::new(mass, Vec3::ZERO, Vec3::new(ix, iy, ix)).unwrap()];
    let gravity = Gravity::new(Vec3::new(0.0, 0.0, -G)).unwrap();
    let tau_drive = 0.85; // > m*g*R*sin(31.79 deg) = 0.620 N m
    let mu = 0.90;
    let dt = 0.001;
    let act_tol = 2.0e-4;

    let mut cfg = MoreauJeanConfig::for_contact_budget(4);
    cfg.stabilization = PenetrationStabilization::SplitImpulse {
        erp: 0.25,
        slop_m: 1.0e-5,
        max_correction_mps: 2.0,
        max_penetration_m: 0.01,
    };

    let mut bodies = vec![body_state(
        Vec3::new(0.0, 0.0, radius),
        UnitQuaternion::IDENTITY,
        Vec3::ZERO,
        mass,
    )];
    let mut cache = ContactManifoldCache::default();
    let mut warmstart = WarmstartState::new();
    let mut ws = FrictionalContactWorkspace::with_contact_capacity(4).unwrap();

    let mut floor_steps = 0usize;
    let mut curb_steps = 0usize;
    let mut upper_steps = 0usize;
    let mut dual_steps = 0usize;
    let mut total_migrated = 0usize;
    let mut max_pn = 0.0_f64;
    let mut max_pen = 0.0_f64;

    for step in 0..1000usize {
        let wrenches = [Wrench::from_world_force_body_torque(
            Vec3::ZERO,
            Vec3::new(0.0, tau_drive, 0.0),
        )];
        let out = step_rigid_moreau_jean(
            &bodies,
            &props,
            &wrenches,
            gravity,
            dt,
            cfg,
            &cache,
            &warmstart,
            &mut ws,
            |poses| {
                let p = poses[0];
                let c = p.position_world();
                let ori = p.orientation();
                let mut list = Vec::new();
                // Feature 0: lower floor z = 0 (x < x_curb).
                if c.x < x_curb {
                    let gap = c.z - radius;
                    if gap <= act_tol {
                        let arm_w = Vec3::new(0.0, 0.0, -radius);
                        list.push(PersistentRigidContact {
                            id: 1,
                            key: ManifoldKey::new(1, 100, 0),
                            body_a: 0,
                            arm_body_a: ori.rotate_world_to_body(arm_w),
                            counterpart: RigidCounterpart::StaticEnvironment {
                                point_world: Vec3::new(c.x, 0.0, 0.0),
                                velocity_world: Vec3::ZERO,
                                surface_velocity_tangent: [0.0; 3],
                            },
                            normal_world: Vec3::new(0.0, 0.0, 1.0),
                            tangent1_world: Vec3::new(1.0, 0.0, 0.0),
                            signed_gap_m: gap,
                            activation_tolerance_m: act_tol,
                            friction: FrictionBound::Circular { mu },
                            restitution: 0.0,
                        });
                    }
                }
                // Feature 1: sharp 12 mm vertical curb edge (x_curb, h_curb).
                let dx = c.x - x_curb;
                let dz = c.z - h_curb;
                let dist = dx.hypot(dz);
                if dist > 1.0e-9 && c.x < x_curb + 1.0e-4 && dz > 0.0 {
                    let gap = dist - radius;
                    if gap <= act_tol {
                        let n = Vec3::new(dx / dist, 0.0, dz / dist);
                        let t1 = Vec3::new(n.z, 0.0, -n.x);
                        let arm_w = n.scale(-radius);
                        list.push(PersistentRigidContact {
                            id: 2,
                            key: ManifoldKey::new(1, 100, 1),
                            body_a: 0,
                            arm_body_a: ori.rotate_world_to_body(arm_w),
                            counterpart: RigidCounterpart::StaticEnvironment {
                                point_world: Vec3::new(x_curb, 0.0, h_curb),
                                velocity_world: Vec3::ZERO,
                                surface_velocity_tangent: [0.0; 3],
                            },
                            normal_world: n,
                            tangent1_world: t1,
                            signed_gap_m: gap,
                            activation_tolerance_m: act_tol,
                            friction: FrictionBound::Circular { mu },
                            restitution: 0.0,
                        });
                    }
                }
                // Feature 2: upper plateau z = h_curb (x >= x_curb).
                if c.x >= x_curb {
                    let gap = (c.z - h_curb) - radius;
                    if gap <= act_tol {
                        let arm_w = Vec3::new(0.0, 0.0, -radius);
                        list.push(PersistentRigidContact {
                            id: 3,
                            key: ManifoldKey::new(1, 100, 2),
                            body_a: 0,
                            arm_body_a: ori.rotate_world_to_body(arm_w),
                            counterpart: RigidCounterpart::StaticEnvironment {
                                point_world: Vec3::new(c.x, 0.0, h_curb),
                                velocity_world: Vec3::ZERO,
                                surface_velocity_tangent: [0.0; 3],
                            },
                            normal_world: Vec3::new(0.0, 0.0, 1.0),
                            tangent1_world: Vec3::new(1.0, 0.0, 0.0),
                            signed_gap_m: gap,
                            activation_tolerance_m: act_tol,
                            friction: FrictionBound::Circular { mu },
                            restitution: 0.0,
                        });
                    }
                }
                Ok::<_, Infallible>(list)
            },
            || false,
        )
        .unwrap_or_else(|err| panic!("wheel climb failed at step {step}: {err}"));

        let r = &out.receipt;
        assert!(r.linear_momentum_residual_ns <= 1.0e-10);
        assert!(r.energy_residual_j.abs() <= 1.0e-12);
        assert!(!r.newton_restitution_energy_anomaly);
        total_migrated += r.manifold.migrated_witness_count;
        max_pen = max_pen.max(r.max_penetration_m);
        if r.manifold.active_contacts >= 2 {
            dual_steps += 1;
        }
        for imp in &r.impulses_local {
            assert!(imp[0].is_finite() && imp[0] >= -1.0e-9);
            max_pn = max_pn.max(imp[0]);
        }
        let pos = out.bodies_after[0].pose().position_world();
        if pos.x < x_curb - 0.043 {
            floor_steps += 1;
        } else if pos.x < x_curb {
            curb_steps += 1;
        } else {
            upper_steps += 1;
        }

        bodies = out.bodies_after;
        cache = out.next_manifold_cache;
        warmstart = out.next_warmstart;
    }

    let final_pos = bodies[0].pose().position_world();
    let final_vel = bodies[0].linear_momentum_world().scale(1.0 / mass);
    let final_wy = props[0]
        .angular_velocity_body(bodies[0].angular_momentum_body())
        .y;
    assert!(
        final_pos.x > x_curb + 0.5,
        "wheel failed to roll past 12 mm curb: x={}",
        final_pos.x
    );
    assert!(
        (final_pos.z - (radius + h_curb)).abs() < 1.0e-3,
        "wheel height mismatch on plateau: z={}",
        final_pos.z
    );
    assert!((final_vel.x - radius * final_wy).abs() < 1.0e-3);
    assert!(floor_steps >= 20 && curb_steps >= 20 && upper_steps >= 200);
    assert!(dual_steps >= 1);
    assert!(
        total_migrated >= 500,
        "expected rolling migration, got {total_migrated}"
    );
    assert!(max_pn > 0.0 && max_pn < 2.0);
    assert!(max_pen < 2.0e-3);
}

/// G2: Rigid 4-corner foot sole pitches from heel-only contact -> full 4-corner
/// flat-foot PSD stance -> toe push-off with clean witness eviction & handoff.
#[test]
fn g2_heel_to_toe_four_corner_foot_roll() {
    let length = 0.24;
    let width = 0.10;
    let height = 0.04;
    let mass = 2.0;
    let ix = mass * (width * width + height * height) / 12.0;
    let iy = mass * (length * length + height * height) / 12.0;
    let iz = mass * (length * length + width * width) / 12.0;
    let props = [MassProperties::new(mass, Vec3::ZERO, Vec3::new(ix, iy, iz)).unwrap()];
    let gravity = Gravity::new(Vec3::new(0.0, 0.0, -G)).unwrap();
    let corners = [
        Vec3::new(-0.5 * length, -0.5 * width, -0.5 * height), // 0: heel L
        Vec3::new(-0.5 * length, 0.5 * width, -0.5 * height),  // 1: heel R
        Vec3::new(0.5 * length, -0.5 * width, -0.5 * height),  // 2: toe L
        Vec3::new(0.5 * length, 0.5 * width, -0.5 * height),   // 3: toe R
    ];

    let th0 = -0.18_f64; // nose pitched up -> heel touches z = 0 first
    let ori0 = UnitQuaternion::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), th0).unwrap();
    let heel_offset_z = ori0.rotate_body_to_world(corners[0]).z;
    let mut bodies = vec![body_state(
        Vec3::new(0.0, 0.0, -heel_offset_z),
        ori0,
        Vec3::ZERO,
        mass,
    )];
    let mut cache = ContactManifoldCache::default();
    let mut warmstart = WarmstartState::new();
    let mut ws = FrictionalContactWorkspace::with_contact_capacity(4).unwrap();
    let mut cfg = MoreauJeanConfig::for_contact_budget(4);
    cfg.stabilization = PenetrationStabilization::SplitImpulse {
        erp: 0.2,
        slop_m: 1.0e-5,
        max_correction_mps: 2.0,
        max_penetration_m: 0.02,
    };

    let dt = 0.002;
    let act_tol = 1.0e-4;
    let mut heel_only = 0usize;
    let mut flat_four = 0usize;
    let mut toe_only = 0usize;
    let mut total_evicted = 0usize;

    for step in 0..280usize {
        let tau_y = if step < 180 { 0.0 } else { 2.8 };
        let wrenches = [Wrench::from_world_force_body_torque(
            Vec3::ZERO,
            Vec3::new(0.0, tau_y, 0.0),
        )];
        let mut active_mask = 0u8;
        let out = step_rigid_moreau_jean(
            &bodies,
            &props,
            &wrenches,
            gravity,
            dt,
            cfg,
            &cache,
            &warmstart,
            &mut ws,
            |poses| {
                let p = poses[0];
                let mut list = Vec::with_capacity(4);
                active_mask = 0;
                for (ci, &arm) in corners.iter().enumerate() {
                    let pw = p.point_world_from_body(arm).unwrap();
                    let gap = pw.z;
                    if gap <= act_tol {
                        active_mask |= 1u8 << ci;
                    }
                    list.push(PersistentRigidContact {
                        id: 1 + ci as u64,
                        key: ManifoldKey::new(2, 200, ci as u64),
                        body_a: 0,
                        arm_body_a: arm,
                        counterpart: RigidCounterpart::StaticEnvironment {
                            point_world: Vec3::new(pw.x, pw.y, 0.0),
                            velocity_world: Vec3::ZERO,
                            surface_velocity_tangent: [0.0; 3],
                        },
                        normal_world: Vec3::new(0.0, 0.0, 1.0),
                        tangent1_world: Vec3::new(1.0, 0.0, 0.0),
                        signed_gap_m: gap,
                        activation_tolerance_m: act_tol,
                        friction: FrictionBound::Circular { mu: 0.6 },
                        restitution: 0.0,
                    });
                }
                Ok::<_, Infallible>(list)
            },
            || false,
        )
        .unwrap_or_else(|err| panic!("heel-to-toe failed at step {step}: {err}"));

        match active_mask {
            0b0011 => heel_only += 1,
            0b1111 => flat_four += 1,
            0b1100 => toe_only += 1,
            _ => {}
        }
        total_evicted += out.receipt.manifold.evicted_count;
        assert!(out.receipt.linear_momentum_residual_ns <= 1.0e-10);
        assert!(out.receipt.energy_residual_j.abs() <= 1.0e-12);

        bodies = out.bodies_after;
        cache = out.next_manifold_cache;
        warmstart = out.next_warmstart;
    }

    assert!(
        heel_only >= 15,
        "expected heel strike phase, got {heel_only}"
    );
    assert!(
        flat_four >= 50,
        "expected 4-corner stance phase, got {flat_four}"
    );
    assert!(
        toe_only >= 20,
        "expected toe push-off phase, got {toe_only}"
    );
    assert!(
        total_evicted >= 2,
        "heel corners must evict cleanly on toe lift"
    );
    // Toe is pitched down (heel lifted strictly above z = 0).
    let final_heel_z = bodies[0]
        .pose()
        .point_world_from_body(corners[0])
        .unwrap()
        .z;
    assert!(
        final_heel_z > 0.02,
        "heel should lift during toe push-off: z={final_heel_z}"
    );
}

/// G1: Exact Coulomb arrest time `v_0 / (mu * g)` on flat plane, downhill
/// incline, and **zero viscous creep** on static incline `tan(alpha) < mu`.
#[test]
fn g1_coulomb_arrest_time_flat_inclined_and_zero_creep_static_incline() {
    let mass = 2.0;
    let props = [MassProperties::new(mass, Vec3::ZERO, Vec3::new(0.2, 0.2, 0.2)).unwrap()];
    let gravity = Gravity::new(Vec3::new(0.0, 0.0, -G)).unwrap();
    let mut cfg = MoreauJeanConfig::for_contact_budget(1);
    cfg.stabilization = PenetrationStabilization::None {
        max_penetration_m: 1.0e-6,
    };
    cfg.contact.velocity_tolerance = 1.0e-12;
    cfg.contact.impulse_tolerance = 1.0e-12;
    cfg.contact.complementarity_tolerance = 1.0e-12;
    cfg.contact.energy_tolerance = 1.0e-12;
    cfg.contact.newton.absolute_tolerance = 1.0e-13;
    cfg.contact.newton.relative_tolerance = 0.0;

    // 1) Flat plane sliding block: exact arrest time v_0 / (mu * g) = 0.500 s.
    let mu_flat = 0.4;
    let t_exact = 0.5;
    let v0 = mu_flat * G * t_exact;
    let dt = 0.005;
    let mut bodies = vec![body_state(
        Vec3::ZERO,
        UnitQuaternion::IDENTITY,
        Vec3::new(v0, 0.0, 0.0),
        mass,
    )];
    let mut cache = ContactManifoldCache::default();
    let mut ws_state = WarmstartState::new();
    let mut ws = FrictionalContactWorkspace::with_contact_capacity(1).unwrap();
    let mut arrest_time = None;
    let mut total_diss = 0.0;
    let mut total_grav_kick = 0.0;

    for step in 1..=140usize {
        let out = step_rigid_moreau_jean(
            &bodies,
            &props,
            &[Wrench::ZERO],
            gravity,
            dt,
            cfg,
            &cache,
            &ws_state,
            &mut ws,
            |poses| {
                Ok::<_, Infallible>(vec![PersistentRigidContact {
                    id: 1,
                    key: ManifoldKey::new(10, 1, 0),
                    body_a: 0,
                    arm_body_a: Vec3::ZERO,
                    counterpart: RigidCounterpart::StaticEnvironment {
                        point_world: poses[0].position_world(),
                        velocity_world: Vec3::ZERO,
                        surface_velocity_tangent: [0.0; 3],
                    },
                    normal_world: Vec3::new(0.0, 0.0, 1.0),
                    tangent1_world: Vec3::new(1.0, 0.0, 0.0),
                    signed_gap_m: poses[0].position_world().z,
                    activation_tolerance_m: 1.0e-6,
                    friction: FrictionBound::Circular { mu: mu_flat },
                    restitution: 0.0,
                }])
            },
            || false,
        )
        .unwrap();
        total_diss += out.receipt.dissipated_j;
        total_grav_kick += out.receipt.gravity_kick_work_j;
        let vx = out.bodies_after[0].linear_momentum_world().x / mass;
        if arrest_time.is_none() && vx.abs() <= 1.0e-11 {
            arrest_time = Some(step as f64 * dt);
        }
        if arrest_time.is_some() {
            assert!(
                vx.abs() <= 1.0e-11,
                "unexpected motion after arrest: vx={vx}"
            );
        }
        bodies = out.bodies_after;
        cache = out.next_manifold_cache;
        ws_state = out.next_warmstart;
    }
    let t_got = arrest_time.expect("block must arrest");
    assert!((t_got - t_exact).abs() <= dt + 1.0e-12);
    let expected_ke = 0.5 * mass * v0 * v0;
    // Normal first-order gravity kick work `sum 0.5*m*(g*dt)^2` cancels normal
    // impact dissipation identically, leaving exact tangential Coulomb loss.
    let net_tangential_diss = total_diss - total_grav_kick;
    assert!(
        (net_tangential_diss - expected_ke).abs() <= 1.0e-10,
        "net_tangential_diss={net_tangential_diss} vs expected_ke={expected_ke}"
    );

    // 2) Downhill sliding on 15 deg incline (tan(15 deg) = 0.268 < mu = 0.5).
    let alpha = 15.0_f64.to_radians();
    let n_inc = Vec3::new(alpha.sin(), 0.0, alpha.cos());
    let t_down = Vec3::new(alpha.cos(), 0.0, -alpha.sin());
    let mu_inc = 0.5;
    let decel = (mu_inc * alpha.cos() - alpha.sin()) * G;
    let v0_inc = 1.0;
    let t_inc_exact = v0_inc / decel;
    let mut b_inc = vec![body_state(
        Vec3::ZERO,
        UnitQuaternion::IDENTITY,
        t_down.scale(v0_inc),
        mass,
    )];
    let mut c_inc = ContactManifoldCache::default();
    let mut w_inc = WarmstartState::new();
    let mut t_inc_got = None;
    for step in 1..=200usize {
        let out = step_rigid_moreau_jean(
            &b_inc,
            &props,
            &[Wrench::ZERO],
            gravity,
            dt,
            cfg,
            &c_inc,
            &w_inc,
            &mut ws,
            |poses| {
                let p = poses[0].position_world();
                Ok::<_, Infallible>(vec![PersistentRigidContact {
                    id: 1,
                    key: ManifoldKey::new(11, 1, 0),
                    body_a: 0,
                    arm_body_a: Vec3::ZERO,
                    counterpart: RigidCounterpart::StaticEnvironment {
                        point_world: p,
                        velocity_world: Vec3::ZERO,
                        surface_velocity_tangent: [0.0; 3],
                    },
                    normal_world: n_inc,
                    tangent1_world: t_down,
                    signed_gap_m: p.dot(n_inc),
                    activation_tolerance_m: 1.0e-6,
                    friction: FrictionBound::Circular { mu: mu_inc },
                    restitution: 0.0,
                }])
            },
            || false,
        )
        .unwrap();
        let vt = out.bodies_after[0].linear_momentum_world().dot(t_down) / mass;
        if t_inc_got.is_none() && vt.abs() <= 1.0e-11 {
            t_inc_got = Some(step as f64 * dt);
        }
        b_inc = out.bodies_after;
        c_inc = out.next_manifold_cache;
        w_inc = out.next_warmstart;
    }
    assert!((t_inc_got.expect("incline arrest") - t_inc_exact).abs() <= dt + 1.0e-12);

    // 3) Zero-creep static incline: 25 deg (tan(25 deg) = 0.4663 < mu = 0.6) for 200 steps.
    let alpha_s = 25.0_f64.to_radians();
    let n_s = Vec3::new(alpha_s.sin(), 0.0, alpha_s.cos());
    let t_s = Vec3::new(alpha_s.cos(), 0.0, -alpha_s.sin());
    let mut b_s = vec![body_state(
        Vec3::ZERO,
        UnitQuaternion::IDENTITY,
        Vec3::ZERO,
        mass,
    )];
    let mut c_s = ContactManifoldCache::default();
    let mut w_s = WarmstartState::new();
    let mut zero_iter_hits = 0usize;
    for _ in 0..200 {
        let out = step_rigid_moreau_jean(
            &b_s,
            &props,
            &[Wrench::ZERO],
            gravity,
            0.01,
            cfg,
            &c_s,
            &w_s,
            &mut ws,
            |poses| {
                let p = poses[0].position_world();
                Ok::<_, Infallible>(vec![PersistentRigidContact {
                    id: 1,
                    key: ManifoldKey::new(12, 1, 0),
                    body_a: 0,
                    arm_body_a: Vec3::ZERO,
                    counterpart: RigidCounterpart::StaticEnvironment {
                        point_world: p,
                        velocity_world: Vec3::ZERO,
                        surface_velocity_tangent: [0.0; 3],
                    },
                    normal_world: n_s,
                    tangent1_world: t_s,
                    signed_gap_m: p.dot(n_s),
                    activation_tolerance_m: 1.0e-6,
                    friction: FrictionBound::Circular { mu: 0.6 },
                    restitution: 0.0,
                }])
            },
            || false,
        )
        .unwrap();
        if out.receipt.warmstart.disposition == WarmstartDisposition::ZeroIterOptimal {
            zero_iter_hits += 1;
        }
        b_s = out.bodies_after;
        c_s = out.next_manifold_cache;
        w_s = out.next_warmstart;
    }
    assert!(vec_norm(b_s[0].pose().position_world()) <= 1.0e-12);
    assert!(vec_norm(b_s[0].linear_momentum_world()) / mass <= 1.0e-12);
    assert!(
        zero_iter_hits >= 150,
        "expected 0-iter steady stance, got {zero_iter_hits}"
    );
}

/// G0: `SplitImpulse` repairs penetration strictly in pose space without
/// injecting energy into an elastic bounce (`e = 1.0`), and rejects excessive
/// penetration atomically.
#[test]
fn g0_split_impulse_separates_stabilization_from_restitution_and_refuses_deep_gap() {
    let mass = 1.0;
    let props = [MassProperties::new(mass, Vec3::ZERO, Vec3::new(0.1, 0.1, 0.1)).unwrap()];
    let mut cfg = MoreauJeanConfig::for_contact_budget(1);
    cfg.theta = 0.0;
    cfg.stabilization = PenetrationStabilization::SplitImpulse {
        erp: 0.5,
        slop_m: 0.0,
        max_correction_mps: 5.0,
        max_penetration_m: 0.01,
    };
    let bodies = vec![body_state(
        Vec3::new(0.0, 0.0, -0.002),
        UnitQuaternion::IDENTITY,
        Vec3::new(0.0, 0.0, -2.0),
        mass,
    )];
    let mut ws = FrictionalContactWorkspace::with_contact_capacity(1).unwrap();
    let out = step_rigid_moreau_jean(
        &bodies,
        &props,
        &[Wrench::ZERO],
        Gravity::ZERO,
        0.01,
        cfg,
        &ContactManifoldCache::default(),
        &WarmstartState::new(),
        &mut ws,
        |poses| {
            Ok::<_, Infallible>(vec![PersistentRigidContact {
                id: 1,
                key: ManifoldKey::new(1, 2, 0),
                body_a: 0,
                arm_body_a: Vec3::ZERO,
                counterpart: RigidCounterpart::StaticEnvironment {
                    point_world: Vec3::ZERO,
                    velocity_world: Vec3::ZERO,
                    surface_velocity_tangent: [0.0; 3],
                },
                normal_world: Vec3::new(0.0, 0.0, 1.0),
                tangent1_world: Vec3::new(1.0, 0.0, 0.0),
                signed_gap_m: poses[0].position_world().z,
                activation_tolerance_m: 1.0e-4,
                friction: FrictionBound::Circular { mu: 0.3 },
                restitution: 1.0,
            }])
        },
        || false,
    )
    .unwrap();
    let vz_after = out.bodies_after[0].linear_momentum_world().z / mass;
    assert!((vz_after - 2.0).abs() < 1.0e-12, "vz_after={vz_after}");
    assert!(
        (out.receipt.kinetic_energy_after_j - out.receipt.kinetic_energy_before_j).abs() < 1.0e-12
    );
    assert!((out.receipt.split_impulse_position_shift_max_m - 0.001).abs() < 1.0e-12);
    assert!(!out.receipt.newton_restitution_energy_anomaly);

    // Excessive penetration refused atomically.
    let deep = vec![body_state(
        Vec3::new(0.0, 0.0, -0.05),
        UnitQuaternion::IDENTITY,
        Vec3::ZERO,
        mass,
    )];
    let err = step_rigid_moreau_jean(
        &deep,
        &props,
        &[Wrench::ZERO],
        Gravity::ZERO,
        0.01,
        cfg,
        &ContactManifoldCache::default(),
        &WarmstartState::new(),
        &mut ws,
        |poses| {
            Ok::<_, Infallible>(vec![PersistentRigidContact {
                id: 99,
                key: ManifoldKey::new(1, 2, 0),
                body_a: 0,
                arm_body_a: Vec3::ZERO,
                counterpart: RigidCounterpart::StaticEnvironment {
                    point_world: Vec3::ZERO,
                    velocity_world: Vec3::ZERO,
                    surface_velocity_tangent: [0.0; 3],
                },
                normal_world: Vec3::new(0.0, 0.0, 1.0),
                tangent1_world: Vec3::new(1.0, 0.0, 0.0),
                signed_gap_m: poses[0].position_world().z,
                activation_tolerance_m: 1.0e-4,
                friction: FrictionBound::Circular { mu: 0.3 },
                restitution: 0.0,
            }])
        },
        || false,
    )
    .unwrap_err();
    assert!(matches!(
        err,
        MoreauJeanError::ExcessivePenetration { contact_id: 99, .. }
    ));
}

/// G0: Mecanum `45°` and omni `90°` roller contacts (`mu = [0.8, 0.0]`) preserve
/// exact caller `tangent1` and produce zero lateral impulse along free axis `t2`.
#[test]
fn g0_mecanum_and_omni_anisotropic_roller_emergence() {
    let mass = 1.0;
    let props = [MassProperties::new(mass, Vec3::ZERO, Vec3::new(0.1, 0.1, 0.1)).unwrap()];
    let gravity = Gravity::new(Vec3::new(0.0, 0.0, -10.0)).unwrap();
    let cfg = MoreauJeanConfig::for_contact_budget(1);
    let mut ws = FrictionalContactWorkspace::with_contact_capacity(1).unwrap();

    for angle_deg in [45.0_f64, 90.0] {
        let th = angle_deg.to_radians();
        let t1 = Vec3::new(th.cos(), th.sin(), 0.0);
        let t2 = Vec3::new(-th.sin(), th.cos(), 0.0);
        let bodies = vec![body_state(
            Vec3::ZERO,
            UnitQuaternion::IDENTITY,
            t1.scale(0.05).add(t2.scale(2.0)),
            mass,
        )];
        let out = step_rigid_moreau_jean(
            &bodies,
            &props,
            &[Wrench::ZERO],
            gravity,
            0.01,
            cfg,
            &ContactManifoldCache::default(),
            &WarmstartState::new(),
            &mut ws,
            |_| {
                Ok::<_, Infallible>(vec![PersistentRigidContact {
                    id: 1,
                    key: ManifoldKey::new(5, 1, 0),
                    body_a: 0,
                    arm_body_a: Vec3::ZERO,
                    counterpart: RigidCounterpart::StaticEnvironment {
                        point_world: Vec3::ZERO,
                        velocity_world: Vec3::ZERO,
                        surface_velocity_tangent: [0.0; 3],
                    },
                    normal_world: Vec3::new(0.0, 0.0, 1.0),
                    tangent1_world: t1,
                    signed_gap_m: 0.0,
                    activation_tolerance_m: 1.0e-4,
                    friction: FrictionBound::Elliptic { mu: [0.8, 0.0] },
                    restitution: 0.0,
                }])
            },
            || false,
        )
        .unwrap();
        let imp = out.receipt.impulses_local[0];
        assert!((imp[0] - 0.1).abs() < 1.0e-12);
        assert!((imp[1] + 0.05).abs() < 1.0e-12); // sticks along drive axis (0.05 < 0.8*0.1)
        assert_eq!(imp[2], 0.0); // exact zero lateral friction along free roller axis!
        let v_after = out.bodies_after[0]
            .linear_momentum_world()
            .scale(1.0 / mass);
        assert!(v_after.dot(t1).abs() < 1.0e-12);
        assert!((v_after.dot(t2) - 2.0).abs() < 1.0e-12);
    }
}

/// G0/G4/G5: 32-contact steady stance zero-iter exit, poisoned warmstart
/// rejection, retry purity, and `Cx` cancellation drain.
#[test]
fn g0_g4_g5_32_contact_stance_retry_purity_and_cx_cancellation() {
    let n = 32usize;
    let mass = 1.5;
    let props = vec![MassProperties::new(mass, Vec3::ZERO, Vec3::new(0.1, 0.1, 0.1)).unwrap(); n];
    let wrenches = vec![Wrench::ZERO; n];
    let bodies: Vec<_> = (0..n)
        .map(|i| {
            body_state(
                Vec3::new(i as f64, 0.0, 0.0),
                UnitQuaternion::IDENTITY,
                Vec3::ZERO,
                mass,
            )
        })
        .collect();
    let gravity = Gravity::new(Vec3::new(0.0, 0.0, -G)).unwrap();
    let cfg = MoreauJeanConfig::for_contact_budget(n);
    let mut ws = FrictionalContactWorkspace::with_contact_capacity(n).unwrap();

    let detect = |poses: &[Pose]| {
        Ok::<_, Infallible>(
            poses
                .iter()
                .enumerate()
                .map(|(i, p)| PersistentRigidContact {
                    id: 1 + i as u64,
                    key: ManifoldKey::new(10 + i as u64, 1, 0),
                    body_a: i,
                    arm_body_a: Vec3::ZERO,
                    counterpart: RigidCounterpart::StaticEnvironment {
                        point_world: p.position_world(),
                        velocity_world: Vec3::ZERO,
                        surface_velocity_tangent: [0.0; 3],
                    },
                    normal_world: Vec3::new(0.0, 0.0, 1.0),
                    tangent1_world: Vec3::new(1.0, 0.0, 0.0),
                    signed_gap_m: p.position_world().z,
                    activation_tolerance_m: 1.0e-4,
                    friction: FrictionBound::Circular { mu: 0.4 },
                    restitution: 0.0,
                })
                .collect(),
        )
    };

    let s1 = step_rigid_moreau_jean(
        &bodies,
        &props,
        &wrenches,
        gravity,
        0.01,
        cfg,
        &ContactManifoldCache::default(),
        &WarmstartState::new(),
        &mut ws,
        detect,
        || false,
    )
    .unwrap();
    assert_eq!(s1.receipt.island_count, n);

    // Undisturbed second step hits ZeroIterOptimal with skipped factorization across all 32 islands.
    let saved_cache = s1.next_manifold_cache.clone();
    let saved_ws = s1.next_warmstart.clone();
    let pool = ArenaPool::new(ArenaConfig::default());
    let gate = CancelGate::new();
    let (s2, s2_retry) = pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 1,
                kernel_id: 14,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        let a = step_rigid_moreau_jean_cx(
            &s1.bodies_after,
            &props,
            &wrenches,
            gravity,
            0.01,
            cfg,
            &saved_cache,
            &saved_ws,
            &mut ws,
            detect,
            &cx,
        )
        .unwrap();
        let b = step_rigid_moreau_jean_cx(
            &s1.bodies_after,
            &props,
            &wrenches,
            gravity,
            0.01,
            cfg,
            &saved_cache,
            &saved_ws,
            &mut ws,
            detect,
            &cx,
        )
        .unwrap();
        (a, b)
    });
    assert_eq!(
        s2.receipt.warmstart.disposition,
        WarmstartDisposition::ZeroIterOptimal
    );
    assert_eq!(s2.receipt.warmstart.newton_iterations, 0);
    assert!(s2.receipt.warmstart.skipped_factorization);
    // Strict retry purity: bit-identical output and unmodified inputs.
    assert_eq!(saved_cache, s1.next_manifold_cache);
    assert_eq!(saved_ws, s1.next_warmstart);
    assert_eq!(s2, s2_retry);

    // Poisoned explicit warmstart (empty cache so explicit warmstart is evaluated) rejected safely.
    let mut poison = WarmstartState::new();
    for i in 0..n {
        poison.insert(1 + i as u64, [1.0e5, 3.0e4, 0.0]);
    }
    let s_poison = step_rigid_moreau_jean(
        &s1.bodies_after,
        &props,
        &wrenches,
        gravity,
        0.01,
        cfg,
        &ContactManifoldCache::default(),
        &poison,
        &mut ws,
        detect,
        || false,
    )
    .unwrap();
    assert_eq!(
        s_poison.receipt.warmstart.disposition,
        WarmstartDisposition::RejectedWorseThanCold
    );
    for (a, b) in s_poison.bodies_after.iter().zip(&s1.bodies_after) {
        assert!(vec_norm(a.pose().position_world().sub(b.pose().position_world())) <= 1.0e-12);
        assert!(vec_norm(a.linear_momentum_world().sub(b.linear_momentum_world())) <= 1.0e-12);
    }

    // Cooperative Cx cancellation drains cleanly with Err(Cancelled).
    gate.request();
    let cancelled_err = pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 1,
                kernel_id: 14,
                tile: 0,
                iteration: 1,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        step_rigid_moreau_jean_cx(
            &bodies,
            &props,
            &wrenches,
            gravity,
            0.01,
            cfg,
            &saved_cache,
            &saved_ws,
            &mut ws,
            detect,
            &cx,
        )
    });
    assert!(matches!(cancelled_err, Err(MoreauJeanError::Cancelled)));
}

/// G0: Articulated Moreau--Jean bridge (`articulated_contacts::step::persistent`)
/// stops a 1-link swinging arm cleanly on a floor with witness persistence and
/// bit-exact retry purity.
#[test]
fn g0_articulated_moreau_jean_floor_contact_and_retry_purity() {
    let inertia = SpatialInertia::new(
        1.2,
        GaVec3::new(0.25, 0.0, 0.0),
        Mat3 {
            m: [0.02, 0.0, 0.0, 0.0, 0.06, 0.0, 0.0, 0.0, 0.06],
        },
    )
    .unwrap();
    let id_pose = Se3::from_parts(
        So3::try_from_quat(Quat {
            w: 1.0,
            x: 0.0,
            y: 0.0,
            z: 0.0,
        })
        .unwrap(),
        GaVec3::new(0.0, 0.0, 0.0),
    )
    .unwrap();
    let link = Link::new(
        "arm".to_owned(),
        None,
        id_pose,
        JointModel::revolute(GaVec3::new(0.0, 1.0, 0.0), None).unwrap(),
        inertia,
    );
    let model = ArticulatedModel::new(vec![link]).unwrap();
    let base = BaseState::stationary(id_pose);
    let tip_local = GaVec3::new(0.5, 0.0, 0.0);
    let floor_z = -0.05;

    let mut q = vec![0.0_f64];
    let mut qd = vec![0.0_f64];
    let mut cache = ContactManifoldCache::default();
    let mut warm = WarmstartState::new();
    let mut art_ws = ArticulatedWorkspace::new(&model);
    let mut c_ws = FrictionalContactWorkspace::with_contact_capacity(1).unwrap();
    let cfg = MoreauJeanConfig::for_contact_budget(1);
    let ext = [GaWrench::default()];
    let g_world = GaVec3::new(0.0, 0.0, -G);

    let mut saw_contact = false;
    for _ in 0..80 {
        let out = step_articulated_moreau_jean(
            &model,
            base,
            &q,
            &qd,
            &[0.0],
            &ext,
            g_world,
            0.005,
            cfg,
            &cache,
            &warm,
            &mut art_ws,
            &mut c_ws,
            |poses| {
                let tip_w = poses[0].transform_point(tip_local).unwrap();
                let gap = tip_w.z - floor_z;
                Ok::<_, Infallible>(vec![PersistentArticulatedContact {
                    id: 1,
                    key: ManifoldKey::new(7, 1, 0),
                    link_a: 0,
                    point_link_a: tip_local,
                    link_b: None,
                    env_point_world: GaVec3::new(tip_w.x, tip_w.y, floor_z),
                    env_velocity_world: GaVec3::new(0.0, 0.0, 0.0),
                    surface_velocity_tangent: [0.0; 3],
                    normal_world: GaVec3::new(0.0, 0.0, 1.0),
                    tangent1_world: GaVec3::new(1.0, 0.0, 0.0),
                    signed_gap_m: gap,
                    activation_tolerance_m: 1.0e-4,
                    friction: FrictionBound::Circular { mu: 0.5 },
                    restitution: 0.0,
                }])
            },
            || false,
        )
        .unwrap();
        if out.receipt.manifold.active_contacts > 0 {
            saw_contact = true;
        }
        q = out.q_after;
        qd = out.qd_after;
        cache = out.next_manifold_cache;
        warm = out.next_warmstart;
    }
    assert!(saw_contact, "pendulum tip must reach and rest on floor");
    assert!(
        qd[0].abs() < 1.0e-3,
        "arm must settle on floor, qd={}",
        qd[0]
    );

    // Retry purity check.
    let run_a = step_articulated_moreau_jean(
        &model,
        base,
        &q,
        &qd,
        &[0.0],
        &ext,
        g_world,
        0.005,
        cfg,
        &cache,
        &warm,
        &mut art_ws,
        &mut c_ws,
        |poses| {
            let tip_w = poses[0].transform_point(tip_local).unwrap();
            Ok::<_, Infallible>(vec![PersistentArticulatedContact {
                id: 1,
                key: ManifoldKey::new(7, 1, 0),
                link_a: 0,
                point_link_a: tip_local,
                link_b: None,
                env_point_world: GaVec3::new(tip_w.x, tip_w.y, floor_z),
                env_velocity_world: GaVec3::new(0.0, 0.0, 0.0),
                surface_velocity_tangent: [0.0; 3],
                normal_world: GaVec3::new(0.0, 0.0, 1.0),
                tangent1_world: GaVec3::new(1.0, 0.0, 0.0),
                signed_gap_m: tip_w.z - floor_z,
                activation_tolerance_m: 1.0e-4,
                friction: FrictionBound::Circular { mu: 0.5 },
                restitution: 0.0,
            }])
        },
        || false,
    )
    .unwrap();
    let run_b = step_articulated_moreau_jean(
        &model,
        base,
        &q,
        &qd,
        &[0.0],
        &ext,
        g_world,
        0.005,
        cfg,
        &cache,
        &warm,
        &mut art_ws,
        &mut c_ws,
        |poses| {
            let tip_w = poses[0].transform_point(tip_local).unwrap();
            Ok::<_, Infallible>(vec![PersistentArticulatedContact {
                id: 1,
                key: ManifoldKey::new(7, 1, 0),
                link_a: 0,
                point_link_a: tip_local,
                link_b: None,
                env_point_world: GaVec3::new(tip_w.x, tip_w.y, floor_z),
                env_velocity_world: GaVec3::new(0.0, 0.0, 0.0),
                surface_velocity_tangent: [0.0; 3],
                normal_world: GaVec3::new(0.0, 0.0, 1.0),
                tangent1_world: GaVec3::new(1.0, 0.0, 0.0),
                signed_gap_m: tip_w.z - floor_z,
                activation_tolerance_m: 1.0e-4,
                friction: FrictionBound::Circular { mu: 0.5 },
                restitution: 0.0,
            }])
        },
        || false,
    )
    .unwrap();
    assert_eq!(run_a, run_b);
}

#[test]
fn moreau_jean_steps_floating_base_free_and_ball_joints_with_ground_contact() {
    let inertia = SpatialInertia::new(
        1.5,
        GaVec3::new(0.0, 0.0, 0.0),
        fs_ga::Mat3 {
            m: [0.1, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.1],
        },
    )
    .expect("inertia");
    let model = ArticulatedModel::new(vec![
        Link::new(
            "free_base",
            None,
            fs_ga::Se3::identity(),
            JointModel::free(),
            inertia,
        ),
        Link::new(
            "ball_child",
            Some(0),
            fs_ga::Se3::from_parts(fs_ga::So3::identity(), GaVec3::new(0.0, 0.0, 0.25))
                .expect("se3"),
            JointModel::ball(),
            inertia,
        ),
    ])
    .expect("free+ball model");
    assert_eq!(model.qpos_count(), 11);
    assert_eq!(model.dof_count(), 9);

    let mut q = vec![
        0.0, 0.0, 0.0005, 1.0, 0.0, 0.0, 0.0, // free root just above z=0
        1.0, 0.0, 0.0, 0.0, // ball child
    ];
    let mut qd = vec![0.3, 0.0, -0.5, 0.0, 0.2, 0.0, 0.1, -0.2, 0.3];
    let tau = vec![0.0; 9];
    let ext = vec![fs_ga::Wrench::default(); 2];
    let g = GaVec3::new(0.0, 0.0, -9.81);
    let mut art_ws = ArticulatedWorkspace::new(&model);
    let mut c_ws = FrictionalContactWorkspace::with_contact_capacity(4).expect("contact ws");
    let mut cache = ContactManifoldCache::new(Default::default()).expect("manifold cache");
    let mut warm = WarmstartState::new();
    for _ in 0..5 {
        let out = step_articulated_moreau_jean(
            &model,
            BaseState::stationary(fs_ga::Se3::identity()),
            &q,
            &qd,
            &tau,
            &ext,
            g,
            0.002,
            MoreauJeanConfig::default(),
            &cache,
            &warm,
            &mut art_ws,
            &mut c_ws,
            |poses| -> Result<Vec<PersistentArticulatedContact>, &'static str> {
                let p = poses[0].translation();
                Ok(vec![PersistentArticulatedContact {
                    id: 1,
                    key: ManifoldKey::new(0, u64::from(u32::MAX), 0),
                    link_a: 0,
                    point_link_a: GaVec3::new(0.0, 0.0, 0.0),
                    link_b: None,
                    env_point_world: GaVec3::new(p.x, p.y, 0.0),
                    env_velocity_world: GaVec3::new(0.0, 0.0, 0.0),
                    surface_velocity_tangent: [0.0; 3],
                    normal_world: GaVec3::new(0.0, 0.0, 1.0),
                    tangent1_world: GaVec3::new(1.0, 0.0, 0.0),
                    signed_gap_m: p.z,
                    activation_tolerance_m: 1.0e-3,
                    friction: FrictionBound::Circular { mu: 0.6 },
                    restitution: 0.0,
                }])
            },
            || false,
        )
        .expect("free+ball moreau-jean step");
        q = out.q_after;
        qd = out.qd_after;
        cache = out.next_manifold_cache;
        warm = out.next_warmstart;
    }
    assert_eq!(q.len(), 11);
    assert_eq!(qd.len(), 9);
    // Quaternions remain unit-norm on SO(3) after Lie integration + split-impulse!
    let n_free = q[3] * q[3] + q[4] * q[4] + q[5] * q[5] + q[6] * q[6];
    let n_ball = q[7] * q[7] + q[8] * q[8] + q[9] * q[9] + q[10] * q[10];
    assert!((n_free - 1.0).abs() <= 1.0e-12, "free quat norm²={n_free}");
    assert!((n_ball - 1.0).abs() <= 1.0e-12, "ball quat norm²={n_ball}");
    assert!(qd[2] >= -0.05 && q[2] > -0.01, "arrested at floor: z={}, vz={}", q[2], qd[2]);
}

#[test]
fn articulated_moreau_jean_validates_kinematics_honors_baumgarte_and_elliptic_drive_work() {
    let inertia = SpatialInertia::new(
        2.0,
        GaVec3::new(0.0, 0.0, 0.0),
        fs_ga::Mat3 {
            m: [0.2, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.2],
        },
    )
    .expect("inertia");
    let model = ArticulatedModel::new(vec![
        Link::new("root", None, fs_ga::Se3::identity(), JointModel::free(), inertia),
        Link::new(
            "child",
            Some(0),
            fs_ga::Se3::from_parts(fs_ga::So3::identity(), GaVec3::new(0.0, 0.0, 0.3)).unwrap(),
            JointModel::ball(),
            inertia,
        ),
    ])
    .expect("model");
    let q = vec![0.0, 0.0, -0.001, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    let qd = vec![0.2, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let tau = vec![0.0; 9];
    let ext = vec![fs_ga::Wrench::default(); 2];
    let g = GaVec3::new(0.0, 0.0, 0.0);
    let mut art_ws = ArticulatedWorkspace::new(&model);
    let mut c_ws = FrictionalContactWorkspace::with_contact_capacity(2).unwrap();
    let cache = ContactManifoldCache::new(Default::default()).unwrap();
    let warm = WarmstartState::new();
    let base_contact = PersistentArticulatedContact {
        id: 7,
        key: ManifoldKey::new(1, 2, 0),
        link_a: 0,
        point_link_a: GaVec3::new(0.0, 0.0, 0.0),
        link_b: None,
        env_point_world: GaVec3::new(0.0, 0.0, 0.0),
        env_velocity_world: GaVec3::new(0.0, 0.0, 0.0),
        surface_velocity_tangent: [0.0; 3],
        normal_world: GaVec3::new(0.0, 0.0, 1.0),
        tangent1_world: GaVec3::new(1.0, 0.0, 0.0),
        signed_gap_m: -0.002,
        activation_tolerance_m: 1.0e-3,
        friction: FrictionBound::Circular { mu: 0.4 },
        restitution: 0.0,
    };

    // 1. Non-finite articulated contact kinematics refuse cleanly.
    let bad_cases: [(&str, PersistentArticulatedContact); 5] = [
        ("point_link_a", PersistentArticulatedContact { point_link_a: GaVec3::new(f64::NAN, 0.0, 0.0), ..base_contact }),
        ("link_b_point", PersistentArticulatedContact { link_b: Some((1, GaVec3::new(0.0, f64::INFINITY, 0.0))), ..base_contact }),
        ("env_point_world", PersistentArticulatedContact { env_point_world: GaVec3::new(0.0, 0.0, f64::NEG_INFINITY), ..base_contact }),
        ("env_velocity_world", PersistentArticulatedContact { env_velocity_world: GaVec3::new(f64::NAN, 0.0, 0.0), ..base_contact }),
        ("surface_velocity_tangent", PersistentArticulatedContact { surface_velocity_tangent: [0.0, f64::NAN, 0.0], ..base_contact }),
    ];
    for (label, bad) in bad_cases {
        let res = step_articulated_moreau_jean(
            &model,
            BaseState::stationary(fs_ga::Se3::identity()),
            &q,
            &qd,
            &tau,
            &ext,
            g,
            0.002,
            MoreauJeanConfig::default(),
            &cache,
            &warm,
            &mut art_ws,
            &mut c_ws,
            |_| Ok::<_, &'static str>(vec![bad]),
            || false,
        );
        assert!(res.is_err(), "{label} must refuse non-finite vector");
    }

    // 2. Passive-capped Baumgarte stabilization raises rebound velocity relative to None.
    let mut cfg_none = MoreauJeanConfig::default();
    cfg_none.stabilization = PenetrationStabilization::None { max_penetration_m: 0.05 };
    let mut cfg_baum = MoreauJeanConfig::default();
    cfg_baum.stabilization = PenetrationStabilization::Baumgarte {
        erp: 0.4,
        slop_m: 0.0,
        max_bias_mps: 2.0,
        max_penetration_m: 0.05,
    };
    let out_none = step_articulated_moreau_jean(
        &model,
        BaseState::stationary(fs_ga::Se3::identity()),
        &q,
        &qd,
        &tau,
        &ext,
        g,
        0.002,
        cfg_none,
        &cache,
        &warm,
        &mut art_ws,
        &mut c_ws,
        |_| Ok::<_, &'static str>(vec![base_contact]),
        || false,
    )
    .expect("none stabilization");
    let out_baum = step_articulated_moreau_jean(
        &model,
        BaseState::stationary(fs_ga::Se3::identity()),
        &q,
        &qd,
        &tau,
        &ext,
        g,
        0.002,
        cfg_baum,
        &cache,
        &warm,
        &mut art_ws,
        &mut c_ws,
        |_| Ok::<_, &'static str>(vec![base_contact]),
        || false,
    )
    .expect("baumgarte stabilization");
    assert!(
        out_baum.qd_after[2] > out_none.qd_after[2] + 0.3 && out_baum.qd_after[2] <= 1.0 + 1.0e-9,
        "expected passive-capped Baumgarte target ~0.4 m/s, got baum={} none={}",
        out_baum.qd_after[2],
        out_none.qd_after[2]
    );

    // 3. Elliptic anisotropic articulated contact decomposes surface_drive_work_j cleanly.
    let sv = [0.6, -0.25, 0.0];
    let ell_contact = PersistentArticulatedContact {
        friction: FrictionBound::Elliptic { mu: [0.5, 0.2] },
        surface_velocity_tangent: sv,
        ..base_contact
    };
    let out_ell = step_articulated_moreau_jean(
        &model,
        BaseState::stationary(fs_ga::Se3::identity()),
        &q,
        &qd,
        &tau,
        &ext,
        g,
        0.002,
        cfg_none,
        &cache,
        &warm,
        &mut art_ws,
        &mut c_ws,
        |_| Ok::<_, &'static str>(vec![ell_contact]),
        || false,
    )
    .expect("elliptic surface drive");
    let imp = out_ell.receipt.impulses_local[0];
    let expected_surf_w = -(imp[1] * sv[0] + imp[2] * sv[1]);
    assert!(expected_surf_w.abs() > 1.0e-3, "impulse={imp:?}");
    assert!(
        (out_ell.receipt.surface_drive_work_j - expected_surf_w).abs() <= 1.0e-12,
        "got {}, expected {expected_surf_w}",
        out_ell.receipt.surface_drive_work_j
    );
    assert!(
        out_ell.receipt.body_relative_work_j - out_ell.receipt.surface_drive_work_j <= 1.0e-12,
        "net contact work in belt frame must be passive"
    );
}
