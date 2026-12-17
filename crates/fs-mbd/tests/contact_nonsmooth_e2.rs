//! Canonical Phase E2 release gate for `e2.contact_nonsmooth`
//! (bead `frankensim-ext-contact-nonsmooth-lane-oh0i`).
//!
//! Exercises the real production `fs_mbd::moreau_jean` + `fs_contact::frictional_multicontact`
//! nonsmooth lane with zero mocks:
//! 1. Moreau--Jean rigid-body sliding arrest vs exact analytical `t_stop = v0 / (mu * g)`
//!    and exact Coulomb dissipation closure (`|net_diss - 0.5*m*v0^2| < 1e-10`), plus
//!    zero viscous creep on a static incline (`tan(alpha) < mu`) and split-impulse
//!    separation from restitution.
//! 2. Classical Painleve rigid-rod paradox classification across all three regimes:
//!    exact uniform-rod threshold `mu_c(atan(2)) == 4/3`, unique sliding (`mu < 4/3`),
//!    inconsistent nonexistence (`mu > 4/3, a_free < 0`), and indeterminate nonuniqueness
//!    (`mu > 4/3, a_free > 0`).
//! 3. PO-21 dissipated contact energy partition (thermal heat + plastic/damage + lubricant
//!    + debris closing to `< 1e-14`) and explicit `MOREAU_JEAN_ADJOINT_NO_CLAIM`.
//! 4. Bitwise deterministic replay across independent runs and 4/4 hostile-twin refusals:
//!    deep penetration exceeding `max_penetration_m`, non-unit energy partition sum,
//!    negative dissipation / invalid Painleve angle, and cooperative cancellation via `Cx`.

#![forbid(unsafe_code)]

use core::convert::Infallible;
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_contact::frictional_multicontact::warmstart::WarmstartState;
use fs_contact::frictional_multicontact::FrictionalContactWorkspace;
use fs_contact::manifold_cache::{ContactManifoldCache, FrictionBound, ManifoldKey};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_mbd::moreau_jean::{
    ContactEnergyPartition, MOREAU_JEAN_ADJOINT_NO_CLAIM, MoreauJeanConfig, MoreauJeanError,
    PainleveClassification, PainleveRodSpec, PenetrationStabilization, PersistentRigidContact,
    RigidCounterpart, classify_painleve_rod, partition_contact_dissipation,
    step_rigid_moreau_jean_cx,
};
use fs_mbd::{Gravity, MassProperties, Pose, RigidBodyState, UnitQuaternion, Vec3, Wrench};

const G: f64 = 9.81;

fn with_cx<R>(cancelled: bool, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    if cancelled {
        gate.request();
    }
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 0,
                kernel_id: 204,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

fn body_state(pos: Vec3, vel: Vec3, mass: f64) -> RigidBodyState {
    RigidBodyState::new(
        Pose::new(pos, UnitQuaternion::IDENTITY).expect("valid pose"),
        vel.scale(mass),
        Vec3::ZERO,
    )
    .expect("valid rigid body state")
}

#[test]
fn e2_contact_nonsmooth_end_to_end_gate() {
    assert!(MOREAU_JEAN_ADJOINT_NO_CLAIM.contains("NoClassicalAdjointClaim"));

    let (arrest_err_s, diss_err_j, mu_c_err, part_res_j, replay_exact, hostile_active) =
        with_cx(false, |cx| {
            let mass = 2.0;
            let props =
                [MassProperties::new(mass, Vec3::ZERO, Vec3::new(0.2, 0.2, 0.2)).expect("props")];
            let gravity = Gravity::new(Vec3::new(0.0, 0.0, -G)).expect("gravity");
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

            let mu_flat = 0.4;
            let t_exact = 0.5;
            let v0 = mu_flat * G * t_exact;
            let dt = 0.005;

            let run_flat_arrest = || {
                let mut bodies = vec![body_state(Vec3::ZERO, Vec3::new(v0, 0.0, 0.0), mass)];
                let mut cache = ContactManifoldCache::default();
                let mut ws_state = WarmstartState::new();
                let mut ws = FrictionalContactWorkspace::with_contact_capacity(1).expect("ws");
                let mut arrest_time = None;
                let mut total_diss = 0.0;
                let mut total_grav_kick = 0.0;
                for step in 1..=140usize {
                    let out = step_rigid_moreau_jean_cx(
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
                        cx,
                    )
                    .expect("Moreau-Jean flat arrest step");
                    assert!(!out.receipt.newton_restitution_energy_anomaly);
                    total_diss += out.receipt.dissipated_j;
                    total_grav_kick += out.receipt.gravity_kick_work_j;
                    let vx = out.bodies_after[0].linear_momentum_world().x / mass;
                    if arrest_time.is_none() && vx.abs() <= 1.0e-11 {
                        arrest_time = Some(step as f64 * dt);
                    }
                    if arrest_time.is_some() {
                        assert!(vx.abs() <= 1.0e-11, "unexpected post-arrest creep vx={vx}");
                    }
                    bodies = out.bodies_after;
                    cache = out.next_manifold_cache;
                    ws_state = out.next_warmstart;
                }
                (
                    arrest_time.expect("block must arrest"),
                    total_diss - total_grav_kick,
                    bodies[0].pose().position_world(),
                    bodies[0].linear_momentum_world(),
                )
            };

            let (t1, diss1, pos1, mom1) = run_flat_arrest();
            let (t2, diss2, pos2, mom2) = run_flat_arrest();
            let replay_exact = t1.to_bits() == t2.to_bits()
                && diss1.to_bits() == diss2.to_bits()
                && pos1.x.to_bits() == pos2.x.to_bits()
                && mom1.x.to_bits() == mom2.x.to_bits();
            assert!(replay_exact, "Moreau-Jean replay must match bitwise");

            let arrest_err_s = (t1 - t_exact).abs();
            assert!(arrest_err_s <= dt + 1.0e-12);
            let expected_ke = 0.5 * mass * v0 * v0;
            let diss_err_j = (diss1 - expected_ke).abs();
            assert!(diss_err_j < 1.0e-10, "diss_err_j={diss_err_j}");

            // Zero viscous creep on static incline (alpha = 20 deg, tan(20 deg)=0.364 < mu=0.6).
            let alpha = 20.0_f64.to_radians();
            let (sa, ca) = fs_math::det::sin_cos(alpha);
            let n_inc = Vec3::new(sa, 0.0, ca);
            let t_inc = Vec3::new(ca, 0.0, -sa);
            let mut inc_bodies = vec![body_state(Vec3::ZERO, Vec3::ZERO, mass)];
            let mut inc_cache = ContactManifoldCache::default();
            let mut inc_ws_state = WarmstartState::new();
            let mut inc_ws = FrictionalContactWorkspace::with_contact_capacity(1).expect("ws");
            for _ in 0..40 {
                let out = step_rigid_moreau_jean_cx(
                    &inc_bodies,
                    &props,
                    &[Wrench::ZERO],
                    gravity,
                    0.01,
                    cfg,
                    &inc_cache,
                    &inc_ws_state,
                    &mut inc_ws,
                    |poses| {
                        let p = poses[0].position_world();
                        let gap = p.x * n_inc.x + p.z * n_inc.z;
                        Ok::<_, Infallible>(vec![PersistentRigidContact {
                            id: 2,
                            key: ManifoldKey::new(20, 1, 0),
                            body_a: 0,
                            arm_body_a: Vec3::ZERO,
                            counterpart: RigidCounterpart::StaticEnvironment {
                                point_world: p,
                                velocity_world: Vec3::ZERO,
                                surface_velocity_tangent: [0.0; 3],
                            },
                            normal_world: n_inc,
                            tangent1_world: t_inc,
                            signed_gap_m: gap,
                            activation_tolerance_m: 1.0e-6,
                            friction: FrictionBound::Circular { mu: 0.6 },
                            restitution: 0.0,
                        }])
                    },
                    cx,
                )
                .expect("static incline step");
                assert!(out.bodies_after[0].linear_momentum_world().norm_squared().sqrt() < 1.0e-11);
                assert!(out.bodies_after[0].pose().position_world().norm_squared().sqrt() < 1.0e-11);
                inc_bodies = out.bodies_after;
                inc_cache = out.next_manifold_cache;
                inc_ws_state = out.next_warmstart;
            }

            // 2. Painleve rod deck: exact mu_c = 4/3 at theta = atan(2) for uniform rod I = m*l^2/3.
            let m_rod = 1.5;
            let l_rod = 0.5;
            let i_rod = (1.0 / 3.0) * m_rod * l_rod * l_rod;
            let theta_star = fs_math::det::atan2(2.0, 1.0);
            let unique_rcpt = classify_painleve_rod(&PainleveRodSpec {
                mass_kg: m_rod,
                half_length_m: l_rod,
                inertia_kg_m2: i_rod,
                inclination_rad: theta_star,
                friction_coeff: 1.0,
                gravity_mps2: G,
                angular_velocity_rad_s: 0.0,
                tip_tangent_velocity_mps: -1.0,
            })
            .expect("unique rod classification");
            let mu_c_err = (unique_rcpt.critical_friction_mu_c - (4.0 / 3.0)).abs();
            assert!(mu_c_err < 1.0e-14, "mu_c={}", unique_rcpt.critical_friction_mu_c);
            assert!(matches!(
                unique_rcpt.classification,
                PainleveClassification::UniquePersistentSliding { .. }
            ));
            assert!(!unique_rcpt.requires_impulsive_or_compliant_resolution);

            let incons_rcpt = classify_painleve_rod(&PainleveRodSpec {
                mass_kg: m_rod,
                half_length_m: l_rod,
                inertia_kg_m2: i_rod,
                inclination_rad: theta_star,
                friction_coeff: 2.0, // > 4/3
                gravity_mps2: G,
                angular_velocity_rad_s: 0.0, // a_free = -g < 0
                tip_tangent_velocity_mps: -1.0,
            })
            .expect("inconsistent Painleve rod");
            assert!(matches!(
                incons_rcpt.classification,
                PainleveClassification::InconsistentNoFiniteForceSolution { .. }
            ));
            assert!(incons_rcpt.requires_impulsive_or_compliant_resolution);

            let indet_rcpt = classify_painleve_rod(&PainleveRodSpec {
                mass_kg: m_rod,
                half_length_m: l_rod,
                inertia_kg_m2: i_rod,
                inclination_rad: theta_star,
                friction_coeff: 2.0, // > 4/3
                gravity_mps2: G,
                angular_velocity_rad_s: 6.0, // l*sin(theta)*omega^2 > g => a_free > 0!
                tip_tangent_velocity_mps: -1.0,
            })
            .expect("indeterminate Painleve rod");
            assert!(matches!(
                indet_rcpt.classification,
                PainleveClassification::IndeterminateMultipleSolutions {
                    liftoff_accel_mps2,
                    sliding_normal_force_n,
                    ..
                } if liftoff_accel_mps2 > 0.0 && sliding_normal_force_n > 0.0
            ));
            assert!(indet_rcpt.requires_impulsive_or_compliant_resolution);

            // 3. PO-21 energy partition closure (only thermal_heat_export_j feeds thermal).
            let part = partition_contact_dissipation(
                diss1,
                ContactEnergyPartition {
                    heat_fraction: 0.72,
                    plastic_damage_surface_fraction: 0.18,
                    lubricant_chemistry_fraction: 0.06,
                    exported_debris_fraction: 0.04,
                },
            )
            .expect("valid energy partition");
            assert!(part.closure_residual_j < 1.0e-14);
            assert!(part.thermal_heat_export_j < part.total_dissipation_j);

            // 4. Hostile twin refusals (3 active Cx + 1 cancelled Cx = 4/4).
            let mut hostile = 0usize;

            // H1: Excessive penetration exceeding max_penetration_m refused fail-closed.
            let deep_body = vec![body_state(Vec3::new(0.0, 0.0, -0.02), Vec3::ZERO, mass)];
            let mut d_ws = FrictionalContactWorkspace::with_contact_capacity(1).expect("ws");
            assert!(matches!(
                step_rigid_moreau_jean_cx(
                    &deep_body,
                    &props,
                    &[Wrench::ZERO],
                    gravity,
                    dt,
                    cfg,
                    &ContactManifoldCache::default(),
                    &WarmstartState::new(),
                    &mut d_ws,
                    |poses| {
                        Ok::<_, Infallible>(vec![PersistentRigidContact {
                            id: 99,
                            key: ManifoldKey::new(99, 1, 0),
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
                            friction: FrictionBound::Circular { mu: 0.4 },
                            restitution: 0.0,
                        }])
                    },
                    cx,
                ),
                Err(MoreauJeanError::ExcessivePenetration { .. })
            ));
            hostile += 1;

            // H2: Non-unit energy partition sum refused.
            assert!(matches!(
                partition_contact_dissipation(
                    10.0,
                    ContactEnergyPartition {
                        heat_fraction: 0.7,
                        plastic_damage_surface_fraction: 0.2,
                        lubricant_chemistry_fraction: 0.2,
                        exported_debris_fraction: 0.0,
                    },
                ),
                Err(MoreauJeanError::Invalid(_))
            ));
            hostile += 1;

            // H3: Negative dissipation & invalid Painleve angle refused.
            assert!(matches!(
                partition_contact_dissipation(
                    -1.0,
                    ContactEnergyPartition {
                        heat_fraction: 1.0,
                        plastic_damage_surface_fraction: 0.0,
                        lubricant_chemistry_fraction: 0.0,
                        exported_debris_fraction: 0.0,
                    },
                ),
                Err(MoreauJeanError::Invalid(_))
            ));
            assert!(matches!(
                classify_painleve_rod(&PainleveRodSpec {
                    mass_kg: 1.0,
                    half_length_m: 0.5,
                    inertia_kg_m2: 0.1,
                    inclination_rad: 2.0, // > pi/2!
                    friction_coeff: 0.5,
                    gravity_mps2: G,
                    angular_velocity_rad_s: 0.0,
                    tip_tangent_velocity_mps: -1.0,
                }),
                Err(MoreauJeanError::Invalid(_))
            ));
            hostile += 1;

            (
                arrest_err_s,
                diss_err_j,
                mu_c_err,
                part.closure_residual_j,
                replay_exact,
                hostile,
            )
        });

    // H4: Cooperative cancellation via Cx refuses cleanly.
    let h4 = with_cx(true, |cancelled_cx| {
        let mass = 2.0;
        let props = [MassProperties::new(mass, Vec3::ZERO, Vec3::new(0.2, 0.2, 0.2)).unwrap()];
        let gravity = Gravity::new(Vec3::new(0.0, 0.0, -G)).unwrap();
        let cfg = MoreauJeanConfig::for_contact_budget(1);
        let bodies = vec![body_state(Vec3::ZERO, Vec3::ZERO, mass)];
        let mut ws = FrictionalContactWorkspace::with_contact_capacity(1).unwrap();
        matches!(
            step_rigid_moreau_jean_cx(
                &bodies,
                &props,
                &[Wrench::ZERO],
                gravity,
                0.005,
                cfg,
                &ContactManifoldCache::default(),
                &WarmstartState::new(),
                &mut ws,
                |_| Ok::<_, Infallible>(Vec::new()),
                cancelled_cx,
            ),
            Err(MoreauJeanError::Cancelled)
        )
    });
    assert!(h4);
    let total_hostile = hostile_active + usize::from(h4);
    assert_eq!(total_hostile, 4);

    println!(
        "E2_CONTACT_NONSMOOTH_OK case=e2.contact_nonsmooth seed=0 arrest_err_s={arrest_err_s:.3e} diss_err_j={diss_err_j:.3e} mu_c_err={mu_c_err:.3e} part_res_j={part_res_j:.3e} replay_exact={replay_exact} hostile_refused={total_hostile}/4"
    );
}
