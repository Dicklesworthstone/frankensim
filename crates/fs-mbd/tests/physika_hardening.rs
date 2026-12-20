//! Focused Gauntlet G0-G5 tests for `frankensim-physika-uplift-root-0vyf4.4`
//! hardening in `fs-mbd`:
//! - Scale-free relative principal-inertia conditioning (`1e-18 kg·m^2`)
//! - Opt-in `LockedAxisMassProperties` for degenerate point/collinear sub-models
//! - Exact step-size-invariant exponential damping across 10, 60, 480 Hz (< 1e-13)
//! - Moreau--Jean micro-scale (`1e-18 kg·m^2`) island solve with `ScaleFreePositive`

use fs_contact::frictional_multicontact::warmstart::WarmstartState;
use fs_contact::frictional_multicontact::{FrictionalContactWorkspace, InertiaTraceFloor};
use fs_contact::manifold_cache::{
    ContactManifoldCache, FrictionBound, ManifoldCacheConfig, ManifoldKey,
};
use fs_mbd::moreau_jean::{
    MoreauJeanConfig, PersistentRigidContact, RigidCounterpart, step_rigid_moreau_jean,
};
use fs_mbd::{
    DynamicsError, Gravity, LockedAxisMassProperties, MassProperties, Pose, RigidBodyState,
    UnitQuaternion, Vec3, Wrench, apply_step_invariant_damping,
    principal_inverse_inertia_conditioned, step_invariant_damping_rate,
};

#[test]
fn step_invariant_damping_matches_analytic_decay_across_10_60_480_hz() {
    let v0 = 12.5_f64;
    for &c in &[0.0_f64, 1.0e-11, 1.0e-5, 0.25, 0.6321205588285577, 0.99] {
        let exact = v0 * (1.0 - c);
        for &hz in &[10usize, 60, 480] {
            let dt = 1.0 / (hz as f64);
            let rate = step_invariant_damping_rate(c, dt).unwrap();
            let mut v = v0;
            for _ in 0..hz {
                v *= 1.0 - rate * dt;
            }
            let err = (v - exact).abs() / v0;
            assert!(
                err < 1.0e-13,
                "c={c:e} hz={hz}: v(1s)={v} vs exact={exact} (rel_err={err:e})"
            );
            let one_step = apply_step_invariant_damping(v0, c, dt).unwrap();
            assert!((one_step - v0 * (1.0 - rate * dt)).abs() < 1.0e-15);
        }
    }

    // Saturation at c = 1.0 -> exact zero in one substep.
    let dt = 1.0 / 60.0;
    assert_eq!(step_invariant_damping_rate(1.0, dt).unwrap(), 1.0 / dt);
    assert_eq!(apply_step_invariant_damping(9.0, 1.0, dt).unwrap(), 0.0);

    // Invalid refusals.
    assert_eq!(
        step_invariant_damping_rate(-0.01, dt),
        Err(DynamicsError::InvalidDampingFraction)
    );
    assert_eq!(
        step_invariant_damping_rate(1.01, dt),
        Err(DynamicsError::InvalidDampingFraction)
    );
    assert_eq!(
        step_invariant_damping_rate(f64::NAN, dt),
        Err(DynamicsError::NonFinite("fraction_lost_per_sec"))
    );
    assert_eq!(
        step_invariant_damping_rate(0.2, 0.0),
        Err(DynamicsError::InvalidStepDuration)
    );
    assert_eq!(
        step_invariant_damping_rate(0.2, -0.01),
        Err(DynamicsError::InvalidStepDuration)
    );
}

#[test]
fn relative_principal_inertia_conditioning_and_locked_axis_mass_properties() {
    // 1e-18 kg·m^2 well-conditioned MEMS rotor passes without any absolute cutoff.
    let micro = [1.0e-18, 1.5e-18, 2.0e-18];
    let inv = principal_inverse_inertia_conditioned(micro).unwrap();
    for k in 0..3 {
        assert!((inv[k] * micro[k] - 1.0).abs() < 1.0e-15);
    }

    // Relatively singular tensor (ratio <= 32 * eps) is refused cleanly.
    assert_eq!(
        principal_inverse_inertia_conditioned([1.0, 1.0, 1.0e-16]),
        Err(DynamicsError::InvalidPrincipalInertia)
    );
    assert_eq!(
        principal_inverse_inertia_conditioned([1.0, 0.0, 1.0]),
        Err(DynamicsError::InvalidPrincipalInertia)
    );

    // MassProperties remains strictly SPD on real 3D solid volumes.
    assert_eq!(
        MassProperties::new(1.0, Vec3::ZERO, Vec3::new(0.0, 1.0, 1.0)),
        Err(DynamicsError::InvalidPrincipalInertia)
    );

    // LockedAxisMassProperties locks zero / relatively singular axes to exact 0.0 inverse inertia.
    let point_mass =
        LockedAxisMassProperties::new(2.0, [0.0, 0.0, 0.0], UnitQuaternion::IDENTITY).unwrap();
    assert_eq!(point_mass.locked_axes(), [true, true, true]);
    assert_eq!(point_mass.inverse_principal_moments(), [0.0, 0.0, 0.0]);
    assert_eq!(
        point_mass.angular_velocity_body(Vec3::new(3.0, -4.0, 5.0)),
        Vec3::ZERO
    );

    // Collinear needle along X (I_x = 0, I_y = I_z = 0.04) locks spin around X only.
    let needle =
        LockedAxisMassProperties::new(0.5, [0.0, 0.04, 0.04], UnitQuaternion::IDENTITY).unwrap();
    assert_eq!(needle.locked_axes(), [true, false, false]);
    let omega = needle.angular_velocity_body(Vec3::new(10.0, 0.08, -0.12));
    assert_eq!(omega.x, 0.0);
    assert!((omega.y - 2.0).abs() < 1.0e-15);
    assert!((omega.z + 3.0).abs() < 1.0e-15);
}

#[test]
fn moreau_jean_micro_scale_mems_island_is_scale_invariant_with_scale_free_floor() {
    let run_bounce = |mass_scale: f64| {
        let props = [MassProperties::new(
            mass_scale,
            Vec3::ZERO,
            Vec3::new(mass_scale, mass_scale, mass_scale),
        )
        .unwrap()];
        let bodies = [RigidBodyState::new(
            Pose::new(Vec3::new(0.0, 0.0, 0.0), UnitQuaternion::IDENTITY).unwrap(),
            Vec3::new(1.2 * mass_scale, 0.0, -2.0 * mass_scale),
            Vec3::ZERO,
        )
        .unwrap()];
        let contacts = [PersistentRigidContact {
            id: 1,
            key: ManifoldKey::new(1, 0, 1),
            body_a: 0,
            arm_body_a: Vec3::ZERO,
            counterpart: RigidCounterpart::StaticEnvironment {
                point_world: Vec3::ZERO,
                velocity_world: Vec3::ZERO,
                surface_velocity_tangent: [0.0; 3],
            },
            normal_world: Vec3::new(0.0, 0.0, 1.0),
            tangent1_world: Vec3::new(1.0, 0.0, 0.0),
            signed_gap_m: 0.0,
            activation_tolerance_m: 1.0e-9,
            friction: FrictionBound::Circular { mu: 0.3 },
            restitution: 0.5,
        }];
        let mut cfg = MoreauJeanConfig::default();
        cfg.contact.inertia_trace_floor = InertiaTraceFloor::ScaleFreePositive;
        let cache = ContactManifoldCache::new(ManifoldCacheConfig::default()).unwrap();
        let warm = WarmstartState::new();
        let mut ws = FrictionalContactWorkspace::with_contact_capacity(4).unwrap();
        let out = step_rigid_moreau_jean(
            &bodies,
            &props,
            &[Wrench::ZERO],
            Gravity::ZERO,
            0.001,
            cfg,
            &cache,
            &warm,
            &mut ws,
            |_| Ok::<_, ()>(contacts.to_vec()),
            || false,
        )
        .expect("Moreau-Jean micro-scale island solve must succeed");
        let v = out.bodies_after[0]
            .center_of_mass_velocity_world(props[0])
            .unwrap();
        let imp = out.receipt.impulses_local[0];
        (v, imp, out.receipt.normalized_residuals)
    };

    let (v_ref, imp_ref, _) = run_bounce(1.0);
    for &scale in &[1.0e-18, 1.0e-9, 1.0e6] {
        let (v, imp, norm_res) = run_bounce(scale);
        assert!((v.x - v_ref.x).abs() < 1.0e-12, "scale={scale:e} vx mismatch");
        assert!((v.y - v_ref.y).abs() < 1.0e-12, "scale={scale:e} vy mismatch");
        assert!((v.z - v_ref.z).abs() < 1.0e-12, "scale={scale:e} vz mismatch");
        for a in 0..3 {
            assert!(
                (imp[a] / scale - imp_ref[a]).abs() < 1.0e-12,
                "scale={scale:e} axis={a} scaled impulse mismatch"
            );
        }
        assert!(norm_res.normal_complementarity < 1.0e-9);
        assert!(norm_res.cone_violation < 1.0e-9);
    }
}
