//! Focused Gauntlet G0-G5 tests for `frankensim-physika-uplift-root-0vyf4.4`
//! hardening in `fs-contact`:
//! - Geometry-scaled tolerances & slender-sheet velocity sweep overrides
//! - Scale-free inertia trace normalization (`1e-18 kg·m^2` MEMS/watch islands)
//! - Direct solver impulse extraction (heavy striker vs light target `< 1e-13`)
//! - Exact TOI lever arm & normal-weighted patch friction attribution + G5 replay

use fs_contact::frictional_multicontact::{
    ContactReactionRecord, FrictionalContact, FrictionalContactConfig, FrictionalContactError,
    FrictionalContactWorkspace, InertiaTraceFloor, IslandInertia, MIN_INERTIA_TRACE,
    NormalVelocityLaw, PatchReactionPointInput, build_patch_reaction_records,
    compute_inertia_scale, compute_inertia_scale_with_floor,
    distribute_patch_friction_normal_weighted, solve_frictional_contact_islands,
    solve_frictional_contacts, toi_lever_arm_world,
};
use fs_contact::speculative::{
    GeometryTolerances, MAX_GEOMETRY_SLOP_M, MAX_SPECULATIVE_DISTANCE_M, MIN_GEOMETRY_SLOP_M,
    SLENDER_MIN_VELOCITY_ITERATIONS, slender_velocity_iterations_override,
};

#[test]
fn geometry_tolerances_and_slender_iteration_override_follow_bounds() {
    // Bulky 1 m half-extent caps slop at 1e-4 m and speculative distance at 5e-3 m.
    let bulky = GeometryTolerances::from_min_half_extent(1.0).unwrap();
    assert_eq!(bulky.slop_m, MAX_GEOMETRY_SLOP_M);
    assert_eq!(bulky.speculative_distance_m, MAX_SPECULATIVE_DISTANCE_M);

    // Millimeter watch part (h = 0.5 mm) scales slop to 10 um and speculative to 0.5 mm.
    let watch = GeometryTolerances::from_min_half_extent(5.0e-4).unwrap();
    assert!((watch.slop_m - 1.0e-5).abs() < 1.0e-18);
    assert!((watch.speculative_distance_m - 5.0e-4).abs() < 1.0e-18);

    // Sub-nanometer extreme floors slop at 1e-12 m.
    let nano = GeometryTolerances::from_min_half_extent(1.0e-12).unwrap();
    assert_eq!(nano.slop_m, MIN_GEOMETRY_SLOP_M);
    assert_eq!(nano.speculative_distance_m, 1.0e-12);

    assert!(GeometryTolerances::from_min_half_extent(0.0).is_err());
    assert!(GeometryTolerances::from_min_half_extent(-1.0).is_err());
    assert!(GeometryTolerances::from_min_half_extent(f64::NAN).is_err());

    // Slender domino / thin sheet (aspect = 60 > 50) elevates base_iters < 20 to 20.
    assert_eq!(
        slender_velocity_iterations_override(0.06, 0.001, 8),
        SLENDER_MIN_VELOCITY_ITERATIONS
    );
    // Already >= 20 keeps caller budget.
    assert_eq!(slender_velocity_iterations_override(0.06, 0.001, 32), 32);
    // Bulky shape (aspect = 10 <= 50) keeps base budget.
    assert_eq!(slender_velocity_iterations_override(0.01, 0.001, 8), 8);
    // Degenerate zero inner radius does not divide/trigger spuriously.
    assert_eq!(slender_velocity_iterations_override(0.06, 0.0, 8), 8);
}

#[test]
fn scale_free_positive_inertia_preserves_exact_scale_invariance_at_1e_18_kg_m2() {
    // Default MujocoMinVal floor clamps 1e-18 trace at 1e-15 (preserving MuJoCo parity).
    let micro_diag = [1.0e-18; 3];
    let default_scale = compute_inertia_scale(&micro_diag).unwrap();
    assert!((default_scale - 1.0 / MIN_INERTIA_TRACE).abs() < 1.0);

    // ScaleFreePositive accepts 1e-18 exactly without clamping, and refuses 0 / subnormal.
    let sf_scale =
        compute_inertia_scale_with_floor(&micro_diag, InertiaTraceFloor::ScaleFreePositive)
            .unwrap();
    assert!((sf_scale - 1.0 / 3.0e-18).abs() / (1.0 / 3.0e-18) < 1.0e-14);
    assert!(
        compute_inertia_scale_with_floor(&[0.0, 0.0], InertiaTraceFloor::ScaleFreePositive)
            .is_none()
    );
    assert!(
        compute_inertia_scale_with_floor(
            &[f64::MIN_POSITIVE],
            InertiaTraceFloor::ScaleFreePositive
        )
        .is_none()
    );

    // G3 Metamorphic scale invariance: solve identical oblique frictional impact
    // across masses 1e-18 (MEMS/watch), 1e-9, 1.0, and 1e9 kg -> identical post-impact
    // velocities and normalized residuals, with impulses scaling linearly with mass!
    let base_contact = FrictionalContact {
        id: 1,
        gap: 0.0,
        activation_tolerance: 0.0,
        relative_velocity: [-2.0, 1.5, -0.75],
        friction_coefficient: 0.35,
        normal_law: NormalVelocityLaw::NewtonRestitution { coefficient: 0.25 },
    };

    let solve_at_mass = |mass: f64| {
        let inv_m = 1.0 / mass;
        let delassus = [inv_m, 0.0, 0.0, 0.0, inv_m, 0.0, 0.0, 0.0, inv_m];
        let dof_diag = [mass, mass, mass];
        let contact_dofs: [&[usize]; 1] = [&[0, 1, 2]];
        let mut cfg = FrictionalContactConfig::default();
        cfg.inertia_trace_floor = InertiaTraceFloor::ScaleFreePositive;
        let mut ws = FrictionalContactWorkspace::with_contact_capacity(4).unwrap();
        solve_frictional_contact_islands(
            &[base_contact],
            &delassus,
            cfg,
            IslandInertia::FromDofDiagonal {
                dof_inertia_diagonal: &dof_diag,
                contact_dofs: &contact_dofs,
            },
            &mut ws,
            || false,
        )
        .expect("scale-free island solve must converge cleanly")
    };

    let ref_res = solve_at_mass(1.0);
    for mass in [1.0e-18, 1.0e-9, 1.0e9] {
        let res = solve_at_mass(mass);
        assert!(
            (res.islands[0].inertia_scale - 1.0 / (3.0 * mass)).abs() / (1.0 / (3.0 * mass))
                < 1.0e-13
        );
        for a in 0..3 {
            let v_err = (res.relative_velocities_after[0][a]
                - ref_res.relative_velocities_after[0][a])
                .abs();
            assert!(
                v_err < 1.0e-12,
                "mass={mass:e} axis={a}: velocity mismatch {v_err:e}"
            );
            let p_scaled = res.impulses[0][a] / mass;
            let p_err = (p_scaled - ref_res.impulses[0][a]).abs();
            assert!(
                p_err < 1.0e-12,
                "mass={mass:e} axis={a}: scaled impulse mismatch {p_err:e}"
            );
        }
        assert!(res.normalized_residuals.normal_complementarity < 1.0e-9);
        assert!(res.normalized_residuals.cone_violation < 1.0e-9);
    }
}

#[test]
fn heavy_striker_vs_light_target_direct_solver_impulse_and_toi_lever_arm() {
    // G1 Analytic oracle: 1e6 kg striker hitting 1e-3 kg target at v_rel = -10 m/s, e = 0.5.
    // Reduced mass m_eff = (m1 * m2) / (m1 + m2); exact impulse J = (1 + e) * m_eff * |v_n|.
    let m_heavy = 1.0e6_f64;
    let m_light = 1.0e-3_f64;
    let v_rel_n = -10.0_f64;
    let restitution = 0.5_f64;
    let inv_m_eff = 1.0 / m_heavy + 1.0 / m_light;
    let exact_impulse = (1.0 + restitution) * (-v_rel_n) / inv_m_eff;

    let delassus = [
        inv_m_eff, 0.0, 0.0, 0.0, inv_m_eff, 0.0, 0.0, 0.0, inv_m_eff,
    ];
    let contact = FrictionalContact {
        id: 7,
        gap: 0.0,
        activation_tolerance: 0.0,
        relative_velocity: [v_rel_n, 0.0, 0.0],
        friction_coefficient: 0.0,
        normal_law: NormalVelocityLaw::NewtonRestitution {
            coefficient: restitution,
        },
    };
    let mut cfg = FrictionalContactConfig::default();
    cfg.inertia_trace_floor = InertiaTraceFloor::ScaleFreePositive;
    cfg.inertia_scale = Some(inv_m_eff); // 1 / m_eff
    cfg.velocity_tolerance = 1.0e-13;
    cfg.impulse_tolerance = 1.0e-13;
    cfg.complementarity_tolerance = 1.0e-13;
    cfg.energy_tolerance = 1.0e-13;
    let solved = solve_frictional_contacts(&[contact], &delassus, cfg, || false).unwrap();

    let direct_lambda = solved.impulses[0][0];
    let rel_err = (direct_lambda - exact_impulse).abs() / exact_impulse;
    assert!(
        rel_err < 1.0e-13,
        "direct solver lambda must match analytic impulse to < 1e-13, got rel_err={rel_err:e}"
    );

    // Compare against naive `m_heavy * (v_heavy_after - v_heavy_before)` catastrophic cancellation:
    let v_heavy_0 = 10.0_f64;
    let v_heavy_1 = v_heavy_0 - direct_lambda / m_heavy;
    let naive_impulse = m_heavy * (v_heavy_0 - v_heavy_1);
    let naive_rel_err = (naive_impulse - exact_impulse).abs() / exact_impulse;
    assert!(
        rel_err < naive_rel_err,
        "direct lambda ({rel_err:e}) must strictly beat naive m*dv ({naive_rel_err:e})"
    );

    // Exact TOI lever arm avoids post-step position drift.
    let r_toi =
        toi_lever_arm_world([1.5, 2.0, 0.25], [1.0, 1.0, 0.0], [0.4, 0.8, 0.0], 0.25).unwrap();
    assert!((r_toi[0] - 0.4).abs() < 1.0e-15);
    assert!((r_toi[1] - 0.8).abs() < 1.0e-15);
    assert!((r_toi[2] - 0.25).abs() < 1.0e-15);
    assert!(matches!(
        toi_lever_arm_world([0.0; 3], [0.0; 3], [0.0; 3], 1.5),
        Err(FrictionalContactError::Invalid(_))
    ));
}

#[test]
fn normal_weighted_patch_friction_satisfies_coulomb_cones_exact_sum_and_g5_determinism() {
    // G0: 4-point patch where point 2 is unloaded (lambda_n == 0).
    let normal = [0.0, 0.0, 1.0];
    let normals = [4.2, 1.8, 0.0, 6.0]; // sum = 12.0 N·s
    let mu = 0.4;
    // Patch friction inside Coulomb cone: ||F_t|| = 4.5 <= 0.4 * 12.0 = 4.8
    let total_ft = [3.6, -2.7, 0.0];
    let mut out_ft = [[0.0; 3]; 4];
    let mut out_sup = [[0.0; 3]; 4];

    let count = distribute_patch_friction_normal_weighted(
        &normals,
        normal,
        total_ft,
        mu,
        &mut out_ft,
        &mut out_sup,
    )
    .unwrap();
    assert_eq!(count, 4);

    // Unloaded point receives exact zero friction & zero support impulse.
    assert_eq!(out_ft[2], [0.0; 3]);
    assert_eq!(out_sup[2], [0.0; 3]);

    // Every point strictly satisfies 3D Coulomb cone ||f_{t,i}|| <= mu * lambda_{n,i}.
    let mut sum_ft = [0.0; 3];
    for i in 0..4 {
        let ft_norm = (out_ft[i][0] * out_ft[i][0]
            + out_ft[i][1] * out_ft[i][1]
            + out_ft[i][2] * out_ft[i][2])
            .sqrt();
        assert!(
            ft_norm <= mu * normals[i] + 1.0e-15,
            "point {i} violated Coulomb cone: {ft_norm} > {}",
            mu * normals[i]
        );
        for a in 0..3 {
            sum_ft[a] += out_ft[i][a];
        }
    }
    for a in 0..3 {
        assert!(
            (sum_ft[a] - total_ft[a]).abs() < 1.0e-14,
            "patch friction sum drifted on axis {a}: {} vs {}",
            sum_ft[a],
            total_ft[a]
        );
    }

    // Zero-load guard: sum_k lambda_{n,k} == 0 -> exact zero vectors without NaN.
    distribute_patch_friction_normal_weighted(
        &[0.0, 0.0, 0.0, 0.0],
        normal,
        total_ft,
        mu,
        &mut out_ft,
        &mut out_sup,
    )
    .unwrap();
    assert_eq!(out_ft, [[0.0; 3]; 4]);
    assert_eq!(out_sup, [[0.0; 3]; 4]);

    // G5 Determinism: shuffled input contact points produce bitwise-identical records.
    let mk = |id: u64, x: f64, ln: f64| PatchReactionPointInput {
        contact_id: id,
        body_a: 0,
        body_b: Some(1),
        sub_shape_a: 2,
        sub_shape_b: 5,
        r_a_local: [x, 0.1, -0.05],
        r_b_local: [x, -0.1, 0.05],
        point_world: [x, 0.0, 0.0],
        normal_impulse_ns: ln,
        spin_impulse_nms: 0.01 * ln,
        toi_approach_speed_mps: -1.25,
    };
    let ordered = [
        mk(10, -0.2, 4.2),
        mk(20, 0.2, 1.8),
        mk(30, -0.2, 0.0),
        mk(40, 0.2, 6.0),
    ];
    let shuffled = [ordered[3], ordered[1], ordered[0], ordered[2]];
    let blank = ContactReactionRecord {
        contact_id: 0,
        body_a: 0,
        body_b: None,
        sub_shape_a: 0,
        sub_shape_b: 0,
        r_a_local: [0.0; 3],
        r_b_local: [0.0; 3],
        point_world: [0.0; 3],
        normal_world: [0.0; 3],
        normal_impulse_ns: 0.0,
        friction_impulse_ns: [0.0; 3],
        spin_impulse_nms: 0.0,
        mu: 0.0,
        normal_weighted_support_impulse_ns: [0.0; 3],
        toi_approach_speed_mps: 0.0,
    };
    let mut rec_a = [blank; 4];
    let mut rec_b = [blank; 4];
    build_patch_reaction_records(&ordered, normal, total_ft, mu, &mut rec_a).unwrap();
    build_patch_reaction_records(&shuffled, normal, total_ft, mu, &mut rec_b).unwrap();
    for i in 0..4 {
        assert_eq!(rec_a[i].contact_id, rec_b[i].contact_id);
        for a in 0..3 {
            assert_eq!(
                rec_a[i].friction_impulse_ns[a].to_bits(),
                rec_b[i].friction_impulse_ns[a].to_bits()
            );
            assert_eq!(
                rec_a[i].normal_weighted_support_impulse_ns[a].to_bits(),
                rec_b[i].normal_weighted_support_impulse_ns[a].to_bits()
            );
        }
    }
}
