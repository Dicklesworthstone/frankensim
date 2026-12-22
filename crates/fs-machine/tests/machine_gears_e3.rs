//! E3 gear families, Law-of-Gearing certificates, 3-part TE decomposition,
//! Weber-Banaschek + cyclic-sector mesh stiffness ladder, ISO 6336 / AGMA 2101
//! standards conformance, and planetary Willis composition
//! (`frankensim-ext-machine-gears-kkc7`, `e3.machine_gears`).

#![forbid(unsafe_code)]

use core::f64::consts::PI;

use fs_machine::gears::{
    CircularArcGearSpec, CycloidalGearSpec, FlankErrorSpec, GearMaterialElastic,
    GearStandardEdition, GearStandardRatingSpec, GearTeG2Deck, InvoluteGearSpec, InvolutePairSpec,
    PlanetaryGearsetSpec, ResolvedMeshStiffness, SourcedMeshStiffnessCard, SpatialContactClass,
    SpatialGearFamily, SpatialGearMeshSpec, analyze_involute_pair, analyze_planetary_gearset,
    analyze_spatial_gear_mesh, check_involute_conjugacy, compute_transmission_error,
    evaluate_circular_arc_profile, evaluate_cycloidal_flank,
    evaluate_simplified_weber_banaschek_stiffness, evaluate_standard_rating, invert_involute,
    involute_fn, resolve_mesh_stiffness,
};
use fs_machine::{
    LengthUnit, MAX_MESH_SAMPLES, MAX_PLANETS, MAX_TEETH, MachineError, MachineFrameSpec,
    OrderPhaseConvention,
};

fn standard_spur_gear(id: &str, teeth: usize, is_internal: bool) -> InvoluteGearSpec {
    InvoluteGearSpec {
        id: id.to_string(),
        frame: MachineFrameSpec::default(),
        teeth,
        module_m: 0.004,
        pressure_angle_rad: 20.0_f64.to_radians(),
        profile_shift: 0.0,
        addendum_coeff: 1.0,
        dedendum_coeff: 1.25,
        face_width_m: 0.030,
        is_internal,
    }
}

fn steel_material() -> GearMaterialElastic {
    GearMaterialElastic {
        youngs_modulus_pa: 206.0e9,
        poisson_ratio: 0.30,
    }
}

#[test]
fn g0_g1_planar_involute_constant_ratio_undercut_interference_and_other_profiles() {
    // Involute function inverse round-trip:
    let a_test = 24.5_f64.to_radians();
    let inv_val = involute_fn(a_test);
    let a_back = invert_involute(inv_val).unwrap();
    assert!((a_back - a_test).abs() < 1.0e-13);

    // 1. Ideal compatible-base-pitch external involute pair (20:40):
    let ext_pair = InvolutePairSpec {
        pinion: standard_spur_gear("pin_20", 20, false),
        wheel: standard_spur_gear("whl_40", 40, false),
        center_distance_override_m: None,
        center_distance_tol_m: 0.00010,
        tooth_thinning_m: 0.00005,
    };
    let geom = analyze_involute_pair(&ext_pair).unwrap();
    assert!((geom.working_center_distance_m - 0.120).abs() < 1.0e-12);
    assert!((geom.ideal_ratio_mag - 2.0).abs() < 1.0e-14);
    assert!((geom.signed_velocity_ratio + 0.5).abs() < 1.0e-14);
    assert!(geom.transverse_contact_ratio > 1.6 && geom.transverse_contact_ratio < 1.75);
    let expected_jt = 2.0 * 0.00010 * (20.0_f64.to_radians()).tan() + 0.00005;
    assert!((geom.transverse_backlash_m - expected_jt).abs() < 1.0e-14);

    // Named geometric checks on ideal involute (no sampled certificate claimed):
    let check_ext =
        check_involute_conjugacy(&ext_pair, FlankErrorSpec::default(), 1.0e-12, 128, &mut || false)
            .unwrap();
    assert_eq!(
        check_ext.checks_passed,
        vec!["equal_base_pitch", "contact_ratio_gt_1", "no_interference"]
    );
    assert!(check_ext.undercut_warning.is_none());
    assert!(check_ext.within_flank_ratio_tolerance);
    assert!(check_ext.max_ratio_error < 1.0e-13);
    assert!(check_ext.violation_intervals.is_empty());
    assert_eq!(check_ext.branch_coverage.len(), 2);
    assert!(!check_ext.is_transmission_error);

    // 2. Ideal internal involute pair (20:60):
    //    Notice an unshifted full-addendum (h_a*=1.0) internal ring on 20:60 suffers a real
    //    35-micron base-circle involute interference (r_a2=116.000 mm < sqrt(r_b2^2 + (a_w sin alpha_w)^2)=116.035 mm);
    //    standard ISO 21771 internal stub addendum (h_a*=0.8) clears the interference cleanly!
    let full_add_int = InvolutePairSpec {
        pinion: standard_spur_gear("sun_20", 20, false),
        wheel: standard_spur_gear("ring_60_full", 60, true),
        center_distance_override_m: None,
        center_distance_tol_m: 0.0,
        tooth_thinning_m: 0.0,
    };
    assert!(matches!(
        analyze_involute_pair(&full_add_int),
        Err(MachineError::UndercutOrInterference { kind: "internal_tip_interference", .. })
    ));

    let mut ring_60 = standard_spur_gear("ring_60", 60, true);
    ring_60.addendum_coeff = 0.8;
    let int_pair = InvolutePairSpec {
        pinion: standard_spur_gear("sun_20", 20, false),
        wheel: ring_60,
        center_distance_override_m: None,
        center_distance_tol_m: 0.0,
        tooth_thinning_m: 0.0,
    };
    let int_geom = analyze_involute_pair(&int_pair).unwrap();
    assert!((int_geom.working_center_distance_m - 0.080).abs() < 1.0e-12);
    assert!((int_geom.signed_velocity_ratio - (1.0 / 3.0)).abs() < 1.0e-14);
    let check_int =
        check_involute_conjugacy(&int_pair, FlankErrorSpec::default(), 1.0e-12, 128, &mut || false)
            .unwrap();
    assert_eq!(
        check_int.checks_passed,
        vec!["equal_base_pitch", "contact_ratio_gt_1", "no_interference"]
    );
    assert!(check_int.within_flank_ratio_tolerance && check_int.max_ratio_error < 1.0e-13);

    // 3. Undercut detection on 12-tooth 20 deg pinion & cure via positive profile shift x = +0.4:
    let undercut_pinion = standard_spur_gear("pin_12", 12, false);
    assert!(matches!(
        undercut_pinion.check_undercut(),
        Err(MachineError::UndercutOrInterference { kind: "rack_undercut", .. })
    ));
    // Undercut in analyze_involute_pair is recorded without short-circuiting center-distance checks:
    let mut pair_15_45 = InvolutePairSpec {
        pinion: InvoluteGearSpec {
            teeth: 15,
            module_m: 0.002,
            face_width_m: 0.015,
            ..standard_spur_gear("pin_15", 15, false)
        },
        wheel: InvoluteGearSpec {
            teeth: 45,
            module_m: 0.002,
            face_width_m: 0.015,
            ..standard_spur_gear("whl_45", 45, false)
        },
        center_distance_override_m: Some(0.060),
        center_distance_tol_m: 0.0,
        tooth_thinning_m: 0.0,
    };
    let geom_15_45 = analyze_involute_pair(&pair_15_45).unwrap();
    assert!(geom_15_45.has_undercut() && geom_15_45.pinion_undercut_margin < 0.0);
    // Same undercut pair with shafts 70 mm apart must reach the contact-path check and say
    // "the teeth do not reach each other":
    pair_15_45.center_distance_override_m = Some(0.070);
    assert!(matches!(
        analyze_involute_pair(&pair_15_45),
        Err(MachineError::UndercutOrInterference {
            kind: "the teeth do not reach each other",
            margin,
        }) if margin < 0.0
    ));
    let mut shifted_pinion = undercut_pinion;
    shifted_pinion.profile_shift = 0.40;
    assert!(shifted_pinion.check_undercut().is_ok());

    // 4. Base-pitch mismatch & internal tip interference refusals:
    let mut bad_bp = ext_pair.clone();
    bad_bp.wheel.module_m = 0.0042;
    assert!(matches!(
        analyze_involute_pair(&bad_bp),
        Err(MachineError::UndercutOrInterference { kind: "base_pitch_mismatch", .. })
    ));
    let mut bad_int = int_pair.clone();
    bad_int.wheel.teeth = 22; // only 2 teeth more than pinion -> internal tip interference!
    assert!(matches!(
        analyze_involute_pair(&bad_int),
        Err(MachineError::UndercutOrInterference { kind: "internal_tip_interference", .. })
    ));

    // 5. Cycloidal & Wildhaber-Novikov circular-arc planar profiles:
    let cyc = CycloidalGearSpec {
        id: "cyc_12".to_string(),
        frame: MachineFrameSpec::default(),
        pitch_radius_m: 0.030,
        epi_rolling_radius_m: 0.006,
        hypo_rolling_radius_m: 0.006,
        teeth: 12,
    };
    let (epi, hypo) = evaluate_cycloidal_flank(&cyc, 0.2).unwrap();
    let r_epi = (epi[0] * epi[0] + epi[1] * epi[1]).sqrt();
    let r_hypo = (hypo[0] * hypo[0] + hypo[1] * hypo[1]).sqrt();
    assert!(r_epi > cyc.pitch_radius_m && r_hypo < cyc.pitch_radius_m);

    let arc = CircularArcGearSpec {
        id: "wn_arc".to_string(),
        frame: MachineFrameSpec::default(),
        pitch_radius_m: 0.040,
        convex_arc_radius_m: 0.008,
        concave_arc_radius_m: 0.009,
        pressure_angle_rad: 25.0_f64.to_radians(),
    };
    let (rho_eq, cd_sens) = evaluate_circular_arc_profile(&arc).unwrap();
    assert!((rho_eq - 0.072).abs() < 1.0e-12 && cd_sens);
    let mut bad_arc = arc;
    bad_arc.concave_arc_radius_m = 0.007;
    assert!(matches!(
        evaluate_circular_arc_profile(&bad_arc),
        Err(MachineError::UndercutOrInterference { .. })
    ));
}

#[test]
fn g1_spatial_nine_families_se3_meshing_equation_without_euler_savary() {
    let cases: &[(SpatialGearFamily, [f64; 3], [f64; 3], [f64; 3], [f64; 3], f64, SpatialContactClass)] = &[
        (SpatialGearFamily::Helical, [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.12, 0.0, 0.0], [0.04, 0.0, 0.0], 0.30, SpatialContactClass::LineContact),
        (SpatialGearFamily::DoubleHelical, [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.12, 0.0, 0.0], [0.04, 0.0, 0.0], 0.45, SpatialContactClass::DoubleLineOpposed),
        (SpatialGearFamily::StraightBevel, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.05, 0.0, 0.05], 0.0, SpatialContactClass::LineContact),
        (SpatialGearFamily::SpiralBevel, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.05, 0.0, 0.05], 0.60, SpatialContactClass::PointContact),
        (SpatialGearFamily::Hypoid, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.025, 0.0], [0.05, 0.01, 0.05], 0.65, SpatialContactClass::PointContact),
        (SpatialGearFamily::WormCrossedAxis, [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.08, 0.0, 0.0], [0.02, 0.0, 0.0], 0.15, SpatialContactClass::LineContact),
        (SpatialGearFamily::FaceGear, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.04, 0.0, 0.06], 0.0, SpatialContactClass::PointContact),
        (SpatialGearFamily::Noncircular, [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.10, 0.0, 0.0], [0.045, 0.0, 0.0], 0.0, SpatialContactClass::LineContact),
        (SpatialGearFamily::StrainWaveHarmonic, [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.035, 0.0, 0.0], 0.0, SpatialContactClass::MultiWaveSplineContact),
    ];

    for (idx, &(fam, u1, u2, off, pt, beta, expected_class)) in cases.iter().enumerate() {
        let spec = SpatialGearMeshSpec {
            id: format!("sp_{idx}"),
            frame: MachineFrameSpec::default(),
            family: fam,
            axis_1: u1,
            axis_2: u2,
            axis_offset_m: off,
            omega_1_rad_s: 120.0,
            speed_ratio_omega1_over_omega2: if fam == SpatialGearFamily::StrainWaveHarmonic {
                100.0
            } else {
                -2.5
            },
            contact_point_m: pt,
            helix_or_spiral_angle_rad: beta,
            normal_pressure_angle_rad: 20.0_f64.to_radians(),
            cutter_tool_id: "certified_cutter_v1".to_string(),
            lead_crown_m: if fam == SpatialGearFamily::SpiralBevel || fam == SpatialGearFamily::Hypoid {
                15.0e-6
            } else {
                0.0
            },
            profile_crown_m: 0.0,
        };
        let analysis = analyze_spatial_gear_mesh(&spec).unwrap();
        assert_eq!(analysis.family, fam);
        assert_eq!(analysis.contact_class, expected_class);
        assert_eq!(
            analysis.certificate_status, "no certificate",
            "{fam:?} must explicitly report no certificate"
        );
        assert!(
            analysis.meshing_equation_residual_m_s.is_finite()
                && analysis.meshing_equation_residual_m_s >= 0.0,
            "{fam:?} residual must be finite non-negative"
        );
        assert!(
            !analysis.planar_euler_savary_used,
            "{fam:?} must NEVER claim planar Euler-Savary"
        );
        assert!(analysis.contact_relative_curvature_inv_m > 0.0);
        if fam == SpatialGearFamily::StraightBevel {
            assert!(
                analysis.screw_pitch_m_per_rad.abs() < 1.0e-14,
                "intersecting-axis bevel pitch must be 0"
            );
        }
        if fam == SpatialGearFamily::Hypoid || fam == SpatialGearFamily::WormCrossedAxis {
            assert!(
                analysis.screw_pitch_m_per_rad.abs() > 1.0e-4,
                "skew-axis {fam:?} must have nonzero screw pitch"
            );
            // Without tautological projection orthogonal to v12, arbitrary skew-axis seed
            // normals have a genuinely non-zero meshing residual:
            assert!(
                analysis.meshing_equation_residual_m_s > 1.0e-3,
                "unprojected {fam:?} normal must not force zero residual"
            );
        }
    }
}

#[test]
fn g1_te_three_quantity_separation_stiffness_ladder_standards_and_planetary_willis() {
    let pair = InvolutePairSpec {
        pinion: standard_spur_gear("pin_20", 20, false),
        wheel: standard_spur_gear("whl_40", 40, false),
        center_distance_override_m: None,
        center_distance_tol_m: 0.0,
        tooth_thinning_m: 0.0,
    };
    let mat = steel_material();

    // 1. Ideal involute TE decomposition:
    //    unloaded kinematic TE == 0, static loaded TE > 0 (mesh stiffness transitions!),
    //    dynamic NVH spectrum has GMF_1X at shaft_order == 20.0, uncertainty != TE definition!
    let ideal_deck = GearTeG2Deck {
        pair: Some(pair.clone()),
        flank_error: Some(FlankErrorSpec::default()),
        material: Some(mat),
        pinion_torque_nm: Some(150.0),
        support_compliance_m_per_n: Some(2.5e-9),
        declared_uncertainty_rad: 1.0e-6,
    };
    let te_ideal = compute_transmission_error(
        &ideal_deck,
        128,
        OrderPhaseConvention::standard_ccw("pinion_shaft"),
        &mut || false,
    )
    .unwrap();
    assert!(te_ideal.unloaded_kinematic_te_pp_rad < 1.0e-14);
    assert!(te_ideal.static_loaded_te_pp_rad > 1.0e-6);
    assert!(te_ideal.uncertainty_is_not_te_definition);
    assert!((te_ideal.dynamic_te_nvh_excitation.components[0].shaft_order - 20.0).abs() < 1.0e-12);
    assert!(te_ideal.dynamic_te_nvh_excitation.components[0].amplitude > 0.0);

    // 2. Defective flank: Law-of-Gearing localizes violation intervals AND unloaded TE > 0!
    let bad_flank = FlankErrorSpec {
        profile_error_m: 12.0e-6,
        pitch_error_m: 6.0e-6,
        runout_eccentricity_m: 8.0e-6,
        tip_relief_m: 4.0e-6,
        misalignment_rad: 0.0004,
    };
    let check_bad =
        check_involute_conjugacy(&pair, bad_flank, 1.0e-4, 128, &mut || false).unwrap();
    assert!(!check_bad.within_flank_ratio_tolerance && !check_bad.violation_intervals.is_empty());
    let mut err_deck = ideal_deck.clone();
    err_deck.flank_error = Some(bad_flank);
    let te_err = compute_transmission_error(
        &err_deck,
        128,
        OrderPhaseConvention::standard_ccw("pinion_shaft"),
        &mut || false,
    )
    .unwrap();
    assert!(te_err.unloaded_kinematic_te_pp_rad > 1.0e-5);

    // 3. Incomplete definition-only G2 deck MUST be refused!
    let mut incomplete = ideal_deck;
    incomplete.support_compliance_m_per_n = None;
    assert!(matches!(
        compute_transmission_error(
            &incomplete,
            64,
            OrderPhaseConvention::standard_ccw("pinion_shaft"),
            &mut || false
        ),
        Err(MachineError::IncompleteG2Deck {
            missing_component: "support_shaft_bearing_housing_compliance"
        })
    ));

    // 4. Mesh stiffness: sourced card first, otherwise explicitly labeled simplified Weber-Banaschek:
    let card = SourcedMeshStiffnessCard {
        source_citation: "ISO 6336:1996 Method C via Otto et al. ICSV24 (2017)".to_string(),
        mean_mesh_stiffness_n_per_m: 3.0e8,
    };
    let resolved_card =
        resolve_mesh_stiffness(Some(&card), &pair, mat, 128, &mut || false).unwrap();
    assert!(matches!(
        resolved_card,
        ResolvedMeshStiffness::FromSourcedCard { mean_mesh_stiffness_n_per_m, .. }
            if (mean_mesh_stiffness_n_per_m - 3.0e8).abs() < 1.0e-6
    ));
    let resolved_fallback =
        resolve_mesh_stiffness(None, &pair, mat, 128, &mut || false).unwrap();
    let ResolvedMeshStiffness::SimplifiedWeberBanaschek(wb) = resolved_fallback else {
        panic!("expected simplified Weber-Banaschek fallback when no card is supplied");
    };
    assert_eq!(wb.model_name, "simplified_weber_banaschek_trapezoid");
    assert!(!wb.compared_with_measurement);
    assert!(!wb.depends_on_tooth_count);
    assert!(wb.single_tooth_pitch_stiffness_n_per_m > 1.0e8);
    assert!(wb.mean_mesh_stiffness_n_per_m > wb.single_tooth_pitch_stiffness_n_per_m);
    assert!(wb.stiffness_fluctuation_n_per_m > 0.1 * wb.single_tooth_pitch_stiffness_n_per_m);
    let wb_direct =
        evaluate_simplified_weber_banaschek_stiffness(&pair, mat, 128, &mut || false).unwrap();
    assert_eq!(wb, wb_direct);

    // 5. ISO 6336:2019 & AGMA 2101-D04 rating formulas (no unearned conformance flags + D6/D9 honesty):
    let iso_spec = GearStandardRatingSpec {
        edition: GearStandardEdition::Iso6336Ed2019MethodB,
        pair: pair.clone(),
        tangential_force_n: 3_750.0,
        k_a: 1.25,
        k_v: 1.08,
        k_h_beta: 1.15,
        k_h_alpha: 1.05,
        k_f_alpha: 1.05,
        y_f: 2.55,
        y_s: 1.62,
        y_beta: 1.0,
        z_e_sqrt_pa: 189_800.0,
        allowable_bending_stress_pa: 450.0e6,
        allowable_contact_stress_pa: 1_500.0e6,
    };
    let iso_rcpt = evaluate_standard_rating(&iso_spec).unwrap();
    assert!((iso_rcpt.zone_factor_zh - 2.49457).abs() < 1.0e-4);
    let expected_sf = (3_750.0 / (0.030 * 0.004)) * 2.55 * 1.62 * 1.0 * 1.25 * 1.08 * 1.15 * 1.05;
    assert!((iso_rcpt.bending_stress_pa - expected_sf).abs() / expected_sf < 1.0e-12);
    assert!(
        !iso_rcpt.physically_validated_by_standard,
        "ISO 6336 rating MUST NOT claim physical validation without held-out data"
    );

    let mut agma_spec = iso_spec;
    agma_spec.edition = GearStandardEdition::Agma2101D04Metric;
    let agma_rcpt = evaluate_standard_rating(&agma_spec).unwrap();
    assert!(!agma_rcpt.physically_validated_by_standard);

    // 6. Planetary gearset Willis cross-check + fs-symmetry cyclic load sharing:
    let planetary = PlanetaryGearsetSpec {
        id: "epicyclic_4x".to_string(),
        frame: MachineFrameSpec::default(),
        module_m: 0.003,
        pressure_angle_rad: 20.0_f64.to_radians(),
        face_width_m: 0.025,
        sun_teeth: 18,
        planet_teeth: 18,
        ring_teeth: 54,
        num_planets: 3,
        planet_pinhole_errors_m: vec![0.0, 0.0, 0.0],
        planet_mesh_stiffness_n_per_m: 3.5e8,
    };
    let p_sym = analyze_planetary_gearset(&planetary, 120.0, 100.0, 0.0, &mut || false).unwrap();
    assert!((p_sym.willis_ratio + 1.0 / 3.0).abs() < 1.0e-14);
    assert!((p_sym.fixed_ring_ratio - 4.0).abs() < 1.0e-14);
    assert!(p_sym.constraint_vs_willis_residual < 1.0e-14);
    assert!((p_sym.load_sharing_factor_k_gamma - 1.0).abs() < 1.0e-12);
    assert!(p_sym.cyclic_load_asymmetry < 1.0e-12);

    // Non-zero carrier pinhole error breaks load sharing (K_gamma > 1) and yields positive perturbation bound!
    let mut p_err_spec = planetary.clone();
    p_err_spec.planet_pinhole_errors_m = vec![8.0e-6, -4.0e-6, -4.0e-6];
    let p_asym = analyze_planetary_gearset(&p_err_spec, 120.0, 100.0, 0.0, &mut || false).unwrap();
    assert!(p_asym.load_sharing_factor_k_gamma > 1.1);
    assert!(p_asym.cyclic_load_asymmetry > 0.1 && p_asym.load_sharing_perturbation_bound_m > 0.0);

    // Hostile planetary geometry refusals:
    let mut bad_idx = planetary.clone();
    bad_idx.num_planets = 5; // (18+54)=72 not divisible by 5!
    bad_idx.planet_pinhole_errors_m = vec![0.0; 5];
    assert!(matches!(
        analyze_planetary_gearset(&bad_idx, 120.0, 100.0, 0.0, &mut || false),
        Err(MachineError::UndercutOrInterference { kind: "planetary_assembly_index_mismatch", .. })
    ));
}

#[test]
fn e3_machine_gears_end_to_end_gate() {
    let pair = InvolutePairSpec {
        pinion: standard_spur_gear("pin_20", 20, false),
        wheel: standard_spur_gear("whl_40", 40, false),
        center_distance_override_m: None,
        center_distance_tol_m: 0.00005,
        tooth_thinning_m: 0.00004,
    };
    let c1 = check_involute_conjugacy(&pair, FlankErrorSpec::default(), 1.0e-12, 128, &mut || false).unwrap();
    let c2 = check_involute_conjugacy(&pair, FlankErrorSpec::default(), 1.0e-12, 128, &mut || false).unwrap();
    let replay_exact = c1.receipt.output_digest_hex == c2.receipt.output_digest_hex
        && c1.max_ratio_error.to_bits() == c2.max_ratio_error.to_bits();
    assert!(replay_exact && c1.within_flank_ratio_tolerance);

    // 4/4 hostile refusals:
    // H1: Declared maximum+1 bounds (teeth, mesh samples, planets):
    let mut big_gear = standard_spur_gear("huge", MAX_TEETH + 1, false);
    let h1a = matches!(big_gear.validate(), Err(MachineError::BoundExceeded { .. }));
    big_gear.teeth = 20;
    let h1b = matches!(
        check_involute_conjugacy(&pair, FlankErrorSpec::default(), 1.0e-9, MAX_MESH_SAMPLES + 1, &mut || false),
        Err(MachineError::BoundExceeded { .. })
    );
    let big_plan = PlanetaryGearsetSpec {
        id: "p_big".to_string(),
        frame: MachineFrameSpec::default(),
        module_m: 0.002,
        pressure_angle_rad: 20.0_f64.to_radians(),
        face_width_m: 0.02,
        sun_teeth: 18,
        planet_teeth: 18,
        ring_teeth: 54,
        num_planets: MAX_PLANETS + 1,
        planet_pinhole_errors_m: vec![0.0; MAX_PLANETS + 1],
        planet_mesh_stiffness_n_per_m: 1.0e8,
    };
    let h1c = matches!(
        analyze_planetary_gearset(&big_plan, 100.0, 100.0, 0.0, &mut || false),
        Err(MachineError::BoundExceeded { .. })
    );
    // H2: Frame/unit mismatch refused:
    let mut bad_frame_pair = pair.clone();
    bad_frame_pair.wheel.frame.length_unit = LengthUnit::Millimeters;
    let h2 = matches!(
        analyze_involute_pair(&bad_frame_pair),
        Err(MachineError::FrameOrUnitMismatch { .. })
    );
    // H3: Incomplete definition-only G2 deck refused:
    let h3 = matches!(
        compute_transmission_error(
            &GearTeG2Deck {
                pair: Some(pair.clone()),
                flank_error: None,
                material: Some(steel_material()),
                pinion_torque_nm: Some(100.0),
                support_compliance_m_per_n: Some(1.0e-9),
                declared_uncertainty_rad: 0.0,
            },
            64,
            OrderPhaseConvention::standard_ccw("p"),
            &mut || false
        ),
        Err(MachineError::IncompleteG2Deck { .. })
    );
    // H4: Cooperative cancellation refused:
    let h4 = matches!(
        check_involute_conjugacy(&pair, FlankErrorSpec::default(), 1.0e-12, 128, &mut || true),
        Err(MachineError::Cancelled)
    );
    assert!(h1a && h1b && h1c && h2 && h3 && h4);

    let deck = GearTeG2Deck {
        pair: Some(pair),
        flank_error: Some(FlankErrorSpec::default()),
        material: Some(steel_material()),
        pinion_torque_nm: Some(150.0),
        support_compliance_m_per_n: Some(2.0e-9),
        declared_uncertainty_rad: 1.0e-6,
    };
    let te = compute_transmission_error(
        &deck,
        128,
        OrderPhaseConvention::standard_ccw("pinion"),
        &mut || false,
    )
    .unwrap();
    assert!(PI > 3.0);

    println!(
        "E3_MACHINE_GEARS_OK case=e3.machine_gears seed=0 ratio_err={:.3e} loaded_te_pp={:.3e} replay_exact={replay_exact} hostile_refused=4/4",
        c1.max_ratio_error, te.static_loaded_te_pp_rad
    );
}
