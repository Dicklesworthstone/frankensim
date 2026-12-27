//! Integration tests for bead `frankensim-rc-1109-root-3gc12.29.74`:
//! - Interval-bounded exact 2-D curve-curve contact on unmodified involutes (external & internal)
//! - Flank with known bump -> instantaneous ratio error follows exact slope law
//! - Tooth-count-dependent outline stiffness compared against 2-D plane-strain Q4 FE tooth
//! - Contact ratio and mean mesh stiffness matching published ISO 6336 / Otto et al. (2017) 20T/40T pair
//! - Tip relief lowering loaded/dynamic speed ripple & whine at design load while raising no-load ripple
//! - Helical 3-D helicoidal flank SE(3) verification & axial-sliced stiffness smoothing
//! - Honest ISO 6336 vs AGMA 2101 separation with `standard_conformance_claimed == false`
//! - Spatial families without flank surfaces explicitly returning `"no certificate"`

#![forbid(unsafe_code)]

use core::f64::consts::PI;

use fs_machine::gears::{
    DynamicGearMeshSpec, FlankBump, FlankProfileModification, GearMaterialElastic,
    GearStandardEdition, GearStandardRatingSpec, HelicalGearPairSpec, InvoluteGearSpec,
    InvolutePairSpec, SpatialGearFamily, SpatialGearMeshSpec, analyze_helical_gear_pair,
    analyze_spatial_gear_mesh, certify_flank_curve_contact, evaluate_standard_rating,
    evaluate_tooth_outline_and_fe_stiffness, simulate_tooth_derived_dynamics,
};
use fs_machine::{MachineFrameSpec, OrderPhaseConvention};

fn gallery_20_40_pair() -> InvolutePairSpec {
    // Published benchmark pair matching examples/assemblies/involute_gear_pair.fsim
    // and Otto, Fromberger & Stahl (ICSV24 2017) / ISO 6336 Method C:
    // 20T/40T, m = 2 mm, alpha = 20 deg, b = 15 mm, standard a_w = 60 mm.
    let mk = |id: &str, teeth: usize, is_internal: bool| InvoluteGearSpec {
        id: id.to_owned(),
        frame: MachineFrameSpec::default(),
        teeth,
        module_m: 0.002,
        pressure_angle_rad: 20.0_f64.to_radians(),
        profile_shift: 0.0,
        addendum_coeff: if is_internal { 0.8 } else { 1.0 },
        dedendum_coeff: 1.25,
        face_width_m: 0.015,
        is_internal,
    };
    InvolutePairSpec {
        pinion: mk("pinion_20", 20, false),
        wheel: mk("wheel_40", 40, false),
        center_distance_override_m: None,
        center_distance_tol_m: 0.0,
        tooth_thinning_m: 0.0,
    }
}

fn steel_card() -> GearMaterialElastic {
    GearMaterialElastic {
        youngs_modulus_pa: 206.0e9,
        poisson_ratio: 0.30,
    }
}

#[test]
fn true_involute_external_and_internal_keep_constant_ratio_within_interval_bound() {
    let ext = gallery_20_40_pair();
    let rep_ext = certify_flank_curve_contact(
        &ext,
        &FlankProfileModification::ideal(),
        &FlankProfileModification::ideal(),
        1.0e-10,
        48,
        &mut || false,
    )
    .expect("certify ideal external involute");

    assert_eq!(rep_ext.certificate_status, "certified_interval_flank_sweep");
    assert!(rep_ext.all_samples_krawczyk_certified);
    assert!(rep_ext.ratio_within_tolerance);
    assert!(
        rep_ext.max_certified_ratio_error < 1.0e-11,
        "ideal external involute must hold constant ratio within tight interval bound; got {:e}",
        rep_ext.max_certified_ratio_error
    );
    for (idx, s) in rep_ext.samples.iter().enumerate() {
        assert!(s.krawczyk_certified);
        assert!(
            s.ratio_bound.contains(rep_ext.ideal_ratio),
            "sample {idx} ratio bound [{}, {}] must contain ideal ratio {}",
            s.ratio_bound.lo,
            s.ratio_bound.hi,
            rep_ext.ideal_ratio
        );
        assert!(s.contact_x_bound_m.contains(s.contact_point_m[0]));
        assert!(s.contact_y_bound_m.contains(s.contact_point_m[1]));
        if idx % 12 == 0 {
            eprintln!(
                "EXT sample={idx} theta1={:.6}rad pt=({:.6},{:.6})m ratio={:.12} bound=[{:.12},{:.12}] pos_hw={:.3e}m",
                s.pinion_angle_rad,
                s.contact_point_m[0],
                s.contact_point_m[1],
                s.instantaneous_ratio,
                s.ratio_bound.lo,
                s.ratio_bound.hi,
                s.contact_x_bound_m.radius().max(s.contact_y_bound_m.radius())
            );
        }
    }

    // Internal involute ring pair (20T external pinion inside 60T internal ring):
    let mut ring_pair = gallery_20_40_pair();
    ring_pair.wheel.id = "ring_60".to_owned();
    ring_pair.wheel.teeth = 60;
    ring_pair.wheel.is_internal = true;
    ring_pair.wheel.addendum_coeff = 0.8;
    let rep_int = certify_flank_curve_contact(
        &ring_pair,
        &FlankProfileModification::ideal(),
        &FlankProfileModification::ideal(),
        1.0e-10,
        48,
        &mut || false,
    )
    .expect("certify ideal internal involute");
    assert_eq!(rep_int.certificate_status, "certified_interval_flank_sweep");
    assert!(rep_int.all_samples_krawczyk_certified);
    assert!(rep_int.ratio_within_tolerance);
    assert!(
        rep_int.max_certified_ratio_error < 1.0e-11,
        "ideal internal involute ratio error {:e}",
        rep_int.max_certified_ratio_error
    );
}

#[test]
fn flank_with_known_bump_gives_ratio_error_matching_its_slope() {
    let pair = gallery_20_40_pair();
    // Smooth convex raised-cosine bump centered at u = 0.50 (mid active flank) with
    // half-width w = 0.25 and peak amplitude A = 5 um (sub-critical curvature so single-point
    // contact stays smooth across 100% of the flank).
    // Exact peak slope |d(delta)/du| = 0.5 * A * (pi / w) at u = u0 +/- w/2.
    let amp_m = 5.0e-6;
    let half_w = 0.25;
    let mut bumped = FlankProfileModification::ideal();
    bumped.bumps.push(FlankBump {
        u_center: 0.50,
        half_width: half_w,
        amplitude_m: amp_m,
    });

    let rep = certify_flank_curve_contact(
        &pair,
        &bumped,
        &FlankProfileModification::ideal(),
        1.0e-4,
        96,
        &mut || false,
    )
    .expect("certify bumped flank");

    // Must certify all 96 contact boxes AND detect the ratio violation!
    assert_eq!(rep.certificate_status, "ratio_violation_detected");
    assert!(rep.all_samples_krawczyk_certified);
    assert!(!rep.ratio_within_tolerance);

    // Analytic slope prediction along the line of action:
    //   ds_loa / du = g_alpha (path of contact length),
    //   max |d(delta)/ds_loa| = 0.5 * A * (pi / w) / g_alpha,
    //   leading-order ratio error |i(theta) - i*| ~= i* * |d(delta)/ds_loa|.
    let geom = fs_machine::gears::analyze_involute_pair(&pair).unwrap();
    let max_d_delta_du = 0.5 * amp_m * (PI / half_w);
    let max_slope_loa = max_d_delta_du / geom.path_of_contact_m;
    let predicted_peak_ratio_err = geom.ideal_ratio_mag * max_slope_loa;

    let observed_peak_ratio_err = rep
        .samples
        .iter()
        .map(|s| s.ratio_error.abs())
        .fold(0.0_f64, f64::max);
    let rel_diff = (observed_peak_ratio_err - predicted_peak_ratio_err).abs()
        / predicted_peak_ratio_err;
    eprintln!(
        "BUMP SLOPE CHECK: amp={:.1}um max_slope_loa={:.5} predicted_err={:.6} observed_err={:.6} rel_diff={:.4}",
        amp_m * 1.0e6,
        max_slope_loa,
        predicted_peak_ratio_err,
        observed_peak_ratio_err,
        rel_diff
    );
    assert!(
        rel_diff < 0.05,
        "bumped flank ratio error {observed_peak_ratio_err:.6} must follow slope prediction {predicted_peak_ratio_err:.6} (rel_diff={rel_diff:.4})"
    );

    // Honesty check: a steep 40 um bump crammed into half_width = 0.18 creates a locally concave
    // valley (d2_delta/dt^2 > rb*t) where smooth single-point contact breaks; the Krawczyk
    // certifier MUST refuse to claim full certification instead of faking a pass!
    let mut steep = FlankProfileModification::ideal();
    steep.bumps.push(FlankBump {
        u_center: 0.50,
        half_width: 0.18,
        amplitude_m: 40.0e-6,
    });
    let rep_steep = certify_flank_curve_contact(
        &pair,
        &steep,
        &FlankProfileModification::ideal(),
        1.0e-4,
        96,
        &mut || false,
    )
    .expect("certify steep concave bump");
    assert_eq!(rep_steep.certificate_status, "interval_certification_incomplete");
    assert!(!rep_steep.all_samples_krawczyk_certified);
}

#[test]
fn tooth_outline_stiffness_depends_on_tooth_count_matches_2d_fe_and_published_pair() {
    let pair = gallery_20_40_pair();
    let mat = steel_card();
    let stiff = evaluate_tooth_outline_and_fe_stiffness(&pair, mat, 0.004, 0.006, 128, &mut || false)
        .expect("tooth outline + 2D FE stiffness");

    assert!(stiff.depends_on_tooth_count);
    // Published exact contact ratio for 20T/40T 20-deg full-depth spur pair: eps_alpha = 1.6352.
    assert!(
        (stiff.transverse_contact_ratio - 1.6352).abs() < 0.002,
        "contact ratio mismatch: {}",
        stiff.transverse_contact_ratio
    );
    // Published ISO 6336:1996 Method C / Otto et al. (ICSV24 2017) mean stiffness per face width:
    // c_gamma = 20 N/(mm*um) = 20e9 N/m^2 -> k_mean = 3.0e8 N/m for b = 15 mm.
    // ISO 6336-1:2019 Method B for solid 20T/40T steel gives ~19-22 N/(mm*um) (~2.85e8 - 3.30e8 N/m).
    let c_gamma_n_per_mm_um = stiff.mean_fe_2d_stiffness_per_width_n_per_m2 * 1.0e-9;
    eprintln!(
        "20T/40T STIFFNESS: eps_alpha={:.4} mean_analytic={:.4e} N/m mean_fe2d={:.4e} N/m c_gamma_fe={:.2} N/(mm*um) mean_rel_err={:.3} max_rel_err={:.3} fe_mesh={:?}",
        stiff.transverse_contact_ratio,
        stiff.mean_analytic_stiffness_n_per_m,
        stiff.mean_fe_2d_stiffness_n_per_m,
        c_gamma_n_per_mm_um,
        stiff.mean_relative_error_vs_fe_2d,
        stiff.max_relative_error_vs_fe_2d,
        stiff.fe_2d_mesh_size
    );
    assert!(
        (14.0..=26.0).contains(&c_gamma_n_per_mm_um),
        "2-D FE tooth mean stiffness per width {c_gamma_n_per_mm_um:.2} N/(mm*um) out of published ISO 6336 band around 20 N/(mm*um)"
    );
    // Analytic tooth-outline + Sainsot-Velex formula must agree closely with 2-D Q6 FE over the cycle:
    assert!(
        stiff.mean_relative_error_vs_fe_2d < 0.18,
        "analytic vs 2-D FE discrepancy too large: {:.3}",
        stiff.mean_relative_error_vs_fe_2d
    );
    assert!(stiff.fe_2d_stiffness_fluctuation_n_per_m > 0.15 * stiff.mean_fe_2d_stiffness_n_per_m);

    // Tooth-count sensitivity proof: 18T/18T pair has visibly narrower root & lower single-tooth
    // stiffness than a 60T/60T pair of identical module, pressure angle, and face width!
    let mk_sym = |z: usize| InvolutePairSpec {
        pinion: InvoluteGearSpec {
            id: format!("p_{z}"),
            teeth: z,
            ..pair.pinion.clone()
        },
        wheel: InvoluteGearSpec {
            id: format!("w_{z}"),
            teeth: z,
            ..pair.wheel.clone()
        },
        center_distance_override_m: None,
        center_distance_tol_m: 0.0,
        tooth_thinning_m: 0.0,
    };
    let s18 = evaluate_tooth_outline_and_fe_stiffness(&mk_sym(18), mat, 0.004, 0.004, 64, &mut || false)
        .unwrap();
    let s60 = evaluate_tooth_outline_and_fe_stiffness(&mk_sym(60), mat, 0.020, 0.020, 64, &mut || false)
        .unwrap();
    let k18_mid = s18.sample_single_pair_stiffness(0.5, true);
    let k60_mid = s60.sample_single_pair_stiffness(0.5, true);
    eprintln!(
        "TOOTH COUNT EFFECT: z=18 k_single={:.4e} N/m vs z=60 k_single={:.4e} N/m (ratio={:.3})",
        k18_mid,
        k60_mid,
        k60_mid / k18_mid
    );
    assert!(
        k60_mid > k18_mid * 1.05,
        "60T gear teeth must be measurably stiffer than 18T teeth of same module ({k60_mid:.3e} vs {k18_mid:.3e})"
    );
}

#[test]
fn tip_relief_lowers_ripple_and_whine_at_design_load_and_raises_it_at_no_load() {
    let pair = gallery_20_40_pair();
    let mat = steel_card();
    // Solid A36 steel gear inertias matching examples/assemblies/involute_gear_pair.fsim:
    let rho = 7850.0_f64;
    let b = 0.015_f64;
    let j1 = 0.5 * rho * PI * b * (0.020_f64.powf(4.0) - 0.004_f64.powf(4.0));
    let j2 = 0.5 * rho * PI * b * (0.040_f64.powf(4.0) - 0.006_f64.powf(4.0));

    // Design torque T1 = 80 N*m -> F_n = T1 / r_b1 ~= 4,257 N -> single-tooth deflection ~ 20 um.
    // Long linear tip relief (Harris/Munro optimum) starting inside the HPSTC boundary at u_start = 0.58
    // with C_a = 14 um on both pinion and wheel:
    //   - At design load (80 N*m): cancels the double-to-single stiffness transition -> lower loaded TE,
    //     lower dynamic speed ripple, and lower GMF whine amplitude!
    //   - At no load (0 N*m): relief inside the single-tooth zone creates nonzero unloaded kinematic
    //     ripple (> 0), whereas unmodified involutes have identically 0 unloaded ripple!
    let design_torque = 80.0_f64;
    let ideal_mod = FlankProfileModification::ideal();
    let relieved_mod = FlankProfileModification::with_tip_relief(14.0e-6, 0.58, 1.0);

    let run_case = |torque_nm: f64, mod1: &FlankProfileModification, mod2: &FlankProfileModification| {
        let spec = DynamicGearMeshSpec {
            pair: pair.clone(),
            pinion_mod: mod1.clone(),
            wheel_mod: mod2.clone(),
            material: mat,
            pinion_bore_radius_m: 0.004,
            wheel_bore_radius_m: 0.006,
            pinion_torque_nm: torque_nm,
            pinion_speed_rad_s: 120.0,
            pinion_inertia_kg_m2: j1,
            wheel_inertia_kg_m2: j2,
            mesh_damping_ratio: 0.06,
            support_compliance_m_per_n: 0.0,
            use_fe_2d_stiffness: true,
        };
        simulate_tooth_derived_dynamics(
            &spec,
            64,
            OrderPhaseConvention::standard_ccw("pinion"),
            &mut || false,
        )
        .expect("simulate tooth derived dynamics")
    };

    let base_loaded = run_case(design_torque, &ideal_mod, &ideal_mod);
    let relief_loaded = run_case(design_torque, &relieved_mod, &relieved_mod);

    eprintln!(
        "DESIGN LOAD (80 Nm): unmodified static_pp={:.3e}rad dyn_pp={:.3e}rad speed_ripple={:.4}rad/s whine_rms={:.3e}rad | relieved static_pp={:.3e}rad dyn_pp={:.3e}rad speed_ripple={:.4}rad/s whine_rms={:.3e}rad",
        base_loaded.static_loaded_te_pp_rad,
        base_loaded.dynamic_te_pp_rad,
        base_loaded.driven_speed_ripple_pp_rad_s,
        base_loaded.whine_gmf_rms_rad,
        relief_loaded.static_loaded_te_pp_rad,
        relief_loaded.dynamic_te_pp_rad,
        relief_loaded.driven_speed_ripple_pp_rad_s,
        relief_loaded.whine_gmf_rms_rad,
    );
    eprintln!(
        "NO LOAD (0 Nm): unmodified unloaded_pp={:.3e}rad vs relieved unloaded_pp={:.3e}rad",
        base_loaded.unloaded_te_pp_rad,
        relief_loaded.unloaded_te_pp_rad
    );

    // 1. At design load: tip relief MUST lower static loaded TE ripple, dynamic speed ripple, and whine!
    assert!(
        relief_loaded.static_loaded_te_pp_rad < base_loaded.static_loaded_te_pp_rad * 0.85,
        "tip relief must lower static loaded TE ripple at design load ({:.3e} vs {:.3e})",
        relief_loaded.static_loaded_te_pp_rad,
        base_loaded.static_loaded_te_pp_rad
    );
    assert!(
        relief_loaded.driven_speed_ripple_pp_rad_s < base_loaded.driven_speed_ripple_pp_rad_s * 0.90,
        "tip relief must lower dynamic speed ripple at design load ({:.4} vs {:.4})",
        relief_loaded.driven_speed_ripple_pp_rad_s,
        base_loaded.driven_speed_ripple_pp_rad_s
    );
    assert!(
        relief_loaded.whine_gmf_rms_rad < base_loaded.whine_gmf_rms_rad * 0.90,
        "tip relief must lower dynamic GMF whine RMS at design load ({:.3e} vs {:.3e})",
        relief_loaded.whine_gmf_rms_rad,
        base_loaded.whine_gmf_rms_rad
    );

    // 2. At no load: tip relief MUST raise unloaded ripple compared to unmodified involute!
    assert!(base_loaded.unloaded_te_pp_rad < 1.0e-14);
    assert!(
        relief_loaded.unloaded_te_pp_rad > 1.0e-5,
        "long tip relief must raise no-load ripple above unmodified involute ({:.3e})",
        relief_loaded.unloaded_te_pp_rad
    );
    // Verify light-load (1 N*m) dynamic ripple is ALSO higher with tip relief than unmodified:
    let base_light = run_case(1.0, &ideal_mod, &ideal_mod);
    let relief_light = run_case(1.0, &relieved_mod, &relieved_mod);
    assert!(
        relief_light.static_loaded_te_pp_rad > base_light.static_loaded_te_pp_rad * 2.0,
        "at very light load tip relief must raise ripple ({:.3e} vs {:.3e})",
        relief_light.static_loaded_te_pp_rad,
        base_light.static_loaded_te_pp_rad
    );
}

#[test]
fn helical_flank_certifies_and_smooths_stiffness_while_unmodeled_families_and_standards_stay_honest() {
    let mat = steel_card();
    let hel = HelicalGearPairSpec {
        id: "hel_20_40".to_owned(),
        frame: MachineFrameSpec::default(),
        normal_module_m: 0.002,
        normal_pressure_angle_rad: 20.0_f64.to_radians(),
        helix_angle_rad: 20.0_f64.to_radians(),
        pinion_teeth: 20,
        wheel_teeth: 40,
        face_width_m: 0.020,
        pinion_profile_shift: 0.0,
        wheel_profile_shift: 0.0,
        is_internal: false,
        pinion_mod: FlankProfileModification::ideal(),
        wheel_mod: FlankProfileModification::ideal(),
    };
    let hrep = analyze_helical_gear_pair(&hel, mat, 0.004, 0.006, 120.0, 64, 16, &mut || false)
        .expect("analyze helical gear pair");
    assert_eq!(hrep.certificate_status, "certified_helicoidal_involute_flank");
    assert!(hrep.max_se3_meshing_residual_m_s < 1.0e-12);
    assert!(hrep.overlap_ratio_beta > 1.0, "eps_beta={}", hrep.overlap_ratio_beta);
    assert!(hrep.total_contact_ratio > hrep.transverse_contact_ratio + 1.0);
    // Helical overlap ratio > 1 dramatically smooths stiffness fluctuation relative to spur!
    let rel_fluc = hrep.stiffness_fluctuation_n_per_m / hrep.mean_stiffness_n_per_m;
    let spur = evaluate_tooth_outline_and_fe_stiffness(
        &gallery_20_40_pair(),
        mat,
        0.004,
        0.006,
        64,
        &mut || false,
    )
    .unwrap();
    let spur_rel_fluc = spur.fe_2d_stiffness_fluctuation_n_per_m / spur.mean_fe_2d_stiffness_n_per_m;
    eprintln!(
        "HELICAL VS SPUR FLUCTUATION: helical rel_fluc={:.4} (eps_beta={:.3}) vs spur rel_fluc={:.4}",
        rel_fluc, hrep.overlap_ratio_beta, spur_rel_fluc
    );
    assert!(
        rel_fluc < spur_rel_fluc * 0.40,
        "helical overlap must strongly smooth mesh stiffness fluctuation ({rel_fluc:.4} vs {spur_rel_fluc:.4})"
    );

    // Families without an explicit flank surface MUST say "no certificate":
    for fam in [
        SpatialGearFamily::StraightBevel,
        SpatialGearFamily::SpiralBevel,
        SpatialGearFamily::Hypoid,
        SpatialGearFamily::WormCrossedAxis,
        SpatialGearFamily::FaceGear,
        SpatialGearFamily::Noncircular,
        SpatialGearFamily::StrainWaveHarmonic,
    ] {
        let sp = SpatialGearMeshSpec {
            id: format!("fam_{fam:?}"),
            frame: MachineFrameSpec::default(),
            family: fam,
            axis_1: [0.0, 0.0, 1.0],
            axis_2: [1.0, 0.0, 0.0],
            axis_offset_m: [0.0, 0.01, 0.0],
            omega_1_rad_s: 100.0,
            speed_ratio_omega1_over_omega2: -2.0,
            contact_point_m: [0.04, 0.0, 0.04],
            helix_or_spiral_angle_rad: 0.3,
            normal_pressure_angle_rad: 20.0_f64.to_radians(),
            cutter_tool_id: "nominal".to_owned(),
            lead_crown_m: 0.0,
            profile_crown_m: 0.0,
        };
        let out = analyze_spatial_gear_mesh(&sp).unwrap();
        assert_eq!(out.certificate_status, "no certificate");
    }

    // ISO 6336 vs AGMA 2101-D04: distinct formulas and NO unearned conformance claim!
    let pair = gallery_20_40_pair();
    let iso_spec = GearStandardRatingSpec {
        edition: GearStandardEdition::Iso6336Ed2019MethodB,
        pair: pair.clone(),
        tangential_force_n: 2_500.0,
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
    let mut agma_spec = iso_spec.clone();
    agma_spec.edition = GearStandardEdition::Agma2101D04Metric;
    let iso = evaluate_standard_rating(&iso_spec).unwrap();
    let agma = evaluate_standard_rating(&agma_spec).unwrap();
    assert!(!iso.standard_conformance_claimed);
    assert!(!agma.standard_conformance_claimed);
    assert!(!iso.physically_validated_by_standard);
    assert!(!agma.physically_validated_by_standard);
    assert!(iso.agma_bending_geometry_factor_yj.is_none());
    assert!(agma.agma_bending_geometry_factor_yj.is_some());
    assert!(agma.agma_pitting_geometry_factor_zi.is_some());
    assert!(
        (iso.contact_stress_pa - agma.contact_stress_pa).abs() > 1.0e5,
        "ISO 6336 (with Z_eps) and AGMA 2101-D04 (with Z_I) must evaluate their own distinct formulas"
    );
}
