//! Analytical, conservation, and behavioral tests for `fs_solid::cutting`
//! (`BladeCuttingComponent`, commercial rotary slicer, `GraterShredderComponent`,
//! and `ComminutionBatchComponent` — KM5.1).

use std::collections::BTreeMap;
use std::f64::consts::PI;

use fs_blake3::hash_domain;
use fs_evidence::ValidityDomain;
use fs_matdb::{ConstitutiveModelCard, InitialStatePolicy, LawId, LawParameter, Provenance};
use fs_math::det;
use fs_qty::Dims;
use fs_solid::cutting::{
    ATKINS_CUTTING_LAW_ID, BladeCuttingComponent, BladeCuttingState, BladeGeometry,
    ComminutionBatchComponent, ComminutionBatchConfig, ComminutionBatchState, CutStepInput,
    CuttingError, FoodCuttingParams, GraterShredderComponent, GraterShredderConfig,
    GraterShredderState, GraterStepInput, RotarySlicerConfig,
};

fn raw_carrot_params() -> FoodCuttingParams {
    FoodCuttingParams {
        fracture_toughness_gc_j_m2: 240.0,
        shear_yield_k_pa: 420_000.0,
        youngs_modulus_e_pa: 8.5e6,
        flank_friction_mu: 0.28,
        archard_wear_coeff_inv_pa: 1.4e-13,
        edge_radius_ref_m: 5.0e-6,
        taylor_quinney_beta: 0.85,
        density_kg_m3: 1_040.0,
        specific_heat_j_kg_k: 3_890.0,
        thermal_conductivity_w_m_k: 0.56,
        water_mass_fraction: 0.883,
        fat_melt_temp_k: 330.0,
    }
}

fn cooked_beef_params() -> FoodCuttingParams {
    FoodCuttingParams {
        fracture_toughness_gc_j_m2: 620.0,
        shear_yield_k_pa: 54_000.0,
        youngs_modulus_e_pa: 480_000.0,
        flank_friction_mu: 0.26,
        archard_wear_coeff_inv_pa: 6.5e-14,
        edge_radius_ref_m: 5.0e-6,
        taylor_quinney_beta: 0.85,
        density_kg_m3: 1_050.0,
        specific_heat_j_kg_k: 3_400.0,
        thermal_conductivity_w_m_k: 0.45,
        water_mass_fraction: 0.65,
        fat_melt_temp_k: 305.15,
    }
}

fn chef_knife_geometry() -> BladeGeometry {
    BladeGeometry {
        half_wedge_angle_rad: 10.0 * PI / 180.0,
        initial_edge_radius_m: 5.0e-6,
        blade_chord_m: 0.005,
        bruising_release_fraction: 0.75,
    }
}

#[test]
fn g1_atkins_analytical_slice_push_curve_and_exact_energy_closure() {
    let food = raw_carrot_params();
    let geom = chef_knife_geometry();
    let blade = BladeCuttingComponent::new(geom, food).expect("valid blade");

    let w = 0.04;
    let d = 0.04;
    let v_push = 0.05;
    let xis = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0];
    let mut prev_push_force = f64::INFINITY;

    for xi in xis {
        let mut state = BladeCuttingState::fresh(geom.initial_edge_radius_m).expect("fresh state");
        let input = CutStepInput {
            cut_width_m: w,
            cut_depth_m: d,
            v_push_m_s: v_push,
            v_slice_m_s: xi * v_push,
            food_temp_k: 293.15,
            piece_mass_kg: 0.12,
        };
        let out = blade.execute_cut(&mut state, &input).expect("cut succeeds");

        let exact_push = blade.analytical_push_force_n(w, geom.initial_edge_radius_m, xi);
        let exact_slice = blade.analytical_slice_force_n(w, geom.initial_edge_radius_m, xi);
        assert!(
            (out.push_force_n - exact_push).abs() <= 1e-12 * exact_push.max(1.0),
            "xi={xi}: push force drift {} vs {exact_push}",
            out.push_force_n
        );
        assert!(
            (out.slice_force_n - exact_slice).abs() <= 1e-12 * exact_slice.max(1.0),
            "xi={xi}: slice force drift {} vs {exact_slice}",
            out.slice_force_n
        );
        assert!(
            out.push_force_n < prev_push_force,
            "Atkins F_push must drop monotonically with xi: {} >= {prev_push_force}",
            out.push_force_n
        );
        prev_push_force = out.push_force_n;

        // Verify exact force-displacement work identity & Round-2 Physics #8 energy closure.
        let w_force = out.push_force_n * d + out.slice_force_n * (xi * d);
        let w_mech = out.energy.total_mechanical_work_j;
        assert!(
            (w_force - w_mech).abs() <= 1e-12 * w_mech,
            "work identity mismatch at xi={xi}: {w_force} vs {w_mech}"
        );
        assert!(
            out.energy.closure_residual_j() <= 1e-12 * w_mech,
            "Round-2 #8 closure residual too large: {}",
            out.energy.closure_residual_j()
        );
    }
}

#[test]
fn archard_dulling_increases_force_bruising_moisture_and_crushing_regime() {
    let food = raw_carrot_params();
    let geom = chef_knife_geometry();
    let blade = BladeCuttingComponent::new(geom, food).expect("valid blade");
    let mut state = BladeCuttingState::fresh(geom.initial_edge_radius_m).expect("fresh state");

    let stroke = CutStepInput {
        cut_width_m: 0.04,
        cut_depth_m: 0.05,
        v_push_m_s: 0.06,
        v_slice_m_s: 0.12,
        food_temp_k: 293.15,
        piece_mass_kg: 0.15,
    };
    let first = blade.execute_cut(&mut state, &stroke).expect("first cut");
    let mut prev_rho = state.edge_radius_m;
    let mut prev_force = first.push_force_n;
    let mut prev_moisture = first.bruised_moisture_kg;

    for _ in 0..400 {
        let out = blade.execute_cut(&mut state, &stroke).expect("cut");
        assert!(
            state.edge_radius_m > prev_rho,
            "Archard wear must increase rho"
        );
        assert!(
            out.push_force_n > prev_force,
            "dulling must raise push force"
        );
        assert!(
            out.bruised_moisture_kg > prev_moisture,
            "dulling must increase cellular-bruising free-moisture release"
        );
        prev_rho = state.edge_radius_m;
        prev_force = out.push_force_n;
        prev_moisture = out.bruised_moisture_kg;
    }
    assert!(!first.energy.blunt_crushing_regime);

    // State charter word codec roundtrip must be bit-identical.
    let mut words = Vec::new();
    state.encode_state(&mut words);
    let decoded = BladeCuttingState::decode_state(&words).expect("decode blade state");
    assert_eq!(decoded, state);

    // Force a severely dulled blade past rho_crit and verify blunt crushing regime flag.
    let mut blunt = BladeCuttingState::fresh(food.critical_tip_radius_m() * 1.5).expect("blunt");
    let blunt_out = blade.execute_cut(&mut blunt, &stroke).expect("blunt cut");
    assert!(blunt_out.energy.blunt_crushing_regime);
    assert!(blunt_out.push_force_n > first.push_force_n);
}

#[test]
fn rotary_slicer_monodisperse_slab_and_fat_smear_threshold() {
    let food = cooked_beef_params();
    let geom = BladeGeometry {
        half_wedge_angle_rad: 12.0 * PI / 180.0,
        initial_edge_radius_m: 5.0e-6,
        blade_chord_m: 0.005,
        bruising_release_fraction: 0.6,
    };
    let slicer = BladeCuttingComponent::new(geom, food).expect("valid slicer");

    // Chilled product with sharp blade: high xi >> 10, clean monodisperse 2 mm slab, no smearing.
    let mut sharp_state = BladeCuttingState::fresh(5.0e-6).expect("sharp");
    let chilled_cfg = RotarySlicerConfig {
        blade_radius_m: 0.15,
        blade_rpm: 280.0,
        carriage_velocity_m_s: 0.12,
        dial_thickness_m: 0.002,
        product_width_m: 0.12,
        product_height_m: 0.08,
        food_temp_k: 275.15,
    };
    let chilled = slicer
        .execute_rotary_slice(&mut sharp_state, &chilled_cfg)
        .expect("chilled slice");
    assert!(chilled.cut.slice_push_ratio > 30.0);
    assert!((chilled.slab_thickness_m - 0.002).abs() <= 1e-12);
    assert!((chilled.characteristic_length_m - 0.002).abs() <= 1e-12);
    assert!(!chilled.fat_smearing_predicted);
    assert!(chilled.cut.energy.closure_residual_j() <= 1e-11);

    // Warm product with fast dull blade: flank friction drives T_surf > T_fat_melt -> fat smearing!
    let mut dull_state = BladeCuttingState::fresh(40.0e-6).expect("dull");
    let warm_cfg = RotarySlicerConfig {
        blade_radius_m: 0.15,
        blade_rpm: 420.0,
        carriage_velocity_m_s: 0.06,
        dial_thickness_m: 0.002,
        product_width_m: 0.12,
        product_height_m: 0.08,
        food_temp_k: 295.15,
    };
    let warm = slicer
        .execute_rotary_slice(&mut dull_state, &warm_cfg)
        .expect("warm slice");
    assert!(warm.cut.slice_push_ratio > 100.0);
    assert!(warm.fat_smearing_predicted);
    assert!(warm.cut.cut_surface_temp_k > food.fat_melt_temp_k);
}

#[test]
fn grater_warm_mozzarella_clumping_vs_chilled_parmesan_clean_shred() {
    let cfg = GraterShredderConfig {
        hole_radius_m: 0.002,
        active_tooth_count: 24,
        tooth_half_wedge_angle_rad: 15.0 * PI / 180.0,
        initial_tooth_radius_m: 25.0e-6,
        tooth_flank_length_m: 0.002,
        shred_length_m: 0.04,
    };

    let parmesan = FoodCuttingParams {
        fracture_toughness_gc_j_m2: 32.0,
        shear_yield_k_pa: 45_000.0,
        youngs_modulus_e_pa: 900_000.0,
        flank_friction_mu: 0.34,
        archard_wear_coeff_inv_pa: 2.0e-14,
        edge_radius_ref_m: 5.0e-6,
        taylor_quinney_beta: 0.85,
        density_kg_m3: 1_180.0,
        specific_heat_j_kg_k: 2_200.0,
        thermal_conductivity_w_m_k: 0.32,
        water_mass_fraction: 0.29,
        fat_melt_temp_k: 311.15,
    };
    let mozzarella = FoodCuttingParams {
        fracture_toughness_gc_j_m2: 18.0,
        shear_yield_k_pa: 18_000.0,
        youngs_modulus_e_pa: 280_000.0,
        flank_friction_mu: 0.55,
        archard_wear_coeff_inv_pa: 1.5e-14,
        edge_radius_ref_m: 5.0e-6,
        taylor_quinney_beta: 0.85,
        density_kg_m3: 1_080.0,
        specific_heat_j_kg_k: 3_100.0,
        thermal_conductivity_w_m_k: 0.36,
        water_mass_fraction: 0.48,
        fat_melt_temp_k: 302.15,
    };

    let parm_grater = GraterShredderComponent::new(cfg, parmesan).expect("parm grater");
    let mut parm_state = GraterShredderState::fresh(cfg.initial_tooth_radius_m).expect("state");
    let parm_out = parm_grater
        .execute_shred(
            &mut parm_state,
            &GraterStepInput {
                mass_kg: 0.25,
                feed_velocity_m_s: 0.08,
                tangential_velocity_m_s: 5.2,
                food_temp_k: 277.15,
            },
        )
        .expect("chilled parmesan shred");
    assert!((parm_out.shred_characteristic_length_m - 0.001).abs() <= 1e-12);
    assert!((parm_out.surface_to_volume_inv_m - (1_000.0 + 50.0)).abs() <= 1e-9);
    assert!(!parm_out.melting_clumping_predicted);
    assert!(parm_out.energy.closure_residual_j() <= 1e-11);

    let mozz_grater = GraterShredderComponent::new(cfg, mozzarella).expect("mozz grater");
    let mut mozz_state = GraterShredderState::fresh(cfg.initial_tooth_radius_m).expect("state");
    let mozz_out = mozz_grater
        .execute_shred(
            &mut mozz_state,
            &GraterStepInput {
                mass_kg: 0.25,
                feed_velocity_m_s: 0.08,
                tangential_velocity_m_s: 5.2,
                food_temp_k: 297.15,
            },
        )
        .expect("warm mozzarella shred");
    assert!(mozz_out.melting_clumping_predicted);
    assert!(mozz_out.tooth_flank_peak_temp_k > mozzarella.fat_melt_temp_k);
    assert!(mozz_out.energy.closure_residual_j() <= 1e-11);

    let mut words = Vec::new();
    mozz_state.encode_state(&mut words);
    assert_eq!(
        GraterShredderState::decode_state(&words).expect("decode grater state"),
        mozz_state
    );
}

#[test]
fn sblade_population_balance_psd_mass_closure_and_shear_heating() {
    let food = raw_carrot_params();
    let cfg = ComminutionBatchConfig {
        bin_diameters_m: vec![0.00025, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032],
        selection_rate_ref_inv_s: 0.35,
        selection_ref_diameter_m: 0.016,
        selection_exponent: 1.2,
        breakage_phi: 0.55,
        breakage_gamma: 0.85,
        breakage_beta: 2.6,
        shaft_rpm: 1_725.0,
        shaft_power_w: 1_500.0,
        mechanical_efficiency: 0.78,
        thermal_degradation_limit_k: 313.15,
    };
    let proc = ComminutionBatchComponent::new(cfg, food).expect("valid processor");
    assert!(proc.max_breakage_column_error() <= 1e-14);

    let initial_masses = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.5, 0.8];
    let m0 = 1.5;
    let mut state = ComminutionBatchState::new(initial_masses, 295.15).expect("init state");
    let m_init = proc.metrics(&state).expect("init metrics");
    let mut prev_d32 = m_init.d32_m;
    let mut prev_av = m_init.surface_to_volume_inv_m;

    let mut last_out = None;
    for _ in 0..24 {
        let out = proc.step(&mut state, 5.0).expect("step");
        assert!(
            out.relative_mass_error <= 1e-12,
            "mass drift {}",
            out.relative_mass_error
        );
        assert!(out.metrics.d32_m < prev_d32, "Sauter diameter must shrink");
        assert!(
            out.metrics.surface_to_volume_inv_m > prev_av,
            "A/V must grow"
        );
        assert!(
            ((out.thermal_heat_j + out.fracture_work_j) - out.mechanical_work_j).abs()
                <= 1e-11 * out.mechanical_work_j
        );
        prev_d32 = out.metrics.d32_m;
        prev_av = out.metrics.surface_to_volume_inv_m;
        last_out = Some(out);
    }

    let final_out = last_out.expect("ran steps");
    assert!((state.total_mass_kg() - m0).abs() / m0 <= 1e-12);
    assert!(final_out.metrics.d50_m < m_init.d50_m);
    assert!(final_out.metrics.characteristic_length_m < m_init.characteristic_length_m);
    assert!(
        final_out.thermal_degradation_exceeded,
        "120 s of 1.5 kW shear heating should cross 40 C degradation limit: T={} K",
        final_out.temperature_k
    );

    let mut words = Vec::new();
    state.encode_state(&mut words);
    let decoded = ComminutionBatchState::decode_state(&words).expect("decode batch state");
    assert_eq!(decoded, state);
}

fn raw_potato_atkins_card() -> ConstitutiveModelCard {
    let src = hash_domain("org.frankensim.test.cutting", b"atkins-card");
    ConstitutiveModelCard {
        law: LawId(ATKINS_CUTTING_LAW_ID.to_string()),
        law_version: 1,
        parameters: BTreeMap::from([
            (
                "fracture_toughness_gc".to_string(),
                LawParameter {
                    value: 165.0,
                    dims: Dims([0, 1, -2, 0, 0, 0]),
                },
            ),
            (
                "shear_yield_k".to_string(),
                LawParameter {
                    value: 280_000.0,
                    dims: Dims([-1, 1, -2, 0, 0, 0]),
                },
            ),
            (
                "youngs_modulus_e".to_string(),
                LawParameter {
                    value: 4.2e6,
                    dims: Dims([-1, 1, -2, 0, 0, 0]),
                },
            ),
            (
                "flank_friction_mu".to_string(),
                LawParameter {
                    value: 0.30,
                    dims: Dims::NONE,
                },
            ),
            (
                "archard_wear_coeff".to_string(),
                LawParameter {
                    value: 8.0e-14,
                    dims: Dims([1, -1, 2, 0, 0, 0]),
                },
            ),
            (
                "edge_radius_ref_m".to_string(),
                LawParameter {
                    value: 5.0e-6,
                    dims: Dims([1, 0, 0, 0, 0, 0]),
                },
            ),
        ]),
        state_schema_version: 0,
        initial_state: InitialStatePolicy::ZeroInternalState,
        validity: ValidityDomain::unconstrained().with("T", 273.15, 313.15),
        sources: vec![src],
        provenance: Provenance {
            source: "KM0.4 raw_potato Atkins fixture".to_string(),
            license: "CC0-1.0".to_string(),
            artifact: Some(src),
        },
    }
}

#[test]
fn matdb_atkins_card_adapter_and_planted_negative_refusals() {
    let card = raw_potato_atkins_card();
    let potato =
        FoodCuttingParams::from_matdb_card(&card, 1_080.0, 3_600.0, 0.55, 0.786, 330.0, 0.85)
            .expect("valid KM0.4 card");
    assert!((potato.uniaxial_yield_pa() - det::sqrt(3.0) * 280_000.0).abs() <= 1e-6);

    // Planted negatives: wrong law ID, invalid dial thickness, NaN push velocity, bad state codec.
    let mut wrong_law = card;
    wrong_law.law = LawId("wrong-law".to_string());
    assert!(matches!(
        FoodCuttingParams::from_matdb_card(&wrong_law, 1_080.0, 3_600.0, 0.55, 0.786, 330.0, 0.85),
        Err(CuttingError::InvalidMaterialCard { .. })
    ));

    let blade = BladeCuttingComponent::new(chef_knife_geometry(), potato).expect("blade");
    let mut state = BladeCuttingState::fresh(5.0e-6).expect("state");
    assert!(matches!(
        blade.execute_cut(
            &mut state,
            &CutStepInput {
                cut_width_m: 0.04,
                cut_depth_m: 0.04,
                v_push_m_s: f64::NAN,
                v_slice_m_s: 0.1,
                food_temp_k: 293.15,
                piece_mass_kg: 0.1,
            },
        ),
        Err(CuttingError::InvalidInput {
            field: "v_push_m_s",
            ..
        })
    ));

    assert!(matches!(
        blade.execute_rotary_slice(
            &mut state,
            &RotarySlicerConfig {
                blade_radius_m: 0.15,
                blade_rpm: 300.0,
                carriage_velocity_m_s: 0.1,
                dial_thickness_m: 0.025, // > 15 mm ceiling
                product_width_m: 0.1,
                product_height_m: 0.08,
                food_temp_k: 280.0,
            },
        ),
        Err(CuttingError::InvalidInput {
            field: "dial_thickness_m",
            ..
        })
    ));

    assert!(matches!(
        BladeCuttingState::decode_state(&[0, 1]),
        Err(CuttingError::StateDecode { .. })
    ));
    assert!(matches!(
        ComminutionBatchComponent::new(
            ComminutionBatchConfig {
                bin_diameters_m: vec![0.01, 0.005], // descending -> refuse
                selection_rate_ref_inv_s: 0.3,
                selection_ref_diameter_m: 0.01,
                selection_exponent: 1.0,
                breakage_phi: 0.5,
                breakage_gamma: 0.8,
                breakage_beta: 2.0,
                shaft_rpm: 1_725.0,
                shaft_power_w: 1_000.0,
                mechanical_efficiency: 0.75,
                thermal_degradation_limit_k: 313.15,
            },
            potato,
        ),
        Err(CuttingError::InvalidInput {
            field: "bin_diameters_m",
            ..
        })
    ));
}
