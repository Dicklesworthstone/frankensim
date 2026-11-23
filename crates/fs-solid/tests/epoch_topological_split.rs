//! Feature-gated `[F]` topological split tests (`required-features = ["cutting-split"]`,
//! KM5.1): deterministic `1 -> 2 -> 4 -> 8` planar cuts across KM6.2 epoch boundaries
//! conserving exact mass, moisture, elements, kinetic energy, and Round-2 Physics #8
//! enthalpy/work accounting.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use fs_solid::cutting::{
    BladeCuttingComponent, BladeCuttingState, BladeGeometry, CuttingError, EpochTopologicalSplit,
    FoodCuttingParams, FoodPieceState, SplitAxis, SplitPlaneSpec,
};

fn potato_cutting_params() -> FoodCuttingParams {
    FoodCuttingParams {
        fracture_toughness_gc_j_m2: 165.0,
        shear_yield_k_pa: 280_000.0,
        youngs_modulus_e_pa: 4.2e6,
        flank_friction_mu: 0.30,
        archard_wear_coeff_inv_pa: 8.0e-14,
        edge_radius_ref_m: 5.0e-6,
        taylor_quinney_beta: 0.85,
        density_kg_m3: 1_080.0,
        specific_heat_j_kg_k: 3_600.0,
        thermal_conductivity_w_m_k: 0.55,
        water_mass_fraction: 0.786,
        fat_melt_temp_k: 330.0,
    }
}

fn cube_piece() -> FoodPieceState {
    let side = 0.08_f64;
    let mass_kg = side * side * side * 1_080.0;
    let t0 = 293.15;
    let cp = 3_600.0;
    FoodPieceState {
        piece_id: "potato_cube".to_string(),
        dims_m: [side, side, side],
        mass_kg,
        moisture_mass_kg: mass_kg * 0.786,
        enthalpy_j: mass_kg * cp * (t0 - 273.15),
        kinetic_energy_j: 0.025,
        temperature_k: t0,
        specific_heat_j_kg_k: cp,
        elements_mol: BTreeMap::from([
            ("C".to_string(), 4.2),
            ("H".to_string(), 55.8),
            ("O".to_string(), 27.6),
            ("N".to_string(), 0.14),
        ]),
    }
}

fn knife_component() -> BladeCuttingComponent {
    BladeCuttingComponent::new(
        BladeGeometry {
            half_wedge_angle_rad: 10.0 * PI / 180.0,
            initial_edge_radius_m: 5.0e-6,
            blade_chord_m: 0.005,
            bruising_release_fraction: 0.7,
        },
        potato_cutting_params(),
    )
    .expect("valid knife")
}

#[test]
fn recursive_cube_split_1_to_2_to_4_to_8_conserves_mass_moisture_elements_and_energy() {
    let parent = cube_piece();
    let blade = knife_component();
    let mut blade_state = BladeCuttingState::fresh(5.0e-6).expect("fresh blade");

    let res = EpochTopologicalSplit::apply_recursive_bisections(
        &parent,
        &[SplitAxis::X, SplitAxis::Y, SplitAxis::Z],
        0.05,
        0.15,
        &blade,
        &mut blade_state,
    )
    .expect("1->2->4->8 split succeeds");

    assert_eq!(res.pieces.len(), 8);
    assert_eq!(res.work_records.len(), 7); // 1 + 2 + 4 planar cuts

    let parent_lc = parent.characteristic_length_m();
    for piece in &res.pieces {
        assert!((piece.dims_m[0] - 0.04).abs() <= 1e-12);
        assert!((piece.dims_m[1] - 0.04).abs() <= 1e-12);
        assert!((piece.dims_m[2] - 0.04).abs() <= 1e-12);
        assert!(
            (piece.characteristic_length_m() - 0.5 * parent_lc).abs() <= 1e-12,
            "halving cube edge must exactly halve L_c = V/A"
        );
    }

    for rec in &res.work_records {
        let expected_w_frac = blade.food.fracture_toughness_gc_j_m2 * rec.total_new_surface_area_m2;
        assert!((rec.fracture_work_j - expected_w_frac).abs() <= 1e-12 * expected_w_frac.max(1.0));
        assert!(
            ((rec.thermal_enthalpy_deposit_j + rec.nonthermal_energy_debit_j)
                - rec.total_mechanical_work_j)
                .abs()
                <= 1e-12 * rec.total_mechanical_work_j
        );
        assert_ne!(rec.receipt_digest.0, [0u8; 32]);
    }

    let a = res.aggregate_audit;
    assert!(a.mass_residual_kg <= 1e-12 * parent.mass_kg);
    assert!(a.moisture_residual_kg <= 1e-12 * parent.moisture_mass_kg);
    assert!(a.kinetic_energy_residual_j <= 1e-12);
    assert!(a.max_element_residual_mol <= 1e-12);
    assert!(
        a.energy_balance_residual_j <= 1e-11 * parent.enthalpy_j.abs().max(1.0),
        "energy balance residual {} J",
        a.energy_balance_residual_j
    );
}

#[test]
fn asymmetric_split_blunt_crushing_flag_and_state_codec_roundtrip() {
    let parent = cube_piece();
    let blade = knife_component();
    let plane = SplitPlaneSpec {
        axis: SplitAxis::X,
        fraction: 0.3,
        v_push_m_s: 0.04,
        v_slice_m_s: 0.0,
        child_ids: ["portion_small".to_string(), "portion_large".to_string()],
    };

    let mut sharp_state = BladeCuttingState::fresh(5.0e-6).expect("sharp");
    let sharp_res =
        EpochTopologicalSplit::apply_planar_split(&parent, &plane, &blade, &mut sharp_state)
            .expect("sharp split");
    assert!(!sharp_res.work_record.blunt_crushing_regime);
    assert!(sharp_res.audit.mass_residual_kg <= 1e-13);
    assert!(sharp_res.audit.energy_balance_residual_j <= 1e-11);

    let mut blunt_state =
        BladeCuttingState::fresh(blade.food.critical_tip_radius_m() * 2.0).expect("blunt");
    let blunt_res =
        EpochTopologicalSplit::apply_planar_split(&parent, &plane, &blade, &mut blunt_state)
            .expect("blunt split");
    assert!(blunt_res.work_record.blunt_crushing_regime);
    assert!(
        blunt_res.work_record.plastic_work_j > sharp_res.work_record.plastic_work_j,
        "blunt blade must perform higher plastic work"
    );

    // State charter word codec roundtrip on daughter FoodPieceState.
    let child0 = &sharp_res.daughters[0];
    let mut words = Vec::new();
    child0.encode_state(&mut words);
    let decoded =
        FoodPieceState::decode_state(child0.piece_id.clone(), &words, child0.elements_mol.clone())
            .expect("decode FoodPieceState");
    assert_eq!(decoded, *child0);
}

#[test]
fn planted_negative_split_refusals() {
    let parent = cube_piece();
    let blade = knife_component();
    let mut blade_state = BladeCuttingState::fresh(5.0e-6).expect("blade");

    let bad_frac = SplitPlaneSpec {
        axis: SplitAxis::Y,
        fraction: 1.0,
        v_push_m_s: 0.05,
        v_slice_m_s: 0.1,
        child_ids: ["a".to_string(), "b".to_string()],
    };
    assert!(matches!(
        EpochTopologicalSplit::apply_planar_split(&parent, &bad_frac, &blade, &mut blade_state),
        Err(CuttingError::InvalidInput {
            field: "split.fraction",
            ..
        })
    ));

    let dup_ids = SplitPlaneSpec {
        axis: SplitAxis::Y,
        fraction: 0.5,
        v_push_m_s: 0.05,
        v_slice_m_s: 0.1,
        child_ids: ["same".to_string(), "same".to_string()],
    };
    assert!(matches!(
        EpochTopologicalSplit::apply_planar_split(&parent, &dup_ids, &blade, &mut blade_state),
        Err(CuttingError::InvalidInput {
            field: "split.child_ids",
            ..
        })
    ));

    assert!(matches!(
        EpochTopologicalSplit::apply_recursive_bisections(
            &parent,
            &[],
            0.05,
            0.1,
            &blade,
            &mut blade_state,
        ),
        Err(CuttingError::InvalidInput { field: "axes", .. })
    ));
}
