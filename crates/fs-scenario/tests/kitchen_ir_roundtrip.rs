//! Integration & conformance tests for `fs_scenario::kitchen` pure IR,
//! bounded RFC 8259 canonical JSON codec, NEC 210.20 1-phase/3-phase validation,
//! physical vessel/fixture compatibility, and Law V-L16 OEM brand denylist (KM6.3).

use std::collections::BTreeMap;

use fs_math::det;
use fs_scenario::kitchen::{
    AmbientClimate, CarrierTransitBatchInput, CavityClass, CookwareVessel, CulinaryGesture,
    CulinaryGestureKind, ElectricalCircuitSpec, ElectricalPhase, ExhaustHoodSpec, FixedShellLayer,
    FixtureFacing, FixtureInstance, GasFuelKind, GasHeaderSpec, GestureTrigger, HeatingSourceKind,
    HoodType, HotelPanSize, InitialFoodBatch, KITCHEN_ASSEMBLY_SCHEMA_VERSION,
    KITCHEN_OEM_DENYLIST, KitchenAssembly, KitchenIrError, LPG_STANDARD_WC_PA,
    MAX_KITCHEN_JSON_DEPTH, NG_STANDARD_WC_PA, PTFE_MAX_SETPOINT_K, SEA_LEVEL_PRESSURE_PA,
    VesselMaterial, WalkInPhysicalSpec, assert_wire_oem_clean, barometric_pressure_pa,
    find_oem_brand_leak, is_valid_generic_archetype_id, parse_canonical_json, write_canonical_json,
};

fn digest(tag: u8) -> String {
    let ch = char::from(if tag < 10 {
        b'0' + tag
    } else {
        b'a' + (tag - 10)
    });
    std::iter::repeat_n(ch, 64).collect()
}

fn fixture(
    id: &str,
    archetype: &str,
    cavity: Option<CavityClass>,
    source: HeatingSourceKind,
    power_w: f64,
    circuit: Option<&str>,
    gas: Option<&str>,
) -> FixtureInstance {
    FixtureInstance {
        fixture_id: id.to_string(),
        archetype_id: archetype.to_string(),
        cavity_class: cavity,
        heating_source: source,
        x_mm: 1_000.0,
        y_mm: 800.0,
        width_mm: 900.0,
        depth_mm: 850.0,
        height_mm: 1_050.0,
        rated_power_w: power_w,
        circuit_id: circuit.map(str::to_string),
        gas_header_id: gas.map(str::to_string),
        hob_diameter_mm: None,
        rack_pitch_mm: None,
        cavity_width_mm: None,
        cavity_depth_mm: None,
        cavity_height_mm: None,
        matdb_card_digests: BTreeMap::from([("liner".to_string(), digest(1))]),
        si_parameters: BTreeMap::from([("thermal_mass_j_per_k".to_string(), 42_000.0)]),
        front_facing: None,
    }
}

fn mrkt_fixtures() -> Vec<FixtureInstance> {
    let mut combi = fixture(
        "combi-1",
        "ARCH-COMBI-10PAN-ELEC",
        Some(CavityClass::CombiOven),
        HeatingSourceKind::ElectricResistance,
        13_500.0,
        Some("ckt-3ph-50a"),
        None,
    );
    combi.rack_pitch_mm = Some(110.0);
    combi.cavity_width_mm = Some(560.0);
    combi.cavity_depth_mm = Some(360.0);
    combi.cavity_height_mm = Some(720.0);

    let mut conv = fixture(
        "conv-1",
        "NSF-CONVECTION-FULL-GAS",
        Some(CavityClass::ConvectionOven),
        HeatingSourceKind::GasBurner,
        16_000.0,
        None,
        Some("gas-ng-main"),
    );
    conv.rack_pitch_mm = Some(105.0);
    conv.cavity_width_mm = Some(680.0);
    conv.cavity_depth_mm = Some(500.0);
    conv.cavity_height_mm = Some(520.0);

    let mut induction = fixture(
        "ind-1",
        "ARCH-INDUCTION-HOB-3500W",
        None,
        HeatingSourceKind::InductionCoil,
        3_500.0,
        Some("ckt-1ph-30a"),
        None,
    );
    induction.hob_diameter_mm = Some(280.0);

    let fryer = fixture(
        "fryer-1",
        "NSF-FRYER-VAT-50LB-LPG",
        Some(CavityClass::FryerVat),
        HeatingSourceKind::GasBurner,
        32_000.0,
        None,
        Some("gas-lpg-aux"),
    );
    let skillet = fixture(
        "skillet-1",
        "ARCH-TILT-SKILLET-40GAL",
        Some(CavityClass::TiltSkillet),
        HeatingSourceKind::ElectricResistance,
        12_000.0,
        Some("ckt-3ph-50a-b"),
        None,
    );
    let walkin_fx = fixture(
        "walkin-cooler-1",
        "NSF-WALKIN-COOLER-R448A",
        None,
        HeatingSourceKind::CompressorRefrigeration,
        1_800.0,
        Some("ckt-1ph-20a"),
        None,
    );
    vec![combi, conv, induction, fryer, skillet, walkin_fx]
}

fn vessel(
    id: &str,
    material: VesselMaterial,
    form: HotelPanSize,
    dims: [f64; 4],
    mass_kg: f64,
    lidded: bool,
    tag: u8,
) -> CookwareVessel {
    CookwareVessel {
        vessel_id: id.to_string(),
        material,
        form,
        diameter_or_width_mm: dims[0],
        length_mm: dims[1],
        height_mm: dims[2],
        wall_thickness_mm: dims[3],
        empty_mass_kg: mass_kg,
        lidded,
        matdb_card_digest: digest(tag),
    }
}

fn mrkt_vessels() -> Vec<CookwareVessel> {
    vec![
        vessel(
            "pan-ribeye",
            VesselMaterial::StainlessCladMagnetic,
            HotelPanSize::Full2In,
            [325.0, 530.0, 65.0, 1.2],
            1.85,
            false,
            2,
        ),
        vessel(
            "pan-salmon",
            VesselMaterial::PtfeCoatedStainless,
            HotelPanSize::RoundSkillet,
            [280.0, 280.0, 55.0, 3.0],
            1.4,
            false,
            3,
        ),
        vessel(
            "basket-fries",
            VesselMaterial::StainlessCladMagnetic,
            HotelPanSize::Half4In,
            [265.0, 325.0, 100.0, 1.0],
            0.9,
            false,
            4,
        ),
        vessel(
            "pan-chuck",
            VesselMaterial::CastIron,
            HotelPanSize::Full4In,
            [325.0, 530.0, 100.0, 4.5],
            5.2,
            true,
            5,
        ),
        vessel(
            "pot-sauce",
            VesselMaterial::StainlessCladMagnetic,
            HotelPanSize::StockPot,
            [260.0, 260.0, 200.0, 2.0],
            2.4,
            true,
            6,
        ),
    ]
}

fn batch(
    id: &str,
    pack: &str,
    vessel_id: &str,
    mass_kg: f64,
    thickness_mm: f64,
    temp_k: f64,
    tag: u8,
) -> InitialFoodBatch {
    InitialFoodBatch {
        batch_id: id.to_string(),
        food_pack_id: pack.to_string(),
        matdb_card_digest: digest(tag),
        vessel_id: vessel_id.to_string(),
        mass_kg,
        thickness_mm,
        initial_temp_k: temp_k,
        initial_aw: 0.99,
    }
}

fn mrkt_batches() -> Vec<InitialFoodBatch> {
    vec![
        batch(
            "dish-1-ribeye",
            "kitchen-food-beef-ribeye-steak",
            "pan-ribeye",
            4.5,
            32.0,
            277.15,
            7,
        ),
        batch(
            "dish-2-salmon",
            "kitchen-food-salmon-atlantic-fillet",
            "pan-salmon",
            2.2,
            24.0,
            276.15,
            8,
        ),
        batch(
            "dish-3-fries",
            "kitchen-food-potato-russet-fry-cut",
            "basket-fries",
            1.5,
            9.5,
            278.15,
            9,
        ),
        batch(
            "dish-4-chuck",
            "kitchen-food-beef-chuck-roast",
            "pan-chuck",
            6.0,
            55.0,
            277.15,
            10,
        ),
        batch(
            "dish-5-demi",
            "kitchen-food-sauce-demi-glace-reduced",
            "pot-sauce",
            3.0,
            90.0,
            280.15,
            11,
        ),
    ]
}

fn at_time(id: &str, time_s: f64, kind: CulinaryGestureKind) -> CulinaryGesture {
    CulinaryGesture {
        gesture_id: id.to_string(),
        trigger: GestureTrigger::AtTime { time_s },
        kind,
    }
}

fn mrkt_gestures_phase1() -> Vec<CulinaryGesture> {
    vec![
        at_time(
            "g01-preheat-combi",
            0.0,
            CulinaryGestureKind::SetCavity {
                fixture_id: "combi-1".to_string(),
                cavity_class: CavityClass::CombiOven,
                setpoint_k: 473.15,
                rh_fraction: 0.35,
                fan_speed_fraction: 0.85,
            },
        ),
        at_time(
            "g02-load-ribeye",
            120.0,
            CulinaryGestureKind::LoadVessel {
                vessel_id: "pan-ribeye".to_string(),
                fixture_id: "combi-1".to_string(),
                batch_id: Some("dish-1-ribeye".to_string()),
            },
        ),
        at_time(
            "g03-load-salmon-ind",
            180.0,
            CulinaryGestureKind::LoadVessel {
                vessel_id: "pan-salmon".to_string(),
                fixture_id: "ind-1".to_string(),
                batch_id: Some("dish-2-salmon".to_string()),
            },
        ),
        at_time(
            "g04-sear-salmon-ptfe-safe",
            185.0,
            CulinaryGestureKind::SetBurner {
                fixture_id: "ind-1".to_string(),
                power_fraction: 0.65,
                target_surface_k: Some(483.15),
            },
        ),
        CulinaryGesture {
            gesture_id: "g05-flip-salmon".to_string(),
            trigger: GestureTrigger::TemperatureThreshold {
                target_id: "dish-2-salmon".to_string(),
                threshold_k: 318.15,
                rising: true,
                timeout_s: 360.0,
            },
            kind: CulinaryGestureKind::Flip {
                batch_id: "dish-2-salmon".to_string(),
                vessel_id: "pan-salmon".to_string(),
            },
        },
        CulinaryGesture {
            gesture_id: "g06-stir-sauce".to_string(),
            trigger: GestureTrigger::TimerElapsed {
                after_gesture_id: "g04-sear-salmon-ptfe-safe".to_string(),
                delay_s: 90.0,
            },
            kind: CulinaryGestureKind::Stir {
                vessel_id: "pot-sauce".to_string(),
                intensity_fraction: 0.6,
            },
        },
    ]
}

fn mrkt_gestures_phase2() -> Vec<CulinaryGesture> {
    vec![
        CulinaryGesture {
            gesture_id: "g07-pour-glaze".to_string(),
            trigger: GestureTrigger::MoistureActivityThreshold {
                target_id: "dish-5-demi".to_string(),
                threshold_aw: 0.94,
                falling: true,
                timeout_s: 900.0,
            },
            kind: CulinaryGestureKind::PourStream {
                source_vessel_id: "pot-sauce".to_string(),
                target_vessel_id: "pan-chuck".to_string(),
                mass_kg: 0.8,
                duration_s: 12.0,
            },
        },
        at_time(
            "g08-open-combi",
            900.0,
            CulinaryGestureKind::OpenDoor {
                fixture_id: "combi-1".to_string(),
                open_fraction: 0.9,
            },
        ),
        at_time(
            "g09-close-combi",
            915.0,
            CulinaryGestureKind::CloseDoor {
                fixture_id: "combi-1".to_string(),
            },
        ),
        at_time(
            "g10-transfer-chuck",
            920.0,
            CulinaryGestureKind::TransferStation {
                vessel_id: "pan-chuck".to_string(),
                from_fixture_id: "skillet-1".to_string(),
                to_fixture_id: "conv-1".to_string(),
                transfer_duration_s: 15.0,
            },
        ),
        at_time(
            "g11-slice-ribeye",
            1_500.0,
            CulinaryGestureKind::CutOrComminute {
                batch_id: "dish-1-ribeye".to_string(),
                piece_thickness_mm: 12.0,
                piece_count: 24,
            },
        ),
        at_time(
            "g12-carrier-hold",
            1_600.0,
            CulinaryGestureKind::HoldInCarrier {
                vessel_id: "pan-ribeye".to_string(),
                carrier_id: "carrier-hot-1".to_string(),
                duration_s: 2_700.0,
            },
        ),
    ]
}

fn mrkt_circuits() -> Vec<ElectricalCircuitSpec> {
    vec![
        ElectricalCircuitSpec {
            circuit_id: "ckt-3ph-50a".to_string(),
            voltage_v: 208.0,
            breaker_amps: 50.0,
            phases: ElectricalPhase::ThreePhase,
        },
        ElectricalCircuitSpec {
            circuit_id: "ckt-3ph-50a-b".to_string(),
            voltage_v: 208.0,
            breaker_amps: 50.0,
            phases: ElectricalPhase::ThreePhase,
        },
        ElectricalCircuitSpec {
            circuit_id: "ckt-1ph-30a".to_string(),
            voltage_v: 208.0,
            breaker_amps: 30.0,
            phases: ElectricalPhase::SinglePhase,
        },
        ElectricalCircuitSpec {
            circuit_id: "ckt-1ph-20a".to_string(),
            voltage_v: 120.0,
            breaker_amps: 20.0,
            phases: ElectricalPhase::SinglePhase,
        },
    ]
}

fn mrkt_five_dish_assembly() -> KitchenAssembly {
    let mut gestures = mrkt_gestures_phase1();
    gestures.extend(mrkt_gestures_phase2());
    KitchenAssembly {
        schema_version: KITCHEN_ASSEMBLY_SCHEMA_VERSION,
        assembly_id: "mrkt-catering-kitchen-denver".to_string(),
        shell: FixedShellLayer {
            width_mm: 12_000.0,
            depth_mm: 8_500.0,
            ceiling_height_mm: 3_050.0,
            wall_u_value_w_m2_k: 0.45,
            slab_temp_k: 291.15,
        },
        ambient: AmbientClimate::from_elevation(1_609.34, 296.15, 0.42)
            .expect("Denver ISA barometric pressure"),
        hoods: vec![
            ExhaustHoodSpec {
                hood_id: "hood-line-type1".to_string(),
                hood_type: HoodType::TypeI,
                x_min_mm: 500.0,
                y_min_mm: 200.0,
                x_max_mm: 5_500.0,
                y_max_mm: 1_600.0,
                canopy_height_mm: 2_050.0,
                exhaust_cfm: 4_200.0,
                makeup_air_fraction: 0.85,
            },
            ExhaustHoodSpec {
                hood_id: "hood-dish-type2".to_string(),
                hood_type: HoodType::TypeII,
                x_min_mm: 8_000.0,
                y_min_mm: 200.0,
                x_max_mm: 10_000.0,
                y_max_mm: 1_200.0,
                canopy_height_mm: 2_100.0,
                exhaust_cfm: 900.0,
                makeup_air_fraction: 0.80,
            },
        ],
        circuits: mrkt_circuits(),
        gas_headers: vec![
            GasHeaderSpec {
                header_id: "gas-ng-main".to_string(),
                fuel: GasFuelKind::NaturalGas,
                manifold_pressure_pa: NG_STANDARD_WC_PA,
                max_thermal_watts: 80_000.0,
            },
            GasHeaderSpec {
                header_id: "gas-lpg-aux".to_string(),
                fuel: GasFuelKind::LpgPropane,
                manifold_pressure_pa: LPG_STANDARD_WC_PA,
                max_thermal_watts: 60_000.0,
            },
        ],
        fixtures: mrkt_fixtures(),
        walk_ins: vec![WalkInPhysicalSpec {
            walkin_id: "wi-cooler-1".to_string(),
            fixture_id: "walkin-cooler-1".to_string(),
            internal_volume_m3: 24.5,
            wall_r_value_m2_k_w: 4.4,
            door_area_m2: 1.85,
            setpoint_k: 276.15,
            evaporator_capacity_w: 3_400.0,
            refrigerant_card_digest: digest(12),
        }],
        carriers: vec![CarrierTransitBatchInput {
            carrier_id: "carrier-hot-1".to_string(),
            archetype_id: "ARCH-CARRIER-FRONTLOAD-5PAN".to_string(),
            internal_volume_m3: 0.145,
            ua_w_per_k: 0.85,
            initial_interior_k: 348.15,
            transit_duration_s: 2_700.0,
            prior_door_open_stops: 2,
            door_open_duration_s: 25.0,
        }],
        vessels: mrkt_vessels(),
        batches: mrkt_batches(),
        gestures,
    }
}

#[test]
fn mrkt_five_dish_catering_assembly_canonical_json_roundtrip_and_epoch_plan() {
    let sea = barometric_pressure_pa(0.0).expect("sea level");
    assert!((sea - SEA_LEVEL_PRESSURE_PA).abs() <= 1e-9);
    let denver = barometric_pressure_pa(1_609.34).expect("denver");
    assert!((denver - 83_442.0).abs() < 150.0, "Denver P_atm={denver}");

    let assembly = mrkt_five_dish_assembly();
    assembly
        .validate()
        .expect("MRKT 5-dish catering assembly must validate");

    let json1 = assembly.to_canonical_json().expect("canonical json #1");
    assert_wire_oem_clean(&json1).expect("wire payload must be OEM-free");
    let decoded = KitchenAssembly::from_canonical_json(&json1).expect("decode canonical json");
    assert_eq!(decoded, assembly);

    let json2 = decoded.to_canonical_json().expect("canonical json #2");
    assert_eq!(json1, json2, "canonical JSON must be bit-identical");
    assert_eq!(
        assembly.content_hash().expect("hash #1"),
        decoded.content_hash().expect("hash #2"),
        "BLAKE3 digest must be bit-identical across roundtrip"
    );

    let plan = assembly
        .lower_to_epoch_plan()
        .expect("lower to kitchen epoch plan");
    assert_eq!(plan.epochs.len(), assembly.gestures.len());
    assert!(plan.control_signals.contains_key("combi-1.setpoint_k"));
    assert!(
        plan.control_signals
            .contains_key("combi-1.door_open_fraction")
    );
    assert!(plan.control_signals.contains_key("ind-1.power_fraction"));
}

#[test]
fn nec_210_20_single_phase_vs_three_phase_continuous_load_validation() {
    let ckt_3ph = ElectricalCircuitSpec {
        circuit_id: "c3".to_string(),
        voltage_v: 208.0,
        breaker_amps: 50.0,
        phases: ElectricalPhase::ThreePhase,
    };
    let ckt_1ph = ElectricalCircuitSpec {
        circuit_id: "c1".to_string(),
        voltage_v: 208.0,
        breaker_amps: 50.0,
        phases: ElectricalPhase::SinglePhase,
    };
    let expected_3ph = det::sqrt(3.0) * 208.0 * 50.0 * 0.80;
    let expected_1ph = 208.0 * 50.0 * 0.80;
    assert!((ckt_3ph.max_continuous_watts() - expected_3ph).abs() < 1e-6);
    assert!((ckt_3ph.max_continuous_watts() - 14_410.66).abs() < 0.05);
    assert!((ckt_1ph.max_continuous_watts() - expected_1ph).abs() < 1e-6);
    assert!((ckt_1ph.max_continuous_watts() - 8_320.0).abs() < 1e-6);

    let mut assembly = mrkt_five_dish_assembly();
    assembly.validate().expect("13.5 kW passes on 3-phase 50A");

    assembly.circuits[0].phases = ElectricalPhase::SinglePhase;
    let diags = assembly
        .validate()
        .expect_err("13.5 kW must refuse on 1-phase 50A");
    assert!(
        diags
            .iter()
            .any(|d| d.code == "NEC_CONTINUOUS_LOAD_EXCEEDED"),
        "expected NEC_CONTINUOUS_LOAD_EXCEEDED, got {diags:?}"
    );

    assembly.circuits[0].phases = ElectricalPhase::ThreePhase;
    assembly.fixtures[0].rated_power_w = 14_500.0;
    let diags_hi = assembly
        .validate()
        .expect_err("14.5 kW must refuse on 3-phase 50A");
    assert!(
        diags_hi
            .iter()
            .any(|d| d.code == "NEC_CONTINUOUS_LOAD_EXCEEDED")
    );
}

#[test]
fn planted_negative_json_codec_duplicate_key_depth_nonfinite_and_version() {
    let dup = r#"{"a":1,"a":2}"#;
    assert!(matches!(
        parse_canonical_json(dup),
        Err(KitchenIrError::DuplicateKey { ref key, .. }) if key == "a"
    ));

    let ok_depth = format!(
        "{}1{}",
        "[".repeat(MAX_KITCHEN_JSON_DEPTH),
        "]".repeat(MAX_KITCHEN_JSON_DEPTH)
    );
    assert!(parse_canonical_json(&ok_depth).is_ok());
    let deep = format!(
        "{}1{}",
        "[".repeat(MAX_KITCHEN_JSON_DEPTH + 1),
        "]".repeat(MAX_KITCHEN_JSON_DEPTH + 1)
    );
    assert!(matches!(
        parse_canonical_json(&deep),
        Err(KitchenIrError::DepthLimitExceeded { .. })
    ));

    assert!(matches!(
        parse_canonical_json(r#"{"x":1e999}"#),
        Err(KitchenIrError::NonFiniteNumber { .. })
    ));
    let mut nan_assembly = mrkt_five_dish_assembly();
    nan_assembly.ambient.barometric_pressure_pa = f64::NAN;
    assert!(matches!(
        nan_assembly.to_canonical_json(),
        Err(KitchenIrError::NonFiniteNumber { .. })
    ));
    assert!(matches!(
        barometric_pressure_pa(f64::NAN),
        Err(KitchenIrError::InvalidElevation { .. })
    ));

    let mut neg_p = mrkt_five_dish_assembly();
    neg_p.ambient.barometric_pressure_pa = -100.0;
    let diags = neg_p.validate().expect_err("negative pressure refuses");
    assert!(
        diags
            .iter()
            .any(|d| d.code == "INVALID_BAROMETRIC_PRESSURE")
    );

    let raw = mrkt_five_dish_assembly()
        .to_canonical_json()
        .expect("valid json");
    let bad_ver = raw.replace("\"schema_version\":1", "\"schema_version\":99");
    assert!(matches!(
        KitchenAssembly::from_canonical_json(&bad_ver),
        Err(KitchenIrError::UnsupportedSchemaVersion { found: 99, .. })
    ));

    let parsed = parse_canonical_json(r#"{"z":1,"a":2,"m":3}"#).expect("parse");
    assert_eq!(
        write_canonical_json(&parsed).expect("write"),
        r#"{"a":2,"m":3,"z":1}"#
    );
}

#[test]
fn brand_and_model_names_are_accepted_law_vl16_lifted() {
    // The owner lifted Law V-L16 on 2026-11-28: equipment may be named by make
    // and model. The old list also refused the plain words "true" and "star".
    assert!(KITCHEN_OEM_DENYLIST.is_empty());
    assert_eq!(
        find_oem_brand_leak("Commercial Vulcan line unit, True reach-in, Star griddle"),
        None
    );
    assert!(is_valid_generic_archetype_id("NSF-FRYER-50LB"));
    assert!(is_valid_generic_archetype_id("ARCH-COMBI-10PAN"));
    assert!(!is_valid_generic_archetype_id("CUSTOM-OVEN-1"));

    for brand in ["Rational", "Vulcan", "Cambro", "Alto-Shaam", "True"] {
        let mut assembly = mrkt_five_dish_assembly();
        assembly.assembly_id = format!("kitchen-with-{brand}-unit");
        let json = assembly
            .to_canonical_json()
            .expect("brand names are allowed");
        let back = KitchenAssembly::from_canonical_json(&json).expect("and round-trip");
        assert_eq!(back.assembly_id, format!("kitchen-with-{brand}-unit"));
    }
}

/// A hood whose corners were swapped used to cover nothing, and a cold room could stand at -276 K.
#[test]
fn sizes_and_air_flows_that_no_kitchen_has_are_refused() {
    let refused = |change: fn(&mut KitchenAssembly), code: &str| {
        let mut kitchen = mrkt_five_dish_assembly();
        kitchen.validate().expect("the kitchen as it is");
        change(&mut kitchen);
        let diags = kitchen.validate().expect_err(code);
        let codes: Vec<&str> = diags.iter().map(|d| d.code.as_str()).collect();
        assert_eq!(codes, [code]);
    };
    refused(
        |k| {
            let hood = &mut k.hoods[0];
            std::mem::swap(&mut hood.x_min_mm, &mut hood.x_max_mm);
        },
        "INVALID_HOOD_SPEC",
    );
    refused(|k| k.hoods[0].exhaust_cfm = -4_200.0, "INVALID_HOOD_SPEC");
    refused(
        |k| k.hoods[1].makeup_air_fraction = 85.0,
        "INVALID_HOOD_SPEC",
    );
    refused(|k| k.fixtures[0].depth_mm = 0.0, "INVALID_FIXTURE_SIZE");
    refused(
        |k| k.walk_ins[0].setpoint_k = -276.15,
        "INVALID_WALKIN_SPEC",
    );
    refused(|k| k.walk_ins[0].setpoint_k = 3.0, "INVALID_WALKIN_SPEC");
    refused(
        |k| k.walk_ins[0].door_area_m2 = -1.85,
        "INVALID_WALKIN_SPEC",
    );
    refused(
        |k| k.carriers[0].initial_interior_k = 75.0,
        "INVALID_CARRIER_SPEC",
    );
    refused(
        |k| k.carriers[0].door_open_duration_s = -25.0,
        "INVALID_CARRIER_SPEC",
    );
    refused(
        |k| k.vessels[0].wall_thickness_mm = -1.0,
        "INVALID_VESSEL_GEOMETRY",
    );
}

/// A second range outside the hood used to pass for the one of the same name under it.
#[test]
fn a_name_stands_only_once_in_each_list_of_a_kitchen() {
    fn second_combi(k: &mut KitchenAssembly, name: &str) {
        let mut combi = k.fixtures[0].clone();
        combi.fixture_id = name.to_string();
        combi.rated_power_w = 0.0;
        combi.circuit_id = None;
        k.fixtures.push(combi);
    }
    let codes = |change: fn(&mut KitchenAssembly)| -> Vec<String> {
        let mut kitchen = mrkt_five_dish_assembly();
        change(&mut kitchen);
        let diags = kitchen.validate().err().unwrap_or_default();
        diags.into_iter().map(|d| d.code).collect()
    };
    assert_eq!(
        codes(|k| second_combi(k, "combi-1")),
        ["DUPLICATE_FIXTURE_ID"]
    );
    assert!(codes(|k| second_combi(k, "combi-2")).is_empty());
    assert_eq!(
        codes(|k| k.hoods.push(k.hoods[0].clone())),
        ["DUPLICATE_HOOD_ID"]
    );
    assert_eq!(
        codes(|k| k.walk_ins.push(k.walk_ins[0].clone())),
        ["DUPLICATE_WALKIN_ID"]
    );
    assert_eq!(
        codes(|k| k.carriers.push(k.carriers[0].clone())),
        ["DUPLICATE_CARRIER_ID"]
    );
    assert_eq!(
        codes(|k| k.vessels.push(k.vessels[0].clone())),
        ["DUPLICATE_VESSEL_ID"]
    );
    assert_eq!(
        codes(|k| k.batches.push(k.batches[0].clone())),
        ["DUPLICATE_BATCH_ID"]
    );
    assert_eq!(
        codes(|k| k.gas_headers.push(k.gas_headers[0].clone())),
        ["DUPLICATE_GAS_HEADER_ID"]
    );
}

#[test]
fn planted_negative_physical_compatibility_ptfe_induction_and_cavity_geometry() {
    let mut ptfe_over = mrkt_five_dish_assembly();
    ptfe_over.gestures[3].kind = CulinaryGestureKind::SetBurner {
        fixture_id: "ind-1".to_string(),
        power_fraction: 0.9,
        target_surface_k: Some(PTFE_MAX_SETPOINT_K + 5.0),
    };
    let diags = ptfe_over.validate().expect_err("PTFE > 260 C must refuse");
    assert!(diags.iter().any(|d| d.code == "PTFE_OVERHEAT_LIMIT"));

    ptfe_over.gestures[3].kind = CulinaryGestureKind::SetBurner {
        fixture_id: "ind-1".to_string(),
        power_fraction: 0.8,
        target_surface_k: Some(PTFE_MAX_SETPOINT_K),
    };
    ptfe_over.validate().expect("exact 260 C PTFE limit passes");

    let mut alu_ind = mrkt_five_dish_assembly();
    alu_ind.vessels[1].material = VesselMaterial::AluminumNonMagnetic;
    let diags = alu_ind
        .validate()
        .expect_err("aluminum on induction refuses");
    let ind_diag = diags
        .iter()
        .find(|d| d.code == "NON_MAGNETIC_VESSEL_ON_INDUCTION")
        .expect("expected NON_MAGNETIC_VESSEL_ON_INDUCTION");
    assert!(!ind_diag.suggestions.is_empty());

    let mut wide_pan = mrkt_five_dish_assembly();
    wide_pan.vessels[1].diameter_or_width_mm = 420.0;
    let diags = wide_pan.validate().expect_err("oversize hob pan refuses");
    assert!(diags.iter().any(|d| d.code == "PAN_EXCEEDS_HOB"));

    let mut tall_pan = mrkt_five_dish_assembly();
    tall_pan.vessels[0].height_mm = 150.0;
    let diags = tall_pan.validate().expect_err("tall pan refuses");
    assert!(diags.iter().any(|d| d.code == "PAN_EXCEEDS_RACK_PITCH"));

    let mut big_pan = mrkt_five_dish_assembly();
    big_pan.vessels[0].length_mm = 700.0;
    let diags = big_pan.validate().expect_err("oversize cavity pan refuses");
    assert!(diags.iter().any(|d| d.code == "VESSEL_EXCEEDS_CAVITY"));
}

#[test]
fn fixture_front_facing_roundtrips_and_is_omitted_when_unset() {
    let unset = mrkt_five_dish_assembly();
    let unset_json = unset.to_canonical_json().expect("canonical json");
    assert!(
        !unset_json.contains("front_facing"),
        "an unset facing must not change the canonical bytes"
    );

    let mut faced = unset.clone();
    faced.fixtures[0].front_facing = Some(FixtureFacing::NegX);
    let faced_json = faced.to_canonical_json().expect("canonical json");
    assert!(faced_json.contains("\"front_facing\":\"-x\""));
    let decoded = KitchenAssembly::from_canonical_json(&faced_json).expect("decode");
    assert_eq!(decoded, faced);
    assert_ne!(
        unset.content_hash().expect("hash"),
        faced.content_hash().expect("hash"),
        "facing is part of the assembly identity"
    );

    let bad = faced_json.replace("\"front_facing\":\"-x\"", "\"front_facing\":\"north\"");
    let err = KitchenAssembly::from_canonical_json(&bad).expect_err("unknown facing refuses");
    assert!(format!("{err}").contains("front_facing"), "{err}");
}

#[test]
fn fixture_footprint_follows_front_left_anchor_convention() {
    let mut fx = fixture(
        "fryer-1",
        "NSF-FRYER-TWIN-50LB",
        None,
        HeatingSourceKind::GasBurner,
        35_200.0,
        None,
        Some("gas-1"),
    );
    fx.x_mm = 762.0;
    fx.y_mm = 1_180.0;
    fx.width_mm = 394.0;
    fx.depth_mm = 762.0;
    assert_eq!(fx.footprint_mm(), None, "no facing, no footprint");
    // West-wall fryer of the mall exemplar: front faces +x, backs onto x = 0.
    fx.front_facing = Some(FixtureFacing::PosX);
    assert_eq!(fx.footprint_mm(), Some([0.0, 1_180.0, 762.0, 1_574.0]));
    fx.front_facing = Some(FixtureFacing::NegX);
    assert_eq!(fx.footprint_mm(), Some([762.0, 786.0, 1_524.0, 1_180.0]));
    fx.front_facing = Some(FixtureFacing::PosY);
    assert_eq!(fx.footprint_mm(), Some([368.0, 418.0, 762.0, 1_180.0]));
    fx.front_facing = Some(FixtureFacing::NegY);
    assert_eq!(fx.footprint_mm(), Some([762.0, 1_180.0, 1_156.0, 1_942.0]));
}
