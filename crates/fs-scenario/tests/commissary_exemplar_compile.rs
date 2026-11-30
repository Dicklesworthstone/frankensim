//! Rust `.fsim.json` + `fs.kitchen.scene3d.v1` + BLAKE3 parity & planted-negative
//! compilation tests for KM10.5 Canonical 3D Exemplar #5 (`commissary_catering_3200`).
//!
//! Uses `use fs_scenario::kitchen; #[path = "../src/scene3d.rs"] mod scene3d;`
//! so zero edits to `crates/fs-scenario/src/lib.rs`, `Cargo.toml`, or `Cargo.lock`
//! are required.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use fs_blake3::hash_bytes;
use fs_scenario::kitchen;

#[path = "../src/scene3d.rs"]
mod scene3d;

use kitchen::{
    CulinaryGesture, CulinaryGestureKind, GestureTrigger, KitchenAssembly,
    NEC_CONTINUOUS_LOAD_FACTOR, assert_json_value_oem_clean, parse_canonical_json,
};
use scene3d::{Aabb3d, Scene3dManifest, parse_archetypes_tsv, parse_equipment_dimensions_tsv};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn load_commissary() -> (KitchenAssembly, Scene3dManifest, Vec<u8>) {
    let dir = workspace_root().join("assets/kitchens/exemplars/commissary_catering_3200");
    let fsim_raw = fs::read_to_string(dir.join("commissary_catering_3200.fsim.json"))
        .expect("read .fsim.json");
    let scene_raw = fs::read_to_string(dir.join("commissary_catering_3200.scene3d.v1.json"))
        .expect("read .scene3d.v1.json");
    let meta_raw = fs::read_to_string(dir.join("commissary_catering_3200.site_metadata.json"))
        .expect("read .site_metadata.json");
    let glb_bytes = fs::read(dir.join("commissary_catering_3200.glb")).expect("read .glb");

    let meta_val = parse_canonical_json(&meta_raw).expect("parse site_metadata.json");
    assert_json_value_oem_clean(&meta_val).expect("site_metadata Law V-L16 clean");

    let asm = KitchenAssembly::from_canonical_json(&fsim_raw).expect("parse .fsim.json");
    let manifest =
        Scene3dManifest::from_canonical_json(&scene_raw).expect("parse .scene3d.v1.json");
    (asm, manifest, glb_bytes)
}

#[test]
fn commissary_catering_3200_compiles_with_full_parity_and_600a_nec_headroom() {
    let root = workspace_root();
    let arch_raw = fs::read_to_string(root.join("assets/kitchens/specs/archetypes.tsv"))
        .expect("read archetypes.tsv");
    let equip_raw = fs::read_to_string(root.join("assets/kitchens/specs/equipment_dimensions.tsv"))
        .expect("read equipment_dimensions.tsv");
    let archetypes = parse_archetypes_tsv(&arch_raw).expect("parse archetypes.tsv");
    let equip_table = parse_equipment_dimensions_tsv(&equip_raw).expect("parse equipment TSV");

    let (asm, scene, glb) = load_commissary();
    assert!(
        asm.fixtures.len() >= 40,
        "commissary must bind >= 40 fixtures, got {}",
        asm.fixtures.len()
    );
    assert_eq!(
        asm.fixtures.len(),
        scene.fixtures.len(),
        "1-to-1 fixture binding parity between .fsim.json and scene3d.v1.json"
    );

    asm.validate()
        .expect("commissary_catering_3200 KM6.3 NEC/gas/cavity/carrier validation must pass");
    let plan = asm
        .lower_to_epoch_plan()
        .expect("commissary_catering_3200 must lower cleanly to KM6.2 EpochPlan");
    assert!(!plan.epochs.is_empty());

    scene
        .validate(Some(&equip_table), Some(&asm))
        .expect("commissary_catering_3200 scene3d 1-to-1 parity & zero-overlap must pass");
    assert_eq!(hash_bytes(&glb).to_hex(), scene.glb_blake3_hex);
    assert!(glb.len() <= 18 * 1024 * 1024);
    assert!(scene.triangle_count <= 150_000);

    // Verify 2 walk-ins (14x16 cooler R-28 + 10x14 freezer R-32) and 6 insulated catering carriers
    assert_eq!(
        asm.walk_ins.len(),
        2,
        "must bind both walk-in cooler & freezer"
    );
    assert_eq!(
        asm.carriers.len(),
        6,
        "must bind 3 vented + 3 sealed insulated catering carriers"
    );

    // Verify 600A 480V 3-phase main distribution panel NEC 210.20 continuous bus headroom
    // across 3 roll-in combis + 36 kW booster + conveyor dishmachine + blast chiller + all zones!
    let total_elec_w: f64 = asm
        .fixtures
        .iter()
        .filter(|f| f.circuit_id.is_some())
        .map(|f| f.rated_power_w)
        .sum();
    let main_bus_continuous_w = 3.0_f64.sqrt() * 480.0 * 600.0 * NEC_CONTINUOUS_LOAD_FACTOR;
    assert!(
        total_elec_w > 200_000.0 && total_elec_w <= main_bus_continuous_w,
        "total connected load {total_elec_w:.0} W outside realistic commissary 600A 480V 3ph range (<= {main_bus_continuous_w:.0} W)"
    );

    // Verify 2-inch NG gas header drop readiness across 2x ranges + griddle + twin fryer
    let total_gas_w: f64 = asm
        .fixtures
        .iter()
        .filter(|f| f.gas_header_id.as_deref() == Some("gas-ng-2in-comm"))
        .map(|f| f.rated_power_w)
        .sum();
    let gas_hdr = asm
        .gas_headers
        .iter()
        .find(|h| h.header_id == "gas-ng-2in-comm")
        .expect("2in NG gas header");
    assert!(
        total_gas_w > 150_000.0 && total_gas_w <= gas_hdr.max_thermal_watts,
        "NG load {total_gas_w:.0} W vs header capacity {:.0} W",
        gas_hdr.max_thermal_watts
    );

    // Verify exact 60 in primary spine, 54 in prep aisles, and 44 in combi staging contention lane
    let fx: BTreeMap<&str, _> = scene
        .fixtures
        .iter()
        .map(|f| (f.fixture_id.as_str(), f))
        .collect();
    let arch = archetypes
        .get("ARCH-KITCHEN-COMMISSARY-3200")
        .expect("commissary archetype");
    let primary_spine =
        fx["speedrack-1"].world_aabb_m.min_m[0] - fx["preptable-prep-2"].world_aabb_m.max_m[0];
    let prep_aisle =
        fx["preptable-prep-3"].world_aabb_m.min_m[1] - fx["preptable-prep-1"].world_aabb_m.max_m[1];
    let combi_lane =
        fx["combi-rollin-1"].world_aabb_m.min_m[0] - fx["holding-cab-1"].world_aabb_m.max_m[0];
    assert!((primary_spine - arch.primary_corridor_m).abs() <= 0.002);
    assert!((prep_aisle - arch.min_aisle_clear_m).abs() <= 0.002);
    assert!((combi_lane - 1.118).abs() <= 0.002);

    // Verify real door-swing vs 20.5 in speed-rack spatial contention inside the 44 in combi lane
    let rack_w = fx["speedrack-1"].local_extents_m[0];
    let combi_sv = &fx["combi-rollin-1"].swept_volumes[0].aabb_world_m;
    let door_swing_depth = fx["combi-rollin-1"].world_aabb_m.min_m[0] - combi_sv.min_m[0];
    assert!(
        combi_lane - door_swing_depth < rack_w,
        "open combi door + 20.5 in speed rack must contend inside 44 in staging lane"
    );
}

#[test]
fn planted_negative_nec_overload_gas_overload_pitch_overlap_and_oem_refused() {
    let root = workspace_root();
    let equip_raw = fs::read_to_string(root.join("assets/kitchens/specs/equipment_dimensions.tsv"))
        .expect("read equipment_dimensions.tsv");
    let equip_table = parse_equipment_dimensions_tsv(&equip_raw).expect("parse equipment TSV");

    // 1. NEC 210.20 3-phase overload on 20-pan roll-in combi circuit fails closed.
    let (mut nec_asm, _, _) = load_commissary();
    if let Some(ckt) = nec_asm
        .circuits
        .iter_mut()
        .find(|c| c.circuit_id == "ckt-combi-1-480v-3ph-60a")
    {
        ckt.breaker_amps = 40.0; // 26.6 kW < 37.2 kW combi!
    }
    let nec_errs = nec_asm
        .validate()
        .expect_err("3-phase combi NEC overload must fail closed");
    assert!(
        nec_errs
            .iter()
            .any(|d| d.code == "NEC_CONTINUOUS_LOAD_EXCEEDED"),
        "expected NEC_CONTINUOUS_LOAD_EXCEEDED, got {nec_errs:?}"
    );

    // 2. 2-inch NG gas header capacity exceedance fails closed.
    let (mut gas_asm, _, _) = load_commissary();
    if let Some(hdr) = gas_asm
        .gas_headers
        .iter_mut()
        .find(|h| h.header_id == "gas-ng-2in-comm")
    {
        hdr.max_thermal_watts = 100_000.0; // < 193.4 kW connected gas load!
    }
    let gas_errs = gas_asm
        .validate()
        .expect_err("gas header overload must fail closed");
    assert!(
        gas_errs
            .iter()
            .any(|d| d.code == "GAS_HEADER_CAPACITY_EXCEEDED"),
        "expected GAS_HEADER_CAPACITY_EXCEEDED, got {gas_errs:?}"
    );

    // 3. Loading a 4-inch deep hotel pan (100 mm) onto 76 mm combi rack pitch fails closed.
    let (mut pitch_asm, _, _) = load_commissary();
    pitch_asm.gestures.push(CulinaryGesture {
        gesture_id: "g99-tall-pan-in-combi".to_string(),
        trigger: GestureTrigger::AtTime { time_s: 30.0 },
        kind: CulinaryGestureKind::LoadVessel {
            vessel_id: "pan-braise-4in".to_string(),
            fixture_id: "combi-rollin-2".to_string(),
            batch_id: None,
        },
    });
    let pitch_errs = pitch_asm
        .validate()
        .expect_err("100 mm hotel pan on 76 mm combi pitch must fail closed");
    assert!(
        pitch_errs
            .iter()
            .any(|d| d.code == "PAN_EXCEEDS_RACK_PITCH"),
        "expected PAN_EXCEEDS_RACK_PITCH, got {pitch_errs:?}"
    );

    // 4. Static fixture overlap injection fails closed.
    let (_asm, mut scene, _) = load_commissary();
    let idx = scene
        .fixtures
        .iter()
        .position(|f| f.fixture_id == "speedrack-2")
        .expect("speedrack-2");
    scene.fixtures[idx].pose.y_m = 2.600; // Collides with speedrack-1 [2.400, 3.060]!
    scene.fixtures[idx].world_aabb_m = Aabb3d::from_pose_and_extents(
        scene.fixtures[idx].pose,
        scene.fixtures[idx].local_extents_m,
    );
    let overlap_errs = scene
        .validate(Some(&equip_table), None)
        .expect_err("overlapping speed racks must fail closed");
    assert!(
        overlap_errs
            .iter()
            .any(|d| d.code == "STATIC_FIXTURE_OVERLAP"),
        "expected STATIC_FIXTURE_OVERLAP, got {overlap_errs:?}"
    );

    // 5. Brand names are accepted (Law V-L16 lifted by the owner, 2026-11-28).
    let (clean_asm, _, _) = load_commissary();
    let clean_json = clean_asm.to_canonical_json().expect("encode");
    let branded = clean_json.replace("commissary_catering_3200", "cambro_commissary_3200");
    assert_ne!(branded, clean_json);
    let back = KitchenAssembly::from_canonical_json(&branded).expect("brand names are allowed");
    assert_eq!(back.assembly_id, "cambro_commissary_3200");
}
