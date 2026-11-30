//! Rust `.fsim.json` + `fs.kitchen.scene3d.v1` + BLAKE3 parity & planted-negative
//! compilation tests for KM10.3 Canonical 3D QSR Exemplars #1 (`mall_qsr_400`)
//! and #2 (`freestanding_qsr_1450`).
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

use kitchen::{KitchenAssembly, assert_json_value_oem_clean, parse_canonical_json};
use scene3d::{Aabb3d, Scene3dManifest, parse_archetypes_tsv, parse_equipment_dimensions_tsv};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn load_exemplar(name: &str) -> (KitchenAssembly, Scene3dManifest, Vec<u8>) {
    let dir = workspace_root()
        .join("assets/kitchens/exemplars")
        .join(name);
    let fsim_raw = fs::read_to_string(dir.join(format!("{name}.fsim.json")))
        .unwrap_or_else(|e| panic!("read {name}.fsim.json: {e}"));
    let scene_raw = fs::read_to_string(dir.join(format!("{name}.scene3d.v1.json")))
        .unwrap_or_else(|e| panic!("read {name}.scene3d.v1.json: {e}"));
    let meta_raw = fs::read_to_string(dir.join(format!("{name}.site_metadata.json")))
        .unwrap_or_else(|e| panic!("read {name}.site_metadata.json: {e}"));
    let glb_bytes = fs::read(dir.join(format!("{name}.glb")))
        .unwrap_or_else(|e| panic!("read {name}.glb: {e}"));

    let meta_val = parse_canonical_json(&meta_raw).expect("parse site_metadata.json");
    assert_json_value_oem_clean(&meta_val).expect("site_metadata Law V-L16 clean");

    let asm = KitchenAssembly::from_canonical_json(&fsim_raw)
        .unwrap_or_else(|e| panic!("parse {name}.fsim.json: {e}"));
    let manifest = Scene3dManifest::from_canonical_json(&scene_raw)
        .unwrap_or_else(|e| panic!("parse {name}.scene3d.v1.json: {e}"));
    (asm, manifest, glb_bytes)
}

fn aabb_overlaps(a: &Aabb3d, b: &Aabb3d) -> bool {
    for k in 0..3 {
        if a.max_m[k] <= b.min_m[k] + 1e-4 || b.max_m[k] <= a.min_m[k] + 1e-4 {
            return false;
        }
    }
    true
}

#[test]
fn mall_qsr_400_and_freestanding_qsr_1450_compile_and_pass_full_parity() {
    let root = workspace_root();
    let arch_raw = fs::read_to_string(root.join("assets/kitchens/specs/archetypes.tsv"))
        .expect("read archetypes.tsv");
    let equip_raw = fs::read_to_string(root.join("assets/kitchens/specs/equipment_dimensions.tsv"))
        .expect("read equipment_dimensions.tsv");
    let archetypes = parse_archetypes_tsv(&arch_raw).expect("parse archetypes.tsv");
    let equip_table = parse_equipment_dimensions_tsv(&equip_raw).expect("parse equipment TSV");

    // --- Exemplar #1: Small Mall Food-Court QSR (400 sq ft) ---
    let (mall_asm, mall_scene, mall_glb) = load_exemplar("mall_qsr_400");
    mall_asm
        .validate()
        .expect("mall_qsr_400 KM6.3 physical/NEC/gas validation must pass");
    let mall_plan = mall_asm
        .lower_to_epoch_plan()
        .expect("mall_qsr_400 must lower cleanly to KM6.2 EpochPlan");
    assert!(!mall_plan.epochs.is_empty());

    mall_scene
        .validate(Some(&equip_table), Some(&mall_asm))
        .expect("mall_qsr_400 scene3d 1-to-1 parity & zero-overlap validation must pass");
    assert_eq!(hash_bytes(&mall_glb).to_hex(), mall_scene.glb_blake3_hex);
    assert!(mall_glb.len() <= 15 * 1024 * 1024);
    assert!(mall_scene.triangle_count <= 150_000);

    let mall_fx: BTreeMap<&str, _> = mall_scene
        .fixtures
        .iter()
        .map(|f| (f.fixture_id.as_str(), f))
        .collect();
    let mall_arch = archetypes
        .get("ARCH-KITCHEN-MALL-QSR-400")
        .expect("mall archetype");
    let mall_aisle = mall_fx["undercounter-1"].world_aabb_m.min_m[0]
        - mall_fx["griddle-24-1"].world_aabb_m.max_m[0];
    assert!(
        (mall_aisle - mall_arch.min_aisle_clear_m).abs() <= 0.002,
        "mall QSR cramped aisle {mall_aisle:.4} m drifted > 2 mm from {}",
        mall_arch.min_aisle_clear_m
    );
    // Verify real tight-aisle door-swing conflict between stacked combi-6pan-1 and undercounter-1!
    let combi_sv = &mall_fx["combi-6pan-1"].swept_volumes[0].aabb_world_m;
    let uc_sv = &mall_fx["undercounter-1"].swept_volumes[0].aabb_world_m;
    assert!(
        aabb_overlaps(combi_sv, uc_sv),
        "expected tight-aisle door-swing intersection between combi-6pan-1 and undercounter-1"
    );

    // --- Exemplar #2: Large Freestanding Drive-Thru QSR (1,450 sq ft) ---
    let (dt_asm, dt_scene, dt_glb) = load_exemplar("freestanding_qsr_1450");
    dt_asm
        .validate()
        .expect("freestanding_qsr_1450 KM6.3 physical/NEC/gas validation must pass");
    let dt_plan = dt_asm
        .lower_to_epoch_plan()
        .expect("freestanding_qsr_1450 must lower cleanly to KM6.2 EpochPlan");
    assert!(!dt_plan.epochs.is_empty());
    assert_eq!(
        dt_asm.walk_ins.len(),
        2,
        "must bind both walk-in cooler and freezer"
    );

    dt_scene
        .validate(Some(&equip_table), Some(&dt_asm))
        .expect("freestanding_qsr_1450 scene3d 1-to-1 parity & zero-overlap validation must pass");
    assert_eq!(hash_bytes(&dt_glb).to_hex(), dt_scene.glb_blake3_hex);
    assert!(dt_glb.len() <= 15 * 1024 * 1024);
    assert!(dt_scene.triangle_count <= 150_000);

    let dt_fx: BTreeMap<&str, _> = dt_scene
        .fixtures
        .iter()
        .map(|f| (f.fixture_id.as_str(), f))
        .collect();
    let dt_arch = archetypes
        .get("ARCH-KITCHEN-FREESTANDING-QSR-1450")
        .expect("freestanding archetype");
    let dt_aisle_w = dt_fx["makeline-west-1"].world_aabb_m.min_m[0]
        - dt_fx["griddle-west-1"].world_aabb_m.max_m[0];
    let dt_aisle_e = dt_fx["griddle-east-1"].world_aabb_m.min_m[0]
        - dt_fx["makeline-east-1"].world_aabb_m.max_m[0];
    let dt_corridor = dt_fx["walkin-cooler-1"].world_aabb_m.min_m[0]
        - dt_fx["griddle-east-1"].world_aabb_m.max_m[0];
    assert!((dt_aisle_w - dt_arch.min_aisle_clear_m).abs() <= 0.002);
    assert!((dt_aisle_e - dt_arch.min_aisle_clear_m).abs() <= 0.002);
    assert!((dt_corridor - dt_arch.primary_corridor_m).abs() <= 0.002);
}

#[test]
fn planted_negative_overlap_nec_overload_and_oem_leak_refused() {
    let root = workspace_root();
    let equip_raw = fs::read_to_string(root.join("assets/kitchens/specs/equipment_dimensions.tsv"))
        .expect("read equipment_dimensions.tsv");
    let equip_table = parse_equipment_dimensions_tsv(&equip_raw).expect("parse equipment TSV");

    // 1. Overlapping static fixture injection fails closed with STATIC_FIXTURE_OVERLAP.
    let (_mall_asm, mut mall_scene, _) = load_exemplar("mall_qsr_400");
    let griddle_idx = mall_scene
        .fixtures
        .iter()
        .position(|f| f.fixture_id == "griddle-24-1")
        .expect("griddle-24-1");
    // Slide griddle-24-1 south into fryer-twin-1!
    mall_scene.fixtures[griddle_idx].pose.y_m = 1.400;
    mall_scene.fixtures[griddle_idx].world_aabb_m = Aabb3d::from_pose_and_extents(
        mall_scene.fixtures[griddle_idx].pose,
        mall_scene.fixtures[griddle_idx].local_extents_m,
    );
    let overlap_errs = mall_scene
        .validate(Some(&equip_table), None)
        .expect_err("overlapping fixture must fail closed");
    assert!(
        overlap_errs
            .iter()
            .any(|d| d.code == "STATIC_FIXTURE_OVERLAP"),
        "expected STATIC_FIXTURE_OVERLAP, got {overlap_errs:?}"
    );

    // 2. NEC 210.20 continuous load overload on freestanding QSR 3-phase circuit fails closed.
    let (mut dt_asm, _, _) = load_exemplar("freestanding_qsr_1450");
    if let Some(ckt) = dt_asm
        .circuits
        .iter_mut()
        .find(|c| c.circuit_id == "ckt-booster-3ph-150a")
    {
        ckt.breaker_amps = 50.0; // 14.4 kW limit < 36 kW booster!
    }
    let nec_errs = dt_asm
        .validate()
        .expect_err("NEC 210.20 overload must fail closed");
    assert!(
        nec_errs
            .iter()
            .any(|d| d.code == "NEC_CONTINUOUS_LOAD_EXCEEDED"),
        "expected NEC_CONTINUOUS_LOAD_EXCEEDED, got {nec_errs:?}"
    );

    // 3. Brand names are accepted (Law V-L16 lifted by the owner, 2026-11-28).
    let (clean_asm, _, _) = load_exemplar("freestanding_qsr_1450");
    let clean_json = clean_asm.to_canonical_json().expect("encode");
    let branded = clean_json.replace("freestanding_qsr_1450", "hoshizaki_qsr_1450");
    assert_ne!(branded, clean_json);
    let back = KitchenAssembly::from_canonical_json(&branded).expect("brand names are allowed");
    assert_eq!(back.assembly_id, "hoshizaki_qsr_1450");
}
