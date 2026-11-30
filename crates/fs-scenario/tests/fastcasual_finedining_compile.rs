//! Rust `.fsim.json` + `fs.kitchen.scene3d.v1` + BLAKE3 parity & planted-negative
//! compilation tests for KM10.4 Canonical 3D Exemplars #3 (`fast_casual_1100`)
//! and #4 (`fine_dining_950`).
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
    CulinaryGesture, CulinaryGestureKind, GestureTrigger, HeatingSourceKind, KitchenAssembly,
    VesselMaterial, assert_json_value_oem_clean, parse_canonical_json,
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

#[test]
fn fast_casual_1100_and_fine_dining_950_compile_and_pass_full_parity() {
    let root = workspace_root();
    let arch_raw = fs::read_to_string(root.join("assets/kitchens/specs/archetypes.tsv"))
        .expect("read archetypes.tsv");
    let equip_raw = fs::read_to_string(root.join("assets/kitchens/specs/equipment_dimensions.tsv"))
        .expect("read equipment_dimensions.tsv");
    let archetypes = parse_archetypes_tsv(&arch_raw).expect("parse archetypes.tsv");
    let equip_table = parse_equipment_dimensions_tsv(&equip_raw).expect("parse equipment TSV");

    // --- Exemplar #3: Fast-Casual Assembly-Line Kitchen (~1,100 sq ft) ---
    let (fc_asm, fc_scene, fc_glb) = load_exemplar("fast_casual_1100");
    fc_asm
        .validate()
        .expect("fast_casual_1100 KM6.3 physical/NEC/gas validation must pass");
    let fc_plan = fc_asm
        .lower_to_epoch_plan()
        .expect("fast_casual_1100 must lower cleanly to KM6.2 EpochPlan");
    assert!(!fc_plan.epochs.is_empty());

    fc_scene
        .validate(Some(&equip_table), Some(&fc_asm))
        .expect("fast_casual_1100 scene3d 1-to-1 parity & zero-overlap validation must pass");
    assert_eq!(hash_bytes(&fc_glb).to_hex(), fc_scene.glb_blake3_hex);
    assert!(fc_glb.len() <= 15 * 1024 * 1024);
    assert!(fc_scene.triangle_count <= 150_000);

    let fc_fx: BTreeMap<&str, _> = fc_scene
        .fixtures
        .iter()
        .map(|f| (f.fixture_id.as_str(), f))
        .collect();
    let fc_arch = archetypes
        .get("ARCH-KITCHEN-FAST-CASUAL-1100")
        .expect("fast-casual archetype");
    let fc_exhibition_aisle = fc_fx["griddle-48-1"].world_aabb_m.min_m[1]
        - fc_fx["steamtable-hot-1"].world_aabb_m.max_m[1];
    let fc_boh_corridor = fc_fx["preptable-boh-2"].world_aabb_m.min_m[1]
        - fc_fx["preptable-boh-1"].world_aabb_m.max_m[1];
    assert!(
        (fc_exhibition_aisle - fc_arch.min_aisle_clear_m).abs() <= 0.002,
        "fast_casual exhibition aisle {fc_exhibition_aisle:.4} m drifted > 2 mm"
    );
    assert!(
        (fc_boh_corridor - fc_arch.primary_corridor_m).abs() <= 0.002,
        "fast_casual BOH corridor {fc_boh_corridor:.4} m drifted > 2 mm"
    );

    // --- Exemplar #4: Michelin Fine-Dining Brigade Kitchen (~950 sq ft) ---
    let (fd_asm, fd_scene, fd_glb) = load_exemplar("fine_dining_950");
    fd_asm
        .validate()
        .expect("fine_dining_950 KM6.3 physical/NEC/gas/PTFE/induction validation must pass");
    let fd_plan = fd_asm
        .lower_to_epoch_plan()
        .expect("fine_dining_950 must lower cleanly to KM6.2 EpochPlan");
    assert!(!fd_plan.epochs.is_empty());

    fd_scene
        .validate(Some(&equip_table), Some(&fd_asm))
        .expect("fine_dining_950 scene3d 1-to-1 parity & zero-overlap validation must pass");
    assert_eq!(hash_bytes(&fd_glb).to_hex(), fd_scene.glb_blake3_hex);
    assert!(fd_glb.len() <= 15 * 1024 * 1024);
    assert!(fd_scene.triangle_count <= 150_000);

    // Assert gas-vs-induction contrast in the exact same Euro island room
    let range = fd_asm
        .fixtures
        .iter()
        .find(|f| f.fixture_id == "range-saucier-1")
        .expect("range-saucier-1");
    let induction = fd_asm
        .fixtures
        .iter()
        .find(|f| f.fixture_id == "induction-poisson-1")
        .expect("induction-poisson-1");
    assert_eq!(range.heating_source, HeatingSourceKind::GasBurner);
    assert!(range.gas_header_id.is_some());
    assert_eq!(induction.heating_source, HeatingSourceKind::InductionCoil);
    assert_eq!(induction.circuit_id.as_deref(), Some("ckt-ind-3ph-60a"));
    assert_eq!(induction.hob_diameter_mm, Some(280.0));

    // Assert contrasting cookware material cards on the fine-dining cookware rack
    let vessel_mats: BTreeMap<&str, VesselMaterial> = fd_asm
        .vessels
        .iter()
        .map(|v| (v.vessel_id.as_str(), v.material))
        .collect();
    assert_eq!(
        vessel_mats.get("vessel-copper-saucier"),
        Some(&VesselMaterial::CopperNonMagnetic)
    );
    assert_eq!(
        vessel_mats.get("vessel-triply-poisson"),
        Some(&VesselMaterial::StainlessCladMagnetic)
    );
    assert_eq!(
        vessel_mats.get("vessel-ptfe-emulsion"),
        Some(&VesselMaterial::PtfeCoatedStainless)
    );

    // Assert ALL 4 Euro island perimeter aisles >= 42 in (1.067 m) and exact 12 in (0.305 m) pass heatlamps
    let fd_fx: BTreeMap<&str, _> = fd_scene
        .fixtures
        .iter()
        .map(|f| (f.fixture_id.as_str(), f))
        .collect();
    let fd_arch = archetypes
        .get("ARCH-KITCHEN-FINE-DINING-BRIGADE-950")
        .expect("fine-dining archetype");
    let west_aisle = fd_fx["range-saucier-1"].world_aabb_m.min_m[0]
        - fd_fx["combi-pastry-10pan"].world_aabb_m.max_m[0];
    let east_aisle = fd_fx["reachin-retarder-1"].world_aabb_m.min_m[0]
        - fd_fx["induction-poisson-1"].world_aabb_m.max_m[0];
    let south_aisle = fd_fx["range-saucier-1"].world_aabb_m.min_m[1]
        - fd_fx["pass-table-1"].world_aabb_m.max_m[1];
    let north_aisle = fd_fx["reachin-retarder-1"].world_aabb_m.min_m[1]
        - fd_fx["charbroiler-rotisseur-1"].world_aabb_m.max_m[1];
    for (side, val) in [
        ("west", west_aisle),
        ("east", east_aisle),
        ("south", south_aisle),
        ("north", north_aisle),
    ] {
        assert!(
            val >= fd_arch.min_aisle_clear_m - 1e-4,
            "fine_dining {side} island aisle {val:.4} m < required {:.4} m",
            fd_arch.min_aisle_clear_m
        );
    }

    let pass_top_z = fd_fx["pass-table-1"].world_aabb_m.max_m[2];
    for hl_id in ["heatlamp-pass-left", "heatlamp-pass-right"] {
        let mount_h = fd_fx[hl_id].world_aabb_m.min_m[2] - pass_top_z;
        assert!(
            (mount_h - 0.305).abs() <= 0.002,
            "{hl_id} mount height {mount_h:.4} m != exact 12 in (0.305 m)"
        );
    }
}

#[test]
fn planted_negative_copper_on_induction_ptfe_overheat_overlap_and_oem_refused() {
    let root = workspace_root();
    let equip_raw = fs::read_to_string(root.join("assets/kitchens/specs/equipment_dimensions.tsv"))
        .expect("read equipment_dimensions.tsv");
    let equip_table = parse_equipment_dimensions_tsv(&equip_raw).expect("parse equipment TSV");

    // 1. Non-magnetic copper vessel loaded onto induction suite fails closed with NON_MAGNETIC_VESSEL_ON_INDUCTION.
    let (mut fd_copper_asm, _, _) = load_exemplar("fine_dining_950");
    fd_copper_asm.gestures.push(CulinaryGesture {
        gesture_id: "g99-bad-copper-on-induction".to_string(),
        trigger: GestureTrigger::AtTime { time_s: 15.0 },
        kind: CulinaryGestureKind::LoadVessel {
            vessel_id: "vessel-copper-saucier".to_string(),
            fixture_id: "induction-poisson-1".to_string(),
            batch_id: None,
        },
    });
    let copper_errs = fd_copper_asm
        .validate()
        .expect_err("non-magnetic copper on induction must fail closed");
    assert!(
        copper_errs
            .iter()
            .any(|d| d.code == "NON_MAGNETIC_VESSEL_ON_INDUCTION"),
        "expected NON_MAGNETIC_VESSEL_ON_INDUCTION, got {copper_errs:?}"
    );

    // 2. PTFE cookware heated above 260 C (533.15 K) fails closed with PTFE_OVERHEAT_LIMIT.
    let (mut fd_ptfe_asm, _, _) = load_exemplar("fine_dining_950");
    for g in &mut fd_ptfe_asm.gestures {
        if g.gesture_id == "g04-set-induction-safe-ptfe"
            && let CulinaryGestureKind::SetBurner {
                target_surface_k, ..
            } = &mut g.kind
        {
            *target_surface_k = Some(555.0);
        }
    }
    let ptfe_errs = fd_ptfe_asm
        .validate()
        .expect_err("PTFE overheat > 260 C must fail closed");
    assert!(
        ptfe_errs.iter().any(|d| d.code == "PTFE_OVERHEAT_LIMIT"),
        "expected PTFE_OVERHEAT_LIMIT, got {ptfe_errs:?}"
    );

    // 3. Oversized pan exceeding 1.25x induction hob diameter (280 mm * 1.25 = 350 mm) fails closed.
    let (mut fd_hob_asm, _, _) = load_exemplar("fine_dining_950");
    if let Some(v) = fd_hob_asm
        .vessels
        .iter_mut()
        .find(|v| v.vessel_id == "vessel-ptfe-emulsion")
    {
        v.diameter_or_width_mm = 380.0;
    }
    let hob_errs = fd_hob_asm
        .validate()
        .expect_err("oversized pan on 280 mm induction hob must fail closed");
    assert!(
        hob_errs.iter().any(|d| d.code == "PAN_EXCEEDS_HOB"),
        "expected PAN_EXCEEDS_HOB, got {hob_errs:?}"
    );

    // 4. Overlapping static fixture injection in fast_casual_1100 fails closed with STATIC_FIXTURE_OVERLAP.
    let (_fc_asm, mut fc_scene, _) = load_exemplar("fast_casual_1100");
    let char_idx = fc_scene
        .fixtures
        .iter()
        .position(|f| f.fixture_id == "charbroiler-36-1")
        .expect("charbroiler-36-1");
    fc_scene.fixtures[char_idx].pose.x_m = 1.600; // Slide into griddle-48-1!
    fc_scene.fixtures[char_idx].world_aabb_m = Aabb3d::from_pose_and_extents(
        fc_scene.fixtures[char_idx].pose,
        fc_scene.fixtures[char_idx].local_extents_m,
    );
    let overlap_errs = fc_scene
        .validate(Some(&equip_table), None)
        .expect_err("overlapping fixture must fail closed");
    assert!(
        overlap_errs
            .iter()
            .any(|d| d.code == "STATIC_FIXTURE_OVERLAP"),
        "expected STATIC_FIXTURE_OVERLAP, got {overlap_errs:?}"
    );

    // 5. Brand names are accepted (Law V-L16 lifted by the owner, 2026-11-28).
    let (clean_asm, _, _) = load_exemplar("fine_dining_950");
    let clean_json = clean_asm.to_canonical_json().expect("encode");
    let branded = clean_json.replace("fine_dining_950", "vulcan_brigade_950");
    assert_ne!(branded, clean_json);
    let back = KitchenAssembly::from_canonical_json(&branded).expect("brand names are allowed");
    assert_eq!(back.assembly_id, "vulcan_brigade_950");
}
