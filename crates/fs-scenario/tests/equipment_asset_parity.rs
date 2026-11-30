//! Rust manifest & KM6.3 / KM0.4 parity verification for all KM10.2 generated
//! 3D commercial kitchen equipment, cookware, utensil, and morph-target food assets.
//!
//! Uses `use fs_scenario::kitchen; #[path = "../src/scene3d.rs"] mod scene3d;`
//! so zero edits to `crates/fs-scenario/src/lib.rs`, `Cargo.toml`, or `Cargo.lock`
//! are required.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

use fs_blake3::hash_bytes;
use fs_scenario::kitchen;

#[path = "../src/scene3d.rs"]
mod scene3d;

use kitchen::{
    AmbientClimate, FixedShellLayer, FixtureInstance, HeatingSourceKind, JsonValue,
    KITCHEN_ASSEMBLY_SCHEMA_VERSION, KitchenAssembly, assert_json_value_oem_clean,
    is_valid_generic_archetype_id, parse_canonical_json,
};
use scene3d::{Scene3dManifest, parse_equipment_dimensions_tsv};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn paired_single_fixture_assembly(manifest: &Scene3dManifest) -> KitchenAssembly {
    let fx = &manifest.fixtures[0];
    KitchenAssembly {
        schema_version: KITCHEN_ASSEMBLY_SCHEMA_VERSION,
        assembly_id: manifest.scene_id.clone(),
        shell: FixedShellLayer {
            width_mm: manifest.room_shell.width_m * 1000.0,
            depth_mm: manifest.room_shell.depth_m * 1000.0,
            ceiling_height_mm: manifest.room_shell.ceiling_height_m * 1000.0,
            wall_u_value_w_m2_k: 0.45,
            slab_temp_k: 292.15,
        },
        ambient: AmbientClimate::from_elevation(0.0, 297.15, 0.45).expect("valid climate"),
        hoods: Vec::new(),
        circuits: Vec::new(),
        gas_headers: Vec::new(),
        fixtures: vec![FixtureInstance {
            fixture_id: fx.fixture_id.clone(),
            archetype_id: fx.archetype_id.clone(),
            cavity_class: None,
            heating_source: HeatingSourceKind::PassiveInsulated,
            x_mm: fx.pose.x_m * 1000.0,
            y_mm: fx.pose.y_m * 1000.0,
            width_mm: fx.local_extents_m[0] * 1000.0,
            depth_mm: fx.local_extents_m[1] * 1000.0,
            height_mm: fx.local_extents_m[2] * 1000.0,
            rated_power_w: 0.0,
            circuit_id: None,
            gas_header_id: None,
            hob_diameter_mm: None,
            rack_pitch_mm: None,
            cavity_width_mm: None,
            cavity_depth_mm: None,
            cavity_height_mm: None,
            matdb_card_digests: BTreeMap::new(),
            si_parameters: BTreeMap::new(),
            front_facing: None,
        }],
        walk_ins: Vec::new(),
        carriers: Vec::new(),
        vessels: Vec::new(),
        batches: Vec::new(),
        gestures: Vec::new(),
    }
}

fn json_str<'a>(obj: &'a BTreeMap<String, JsonValue>, key: &str) -> &'a str {
    match obj.get(key) {
        Some(JsonValue::String(s)) => s.as_str(),
        other => panic!("expected string for {key}, got {other:?}"),
    }
}

#[test]
fn all_km10_2_equipment_manifests_pass_scene3d_km63_km04_and_blake3_parity() {
    let root = workspace_root();
    let tsv_raw = fs::read_to_string(root.join("assets/kitchens/specs/equipment_dimensions.tsv"))
        .expect("read equipment_dimensions.tsv");
    let equip_table = parse_equipment_dimensions_tsv(&tsv_raw).expect("parse equipment TSV");

    let equip_dir = root.join("assets/kitchens/equipment");
    let index_raw =
        fs::read_to_string(equip_dir.join("catalog_index.json")).expect("read catalog_index.json");
    let index_val = parse_canonical_json(&index_raw).expect("parse catalog_index.json");
    assert_json_value_oem_clean(&index_val).expect("catalog_index Law V-L16 clean");

    let JsonValue::Object(index_obj) = &index_val else {
        panic!("catalog_index.json root must be object");
    };
    let JsonValue::Array(assets) = index_obj.get("assets").expect("assets array") else {
        panic!("catalog_index.assets must be array");
    };
    assert!(
        assets.len() >= 65,
        "expected >= 65 generated equipment assets, found {}",
        assets.len()
    );

    let mut seen_archetypes = BTreeSet::new();
    let matdb_root = root.join("data/matdb/kitchen-v1");

    for entry in assets {
        let JsonValue::Object(rec) = entry else {
            panic!("catalog asset entry must be object");
        };
        let aid = json_str(rec, "archetype_id");
        let asset_class = json_str(rec, "asset_class");
        let matdb_card = json_str(rec, "matdb_card");
        let manifest_file = json_str(rec, "manifest_path");
        let glb_file = json_str(rec, "glb_path");

        assert!(
            seen_archetypes.insert(aid.to_string()),
            "duplicate archetype_id {aid}"
        );
        assert!(
            is_valid_generic_archetype_id(aid),
            "invalid generic archetype_id {aid}"
        );
        assert!(
            equip_table.contains_key(aid),
            "archetype {aid} missing from equipment_dimensions.tsv"
        );

        // Verify paired KM0.4 surface/kinetic material pack exists on disk.
        let card_manifest = matdb_root.join(matdb_card).join("manifest.tsv");
        assert!(
            card_manifest.is_file(),
            "asset {aid} references missing KM0.4 matdb card {}",
            card_manifest.display()
        );

        // Parse & validate fs.kitchen.scene3d.v1 manifest against TSV + KM6.3 KitchenAssembly.
        let m_raw = fs::read_to_string(equip_dir.join(manifest_file))
            .unwrap_or_else(|e| panic!("read {manifest_file}: {e}"));
        let manifest = Scene3dManifest::from_canonical_json(&m_raw)
            .unwrap_or_else(|e| panic!("parse {manifest_file}: {e}"));
        let paired_asm = paired_single_fixture_assembly(&manifest);
        manifest
            .validate(Some(&equip_table), Some(&paired_asm))
            .unwrap_or_else(|diags| panic!("manifest {aid} failed validation: {diags:?}"));

        // Verify bit-exact Rust fs-blake3 == Python blake3_hex on the actual exported .glb!
        let glb_bytes =
            fs::read(equip_dir.join(glb_file)).unwrap_or_else(|e| panic!("read {glb_file}: {e}"));
        assert_eq!(
            hash_bytes(&glb_bytes).to_hex(),
            manifest.glb_blake3_hex,
            "Rust fs-blake3 vs Python BLAKE3 mismatch on {glb_file}"
        );

        // Verify KM10.2 polygon budgets.
        let tris = manifest.triangle_count;
        if asset_class == "appliance" {
            assert!(tris <= 2_500, "{aid} appliance exceeds 2500 tris: {tris}");
        } else {
            assert!(
                tris <= 800,
                "{aid} ({asset_class}) exceeds 800 tris: {tris}"
            );
        }

        // Verify KM10.6 two-handed & tool grasp socket completeness.
        let fx = &manifest.fixtures[0];
        let sockets: BTreeSet<&str> = fx.sockets.iter().map(|s| s.socket_id.as_str()).collect();
        if aid == "NSF-SPEEDRACK-20PAN" {
            assert!(sockets.contains("push_bar_L"));
            assert!(sockets.contains("push_bar_R"));
            assert_eq!(
                fx.joints.len(),
                4,
                "speed rack must expose 4 swivel casters"
            );
        } else if aid.starts_with("NSF-CHEF-KNIFE-") {
            assert!(sockets.contains("pinch_grip_R"));
            assert!(sockets.contains("claw_zone_L"));
        } else if aid.starts_with("NSF-STOCKPOT-")
            || aid.starts_with("NSF-HOTEL-PAN-")
            || aid.starts_with("NSF-SKILLET-")
            || aid == "NSF-CARRIER-INSULATED"
        {
            assert!(sockets.contains("grip_L"), "{aid} missing grip_L");
            assert!(sockets.contains("grip_R"), "{aid} missing grip_R");
        }
    }

    // Verify all flagship families from KM10.2 spec are present in the catalog.
    for required in [
        "NSF-RANGE-GAS-6B",
        "NSF-SALAMANDER-36",
        "NSF-GRIDDLE-24",
        "NSF-GRIDDLE-36",
        "NSF-GRIDDLE-48",
        "NSF-CHARBROILER-36",
        "NSF-FRYER-TWIN-50LB",
        "NSF-INDUCTION-HOB-2Z",
        "NSF-INDUCTION-SUITE-4Z",
        "NSF-COMBI-6PAN",
        "NSF-COMBI-10PAN",
        "NSF-COMBI-20PAN-ROLLIN",
        "NSF-TILT-SKILLET-40GAL",
        "NSF-KETTLE-40GAL",
        "NSF-MICROWAVE-COMM",
        "NSF-TOASTER-CONVEYOR",
        "NSF-AIRFRYER-COMM",
        "NSF-SOUSVIDE-BATH",
        "NSF-HEATLAMP-STRIP-48",
        "NSF-HOLDING-CABINET",
        "NSF-WALKIN-COOLER",
        "NSF-WALKIN-FREEZER",
        "NSF-BLAST-CHILLER-15PAN",
        "NSF-REACHIN-1D",
        "NSF-REACHIN-2D",
        "NSF-UNDERCOUNTER-2D",
        "NSF-MAKELINE-COLD-72",
        "NSF-STEAMTABLE-HOT-60",
        "NSF-ICEMACHINE-AIRCOOLED",
        "NSF-HOOD-TYPE1-CANOPY",
        "NSF-HOOD-TYPE2-CONDENSATE",
        "NSF-DISHWASHER-DOOR",
        "NSF-DISHWASHER-CONVEYOR",
        "NSF-BOOSTER-HEATER-36KW",
        "NSF-SINK-3COMP",
        "NSF-PREPTABLE-48",
        "NSF-PREPTABLE-72",
        "NSF-PREPTABLE-96",
        "NSF-SPEEDRACK-20PAN",
        "NSF-SKILLET-8IN",
        "NSF-SKILLET-12IN",
        "NSF-STOCKPOT-40QT",
        "NSF-CARRIER-INSULATED",
        "NSF-CHEF-KNIFE-10IN",
        "NSF-SLICER-ROTARY",
        "NSF-GRATER-BOX",
        "NSF-PROCESSOR-SBLADE",
        "ARCH-FOOD-STEAK-RIBEYE",
        "ARCH-FOOD-SOURDOUGH-BOULE",
    ] {
        assert!(
            seen_archetypes.contains(required),
            "missing required KM10.2 asset {required}"
        );
    }
}
