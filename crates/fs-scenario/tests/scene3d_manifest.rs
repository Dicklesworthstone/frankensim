//! Integration & planted-negative tests for `fs.kitchen.scene3d.v1` manifest
//! codec, SI dimension table parsers, OBB/AABB zero-overlap collision gate,
//! swept-volume clearance gate, Law V-L16 OEM brand refusal, and KM6.3
//! `KitchenAssembly` 1-to-1 parity validation (KM10.1).

use std::collections::BTreeMap;

use fs_scenario::kitchen;

#[path = "../src/scene3d.rs"]
mod scene3d;

use kitchen::{
    AmbientClimate, FixedShellLayer, FixtureInstance, HeatingSourceKind,
    KITCHEN_ASSEMBLY_SCHEMA_VERSION, KitchenAssembly, KitchenIrError,
};
use scene3d::{
    Aabb3d, ArticulationJoint3d, CoordinateContract, DEFAULT_MAX_SCENE_TRIANGLES, FixtureScene3d,
    InteractionSocket3d, JointAxis, Pose3d, RoomShell3d, SCENE3D_SCHEMA_ID, SCENE3D_SCHEMA_VERSION,
    Scene3dManifest, SocketKind, SweptVolume3d, SweptVolumeKind, ThermalMaterialSlot3d,
    parse_anthropometrics_tsv, parse_archetypes_tsv, parse_equipment_dimensions_tsv,
};

const ARCHETYPES_TSV: &str = include_str!("../../../assets/kitchens/specs/archetypes.tsv");
const EQUIPMENT_TSV: &str = include_str!("../../../assets/kitchens/specs/equipment_dimensions.tsv");
const ANTHRO_TSV: &str = include_str!("../../../assets/kitchens/specs/anthropometrics.tsv");

fn hex64(ch: char) -> String {
    std::iter::repeat_n(ch, 64).collect()
}

fn build_valid_manifest_and_assembly() -> (Scene3dManifest, KitchenAssembly) {
    let table_pose = Pose3d {
        x_m: 0.400,
        y_m: 0.400,
        z_m: 0.0,
        yaw_rad: 0.0,
    };
    let table_extents = [1.524, 0.762, 0.914];
    let table_fx = FixtureScene3d {
        fixture_id: "prep-table-1".to_string(),
        archetype_id: "NSF-PREP-TABLE-SS-60IN".to_string(),
        gltf_node: "fx_prep_table_1".to_string(),
        pose: table_pose,
        local_extents_m: table_extents,
        world_aabb_m: Aabb3d::from_pose_and_extents(table_pose, table_extents),
        swept_volumes: Vec::new(),
        joints: Vec::new(),
        sockets: vec![
            InteractionSocket3d {
                socket_id: "stance_front".to_string(),
                kind: SocketKind::StanceAnchor,
                local_pos_m: [0.762, -0.450, 0.0],
                forward_dir: [0.0, 1.0, 0.0],
            },
            InteractionSocket3d {
                socket_id: "pan_seat_center".to_string(),
                kind: SocketKind::PanSeat,
                local_pos_m: [0.762, 0.381, 0.914],
                forward_dir: [0.0, 0.0, 1.0],
            },
        ],
        thermal_slots: vec![ThermalMaterialSlot3d {
            slot_id: "worktop_surface".to_string(),
            material_name: "brushed_ss304".to_string(),
            bound_channel: "prep-table-1.surface_temp_k".to_string(),
        }],
        triangle_count: 640,
    };

    // Place a reach-in cooler flush to the right of the prep table (exact 0.0 mm gap!)
    // with its front door swinging forward into the open aisle (-Y side).
    let cooler_pose = Pose3d {
        x_m: 1.924,
        y_m: 0.400,
        z_m: 0.0,
        yaw_rad: 0.0,
    };
    let cooler_extents = [0.686, 0.813, 2.057];
    let cooler_fx = FixtureScene3d {
        fixture_id: "reachin-freezer-1".to_string(),
        archetype_id: "NSF-REACHIN-FREEZER-1DOOR".to_string(),
        gltf_node: "fx_reachin_freezer_1".to_string(),
        pose: cooler_pose,
        local_extents_m: cooler_extents,
        world_aabb_m: Aabb3d::from_pose_and_extents(cooler_pose, cooler_extents),
        swept_volumes: vec![SweptVolume3d {
            volume_id: "door_front_swing".to_string(),
            kind: SweptVolumeKind::DoorSwing,
            aabb_world_m: Aabb3d {
                min_m: [1.924, 0.050, 0.150],
                max_m: [2.610, 0.400, 1.900],
            },
            clearance_required_m: 0.350,
        }],
        joints: vec![ArticulationJoint3d {
            joint_id: "front_door".to_string(),
            node_name: "fx_reachin_freezer_1_door".to_string(),
            hinge_axis: JointAxis::Z,
            pivot_local_m: [0.035, 0.0, 1.025],
            angle_min_rad: 0.0,
            angle_max_rad: 2.094_395_102_393_195_3,
            bound_signal: "reachin-freezer-1.door_open_fraction".to_string(),
        }],
        sockets: vec![
            InteractionSocket3d {
                socket_id: "door_handle_right".to_string(),
                kind: SocketKind::RightHandGrasp,
                local_pos_m: [0.630, -0.045, 1.150],
                forward_dir: [0.0, 1.0, 0.0],
            },
            InteractionSocket3d {
                socket_id: "stance_door".to_string(),
                kind: SocketKind::StanceAnchor,
                local_pos_m: [0.343, -0.500, 0.0],
                forward_dir: [0.0, 1.0, 0.0],
            },
        ],
        thermal_slots: vec![ThermalMaterialSlot3d {
            slot_id: "cabinet_shell".to_string(),
            material_name: "brushed_ss304".to_string(),
            bound_channel: "reachin-freezer-1.shell_temp_k".to_string(),
        }],
        triangle_count: 1_240,
    };

    let manifest = Scene3dManifest {
        schema_id: SCENE3D_SCHEMA_ID.to_string(),
        schema_version: SCENE3D_SCHEMA_VERSION,
        scene_id: "calibration-mall-qsr-v1".to_string(),
        archetype_id: "ARCH-KITCHEN-MALL-QSR-400".to_string(),
        glb_path: "calibration_mall_qsr.glb".to_string(),
        glb_blake3_hex: hex64('a'),
        glb_sha256_hex: Some(hex64('b')),
        triangle_count: 2_480,
        max_triangle_budget: 120_000,
        coordinate_contract: CoordinateContract::canonical(),
        room_shell: RoomShell3d {
            width_m: 4.880,
            depth_m: 7.620,
            ceiling_height_m: 2.743,
        },
        fixtures: vec![table_fx, cooler_fx],
    };

    let assembly = KitchenAssembly {
        schema_version: KITCHEN_ASSEMBLY_SCHEMA_VERSION,
        assembly_id: "calibration-mall-qsr-v1".to_string(),
        shell: FixedShellLayer {
            width_mm: 4_880.0,
            depth_mm: 7_620.0,
            ceiling_height_mm: 2_743.0,
            wall_u_value_w_m2_k: 0.45,
            slab_temp_k: 292.15,
        },
        ambient: AmbientClimate::from_elevation(0.0, 297.15, 0.45).expect("valid climate"),
        hoods: Vec::new(),
        circuits: Vec::new(),
        gas_headers: Vec::new(),
        fixtures: vec![
            FixtureInstance {
                fixture_id: "prep-table-1".to_string(),
                archetype_id: "NSF-PREP-TABLE-SS-60IN".to_string(),
                cavity_class: None,
                heating_source: HeatingSourceKind::PassiveInsulated,
                x_mm: 400.0,
                y_mm: 400.0,
                width_mm: 1_524.0,
                depth_mm: 762.0,
                height_mm: 914.0,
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
            },
            FixtureInstance {
                fixture_id: "reachin-freezer-1".to_string(),
                archetype_id: "NSF-REACHIN-FREEZER-1DOOR".to_string(),
                cavity_class: None,
                heating_source: HeatingSourceKind::CompressorRefrigeration,
                x_mm: 1_924.0,
                y_mm: 400.0,
                width_mm: 686.0,
                depth_mm: 813.0,
                height_mm: 2_057.0,
                rated_power_w: 850.0,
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
            },
        ],
        walk_ins: Vec::new(),
        carriers: Vec::new(),
        vessels: Vec::new(),
        batches: Vec::new(),
        gestures: Vec::new(),
    };

    (manifest, assembly)
}

#[test]
fn cited_si_tsv_tables_parse_cleanly_and_pass_law_vl16() {
    let archetypes = parse_archetypes_tsv(ARCHETYPES_TSV).expect("archetypes.tsv valid");
    assert_eq!(archetypes.len(), 5);
    assert!(archetypes.contains_key("ARCH-KITCHEN-MALL-QSR-400"));
    assert!(archetypes.contains_key("ARCH-KITCHEN-FREESTANDING-QSR-1450"));
    assert!(archetypes.contains_key("ARCH-KITCHEN-FAST-CASUAL-1100"));
    assert!(archetypes.contains_key("ARCH-KITCHEN-FINE-DINING-BRIGADE-950"));
    assert!(archetypes.contains_key("ARCH-KITCHEN-COMMISSARY-3200"));
    for spec in archetypes.values() {
        assert!(spec.hood_bottom_clearance_m >= 1.98 && spec.hood_bottom_clearance_m <= 2.14);
        assert!(spec.min_aisle_clear_m >= 0.914);
        assert!(spec.max_scene_triangles <= DEFAULT_MAX_SCENE_TRIANGLES);
        assert!(!spec.source_citation.is_empty());
    }

    let equip = parse_equipment_dimensions_tsv(EQUIPMENT_TSV).expect("equipment.tsv valid");
    assert!(equip.len() >= 45);
    let table = equip
        .get("NSF-PREP-TABLE-SS-60IN")
        .expect("60 in prep table present");
    assert!((table.width_m - 1.524).abs() < 1e-9);
    assert!((table.depth_m - 0.762).abs() < 1e-9);
    assert!((table.height_m - 0.914).abs() < 1e-9);

    let anthro = parse_anthropometrics_tsv(ANTHRO_TSV).expect("anthropometrics.tsv valid");
    assert_eq!(anthro.len(), 3);
    let p05 = anthro.get("P05_FEMALE").expect("P05");
    let p50 = anthro.get("P50_ADULT").expect("P50");
    let p95 = anthro.get("P95_MALE").expect("P95");
    assert!(p05.standing_height_m < p50.standing_height_m);
    assert!(p50.standing_height_m < p95.standing_height_m);
    assert!(p05.forward_reach_m < p95.forward_reach_m);
}

#[test]
fn canonical_roundtrip_digest_and_assembly_parity_pass() {
    let equip = parse_equipment_dimensions_tsv(EQUIPMENT_TSV).expect("equipment.tsv");
    let (manifest, assembly) = build_valid_manifest_and_assembly();

    manifest
        .validate(Some(&equip), Some(&assembly))
        .expect("valid manifest with flush side-by-side fixtures passes");

    let json_a = manifest.to_canonical_json().expect("encode");
    let reparsed = Scene3dManifest::from_canonical_json(&json_a).expect("decode");
    assert_eq!(reparsed, manifest);

    let json_b = reparsed.to_canonical_json().expect("re-encode");
    assert_eq!(json_a, json_b);
    assert_eq!(
        manifest.content_hash().expect("hash a"),
        reparsed.content_hash().expect("hash b")
    );

    // Coordinate contract roundtrip check (Blender Z-up <-> glTF Y-up).
    let pt_b = [1.524, 0.762, 0.914];
    let pt_g = manifest.coordinate_contract.blender_to_gltf_point(pt_b);
    assert!((pt_g[0] - 1.524).abs() < 1e-12);
    assert!((pt_g[1] - 0.914).abs() < 1e-12);
    assert!((pt_g[2] + 0.762).abs() < 1e-12);
    let back = manifest.coordinate_contract.gltf_to_blender_point(pt_g);
    assert!((back[0] - pt_b[0]).abs() < 1e-12);
    assert!((back[1] - pt_b[1]).abs() < 1e-12);
    assert!((back[2] - pt_b[2]).abs() < 1e-12);
}

#[test]
fn planted_negative_static_overlap_axis_aligned_and_yaw_rotated_refused() {
    let equip = parse_equipment_dimensions_tsv(EQUIPMENT_TSV).expect("equipment.tsv");
    let (mut manifest, _) = build_valid_manifest_and_assembly();

    // Shift reach-in cooler 5 mm into the prep table (axis-aligned overlap).
    manifest.fixtures[1].pose.x_m = 1.919;
    manifest.fixtures[1].world_aabb_m = Aabb3d::from_pose_and_extents(
        manifest.fixtures[1].pose,
        manifest.fixtures[1].local_extents_m,
    );
    let errs = manifest
        .validate(Some(&equip), None)
        .expect_err("axis-aligned overlap must fail");
    assert!(
        errs.iter().any(|d| d.code == "STATIC_FIXTURE_OVERLAP"),
        "expected STATIC_FIXTURE_OVERLAP, got {errs:?}"
    );

    // Rotate cooler 45 deg so its corner intrudes into the prep table (OBB SAT check).
    let (mut rot_manifest, _) = build_valid_manifest_and_assembly();
    rot_manifest.fixtures[1].pose.x_m = 1.950;
    rot_manifest.fixtures[1].pose.yaw_rad = std::f64::consts::FRAC_PI_4;
    rot_manifest.fixtures[1].world_aabb_m = Aabb3d::from_pose_and_extents(
        rot_manifest.fixtures[1].pose,
        rot_manifest.fixtures[1].local_extents_m,
    );
    let rot_errs = rot_manifest
        .validate(Some(&equip), None)
        .expect_err("rotated OBB overlap must fail");
    assert!(
        rot_errs.iter().any(|d| d.code == "STATIC_FIXTURE_OVERLAP"),
        "expected STATIC_FIXTURE_OVERLAP for rotated OBB, got {rot_errs:?}"
    );
}

#[test]
fn planted_negative_dimension_drift_and_assembly_parity_refused() {
    let equip = parse_equipment_dimensions_tsv(EQUIPMENT_TSV).expect("equipment.tsv");
    let (mut manifest, assembly) = build_valid_manifest_and_assembly();

    // Inject 4 mm width drift (> 2 mm tolerance).
    manifest.fixtures[0].local_extents_m[0] += 0.004;
    manifest.fixtures[0].world_aabb_m = Aabb3d::from_pose_and_extents(
        manifest.fixtures[0].pose,
        manifest.fixtures[0].local_extents_m,
    );
    let errs = manifest
        .validate(Some(&equip), Some(&assembly))
        .expect_err("4 mm drift must fail");
    assert!(errs.iter().any(|d| d.code == "DIMENSION_DRIFT_EXCEEDED"));
    assert!(errs.iter().any(|d| d.code == "ASSEMBLY_DIMENSION_MISMATCH"));

    // Drop a fixture to break 1-to-1 KitchenAssembly parity.
    let (mut missing_fx, asm) = build_valid_manifest_and_assembly();
    missing_fx.fixtures.pop();
    let errs = missing_fx
        .validate(Some(&equip), Some(&asm))
        .expect_err("missing fixture must fail");
    assert!(errs.iter().any(|d| d.code == "MISSING_ASSEMBLY_FIXTURE"));
}

#[test]
fn planted_negative_hinge_socket_swept_volume_and_matrix_refused() {
    let equip = parse_equipment_dimensions_tsv(EQUIPMENT_TSV).expect("equipment.tsv");
    let (mut manifest, _) = build_valid_manifest_and_assembly();

    // Corrupt hinge range (min >= max), socket forward vector (zero norm),
    // swept volume obstructing the prep table, and corrupted inverse matrix.
    manifest.fixtures[1].joints[0].angle_min_rad = 1.5;
    manifest.fixtures[1].joints[0].angle_max_rad = 1.0;
    manifest.fixtures[0].sockets[0].forward_dir = [0.0, 0.0, 0.0];
    manifest.fixtures[1].swept_volumes[0].aabb_world_m = Aabb3d {
        min_m: [1.500, 0.500, 0.200],
        max_m: [2.200, 0.900, 1.200],
    };
    manifest.coordinate_contract.gltf_to_blender_matrix[1][2] = 0.0;

    let errs = manifest
        .validate(Some(&equip), None)
        .expect_err("corrupted kinematics/matrix must fail");
    for expected in [
        "INVALID_JOINT_RANGE",
        "INVALID_SOCKET_VECTOR",
        "SWEPT_VOLUME_OBSTRUCTED",
        "INVALID_INVERSE_TRANSFORM",
    ] {
        assert!(
            errs.iter().any(|d| d.code == expected),
            "missing expected diagnostic {expected} in {errs:?}"
        );
    }
}

#[test]
fn planted_negative_duplicate_key_refused_and_brand_names_accepted() {
    let (manifest, _) = build_valid_manifest_and_assembly();
    let valid_json = manifest.to_canonical_json().expect("encode");

    // Duplicate key injection at root.
    let dup_json = valid_json.replacen(
        "\"schema_version\":1",
        "\"schema_version\":1,\"schema_version\":1",
        1,
    );
    let dup_err = Scene3dManifest::from_canonical_json(&dup_json)
        .expect_err("duplicate JSON key must be refused");
    assert!(matches!(dup_err, KitchenIrError::DuplicateKey { .. }));

    // Brand names are allowed (Law V-L16 lifted by the owner, 2026-11-28).
    let brand_json = valid_json.replace("calibration-mall-qsr-v1", "vulcan-mall-qsr-v1");
    assert_ne!(
        brand_json, valid_json,
        "the brand substitution must change the manifest"
    );
    Scene3dManifest::from_canonical_json(&brand_json).expect("brand names are allowed");

    // Fixture outside room shell refused.
    let (mut outside, _) = build_valid_manifest_and_assembly();
    outside.fixtures[0].pose.x_m = 4.500;
    outside.fixtures[0].world_aabb_m = Aabb3d::from_pose_and_extents(
        outside.fixtures[0].pose,
        outside.fixtures[0].local_extents_m,
    );
    let out_errs = outside
        .validate(None, None)
        .expect_err("fixture extending past room width must fail");
    assert!(out_errs.iter().any(|d| d.code == "FIXTURE_OUTSIDE_ROOM"));
}

#[test]
fn blender_exported_calibration_manifest_parses_and_validates_in_rust() {
    // Verbatim canonical fs.kitchen.scene3d.v1 JSON emitted by headless Blender 5.3.0 Alpha
    // via tools/blender_kitchen/tests/test_framework.py.
    const BLENDER_JSON: &str = r#"{"archetype_id":"ARCH-KITCHEN-MALL-QSR-400","coordinate_contract":{"blender_to_gltf_matrix":[[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1]],"export_frame":"gltf2_y_up_meters_rh","gltf_to_blender_matrix":[[1,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,1]],"source_frame":"blender_z_up_meters_rh"},"fixtures":[{"archetype_id":"NSF-PREP-TABLE-SS-60IN","fixture_id":"prep-table-1","gltf_node":"fx_prep_table_1","joints":[],"local_extents_m":[1.524,0.762,0.914],"pose":{"x_m":0.4,"y_m":1.2,"yaw_rad":0,"z_m":0},"sockets":[{"forward_dir":[0,1,0],"kind":"stance_anchor","local_pos_m":[0.762,-0.45,0],"socket_id":"stance_front_center"},{"forward_dir":[0,0,1],"kind":"pan_seat","local_pos_m":[0.762,0.381,0.914],"socket_id":"pan_seat_center"},{"forward_dir":[0,1,0],"kind":"left_hand_grasp","local_pos_m":[0.5334,0.1905,0.914],"socket_id":"left_hand_work"},{"forward_dir":[0,1,0],"kind":"right_hand_grasp","local_pos_m":[0.9906,0.1905,0.914],"socket_id":"right_hand_work"}],"swept_volumes":[],"thermal_slots":[{"bound_channel":"prep-table-1.surface_temp_k","material_name":"brushed_ss304","slot_id":"worktop_surface"}],"triangle_count":516,"world_aabb_m":{"max_m":[1.924,1.962,0.914],"min_m":[0.4,1.2,0]}},{"archetype_id":"NSF-REACHIN-FREEZER-1DOOR","fixture_id":"reachin-freezer-1","gltf_node":"fx_reachin_freezer_1","joints":[{"angle_max_rad":2.094395102,"angle_min_rad":0,"bound_signal":"reachin-freezer-1.door_open_fraction","hinge_axis":"z","joint_id":"front_door","node_name":"fx_reachin_freezer_1_door","pivot_local_m":[0.035,0,1.0545]}],"local_extents_m":[0.686,0.813,2.057],"pose":{"x_m":2.4,"y_m":1.2,"yaw_rad":0,"z_m":0},"sockets":[{"forward_dir":[0,1,0],"kind":"right_hand_grasp","local_pos_m":[0.631,-0.028,1.0545],"socket_id":"door_handle_grasp"},{"forward_dir":[0,1,0],"kind":"stance_anchor","local_pos_m":[0.343,-0.5,0],"socket_id":"stance_front"}],"swept_volumes":[{"aabb_world_m":{"max_m":[3.086,1.2,1.917],"min_m":[2.4,0.534,0.192]},"clearance_required_m":0.666,"kind":"door_swing","volume_id":"door_front_swing"}],"thermal_slots":[{"bound_channel":"reachin-freezer-1.shell_temp_k","material_name":"brushed_ss304","slot_id":"cabinet_shell"}],"triangle_count":560,"world_aabb_m":{"max_m":[3.086,2.013,2.057],"min_m":[2.4,1.2,0]}},{"archetype_id":"NSF-HOOD-TYPE1-CANOPY-96IN","fixture_id":"hood-canopy-1","gltf_node":"fx_hood_canopy_1","joints":[],"local_extents_m":[2.438,1.219,0.61],"pose":{"x_m":0.4,"y_m":2.6,"yaw_rad":0,"z_m":2.032},"sockets":[],"swept_volumes":[],"thermal_slots":[{"bound_channel":"hood-canopy-1.exhaust_plume_temp_k","material_name":"stainless_backsplash","slot_id":"hood_plume_emitter"}],"triangle_count":160,"world_aabb_m":{"max_m":[2.838,3.819,2.642],"min_m":[0.4,2.6,2.032]}},{"archetype_id":"NSF-CHARBROILER-RADIANT-36IN","fixture_id":"charbroiler-1","gltf_node":"fx_charbroiler_1","joints":[],"local_extents_m":[0.914,0.813,0.381],"pose":{"x_m":0.6,"y_m":2.8,"yaw_rad":0,"z_m":0.533},"sockets":[{"forward_dir":[0,0,1],"kind":"pan_seat","local_pos_m":[0.457,0.4065,0.356],"socket_id":"pan_seat_grates"}],"thermal_slots":[{"bound_channel":"charbroiler-1.radiant_temp_k","material_name":"thermal_calrod_glow","slot_id":"radiant_burner_deck"}],"swept_volumes":[],"triangle_count":1124,"world_aabb_m":{"max_m":[1.514,3.613,0.914],"min_m":[0.6,2.8,0.533]}},{"archetype_id":"NSF-FRY-BASKET-TWIN","fixture_id":"fry-basket-1","gltf_node":"fx_fry_basket_1","joints":[],"local_extents_m":[0.165,0.337,0.152],"pose":{"x_m":1,"y_m":1.4,"yaw_rad":0,"z_m":0.914},"sockets":[{"forward_dir":[0,1,0],"kind":"right_hand_grasp","local_pos_m":[0.0825,0.01,0.142],"socket_id":"basket_handle_grasp"}],"swept_volumes":[],"thermal_slots":[],"triangle_count":264,"world_aabb_m":{"max_m":[1.165,1.737,1.066],"min_m":[1,1.4,0.914]}}],"glb_blake3_hex":"f059694a1cf19f4542a80abe4a999fa6b7aa562b7b9a0406f705c1d1d6f4434e","glb_path":"calibration-kitchen-v1.glb","glb_sha256_hex":"0ae811d1a4a9ffe71430b6aa09e294ce7560780fbfde169d5bb9f0ac264c0d17","max_triangle_budget":120000,"room_shell":{"ceiling_height_m":2.743,"depth_m":4.2,"width_m":4.88},"scene_id":"calibration-kitchen-v1","schema_id":"fs.kitchen.scene3d.v1","schema_version":1,"triangle_count":2696}"#;

    let equip = parse_equipment_dimensions_tsv(EQUIPMENT_TSV).expect("equipment.tsv");
    let manifest =
        Scene3dManifest::from_canonical_json(BLENDER_JSON).expect("Blender JSON must parse");
    manifest
        .validate(Some(&equip), None)
        .expect("Blender-exported calibration scene must pass full Rust scene3d validator");
    assert_eq!(manifest.fixtures.len(), 5);
    assert_eq!(manifest.triangle_count, 2_696);
    let reemitted = manifest.to_canonical_json().expect("re-emit");
    assert_eq!(
        Scene3dManifest::from_canonical_json(&reemitted).expect("reparse"),
        manifest
    );
}
