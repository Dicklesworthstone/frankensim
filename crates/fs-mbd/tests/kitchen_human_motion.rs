//! Integration test suite for KM10.6: Anthropometric 3D Articulated Kitchen Staff
//! Whole-Body IK, Two-Handed Culinary Manipulation, Zero-Collision Locomotion &
//! Byte-Free `fldt.catering.sim_replay.v2` Canonical Wire Codec.

#![forbid(unsafe_code)]

use fs_evidence::{Color, validate_color_payload};
use fs_exec::CancelGate;
use fs_mbd::Vec3;
use fs_mbd::kitchen_flow::StationKind;
use fs_mbd::kitchen_flow::geometry::{
    DoorGeometry, DoorKind, Obb2D, SPEED_RACK_LENGTH_M, SPEED_RACK_WIDTH_M, Vec2,
};
use fs_mbd::kitchen_human::{
    AnthropometricPreset, BipedalGaitState, CANONICAL_BONE_NAMES, DynamicDoorState,
    DynamicRackState, ERGONOMIC_ESTIMATOR_DISPERSION, ERGONOMIC_ESTIMATOR_ID,
    ERGONOMIC_EVIDENCE_COLOR, ERGONOMIC_NO_CLAIM, HeldSocketKind, HumanDoorSpec, HumanFixtureHull,
    HumanSimConfig, HumanSimScene, HumanSpeedRackSpec, JointRomLimits, KitchenHumanError,
    LEG_MASS_FRACTION, MAX_ADMITTED_HUMAN_PENETRATION_MM, MAX_FOOT_SKATE_MM, MAX_JOINT_OMEGA_RAD_S,
    MAX_STANCE_FOOT_Z_ERR_M, MIN_CLAW_BLADE_OFFSET_M, MIN_FRYER_FOREARM_CLEARANCE_M,
    PELVIS_MASS_FRACTION, Quat, SIM_REPLAY_V2_SCHEMA_ID, SKELETON_BONE_COUNT, ScheduledStaffAction,
    SmallestThreeQuatI16, StaffActionPrimitive, StaffMemberSpec, ThermalKeepOutZone,
    UPPER_BODY_MASS_FRACTION, WholeBodyTargets, blake3_hex, cook_local_to_world, decode_replay_v2,
    encode_replay_v2, gaze_alignment_error_deg, point_in_bipedal_support_polygon,
    projected_com_local_y_m, projected_com_world_xy, simulate_kitchen_human, solve_whole_body_pose,
    verify_external_trajectory_clearance,
};

#[test]
fn pure_rust_blake3_matches_official_vectors_and_smallest_three_quat_roundtrips() {
    // Official BLAKE3 test vectors (bit-identical to `crates/fs-blake3/src/lib.rs`)
    assert_eq!(
        blake3_hex(b""),
        "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
    );
    assert_eq!(
        blake3_hex(b"abc"),
        "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
    );
    // Multi-chunk Merkle-tree input (2048+ bytes) determinism & sensitivity
    let buf_a: Vec<u8> = (0..4097usize).map(|i| (i % 251) as u8).collect();
    let mut buf_b = buf_a.clone();
    buf_b[3000] ^= 0x01;
    assert_eq!(blake3_hex(&buf_a), blake3_hex(&buf_a));
    assert_ne!(blake3_hex(&buf_a), blake3_hex(&buf_b));

    // Smallest-three i16 quaternion codec accuracy (< 0.0005 rad geodesic error across full SO(3))
    let test_angles = [
        (0.0, 0.0, 0.0),
        (0.35, -0.72, 1.15),
        (-1.42, 0.91, -2.65),
        (2.80, -1.10, 0.45),
        (core::f64::consts::PI, 0.0, 0.0),
        (
            0.0,
            core::f64::consts::FRAC_PI_2,
            core::f64::consts::FRAC_PI_4,
        ),
    ];
    for &(rx, ry, rz) in &test_angles {
        let q = Quat::from_euler_xyz(rx, ry, rz);
        let enc = SmallestThreeQuatI16::encode(q);
        let dec = enc.decode();
        let err = q.geodesic_angle_rad(dec);
        assert!(
            err < 0.000_5,
            "smallest-three quat error {err:.6} rad >= 0.0005 rad for ({rx}, {ry}, {rz})"
        );
        // Double-cover sign invariance: q and -q encode identically!
        let neg_q = Quat::new(-q.w, -q.x, -q.y, -q.z);
        assert_eq!(
            SmallestThreeQuatI16::encode(q),
            SmallestThreeQuatI16::encode(neg_q)
        );
    }
}

#[test]
fn all_three_percentiles_honor_rom_com_balance_and_dynamic_gaze_during_appliance_lean() {
    let presets = [
        (AnthropometricPreset::P05Female, 1.511),
        (AnthropometricPreset::P50Adult, 1.715),
        (AnthropometricPreset::P95Male, 1.878),
    ];

    for (preset, expected_h) in presets {
        let prof = preset.profile();
        assert!((prof.standing_height_m - expected_h).abs() < 1.0e-6);

        let scene = HumanSimScene {
            archetype_id: "ARCH-KITCHEN-FAST-CASUAL-1100".to_string(),
            room_width_m: 4.5,
            room_depth_m: 4.0,
            fixtures: vec![HumanFixtureHull {
                fixture_id: "steam_kettle_1".to_string(),
                archetype_id: "NSF-KETTLE-STEAM-40GAL".to_string(),
                station_kind: StationKind::RangeLine,
                footprint: Obb2D::from_min_max(1.5, 2.55, 2.5, 3.45),
                height_m: 0.96,
            }],
            doors: vec![],
            racks: vec![],
            thermal_keep_outs: vec![ThermalKeepOutZone {
                zone_id: "kettle_rim_steam".to_string(),
                center: Vec2::new(2.0, 2.95),
                radius_m: 0.22,
                z_min_m: 0.85,
                z_max_m: 0.96,
                keep_out_m: 0.125,
            }],
            staff: vec![StaffMemberSpec {
                actor_id: format!("chef_{}", preset.wire_key()),
                preset,
                start_xy: Vec2::new(2.0, 2.18),
                start_yaw_rad: core::f64::consts::FRAC_PI_2,
                max_walk_speed_m_s: 1.1,
                actions: vec![ScheduledStaffAction {
                    duration_s: 2.0,
                    primitive: StaffActionPrimitive::LeanWorkOverAppliance {
                        fixture_id: "steam_kettle_1".to_string(),
                        target_xyz: Vec3::new(2.0, 2.80, 1.02),
                        utensil_mass_kg: 1.2,
                    },
                }],
            }],
        };

        let out = simulate_kitchen_human(
            &scene,
            &HumanSimConfig {
                dt_s: 0.05,
                max_duration_s: 3.0,
            },
            None,
        )
        .expect("lean-work simulation must succeed cleanly for all percentiles");

        let audit = &out.replay_v2.collision_audit;
        assert_eq!(audit.rom_violation_count, 0);
        assert!(audit.max_penetration_mm < MAX_ADMITTED_HUMAN_PENETRATION_MM);
        assert!(audit.min_fryer_forearm_clearance_mm >= MIN_FRYER_FOREARM_CLEARANCE_M * 1000.0);
        assert!(
            (audit.com_balance_fraction - 1.0).abs() < 1.0e-9,
            "CoM must stay strictly inside bipedal support polygon during lean for {}",
            preset.wire_key()
        );
        assert!(audit.max_joint_omega_rad_s <= MAX_JOINT_OMEGA_RAD_S + 1.0e-6);
        assert!(out.all_actions_completed);

        // Verify gaze alignment points toward the kettle target
        let mut gait = fs_mbd::kitchen_human::BipedalGaitState::at_rest(
            Vec2::new(2.0, 2.18),
            core::f64::consts::FRAC_PI_2,
            prof,
        );
        let pose = fs_mbd::kitchen_human::solve_whole_body_pose(
            prof,
            &JointRomLimits::CANONICAL,
            &fs_mbd::kitchen_human::WholeBodyTargets {
                root_xy: Vec2::new(2.0, 2.18),
                root_yaw_rad: core::f64::consts::FRAC_PI_2,
                speed_m_s: 0.0,
                torso_yaw_bias_rad: 0.0,
                left_hand_target: None,
                right_hand_target: Some(Vec3::new(2.0, 2.80, 1.02)),
                gaze_target: Vec3::new(2.0, 2.80, 1.02),
                carried_mass_kg: 1.2,
                socket_kind: HeldSocketKind::GripRight,
                action_label: "lean_work_over_appliance".to_string(),
                knife_blade_guard: None,
            },
            &scene.thermal_keep_outs,
            &mut gait,
            0.05,
        );
        assert!(gaze_alignment_error_deg(&pose, Vec3::new(2.0, 2.80, 1.02)) < 1.0);
        assert!(pose.com_inside_support);
    }
}

#[test]
fn tight_aisles_36_38_48_in_with_passing_cooks_open_combi_door_and_three_speed_racks_zero_collision()
 {
    // Case A: 38" (0.9652 m) mall-QSR corridor with 2 cooks passing head-on + open combi door!
    let aisle_38_m = 38.0 * 0.025_4; // 0.9652 m
    let y_bot = 1.0;
    let y_top = y_bot + aisle_38_m;
    let y_mid = 0.5 * (y_bot + y_top);

    let mall_scene = HumanSimScene {
        archetype_id: "ARCH-KITCHEN-MALL-QSR-400".to_string(),
        room_width_m: 6.0,
        room_depth_m: 3.2,
        fixtures: vec![
            HumanFixtureHull {
                fixture_id: "hot_line_south".to_string(),
                archetype_id: "NSF-GRIDDLE-GAS-36IN".to_string(),
                station_kind: StationKind::RangeLine,
                footprint: Obb2D::from_min_max(0.2, 0.2, 5.8, y_bot),
                height_m: 0.914,
            },
            HumanFixtureHull {
                fixture_id: "prep_counter_north".to_string(),
                archetype_id: "NSF-PREP-TABLE-SS-60IN".to_string(),
                station_kind: StationKind::PrepTable,
                footprint: Obb2D::from_min_max(0.2, y_top, 4.4, 2.95),
                height_m: 0.914,
            },
            HumanFixtureHull {
                fixture_id: "combi_oven_east".to_string(),
                archetype_id: "NSF-OVEN-COMBI-10PAN".to_string(),
                station_kind: StationKind::CombiOven,
                footprint: Obb2D::from_min_max(4.5, y_top + 0.08, 5.4, 2.95),
                height_m: 1.85,
            },
        ],
        doors: vec![HumanDoorSpec {
            door_id: "combi_door_1".to_string(),
            kind: DoorKind::CombiDoor,
            geometry: DoorGeometry {
                hinge: Vec2::new(5.38, y_top + 0.06),
                leaf_width_m: 0.62,
                leaf_thickness_m: 0.045,
                opening_height_m: 0.92,
                closed_angle_rad: core::f64::consts::PI,
                swing_sign: 1.0,
                max_swing_rad: 1.45,
                sliding: false,
            },
            initial_u: 0.0,
            handle_z_m: 1.28,
            z_min_m: 0.85,
            z_max_m: 1.77,
        }],
        racks: vec![],
        thermal_keep_outs: vec![],
        staff: vec![
            StaffMemberSpec {
                actor_id: "chef_pass_west".to_string(),
                preset: AnthropometricPreset::P50Adult,
                start_xy: Vec2::new(0.85, y_mid),
                start_yaw_rad: 0.0,
                max_walk_speed_m_s: 1.05,
                actions: vec![ScheduledStaffAction {
                    duration_s: 8.0,
                    primitive: StaffActionPrimitive::WalkTo {
                        target_xy: Vec2::new(3.95, y_mid),
                        target_yaw_rad: 0.0,
                    },
                }],
            },
            StaffMemberSpec {
                actor_id: "chef_pass_east".to_string(),
                preset: AnthropometricPreset::P05Female,
                start_xy: Vec2::new(4.15, y_mid),
                start_yaw_rad: core::f64::consts::PI,
                max_walk_speed_m_s: 1.05,
                actions: vec![
                    ScheduledStaffAction {
                        duration_s: 1.2,
                        primitive: StaffActionPrimitive::OpenCloseDoor {
                            door_id: "combi_door_1".to_string(),
                            target_u: 0.65,
                        },
                    },
                    ScheduledStaffAction {
                        duration_s: 8.0,
                        primitive: StaffActionPrimitive::WalkTo {
                            target_xy: Vec2::new(0.95, y_mid),
                            target_yaw_rad: core::f64::consts::PI,
                        },
                    },
                ],
            },
        ],
    };

    let out_38 = simulate_kitchen_human(
        &mall_scene,
        &HumanSimConfig {
            dt_s: 0.05,
            max_duration_s: 12.0,
        },
        None,
    )
    .expect("38-inch mall-QSR passing + combi door scenario must succeed");

    assert!(
        out_38.replay_v2.collision_audit.max_penetration_mm < MAX_ADMITTED_HUMAN_PENETRATION_MM
    );
    assert_eq!(out_38.replay_v2.collision_audit.rom_violation_count, 0);
    assert!(out_38.replay_v2.collision_audit.max_foot_skate_mm < MAX_FOOT_SKATE_MM);
    assert!(
        out_38.replay_v2.collision_audit.max_stance_foot_z_err_mm
            <= MAX_STANCE_FOOT_Z_ERR_M * 1000.0 + 1.0e-6
    );
    assert!(!out_38.physics_signals.door_u.is_empty());
    assert!(!out_38.clearance_logs.is_empty());
    assert!(
        out_38
            .clearance_logs
            .iter()
            .all(|c| c.max_penetration_mm < MAX_ADMITTED_HUMAN_PENETRATION_MM)
    );

    // Case B: 36" (0.9144 m) ADA minimum aisle with two cooks passing cleanly
    let aisle_36_m = 36.0 * 0.025_4; // 0.9144 m
    let y36_top = 1.0 + aisle_36_m;
    let y36_mid = 0.5 * (1.0 + y36_top);
    let narrow_36_scene = HumanSimScene {
        archetype_id: "ARCH-KITCHEN-FINE-DINING-BRIGADE-950".to_string(),
        room_width_m: 5.0,
        room_depth_m: 3.0,
        fixtures: vec![
            HumanFixtureHull {
                fixture_id: "island_south".to_string(),
                archetype_id: "NSF-PREP-TABLE-SS-60IN".to_string(),
                station_kind: StationKind::PrepTable,
                footprint: Obb2D::from_min_max(0.2, 0.2, 4.8, 1.0),
                height_m: 0.914,
            },
            HumanFixtureHull {
                fixture_id: "island_north".to_string(),
                archetype_id: "NSF-PREP-TABLE-SS-60IN".to_string(),
                station_kind: StationKind::PrepTable,
                footprint: Obb2D::from_min_max(0.2, y36_top, 4.8, 2.8),
                height_m: 0.914,
            },
        ],
        doors: vec![],
        racks: vec![],
        thermal_keep_outs: vec![],
        staff: vec![
            StaffMemberSpec {
                actor_id: "chef_36_a".to_string(),
                preset: AnthropometricPreset::P50Adult,
                start_xy: Vec2::new(0.8, y36_mid),
                start_yaw_rad: 0.0,
                max_walk_speed_m_s: 0.95,
                actions: vec![ScheduledStaffAction {
                    duration_s: 7.0,
                    primitive: StaffActionPrimitive::WalkTo {
                        target_xy: Vec2::new(3.8, y36_mid),
                        target_yaw_rad: 0.0,
                    },
                }],
            },
            StaffMemberSpec {
                actor_id: "chef_36_b".to_string(),
                preset: AnthropometricPreset::P05Female,
                start_xy: Vec2::new(3.8, y36_mid),
                start_yaw_rad: core::f64::consts::PI,
                max_walk_speed_m_s: 0.95,
                actions: vec![ScheduledStaffAction {
                    duration_s: 7.0,
                    primitive: StaffActionPrimitive::WalkTo {
                        target_xy: Vec2::new(0.8, y36_mid),
                        target_yaw_rad: core::f64::consts::PI,
                    },
                }],
            },
        ],
    };
    let out_36 = simulate_kitchen_human(
        &narrow_36_scene,
        &HumanSimConfig {
            dt_s: 0.05,
            max_duration_s: 10.0,
        },
        None,
    )
    .expect("36-inch tight corridor passing must maintain zero collision");
    assert!(
        out_36.replay_v2.collision_audit.max_penetration_mm < MAX_ADMITTED_HUMAN_PENETRATION_MM
    );
    assert_eq!(out_36.replay_v2.collision_audit.rom_violation_count, 0);

    // Case C: 48" (1.2192 m) commissary corridor with 3 speed racks (1 actively steered, 2 staged)
    let aisle_48_m = 48.0 * 0.025_4; // 1.2192 m
    let y48_top = 1.0 + aisle_48_m;
    let y48_mid = 0.5 * (1.0 + y48_top);
    let commissary_scene = HumanSimScene {
        archetype_id: "ARCH-KITCHEN-COMMISSARY-3200".to_string(),
        room_width_m: 8.5,
        room_depth_m: 4.0,
        fixtures: vec![
            HumanFixtureHull {
                fixture_id: "combi_bank_south".to_string(),
                archetype_id: "NSF-OVEN-COMBI-20PAN".to_string(),
                station_kind: StationKind::CombiOven,
                footprint: Obb2D::from_min_max(0.2, 0.2, 8.2, 1.0),
                height_m: 1.95,
            },
            HumanFixtureHull {
                fixture_id: "staging_wall_north".to_string(),
                archetype_id: "NSF-PREP-TABLE-SS-60IN".to_string(),
                station_kind: StationKind::DockOut,
                footprint: Obb2D::from_min_max(0.2, y48_top, 5.2, 3.8),
                height_m: 0.914,
            },
        ],
        doors: vec![],
        racks: vec![
            HumanSpeedRackSpec {
                rack_id: "speed_rack_1".to_string(),
                initial_center: Vec2::new(1.8, y48_mid),
                initial_theta_rad: 0.0,
                min_turn_radius_m: 0.55,
                height_m: 1.78,
                pan_count: 18,
            },
            HumanSpeedRackSpec {
                rack_id: "speed_rack_2".to_string(),
                initial_center: Vec2::new(6.2, y48_top + 0.55),
                initial_theta_rad: 0.0,
                min_turn_radius_m: 0.55,
                height_m: 1.78,
                pan_count: 14,
            },
            HumanSpeedRackSpec {
                rack_id: "speed_rack_3".to_string(),
                initial_center: Vec2::new(7.4, y48_top + 0.55),
                initial_theta_rad: 0.0,
                min_turn_radius_m: 0.55,
                height_m: 1.78,
                pan_count: 20,
            },
        ],
        thermal_keep_outs: vec![],
        staff: vec![StaffMemberSpec {
            actor_id: "chef_rack_runner".to_string(),
            preset: AnthropometricPreset::P95Male,
            start_xy: Vec2::new(1.8 - 0.5 * SPEED_RACK_LENGTH_M - 0.34, y48_mid),
            start_yaw_rad: 0.0,
            max_walk_speed_m_s: 1.0,
            actions: vec![ScheduledStaffAction {
                duration_s: 8.0,
                primitive: StaffActionPrimitive::PushSteerSpeedRack {
                    rack_id: "speed_rack_1".to_string(),
                    target_xy: Vec2::new(5.6, y48_mid),
                    target_yaw_rad: 0.0,
                    load_mass_kg: 68.0,
                },
            }],
        }],
    };
    let out_48 = simulate_kitchen_human(
        &commissary_scene,
        &HumanSimConfig {
            dt_s: 0.05,
            max_duration_s: 10.0,
        },
        None,
    )
    .expect("48-inch commissary 3-rack corridor must run with zero collision");
    assert!(
        out_48.replay_v2.collision_audit.max_penetration_mm < MAX_ADMITTED_HUMAN_PENETRATION_MM
    );
    assert!(out_48.all_actions_completed);
    // Confirm dual-hand lock on speed-rack rear uprights appeared in replay
    assert!(out_48.replay_v2.frames.iter().any(|f| {
        f.staff_poses
            .iter()
            .any(|p| p.held_object_socket == HeldSocketKind::SpeedRackUprights.wire_name())
    }));
}

#[test]
fn coordinated_two_handed_culinary_actions_couple_1_to_1_to_physics_signals_and_safety() {
    let scene = HumanSimScene {
        archetype_id: "ARCH-KITCHEN-FINE-DINING-BRIGADE-950".to_string(),
        room_width_m: 6.0,
        room_depth_m: 5.0,
        fixtures: vec![
            HumanFixtureHull {
                fixture_id: "range_suite_1".to_string(),
                archetype_id: "NSF-RANGE-GAS-6BURNER".to_string(),
                station_kind: StationKind::RangeLine,
                footprint: Obb2D::from_min_max(1.0, 3.0, 2.6, 3.85),
                height_m: 0.914,
            },
            HumanFixtureHull {
                fixture_id: "deep_fryer_1".to_string(),
                archetype_id: "NSF-FRYER-TWIN-40LB".to_string(),
                station_kind: StationKind::RangeLine,
                footprint: Obb2D::from_min_max(2.7, 3.0, 3.3, 3.85),
                height_m: 0.914,
            },
            HumanFixtureHull {
                fixture_id: "prep_bench_1".to_string(),
                archetype_id: "NSF-PREP-TABLE-SS-60IN".to_string(),
                station_kind: StationKind::PrepTable,
                footprint: Obb2D::from_min_max(3.5, 3.0, 5.0, 3.85),
                height_m: 0.914,
            },
        ],
        doors: vec![HumanDoorSpec {
            door_id: "reachin_door_1".to_string(),
            kind: DoorKind::ReachInDoor,
            geometry: DoorGeometry {
                hinge: Vec2::new(0.85, 3.0),
                leaf_width_m: 0.55,
                leaf_thickness_m: 0.045,
                opening_height_m: 1.50,
                closed_angle_rad: core::f64::consts::PI,
                swing_sign: 1.0,
                max_swing_rad: 1.55,
                sliding: false,
            },
            initial_u: 0.0,
            handle_z_m: 1.15,
            z_min_m: 0.25,
            z_max_m: 1.75,
        }],
        racks: vec![],
        thermal_keep_outs: vec![ThermalKeepOutZone {
            zone_id: "fryer_oil_vat_1".to_string(),
            center: Vec2::new(3.0, 3.38),
            radius_m: 0.16,
            z_min_m: 0.78,
            z_max_m: 0.88,
            keep_out_m: MIN_FRYER_FOREARM_CLEARANCE_M,
        }],
        staff: vec![StaffMemberSpec {
            actor_id: "chef_saute_1".to_string(),
            preset: AnthropometricPreset::P50Adult,
            start_xy: Vec2::new(1.8, 2.55),
            start_yaw_rad: core::f64::consts::FRAC_PI_2,
            max_walk_speed_m_s: 1.15,
            actions: vec![
                // 1. Stir skillet (left hand steadies handle, right hand stirs at 45 rpm)
                ScheduledStaffAction {
                    duration_s: 1.0,
                    primitive: StaffActionPrimitive::StirAndTossVessel {
                        fixture_id: "range_suite_1".to_string(),
                        vessel_id: "skillet_ss_12in".to_string(),
                        pan_center_xyz: Vec3::new(1.80, 3.22, 0.96),
                        handle_xyz: Vec3::new(1.58, 3.05, 0.99),
                        stir_radius_m: 0.08,
                        stir_rpm: 45.0,
                        toss_amplitude_m: 0.02,
                    },
                },
                // 2. Deglaze pour wine (left hand steadies skillet, right hand pours at u = 0.72)
                ScheduledStaffAction {
                    duration_s: 1.0,
                    primitive: StaffActionPrimitive::PourLiquid {
                        source_vessel: "wine_bottle_750ml".to_string(),
                        target_vessel: "skillet_ss_12in".to_string(),
                        target_pan_xyz: Vec3::new(1.80, 3.22, 0.96),
                        steady_handle_xyz: Vec3::new(1.58, 3.05, 0.99),
                        pour_height_m: 0.18,
                        volume_ml: 120.0,
                        pour_u: 0.72,
                    },
                },
                // 3. Walk to fryer & lift fry basket to hook-rest socket (>= 120 mm forearm oil clearance)
                ScheduledStaffAction {
                    duration_s: 3.0,
                    primitive: StaffActionPrimitive::WalkTo {
                        target_xy: Vec2::new(3.0, 2.55),
                        target_yaw_rad: core::f64::consts::FRAC_PI_2,
                    },
                },
                ScheduledStaffAction {
                    duration_s: 1.0,
                    primitive: StaffActionPrimitive::LowerLiftFryBasket {
                        fryer_id: "deep_fryer_1".to_string(),
                        handle_xy: Vec2::new(3.0, 3.02),
                        start_basket_z_m: 0.94,
                        target_basket_z_m: 1.14,
                    },
                },
                // 4. Walk to prep bench & knife slice/chop (pinch_grip_R + claw_grip_L >= 25 mm behind blade)
                ScheduledStaffAction {
                    duration_s: 3.0,
                    primitive: StaffActionPrimitive::WalkTo {
                        target_xy: Vec2::new(4.15, 2.55),
                        target_yaw_rad: core::f64::consts::FRAC_PI_2,
                    },
                },
                ScheduledStaffAction {
                    duration_s: 1.0,
                    primitive: StaffActionPrimitive::KnifeSliceAndChop {
                        station_id: "prep_bench_1".to_string(),
                        board_center_xyz: Vec3::new(4.15, 3.20, 0.94),
                        cut_line_dir_xy: Vec2::new(0.0, 1.0),
                        slice_push_ratio_xi: 1.35,
                        stroke_hz: 2.2,
                        food_width_m: 0.08,
                    },
                },
                // 5. Operate rotary slicer carriage (KM5.1 slice_xi)
                ScheduledStaffAction {
                    duration_s: 0.8,
                    primitive: StaffActionPrimitive::OperateSlicerGraterProcessor {
                        fixture_id: "prep_bench_1".to_string(),
                        carriage_center_xyz: Vec3::new(4.45, 3.22, 1.02),
                        carriage_stroke_m: 0.22,
                        carriage_speed_m_s: 0.35,
                        slice_xi: 2.40,
                    },
                },
                // 6. Heavy dual-hand stockpot carry (14 kg > 5 kg threshold -> automatic DualHandCarry!)
                ScheduledStaffAction {
                    duration_s: 4.0,
                    primitive: StaffActionPrimitive::HeavyDualHandCarry {
                        vessel_id: "stockpot_24qt".to_string(),
                        load_mass_kg: 14.0,
                        target_xy: Vec2::new(1.50, 2.20),
                        target_yaw_rad: core::f64::consts::PI,
                        handle_span_m: 0.36,
                    },
                },
                // 7. Open reach-in door along true circular hinge arc (KM4.2 door_u)
                ScheduledStaffAction {
                    duration_s: 1.0,
                    primitive: StaffActionPrimitive::OpenCloseDoor {
                        door_id: "reachin_door_1".to_string(),
                        target_u: 0.80,
                    },
                },
            ],
        }],
    };

    let out = simulate_kitchen_human(
        &scene,
        &HumanSimConfig {
            dt_s: 0.05,
            max_duration_s: 20.0,
        },
        None,
    )
    .expect("full culinary manipulation sequence must succeed cleanly");

    assert!(out.all_actions_completed);
    let audit = &out.replay_v2.collision_audit;
    assert!(audit.max_penetration_mm < MAX_ADMITTED_HUMAN_PENETRATION_MM);
    assert_eq!(audit.rom_violation_count, 0);
    assert!(audit.max_foot_skate_mm < MAX_FOOT_SKATE_MM);
    assert!(audit.min_fryer_forearm_clearance_mm >= MIN_FRYER_FOREARM_CLEARANCE_M * 1000.0);
    assert!(audit.min_blade_claw_clearance_mm >= MIN_CLAW_BLADE_OFFSET_M * 1000.0);

    // Exact 1-to-1 physics signal verification across all 5 channels!
    assert!(
        out.physics_signals
            .stir_rpm
            .iter()
            .any(|s| (s.value - 45.0).abs() < 1.0e-6)
    );
    assert!(
        out.physics_signals
            .pour_u
            .iter()
            .any(|s| (s.value - 0.72).abs() < 0.05)
    );
    assert!(
        out.physics_signals
            .basket_z
            .last()
            .is_some_and(|s| (s.value - 1.14).abs() < 0.02)
    );
    assert!(
        out.physics_signals
            .slice_xi
            .iter()
            .any(|s| (s.value - 1.35).abs() < 1.0e-6)
    );
    assert!(
        out.physics_signals
            .slice_xi
            .iter()
            .any(|s| (s.value - 2.40).abs() < 1.0e-6)
    );
    assert!(
        out.physics_signals
            .door_u
            .last()
            .is_some_and(|s| (s.value - 0.80).abs() < 0.03)
    );

    // Verify socket transitions occurred (skillet stabilize -> fryer grip -> knife pinch/claw -> dual heavy carry)
    assert!(out.replay_v2.socket_transitions.len() >= 4);
    assert!(out.replay_v2.frames.iter().any(|f| {
        f.staff_poses
            .iter()
            .any(|p| p.held_object_socket == HeldSocketKind::DualHandCarry.wire_name())
    }));
    assert!(out.replay_v2.frames.iter().any(|f| {
        f.staff_poses
            .iter()
            .any(|p| p.held_object_socket == HeldSocketKind::KnifePinchAndClaw.wire_name())
    }));

    // Validate ergonomic torque proxy against real `fs_evidence::Color::Estimated`!
    assert!(out.ergonomic_summary.peak_lumbar_torque_nm > 35.0);
    assert!(out.ergonomic_summary.peak_shoulder_torque_nm > 10.0);
    assert_eq!(
        out.ergonomic_summary.evidence_color,
        ERGONOMIC_EVIDENCE_COLOR
    );
    assert_eq!(out.ergonomic_summary.no_claim, ERGONOMIC_NO_CLAIM);
    let est_color = Color::Estimated {
        estimator: ERGONOMIC_ESTIMATOR_ID.to_string(),
        dispersion: ERGONOMIC_ESTIMATOR_DISPERSION,
    };
    validate_color_payload(&est_color).expect("ergonomic proxy Color::Estimated must validate");

    // Verify `fldt.catering.sim_replay.v2` roundtrip & bit-identical BLAKE3 determinism!
    let out_repeat = simulate_kitchen_human(
        &scene,
        &HumanSimConfig {
            dt_s: 0.05,
            max_duration_s: 20.0,
        },
        None,
    )
    .expect("repeated simulation must succeed");
    assert_eq!(
        out.artifact_v2.replay_blake3_hex,
        out_repeat.artifact_v2.replay_blake3_hex
    );
    assert_eq!(
        out.artifact_v2.r2_replay_sha256,
        out_repeat.artifact_v2.r2_replay_sha256
    );
    assert_eq!(
        out.artifact_v2.canonical_json,
        out_repeat.artifact_v2.canonical_json
    );

    let decoded = decode_replay_v2(&out.artifact_v2.canonical_json)
        .expect("v2 canonical JSON must decode cleanly and pass BLAKE3 verification");
    assert_eq!(decoded.schema_id, SIM_REPLAY_V2_SCHEMA_ID);
    assert_eq!(decoded.bone_names.len(), SKELETON_BONE_COUNT);
    assert_eq!(decoded.bone_names[0], CANONICAL_BONE_NAMES[0]);
    let reencoded =
        encode_replay_v2(&decoded).expect("re-encoding decoded v2 payload must succeed");
    assert_eq!(
        reencoded.replay_blake3_hex,
        out.artifact_v2.replay_blake3_hex
    );

    // Planted negative: tampering one character in the wire JSON MUST fail BLAKE3 verification!
    let tampered =
        out.artifact_v2
            .canonical_json
            .replacen("\"room_width_m\":6", "\"room_width_m\":7", 1);
    assert!(matches!(
        decode_replay_v2(&tampered),
        Err(KitchenHumanError::ReplayCodec { .. })
    ));
}

#[test]
fn planted_negative_overlapping_trajectory_oem_leak_pii_and_cancellation_are_refused() {
    let profiles = [
        AnthropometricPreset::P50Adult.profile(),
        AnthropometricPreset::P50Adult.profile(),
    ];
    let cook_ids = vec!["chef_a".to_string(), "chef_b".to_string()];

    // 1. Overlapping multi-cook trajectory MUST be hard-refused (< 1 mm penetration invariant)
    let overlapping_frames = vec![
        vec![Vec2::new(1.0, 1.5), Vec2::new(2.0, 1.5)],
        vec![Vec2::new(1.45, 1.5), Vec2::new(1.55, 1.5)], // 100 mm apart < 430 mm combined diameters!
    ];
    let err = verify_external_trajectory_clearance(
        4.0,
        3.0,
        &cook_ids,
        &profiles,
        &[],
        &[],
        &[],
        &overlapping_frames,
    )
    .expect_err("overlapping multi-cook trajectory must be refused");
    assert!(matches!(
        err,
        KitchenHumanError::PenetrationInvariantViolated { tick: 1, .. }
    ));

    // 2. Overlapping cook vs swinging open door MUST be refused
    let open_door = DynamicDoorState {
        door_id: "oven_door_1".to_string(),
        geometry: DoorGeometry {
            hinge: Vec2::new(1.5, 2.0),
            leaf_width_m: 0.70,
            leaf_thickness_m: 0.05,
            opening_height_m: 1.0,
            closed_angle_rad: 0.0,
            swing_sign: -1.0,
            max_swing_rad: core::f64::consts::FRAC_PI_2,
            sliding: false,
        },
        open_u: 1.0,
        prev_u: 1.0,
        z_min_m: 0.5,
        z_max_m: 1.5,
    };
    let door_clip_frames = vec![vec![Vec2::new(1.5, 1.65)]];
    assert!(matches!(
        verify_external_trajectory_clearance(
            4.0,
            3.0,
            &["chef_a".to_string()],
            &[profiles[0]],
            &[],
            &[open_door],
            &[],
            &door_clip_frames,
        ),
        Err(KitchenHumanError::PenetrationInvariantViolated { .. })
    ));

    // 3. Overlapping cook vs speed rack MUST be refused
    let rack = DynamicRackState {
        rack_id: "rack_1".to_string(),
        center: Vec2::new(2.0, 1.5),
        prev_center: Vec2::new(2.0, 1.5),
        theta_rad: 0.0,
        prev_theta_rad: 0.0,
        min_turn_radius_m: 0.5,
        height_m: 1.78,
        pan_count: 10,
    };
    let rack_clip_frames = vec![vec![Vec2::new(2.0, 1.5 + 0.5 * SPEED_RACK_WIDTH_M)]];
    assert!(matches!(
        verify_external_trajectory_clearance(
            4.0,
            3.0,
            &["chef_a".to_string()],
            &[profiles[0]],
            &[],
            &[],
            &[rack],
            &rack_clip_frames,
        ),
        Err(KitchenHumanError::PenetrationInvariantViolated { .. })
    ));

    // 4. A brand name in a fixture id is not refused.
    let oem_scene = HumanSimScene {
        archetype_id: "ARCH-KITCHEN-MALL-QSR-400".to_string(),
        room_width_m: 4.0,
        room_depth_m: 3.0,
        fixtures: vec![HumanFixtureHull {
            fixture_id: "vulcan_range_1".to_string(),
            archetype_id: "NSF-RANGE-GAS-36IN".to_string(),
            station_kind: StationKind::RangeLine,
            footprint: Obb2D::from_min_max(0.2, 2.2, 1.2, 2.9),
            height_m: 0.914,
        }],
        doors: vec![],
        racks: vec![],
        thermal_keep_outs: vec![],
        staff: vec![StaffMemberSpec {
            actor_id: "chef_1".to_string(),
            preset: AnthropometricPreset::P50Adult,
            start_xy: Vec2::new(1.5, 1.2),
            start_yaw_rad: 0.0,
            max_walk_speed_m_s: 1.0,
            actions: vec![],
        }],
    };
    // (Law V-L16 lifted by the owner, 2026-11-28: a brand name is no longer a refusal.)
    let branded = simulate_kitchen_human(&oem_scene, &HumanSimConfig::default(), None);
    assert!(
        !matches!(branded, Err(KitchenHumanError::OemBrandLeak { .. })),
        "brand names must be allowed: {:?}",
        branded.err()
    );

    // 5. PII / biometric / video bytes token MUST be refused
    let pii_scene = HumanSimScene {
        archetype_id: "ARCH-KITCHEN-MALL-QSR-400".to_string(),
        room_width_m: 4.0,
        room_depth_m: 3.0,
        fixtures: vec![],
        doors: vec![],
        racks: vec![],
        thermal_keep_outs: vec![],
        staff: vec![StaffMemberSpec {
            actor_id: "employee_name_john".to_string(),
            preset: AnthropometricPreset::P50Adult,
            start_xy: Vec2::new(1.5, 1.2),
            start_yaw_rad: 0.0,
            max_walk_speed_m_s: 1.0,
            actions: vec![],
        }],
    };
    assert!(matches!(
        simulate_kitchen_human(&pii_scene, &HumanSimConfig::default(), None),
        Err(KitchenHumanError::PrivacyOrVideoBytesForbidden { .. })
    ));

    // 6. Cooperative cancellation via CancelGate MUST return Cancelled cleanly
    let clean_scene = HumanSimScene {
        archetype_id: "ARCH-KITCHEN-MALL-QSR-400".to_string(),
        room_width_m: 4.0,
        room_depth_m: 3.0,
        fixtures: vec![],
        doors: vec![],
        racks: vec![],
        thermal_keep_outs: vec![],
        staff: vec![StaffMemberSpec {
            actor_id: "chef_1".to_string(),
            preset: AnthropometricPreset::P50Adult,
            start_xy: Vec2::new(1.5, 1.2),
            start_yaw_rad: 0.0,
            max_walk_speed_m_s: 1.0,
            actions: vec![],
        }],
    };
    let gate = CancelGate::new();
    gate.request();
    assert!(matches!(
        simulate_kitchen_human(&clean_scene, &HumanSimConfig::default(), Some(&gate)),
        Err(KitchenHumanError::Cancelled)
    ));
}

#[test]
fn cook_projected_com_honors_winter_mass_moments_mass_invariance_and_support_bounds() {
    // 1. Declared Winter anthropometric segment fractions sum to unity.
    assert!((LEG_MASS_FRACTION - 0.32).abs() < 1.0e-12);
    assert!((PELVIS_MASS_FRACTION - 0.14).abs() < 1.0e-12);
    assert!((UPPER_BODY_MASS_FRACTION - 0.54).abs() < 1.0e-12);
    assert!(
        ((LEG_MASS_FRACTION + PELVIS_MASS_FRACTION + UPPER_BODY_MASS_FRACTION) - 1.0).abs()
            < 1.0e-12
    );

    let p50 = AnthropometricPreset::P50Adult.profile();
    let p50_spine = p50.shoulder_height_m - p50.hip_height_m;

    // 2. Bare 100 mm shift (0.14 + 0.54 = 0.68 -> 68 mm, NOT 0.919 mm for 74 kg or 0.907 mm for 75 kg).
    let bare_74 = projected_com_local_y_m(0.0, 0.100, p50_spine, 74.0, 0.0, 0.24);
    let bare_75 = projected_com_local_y_m(0.0, 0.100, p50_spine, 75.0, 0.0, 0.24);
    assert!(
        (bare_74 - 0.068).abs() < 1.0e-12,
        "expected 0.068 m for 74 kg bare 100 mm shift, got {bare_74}"
    );
    assert!(
        (bare_75 - 0.068).abs() < 1.0e-12,
        "expected 0.068 m for 75 kg bare 100 mm shift, got {bare_75}"
    );

    // 3. Exact mass-scaling invariance at zero carried load across arbitrary body masses.
    let masses = [40.0_f64, 52.0, 74.0, 75.0, 96.0, 180.0];
    let unloaded_poses: [(f64, f64); 3] = [(0.0, 0.100), (28.0, -0.060), (-8.0, -0.090)];
    for &(tf_deg, shift_y) in &unloaded_poses {
        let (st, _) = fs_math::det::sin_cos(tf_deg.to_radians());
        let expected = PELVIS_MASS_FRACTION * shift_y
            + UPPER_BODY_MASS_FRACTION * (shift_y + 0.52 * p50_spine * st);
        let baseline = projected_com_local_y_m(tf_deg, shift_y, p50_spine, masses[0], 0.0, 0.24);
        assert!((baseline - expected).abs() < 1.0e-12);
        for &m in &masses[1..] {
            let com_y = projected_com_local_y_m(tf_deg, shift_y, p50_spine, m, 0.0, 0.24);
            assert!(
                (com_y - baseline).abs() < 1.0e-12,
                "zero-load CoM must be invariant to body mass ({m} kg vs {} kg): {com_y} vs {baseline}",
                masses[0]
            );
        }
    }

    // 4. Known off-centre load about the feet (upright & combined flexed + shifted).
    let upright_load = projected_com_local_y_m(0.0, 0.0, p50_spine, 74.0, 6.0, 0.24);
    assert!(
        (upright_load - (6.0 * 0.24) / 80.0).abs() < 1.0e-12,
        "expected 0.018 m for 6 kg load at 0.24 m ahead on 74 kg cook, got {upright_load}"
    );

    let (st, ct) = fs_math::det::sin_cos(25.0_f64.to_radians());
    let shift = -0.04;
    let upper_y = shift + 0.52 * p50_spine * st;
    let load_y = shift + 0.72 * p50_spine * st + 0.24 * ct;
    let expected_combined =
        (74.0 * (PELVIS_MASS_FRACTION * shift + UPPER_BODY_MASS_FRACTION * upper_y) + 8.0 * load_y)
            / (74.0 + 8.0);
    let combined = projected_com_local_y_m(25.0, shift, p50_spine, 74.0, 8.0, 0.24);
    assert!(
        (combined - expected_combined).abs() < 1.0e-12,
        "combined body + load CoM mismatch: {combined} vs {expected_combined}"
    );

    // Negative load clamps to zero; zero total mass returns 0.0.
    assert!(
        (projected_com_local_y_m(0.0, 0.100, p50_spine, 74.0, -5.0, 0.24) - 0.068).abs() < 1.0e-12
    );
    assert_eq!(
        projected_com_local_y_m(15.0, 0.100, p50_spine, 0.0, 0.0, 0.24),
        0.0
    );

    // 5. Zero-shift equilibrium inside support polygon & genuinely out-of-support poses across P05/P50/P95.
    let presets = [
        AnthropometricPreset::P05Female,
        AnthropometricPreset::P50Adult,
        AnthropometricPreset::P95Male,
    ];
    let root_xy = Vec2::new(2.0, 1.5);
    for preset in presets {
        let prof = preset.profile();
        for &yaw in &[0.0, 0.45, -1.85] {
            let hx = prof.hip_half_span_m();
            let left_foot = cook_local_to_world(root_xy, yaw, Vec3::new(-hx, 0.0, 0.0));
            let right_foot = cook_local_to_world(root_xy, yaw, Vec3::new(hx, 0.0, 0.0));

            // Zero-shift equilibrium sits at root_xy and strictly inside the support polygon.
            let eq = projected_com_world_xy(root_xy, yaw, 0.0, 0.0, prof, 0.0, 0.24);
            assert!((eq.x - root_xy.x).abs() < 1.0e-12);
            assert!((eq.y - root_xy.y).abs() < 1.0e-12);
            assert!(point_in_bipedal_support_polygon(
                eq, left_foot, right_foot, yaw, prof
            ));

            // Bare rearward shift (-0.16 m -> -0.1088 m < heel = -0.32 * shoe_length <= -0.0986 m)
            // MUST be detected outside the measured support polygon.
            let rear_out = projected_com_world_xy(root_xy, yaw, 0.0, -0.16, prof, 0.0, 0.24);
            assert!(
                !point_in_bipedal_support_polygon(rear_out, left_foot, right_foot, yaw, prof),
                "rearward -0.16 m shift must fall behind heel for {}",
                preset.wire_key()
            );

            // Extreme forward lean + forward shift (unloaded) MUST fall beyond the toe line.
            let fwd_out = projected_com_world_xy(root_xy, yaw, 55.0, 0.22, prof, 0.0, 0.24);
            assert!(
                !point_in_bipedal_support_polygon(fwd_out, left_foot, right_foot, yaw, prof),
                "forward lean 55 deg + 0.22 m shift must fall beyond toe for {}",
                preset.wire_key()
            );

            // Heavy off-centre forward load + lean MUST fall beyond the toe line.
            let loaded_out = projected_com_world_xy(root_xy, yaw, 35.0, 0.12, prof, 18.0, 0.48);
            assert!(
                !point_in_bipedal_support_polygon(loaded_out, left_foot, right_foot, yaw, prof),
                "loaded 18 kg forward lean must fall beyond toe for {}",
                preset.wire_key()
            );
        }
    }
}

#[test]
fn cook_balance_holds_at_30hz_and_32hz_for_walking_withdrawal_and_loaded_reach() {
    let presets = [
        AnthropometricPreset::P05Female,
        AnthropometricPreset::P50Adult,
        AnthropometricPreset::P95Male,
    ];
    for &hz in &[30.0_f64, 32.0_f64] {
        let dt_s = 1.0 / hz;
        for preset in presets {
            // A. Walk approach + loaded appliance lean reach at 30/32 Hz
            let reach_scene = HumanSimScene {
                archetype_id: "ARCH-KITCHEN-FAST-CASUAL-1100".to_string(),
                room_width_m: 5.0,
                room_depth_m: 4.5,
                fixtures: vec![
                    HumanFixtureHull {
                        fixture_id: "range_north".to_string(),
                        archetype_id: "NSF-RANGE-GAS-36IN".to_string(),
                        station_kind: StationKind::RangeLine,
                        footprint: Obb2D::from_min_max(1.5, 3.05, 3.0, 3.95),
                        height_m: 0.914,
                    },
                    HumanFixtureHull {
                        fixture_id: "prep_west".to_string(),
                        archetype_id: "NSF-PREP-TABLE-SS-60IN".to_string(),
                        station_kind: StationKind::PrepTable,
                        footprint: Obb2D::from_min_max(0.2, 0.4, 1.0, 2.0),
                        height_m: 0.914,
                    },
                ],
                doors: vec![],
                racks: vec![],
                thermal_keep_outs: vec![],
                staff: vec![StaffMemberSpec {
                    actor_id: format!("chef_reach_{}_{}hz", preset.wire_key(), hz as u32),
                    preset,
                    start_xy: Vec2::new(1.55, 1.40),
                    start_yaw_rad: core::f64::consts::FRAC_PI_2,
                    max_walk_speed_m_s: 1.05,
                    actions: vec![
                        ScheduledStaffAction {
                            duration_s: 3.0,
                            primitive: StaffActionPrimitive::WalkTo {
                                target_xy: Vec2::new(2.25, 2.65),
                                target_yaw_rad: core::f64::consts::FRAC_PI_2,
                            },
                        },
                        ScheduledStaffAction {
                            duration_s: 1.5,
                            primitive: StaffActionPrimitive::LeanWorkOverAppliance {
                                fixture_id: "range_north".to_string(),
                                target_xyz: Vec3::new(2.25, 3.25, 0.98),
                                utensil_mass_kg: 6.0,
                            },
                        },
                    ],
                }],
            };

            // B. Loaded 8 kg withdrawal carry along the range aisle at 30/32 Hz
            let carry_scene = HumanSimScene {
                archetype_id: "ARCH-KITCHEN-FAST-CASUAL-1100".to_string(),
                room_width_m: 5.0,
                room_depth_m: 4.5,
                fixtures: reach_scene.fixtures.clone(),
                doors: vec![],
                racks: vec![],
                thermal_keep_outs: vec![],
                staff: vec![StaffMemberSpec {
                    actor_id: format!("chef_carry_{}_{}hz", preset.wire_key(), hz as u32),
                    preset,
                    start_xy: Vec2::new(2.25, 2.65),
                    start_yaw_rad: 0.0,
                    max_walk_speed_m_s: 1.05,
                    actions: vec![ScheduledStaffAction {
                        duration_s: 3.5,
                        primitive: StaffActionPrimitive::HeavyDualHandCarry {
                            vessel_id: "stockpot_8kg".to_string(),
                            load_mass_kg: 8.0,
                            target_xy: Vec2::new(3.85, 2.65),
                            target_yaw_rad: 0.0,
                            handle_span_m: 0.34,
                        },
                    }],
                }],
            };

            // Preserve the gait phase and anchors through the original withdrawal
            // (91a064c8). Starting a new simulation at the range hides the crossing.
            let mut turn_scene = reach_scene.clone();
            turn_scene.staff[0].actions.push(ScheduledStaffAction {
                duration_s: 3.5,
                primitive: StaffActionPrimitive::HeavyDualHandCarry {
                    vessel_id: "stockpot_8kg".to_string(),
                    load_mass_kg: 8.0,
                    target_xy: Vec2::new(1.55, 1.50),
                    target_yaw_rad: -core::f64::consts::FRAC_PI_2,
                    handle_span_m: 0.34,
                },
            });

            for (label, scene, max_duration_s) in [
                ("walk_and_reach", &reach_scene, 6.0),
                ("loaded_carry", &carry_scene, 6.0),
                ("loaded_turn", &turn_scene, 9.0),
            ] {
                let out = simulate_kitchen_human(
                    scene,
                    &HumanSimConfig {
                        dt_s,
                        max_duration_s,
                    },
                    None,
                )
                .expect("30/32 Hz walk, loaded reach and carry withdrawal must succeed");

                let audit = &out.replay_v2.collision_audit;
                assert!(out.all_actions_completed, "{label} did not complete");
                if label == "loaded_turn" {
                    let frames = &out.replay_v2.frames;
                    let last = &frames.last().expect("withdrawal frames").staff_poses[0];
                    assert_eq!(last.active_action, "heavy_dual_hand_carry");
                    assert_eq!(
                        last.held_object_socket,
                        HeldSocketKind::DualHandCarry.wire_name()
                    );
                    let end = Vec2::new(f64::from(last.root_x_mm), f64::from(last.root_y_mm));
                    // Arrival radius plus one millimetre for replay quantization.
                    assert!(end.distance_to(Vec2::new(1550.0, 1500.0)) <= 61.0);
                    assert!(frames.iter().any(|frame| {
                        let p = &frame.staff_poses[0];
                        p.active_action == "heavy_dual_hand_carry" && p.root_yaw_mrad > 3000
                    }));
                    assert!(last.root_yaw_mrad < 0);
                }
                assert_eq!(audit.rom_violation_count, 0);
                if audit.com_balance_fraction != 1.0 {
                    let bad: Vec<_> = out
                        .replay_v2
                        .frames
                        .iter()
                        .filter_map(|f| {
                            let sp = &f.staff_poses[0];
                            if !sp.com_inside_support_polygon {
                                Some((
                                    f.t_ms,
                                    sp.active_action.clone(),
                                    sp.root_x_mm,
                                    sp.root_y_mm,
                                    sp.root_yaw_mrad,
                                ))
                            } else {
                                None
                            }
                        })
                        .take(5)
                        .collect();
                    panic!(
                        "CoM left support for {} ({label}) at {} Hz: com_balance_fraction={} first_bad={bad:?}",
                        preset.wire_key(),
                        hz,
                        audit.com_balance_fraction
                    );
                }
                assert!(audit.max_penetration_mm < MAX_ADMITTED_HUMAN_PENETRATION_MM);
                assert!(audit.max_foot_skate_mm < MAX_FOOT_SKATE_MM);
                assert!(
                    audit.max_stance_foot_z_err_mm <= MAX_STANCE_FOOT_Z_ERR_M * 1000.0 + 1.0e-6
                );
                assert!(audit.max_joint_omega_rad_s <= MAX_JOINT_OMEGA_RAD_S + 1.0e-6);
            }

            // Direct whole-body pose check with heavy load at this cadence keeps CoM inside support.
            let prof = preset.profile();
            let mut gait = BipedalGaitState::at_rest(
                Vec2::new(2.25, 2.65),
                core::f64::consts::FRAC_PI_2,
                prof,
            );
            let pose = solve_whole_body_pose(
                prof,
                &JointRomLimits::CANONICAL,
                &WholeBodyTargets {
                    root_xy: Vec2::new(2.25, 2.65),
                    root_yaw_rad: core::f64::consts::FRAC_PI_2,
                    speed_m_s: 0.0,
                    torso_yaw_bias_rad: 0.0,
                    left_hand_target: Some(Vec3::new(2.10, 3.22, 0.98)),
                    right_hand_target: Some(Vec3::new(2.40, 3.22, 0.98)),
                    gaze_target: Vec3::new(2.25, 3.22, 0.98),
                    carried_mass_kg: 8.0,
                    socket_kind: HeldSocketKind::DualHandCarry,
                    action_label: "loaded_reach_balance".to_string(),
                    knife_blade_guard: None,
                },
                &[],
                &mut gait,
                dt_s,
            );
            assert!(pose.com_inside_support);
        }
    }
}
