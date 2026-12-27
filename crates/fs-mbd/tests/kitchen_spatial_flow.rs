//! Comprehensive spatial-contact flow tests for `fs-mbd::kitchen_flow` (`KM6.4`):
//! 1. Capsule-vs-rack-OBB-vs-door-arc swept collision geometry, non-holonomic
//!    speed-rack turning & pan-load inertia, and `fs-evidence::Color::Estimated`
//!    ergonomic lumbar torque verification.
//! 2. Tight-Aisle Bottleneck Falsifier: narrowing a `48"` (`1.22 m`) corridor to
//!    `36"` (`0.914 m`) with an active combi-oven door swing and rolling
//!    `20.5" x 26"` speed rack produces emergent aisle yield delay, higher
//!    door-conflict dwell, AND measurably higher Gosney–Olama thermal
//!    infiltration BTU with zero hardcoded aisle-width lookup and
//!    `max_penetration_mm < 1.0`.
//! 3. MRKT-Like 1,500 sq ft Catering Hub E2E Shift Test: 5 cooks, 3 speed racks,
//!    walk-in + 2 combis + range line + reach-in across a 3-hour surge, verifying
//!    `SpatialSimReport`, coupled door-open BTU increase vs uncongested baseline,
//!    deterministic `fldt.catering.sim_replay.v1` SHA-256 bit-identity across 2
//!    runs, zero-PII/zero-video-bytes, Pass-P9 zero-SVG/HTML congestion contour,
//!    and Law V-L16 denylist compliance.
//! 4. Planted-Negative Refusals: initial collision, out-of-bounds door hinge,
//!    Law V-L16 OEM brand leak, PII / video-bytes leak, cyclic task DAG, and
//!    cooperative cancellation via `CancelGate`.

#![deny(unsafe_code)]

use fs_evidence::{Color, validate_color_payload};
use fs_exec::CancelGate;
use fs_mbd::kitchen_flow::{
    ApplianceDoorSpec, CONGESTION_CONTOUR_SCHEMA_ID, CookSpec, DEFAULT_COOK_RADIUS_M, DoorGeometry,
    DoorKind, ERGONOMIC_ESTIMATOR_DISPERSION, ERGONOMIC_ESTIMATOR_ID, ERGONOMIC_EVIDENCE_COLOR,
    ERGONOMIC_NO_CLAIM, GOSNEY_OLAMA_CD, KitchenFlowError, KitchenLayout, KitchenTaskNode,
    MAX_ADMITTED_PENETRATION_MM, Obb2D, SIM_REPLAY_SCHEMA_ID, SPEED_RACK_LENGTH_M,
    SPEED_RACK_WIDTH_M, SpatialSimConfig, SpeedRackSpec, StaticFixture, StationKind,
    TROPICAL_NEG_INF, TropicalTaskDag, Vec2, assert_replay_json_clean, circle_vs_obb_penetration,
    estimate_lumbar_torque_nm, find_oem_brand_leak, find_pii_or_video_bytes_leak,
    find_raw_markup_leak, max_cycle_mean, obb_vs_obb_penetration, parse_canonical_json,
    run_kitchen_spatial_uncancelled, simulate_kitchen_spatial,
};

fn build_tight_aisle_layout(scenario_id: &str, aisle_width_m: f64) -> KitchenLayout {
    let y_south = 0.90;
    let y_north = y_south + aisle_width_m;
    let rack_y = y_south + 0.5 * aisle_width_m;

    let fixtures = vec![
        StaticFixture {
            fixture_id: "combi-1".to_string(),
            archetype_id: "NSF-COMBI-OVEN-DOUBLE-10PAN".to_string(),
            bounds: Obb2D::from_min_max(2.26, 0.0, 3.36, y_south),
            station_kind: StationKind::CombiOven,
            service_point: Vec2::new(3.45, 1.24),
            service_facing_rad: -core::f64::consts::FRAC_PI_2,
            capacity: 1,
        },
        StaticFixture {
            fixture_id: "prep-east".to_string(),
            archetype_id: "NSF-WORKTABLE-SS-30X60".to_string(),
            bounds: Obb2D::from_min_max(5.70, 0.0, 6.70, y_south),
            station_kind: StationKind::PrepTable,
            service_point: Vec2::new(5.30, rack_y),
            service_facing_rad: -core::f64::consts::FRAC_PI_2,
            capacity: 2,
        },
        StaticFixture {
            fixture_id: "north-counter".to_string(),
            archetype_id: "NSF-WORKTABLE-SS-36X172".to_string(),
            bounds: Obb2D::from_min_max(1.05, y_north, 5.45, y_north + 0.90),
            station_kind: StationKind::PrepTable,
            service_point: Vec2::new(3.25, y_north + 1.25),
            service_facing_rad: -core::f64::consts::FRAC_PI_2,
            capacity: 2,
        },
        StaticFixture {
            fixture_id: "dock-east".to_string(),
            archetype_id: "ARCH-CATERING-DOCK-BAY-1".to_string(),
            bounds: Obb2D::from_min_max(6.20, 2.80, 6.95, 3.80),
            station_kind: StationKind::DockOut,
            service_point: Vec2::new(5.65, 3.15),
            service_facing_rad: 0.0,
            capacity: 2,
        },
    ];

    let doors = vec![ApplianceDoorSpec {
        door_id: "combi-1-door".to_string(),
        fixture_id: "combi-1".to_string(),
        kind: DoorKind::CombiDoor,
        geometry: DoorGeometry {
            hinge: Vec2::new(2.50, y_south),
            leaf_width_m: 0.62,
            leaf_thickness_m: 0.05,
            opening_height_m: 1.05,
            closed_angle_rad: 0.0,
            swing_sign: 1.0,
            max_swing_rad: core::f64::consts::FRAC_PI_2,
            sliding: false,
        },
        enclosure_temp_k: 477.59, // 400 F dry-roast combi
        enclosure_rh: 0.005,      // ~8.5 kPa water vapor partial pressure at 400 F
        discharge_coefficient: GOSNEY_OLAMA_CD,
        curtain_transmission: 1.0,
        open_slew_rate_per_s: 0.8,
        close_slew_rate_per_s: 0.7,
    }];

    // Speed rack starts West of combi; cook-2 stands behind its rear handle.
    let rack_start = Vec2::new(1.05, rack_y);
    let cook2_start = Vec2::new(
        rack_start.x - (0.5 * SPEED_RACK_LENGTH_M + DEFAULT_COOK_RADIUS_M + 0.06),
        rack_y,
    );

    let cooks = vec![
        CookSpec::standard(
            "cook-combi-1",
            "hot-line",
            Vec2::new(3.45, 1.24),
            -core::f64::consts::FRAC_PI_2,
        ),
        CookSpec::standard("cook-runner-2", "expediter", cook2_start, 0.0),
    ];

    let racks = vec![SpeedRackSpec::standard_20_5x26(
        "rack-pan-1",
        rack_start,
        0.0,
        12,
    )];

    let tasks = vec![
        // Cook 0 opens combi-1 door, unloads hot pans for 18 s, closes door...
        KitchenTaskNode {
            task_id: "combi-unload-1".to_string(),
            dish_id: "roast-chicken-tray-1".to_string(),
            assigned_cook: 0,
            station_fixture_id: "combi-1".to_string(),
            door_id: Some("combi-1-door".to_string()),
            door_open_fraction: 1.0,
            rack_id: None,
            carrying_mass_kg: 6.5,
            work_height_m: 0.72,
            process_duration_s: 18.0,
            unattended_s: 0.0,
            release_time_s: 0.0,
            predecessors: Vec::new(),
            priority: 1,
            is_dock_out: false,
            meals_served: 0,
        },
        // ...then carries the tray out to dock-east, clearing the corridor.
        KitchenTaskNode {
            task_id: "dock-stage-1".to_string(),
            dish_id: "roast-chicken-tray-1".to_string(),
            assigned_cook: 0,
            station_fixture_id: "dock-east".to_string(),
            door_id: None,
            door_open_fraction: 0.0,
            rack_id: None,
            carrying_mass_kg: 6.5,
            work_height_m: 0.92,
            process_duration_s: 4.0,
            unattended_s: 0.0,
            release_time_s: 0.0,
            predecessors: vec![0],
            priority: 2,
            is_dock_out: true,
            meals_served: 40,
        },
        // Cook 1 wheels the 20.5"x26" speed rack straight past the combi corridor to prep-east.
        KitchenTaskNode {
            task_id: "rack-transit-1".to_string(),
            dish_id: "sheet-pan-batch-1".to_string(),
            assigned_cook: 1,
            station_fixture_id: "prep-east".to_string(),
            door_id: None,
            door_open_fraction: 0.0,
            rack_id: Some(0),
            carrying_mass_kg: 0.0,
            work_height_m: 0.95,
            process_duration_s: 4.0,
            unattended_s: 0.0,
            release_time_s: 0.0,
            predecessors: Vec::new(),
            priority: 1,
            is_dock_out: true,
            meals_served: 60,
        },
    ];

    KitchenLayout {
        scenario_id: scenario_id.to_string(),
        room_width_m: 7.0,
        room_depth_m: 4.2,
        ceiling_height_m: 3.0,
        ambient_temp_k: 300.15,
        ambient_rh: 0.50,
        barometric_pressure_pa: 101_325.0,
        fixtures,
        doors,
        cooks,
        racks,
        tasks,
    }
}

fn build_mrkt_catering_hub_layout(scenario_id: &str, hotline_aisle_m: f64) -> KitchenLayout {
    // 14.0 m x 10.0 m = 140 m^2 (~1,507 sq ft) commercial catering commissary hub
    let y_south = 0.90;
    let y_island_south = y_south + hotline_aisle_m;
    let y_island_north = y_island_south + 0.90;
    let rack_y_hot = y_south + 0.5 * hotline_aisle_m;

    let fixtures = vec![
        StaticFixture {
            fixture_id: "walkin-cooler-1".to_string(),
            archetype_id: "ARCH-WALKIN-COOLER-8X10".to_string(),
            bounds: Obb2D::from_min_max(0.0, 7.20, 2.60, 10.0),
            station_kind: StationKind::WalkIn,
            service_point: Vec2::new(2.50, 6.65),
            service_facing_rad: core::f64::consts::FRAC_PI_2,
            capacity: 2,
        },
        StaticFixture {
            fixture_id: "hot-pass-west".to_string(),
            archetype_id: "NSF-WORKTABLE-SS-30X36".to_string(),
            bounds: Obb2D::from_min_max(1.80, 0.0, 2.60, y_south),
            station_kind: StationKind::PrepTable,
            service_point: Vec2::new(2.45, rack_y_hot),
            service_facing_rad: -core::f64::consts::FRAC_PI_2,
            capacity: 2,
        },
        StaticFixture {
            fixture_id: "combi-1".to_string(),
            archetype_id: "NSF-COMBI-OVEN-DOUBLE-10PAN".to_string(),
            bounds: Obb2D::from_min_max(3.90, 0.0, 5.10, y_south),
            station_kind: StationKind::CombiOven,
            service_point: Vec2::new(5.30, 1.24),
            service_facing_rad: -core::f64::consts::FRAC_PI_2,
            capacity: 1,
        },
        StaticFixture {
            fixture_id: "combi-2".to_string(),
            archetype_id: "NSF-COMBI-OVEN-DOUBLE-10PAN".to_string(),
            bounds: Obb2D::from_min_max(6.00, 0.0, 7.20, y_south),
            station_kind: StationKind::CombiOven,
            service_point: Vec2::new(7.40, 1.24),
            service_facing_rad: -core::f64::consts::FRAC_PI_2,
            capacity: 1,
        },
        StaticFixture {
            fixture_id: "hot-pass-east".to_string(),
            archetype_id: "NSF-WORKTABLE-SS-30X36".to_string(),
            bounds: Obb2D::from_min_max(8.05, 0.0, 8.85, y_south),
            station_kind: StationKind::PrepTable,
            service_point: Vec2::new(8.45, rack_y_hot),
            service_facing_rad: -core::f64::consts::FRAC_PI_2,
            capacity: 2,
        },
        StaticFixture {
            fixture_id: "range-line-1".to_string(),
            archetype_id: "NSF-GAS-RANGE-6BURNER-60IN".to_string(),
            bounds: Obb2D::from_min_max(9.30, 0.0, 11.70, y_south),
            station_kind: StationKind::RangeLine,
            service_point: Vec2::new(10.50, 1.28),
            service_facing_rad: -core::f64::consts::FRAC_PI_2,
            capacity: 2,
        },
        StaticFixture {
            fixture_id: "reachin-1".to_string(),
            archetype_id: "NSF-REACHIN-COOLER-2DOOR".to_string(),
            bounds: Obb2D::from_min_max(12.80, 1.20, 14.0, 2.60),
            station_kind: StationKind::ReachIn,
            service_point: Vec2::new(12.30, 2.75),
            service_facing_rad: 0.0,
            capacity: 1,
        },
        StaticFixture {
            fixture_id: "hot-prep-island".to_string(),
            archetype_id: "NSF-WORKTABLE-SS-36X180".to_string(),
            bounds: Obb2D::from_min_max(3.60, y_island_south, 10.60, y_island_north),
            station_kind: StationKind::PrepTable,
            service_point: Vec2::new(7.10, y_island_north + 0.50),
            service_facing_rad: -core::f64::consts::FRAC_PI_2,
            capacity: 3,
        },
        StaticFixture {
            fixture_id: "cold-prep-bench".to_string(),
            archetype_id: "NSF-WORKTABLE-SS-30X120".to_string(),
            bounds: Obb2D::from_min_max(4.40, 5.40, 8.40, 6.20),
            station_kind: StationKind::PrepTable,
            service_point: Vec2::new(6.40, 6.65),
            service_facing_rad: -core::f64::consts::FRAC_PI_2,
            capacity: 2,
        },
        StaticFixture {
            fixture_id: "dock-out-bay".to_string(),
            archetype_id: "ARCH-CATERING-DOCK-BAY-1".to_string(),
            bounds: Obb2D::from_min_max(12.80, 6.40, 14.0, 9.40),
            station_kind: StationKind::DockOut,
            service_point: Vec2::new(12.10, 7.80),
            service_facing_rad: 0.0,
            capacity: 3,
        },
        StaticFixture {
            fixture_id: "warewash-1".to_string(),
            archetype_id: "NSF-WAREWASH-CONVEYOR-60".to_string(),
            bounds: Obb2D::from_min_max(0.0, 2.20, 1.20, 4.80),
            station_kind: StationKind::Warewash,
            service_point: Vec2::new(1.75, 3.50),
            service_facing_rad: core::f64::consts::PI,
            capacity: 2,
        },
    ];

    let doors = vec![
        ApplianceDoorSpec {
            door_id: "walkin-cooler-door".to_string(),
            fixture_id: "walkin-cooler-1".to_string(),
            kind: DoorKind::WalkInDoor,
            geometry: DoorGeometry {
                hinge: Vec2::new(1.20, 7.20),
                leaf_width_m: 0.91,
                leaf_thickness_m: 0.08,
                opening_height_m: 2.03,
                closed_angle_rad: 0.0,
                swing_sign: -1.0,
                max_swing_rad: core::f64::consts::FRAC_PI_2,
                sliding: false,
            },
            enclosure_temp_k: 275.37, // 36 F walk-in cooler
            enclosure_rh: 0.85,
            discharge_coefficient: GOSNEY_OLAMA_CD,
            curtain_transmission: 0.55,
            open_slew_rate_per_s: 0.65,
            close_slew_rate_per_s: 0.60,
        },
        ApplianceDoorSpec {
            door_id: "combi-1-door".to_string(),
            fixture_id: "combi-1".to_string(),
            kind: DoorKind::CombiDoor,
            geometry: DoorGeometry {
                hinge: Vec2::new(4.25, y_south),
                leaf_width_m: 0.62,
                leaf_thickness_m: 0.05,
                opening_height_m: 1.05,
                closed_angle_rad: 0.0,
                swing_sign: 1.0,
                max_swing_rad: core::f64::consts::FRAC_PI_2,
                sliding: false,
            },
            enclosure_temp_k: 477.59,
            enclosure_rh: 0.005,
            discharge_coefficient: GOSNEY_OLAMA_CD,
            curtain_transmission: 1.0,
            open_slew_rate_per_s: 0.8,
            close_slew_rate_per_s: 0.7,
        },
        ApplianceDoorSpec {
            door_id: "combi-2-door".to_string(),
            fixture_id: "combi-2".to_string(),
            kind: DoorKind::CombiDoor,
            geometry: DoorGeometry {
                hinge: Vec2::new(6.35, y_south),
                leaf_width_m: 0.62,
                leaf_thickness_m: 0.05,
                opening_height_m: 1.05,
                closed_angle_rad: 0.0,
                swing_sign: 1.0,
                max_swing_rad: core::f64::consts::FRAC_PI_2,
                sliding: false,
            },
            enclosure_temp_k: 463.71,
            enclosure_rh: 0.008,
            discharge_coefficient: GOSNEY_OLAMA_CD,
            curtain_transmission: 1.0,
            open_slew_rate_per_s: 0.8,
            close_slew_rate_per_s: 0.7,
        },
        ApplianceDoorSpec {
            door_id: "reachin-1-door".to_string(),
            fixture_id: "reachin-1".to_string(),
            kind: DoorKind::ReachInDoor,
            geometry: DoorGeometry {
                hinge: Vec2::new(12.80, 1.55),
                leaf_width_m: 0.65,
                leaf_thickness_m: 0.05,
                opening_height_m: 1.35,
                closed_angle_rad: core::f64::consts::FRAC_PI_2,
                swing_sign: 1.0,
                max_swing_rad: core::f64::consts::FRAC_PI_2,
                sliding: false,
            },
            enclosure_temp_k: 276.48,
            enclosure_rh: 0.80,
            discharge_coefficient: GOSNEY_OLAMA_CD,
            curtain_transmission: 1.0,
            open_slew_rate_per_s: 0.9,
            close_slew_rate_per_s: 0.85,
        },
    ];

    let cooks = vec![
        CookSpec::standard("cook-hot-1", "combi-roast", Vec2::new(5.30, 1.24), 0.0),
        CookSpec::standard("cook-hot-2", "range-saute", Vec2::new(10.50, 1.32), 0.0),
        CookSpec::standard("cook-prep-1", "cold-prep", Vec2::new(3.20, 6.50), 0.0),
        CookSpec::standard("cook-prep-2", "hot-prep", Vec2::new(1.65, rack_y_hot), 0.0),
        CookSpec::standard("cook-expo-1", "expediter", Vec2::new(11.60, 7.60), 0.0),
    ];

    let racks = vec![
        SpeedRackSpec::standard_20_5x26("rack-hot-1", Vec2::new(2.45, rack_y_hot), 0.0, 14),
        SpeedRackSpec::standard_20_5x26("rack-prep-2", Vec2::new(3.20, 4.60), 0.0, 10),
        SpeedRackSpec::standard_20_5x26("rack-expo-3", Vec2::new(10.80, 6.20), 0.0, 12),
    ];

    // 6 surge waves across a 3-hour catering rush (every 1,500 s = 25 min, 50 meals/wave = 300 meals).
    let mut tasks = Vec::new();
    for wave in 0..6usize {
        let base_t = (wave as f64) * 1_500.0;
        let dish = format!("catering-wave-{}", wave + 1);
        let t0 = tasks.len();
        let rack_dest = if wave % 2 == 0 {
            "hot-pass-east"
        } else {
            "hot-pass-west"
        };

        // 0: Cook 2 pulls proteins/produce from walk-in cooler
        tasks.push(KitchenTaskNode {
            task_id: format!("w{}-walkin-pull", wave + 1),
            dish_id: dish.clone(),
            assigned_cook: 2,
            station_fixture_id: "walkin-cooler-1".to_string(),
            door_id: Some("walkin-cooler-door".to_string()),
            door_open_fraction: 1.0,
            rack_id: None,
            carrying_mass_kg: 8.0,
            work_height_m: 0.85,
            process_duration_s: 20.0,
            unattended_s: 0.0,
            release_time_s: base_t,
            predecessors: Vec::new(),
            priority: 1,
            is_dock_out: false,
            meals_served: 0,
        });

        // 1: Cook 2 preps batch at cold-prep-bench
        tasks.push(KitchenTaskNode {
            task_id: format!("w{}-cold-prep", wave + 1),
            dish_id: dish.clone(),
            assigned_cook: 2,
            station_fixture_id: "cold-prep-bench".to_string(),
            door_id: None,
            door_open_fraction: 0.0,
            rack_id: None,
            carrying_mass_kg: 5.0,
            work_height_m: 0.91,
            process_duration_s: 45.0,
            unattended_s: 0.0,
            release_time_s: base_t,
            predecessors: vec![t0],
            priority: 0,
            is_dock_out: false,
            meals_served: 0,
        });

        // 2: Cook 0 loads & roasts in combi-1 (active open combi door!)
        tasks.push(KitchenTaskNode {
            task_id: format!("w{}-combi1-load", wave + 1),
            dish_id: dish.clone(),
            assigned_cook: 0,
            station_fixture_id: "combi-1".to_string(),
            door_id: Some("combi-1-door".to_string()),
            door_open_fraction: 1.0,
            rack_id: None,
            carrying_mass_kg: 7.5,
            work_height_m: 0.70,
            process_duration_s: 22.0,
            unattended_s: 0.0,
            release_time_s: base_t + 30.0,
            predecessors: vec![t0],
            priority: 1,
            is_dock_out: false,
            meals_served: 0,
        });

        // 3: Cook 3 shuttles rolling 20.5"x26" rack-hot-1 directly across the hot-line corridor!
        tasks.push(KitchenTaskNode {
            task_id: format!("w{}-rack-hotline-run", wave + 1),
            dish_id: dish.clone(),
            assigned_cook: 3,
            station_fixture_id: rack_dest.to_string(),
            door_id: None,
            door_open_fraction: 0.0,
            rack_id: Some(0),
            carrying_mass_kg: 0.0,
            work_height_m: 0.95,
            process_duration_s: 12.0,
            unattended_s: 0.0,
            release_time_s: base_t + 30.0,
            predecessors: vec![t0],
            priority: 1,
            is_dock_out: false,
            meals_served: 0,
        });

        // 4: Cook 0 works combi-2 door, then transfers pans to hot-prep-island (clearing aisle!)
        tasks.push(KitchenTaskNode {
            task_id: format!("w{}-combi2-finish", wave + 1),
            dish_id: dish.clone(),
            assigned_cook: 0,
            station_fixture_id: "combi-2".to_string(),
            door_id: Some("combi-2-door".to_string()),
            door_open_fraction: 1.0,
            rack_id: None,
            carrying_mass_kg: 6.0,
            work_height_m: 0.75,
            process_duration_s: 18.0,
            unattended_s: 0.0,
            release_time_s: base_t + 60.0,
            predecessors: vec![t0 + 2],
            priority: 1,
            is_dock_out: false,
            meals_served: 0,
        });

        // 5: Cook 0 stages roasted pans on hot-prep-island (clears hot-line corridor)
        tasks.push(KitchenTaskNode {
            task_id: format!("w{}-hot-island-drop", wave + 1),
            dish_id: dish.clone(),
            assigned_cook: 0,
            station_fixture_id: "hot-prep-island".to_string(),
            door_id: None,
            door_open_fraction: 0.0,
            rack_id: None,
            carrying_mass_kg: 6.0,
            work_height_m: 0.92,
            process_duration_s: 15.0,
            unattended_s: 0.0,
            release_time_s: base_t + 80.0,
            predecessors: vec![t0 + 4],
            priority: 1,
            is_dock_out: false,
            meals_served: 0,
        });

        // 6: Cook 1 pulls garnish from reach-in and sears on range-line-1
        tasks.push(KitchenTaskNode {
            task_id: format!("w{}-reachin-pull", wave + 1),
            dish_id: dish.clone(),
            assigned_cook: 1,
            station_fixture_id: "reachin-1".to_string(),
            door_id: Some("reachin-1-door".to_string()),
            door_open_fraction: 1.0,
            rack_id: None,
            carrying_mass_kg: 4.0,
            work_height_m: 0.90,
            process_duration_s: 12.0,
            unattended_s: 0.0,
            release_time_s: base_t + 20.0,
            predecessors: Vec::new(),
            priority: 0,
            is_dock_out: false,
            meals_served: 0,
        });

        tasks.push(KitchenTaskNode {
            task_id: format!("w{}-range-sear", wave + 1),
            dish_id: dish.clone(),
            assigned_cook: 1,
            station_fixture_id: "range-line-1".to_string(),
            door_id: None,
            door_open_fraction: 0.0,
            rack_id: None,
            carrying_mass_kg: 5.5,
            work_height_m: 0.92,
            process_duration_s: 40.0,
            unattended_s: 0.0,
            release_time_s: base_t + 40.0,
            predecessors: vec![t0 + 6],
            priority: 1,
            is_dock_out: false,
            meals_served: 0,
        });

        // 8: Cook 4 wheels expo speed rack 2 to dock-out-bay (50 meals delivered per wave!)
        tasks.push(KitchenTaskNode {
            task_id: format!("w{}-dock-out", wave + 1),
            dish_id: dish,
            assigned_cook: 4,
            station_fixture_id: "dock-out-bay".to_string(),
            door_id: None,
            door_open_fraction: 0.0,
            rack_id: Some(2),
            carrying_mass_kg: 0.0,
            work_height_m: 0.95,
            process_duration_s: 25.0,
            unattended_s: 0.0,
            release_time_s: base_t + 120.0,
            predecessors: vec![t0 + 1, t0 + 3, t0 + 5, t0 + 7],
            priority: 2,
            is_dock_out: true,
            meals_served: 50,
        });
    }

    KitchenLayout {
        scenario_id: scenario_id.to_string(),
        room_width_m: 14.0,
        room_depth_m: 10.0,
        ceiling_height_m: 3.2,
        ambient_temp_k: 300.15,
        ambient_rh: 0.50,
        barometric_pressure_pa: 99_180.5, // Explicit 180 m elevation barometric pressure
        fixtures,
        doors,
        cooks,
        racks,
        tasks,
    }
}

#[test]
fn swept_collision_geometry_rack_inertia_tropical_bounds_and_estimated_ergonomics() {
    // 1. Capsule vs 20.5"x26" speed-rack OBB exact separation & overlap
    let rack = Obb2D::new(
        Vec2::new(2.0, 2.0),
        0.5 * SPEED_RACK_LENGTH_M,
        0.5 * SPEED_RACK_WIDTH_M,
        0.0,
    );
    let clear_pos = Vec2::new(
        2.0,
        2.0 + 0.5 * SPEED_RACK_WIDTH_M + DEFAULT_COOK_RADIUS_M + 0.005,
    );
    assert_eq!(
        circle_vs_obb_penetration(clear_pos, DEFAULT_COOK_RADIUS_M, rack),
        0.0
    );
    let hit_pos = Vec2::new(
        2.0,
        2.0 + 0.5 * SPEED_RACK_WIDTH_M + DEFAULT_COOK_RADIUS_M - 0.020,
    );
    assert!(
        (circle_vs_obb_penetration(hit_pos, DEFAULT_COOK_RADIUS_M, rack) - 0.020).abs() < 1e-12
    );

    // 2. OBB-vs-OBB SAT on two 20.5"x26" speed racks rotated 45 deg
    let rack_b = Obb2D::new(
        Vec2::new(2.40, 2.0),
        0.5 * SPEED_RACK_LENGTH_M,
        0.5 * SPEED_RACK_WIDTH_M,
        core::f64::consts::FRAC_PI_4,
    );
    assert!(obb_vs_obb_penetration(rack, rack_b) > 0.05);

    // 3. Door swept arc catches rack crossing swing sector
    let door_geom = DoorGeometry {
        hinge: Vec2::new(2.50, 0.90),
        leaf_width_m: 0.62,
        leaf_thickness_m: 0.05,
        opening_height_m: 1.05,
        closed_angle_rad: 0.0,
        swing_sign: 1.0,
        max_swing_rad: core::f64::consts::FRAC_PI_2,
        sliding: false,
    };
    let blocking_rack = Obb2D::new(
        Vec2::new(2.75, 1.35),
        0.5 * SPEED_RACK_LENGTH_M,
        0.5 * SPEED_RACK_WIDTH_M,
        0.0,
    );
    assert!(door_geom.obb_vs_swept_arc_penetration(blocking_rack, 0.0, 1.0) > 0.15);

    // 4. Max-plus Karp steady-state cycle mean on a 3-station cyclic catering pipeline
    let m = vec![
        vec![TROPICAL_NEG_INF, 18.0, TROPICAL_NEG_INF],
        vec![TROPICAL_NEG_INF, TROPICAL_NEG_INF, 24.0],
        vec![12.0, TROPICAL_NEG_INF, TROPICAL_NEG_INF],
    ];
    let lambda = max_cycle_mean(&m)
        .expect("valid matrix")
        .expect("has cycle");
    assert!((lambda - 18.0).abs() < 1.0e-12);

    // 5. Ergonomic torque proxy increases with carried load & stooping, explicitly Color::Estimated
    let neutral_nm = estimate_lumbar_torque_nm(1.75, 0.34, 0.0, 1.08, 0.0);
    let stoop_pan_nm = estimate_lumbar_torque_nm(1.75, 0.34, 9.0, 0.50, 0.0);
    assert!(stoop_pan_nm > neutral_nm + 45.0);

    let color = Color::Estimated {
        estimator: ERGONOMIC_ESTIMATOR_ID.to_string(),
        dispersion: ERGONOMIC_ESTIMATOR_DISPERSION,
    };
    validate_color_payload(&color).expect("ergonomic Color::Estimated must validate cleanly");
}

#[test]
fn tight_aisle_36in_vs_48in_falsifier_produces_emergent_yield_and_thermal_penalty() {
    let layout_48 = build_tight_aisle_layout("tight-aisle-48in-v1", 1.2192);
    let layout_36 = build_tight_aisle_layout("tight-aisle-36in-v1", 0.9144);

    let cfg = SpatialSimConfig {
        dt_s: 0.25,
        max_duration_s: 120.0,
        replay_sample_interval_s: 1.0,
        heatmap_cell_size_m: 0.50,
        nav_grid_cell_m: 0.10,
    };

    let out_48 = run_kitchen_spatial_uncancelled(&layout_48, cfg).expect("48-in simulation");
    let out_36 = run_kitchen_spatial_uncancelled(&layout_36, cfg).expect("36-in simulation");

    // Both layouts must complete all scheduled tasks with strict zero-interpenetration (< 1 mm)!
    assert_eq!(out_48.report.completed_tasks, layout_48.tasks.len());
    assert_eq!(out_36.report.completed_tasks, layout_36.tasks.len());
    assert!(
        out_48.report.max_penetration_mm < MAX_ADMITTED_PENETRATION_MM,
        "48in penetration {} mm >= 1.0 mm",
        out_48.report.max_penetration_mm
    );
    assert!(
        out_36.report.max_penetration_mm < MAX_ADMITTED_PENETRATION_MM,
        "36in penetration {} mm >= 1.0 mm",
        out_36.report.max_penetration_mm
    );

    // Narrowing 48" -> 36" with active combi door swing & 20.5"x26" speed rack MUST emergently
    // increase aisle yield delay, door-conflict dwell, door-open integral, AND Gosney-Olama BTU!
    assert!(
        out_36.report.total_aisle_yield_s > out_48.report.total_aisle_yield_s + 5.0,
        "36in aisle yield ({:.2}s) must significantly exceed 48in ({:.2}s)",
        out_36.report.total_aisle_yield_s,
        out_48.report.total_aisle_yield_s
    );
    assert!(
        out_36.report.door_conflict_dwell_s > out_48.report.door_conflict_dwell_s,
        "36in door conflict dwell ({:.2}s) must exceed 48in ({:.2}s)",
        out_36.report.door_conflict_dwell_s,
        out_48.report.door_conflict_dwell_s
    );
    assert!(
        out_36.report.total_door_open_integral_s > out_48.report.total_door_open_integral_s,
        "36in door open integral ({:.2}s) must exceed 48in ({:.2}s)",
        out_36.report.total_door_open_integral_s,
        out_48.report.total_door_open_integral_s
    );
    assert!(
        out_36.report.total_infiltration_btu > out_48.report.total_infiltration_btu + 25.0,
        "36in infiltration ({:.1} BTU) must measurably exceed 48in ({:.1} BTU)",
        out_36.report.total_infiltration_btu,
        out_48.report.total_infiltration_btu
    );
    assert!(
        out_36.report.p95_dock_out_tick > out_48.report.p95_dock_out_tick,
        "36in p95 dock-out tick ({}) must exceed 48in ({})",
        out_36.report.p95_dock_out_tick,
        out_48.report.p95_dock_out_tick
    );
    assert!(
        !out_36.conflict_events.is_empty(),
        "36in tight-aisle run must log structured conflict events"
    );
}

#[test]
fn mrkt_1500_sqft_3hr_surge_deterministic_replay_btu_coupling_and_pass_p9_contours() {
    // 1. Uncongested 54" hot-line baseline vs tight 36" congested MRKT hub across 3-hour surge
    let baseline_layout = build_mrkt_catering_hub_layout("mrkt-1500sqft-baseline-v1", 1.37);
    let congested_layout = build_mrkt_catering_hub_layout("mrkt-1500sqft-congested-v1", 0.9144);

    let cfg = SpatialSimConfig {
        dt_s: 0.25,
        max_duration_s: 10_800.0, // Full 3-hour catering surge
        replay_sample_interval_s: 5.0,
        heatmap_cell_size_m: 0.50,
        nav_grid_cell_m: 0.10,
    };

    let base_out = run_kitchen_spatial_uncancelled(&baseline_layout, cfg).expect("baseline MRKT");
    let run1 = run_kitchen_spatial_uncancelled(&congested_layout, cfg).expect("congested MRKT #1");
    let run2 = run_kitchen_spatial_uncancelled(&congested_layout, cfg).expect("congested MRKT #2");

    // All 54 tasks (6 waves * 9 tasks = 300 meals) complete cleanly with zero interpenetration!
    assert_eq!(base_out.report.completed_tasks, baseline_layout.tasks.len());
    assert_eq!(run1.report.completed_tasks, congested_layout.tasks.len());
    assert_eq!(run1.report.total_meals_served, 300);
    assert!(base_out.report.max_penetration_mm < MAX_ADMITTED_PENETRATION_MM);
    assert!(run1.report.max_penetration_mm < MAX_ADMITTED_PENETRATION_MM);

    // M3 report invariants
    assert!(run1.report.p50_dock_out_tick > 0);
    assert!(run1.report.p95_dock_out_tick >= run1.report.p50_dock_out_tick);
    assert!(run1.report.steps_per_100_meals > 0.0);
    assert!(run1.report.critical_path.makespan_s > 7_500.0);
    assert!(run1.report.critical_path.makespan_lo_s <= run1.report.critical_path.makespan_s);
    assert!(run1.report.critical_path.makespan_hi_s >= run1.report.critical_path.makespan_s);
    assert_eq!(
        run1.report.ergonomics.evidence_color,
        ERGONOMIC_EVIDENCE_COLOR
    );
    assert_eq!(run1.report.ergonomics.disclaimer, ERGONOMIC_NO_CLAIM);
    assert!(run1.report.broad_phase_pruned_pairs > 0);
    assert_eq!(
        run1.report.station_occupancy.len(),
        congested_layout.fixtures.len()
    );

    // Coupled door-open thermal penalty increases under corridor congestion!
    assert!(
        run1.report.total_aisle_yield_s > base_out.report.total_aisle_yield_s,
        "congested MRKT yield ({:.2}s) should exceed uncongested baseline ({:.2}s)",
        run1.report.total_aisle_yield_s,
        base_out.report.total_aisle_yield_s
    );
    assert!(
        run1.report.total_infiltration_btu > base_out.report.total_infiltration_btu,
        "congested MRKT door infiltration ({:.1} BTU) should exceed uncongested baseline ({:.1} BTU)",
        run1.report.total_infiltration_btu,
        base_out.report.total_infiltration_btu
    );

    // Bit-identical canonical `fldt.catering.sim_replay.v1` JSON & SHA-256 across 2 independent runs!
    let art1 = run1
        .replay
        .to_canonical_artifact()
        .expect("canonical replay #1");
    let art2 = run2
        .replay
        .to_canonical_artifact()
        .expect("canonical replay #2");
    assert_eq!(art1.r2_replay_sha256.len(), 64);
    assert_eq!(art1.r2_replay_sha256, art2.r2_replay_sha256);
    assert_eq!(art1.canonical_json, art2.canonical_json);
    assert!(art1.canonical_json.contains(SIM_REPLAY_SCHEMA_ID));

    // Bounded zero-serde parser roundtrips the emitted canonical JSON and verifies Law V-L16 + zero PII!
    let parsed_replay =
        parse_canonical_json(&art1.canonical_json).expect("canonical replay must parse");
    assert_replay_json_clean(&parsed_replay).expect("replay must be Law V-L16 & PII clean");
    assert_eq!(find_pii_or_video_bytes_leak(&art1.canonical_json), None);

    // Pass-P9 structured numeric congestion contour JSON: strictly zero raw SVG/HTML on wire!
    let contour_json = run1
        .congestion_contour
        .to_canonical_json()
        .expect("Pass-P9 contour JSON");
    assert!(contour_json.contains(CONGESTION_CONTOUR_SCHEMA_ID));
    assert_eq!(find_raw_markup_leak(&contour_json), None);
    let parsed_contour = parse_canonical_json(&contour_json).expect("contour JSON must parse");
    assert_replay_json_clean(&parsed_contour).expect("contour JSON must be V-L16 & PII clean");
}

#[test]
fn planted_negatives_refuse_collisions_pii_cycles_and_cancellation() {
    let cfg = SpatialSimConfig::default();

    // 1. Initial collision between cook and static fixture must refuse cleanly.
    let mut colliding = build_tight_aisle_layout("neg-collision-v1", 1.22);
    colliding.cooks[0].start_pos = Vec2::new(2.80, 0.45); // Inside combi-1 solid footprint!
    assert!(matches!(
        run_kitchen_spatial_uncancelled(&colliding, cfg),
        Err(KitchenFlowError::InitialCollision { .. })
    ));

    // 2. Brand names in scenario and fixture ids are allowed (Law V-L16 lifted
    //    by the owner, 2026-11-28).
    let mut branded = build_tight_aisle_layout("vulcan-layout-v1", 1.22);
    branded.fixtures[0].fixture_id = "rational-combi-1".to_string();
    // Every reference to the fixture (its door and the tasks stationed at it)
    // must follow the rename, or the reference checks refuse first.
    for door in &mut branded.doors {
        if door.fixture_id == "combi-1" {
            door.fixture_id = "rational-combi-1".to_string();
        }
    }
    for task in &mut branded.tasks {
        if task.station_fixture_id == "combi-1" {
            task.station_fixture_id = "rational-combi-1".to_string();
        }
    }
    let branded_run = run_kitchen_spatial_uncancelled(&branded, cfg);
    assert!(
        branded_run.is_ok(),
        "brand names must be allowed: {:?}",
        branded_run.err()
    );
    assert_eq!(find_oem_brand_leak("Rational combi, Vulcan range"), None);

    // 3. PII / video bytes identifier must refuse cleanly (CA Labor Code 435).
    let mut pii_leak = build_tight_aisle_layout("neg-pii-v1", 1.22);
    pii_leak.cooks[0].cook_id = "employee_name_john".to_string();
    assert!(matches!(
        run_kitchen_spatial_uncancelled(&pii_leak, cfg),
        Err(KitchenFlowError::PrivacyOrVideoBytesForbidden { .. })
    ));

    // 4. Out-of-bounds door hinge must refuse cleanly.
    let mut bad_door = build_tight_aisle_layout("neg-door-v1", 1.22);
    bad_door.doors[0].geometry.hinge = Vec2::new(99.0, 0.90);
    assert!(matches!(
        run_kitchen_spatial_uncancelled(&bad_door, cfg),
        Err(KitchenFlowError::InvalidSpec { field: "doors", .. })
    ));

    // 5. Cyclic task DAG must refuse cleanly via max-plus analyzer before stepping.
    let mut cyclic = build_tight_aisle_layout("neg-cycle-v1", 1.22);
    cyclic.tasks[0].predecessors = vec![1]; // 0 -> 1 -> 0 cycle!
    assert!(matches!(
        run_kitchen_spatial_uncancelled(&cyclic, cfg),
        Err(KitchenFlowError::Tropical(_))
    ));

    // 6. Cooperative cancellation via CancelGate interrupts immediately.
    let clean = build_tight_aisle_layout("neg-cancel-v1", 1.22);
    let gate = CancelGate::new();
    gate.request();
    assert!(matches!(
        simulate_kitchen_spatial(&clean, cfg, &gate),
        Err(KitchenFlowError::Cancelled)
    ));

    // 7. Tropical DAG standalone check confirms cycle refusal.
    let dag = TropicalTaskDag::new(vec![10.0, 20.0])
        .with_edge(0, 1)
        .with_edge(1, 0);
    assert!(dag.critical_path().is_err());
}

/// Two rows of counters 4 m long with an aisle between them, and the open floor at each end. The place
/// of `south` is at the west end and that of `north` at the east end.
fn aisle_between_two_ends(aisle_m: f64) -> KitchenLayout {
    let middle = 0.9 + 0.5 * aisle_m;
    let counter = |id: &str, y0: f64, place: Vec2| StaticFixture {
        fixture_id: id.to_string(),
        archetype_id: "NSF-WORKTABLE-SS-36X172".to_string(),
        bounds: Obb2D::from_min_max(1.0, y0, 5.0, y0 + 0.9),
        station_kind: StationKind::PrepTable,
        service_point: place,
        service_facing_rad: 0.0,
        capacity: 1,
    };
    let (west, east) = (Vec2::new(0.5, middle), Vec2::new(5.5, middle));
    KitchenLayout {
        scenario_id: "aisle".to_string(),
        room_width_m: 6.0,
        room_depth_m: 1.8 + aisle_m,
        ceiling_height_m: 3.0,
        ambient_temp_k: 297.15,
        ambient_rh: 0.50,
        barometric_pressure_pa: 101_325.0,
        fixtures: vec![counter("south", 0.0, west), counter("north", 0.9 + aisle_m, east)],
        doors: Vec::new(),
        cooks: vec![
            CookSpec::standard("walks-east", "prep", west, 0.0),
            CookSpec::standard("walks-west", "prep", east, 0.0),
        ],
        racks: Vec::new(),
        tasks: vec![job("east", 0, "north", 5.0), job("west", 1, "south", 5.0)],
    }
}

fn job(id: &str, cook: usize, station: &str, takes_s: f64) -> KitchenTaskNode {
    KitchenTaskNode {
        task_id: id.to_string(),
        dish_id: "dish".to_string(),
        assigned_cook: cook,
        station_fixture_id: station.to_string(),
        door_id: None,
        door_open_fraction: 0.0,
        rack_id: None,
        carrying_mass_kg: 0.0,
        work_height_m: 0.92,
        process_duration_s: takes_s,
        unattended_s: 0.0,
        release_time_s: 0.0,
        predecessors: Vec::new(),
        priority: 1,
        is_dock_out: false,
        meals_served: 0,
    }
}

fn for_seconds(max_duration_s: f64) -> SpatialSimConfig {
    SpatialSimConfig {
        dt_s: 0.25,
        max_duration_s,
        replay_sample_interval_s: 1.0,
        heatmap_cell_size_m: 0.50,
        nav_grid_cell_m: 0.10,
    }
}

/// Two people who meet in an aisle turn side-on and pass where two bodies fit between the counters.
#[test]
fn two_people_pass_in_a_narrow_aisle_but_not_in_one_too_narrow() {
    for (aisle_m, both_arrive) in [(1.2, true), (0.9, true), (0.7, false)] {
        let out =
            run_kitchen_spatial_uncancelled(&aisle_between_two_ends(aisle_m), for_seconds(60.0))
                .unwrap();
        let report = &out.report;
        println!(
            "{aisle_m} m: {} of 2 arrive, {:.2} s in each other's way, {:?}",
            report.completed_tasks, report.total_aisle_yield_s, report.task_metrics
        );
        assert_eq!(report.completed_tasks == 2, both_arrive, "{aisle_m}");
        assert!(report.max_penetration_mm < 1e-6, "{aisle_m}");
        if both_arrive {
            // 5 m at 1.35 m/s are 3.7 s and the work 5 s; what passing costs is on top.
            for task in &report.task_metrics {
                assert!((8.5..14.0).contains(&task.finish_s), "{aisle_m} {task:?}");
            }
        }
    }
}

/// Whoever waits for a door does not stand where it swings: the two would hold each other up for ever.
#[test]
fn the_next_in_line_leaves_the_doorway() {
    let mut layout = build_tight_aisle_layout("doorway", 1.2192);
    layout.racks.clear();
    layout.cooks[1].start_pos = Vec2::new(2.80, 1.45);
    let open = |id: &str, cook: usize| KitchenTaskNode {
        door_id: Some("combi-1-door".to_string()),
        door_open_fraction: 1.0,
        ..job(id, cook, "combi-1", 10.0)
    };
    layout.tasks = vec![open("first", 0), open("second", 1)];
    let out = run_kitchen_spatial_uncancelled(&layout, for_seconds(120.0)).unwrap();
    println!("{:?}", out.report.task_metrics);
    assert_eq!(out.report.completed_tasks, 2);
    assert!(out.report.simulated_duration_s < 40.0);
}

/// A pot boils on its own: the next job at it waits, and its cook does something else meanwhile.
#[test]
fn work_that_goes_on_unattended_frees_the_cook() {
    let mut layout = aisle_between_two_ends(1.2);
    layout.cooks.truncate(1);
    layout.tasks = vec![
        KitchenTaskNode {
            unattended_s: 100.0,
            ..job("put on", 0, "south", 10.0)
        },
        job("cut", 0, "north", 20.0),
        KitchenTaskNode {
            predecessors: vec![0],
            ..job("take off", 0, "south", 5.0)
        },
    ];
    let out = run_kitchen_spatial_uncancelled(&layout, for_seconds(300.0)).unwrap();
    let times = &out.report.task_metrics;
    println!("{times:?}");
    assert_eq!(out.report.completed_tasks, 3);
    assert!((times[1].start_s - times[0].finish_s).abs() < 1.0);
    assert!(times[1].finish_s < 40.0);
    assert!((110.0..115.0).contains(&times[2].start_s));
}

#[test]
fn a_place_nobody_can_walk_to_is_refused() {
    let refused =
        run_kitchen_spatial_uncancelled(&aisle_between_two_ends(0.40), for_seconds(60.0));
    let Err(KitchenFlowError::InvalidSpec { detail, .. }) = refused else {
        panic!("a 0.40 m aisle was accepted");
    };
    assert!(
        detail.contains("walks-east cannot walk to north") && detail.contains("0.48 m"),
        "{detail}"
    );
}
