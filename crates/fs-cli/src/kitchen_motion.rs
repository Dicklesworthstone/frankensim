//! `frankensim [--json] kitchen-motion run <request.json> <out_dir>` (`KM10.6`).
//!
//! Orchestrates L6 articulated commercial kitchen staff whole-body IK, two-handed
//! culinary manipulation, bidirectional physics coupling, and zero-collision
//! locomotion ([`fs_mbd::kitchen_human`]) with:
//! - Direct cross-verification of pure-Rust BLAKE3 digest parity against
//!   [`fs_blake3::hash_bytes`],
//! - Validated [`fs_evidence::Color::Estimated`] ergonomic torque tagging
//!   (non-waivable `PreOperationalDesignScreen/NoClinicalOrOshaCertification`),
//! - Optional `KM4.2` [`fs_airflow::opening::solve_gosney_olama_infiltration`]
//!   reconciliation on realized human-operated `door_u(t)` trajectories,
//! - Law V-L16 OEM denylist & zero-PII verification via
//!   [`fs_mbd::kitchen_flow::parse_canonical_json`] and
//!   [`fs_mbd::kitchen_flow::assert_replay_json_clean`] (JSON-boolean safe,
//!   linear-time AST audit),
//! - Deterministic byte-free `fldt.catering.sim_replay.v2` canonical JSON artifact emission.

#![forbid(unsafe_code)]

use std::cell::RefCell;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Read as _;
use std::path::Path;

use fs_airflow::opening::{DoorwaySpec, MoistAirState, solve_gosney_olama_infiltration};
use fs_blake3::hash_bytes;
use fs_evidence::{Color, validate_color_payload};
use fs_exec::CancelGate;
use fs_mbd::Vec3;
use fs_mbd::kitchen_flow::geometry::{DoorGeometry, DoorKind, Obb2D, Vec2};
use fs_mbd::kitchen_flow::{
    StationKind, assert_replay_json_clean, find_pii_or_video_bytes_leak, parse_canonical_json,
};
use fs_mbd::kitchen_human::{
    AnthropometricPreset, ERGONOMIC_ESTIMATOR_DISPERSION, ERGONOMIC_ESTIMATOR_ID,
    ERGONOMIC_EVIDENCE_COLOR, ERGONOMIC_NO_CLAIM, HumanDoorSpec, HumanFixtureHull, HumanSimConfig,
    HumanSimScene, HumanSpeedRackSpec, KitchenHumanError, KitchenHumanOutcome,
    MIN_FRYER_FOREARM_CLEARANCE_M, ScheduledStaffAction, StaffActionPrimitive, StaffMemberSpec,
    ThermalKeepOutZone, simulate_kitchen_human,
};

use crate::json_read::JsonValue;
use crate::{
    CommandOutput, Diagnostic, MAX_PROJECT_BYTES, OutputMode, RESULT_SCHEMA, escape_text, exit,
    push_json_string, refusal,
};

const MOTION_USAGE: &str = "frankensim [--json] kitchen-motion run <request.json> <output-dir>";

/// Dispatch `frankensim kitchen-motion ...` subcommands.
#[must_use]
pub fn run(args: &[OsString], json: bool) -> CommandOutput {
    let mode = if json {
        OutputMode::Json
    } else {
        OutputMode::Text
    };
    let utf8_args: Result<Vec<String>, _> =
        args.iter().map(|arg| arg.clone().into_string()).collect();
    let Ok(argv) = utf8_args else {
        let diag = Diagnostic::new(
            "kitchen-motion",
            "cli-argument-encoding",
            "kitchen-motion command arguments must be valid UTF-8",
            MOTION_USAGE,
        );
        return refusal(mode, exit::USAGE, &diag, None);
    };

    if argv.is_empty()
        || argv
            .iter()
            .any(|a| a == "--help" || a == "-h" || a == "help")
    {
        let help_text = format!(
            "Usage:\n  {MOTION_USAGE}\n\nRuns deterministic whole-body IK, two-handed culinary manipulation, and zero-collision staff locomotion, emitting byte-free fldt.catering.sim_replay.v2 canonical JSON with BLAKE3 + SHA-256 digests.\n"
        );
        return CommandOutput {
            exit_code: if argv.is_empty() {
                exit::USAGE
            } else {
                exit::SUCCESS
            },
            stdout: help_text,
            stderr: String::new(),
        };
    }

    match argv.as_slice() {
        [sub, req_path, out_dir] if sub == "run" => {
            run_from_paths(Path::new(req_path), Path::new(out_dir), mode)
        }
        _ => {
            let diag = Diagnostic::new(
                "kitchen-motion",
                "cli-kitchen-motion-usage",
                "arguments do not match `kitchen-motion run <request.json> <output-dir>`",
                MOTION_USAGE,
            );
            refusal(mode, exit::USAGE, &diag, None)
        }
    }
}

/// Cross-verify that the `fs-mbd::kitchen_human` sealed BLAKE3 digest matches workspace `fs-blake3`
/// bit-for-bit, and integrate `KM4.2` Gosney–Olama infiltration on human-operated `door_u(t)`.
pub fn verify_motion_outcome_cross_crate(
    scene: &HumanSimScene,
    outcome: &KitchenHumanOutcome,
    dt_s: f64,
) -> Result<(String, f64), String> {
    let ws_blake3 = hash_bytes(outcome.artifact_v2.canonical_json.as_bytes()).to_hex();
    if ws_blake3 != outcome.artifact_v2.sealed_blake3_hex {
        return Err(format!(
            "BLAKE3 cross-crate mismatch: fs-blake3={ws_blake3}, kitchen_human={}",
            outcome.artifact_v2.sealed_blake3_hex
        ));
    }
    let parsed_replay = parse_canonical_json(&outcome.artifact_v2.canonical_json)
        .map_err(|e| format!("v2 replay canonical JSON parse failed: {e}"))?;
    assert_replay_json_clean(&parsed_replay)
        .map_err(|e| format!("Law V-L16 / zero-PII refusal on v2 replay: {e}"))?;

    let color = Color::Estimated {
        estimator: ERGONOMIC_ESTIMATOR_ID.to_string(),
        dispersion: ERGONOMIC_ESTIMATOR_DISPERSION,
    };
    validate_color_payload(&color)
        .map_err(|e| format!("ergonomic Color::Estimated validation failed: {e}"))?;

    // Cross-couple realized `door_u(t)` signals directly to `KM4.2` `solve_gosney_olama_infiltration`
    let ambient = MoistAirState::new(298.15, 0.50);
    let enclosure = MoistAirState::new(275.15, 0.85);
    let mut total_infiltration_j = 0.0_f64;
    for sample in &outcome.physics_signals.door_u {
        if sample.value <= 0.0 {
            continue;
        }
        if let Some(door_spec) = scene.doors.iter().find(|d| d.door_id == sample.fixture_id) {
            let doorway = DoorwaySpec::gosney_olama(
                door_spec.geometry.leaf_width_m,
                door_spec.geometry.opening_height_m,
            )
            .with_open_fraction(sample.value);
            let sol =
                solve_gosney_olama_infiltration(doorway, ambient, enclosure).map_err(|e| {
                    format!(
                        "KM4.2 doorway coupling failed on {}: {e}",
                        sample.fixture_id
                    )
                })?;
            total_infiltration_j +=
                (sol.total_infiltration_power_w.abs() + sol.frost_fusion_power_w) * dt_s;
        }
    }

    Ok((ws_blake3, total_infiltration_j))
}

fn read_bounded_utf8(path: &Path) -> Result<String, String> {
    let file = File::open(path).map_err(|e| format!("cannot open `{}`: {e}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(MAX_PROJECT_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("cannot read `{}`: {e}", path.display()))?;
    if bytes.len() as u64 > MAX_PROJECT_BYTES {
        return Err(format!(
            "`{}` exceeds the {MAX_PROJECT_BYTES}-byte CLI input cap",
            path.display()
        ));
    }
    String::from_utf8(bytes).map_err(|e| format!("`{}` is not valid UTF-8: {e}", path.display()))
}

/// One object of the request and the names asked of it so far. A name nobody asks for is refused:
/// a misspelt optional one would otherwise take its default, or leave a door out, without a word.
struct Fields<'a> {
    value: &'a JsonValue,
    at: String,
    asked: RefCell<Vec<&'static str>>,
}

impl<'a> Fields<'a> {
    fn new(value: &'a JsonValue, at: String) -> Result<Self, String> {
        if value.as_object().is_none() {
            return Err(format!("{at} must be an object"));
        }
        Ok(Self {
            value,
            at,
            asked: RefCell::new(Vec::new()),
        })
    }

    fn get(&self, key: &'static str) -> Option<&'a JsonValue> {
        self.asked.borrow_mut().push(key);
        self.value.get(key)
    }

    /// The objects of the array `key` (absent: none).
    fn list(&self, key: &'static str) -> Result<Vec<Fields<'a>>, String> {
        let Some(value) = self.get(key) else {
            return Ok(Vec::new());
        };
        let items = value
            .as_array()
            .ok_or_else(|| format!("`{key}` must be an array"))?;
        let at = |i: usize| match self.at.as_str() {
            "request" => format!("{key}[{i}]"),
            inside => format!("{inside}.{key}[{i}]"),
        };
        let items = items.iter().enumerate();
        items.map(|(i, v)| Fields::new(v, at(i))).collect()
    }

    /// Call after the last read.
    fn finish(self) -> Result<(), String> {
        let asked = self.asked.into_inner();
        let mut names = self.value.as_object().unwrap_or_default().iter();
        match names.find(|(name, _)| !asked.contains(&name.as_str())) {
            None => Ok(()),
            Some((name, _)) => Err(format!(
                "{} has a field {name:?} that is not used here; the fields are {}",
                self.at,
                asked.join(", ")
            )),
        }
    }
}

fn req_str<'a>(val: &Fields<'a>, key: &'static str) -> Result<&'a str, String> {
    val.get(key)
        .and_then(JsonValue::as_str)
        .ok_or_else(|| format!("missing or non-string field `{key}`"))
}

fn req_f64(val: &Fields, key: &'static str) -> Result<f64, String> {
    val.get(key)
        .and_then(JsonValue::as_f64)
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("missing or non-finite numeric field `{key}`"))
        .and_then(|number| signed_right(key, number))
}

/// An angle, a turning direction, a cutting ratio or a place in the room may lie below zero; a size, a mass, a time
/// or a rate may not.
fn signed_right(key: &str, number: f64) -> Result<f64, String> {
    let signed = ["_rad", "_sign", "_xi", "_z_m", "_min_m", "_max_m"];
    if number < 0.0 && !signed.iter().any(|end| key.ends_with(end)) {
        return Err(format!("`{key}` must not be negative, got {number}"));
    }
    Ok(number)
}

/// The number under `key`, or `default` where the name is absent; a value that is no number is refused.
fn opt_f64(val: &Fields, key: &'static str, default: f64) -> Result<f64, String> {
    match val.get(key) {
        None => Ok(default),
        Some(value) => value
            .as_f64()
            .filter(|x| x.is_finite())
            .ok_or_else(|| format!("`{key}` must be a finite number"))
            .and_then(|number| signed_right(key, number)),
    }
}

fn opt_bool(val: &Fields, key: &'static str, default: bool) -> Result<bool, String> {
    match val.get(key) {
        None => Ok(default),
        Some(JsonValue::Bool(b)) => Ok(*b),
        Some(_) => Err(format!("non-boolean field `{key}`")),
    }
}

fn opt_pan_count(val: &Fields) -> Result<u32, String> {
    match val.get("pan_count") {
        None => Ok(12),
        Some(v) => {
            let n = v
                .as_f64()
                .filter(|x| x.is_finite())
                .ok_or_else(|| "non-finite numeric field `pan_count`".to_string())?;
            let rounded = n.round();
            if !(0.0..=f64::from(u16::MAX)).contains(&rounded) || (n - rounded).abs() > 1.0e-9 {
                return Err(format!(
                    "`pan_count` must be an integer in 0..={}, got {n}",
                    u16::MAX
                ));
            }
            Ok(rounded as u32)
        }
    }
}

fn parse_station_kind(val: &Fields) -> Result<StationKind, String> {
    let Some(raw) = val.get("station_kind") else {
        return Ok(StationKind::PrepTable);
    };
    let kind = raw
        .as_str()
        .ok_or_else(|| "non-string field `station_kind`".to_string())?;
    match kind {
        "walk_in" => Ok(StationKind::WalkIn),
        "combi_oven" => Ok(StationKind::CombiOven),
        "oven" => Ok(StationKind::Oven),
        "range_line" => Ok(StationKind::RangeLine),
        "prep_table" => Ok(StationKind::PrepTable),
        "reach_in" => Ok(StationKind::ReachIn),
        "dock_out" => Ok(StationKind::DockOut),
        "warewash" => Ok(StationKind::Warewash),
        other => Err(format!("unknown fixture station_kind `{other}`")),
    }
}

fn parse_door_kind(val: &Fields) -> Result<DoorKind, String> {
    let Some(raw) = val.get("kind") else {
        return Ok(DoorKind::CombiDoor);
    };
    let kind = raw
        .as_str()
        .ok_or_else(|| "non-string field `kind`".to_string())?;
    match kind {
        "oven_door" => Ok(DoorKind::OvenDoor),
        "combi_door" => Ok(DoorKind::CombiDoor),
        "walk_in_door" => Ok(DoorKind::WalkInDoor),
        "reach_in_door" => Ok(DoorKind::ReachInDoor),
        other => Err(format!("unknown door kind `{other}`")),
    }
}

fn parse_vec2(val: &Fields, key: &'static str) -> Result<Vec2, String> {
    let arr = val
        .get(key)
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("missing array `{key}`"))?;
    if arr.len() != 2 {
        return Err(format!("`{key}` must be a 2-element [x, y] array"));
    }
    let x = arr[0]
        .as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("`{key}[0]` not finite numeric"))?;
    let y = arr[1]
        .as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("`{key}[1]` not finite numeric"))?;
    Ok(Vec2::new(x, y))
}

fn parse_vec3(val: &Fields, key: &'static str) -> Result<Vec3, String> {
    let arr = val
        .get(key)
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("missing array `{key}`"))?;
    if arr.len() != 3 {
        return Err(format!("`{key}` must be a 3-element [x, y, z] array"));
    }
    let x = arr[0]
        .as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("`{key}[0]` not finite numeric"))?;
    let y = arr[1]
        .as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("`{key}[1]` not finite numeric"))?;
    let z = arr[2]
        .as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("`{key}[2]` not finite numeric"))?;
    Ok(Vec3::new(x, y, z))
}

fn parse_action(action: Fields) -> Result<ScheduledStaffAction, String> {
    let val = &action;
    let duration_s = req_f64(val, "duration_s")?;
    let kind = req_str(val, "kind")?;
    let primitive = match kind {
        "walk_to" => StaffActionPrimitive::WalkTo {
            target_xy: parse_vec2(val, "target_xy")?,
            target_yaw_rad: opt_f64(val, "target_yaw_rad", 0.0)?,
        },
        "open_close_door" => StaffActionPrimitive::OpenCloseDoor {
            door_id: req_str(val, "door_id")?.to_string(),
            target_u: req_f64(val, "target_u")?,
        },
        "stir_and_toss_vessel" => StaffActionPrimitive::StirAndTossVessel {
            fixture_id: req_str(val, "fixture_id")?.to_string(),
            vessel_id: req_str(val, "vessel_id")?.to_string(),
            pan_center_xyz: parse_vec3(val, "pan_center_xyz")?,
            handle_xyz: parse_vec3(val, "handle_xyz")?,
            stir_radius_m: opt_f64(val, "stir_radius_m", 0.08)?,
            stir_rpm: req_f64(val, "stir_rpm")?,
            toss_amplitude_m: opt_f64(val, "toss_amplitude_m", 0.015)?,
        },
        "pour_liquid" => StaffActionPrimitive::PourLiquid {
            source_vessel: req_str(val, "source_vessel")?.to_string(),
            target_vessel: req_str(val, "target_vessel")?.to_string(),
            target_pan_xyz: parse_vec3(val, "target_pan_xyz")?,
            steady_handle_xyz: parse_vec3(val, "steady_handle_xyz")?,
            pour_height_m: opt_f64(val, "pour_height_m", 0.18)?,
            volume_ml: opt_f64(val, "volume_ml", 100.0)?,
            pour_u: req_f64(val, "pour_u")?,
        },
        "lower_lift_fry_basket" => StaffActionPrimitive::LowerLiftFryBasket {
            fryer_id: req_str(val, "fryer_id")?.to_string(),
            handle_xy: parse_vec2(val, "handle_xy")?,
            start_basket_z_m: req_f64(val, "start_basket_z_m")?,
            target_basket_z_m: req_f64(val, "target_basket_z_m")?,
        },
        "knife_slice_and_chop" => StaffActionPrimitive::KnifeSliceAndChop {
            station_id: req_str(val, "station_id")?.to_string(),
            board_center_xyz: parse_vec3(val, "board_center_xyz")?,
            cut_line_dir_xy: parse_vec2(val, "cut_line_dir_xy")?,
            slice_push_ratio_xi: req_f64(val, "slice_push_ratio_xi")?,
            stroke_hz: opt_f64(val, "stroke_hz", 2.0)?,
            food_width_m: opt_f64(val, "food_width_m", 0.08)?,
        },
        "operate_slicer_grater_processor" => StaffActionPrimitive::OperateSlicerGraterProcessor {
            fixture_id: req_str(val, "fixture_id")?.to_string(),
            carriage_center_xyz: parse_vec3(val, "carriage_center_xyz")?,
            carriage_stroke_m: opt_f64(val, "carriage_stroke_m", 0.20)?,
            carriage_speed_m_s: opt_f64(val, "carriage_speed_m_s", 0.30)?,
            slice_xi: req_f64(val, "slice_xi")?,
        },
        "heavy_dual_hand_carry" => StaffActionPrimitive::HeavyDualHandCarry {
            vessel_id: req_str(val, "vessel_id")?.to_string(),
            load_mass_kg: req_f64(val, "load_mass_kg")?,
            target_xy: parse_vec2(val, "target_xy")?,
            target_yaw_rad: opt_f64(val, "target_yaw_rad", 0.0)?,
            handle_span_m: opt_f64(val, "handle_span_m", 0.34)?,
        },
        "push_steer_speed_rack" => StaffActionPrimitive::PushSteerSpeedRack {
            rack_id: req_str(val, "rack_id")?.to_string(),
            target_xy: parse_vec2(val, "target_xy")?,
            target_yaw_rad: opt_f64(val, "target_yaw_rad", 0.0)?,
            load_mass_kg: opt_f64(val, "load_mass_kg", 45.0)?,
        },
        "lean_work_over_appliance" => StaffActionPrimitive::LeanWorkOverAppliance {
            fixture_id: req_str(val, "fixture_id")?.to_string(),
            target_xyz: parse_vec3(val, "target_xyz")?,
            utensil_mass_kg: opt_f64(val, "utensil_mass_kg", 0.8)?,
        },
        other => return Err(format!("unknown staff action kind `{other}`")),
    };
    action.finish()?;
    Ok(ScheduledStaffAction {
        duration_s,
        primitive,
    })
}

fn parse_request(raw: &str) -> Result<(HumanSimScene, HumanSimConfig), String> {
    let root = JsonValue::parse(raw).map_err(|e| format!("invalid JSON request: {e}"))?;
    let root = Fields::new(&root, "request".to_string())?;
    let archetype_id = req_str(&root, "archetype_id")?.to_string();
    let room_width_m = req_f64(&root, "room_width_m")?;
    let room_depth_m = req_f64(&root, "room_depth_m")?;
    let dt_s = opt_f64(&root, "dt_s", 0.05)?;
    let max_duration_s = opt_f64(&root, "max_duration_s", 20.0)?;

    let mut fixtures = Vec::new();
    for item in root.list("fixtures")? {
        let fx = &item;
        let fixture_id = req_str(fx, "fixture_id")?.to_string();
        let x_min = req_f64(fx, "x_min_m")?;
        let y_min = req_f64(fx, "y_min_m")?;
        let x_max = req_f64(fx, "x_max_m")?;
        let y_max = req_f64(fx, "y_max_m")?;
        if x_max <= x_min || y_max <= y_min {
            return Err(format!(
                "fixture `{fixture_id}` has non-positive footprint bounds"
            ));
        }
        fixtures.push(HumanFixtureHull {
            fixture_id,
            archetype_id: req_str(fx, "archetype_id")?.to_string(),
            station_kind: parse_station_kind(fx)?,
            footprint: Obb2D::from_min_max(x_min, y_min, x_max, y_max),
            height_m: opt_f64(fx, "height_m", 0.914)?,
        });
        item.finish()?;
    }

    let mut doors = Vec::new();
    for item in root.list("doors")? {
        let d = &item;
        doors.push(HumanDoorSpec {
            kind: parse_door_kind(d)?,
            door_id: req_str(d, "door_id")?.to_string(),
            geometry: DoorGeometry {
                hinge: parse_vec2(d, "hinge_xy")?,
                leaf_width_m: req_f64(d, "leaf_width_m")?,
                leaf_thickness_m: opt_f64(d, "leaf_thickness_m", 0.045)?,
                opening_height_m: opt_f64(d, "opening_height_m", 1.0)?,
                closed_angle_rad: opt_f64(d, "closed_angle_rad", 0.0)?,
                swing_sign: opt_f64(d, "swing_sign", 1.0)?,
                max_swing_rad: opt_f64(d, "max_swing_rad", 1.57)?,
                sliding: opt_bool(d, "sliding", false)?,
            },
            initial_u: opt_f64(d, "initial_u", 0.0)?,
            handle_z_m: opt_f64(d, "handle_z_m", 1.15)?,
            z_min_m: opt_f64(d, "z_min_m", 0.25)?,
            z_max_m: opt_f64(d, "z_max_m", 1.85)?,
        });
        item.finish()?;
    }

    let mut racks = Vec::new();
    for item in root.list("racks")? {
        let r = &item;
        racks.push(HumanSpeedRackSpec {
            rack_id: req_str(r, "rack_id")?.to_string(),
            initial_center: parse_vec2(r, "initial_center")?,
            initial_theta_rad: opt_f64(r, "initial_theta_rad", 0.0)?,
            min_turn_radius_m: opt_f64(r, "min_turn_radius_m", 0.55)?,
            height_m: opt_f64(r, "height_m", 1.78)?,
            pan_count: opt_pan_count(r)?,
        });
        item.finish()?;
    }

    let mut thermal_keep_outs = Vec::new();
    for item in root.list("thermal_keep_outs")? {
        let tz = &item;
        thermal_keep_outs.push(ThermalKeepOutZone {
            zone_id: req_str(tz, "zone_id")?.to_string(),
            center: parse_vec2(tz, "center_xy")?,
            radius_m: req_f64(tz, "radius_m")?,
            z_min_m: req_f64(tz, "z_min_m")?,
            z_max_m: req_f64(tz, "z_max_m")?,
            keep_out_m: opt_f64(tz, "keep_out_m", MIN_FRYER_FOREARM_CLEARANCE_M)?,
        });
        item.finish()?;
    }

    if root.value.get("staff").is_none() {
        return Err("missing `staff` array".to_string());
    }
    let mut staff = Vec::new();
    for item in root.list("staff")? {
        let s = &item;
        let preset_str = s
            .get("percentile")
            .map_or(Some("p50"), JsonValue::as_str)
            .ok_or_else(|| "non-string field `percentile`".to_string())?;
        let preset = AnthropometricPreset::from_wire(preset_str)
            .ok_or_else(|| format!("unknown percentile `{preset_str}`"))?;
        let actions = s
            .list("actions")?
            .into_iter()
            .map(parse_action)
            .collect::<Result<_, _>>()?;
        staff.push(StaffMemberSpec {
            actor_id: req_str(s, "actor_id")?.to_string(),
            preset,
            start_xy: parse_vec2(s, "start_xy")?,
            start_yaw_rad: opt_f64(s, "start_yaw_rad", 0.0)?,
            max_walk_speed_m_s: opt_f64(s, "max_walk_speed_m_s", 1.1)?,
            actions,
        });
        item.finish()?;
    }
    root.finish()?;

    Ok((
        HumanSimScene {
            archetype_id,
            room_width_m,
            room_depth_m,
            fixtures,
            doors,
            racks,
            thermal_keep_outs,
            staff,
        },
        HumanSimConfig {
            dt_s,
            max_duration_s,
        },
    ))
}

fn run_from_paths(req_path: &Path, out_dir: &Path, mode: OutputMode) -> CommandOutput {
    let subject = req_path.display().to_string();
    let raw = match read_bounded_utf8(req_path) {
        Ok(text) => text,
        Err(msg) => {
            let diag = Diagnostic::new(
                "kitchen-motion",
                "cli-kitchen-motion-read",
                msg,
                MOTION_USAGE,
            )
            .with_subject(subject.clone());
            return refusal(
                mode,
                exit::INPUT,
                &diag,
                Some(("kitchen-motion", "refused", &subject, None, 1)),
            );
        }
    };

    if let Some(tok) = find_pii_or_video_bytes_leak(&raw) {
        let diag = Diagnostic::new(
            "kitchen-motion",
            "cli-kitchen-motion-pii-or-bytes-refused",
            format!("forbidden PII or video-byte marker `{tok}` detected in request"),
            "remove employee names, biometric fields, and raw image/video payloads",
        )
        .with_subject(subject.clone());
        return refusal(
            mode,
            exit::REFUSED,
            &diag,
            Some(("kitchen-motion", "refused", &subject, None, 1)),
        );
    }

    if let Ok(dom) = parse_canonical_json(&raw)
        && let Err(err) = assert_replay_json_clean(&dom)
    {
        let diag = Diagnostic::new(
            "kitchen-motion",
            "cli-kitchen-motion-law-v-l16-oem-leak",
            err.to_string(),
            "replace OEM brand names with generic ^(NSF|ARCH)-[A-Z0-9-]+$ identifiers",
        )
        .with_subject(subject.clone());
        return refusal(
            mode,
            exit::REFUSED,
            &diag,
            Some(("kitchen-motion", "refused", &subject, None, 1)),
        );
    }

    let (scene, config) = match parse_request(&raw) {
        Ok(parsed) => parsed,
        Err(msg) => {
            let diag = Diagnostic::new(
                "kitchen-motion",
                "cli-kitchen-motion-parse",
                msg,
                MOTION_USAGE,
            )
            .with_subject(subject.clone());
            return refusal(
                mode,
                exit::INPUT,
                &diag,
                Some(("kitchen-motion", "refused", &subject, None, 1)),
            );
        }
    };

    let gate = CancelGate::new_clock_free();
    let outcome = match simulate_kitchen_human(&scene, &config, Some(&gate)) {
        Ok(out) => out,
        Err(KitchenHumanError::Cancelled) => {
            let diag = Diagnostic::new(
                "kitchen-motion",
                "cli-kitchen-motion-cancelled",
                "kitchen human simulation cancelled",
                "re-run without requesting cancellation",
            )
            .with_subject(subject.clone());
            return refusal(
                mode,
                exit::CANCELLED,
                &diag,
                Some(("kitchen-motion", "cancelled", &subject, None, 1)),
            );
        }
        Err(err) => {
            let diag = Diagnostic::new(
                "kitchen-motion",
                "cli-kitchen-motion-refused",
                err.to_string(),
                "resolve collision, ROM, Law V-L16 OEM, or zero-PII constraint and re-run",
            )
            .with_subject(subject.clone());
            return refusal(
                mode,
                exit::REFUSED,
                &diag,
                Some(("kitchen-motion", "refused", &subject, None, 1)),
            );
        }
    };

    let (ws_blake3, door_infil_j) =
        match verify_motion_outcome_cross_crate(&scene, &outcome, config.dt_s) {
            Ok(v) => v,
            Err(msg) => {
                let diag = Diagnostic::new(
                    "kitchen-motion",
                    "cli-kitchen-motion-verify",
                    msg,
                    "check BLAKE3 parity, KM4.2 doorway state, or Law V-L16 compliance",
                )
                .with_subject(subject.clone());
                return refusal(
                    mode,
                    exit::REFUSED,
                    &diag,
                    Some(("kitchen-motion", "refused", &subject, None, 1)),
                );
            }
        };

    if let Err(err) = fs::create_dir_all(out_dir) {
        let diag = Diagnostic::new(
            "kitchen-motion",
            "cli-kitchen-motion-mkdir",
            format!("cannot create `{}`: {err}", out_dir.display()),
            MOTION_USAGE,
        )
        .with_subject(subject.clone());
        return refusal(
            mode,
            exit::INPUT,
            &diag,
            Some(("kitchen-motion", "refused", &subject, None, 1)),
        );
    }

    let replay_path = out_dir.join("sim_replay.v2.json");
    if let Err(err) = fs::write(&replay_path, outcome.artifact_v2.canonical_json.as_bytes()) {
        let diag = Diagnostic::new(
            "kitchen-motion",
            "cli-kitchen-motion-write",
            format!("cannot write `{}`: {err}", replay_path.display()),
            MOTION_USAGE,
        )
        .with_subject(subject.clone());
        return refusal(
            mode,
            exit::INPUT,
            &diag,
            Some(("kitchen-motion", "refused", &subject, None, 1)),
        );
    }

    let audit = &outcome.replay_v2.collision_audit;
    let stdout = match mode {
        OutputMode::Json => {
            let mut s = String::new();
            s.push('{');
            s.push_str("\"schema\":");
            push_json_string(&mut s, RESULT_SCHEMA);
            s.push_str(",\"command\":\"kitchen-motion\",\"status\":\"ok\",\"replay_path\":");
            push_json_string(&mut s, &replay_path.display().to_string());
            s.push_str(",\"replay_blake3_hex\":");
            push_json_string(&mut s, &outcome.artifact_v2.replay_blake3_hex);
            s.push_str(",\"sealed_blake3_hex\":");
            push_json_string(&mut s, &ws_blake3);
            s.push_str(",\"r2_replay_sha256\":");
            push_json_string(&mut s, &outcome.artifact_v2.r2_replay_sha256);
            let _ = write!(
                s,
                ",\"total_ticks\":{},\"max_penetration_mm\":{:.4},\"rom_violation_count\":{},\"max_foot_skate_mm\":{:.4},\"door_infiltration_j\":{:.3},\"ergonomic_color\":",
                outcome.total_ticks,
                audit.max_penetration_mm,
                audit.rom_violation_count,
                audit.max_foot_skate_mm,
                door_infil_j,
            );
            push_json_string(&mut s, ERGONOMIC_EVIDENCE_COLOR);
            s.push_str(",\"ergonomic_no_claim\":");
            push_json_string(&mut s, ERGONOMIC_NO_CLAIM);
            s.push('}');
            s.push('\n');
            s
        }
        OutputMode::Text => format!(
            "kitchen-motion ok: ticks={} max_penetration_mm={:.4} rom_violations={} max_foot_skate_mm={:.4} ergonomic_color={ERGONOMIC_EVIDENCE_COLOR} ergonomic_no_claim={ERGONOMIC_NO_CLAIM} blake3={} replay={}\n",
            outcome.total_ticks,
            audit.max_penetration_mm,
            audit.rom_violation_count,
            audit.max_foot_skate_mm,
            escape_text(&ws_blake3),
            escape_text(&replay_path.display().to_string()),
        ),
    };

    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RACK: &str = include_str!("../tests/kitchen_motion/speed_rack.json");

    /// The 200 kg rack used to be pushed as one of 45 kg, and a door under another name was not there.
    #[test]
    fn a_name_or_a_value_that_cannot_be_read_is_refused() {
        parse_request(RACK).expect("the shipped request is read");
        for (right, wrong, said) in [
            (
                "\"load_mass_kg\"",
                "\"load_kg\"",
                "staff[0].actions[0] has a field \"load_kg\"",
            ),
            (
                "\"load_mass_kg\":",
                "\"load_mass_kg\": \"200 kg\", \"was\":",
                "`load_mass_kg` must be a finite number",
            ),
            (
                "\"load_mass_kg\": ",
                "\"load_mass_kg\": -",
                "`load_mass_kg` must not be negative, got -68",
            ),
            (
                "\"kind\"",
                "\"stir_rpm\": 90, \"kind\"",
                "staff[0].actions[0] has a field \"stir_rpm\"",
            ),
            (
                "\"start_yaw_rad\"",
                "\"yaw_rad\"",
                "staff[0] has a field \"yaw_rad\"",
            ),
            (
                "\"percentile\": \"p95\"",
                "\"percentile\": 95",
                "`percentile`",
            ),
            ("\"pan_count\"", "\"pans\"", "racks[0] has a field \"pans\""),
            (
                "\"height_m\"",
                "\"hight_m\"",
                "fixtures[0] has a field \"hight_m\"",
            ),
            ("\"racks\"", "\"rack\"", "request has a field \"rack\""),
            (
                "\"dt_s\"",
                "\"doors\": {}, \"dt_s\"",
                "`doors` must be an array",
            ),
        ] {
            let changed = RACK.replacen(right, wrong, 1);
            assert_ne!(changed, RACK, "{wrong} changed nothing");
            let refused = parse_request(&changed).expect_err(wrong);
            assert!(refused.contains(said), "{wrong}: {refused}");
        }
    }
}
