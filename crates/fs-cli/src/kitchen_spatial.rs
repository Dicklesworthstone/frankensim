//! `frankensim [--json] kitchen-spatial run <request.json> <out_dir>` (`KM6.4`).
//!
//! Runs people through a kitchen ([`fs_mbd::kitchen_flow`]). The request is either a kitchen file
//! with `operation.crew` (the file `kitchen-run` reads; see [`crew`]), which also gives the places
//! where people are in each other's way, a map of them and what one more person changes, or one of
//! two built-in kitchens ([`PRESETS`]). Every run has:
//! - Optional [`fs_scenario::kitchen::KitchenAssembly`] ingestion and ISA
//!   elevation-derived barometric pressure ([`barometric_pressure_pa`]),
//! - Direct cross-verification of every door's realized `u(t)` trajectory
//!   against `KM4.2` [`fs_airflow::opening::solve_gosney_olama_infiltration`],
//! - Validated [`fs_evidence::Color::Estimated`] tagging for upper-body
//!   reach/carry lumbar torque proxies (zero clinical/OSHA certification claims),
//! - Canonical zero-`serde` `fldt.catering.sim_replay.v1` JSON + FIPS 180-4
//!   SHA-256 (`r2_replay_sha256`) + BLAKE3 content hash + Pass-P9 numeric
//!   congestion contour JSON (strictly zero raw SVG/HTML, zero video bytes,
//!   zero PII, Law V-L16 OEM denylist verified).

#![forbid(unsafe_code)]

use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Read as _;
use std::path::Path;

use fs_airflow::opening::{DoorwaySpec, MoistAirState, solve_gosney_olama_infiltration};
use fs_blake3::hash_bytes;
use fs_evidence::{Color, validate_color_payload};
use fs_exec::CancelGate;
use fs_mbd::kitchen_flow::{
    ApplianceDoorSpec, CookSpec, DEFAULT_COOK_RADIUS_M, DoorGeometry, DoorKind,
    ERGONOMIC_ESTIMATOR_DISPERSION, ERGONOMIC_ESTIMATOR_ID, ERGONOMIC_EVIDENCE_COLOR,
    ERGONOMIC_NO_CLAIM, GOSNEY_OLAMA_CD, JOULES_PER_BTU, KitchenLayout, KitchenSpatialOutcome,
    KitchenTaskNode, Obb2D, SPEED_RACK_LENGTH_M, SpatialSimConfig, SpeedRackSpec, StaticFixture,
    StationKind, Vec2, assert_replay_json_clean, find_oem_brand_leak, find_pii_or_video_bytes_leak,
    find_raw_markup_leak, parse_canonical_json, simulate_kitchen_spatial,
};
use fs_scenario::kitchen::{assert_wire_oem_clean, barometric_pressure_pa};

use crate::json_read::JsonValue;
use crate::kitchen_run::KITCHEN_RUN_REQUEST_SCHEMA;
use crate::{
    CommandOutput, Diagnostic, MAX_PROJECT_BYTES, OutputMode, RESULT_SCHEMA, escape_text, exit,
    push_json_string, refusal,
};

mod crew;
mod map;

const SPATIAL_USAGE: &str = "frankensim [--json] kitchen-spatial run <request.json> <output-dir>";

/// The built-in kitchens.
const PRESETS: [&str; 2] = ["mrkt_1500sqft_3hr", "tight_aisle"];
/// What a request for a built-in kitchen may say.
const PRESET_KEYS: [&str; 6] = [
    "scenario_id",
    "preset",
    "elevation_m",
    "aisle_width_m",
    "replay_sample_interval_s",
    "max_duration_s",
];

/// Cross-verified `KM4.2` Gosney–Olama doorway infiltration reconciliation record.
#[derive(Debug, Clone, PartialEq)]
pub struct AirflowDoorCouplingCheck {
    /// Door identifier.
    pub door_id: String,
    /// Integrated infiltration penalty from `fs-mbd::kitchen_flow` [BTU].
    pub spatial_engine_btu: f64,
    /// Integrated infiltration penalty independently recomputed via
    /// `fs_airflow::opening::solve_gosney_olama_infiltration` [BTU].
    pub airflow_opening_btu: f64,
    /// Relative discrepancy between the two paths (expected `< 1e-6`).
    pub relative_diff: f64,
}

/// Dispatch `frankensim kitchen-spatial ...` subcommands.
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
            "kitchen-spatial",
            "cli-argument-encoding",
            "kitchen-spatial command arguments must be valid UTF-8",
            SPATIAL_USAGE,
        );
        return refusal(mode, exit::USAGE, &diag, None);
    };

    if argv.is_empty()
        || argv
            .iter()
            .any(|a| a == "--help" || a == "-h" || a == "help")
    {
        let help_text = format!(
            "Usage:\n  {SPATIAL_USAGE}\n\nWalks a crew through a kitchen and says where people wait for each other. The request is a kitchen file (the one kitchen-run reads) with operation.crew: how many people each role has, and either a list of jobs or the tickets and menu routes kitchen-rush reads. Writes crew_report.json, crew_map.svg, a replay and a congestion grid, and compares the crew with one more person in each role. Without a kitchen file, \"preset\" picks a built-in kitchen: {}.\n",
            PRESETS.join(", ")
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
                "kitchen-spatial",
                "cli-kitchen-spatial-usage",
                "arguments do not match `kitchen-spatial run <request.json> <output-dir>`",
                SPATIAL_USAGE,
            );
            refusal(mode, exit::USAGE, &diag, None)
        }
    }
}

/// Cross-verify every door's realized `u(t)` trajectory from [`KitchenSpatialOutcome`]
/// directly against `KM4.2` [`solve_gosney_olama_infiltration`].
pub fn cross_verify_door_infiltration_with_airflow(
    layout: &KitchenLayout,
    outcome: &KitchenSpatialOutcome,
    sample_dt_s: f64,
) -> Result<Vec<AirflowDoorCouplingCheck>, String> {
    let mut checks = Vec::with_capacity(layout.doors.len());
    let ambient = MoistAirState::new(layout.ambient_temp_k, layout.ambient_rh);
    for (spec, trace) in layout.doors.iter().zip(&outcome.report.door_traces) {
        let enclosure = MoistAirState::new(spec.enclosure_temp_k, spec.enclosure_rh);
        let mut airflow_j = 0.0_f64;
        for &(_t_ms, u) in &trace.opening_samples {
            if u <= 0.0 {
                continue;
            }
            let doorway = DoorwaySpec::gosney_olama(
                spec.geometry.leaf_width_m,
                spec.geometry.opening_height_m,
            )
            .with_open_fraction(u)
            .with_curtain_transmission(spec.curtain_transmission)
            .with_discharge_coefficient(spec.discharge_coefficient)
            .with_barometric_pressure_pa(layout.barometric_pressure_pa);
            let sol =
                solve_gosney_olama_infiltration(doorway, ambient, enclosure).map_err(|e| {
                    format!("KM4.2 opening verification failed on {}: {e}", spec.door_id)
                })?;
            let penalty_w = sol.total_infiltration_power_w.abs() + sol.frost_fusion_power_w;
            airflow_j += penalty_w * sample_dt_s;
        }
        let airflow_btu = airflow_j / JOULES_PER_BTU;
        let denom = trace.infiltration_btu.abs().max(airflow_btu.abs()).max(1.0);
        checks.push(AirflowDoorCouplingCheck {
            door_id: spec.door_id.clone(),
            spatial_engine_btu: trace.infiltration_btu,
            airflow_opening_btu: airflow_btu,
            relative_diff: (trace.infiltration_btu - airflow_btu).abs() / denom,
        });
    }
    Ok(checks)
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

fn run_from_paths(req_path: &Path, out_dir: &Path, mode: OutputMode) -> CommandOutput {
    let raw = match read_bounded_utf8(req_path) {
        Ok(text) => text,
        Err(msg) => {
            let diag = Diagnostic::new(
                "kitchen-spatial",
                "cli-kitchen-spatial-read",
                msg,
                "provide a readable UTF-8 request JSON file under 16 MiB",
            );
            return refusal(mode, exit::INPUT, &diag, None);
        }
    };

    if let Some(tok) = find_pii_or_video_bytes_leak(&raw) {
        let diag = Diagnostic::new(
            "kitchen-spatial",
            "cli-kitchen-spatial-pii-or-bytes-refused",
            format!("forbidden PII or video-byte marker `{tok}` detected in request"),
            "remove employee names, biometric fields, and raw image/video payloads",
        );
        return refusal(mode, exit::REFUSED, &diag, None);
    }

    if let Err(err) = assert_wire_oem_clean(&raw) {
        let diag = Diagnostic::new(
            "kitchen-spatial",
            "cli-kitchen-spatial-law-v-l16-oem-leak",
            err.to_string(),
            "replace OEM brand names with generic ^(NSF|ARCH)-[A-Z0-9-]+$ identifiers",
        );
        return refusal(mode, exit::REFUSED, &diag, None);
    }

    let root = match JsonValue::parse(&raw) {
        Ok(v) => v,
        Err(err) => {
            let diag = Diagnostic::new(
                "kitchen-spatial",
                "cli-kitchen-spatial-json-parse",
                err.to_string(),
                "supply valid RFC 8259 JSON without trailing commas or duplicate keys",
            );
            return refusal(mode, exit::INPUT, &diag, None);
        }
    };

    if root.str_field("schema") == Some(KITCHEN_RUN_REQUEST_SCHEMA) {
        return run_crew(&raw, req_path, out_dir, mode);
    }
    if let Err(message) = check_preset_request(&root) {
        let diag = Diagnostic::new(
            "kitchen-spatial",
            "cli-kitchen-spatial-request",
            message,
            "correct the request, or give a kitchen file with operation.crew to run your own kitchen",
        );
        return refusal(mode, exit::REFUSED, &diag, None);
    }

    let scenario_id = root
        .str_field("scenario_id")
        .unwrap_or("mrkt-1500sqft-shift-v1");
    if let Some(tok) = find_oem_brand_leak(scenario_id) {
        let diag = Diagnostic::new(
            "kitchen-spatial",
            "cli-kitchen-spatial-law-v-l16-oem-leak",
            format!("Law V-L16 forbids OEM token `{tok}` in scenario_id"),
            "use a vendor-agnostic scenario_id",
        );
        return refusal(mode, exit::REFUSED, &diag, None);
    }

    let preset = root.str_field("preset").unwrap_or("mrkt_1500sqft_3hr");
    let elevation_m = root.f64_field("elevation_m").unwrap_or(0.0);
    let baro_pa = match barometric_pressure_pa(elevation_m) {
        Ok(p) => p,
        Err(err) => {
            let diag = Diagnostic::new(
                "kitchen-spatial",
                "cli-kitchen-spatial-elevation",
                err.to_string(),
                "supply elevation_m within [-500, 9000] m",
            );
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    let aisle_width_m = root.f64_field("aisle_width_m").unwrap_or(1.2192);
    let sample_interval_s = root.f64_field("replay_sample_interval_s").unwrap_or(5.0);
    let max_duration_s = root
        .f64_field("max_duration_s")
        .unwrap_or(if preset == "tight_aisle" {
            120.0
        } else {
            10_800.0
        });

    let layout = build_preset_layout(preset, scenario_id, aisle_width_m, baro_pa);
    let config = SpatialSimConfig {
        dt_s: 0.25,
        max_duration_s,
        replay_sample_interval_s: sample_interval_s.max(0.25),
        heatmap_cell_size_m: 0.50,
        nav_grid_cell_m: 0.10,
    };

    let gate = CancelGate::new();
    let outcome = match simulate_kitchen_spatial(&layout, config, &gate) {
        Ok(out) => out,
        Err(err) => {
            let diag = Diagnostic::new(
                "kitchen-spatial",
                "cli-kitchen-spatial-sim-refused",
                err.to_string(),
                "inspect layout geometry, clearances, and task DAG acyclicity",
            );
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };

    publish(
        scenario_id,
        &layout,
        &outcome,
        config.replay_sample_interval_s,
        out_dir,
        mode,
        None,
    )
}

/// The names and types of a request for a built-in kitchen.
fn check_preset_request(root: &JsonValue) -> Result<(), String> {
    let Some(fields) = root.as_object() else {
        return Err("the request must be a JSON object".to_owned());
    };
    for (key, value) in fields {
        if !PRESET_KEYS.contains(&key.as_str()) {
            return Err(format!(
                "the request has {key:?}, which a built-in kitchen does not know; it takes: {}",
                PRESET_KEYS.join(", ")
            ));
        }
        let words = matches!(key.as_str(), "scenario_id" | "preset");
        if words && value.as_str().is_none() {
            return Err(format!("{key} must be a string"));
        }
        if !words && value.as_f64().is_none() {
            return Err(format!("{key} must be a number"));
        }
    }
    match root.str_field("preset") {
        Some(preset) if !PRESETS.contains(&preset) => Err(format!(
            "there is no preset {preset:?}; the built-in kitchens are: {}",
            PRESETS.join(", ")
        )),
        _ => Ok(()),
    }
}

/// What a run of a kitchen file's own crew adds to the output.
struct CrewOutput {
    /// The report, as JSON.
    report: String,
    /// File names and their text.
    files: Vec<(&'static str, String)>,
    lines: Vec<String>,
}

impl CrewOutput {
    fn text(&self, out_dir: &Path) -> String {
        let mut text = String::new();
        for (name, _) in &self.files {
            let path = escape_text(&out_dir.join(name).to_string_lossy());
            let _ = writeln!(text, "wrote={path}");
        }
        for line in &self.lines {
            text.push_str(&escape_text(line));
            text.push('\n');
        }
        text
    }
}

/// Run the crew of a kitchen file.
fn run_crew(raw: &str, req_path: &Path, out_dir: &Path, mode: OutputMode) -> CommandOutput {
    let folder = req_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let ran = crew::read(raw, folder).and_then(|crew| {
        let runs = crew.runs(&CancelGate::new())?;
        let report = crew.report(&runs, &hash_bytes(raw.as_bytes()).to_string());
        let report =
            fs_scenario::kitchen::write_canonical_json(&report).map_err(|e| e.to_string())?;
        Ok((crew, runs, report))
    });
    let (crew, runs, report) = match ran {
        Ok(ran) => ran,
        Err(message) => {
            let diag = Diagnostic::new(
                "kitchen-spatial",
                "kitchen-spatial-crew-refused",
                message,
                "correct the named field of the kitchen file",
            );
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    let planned = &runs[0];
    let mut lines = vec![planned.line()];
    for (number, spot) in planned.spots.iter().take(map::NUMBERED).enumerate() {
        lines.push(format!("  {}. {}", number + 1, map::line(spot)));
    }
    lines.extend(runs[1..].iter().map(crew::Run::line));
    lines.extend(
        crew.assumptions()
            .into_iter()
            .map(|said| format!("assumed: {said}")),
    );
    let output = CrewOutput {
        files: vec![
            ("crew_report.json", report.clone()),
            ("crew_map.svg", map::draw(&crew, planned)),
        ],
        report,
        lines,
    };
    publish(
        &crew.id,
        &planned.layout,
        &planned.outcome,
        crew.sample_s,
        out_dir,
        mode,
        Some(&output),
    )
}

/// Check a run's artifacts, write them and say what is in them.
fn publish(
    scenario_id: &str,
    layout: &KitchenLayout,
    outcome: &KitchenSpatialOutcome,
    sample_interval_s: f64,
    out_dir: &Path,
    mode: OutputMode,
    crew: Option<&CrewOutput>,
) -> CommandOutput {
    // Validate ergonomic evidence color via fs-evidence before publishing any artifact.
    let ergo_color = Color::Estimated {
        estimator: ERGONOMIC_ESTIMATOR_ID.to_string(),
        dispersion: ERGONOMIC_ESTIMATOR_DISPERSION,
    };
    if let Err(err) = validate_color_payload(&ergo_color) {
        let diag = Diagnostic::new(
            "kitchen-spatial",
            "cli-kitchen-spatial-evidence-color",
            format!("invalid ergonomic Color::Estimated payload: {err}"),
            "verify estimator identity and non-negative dispersion",
        );
        return refusal(mode, exit::REFUSED, &diag, None);
    }

    let airflow_checks =
        match cross_verify_door_infiltration_with_airflow(layout, outcome, sample_interval_s) {
            Ok(c) => c,
            Err(msg) => {
                let diag = Diagnostic::new(
                    "kitchen-spatial",
                    "cli-kitchen-spatial-airflow-coupling",
                    msg,
                    "verify doorway temperatures, RH, and barometric pressure",
                );
                return refusal(mode, exit::REFUSED, &diag, None);
            }
        };

    let replay_artifact = match outcome.replay.to_canonical_artifact() {
        Ok(art) => art,
        Err(err) => {
            let diag = Diagnostic::new(
                "kitchen-spatial",
                "cli-kitchen-spatial-replay-encode",
                err.to_string(),
                "verify replay Law V-L16 and zero-PII invariants",
            );
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    let contour_json = match outcome.congestion_contour.to_canonical_json() {
        Ok(txt) => txt,
        Err(err) => {
            let diag = Diagnostic::new(
                "kitchen-spatial",
                "cli-kitchen-spatial-contour-encode",
                err.to_string(),
                "verify Pass-P9 zero-SVG/HTML numeric contour invariants",
            );
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };

    // Independent wire-level verification before writing artifacts to disk.
    if parse_canonical_json(&replay_artifact.canonical_json)
        .and_then(|dom| assert_replay_json_clean(&dom))
        .is_err()
        || find_raw_markup_leak(&contour_json).is_some()
    {
        let diag = Diagnostic::new(
            "kitchen-spatial",
            "cli-kitchen-spatial-wire-audit-failed",
            "emitted replay or contour failed Law V-L16, zero-PII, or Pass-P9 markup gate",
            "inspect scenario identifiers",
        );
        return refusal(mode, exit::REFUSED, &diag, None);
    }

    if let Err(err) = fs::create_dir_all(out_dir) {
        let diag = Diagnostic::new(
            "kitchen-spatial",
            "cli-kitchen-spatial-outdir",
            format!(
                "cannot create output directory `{}`: {err}",
                out_dir.display()
            ),
            "provide a writable output directory path",
        );
        return refusal(mode, exit::INPUT, &diag, None);
    }

    let safe_stem = scenario_id.replace('/', "_");
    let replay_path = out_dir.join(format!("{safe_stem}.sim_replay.v1.json"));
    let contour_path = out_dir.join(format!("{safe_stem}.congestion_contour.v1.json"));
    if let Err(err) = fs::write(&replay_path, &replay_artifact.canonical_json) {
        let diag = Diagnostic::new(
            "kitchen-spatial",
            "cli-kitchen-spatial-write",
            format!("cannot write `{}`: {err}", replay_path.display()),
            "check disk permissions and space",
        );
        return refusal(mode, exit::INPUT, &diag, None);
    }
    let mut written: Vec<(std::path::PathBuf, &str)> = vec![(contour_path.clone(), &contour_json)];
    if let Some(crew) = crew {
        for (name, content) in &crew.files {
            written.push((out_dir.join(name), content));
        }
    }
    for (path, content) in &written {
        let Err(err) = fs::write(path, content) else {
            continue;
        };
        let diag = Diagnostic::new(
            "kitchen-spatial",
            "cli-kitchen-spatial-write",
            format!("cannot write `{}`: {err}", path.display()),
            "check disk permissions and space",
        );
        return refusal(mode, exit::INPUT, &diag, None);
    }

    let blake3_hex = hash_bytes(replay_artifact.canonical_json.as_bytes()).to_hex();
    // Adding 0 turns the -0 of a sum over no doors into 0.
    let airflow_total_btu = airflow_checks
        .iter()
        .map(|c| c.airflow_opening_btu)
        .sum::<f64>()
        + 0.0;

    let stdout = match mode {
        OutputMode::Text => {
            let crew = crew.map_or(String::new(), |crew| crew.text(out_dir));
            format!(
                "status=ok\ncommand=kitchen-spatial\nscenario_id={}\ncompleted_tasks={}/{}\np50_dock_out_tick={}\np95_dock_out_tick={}\ntotal_aisle_yield_s={:.2}\ndoor_conflict_dwell_s={:.2}\ntotal_infiltration_btu={:.2}\nairflow_verified_btu={:.2}\nmax_penetration_mm={:.4}\nr2_replay_sha256={}\nreplay_blake3={}\nergonomic_color={ERGONOMIC_EVIDENCE_COLOR}\nergonomic_disclaimer={ERGONOMIC_NO_CLAIM}\nreplay_path={}\ncontour_path={}\n{crew}",
                escape_text(scenario_id),
                outcome.report.completed_tasks,
                outcome.report.total_tasks,
                outcome.report.p50_dock_out_tick,
                outcome.report.p95_dock_out_tick,
                outcome.report.total_aisle_yield_s + 0.0,
                outcome.report.door_conflict_dwell_s + 0.0,
                outcome.report.total_infiltration_btu + 0.0,
                airflow_total_btu,
                outcome.report.max_penetration_mm,
                replay_artifact.r2_replay_sha256,
                blake3_hex,
                escape_text(&replay_path.to_string_lossy()),
                escape_text(&contour_path.to_string_lossy()),
            )
        }
        OutputMode::Json => {
            let mut out = String::from("{\"schema\":");
            push_json_string(&mut out, RESULT_SCHEMA);
            out.push_str(",\"command\":\"kitchen-spatial\",\"status\":\"ok\",\"scenario_id\":");
            push_json_string(&mut out, scenario_id);
            let _ = write!(
                out,
                ",\"completed_tasks\":{},\"total_tasks\":{},\"p50_dock_out_tick\":{},\"p95_dock_out_tick\":{},\"total_aisle_yield_s\":{:.3},\"door_conflict_dwell_s\":{:.3},\"total_infiltration_btu\":{:.3},\"airflow_verified_btu\":{:.3},\"max_penetration_mm\":{:.4},\"conflict_event_count\":{},\"r2_replay_sha256\":",
                outcome.report.completed_tasks,
                outcome.report.total_tasks,
                outcome.report.p50_dock_out_tick,
                outcome.report.p95_dock_out_tick,
                outcome.report.total_aisle_yield_s + 0.0,
                outcome.report.door_conflict_dwell_s + 0.0,
                outcome.report.total_infiltration_btu + 0.0,
                airflow_total_btu,
                outcome.report.max_penetration_mm,
                outcome.conflict_events.len(),
            );
            push_json_string(&mut out, &replay_artifact.r2_replay_sha256);
            out.push_str(",\"replay_blake3\":");
            push_json_string(&mut out, &blake3_hex);
            out.push_str(",\"ergonomic_color\":");
            push_json_string(&mut out, ERGONOMIC_EVIDENCE_COLOR);
            out.push_str(",\"ergonomic_disclaimer\":");
            push_json_string(&mut out, ERGONOMIC_NO_CLAIM);
            out.push_str(",\"replay_path\":");
            push_json_string(&mut out, &replay_path.to_string_lossy());
            out.push_str(",\"contour_path\":");
            push_json_string(&mut out, &contour_path.to_string_lossy());
            if let Some(crew) = crew {
                out.push_str(",\"crew\":");
                out.push_str(&crew.report);
            }
            out.push_str("}\n");
            out
        }
    };

    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}

fn build_preset_layout(
    preset: &str,
    scenario_id: &str,
    aisle_width_m: f64,
    barometric_pressure_pa: f64,
) -> KitchenLayout {
    if preset == "tight_aisle" {
        let y_south = 0.90;
        let y_north = y_south + aisle_width_m;
        let rack_y = y_south + 0.5 * aisle_width_m;
        let rack_start = Vec2::new(1.05, rack_y);
        let cook2_start = Vec2::new(
            rack_start.x - (0.5 * SPEED_RACK_LENGTH_M + DEFAULT_COOK_RADIUS_M + 0.06),
            rack_y,
        );
        return KitchenLayout {
            scenario_id: scenario_id.to_string(),
            room_width_m: 7.0,
            room_depth_m: 4.2,
            ceiling_height_m: 3.0,
            ambient_temp_k: 300.15,
            ambient_rh: 0.50,
            barometric_pressure_pa,
            fixtures: vec![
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
            ],
            doors: vec![ApplianceDoorSpec {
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
                enclosure_temp_k: 477.59,
                enclosure_rh: 0.005,
                discharge_coefficient: GOSNEY_OLAMA_CD,
                curtain_transmission: 1.0,
                open_slew_rate_per_s: 0.8,
                close_slew_rate_per_s: 0.7,
            }],
            cooks: vec![
                CookSpec::standard(
                    "cook-combi-1",
                    "hot-line",
                    Vec2::new(3.45, 1.24),
                    -core::f64::consts::FRAC_PI_2,
                ),
                CookSpec::standard("cook-runner-2", "expediter", cook2_start, 0.0),
            ],
            racks: vec![SpeedRackSpec::standard_20_5x26(
                "rack-pan-1",
                rack_start,
                0.0,
                12,
            )],
            tasks: vec![
                KitchenTaskNode {
                    task_id: "combi-unload-1".to_string(),
                    dish_id: "roast-tray-1".to_string(),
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
                KitchenTaskNode {
                    task_id: "dock-stage-1".to_string(),
                    dish_id: "roast-tray-1".to_string(),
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
            ],
        };
    }

    // Default: 1,500 sq ft MRKT-like catering hub (5 cooks, 3 speed racks, walk-in + 2 combis + range line).
    let y_south = 0.90;
    let y_island_south = y_south + aisle_width_m;
    let y_island_north = y_island_south + 0.90;
    let rack_y_hot = y_south + 0.5 * aisle_width_m;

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
            predecessors: vec![t0],
            priority: 1,
            is_dock_out: false,
            meals_served: 0,
        });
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
            predecessors: vec![t0 + 1, t0 + 3, t0 + 5, t0 + 6],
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
        barometric_pressure_pa,
        fixtures: vec![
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
        ],
        doors: vec![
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
                enclosure_temp_k: 275.37,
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
        ],
        cooks: vec![
            CookSpec::standard("cook-hot-1", "combi-roast", Vec2::new(5.30, 1.24), 0.0),
            CookSpec::standard("cook-hot-2", "range-saute", Vec2::new(10.50, 1.32), 0.0),
            CookSpec::standard("cook-prep-1", "cold-prep", Vec2::new(3.20, 6.50), 0.0),
            CookSpec::standard("cook-prep-2", "hot-prep", Vec2::new(1.65, rack_y_hot), 0.0),
            CookSpec::standard("cook-expo-1", "expediter", Vec2::new(11.60, 7.60), 0.0),
        ],
        racks: vec![
            SpeedRackSpec::standard_20_5x26("rack-hot-1", Vec2::new(2.45, rack_y_hot), 0.0, 14),
            SpeedRackSpec::standard_20_5x26("rack-prep-2", Vec2::new(3.20, 4.60), 0.0, 10),
            SpeedRackSpec::standard_20_5x26("rack-expo-3", Vec2::new(10.80, 6.20), 0.0, 12),
        ],
        tasks,
    }
}
