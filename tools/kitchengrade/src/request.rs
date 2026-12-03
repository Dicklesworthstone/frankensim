//! Grade-request files: what a model run hands to `kitchengrade grade`.
//!
//! A request carries the model's predictions, the measured reference observables, the scenario
//! inputs that drive the three null baselines, the rulers and the model's own conservation audit.
//! It does NOT carry the reference digest, the host or the command line: the grader computes the
//! digest from the reference file's bytes (and refuses one the holdout manifest does not register),
//! and records its own host and argv, so a receipt cannot claim a run or a dataset it never saw.
//!
//! Paths inside a request (`holdout_manifest`, `reference_path`) are relative to the request file's
//! directory. Keys other than the ones read here are refused, except the free-form `notes` and
//! `model` objects, which document the run and are not graded.

use crate::holdout::HoldoutManifest;
use crate::json::{JsonValue, parse_json};
use crate::ledger::QualificationTier;
use crate::nulls::ScenarioPhysicalInputs;
use crate::ruler::{
    ConservationAudit, MetricKind, PhysicalTrace, RepeatabilityRuler, SiUnit, TelemetryHealth,
};
use crate::sha256::sha256_hex;
use crate::{GradeRequest, ObservableBundle, ScalarObservables};
use std::collections::BTreeMap;
use std::path::Path;

/// Schema identifier for grade-request files.
pub const GRADE_REQUEST_SCHEMA: &str = "frankensim-kitchen-grade-request-v1";

const TOP_LEVEL_KEYS: &[&str] = &[
    "schema",
    "family",
    "scenario_id",
    "scenario_timestamp_utc_s",
    "qualification_tier",
    "holdout_manifest",
    "reference_path",
    "calibration_used_ids",
    "physical_inputs",
    "reference",
    "candidate",
    "conservation",
    "rulers",
    "telemetry_health",
    "render_git_sha",
    "notes",
    "model",
];

const METRICS: [MetricKind; 13] = [
    MetricKind::CoreRmseC,
    MetricKind::SurfaceRmseC,
    MetricKind::RecoveryTimeS,
    MetricKind::YieldLossPct,
    MetricKind::EnergyKwh,
    MetricKind::SogOutMin,
    MetricKind::WalkinPeakF,
    MetricKind::HoodCapturePct,
    MetricKind::DockOutP90Min,
    MetricKind::OccupancyIou,
    MetricKind::ProductionCapacityKgH,
    MetricKind::CookingEfficiencyPct,
    MetricKind::CaptureExhaustCfm,
];

type Map = BTreeMap<String, JsonValue>;

fn obj<'a>(v: &'a JsonValue, what: &str) -> Result<&'a Map, String> {
    v.as_object()
        .ok_or_else(|| format!("{what} must be a JSON object"))
}

fn field<'a>(m: &'a Map, key: &str, what: &str) -> Result<&'a JsonValue, String> {
    m.get(key)
        .ok_or_else(|| format!("{what} is missing {key:?}"))
}

fn num(m: &Map, key: &str, what: &str) -> Result<f64, String> {
    field(m, key, what)?
        .as_f64()
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("{what}.{key} must be a finite number"))
}

fn opt_num(m: &Map, key: &str, what: &str) -> Result<Option<f64>, String> {
    match m.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .filter(|x| x.is_finite())
            .map(Some)
            .ok_or_else(|| format!("{what}.{key} must be a finite number or null")),
    }
}

fn text<'a>(m: &'a Map, key: &str, what: &str) -> Result<&'a str, String> {
    field(m, key, what)?
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| format!("{what}.{key} must be a non-empty string"))
}

fn uint(m: &Map, key: &str, what: &str) -> Result<u32, String> {
    let v = field(m, key, what)?
        .as_i64()
        .ok_or_else(|| format!("{what}.{key} must be an integer"))?;
    u32::try_from(v).map_err(|_| format!("{what}.{key}={v} must fit a non-negative u32"))
}

fn numbers(v: &JsonValue, what: &str) -> Result<Vec<f64>, String> {
    v.as_array()
        .ok_or_else(|| format!("{what} must be an array of numbers"))?
        .iter()
        .enumerate()
        .map(|(i, x)| {
            x.as_f64()
                .filter(|x| x.is_finite())
                .ok_or_else(|| format!("{what}[{i}] must be a finite number"))
        })
        .collect()
}

fn parse_tier(raw: &str) -> Result<QualificationTier, String> {
    match raw {
        "KQ0" => Ok(QualificationTier::Kq0),
        "KQ1" => Ok(QualificationTier::Kq1),
        "KQ2" => Ok(QualificationTier::Kq2),
        "KQ3" => Ok(QualificationTier::Kq3),
        other => Err(format!(
            "qualification_tier {other:?} is not one of KQ0..KQ3"
        )),
    }
}

fn parse_metric(raw: &str) -> Result<MetricKind, String> {
    METRICS
        .into_iter()
        .find(|m| m.as_str() == raw)
        .ok_or_else(|| format!("unknown metric {raw:?}"))
}

fn parse_trace(v: &JsonValue, what: &str) -> Result<Option<PhysicalTrace>, String> {
    if matches!(v, JsonValue::Null) {
        return Ok(None);
    }
    let m = obj(v, what)?;
    let unit_raw = text(m, "unit", what)?;
    let unit = SiUnit::parse_strict(unit_raw).map_err(|r| format!("{what}.unit: {}", r.detail))?;
    let peak_normalized = match m.get("peak_normalized") {
        None => false,
        Some(x) => x
            .as_bool()
            .ok_or_else(|| format!("{what}.peak_normalized must be a boolean"))?,
    };
    Ok(Some(PhysicalTrace {
        label: text(m, "label", what)?.to_string(),
        timestamps_s: numbers(
            field(m, "timestamps_s", what)?,
            &format!("{what}.timestamps_s"),
        )?,
        values: numbers(field(m, "values", what)?, &format!("{what}.values"))?,
        unit,
        peak_normalized,
    }))
}

fn parse_bundle(v: &JsonValue, what: &str) -> Result<ObservableBundle, String> {
    let m = obj(v, what)?;
    let s = obj(field(m, "scalars", what)?, &format!("{what}.scalars"))?;
    let sw = format!("{what}.scalars");
    for key in s.keys() {
        if !is_scalar_key(key) {
            return Err(format!("{sw} has unknown observable {key:?}"));
        }
    }
    Ok(ObservableBundle {
        core_temp_k: parse_trace(
            m.get("core_temp_k").unwrap_or(&JsonValue::Null),
            &format!("{what}.core_temp_k"),
        )?,
        surface_temp_k: parse_trace(
            m.get("surface_temp_k").unwrap_or(&JsonValue::Null),
            &format!("{what}.surface_temp_k"),
        )?,
        scalars: ScalarObservables {
            recovery_time_s: opt_num(s, "recovery_time_s", &sw)?,
            yield_loss_pct: opt_num(s, "yield_loss_pct", &sw)?,
            energy_j: opt_num(s, "energy_j", &sw)?,
            sog_out_s: opt_num(s, "sog_out_s", &sw)?,
            walkin_peak_delta_k: opt_num(s, "walkin_peak_delta_k", &sw)?,
            hood_capture_pct: opt_num(s, "hood_capture_pct", &sw)?,
            dock_out_p90_min: opt_num(s, "dock_out_p90_min", &sw)?,
            occupancy_iou: opt_num(s, "occupancy_iou", &sw)?,
            production_rate_kg_s: opt_num(s, "production_rate_kg_s", &sw)?,
            cooking_efficiency_pct: opt_num(s, "cooking_efficiency_pct", &sw)?,
            capture_exhaust_m3_s: opt_num(s, "capture_exhaust_m3_s", &sw)?,
        },
    })
}

fn is_scalar_key(key: &str) -> bool {
    matches!(
        key,
        "recovery_time_s"
            | "yield_loss_pct"
            | "energy_j"
            | "sog_out_s"
            | "walkin_peak_delta_k"
            | "hood_capture_pct"
            | "dock_out_p90_min"
            | "occupancy_iou"
            | "production_rate_kg_s"
            | "cooking_efficiency_pct"
            | "capture_exhaust_m3_s"
    )
}

fn parse_inputs(v: &JsonValue) -> Result<ScenarioPhysicalInputs, String> {
    let w = "physical_inputs";
    let m = obj(v, w)?;
    Ok(ScenarioPhysicalInputs {
        is_heating: field(m, "is_heating", w)?
            .as_bool()
            .ok_or_else(|| "physical_inputs.is_heating must be a boolean".to_string())?,
        initial_temp_k: num(m, "initial_temp_k", w)?,
        ambient_or_setpoint_k: num(m, "ambient_or_setpoint_k", w)?,
        rated_power_w: num(m, "rated_power_w", w)?,
        static_efficiency: num(m, "static_efficiency", w)?,
        mass_kg: num(m, "mass_kg", w)?,
        specific_heat_j_per_kg_k: num(m, "specific_heat_j_per_kg_k", w)?,
        const_h_w_per_m2_k: num(m, "const_h_w_per_m2_k", w)?,
        surface_area_m2: num(m, "surface_area_m2", w)?,
        fldt_carrier_phi: num(m, "fldt_carrier_phi", w)?,
        fldt_decay_k_per_s: num(m, "fldt_decay_k_per_s", w)?,
        fldt_base_duration_s: num(m, "fldt_base_duration_s", w)?,
        fldt_slope_s_per_kg: num(m, "fldt_slope_s_per_kg", w)?,
        fldt_static_yield_loss_pct: num(m, "fldt_static_yield_loss_pct", w)?,
        crew_count: uint(m, "crew_count", w)?,
        turns: uint(m, "turns", w)?,
        base_dock_out_min: num(m, "base_dock_out_min", w)?,
        hood_listed_exhaust_m3_s: opt_num(m, "hood_listed_exhaust_m3_s", w)?,
        hood_code_exhaust_m3_s: opt_num(m, "hood_code_exhaust_m3_s", w)?,
    })
}

fn parse_rulers(v: &JsonValue) -> Result<BTreeMap<MetricKind, RepeatabilityRuler>, String> {
    let mut out = BTreeMap::new();
    for (key, r) in obj(v, "rulers")? {
        let what = format!("rulers.{key}");
        let rm = obj(r, &what)?;
        out.insert(
            parse_metric(key)?,
            RepeatabilityRuler {
                strict_bound: opt_num(rm, "strict_bound", &what)?,
                loose_bound: opt_num(rm, "loose_bound", &what)?,
            },
        );
    }
    Ok(out)
}

fn parse_health(v: Option<&JsonValue>) -> Result<TelemetryHealth, String> {
    let mut h = TelemetryHealth::default();
    let Some(v) = v else { return Ok(h) };
    let w = "telemetry_health";
    let m = obj(v, w)?;
    if let Some(x) = m.get("probe_detached_flag") {
        h.probe_detached_flag = x
            .as_bool()
            .ok_or_else(|| "telemetry_health.probe_detached_flag must be a boolean".to_string())?;
    }
    if m.contains_key("max_probe_slew_k_per_s") {
        h.max_probe_slew_k_per_s = num(m, "max_probe_slew_k_per_s", w)?;
    }
    h.camera_visibility_fraction = opt_num(m, "camera_visibility_fraction", w)?;
    h.scale_tare_drift_kg = opt_num(m, "scale_tare_drift_kg", w)?;
    if m.contains_key("max_scale_tare_drift_kg") {
        h.max_scale_tare_drift_kg = num(m, "max_scale_tare_drift_kg", w)?;
    }
    Ok(h)
}

/// Parse a grade-request file and bind it to the files it names.
///
/// `base_dir` is the request file's directory; `command` and `host` are the grading run's own
/// argv and host name and are recorded into the receipt unchanged.
///
/// # Errors
/// Refuses a malformed request, unknown keys, an unreadable or invalid holdout manifest, a
/// reference file whose SHA-256 differs from the manifest's `dataset_sha256` for the scenario,
/// and a family or scenario that the manifest does not register.
pub fn parse_grade_request(
    raw: &str,
    base_dir: &Path,
    command: Vec<String>,
    host: String,
) -> Result<GradeRequest, String> {
    let root = parse_json(raw)?;
    let m = obj(&root, "grade request")?;
    for key in m.keys() {
        if !TOP_LEVEL_KEYS.contains(&key.as_str()) {
            return Err(format!("grade request has unknown key {key:?}"));
        }
    }
    let w = "grade request";
    match m.get("schema").and_then(JsonValue::as_str) {
        Some(GRADE_REQUEST_SCHEMA) => {}
        other => {
            return Err(format!(
                "grade request schema {other:?}, expected {GRADE_REQUEST_SCHEMA:?}"
            ));
        }
    }
    let family = text(m, "family", w)?.to_string();
    let scenario_id = text(m, "scenario_id", w)?.to_string();

    let manifest_path = base_dir.join(text(m, "holdout_manifest", w)?);
    let manifest_raw = std::fs::read_to_string(&manifest_path)
        .map_err(|e| format!("read holdout manifest {}: {e}", manifest_path.display()))?;
    let holdout_manifest = HoldoutManifest::parse_and_validate(&manifest_raw)?;
    if holdout_manifest.family != family {
        return Err(format!(
            "holdout manifest family {:?} differs from request family {family:?}",
            holdout_manifest.family
        ));
    }
    let reference_path = base_dir.join(text(m, "reference_path", w)?);
    let reference_bytes = std::fs::read(&reference_path)
        .map_err(|e| format!("read reference {}: {e}", reference_path.display()))?;
    let reference_sha256 = sha256_hex(&reference_bytes);
    let registered = holdout_manifest
        .scenarios
        .get(&scenario_id)
        .ok_or_else(|| {
            format!("scenario {scenario_id:?} is not registered in the holdout manifest")
        })?;
    if registered.dataset_sha256 != reference_sha256 {
        return Err(format!(
            "reference {} has SHA-256 {reference_sha256}, but the holdout manifest registers {} for {scenario_id:?}",
            reference_path.display(),
            registered.dataset_sha256
        ));
    }

    let calibration_used_ids = field(m, "calibration_used_ids", w)?
        .as_array()
        .ok_or_else(|| "calibration_used_ids must be an array of strings".to_string())?
        .iter()
        .map(|x| {
            x.as_str()
                .map(str::to_string)
                .ok_or_else(|| "calibration_used_ids must hold strings".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;

    let render_git_sha = text(m, "render_git_sha", w)?.to_string();
    if render_git_sha.len() != 40
        || !render_git_sha
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        || render_git_sha.bytes().all(|b| b == b'0')
    {
        return Err(format!(
            "render_git_sha {render_git_sha:?} must be the 40-hex commit that rendered the prediction"
        ));
    }

    let c = obj(field(m, "conservation", w)?, "conservation")?;
    let conservation = ConservationAudit {
        energy_residual_rel: num(c, "energy_residual_rel", "conservation")?,
        mass_residual_rel: num(c, "mass_residual_rel", "conservation")?,
        elemental_residual_rel: opt_num(c, "elemental_residual_rel", "conservation")?,
        kq0_limit: num(c, "kq0_limit", "conservation")?,
    };

    Ok(GradeRequest {
        family,
        scenario_id,
        scenario_timestamp_utc_s: field(m, "scenario_timestamp_utc_s", w)?
            .as_i64()
            .ok_or_else(|| "scenario_timestamp_utc_s must be an integer".to_string())?,
        qualification_tier: parse_tier(text(m, "qualification_tier", w)?)?,
        holdout_manifest,
        calibration_used_ids,
        physical_inputs: parse_inputs(field(m, "physical_inputs", w)?)?,
        reference: parse_bundle(field(m, "reference", w)?, "reference")?,
        candidate: parse_bundle(field(m, "candidate", w)?, "candidate")?,
        conservation,
        rulers: parse_rulers(field(m, "rulers", w)?)?,
        telemetry_health: parse_health(m.get("telemetry_health"))?,
        reference_sha256,
        render_git_sha,
        host,
        command,
    })
}
