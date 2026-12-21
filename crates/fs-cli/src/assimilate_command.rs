//! `frankensim [--json] assimilate <obs.json> <ledger.db>` (`KM7.2`).
//!
//! Runs the closed-loop nightly commercial-kitchen assimilation pipeline:
//! 1. Hard quarantine admitting ONLY [`TrustTier::Authoritative`] physical
//!    observations and enforcing the blind holdout boundary (`t <= t_cal_end`).
//! 2. Mandatory positive process-noise floor (`Q > 0`) + Huber-robust Joseph
//!    Kalman parameter updates via [`fs_assimilate::kitchen`].
//! 3. 28-day hierarchical studentized dish-family conformal pooling (`P3-C05`)
//!    and 14-day coverage / `> 2.5 sigma` innovation drift detection with
//!    automatic `M3 -> M2` demotion.
//! 4. Decision-directed weekly active sensing (`fs-voi::kitchen_sensing`) capped
//!    at `<= 3` prompts/week with explicit `EOL < $25/wk` `STOP` gate (`0` prompts).
//! 5. Solver-free format-9 [`EvidencePackage`] verified by [`fs_checker::check_json`],
//!    permanently retaining `Color::Estimated` (zero promotion) and Law V-L16
//!    OEM brand screening.
//!
//! # Operating Discipline
//! - `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`, zero `serde`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Read as _;
use std::path::{Path, PathBuf};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_assimilate::kitchen::{
    AssimilationError, EquipmentParameterKind, KITCHEN_ASSIMILATION_AUTHORITY,
    KITCHEN_ASSIMILATION_COLOR_LABEL, KITCHEN_ASSIMILATION_NO_CLAIM, KITCHEN_PARAM_COUNT,
    KitchenAssimilationConfig, KitchenAssimilationResult, KitchenObservationRecord,
    PhysicalSensorKind, ProcessNoiseFloor, TrustTier, run_nightly_kitchen_assimilation,
};
use fs_blake3::hash_bytes;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_package::{Claim, EvidencePackage, Provenance};
use fs_voi::kitchen_sensing::{
    DEFAULT_EOL_STOP_THRESHOLD_USD_PER_WEEK, KitchenSensingConfig, KitchenSensingPlan,
    MAX_WEEKLY_PROMPTS, SENSING_AUTHORITY_TAG, SENSING_NO_CERTIFICATION_NOTICE,
    SensingPlanDecision, SensingPromptKind, UnknownBoundsRow, parse_unknowns_tsv,
    plan_weekly_kitchen_sensing,
};
use fs_voi::{DesignEstimate, Uncertainty};

use crate::json_read::JsonValue;
use crate::{
    CommandOutput, Diagnostic, MAX_PROJECT_BYTES, OutputMode, RESULT_SCHEMA, escape_text, exit,
    push_json_string, refusal,
};

const DRIVER_ID: &str = "kitchen-assimilate-v1";
const ESTIMATOR_ID: &str = "frankensim-kitchen-assimilate:v1";
const ASSIMILATE_USAGE: &str =
    "frankensim [--json] assimilate [<obs.json> | joint <spec.json> | drift <spec.json>] <ledger.db>";
const DEFAULT_WINDOW_UTC: &str = "2026-11-01T00:00:00Z";
const DEFAULT_EXPIRY_UTC: &str = "2026-12-01T00:00:00Z";

#[derive(Debug, Clone)]
struct AssimilateRequest {
    config: KitchenAssimilationConfig,
    observations: Vec<KitchenObservationRecord>,
    sensing_candidates: Vec<UnknownBoundsRow>,
    sensing_config: KitchenSensingConfig,
    output_dir: Option<PathBuf>,
}

/// Dispatch `frankensim [--json] assimilate <obs.json> <ledger.db>`.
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
            "assimilate",
            "cli-argument-encoding",
            "assimilate arguments must be valid UTF-8",
            ASSIMILATE_USAGE,
        );
        return refusal(mode, exit::USAGE, &diag, None);
    };

    if argv.is_empty()
        || argv
            .iter()
            .any(|a| a == "--help" || a == "-h" || a == "help")
    {
        let help_text = format!(
            "Usage:\n  {ASSIMILATE_USAGE}\n\nRuns closed-loop nightly commercial-kitchen assimilation (TrustTier::Authoritative quarantine, Q > 0 drift floor, 28-day studentized family conformal pooling, M3->M2 drift/fouling demotion) and fs-voi <= 3/wk active sensing planning with EOL < $25/wk STOP gate.\n"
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
        [sub, spec_path, ledger_path] if sub == "joint" => {
            crate::assimilate_joint_drift::run_joint_from_paths(
                Path::new(spec_path),
                Path::new(ledger_path),
                mode,
            )
        }
        [sub, spec_path, ledger_path] if sub == "drift" => {
            crate::assimilate_joint_drift::run_drift_from_paths(
                Path::new(spec_path),
                Path::new(ledger_path),
                mode,
            )
        }
        [obs_path, ledger_path] => {
            assimilate_from_paths(Path::new(obs_path), Path::new(ledger_path), mode)
        }
        _ => {
            let diag = Diagnostic::new(
                "assimilate",
                "cli-assimilate-usage",
                "arguments do not match `assimilate [<obs.json> | joint <spec.json> | drift <spec.json>] <ledger.db>`",
                ASSIMILATE_USAGE,
            );
            refusal(mode, exit::USAGE, &diag, None)
        }
    }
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

fn parse_req_str<'a>(root: &'a JsonValue, key: &str) -> Result<&'a str, String> {
    root.get(key)
        .and_then(JsonValue::as_str)
        .ok_or_else(|| format!("missing required string field `{key}`"))
}

fn parse_opt_str<'a>(root: &'a JsonValue, key: &str, default: &'a str) -> Result<&'a str, String> {
    match root.get(key) {
        None => Ok(default),
        Some(v) => v
            .as_str()
            .ok_or_else(|| format!("field `{key}` must be a string")),
    }
}

fn parse_req_u64(root: &JsonValue, key: &str) -> Result<u64, String> {
    let raw = root
        .get(key)
        .and_then(JsonValue::number_raw)
        .ok_or_else(|| format!("missing required unsigned integer field `{key}`"))?;
    raw.parse::<u64>()
        .map_err(|_| format!("field `{key}` must be a u64 integer, got `{raw}`"))
}

fn parse_opt_usize(root: &JsonValue, key: &str, default: usize) -> Result<usize, String> {
    match root.get(key) {
        None => Ok(default),
        Some(v) => {
            let raw = v
                .number_raw()
                .ok_or_else(|| format!("field `{key}` must be a non-negative integer"))?;
            raw.parse::<usize>()
                .map_err(|_| format!("field `{key}` must be a usize integer, got `{raw}`"))
        }
    }
}

fn parse_req_f64(root: &JsonValue, key: &str) -> Result<f64, String> {
    let val = root
        .get(key)
        .and_then(JsonValue::as_f64)
        .ok_or_else(|| format!("missing required number field `{key}`"))?;
    if !val.is_finite() {
        return Err(format!("field `{key}` must be finite"));
    }
    Ok(val)
}

fn parse_opt_f64(root: &JsonValue, key: &str, default: f64) -> Result<f64, String> {
    match root.get(key) {
        None => Ok(default),
        Some(v) => {
            let val = v
                .as_f64()
                .ok_or_else(|| format!("field `{key}` must be a number"))?;
            if !val.is_finite() {
                return Err(format!("field `{key}` must be finite"));
            }
            Ok(val)
        }
    }
}

fn parse_trust_tier(raw: &str) -> Result<TrustTier, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "authoritative" => Ok(TrustTier::Authoritative),
        "derived" => Ok(TrustTier::Derived),
        "simulated" => Ok(TrustTier::Simulated),
        other => Err(format!(
            "unknown trust_tier `{other}` (expected `authoritative`, `derived`, or `simulated`)"
        )),
    }
}

fn parse_sensor_kind(raw: &str) -> Result<PhysicalSensorKind, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "walkin_temp_probe" => Ok(PhysicalSensorKind::WalkInTempProbe),
        "door_reed_switch" => Ok(PhysicalSensorKind::DoorReedSwitch),
        "compressor_ct_clamp" => Ok(PhysicalSensorKind::CompressorCtClamp),
        "carrier_temp_rh_logger" => Ok(PhysicalSensorKind::CarrierTempRhLogger),
        "usb_pass_scale_weigh_receipt" => Ok(PhysicalSensorKind::UsbPassScaleWeighReceipt),
        "kds_timestamp" => Ok(PhysicalSensorKind::KdsTimestamp),
        "airlocked_texture_temp_flag" => Ok(PhysicalSensorKind::AirlockedTextureTempFlag),
        "appliance_probe_thermometer" => Ok(PhysicalSensorKind::ApplianceProbeThermometer),
        other => Err(format!("unknown physical sensor_kind `{other}`")),
    }
}

fn parse_parameter_target(raw: &str) -> Result<EquipmentParameterKind, String> {
    let name = raw.trim().to_ascii_lowercase();
    EquipmentParameterKind::ALL
        .into_iter()
        .find(|p| p.as_str() == name)
        .ok_or_else(|| format!("unknown parameter_target `{name}`"))
}

#[allow(clippy::too_many_lines)]
fn parse_assimilate_request(text: &str) -> Result<AssimilateRequest, (u8, &'static str, String)> {
    let root = JsonValue::parse(text).map_err(|e| {
        (
            exit::INPUT,
            "cli-assimilate-request-json",
            format!("invalid observation request JSON: {e}"),
        )
    })?;
    if root.as_object().is_none() {
        return Err((
            exit::REFUSED,
            "cli-assimilate-request-shape",
            "assimilate request JSON root must be an object".to_string(),
        ));
    }

    let map_field = |m: String| (exit::REFUSED, "cli-assimilate-request-field", m);
    let site_id = parse_req_str(&root, "site_id")
        .map_err(map_field)?
        .to_string();
    let archetype_id = parse_req_str(&root, "archetype_id")
        .map_err(map_field)?
        .to_string();
    let window_utc = parse_opt_str(&root, "calibration_window_utc", DEFAULT_WINDOW_UTC)
        .map_err(map_field)?
        .to_string();
    let expiry_utc = parse_opt_str(&root, "calibration_expiry_utc", DEFAULT_EXPIRY_UTC)
        .map_err(map_field)?
        .to_string();
    let cal_end_s = parse_req_u64(&root, "calibration_end_epoch_s").map_err(map_field)?;

    let mut config = KitchenAssimilationConfig::standard_kitchen(
        site_id,
        archetype_id,
        window_utc,
        expiry_utc,
        cal_end_s,
    );
    config.alpha = parse_opt_f64(&root, "alpha", config.alpha).map_err(map_field)?;
    config.huber_delta_sigma =
        parse_opt_f64(&root, "huber_delta_sigma", config.huber_delta_sigma).map_err(map_field)?;
    config.innovation_sigma_threshold = parse_opt_f64(
        &root,
        "innovation_sigma_threshold",
        config.innovation_sigma_threshold,
    )
    .map_err(map_field)?;
    config.surrogate_recompile_shift_threshold = parse_opt_f64(
        &root,
        "surrogate_recompile_shift_threshold",
        config.surrogate_recompile_shift_threshold,
    )
    .map_err(map_field)?;

    if let Some(q_arr) = root.get("process_noise_q_per_hour") {
        let items = q_arr.as_array().ok_or_else(|| {
            (
                exit::REFUSED,
                "cli-assimilate-request-field",
                format!(
                    "process_noise_q_per_hour must be an array of {KITCHEN_PARAM_COUNT} numbers"
                ),
            )
        })?;
        if items.len() != KITCHEN_PARAM_COUNT {
            return Err((
                exit::REFUSED,
                "cli-assimilate-request-field",
                format!("process_noise_q_per_hour must have exactly {KITCHEN_PARAM_COUNT} entries"),
            ));
        }
        let mut q_vals = [0.0_f64; KITCHEN_PARAM_COUNT];
        for (slot, item) in q_vals.iter_mut().zip(items.iter()) {
            *slot = item.as_f64().ok_or_else(|| {
                (
                    exit::REFUSED,
                    "cli-assimilate-request-field",
                    "process_noise_q_per_hour entries must be numbers".to_string(),
                )
            })?;
        }
        config.process_noise_floor = ProcessNoiseFloor { q_per_hour: q_vals };
    }

    let obs_items = root
        .get("observations")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| {
            (
                exit::REFUSED,
                "cli-assimilate-request-field",
                "missing required `observations` array".to_string(),
            )
        })?;
    let mut observations = Vec::with_capacity(obs_items.len());
    for item in obs_items {
        let observation_id = parse_req_str(item, "observation_id")
            .map_err(map_field)?
            .to_string();
        let timestamp_epoch_s = parse_req_u64(item, "timestamp_epoch_s").map_err(map_field)?;
        let trust_tier = parse_trust_tier(parse_req_str(item, "trust_tier").map_err(map_field)?)
            .map_err(map_field)?;
        let sensor_kind = parse_sensor_kind(parse_req_str(item, "sensor_kind").map_err(map_field)?)
            .map_err(map_field)?;
        let parameter_target =
            parse_parameter_target(parse_req_str(item, "parameter_target").map_err(map_field)?)
                .map_err(map_field)?;
        let measured_value = parse_req_f64(item, "measured_value").map_err(map_field)?;
        let predicted_baseline_value =
            parse_req_f64(item, "predicted_baseline_value").map_err(map_field)?;
        let sensitivity_dh_dtheta =
            parse_opt_f64(item, "sensitivity_dh_dtheta", 1.0).map_err(map_field)?;
        let measurement_noise_std =
            parse_req_f64(item, "measurement_noise_std").map_err(map_field)?;
        let dish_family = match item.get("dish_family") {
            None | Some(JsonValue::Null) => None,
            Some(v) => Some(
                v.as_str()
                    .ok_or_else(|| map_field("dish_family must be a string".to_string()))?
                    .to_string(),
            ),
        };
        let dish_id = match item.get("dish_id") {
            None | Some(JsonValue::Null) => None,
            Some(v) => Some(
                v.as_str()
                    .ok_or_else(|| map_field("dish_id must be a string".to_string()))?
                    .to_string(),
            ),
        };
        let dish_residual = match item.get("dish_residual") {
            None | Some(JsonValue::Null) => None,
            Some(v) => Some(
                v.as_f64()
                    .ok_or_else(|| map_field("dish_residual must be a number".to_string()))?,
            ),
        };
        observations.push(KitchenObservationRecord {
            observation_id,
            timestamp_epoch_s,
            trust_tier,
            sensor_kind,
            parameter_target,
            measured_value,
            predicted_baseline_value,
            sensitivity_dh_dtheta,
            measurement_noise_std,
            dish_family,
            dish_id,
            dish_residual,
        });
    }

    let mut sensing_candidates = Vec::new();
    if let Some(tsv_val) = root.get("unknowns_tsv") {
        let tsv_str = tsv_val
            .as_str()
            .ok_or_else(|| map_field("unknowns_tsv must be a string".to_string()))?;
        let parsed = parse_unknowns_tsv(tsv_str)
            .map_err(|e| (exit::REFUSED, "cli-assimilate-unknowns-tsv", e.to_string()))?;
        sensing_candidates.extend(parsed);
    }
    if let Some(cand_val) = root.get("sensing_candidates") {
        let cand_items = cand_val
            .as_array()
            .ok_or_else(|| map_field("sensing_candidates must be an array".to_string()))?;
        for c in cand_items {
            let unknown_id = parse_req_str(c, "unknown_id")
                .map_err(map_field)?
                .to_string();
            let dish_family = parse_req_str(c, "dish_family")
                .map_err(map_field)?
                .to_string();
            let station_id = parse_req_str(c, "station_id")
                .map_err(map_field)?
                .to_string();
            let prompt_kind =
                SensingPromptKind::parse_label(parse_req_str(c, "prompt_kind").map_err(map_field)?)
                    .map_err(|e| map_field(e.to_string()))?;
            let prompt_text = parse_req_str(c, "prompt_text")
                .map_err(map_field)?
                .to_string();
            let base_cost = parse_req_f64(c, "baseline_cost_usd_wk").map_err(map_field)?;
            let base_std = parse_req_f64(c, "baseline_std_usd_wk").map_err(map_field)?;
            let alt_cost = parse_req_f64(c, "alt_cost_usd_wk").map_err(map_field)?;
            let alt_std = parse_req_f64(c, "alt_std_usd_wk").map_err(map_field)?;
            let measurement_reduction =
                parse_opt_f64(c, "measurement_reduction", 0.75).map_err(map_field)?;
            let labor_cost_usd = parse_req_f64(c, "labor_cost_usd").map_err(map_field)?;
            let schedule_slack_minutes =
                parse_req_f64(c, "schedule_slack_minutes").map_err(map_field)?;
            let station_window_minutes =
                parse_opt_f64(c, "station_window_minutes", 60.0).map_err(map_field)?;
            let required_measurement_minutes =
                parse_opt_f64(c, "required_measurement_minutes", 4.0).map_err(map_field)?;

            sensing_candidates.push(UnknownBoundsRow {
                unknown_id,
                dish_family,
                station_id,
                prompt_kind,
                prompt_text,
                decision_alternatives: vec![
                    DesignEstimate::new(
                        "baseline_recipe",
                        base_cost,
                        Uncertainty {
                            numerical: 0.0,
                            statistical: 0.5 * base_std,
                            model: 0.866_025_403_784_438_6 * base_std,
                        },
                    ),
                    DesignEstimate::new(
                        "calibrated_adjustment",
                        alt_cost,
                        Uncertainty {
                            numerical: 0.0,
                            statistical: 0.5 * alt_std,
                            model: 0.866_025_403_784_438_6 * alt_std,
                        },
                    ),
                ],
                target_alternative: "baseline_recipe".to_string(),
                measurement_reduction,
                labor_cost_usd,
                schedule_slack_minutes,
                station_window_minutes,
                required_measurement_minutes,
            });
        }
    }

    let sensing_config = KitchenSensingConfig {
        max_prompts_per_week: parse_opt_usize(&root, "max_prompts_per_week", MAX_WEEKLY_PROMPTS)
            .map_err(map_field)?,
        eol_stop_threshold_usd_per_week: parse_opt_f64(
            &root,
            "eol_stop_threshold_usd_per_week",
            DEFAULT_EOL_STOP_THRESHOLD_USD_PER_WEEK,
        )
        .map_err(map_field)?,
    };

    let output_dir = match root.get("output_dir") {
        None | Some(JsonValue::Null) => None,
        Some(v) => {
            Some(PathBuf::from(v.as_str().ok_or_else(|| {
                map_field("output_dir must be a string".to_string())
            })?))
        }
    };

    Ok(AssimilateRequest {
        config,
        observations,
        sensing_candidates,
        sensing_config,
        output_dir,
    })
}

fn build_and_verify_evidence_package(
    result: &KitchenAssimilationResult,
    sensing: &KitchenSensingPlan,
    req_hash_hex: &str,
) -> Result<(String, String), (u8, &'static str, String)> {
    let lock_hash = hash_bytes(include_bytes!("../../../constellation.lock")).to_hex();
    let provenance = Provenance::new(
        format!("fs-cli/{}+{DRIVER_ID}", env!("CARGO_PKG_VERSION")),
        lock_hash,
    );
    let max_std = result
        .parameters
        .iter()
        .map(|p| p.posterior_std)
        .fold(0.0_f64, f64::max);
    let statement = format!(
        "Nightly kitchen assimilation for site `{}` archetype `{}` (request {req_hash_hex}, digest {}, maturity={}, ingested={}, color={KITCHEN_ASSIMILATION_COLOR_LABEL}, window={}..{}, weekly_prompts={}). {KITCHEN_ASSIMILATION_NO_CLAIM} {SENSING_NO_CERTIFICATION_NOTICE}",
        result.site_id,
        result.archetype_id,
        result.posterior_digest_hex,
        result.maturity.code(),
        result.ingested_observations,
        result.calibration_window_utc,
        result.calibration_expiry_utc,
        sensing.prompts.len()
    );
    let package = EvidencePackage::new(provenance).with_claim(Claim::estimated(
        format!(
            "kitchen.assimilate.{}",
            result.archetype_id.to_ascii_lowercase()
        ),
        statement,
        ESTIMATOR_ID,
        max_std.max(0.0),
    ));
    let pkg_json = package.to_json().map_err(|e| {
        (
            exit::REFUSED,
            "cli-assimilate-package-encode",
            format!("failed to encode format-9 EvidencePackage: {e}"),
        )
    })?;
    let report = fs_checker::check_json(&pkg_json, None, None);
    if !report.passed() {
        return Err((
            exit::REFUSED,
            "cli-assimilate-checker-refused",
            format!(
                "solver-free fs-checker refused assimilation EvidencePackage: {:?}",
                report.findings()
            ),
        ));
    }
    Ok((pkg_json, report.merkle_root().to_hex()))
}

#[allow(clippy::too_many_lines)]
fn render_json_receipt(
    result: &KitchenAssimilationResult,
    sensing: &KitchenSensingPlan,
    merkle_hex: &str,
    receipt_path: &Path,
    pkg_path: &Path,
) -> String {
    let mut out = String::with_capacity(2048);
    out.push_str("{\"schema\":");
    push_json_string(&mut out, RESULT_SCHEMA);
    out.push_str(",\"command\":\"assimilate\",\"status\":\"ok\",\"authority\":");
    push_json_string(&mut out, KITCHEN_ASSIMILATION_AUTHORITY);
    out.push_str(",\"sensing_authority\":");
    push_json_string(&mut out, SENSING_AUTHORITY_TAG);
    out.push_str(",\"no_claim\":");
    push_json_string(&mut out, KITCHEN_ASSIMILATION_NO_CLAIM);
    out.push_str(",\"color\":");
    push_json_string(&mut out, KITCHEN_ASSIMILATION_COLOR_LABEL);
    out.push_str(",\"site_id\":");
    push_json_string(&mut out, &result.site_id);
    out.push_str(",\"archetype_id\":");
    push_json_string(&mut out, &result.archetype_id);
    out.push_str(",\"maturity\":");
    push_json_string(&mut out, result.maturity.code());
    out.push_str(",\"calibration_window_utc\":");
    push_json_string(&mut out, &result.calibration_window_utc);
    out.push_str(",\"calibration_expiry_utc\":");
    push_json_string(&mut out, &result.calibration_expiry_utc);
    out.push_str(",\"posterior_digest\":");
    push_json_string(&mut out, &result.posterior_digest_hex);
    out.push_str(",\"source_package_merkle_root\":");
    push_json_string(&mut out, merkle_hex);
    let _ = write!(
        out,
        ",\"checker\":\"pass\",\"ingested_observations\":{},\"recompile_surrogate_pack_required\":{},\"parameters\":[",
        result.ingested_observations, result.recompile_surrogate_pack_required
    );
    for (i, p) in result.parameters.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"parameter\":");
        push_json_string(&mut out, p.parameter.as_str());
        let _ = write!(
            out,
            ",\"baseline_mean\":{:.6},\"posterior_mean\":{:.6},\"posterior_std\":{:.6},\"min_kalman_gain\":{:.6},\"final_kalman_gain\":{:.6},\"observation_count\":{}}}",
            p.baseline_mean,
            p.posterior_mean,
            p.posterior_std,
            p.min_kalman_gain,
            p.final_kalman_gain,
            p.observation_count
        );
    }
    out.push_str("],\"family_conformal_bands\":[");
    for (i, b) in result.family_bands.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"dish_family\":");
        push_json_string(&mut out, &b.dish_family);
        let _ = write!(
            out,
            ",\"pooled_sample_count\":{},\"distinct_dish_count\":{},\"finite\":{},\"studentized_scale\":{:.6}",
            b.pooled_sample_count, b.distinct_dish_count, b.finite, b.studentized_scale
        );
        if b.finite {
            let _ = write!(out, ",\"half_width\":{:.6}", b.half_width);
        } else {
            out.push_str(",\"half_width\":null");
        }
        out.push('}');
    }
    out.push_str("],\"alerts\":[");
    for (i, a) in result.alerts.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"kind\":");
        push_json_string(&mut out, a.kind.as_str());
        out.push_str(",\"subject\":");
        push_json_string(&mut out, &a.subject);
        let _ = write!(
            out,
            ",\"measured_metric\":{:.6},\"threshold\":{:.6},\"detected_at_elapsed_hours\":{:.3},\"message\":",
            a.measured_metric, a.threshold, a.detected_at_elapsed_hours
        );
        push_json_string(&mut out, &a.message);
        out.push('}');
    }
    let sensing_decision_str = match sensing.decision {
        SensingPlanDecision::Act { .. } => "act",
        SensingPlanDecision::Stop { .. } => "stop",
    };
    out.push_str("],\"sensing_decision\":");
    push_json_string(&mut out, sensing_decision_str);
    let _ = write!(
        out,
        ",\"sensing_total_eol_usd_per_week\":{:.4},\"sensing_stop_threshold_usd_per_week\":{:.4},\"sensing_prompt_count\":{},\"weekly_sensing_prompts\":[",
        sensing.total_eol_usd_per_week,
        sensing.stop_threshold_usd_per_week,
        sensing.prompts.len()
    );
    for (i, pr) in sensing.prompts.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{{\"rank\":{},\"unknown_id\":", pr.rank);
        push_json_string(&mut out, &pr.unknown_id);
        out.push_str(",\"dish_family\":");
        push_json_string(&mut out, &pr.dish_family);
        out.push_str(",\"station_id\":");
        push_json_string(&mut out, &pr.station_id);
        out.push_str(",\"prompt_kind\":");
        push_json_string(&mut out, pr.prompt_kind.as_str());
        out.push_str(",\"prompt_text\":");
        push_json_string(&mut out, &pr.prompt_text);
        let _ = write!(
            out,
            ",\"evpi_reduction_usd_per_week\":{:.4},\"labor_cost_usd\":{:.4},\"schedule_slack_minutes\":{:.2}}}",
            pr.evpi_reduction_usd_per_week, pr.labor_cost_usd, pr.schedule_slack_minutes
        );
    }
    out.push_str("],\"receipt_path\":");
    push_json_string(&mut out, &receipt_path.to_string_lossy());
    out.push_str(",\"package_path\":");
    push_json_string(&mut out, &pkg_path.to_string_lossy());
    out.push_str("}\n");
    out
}

#[allow(clippy::too_many_lines)]
fn assimilate_from_paths(obs_path: &Path, ledger_path: &Path, mode: OutputMode) -> CommandOutput {
    let obs_label = obs_path.to_string_lossy().into_owned();
    let req_text = match read_bounded_utf8(obs_path) {
        Ok(text) => text,
        Err(err) => {
            let diag = Diagnostic::new(
                "assimilate",
                "cli-input-read",
                err,
                "provide a readable UTF-8 observation bundle JSON file",
            )
            .with_subject(&obs_label);
            return refusal(mode, exit::INPUT, &diag, None);
        }
    };
    let req_hash_hex = hash_bytes(req_text.as_bytes()).to_hex();
    let req = match parse_assimilate_request(&req_text) {
        Ok(r) => r,
        Err((exit_code, code, msg)) => {
            let diag =
                Diagnostic::new("assimilate", code, msg, ASSIMILATE_USAGE).with_subject(&obs_label);
            return refusal(mode, exit_code, &diag, None);
        }
    };

    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    let assim_result = pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 72001,
                kernel_id: 72,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        run_nightly_kitchen_assimilation(&req.config, &req.observations, &cx)
    });

    let result = match assim_result {
        Ok(res) => res,
        Err(err) => {
            let (exit_code, code) = match &err {
                AssimilationError::DerivedInputForbidden { .. } => {
                    (exit::REFUSED, "cli-assimilate-derived-forbidden")
                }
                AssimilationError::HoldoutBoundaryViolated { .. } => {
                    (exit::REFUSED, "cli-assimilate-holdout-violated")
                }
                AssimilationError::NonPositiveProcessNoiseFloor { .. } => {
                    (exit::REFUSED, "cli-assimilate-nonpositive-q")
                }
                AssimilationError::OemBrandTokenDetected { .. } => {
                    (exit::REFUSED, "cli-assimilate-law-v-l16-oem-leak")
                }
                AssimilationError::Cancelled => (exit::CANCELLED, "cli-assimilate-cancelled"),
                _ => (exit::REFUSED, "cli-assimilate-failed"),
            };
            let diag = Diagnostic::new("assimilate", code, err.to_string(), ASSIMILATE_USAGE)
                .with_subject(&obs_label);
            return refusal(mode, exit_code, &diag, None);
        }
    };

    let sensing = match plan_weekly_kitchen_sensing(&req.sensing_candidates, &req.sensing_config) {
        Ok(plan) => plan,
        Err(err) => {
            let code = match err {
                fs_voi::kitchen_sensing::KitchenSensingError::OemBrandTokenDetected { .. } => {
                    "cli-assimilate-law-v-l16-oem-leak"
                }
                _ => "cli-assimilate-sensing-refused",
            };
            let diag = Diagnostic::new("assimilate", code, err.to_string(), ASSIMILATE_USAGE)
                .with_subject(&obs_label);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };

    let (pkg_json, merkle_hex) =
        match build_and_verify_evidence_package(&result, &sensing, &req_hash_hex) {
            Ok(v) => v,
            Err((exit_code, code, msg)) => {
                let diag = Diagnostic::new("assimilate", code, msg, ASSIMILATE_USAGE)
                    .with_subject(&obs_label);
                return refusal(mode, exit_code, &diag, None);
            }
        };

    let out_dir = req.output_dir.clone().unwrap_or_else(|| {
        ledger_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
    });
    if let Err(e) = fs::create_dir_all(&out_dir) {
        let diag = Diagnostic::new(
            "assimilate",
            "cli-assimilate-io",
            format!(
                "cannot create output directory `{}`: {e}",
                out_dir.display()
            ),
            "provide a writable ledger/output directory",
        );
        return refusal(mode, exit::INPUT, &diag, None);
    }

    let slug = result.archetype_id.to_ascii_lowercase();
    let receipt_path = out_dir.join(format!("{slug}.assimilation.v1.json"));
    let pkg_path = out_dir.join(format!("{slug}.assimilation.evidence.fspkg"));
    let json_payload =
        render_json_receipt(&result, &sensing, &merkle_hex, &receipt_path, &pkg_path);

    for (path, data) in [
        (&receipt_path, json_payload.as_bytes()),
        (&pkg_path, pkg_json.as_bytes()),
    ] {
        if let Err(e) = fs::write(path, data) {
            let diag = Diagnostic::new(
                "assimilate",
                "cli-assimilate-io",
                format!("cannot write `{}`: {e}", path.display()),
                "verify filesystem permissions",
            );
            return refusal(mode, exit::INPUT, &diag, None);
        }
    }

    let stdout = match mode {
        OutputMode::Json => json_payload,
        OutputMode::Text => {
            let sensing_decision = match sensing.decision {
                SensingPlanDecision::Act { .. } => "act",
                SensingPlanDecision::Stop { .. } => "stop",
            };
            format!(
                "status=ok\ncommand=assimilate\nsite_id={}\narchetype_id={}\ncolor={KITCHEN_ASSIMILATION_COLOR_LABEL}\nauthority={KITCHEN_ASSIMILATION_AUTHORITY}\nmaturity={}\ncalibration_window_utc={}\ncalibration_expiry_utc={}\nposterior_digest={}\nsource_package_merkle_root={merkle_hex}\nchecker=pass\ningested_observations={}\nalert_count={}\nrecompile_surrogate_pack_required={}\nsensing_decision={sensing_decision}\nsensing_prompt_count={}\nreceipt_path={}\npackage_path={}\n",
                escape_text(&result.site_id),
                escape_text(&result.archetype_id),
                result.maturity.code(),
                escape_text(&result.calibration_window_utc),
                escape_text(&result.calibration_expiry_utc),
                result.posterior_digest_hex,
                result.ingested_observations,
                result.alerts.len(),
                result.recompile_surrogate_pack_required,
                sensing.prompts.len(),
                escape_text(&receipt_path.to_string_lossy()),
                escape_text(&pkg_path.to_string_lossy()),
            )
        }
    };

    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}
