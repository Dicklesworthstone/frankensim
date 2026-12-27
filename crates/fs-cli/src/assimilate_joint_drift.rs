//! `frankensim [--json] assimilate joint <spec.json> <ledger.db>` (bead `f85xj.12.6`)
//! and `frankensim [--json] assimilate drift <spec.json> <ledger.db>` (bead `f85xj.12.8`).
//!
//! Exposes `fs-assimilate::joint_inference` (identifiability-gated joint
//! parameter/state/discrepancy inference) and `fs-eproc::lot_drift` (segmented
//! multi-lot/multi-regime anytime-valid drift monitoring) directly on the
//! `frankensim` CLI with format-9 `EvidencePackage` sealing checked by
//! `fs_checker::check`.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Read as _;
use std::path::{Path, PathBuf};

use fs_assimilate::joint_inference::{
    JointInferenceConfig, JointObservation, JointPartition, JointPrior,
    run_identifiability_gated_joint_update,
};
use fs_blake3::hash_bytes;
use fs_eproc::lot_drift::{
    DriftStatus, LotDriftConfig, LotDriftSuite, LotObservation, SegmentKey,
};
use fs_package::{Claim, EvidencePackage, Provenance};

use crate::assimilate_command::parse_opt_str;
use crate::json_read::JsonValue;
use crate::kitchen_opt_command::{only, only_in_list};
use crate::{
    CommandOutput, Diagnostic, MAX_PROJECT_BYTES, OutputMode, RESULT_SCHEMA, escape_text, exit,
    push_json_string, refusal,
};

const JOINT_USAGE: &str = "frankensim [--json] assimilate joint <spec.json> <ledger.db>";
const DRIFT_USAGE: &str = "frankensim [--json] assimilate drift <spec.json> <ledger.db>";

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

fn req_str<'a>(obj: &'a JsonValue, key: &str) -> Result<&'a str, String> {
    obj.get(key)
        .and_then(JsonValue::as_str)
        .ok_or_else(|| format!("missing string field `{key}`"))
}

fn req_f64(obj: &JsonValue, key: &str) -> Result<f64, String> {
    obj.get(key)
        .and_then(JsonValue::as_f64)
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("missing finite number field `{key}`"))
}

fn opt_f64(obj: &JsonValue, key: &str, default: f64) -> Result<f64, String> {
    match obj.get(key) {
        None => Ok(default),
        Some(v) => v
            .as_f64()
            .filter(|x| x.is_finite())
            .ok_or_else(|| format!("field `{key}` must be a finite number")),
    }
}

fn opt_u64(obj: &JsonValue, key: &str, default: u64) -> Result<u64, String> {
    match obj.get(key) {
        None => Ok(default),
        Some(v) => {
            let raw = v
                .number_raw()
                .ok_or_else(|| format!("field `{key}` must be a u64 integer"))?;
            raw.parse::<u64>()
                .map_err(|_| format!("field `{key}` must be a u64 integer, got `{raw}`"))
        }
    }
}

fn opt_bool(obj: &JsonValue, key: &str, default: bool) -> Result<bool, String> {
    match obj.get(key) {
        None => Ok(default),
        Some(JsonValue::Bool(b)) => Ok(*b),
        Some(_) => Err(format!("field `{key}` must be a boolean")),
    }
}

fn parse_str_vec(obj: &JsonValue, key: &str) -> Result<Vec<String>, String> {
    let arr = obj
        .get(key)
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("missing string array `{key}`"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item
            .as_str()
            .ok_or_else(|| format!("element in `{key}` must be a string"))?;
        out.push(s.to_string());
    }
    Ok(out)
}

fn parse_f64_vec(obj: &JsonValue, key: &str) -> Result<Vec<f64>, String> {
    let arr = obj
        .get(key)
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("missing numeric array `{key}`"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let v = item
            .as_f64()
            .filter(|x| x.is_finite())
            .ok_or_else(|| format!("element in `{key}` must be a finite number"))?;
        out.push(v);
    }
    Ok(out)
}

fn parse_bounds_vec(obj: &JsonValue, key: &str) -> Result<Vec<(f64, f64)>, String> {
    let arr = obj
        .get(key)
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("missing bounds array `{key}`"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let pair = item
            .as_array()
            .ok_or_else(|| format!("entry in `{key}` must be [lo, hi]"))?;
        if pair.len() != 2 {
            return Err(format!("entry in `{key}` must have length 2"));
        }
        let lo = pair[0]
            .as_f64()
            .filter(|x| x.is_finite())
            .ok_or_else(|| format!("lower bound in `{key}` must be finite"))?;
        let hi = pair[1]
            .as_f64()
            .filter(|x| x.is_finite())
            .ok_or_else(|| format!("upper bound in `{key}` must be finite"))?;
        out.push((lo, hi));
    }
    Ok(out)
}

fn parse_joint_partition(raw: &str) -> Result<JointPartition, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "calibration" => Ok(JointPartition::Calibration),
        "held-out" | "held_out" | "validation" => Ok(JointPartition::HeldOut),
        other => Err(format!("unknown joint partition `{other}`")),
    }
}

fn parse_joint_observations(
    arr: &[JsonValue],
    default_partition: JointPartition,
) -> Result<Vec<JointObservation>, String> {
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let partition = match parse_opt_str(item, "partition")? {
            Some(s) => parse_joint_partition(s)?,
            None => default_partition,
        };
        out.push(JointObservation {
            observation_id: req_str(item, "observation_id")?.to_string(),
            partition,
            stratum: req_str(item, "stratum")?.to_string(),
            qoi_name: req_str(item, "qoi_name")?.to_string(),
            unit: req_str(item, "unit")?.to_string(),
            prior_pred: req_f64(item, "prior_pred")?,
            observed: req_f64(item, "observed")?,
            obs_sigma: req_f64(item, "obs_sigma")?,
            h_param: parse_f64_vec(item, "h_param")?,
            h_state: parse_f64_vec(item, "h_state")?,
            h_disc: parse_f64_vec(item, "h_disc")?,
        });
    }
    Ok(out)
}

/// Refuse a name `assimilate joint` would pass over, at every object of its request.
fn only_joint_names(root: &JsonValue) -> Result<(), String> {
    let names = ["prior", "config", "calibration", "held_out", "output_dir"];
    only(root, &names, "the request")?;
    parse_opt_str(root, "output_dir")?;
    if let Some(prior) = root.get("prior") {
        let names = [
            "prior_id",
            "param_names",
            "state_names",
            "disc_names",
            "prior_mean",
            "prior_std",
            "param_bounds",
        ];
        only(prior, &names, "`prior`")?;
    }
    if let Some(config) = root.get("config") {
        let names = [
            "separable_pinning",
            "weak_collinearity_cos",
            "confounded_collinearity_cos",
            "predictive_z",
            "nominal_coverage",
            "min_stratum_samples",
        ];
        only(config, &names, "`config`")?;
    }
    let observation = [
        "observation_id",
        "partition",
        "stratum",
        "qoi_name",
        "unit",
        "prior_pred",
        "observed",
        "obs_sigma",
        "h_param",
        "h_state",
        "h_disc",
    ];
    only_in_list(root, "calibration", &observation)?;
    only_in_list(root, "held_out", &observation)
}

/// Refuse a name `assimilate drift` would pass over, at every object of its request.
fn only_drift_names(root: &JsonValue) -> Result<(), String> {
    let names = [
        "suite_id",
        "config",
        "segments",
        "observations",
        "resets",
        "output_dir",
    ];
    only(root, &names, "the request")?;
    parse_opt_str(root, "suite_id")?;
    parse_opt_str(root, "output_dir")?;
    if let Some(config) = root.get("config") {
        let names = [
            "alpha",
            "coverage_nominal_alpha",
            "warning_log_fraction",
            "min_samples",
            "max_consecutive_missing",
            "multiplicity_divisor",
        ];
        only(config, &names, "`config`")?;
    }
    let segment = [
        "lot_id",
        "regime_id",
        "reference_residuals",
        "reference_inputs",
    ];
    only_in_list(root, "segments", &segment)?;
    let observation = [
        "lot_id",
        "regime_id",
        "timestamp_s",
        "prediction_residual",
        "input_feature",
        "interval_covered",
    ];
    only_in_list(root, "observations", &observation)?;
    let reset = [
        "lot_id",
        "regime_id",
        "acknowledgement_id",
        "reset_at_s",
        "fresh_residuals",
        "fresh_inputs",
    ];
    only_in_list(root, "resets", &reset)
}

/// The number `key`; `null` or no field says that it was not measured.
fn measured_number(item: &JsonValue, key: &str) -> Result<Option<f64>, String> {
    match item.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .map(Some)
            .ok_or_else(|| format!("`{key}` must be a number or null")),
    }
}

fn seal_checked_package(
    driver: &str,
    claim_name: String,
    claim_summary: String,
    estimator: &str,
    scalar: f64,
) -> Result<(String, String), String> {
    let constellation_hex = hash_bytes(include_bytes!("../../../constellation.lock")).to_hex();
    let claim = Claim::estimated(claim_name, claim_summary, estimator, scalar);
    let pkg = EvidencePackage::new(Provenance::new(
        format!("fs-cli/{}+{driver}", env!("CARGO_PKG_VERSION")),
        constellation_hex,
    ))
    .with_claim(claim);
    let root = pkg
        .try_merkle_root()
        .map_err(|e| format!("failed to hash package: {e}"))?;
    let json = pkg
        .to_json()
        .map_err(|e| format!("failed to serialize package: {e}"))?;
    let rt = EvidencePackage::from_json(&json)
        .map_err(|e| format!("package roundtrip failed: {e}"))?;
    let check = fs_checker::check(&rt);
    if !check.passed() || check.merkle_root() != root {
        return Err("fs-checker refused sealed package".to_string());
    }
    Ok((json, root.to_hex()))
}

fn slugify(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect()
}

/// Execute `frankensim [--json] assimilate joint <spec.json> <ledger.db>`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub(crate) fn run_joint_from_paths(
    spec_path: &Path,
    ledger_path: &Path,
    mode: OutputMode,
) -> CommandOutput {
    let subject = spec_path.to_string_lossy().into_owned();
    let text = match read_bounded_utf8(spec_path) {
        Ok(t) => t,
        Err(err) => {
            let diag = Diagnostic::new("assimilate", "cli-input-read", err, JOINT_USAGE)
                .with_subject(&subject);
            return refusal(mode, exit::INPUT, &diag, None);
        }
    };
    let root = match JsonValue::parse(&text) {
        Ok(v) if v.as_object().is_some() => v,
        Ok(_) => {
            let diag = Diagnostic::new(
                "assimilate",
                "cli-assimilate-joint-shape",
                "joint inference spec JSON root must be an object",
                JOINT_USAGE,
            )
            .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
        Err(err) => {
            let diag = Diagnostic::new(
                "assimilate",
                "cli-assimilate-joint-json",
                format!("invalid joint spec JSON: {err}"),
                JOINT_USAGE,
            )
            .with_subject(&subject);
            return refusal(mode, exit::INPUT, &diag, None);
        }
    };

    if let Err(msg) = only_joint_names(&root) {
        let diag = Diagnostic::new("assimilate", "cli-assimilate-joint-field", msg, JOINT_USAGE)
            .with_subject(&subject);
        return refusal(mode, exit::REFUSED, &diag, None);
    }
    let prior_obj = match root.get("prior") {
        Some(v) => v,
        None => {
            let diag = Diagnostic::new(
                "assimilate",
                "cli-assimilate-joint-prior",
                "joint spec missing `prior` object",
                JOINT_USAGE,
            )
            .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    let prior = match (
        req_str(prior_obj, "prior_id"),
        parse_str_vec(prior_obj, "param_names"),
        parse_str_vec(prior_obj, "state_names"),
        parse_str_vec(prior_obj, "disc_names"),
        parse_f64_vec(prior_obj, "prior_mean"),
        parse_f64_vec(prior_obj, "prior_std"),
        parse_bounds_vec(prior_obj, "param_bounds"),
    ) {
        (Ok(id), Ok(pn), Ok(sn), Ok(dn), Ok(pm), Ok(ps), Ok(pb)) => JointPrior {
            prior_id: id.to_string(),
            param_names: pn,
            state_names: sn,
            disc_names: dn,
            prior_mean: pm,
            prior_std: ps,
            param_bounds: pb,
        },
        (a, b, c, d, e, f, g) => {
            let msg = a
                .err()
                .or_else(|| b.err())
                .or_else(|| c.err())
                .or_else(|| d.err())
                .or_else(|| e.err())
                .or_else(|| f.err())
                .or_else(|| g.err())
                .unwrap_or_else(|| "invalid prior object".into());
            let diag =
                Diagnostic::new("assimilate", "cli-assimilate-joint-prior", msg, JOINT_USAGE)
                    .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };

    let defaults = JointInferenceConfig::default();
    let cfg = match root.get("config") {
        None => defaults,
        Some(c) => match (
            opt_bool(c, "separable_pinning", defaults.separable_pinning),
            opt_f64(c, "weak_collinearity_cos", defaults.weak_collinearity_cos),
            opt_f64(
                c,
                "confounded_collinearity_cos",
                defaults.confounded_collinearity_cos,
            ),
            opt_f64(c, "predictive_z", defaults.predictive_z),
            opt_f64(c, "nominal_coverage", defaults.nominal_coverage),
            opt_u64(
                c,
                "min_stratum_samples",
                defaults.min_stratum_samples as u64,
            ),
        ) {
            (Ok(sp), Ok(wk), Ok(cf), Ok(pz), Ok(nc), Ok(ms)) => JointInferenceConfig {
                separable_pinning: sp,
                weak_collinearity_cos: wk,
                confounded_collinearity_cos: cf,
                predictive_z: pz,
                nominal_coverage: nc,
                min_stratum_samples: ms as usize,
            },
            _ => {
                let diag = Diagnostic::new(
                    "assimilate",
                    "cli-assimilate-joint-config",
                    "invalid field in `config`",
                    JOINT_USAGE,
                )
                .with_subject(&subject);
                return refusal(mode, exit::REFUSED, &diag, None);
            }
        },
    };

    let cal_arr = match root.get("calibration").and_then(JsonValue::as_array) {
        Some(a) => a,
        None => {
            let diag = Diagnostic::new(
                "assimilate",
                "cli-assimilate-joint-calibration",
                "joint spec missing `calibration` array",
                JOINT_USAGE,
            )
            .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    let held_arr = match root.get("held_out").and_then(JsonValue::as_array) {
        Some(a) => a,
        None => {
            let diag = Diagnostic::new(
                "assimilate",
                "cli-assimilate-joint-held-out",
                "joint spec missing `held_out` array",
                JOINT_USAGE,
            )
            .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };

    let cal_obs = match parse_joint_observations(cal_arr, JointPartition::Calibration) {
        Ok(v) => v,
        Err(msg) => {
            let diag = Diagnostic::new(
                "assimilate",
                "cli-assimilate-joint-calibration",
                msg,
                JOINT_USAGE,
            )
            .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    let held_obs = match parse_joint_observations(held_arr, JointPartition::HeldOut) {
        Ok(v) => v,
        Err(msg) => {
            let diag = Diagnostic::new(
                "assimilate",
                "cli-assimilate-joint-held-out",
                msg,
                JOINT_USAGE,
            )
            .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };

    let receipt = match run_identifiability_gated_joint_update(&prior, &cal_obs, &held_obs, cfg) {
        Ok(r) => r,
        Err(err) => {
            let diag = Diagnostic::new(
                "assimilate",
                "cli-assimilate-joint-error",
                err.to_string(),
                "fix partition leakage, prior dimensions, or collinear observation setup",
            )
            .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };

    let (pkg_json, merkle_hex) = match seal_checked_package(
        "cli.assimilate-joint",
        format!("assimilate.joint.{}", receipt.prior_id),
        format!(
            "Identifiability-gated joint update (prior={}, identifiability={}, admitted={}, \
             held_out_rmse_after={:.6e}, absorption={}).",
            receipt.prior_id,
            receipt.identifiability.as_str(),
            receipt.update_admitted,
            receipt.held_out_rmse_after,
            receipt.error_absorption_detected,
        ),
        "cli.assimilate-joint/v1",
        receipt.held_out_rmse_after,
    ) {
        Ok(pair) => pair,
        Err(err) => {
            let diag = Diagnostic::new("assimilate", "cli-assimilate-package", err, JOINT_USAGE)
                .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };

    let out_dir = root
        .get("output_dir")
        .and_then(JsonValue::as_str)
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            ledger_path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
        });
    if let Err(e) = fs::create_dir_all(&out_dir) {
        let diag = Diagnostic::new(
            "assimilate",
            "cli-assimilate-io",
            format!("cannot create output dir `{}`: {e}", out_dir.display()),
            JOINT_USAGE,
        )
        .with_subject(&subject);
        return refusal(mode, exit::INPUT, &diag, None);
    }
    let slug = slugify(&receipt.prior_id);
    let report_path = out_dir.join(format!("{slug}.joint-update.v1.json"));
    let pkg_path = out_dir.join(format!("{slug}.joint-update.evidence.fspkg"));

    let mut json_out = String::with_capacity(1024);
    json_out.push_str("{\"schema\":");
    push_json_string(&mut json_out, RESULT_SCHEMA);
    json_out.push_str(",\"command\":\"assimilate joint\",\"status\":");
    push_json_string(
        &mut json_out,
        if receipt.update_admitted {
            "ok"
        } else {
            "refused"
        },
    );
    json_out.push_str(",\"prior_id\":");
    push_json_string(&mut json_out, &receipt.prior_id);
    json_out.push_str(",\"identifiability\":");
    push_json_string(&mut json_out, receipt.identifiability.as_str());
    let _ = write!(
        json_out,
        ",\"update_admitted\":{},\"error_absorption_detected\":{},\"cal_rmse_before\":{:.17e},\"cal_rmse_after\":{:.17e},\"held_out_rmse_before\":{:.17e},\"held_out_rmse_after\":{:.17e},\"empirical_coverage\":{:.17e},\"receipt_digest\":",
        receipt.update_admitted,
        receipt.error_absorption_detected,
        receipt.cal_rmse_before,
        receipt.cal_rmse_after,
        receipt.held_out_rmse_before,
        receipt.held_out_rmse_after,
        receipt.coverage_report.aggregate.empirical_rate,
    );
    push_json_string(&mut json_out, &receipt.receipt_digest.to_hex());
    json_out.push_str(",\"package_merkle_root\":");
    push_json_string(&mut json_out, &merkle_hex);
    json_out.push_str(",\"checker\":\"pass\",\"posterior_mean\":[");
    for (i, v) in receipt.posterior_mean.iter().enumerate() {
        if i > 0 {
            json_out.push(',');
        }
        let _ = write!(json_out, "{v:.17e}");
    }
    json_out.push_str("],\"refusal_reasons\":[");
    for (i, r) in receipt.refusal_reasons.iter().enumerate() {
        if i > 0 {
            json_out.push(',');
        }
        push_json_string(&mut json_out, r);
    }
    json_out.push_str("],\"report_path\":");
    push_json_string(&mut json_out, &report_path.to_string_lossy());
    json_out.push_str(",\"package_path\":");
    push_json_string(&mut json_out, &pkg_path.to_string_lossy());
    let _ = write!(
        json_out,
        ",\"coverage_report\":{}}}\n",
        receipt.coverage_report.to_canonical_json()
    );

    for (path, data) in [
        (&report_path, json_out.as_bytes()),
        (&pkg_path, pkg_json.as_bytes()),
    ] {
        if let Err(e) = fs::write(path, data) {
            let diag = Diagnostic::new(
                "assimilate",
                "cli-assimilate-io",
                format!("cannot write `{}`: {e}", path.display()),
                JOINT_USAGE,
            )
            .with_subject(&subject);
            return refusal(mode, exit::INPUT, &diag, None);
        }
    }

    let stdout = match mode {
        OutputMode::Json => json_out,
        OutputMode::Text => format!(
            "status={}\ncommand=assimilate joint\nprior_id={}\nidentifiability={}\nupdate_admitted={}\nerror_absorption_detected={}\nheld_out_rmse_before={:.6e}\nheld_out_rmse_after={:.6e}\nreceipt_digest={}\npackage_merkle_root={merkle_hex}\nchecker=pass\nreport_path={}\npackage_path={}\n",
            if receipt.update_admitted { "ok" } else { "refused" },
            escape_text(&receipt.prior_id),
            receipt.identifiability.as_str(),
            receipt.update_admitted,
            receipt.error_absorption_detected,
            receipt.held_out_rmse_before,
            receipt.held_out_rmse_after,
            receipt.receipt_digest.to_hex(),
            escape_text(&report_path.to_string_lossy()),
            escape_text(&pkg_path.to_string_lossy()),
        ),
    };
    let stderr = if receipt.update_admitted {
        String::new()
    } else {
        crate::format_diagnostic(
            mode,
            &Diagnostic::new(
                "assimilate",
                "cli-assimilate-joint-refused",
                format!(
                    "joint update refused ({}): {}",
                    receipt.identifiability.as_str(),
                    receipt.refusal_reasons.join("; ")
                ),
                "resolve parameter/discrepancy confounding, held-out absorption, or coverage failure",
            )
            .with_subject(&receipt.prior_id),
        )
    };
    CommandOutput {
        exit_code: if receipt.update_admitted {
            exit::SUCCESS
        } else {
            exit::REFUSED
        },
        stdout,
        stderr,
    }
}

/// Execute `frankensim [--json] assimilate drift <spec.json> <ledger.db>`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub(crate) fn run_drift_from_paths(
    spec_path: &Path,
    ledger_path: &Path,
    mode: OutputMode,
) -> CommandOutput {
    let subject = spec_path.to_string_lossy().into_owned();
    let text = match read_bounded_utf8(spec_path) {
        Ok(t) => t,
        Err(err) => {
            let diag = Diagnostic::new("assimilate", "cli-input-read", err, DRIFT_USAGE)
                .with_subject(&subject);
            return refusal(mode, exit::INPUT, &diag, None);
        }
    };
    let root = match JsonValue::parse(&text) {
        Ok(v) if v.as_object().is_some() => v,
        Ok(_) => {
            let diag = Diagnostic::new(
                "assimilate",
                "cli-assimilate-drift-shape",
                "drift spec JSON root must be an object",
                DRIFT_USAGE,
            )
            .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
        Err(err) => {
            let diag = Diagnostic::new(
                "assimilate",
                "cli-assimilate-drift-json",
                format!("invalid drift spec JSON: {err}"),
                DRIFT_USAGE,
            )
            .with_subject(&subject);
            return refusal(mode, exit::INPUT, &diag, None);
        }
    };

    if let Err(msg) = only_drift_names(&root) {
        let diag = Diagnostic::new("assimilate", "cli-assimilate-drift-field", msg, DRIFT_USAGE)
            .with_subject(&subject);
        return refusal(mode, exit::REFUSED, &diag, None);
    }
    let suite_id = root
        .get("suite_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("lot-drift-monitor")
        .to_string();
    let defaults = LotDriftConfig::default();
    let cfg = match root.get("config") {
        None => defaults,
        Some(c) => match (
            opt_f64(c, "alpha", defaults.alpha),
            opt_f64(
                c,
                "coverage_nominal_alpha",
                defaults.coverage_nominal_alpha,
            ),
            opt_f64(c, "warning_log_fraction", defaults.warning_log_fraction),
            opt_u64(c, "min_samples", defaults.min_samples),
            opt_u64(c, "max_consecutive_missing", defaults.max_consecutive_missing),
            opt_u64(
                c,
                "multiplicity_divisor",
                defaults.multiplicity_divisor as u64,
            ),
        ) {
            (Ok(a), Ok(ca), Ok(wf), Ok(ms), Ok(mcm), Ok(md)) => LotDriftConfig {
                alpha: a,
                coverage_nominal_alpha: ca,
                warning_log_fraction: wf,
                min_samples: ms,
                max_consecutive_missing: mcm,
                multiplicity_divisor: md as usize,
            },
            _ => {
                let diag = Diagnostic::new(
                    "assimilate",
                    "cli-assimilate-drift-config",
                    "invalid field in drift `config`",
                    DRIFT_USAGE,
                )
                .with_subject(&subject);
                return refusal(mode, exit::REFUSED, &diag, None);
            }
        },
    };

    let mut suite = match LotDriftSuite::try_new(cfg) {
        Ok(s) => s,
        Err(err) => {
            let diag = Diagnostic::new(
                "assimilate",
                "cli-assimilate-drift-config",
                err.to_string(),
                DRIFT_USAGE,
            )
            .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };

    let seg_arr = match root.get("segments").and_then(JsonValue::as_array) {
        Some(a) if !a.is_empty() => a,
        _ => {
            let diag = Diagnostic::new(
                "assimilate",
                "cli-assimilate-drift-segments",
                "drift spec requires non-empty `segments` array",
                DRIFT_USAGE,
            )
            .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    for seg in seg_arr {
        let key = match (req_str(seg, "lot_id"), req_str(seg, "regime_id")) {
            (Ok(lot), Ok(reg)) => match SegmentKey::try_new(lot, reg) {
                Ok(k) => k,
                Err(err) => {
                    let diag = Diagnostic::new(
                        "assimilate",
                        "cli-assimilate-drift-segment",
                        err.to_string(),
                        DRIFT_USAGE,
                    )
                    .with_subject(&subject);
                    return refusal(mode, exit::REFUSED, &diag, None);
                }
            },
            _ => {
                let diag = Diagnostic::new(
                    "assimilate",
                    "cli-assimilate-drift-segment",
                    "each segment requires string `lot_id` and `regime_id`",
                    DRIFT_USAGE,
                )
                .with_subject(&subject);
                return refusal(mode, exit::REFUSED, &diag, None);
            }
        };
        let ref_res = match parse_f64_vec(seg, "reference_residuals") {
            Ok(v) => v,
            Err(msg) => {
                let diag = Diagnostic::new(
                    "assimilate",
                    "cli-assimilate-drift-reference",
                    msg,
                    DRIFT_USAGE,
                )
                .with_subject(&subject);
                return refusal(mode, exit::REFUSED, &diag, None);
            }
        };
        let ref_in = match parse_f64_vec(seg, "reference_inputs") {
            Ok(v) => v,
            Err(msg) => {
                let diag = Diagnostic::new(
                    "assimilate",
                    "cli-assimilate-drift-reference",
                    msg,
                    DRIFT_USAGE,
                )
                .with_subject(&subject);
                return refusal(mode, exit::REFUSED, &diag, None);
            }
        };
        if let Err(err) = suite.register_segment(key, ref_res, ref_in) {
            let diag = Diagnostic::new(
                "assimilate",
                "cli-assimilate-drift-segment",
                err.to_string(),
                DRIFT_USAGE,
            )
            .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    }

    let obs_arr = root
        .get("observations")
        .and_then(JsonValue::as_array)
        .unwrap_or(&[]);
    let mut parsed_obs = Vec::with_capacity(obs_arr.len());
    for item in obs_arr {
        let key = match (req_str(item, "lot_id"), req_str(item, "regime_id")) {
            (Ok(lot), Ok(reg)) => match SegmentKey::try_new(lot, reg) {
                Ok(k) => k,
                Err(err) => {
                    let diag = Diagnostic::new(
                        "assimilate",
                        "cli-assimilate-drift-obs",
                        err.to_string(),
                        DRIFT_USAGE,
                    )
                    .with_subject(&subject);
                    return refusal(mode, exit::REFUSED, &diag, None);
                }
            },
            _ => {
                let diag = Diagnostic::new(
                    "assimilate",
                    "cli-assimilate-drift-obs",
                    "each observation requires string `lot_id` and `regime_id`",
                    DRIFT_USAGE,
                )
                .with_subject(&subject);
                return refusal(mode, exit::REFUSED, &diag, None);
            }
        };
        let timestamp_s = match req_f64(item, "timestamp_s") {
            Ok(t) => t,
            Err(msg) => {
                let diag =
                    Diagnostic::new("assimilate", "cli-assimilate-drift-obs", msg, DRIFT_USAGE)
                        .with_subject(&subject);
                return refusal(mode, exit::REFUSED, &diag, None);
            }
        };
        let (prediction_residual, input_feature) = match (
            measured_number(item, "prediction_residual"),
            measured_number(item, "input_feature"),
        ) {
            (Ok(residual), Ok(feature)) => (residual, feature),
            (Err(msg), _) | (_, Err(msg)) => {
                let diag =
                    Diagnostic::new("assimilate", "cli-assimilate-drift-obs", msg, DRIFT_USAGE)
                        .with_subject(&subject);
                return refusal(mode, exit::REFUSED, &diag, None);
            }
        };
        let interval_covered = match item.get("interval_covered") {
            None | Some(JsonValue::Null) => None,
            Some(JsonValue::Bool(b)) => Some(*b),
            Some(_) => {
                let diag = Diagnostic::new(
                    "assimilate",
                    "cli-assimilate-drift-obs",
                    "interval_covered must be boolean or null",
                    DRIFT_USAGE,
                )
                .with_subject(&subject);
                return refusal(mode, exit::REFUSED, &diag, None);
            }
        };
        parsed_obs.push(LotObservation {
            segment: key,
            timestamp_s,
            prediction_residual,
            input_feature,
            interval_covered,
        });
    }

    let mut max_log_e = 0.0_f64;
    let mut any_drift_or_fault = false;
    let mid = parsed_obs.len() / 2;
    let mut suite_twin = suite.clone();
    for (idx, obs) in parsed_obs.iter().enumerate() {
        let verdict = match suite.observe(obs) {
            Ok(v) => v,
            Err(err) => {
                let diag = Diagnostic::new(
                    "assimilate",
                    "cli-assimilate-drift-observe-refused",
                    err.to_string(),
                    "ensure monotonic timestamps and registered segment keys",
                )
                .with_subject(&subject);
                return refusal(mode, exit::REFUSED, &diag, None);
            }
        };
        if idx == mid {
            let ckpt = suite_twin.checkpoint();
            suite_twin = LotDriftSuite::restore(ckpt);
        }
        let _ = suite_twin.observe(obs);
        max_log_e = max_log_e
            .max(verdict.residual_log_e)
            .max(verdict.input_log_e)
            .max(verdict.coverage_log_e);
        if matches!(verdict.status, DriftStatus::Drift | DriftStatus::SensorFault) {
            any_drift_or_fault = true;
        }
    }
    let checkpoint_bit_identical = suite.to_canonical_json() == suite_twin.to_canonical_json();

    // Apply any explicit operator acknowledge_and_reset directives.
    if let Some(resets) = root.get("resets").and_then(JsonValue::as_array) {
        for r in resets {
            let key = match (req_str(r, "lot_id"), req_str(r, "regime_id")) {
                (Ok(lot), Ok(reg)) => match SegmentKey::try_new(lot, reg) {
                    Ok(k) => k,
                    Err(err) => {
                        let diag = Diagnostic::new(
                            "assimilate",
                            "cli-assimilate-drift-reset",
                            err.to_string(),
                            DRIFT_USAGE,
                        )
                        .with_subject(&subject);
                        return refusal(mode, exit::REFUSED, &diag, None);
                    }
                },
                _ => {
                    let diag = Diagnostic::new(
                        "assimilate",
                        "cli-assimilate-drift-reset",
                        "reset requires string `lot_id` and `regime_id`",
                        DRIFT_USAGE,
                    )
                    .with_subject(&subject);
                    return refusal(mode, exit::REFUSED, &diag, None);
                }
            };
            let ack = match req_str(r, "acknowledgement_id") {
                Ok(s) => s,
                Err(msg) => {
                    let diag = Diagnostic::new(
                        "assimilate",
                        "cli-assimilate-drift-reset",
                        msg,
                        DRIFT_USAGE,
                    )
                    .with_subject(&subject);
                    return refusal(mode, exit::REFUSED, &diag, None);
                }
            };
            let reset_at_s = match req_f64(r, "reset_at_s") {
                Ok(t) => t,
                Err(msg) => {
                    let diag = Diagnostic::new(
                        "assimilate",
                        "cli-assimilate-drift-reset",
                        msg,
                        DRIFT_USAGE,
                    )
                    .with_subject(&subject);
                    return refusal(mode, exit::REFUSED, &diag, None);
                }
            };
            let fresh_res = match parse_f64_vec(r, "fresh_residuals") {
                Ok(v) => v,
                Err(msg) => {
                    let diag = Diagnostic::new(
                        "assimilate",
                        "cli-assimilate-drift-reset",
                        msg,
                        DRIFT_USAGE,
                    )
                    .with_subject(&subject);
                    return refusal(mode, exit::REFUSED, &diag, None);
                }
            };
            let fresh_in = match parse_f64_vec(r, "fresh_inputs") {
                Ok(v) => v,
                Err(msg) => {
                    let diag = Diagnostic::new(
                        "assimilate",
                        "cli-assimilate-drift-reset",
                        msg,
                        DRIFT_USAGE,
                    )
                    .with_subject(&subject);
                    return refusal(mode, exit::REFUSED, &diag, None);
                }
            };
            if let Err(err) = suite.acknowledge_and_reset(&key, ack, reset_at_s, fresh_res, fresh_in)
            {
                let diag = Diagnostic::new(
                    "assimilate",
                    "cli-assimilate-drift-reset",
                    err.to_string(),
                    DRIFT_USAGE,
                )
                .with_subject(&subject);
                return refusal(mode, exit::REFUSED, &diag, None);
            }
        }
    }

    let active_staleness = suite.active_staleness_receipts();
    let reset_count = suite.reset_audit_history().len();
    let (pkg_json, merkle_hex) = match seal_checked_package(
        "cli.assimilate-drift",
        format!("assimilate.drift.{suite_id}"),
        format!(
            "Segmented lot/regime drift monitor (suite={suite_id}, max_log_e={max_log_e:.6}, \
             active_staleness={}, resets={}, checkpoint_bit_identical={checkpoint_bit_identical}).",
            active_staleness.len(),
            reset_count,
        ),
        "cli.assimilate-drift/v1",
        max_log_e,
    ) {
        Ok(pair) => pair,
        Err(err) => {
            let diag = Diagnostic::new("assimilate", "cli-assimilate-package", err, DRIFT_USAGE)
                .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };

    let out_dir = root
        .get("output_dir")
        .and_then(JsonValue::as_str)
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            ledger_path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
        });
    if let Err(e) = fs::create_dir_all(&out_dir) {
        let diag = Diagnostic::new(
            "assimilate",
            "cli-assimilate-io",
            format!("cannot create output dir `{}`: {e}", out_dir.display()),
            DRIFT_USAGE,
        )
        .with_subject(&subject);
        return refusal(mode, exit::INPUT, &diag, None);
    }
    let slug = slugify(&suite_id);
    let report_path = out_dir.join(format!("{slug}.lot-drift.v1.json"));
    let pkg_path = out_dir.join(format!("{slug}.lot-drift.evidence.fspkg"));

    let mut json_out = String::with_capacity(1024);
    json_out.push_str("{\"schema\":");
    push_json_string(&mut json_out, RESULT_SCHEMA);
    json_out.push_str(",\"command\":\"assimilate drift\",\"status\":\"ok\",\"suite_id\":");
    push_json_string(&mut json_out, &suite_id);
    let _ = write!(
        json_out,
        ",\"max_log_e_value\":{max_log_e:.17e},\"drift_log_threshold\":{:.17e},\"active_staleness_count\":{},\"any_drift_or_fault\":{any_drift_or_fault},\"reset_audit_count\":{reset_count},\"checkpoint_bit_identical\":{checkpoint_bit_identical},\"package_merkle_root\":",
        suite.drift_log_threshold(),
        active_staleness.len(),
    );
    push_json_string(&mut json_out, &merkle_hex);
    json_out.push_str(",\"checker\":\"pass\",\"report_path\":");
    push_json_string(&mut json_out, &report_path.to_string_lossy());
    json_out.push_str(",\"package_path\":");
    push_json_string(&mut json_out, &pkg_path.to_string_lossy());
    let _ = write!(json_out, ",\"suite\":{}}}\n", suite.to_canonical_json());

    for (path, data) in [
        (&report_path, json_out.as_bytes()),
        (&pkg_path, pkg_json.as_bytes()),
    ] {
        if let Err(e) = fs::write(path, data) {
            let diag = Diagnostic::new(
                "assimilate",
                "cli-assimilate-io",
                format!("cannot write `{}`: {e}", path.display()),
                DRIFT_USAGE,
            )
            .with_subject(&subject);
            return refusal(mode, exit::INPUT, &diag, None);
        }
    }

    let stdout = match mode {
        OutputMode::Json => json_out,
        OutputMode::Text => format!(
            "status=ok\ncommand=assimilate drift\nsuite_id={}\nmax_log_e_value={max_log_e:.6}\nactive_staleness_count={}\nany_drift_or_fault={any_drift_or_fault}\nreset_audit_count={reset_count}\ncheckpoint_bit_identical={checkpoint_bit_identical}\npackage_merkle_root={merkle_hex}\nchecker=pass\nreport_path={}\npackage_path={}\n",
            escape_text(&suite_id),
            active_staleness.len(),
            escape_text(&report_path.to_string_lossy()),
            escape_text(&pkg_path.to_string_lossy()),
        ),
    };
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}
