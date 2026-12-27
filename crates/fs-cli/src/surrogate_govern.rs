//! `frankensim [--json] surrogate govern <spec.json> <ledger.db>`
//! (beads `frankensim-extreal-program-f85xj.14.1`, `.14.2`, `.14.3`).
//!
//! Exposes `fs-surrogate::{card, metrics}` directly through the `frankensim` CLI:
//! 1. Validates and registers [`LearnedComponentCard`] in [`LearnedComponentRegistry`]
//!    (enforcing direct & transitive validation-partition taint refusal, non-zero
//!    digests, validity domain, and named fallback/escalation policies).
//! 2. Computes per-stratum decisive metrics via [`compute_decisive_metrics`]
//!    (false-safe rate, exact Clopper-Pearson band coverage, OOD detection rate,
//!    incorrect non-escalation rate, censoring honesty) and enforces
//!    [`LearnedComponentRegistry::check_live_standing`].
//! 3. Seals a solver-free format-9 [`EvidencePackage`] verified by
//!    [`fs_checker::check`] and writes canonical governance artifacts.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Read as _;
use std::path::{Path, PathBuf};

use fs_blake3::hash_bytes;
use fs_evidence::{ProvenanceHash, ValidityDomain};
use fs_package::{Claim, EvidencePackage, Provenance};
use fs_surrogate::card::{
    CalibrationStatus, DataPartitionRole, DatasetBinding, EscalationPolicy, LearnedComponentCard,
    LearnedComponentKind, LearnedComponentRegistry, MetricWithUncertainty, OodAction,
    PhysicsResidualCheck,
};
use fs_surrogate::metrics::{
    DecisionEvent, DomainPosition, MetricThresholds, SurrogateDecisionKind, TruthOutcome,
    compute_decisive_metrics,
};

use crate::assimilate_command::parse_opt_str;
use crate::json_read::JsonValue;
use crate::kitchen_opt_command::{only, only_in_list};
use crate::{
    CommandOutput, Diagnostic, MAX_PROJECT_BYTES, OutputMode, RESULT_SCHEMA, escape_text, exit,
    push_json_string, refusal,
};

const GOVERN_USAGE: &str = "frankensim [--json] surrogate govern <spec.json> <ledger.db>";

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

fn req_u64(obj: &JsonValue, key: &str) -> Result<u64, String> {
    let raw = obj
        .get(key)
        .and_then(JsonValue::number_raw)
        .ok_or_else(|| format!("missing unsigned integer field `{key}`"))?;
    raw.parse::<u64>()
        .map_err(|_| format!("field `{key}` must be a u64 integer, got `{raw}`"))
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

fn req_bool(obj: &JsonValue, key: &str) -> Result<bool, String> {
    match obj.get(key) {
        Some(JsonValue::Bool(b)) => Ok(*b),
        _ => Err(format!("missing boolean field `{key}`")),
    }
}

fn parse_hash(obj: &JsonValue, key: &str) -> Result<ProvenanceHash, String> {
    match obj.get(key) {
        Some(JsonValue::Str(s)) => {
            if let Some(rest) = s.strip_prefix("0x") {
                u64::from_str_radix(rest, 16)
                    .map(ProvenanceHash)
                    .map_err(|_| format!("invalid hex ProvenanceHash `{s}` for `{key}`"))
            } else {
                Ok(ProvenanceHash::of_bytes(s.as_bytes()))
            }
        }
        Some(v) => {
            let raw = v
                .number_raw()
                .ok_or_else(|| format!("field `{key}` must be a digest string or u64"))?;
            raw.parse::<u64>()
                .map(ProvenanceHash)
                .map_err(|_| format!("invalid u64 digest `{raw}` for `{key}`"))
        }
        None => Err(format!("missing digest field `{key}`")),
    }
}

fn parse_string_array(obj: &JsonValue, key: &str) -> Result<Vec<String>, String> {
    let arr = obj
        .get(key)
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("missing string array `{key}`"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item
            .as_str()
            .ok_or_else(|| format!("entry in `{key}` must be a string"))?;
        out.push(s.to_string());
    }
    Ok(out)
}

fn parse_opt_string_array(obj: &JsonValue, key: &str) -> Result<Vec<String>, String> {
    match obj.get(key) {
        None => Ok(Vec::new()),
        Some(_) => parse_string_array(obj, key),
    }
}

fn parse_pairs(obj: &JsonValue, key: &str) -> Result<Vec<(String, String)>, String> {
    let arr = obj
        .get(key)
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("missing pair array `{key}`"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let pair = item
            .as_array()
            .ok_or_else(|| format!("entry in `{key}` must be a 2-element [name, unit] array"))?;
        if pair.len() != 2 {
            return Err(format!("entry in `{key}` must have exactly 2 elements"));
        }
        let a = pair[0]
            .as_str()
            .ok_or_else(|| format!("first element of `{key}` pair must be a string"))?;
        let b = pair[1]
            .as_str()
            .ok_or_else(|| format!("second element of `{key}` pair must be a string"))?;
        out.push((a.to_string(), b.to_string()));
    }
    Ok(out)
}

fn parse_kind(raw: &str) -> Result<LearnedComponentKind, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "surrogate" => Ok(LearnedComponentKind::Surrogate),
        "reduced-order-model" | "rom" => Ok(LearnedComponentKind::ReducedOrderModel),
        "warm-start-predictor" => Ok(LearnedComponentKind::WarmStartPredictor),
        "selector-policy" => Ok(LearnedComponentKind::SelectorPolicy),
        "anomaly-detector" => Ok(LearnedComponentKind::AnomalyDetector),
        "neural-operator" => Ok(LearnedComponentKind::NeuralOperator),
        "classifier-ranker" => Ok(LearnedComponentKind::ClassifierRanker),
        other => Err(format!("unknown learned component kind `{other}`")),
    }
}

fn parse_role(raw: &str) -> Result<DataPartitionRole, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "training" => Ok(DataPartitionRole::Training),
        "calibration" => Ok(DataPartitionRole::Calibration),
        "validation" => Ok(DataPartitionRole::Validation),
        "blind-holdout" => Ok(DataPartitionRole::BlindHoldout),
        other => Err(format!("unknown partition role `{other}`")),
    }
}

fn parse_ood_action(raw: &str) -> Result<OodAction, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "escalate-to-certified" => Ok(OodAction::EscalateToCertified),
        "abstain-and-refuse" => Ok(OodAction::AbstainAndRefuse),
        "fallback-to-coarse-model" => Ok(OodAction::FallbackToCoarseModel),
        other => Err(format!("unknown ood_action `{other}`")),
    }
}

fn parse_datasets(obj: &JsonValue, key: &str) -> Result<Vec<DatasetBinding>, String> {
    let arr = obj
        .get(key)
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("missing dataset array `{key}`"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(DatasetBinding {
            dataset_id: req_str(item, "dataset_id")?.to_string(),
            partition: parse_role(req_str(item, "partition")?)?,
            sample_count: usize::try_from(req_u64(item, "sample_count")?)
                .map_err(|_| "sample_count overflow".to_string())?,
            content_digest: parse_hash(item, "content_digest")?,
            parent_taint_ids: parse_opt_string_array(item, "parent_taint_ids")?,
        });
    }
    Ok(out)
}

fn parse_metrics_list(obj: &JsonValue, key: &str) -> Result<Vec<MetricWithUncertainty>, String> {
    let arr = obj
        .get(key)
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("missing metrics array `{key}`"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let half_width = match item.get("half_width") {
            None | Some(JsonValue::Null) => None,
            Some(v) => Some(
                v.as_f64()
                    .filter(|x| x.is_finite())
                    .ok_or_else(|| "metric half_width must be finite or null".to_string())?,
            ),
        };
        out.push(MetricWithUncertainty {
            name: req_str(item, "name")?.to_string(),
            value: req_f64(item, "value")?,
            half_width,
            unit: req_str(item, "unit")?.to_string(),
        });
    }
    Ok(out)
}

fn parse_card(obj: &JsonValue) -> Result<LearnedComponentCard, String> {
    let mut validity_domain = ValidityDomain::unconstrained();
    if let Some(axes) = obj.get("validity_axes").and_then(JsonValue::as_array) {
        for ax in axes {
            let name = req_str(ax, "axis")?;
            let lo = req_f64(ax, "lo")?;
            let hi = req_f64(ax, "hi")?;
            validity_domain = validity_domain.with(name, lo, hi);
        }
    }

    let cal_obj = obj
        .get("calibration")
        .ok_or_else(|| "card missing `calibration` object".to_string())?;
    let calibration = match req_str(cal_obj, "status")? {
        "calibrated" => CalibrationStatus::Calibrated {
            coverage_target: req_f64(cal_obj, "coverage_target")?,
            empirical_coverage: req_f64(cal_obj, "empirical_coverage")?,
            calibration_samples: usize::try_from(req_u64(cal_obj, "calibration_samples")?)
                .map_err(|_| "calibration_samples overflow".to_string())?,
            evidence_ref: req_str(cal_obj, "evidence_ref")?.to_string(),
        },
        "unstated" => CalibrationStatus::Unstated {
            reason: req_str(cal_obj, "reason")?.to_string(),
        },
        other => return Err(format!("unknown calibration.status `{other}`")),
    };

    let phys_obj = obj
        .get("physics_residual")
        .ok_or_else(|| "card missing `physics_residual` object".to_string())?;
    let physics_residual = match req_str(phys_obj, "status")? {
        "measured" => PhysicsResidualCheck::Measured {
            invariant: req_str(phys_obj, "invariant")?.to_string(),
            max_residual: req_f64(phys_obj, "max_residual")?,
            unit: req_str(phys_obj, "unit")?.to_string(),
            tolerance: req_f64(phys_obj, "tolerance")?,
        },
        "not-applicable" => PhysicsResidualCheck::NotApplicable {
            reason: req_str(phys_obj, "reason")?.to_string(),
        },
        other => return Err(format!("unknown physics_residual.status `{other}`")),
    };

    let esc_obj = obj
        .get("escalation")
        .ok_or_else(|| "card missing `escalation` object".to_string())?;
    let escalation = EscalationPolicy {
        ood_action: parse_ood_action(req_str(esc_obj, "ood_action")?)?,
        fallback_target: req_str(esc_obj, "fallback_target")?.to_string(),
        max_band_half_width: req_f64(esc_obj, "max_band_half_width")?,
        mandatory_audit_fraction: req_f64(esc_obj, "mandatory_audit_fraction")?,
    };

    Ok(LearnedComponentCard {
        id: req_str(obj, "id")?.to_string(),
        version: req_str(obj, "version")?.to_string(),
        kind: parse_kind(req_str(obj, "kind")?)?,
        purpose: req_str(obj, "purpose")?.to_string(),
        architecture: req_str(obj, "architecture")?.to_string(),
        license: req_str(obj, "license")?.to_string(),
        seed: opt_u64(obj, "seed", 1)?,
        preprocessing: req_str(obj, "preprocessing")?.to_string(),
        input_features: parse_pairs(obj, "input_features")?,
        target_outputs: parse_pairs(obj, "target_outputs")?,
        forbidden_uses: parse_string_array(obj, "forbidden_uses")?,
        known_failures: parse_string_array(obj, "known_failures")?,
        consumers: parse_string_array(obj, "consumers")?,
        validity_domain,
        training_datasets: parse_datasets(obj, "training_datasets")?,
        evaluation_datasets: parse_datasets(obj, "evaluation_datasets")?,
        calibration_metrics: parse_metrics_list(obj, "calibration_metrics")?,
        held_out_metrics: parse_metrics_list(obj, "held_out_metrics")?,
        calibration,
        physics_residual,
        drift_channel_refs: parse_opt_string_array(obj, "drift_channel_refs")?,
        escalation,
        artifact_digest: parse_hash(obj, "artifact_digest")?,
    })
}

fn parse_domain_pos(raw: &str) -> Result<DomainPosition, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "in-domain" => Ok(DomainPosition::InDomain),
        "near-boundary" => Ok(DomainPosition::NearBoundary),
        "out-of-domain" => Ok(DomainPosition::OutOfDomain),
        other => Err(format!("unknown domain_position `{other}`")),
    }
}

fn parse_decision_kind(raw: &str) -> Result<SurrogateDecisionKind, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "use-surrogate" => Ok(SurrogateDecisionKind::UseSurrogate),
        "escalate" => Ok(SurrogateDecisionKind::Escalate),
        "abstain" => Ok(SurrogateDecisionKind::Abstain),
        other => Err(format!("unknown decision `{other}`")),
    }
}

fn parse_events(
    arr: &[JsonValue],
    component_id: &str,
    card_version: &str,
    card_digest: ProvenanceHash,
) -> Result<Vec<DecisionEvent>, String> {
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let decision = parse_decision_kind(req_str(item, "decision")?)?;
        let band_half_width = match item.get("band_half_width") {
            None | Some(JsonValue::Null) if decision != SurrogateDecisionKind::UseSurrogate => {
                f64::INFINITY
            }
            _ => req_f64(item, "band_half_width")?,
        };
        out.push(DecisionEvent {
            decision_id: req_str(item, "decision_id")?.to_string(),
            component_id: component_id.to_string(),
            card_version: card_version.to_string(),
            card_digest,
            stratum: req_str(item, "stratum")?.to_string(),
            domain_position: parse_domain_pos(req_str(item, "domain_position")?)?,
            decision,
            predicted_value: opt_f64(item, "predicted_value", 0.0)?,
            band_half_width,
            surrogate_claimed_safe: req_bool(item, "surrogate_claimed_safe")?,
            fallback_target: parse_opt_str(item, "fallback_target")?.map(str::to_string),
            surrogate_cost_s: opt_f64(item, "surrogate_cost_s", 0.01)?,
            baseline_cost_s: opt_f64(item, "baseline_cost_s", 1.0)?,
        });
    }
    Ok(out)
}

fn parse_truths(arr: &[JsonValue]) -> Result<Vec<TruthOutcome>, String> {
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(TruthOutcome {
            decision_id: req_str(item, "decision_id")?.to_string(),
            observed_truth: req_f64(item, "observed_truth")?,
            truth_safe: req_bool(item, "truth_safe")?,
            truth_in_domain: req_bool(item, "truth_in_domain")?,
        });
    }
    Ok(out)
}

/// Refuse a name this command would pass over, at every object of its request.
fn only_names_read(root: &JsonValue) -> Result<(), String> {
    let names = [
        "component",
        "card",
        "artifact_digest",
        "thresholds",
        "events",
        "truths",
        "output_dir",
    ];
    only(root, &names, "the request")?;
    parse_opt_str(root, "output_dir")?;
    if let Some(thresholds) = root.get("thresholds") {
        let names = [
            "max_false_safe_rate",
            "min_band_coverage",
            "min_ood_detection_rate",
            "max_incorrect_non_escalation_rate",
            "min_truth_samples_per_stratum",
            "ci_alpha",
        ];
        only(thresholds, &names, "`thresholds`")?;
    }
    let event = [
        "decision_id",
        "stratum",
        "domain_position",
        "decision",
        "predicted_value",
        "band_half_width",
        "surrogate_claimed_safe",
        "fallback_target",
        "surrogate_cost_s",
        "baseline_cost_s",
    ];
    only_in_list(root, "events", &event)?;
    let truth = [
        "decision_id",
        "observed_truth",
        "truth_safe",
        "truth_in_domain",
    ];
    only_in_list(root, "truths", &truth)?;
    root.get("card").map_or(Ok(()), only_card_names)
}

fn only_card_names(card: &JsonValue) -> Result<(), String> {
    let names = [
        "id",
        "version",
        "kind",
        "purpose",
        "architecture",
        "license",
        "seed",
        "preprocessing",
        "input_features",
        "target_outputs",
        "forbidden_uses",
        "known_failures",
        "consumers",
        "validity_axes",
        "training_datasets",
        "evaluation_datasets",
        "calibration_metrics",
        "held_out_metrics",
        "calibration",
        "physics_residual",
        "drift_channel_refs",
        "escalation",
        "artifact_digest",
    ];
    only(card, &names, "`card`")?;
    only_in_list(card, "validity_axes", &["axis", "lo", "hi"])?;
    let dataset = [
        "dataset_id",
        "partition",
        "sample_count",
        "content_digest",
        "parent_taint_ids",
    ];
    only_in_list(card, "training_datasets", &dataset)?;
    only_in_list(card, "evaluation_datasets", &dataset)?;
    let metric = ["name", "value", "half_width", "unit"];
    only_in_list(card, "calibration_metrics", &metric)?;
    only_in_list(card, "held_out_metrics", &metric)?;
    if let Some(calibration) = card.get("calibration") {
        let names: &[&str] = match calibration.str_field("status") {
            Some("unstated") => &["status", "reason"],
            _ => &[
                "status",
                "coverage_target",
                "empirical_coverage",
                "calibration_samples",
                "evidence_ref",
            ],
        };
        only(calibration, names, "`card.calibration`")?;
    }
    if let Some(residual) = card.get("physics_residual") {
        let names: &[&str] = match residual.str_field("status") {
            Some("not-applicable") => &["status", "reason"],
            _ => &["status", "invariant", "max_residual", "unit", "tolerance"],
        };
        only(residual, names, "`card.physics_residual`")?;
    }
    if let Some(escalation) = card.get("escalation") {
        let names = [
            "ood_action",
            "fallback_target",
            "max_band_half_width",
            "mandatory_audit_fraction",
        ];
        only(escalation, &names, "`card.escalation`")?;
    }
    Ok(())
}

/// Execute `frankensim [--json] surrogate govern <spec.json> <ledger.db>`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub(crate) fn run_govern_from_paths(
    spec_path: &Path,
    ledger_path: &Path,
    mode: OutputMode,
) -> CommandOutput {
    let subject = spec_path.to_string_lossy().into_owned();
    let text = match read_bounded_utf8(spec_path) {
        Ok(t) => t,
        Err(err) => {
            let diag = Diagnostic::new("surrogate", "cli-input-read", err, GOVERN_USAGE)
                .with_subject(&subject);
            return refusal(mode, exit::INPUT, &diag, None);
        }
    };
    let root = match JsonValue::parse(&text) {
        Ok(v) if v.as_object().is_some() => v,
        Ok(_) => {
            let diag = Diagnostic::new(
                "surrogate",
                "cli-surrogate-govern-shape",
                "governance spec JSON root must be an object",
                GOVERN_USAGE,
            )
            .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
        Err(err) => {
            let diag = Diagnostic::new(
                "surrogate",
                "cli-surrogate-govern-json",
                format!("invalid governance spec JSON: {err}"),
                GOVERN_USAGE,
            )
            .with_subject(&subject);
            return refusal(mode, exit::INPUT, &diag, None);
        }
    };

    if let Err(msg) = only_names_read(&root) {
        let diag = Diagnostic::new("surrogate", "cli-surrogate-govern-field", msg, GOVERN_USAGE)
            .with_subject(&subject);
        return refusal(mode, exit::REFUSED, &diag, None);
    }
    let component = match req_str(&root, "component") {
        Ok(s) => s.to_string(),
        Err(msg) => {
            let diag = Diagnostic::new("surrogate", "cli-surrogate-govern-field", msg, GOVERN_USAGE)
                .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    let card_obj = match root.get("card") {
        Some(v) => v,
        None => {
            let diag = Diagnostic::new(
                "surrogate",
                "cli-surrogate-missing-card",
                "governance spec missing mandatory `card` object",
                GOVERN_USAGE,
            )
            .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    let card = match parse_card(card_obj) {
        Ok(c) => c,
        Err(msg) => {
            let diag = Diagnostic::new("surrogate", "cli-surrogate-govern-card", msg, GOVERN_USAGE)
                .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };

    // 1. Validate & register card in LearnedComponentRegistry (catches direct & transitive taint).
    let mut registry = LearnedComponentRegistry::new();
    let card_digest = card.canonical_digest();
    let completeness = match registry.register_card(card.clone()) {
        Ok(c) => c,
        Err(err) => {
            let diag = Diagnostic::new(
                "surrogate",
                "cli-surrogate-card-refused",
                err.to_string(),
                "resolve card completeness or validation-partition taint before registration",
            )
            .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    let bound_digest = match root.get("artifact_digest") {
        Some(_) => match parse_hash(&root, "artifact_digest") {
            Ok(h) => h,
            Err(msg) => {
                let diag =
                    Diagnostic::new("surrogate", "cli-surrogate-govern-field", msg, GOVERN_USAGE)
                        .with_subject(&subject);
                return refusal(mode, exit::REFUSED, &diag, None);
            }
        },
        None => card.artifact_digest,
    };
    if let Err(err) = registry.bind_component(&component, &card.id, bound_digest) {
        let diag = Diagnostic::new(
            "surrogate",
            "cli-surrogate-bind-refused",
            err.to_string(),
            GOVERN_USAGE,
        )
        .with_subject(&subject);
        return refusal(mode, exit::REFUSED, &diag, None);
    }

    // 2. Parse thresholds, DecisionEvents, and TruthOutcomes -> compute decisive metrics.
    let defaults = MetricThresholds::default();
    let thresholds = match root.get("thresholds") {
        None => defaults,
        Some(t) => match (
            opt_f64(t, "max_false_safe_rate", defaults.max_false_safe_rate),
            opt_f64(t, "min_band_coverage", defaults.min_band_coverage),
            opt_f64(t, "min_ood_detection_rate", defaults.min_ood_detection_rate),
            opt_f64(
                t,
                "max_incorrect_non_escalation_rate",
                defaults.max_incorrect_non_escalation_rate,
            ),
            opt_u64(
                t,
                "min_truth_samples_per_stratum",
                defaults.min_truth_samples_per_stratum as u64,
            ),
            opt_f64(t, "ci_alpha", defaults.ci_alpha),
        ) {
            (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e), Ok(f)) => MetricThresholds {
                max_false_safe_rate: a,
                min_band_coverage: b,
                min_ood_detection_rate: c,
                max_incorrect_non_escalation_rate: d,
                min_truth_samples_per_stratum: e as usize,
                ci_alpha: f,
            },
            _ => {
                let diag = Diagnostic::new(
                    "surrogate",
                    "cli-surrogate-govern-thresholds",
                    "invalid numeric field in `thresholds`",
                    GOVERN_USAGE,
                )
                .with_subject(&subject);
                return refusal(mode, exit::REFUSED, &diag, None);
            }
        },
    };

    let events_arr = match root.get("events").and_then(JsonValue::as_array) {
        Some(a) => a,
        None => {
            let diag = Diagnostic::new(
                "surrogate",
                "cli-surrogate-govern-events",
                "governance spec missing `events` array",
                GOVERN_USAGE,
            )
            .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    let truths_arr = root
        .get("truths")
        .and_then(JsonValue::as_array)
        .unwrap_or(&[]);
    let events = match parse_events(events_arr, &component, &card.version, card_digest) {
        Ok(v) => v,
        Err(msg) => {
            let diag =
                Diagnostic::new("surrogate", "cli-surrogate-govern-events", msg, GOVERN_USAGE)
                    .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    let truths = match parse_truths(truths_arr) {
        Ok(v) => v,
        Err(msg) => {
            let diag =
                Diagnostic::new("surrogate", "cli-surrogate-govern-truths", msg, GOVERN_USAGE)
                    .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };

    let metrics = match compute_decisive_metrics(&events, &truths, thresholds) {
        Ok(m) => m,
        Err(err) => {
            let diag = Diagnostic::new(
                "surrogate",
                "cli-surrogate-metrics-refused",
                err.to_string(),
                GOVERN_USAGE,
            )
            .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };

    let standing_res = registry.check_live_standing(&component, &metrics);
    let standing_admitted = standing_res.is_ok();
    let standing_label = if standing_admitted {
        "admitted"
    } else {
        "demoted"
    };

    // 3. Seal solver-free format-9 EvidencePackage verified by fs_checker::check.
    let constellation_hex = hash_bytes(include_bytes!("../../../constellation.lock")).to_hex();
    let claim = Claim::estimated(
        format!("surrogate.govern.{component}"),
        format!(
            "Surrogate governance standing={standing_label} (card={}, completeness={}, \
             false_safe_count={}, auto_demoted={}, report_digest={:016x}). \
             Learned proposals stay permanently capped <= Estimated.",
            card.id,
            completeness.as_str(),
            metrics.aggregate.false_safe_count,
            metrics.auto_demoted,
            metrics.report_digest.0,
        ),
        "cli.surrogate-govern/v1",
        metrics.aggregate.band_coverage.unwrap_or(0.0),
    );
    let pkg = EvidencePackage::new(Provenance::new(
        format!("fs-cli/{}+cli.surrogate-govern", env!("CARGO_PKG_VERSION")),
        constellation_hex,
    ))
    .with_claim(claim);
    let (pkg_json, merkle_hex) = match pkg.try_merkle_root().and_then(|root_hash| {
        let json = pkg.to_json()?;
        Ok((json, root_hash))
    }) {
        Ok((json, root_hash)) => match EvidencePackage::from_json(&json) {
            Ok(rt) => {
                let chk = fs_checker::check(&rt);
                if !chk.passed() || chk.merkle_root() != root_hash {
                    let diag = Diagnostic::new(
                        "surrogate",
                        "cli-surrogate-checker-failed",
                        "fs-checker refused sealed surrogate governance package",
                        GOVERN_USAGE,
                    )
                    .with_subject(&subject);
                    return refusal(mode, exit::REFUSED, &diag, None);
                }
                (json, root_hash.to_hex())
            }
            Err(e) => {
                let diag = Diagnostic::new(
                    "surrogate",
                    "cli-surrogate-package-roundtrip",
                    format!("package roundtrip failed: {e}"),
                    GOVERN_USAGE,
                )
                .with_subject(&subject);
                return refusal(mode, exit::REFUSED, &diag, None);
            }
        },
        Err(e) => {
            let diag = Diagnostic::new(
                "surrogate",
                "cli-surrogate-package-build",
                format!("package build failed: {e}"),
                GOVERN_USAGE,
            )
            .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };

    // 4. Write deterministic governance report + package next to <ledger.db>.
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
            "surrogate",
            "cli-surrogate-io",
            format!("cannot create output dir `{}`: {e}", out_dir.display()),
            "provide a writable ledger/output directory",
        )
        .with_subject(&subject);
        return refusal(mode, exit::INPUT, &diag, None);
    }
    let slug: String = component
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    let report_path = out_dir.join(format!("{slug}.surrogate-governance.v1.json"));
    let pkg_path = out_dir.join(format!("{slug}.surrogate-governance.evidence.fspkg"));

    let mut json_out = String::with_capacity(1024);
    json_out.push_str("{\"schema\":");
    push_json_string(&mut json_out, RESULT_SCHEMA);
    json_out.push_str(",\"command\":\"surrogate govern\",\"status\":");
    push_json_string(&mut json_out, if standing_admitted { "ok" } else { "refused" });
    json_out.push_str(",\"component\":");
    push_json_string(&mut json_out, &component);
    json_out.push_str(",\"card_id\":");
    push_json_string(&mut json_out, &card.id);
    json_out.push_str(",\"completeness\":");
    push_json_string(&mut json_out, completeness.as_str());
    json_out.push_str(",\"standing\":");
    push_json_string(&mut json_out, standing_label);
    let _ = write!(
        json_out,
        ",\"card_digest\":\"{:016x}\",\"report_digest\":\"{:016x}\",\"false_safe_alarm\":{},\"false_safe_count\":{},\"auto_demoted\":{}",
        card_digest.0,
        metrics.report_digest.0,
        metrics.false_safe_alarm,
        metrics.aggregate.false_safe_count,
        metrics.auto_demoted,
    );
    if let Some(cov) = metrics.aggregate.band_coverage {
        let _ = write!(json_out, ",\"band_coverage\":{cov:.17e}");
    } else {
        json_out.push_str(",\"band_coverage\":null");
    }
    json_out.push_str(",\"package_merkle_root\":");
    push_json_string(&mut json_out, &merkle_hex);
    json_out.push_str(",\"checker\":\"pass\",\"report_path\":");
    push_json_string(&mut json_out, &report_path.to_string_lossy());
    json_out.push_str(",\"package_path\":");
    push_json_string(&mut json_out, &pkg_path.to_string_lossy());
    let _ = write!(
        json_out,
        ",\"card\":{},\"metrics\":{}}}\n",
        card.to_canonical_json(),
        metrics.to_canonical_json(),
    );

    for (path, data) in [
        (&report_path, json_out.as_bytes()),
        (&pkg_path, pkg_json.as_bytes()),
    ] {
        if let Err(e) = fs::write(path, data) {
            let diag = Diagnostic::new(
                "surrogate",
                "cli-surrogate-io",
                format!("cannot write `{}`: {e}", path.display()),
                "verify filesystem permissions",
            )
            .with_subject(&subject);
            return refusal(mode, exit::INPUT, &diag, None);
        }
    }

    let stdout = match mode {
        OutputMode::Json => json_out,
        OutputMode::Text => format!(
            "status={}\ncommand=surrogate govern\ncomponent={}\ncard_id={}\ncompleteness={}\nstanding={standing_label}\nfalse_safe_alarm={}\nfalse_safe_count={}\nauto_demoted={}\npackage_merkle_root={merkle_hex}\nchecker=pass\nreport_path={}\npackage_path={}\n",
            if standing_admitted { "ok" } else { "refused" },
            escape_text(&component),
            escape_text(&card.id),
            completeness.as_str(),
            metrics.false_safe_alarm,
            metrics.aggregate.false_safe_count,
            metrics.auto_demoted,
            escape_text(&report_path.to_string_lossy()),
            escape_text(&pkg_path.to_string_lossy()),
        ),
    };

    let stderr = match standing_res {
        Ok(()) => String::new(),
        Err(err) => crate::format_diagnostic(
            mode,
            &Diagnostic::new(
                "surrogate",
                "cli-surrogate-live-demoted",
                err.to_string(),
                "escalate to certified solver and recalibrate surrogate before re-admission",
            )
            .with_subject(&component),
        ),
    };

    CommandOutput {
        exit_code: if standing_admitted {
            exit::SUCCESS
        } else {
            exit::REFUSED
        },
        stdout,
        stderr,
    }
}
