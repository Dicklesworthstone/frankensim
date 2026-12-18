//! Deterministic public V&V scorecard artifact lane (bead `frankensim-rc-1109-root-3gc12.28.4`).
//!
//! `generate` renders `vv-scorecard.md` and `vv-scorecard.json` from:
//! 1. The seeded `fs-vvreg` validation corpus (`37` datasets) and built-in adversarial registry;
//! 2. Authenticated ledgered run records harvested into `data/vv-corpus/ledgered-runs.jsonl`
//!    by `frankensim vv-harvest` (verified against `fs-ledger` run identities, `fs-checker` pass
//!    verdicts, and exact `run_record_identity` bindings — unledgered records are refused);
//! 3. Executed retained-data adversarial assessments in `data/vv-corpus/adversarial-assessments.jsonl`
//!    (with recorded mutation-control proofs); and
//! 4. Artifact M3 / G2 Mondrian conformal, CRC, anytime-valid e-process (`fs-eproc`), and
//!    certified submodular D-optimal experiment recommendations (`fs-uq::submodular_oed`, `fs-voi`)
//!    in `data/vv-corpus/calibration-summary.json`.
//!
//! `check` regenerates both artifacts, requires byte-identity with the tracked files, refuses
//! `false_acceptance_total > 0` or `e_process.any_rejected`, and enforces a non-regression
//! monotonicity gate relative to `HEAD:vv-scorecard.json`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use fs_vvreg::ContentHash;
use fs_vvreg::adversarial::{
    AdversarialAssessment, AdversarialOutcome, DominantUncertainty, adversarial_registry,
};
use fs_vvreg::corpus::corpus;
use fs_vvreg::scorecard::{
    ConformalCoverageCertificate, EProcessSummary, MondrianStratumReport, NextExperimentSummary,
    ReferenceUncertainty, ScorecardCalibrationSummary, ScorecardRunRecord, StratumEProcessRow,
    StratumStatus, VvScorecard, build_scorecard_with_calibration, run_record_identity,
};

use crate::depgraph::{JsonParser, JsonValue};

use super::Violation;

pub(crate) const CHECK: &str = "vv-scorecard";
const MARKDOWN_PATH: &str = "vv-scorecard.md";
const JSON_PATH: &str = "vv-scorecard.json";
pub(crate) const LEDGERED_RUNS_PATH: &str = "data/vv-corpus/ledgered-runs.jsonl";
pub(crate) const ADVERSARIAL_ASSESSMENTS_PATH: &str =
    "data/vv-corpus/adversarial-assessments.jsonl";
pub(crate) const CALIBRATION_SUMMARY_PATH: &str = "data/vv-corpus/calibration-summary.json";

const RUN_RECORD_SCHEMA: &str = "frankensim.vv-ledgered-run.v1";
const ASSESSMENT_SCHEMA: &str = "frankensim.vv-adversarial-assessment.v1";
const CALIBRATION_SCHEMA: &str = "frankensim.vv-calibration-summary.v1";

fn obj(value: &JsonValue) -> Option<&BTreeMap<String, JsonValue>> {
    match value {
        JsonValue::Object(map) => Some(map),
        _ => None,
    }
}

fn arr(value: &JsonValue) -> Option<&[JsonValue]> {
    match value {
        JsonValue::Array(items) => Some(items),
        _ => None,
    }
}

fn text(value: &JsonValue) -> Option<&str> {
    match value {
        JsonValue::String(s) => Some(s.as_str()),
        _ => None,
    }
}

fn boolean(value: &JsonValue) -> Option<bool> {
    match value {
        JsonValue::Bool(b) => Some(*b),
        _ => None,
    }
}

fn num_f64(value: &JsonValue) -> Option<f64> {
    match value {
        JsonValue::Number(raw) => raw.parse::<f64>().ok().filter(|v| v.is_finite()),
        _ => None,
    }
}

fn num_u64(value: &JsonValue) -> Option<u64> {
    match value {
        JsonValue::Number(raw) => raw.parse::<u64>().ok(),
        _ => None,
    }
}

fn num_usize(value: &JsonValue) -> Option<usize> {
    num_u64(value).and_then(|v| usize::try_from(v).ok())
}

fn req_str<'a>(
    map: &'a BTreeMap<String, JsonValue>,
    field: &str,
    ctx: &str,
) -> Result<&'a str, String> {
    map.get(field)
        .and_then(text)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| format!("{ctx}: missing or blank string field `{field}`"))
}

fn req_f64(map: &BTreeMap<String, JsonValue>, field: &str, ctx: &str) -> Result<f64, String> {
    map.get(field)
        .and_then(num_f64)
        .ok_or_else(|| format!("{ctx}: missing or non-finite numeric field `{field}`"))
}

fn opt_f64(
    map: &BTreeMap<String, JsonValue>,
    field: &str,
    ctx: &str,
) -> Result<Option<f64>, String> {
    match map.get(field) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => num_f64(v)
            .map(Some)
            .ok_or_else(|| format!("{ctx}: field `{field}` must be null or finite number")),
    }
}

fn req_bool(map: &BTreeMap<String, JsonValue>, field: &str, ctx: &str) -> Result<bool, String> {
    map.get(field)
        .and_then(boolean)
        .ok_or_else(|| format!("{ctx}: missing or non-boolean field `{field}`"))
}

fn req_usize(map: &BTreeMap<String, JsonValue>, field: &str, ctx: &str) -> Result<usize, String> {
    map.get(field)
        .and_then(num_usize)
        .ok_or_else(|| format!("{ctx}: missing or invalid integer field `{field}`"))
}

fn req_u64(map: &BTreeMap<String, JsonValue>, field: &str, ctx: &str) -> Result<u64, String> {
    map.get(field)
        .and_then(num_u64)
        .ok_or_else(|| format!("{ctx}: missing or invalid u64 field `{field}`"))
}

fn parse_nonzero_hash(raw: &str, field: &str, ctx: &str) -> Result<ContentHash, String> {
    let hash = ContentHash::from_hex(raw)
        .ok_or_else(|| format!("{ctx}: field `{field}` is not a valid 64-char hex ContentHash"))?;
    if hash.0 == [0u8; 32] {
        return Err(format!(
            "{ctx}: field `{field}` is all-zero; unledgered placeholder hashes are refused"
        ));
    }
    Ok(hash)
}

fn parse_dominant_uncertainty(raw: &str, ctx: &str) -> Result<DominantUncertainty, String> {
    match raw {
        "flow-topology" => Ok(DominantUncertainty::FlowTopology),
        "contact-resistance" => Ok(DominantUncertainty::ContactResistance),
        "radiation-model" => Ok(DominantUncertainty::RadiationModel),
        "fan-operating-point" => Ok(DominantUncertainty::FanOperatingPoint),
        "boundary-condition" => Ok(DominantUncertainty::BoundaryCondition),
        "material-property" => Ok(DominantUncertainty::MaterialProperty),
        "spatial-temperature" => Ok(DominantUncertainty::SpatialTemperature),
        "mixed-convection-regime" => Ok(DominantUncertainty::MixedConvectionRegime),
        other => Err(format!(
            "{ctx}: unrecognized dominant uncertainty slug {other:?}"
        )),
    }
}

fn parse_stratum_status(raw: &str, ctx: &str) -> Result<StratumStatus, String> {
    match raw {
        "calibrated" => Ok(StratumStatus::Calibrated),
        "below-floor-no-data" => Ok(StratumStatus::BelowFloorNoData),
        "recalibrating-abstain" => Ok(StratumStatus::RecalibratingAbstain),
        other => Err(format!("{ctx}: unrecognized stratum status {other:?}")),
    }
}

/// Parse authenticated ledgered run records from JSONL. Refuses unledgered runs (zero hash,
/// failed/missing `fs-checker` verdict, missing package digest, or mismatched `record_identity`).
pub(crate) fn parse_ledgered_runs(source: &str) -> Result<Vec<ScorecardRunRecord>, String> {
    let mut records = Vec::new();
    for (idx, raw_line) in source.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let ctx = format!("{LEDGERED_RUNS_PATH}:L{}", idx + 1);
        let parsed = JsonParser::new(line)
            .finish()
            .map_err(|e| format!("{ctx}: invalid JSON: {e}"))?;
        let map = obj(&parsed).ok_or_else(|| format!("{ctx}: expected JSON object"))?;
        let schema = req_str(map, "schema", &ctx)?;
        if schema != RUN_RECORD_SCHEMA {
            return Err(format!(
                "{ctx}: unsupported schema {schema:?}; expected {RUN_RECORD_SCHEMA:?}"
            ));
        }
        let checker_verdict = req_str(map, "checker_verdict", &ctx)?;
        if checker_verdict != "pass" {
            return Err(format!(
                "{ctx}: unauthenticated run record refused (checker_verdict={checker_verdict:?}; expected \"pass\")"
            ));
        }
        let _package_digest = parse_nonzero_hash(
            req_str(map, "package_digest", &ctx)?,
            "package_digest",
            &ctx,
        )?;
        let dataset_id = req_str(map, "dataset_id", &ctx)?;
        let metric = req_str(map, "metric", &ctx)?;
        let predicted = req_f64(map, "predicted", &ctx)?;
        let reference = req_f64(map, "reference", &ctx)?;
        let run_identity =
            parse_nonzero_hash(req_str(map, "run_identity", &ctx)?, "run_identity", &ctx)?;
        let unc_map = map
            .get("reference_uncertainty")
            .and_then(obj)
            .ok_or_else(|| format!("{ctx}: missing object `reference_uncertainty`"))?;
        let uncertainty = match req_str(unc_map, "status", &ctx)? {
            "bounded" => ReferenceUncertainty::Bounded {
                half_width: req_f64(unc_map, "half_width", &ctx)?,
            },
            "unstated" => ReferenceUncertainty::Unstated,
            other => {
                return Err(format!(
                    "{ctx}: unsupported reference_uncertainty.status {other:?}"
                ));
            }
        };
        let record = ScorecardRunRecord::try_new(
            dataset_id,
            metric,
            predicted,
            reference,
            uncertainty,
            run_identity,
        )
        .map_err(|e| format!("{ctx}: {e}"))?;
        let declared_record_id = parse_nonzero_hash(
            req_str(map, "record_identity", &ctx)?,
            "record_identity",
            &ctx,
        )?;
        let expected_record_id = run_record_identity(&record);
        if declared_record_id != expected_record_id {
            return Err(format!(
                "{ctx}: record_identity mismatch (declared {}, expected {}); forged or edited run record refused",
                declared_record_id.to_hex(),
                expected_record_id.to_hex()
            ));
        }
        records.push(record);
    }
    if records.is_empty() {
        return Err(format!(
            "{LEDGERED_RUNS_PATH}: contains zero authenticated ledgered run records"
        ));
    }
    Ok(records)
}

/// Parse executed adversarial assessments from JSONL and mint authoritative registry-bound
/// [`AdversarialAssessment`] records via `adversarial_registry().assess(...)`.
pub(crate) fn parse_adversarial_assessments(
    source: &str,
) -> Result<Vec<AdversarialAssessment>, String> {
    let registry = adversarial_registry();
    let mut assessments = Vec::new();
    for (idx, raw_line) in source.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let ctx = format!("{ADVERSARIAL_ASSESSMENTS_PATH}:L{}", idx + 1);
        let parsed = JsonParser::new(line)
            .finish()
            .map_err(|e| format!("{ctx}: invalid JSON: {e}"))?;
        let map = obj(&parsed).ok_or_else(|| format!("{ctx}: expected JSON object"))?;
        let schema = req_str(map, "schema", &ctx)?;
        if schema != ASSESSMENT_SCHEMA {
            return Err(format!(
                "{ctx}: unsupported schema {schema:?}; expected {ASSESSMENT_SCHEMA:?}"
            ));
        }
        let case_id = req_str(map, "case_id", &ctx)?;
        let outcome_kind = req_str(map, "outcome", &ctx)?;
        let outcome = match outcome_kind {
            "prediction" => {
                let _run_id =
                    parse_nonzero_hash(req_str(map, "run_identity", &ctx)?, "run_identity", &ctx)?;
                let mutation_ok =
                    req_bool(map, "mutation_control_detected_false_acceptance", &ctx)?;
                if !mutation_ok {
                    return Err(format!(
                        "{ctx}: case `{case_id}` lacks passing mutation negative control proof"
                    ));
                }
                let dominant = parse_dominant_uncertainty(req_str(map, "dominant", &ctx)?, &ctx)?;
                AdversarialOutcome::Prediction {
                    absolute_error: req_f64(map, "absolute_error", &ctx)?,
                    allowed_error: req_f64(map, "allowed_error", &ctx)?,
                    dominant,
                }
            }
            "refused" => {
                let _run_id =
                    parse_nonzero_hash(req_str(map, "run_identity", &ctx)?, "run_identity", &ctx)?;
                let mutation_ok =
                    req_bool(map, "mutation_control_detected_false_acceptance", &ctx)?;
                if !mutation_ok {
                    return Err(format!(
                        "{ctx}: case `{case_id}` lacks passing mutation negative control proof"
                    ));
                }
                AdversarialOutcome::Refused {
                    dominant: parse_dominant_uncertainty(req_str(map, "dominant", &ctx)?, &ctx)?,
                }
            }
            "demoted" => {
                let _run_id =
                    parse_nonzero_hash(req_str(map, "run_identity", &ctx)?, "run_identity", &ctx)?;
                let mutation_ok =
                    req_bool(map, "mutation_control_detected_false_acceptance", &ctx)?;
                if !mutation_ok {
                    return Err(format!(
                        "{ctx}: case `{case_id}` lacks passing mutation negative control proof"
                    ));
                }
                AdversarialOutcome::Demoted {
                    dominant: parse_dominant_uncertainty(req_str(map, "dominant", &ctx)?, &ctx)?,
                }
            }
            "no-data" => AdversarialOutcome::NoData,
            other => return Err(format!("{ctx}: unrecognized outcome {other:?}")),
        };
        let assessment = registry
            .assess(case_id, outcome)
            .map_err(|e| format!("{ctx}: {e}"))?;
        assessments.push(assessment);
    }
    Ok(assessments)
}

/// Parse the Artifact M3 / G2 calibration, e-process, and submodular OED summary JSON.
pub(crate) fn parse_calibration_summary(
    source: &str,
) -> Result<ScorecardCalibrationSummary, String> {
    let ctx = CALIBRATION_SUMMARY_PATH;
    let parsed = JsonParser::new(source)
        .finish()
        .map_err(|e| format!("{ctx}: invalid JSON: {e}"))?;
    let top = obj(&parsed).ok_or_else(|| format!("{ctx}: expected top-level JSON object"))?;
    let schema = req_str(top, "schema", ctx)?;
    if schema != CALIBRATION_SCHEMA {
        return Err(format!(
            "{ctx}: unsupported schema {schema:?}; expected {CALIBRATION_SCHEMA:?}"
        ));
    }
    let c_map = top
        .get("conformal")
        .and_then(obj)
        .ok_or_else(|| format!("{ctx}: missing object `conformal`"))?;
    let strata_items = c_map
        .get("strata")
        .and_then(arr)
        .ok_or_else(|| format!("{ctx}: missing array `conformal.strata`"))?;
    let mut strata = Vec::with_capacity(strata_items.len());
    for (i, item) in strata_items.iter().enumerate() {
        let sctx = format!("{ctx}.conformal.strata[{i}]");
        let m = obj(item).ok_or_else(|| format!("{sctx}: expected JSON object"))?;
        strata.push(MondrianStratumReport {
            stratum: req_str(m, "stratum", &sctx)?.to_string(),
            sample_count: req_usize(m, "sample_count", &sctx)?,
            min_bucket_floor: req_usize(m, "min_bucket_floor", &sctx)?,
            empirical_coverage: opt_f64(m, "empirical_coverage", &sctx)?,
            conformal_quantile: opt_f64(m, "conformal_quantile", &sctx)?,
            winkler_score: opt_f64(m, "winkler_score", &sctx)?,
            mean_crps: opt_f64(m, "mean_crps", &sctx)?,
            status: parse_stratum_status(req_str(m, "status", &sctx)?, &sctx)?,
        });
    }
    let conformal = ConformalCoverageCertificate {
        alpha: req_f64(c_map, "alpha", ctx)?,
        empirical_coverage: opt_f64(c_map, "empirical_coverage", ctx)?,
        recalibrating: req_bool(c_map, "recalibrating", ctx)?,
        calibration_window_id: parse_nonzero_hash(
            req_str(c_map, "calibration_window_id", ctx)?,
            "conformal.calibration_window_id",
            ctx,
        )?,
        crc_false_accept_loss: req_f64(c_map, "crc_false_accept_loss", ctx)?,
        crc_indeterminate_loss: req_f64(c_map, "crc_indeterminate_loss", ctx)?,
        crc_risk_bound: req_f64(c_map, "crc_risk_bound", ctx)?,
        crc_empirical_risk: req_f64(c_map, "crc_empirical_risk", ctx)?,
        winkler_interval_score: opt_f64(c_map, "winkler_interval_score", ctx)?,
        mean_crps: opt_f64(c_map, "mean_crps", ctx)?,
        strata,
    };

    let e_map = top
        .get("e_process")
        .and_then(obj)
        .ok_or_else(|| format!("{ctx}: missing object `e_process`"))?;
    let e_items = e_map
        .get("per_stratum")
        .and_then(arr)
        .ok_or_else(|| format!("{ctx}: missing array `e_process.per_stratum`"))?;
    let mut per_stratum = Vec::with_capacity(e_items.len());
    for (i, item) in e_items.iter().enumerate() {
        let ectx = format!("{ctx}.e_process.per_stratum[{i}]");
        let m = obj(item).ok_or_else(|| format!("{ectx}: expected JSON object"))?;
        per_stratum.push(StratumEProcessRow {
            stratum: req_str(m, "stratum", &ectx)?.to_string(),
            observations: req_u64(m, "observations", &ectx)?,
            log_e_value: req_f64(m, "log_e_value", &ectx)?,
            rejected: req_bool(m, "rejected", &ectx)?,
        });
    }
    let e_process = EProcessSummary {
        alpha: req_f64(e_map, "alpha", ctx)?,
        max_log_e_value: req_f64(e_map, "max_log_e_value", ctx)?,
        any_rejected: req_bool(e_map, "any_rejected", ctx)?,
        changepoint_flagged: req_bool(e_map, "changepoint_flagged", ctx)?,
        ebh_tested_count: req_usize(e_map, "ebh_tested_count", ctx)?,
        ebh_rejected_count: req_usize(e_map, "ebh_rejected_count", ctx)?,
        alpha_wealth_remaining: req_f64(e_map, "alpha_wealth_remaining", ctx)?,
        per_stratum,
    };

    let exp_items = top
        .get("next_experiments")
        .and_then(arr)
        .ok_or_else(|| format!("{ctx}: missing array `next_experiments`"))?;
    let mut next_experiments = Vec::with_capacity(exp_items.len());
    for (i, item) in exp_items.iter().enumerate() {
        let xctx = format!("{ctx}.next_experiments[{i}]");
        let m = obj(item).ok_or_else(|| format!("{xctx}: expected JSON object"))?;
        next_experiments.push(NextExperimentSummary {
            rank: req_usize(m, "rank", &xctx)?,
            candidate_id: req_str(m, "candidate_id", &xctx)?.to_string(),
            regime: req_str(m, "regime", &xctx)?.to_string(),
            marginal_log_det_gain: req_f64(m, "marginal_log_det_gain", &xctx)?,
            cumulative_log_det_gain: req_f64(m, "cumulative_log_det_gain", &xctx)?,
            certified_optimality_ratio: req_f64(m, "certified_optimality_ratio", &xctx)?,
            theoretical_floor_ratio: req_f64(m, "theoretical_floor_ratio", &xctx)?,
            rationale: req_str(m, "rationale", &xctx)?.to_string(),
        });
    }

    let summary = ScorecardCalibrationSummary {
        conformal,
        e_process,
        next_experiments,
    };
    summary
        .validate()
        .map_err(|e| format!("{ctx}: validation refused: {e}"))?;
    Ok(summary)
}

fn build_from_disk(root: &Path) -> Result<VvScorecard, String> {
    let runs_src = std::fs::read_to_string(root.join(LEDGERED_RUNS_PATH)).map_err(|e| {
        format!(
            "cannot read {LEDGERED_RUNS_PATH} ({e}); run `frankensim vv-harvest` to populate \
             authenticated ledgered runs"
        )
    })?;
    let assessments_src = std::fs::read_to_string(root.join(ADVERSARIAL_ASSESSMENTS_PATH))
        .map_err(|e| {
            format!(
                "cannot read {ADVERSARIAL_ASSESSMENTS_PATH} ({e}); run `frankensim vv-harvest` \
                 to execute the 4 retained-data adversarial challenges"
            )
        })?;
    let calibration_src =
        std::fs::read_to_string(root.join(CALIBRATION_SUMMARY_PATH)).map_err(|e| {
            format!(
                "cannot read {CALIBRATION_SUMMARY_PATH} ({e}); run `frankensim vv-harvest` to \
                 compute Mondrian conformal / e-process / D-optimal summaries"
            )
        })?;
    let runs = parse_ledgered_runs(&runs_src)?;
    let assessments = parse_adversarial_assessments(&assessments_src)?;
    let calibration = parse_calibration_summary(&calibration_src)?;
    build_scorecard_with_calibration(
        corpus(),
        adversarial_registry(),
        &runs,
        &assessments,
        Some(&calibration),
    )
    .map_err(|error| format!("cannot build the V&V scorecard: {error}"))
}

pub(crate) fn generate(root: &Path) -> Result<(), String> {
    let scorecard = build_from_disk(root)?;
    std::fs::write(root.join(MARKDOWN_PATH), scorecard.render_markdown())
        .map_err(|error| format!("cannot write {MARKDOWN_PATH}: {error}"))?;
    std::fs::write(root.join(JSON_PATH), scorecard.render_json())
        .map_err(|error| format!("cannot write {JSON_PATH}: {error}"))?;
    Ok(())
}

#[derive(Debug, Default)]
struct ScorecardBaseline {
    ledgered_run_records: usize,
    executed_assessments: usize,
    populated_cells: BTreeSet<(String, String)>,
}

fn parse_scorecard_json_baseline(source: &str) -> Option<ScorecardBaseline> {
    let parsed = JsonParser::new(source).finish().ok()?;
    let top = obj(&parsed)?;
    let ledgered_run_records = top.get("ledgered_run_records").and_then(num_usize)?;
    let executed_assessments = top.get("executed_assessments").and_then(num_usize)?;
    let mut populated_cells = BTreeSet::new();
    if let Some(cells) = top.get("cells").and_then(arr) {
        for cell in cells {
            if let Some(m) = obj(cell)
                && let Some(qoi) = m.get("qoi").and_then(text)
                && let Some(regime) = m.get("regime").and_then(text)
                && let Some(env) = m.get("envelope").and_then(obj)
                && env.get("status").and_then(text) == Some("counted")
            {
                populated_cells.insert((qoi.to_string(), regime.to_string()));
            }
        }
    }
    Some(ScorecardBaseline {
        ledgered_run_records,
        executed_assessments,
        populated_cells,
    })
}

fn check_monotonicity(
    scorecard: &VvScorecard,
    head_json: Option<&str>,
    violations: &mut Vec<Violation>,
) {
    if scorecard.false_acceptance_total() > 0 {
        violations.push(Violation {
            check: CHECK,
            crate_name: JSON_PATH.to_string(),
            detail: format!(
                "vv-scorecard monotonicity gate: false_acceptance_total={} (> 0 refused)",
                scorecard.false_acceptance_total()
            ),
        });
    }
    if let Some(cal) = scorecard.calibration()
        && cal.e_process.any_rejected
    {
        violations.push(Violation {
            check: CHECK,
            crate_name: CALIBRATION_SUMMARY_PATH.to_string(),
            detail: format!(
                "vv-scorecard monotonicity gate: fs-eproc BettingEProcess rejected at alpha={} \
                 (max_log_e={})",
                cal.e_process.alpha, cal.e_process.max_log_e_value
            ),
        });
    }
    let Some(head_src) = head_json else {
        return;
    };
    let Some(prev) = parse_scorecard_json_baseline(head_src) else {
        return;
    };
    let current = parse_scorecard_json_baseline(&scorecard.render_json()).unwrap_or_default();
    if prev.ledgered_run_records > 0 && current.ledgered_run_records == 0 {
        violations.push(Violation {
            check: CHECK,
            crate_name: JSON_PATH.to_string(),
            detail: format!(
                "vv-scorecard monotonicity gate: ledgered_run_records regressed from {} to 0",
                prev.ledgered_run_records
            ),
        });
    }
    if current.executed_assessments < prev.executed_assessments {
        violations.push(Violation {
            check: CHECK,
            crate_name: JSON_PATH.to_string(),
            detail: format!(
                "vv-scorecard monotonicity gate: executed_assessments regressed from {} to {}",
                prev.executed_assessments, current.executed_assessments
            ),
        });
    }
    for (qoi, regime) in &prev.populated_cells {
        if !current
            .populated_cells
            .contains(&(qoi.clone(), regime.clone()))
        {
            violations.push(Violation {
                check: CHECK,
                crate_name: JSON_PATH.to_string(),
                detail: format!(
                    "vv-scorecard monotonicity gate: populated cell (qoi={qoi:?}, regime={regime:?}) \
                     regressed to NO-DATA"
                ),
            });
        }
    }
}

pub(crate) fn check(root: &Path) -> Vec<Violation> {
    let scorecard = match build_from_disk(root) {
        Ok(card) => card,
        Err(detail) => {
            return vec![Violation {
                check: CHECK,
                crate_name: "<repo>".to_string(),
                detail,
            }];
        }
    };
    let markdown = scorecard.render_markdown();
    let json = scorecard.render_json();
    let mut violations: Vec<Violation> = [(MARKDOWN_PATH, markdown), (JSON_PATH, json)]
        .into_iter()
        .filter_map(
            |(path, expected)| match std::fs::read_to_string(root.join(path)) {
                Ok(actual) if actual == expected => None,
                Ok(_) => Some(Violation {
                    check: CHECK,
                    crate_name: path.to_string(),
                    detail:
                        "tracked scorecard is stale; run cargo run -p xtask -- generate-vv-scorecard"
                            .to_string(),
                }),
                Err(error) => Some(Violation {
                    check: CHECK,
                    crate_name: path.to_string(),
                    detail: format!("cannot read retained scorecard artifact: {error}"),
                }),
            },
        )
        .collect();

    let head_json = std::process::Command::new("git")
        .args(["show", &format!("HEAD:{JSON_PATH}")])
        .current_dir(root)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok());
    check_monotonicity(&scorecard, head_json.as_deref(), &mut violations);
    violations
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unledgered_and_tampered_run_records_are_refused() {
        let zero_hash = "0".repeat(64);
        let nonzero = ContentHash([7u8; 32]).to_hex();
        let rec = ScorecardRunRecord::try_new(
            "thermal-a-slab-dirichlet",
            "outward-heat-flux",
            4000.0,
            4000.0,
            ReferenceUncertainty::Unstated,
            ContentHash([7u8; 32]),
        )
        .expect("valid run");
        let rec_id = run_record_identity(&rec).to_hex();

        // 1. Valid authenticated line passes.
        let valid_line = format!(
            "{{\"schema\":\"{RUN_RECORD_SCHEMA}\",\"dataset_id\":\"thermal-a-slab-dirichlet\",\
             \"metric\":\"outward-heat-flux\",\"predicted\":4000.0,\"reference\":4000.0,\
             \"reference_uncertainty\":{{\"status\":\"unstated\"}},\"run_identity\":\"{nonzero}\",\
             \"record_identity\":\"{rec_id}\",\"package_digest\":\"{nonzero}\",\
             \"checker_verdict\":\"pass\"}}"
        );
        let parsed = parse_ledgered_runs(&valid_line).expect("authenticated record parses");
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0], rec);

        // 2. All-zero placeholder run_identity refused.
        let zero_line = valid_line.replace(
            &format!("\"run_identity\":\"{nonzero}\""),
            &format!("\"run_identity\":\"{zero_hash}\""),
        );
        assert!(
            parse_ledgered_runs(&zero_line)
                .expect_err("zero hash refused")
                .contains("all-zero")
        );

        // 3. Failing checker_verdict refused.
        let bad_checker = valid_line.replace(
            "\"checker_verdict\":\"pass\"",
            "\"checker_verdict\":\"fail\"",
        );
        assert!(
            parse_ledgered_runs(&bad_checker)
                .expect_err("bad checker refused")
                .contains("unauthenticated run record refused")
        );

        // 4. Tampered predicted value with stale record_identity refused.
        let tampered = valid_line.replace("\"predicted\":4000.0", "\"predicted\":4001.0");
        assert!(
            parse_ledgered_runs(&tampered)
                .expect_err("tampered record refused")
                .contains("record_identity mismatch")
        );
    }

    #[test]
    fn monotonicity_gate_refuses_populated_cell_regression_and_false_acceptance() {
        let rec = ScorecardRunRecord::try_new(
            "thermal-a-slab-dirichlet",
            "outward-heat-flux",
            4000.0,
            4000.0,
            ReferenceUncertainty::Unstated,
            ContentHash([9u8; 32]),
        )
        .expect("valid run");
        let pass_assessment = adversarial_registry()
            .assess(
                "biot-extremes-lumped-breakdown",
                AdversarialOutcome::Refused {
                    dominant: DominantUncertainty::SpatialTemperature,
                },
            )
            .expect("valid assessment");
        let head_card = build_scorecard_with_calibration(
            corpus(),
            adversarial_registry(),
            &[rec],
            &[pass_assessment],
            None,
        )
        .expect("head card");
        let head_json = head_card.render_json();

        // Regressed card drops the populated run and executed assessment back to NO-DATA + injects a false acceptance.
        let false_accept = adversarial_registry()
            .assess(
                "contact-dominated-two-layer-stack",
                AdversarialOutcome::Prediction {
                    absolute_error: 5.0,
                    allowed_error: 0.1,
                    dominant: DominantUncertainty::ContactResistance,
                },
            )
            .expect("false acceptance assessment");
        let bad_card = build_scorecard_with_calibration(
            corpus(),
            adversarial_registry(),
            &[],
            &[false_accept],
            None,
        )
        .expect("bad card");

        let mut violations = Vec::new();
        check_monotonicity(&bad_card, Some(&head_json), &mut violations);
        let joined = violations
            .iter()
            .map(|v| v.detail.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(joined.contains("false_acceptance_total=1"), "{joined}");
        assert!(
            joined.contains("ledgered_run_records regressed from 1 to 0"),
            "{joined}"
        );
        assert!(
            joined.contains("populated cell (qoi=\"outward-heat-flux\""),
            "{joined}"
        );
    }
}
