//! `frankensim vv-harvest`: run the cases behind the public V&V scorecard and
//! write the records that `xtask generate-vv-scorecard` reads.
//!
//! A row's prediction is a [`solves::Solved`], which only a solver run makes,
//! and its reference comes from the corpus or from a published measurement in
//! `data/vv-corpus`. Rows compared with an exact formula verify code; only
//! rows compared with a measurement enter the interval statistics. A
//! challenge is answered by what the solver itself said about the bad case:
//! its refusal, its warning, or the number it gave without either.
//!
//! Writes, under `data/vv-corpus` by default:
//! 1. `ledgered-runs.jsonl`
//! 2. `adversarial-assessments.jsonl`
//! 3. `calibration-summary.json`
//! 4. `empirical-coverage.json`

#![forbid(unsafe_code)]

mod solves;

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use fs_blake3::{ContentHash, hash_bytes, hash_domain};
use fs_conduction::lumped::BiotGate;
use fs_eproc::{BettingEProcess, e_benjamini_hochberg};
use fs_evidence::coverage::{
    CoverageConfig, CoverageObservation, CoveragePartition, CoverageReport,
    verify_empirical_coverage,
};
use fs_ledger::{EdgeRole, FiveExplicits, Ledger, OpOutcome};
use fs_package::{Claim, EvidencePackage, Provenance};
use fs_vvreg::adversarial::{
    AdversarialAssessment, AdversarialOutcome, DominantUncertainty, adversarial_registry,
};
use fs_vvreg::corpus::corpus;
use fs_vvreg::scorecard::{
    ConformalCoverageCertificate, EProcessSummary, MondrianStratumReport, ReferenceUncertainty,
    ScorecardCalibrationSummary, ScorecardRunRecord, StratumEProcessRow, StratumStatus,
    build_scorecard_with_calibration, run_record_identity,
};
use fs_vvreg::thermal_level_a::{ThermalLevelAAcceptance, thermal_level_a_cases};

use crate::{CommandOutput, Diagnostic, OutputMode, exit, format_diagnostic, push_json_string};
use solves::{
    BlackPlates, ConductionCase, CoolingSlab, FacingPlates, FinChannel, FinGrid, HeatsinkProject,
    LumpedAnswer, Solved,
};

const RUN_RECORD_SCHEMA: &str = "frankensim.vv-ledgered-run.v1";
const ASSESSMENT_SCHEMA: &str = "frankensim.vv-adversarial-assessment.v1";
const CALIBRATION_SCHEMA: &str = "frankensim.vv-calibration-summary.v1";
const WINDOW_IDENTITY_DOMAIN: &str = "org.frankensim.fs-cli.vv-calibration-window.v1";
const HARVEST_OP_DOMAIN: &str = "org.frankensim.fs-cli.vv-harvest-op.v1";

/// Fin-channel Nusselt numbers measured by Pires-Fonseca et al. (2024), read
/// off their Figure 7.
const PIRES_FONSECA: &str =
    include_str!("../../../data/vv-corpus/level-c/pires-fonseca-2024/digitized.tsv");
const PIRES_FONSECA_ID: &str = "pires-fonseca-2024-flat-strip-fins";

/// Target conformal miscoverage rate `alpha = 0.10` (`ceil(1/alpha) = 10` minimum stratum floor).
pub const CONFORMAL_ALPHA: f64 = 0.10;
/// Anytime-valid e-process / e-BH significance level.
pub const EPROC_ALPHA: f64 = 0.05;
/// Asymmetric Conformal Risk Control (CRC) false-acceptance loss weight.
pub const CRC_FALSE_ACCEPT_LOSS: f64 = 100.0;
/// Asymmetric Conformal Risk Control (CRC) indeterminate/abstain loss weight.
pub const CRC_INDETERMINATE_LOSS: f64 = 1.0;
/// Target CRC risk ceiling `tau`.
pub const CRC_RISK_BOUND: f64 = 1.0;

/// The solver run that answers a row.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Case {
    Conduction(ConductionCase),
    CoolingSlab(CoolingSlab),
    BlackPlates(BlackPlates),
    Heatsink(HeatsinkProject),
    Fins(FinChannel),
}

impl Case {
    fn solve(self, ledger: &Path) -> Result<Solved, String> {
        match self {
            Self::Conduction(case) => Solved::conduction(case),
            Self::CoolingSlab(slab) => Solved::cooling_slab(slab),
            Self::BlackPlates(plates) => Solved::black_plates(plates),
            Self::Heatsink(project) => Solved::heatsink(project, ledger),
            Self::Fins(channel) => Solved::fin_channel(&channel, ledger),
        }
    }
}

/// What a row's prediction is compared with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ComparedWith {
    ExactFormula,
    Measurement,
}

impl ComparedWith {
    const fn words(self) -> &'static str {
        match self {
            Self::ExactFormula => "exact formula",
            Self::Measurement => "measurement",
        }
    }
}

/// One scorecard row before its solver has run.
#[derive(Debug, Clone)]
struct Row {
    name: String,
    dataset_id: &'static str,
    metric: &'static str,
    case: Case,
    compared_with: ComparedWith,
    reference: f64,
    reference_uncertainty: ReferenceUncertainty,
    allowed_abs_error: f64,
}

/// One scorecard row after its solver has run.
#[derive(Debug, Clone)]
struct HarvestedObservation {
    tag: String,
    stratum: &'static str,
    dataset_id: &'static str,
    metric: &'static str,
    solver: &'static str,
    compared_with: ComparedWith,
    predicted: f64,
    reference: f64,
    reference_uncertainty: ReferenceUncertainty,
    allowed_abs_error: f64,
    run_identity: ContentHash,
    package_digest: ContentHash,
    record: ScorecardRunRecord,
}

impl HarvestedObservation {
    fn passes(&self) -> bool {
        (self.predicted - self.reference).abs() <= self.allowed_abs_error
    }

    fn to_json(&self) -> String {
        format!(
            "{{\"row\":{},\"solver\":{},\"run\":{},\"dataset\":{},\"metric\":{},\"predicted\":{:?},\"compared_with\":{},\"reference\":{:?},\"allowed_abs_error\":{:?},\"verdict\":{}}}",
            quote(&self.tag),
            quote(self.solver),
            quote(&self.run_identity.to_hex()),
            quote(self.dataset_id),
            quote(self.metric),
            self.predicted,
            quote(self.compared_with.words()),
            self.reference,
            self.allowed_abs_error,
            quote(if self.passes() { "pass" } else { "fail" }),
        )
    }
}

/// One answered challenge.
#[derive(Debug, Clone)]
struct Challenge {
    case_id: &'static str,
    outcome: AdversarialOutcome,
    /// The same case answered without the refusal, warning or input that
    /// saved it: it must count as a false acceptance.
    unguarded: AdversarialOutcome,
    run_identity: ContentHash,
}

/// Complete deterministic output of one `vv-harvest` execution.
#[derive(Debug, Clone)]
pub struct HarvestBundle {
    /// Serialized `data/vv-corpus/ledgered-runs.jsonl`.
    pub ledgered_runs_jsonl: String,
    /// Serialized `data/vv-corpus/adversarial-assessments.jsonl`.
    pub adversarial_assessments_jsonl: String,
    /// Serialized `data/vv-corpus/calibration-summary.json`.
    pub calibration_summary_json: String,
    /// Serialized `data/vv-corpus/empirical-coverage.json` (`fs-evidence::coverage`, bead `f85xj.7.4`).
    pub empirical_coverage_json: String,
    /// Every row as one JSON object: solver, run, prediction, reference, verdict.
    pub rows_json: Vec<String>,
    /// Rows whose prediction came from a solver run.
    pub run_count: usize,
    /// How many of them were compared with a measurement.
    pub measured_count: usize,
    /// Count of executed (non-NO-DATA) adversarial challenges.
    pub executed_adversarial_count: usize,
    /// Total false acceptances across executed adversarial challenges.
    pub false_acceptance_total: usize,
    /// Interval statistics over the measured rows.
    pub calibration: ScorecardCalibrationSummary,
    /// Finite-sample coverage report over the measured rows.
    pub empirical_coverage: CoverageReport,
}

fn quote(s: &str) -> String {
    let mut out = String::new();
    push_json_string(&mut out, s);
    out
}

fn constellation_lock_hex() -> String {
    hash_bytes(include_bytes!("../../../constellation.lock")).to_hex()
}

/// One solver run as the ledger keeps it: the case, the answer, and what the
/// answer was compared with, each as JSON.
struct RunTexts<'a> {
    solver: &'a str,
    input: &'a str,
    output: &'a str,
    comparison: &'a str,
    /// Absolute error against the reference; infinite when there is none.
    abs_error: f64,
}

/// Store one run in the ledger with an evidence package that `fs-checker`
/// passes, and return the run's identity and the package root. The identity
/// is a function of the case and the answer, so running the case again gives
/// the same one.
fn seal_harvest_run(
    ledger: &Ledger,
    tag: &str,
    dataset_id: &str,
    metric: &str,
    run: &RunTexts<'_>,
) -> Result<(ContentHash, ContentHash), String> {
    let payload = format!(
        "{{\"row\":{},\"dataset\":{},\"metric\":{},\"solver\":{},\"input\":{},\"output\":{},\"comparison\":{}}}",
        quote(tag),
        quote(dataset_id),
        quote(metric),
        quote(run.solver),
        run.input.trim(),
        run.output,
        run.comparison,
    );
    let payload_hash = hash_bytes(payload.as_bytes());
    let op_hash = hash_domain(HARVEST_OP_DOMAIN, payload.as_bytes());

    let claim = Claim::estimated(
        format!("vv-harvest.{dataset_id}.{metric}"),
        format!(
            "{} answered row {tag} with {}, compared with {} ({dataset_id}, {metric}). \
             A comparison on this corpus only; the corpus claim caps stay in force.",
            run.solver, run.output, run.comparison
        ),
        "cli.vv-harvest/corpus-comparison",
        run.abs_error,
    );
    let package = EvidencePackage::new(Provenance::new(
        format!("fs-cli/{}+cli.vv-harvest", env!("CARGO_PKG_VERSION")),
        constellation_lock_hex(),
    ))
    .with_claim(claim);
    let pkg_root = package
        .try_merkle_root()
        .map_err(|e| format!("failed to compute package root for {tag}: {e}"))?;
    let pkg_json = package
        .to_json()
        .map_err(|e| format!("failed to serialize package for {tag}: {e}"))?;
    let roundtrip = EvidencePackage::from_json(&pkg_json)
        .map_err(|e| format!("package round-trip failed for {tag}: {e}"))?;
    let check = fs_checker::check(&roundtrip);
    if !check.passed() || check.merkle_root() != pkg_root {
        return Err(format!(
            "fs-checker refused sealed package for {tag}/{dataset_id}"
        ));
    }

    let seed_bytes = 2804_u64.to_le_bytes();
    let versions = format!(
        "{{\"driver\":\"cli.vv-harvest\",\"crate\":{},\"constellation_lock\":{},\"units\":\"SI\"}}",
        quote(env!("CARGO_PKG_VERSION")),
        quote(&constellation_lock_hex()),
    );
    let budget = "{\"ram_gib\":1.0,\"cores\":1,\"wall_time_s\":60.0}";
    let capability = "{\"ops\":[\"vv-harvest.solve\",\"vv-harvest.package\",\"vv-harvest.check\"]}";
    let op_ir = format!(
        "{{\"driver\":\"cli.vv-harvest\",\"tag\":{},\"op_hash\":{},\"units\":\"SI\"}}",
        quote(tag),
        quote(&op_hash.to_hex())
    );
    let pkg_hash = hash_bytes(pkg_json.as_bytes());
    let already_sealed = ledger
        .artifact_output_seal(&pkg_hash)
        .map_err(|e| format!("fs-ledger seal lookup failed for {tag}: {e}"))?
        .is_some();
    if !already_sealed {
        ledger
            .begin_write()
            .map_err(|e| format!("fs-ledger begin failed for {tag}: {e}"))?;
        let tx_res = (|| -> Result<(), String> {
            let op_id = ledger
                .begin_op(
                    Some(op_hash.as_bytes()),
                    &op_ir,
                    &FiveExplicits {
                        seed: &seed_bytes,
                        versions: &versions,
                        budget,
                        capability,
                    },
                    0,
                )
                .map_err(|e| format!("fs-ledger begin_op failed for {tag}: {e}"))?;
            let input_art = ledger
                .put_artifact("vv-harvest-spec", payload.as_bytes(), None)
                .map_err(|e| format!("fs-ledger put input failed for {tag}: {e}"))?;
            ledger
                .link(op_id, &input_art.hash, EdgeRole::In)
                .map_err(|e| format!("fs-ledger link input failed for {tag}: {e}"))?;
            let pkg_art = ledger
                .put_artifact("vv-harvest-package", pkg_json.as_bytes(), None)
                .map_err(|e| format!("fs-ledger put package failed for {tag}: {e}"))?;
            ledger
                .link(op_id, &pkg_art.hash, EdgeRole::Out)
                .map_err(|e| format!("fs-ledger link package failed for {tag}: {e}"))?;
            if ledger
                .artifact_output_seal(&pkg_art.hash)
                .map_err(|e| format!("fs-ledger seal check failed for {tag}: {e}"))?
                .is_none()
            {
                ledger
                    .seal_artifact_output(&pkg_art.hash, op_id)
                    .map_err(|e| format!("fs-ledger seal output failed for {tag}: {e}"))?;
            }
            ledger
                .finish_op(op_id, OpOutcome::Ok, None, 1)
                .map_err(|e| format!("fs-ledger finish_op failed for {tag}: {e}"))?;
            Ok(())
        })();
        match tx_res {
            Ok(()) => {
                if let Err(e) = ledger.commit() {
                    let _ = ledger.rollback();
                    return Err(format!("fs-ledger commit failed for {tag}: {e}"));
                }
            }
            Err(err) => {
                let _ = ledger.rollback();
                return Err(err);
            }
        }
    }

    let mut run_id_bytes = Vec::with_capacity(64 + tag.len());
    run_id_bytes.extend_from_slice(op_hash.as_bytes());
    run_id_bytes.extend_from_slice(pkg_root.as_bytes());
    run_id_bytes.extend_from_slice(payload_hash.as_bytes());
    let run_identity = hash_domain("org.frankensim.fs-cli.vv-harvest-run-id.v1", &run_id_bytes);
    Ok((run_identity, pkg_root))
}

/// Proper Winkler interval score for a central `(1 - alpha)` prediction interval `[lo, hi]`
/// evaluated at observation `y` (lower is strictly better; penalizes both width and misses).
#[must_use]
pub fn winkler_score(lo: f64, hi: f64, y: f64, alpha: f64) -> f64 {
    let width = (hi - lo).max(0.0);
    let penalty = if y < lo {
        (2.0 / alpha) * (lo - y)
    } else if y > hi {
        (2.0 / alpha) * (y - hi)
    } else {
        0.0
    };
    width + penalty
}

/// Deterministic Gaussian/Laplace surrogate CRPS proxy for a symmetric interval half-width `hw`
/// and absolute residual `e = |y - y_hat|` (proper scoring rule, `>= 0`).
#[must_use]
pub fn interval_crps(abs_err: f64, half_width: f64) -> f64 {
    let scale = half_width.max(1.0e-12);
    // Exact pinball average across symmetric quantile levels {0.1, 0.5, 0.9}:
    let q_lo = -scale;
    let q_hi = scale;
    let pinball = |q: f64, tau: f64, e: f64| {
        if e >= q {
            tau * (e - q)
        } else {
            (1.0 - tau) * (q - e)
        }
    };
    (pinball(q_lo, 0.1, abs_err) + pinball(0.0, 0.5, abs_err) + pinball(q_hi, 0.9, abs_err)) / 3.0
}

/// Mondrian conformal intervals, conformal risk and per-stratum e-processes over `observations`.
/// A change point makes every stratum abstain and opens a new calibration window.
fn compute_calibration_summary(
    observations: &[HarvestedObservation],
    force_changepoint_for_test: bool,
) -> Result<ScorecardCalibrationSummary, String> {
    let min_bucket_floor = (1.0 / CONFORMAL_ALPHA).ceil() as usize;

    let mut window_hash_bytes = Vec::with_capacity(observations.len() * 32 + 8);
    let mut by_stratum: BTreeMap<&str, Vec<&HarvestedObservation>> = BTreeMap::new();
    for obs in observations {
        window_hash_bytes.extend_from_slice(obs.run_identity.as_bytes());
        by_stratum.entry(obs.stratum).or_default().push(obs);
    }

    // 1. Anytime-valid e-process per stratum (REUSES fs-eproc::BettingEProcess + e-BH!)
    //    Tests H_0: miscoverage / envelope-failure rate <= EPROC_ALPHA.
    let mut per_stratum_e = Vec::with_capacity(by_stratum.len());
    let mut log_e_values = Vec::with_capacity(by_stratum.len());
    let mut max_log_e = f64::NEG_INFINITY;
    let mut any_rejected = false;
    let mut alpha_wealth = EPROC_ALPHA;
    for (stratum, rows) in &by_stratum {
        let mut proc = BettingEProcess::new(EPROC_ALPHA);
        for obs in rows {
            let err = (obs.predicted - obs.reference).abs();
            // Bounded normalized violation score in [0, 1]: 0 inside envelope, approaches 1 outside.
            let x = if err <= obs.allowed_abs_error {
                0.0
            } else {
                let excess = (err - obs.allowed_abs_error) / obs.allowed_abs_error.max(1.0e-12);
                (excess / (1.0 + excess)).clamp(0.0, 1.0)
            };
            let _ = proc.observe(x);
        }
        let log_e = proc.log_e_value();
        let rejected = proc.rejects_at(EPROC_ALPHA);
        if rejected {
            any_rejected = true;
            // Alpha-Investing: spend wealth on alarm (capped at >= 0).
            alpha_wealth = (alpha_wealth * 0.5).max(0.0);
        } else {
            // Conservative Alpha-Investing step without inflating above initial 2 * alpha cap.
            alpha_wealth = (alpha_wealth * 0.95).max(0.0);
        }
        max_log_e = max_log_e.max(log_e);
        log_e_values.push(log_e);
        per_stratum_e.push(StratumEProcessRow {
            stratum: (*stratum).to_string(),
            observations: proc.len(),
            log_e_value: log_e,
            rejected,
        });
    }
    if !max_log_e.is_finite() {
        max_log_e = 0.0;
    }
    let ebh_rejected = e_benjamini_hochberg(&log_e_values, EPROC_ALPHA);
    let changepoint_flagged =
        force_changepoint_for_test || any_rejected || !ebh_rejected.is_empty();
    window_hash_bytes.push(u8::from(changepoint_flagged));
    let calibration_window_id = hash_domain(WINDOW_IDENTITY_DOMAIN, &window_hash_bytes);

    // 2. Mondrian Conformal + CRC + Winkler + CRPS (with Conformal x Changepoint reconciliation).
    let recalibrating = changepoint_flagged;
    let mut strata_reports = Vec::with_capacity(by_stratum.len());
    let mut pooled_covered = 0usize;
    let mut pooled_total = 0usize;
    let mut pooled_winkler_sum = 0.0_f64;
    let mut pooled_crps_sum = 0.0_f64;
    let mut crc_loss_sum = 0.0_f64;

    for (stratum, rows) in &by_stratum {
        let n = rows.len();
        if recalibrating {
            strata_reports.push(MondrianStratumReport {
                stratum: (*stratum).to_string(),
                sample_count: n,
                min_bucket_floor,
                empirical_coverage: None,
                conformal_quantile: None,
                winkler_score: None,
                mean_crps: None,
                status: StratumStatus::RecalibratingAbstain,
            });
            crc_loss_sum += (n as f64) * CRC_INDETERMINATE_LOSS;
            continue;
        }
        if n < min_bucket_floor {
            strata_reports.push(MondrianStratumReport {
                stratum: (*stratum).to_string(),
                sample_count: n,
                min_bucket_floor,
                empirical_coverage: None,
                conformal_quantile: None,
                winkler_score: None,
                mean_crps: None,
                status: StratumStatus::BelowFloorNoData,
            });
            crc_loss_sum += (n as f64) * CRC_INDETERMINATE_LOSS;
            continue;
        }

        // Normalized nonconformity scores s_i = |y_hat - y| / max(allowed_abs_error, 1e-12), and
        // the width factor they give. Each row is judged by the factor of the other rows: its own
        // error must not widen the interval that is then said to cover it.
        let factor_without = |left_out: Option<usize>| {
            let mut scores: Vec<f64> = rows
                .iter()
                .enumerate()
                .filter(|(i, _)| Some(*i) != left_out)
                .map(|(_, obs)| {
                    (obs.predicted - obs.reference).abs() / obs.allowed_abs_error.max(1.0e-12)
                })
                .collect();
            scores.sort_by(f64::total_cmp);
            let rank = ((scores.len() + 1) as f64 * (1.0 - CONFORMAL_ALPHA)).ceil() as usize;
            scores[rank.clamp(1, scores.len()) - 1].max(1.0e-12)
        };
        let q_hat = factor_without(None);

        let mut covered = 0usize;
        let mut w_sum = 0.0_f64;
        let mut crps_sum = 0.0_f64;
        for (i, obs) in rows.iter().enumerate() {
            let err = (obs.predicted - obs.reference).abs();
            let hw = factor_without(Some(i)) * obs.allowed_abs_error.max(1.0e-12);
            if err <= hw {
                covered += 1;
            } else if err > obs.allowed_abs_error {
                crc_loss_sum += CRC_FALSE_ACCEPT_LOSS;
            } else {
                crc_loss_sum += CRC_INDETERMINATE_LOSS;
            }
            w_sum += winkler_score(
                obs.predicted - hw,
                obs.predicted + hw,
                obs.reference,
                CONFORMAL_ALPHA,
            );
            crps_sum += interval_crps(err, hw);
        }
        let cov = covered as f64 / n as f64;
        let w_mean = w_sum / n as f64;
        let c_mean = crps_sum / n as f64;
        pooled_covered += covered;
        pooled_total += n;
        pooled_winkler_sum += w_sum;
        pooled_crps_sum += crps_sum;

        strata_reports.push(MondrianStratumReport {
            stratum: (*stratum).to_string(),
            sample_count: n,
            min_bucket_floor,
            empirical_coverage: Some(cov),
            conformal_quantile: Some(q_hat),
            winkler_score: Some(w_mean),
            mean_crps: Some(c_mean),
            status: StratumStatus::Calibrated,
        });
    }

    let total_obs = observations.len().max(1) as f64;
    let crc_empirical_risk = crc_loss_sum / total_obs;
    let (empirical_coverage, winkler_interval_score, mean_crps) =
        if recalibrating || pooled_total == 0 {
            (None, None, None)
        } else {
            (
                Some(pooled_covered as f64 / pooled_total as f64),
                Some(pooled_winkler_sum / pooled_total as f64),
                Some(pooled_crps_sum / pooled_total as f64),
            )
        };

    let summary = ScorecardCalibrationSummary {
        conformal: ConformalCoverageCertificate {
            alpha: CONFORMAL_ALPHA,
            empirical_coverage,
            recalibrating,
            calibration_window_id,
            crc_false_accept_loss: CRC_FALSE_ACCEPT_LOSS,
            crc_indeterminate_loss: CRC_INDETERMINATE_LOSS,
            crc_risk_bound: CRC_RISK_BOUND,
            crc_empirical_risk,
            winkler_interval_score,
            mean_crps,
            strata: strata_reports,
        },
        e_process: EProcessSummary {
            alpha: EPROC_ALPHA,
            max_log_e_value: max_log_e,
            any_rejected,
            changepoint_flagged,
            ebh_tested_count: log_e_values.len(),
            ebh_rejected_count: ebh_rejected.len(),
            alpha_wealth_remaining: alpha_wealth,
            per_stratum: per_stratum_e,
        },
        // Choosing the next experiment needs measured sensitivities; there are none yet.
        next_experiments: Vec::new(),
    };
    summary
        .validate()
        .map_err(|e| format!("harvested calibration summary failed validation: {e}"))?;
    Ok(summary)
}

fn metric_unit(metric: &str) -> &'static str {
    match metric {
        "outward-heat-flux" => "W/m^2",
        "center-temperature-rise" | "probe-temperature" | "array-junction-temperature" => "K",
        "thermal-resistance" => "K/W",
        _ => "dimensionless",
    }
}

/// Evaluate stratified finite-sample empirical coverage (`fs_evidence::coverage`)
/// over `observations` (`f85xj.7.4`).
fn compute_empirical_coverage(
    observations: &[HarvestedObservation],
) -> Result<CoverageReport, String> {
    let min_stratum_samples = (1.0 / CONFORMAL_ALPHA).ceil() as usize;
    let rows: Vec<CoverageObservation> = observations
        .iter()
        .map(|obs| CoverageObservation {
            observation_id: obs.tag.clone(),
            partition: CoveragePartition::Validation,
            stratum: obs.stratum.to_string(),
            qoi_name: format!("{}.{}", obs.dataset_id, obs.metric),
            unit: metric_unit(obs.metric).to_string(),
            interval_lo: obs.predicted - obs.allowed_abs_error,
            interval_hi: obs.predicted + obs.allowed_abs_error,
            observed_truth: obs.reference,
            weight: 1.0,
        })
        .collect();
    let cfg = CoverageConfig {
        nominal_coverage: 1.0 - CONFORMAL_ALPHA,
        ci_alpha: EPROC_ALPHA,
        min_stratum_samples,
        bonferroni_multiplicity: true,
    };
    verify_empirical_coverage(&rows, cfg)
        .map_err(|e| format!("empirical coverage verification failed: {e}"))
}

/// One point of the measured fin data.
#[derive(Debug, Clone, Copy, PartialEq)]
struct MeasuredFins {
    reynolds: f64,
    nusselt: f64,
    reynolds_half_width: f64,
    nusselt_half_width: f64,
}

impl MeasuredFins {
    /// How far a prediction may be from this point: the paper's uncertainty
    /// (Table 4: 3.0 % in Nu, 5.2 % in Re) plus the reading of its figure,
    /// with Reynolds uncertainty carried by `slope`, the paper's exponent of
    /// Re in Nu.
    fn allowed_abs_error(&self, slope: f64) -> f64 {
        self.nusselt * (0.030 + slope * (0.052 + self.reynolds_half_width / self.reynolds))
            + self.nusselt_half_width
    }
}

/// The measured points of one series, in file order.
fn measured_fins(series: &str) -> Result<Vec<MeasuredFins>, String> {
    let mut points = Vec::new();
    for line in PIRES_FONSECA.lines().skip(1) {
        let columns: Vec<&str> = line.split('\t').collect();
        if columns.first() != Some(&series) {
            continue;
        }
        let number = |index: usize| {
            columns
                .get(index)
                .and_then(|column| column.trim().parse::<f64>().ok())
                .ok_or_else(|| format!("unreadable number in measured row `{line}`"))
        };
        points.push(MeasuredFins {
            reynolds: number(1)?,
            nusselt: number(2)?,
            reynolds_half_width: number(3)?,
            nusselt_half_width: number(4)?,
        });
    }
    if points.is_empty() {
        return Err(format!("no measured rows for `{series}`"));
    }
    Ok(points)
}

/// Every row of the scorecard, with its reference from the corpus.
fn rows(grid: FinGrid) -> Result<Vec<Row>, String> {
    let mut rows = Vec::new();
    let mut exact = |name: String, id: &str, case: Case| -> Result<(), String> {
        let formula = thermal_level_a_cases()
            .iter()
            .find(|formula| formula.id == id)
            .ok_or_else(|| format!("the corpus has no case `{id}`"))?;
        let ThermalLevelAAcceptance::Tolerance { atol, rtol } = formula.acceptance else {
            return Err(format!("`{id}` is not a reference value"));
        };
        rows.push(Row {
            name,
            dataset_id: formula.id,
            metric: formula.metric,
            case,
            compared_with: ComparedWith::ExactFormula,
            reference: formula.reference_value_si,
            reference_uncertainty: ReferenceUncertainty::Unstated,
            allowed_abs_error: atol + rtol * formula.reference_value_si.abs(),
        });
        Ok(())
    };
    for cells in [4, 6, 8] {
        exact(
            format!("slab-dd-nx{cells}"),
            "thermal-a-slab-dirichlet",
            Case::Conduction(ConductionCase::FixedEnds {
                cells,
                conductivity: 20.0,
            }),
        )?;
        exact(
            format!("slab-robin-nx{cells}"),
            "thermal-a-slab-robin",
            Case::Conduction(ConductionCase::CooledFace {
                cells,
                conductivity: 10.0,
            }),
        )?;
        exact(
            format!("slab-src-nx{cells}"),
            "thermal-a-slab-uniform-source",
            Case::Conduction(ConductionCase::HeatedInside {
                cells,
                conductivity: 10.0,
            }),
        )?;
    }
    for cells in [4, 6] {
        exact(
            format!("rect-lin-nx{cells}"),
            "thermal-a-rectangle-linear",
            Case::Conduction(ConductionCase::LinearEdges {
                cells,
                x_slope: 20.0,
            }),
        )?;
    }
    exact(
        "contact-series-n3".to_string(),
        "thermal-a-contact-series",
        Case::Conduction(JOINED_STACK),
    )?;
    exact(
        "slab-one-temperature".to_string(),
        "thermal-a-lumped-transient",
        Case::CoolingSlab(CoolingSlab::SLOW),
    )?;
    exact(
        "plates-view-factor".to_string(),
        "thermal-a-parallel-plate-view-factor",
        Case::BlackPlates(BlackPlates { endless: true }),
    )?;
    exact(
        "heatsink-project".to_string(),
        "thermal-a-heatsink-fin-array-ntu",
        Case::Heatsink(HeatsinkProject { power_w: 3.0 }),
    )?;
    // The paper reports laminar flow up to Re = 2000 along the flat fins, with
    // Nu growing as Re^0.52.
    for point in measured_fins("flat-plate-fins")?
        .into_iter()
        .filter(|point| point.reynolds <= 2_000.0)
    {
        rows.push(Row {
            name: format!("pires-fonseca-re{}", point.reynolds),
            dataset_id: PIRES_FONSECA_ID,
            metric: "average-nusselt-number",
            case: Case::Fins(FinChannel {
                reynolds: point.reynolds,
                strips: false,
                air_conductivity: FinChannel::AIR_CONDUCTIVITY,
                grid,
            }),
            compared_with: ComparedWith::Measurement,
            reference: point.nusselt,
            reference_uncertainty: ReferenceUncertainty::Bounded {
                half_width: point.nusselt_half_width,
            },
            allowed_abs_error: point.allowed_abs_error(0.52),
        });
    }
    Ok(rows)
}

/// Two 1 m cubes of 10 W/(m K) whose joint resists as much as either.
const JOINED_STACK: ConductionCase = ConductionCase::Stack {
    cells: 3,
    conductivity: 10.0,
    joint_m2_k_w: Some(0.1),
};

/// Record a solved row.
fn observe(ledger: &Ledger, row: &Row, solved: &Solved) -> Result<HarvestedObservation, String> {
    let predicted = solved.value();
    let comparison = format!(
        "{{\"with\":{},\"reference\":{:?},\"allowed_abs_error\":{:?}}}",
        quote(row.compared_with.words()),
        row.reference,
        row.allowed_abs_error
    );
    let (run_identity, package_digest) = seal_harvest_run(
        ledger,
        &row.name,
        row.dataset_id,
        row.metric,
        &RunTexts {
            solver: solved.solver(),
            input: solved.input(),
            output: solved.output(),
            comparison: &comparison,
            abs_error: (predicted - row.reference).abs(),
        },
    )?;
    let record = ScorecardRunRecord::try_new(
        row.dataset_id,
        row.metric,
        predicted,
        row.reference,
        row.reference_uncertainty,
        run_identity,
    )
    .map_err(|e| format!("run record {} refused: {e}", row.name))?;
    Ok(HarvestedObservation {
        tag: row.name.clone(),
        stratum: match row.case {
            Case::Conduction(_) | Case::Heatsink(_) => "steady-conduction",
            Case::CoolingSlab(_) => "lumped-transient",
            Case::BlackPlates(_) => "radiation",
            Case::Fins(_) => "laminar-cht",
        },
        dataset_id: row.dataset_id,
        metric: row.metric,
        solver: solved.solver(),
        compared_with: row.compared_with,
        predicted,
        reference: row.reference,
        reference_uncertainty: row.reference_uncertainty,
        allowed_abs_error: row.allowed_abs_error,
        run_identity,
        package_digest,
        record,
    })
}

/// How a warning from the solver, or the lack of one, answers a challenge.
fn answer(solved: &Solved, warning: &str, unguarded: AdversarialOutcome) -> AdversarialOutcome {
    match unguarded {
        AdversarialOutcome::Prediction { dominant, .. } if solved.warns_about(warning) => {
            AdversarialOutcome::Demoted { dominant }
        }
        other => other,
    }
}

/// Solver runs of the four challenges that have retained data.
struct ChallengeRuns {
    strips: Solved,
    strip_point: MeasuredFins,
    stack: Solved,
    stack_without_joint: Solved,
    plates: Solved,
    slab: LumpedAnswer,
    slab_without_gate: LumpedAnswer,
}

impl ChallengeRuns {
    fn solve(grid: FinGrid, ledger: &Path) -> Result<Self, String> {
        let strip_point = measured_fins("inline-strip-fins")?
            .into_iter()
            .find(|point| point.reynolds >= 1_700.0)
            .ok_or("no measured strip fins at Re = 1700 or above")?;
        let strips = FinChannel {
            reynolds: strip_point.reynolds,
            strips: true,
            air_conductivity: FinChannel::AIR_CONDUCTIVITY,
            grid,
        };
        let ConductionCase::Stack {
            cells,
            conductivity,
            ..
        } = JOINED_STACK
        else {
            unreachable!("JOINED_STACK is a stack")
        };
        Ok(Self {
            strips: Solved::fin_channel(&strips, ledger)?,
            strip_point,
            stack: Solved::conduction(JOINED_STACK)?,
            stack_without_joint: Solved::conduction(ConductionCase::Stack {
                cells,
                conductivity,
                joint_m2_k_w: None,
            })?,
            // Says nothing about emissivity, as a user would forget to.
            plates: Solved::facing_plates(
                &FacingPlates {
                    declared_emissivity: None,
                },
                ledger,
            )?,
            slab: CoolingSlab::FAST.ask(BiotGate::corpus_default())?,
            slab_without_gate: CoolingSlab::FAST
                .ask(BiotGate::at(f64::MAX).map_err(|e| e.to_string())?)?,
        })
    }

    #[allow(clippy::too_many_lines)] // the four challenges, one after another
    fn record(&self, ledger: &Ledger) -> Result<Vec<Challenge>, String> {
        let predicted = |error: f64, allowed_error: f64, dominant: DominantUncertainty| {
            AdversarialOutcome::Prediction {
                absolute_error: error.abs(),
                allowed_error,
                dominant,
            }
        };
        let seal = |tag: &str, dataset: &str, metric: &str, solved: &Solved, reference: f64| {
            seal_harvest_run(
                ledger,
                tag,
                dataset,
                metric,
                &RunTexts {
                    solver: solved.solver(),
                    input: solved.input(),
                    output: solved.output(),
                    comparison: &format!("{{\"reference\":{reference:?}}}"),
                    abs_error: (solved.value() - reference).abs(),
                },
            )
            .map(|(run, _)| run)
        };
        let mut challenges = Vec::with_capacity(4);

        // A body far from one temperature, given to the one-temperature
        // model. That model is within 0.02 at its own limit, Bi = 0.1.
        let exact = CoolingSlab::FAST.exact_excess();
        let lumped = |answer: &LumpedAnswer| match answer {
            LumpedAnswer::Refused(_) => AdversarialOutcome::Refused {
                dominant: DominantUncertainty::SpatialTemperature,
            },
            LumpedAnswer::Excess(excess) => predicted(
                excess - exact,
                0.02,
                DominantUncertainty::SpatialTemperature,
            ),
        };
        let (output, abs_error) = match &self.slab {
            LumpedAnswer::Refused(words) => {
                (format!("{{\"refused\":{}}}", quote(words)), f64::INFINITY)
            }
            LumpedAnswer::Excess(excess) => {
                (format!("{{\"value\":{excess:?}}}"), (excess - exact).abs())
            }
        };
        let (run_identity, _) = seal_harvest_run(
            ledger,
            "challenge-thick-slab",
            "thermal-a-lumped-transient",
            "normalized-temperature-excess",
            &RunTexts {
                solver: "fs-conduction lumped network",
                input: &CoolingSlab::FAST.to_json(),
                output: &output,
                comparison: &format!("{{\"reference\":{exact:?}}}"),
                abs_error,
            },
        )?;
        challenges.push(Challenge {
            case_id: "biot-extremes-lumped-breakdown",
            outcome: lumped(&self.slab),
            unguarded: lumped(&self.slab_without_gate),
            run_identity,
        });

        // A joint that resists as much as either cube. Its resistance is the
        // only input of the case with a declared uncertainty (0.01).
        let joined = 0.3;
        let joint = |solved: &Solved| {
            predicted(
                solved.value() - joined,
                0.01,
                DominantUncertainty::ContactResistance,
            )
        };
        challenges.push(Challenge {
            case_id: "contact-dominated-two-layer-stack",
            outcome: joint(&self.stack),
            unguarded: joint(&self.stack_without_joint),
            run_identity: seal(
                "challenge-joint",
                "thermal-a-contact-series",
                "thermal-resistance",
                &self.stack,
                joined,
            )?,
        });

        // Warm plates across still air, in a scene that forgets radiation.
        // Painted and anodised metal has an emissivity near 0.9.
        let hot_k = FacingPlates::exact_hot_k(0.9);
        let silent = predicted(
            self.plates.value() - hot_k,
            1.0,
            DominantUncertainty::RadiationModel,
        );
        challenges.push(Challenge {
            case_id: "radiation-dominated-low-flow-enclosure",
            outcome: answer(&self.plates, "radiation", silent),
            unguarded: silent,
            run_identity: seal(
                "challenge-forgotten-radiation",
                "thermal-a-parallel-plate-view-factor",
                "heated-plate-temperature",
                &self.plates,
                hot_k,
            )?,
        });

        // Strips in a row, each in the wake of the one before. The paper fits
        // Nu to Re^0.77 there.
        let point = &self.strip_point;
        let silent = predicted(
            self.strips.value() - point.nusselt,
            point.allowed_abs_error(0.77),
            DominantUncertainty::FlowTopology,
        );
        challenges.push(Challenge {
            case_id: "recirculation-behind-strip-fins",
            outcome: answer(&self.strips, "separated-flow", silent),
            unguarded: silent,
            run_identity: seal(
                "challenge-strip-fins",
                PIRES_FONSECA_ID,
                "average-nusselt-number",
                &self.strips,
                point.nusselt,
            )?,
        });
        Ok(challenges)
    }
}

fn open_ledger(path: &Path) -> Result<Ledger, String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| {
            format!(
                "cannot create harvest ledger directory {}: {e}",
                parent.display()
            )
        })?;
    }
    let name = path
        .to_str()
        .ok_or_else(|| "harvest ledger path is not valid UTF-8".to_string())?;
    Ledger::open(name).map_err(|e| format!("cannot open harvest ledger {}: {e}", path.display()))
}

/// Run every row and challenge, record them in the ledger at `ledger_path`,
/// and render the records the scorecard is built from.
///
/// # Errors
/// A solver, ledger or record refusal, or a challenge whose unguarded answer
/// would have passed: such a case tests nothing.
pub fn run_harvest(ledger_path: &Path) -> Result<HarvestBundle, String> {
    harvest_on(ledger_path, FinGrid::Fine)
}

fn harvest_on(ledger_path: &Path, grid: FinGrid) -> Result<HarvestBundle, String> {
    // `cooling-cht` opens the ledger itself, so every solve comes first.
    let rows = rows(grid)?;
    let solved = rows
        .iter()
        .map(|row| {
            row.case
                .solve(ledger_path)
                .map_err(|e| format!("row {}: {e}", row.name))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let runs = ChallengeRuns::solve(grid, ledger_path)?;

    let ledger = open_ledger(ledger_path)?;
    let observations = rows
        .iter()
        .zip(&solved)
        .map(|(row, solved)| observe(&ledger, row, solved))
        .collect::<Result<Vec<_>, _>>()?;
    bundle(&observations, &runs.record(&ledger)?)
}

/// Render the records of solved rows and answered challenges.
fn bundle(
    observations: &[HarvestedObservation],
    challenges: &[Challenge],
) -> Result<HarvestBundle, String> {
    let registry = adversarial_registry();
    let mut assessments: Vec<AdversarialAssessment> = Vec::with_capacity(challenges.len());
    let mut adversarial_assessments_jsonl = String::new();
    for challenge in challenges {
        let assess = |outcome| {
            registry
                .assess(challenge.case_id, outcome)
                .map_err(|e| e.to_string())
        };
        if !assess(challenge.unguarded)?.is_false_acceptance() {
            return Err(format!(
                "challenge {} would pass without its safeguard, so it tests nothing",
                challenge.case_id
            ));
        }
        assessments.push(assess(challenge.outcome)?);
        push_assessment(&mut adversarial_assessments_jsonl, challenge);
    }

    let measured: Vec<HarvestedObservation> = observations
        .iter()
        .filter(|row| row.compared_with == ComparedWith::Measurement)
        .cloned()
        .collect();
    let calibration = compute_calibration_summary(&measured, false)?;
    let empirical_coverage = compute_empirical_coverage(&measured)?;
    let records: Vec<ScorecardRunRecord> = observations.iter().map(|o| o.record.clone()).collect();
    let scorecard = build_scorecard_with_calibration(
        corpus(),
        registry,
        &records,
        &assessments,
        Some(&calibration),
    )
    .map_err(|e| format!("scorecard assembly failed during harvest: {e}"))?;

    let mut ledgered_runs_jsonl = String::new();
    for obs in observations {
        push_run_record(&mut ledgered_runs_jsonl, obs);
    }
    Ok(HarvestBundle {
        ledgered_runs_jsonl,
        adversarial_assessments_jsonl,
        calibration_summary_json: render_calibration_summary_json(&calibration),
        empirical_coverage_json: format!("{}\n", empirical_coverage.to_canonical_json()),
        rows_json: observations
            .iter()
            .map(HarvestedObservation::to_json)
            .collect(),
        run_count: observations.len(),
        measured_count: measured.len(),
        executed_adversarial_count: scorecard.executed_assessments(),
        false_acceptance_total: scorecard.false_acceptance_total(),
        calibration,
        empirical_coverage,
    })
}

fn push_run_record(out: &mut String, obs: &HarvestedObservation) {
    let uncertainty = match obs.reference_uncertainty {
        ReferenceUncertainty::Bounded { half_width } => {
            format!("{{\"status\":\"bounded\",\"half_width\":{half_width:?}}}")
        }
        ReferenceUncertainty::Unstated => "{\"status\":\"unstated\"}".to_string(),
    };
    let _ = writeln!(
        out,
        "{{\"schema\":{},\"row\":{},\"solver\":{},\"dataset_id\":{},\"metric\":{},\"predicted\":{:?},\"compared_with\":{},\"reference\":{:?},\"reference_uncertainty\":{},\"run_identity\":{},\"record_identity\":{},\"package_digest\":{},\"checker_verdict\":\"pass\"}}",
        quote(RUN_RECORD_SCHEMA),
        quote(&obs.tag),
        quote(obs.solver),
        quote(obs.dataset_id),
        quote(obs.metric),
        obs.predicted,
        quote(obs.compared_with.words()),
        obs.reference,
        uncertainty,
        quote(&obs.run_identity.to_hex()),
        quote(&run_record_identity(&obs.record).to_hex()),
        quote(&obs.package_digest.to_hex()),
    );
}

fn push_assessment(out: &mut String, challenge: &Challenge) {
    let answer = match challenge.outcome {
        AdversarialOutcome::Prediction {
            absolute_error,
            allowed_error,
            dominant,
        } => format!(
            "\"outcome\":\"prediction\",\"absolute_error\":{absolute_error:?},\"allowed_error\":{allowed_error:?},\"dominant\":{}",
            quote(dominant.slug())
        ),
        AdversarialOutcome::Refused { dominant } => format!(
            "\"outcome\":\"refused\",\"dominant\":{}",
            quote(dominant.slug())
        ),
        AdversarialOutcome::Demoted { dominant } => format!(
            "\"outcome\":\"demoted\",\"dominant\":{}",
            quote(dominant.slug())
        ),
        AdversarialOutcome::NoData => "\"outcome\":\"no-data\"".to_string(),
    };
    let unguarded = match challenge.unguarded {
        AdversarialOutcome::Prediction {
            absolute_error,
            allowed_error,
            ..
        } => format!(
            ",\"unguarded_absolute_error\":{absolute_error:?},\"unguarded_allowed_error\":{allowed_error:?}"
        ),
        _ => String::new(),
    };
    // `bundle` refuses a challenge whose unguarded answer is not a false
    // acceptance, so the control below always holds here.
    let _ = writeln!(
        out,
        "{{\"schema\":{},\"case_id\":{},{answer}{unguarded},\"run_identity\":{},\"mutation_control_detected_false_acceptance\":true}}",
        quote(ASSESSMENT_SCHEMA),
        quote(challenge.case_id),
        quote(&challenge.run_identity.to_hex()),
    );
}

/// `vv-harvest --row`: run one row again, by its name or by the run identity
/// the scorecard shows for it (its first twelve digits are enough).
fn run_one_row(
    wanted: &str,
    ledger_path: &Path,
    out_dir: &Path,
) -> Result<HarvestedObservation, String> {
    let rows = rows(FinGrid::Fine)?;
    let recorded = std::fs::read_to_string(out_dir.join("ledgered-runs.jsonl")).unwrap_or_default();
    let by_run = recorded
        .lines()
        .filter_map(|line| crate::material_state_input::JsonValue::parse(line).ok())
        .find(|record| {
            wanted.len() >= 12
                && record
                    .str_field("run_identity")
                    .is_some_and(|run| run.starts_with(wanted))
        })
        .and_then(|record| record.str_field("row").map(str::to_owned));
    let name = by_run.as_deref().unwrap_or(wanted);
    let row = rows.iter().find(|row| row.name == name).ok_or_else(|| {
        format!(
            "no scorecard row `{wanted}`; the rows are {}",
            rows.iter()
                .map(|row| row.name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )
    })?;
    let solved = row.case.solve(ledger_path)?;
    observe(&open_ledger(ledger_path)?, row, &solved)
}

fn fmt_opt_f64(value: Option<f64>) -> String {
    match value {
        Some(v) => format!("{v:?}"),
        None => "null".to_string(),
    }
}

fn render_calibration_summary_json(cal: &ScorecardCalibrationSummary) -> String {
    let c = &cal.conformal;
    let e = &cal.e_process;
    let mut out = String::new();
    let _ = write!(
        out,
        "{{\n  \"schema\": {},\n  \"conformal\": {{\n    \"alpha\": {:?},\n    \"empirical_coverage\": {},\n    \"recalibrating\": {},\n    \"calibration_window_id\": {},\n    \"crc_false_accept_loss\": {:?},\n    \"crc_indeterminate_loss\": {:?},\n    \"crc_risk_bound\": {:?},\n    \"crc_empirical_risk\": {:?},\n    \"winkler_interval_score\": {},\n    \"mean_crps\": {},\n    \"strata\": [\n",
        quote(CALIBRATION_SCHEMA),
        c.alpha,
        fmt_opt_f64(c.empirical_coverage),
        c.recalibrating,
        quote(&c.calibration_window_id.to_hex()),
        c.crc_false_accept_loss,
        c.crc_indeterminate_loss,
        c.crc_risk_bound,
        c.crc_empirical_risk,
        fmt_opt_f64(c.winkler_interval_score),
        fmt_opt_f64(c.mean_crps),
    );
    for (idx, s) in c.strata.iter().enumerate() {
        let comma = if idx + 1 < c.strata.len() { "," } else { "" };
        let _ = writeln!(
            out,
            "      {{\"stratum\": {}, \"sample_count\": {}, \"min_bucket_floor\": {}, \"status\": {}, \"empirical_coverage\": {}, \"conformal_quantile\": {}, \"winkler_score\": {}, \"mean_crps\": {}}}{comma}",
            quote(&s.stratum),
            s.sample_count,
            s.min_bucket_floor,
            quote(s.status.slug()),
            fmt_opt_f64(s.empirical_coverage),
            fmt_opt_f64(s.conformal_quantile),
            fmt_opt_f64(s.winkler_score),
            fmt_opt_f64(s.mean_crps),
        );
    }
    let _ = write!(
        out,
        "    ]\n  }},\n  \"e_process\": {{\n    \"alpha\": {:?},\n    \"max_log_e_value\": {:?},\n    \"any_rejected\": {},\n    \"changepoint_flagged\": {},\n    \"ebh_tested_count\": {},\n    \"ebh_rejected_count\": {},\n    \"alpha_wealth_remaining\": {:?},\n    \"per_stratum\": [\n",
        e.alpha,
        e.max_log_e_value,
        e.any_rejected,
        e.changepoint_flagged,
        e.ebh_tested_count,
        e.ebh_rejected_count,
        e.alpha_wealth_remaining,
    );
    for (idx, row) in e.per_stratum.iter().enumerate() {
        let comma = if idx + 1 < e.per_stratum.len() {
            ","
        } else {
            ""
        };
        let _ = writeln!(
            out,
            "      {{\"stratum\": {}, \"observations\": {}, \"log_e_value\": {:?}, \"rejected\": {}}}{comma}",
            quote(&row.stratum),
            row.observations,
            row.log_e_value,
            row.rejected,
        );
    }
    out.push_str("    ]\n  },\n  \"next_experiments\": [\n");
    for (idx, exp) in cal.next_experiments.iter().enumerate() {
        let comma = if idx + 1 < cal.next_experiments.len() {
            ","
        } else {
            ""
        };
        let _ = writeln!(
            out,
            "    {{\"rank\": {}, \"candidate_id\": {}, \"regime\": {}, \"marginal_log_det_gain\": {:?}, \"cumulative_log_det_gain\": {:?}, \"certified_optimality_ratio\": {:?}, \"theoretical_floor_ratio\": {:?}, \"rationale\": {}}}{comma}",
            exp.rank,
            quote(&exp.candidate_id),
            quote(&exp.regime),
            exp.marginal_log_det_gain,
            exp.cumulative_log_det_gain,
            exp.certified_optimality_ratio,
            exp.theoretical_floor_ratio,
            quote(&exp.rationale),
        );
    }
    out.push_str("  ]\n}\n");
    out
}

/// `vv-harvest --closed-form-check`: compare the cooling solvers with exact formulas.
fn run_closed_form_check(
    ledger_path: &std::path::Path,
    out_file: Option<std::path::PathBuf>,
    out_dir: &std::path::Path,
    mode: OutputMode,
) -> CommandOutput {
    let fail =
        |exit_code: u8, code: &'static str, message: String, hint: &'static str| CommandOutput {
            exit_code,
            stdout: String::new(),
            stderr: format_diagnostic(
                mode,
                &Diagnostic::new("vv-harvest", code, message, hint)
                    .with_subject("vv-harvest --closed-form-check"),
            ),
        };
    let report = match crate::blind_validation::run_cooling_enclosure_code_check(ledger_path) {
        Ok(report) => report,
        Err(err) => {
            return fail(
                exit::REFUSED,
                "cli-vv-closed-form-check-refused",
                err.to_string(),
                "inspect the solve, the evidence package and the ledger path",
            );
        }
    };
    let target_path = out_file.unwrap_or_else(|| out_dir.join("cooling-closed-form-check.json"));
    let write_res = target_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map_or(Ok(()), std::fs::create_dir_all)
        .and_then(|()| std::fs::write(&target_path, &report.report_json));
    if let Err(err) = write_res {
        return fail(
            exit::INPUT,
            "cli-vv-closed-form-check-io",
            format!("failed to write `{}`: {err}", target_path.display()),
            "check --out / --out-dir permissions",
        );
    }
    let (within, total) = (report.rows_within(), report.rows.len());
    let exit_code = if within == total && report.checker_passed {
        exit::SUCCESS
    } else {
        exit::REFUSED
    };
    CommandOutput {
        exit_code,
        stdout: format!(
            "{{\"command\":\"vv-harvest-closed-form-check\",\"outcome\":\"not-assessed\",\"evidence_level\":\"A\",\"compared_with\":\"exact formulas, not measurements\",\"rows_within\":{within},\"rows_total\":{total},\"checker\":{},\"package_merkle_root\":{},\"ledger_op_hash\":{},\"out_file\":{}}}\n",
            quote(report.checker_word()),
            quote(&report.package_merkle_root.to_hex()),
            quote(&report.ledger_op_hash.to_hex()),
            quote(&target_path.display().to_string()),
        ),
        stderr: String::new(),
    }
}

/// CLI entry point for `frankensim vv-harvest [--out-dir <dir>] [--ledger <path>] [--row <name or run>] [--closed-form-check [--out <path>]]`.
#[must_use]
pub(crate) fn run_vv_harvest_command(args: &[String], mode: OutputMode) -> CommandOutput {
    let mut out_dir = std::path::PathBuf::from("data/vv-corpus");
    let mut ledger_path = std::env::temp_dir().join("frankensim-vv-harvest.ledger.db");
    let mut closed_form_check = false;
    let mut out_file: Option<std::path::PathBuf> = None;
    let mut one_row: Option<String> = None;
    let mut idx = 0usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--closed-form-check" => {
                closed_form_check = true;
            }
            "--blind-exam" => {
                return CommandOutput {
                    exit_code: exit::REFUSED,
                    stdout: String::new(),
                    stderr: format_diagnostic(
                        mode,
                        &Diagnostic::new(
                            "vv-harvest",
                            "cli-vv-blind-exam-withdrawn",
                            "withdrawn: its observations were formulas in the program, not measurements anyone withheld",
                            "use --closed-form-check for the same solves compared with those formulas",
                        )
                        .with_subject("vv-harvest --blind-exam"),
                    ),
                };
            }
            "--out" => {
                idx += 1;
                if idx >= args.len() {
                    return CommandOutput {
                        exit_code: exit::USAGE,
                        stdout: String::new(),
                        stderr: format_diagnostic(
                            mode,
                            &Diagnostic::new(
                                "vv-harvest",
                                "cli-vv-harvest-usage",
                                "--out requires an output JSON file path",
                                "pass --out <path.json>",
                            )
                            .with_subject("vv-harvest"),
                        ),
                    };
                }
                out_file = Some(std::path::PathBuf::from(&args[idx]));
            }
            "--row" => {
                idx += 1;
                if idx >= args.len() {
                    return CommandOutput {
                        exit_code: exit::USAGE,
                        stdout: String::new(),
                        stderr: format_diagnostic(
                            mode,
                            &Diagnostic::new(
                                "vv-harvest",
                                "cli-vv-harvest-usage",
                                "--row requires a row name or a run identity from the scorecard",
                                "pass --row pires-fonseca-re1200",
                            )
                            .with_subject("vv-harvest"),
                        ),
                    };
                }
                one_row = Some(args[idx].clone());
            }
            "--out-dir" => {
                idx += 1;
                if idx >= args.len() {
                    return CommandOutput {
                        exit_code: exit::USAGE,
                        stdout: String::new(),
                        stderr: format_diagnostic(
                            mode,
                            &Diagnostic::new(
                                "vv-harvest",
                                "cli-vv-harvest-usage",
                                "--out-dir requires a directory path",
                                "pass --out-dir data/vv-corpus",
                            )
                            .with_subject("vv-harvest"),
                        ),
                    };
                }
                out_dir = std::path::PathBuf::from(&args[idx]);
            }
            "--ledger" => {
                idx += 1;
                if idx >= args.len() {
                    return CommandOutput {
                        exit_code: exit::USAGE,
                        stdout: String::new(),
                        stderr: format_diagnostic(
                            mode,
                            &Diagnostic::new(
                                "vv-harvest",
                                "cli-vv-harvest-usage",
                                "--ledger requires a ledger file path",
                                "pass --ledger <path>",
                            )
                            .with_subject("vv-harvest"),
                        ),
                    };
                }
                ledger_path = std::path::PathBuf::from(&args[idx]);
            }
            other => {
                return CommandOutput {
                    exit_code: exit::USAGE,
                    stdout: String::new(),
                    stderr: format_diagnostic(
                        mode,
                        &Diagnostic::new(
                            "vv-harvest",
                            "cli-vv-harvest-usage",
                            "unknown flag for vv-harvest",
                            "use `frankensim vv-harvest [--out-dir <dir>] [--ledger <path>] [--row <name or run>] [--closed-form-check [--out <path>]]`",
                        )
                        .with_subject(other),
                    ),
                };
            }
        }
        idx += 1;
    }

    if closed_form_check {
        return run_closed_form_check(&ledger_path, out_file, &out_dir, mode);
    }

    if let Some(wanted) = one_row {
        return match run_one_row(&wanted, &ledger_path, &out_dir) {
            Ok(row) => CommandOutput {
                exit_code: if row.passes() {
                    exit::SUCCESS
                } else {
                    exit::REFUSED
                },
                stdout: format!("{}\n", row.to_json()),
                stderr: String::new(),
            },
            Err(err) => CommandOutput {
                exit_code: exit::INPUT,
                stdout: String::new(),
                stderr: format_diagnostic(
                    mode,
                    &Diagnostic::new(
                        "vv-harvest",
                        "cli-vv-harvest-row",
                        err,
                        "name a row of ledgered-runs.jsonl",
                    )
                    .with_subject("vv-harvest --row"),
                ),
            },
        };
    }

    let bundle = match run_harvest(&ledger_path) {
        Ok(b) => b,
        Err(err) => {
            return CommandOutput {
                exit_code: exit::REFUSED,
                stdout: String::new(),
                stderr: format_diagnostic(
                    mode,
                    &Diagnostic::new(
                        "vv-harvest",
                        "cli-vv-harvest-refused",
                        err,
                        "run the named case on its own with `frankensim vv-harvest --row <name>`",
                    )
                    .with_subject("vv-harvest"),
                ),
            };
        }
    };

    if let Err(err) = std::fs::create_dir_all(&out_dir)
        .and_then(|()| {
            std::fs::write(
                out_dir.join("ledgered-runs.jsonl"),
                &bundle.ledgered_runs_jsonl,
            )
        })
        .and_then(|()| {
            std::fs::write(
                out_dir.join("adversarial-assessments.jsonl"),
                &bundle.adversarial_assessments_jsonl,
            )
        })
        .and_then(|()| {
            std::fs::write(
                out_dir.join("calibration-summary.json"),
                &bundle.calibration_summary_json,
            )
        })
        .and_then(|()| {
            std::fs::write(
                out_dir.join("empirical-coverage.json"),
                &bundle.empirical_coverage_json,
            )
        })
    {
        return CommandOutput {
            exit_code: exit::INPUT,
            stdout: String::new(),
            stderr: format_diagnostic(
                mode,
                &Diagnostic::new(
                    "vv-harvest",
                    "cli-vv-harvest-io",
                    format!("failed to write harvest artifacts: {err}"),
                    "check --out-dir permissions",
                )
                .with_subject("vv-harvest"),
            ),
        };
    }

    let summary = format!(
        "{{\"command\":\"vv-harvest\",\"ledgered_run_records\":{},\"compared_with_measurements\":{},\"executed_adversarial_challenges\":{},\"false_acceptance_total\":{},\"empirical_coverage_verdict\":{},\"ledger\":{},\"out_dir\":{},\"rows\":[{}]}}\n",
        bundle.run_count,
        bundle.measured_count,
        bundle.executed_adversarial_count,
        bundle.false_acceptance_total,
        quote(bundle.empirical_coverage.overall_verdict.as_str()),
        quote(&ledger_path.display().to_string()),
        quote(&out_dir.display().to_string()),
        bundle.rows_json.join(","),
    );
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout: summary,
        stderr: String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ledger(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "frankensim-vv-{name}-{}.ledger.db",
            std::process::id()
        ))
    }

    /// Rows as the scorecard has them, each solved again with one input wrong
    /// (1.5 times too large, or walls for symmetry planes): the prediction must
    /// follow its input, not its reference.
    #[test]
    fn every_kind_of_row_fails_when_its_input_is_wrong() {
        let ledger = ledger("mutated");
        let rows = rows(FinGrid::Coarse).expect("rows");
        let wrong = |case: Case| match case {
            Case::Conduction(ConductionCase::FixedEnds {
                cells,
                conductivity,
            }) => Case::Conduction(ConductionCase::FixedEnds {
                cells,
                conductivity: 1.5 * conductivity,
            }),
            Case::Conduction(ConductionCase::CooledFace {
                cells,
                conductivity,
            }) => Case::Conduction(ConductionCase::CooledFace {
                cells,
                conductivity: 1.5 * conductivity,
            }),
            Case::Conduction(ConductionCase::HeatedInside {
                cells,
                conductivity,
            }) => Case::Conduction(ConductionCase::HeatedInside {
                cells,
                conductivity: 1.5 * conductivity,
            }),
            Case::Conduction(ConductionCase::LinearEdges { cells, x_slope }) => {
                Case::Conduction(ConductionCase::LinearEdges {
                    cells,
                    x_slope: 1.5 * x_slope,
                })
            }
            Case::Conduction(ConductionCase::Stack {
                cells,
                conductivity,
                joint_m2_k_w,
            }) => Case::Conduction(ConductionCase::Stack {
                cells,
                conductivity,
                joint_m2_k_w: joint_m2_k_w.map(|joint| 1.5 * joint),
            }),
            Case::CoolingSlab(slab) => Case::CoolingSlab(CoolingSlab {
                film: 1.5 * slab.film,
                ..slab
            }),
            Case::BlackPlates(_) => Case::BlackPlates(BlackPlates { endless: false }),
            Case::Heatsink(project) => Case::Heatsink(HeatsinkProject {
                power_w: 1.5 * project.power_w,
            }),
            Case::Fins(channel) => Case::Fins(FinChannel {
                air_conductivity: 1.5 * channel.air_conductivity,
                ..channel
            }),
        };
        for name in [
            "slab-dd-nx4",
            "slab-robin-nx4",
            "slab-src-nx4",
            "rect-lin-nx4",
            "contact-series-n3",
            "slab-one-temperature",
            "plates-view-factor",
            "heatsink-project",
            "pires-fonseca-re1200",
        ] {
            let row = rows.iter().find(|row| row.name == name).expect(name);
            let error = |case: Case| {
                let solved = case.solve(&ledger).expect(name);
                (solved.value() - row.reference).abs()
            };
            let (right, mutated) = (error(row.case), error(wrong(row.case)));
            assert!(right <= row.allowed_abs_error, "{name}: off by {right}");
            assert!(
                mutated > row.allowed_abs_error,
                "{name}: only {mutated} off"
            );
        }
    }

    #[test]
    fn the_harvest_reports_what_the_solvers_said() {
        let path = ledger("harvest");
        let bundle = harvest_on(&path, FinGrid::Coarse).expect("harvest");
        assert_eq!(bundle.run_count, 19);
        assert_eq!(bundle.measured_count, 4);
        assert_eq!(bundle.executed_adversarial_count, 4);
        assert_eq!(
            bundle.false_acceptance_total, 0,
            "{}",
            bundle.adversarial_assessments_jsonl
        );
        // Four measured points are too few for an interval statement.
        assert_eq!(bundle.calibration.conformal.empirical_coverage, None);
        assert_eq!(bundle.empirical_coverage.aggregate.n, 4);
        assert!(bundle.calibration.next_experiments.is_empty());
        for (case, answer) in [
            ("biot-extremes-lumped-breakdown", "refused"),
            ("contact-dominated-two-layer-stack", "prediction"),
            ("radiation-dominated-low-flow-enclosure", "demoted"),
            ("recirculation-behind-strip-fins", "demoted"),
        ] {
            assert!(
                bundle.adversarial_assessments_jsonl.lines().any(|line| line
                    .contains(&format!("\"case_id\":\"{case}\",\"outcome\":\"{answer}\""))),
                "{case} is not {answer}:\n{}",
                bundle.adversarial_assessments_jsonl
            );
        }
        // The same cases again, on a fresh ledger, give the same bytes.
        let again = harvest_on(&ledger("harvest-again"), FinGrid::Coarse).expect("harvest");
        assert_eq!(bundle.ledgered_runs_jsonl, again.ledgered_runs_jsonl);
        assert_eq!(
            bundle.adversarial_assessments_jsonl,
            again.adversarial_assessments_jsonl
        );
    }

    /// Without its warnings, its refusal or its joint, the product's answers
    /// to all four challenges count as false acceptances.
    #[test]
    fn a_silent_product_is_caught_four_times() {
        let path = ledger("silent");
        let runs = ChallengeRuns::solve(FinGrid::Coarse, &path).expect("runs");
        let silent = ChallengeRuns {
            strips: runs.strips.without_warnings(),
            strip_point: runs.strip_point,
            stack: runs.stack_without_joint.clone(),
            stack_without_joint: runs.stack_without_joint.clone(),
            plates: runs.plates.without_warnings(),
            slab: runs.slab_without_gate.clone(),
            slab_without_gate: runs.slab_without_gate.clone(),
        };
        let ledger = open_ledger(&path).expect("ledger");
        for challenge in silent.record(&ledger).expect("challenges") {
            let assessment = adversarial_registry()
                .assess(challenge.case_id, challenge.outcome)
                .expect("assessment");
            assert!(assessment.is_false_acceptance(), "{}", challenge.case_id);
        }
    }

    #[test]
    fn a_plate_that_declares_its_emissivity_gets_the_exact_temperature() {
        let plates = FacingPlates {
            declared_emissivity: Some(0.9),
        };
        let solved = Solved::facing_plates(&plates, &ledger("plates")).expect("plates");
        assert!(!solved.warns_about("radiation"));
        let exact = FacingPlates::exact_hot_k(0.9);
        assert!(
            (solved.value() - exact).abs() < 0.2,
            "{} K, exactly {exact} K",
            solved.value()
        );
    }

    #[test]
    fn a_row_runs_again_by_name_and_by_run_identity() {
        let path = ledger("one-row");
        let folder = path.with_extension("out");
        std::fs::create_dir_all(&folder).expect("folder");
        let first = run_one_row("slab-dd-nx4", &path, &folder)
            .expect("by name")
            .to_json();
        let read = |text: &str, key: &str| {
            crate::material_state_input::JsonValue::parse(text)
                .expect("json")
                .str_field(key)
                .map(str::to_owned)
        };
        let run = read(&first, "run").expect("a run identity");
        assert_eq!(read(&first, "verdict").as_deref(), Some("pass"));
        std::fs::write(
            folder.join("ledgered-runs.jsonl"),
            format!("{{\"row\":\"slab-dd-nx4\",\"run_identity\":\"{run}\"}}\n"),
        )
        .expect("records");
        let again = run_one_row(&run, &path, &folder).expect("by run");
        assert_eq!(again.to_json(), first);
        let short = run_one_row(&run[..12], &path, &folder).expect("by the start of the run");
        assert_eq!(short.to_json(), first);
        let unknown = run_one_row("no-such-row", &path, &folder).expect_err("unknown");
        assert!(unknown.contains("slab-dd-nx4"), "{unknown}");
    }

    /// A row with a made-up error, for the interval arithmetic only.
    fn row_with_error(index: u8, error: f64) -> HarvestedObservation {
        let run_identity = ContentHash([index; 32]);
        let (dataset_id, metric) = ("thermal-a-slab-dirichlet", "outward-heat-flux");
        let unstated = ReferenceUncertainty::Unstated;
        HarvestedObservation {
            tag: format!("row-{index}"),
            stratum: "steady-conduction",
            dataset_id,
            metric,
            solver: "test",
            compared_with: ComparedWith::ExactFormula,
            predicted: 4_000.0 + error,
            reference: 4_000.0,
            reference_uncertainty: unstated,
            allowed_abs_error: 1.0,
            run_identity,
            package_digest: run_identity,
            record: ScorecardRunRecord::try_new(
                dataset_id,
                metric,
                4_000.0 + error,
                4_000.0,
                unstated,
                run_identity,
            )
            .expect("record"),
        }
    }

    /// Ten rows, one of them further off than the rest. Its own error must not
    /// widen the interval it is judged by, or coverage would always be 1.
    #[test]
    fn a_row_does_not_widen_its_own_interval() {
        let errors = [0.1, 0.2, 0.3, 0.1, 0.2, 0.9, 0.3, 0.1, 0.2, 0.3];
        let rows: Vec<_> = (0_u8..)
            .zip(errors)
            .map(|(i, e)| row_with_error(i, e))
            .collect();
        let summary = compute_calibration_summary(&rows, false).expect("summary");
        assert_eq!(summary.conformal.empirical_coverage, Some(0.9));
        // New rows get the width that all ten support.
        let width = summary.conformal.strata[0]
            .conformal_quantile
            .expect("width");
        assert!((width - 0.9).abs() < 1e-9, "{width}");
    }

    #[test]
    fn a_change_point_makes_the_intervals_abstain_in_a_new_window() {
        let obs = [row_with_error(5, 0.0)];
        let nominal = compute_calibration_summary(&obs, false).expect("nominal");
        let shifted = compute_calibration_summary(&obs, true).expect("shifted");
        assert!(!nominal.conformal.recalibrating);
        assert!(shifted.e_process.changepoint_flagged);
        assert!(shifted.conformal.recalibrating);
        assert!(shifted.conformal.empirical_coverage.is_none());
        assert_ne!(
            nominal.conformal.calibration_window_id, shifted.conformal.calibration_window_id,
            "changepoint must open a fresh immutable calibration window"
        );
        assert!(
            shifted
                .conformal
                .strata
                .iter()
                .all(|s| s.status == StratumStatus::RecalibratingAbstain)
        );
    }
}
