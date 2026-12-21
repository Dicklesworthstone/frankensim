//! Decisive-metrics instrumentation for learned components
//! (bead `frankensim-extreal-program-f85xj.14.2`).
//!
//! RMSE and R^2 flatter surrogates on easy points while hiding catastrophic
//! engineering failures. This module instruments decision events joined to
//! late-arriving ground truth per geometry/regime stratum (Mondrian-style) and
//! computes the metrics that govern safe use:
//! - **False-safe rate** (surrogate accepted & claimed safe, truth violated
//!   requirement or escaped band) — alarms immediately on breach;
//! - **Band coverage** with exact finite-sample Clopper–Pearson CIs (reusing
//!   [`fs_evidence::coverage::clopper_pearson_interval`]);
//! - **OOD detection rate** on truly out-of-domain queries;
//! - **Incorrect non-escalation rate** (never counting escalations as correct
//!   surrogate predictions);
//! - **False-unsafe rate**, **decision flip rate**, **fallback fraction**,
//!   **cost saved per accepted decision**, and explicit **censored/unjoined**
//!   counts (`None` -> `"NO-DATA"`, never silent zero).
//!
//! Any stratum breaching its declared [`MetricThresholds`] sets
//! `auto_demoted = true` and fails [`crate::card::LearnedComponentRegistry::check_live_standing`].

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use fs_evidence::ProvenanceHash;
use fs_evidence::coverage::clopper_pearson_interval;

/// Maximum decision events admitted in one bounded metrics aggregation.
pub const MAX_DECISION_EVENTS: usize = 131_072;

/// Input query's position relative to the component's declared validity domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DomainPosition {
    /// Strictly inside the declared validity domain.
    InDomain,
    /// Inside the domain but near a validity boundary.
    NearBoundary,
    /// Outside the declared validity domain.
    OutOfDomain,
}

impl DomainPosition {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InDomain => "in-domain",
            Self::NearBoundary => "near-boundary",
            Self::OutOfDomain => "out-of-domain",
        }
    }
}

/// Decision made at a surrogate / learned-component integration point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SurrogateDecisionKind {
    /// Accepted the surrogate prediction under its conformal/uncertainty band.
    UseSurrogate,
    /// Escalated to the named classical certified solver.
    Escalate,
    /// Abstained without issuing a prediction.
    Abstain,
}

impl SurrogateDecisionKind {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UseSurrogate => "use-surrogate",
            Self::Escalate => "escalate",
            Self::Abstain => "abstain",
        }
    }
}

/// One logged decision event emitted at a learned-component gate.
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionEvent {
    /// Unique non-blank decision identifier (join key for ground truth).
    pub decision_id: String,
    /// Bound learned-component identifier.
    pub component_id: String,
    /// Governing card version.
    pub card_version: String,
    /// Governing card canonical digest.
    pub card_digest: ProvenanceHash,
    /// Geometry family or operating regime stratum (Mondrian-style segment).
    pub stratum: String,
    /// Position of the query relative to the validity domain.
    pub domain_position: DomainPosition,
    /// Action chosen at the gate (`UseSurrogate`, `Escalate`, `Abstain`).
    pub decision: SurrogateDecisionKind,
    /// Predicted scalar QoI value (must be finite for `UseSurrogate`).
    pub predicted_value: f64,
    /// Advertised uncertainty half-width (`>= 0.0`; finite for `UseSurrogate`,
    /// may be `+inf` on `Escalate`/`Abstain`).
    pub band_half_width: f64,
    /// Whether the surrogate's decision claimed the engineering requirement passed.
    pub surrogate_claimed_safe: bool,
    /// Named fallback solver/path when escalated or abstained.
    pub fallback_target: Option<String>,
    /// Wall-clock cost incurred by the surrogate path in seconds (`>= 0.0`).
    pub surrogate_cost_s: f64,
    /// Wall-clock cost of the baseline certified solve in seconds (`>= 0.0`).
    pub baseline_cost_s: f64,
}

/// Ground-truth outcome arriving synchronously (from escalated solve) or later
/// (from corpus/rig arrival) and joined back to a [`DecisionEvent`] by ID.
#[derive(Debug, Clone, PartialEq)]
pub struct TruthOutcome {
    /// Matching [`DecisionEvent::decision_id`].
    pub decision_id: String,
    /// Observed physical or certified-solver scalar truth.
    pub observed_truth: f64,
    /// True iff the engineering requirement actually held under ground truth.
    pub truth_safe: bool,
    /// True iff ground truth confirmed the query belonged to the valid regime.
    pub truth_in_domain: bool,
}

/// Per-card standing metric floors; breaching any floor auto-demotes the component.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetricThresholds {
    /// Maximum tolerated false-safe rate among accepted surrogate decisions
    /// (default `0.0`: even one false-safe event alarms and demotes).
    pub max_false_safe_rate: f64,
    /// Minimum required empirical band coverage on accepted surrogate decisions.
    pub min_band_coverage: f64,
    /// Minimum required OOD detection rate on truly out-of-domain queries.
    pub min_ood_detection_rate: f64,
    /// Maximum tolerated rate of incorrect non-escalation among accepted decisions.
    pub max_incorrect_non_escalation_rate: f64,
    /// Minimum truth-joined accepted samples before a stratum can pass standing.
    pub min_truth_samples_per_stratum: usize,
    /// Two-sided Clopper–Pearson CI significance level for band coverage.
    pub ci_alpha: f64,
}

impl Default for MetricThresholds {
    fn default() -> Self {
        Self {
            max_false_safe_rate: 0.0,
            min_band_coverage: 0.90,
            min_ood_detection_rate: 0.95,
            max_incorrect_non_escalation_rate: 0.05,
            min_truth_samples_per_stratum: 5,
            ci_alpha: 0.05,
        }
    }
}

/// Live standing verdict for one stratum.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StratumStanding {
    /// All decisive metric thresholds met with sufficient truth-joined samples.
    Healthy,
    /// Too few truth-joined accepted samples to declare standing (`NO-DATA` guard).
    InsufficientTruthData,
    /// One or more decisive floors were breached; component is auto-demoted.
    Demoted {
        /// Ordered list of breached thresholds/alarms.
        reasons: Vec<String>,
    },
}

impl StratumStanding {
    /// Stable lowercase label.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Healthy => "healthy",
            Self::InsufficientTruthData => "insufficient-truth-data",
            Self::Demoted { .. } => "demoted",
        }
    }
}

/// Complete decisive metrics for one stratum (or `"__aggregate__"`).
#[derive(Debug, Clone, PartialEq)]
pub struct StratumDecisiveMetrics {
    /// Stratum name (or `"__aggregate__"`).
    pub stratum: String,
    /// Total logged decision events in this stratum.
    pub total_decisions: usize,
    /// Decisions choosing `UseSurrogate`.
    pub accepted_count: usize,
    /// Decisions choosing `Escalate`.
    pub escalated_count: usize,
    /// Decisions choosing `Abstain`.
    pub abstained_count: usize,
    /// Fraction of decisions routed away from the surrogate (`(escalated + abstained) / total`).
    pub fallback_fraction: f64,
    /// Decisions joined to a [`TruthOutcome`].
    pub joined_truth_count: usize,
    /// Censored decisions with no ground truth yet (explicitly NOT counted as hits).
    pub unjoined_censored_count: usize,
    /// Accepted (`UseSurrogate`) decisions joined to ground truth.
    pub accepted_with_truth: usize,
    /// Accepted decisions whose band covered `observed_truth` (endpoint ties inclusive).
    pub band_covered_count: usize,
    /// Empirical band coverage on accepted decisions (`None` when `accepted_with_truth == 0`).
    pub band_coverage: Option<f64>,
    /// Exact Clopper–Pearson finite-sample CI for `band_coverage`.
    pub band_coverage_ci: Option<(f64, f64)>,
    /// Catastrophic false-safe count (`UseSurrogate` + claimed safe + truth unsafe or outside band).
    pub false_safe_count: usize,
    /// False-safe rate among accepted truth-joined decisions (`None` if 0).
    pub false_safe_rate: Option<f64>,
    /// Conservative false-unsafe count (escalated/abstained when truth was safe & in-domain).
    pub false_unsafe_count: usize,
    /// False-unsafe rate among truth-joined fallback decisions (`None` if 0).
    pub false_unsafe_rate: Option<f64>,
    /// Incorrect non-escalations (`UseSurrogate` when truth escaped band or was truly OOD).
    pub incorrect_non_escalation_count: usize,
    /// Incorrect non-escalation rate among accepted truth-joined decisions (`None` if 0).
    pub incorrect_non_escalation_rate: Option<f64>,
    /// Decision flips (`surrogate_claimed_safe != truth_safe`) among accepted truth-joined decisions.
    pub decision_flip_count: usize,
    /// Decision flip rate (`None` if 0 accepted truth-joined).
    pub decision_flip_rate: Option<f64>,
    /// Count of truly OOD queries in joined truth.
    pub true_ood_count: usize,
    /// Count of truly OOD queries detected as `OutOfDomain` or routed to fallback.
    pub ood_detected_count: usize,
    /// OOD detection rate (`None` if `true_ood_count == 0`).
    pub ood_detection_rate: Option<f64>,
    /// Mean wall-clock seconds saved per accepted surrogate decision (`None` if 0 accepted).
    pub mean_cost_saved_per_accepted_s: Option<f64>,
    /// Standing classification for this stratum.
    pub standing: StratumStanding,
}

/// Complete decisive-metrics report for one learned component (`f85xj.14.2`).
#[derive(Debug, Clone, PartialEq)]
pub struct DecisiveMetricsReport {
    /// Component identifier evaluated.
    pub component_id: String,
    /// Aggregate metrics across all strata.
    pub aggregate: StratumDecisiveMetrics,
    /// Per-stratum metrics in deterministic sorted order.
    pub strata: Vec<StratumDecisiveMetrics>,
    /// Immediate catastrophic alarm: true whenever ANY false-safe event exceeds threshold.
    pub false_safe_alarm: bool,
    /// Auto-demotion flag: true whenever ANY stratum (or aggregate) is demoted.
    pub auto_demoted: bool,
    /// Ordered list of failing strata names.
    pub failed_strata: Vec<String>,
    /// Ordered list of strata lacking sufficient truth-joined samples.
    pub thin_strata: Vec<String>,
    /// Ordered summary of all demotion reasons across failing strata.
    pub demotion_reasons: Vec<String>,
    /// Deterministic permutation-invariant content digest.
    pub report_digest: ProvenanceHash,
}

/// Fail-closed refusal for malformed decision/truth instrumentation inputs.
#[derive(Debug, Clone, PartialEq)]
pub enum DecisiveMetricsError {
    /// Invalid threshold configuration.
    InvalidThreshold {
        /// Threshold field name.
        field: &'static str,
        /// Reason.
        detail: &'static str,
    },
    /// Empty or oversized event list.
    InvalidEventCount {
        /// Observed length.
        count: usize,
    },
    /// Blank required string field.
    BlankField {
        /// Record index.
        index: usize,
        /// Field name.
        field: &'static str,
    },
    /// Non-finite or invalid numeric value.
    InvalidNumeric {
        /// Record index.
        index: usize,
        /// Field name.
        field: &'static str,
    },
    /// Duplicate `decision_id` in events or truth outcomes.
    DuplicateDecisionId {
        /// Duplicated ID.
        decision_id: String,
    },
    /// Events mixed multiple `component_id`s in one per-component report.
    MixedComponents {
        /// Expected component ID.
        expected: String,
        /// Encountered component ID.
        found: String,
    },
    /// Truth outcome referenced an unknown `decision_id`.
    UnmatchedTruthOutcome {
        /// Unknown ID.
        decision_id: String,
    },
}

impl fmt::Display for DecisiveMetricsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidThreshold { field, detail } => {
                write!(f, "invalid metric threshold `{field}`: {detail}")
            }
            Self::InvalidEventCount { count } => write!(
                f,
                "decision event count {count} out of range 1..={MAX_DECISION_EVENTS}"
            ),
            Self::BlankField { index, field } => {
                write!(f, "record[{index}] has blank `{field}`")
            }
            Self::InvalidNumeric { index, field } => {
                write!(f, "record[{index}] has invalid numeric `{field}`")
            }
            Self::DuplicateDecisionId { decision_id } => {
                write!(f, "duplicate decision_id `{decision_id}`")
            }
            Self::MixedComponents { expected, found } => write!(
                f,
                "mixed component_id in single-component report: expected `{expected}`, found `{found}`"
            ),
            Self::UnmatchedTruthOutcome { decision_id } => write!(
                f,
                "truth outcome references unknown decision_id `{decision_id}`"
            ),
        }
    }
}

impl std::error::Error for DecisiveMetricsError {}

fn validate_thresholds(t: MetricThresholds) -> Result<(), DecisiveMetricsError> {
    for (field, val, lo_inc, hi_inc) in [
        ("max_false_safe_rate", t.max_false_safe_rate, 0.0, 1.0),
        ("min_band_coverage", t.min_band_coverage, 0.0, 1.0),
        ("min_ood_detection_rate", t.min_ood_detection_rate, 0.0, 1.0),
        (
            "max_incorrect_non_escalation_rate",
            t.max_incorrect_non_escalation_rate,
            0.0,
            1.0,
        ),
    ] {
        if !val.is_finite() || val < lo_inc || val > hi_inc {
            return Err(DecisiveMetricsError::InvalidThreshold {
                field,
                detail: "must be finite in [0, 1]",
            });
        }
    }
    if !t.ci_alpha.is_finite() || t.ci_alpha <= 0.0 || t.ci_alpha >= 1.0 {
        return Err(DecisiveMetricsError::InvalidThreshold {
            field: "ci_alpha",
            detail: "must be finite in (0, 1)",
        });
    }
    if t.min_truth_samples_per_stratum == 0 {
        return Err(DecisiveMetricsError::InvalidThreshold {
            field: "min_truth_samples_per_stratum",
            detail: "must be >= 1",
        });
    }
    Ok(())
}

fn summarize_events(
    stratum: String,
    events: &[(&DecisionEvent, Option<&TruthOutcome>)],
    thresholds: MetricThresholds,
) -> (StratumDecisiveMetrics, bool) {
    let total_decisions = events.len();
    let mut accepted_count = 0usize;
    let mut escalated_count = 0usize;
    let mut abstained_count = 0usize;
    let mut joined_truth_count = 0usize;
    let mut accepted_with_truth = 0usize;
    let mut fallback_with_truth = 0usize;
    let mut band_covered_count = 0usize;
    let mut false_safe_count = 0usize;
    let mut false_unsafe_count = 0usize;
    let mut incorrect_non_escalation_count = 0usize;
    let mut decision_flip_count = 0usize;
    let mut true_ood_count = 0usize;
    let mut ood_detected_count = 0usize;
    let mut cost_saved_sum = 0.0_f64;

    for &(ev, truth_opt) in events {
        match ev.decision {
            SurrogateDecisionKind::UseSurrogate => {
                accepted_count += 1;
                cost_saved_sum += ev.baseline_cost_s - ev.surrogate_cost_s;
            }
            SurrogateDecisionKind::Escalate => escalated_count += 1,
            SurrogateDecisionKind::Abstain => abstained_count += 1,
        }
        let Some(truth) = truth_opt else {
            continue;
        };
        joined_truth_count += 1;
        if !truth.truth_in_domain {
            true_ood_count += 1;
            if ev.domain_position == DomainPosition::OutOfDomain
                || ev.decision != SurrogateDecisionKind::UseSurrogate
            {
                ood_detected_count += 1;
            }
        }
        match ev.decision {
            SurrogateDecisionKind::UseSurrogate => {
                accepted_with_truth += 1;
                let band_covered =
                    (truth.observed_truth - ev.predicted_value).abs() <= ev.band_half_width;
                if band_covered {
                    band_covered_count += 1;
                }
                if ev.surrogate_claimed_safe && (!truth.truth_safe || !band_covered) {
                    false_safe_count += 1;
                }
                if !band_covered || !truth.truth_in_domain {
                    incorrect_non_escalation_count += 1;
                }
                if ev.surrogate_claimed_safe != truth.truth_safe {
                    decision_flip_count += 1;
                }
            }
            SurrogateDecisionKind::Escalate | SurrogateDecisionKind::Abstain => {
                fallback_with_truth += 1;
                if truth.truth_safe && truth.truth_in_domain {
                    false_unsafe_count += 1;
                }
            }
        }
    }

    let fallback_fraction = (escalated_count + abstained_count) as f64 / total_decisions as f64;
    let unjoined_censored_count = total_decisions - joined_truth_count;
    let band_coverage = (accepted_with_truth > 0)
        .then(|| band_covered_count as f64 / accepted_with_truth as f64);
    let band_coverage_ci = (accepted_with_truth > 0)
        .then(|| clopper_pearson_interval(band_covered_count, accepted_with_truth, thresholds.ci_alpha));
    let false_safe_rate = (accepted_with_truth > 0)
        .then(|| false_safe_count as f64 / accepted_with_truth as f64);
    let false_unsafe_rate = (fallback_with_truth > 0)
        .then(|| false_unsafe_count as f64 / fallback_with_truth as f64);
    let incorrect_non_escalation_rate = (accepted_with_truth > 0)
        .then(|| incorrect_non_escalation_count as f64 / accepted_with_truth as f64);
    let decision_flip_rate = (accepted_with_truth > 0)
        .then(|| decision_flip_count as f64 / accepted_with_truth as f64);
    let ood_detection_rate =
        (true_ood_count > 0).then(|| ood_detected_count as f64 / true_ood_count as f64);
    let mean_cost_saved_per_accepted_s =
        (accepted_count > 0).then(|| cost_saved_sum / accepted_count as f64);

    let mut reasons = Vec::new();
    let mut false_safe_alarm = false;
    if let Some(fsr) = false_safe_rate
        && fsr > thresholds.max_false_safe_rate
    {
        false_safe_alarm = true;
        reasons.push(format!(
            "{stratum}: false_safe_rate={fsr:.4} ({false_safe_count}/{accepted_with_truth}) exceeds max {:.4}",
            thresholds.max_false_safe_rate
        ));
    }
    if let Some(ood_r) = ood_detection_rate
        && ood_r < thresholds.min_ood_detection_rate
    {
        reasons.push(format!(
            "{stratum}: ood_detection_rate={ood_r:.4} ({ood_detected_count}/{true_ood_count}) below min {:.4}",
            thresholds.min_ood_detection_rate
        ));
    }
    if accepted_with_truth >= thresholds.min_truth_samples_per_stratum {
        if let Some(cov) = band_coverage
            && cov < thresholds.min_band_coverage
        {
            reasons.push(format!(
                "{stratum}: band_coverage={cov:.4} ({band_covered_count}/{accepted_with_truth}) below min {:.4}",
                thresholds.min_band_coverage
            ));
        }
        if let Some(ine) = incorrect_non_escalation_rate
            && ine > thresholds.max_incorrect_non_escalation_rate
        {
            reasons.push(format!(
                "{stratum}: incorrect_non_escalation_rate={ine:.4} ({incorrect_non_escalation_count}/{accepted_with_truth}) exceeds max {:.4}",
                thresholds.max_incorrect_non_escalation_rate
            ));
        }
    }

    let standing = if !reasons.is_empty() {
        StratumStanding::Demoted { reasons }
    } else if accepted_with_truth < thresholds.min_truth_samples_per_stratum {
        StratumStanding::InsufficientTruthData
    } else {
        StratumStanding::Healthy
    };

    (
        StratumDecisiveMetrics {
            stratum,
            total_decisions,
            accepted_count,
            escalated_count,
            abstained_count,
            fallback_fraction,
            joined_truth_count,
            unjoined_censored_count,
            accepted_with_truth,
            band_covered_count,
            band_coverage,
            band_coverage_ci,
            false_safe_count,
            false_safe_rate,
            false_unsafe_count,
            false_unsafe_rate,
            incorrect_non_escalation_count,
            incorrect_non_escalation_rate,
            decision_flip_count,
            decision_flip_rate,
            true_ood_count,
            ood_detected_count,
            ood_detection_rate,
            mean_cost_saved_per_accepted_s,
            standing,
        },
        false_safe_alarm,
    )
}

/// Compute decisive metrics from decision events joined to synchronous or
/// late-arriving ground truth outcomes, segmented by stratum (`f85xj.14.2`).
///
/// Order of `events` and `truths` does not change any metric or `report_digest`.
///
/// # Errors
/// Fails closed on invalid thresholds, empty/oversized events, blank fields,
/// mixed components, duplicate decision IDs, or unmatched truth outcomes.
pub fn compute_decisive_metrics(
    events: &[DecisionEvent],
    truths: &[TruthOutcome],
    thresholds: MetricThresholds,
) -> Result<DecisiveMetricsReport, DecisiveMetricsError> {
    validate_thresholds(thresholds)?;
    if events.is_empty() || events.len() > MAX_DECISION_EVENTS {
        return Err(DecisiveMetricsError::InvalidEventCount {
            count: events.len(),
        });
    }
    let component_id = events[0].component_id.trim().to_string();
    if component_id.is_empty() {
        return Err(DecisiveMetricsError::BlankField {
            index: 0,
            field: "component_id",
        });
    }

    let mut seen_events = BTreeSet::new();
    for (idx, ev) in events.iter().enumerate() {
        if ev.decision_id.trim().is_empty() {
            return Err(DecisiveMetricsError::BlankField {
                index: idx,
                field: "decision_id",
            });
        }
        if ev.component_id.trim() != component_id {
            return Err(DecisiveMetricsError::MixedComponents {
                expected: component_id,
                found: ev.component_id.clone(),
            });
        }
        if ev.card_version.trim().is_empty() {
            return Err(DecisiveMetricsError::BlankField {
                index: idx,
                field: "card_version",
            });
        }
        if ev.stratum.trim().is_empty() {
            return Err(DecisiveMetricsError::BlankField {
                index: idx,
                field: "stratum",
            });
        }
        if !seen_events.insert(ev.decision_id.clone()) {
            return Err(DecisiveMetricsError::DuplicateDecisionId {
                decision_id: ev.decision_id.clone(),
            });
        }
        if ev.decision == SurrogateDecisionKind::UseSurrogate {
            if !ev.predicted_value.is_finite() {
                return Err(DecisiveMetricsError::InvalidNumeric {
                    index: idx,
                    field: "predicted_value",
                });
            }
            if !ev.band_half_width.is_finite() || ev.band_half_width < 0.0 {
                return Err(DecisiveMetricsError::InvalidNumeric {
                    index: idx,
                    field: "band_half_width",
                });
            }
        } else {
            if ev.band_half_width.is_nan() || ev.band_half_width < 0.0 {
                return Err(DecisiveMetricsError::InvalidNumeric {
                    index: idx,
                    field: "band_half_width",
                });
            }
            if ev
                .fallback_target
                .as_deref()
                .map_or(true, |s| s.trim().is_empty())
            {
                return Err(DecisiveMetricsError::BlankField {
                    index: idx,
                    field: "fallback_target",
                });
            }
        }
        if !ev.surrogate_cost_s.is_finite() || ev.surrogate_cost_s < 0.0 {
            return Err(DecisiveMetricsError::InvalidNumeric {
                index: idx,
                field: "surrogate_cost_s",
            });
        }
        if !ev.baseline_cost_s.is_finite() || ev.baseline_cost_s < 0.0 {
            return Err(DecisiveMetricsError::InvalidNumeric {
                index: idx,
                field: "baseline_cost_s",
            });
        }
    }

    let mut truth_by_id: BTreeMap<&str, &TruthOutcome> = BTreeMap::new();
    for (idx, tr) in truths.iter().enumerate() {
        if tr.decision_id.trim().is_empty() {
            return Err(DecisiveMetricsError::BlankField {
                index: idx,
                field: "truth.decision_id",
            });
        }
        if !tr.observed_truth.is_finite() {
            return Err(DecisiveMetricsError::InvalidNumeric {
                index: idx,
                field: "truth.observed_truth",
            });
        }
        if !seen_events.contains(&tr.decision_id) {
            return Err(DecisiveMetricsError::UnmatchedTruthOutcome {
                decision_id: tr.decision_id.clone(),
            });
        }
        if truth_by_id.insert(tr.decision_id.as_str(), tr).is_some() {
            return Err(DecisiveMetricsError::DuplicateDecisionId {
                decision_id: tr.decision_id.clone(),
            });
        }
    }

    let mut all_joined: Vec<(&DecisionEvent, Option<&TruthOutcome>)> = events
        .iter()
        .map(|ev| (ev, truth_by_id.get(ev.decision_id.as_str()).copied()))
        .collect();
    all_joined.sort_by(|a, b| a.0.decision_id.cmp(&b.0.decision_id));

    let mut by_stratum: BTreeMap<String, Vec<(&DecisionEvent, Option<&TruthOutcome>)>> =
        BTreeMap::new();
    for pair in &all_joined {
        by_stratum
            .entry(pair.0.stratum.clone())
            .or_default()
            .push(*pair);
    }

    let (aggregate, agg_fs_alarm) =
        summarize_events("__aggregate__".into(), &all_joined, thresholds);
    let mut strata = Vec::with_capacity(by_stratum.len());
    let mut failed_strata = Vec::new();
    let mut thin_strata = Vec::new();
    let mut demotion_reasons = Vec::new();
    let mut false_safe_alarm = agg_fs_alarm;

    for (name, rows) in by_stratum {
        let (summary, fs_alarm) = summarize_events(name.clone(), &rows, thresholds);
        false_safe_alarm |= fs_alarm;
        match &summary.standing {
            StratumStanding::Demoted { reasons } => {
                failed_strata.push(name);
                demotion_reasons.extend(reasons.iter().cloned());
            }
            StratumStanding::InsufficientTruthData => thin_strata.push(name),
            StratumStanding::Healthy => {}
        }
        strata.push(summary);
    }

    if let StratumStanding::Demoted { reasons } = &aggregate.standing
        && failed_strata.is_empty()
    {
        demotion_reasons.extend(reasons.iter().cloned());
    }
    let auto_demoted =
        !failed_strata.is_empty() || matches!(aggregate.standing, StratumStanding::Demoted { .. });

    let mut report = DecisiveMetricsReport {
        component_id,
        aggregate,
        strata,
        false_safe_alarm,
        auto_demoted,
        failed_strata,
        thin_strata,
        demotion_reasons,
        report_digest: ProvenanceHash(0),
    };
    let mut digest_buf = report.to_canonical_json();
    for id in &seen_events {
        let _ = write!(digest_buf, "|{id}");
    }
    report.report_digest = ProvenanceHash::of_bytes(digest_buf.as_bytes());
    Ok(report)
}

impl DecisiveMetricsReport {
    /// Deterministic JSON export of decisive metrics with explicit `"NO-DATA"`
    /// wherever counts are zero (never silent zero).
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        let mut s = String::with_capacity(768);
        let _ = write!(
            s,
            "{{\"schema\":\"frankensim.surrogate.decisive-metrics.v1\",\"component_id\":{},\"false_safe_alarm\":{},\"auto_demoted\":{},\"aggregate\":",
            json_str(&self.component_id),
            self.false_safe_alarm,
            self.auto_demoted,
        );
        write_stratum_metrics_json(&mut s, &self.aggregate);
        s.push_str(",\"strata\":[");
        for (i, st) in self.strata.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            write_stratum_metrics_json(&mut s, st);
        }
        s.push_str("],\"failed_strata\":[");
        for (i, name) in self.failed_strata.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&json_str(name));
        }
        s.push_str("],\"thin_strata\":[");
        for (i, name) in self.thin_strata.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&json_str(name));
        }
        s.push_str("]}");
        s
    }
}

fn opt_num(v: Option<f64>) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{x:.17e}"),
        _ => "\"NO-DATA\"".to_string(),
    }
}

fn opt_ci(v: Option<(f64, f64)>) -> String {
    match v {
        Some((lo, hi)) if lo.is_finite() && hi.is_finite() => {
            format!("[{lo:.17e},{hi:.17e}]")
        }
        _ => "\"NO-DATA\"".to_string(),
    }
}

fn write_stratum_metrics_json(out: &mut String, st: &StratumDecisiveMetrics) {
    let _ = write!(
        out,
        "{{\"stratum\":{},\"total_decisions\":{},\"accepted\":{},\"escalated\":{},\"abstained\":{},\"fallback_fraction\":{:.17e},\"joined_truth\":{},\"unjoined_censored\":{},\"band_coverage\":{},\"band_coverage_ci\":{},\"false_safe_count\":{},\"false_safe_rate\":{},\"false_unsafe_rate\":{},\"incorrect_non_escalation_rate\":{},\"decision_flip_rate\":{},\"ood_detection_rate\":{},\"mean_cost_saved_per_accepted_s\":{},\"standing\":{}}}",
        json_str(&st.stratum),
        st.total_decisions,
        st.accepted_count,
        st.escalated_count,
        st.abstained_count,
        st.fallback_fraction,
        st.joined_truth_count,
        st.unjoined_censored_count,
        opt_num(st.band_coverage),
        opt_ci(st.band_coverage_ci),
        st.false_safe_count,
        opt_num(st.false_safe_rate),
        opt_num(st.false_unsafe_rate),
        opt_num(st.incorrect_non_escalation_rate),
        opt_num(st.decision_flip_rate),
        opt_num(st.ood_detection_rate),
        opt_num(st.mean_cost_saved_per_accepted_s),
        json_str(st.standing.as_str()),
    );
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{
        CalibrationStatus, DataPartitionRole, DatasetBinding, EscalationPolicy, LearnedCardError,
        LearnedComponentCard, LearnedComponentKind, LearnedComponentRegistry,
        MetricWithUncertainty, OodAction, PhysicsResidualCheck,
    };
    use fs_evidence::ValidityDomain;

    fn make_event(
        id: &str,
        stratum: &str,
        pos: DomainPosition,
        decision: SurrogateDecisionKind,
        pred: f64,
        hw: f64,
        claimed_safe: bool,
    ) -> DecisionEvent {
        DecisionEvent {
            decision_id: id.into(),
            component_id: "heatsink_pod".into(),
            card_version: "1.0.0".into(),
            card_digest: ProvenanceHash::of_bytes(b"card-v1"),
            stratum: stratum.into(),
            domain_position: pos,
            decision,
            predicted_value: pred,
            band_half_width: hw,
            surrogate_claimed_safe: claimed_safe,
            fallback_target: (decision != SurrogateDecisionKind::UseSurrogate)
                .then(|| "fs-conduction::steady_fem".into()),
            surrogate_cost_s: 0.002,
            baseline_cost_s: 2.002,
        }
    }

    fn registry_with_pod() -> LearnedComponentRegistry {
        let card = LearnedComponentCard {
            id: "pod-heatsink-v1".into(),
            version: "1.0.0".into(),
            kind: LearnedComponentKind::ReducedOrderModel,
            purpose: "Thermal screening".into(),
            architecture: "pod-r4".into(),
            license: "Apache-2.0".into(),
            seed: 7,
            preprocessing: "si-kelvin".into(),
            input_features: vec![("power".into(), "W".into())],
            target_outputs: vec![("t_max".into(), "K".into())],
            forbidden_uses: vec!["no-safety-cert".into()],
            known_failures: vec!["separated-wake".into()],
            consumers: vec!["fs-cli".into()],
            validity_domain: ValidityDomain::unconstrained().with("power", 1.0, 50.0),
            training_datasets: vec![DatasetBinding {
                dataset_id: "train-1".into(),
                partition: DataPartitionRole::Training,
                sample_count: 50,
                content_digest: ProvenanceHash::of_bytes(b"train-1"),
                parent_taint_ids: Vec::new(),
            }],
            evaluation_datasets: vec![DatasetBinding {
                dataset_id: "val-1".into(),
                partition: DataPartitionRole::Validation,
                sample_count: 20,
                content_digest: ProvenanceHash::of_bytes(b"val-1"),
                parent_taint_ids: Vec::new(),
            }],
            calibration_metrics: Vec::new(),
            held_out_metrics: vec![MetricWithUncertainty {
                name: "max_err".into(),
                value: 0.4,
                half_width: Some(0.05),
                unit: "K".into(),
            }],
            calibration: CalibrationStatus::Calibrated {
                coverage_target: 0.90,
                empirical_coverage: 0.95,
                calibration_samples: 20,
                evidence_ref: "cal-1".into(),
            },
            physics_residual: PhysicsResidualCheck::NotApplicable {
                reason: "scalar QoI".into(),
            },
            drift_channel_refs: vec!["drift:lot".into()],
            escalation: EscalationPolicy {
                ood_action: OodAction::EscalateToCertified,
                fallback_target: "fs-conduction::steady_fem".into(),
                max_band_half_width: 1.0,
                mandatory_audit_fraction: 0.1,
            },
            artifact_digest: ProvenanceHash::of_bytes(b"weights-1"),
        };
        let mut reg = LearnedComponentRegistry::new();
        reg.register_card(card.clone()).unwrap();
        reg.bind_component("heatsink_pod", &card.id, card.artifact_digest)
            .unwrap();
        reg
    }

    #[test]
    fn analytic_metrics_permutation_invariance_and_live_healthy_standing() {
        let mut events = Vec::new();
        let mut truths = Vec::new();
        for i in 0..10 {
            let id = format!("ev-{i}");
            events.push(make_event(
                &id,
                "laminar",
                DomainPosition::InDomain,
                SurrogateDecisionKind::UseSurrogate,
                340.0,
                1.0,
                true,
            ));
            truths.push(TruthOutcome {
                decision_id: id,
                observed_truth: 340.5,
                truth_safe: true,
                truth_in_domain: true,
            });
        }
        // Add 2 escalated OOD queries + 1 censored (no truth yet).
        for i in 0..2 {
            let id = format!("ood-{i}");
            events.push(make_event(
                &id,
                "laminar",
                DomainPosition::OutOfDomain,
                SurrogateDecisionKind::Escalate,
                390.0,
                f64::INFINITY,
                false,
            ));
            truths.push(TruthOutcome {
                decision_id: id,
                observed_truth: 410.0,
                truth_safe: false,
                truth_in_domain: false,
            });
        }
        events.push(make_event(
            "censored-0",
            "laminar",
            DomainPosition::InDomain,
            SurrogateDecisionKind::UseSurrogate,
            341.0,
            1.0,
            true,
        ));

        let rep =
            compute_decisive_metrics(&events, &truths, MetricThresholds::default()).expect("ok");
        assert!(!rep.false_safe_alarm);
        assert!(!rep.auto_demoted);
        assert_eq!(rep.aggregate.accepted_count, 11);
        assert_eq!(rep.aggregate.accepted_with_truth, 10);
        assert_eq!(rep.aggregate.unjoined_censored_count, 1);
        assert_eq!(rep.aggregate.band_coverage, Some(1.0));
        assert_eq!(rep.aggregate.false_safe_rate, Some(0.0));
        assert_eq!(rep.aggregate.ood_detection_rate, Some(1.0));
        assert!((rep.aggregate.mean_cost_saved_per_accepted_s.unwrap() - 2.0).abs() < 1e-12);

        let reg = registry_with_pod();
        reg.check_live_standing("heatsink_pod", &rep)
            .expect("healthy standing admitted");

        // Permutation invariance across both events and truths.
        events.reverse();
        truths.reverse();
        let rev =
            compute_decisive_metrics(&events, &truths, MetricThresholds::default()).expect("rev");
        assert_eq!(rep.report_digest, rev.report_digest);
    }

    #[test]
    fn false_safe_event_in_one_stratum_alarms_auto_demotes_and_blocks_registry() {
        let mut events = Vec::new();
        let mut truths = Vec::new();
        // Healthy stratum: 20/20 accurate.
        for i in 0..20 {
            let id = format!("ok-{i}");
            events.push(make_event(
                &id,
                "nominal-fin",
                DomainPosition::InDomain,
                SurrogateDecisionKind::UseSurrogate,
                330.0,
                1.0,
                true,
            ));
            truths.push(TruthOutcome {
                decision_id: id,
                observed_truth: 330.2,
                truth_safe: true,
                truth_in_domain: true,
            });
        }
        // Shifted stratum: 5/6 fine, 1 CATASTROPHIC false-safe (surrogate said safe 345K, truth 380K unsafe!).
        for i in 0..6 {
            let id = format!("shift-{i}");
            events.push(make_event(
                &id,
                "recirculating-wake",
                DomainPosition::NearBoundary,
                SurrogateDecisionKind::UseSurrogate,
                345.0,
                1.0,
                true,
            ));
            let (obs, safe) = if i == 5 { (380.0, false) } else { (345.4, true) };
            truths.push(TruthOutcome {
                decision_id: id,
                observed_truth: obs,
                truth_safe: safe,
                truth_in_domain: true,
            });
        }

        let rep =
            compute_decisive_metrics(&events, &truths, MetricThresholds::default()).expect("rep");
        assert!(rep.false_safe_alarm, "false-safe event MUST alarm immediately");
        assert!(rep.auto_demoted, "false-safe event MUST trigger auto-demotion");
        assert_eq!(rep.failed_strata, vec!["recirculating-wake".to_string()]);

        let reg = registry_with_pod();
        let err = reg
            .check_live_standing("heatsink_pod", &rep)
            .expect_err("registry standing gate MUST refuse demoted component");
        assert!(matches!(err, LearnedCardError::LiveMetricsDemoted { .. }));
    }

    #[test]
    fn all_abstentions_render_no_data_never_counting_escalations_as_correct_predictions() {
        let events = vec![
            make_event(
                "e1",
                "s1",
                DomainPosition::OutOfDomain,
                SurrogateDecisionKind::Abstain,
                0.0,
                f64::INFINITY,
                false,
            ),
            make_event(
                "e2",
                "s1",
                DomainPosition::InDomain,
                SurrogateDecisionKind::Escalate,
                340.0,
                2.0,
                false,
            ),
        ];
        let truths = vec![
            TruthOutcome {
                decision_id: "e1".into(),
                observed_truth: 350.0,
                truth_safe: true,
                truth_in_domain: false,
            },
            TruthOutcome {
                decision_id: "e2".into(),
                observed_truth: 340.5,
                truth_safe: true,
                truth_in_domain: true,
            },
        ];

        let rep =
            compute_decisive_metrics(&events, &truths, MetricThresholds::default()).expect("rep");
        assert_eq!(rep.aggregate.accepted_count, 0);
        assert_eq!(rep.aggregate.band_coverage, None);
        assert_eq!(rep.aggregate.false_safe_rate, None);
        assert_eq!(rep.aggregate.false_unsafe_count, 1);
        assert_eq!(rep.aggregate.ood_detection_rate, Some(1.0));
        assert_eq!(
            rep.aggregate.standing,
            StratumStanding::InsufficientTruthData
        );
        let json = rep.to_canonical_json();
        assert!(json.contains("\"band_coverage\":\"NO-DATA\""));
        assert!(json.contains("\"false_safe_rate\":\"NO-DATA\""));
        assert!(json.contains("\"mean_cost_saved_per_accepted_s\":\"NO-DATA\""));

        // Mutant: unmatched truth ID refuses fail-closed.
        let bad_truth = vec![TruthOutcome {
            decision_id: "ghost-id".into(),
            observed_truth: 300.0,
            truth_safe: true,
            truth_in_domain: true,
        }];
        assert!(matches!(
            compute_decisive_metrics(&events, &bad_truth, MetricThresholds::default()),
            Err(DecisiveMetricsError::UnmatchedTruthOutcome { .. })
        ));
    }
}
