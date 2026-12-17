//! Horizon trigger A (bead `frankensim-epic-addendum-xpck.5.3`): the
//! certified-RB beachhead and exact 20-percent query-coverage gate for
//! Proposal A ("Certified abstraction ladder", [`crate::proposals`]).
//!
//! Evaluates a frozen wedge-query denominator and measures the exact fraction
//! served by **in-range, non-expired, independently checked certified
//! reduced-basis (RB) regions** without uncontained level leaks.
//!
//! Exact integer threshold law (no floating-point rounding across the gate):
//! - Activate certification iff `served_certified * 5 >= frozen_denominator`
//!   (coverage `>= 20%`, i.e., `1/5`), with zero suppressed leaks and valid
//!   frozen denominator `> 0`.
//! - Below `20%`: emit [`TriggerAVerdict::ParkCertification`] while explicitly
//!   preserving useful coarse views as `Estimated` and retaining the closed
//!   beachhead history.
//! - Coverage NEVER validates non-RB or out-of-range queries.

use fs_blake3::{ContentHash, hash_domain};
use std::collections::{BTreeMap, BTreeSet};

/// Schema version for Trigger A identity and receipt hashing.
pub const TRIGGER_A_SCHEMA_VERSION: u32 = 1;

/// Domain tag for Trigger A coverage receipts.
pub const TRIGGER_A_RECEIPT_DOMAIN: &str = "frankensim.fs-govern.horizon-trigger-a.receipt.v1";

/// Exact rational numerator of the 20% activation threshold (`1 / 5`).
pub const RB_COVERAGE_GATE_NUMERATOR: u64 = 1;

/// Exact rational denominator of the 20% activation threshold (`1 / 5`).
pub const RB_COVERAGE_GATE_DENOMINATOR: u64 = 5;

/// Maximum RB models admitted in one Trigger A evaluation.
pub const MAX_TRIGGER_A_RB_MODELS: usize = 256;

/// Maximum query records admitted in one Trigger A evaluation.
pub const MAX_TRIGGER_A_QUERY_RECORDS: usize = 65_536;

/// Maximum diagnostic reason byte length emitted on receipts.
pub const MAX_TRIGGER_A_REASON_BYTES: usize = 512;

/// Explicit no-claim statement attached to every Trigger A receipt.
pub const TRIGGER_A_NO_CLAIM: &str = "RB query coverage never validates non-RB queries, estimated coarse views, or out-of-range queries.";

fn push_field(out: &mut Vec<u8>, tag: u8, bytes: &[u8]) {
    out.push(tag);
    out.extend_from_slice(
        &u64::try_from(bytes.len())
            .expect("bounded Trigger A field length fits u64")
            .to_le_bytes(),
    );
    out.extend_from_slice(bytes);
}

fn is_zero_hash(hash: &ContentHash) -> bool {
    hash.as_bytes().iter().all(|&b| b == 0)
}

fn bound_reason(mut s: String) -> String {
    if s.len() <= MAX_TRIGGER_A_REASON_BYTES {
        return s;
    }
    let mut end = MAX_TRIGGER_A_REASON_BYTES;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s.truncate(end);
    s
}

/// Frozen wedge-query denominator specification recorded before measurement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrozenWedgeDenominator {
    /// Content-addressed identity of the frozen query-class inclusion specification.
    pub inclusion_rules_root: ContentHash,
    /// Content-addressed identity of the closed beachhead history preserved on park/defer.
    pub closed_beachhead_history_root: ContentHash,
    /// Inclusive start of the frozen measurement window in UNIX epoch seconds.
    pub window_start_epoch_secs: u64,
    /// Inclusive end of the frozen measurement window in UNIX epoch seconds.
    pub window_end_epoch_secs: u64,
    /// Declared total in-scope wedge queries in the frozen denominator.
    pub declared_denominator: u64,
    /// Explicitly declared excluded query count (outside inclusion rules, recorded separately).
    pub excluded_query_count: u64,
}

/// Certified reduced-basis (RB) model identity and declared parameter validity range.
#[derive(Debug, Clone, PartialEq)]
pub struct CertifiedRbModel {
    /// Unique model identifier.
    pub model_id: String,
    /// Content-addressed identity of the RB basis and operator artifact.
    pub model_root: ContentHash,
    /// Content-addressed identity of the independent certified-bound checker receipt.
    pub independent_checker_root: ContentHash,
    /// True only if the independent checker verified certified a-posteriori QoI bounds.
    pub certified_bounds_verified: bool,
    /// Inclusive lower parameter bound of the model's validity region.
    pub param_range_min: f64,
    /// Inclusive upper parameter bound of the model's validity region.
    pub param_range_max: f64,
    /// Inclusive UNIX epoch seconds at which this RB model expires.
    pub valid_until_epoch_secs: u64,
}

impl CertifiedRbModel {
    /// True if `param` lies strictly within the finite closed interval `[param_range_min, param_range_max]`.
    #[must_use]
    pub fn contains_param(&self, param: f64) -> bool {
        param.is_finite() && param >= self.param_range_min && param <= self.param_range_max
    }
}

/// How an individual wedge query was answered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueryServiceKind {
    /// Served by a certified reduced-basis model (eligible for numerator only if in-range, fresh, verified, and leak-free).
    CertifiedRb,
    /// Served by an estimated coarse abstraction view (useful, preserved, NEVER counted in certified RB numerator).
    EstimatedCoarseView,
    /// Escalated to a full-fidelity solver (not counted in RB numerator).
    FullFidelityEscalation,
    /// Unserved or refused.
    Unserved,
}

impl QueryServiceKind {
    const fn tag(self) -> u8 {
        match self {
            Self::CertifiedRb => 1,
            Self::EstimatedCoarseView => 2,
            Self::FullFidelityEscalation => 3,
            Self::Unserved => 4,
        }
    }
}

/// One retained query evaluation record inside the frozen wedge denominator.
#[derive(Debug, Clone, PartialEq)]
pub struct WedgeQueryRecord {
    /// Unique query identifier within the frozen denominator.
    pub query_id: String,
    /// Observation timestamp in UNIX epoch seconds (must fall within `[window_start, window_end]`).
    pub observed_epoch_secs: u64,
    /// Query parameter coordinate tested against the serving RB model's validity range.
    pub query_param: f64,
    /// Declared service route taken by the production ladder.
    pub service_kind: QueryServiceKind,
    /// Serving RB model identifier when `service_kind == QueryServiceKind::CertifiedRb`.
    pub rb_model_id: Option<String>,
    /// True if the abstraction-ladder leak alarm fired on this query (must never be suppressed).
    pub leak_alarm_triggered: bool,
    /// Non-negative finite uncertainty width reported on the query response.
    pub reported_uncertainty: f64,
}

/// Input premises for Trigger A certified-RB coverage evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct ProposalAPremises {
    /// Frozen wedge-query denominator specification.
    pub denominator: FrozenWedgeDenominator,
    /// Admitted RB model definitions (order-independent).
    pub rb_models: Vec<CertifiedRbModel>,
    /// Retained wedge query records (order- and chunking-independent).
    pub query_records: Vec<WedgeQueryRecord>,
}

impl ProposalAPremises {
    /// Assemble premises from arbitrary query chunks while enforcing
    /// [`MAX_TRIGGER_A_QUERY_RECORDS`] BEFORE allocating the combined buffer.
    ///
    /// # Errors
    /// Returns [`TriggerARefusal::CapExceeded`] if total chunked queries exceed
    /// [`MAX_TRIGGER_A_QUERY_RECORDS`].
    pub fn from_query_chunks(
        denominator: FrozenWedgeDenominator,
        rb_models: Vec<CertifiedRbModel>,
        chunks: &[&[WedgeQueryRecord]],
    ) -> Result<Self, TriggerARefusal> {
        let mut total = 0usize;
        for chunk in chunks {
            total = total.saturating_add(chunk.len());
            if total > MAX_TRIGGER_A_QUERY_RECORDS {
                return Err(TriggerARefusal::CapExceeded {
                    what: "query_records",
                    observed: total,
                    cap: MAX_TRIGGER_A_QUERY_RECORDS,
                });
            }
        }
        let mut query_records = Vec::with_capacity(total);
        for chunk in chunks {
            query_records.extend_from_slice(chunk);
        }
        Ok(Self {
            denominator,
            rb_models,
            query_records,
        })
    }
}

/// Typed refusals for malformed, inconsistent, out-of-range, leaked, or cancelled Trigger A inputs.
#[derive(Debug, Clone, PartialEq)]
pub enum TriggerARefusal {
    /// Empty required identifier field.
    EmptyField {
        /// Name of the empty field.
        what: &'static str,
    },
    /// Input exceeded bounded cap.
    CapExceeded {
        /// Collection name.
        what: &'static str,
        /// Observed length.
        observed: usize,
        /// Cap.
        cap: usize,
    },
    /// Content-addressed root is all zeros.
    CorruptRoot {
        /// Kind of artifact.
        what: &'static str,
        /// Identifier.
        id: String,
    },
    /// Frozen window bounds are inverted (`window_start > window_end`).
    InvalidWindow {
        /// Window start.
        start: u64,
        /// Window end.
        end: u64,
    },
    /// Frozen denominator is zero or does not match the exact retained query record count.
    DenominatorMismatch {
        /// Declared frozen denominator.
        declared: u64,
        /// Observed retained query record count.
        observed: u64,
    },
    /// Duplicate RB model or query identifier.
    DuplicateIdentifier {
        /// Kind (`"rb_model"` or `"query_record"`).
        what: &'static str,
        /// Duplicated ID.
        id: String,
    },
    /// RB model validity range is non-finite or inverted (`min > max`).
    InvalidModelRange {
        /// Model ID.
        model_id: String,
        /// Range min.
        min: f64,
        /// Range max.
        max: f64,
    },
    /// Query record timestamp lies outside the frozen measurement window.
    QueryOutsideWindow {
        /// Query ID.
        query_id: String,
        /// Timestamp.
        observed_epoch_secs: u64,
    },
    /// Non-finite query parameter or negative/non-finite uncertainty.
    InvalidQueryQuantity {
        /// Query ID.
        query_id: String,
    },
    /// Query claims `CertifiedRb` service without naming a registered RB model.
    UnknownRbModel {
        /// Query ID.
        query_id: String,
        /// Missing or unknown model ID.
        model_id: String,
    },
    /// Query claims `CertifiedRb` service outside the RB model's declared validity range.
    OutOfRangeRbService {
        /// Query ID.
        query_id: String,
        /// Model ID.
        model_id: String,
        /// Query parameter value.
        param: f64,
    },
    /// Evaluation cancelled cooperatively; `processed_prefix` records exact completed prefix count.
    Cancelled {
        /// Exact prefix of query records processed before cancellation.
        processed_prefix: usize,
    },
}

/// Activation verdict for Proposal A.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TriggerAVerdict {
    /// Exact certified RB coverage >= 20% (`served * 5 >= denominator`) with zero leaks: activate certification program.
    ActivateCertification,
    /// Certified RB coverage < 20% (or leaks/expired/unverified models prevented reaching 20%): park certification while preserving Estimated coarse views and beachhead history.
    ParkCertification,
}

/// Overall Trigger A disposition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RbCoverageDisposition {
    /// Certification program activated.
    Activate,
    /// Certification parked; Estimated coarse views and closed beachhead history preserved.
    ParkCertification,
    /// No valid denominator/coverage measurement available (absent, refused, or cancelled).
    NoData,
}

/// Exact rational coverage measurement plus diagnostic breakdowns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExactRbCoverageSummary {
    /// Frozen wedge-query denominator.
    pub denominator: u64,
    /// Queries validly served by in-range, fresh, independently-checked, leak-free certified RB models.
    pub served_certified_numerator: u64,
    /// Queries served by Estimated coarse views (preserved, never counted in numerator).
    pub estimated_coarse_count: u64,
    /// Queries escalated to full-fidelity solves.
    pub full_fidelity_count: u64,
    /// Unserved queries.
    pub unserved_count: u64,
    /// Queries claiming CertifiedRb that failed eligibility due to expired RB model.
    pub expired_rb_count: u64,
    /// Queries claiming CertifiedRb that lacked independent certified-bound verification.
    pub unverified_rb_count: u64,
    /// Queries on which the ladder leak alarm fired (never suppressed).
    pub leak_alarm_count: u64,
    /// Explicitly declared excluded queries outside the frozen denominator.
    pub excluded_query_count: u64,
    /// Descriptive floating-point coverage ratio `served / denominator` (gate decision uses exact integer `served * 5 >= denominator`).
    pub coverage_fraction: f64,
    /// Exact integer coverage gate predicate (`denominator > 0 && served * 5 >= denominator && leak_alarm_count == 0`).
    pub meets_exact_twenty_percent_gate: bool,
}

/// Immutable, canonical, order- and chunking-invariant receipt of a Trigger A evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct TriggerAReceipt {
    /// Schema version.
    pub schema_version: u32,
    /// Proposal label (`"A"`).
    pub proposal: &'static str,
    /// Overall disposition.
    pub disposition: RbCoverageDisposition,
    /// Verdict when evaluated (`ParkCertification` on refusal/NoData as fail-closed default).
    pub verdict: TriggerAVerdict,
    /// Exact rational coverage summary when evaluation succeeded.
    pub coverage: Option<ExactRbCoverageSummary>,
    /// Exact processed prefix count retained on cancellation or completion.
    pub processed_prefix: usize,
    /// Always `true`: useful coarse views remain preserved as `Estimated`.
    pub estimated_coarse_views_preserved: bool,
    /// Always `true`: closed beachhead history is never erased on park/defer.
    pub closed_beachhead_history_preserved: bool,
    /// Always `false`: RB coverage never validates non-RB or out-of-range queries.
    pub validates_non_rb_or_out_of_range_queries: bool,
    /// Explicit no-claim statement.
    pub no_claim: &'static str,
    /// Canonical domain-separated BLAKE3 receipt identity.
    pub receipt_hash: ContentHash,
    /// Bounded deterministic explanation string.
    pub reason: String,
}

struct EvaluatedTriggerA {
    summary: ExactRbCoverageSummary,
    verdict: TriggerAVerdict,
    processed_prefix: usize,
    canonical_bytes: Vec<u8>,
}

/// Evaluate Trigger A with exact integer 20% arithmetic and cooperative cancellation polling.
#[allow(clippy::too_many_lines)]
fn evaluate_internal<F>(
    premises: &ProposalAPremises,
    keep_going: &mut F,
) -> Result<EvaluatedTriggerA, TriggerARefusal>
where
    F: FnMut() -> bool,
{
    if !keep_going() {
        return Err(TriggerARefusal::Cancelled {
            processed_prefix: 0,
        });
    }
    let den = &premises.denominator;
    if is_zero_hash(&den.inclusion_rules_root) {
        return Err(TriggerARefusal::CorruptRoot {
            what: "inclusion_rules_root",
            id: "denominator".into(),
        });
    }
    if is_zero_hash(&den.closed_beachhead_history_root) {
        return Err(TriggerARefusal::CorruptRoot {
            what: "closed_beachhead_history_root",
            id: "denominator".into(),
        });
    }
    if den.window_start_epoch_secs > den.window_end_epoch_secs {
        return Err(TriggerARefusal::InvalidWindow {
            start: den.window_start_epoch_secs,
            end: den.window_end_epoch_secs,
        });
    }
    if premises.rb_models.len() > MAX_TRIGGER_A_RB_MODELS {
        return Err(TriggerARefusal::CapExceeded {
            what: "rb_models",
            observed: premises.rb_models.len(),
            cap: MAX_TRIGGER_A_RB_MODELS,
        });
    }
    if premises.query_records.len() > MAX_TRIGGER_A_QUERY_RECORDS {
        return Err(TriggerARefusal::CapExceeded {
            what: "query_records",
            observed: premises.query_records.len(),
            cap: MAX_TRIGGER_A_QUERY_RECORDS,
        });
    }
    let observed_count =
        u64::try_from(premises.query_records.len()).expect("bounded query count fits u64");
    if den.declared_denominator == 0 || den.declared_denominator != observed_count {
        return Err(TriggerARefusal::DenominatorMismatch {
            declared: den.declared_denominator,
            observed: observed_count,
        });
    }

    let mut canonical = Vec::new();
    push_field(&mut canonical, 0, &TRIGGER_A_SCHEMA_VERSION.to_le_bytes());
    push_field(&mut canonical, 1, den.inclusion_rules_root.as_bytes());
    push_field(
        &mut canonical,
        2,
        den.closed_beachhead_history_root.as_bytes(),
    );
    push_field(
        &mut canonical,
        3,
        &den.window_start_epoch_secs.to_le_bytes(),
    );
    push_field(&mut canonical, 4, &den.window_end_epoch_secs.to_le_bytes());
    push_field(&mut canonical, 5, &den.declared_denominator.to_le_bytes());
    push_field(&mut canonical, 6, &den.excluded_query_count.to_le_bytes());

    let mut model_indices: Vec<usize> = (0..premises.rb_models.len()).collect();
    model_indices.sort_by(|&a, &b| {
        premises.rb_models[a]
            .model_id
            .cmp(&premises.rb_models[b].model_id)
    });
    let mut models_by_id: BTreeMap<String, &CertifiedRbModel> = BTreeMap::new();
    for idx in model_indices {
        if !keep_going() {
            return Err(TriggerARefusal::Cancelled {
                processed_prefix: 0,
            });
        }
        let m = &premises.rb_models[idx];
        let id = m.model_id.trim();
        if id.is_empty() {
            return Err(TriggerARefusal::EmptyField {
                what: "rb_models.model_id",
            });
        }
        if is_zero_hash(&m.model_root) {
            return Err(TriggerARefusal::CorruptRoot {
                what: "rb_model_root",
                id: id.to_owned(),
            });
        }
        if is_zero_hash(&m.independent_checker_root) {
            return Err(TriggerARefusal::CorruptRoot {
                what: "independent_checker_root",
                id: id.to_owned(),
            });
        }
        if !m.param_range_min.is_finite()
            || !m.param_range_max.is_finite()
            || m.param_range_min > m.param_range_max
        {
            return Err(TriggerARefusal::InvalidModelRange {
                model_id: id.to_owned(),
                min: m.param_range_min,
                max: m.param_range_max,
            });
        }
        if models_by_id.insert(id.to_owned(), m).is_some() {
            return Err(TriggerARefusal::DuplicateIdentifier {
                what: "rb_model",
                id: id.to_owned(),
            });
        }
        push_field(&mut canonical, 10, id.as_bytes());
        push_field(&mut canonical, 11, m.model_root.as_bytes());
        push_field(&mut canonical, 12, m.independent_checker_root.as_bytes());
        push_field(&mut canonical, 13, &[u8::from(m.certified_bounds_verified)]);
        push_field(
            &mut canonical,
            14,
            &m.param_range_min.to_bits().to_le_bytes(),
        );
        push_field(
            &mut canonical,
            15,
            &m.param_range_max.to_bits().to_le_bytes(),
        );
        push_field(&mut canonical, 16, &m.valid_until_epoch_secs.to_le_bytes());
    }

    let mut query_indices: Vec<usize> = (0..premises.query_records.len()).collect();
    query_indices.sort_by(|&a, &b| {
        premises.query_records[a]
            .query_id
            .cmp(&premises.query_records[b].query_id)
    });
    let mut seen_queries = BTreeSet::new();
    let mut served_certified = 0u64;
    let mut estimated_coarse = 0u64;
    let mut full_fidelity = 0u64;
    let mut unserved = 0u64;
    let mut expired_rb = 0u64;
    let mut unverified_rb = 0u64;
    let mut leak_alarms = 0u64;
    let mut processed = 0usize;

    for idx in query_indices {
        if !keep_going() {
            return Err(TriggerARefusal::Cancelled {
                processed_prefix: processed,
            });
        }
        let q = &premises.query_records[idx];
        let qid = q.query_id.trim();
        if qid.is_empty() {
            return Err(TriggerARefusal::EmptyField {
                what: "query_records.query_id",
            });
        }
        if !seen_queries.insert(qid.to_owned()) {
            return Err(TriggerARefusal::DuplicateIdentifier {
                what: "query_record",
                id: qid.to_owned(),
            });
        }
        if q.observed_epoch_secs < den.window_start_epoch_secs
            || q.observed_epoch_secs > den.window_end_epoch_secs
        {
            return Err(TriggerARefusal::QueryOutsideWindow {
                query_id: qid.to_owned(),
                observed_epoch_secs: q.observed_epoch_secs,
            });
        }
        if !q.query_param.is_finite()
            || !q.reported_uncertainty.is_finite()
            || q.reported_uncertainty < 0.0
        {
            return Err(TriggerARefusal::InvalidQueryQuantity {
                query_id: qid.to_owned(),
            });
        }
        if q.leak_alarm_triggered {
            leak_alarms += 1;
        }
        match q.service_kind {
            QueryServiceKind::CertifiedRb => {
                let model_id = q
                    .rb_model_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| TriggerARefusal::UnknownRbModel {
                        query_id: qid.to_owned(),
                        model_id: String::new(),
                    })?;
                let model = models_by_id.get(model_id).copied().ok_or_else(|| {
                    TriggerARefusal::UnknownRbModel {
                        query_id: qid.to_owned(),
                        model_id: model_id.to_owned(),
                    }
                })?;
                if !model.contains_param(q.query_param) {
                    return Err(TriggerARefusal::OutOfRangeRbService {
                        query_id: qid.to_owned(),
                        model_id: model_id.to_owned(),
                        param: q.query_param,
                    });
                }
                let fresh = q.observed_epoch_secs <= model.valid_until_epoch_secs;
                if !fresh {
                    expired_rb += 1;
                } else if !model.certified_bounds_verified {
                    unverified_rb += 1;
                } else if !q.leak_alarm_triggered {
                    served_certified += 1;
                }
            }
            QueryServiceKind::EstimatedCoarseView => {
                estimated_coarse += 1;
            }
            QueryServiceKind::FullFidelityEscalation => {
                full_fidelity += 1;
            }
            QueryServiceKind::Unserved => {
                unserved += 1;
            }
        }
        push_field(&mut canonical, 20, qid.as_bytes());
        push_field(&mut canonical, 21, &q.observed_epoch_secs.to_le_bytes());
        push_field(&mut canonical, 22, &q.query_param.to_bits().to_le_bytes());
        push_field(
            &mut canonical,
            23,
            &[q.service_kind.tag(), u8::from(q.leak_alarm_triggered)],
        );
        push_field(
            &mut canonical,
            24,
            q.rb_model_id.as_deref().unwrap_or("").as_bytes(),
        );
        push_field(
            &mut canonical,
            25,
            &q.reported_uncertainty.to_bits().to_le_bytes(),
        );
        processed += 1;
    }

    // Exact integer comparison: served / denominator >= 1 / 5 <=> served * 5 >= denominator.
    // Using u128 guarantees zero overflow for any u64 denominator.
    let lhs = u128::from(served_certified) * u128::from(RB_COVERAGE_GATE_DENOMINATOR);
    let rhs = u128::from(den.declared_denominator) * u128::from(RB_COVERAGE_GATE_NUMERATOR);
    let meets_gate = den.declared_denominator > 0 && lhs >= rhs && leak_alarms == 0;
    #[allow(clippy::cast_precision_loss)]
    let coverage_fraction = served_certified as f64 / den.declared_denominator as f64;

    let verdict = if meets_gate {
        TriggerAVerdict::ActivateCertification
    } else {
        TriggerAVerdict::ParkCertification
    };

    let summary = ExactRbCoverageSummary {
        denominator: den.declared_denominator,
        served_certified_numerator: served_certified,
        estimated_coarse_count: estimated_coarse,
        full_fidelity_count: full_fidelity,
        unserved_count: unserved,
        expired_rb_count: expired_rb,
        unverified_rb_count: unverified_rb,
        leak_alarm_count: leak_alarms,
        excluded_query_count: den.excluded_query_count,
        coverage_fraction,
        meets_exact_twenty_percent_gate: meets_gate,
    };

    Ok(EvaluatedTriggerA {
        summary,
        verdict,
        processed_prefix: processed,
        canonical_bytes: canonical,
    })
}

/// Evaluate Proposal A coverage gate with cooperative cancellation polling.
///
/// # Errors
/// Returns [`TriggerARefusal`] on malformed inputs, out-of-range RB service,
/// denominator mismatch, cap breach, or cancellation (with exact prefix count).
pub fn evaluate_trigger_a_with_cancel<F>(
    premises: &ProposalAPremises,
    mut keep_going: F,
) -> Result<(TriggerAVerdict, ExactRbCoverageSummary), TriggerARefusal>
where
    F: FnMut() -> bool,
{
    let eval = evaluate_internal(premises, &mut keep_going)?;
    Ok((eval.verdict, eval.summary))
}

/// Evaluate Proposal A coverage gate.
///
/// # Errors
/// Returns [`TriggerARefusal`] if inputs are malformed or violate range/denominator invariants.
pub fn evaluate_trigger_a(
    premises: &ProposalAPremises,
) -> Result<(TriggerAVerdict, ExactRbCoverageSummary), TriggerARefusal> {
    evaluate_trigger_a_with_cancel(premises, || true)
}

/// Mint an immutable, canonical, order-invariant Trigger A receipt with cancellation polling.
#[must_use]
pub fn mint_trigger_a_receipt_with_cancel<F>(
    premises_opt: Option<&ProposalAPremises>,
    mut keep_going: F,
) -> TriggerAReceipt
where
    F: FnMut() -> bool,
{
    let Some(premises) = premises_opt else {
        let receipt_hash = hash_domain(TRIGGER_A_RECEIPT_DOMAIN, b"nodata.v1");
        return TriggerAReceipt {
            schema_version: TRIGGER_A_SCHEMA_VERSION,
            proposal: "A",
            disposition: RbCoverageDisposition::NoData,
            verdict: TriggerAVerdict::ParkCertification,
            coverage: None,
            processed_prefix: 0,
            estimated_coarse_views_preserved: true,
            closed_beachhead_history_preserved: true,
            validates_non_rb_or_out_of_range_queries: false,
            no_claim: TRIGGER_A_NO_CLAIM,
            receipt_hash,
            reason: "no frozen wedge-query coverage measurement supplied; certification parked and Estimated coarse views preserved".into(),
        };
    };

    match evaluate_internal(premises, &mut keep_going) {
        Ok(eval) => {
            let (disposition, verdict_tag, reason) = match eval.verdict {
                TriggerAVerdict::ActivateCertification => (
                    RbCoverageDisposition::Activate,
                    1u8,
                    format!(
                        "certified RB coverage {}/{} ({:.2}%) meets exact >= 20% gate with 0 leak alarms; certification program activated",
                        eval.summary.served_certified_numerator,
                        eval.summary.denominator,
                        eval.summary.coverage_fraction * 100.0,
                    ),
                ),
                TriggerAVerdict::ParkCertification => (
                    RbCoverageDisposition::ParkCertification,
                    2u8,
                    format!(
                        "certified RB coverage {}/{} ({:.2}%, leaks={}, expired_rb={}, unverified_rb={}) does not satisfy exact >= 20% leak-free gate; parking certification while preserving {} Estimated coarse views and closed beachhead history",
                        eval.summary.served_certified_numerator,
                        eval.summary.denominator,
                        eval.summary.coverage_fraction * 100.0,
                        eval.summary.leak_alarm_count,
                        eval.summary.expired_rb_count,
                        eval.summary.unverified_rb_count,
                        eval.summary.estimated_coarse_count,
                    ),
                ),
            };
            let mut payload = eval.canonical_bytes;
            push_field(&mut payload, 90, &[verdict_tag]);
            let receipt_hash = hash_domain(TRIGGER_A_RECEIPT_DOMAIN, &payload);
            TriggerAReceipt {
                schema_version: TRIGGER_A_SCHEMA_VERSION,
                proposal: "A",
                disposition,
                verdict: eval.verdict,
                coverage: Some(eval.summary),
                processed_prefix: eval.processed_prefix,
                estimated_coarse_views_preserved: true,
                closed_beachhead_history_preserved: true,
                validates_non_rb_or_out_of_range_queries: false,
                no_claim: TRIGGER_A_NO_CLAIM,
                receipt_hash,
                reason: bound_reason(reason),
            }
        }
        Err(refusal) => {
            let processed_prefix = match refusal {
                TriggerARefusal::Cancelled { processed_prefix } => processed_prefix,
                _ => 0,
            };
            let mut payload = Vec::new();
            push_field(&mut payload, 0, &TRIGGER_A_SCHEMA_VERSION.to_le_bytes());
            let prefix_u64 = u64::try_from(processed_prefix).unwrap_or(u64::MAX);
            push_field(&mut payload, 98, &prefix_u64.to_le_bytes());
            push_field(&mut payload, 99, format!("{refusal:?}").as_bytes());
            let receipt_hash = hash_domain(TRIGGER_A_RECEIPT_DOMAIN, &payload);
            TriggerAReceipt {
                schema_version: TRIGGER_A_SCHEMA_VERSION,
                proposal: "A",
                disposition: RbCoverageDisposition::NoData,
                verdict: TriggerAVerdict::ParkCertification,
                coverage: None,
                processed_prefix,
                estimated_coarse_views_preserved: true,
                closed_beachhead_history_preserved: true,
                validates_non_rb_or_out_of_range_queries: false,
                no_claim: TRIGGER_A_NO_CLAIM,
                receipt_hash,
                reason: bound_reason(format!(
                    "Trigger A coverage evaluation refused fail-closed ({refusal:?}, prefix={processed_prefix}); preserving Estimated coarse views and closed beachhead history"
                )),
            }
        }
    }
}

/// Mint an immutable, canonical, order-invariant Trigger A receipt.
#[must_use]
pub fn mint_trigger_a_receipt(premises_opt: Option<&ProposalAPremises>) -> TriggerAReceipt {
    mint_trigger_a_receipt_with_cancel(premises_opt, || true)
}
