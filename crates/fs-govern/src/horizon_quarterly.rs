//! Independent quarterly Horizon trigger adjudication and activation candidate
//! (bead `frankensim-epic-addendum-xpck.5.8`, terminal child of Phase 3 HORIZON
//! milestone `frankensim-epic-addendum-xpck.5`).
//!
//! Independently joins the EXACT seven Horizon trigger receipts (`.5.1` through
//! `.5.7`: Proposals `11`, `C`, `A`, `4`, `13b`, `B`, `D`) at one frozen
//! quarterly snapshot, verifies every source population, validity interval,
//! threshold, operator-mode record, budget, falsifier, fallback, replay root,
//! and no-claim invariant, and emits one inert disposition per proposal.
//!
//! Honesty and no-claim laws enforced here:
//! - Closed implementation Beads are provenance ONLY and NEVER activate a
//!   Horizon proposal.
//! - Every candidate output is strictly inert: no broad Horizon activation, no
//!   scientific authority promotion, and no budget move occurs from this
//!   adjudication, and zero partial authority is emitted on any refusal,
//!   cancellation, deadline expiry, parser/storage fault, or cap breach.
//! - Input receipt order does not alter the canonical output or BLAKE3
//!   `adjudication_hash`.

use crate::horizon_explanation::{
    ExplanationDisposition, MAX_RECONCILIATION_FAILURE_RATE, OperatorMode, TriggerBReceipt,
    TriggerBVerdict,
};
use crate::horizon_goodhart::{GoodhartDisposition, TriggerDReceipt, TriggerDVerdict};
use crate::horizon_metrology::{
    MAX_UNCERTAINTY_RATIO, MetrologyDisposition, Trigger11Receipt, Trigger11Verdict,
};
use crate::horizon_rb_coverage::{RbCoverageDisposition, TriggerAReceipt, TriggerAVerdict};
use crate::horizon_splitting::{PopulationDisposition, SplittingVerdict};
use crate::horizon_symmetry::{
    SYMMETRY_PREVALENCE_MIN, SymmetryDisposition, Trigger13bReceipt, Trigger13bVerdict,
};
use crate::horizon_voi::{TriggerCReceipt, TriggerCVerdict, VoiTriggerDisposition};
use crate::json_escape;
use core::fmt::Write as _;
use fs_blake3::{ContentHash, hash_bytes};
use std::collections::BTreeMap;

/// Schema version of quarterly Horizon adjudication receipts.
pub const QUARTERLY_HORIZON_SCHEMA_VERSION: u32 = 1;
/// Domain tag separating quarterly Horizon adjudication hashes.
pub const QUARTERLY_HORIZON_DOMAIN: &str = "frankensim.fs-govern.horizon-quarterly-adjudication.v1";
/// Exact required trigger count (`.5.1` through `.5.7`).
pub const REQUIRED_HORIZON_TRIGGER_COUNT: usize = 7;
/// Hard cap on input trigger records checked before processing.
pub const MAX_QUARTERLY_INPUT_ENTRIES: usize = 32;
/// Hard cap on any single metadata string field in bytes.
pub const MAX_QUARTERLY_FIELD_BYTES: usize = 512;
/// Hard cap on serialized bounded JSONL bytes.
pub const MAX_QUARTERLY_JSONL_BYTES: usize = 32_768;
/// Hard cap on structured audit log lines retained per adjudication.
pub const MAX_QUARTERLY_LOG_LINES: usize = 64;

/// Explicit no-claim statement carried by every quarterly adjudication candidate.
pub const QUARTERLY_HORIZON_NO_CLAIM: &str = "Inert quarterly Horizon candidate only: closed implementation Beads are provenance only; no broad Horizon activation, scientific authority promotion, or budget move is authorized without explicit written quarterly ratification.";

/// Closed seven-proposal set governed by Phase 3 HORIZON (`.5.1`..`.5.7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum HorizonProposalId {
    /// Proposal 11 — Reality as a chart (`xpck.5.1`).
    Proposal11 = 0,
    /// Proposal C — Value-of-information queries (`xpck.5.2`).
    ProposalC = 1,
    /// Proposal A — Certified abstraction ladder (`xpck.5.3`).
    ProposalA = 2,
    /// Proposal 4 — Spacetime complex (`xpck.5.4`).
    Proposal4 = 3,
    /// Proposal 13b — Symmetry harvesting solver (`xpck.5.5`).
    Proposal13b = 4,
    /// Proposal B — Explanation objects (`xpck.5.6`, Rule 4).
    ProposalB = 5,
    /// Proposal D — Goodhart guard (`xpck.5.7`, Rule 4).
    ProposalD = 6,
}

impl HorizonProposalId {
    /// Canonical exact seven-proposal list in deterministic order.
    pub const ALL: [Self; REQUIRED_HORIZON_TRIGGER_COUNT] = [
        Self::Proposal11,
        Self::ProposalC,
        Self::ProposalA,
        Self::Proposal4,
        Self::Proposal13b,
        Self::ProposalB,
        Self::ProposalD,
    ];

    /// Stable proposal identifier (`"11"`, `"C"`, `"A"`, `"4"`, `"13b"`, `"B"`, `"D"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Proposal11 => "11",
            Self::ProposalC => "C",
            Self::ProposalA => "A",
            Self::Proposal4 => "4",
            Self::Proposal13b => "13b",
            Self::ProposalB => "B",
            Self::ProposalD => "D",
        }
    }

    /// Exact child Bead ID that owns this trigger (`.5.1`..`.5.7`, provenance only).
    #[must_use]
    pub const fn expected_child_bead(self) -> &'static str {
        match self {
            Self::Proposal11 => "frankensim-epic-addendum-xpck.5.1",
            Self::ProposalC => "frankensim-epic-addendum-xpck.5.2",
            Self::ProposalA => "frankensim-epic-addendum-xpck.5.3",
            Self::Proposal4 => "frankensim-epic-addendum-xpck.5.4",
            Self::Proposal13b => "frankensim-epic-addendum-xpck.5.5",
            Self::ProposalB => "frankensim-epic-addendum-xpck.5.6",
            Self::ProposalD => "frankensim-epic-addendum-xpck.5.7",
        }
    }

    /// True if Governance Rule 4's human-driven circularity discount gates this proposal.
    #[must_use]
    pub const fn is_rule4_gated(self) -> bool {
        matches!(self, Self::ProposalC | Self::ProposalB | Self::ProposalD)
    }
}

/// Closed inert per-proposal disposition emitted by quarterly adjudication.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum QuarterlyDisposition {
    /// Trigger premises independently verified: candidate ready for written quarterly activation.
    Activate = 0,
    /// Trigger premises unmet or Rule-4 human-driven deferral applies.
    Defer = 1,
    /// Splitting-error demand gate stays instrumented-only (Proposal 4).
    InstrumentOnly = 2,
    /// Symmetry prevalence below 15%: keep detection only (Proposal 13b).
    DetectionOnly = 3,
    /// Certified RB coverage below 20%: park certification while preserving coarse views (Proposal A).
    ParkCertification = 4,
    /// Indistinguishable endpoint targeting: return budget to general falsification pool (Proposal D).
    ReturnBudget = 5,
    /// Kill criterion definitively tripped (explicit quarterly kill candidate).
    Kill = 6,
    /// Required empirical population or prerequisite receipts are absent.
    NoData = 7,
}

impl QuarterlyDisposition {
    /// Stable wire name matching the bead contract.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Activate => "Activate",
            Self::Defer => "Defer",
            Self::InstrumentOnly => "InstrumentOnly",
            Self::DetectionOnly => "DetectionOnly",
            Self::ParkCertification => "ParkCertification",
            Self::ReturnBudget => "ReturnBudget",
            Self::Kill => "Kill",
            Self::NoData => "NoData",
        }
    }
}

/// Typed wrapper over the exact seven child trigger receipts (`.5.1`..`.5.7`).
#[derive(Debug, Clone, PartialEq)]
pub enum TriggerReceiptPayload {
    /// Proposal 11 metrology & registration receipt (`.5.1`).
    Trigger11(Trigger11Receipt),
    /// Proposal C VoI readiness receipt (`.5.2`).
    TriggerC(TriggerCReceipt),
    /// Proposal A certified RB 20% coverage receipt (`.5.3`).
    TriggerA(TriggerAReceipt),
    /// Proposal 4 splitting-error population disposition (`.5.4`).
    Trigger4(PopulationDisposition),
    /// Proposal 13b symmetry prevalence receipt (`.5.5`).
    Trigger13b(Trigger13bReceipt),
    /// Proposal B Rule-4 explanation honesty receipt (`.5.6`).
    TriggerB(TriggerBReceipt),
    /// Proposal D Rule-4 Goodhart endpoint-targeting receipt (`.5.7`).
    TriggerD(TriggerDReceipt),
}

impl TriggerReceiptPayload {
    /// Proposal ID implied by the concrete receipt variant.
    #[must_use]
    pub const fn proposal_id(&self) -> HorizonProposalId {
        match self {
            Self::Trigger11(_) => HorizonProposalId::Proposal11,
            Self::TriggerC(_) => HorizonProposalId::ProposalC,
            Self::TriggerA(_) => HorizonProposalId::ProposalA,
            Self::Trigger4(_) => HorizonProposalId::Proposal4,
            Self::Trigger13b(_) => HorizonProposalId::Proposal13b,
            Self::TriggerB(_) => HorizonProposalId::ProposalB,
            Self::TriggerD(_) => HorizonProposalId::ProposalD,
        }
    }
}

/// One bound trigger entry joined into a frozen quarterly snapshot.
#[derive(Debug, Clone, PartialEq)]
pub struct QuarterlyTriggerEntry {
    /// Proposal identity (`11`, `C`, `A`, `4`, `13b`, `B`, or `D`).
    pub proposal: HorizonProposalId,
    /// Owning child Bead ID (`frankensim-epic-addendum-xpck.5.1`..`.5.7`, provenance only).
    pub child_bead_id: String,
    /// Bound source population identifier.
    pub source_population_id: String,
    /// Observation timestamp (UTC epoch seconds).
    pub observed_epoch_secs: u64,
    /// Expiration timestamp (UTC epoch seconds; must be `>= observed_epoch_secs` and `>= snapshot_epoch_secs`).
    pub valid_until_epoch_secs: u64,
    /// Declared threshold expression verified by this trigger.
    pub threshold_spec: String,
    /// Declared budget envelope description.
    pub budget_spec: String,
    /// Positive declared compute/effort ceiling for this trigger's budget envelope.
    pub budget_ceiling_units: u64,
    /// Named independent falsifier reference.
    pub falsifier_ref: String,
    /// Named fallback posture when activation does not fire.
    pub fallback_ref: String,
    /// Content-addressed artifact-only replay root (must be non-zero).
    pub replay_root: ContentHash,
    /// Explicit no-claim boundary attested by this trigger.
    pub no_claim_statement: String,
    /// Explicit kill flag ONLY when the trigger's kill metric was independently proven tripped.
    pub kill_criterion_tripped: bool,
    /// Underlying typed child receipt.
    pub payload: TriggerReceiptPayload,
}

/// One frozen quarterly snapshot holding the governed operator posture and the
/// exact seven child trigger entries.
#[derive(Debug, Clone, PartialEq)]
pub struct QuarterlySnapshot {
    /// Quarter label (e.g. `"2026-Q4"`).
    pub quarter_id: String,
    /// Frozen snapshot timestamp (UTC epoch seconds).
    pub snapshot_epoch_secs: u64,
    /// Content-addressed root of the frozen quarterly snapshot manifest.
    pub snapshot_root: ContentHash,
    /// Governed operator mode active at the frozen quarterly snapshot.
    pub governed_operator_mode: OperatorMode,
    /// Expiry of the operator-mode governance attestation.
    pub operator_mode_valid_until_epoch_secs: u64,
    /// True only when `AgentOperator` has a recorded governed transition.
    pub operator_transition_governed: bool,
    /// Trigger entries (may arrive in any order; must contain exact set `.5.1`..`.5.7`).
    pub entries: Vec<QuarterlyTriggerEntry>,
}

/// Resource, deadline, and output caps for quarterly adjudication.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuarterlyLimits {
    /// Maximum input trigger entries inspected before refusing.
    pub max_entries: usize,
    /// Maximum byte length of any metadata string field.
    pub max_field_bytes: usize,
    /// Maximum JSONL byte budget.
    pub max_jsonl_bytes: usize,
    /// Maximum structured audit log entries retained.
    pub max_log_lines: usize,
    /// Hard execution deadline (UTC epoch seconds; `now_epoch_secs > deadline_epoch_secs` refuses).
    pub deadline_epoch_secs: u64,
}

impl Default for QuarterlyLimits {
    fn default() -> Self {
        Self {
            max_entries: MAX_QUARTERLY_INPUT_ENTRIES,
            max_field_bytes: MAX_QUARTERLY_FIELD_BYTES,
            max_jsonl_bytes: MAX_QUARTERLY_JSONL_BYTES,
            max_log_lines: MAX_QUARTERLY_LOG_LINES,
            deadline_epoch_secs: u64::MAX,
        }
    }
}

/// Mutation-testable check mask; production adjudication ALWAYS uses [`QuarterlyCheckMask::ALL`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuarterlyCheckMask {
    /// Enforce non-empty quarter ID, nonzero snapshot root/epoch, and fresh operator mode.
    pub check_snapshot_header: bool,
    /// Enforce exact 7-trigger cardinality (`11, C, A, 4, 13b, B, D`) with zero duplicates.
    pub check_exact_seven_set: bool,
    /// Enforce exact `.5.1`..`.5.7` child Bead ID binding per proposal.
    pub check_child_bead_binding: bool,
    /// Enforce non-empty source population identifier on each trigger.
    pub check_source_population: bool,
    /// Enforce well-formed and non-expired trigger validity interval.
    pub check_validity_interval: bool,
    /// Enforce positive budget ceiling and payload threshold consistency.
    pub check_threshold_and_budget: bool,
    /// Enforce non-empty falsifier and fallback references.
    pub check_falsifier_and_fallback: bool,
    /// Enforce nonzero replay root on each trigger receipt.
    pub check_replay_root: bool,
    /// Enforce explicit non-empty no-claim / provenance notice on each trigger.
    pub check_no_claim: bool,
    /// Enforce Rule-4 operator-mode consistency between snapshot and C/B/D triggers.
    pub check_operator_mode_consistency: bool,
    /// Enforce proposal-specific payload invariant re-verification.
    pub check_payload_invariants: bool,
}

impl QuarterlyCheckMask {
    /// All verification checks enabled (required for every production call).
    pub const ALL: Self = Self {
        check_snapshot_header: true,
        check_exact_seven_set: true,
        check_child_bead_binding: true,
        check_source_population: true,
        check_validity_interval: true,
        check_threshold_and_budget: true,
        check_falsifier_and_fallback: true,
        check_replay_root: true,
        check_no_claim: true,
        check_operator_mode_consistency: true,
        check_payload_invariants: true,
    };
}

/// Fail-closed refusals emitted by quarterly Horizon adjudication (zero partial authority).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuarterlyAdjudicationRefusal {
    /// Required field is empty or whitespace-only.
    EmptyField {
        /// Logical scope (`"snapshot"` or proposal tag).
        scope: &'static str,
        /// Missing field name.
        field: &'static str,
    },
    /// Metadata field exceeded byte cap.
    FieldTooLong {
        /// Logical scope (`"snapshot"` or proposal tag).
        scope: &'static str,
        /// Oversized field name.
        field: &'static str,
        /// Observed byte length.
        observed: usize,
        /// Maximum allowed byte length.
        cap: usize,
    },
    /// Content hash root is all-zero sentinel.
    ZeroRoot {
        /// Logical scope (`"snapshot"` or proposal tag).
        scope: &'static str,
        /// Zero-valued root field name.
        field: &'static str,
    },
    /// Snapshot timestamp is zero or operator-mode record expired.
    InvalidSnapshotTimestamp,
    /// Operator mode record expired before snapshot timestamp.
    StaleOperatorMode {
        /// Frozen snapshot epoch timestamp (seconds).
        snapshot_epoch_secs: u64,
        /// Operator-mode validity expiry timestamp (seconds).
        valid_until_epoch_secs: u64,
    },
    /// Agent-operator mode claimed without governed transition record.
    UngovernedAgentOperatorMode,
    /// Missing one of the required seven Horizon triggers (`.5.1`..`.5.7`).
    MissingTrigger {
        /// Missing Horizon proposal identifier.
        proposal: HorizonProposalId,
    },
    /// Duplicate entry for the same proposal.
    DuplicateTrigger {
        /// Duplicated Horizon proposal identifier.
        proposal: HorizonProposalId,
    },
    /// Entry proposal ID does not match its typed payload variant.
    PayloadProposalMismatch {
        /// Declared proposal ID on the trigger envelope.
        declared: HorizonProposalId,
        /// Proposal ID implied by the typed payload variant.
        payload: HorizonProposalId,
    },
    /// Entry child Bead ID does not match the exact `.5.1`..`.5.7` owner.
    ChildBeadMismatch {
        /// Affected Horizon proposal identifier.
        proposal: HorizonProposalId,
        /// Expected child Bead ID.
        expected: &'static str,
        /// Observed child Bead ID.
        observed: String,
    },
    /// Trigger validity interval is malformed (`observed == 0` or `observed > valid_until`).
    MalformedValidityInterval {
        /// Affected Horizon proposal identifier.
        proposal: HorizonProposalId,
        /// Recorded observation epoch timestamp (seconds).
        observed_epoch_secs: u64,
        /// Recorded validity expiry timestamp (seconds).
        valid_until_epoch_secs: u64,
    },
    /// Trigger receipt expired before frozen quarterly snapshot.
    StaleTriggerReceipt {
        /// Affected Horizon proposal identifier.
        proposal: HorizonProposalId,
        /// Frozen snapshot epoch timestamp (seconds).
        snapshot_epoch_secs: u64,
        /// Trigger receipt validity expiry timestamp (seconds).
        valid_until_epoch_secs: u64,
    },
    /// Budget ceiling is zero.
    ZeroBudgetCeiling {
        /// Affected Horizon proposal identifier.
        proposal: HorizonProposalId,
    },
    /// Rule-4 trigger operator mode conflicts with frozen quarterly snapshot operator mode.
    ConflictingOperatorMode {
        /// Affected Horizon proposal identifier.
        proposal: HorizonProposalId,
        /// Frozen quarterly snapshot operator mode.
        snapshot_mode: OperatorMode,
        /// Conflicting operator mode inside trigger receipt.
        trigger_mode: OperatorMode,
    },
    /// Trigger payload violates its own threshold, Rule-4, or no-claim invariant.
    PayloadInvariantViolation {
        /// Affected Horizon proposal identifier.
        proposal: HorizonProposalId,
        /// Human-readable violation explanation.
        detail: String,
    },
    /// Resource cap (entries, JSONL bytes, or log lines) exceeded.
    CapExceeded {
        /// Name of the exceeded resource limit.
        what: &'static str,
        /// Observed count or byte length.
        observed: usize,
        /// Configured hard cap.
        cap: usize,
    },
    /// Cooperative cancellation fired before completion (drained cleanly; zero partial authority).
    Cancelled {
        /// Number of entries processed prior to clean cancellation drain.
        drained_entries: usize,
    },
    /// Execution deadline exceeded before completion (drained cleanly; zero partial authority).
    DeadlineExceeded {
        /// Observed wall clock timestamp (seconds).
        now_epoch_secs: u64,
        /// Configured deadline timestamp (seconds).
        deadline_epoch_secs: u64,
    },
    /// Parser or artifact storage fault during artifact-only replay.
    ArtifactParseFault {
        /// Bounded parse/verification diagnostic detail.
        detail: String,
    },
}

/// One inert per-proposal decision row in the quarterly adjudication candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuarterlyProposalDecision {
    /// Adjudicated Horizon proposal identifier.
    pub proposal: HorizonProposalId,
    /// Owning child Bead ID (`.5.1`..`.5.7`).
    pub child_bead_id: &'static str,
    /// Inert closed-set quarterly disposition.
    pub disposition: QuarterlyDisposition,
    /// Bound source population identifier.
    pub source_population_id: String,
    /// Lowercase hex replay root from trigger receipt.
    pub replay_root_hex: String,
    /// Content digest string of the child trigger receipt.
    pub trigger_receipt_digest: String,
    /// Bound fallback reference if proposal stays inactive/deferred/killed.
    pub fallback_ref: String,
    /// Bound falsifier reference guarding this decision.
    pub falsifier_ref: String,
    /// Declared inert budget ceiling units (no funds moved).
    pub budget_ceiling_units: u64,
    /// Validity expiry timestamp (seconds) of the underlying trigger receipt.
    pub valid_until_epoch_secs: u64,
    /// Human-readable justification bound to measured trigger evidence.
    pub reason: String,
}

/// Complete, strictly inert quarterly Horizon adjudication candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuarterlyAdjudicationCandidate {
    /// Wire/artifact schema version (`QUARTERLY_SCHEMA_VERSION`).
    pub schema_version: u32,
    /// Review quarter identifier (e.g. `"2026-Q4"`).
    pub quarter_id: String,
    /// Frozen snapshot epoch timestamp (seconds).
    pub snapshot_epoch_secs: u64,
    /// Frozen snapshot content root hash.
    pub snapshot_root: ContentHash,
    /// Governed operator mode active at the frozen snapshot.
    pub governed_operator_mode: OperatorMode,
    /// Exact seven decisions in canonical proposal order (`11, C, A, 4, 13b, B, D`).
    pub decisions: Vec<QuarterlyProposalDecision>,
    /// Terminal cardinality (always `7` on a valid candidate).
    pub terminal_cardinality: usize,
    /// Always `false`: quarterly adjudication never opens a broad Horizon program.
    pub broad_horizon_activated: bool,
    /// Always `false`: quarterly adjudication never mints scientific authority.
    pub scientific_authority_minted: bool,
    /// Always `false`: quarterly adjudication never executes a budget move.
    pub budget_moved: bool,
    /// Always `true`: closed implementation Beads are provenance only.
    pub closed_beads_provenance_only: bool,
    /// Explicit no-claim notice.
    pub no_claim: &'static str,
    /// Deterministic, order-invariant domain-separated BLAKE3 adjudication hash.
    pub adjudication_hash: ContentHash,
    /// Bounded structured audit lines (capped at `limits.max_log_lines`).
    pub audit_log: Vec<String>,
}

impl QuarterlyAdjudicationCandidate {
    /// Render bounded JSONL (one JSON object per proposal + one terminal summary
    /// record) enforcing `max_bytes` strictly — refuses rather than emitting
    /// truncated or partial lines.
    ///
    /// # Errors
    /// Returns [`QuarterlyAdjudicationRefusal::CapExceeded`] if output exceeds `max_bytes`.
    pub fn to_bounded_jsonl(
        &self,
        max_bytes: usize,
    ) -> Result<String, QuarterlyAdjudicationRefusal> {
        let cap = max_bytes.min(MAX_QUARTERLY_JSONL_BYTES);
        let mut out = String::new();
        for d in &self.decisions {
            let mut line = String::new();
            write!(
                line,
                "{{\"suite\":\"addendum-horizon-quarterly\",\"schema_version\":{},\"quarter\":\"{}\",\"proposal\":\"{}\",\"child_bead\":\"{}\",\"disposition\":\"{}\",\"source_population\":\"{}\",\"replay_root\":\"{}\",\"fallback\":\"{}\",\"falsifier\":\"{}\",\"budget_ceiling_units\":{},\"valid_until_epoch_secs\":{},\"inert\":true,\"reason\":\"{}\"}}\n",
                self.schema_version,
                json_escape(&self.quarter_id),
                json_escape(d.proposal.as_str()),
                json_escape(d.child_bead_id),
                json_escape(d.disposition.as_str()),
                json_escape(&d.source_population_id),
                json_escape(&d.replay_root_hex),
                json_escape(&d.fallback_ref),
                json_escape(&d.falsifier_ref),
                d.budget_ceiling_units,
                d.valid_until_epoch_secs,
                json_escape(&d.reason),
            )
            .expect("writing to String is infallible");
            if out.len().saturating_add(line.len()) > cap {
                return Err(QuarterlyAdjudicationRefusal::CapExceeded {
                    what: "jsonl_bytes",
                    observed: out.len().saturating_add(line.len()),
                    cap,
                });
            }
            out.push_str(&line);
        }
        let mut summary = String::new();
        write!(
            summary,
            "{{\"suite\":\"addendum-horizon-quarterly-summary\",\"schema_version\":{},\"quarter\":\"{}\",\"terminal_cardinality\":{},\"broad_horizon_activated\":{},\"scientific_authority_minted\":{},\"budget_moved\":{},\"closed_beads_provenance_only\":{},\"adjudication_hash\":\"{}\"}}\n",
            self.schema_version,
            json_escape(&self.quarter_id),
            self.terminal_cardinality,
            self.broad_horizon_activated,
            self.scientific_authority_minted,
            self.budget_moved,
            self.closed_beads_provenance_only,
            self.adjudication_hash.to_hex(),
        )
        .expect("writing to String is infallible");
        if out.len().saturating_add(summary.len()) > cap {
            return Err(QuarterlyAdjudicationRefusal::CapExceeded {
                what: "jsonl_bytes",
                observed: out.len().saturating_add(summary.len()),
                cap,
            });
        }
        out.push_str(&summary);
        Ok(out)
    }

    /// Look up the adjudicated disposition for one proposal.
    #[must_use]
    pub fn disposition_for(&self, proposal: HorizonProposalId) -> Option<QuarterlyDisposition> {
        self.decisions
            .iter()
            .find(|d| d.proposal == proposal)
            .map(|d| d.disposition)
    }
}

/// Independently adjudicate a frozen quarterly snapshot under full production
/// checks ([`QuarterlyCheckMask::ALL`]) and default caps.
///
/// # Errors
/// Fails closed with zero partial authority on any missing, duplicate, stale,
/// conflicting, malformed, or over-cap input.
pub fn adjudicate_quarterly_horizon(
    snapshot: &QuarterlySnapshot,
) -> Result<QuarterlyAdjudicationCandidate, QuarterlyAdjudicationRefusal> {
    adjudicate_quarterly_horizon_with_controls(
        snapshot,
        QuarterlyLimits::default(),
        snapshot.snapshot_epoch_secs,
        QuarterlyCheckMask::ALL,
        &mut || true,
    )
}

/// Full controlled quarterly adjudication supporting cooperative cancellation,
/// explicit execution deadline, bounded caps, and mutation-testing check masks.
#[allow(clippy::too_many_lines)]
pub fn adjudicate_quarterly_horizon_with_controls<F>(
    snapshot: &QuarterlySnapshot,
    limits: QuarterlyLimits,
    now_epoch_secs: u64,
    mask: QuarterlyCheckMask,
    keep_going: &mut F,
) -> Result<QuarterlyAdjudicationCandidate, QuarterlyAdjudicationRefusal>
where
    F: FnMut() -> bool,
{
    if !keep_going() {
        return Err(QuarterlyAdjudicationRefusal::Cancelled { drained_entries: 0 });
    }
    if now_epoch_secs > limits.deadline_epoch_secs {
        return Err(QuarterlyAdjudicationRefusal::DeadlineExceeded {
            now_epoch_secs,
            deadline_epoch_secs: limits.deadline_epoch_secs,
        });
    }

    let entry_cap = limits.max_entries.min(MAX_QUARTERLY_INPUT_ENTRIES);
    if snapshot.entries.len() > entry_cap {
        return Err(QuarterlyAdjudicationRefusal::CapExceeded {
            what: "entries",
            observed: snapshot.entries.len(),
            cap: entry_cap,
        });
    }

    let field_cap = limits.max_field_bytes.min(MAX_QUARTERLY_FIELD_BYTES);
    let log_cap = limits.max_log_lines.min(MAX_QUARTERLY_LOG_LINES);

    if mask.check_snapshot_header {
        check_non_empty_bounded("snapshot", "quarter_id", &snapshot.quarter_id, field_cap)?;
        if snapshot.snapshot_epoch_secs == 0 {
            return Err(QuarterlyAdjudicationRefusal::InvalidSnapshotTimestamp);
        }
        if is_zero_hash(&snapshot.snapshot_root) {
            return Err(QuarterlyAdjudicationRefusal::ZeroRoot {
                scope: "snapshot",
                field: "snapshot_root",
            });
        }
        if snapshot.snapshot_epoch_secs > snapshot.operator_mode_valid_until_epoch_secs {
            return Err(QuarterlyAdjudicationRefusal::StaleOperatorMode {
                snapshot_epoch_secs: snapshot.snapshot_epoch_secs,
                valid_until_epoch_secs: snapshot.operator_mode_valid_until_epoch_secs,
            });
        }
        if snapshot.governed_operator_mode == OperatorMode::AgentOperator
            && !snapshot.operator_transition_governed
        {
            return Err(QuarterlyAdjudicationRefusal::UngovernedAgentOperatorMode);
        }
    }

    // Index entries in canonical BTreeMap order by proposal ID (order-invariant),
    // catching duplicates and payload/proposal mismatches immediately.
    let mut by_proposal: BTreeMap<HorizonProposalId, &QuarterlyTriggerEntry> = BTreeMap::new();
    for (idx, entry) in snapshot.entries.iter().enumerate() {
        if !keep_going() {
            return Err(QuarterlyAdjudicationRefusal::Cancelled {
                drained_entries: idx,
            });
        }
        if mask.check_exact_seven_set {
            if entry.payload.proposal_id() != entry.proposal {
                return Err(QuarterlyAdjudicationRefusal::PayloadProposalMismatch {
                    declared: entry.proposal,
                    payload: entry.payload.proposal_id(),
                });
            }
            if by_proposal.contains_key(&entry.proposal) {
                return Err(QuarterlyAdjudicationRefusal::DuplicateTrigger {
                    proposal: entry.proposal,
                });
            }
        }
        by_proposal.insert(entry.proposal, entry);
    }

    if mask.check_exact_seven_set {
        for required in HorizonProposalId::ALL {
            if !by_proposal.contains_key(&required) {
                return Err(QuarterlyAdjudicationRefusal::MissingTrigger { proposal: required });
            }
        }
    }

    let mut decisions = Vec::with_capacity(REQUIRED_HORIZON_TRIGGER_COUNT);
    let mut audit_log = Vec::new();
    let mut hash_buf = Vec::with_capacity(1024);

    hash_buf.extend_from_slice(QUARTERLY_HORIZON_DOMAIN.as_bytes());
    hash_buf.push(0);
    hash_buf.extend_from_slice(&QUARTERLY_HORIZON_SCHEMA_VERSION.to_le_bytes());
    append_len_prefixed(&mut hash_buf, snapshot.quarter_id.trim().as_bytes());
    hash_buf.extend_from_slice(&snapshot.snapshot_epoch_secs.to_le_bytes());
    hash_buf.extend_from_slice(snapshot.snapshot_root.as_bytes());
    hash_buf.push(operator_mode_tag(snapshot.governed_operator_mode));
    hash_buf.extend_from_slice(&snapshot.operator_mode_valid_until_epoch_secs.to_le_bytes());
    hash_buf.push(u8::from(snapshot.operator_transition_governed));

    for (processed, proposal) in HorizonProposalId::ALL.into_iter().enumerate() {
        if !keep_going() {
            return Err(QuarterlyAdjudicationRefusal::Cancelled {
                drained_entries: processed,
            });
        }
        let Some(entry) = by_proposal.get(&proposal).copied() else {
            // Reachable only when mutation testing disables check_exact_seven_set.
            continue;
        };

        validate_entry(snapshot, entry, field_cap, mask)?;
        let (disposition, receipt_digest, reason) = adjudicate_one_entry(snapshot, entry, mask)?;

        let decision = QuarterlyProposalDecision {
            proposal,
            child_bead_id: proposal.expected_child_bead(),
            disposition,
            source_population_id: entry.source_population_id.trim().to_string(),
            replay_root_hex: entry.replay_root.to_hex(),
            trigger_receipt_digest: receipt_digest,
            fallback_ref: entry.fallback_ref.trim().to_string(),
            falsifier_ref: entry.falsifier_ref.trim().to_string(),
            budget_ceiling_units: entry.budget_ceiling_units,
            valid_until_epoch_secs: entry.valid_until_epoch_secs,
            reason,
        };

        // Feed canonical decision fields into domain-separated BLAKE3 hash.
        hash_buf.push(proposal as u8);
        append_len_prefixed(&mut hash_buf, decision.child_bead_id.as_bytes());
        hash_buf.push(decision.disposition as u8);
        append_len_prefixed(&mut hash_buf, decision.source_population_id.as_bytes());
        hash_buf.extend_from_slice(&entry.observed_epoch_secs.to_le_bytes());
        hash_buf.extend_from_slice(&entry.valid_until_epoch_secs.to_le_bytes());
        append_len_prefixed(&mut hash_buf, entry.threshold_spec.trim().as_bytes());
        append_len_prefixed(&mut hash_buf, entry.budget_spec.trim().as_bytes());
        hash_buf.extend_from_slice(&entry.budget_ceiling_units.to_le_bytes());
        append_len_prefixed(&mut hash_buf, decision.falsifier_ref.as_bytes());
        append_len_prefixed(&mut hash_buf, decision.fallback_ref.as_bytes());
        hash_buf.extend_from_slice(entry.replay_root.as_bytes());
        append_len_prefixed(&mut hash_buf, entry.no_claim_statement.trim().as_bytes());
        append_len_prefixed(&mut hash_buf, decision.trigger_receipt_digest.as_bytes());
        hash_buf.push(u8::from(entry.kill_criterion_tripped));

        if audit_log.len() < log_cap {
            audit_log.push(format!(
                "proposal={} child={} disposition={} valid_until={} budget={}",
                proposal.as_str(),
                decision.child_bead_id,
                decision.disposition.as_str(),
                decision.valid_until_epoch_secs,
                decision.budget_ceiling_units
            ));
        }

        decisions.push(decision);
    }

    let adjudication_hash = hash_bytes(&hash_buf);
    let terminal_cardinality = decisions.len();
    let candidate = QuarterlyAdjudicationCandidate {
        schema_version: QUARTERLY_HORIZON_SCHEMA_VERSION,
        quarter_id: snapshot.quarter_id.trim().to_string(),
        snapshot_epoch_secs: snapshot.snapshot_epoch_secs,
        snapshot_root: snapshot.snapshot_root,
        governed_operator_mode: snapshot.governed_operator_mode,
        decisions,
        terminal_cardinality,
        broad_horizon_activated: false,
        scientific_authority_minted: false,
        budget_moved: false,
        closed_beads_provenance_only: true,
        no_claim: QUARTERLY_HORIZON_NO_CLAIM,
        adjudication_hash,
        audit_log,
    };

    // Enforce bounded JSONL cap eagerly so an oversized candidate fails closed
    // before publishing any authority.
    let _ = candidate.to_bounded_jsonl(limits.max_jsonl_bytes)?;
    Ok(candidate)
}

/// Artifact-only replay verification: parses a retained bounded JSONL document
/// emitted by [`QuarterlyAdjudicationCandidate::to_bounded_jsonl`] and confirms
/// exact terminal cardinality (7 unique proposals + 1 inert summary line) with
/// fail-closed refusal on parser or corruption faults.
///
/// # Errors
/// Returns [`QuarterlyAdjudicationRefusal::ArtifactParseFault`] or
/// [`QuarterlyAdjudicationRefusal::CapExceeded`].
pub fn verify_quarterly_jsonl_artifact(
    jsonl: &str,
    max_bytes: usize,
) -> Result<(usize, String), QuarterlyAdjudicationRefusal> {
    let cap = max_bytes.min(MAX_QUARTERLY_JSONL_BYTES);
    if jsonl.len() > cap {
        return Err(QuarterlyAdjudicationRefusal::CapExceeded {
            what: "jsonl_bytes",
            observed: jsonl.len(),
            cap,
        });
    }
    if jsonl.trim().is_empty() {
        return Err(QuarterlyAdjudicationRefusal::ArtifactParseFault {
            detail: "empty quarterly JSONL artifact".into(),
        });
    }

    let mut seen_proposals = std::collections::BTreeSet::new();
    let mut summary_hash: Option<String> = None;

    for (line_no, raw_line) in jsonl.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if !(line.starts_with('{') && line.ends_with('}')) {
            return Err(QuarterlyAdjudicationRefusal::ArtifactParseFault {
                detail: format!("line {} is not a JSON object", line_no + 1),
            });
        }
        if line.contains("\"suite\":\"addendum-horizon-quarterly\"") {
            if !line.contains("\"inert\":true") {
                return Err(QuarterlyAdjudicationRefusal::ArtifactParseFault {
                    detail: format!("line {} missing inert:true guard", line_no + 1),
                });
            }
            let prop = extract_json_str_field(line, "proposal").ok_or_else(|| {
                QuarterlyAdjudicationRefusal::ArtifactParseFault {
                    detail: format!("line {} missing proposal field", line_no + 1),
                }
            })?;
            if !seen_proposals.insert(prop.clone()) {
                return Err(QuarterlyAdjudicationRefusal::ArtifactParseFault {
                    detail: format!("duplicate proposal '{prop}' in JSONL artifact"),
                });
            }
        } else if line.contains("\"suite\":\"addendum-horizon-quarterly-summary\"") {
            if summary_hash.is_some() {
                return Err(QuarterlyAdjudicationRefusal::ArtifactParseFault {
                    detail: "duplicate quarterly summary record in JSONL artifact".into(),
                });
            }
            if !line.contains("\"broad_horizon_activated\":false")
                || !line.contains("\"scientific_authority_minted\":false")
                || !line.contains("\"budget_moved\":false")
                || !line.contains("\"closed_beads_provenance_only\":true")
            {
                return Err(QuarterlyAdjudicationRefusal::ArtifactParseFault {
                    detail: "summary record violates inert no-claim invariants".into(),
                });
            }
            let hash = extract_json_str_field(line, "adjudication_hash").ok_or_else(|| {
                QuarterlyAdjudicationRefusal::ArtifactParseFault {
                    detail: "summary record missing adjudication_hash".into(),
                }
            })?;
            if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(QuarterlyAdjudicationRefusal::ArtifactParseFault {
                    detail: "summary adjudication_hash is not 64 hex chars".into(),
                });
            }
            summary_hash = Some(hash);
        } else {
            return Err(QuarterlyAdjudicationRefusal::ArtifactParseFault {
                detail: format!("line {} has unrecognized suite tag", line_no + 1),
            });
        }
    }

    for required in HorizonProposalId::ALL {
        if !seen_proposals.contains(required.as_str()) {
            return Err(QuarterlyAdjudicationRefusal::ArtifactParseFault {
                detail: format!(
                    "JSONL artifact missing required proposal '{}'",
                    required.as_str()
                ),
            });
        }
    }
    let Some(hash) = summary_hash else {
        return Err(QuarterlyAdjudicationRefusal::ArtifactParseFault {
            detail: "JSONL artifact missing terminal summary record".into(),
        });
    };
    Ok((seen_proposals.len(), hash))
}

fn validate_entry(
    snapshot: &QuarterlySnapshot,
    entry: &QuarterlyTriggerEntry,
    field_cap: usize,
    mask: QuarterlyCheckMask,
) -> Result<(), QuarterlyAdjudicationRefusal> {
    let scope = entry.proposal.as_str();

    if mask.check_child_bead_binding {
        let expected = entry.proposal.expected_child_bead();
        if entry.child_bead_id.trim() != expected {
            return Err(QuarterlyAdjudicationRefusal::ChildBeadMismatch {
                proposal: entry.proposal,
                expected,
                observed: entry.child_bead_id.clone(),
            });
        }
    }

    if mask.check_source_population {
        check_non_empty_bounded(
            scope,
            "source_population_id",
            &entry.source_population_id,
            field_cap,
        )?;
    }

    if mask.check_validity_interval {
        if entry.observed_epoch_secs == 0
            || entry.observed_epoch_secs > entry.valid_until_epoch_secs
        {
            return Err(QuarterlyAdjudicationRefusal::MalformedValidityInterval {
                proposal: entry.proposal,
                observed_epoch_secs: entry.observed_epoch_secs,
                valid_until_epoch_secs: entry.valid_until_epoch_secs,
            });
        }
        if snapshot.snapshot_epoch_secs > entry.valid_until_epoch_secs {
            return Err(QuarterlyAdjudicationRefusal::StaleTriggerReceipt {
                proposal: entry.proposal,
                snapshot_epoch_secs: snapshot.snapshot_epoch_secs,
                valid_until_epoch_secs: entry.valid_until_epoch_secs,
            });
        }
    }

    if mask.check_threshold_and_budget {
        check_non_empty_bounded(scope, "threshold_spec", &entry.threshold_spec, field_cap)?;
        check_non_empty_bounded(scope, "budget_spec", &entry.budget_spec, field_cap)?;
        if entry.budget_ceiling_units == 0 {
            return Err(QuarterlyAdjudicationRefusal::ZeroBudgetCeiling {
                proposal: entry.proposal,
            });
        }
    }

    if mask.check_falsifier_and_fallback {
        check_non_empty_bounded(scope, "falsifier_ref", &entry.falsifier_ref, field_cap)?;
        check_non_empty_bounded(scope, "fallback_ref", &entry.fallback_ref, field_cap)?;
    }

    if mask.check_replay_root && is_zero_hash(&entry.replay_root) {
        return Err(QuarterlyAdjudicationRefusal::ZeroRoot {
            scope,
            field: "replay_root",
        });
    }

    if mask.check_no_claim {
        check_non_empty_bounded(
            scope,
            "no_claim_statement",
            &entry.no_claim_statement,
            field_cap,
        )?;
    }

    Ok(())
}

#[allow(clippy::too_many_lines)]
fn adjudicate_one_entry(
    snapshot: &QuarterlySnapshot,
    entry: &QuarterlyTriggerEntry,
    mask: QuarterlyCheckMask,
) -> Result<(QuarterlyDisposition, String, String), QuarterlyAdjudicationRefusal> {
    let p = entry.proposal;

    let (base_disposition, digest, reason) = match &entry.payload {
        TriggerReceiptPayload::Trigger11(r) => {
            if mask.check_payload_invariants {
                if r.proposal != "11" || r.receipt_hash.trim().is_empty() {
                    return Err(QuarterlyAdjudicationRefusal::PayloadInvariantViolation {
                        proposal: p,
                        detail: "Trigger 11 receipt proposal tag or hash is invalid".into(),
                    });
                }
                if r.disposition == MetrologyDisposition::Activate
                    && (r.verdict != Trigger11Verdict::Activate
                        || !r.uncertainty_ratio.is_finite()
                        || r.uncertainty_ratio >= MAX_UNCERTAINTY_RATIO
                        || r.point_sensor_fallback_retained)
                {
                    return Err(QuarterlyAdjudicationRefusal::PayloadInvariantViolation {
                        proposal: p,
                        detail: "Trigger 11 Activate receipt violates uncertainty ratio < 1.0 or fallback invariant".into(),
                    });
                }
            }
            let d = match r.disposition {
                MetrologyDisposition::Activate => QuarterlyDisposition::Activate,
                MetrologyDisposition::Defer => QuarterlyDisposition::Defer,
                MetrologyDisposition::NoData => QuarterlyDisposition::NoData,
            };
            (d, r.receipt_hash.clone(), r.reason.clone())
        }
        TriggerReceiptPayload::TriggerC(r) => {
            if mask.check_operator_mode_consistency {
                if let Some(m) = r.operator_mode {
                    if m != snapshot.governed_operator_mode {
                        return Err(QuarterlyAdjudicationRefusal::ConflictingOperatorMode {
                            proposal: p,
                            snapshot_mode: snapshot.governed_operator_mode,
                            trigger_mode: m,
                        });
                    }
                }
                if snapshot.governed_operator_mode == OperatorMode::HumanDriven
                    && r.disposition == VoiTriggerDisposition::Activate
                {
                    return Err(QuarterlyAdjudicationRefusal::PayloadInvariantViolation {
                        proposal: p,
                        detail: "Rule 4 forbids Trigger C activation under HumanDriven mode".into(),
                    });
                }
            }
            if mask.check_payload_invariants {
                if r.proposal != "C"
                    || is_zero_hash(&r.receipt_hash)
                    || r.voi_scientific_authority_claimed
                    || r.no_claim.trim().is_empty()
                {
                    return Err(QuarterlyAdjudicationRefusal::PayloadInvariantViolation {
                        proposal: p,
                        detail: "Trigger C receipt violates hash or no-claim invariant".into(),
                    });
                }
                if r.disposition == VoiTriggerDisposition::Activate
                    && (r.verdict != TriggerCVerdict::Activate
                        || r.live_inventory_count == 0
                        || r.live_sweep_count == 0
                        || r.total_admitted_sweep_capacity == 0)
                {
                    return Err(QuarterlyAdjudicationRefusal::PayloadInvariantViolation {
                        proposal: p,
                        detail: "Trigger C Activate receipt lacks live inventory or positive sweep capacity".into(),
                    });
                }
            }
            let d = match r.disposition {
                VoiTriggerDisposition::Activate => QuarterlyDisposition::Activate,
                VoiTriggerDisposition::Defer => QuarterlyDisposition::Defer,
                VoiTriggerDisposition::NoData => QuarterlyDisposition::NoData,
            };
            (d, r.receipt_hash.to_hex(), r.reason.clone())
        }
        TriggerReceiptPayload::TriggerA(r) => {
            if mask.check_payload_invariants {
                if r.proposal != "A"
                    || is_zero_hash(&r.receipt_hash)
                    || !r.estimated_coarse_views_preserved
                    || !r.closed_beachhead_history_preserved
                    || r.validates_non_rb_or_out_of_range_queries
                    || r.no_claim.trim().is_empty()
                {
                    return Err(QuarterlyAdjudicationRefusal::PayloadInvariantViolation {
                        proposal: p,
                        detail:
                            "Trigger A receipt violates coarse-view/beachhead/no-claim invariant"
                                .into(),
                    });
                }
                if r.disposition == RbCoverageDisposition::Activate {
                    let Some(cov) = r.coverage else {
                        return Err(QuarterlyAdjudicationRefusal::PayloadInvariantViolation {
                            proposal: p,
                            detail: "Trigger A Activate receipt missing ExactRbCoverageSummary"
                                .into(),
                        });
                    };
                    if r.verdict != TriggerAVerdict::ActivateCertification
                        || !cov.meets_exact_twenty_percent_gate
                        || cov.leak_alarm_count != 0
                        || cov.denominator == 0
                        || u128::from(cov.served_certified_numerator) * 5
                            < u128::from(cov.denominator)
                    {
                        return Err(QuarterlyAdjudicationRefusal::PayloadInvariantViolation {
                            proposal: p,
                            detail: "Trigger A Activate receipt fails exact integer 20% or zero-leak gate".into(),
                        });
                    }
                }
            }
            let d = match r.disposition {
                RbCoverageDisposition::Activate => QuarterlyDisposition::Activate,
                RbCoverageDisposition::ParkCertification => QuarterlyDisposition::ParkCertification,
                RbCoverageDisposition::NoData => QuarterlyDisposition::NoData,
            };
            (d, r.receipt_hash.to_hex(), r.reason.clone())
        }
        TriggerReceiptPayload::Trigger4(disp) => match disp {
            PopulationDisposition::NoData { reason } => {
                let dig = hash_bytes(format!("trigger4:nodata:{reason}").as_bytes()).to_hex();
                (QuarterlyDisposition::NoData, dig, reason.clone())
            }
            PopulationDisposition::InstrumentOnly { verdicts } => {
                let dig =
                    hash_bytes(format!("trigger4:instrument:{:?}", verdicts).as_bytes()).to_hex();
                (
                    QuarterlyDisposition::InstrumentOnly,
                    dig,
                    format!(
                        "splitting demand gate remains InstrumentOnly ({} workloads)",
                        verdicts.len()
                    ),
                )
            }
            PopulationDisposition::Activate { verdicts } => {
                if mask.check_payload_invariants
                    && (verdicts.is_empty()
                        || !verdicts
                            .iter()
                            .any(|(_, v)| *v == SplittingVerdict::Activate))
                {
                    return Err(QuarterlyAdjudicationRefusal::PayloadInvariantViolation {
                        proposal: p,
                        detail: "Trigger 4 Activate disposition has no activating paying workload"
                            .into(),
                    });
                }
                let dig =
                    hash_bytes(format!("trigger4:activate:{:?}", verdicts).as_bytes()).to_hex();
                (
                    QuarterlyDisposition::Activate,
                    dig,
                    format!(
                        "paying coupled-transient workloads satisfied >=20% dominant splitting gate ({} workloads)",
                        verdicts.len()
                    ),
                )
            }
        },
        TriggerReceiptPayload::Trigger13b(r) => {
            if mask.check_payload_invariants {
                if r.proposal != "13b" || r.receipt_hash.trim().is_empty() {
                    return Err(QuarterlyAdjudicationRefusal::PayloadInvariantViolation {
                        proposal: p,
                        detail: "Trigger 13b receipt proposal tag or hash is invalid".into(),
                    });
                }
                if r.disposition == SymmetryDisposition::Activate
                    && (r.verdict != Trigger13bVerdict::ActivateIsotypicSolver
                        || r.total_count == 0
                        || !r.prevalence.is_finite()
                        || r.prevalence < SYMMETRY_PREVALENCE_MIN)
                {
                    return Err(QuarterlyAdjudicationRefusal::PayloadInvariantViolation {
                        proposal: p,
                        detail: "Trigger 13b Activate receipt fails >=15% prevalence gate".into(),
                    });
                }
            }
            let d = match r.disposition {
                SymmetryDisposition::Activate => QuarterlyDisposition::Activate,
                SymmetryDisposition::DetectionOnly => QuarterlyDisposition::DetectionOnly,
                SymmetryDisposition::NoData => QuarterlyDisposition::NoData,
            };
            (d, r.receipt_hash.clone(), r.reason.clone())
        }
        TriggerReceiptPayload::TriggerB(r) => {
            if mask.check_operator_mode_consistency {
                if r.operator_mode != snapshot.governed_operator_mode {
                    return Err(QuarterlyAdjudicationRefusal::ConflictingOperatorMode {
                        proposal: p,
                        snapshot_mode: snapshot.governed_operator_mode,
                        trigger_mode: r.operator_mode,
                    });
                }
                if snapshot.governed_operator_mode == OperatorMode::HumanDriven
                    && r.disposition == ExplanationDisposition::Activate
                {
                    return Err(QuarterlyAdjudicationRefusal::PayloadInvariantViolation {
                        proposal: p,
                        detail: "Rule 4 forbids Trigger B activation under HumanDriven mode".into(),
                    });
                }
            }
            if mask.check_payload_invariants {
                if r.proposal != "B" || r.receipt_hash.trim().is_empty() {
                    return Err(QuarterlyAdjudicationRefusal::PayloadInvariantViolation {
                        proposal: p,
                        detail: "Trigger B receipt proposal tag or hash is invalid".into(),
                    });
                }
                if r.disposition == ExplanationDisposition::Activate
                    && (r.verdict != TriggerBVerdict::Activate
                        || !r.failure_rate.is_finite()
                        || r.failure_rate > MAX_RECONCILIATION_FAILURE_RATE)
                {
                    return Err(QuarterlyAdjudicationRefusal::PayloadInvariantViolation {
                        proposal: p,
                        detail: "Trigger B Activate receipt exceeds 10% failure-rate ceiling"
                            .into(),
                    });
                }
            }
            let d = match r.disposition {
                ExplanationDisposition::Activate => QuarterlyDisposition::Activate,
                ExplanationDisposition::Rule4Defer | ExplanationDisposition::Defer => {
                    QuarterlyDisposition::Defer
                }
                ExplanationDisposition::NoData => QuarterlyDisposition::NoData,
            };
            (d, r.receipt_hash.clone(), r.reason.clone())
        }
        TriggerReceiptPayload::TriggerD(r) => {
            if mask.check_operator_mode_consistency {
                if r.operator_mode != snapshot.governed_operator_mode {
                    return Err(QuarterlyAdjudicationRefusal::ConflictingOperatorMode {
                        proposal: p,
                        snapshot_mode: snapshot.governed_operator_mode,
                        trigger_mode: r.operator_mode,
                    });
                }
                if snapshot.governed_operator_mode == OperatorMode::HumanDriven
                    && r.disposition == GoodhartDisposition::Activate
                {
                    return Err(QuarterlyAdjudicationRefusal::PayloadInvariantViolation {
                        proposal: p,
                        detail: "Rule 4 forbids Trigger D activation under HumanDriven mode".into(),
                    });
                }
            }
            if mask.check_payload_invariants {
                if r.proposal != "D" || r.receipt_hash.trim().is_empty() {
                    return Err(QuarterlyAdjudicationRefusal::PayloadInvariantViolation {
                        proposal: p,
                        detail: "Trigger D receipt proposal tag or hash is invalid".into(),
                    });
                }
                if r.disposition == GoodhartDisposition::Activate
                    && r.verdict != TriggerDVerdict::Activate
                {
                    return Err(QuarterlyAdjudicationRefusal::PayloadInvariantViolation {
                        proposal: p,
                        detail: "Trigger D Activate disposition conflicts with verdict".into(),
                    });
                }
            }
            let d = match (r.disposition, r.verdict) {
                (GoodhartDisposition::Activate, _) => QuarterlyDisposition::Activate,
                (GoodhartDisposition::Defer, TriggerDVerdict::IndistinguishableDefer) => {
                    QuarterlyDisposition::ReturnBudget
                }
                (GoodhartDisposition::Rule4Defer | GoodhartDisposition::Defer, _) => {
                    QuarterlyDisposition::Defer
                }
                (GoodhartDisposition::NoData, _) => QuarterlyDisposition::NoData,
            };
            (d, r.receipt_hash.clone(), r.reason.clone())
        }
    };

    if entry.kill_criterion_tripped {
        if mask.check_payload_invariants && base_disposition == QuarterlyDisposition::Activate {
            return Err(QuarterlyAdjudicationRefusal::PayloadInvariantViolation {
                proposal: p,
                detail:
                    "entry cannot simultaneously carry Activate and kill_criterion_tripped=true"
                        .into(),
            });
        }
        return Ok((
            QuarterlyDisposition::Kill,
            digest,
            format!("kill criterion tripped: {reason}"),
        ));
    }

    Ok((base_disposition, digest, reason))
}

/// Construct today's honest baseline quarterly snapshot (all empirical gates
/// `NoData` and Rule-4 gates `Defer` under `OperatorMode::HumanDriven`).
#[must_use]
pub fn current_honest_quarterly_snapshot(
    quarter_id: &str,
    snapshot_epoch_secs: u64,
) -> QuarterlySnapshot {
    use crate::horizon_explanation::mint_trigger_b_receipt;
    use crate::horizon_goodhart::mint_trigger_d_receipt;
    use crate::horizon_metrology::mint_trigger_11_receipt;
    use crate::horizon_rb_coverage::mint_trigger_a_receipt;
    use crate::horizon_splitting::current_receipt as current_trigger_4_receipt;
    use crate::horizon_symmetry::mint_trigger_13b_receipt;
    use crate::horizon_voi::mint_trigger_c_receipt;

    let valid_until = snapshot_epoch_secs.saturating_add(90 * 86_400);
    let root =
        |tag: &str| hash_bytes(format!("org.frankensim.horizon.baseline.{tag}.v1").as_bytes());

    let entries = vec![
        QuarterlyTriggerEntry {
            proposal: HorizonProposalId::Proposal11,
            child_bead_id: HorizonProposalId::Proposal11.expected_child_bead().into(),
            source_population_id: "pop-metrology-none-2026".into(),
            observed_epoch_secs: snapshot_epoch_secs,
            valid_until_epoch_secs: valid_until,
            threshold_spec: "u_reg / delta_geom < 1.0 under authorized non-synthetic metrology agreement".into(),
            budget_spec: "horizon-11-quarterly-probe-budget".into(),
            budget_ceiling_units: 1_000,
            falsifier_ref: "independent-point-sensor-assimilation-baseline".into(),
            fallback_ref: "point-sensor-assimilation-active".into(),
            replay_root: root("11"),
            no_claim_statement: "No reality-chart scientific authority claimed while NoData".into(),
            kill_criterion_tripped: false,
            payload: TriggerReceiptPayload::Trigger11(mint_trigger_11_receipt(None)),
        },
        QuarterlyTriggerEntry {
            proposal: HorizonProposalId::ProposalC,
            child_bead_id: HorizonProposalId::ProposalC.expected_child_bead().into(),
            source_population_id: "pop-voi-human-driven-2026".into(),
            observed_epoch_secs: snapshot_epoch_secs,
            valid_until_epoch_secs: valid_until,
            threshold_spec: "live Proposal 3 inventory + live Proposal 9/2 cheap sweeps + governed AgentOperator".into(),
            budget_spec: "horizon-c-voi-support-budget".into(),
            budget_ceiling_units: 1_000,
            falsifier_ref: "agent-chosen-vs-voi-matched-cost-study".into(),
            fallback_ref: "estimated-decision-support-deferred-rule4".into(),
            replay_root: root("C"),
            no_claim_statement: "VoI recommendations remain estimated decision support only".into(),
            kill_criterion_tripped: false,
            payload: TriggerReceiptPayload::TriggerC(mint_trigger_c_receipt(None)),
        },
        QuarterlyTriggerEntry {
            proposal: HorizonProposalId::ProposalA,
            child_bead_id: HorizonProposalId::ProposalA.expected_child_bead().into(),
            source_population_id: "pop-wedge-rb-none-2026".into(),
            observed_epoch_secs: snapshot_epoch_secs,
            valid_until_epoch_secs: valid_until,
            threshold_spec: "exact served_certified * 5 >= declared_denominator && leak_alarm_count == 0".into(),
            budget_spec: "horizon-a-rb-certification-budget".into(),
            budget_ceiling_units: 1_000,
            falsifier_ref: "all-level-ladder-leak-alarm-and-independent-rb-bounds".into(),
            fallback_ref: "park-certification-preserve-estimated-coarse-views".into(),
            replay_root: root("A"),
            no_claim_statement: "RB coverage never validates non-RB or out-of-range queries".into(),
            kill_criterion_tripped: false,
            payload: TriggerReceiptPayload::TriggerA(mint_trigger_a_receipt(None)),
        },
        QuarterlyTriggerEntry {
            proposal: HorizonProposalId::Proposal4,
            child_bead_id: HorizonProposalId::Proposal4.expected_child_bead().into(),
            source_population_id: "pop-paying-transient-none-2026".into(),
            observed_epoch_secs: snapshot_epoch_secs,
            valid_until_epoch_secs: valid_until,
            threshold_spec: "paying workload splitting share >= 20% and strictly dominant under stable coupling".into(),
            budget_spec: "horizon-4-spacetime-controller-budget".into(),
            budget_ceiling_units: 1_000,
            falsifier_ref: "complete-4-term-error-budget-audit".into(),
            fallback_ref: "off-instrumented-only".into(),
            replay_root: root("4"),
            no_claim_statement: "Controller stays off until bound paying coupled-transient budgets fire".into(),
            kill_criterion_tripped: false,
            payload: TriggerReceiptPayload::Trigger4(current_trigger_4_receipt()),
        },
        QuarterlyTriggerEntry {
            proposal: HorizonProposalId::Proposal13b,
            child_bead_id: HorizonProposalId::Proposal13b.expected_child_bead().into(),
            source_population_id: "pop-symmetry-census-none-2026".into(),
            observed_epoch_secs: snapshot_epoch_secs,
            valid_until_epoch_secs: valid_until,
            threshold_spec: "qualifying exact/certified-approximate symmetry prevalence >= 15% with full-solve falsifier".into(),
            budget_spec: "horizon-13b-isotypic-solver-budget".into(),
            budget_ceiling_units: 1_000,
            falsifier_ref: "independent-unreduced-full-solve-oracle".into(),
            fallback_ref: "detection-only".into(),
            replay_root: root("13b"),
            no_claim_statement: "Isotypic solver remains unpromoted until real workload census reaches 15%".into(),
            kill_criterion_tripped: false,
            payload: TriggerReceiptPayload::Trigger13b(mint_trigger_13b_receipt(None)),
        },
        QuarterlyTriggerEntry {
            proposal: HorizonProposalId::ProposalB,
            child_bead_id: HorizonProposalId::ProposalB.expected_child_bead().into(),
            source_population_id: "pop-explanation-human-driven-2026".into(),
            observed_epoch_secs: snapshot_epoch_secs,
            valid_until_epoch_secs: valid_until,
            threshold_spec: "governed AgentOperator + reconciliation failure rate <= 10% + zero narrative over refusal".into(),
            budget_spec: "horizon-b-explanation-budget".into(),
            budget_ceiling_units: 1_000,
            falsifier_ref: "channel-sum-reconciliation-honesty-gate".into(),
            fallback_ref: "rule4-deferred-human-driven".into(),
            replay_root: root("B"),
            no_claim_statement: "Rule 4 defers explanation synthesis while primary vertical is human-driven".into(),
            kill_criterion_tripped: false,
            payload: TriggerReceiptPayload::TriggerB(mint_trigger_b_receipt(
                OperatorMode::HumanDriven,
                None,
            )),
        },
        QuarterlyTriggerEntry {
            proposal: HorizonProposalId::ProposalD,
            child_bead_id: HorizonProposalId::ProposalD.expected_child_bead().into(),
            source_population_id: "pop-goodhart-human-driven-2026".into(),
            observed_epoch_secs: snapshot_epoch_secs,
            valid_until_epoch_secs: valid_until,
            threshold_spec: "governed AgentOperator + 4 available escalation steps + p <= 0.05 endpoint catch advantage".into(),
            budget_spec: "horizon-d-goodhart-budget".into(),
            budget_ceiling_units: 1_000,
            falsifier_ref: "preregistered-endpoint-vs-random-baseline-study".into(),
            fallback_ref: "rule4-deferred-or-return-budget-to-general-falsification".into(),
            replay_root: root("D"),
            no_claim_statement: "Rule 4 defers Goodhart endpoint guard while primary vertical is human-driven".into(),
            kill_criterion_tripped: false,
            payload: TriggerReceiptPayload::TriggerD(mint_trigger_d_receipt(
                OperatorMode::HumanDriven,
                None,
            )),
        },
    ];

    QuarterlySnapshot {
        quarter_id: quarter_id.into(),
        snapshot_epoch_secs,
        snapshot_root: root("quarterly-snapshot"),
        governed_operator_mode: OperatorMode::HumanDriven,
        operator_mode_valid_until_epoch_secs: valid_until,
        operator_transition_governed: false,
        entries,
    }
}

fn check_non_empty_bounded(
    scope: &'static str,
    field: &'static str,
    value: &str,
    cap: usize,
) -> Result<(), QuarterlyAdjudicationRefusal> {
    if value.trim().is_empty() {
        return Err(QuarterlyAdjudicationRefusal::EmptyField { scope, field });
    }
    if value.len() > cap {
        return Err(QuarterlyAdjudicationRefusal::FieldTooLong {
            scope,
            field,
            observed: value.len(),
            cap,
        });
    }
    Ok(())
}

fn is_zero_hash(h: &ContentHash) -> bool {
    h.as_bytes().iter().all(|&b| b == 0)
}

const fn operator_mode_tag(mode: OperatorMode) -> u8 {
    match mode {
        OperatorMode::HumanDriven => 0,
        OperatorMode::AgentOperator => 1,
    }
}

fn append_len_prefixed(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(bytes);
}

fn extract_json_str_field(line: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\":\"");
    let start = line.find(&needle)? + needle.len();
    let rest = &line[start..];
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => {
                let esc = chars.next()?;
                out.push(esc);
            }
            '"' => return Some(out),
            other => out.push(other),
        }
    }
    None
}
