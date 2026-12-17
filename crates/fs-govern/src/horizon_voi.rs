//! Horizon trigger C (bead `frankensim-epic-addendum-xpck.5.2`): the
//! uncertainty-inventory, cheap-sweep, and Rule-4 operator-mode readiness gate
//! for Proposal C ("Value-of-information queries", [`crate::proposals`]).
//!
//! Proposal C activates ONLY from separate retained production receipts
//! demonstrating all three prerequisites simultaneously:
//! 1. A complete, fresh, non-synthetic Proposal-3 uncertainty inventory covering
//!    the primary vertical.
//! 2. An admitted, live, replay-verified Proposal-9/2 cheap-sweep capability
//!    with positive measured sweep capacity and fresh validity window.
//! 3. A governed [`OperatorModeTransitionReceipt`] recording an authentic
//!    [`OperatorMode::AgentOperator`] posture (applying Governance Rule 4: a
//!    human-driven first vertical remains circularity-discounted and deferred
//!    until a governed transition is recorded).
//!
//! VoI recommendations remain **estimated decision support only** and never
//! mint scientific authority.

use crate::horizon_explanation::OperatorMode;
use fs_blake3::{ContentHash, hash_domain};
use std::collections::BTreeSet;

/// Schema version for Trigger C identity and receipt hashing.
pub const TRIGGER_C_SCHEMA_VERSION: u32 = 1;

/// Domain tag for Trigger C activation receipts.
pub const TRIGGER_C_RECEIPT_DOMAIN: &str = "frankensim.fs-govern.horizon-trigger-c.receipt.v1";

/// Maximum uncertainty-inventory entries admitted in one Trigger C evaluation.
pub const MAX_TRIGGER_C_INVENTORY_ENTRIES: usize = 512;

/// Maximum cheap-sweep capability receipts admitted in one Trigger C evaluation.
pub const MAX_TRIGGER_C_SWEEP_RECEIPTS: usize = 256;

/// Maximum operator-mode receipts admitted in one Trigger C evaluation.
pub const MAX_TRIGGER_C_OPERATOR_RECEIPTS: usize = 64;

/// Maximum diagnostic reason byte length emitted on receipts.
pub const MAX_TRIGGER_C_REASON_BYTES: usize = 512;

/// Explicit no-claim statement attached to every Trigger C receipt.
pub const TRIGGER_C_VOI_NO_CLAIM: &str =
    "VoI recommendations remain estimated decision support and never create scientific authority.";

fn push_field(out: &mut Vec<u8>, tag: u8, bytes: &[u8]) {
    out.push(tag);
    out.extend_from_slice(
        &u64::try_from(bytes.len())
            .expect("bounded Trigger C field length fits u64")
            .to_le_bytes(),
    );
    out.extend_from_slice(bytes);
}

fn is_zero_hash(hash: &ContentHash) -> bool {
    hash.as_bytes().iter().all(|&b| b == 0)
}

fn bound_reason(mut s: String) -> String {
    if s.len() <= MAX_TRIGGER_C_REASON_BYTES {
        return s;
    }
    let mut end = MAX_TRIGGER_C_REASON_BYTES;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s.truncate(end);
    s
}

/// Lifecycle posture of a retained capability receipt.
///
/// Closed code alone is NEVER equivalent to a live production capability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CapabilityLiveness {
    /// Production capability is live and exercised in retained runs.
    LiveProduction,
    /// Implementation bead is closed in source, but no live production capability receipt exists.
    ClosedCodeOnly,
    /// Capability is retired or revoked.
    Retired,
}

impl CapabilityLiveness {
    const fn tag(self) -> u8 {
        match self {
            Self::LiveProduction => 1,
            Self::ClosedCodeOnly => 2,
            Self::Retired => 3,
        }
    }
}

/// One retained Proposal-3 uncertainty-inventory entry for the primary vertical.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UncertaintyInventoryEntry {
    /// Unique identifier of the uncertainty component or QoI term.
    pub entry_id: String,
    /// Primary vertical identifier this inventory entry binds.
    pub vertical_id: String,
    /// Content-addressed root of the retained production inventory artifact.
    pub artifact_root: ContentHash,
    /// Lifecycle posture of this inventory entry.
    pub liveness: CapabilityLiveness,
    /// True if all required uncertainty terms (numerical, statistical, model-form) are populated.
    pub complete: bool,
    /// True if this entry was produced from a synthetic stub rather than production evidence.
    pub is_synthetic: bool,
    /// Inclusive UNIX epoch seconds at which the receipt expires (`observed_epoch_secs <= valid_until_epoch_secs` is fresh).
    pub valid_until_epoch_secs: u64,
}

/// Retained Proposal-9/2 cheap-sweep capability receipt with measured budgets and replay proof.
#[derive(Debug, Clone, PartialEq)]
pub struct CheapSweepCapabilityReceipt {
    /// Unique identifier of the cheap-sweep capability receipt.
    pub receipt_id: String,
    /// Primary vertical identifier this sweep capability serves.
    pub vertical_id: String,
    /// Content-addressed root of the retained sweep benchmark/budget artifact.
    pub artifact_root: ContentHash,
    /// Lifecycle posture of the cheap-sweep capability.
    pub liveness: CapabilityLiveness,
    /// Measured cheap-sweep evaluations admissible per decision budget window (must be > 0).
    pub measured_sweep_capacity: u64,
    /// Measured wall-time cost per sweep in seconds (must be finite and > 0).
    pub measured_wall_secs_per_sweep: f64,
    /// True if deterministic replay of the sweep capability passed independently.
    pub replay_verified: bool,
    /// True if this receipt is synthetic rather than measured production capability.
    pub is_synthetic: bool,
    /// Inclusive UNIX epoch seconds at which this capability receipt expires.
    pub valid_until_epoch_secs: u64,
}

/// Governed operator-mode attestation for Rule-4 circularity adjudication.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OperatorModeReceipt {
    /// Unique identifier of this operator-mode attestation.
    pub receipt_id: String,
    /// Primary vertical identifier covered by this governance record.
    pub vertical_id: String,
    /// Declared operator mode.
    pub mode: OperatorMode,
    /// Content-addressed governance transition/attestation artifact root.
    pub governance_artifact_root: ContentHash,
    /// True if a governed transition from human-driven to agent-operator was explicitly recorded.
    pub governed_transition_recorded: bool,
    /// Inclusive UNIX epoch seconds at which this governance attestation expires.
    pub valid_until_epoch_secs: u64,
}

/// Three-way join input premises for Proposal C activation.
#[derive(Debug, Clone, PartialEq)]
pub struct ProposalCPremises {
    /// Primary vertical being adjudicated (non-empty).
    pub primary_vertical: String,
    /// Evaluation timestamp in UNIX epoch seconds.
    pub observed_epoch_secs: u64,
    /// Retained Proposal-3 uncertainty-inventory receipts (order-independent).
    pub uncertainty_inventory: Vec<UncertaintyInventoryEntry>,
    /// Retained Proposal-9/2 cheap-sweep capability receipts (order-independent).
    pub cheap_sweep_receipts: Vec<CheapSweepCapabilityReceipt>,
    /// Governed operator-mode receipts (order-independent).
    pub operator_mode_receipts: Vec<OperatorModeReceipt>,
}

/// Typed refusals for malformed, corrupt, over-cap, or cancelled Trigger C inputs.
#[derive(Debug, Clone, PartialEq)]
pub enum TriggerCRefusal {
    /// Empty required identifier field.
    EmptyField {
        /// Name of the empty field.
        what: &'static str,
    },
    /// Input collection exceeded its bounded admission cap.
    CapExceeded {
        /// Collection name.
        what: &'static str,
        /// Observed length.
        observed: usize,
        /// Maximum admitted length.
        cap: usize,
    },
    /// Content-addressed root is all zeros (corrupt/missing root).
    CorruptRoot {
        /// Kind of receipt carrying the zero root.
        what: &'static str,
        /// Identifier of the offending receipt.
        id: String,
    },
    /// Duplicate receipt identifier within one premise set.
    DuplicateReceipt {
        /// Kind of receipt.
        what: &'static str,
        /// Duplicated identifier.
        id: String,
    },
    /// Receipt targets a different vertical than `primary_vertical`.
    VerticalMismatch {
        /// Kind of receipt.
        what: &'static str,
        /// Identifier of the offending receipt.
        id: String,
        /// Expected primary vertical.
        expected: String,
        /// Observed vertical.
        observed: String,
    },
    /// Synthetic data cannot satisfy a live production readiness gate.
    SyntheticEvidenceForbidden {
        /// Kind of receipt.
        what: &'static str,
        /// Identifier of the offending receipt.
        id: String,
    },
    /// Non-finite or non-positive measured sweep wall time.
    InvalidSweepWallTime {
        /// Receipt identifier.
        id: String,
        /// Observed wall time.
        wall_secs: f64,
    },
    /// Multiple operator-mode receipts disagree on the active operator mode.
    MixedOperatorModes {
        /// Primary vertical where conflict occurred.
        vertical: String,
    },
    /// Agent-operator mode claimed without a governed transition record (invented state).
    UngovernedOperatorTransition {
        /// Receipt identifier.
        id: String,
    },
    /// Evaluation cancelled cooperatively before completion.
    Cancelled,
}

/// Typed Trigger C adjudication verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TriggerCVerdict {
    /// All three prerequisites are live, fresh, replay-verified, and governed AgentOperator: activate Proposal C.
    Activate,
    /// Rule 4 circularity discount: human-driven primary vertical defers VoI activation.
    Rule4HumanDrivenDefer,
    /// Prerequisites exist in record, but at least one is closed-code-only, incomplete, stale, unverified, or zero-capacity.
    DeferPrerequisiteUnmet,
    /// One or more required prerequisite receipt streams are completely absent.
    NoData,
}

/// Overall disposition of Trigger C.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiTriggerDisposition {
    /// Proposal C activated for estimated decision support.
    Activate,
    /// Proposal C deferred (Rule 4 circularity discount or unmet prerequisite).
    Defer,
    /// Required evidence absent or evaluation refused/cancelled.
    NoData,
}

/// Immutable, canonical, order-invariant receipt of a Trigger C evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TriggerCReceipt {
    /// Schema version of this receipt.
    pub schema_version: u32,
    /// Proposal label (`"C"`).
    pub proposal: &'static str,
    /// Overall disposition (`Activate`, `Defer`, or `NoData`).
    pub disposition: VoiTriggerDisposition,
    /// Granular verdict explaining why the disposition was reached.
    pub verdict: TriggerCVerdict,
    /// Governed operator mode if uniquely attested; `None` if absent or conflicting.
    pub operator_mode: Option<OperatorMode>,
    /// True whenever Governance Rule 4's human-driven circularity discount forced deferral.
    pub circularity_discount_applied: bool,
    /// Count of fresh, complete, live uncertainty-inventory receipts admitted.
    pub live_inventory_count: usize,
    /// Count of fresh, live, replay-verified, positive-capacity cheap-sweep receipts admitted.
    pub live_sweep_count: usize,
    /// Aggregate measured sweep capacity across admitted live cheap-sweep receipts.
    pub total_admitted_sweep_capacity: u64,
    /// Always `false`: VoI recommendations never mint scientific authority.
    pub voi_scientific_authority_claimed: bool,
    /// Explicit no-claim boundary.
    pub no_claim: &'static str,
    /// Canonical domain-separated BLAKE3 receipt identity (order-invariant).
    pub receipt_hash: ContentHash,
    /// Bounded deterministic explanation string.
    pub reason: String,
}

/// Detailed validated join summary used internally for canonical hashing and verdict selection.
struct ValidatedJoin {
    operator_mode: Option<OperatorMode>,
    live_inventory_count: usize,
    live_sweep_count: usize,
    total_admitted_sweep_capacity: u64,
    has_any_inventory: bool,
    has_any_sweep: bool,
    has_any_operator: bool,
    inventory_unmet_reason: Option<&'static str>,
    sweep_unmet_reason: Option<&'static str>,
    canonical_input_bytes: Vec<u8>,
}

#[allow(clippy::too_many_lines)]
fn validate_and_join<F>(
    premises: &ProposalCPremises,
    keep_going: &mut F,
) -> Result<ValidatedJoin, TriggerCRefusal>
where
    F: FnMut() -> bool,
{
    if !keep_going() {
        return Err(TriggerCRefusal::Cancelled);
    }
    let vertical = premises.primary_vertical.trim();
    if vertical.is_empty() {
        return Err(TriggerCRefusal::EmptyField {
            what: "primary_vertical",
        });
    }
    if premises.uncertainty_inventory.len() > MAX_TRIGGER_C_INVENTORY_ENTRIES {
        return Err(TriggerCRefusal::CapExceeded {
            what: "uncertainty_inventory",
            observed: premises.uncertainty_inventory.len(),
            cap: MAX_TRIGGER_C_INVENTORY_ENTRIES,
        });
    }
    if premises.cheap_sweep_receipts.len() > MAX_TRIGGER_C_SWEEP_RECEIPTS {
        return Err(TriggerCRefusal::CapExceeded {
            what: "cheap_sweep_receipts",
            observed: premises.cheap_sweep_receipts.len(),
            cap: MAX_TRIGGER_C_SWEEP_RECEIPTS,
        });
    }
    if premises.operator_mode_receipts.len() > MAX_TRIGGER_C_OPERATOR_RECEIPTS {
        return Err(TriggerCRefusal::CapExceeded {
            what: "operator_mode_receipts",
            observed: premises.operator_mode_receipts.len(),
            cap: MAX_TRIGGER_C_OPERATOR_RECEIPTS,
        });
    }

    // Canonical order-independent sorting by receipt identifier after uniqueness validation.
    let mut inv_indices: Vec<usize> = (0..premises.uncertainty_inventory.len()).collect();
    inv_indices.sort_by(|&a, &b| {
        premises.uncertainty_inventory[a]
            .entry_id
            .cmp(&premises.uncertainty_inventory[b].entry_id)
    });
    let mut seen_inv = BTreeSet::new();
    let mut live_inventory_count = 0usize;
    let mut inventory_unmet_reason: Option<&'static str> = None;

    let mut canonical = Vec::new();
    push_field(&mut canonical, 0, &TRIGGER_C_SCHEMA_VERSION.to_le_bytes());
    push_field(&mut canonical, 1, vertical.as_bytes());
    push_field(
        &mut canonical,
        2,
        &premises.observed_epoch_secs.to_le_bytes(),
    );

    for idx in inv_indices {
        if !keep_going() {
            return Err(TriggerCRefusal::Cancelled);
        }
        let e = &premises.uncertainty_inventory[idx];
        let id = e.entry_id.trim();
        if id.is_empty() {
            return Err(TriggerCRefusal::EmptyField {
                what: "uncertainty_inventory.entry_id",
            });
        }
        if !seen_inv.insert(id.to_owned()) {
            return Err(TriggerCRefusal::DuplicateReceipt {
                what: "uncertainty_inventory",
                id: id.to_owned(),
            });
        }
        if e.vertical_id.trim() != vertical {
            return Err(TriggerCRefusal::VerticalMismatch {
                what: "uncertainty_inventory",
                id: id.to_owned(),
                expected: vertical.to_owned(),
                observed: e.vertical_id.clone(),
            });
        }
        if is_zero_hash(&e.artifact_root) {
            return Err(TriggerCRefusal::CorruptRoot {
                what: "uncertainty_inventory",
                id: id.to_owned(),
            });
        }
        if e.is_synthetic {
            return Err(TriggerCRefusal::SyntheticEvidenceForbidden {
                what: "uncertainty_inventory",
                id: id.to_owned(),
            });
        }
        let fresh = premises.observed_epoch_secs <= e.valid_until_epoch_secs;
        let live = e.liveness == CapabilityLiveness::LiveProduction;
        if live && e.complete && fresh {
            live_inventory_count += 1;
        } else if inventory_unmet_reason.is_none() {
            inventory_unmet_reason = Some(if !live {
                "uncertainty inventory is not live in production (closed code or retired)"
            } else if !e.complete {
                "uncertainty inventory is incomplete"
            } else {
                "uncertainty inventory receipt is expired/stale"
            });
        }
        push_field(&mut canonical, 10, id.as_bytes());
        push_field(&mut canonical, 11, e.artifact_root.as_bytes());
        push_field(
            &mut canonical,
            12,
            &[e.liveness.tag(), u8::from(e.complete)],
        );
        push_field(&mut canonical, 13, &e.valid_until_epoch_secs.to_le_bytes());
    }

    let mut sweep_indices: Vec<usize> = (0..premises.cheap_sweep_receipts.len()).collect();
    sweep_indices.sort_by(|&a, &b| {
        premises.cheap_sweep_receipts[a]
            .receipt_id
            .cmp(&premises.cheap_sweep_receipts[b].receipt_id)
    });
    let mut seen_sweep = BTreeSet::new();
    let mut live_sweep_count = 0usize;
    let mut total_admitted_sweep_capacity = 0u64;
    let mut sweep_unmet_reason: Option<&'static str> = None;

    for idx in sweep_indices {
        if !keep_going() {
            return Err(TriggerCRefusal::Cancelled);
        }
        let s = &premises.cheap_sweep_receipts[idx];
        let id = s.receipt_id.trim();
        if id.is_empty() {
            return Err(TriggerCRefusal::EmptyField {
                what: "cheap_sweep_receipts.receipt_id",
            });
        }
        if !seen_sweep.insert(id.to_owned()) {
            return Err(TriggerCRefusal::DuplicateReceipt {
                what: "cheap_sweep_receipts",
                id: id.to_owned(),
            });
        }
        if s.vertical_id.trim() != vertical {
            return Err(TriggerCRefusal::VerticalMismatch {
                what: "cheap_sweep_receipts",
                id: id.to_owned(),
                expected: vertical.to_owned(),
                observed: s.vertical_id.clone(),
            });
        }
        if is_zero_hash(&s.artifact_root) {
            return Err(TriggerCRefusal::CorruptRoot {
                what: "cheap_sweep_receipts",
                id: id.to_owned(),
            });
        }
        if s.is_synthetic {
            return Err(TriggerCRefusal::SyntheticEvidenceForbidden {
                what: "cheap_sweep_receipts",
                id: id.to_owned(),
            });
        }
        if !s.measured_wall_secs_per_sweep.is_finite() || s.measured_wall_secs_per_sweep <= 0.0 {
            return Err(TriggerCRefusal::InvalidSweepWallTime {
                id: id.to_owned(),
                wall_secs: s.measured_wall_secs_per_sweep,
            });
        }
        let fresh = premises.observed_epoch_secs <= s.valid_until_epoch_secs;
        let live = s.liveness == CapabilityLiveness::LiveProduction;
        let has_cap = s.measured_sweep_capacity > 0;
        if live && has_cap && s.replay_verified && fresh {
            live_sweep_count += 1;
            total_admitted_sweep_capacity =
                total_admitted_sweep_capacity.saturating_add(s.measured_sweep_capacity);
        } else if sweep_unmet_reason.is_none() {
            sweep_unmet_reason = Some(if !live {
                "cheap-sweep capability is not live in production (closed code or retired)"
            } else if !has_cap {
                "cheap-sweep capability has zero measured sweep capacity"
            } else if !s.replay_verified {
                "cheap-sweep capability lacks deterministic replay verification"
            } else {
                "cheap-sweep capability receipt is expired/stale"
            });
        }
        push_field(&mut canonical, 20, id.as_bytes());
        push_field(&mut canonical, 21, s.artifact_root.as_bytes());
        push_field(
            &mut canonical,
            22,
            &[s.liveness.tag(), u8::from(s.replay_verified)],
        );
        push_field(&mut canonical, 23, &s.measured_sweep_capacity.to_le_bytes());
        push_field(
            &mut canonical,
            24,
            &s.measured_wall_secs_per_sweep.to_bits().to_le_bytes(),
        );
        push_field(&mut canonical, 25, &s.valid_until_epoch_secs.to_le_bytes());
    }

    let mut op_indices: Vec<usize> = (0..premises.operator_mode_receipts.len()).collect();
    op_indices.sort_by(|&a, &b| {
        premises.operator_mode_receipts[a]
            .receipt_id
            .cmp(&premises.operator_mode_receipts[b].receipt_id)
    });
    let mut seen_op = BTreeSet::new();
    let mut observed_mode: Option<OperatorMode> = None;
    let mut has_fresh_governed_agent = false;
    let mut has_any_fresh_op = false;

    for idx in op_indices {
        if !keep_going() {
            return Err(TriggerCRefusal::Cancelled);
        }
        let op = &premises.operator_mode_receipts[idx];
        let id = op.receipt_id.trim();
        if id.is_empty() {
            return Err(TriggerCRefusal::EmptyField {
                what: "operator_mode_receipts.receipt_id",
            });
        }
        if !seen_op.insert(id.to_owned()) {
            return Err(TriggerCRefusal::DuplicateReceipt {
                what: "operator_mode_receipts",
                id: id.to_owned(),
            });
        }
        if op.vertical_id.trim() != vertical {
            return Err(TriggerCRefusal::VerticalMismatch {
                what: "operator_mode_receipts",
                id: id.to_owned(),
                expected: vertical.to_owned(),
                observed: op.vertical_id.clone(),
            });
        }
        if is_zero_hash(&op.governance_artifact_root) {
            return Err(TriggerCRefusal::CorruptRoot {
                what: "operator_mode_receipts",
                id: id.to_owned(),
            });
        }
        if op.mode == OperatorMode::AgentOperator && !op.governed_transition_recorded {
            return Err(TriggerCRefusal::UngovernedOperatorTransition { id: id.to_owned() });
        }
        match observed_mode {
            None => observed_mode = Some(op.mode),
            Some(prev) if prev != op.mode => {
                return Err(TriggerCRefusal::MixedOperatorModes {
                    vertical: vertical.to_owned(),
                });
            }
            Some(_) => {}
        }
        let fresh = premises.observed_epoch_secs <= op.valid_until_epoch_secs;
        if fresh {
            has_any_fresh_op = true;
            if op.mode == OperatorMode::AgentOperator && op.governed_transition_recorded {
                has_fresh_governed_agent = true;
            }
        }
        let mode_tag = match op.mode {
            OperatorMode::HumanDriven => 1u8,
            OperatorMode::AgentOperator => 2u8,
        };
        push_field(&mut canonical, 30, id.as_bytes());
        push_field(&mut canonical, 31, op.governance_artifact_root.as_bytes());
        push_field(
            &mut canonical,
            32,
            &[mode_tag, u8::from(op.governed_transition_recorded)],
        );
        push_field(&mut canonical, 33, &op.valid_until_epoch_secs.to_le_bytes());
    }

    // If all operator receipts are expired, treat the mode as stale/unmet (never invent a fresh AgentOperator state).
    let effective_mode = if has_any_fresh_op {
        if observed_mode == Some(OperatorMode::AgentOperator) && !has_fresh_governed_agent {
            None
        } else {
            observed_mode
        }
    } else {
        None
    };

    Ok(ValidatedJoin {
        operator_mode: effective_mode,
        live_inventory_count,
        live_sweep_count,
        total_admitted_sweep_capacity,
        has_any_inventory: !premises.uncertainty_inventory.is_empty(),
        has_any_sweep: !premises.cheap_sweep_receipts.is_empty(),
        has_any_operator: !premises.operator_mode_receipts.is_empty(),
        inventory_unmet_reason,
        sweep_unmet_reason,
        canonical_input_bytes: canonical,
    })
}

/// Evaluate Proposal C activation conditions cooperatively with cancellation polling.
///
/// # Errors
/// Returns [`TriggerCRefusal`] on malformed inputs, corrupt roots, duplicates,
/// mixed operator modes, ungoverned operator transitions, cap breaches, or cancellation.
pub fn evaluate_trigger_c_with_cancel<F>(
    premises: &ProposalCPremises,
    mut keep_going: F,
) -> Result<TriggerCVerdict, TriggerCRefusal>
where
    F: FnMut() -> bool,
{
    let joined = validate_and_join(premises, &mut keep_going)?;
    Ok(verdict_from_join(&joined))
}

/// Evaluate Proposal C activation conditions.
///
/// # Errors
/// Returns [`TriggerCRefusal`] if any premise is malformed or inadmissible.
pub fn evaluate_trigger_c(
    premises: &ProposalCPremises,
) -> Result<TriggerCVerdict, TriggerCRefusal> {
    evaluate_trigger_c_with_cancel(premises, || true)
}

fn verdict_from_join(joined: &ValidatedJoin) -> TriggerCVerdict {
    if !joined.has_any_inventory || !joined.has_any_sweep || !joined.has_any_operator {
        return TriggerCVerdict::NoData;
    }
    match joined.operator_mode {
        Some(OperatorMode::HumanDriven) => TriggerCVerdict::Rule4HumanDrivenDefer,
        None => TriggerCVerdict::DeferPrerequisiteUnmet,
        Some(OperatorMode::AgentOperator) => {
            if joined.live_inventory_count > 0
                && joined.inventory_unmet_reason.is_none()
                && joined.live_sweep_count > 0
                && joined.sweep_unmet_reason.is_none()
                && joined.total_admitted_sweep_capacity > 0
            {
                TriggerCVerdict::Activate
            } else {
                TriggerCVerdict::DeferPrerequisiteUnmet
            }
        }
    }
}

/// Mint an immutable, canonical, order-invariant Trigger C receipt with cancellation polling.
#[must_use]
pub fn mint_trigger_c_receipt_with_cancel<F>(
    premises_opt: Option<&ProposalCPremises>,
    mut keep_going: F,
) -> TriggerCReceipt
where
    F: FnMut() -> bool,
{
    let Some(premises) = premises_opt else {
        let hash = hash_domain(TRIGGER_C_RECEIPT_DOMAIN, b"nodata.v1");
        return TriggerCReceipt {
            schema_version: TRIGGER_C_SCHEMA_VERSION,
            proposal: "C",
            disposition: VoiTriggerDisposition::NoData,
            verdict: TriggerCVerdict::NoData,
            operator_mode: None,
            circularity_discount_applied: false,
            live_inventory_count: 0,
            live_sweep_count: 0,
            total_admitted_sweep_capacity: 0,
            voi_scientific_authority_claimed: false,
            no_claim: TRIGGER_C_VOI_NO_CLAIM,
            receipt_hash: hash,
            reason: "no Proposal C readiness receipts supplied for adjudication".into(),
        };
    };

    match validate_and_join(premises, &mut keep_going) {
        Ok(joined) => {
            let verdict = verdict_from_join(&joined);
            let (disposition, circularity_discount_applied, reason) = match verdict {
                TriggerCVerdict::Activate => (
                    VoiTriggerDisposition::Activate,
                    false,
                    format!(
                        "Proposal C activated for vertical '{}': {} live inventory receipt(s), {} live replay-verified sweep receipt(s) (capacity {}), governed AgentOperator mode",
                        premises.primary_vertical.trim(),
                        joined.live_inventory_count,
                        joined.live_sweep_count,
                        joined.total_admitted_sweep_capacity,
                    ),
                ),
                TriggerCVerdict::Rule4HumanDrivenDefer => (
                    VoiTriggerDisposition::Defer,
                    true,
                    format!(
                        "Rule 4 circularity discount: primary vertical '{}' remains human-driven; Proposal C VoI activation is deferred until a governed AgentOperator transition is recorded",
                        premises.primary_vertical.trim(),
                    ),
                ),
                TriggerCVerdict::DeferPrerequisiteUnmet => {
                    let cause = if joined.operator_mode.is_none() {
                        "operator-mode attestation is expired/stale"
                    } else if let Some(msg) = joined.inventory_unmet_reason {
                        msg
                    } else if let Some(msg) = joined.sweep_unmet_reason {
                        msg
                    } else {
                        "required Proposal C prerequisite is unmet"
                    };
                    (
                        VoiTriggerDisposition::Defer,
                        false,
                        format!(
                            "Proposal C deferred for vertical '{}': {cause}",
                            premises.primary_vertical.trim(),
                        ),
                    )
                }
                TriggerCVerdict::NoData => (
                    VoiTriggerDisposition::NoData,
                    false,
                    format!(
                        "Proposal C NoData for vertical '{}': missing one or more required receipt streams (inventory={}, sweep={}, operator={})",
                        premises.primary_vertical.trim(),
                        joined.has_any_inventory,
                        joined.has_any_sweep,
                        joined.has_any_operator,
                    ),
                ),
            };
            let mut payload = joined.canonical_input_bytes;
            let verdict_tag = match verdict {
                TriggerCVerdict::Activate => 1u8,
                TriggerCVerdict::Rule4HumanDrivenDefer => 2u8,
                TriggerCVerdict::DeferPrerequisiteUnmet => 3u8,
                TriggerCVerdict::NoData => 4u8,
            };
            push_field(
                &mut payload,
                90,
                &[verdict_tag, u8::from(circularity_discount_applied)],
            );
            let receipt_hash = hash_domain(TRIGGER_C_RECEIPT_DOMAIN, &payload);
            TriggerCReceipt {
                schema_version: TRIGGER_C_SCHEMA_VERSION,
                proposal: "C",
                disposition,
                verdict,
                operator_mode: joined.operator_mode,
                circularity_discount_applied,
                live_inventory_count: joined.live_inventory_count,
                live_sweep_count: joined.live_sweep_count,
                total_admitted_sweep_capacity: joined.total_admitted_sweep_capacity,
                voi_scientific_authority_claimed: false,
                no_claim: TRIGGER_C_VOI_NO_CLAIM,
                receipt_hash,
                reason: bound_reason(reason),
            }
        }
        Err(refusal) => {
            let mut payload = Vec::new();
            push_field(&mut payload, 0, &TRIGGER_C_SCHEMA_VERSION.to_le_bytes());
            push_field(&mut payload, 99, format!("{refusal:?}").as_bytes());
            let receipt_hash = hash_domain(TRIGGER_C_RECEIPT_DOMAIN, &payload);
            TriggerCReceipt {
                schema_version: TRIGGER_C_SCHEMA_VERSION,
                proposal: "C",
                disposition: VoiTriggerDisposition::NoData,
                verdict: TriggerCVerdict::NoData,
                operator_mode: None,
                circularity_discount_applied: false,
                live_inventory_count: 0,
                live_sweep_count: 0,
                total_admitted_sweep_capacity: 0,
                voi_scientific_authority_claimed: false,
                no_claim: TRIGGER_C_VOI_NO_CLAIM,
                receipt_hash,
                reason: bound_reason(format!(
                    "Proposal C evaluation refused fail-closed ({refusal:?}); no activation authority minted"
                )),
            }
        }
    }
}

/// Mint an immutable, canonical, order-invariant Trigger C receipt.
#[must_use]
pub fn mint_trigger_c_receipt(premises_opt: Option<&ProposalCPremises>) -> TriggerCReceipt {
    mint_trigger_c_receipt_with_cancel(premises_opt, || true)
}
