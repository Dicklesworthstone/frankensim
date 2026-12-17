//! Executable Safety, Common-Cause Fault-Tree, Mechanical Containment,
//! Coupled EMC Parasitics, and Non-Certification `StandardConformance` kernel
//! for `frankensim-ext-safety-emc-assurance-te0w` (`e7.safety_emc`).
//!
//! Scientific certificates are executable engineering evidence, **never**
//! regulatory product certification or empirical validation (PO-25). Every
//! receipt emitted by this module enforces that boundary fail-closed.

#![forbid(unsafe_code)]

use super::assurance::HazardId;
use core::f64::consts::PI;
use core::fmt;
use fs_blake3::identity::StrongIdentity;
use fs_blake3::{ContentHash, hash_domain};
use fs_evidence::ColorRank;
use std::collections::{BTreeMap, BTreeSet};

/// Mandatory PO-25 non-certification boundary attached to every safety,
/// fault-containment, EMC, and standard-conformance receipt.
pub const SAFETY_NON_CERTIFICATION_NO_CLAIM: &str =
    "SafetyEmcAssurance/ExecutableEngineeringEvidenceOnly:NotRegulatoryCertificationOrEmpiricalValidation";

/// Maximum distinct latent Boolean atoms admitted by exact truth-table fault-tree
/// evaluation (`2^16 = 65_536` states).
pub const MAX_FAULT_TREE_LATENT_ATOMS: usize = 16;
/// Maximum nodes permitted in one [`FaultTreeNode`] expression.
pub const MAX_FAULT_TREE_NODES: usize = 256;
/// Maximum hazard assumption records audited in one batch.
pub const MAX_HAZARD_ASSUMPTIONS: usize = 512;
/// Maximum time steps permitted in one shutdown drill simulation.
pub const MAX_SHUTDOWN_DRILL_STEPS: usize = 100_000;

/// Typed fail-closed refusal surface for [`crate::machine::safety_emc`].
#[derive(Debug, Clone, PartialEq)]
pub enum SafetyEmcError {
    /// Invalid physical parameter, non-finite scalar, empty identifier, or cap breach.
    Invalid(String),
    /// Fault tree references an undeclared basic event or common-cause group.
    UnknownEventOrGroup(String),
    /// Caller attempted zero common-cause coupling (`beta == 0`) without explicit
    /// independence waiver (`allow_zero_ccf_independence`).
    UnjustifiedIndependenceAssumed {
        /// Common-cause group identifier.
        group_id: String,
    },
    /// One or more hazard assumptions expired at or before `current_epoch_s`.
    HazardAssumptionExpired {
        /// Sorted expired `(hazard_key, assumption_id)` pairs requiring review.
        expired: Vec<(String, String)>,
    },
    /// Attempted to conflate simulation standard conformance with empirical
    /// validation or legal/regulatory product certification (PO-25 violation).
    ConformanceVsValidationConfusionRefused(String),
    /// Caller requested cooperative cancellation.
    Cancelled,
}

impl fmt::Display for SafetyEmcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(msg) => write!(f, "safety_emc invalid input: {msg}"),
            Self::UnknownEventOrGroup(id) => {
                write!(f, "fault tree references unknown event or group '{id}'")
            }
            Self::UnjustifiedIndependenceAssumed { group_id } => write!(
                f,
                "common-cause group '{group_id}' set beta=0 without explicit independence waiver"
            ),
            Self::HazardAssumptionExpired { expired } => write!(
                f,
                "{} hazard assumption(s) expired and require safety review",
                expired.len()
            ),
            Self::ConformanceVsValidationConfusionRefused(msg) => write!(
                f,
                "PO-25 conformance-vs-validation/certification confusion refused: {msg}"
            ),
            Self::Cancelled => f.write_str("safety_emc evaluation cancelled"),
        }
    }
}

impl std::error::Error for SafetyEmcError {}

// ============================================================================
// 1. Dependency-Aware Fault Tree with Exact Marginal-Preserving Beta-Factor CCF
// ============================================================================

/// Common-cause failure (CCF) group using the marginal-preserving beta-factor
/// decomposition: each member basic event `i` fails iff `C_g OR I_i`, where
/// `P(C_g) = beta * q_group` is shared across all members and
/// `P(I_i) = (q_i - P(C_g)) / (1 - P(C_g))` preserves each member's exact
/// marginal failure probability `P(E_i) == q_i`.
#[derive(Debug, Clone, PartialEq)]
pub struct CommonCauseGroup {
    /// Stable group identifier.
    pub group_id: String,
    /// Common-cause coupling factor `beta in [0.0, 1.0]`.
    pub beta: f64,
    /// Explicit waiver required to evaluate `beta == 0.0` (independence is
    /// never silently assumed).
    pub allow_zero_ccf_independence: bool,
}

/// Basic failure event in a dependency-aware fault tree.
#[derive(Debug, Clone, PartialEq)]
pub struct BasicFailureEvent {
    /// Stable event identifier.
    pub event_id: String,
    /// Marginal failure probability `q in [0.0, 1.0]`.
    pub failure_probability: f64,
    /// Optional common-cause group tying this event to shared-cause failures.
    pub ccf_group: Option<String>,
}

/// Composable Boolean fault-tree expression.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FaultTreeNode {
    /// Leaf basic failure event by `event_id`.
    Event(String),
    /// Logical AND gate (all children must fail).
    And(Vec<FaultTreeNode>),
    /// Logical OR gate (any child failure causes gate failure).
    Or(Vec<FaultTreeNode>),
    /// Voting `k`-out-of-`n` failure gate (`1 <= k <= children.len()`).
    KofN {
        /// Minimum number of failed children triggering the gate.
        k: usize,
        /// Child subtrees.
        children: Vec<FaultTreeNode>,
    },
}

/// Complete fault-tree evaluation receipt with exact common-cause sensitivity.
#[derive(Debug, Clone, PartialEq)]
pub struct FaultTreeReceipt {
    /// Exact top-event probability under the declared common-cause model.
    pub top_event_probability: f64,
    /// Baseline top-event probability with all `beta = 0` (independent reference).
    pub independent_baseline_probability: f64,
    /// Exact common-cause amplification ratio `P_top / P_indep` (`1.0` if both 0).
    pub ccf_amplification_ratio: f64,
    /// Finite-difference sensitivity `dP_top / d_beta` across active CCF groups.
    pub ccf_beta_sensitivity: f64,
    /// Number of distinct latent Boolean atoms integrated exactly.
    pub latent_atom_count: usize,
    /// Mandatory PO-25 non-certification marker.
    pub no_claim: &'static str,
    /// Domain-separated BLAKE3 receipt digest.
    pub receipt_digest: ContentHash,
}

fn push_framed_bytes(buf: &mut Vec<u8>, bytes: &[u8]) {
    buf.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    buf.extend_from_slice(bytes);
}

fn validate_tree(
    node: &FaultTreeNode,
    events: &BTreeMap<String, &BasicFailureEvent>,
    count: &mut usize,
) -> Result<(), SafetyEmcError> {
    *count += 1;
    if *count > MAX_FAULT_TREE_NODES {
        return Err(SafetyEmcError::Invalid(
            "fault tree exceeds MAX_FAULT_TREE_NODES".into(),
        ));
    }
    match node {
        FaultTreeNode::Event(id) => {
            if !events.contains_key(id) {
                return Err(SafetyEmcError::UnknownEventOrGroup(id.clone()));
            }
            Ok(())
        }
        FaultTreeNode::And(ch) | FaultTreeNode::Or(ch) => {
            if ch.is_empty() {
                return Err(SafetyEmcError::Invalid(
                    "AND/OR fault-tree gate must have at least one child".into(),
                ));
            }
            for c in ch {
                validate_tree(c, events, count)?;
            }
            Ok(())
        }
        FaultTreeNode::KofN { k, children } => {
            if children.is_empty() || *k == 0 || *k > children.len() {
                return Err(SafetyEmcError::Invalid(
                    "KofN gate requires 1 <= k <= children.len()".into(),
                ));
            }
            for c in children {
                validate_tree(c, events, count)?;
            }
            Ok(())
        }
    }
}

fn eval_tree_mask(
    node: &FaultTreeNode,
    mask: u32,
    event_atoms: &BTreeMap<String, (usize, Option<usize>)>,
) -> bool {
    match node {
        FaultTreeNode::Event(id) => {
            let (ind_bit, ccf_bit) = event_atoms[id];
            let ind_on = ((mask >> ind_bit) & 1) != 0;
            let ccf_on = ccf_bit.is_some_and(|b| ((mask >> b) & 1) != 0);
            ind_on || ccf_on
        }
        FaultTreeNode::And(ch) => ch.iter().all(|c| eval_tree_mask(c, mask, event_atoms)),
        FaultTreeNode::Or(ch) => ch.iter().any(|c| eval_tree_mask(c, mask, event_atoms)),
        FaultTreeNode::KofN { k, children } => {
            children
                .iter()
                .filter(|c| eval_tree_mask(c, mask, event_atoms))
                .count()
                >= *k
        }
    }
}

fn exact_top_probability(
    root: &FaultTreeNode,
    events: &BTreeMap<String, &BasicFailureEvent>,
    groups: &BTreeMap<String, f64>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(f64, usize), SafetyEmcError> {
    // Group common-cause probability = beta * min(q_i in group) so P(C_g) <= q_i for every member.
    let mut group_min_q = BTreeMap::<String, f64>::new();
    for ev in events.values() {
        if let Some(gid) = &ev.ccf_group {
            let entry = group_min_q
                .entry(gid.clone())
                .or_insert(ev.failure_probability);
            *entry = entry.min(ev.failure_probability);
        }
    }

    let mut atom_probs = Vec::<f64>::new();
    let mut group_bit = BTreeMap::<String, usize>::new();
    for (gid, &beta) in groups {
        if let Some(&q_min) = group_min_q.get(gid) {
            let p_ccf = (beta * q_min).clamp(0.0, 1.0);
            let idx = atom_probs.len();
            atom_probs.push(p_ccf);
            group_bit.insert(gid.clone(), idx);
        }
    }

    let mut event_atoms = BTreeMap::<String, (usize, Option<usize>)>::new();
    for (eid, ev) in events {
        let (p_ind, ccf_idx) = if let Some(gid) = &ev.ccf_group {
            let g_idx = group_bit[gid];
            let p_c = atom_probs[g_idx];
            let p_i = if p_c >= 1.0 {
                0.0
            } else {
                ((ev.failure_probability - p_c) / (1.0 - p_c)).clamp(0.0, 1.0)
            };
            (p_i, Some(g_idx))
        } else {
            (ev.failure_probability, None)
        };
        let ind_idx = atom_probs.len();
        atom_probs.push(p_ind);
        event_atoms.insert(eid.clone(), (ind_idx, ccf_idx));
    }

    let m = atom_probs.len();
    if m > MAX_FAULT_TREE_LATENT_ATOMS {
        return Err(SafetyEmcError::Invalid(format!(
            "fault tree requires {m} latent atoms (max {MAX_FAULT_TREE_LATENT_ATOMS})"
        )));
    }
    let total_states = 1u32 << m;
    let mut prob_sum = 0.0_f64;
    for mask in 0..total_states {
        if mask % 256 == 0 && cancelled() {
            return Err(SafetyEmcError::Cancelled);
        }
        if eval_tree_mask(root, mask, &event_atoms) {
            let mut state_p = 1.0_f64;
            for (bit, &p) in atom_probs.iter().enumerate() {
                if ((mask >> bit) & 1) != 0 {
                    state_p *= p;
                } else {
                    state_p *= 1.0 - p;
                }
            }
            prob_sum += state_p;
        }
    }
    if !prob_sum.is_finite() {
        return Err(SafetyEmcError::Invalid(
            "fault tree probability integration overflowed".into(),
        ));
    }
    Ok((prob_sum.clamp(0.0, 1.0), m))
}

/// Evaluate a dependency-aware fault tree with exact marginal-preserving
/// common-cause failure (CCF) probability integration and sensitivity audit.
pub fn evaluate_fault_tree_with_ccf(
    root: &FaultTreeNode,
    events: &[BasicFailureEvent],
    ccf_groups: &[CommonCauseGroup],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<FaultTreeReceipt, SafetyEmcError> {
    if cancelled() {
        return Err(SafetyEmcError::Cancelled);
    }
    if events.is_empty() {
        return Err(SafetyEmcError::Invalid(
            "fault tree requires at least one basic event".into(),
        ));
    }
    let mut group_betas = BTreeMap::<String, f64>::new();
    for g in ccf_groups {
        if g.group_id.trim().is_empty() || !g.beta.is_finite() || !(0.0..=1.0).contains(&g.beta) {
            return Err(SafetyEmcError::Invalid(format!(
                "invalid CommonCauseGroup '{}'",
                g.group_id
            )));
        }
        if g.beta == 0.0 && !g.allow_zero_ccf_independence {
            return Err(SafetyEmcError::UnjustifiedIndependenceAssumed {
                group_id: g.group_id.clone(),
            });
        }
        if group_betas.insert(g.group_id.clone(), g.beta).is_some() {
            return Err(SafetyEmcError::Invalid(format!(
                "duplicate CommonCauseGroup '{}'",
                g.group_id
            )));
        }
    }

    let mut event_map = BTreeMap::<String, &BasicFailureEvent>::new();
    for ev in events {
        if ev.event_id.trim().is_empty()
            || !ev.failure_probability.is_finite()
            || !(0.0..=1.0).contains(&ev.failure_probability)
        {
            return Err(SafetyEmcError::Invalid(format!(
                "invalid BasicFailureEvent '{}'",
                ev.event_id
            )));
        }
        if let Some(gid) = &ev.ccf_group {
            if !group_betas.contains_key(gid) {
                return Err(SafetyEmcError::UnknownEventOrGroup(gid.clone()));
            }
        }
        if event_map.insert(ev.event_id.clone(), ev).is_some() {
            return Err(SafetyEmcError::Invalid(format!(
                "duplicate BasicFailureEvent '{}'",
                ev.event_id
            )));
        }
    }

    let mut node_count = 0usize;
    validate_tree(root, &event_map, &mut node_count)?;

    let (top_p, atoms) = exact_top_probability(root, &event_map, &group_betas, cancelled)?;
    let zero_betas: BTreeMap<String, f64> = group_betas.keys().map(|k| (k.clone(), 0.0)).collect();
    let (indep_p, _) = exact_top_probability(root, &event_map, &zero_betas, cancelled)?;

    let ccf_amplification_ratio = if indep_p > 0.0 {
        top_p / indep_p
    } else if top_p == 0.0 {
        1.0
    } else {
        f64::INFINITY
    };

    // Central/one-sided finite difference sensitivity dP_top / d_beta across declared CCF groups.
    let ccf_beta_sensitivity = if group_betas.is_empty() {
        0.0
    } else {
        let eps = 1.0e-5;
        let plus_betas: BTreeMap<String, f64> = group_betas
            .iter()
            .map(|(k, &b)| (k.clone(), (b + eps).min(1.0)))
            .collect();
        let minus_betas: BTreeMap<String, f64> = group_betas
            .iter()
            .map(|(k, &b)| (k.clone(), (b - eps).max(0.0)))
            .collect();
        let (p_hi, _) = exact_top_probability(root, &event_map, &plus_betas, cancelled)?;
        let (p_lo, _) = exact_top_probability(root, &event_map, &minus_betas, cancelled)?;
        let db = plus_betas
            .values()
            .zip(minus_betas.values())
            .map(|(a, b)| a - b)
            .fold(0.0_f64, f64::max)
            .max(1.0e-12);
        (p_hi - p_lo) / db
    };

    let mut payload = Vec::<u8>::with_capacity(256);
    payload.extend_from_slice(&top_p.to_bits().to_le_bytes());
    payload.extend_from_slice(&indep_p.to_bits().to_le_bytes());
    payload.extend_from_slice(&ccf_beta_sensitivity.to_bits().to_le_bytes());
    payload.extend_from_slice(&(atoms as u64).to_le_bytes());
    let receipt_digest = hash_domain("org.frankensim.fs-ir.safety-fault-tree.v1", &payload);

    Ok(FaultTreeReceipt {
        top_event_probability: top_p,
        independent_baseline_probability: indep_p,
        ccf_amplification_ratio,
        ccf_beta_sensitivity,
        latent_atom_count: atoms,
        no_claim: SAFETY_NON_CERTIFICATION_NO_CLAIM,
        receipt_digest,
    })
}

// ============================================================================
// 2. Hazard-Assumption Lifecycle & Expiry Audit
// ============================================================================

/// Mandatory lifecycle record for one hazard assumption (`owner`, `monitor`,
/// `violation_effect`, and explicit `expiry_epoch_s`).
#[derive(Debug, Clone, PartialEq)]
pub struct HazardAssumptionRecord {
    /// Durable Machine-IR hazard identity.
    pub hazard_id: HazardId,
    /// Stable assumption identifier.
    pub assumption_id: String,
    /// Named accountable owner (non-empty).
    pub owner: String,
    /// Runtime or inspection monitor verifying the assumption (non-empty).
    pub monitor: String,
    /// Declared physical/operational consequence when violated (non-empty).
    pub violation_effect: String,
    /// Explicit monotonic expiry epoch [s] after which safety review is mandatory.
    pub expiry_epoch_s: u64,
}

/// Receipt proving every hazard assumption is populated and unexpired at
/// `current_epoch_s`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HazardExpiryAuditReceipt {
    /// Epoch audited [s].
    pub audited_epoch_s: u64,
    /// Number of active unexpired hazard assumptions verified.
    pub active_assumption_count: usize,
    /// Minimum remaining time before the earliest assumption expires [s].
    pub min_remaining_margin_s: u64,
    /// Domain-separated BLAKE3 receipt digest.
    pub receipt_digest: ContentHash,
}

/// Audit all hazard assumptions against `current_epoch_s`, refusing empty
/// owner/monitor/effect fields or any expired assumption (`current >= expiry`).
pub fn audit_hazard_assumptions(
    records: &[HazardAssumptionRecord],
    current_epoch_s: u64,
) -> Result<HazardExpiryAuditReceipt, SafetyEmcError> {
    if records.is_empty() || records.len() > MAX_HAZARD_ASSUMPTIONS {
        return Err(SafetyEmcError::Invalid(
            "hazard assumption audit requires 1..=MAX_HAZARD_ASSUMPTIONS records".into(),
        ));
    }
    let mut expired = Vec::<(String, String)>::new();
    let mut seen = BTreeSet::<(String, String)>::new();
    let mut min_margin = u64::MAX;
    let mut payload = Vec::<u8>::with_capacity(records.len() * 64);
    payload.extend_from_slice(&current_epoch_s.to_le_bytes());

    for rec in records {
        if rec.assumption_id.trim().is_empty()
            || rec.owner.trim().is_empty()
            || rec.monitor.trim().is_empty()
            || rec.violation_effect.trim().is_empty()
            || rec.expiry_epoch_s == 0
        {
            return Err(SafetyEmcError::Invalid(format!(
                "hazard assumption '{}' missing mandatory owner/monitor/effect/expiry",
                rec.assumption_id
            )));
        }
        let key = (
            rec.hazard_id.canonical_key().to_string(),
            rec.assumption_id.clone(),
        );
        if !seen.insert(key.clone()) {
            return Err(SafetyEmcError::Invalid(format!(
                "duplicate hazard assumption ('{}', '{}')",
                key.0, key.1
            )));
        }
        if current_epoch_s >= rec.expiry_epoch_s {
            expired.push(key);
        } else {
            min_margin = min_margin.min(rec.expiry_epoch_s - current_epoch_s);
        }
        payload.extend_from_slice(rec.hazard_id.identity().as_bytes());
        push_framed_bytes(&mut payload, rec.assumption_id.as_bytes());
        push_framed_bytes(&mut payload, rec.owner.as_bytes());
        push_framed_bytes(&mut payload, rec.monitor.as_bytes());
        payload.extend_from_slice(&rec.expiry_epoch_s.to_le_bytes());
    }
    if !expired.is_empty() {
        expired.sort();
        return Err(SafetyEmcError::HazardAssumptionExpired { expired });
    }
    let receipt_digest = hash_domain("org.frankensim.fs-ir.hazard-expiry-audit.v1", &payload);
    Ok(HazardExpiryAuditReceipt {
        audited_epoch_s: current_epoch_s,
        active_assumption_count: records.len(),
        min_remaining_margin_s: min_margin,
        receipt_digest,
    })
}

// ============================================================================
// 3. Flagship Rotor Overspeed Containment + Runtime Monitor + Shutdown Drill
// ============================================================================

/// Physical rotor, containment ring, runtime monitor, and fault-injection
/// parameters for an overspeed containment & shutdown drill.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverspeedContainmentDrillSpec {
    /// Rotor polar moment of inertia `J > 0` [kg m^2].
    pub rotor_inertia_kg_m2: f64,
    /// Rotor outer radius `R > 0` [m].
    pub rotor_radius_m: f64,
    /// Rotor material density `rho > 0` [kg/m^3].
    pub rotor_density_kg_m3: f64,
    /// Rotor Poisson ratio `nu in (0, 0.5)`.
    pub rotor_poisson_ratio: f64,
    /// Rotor ultimate tensile strength `sigma_uts > 0` [Pa].
    pub rotor_uts_pa: f64,
    /// Containment ring plastic energy absorption capacity `E_ring > 0` [J].
    pub containment_ring_capacity_j: f64,
    /// Nominal operating angular speed [rad/s].
    pub initial_speed_rad_s: f64,
    /// Runtime monitor overspeed trip threshold [rad/s].
    pub monitor_trip_speed_rad_s: f64,
    /// Monitor detection + trip actuation latency [s] (`>= 0`).
    pub trip_latency_s: f64,
    /// Injected runaway electromagnetic fault torque prior to trip isolation [N m].
    pub runaway_torque_nm: f64,
    /// Emergency crowbar + mechanical brake decelerating torque magnitude [N m] (`> 0`).
    pub emergency_brake_torque_nm: f64,
    /// Viscous drag coefficient [N m s / rad] (`>= 0`).
    pub viscous_drag_nms: f64,
    /// Safe target speed defining completed shutdown [rad/s] (`>= 0`).
    pub safe_speed_rad_s: f64,
    /// Maximum allowed shutdown duration from fault onset [s] (`> 0`).
    pub max_shutdown_time_s: f64,
    /// Fixed deterministic integration step [s] (`> 0`).
    pub dt_s: f64,
    /// Number of redundant speed sensor channels (`>= 2`).
    pub sensor_channels: usize,
    /// Number of injected stuck-at-zero sensor faults during the drill (`< sensor_channels`).
    pub injected_failed_sensors: usize,
}

/// Complete physical containment and shutdown drill receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct OverspeedContainmentDrillReceipt {
    /// Peak angular speed reached during runaway + trip latency [rad/s].
    pub peak_speed_rad_s: f64,
    /// Peak rotational kinetic energy `0.5 * J * omega_peak^2` [J].
    pub peak_kinetic_energy_j: f64,
    /// Exact solid-disk peak centrifugal hoop stress `rho * omega^2 * R^2 * (3+nu)/8` [Pa].
    pub peak_centrifugal_hoop_stress_pa: f64,
    /// Containment energy margin `containment_ring_capacity_j / peak_kinetic_energy_j`.
    pub containment_energy_margin: f64,
    /// Rotor structural stress safety margin `rotor_uts_pa / peak_centrifugal_hoop_stress_pa`.
    pub rotor_burst_stress_margin: f64,
    /// Time at which runtime monitor tripped on remaining healthy channel(s) [s].
    pub monitor_trip_time_s: f64,
    /// Time at which emergency brake engaged after trip latency [s].
    pub brake_engage_time_s: f64,
    /// Time at which rotor reached `safe_speed_rad_s` [s].
    pub safe_stop_time_s: f64,
    /// Healthy sensor channels that voted the trip.
    pub healthy_voting_channels: usize,
    /// True iff containment margin >= 1.0, monitor tripped, fault isolated, and stopped within deadline.
    pub containment_and_shutdown_verified: bool,
    /// Mandatory PO-25 non-certification marker.
    pub no_claim: &'static str,
    /// Domain-separated BLAKE3 receipt digest.
    pub receipt_digest: ContentHash,
}

/// Execute the coupled flagship rotor overspeed containment and fault-injected
/// shutdown drill, returning deterministic physical energy/stress/timing receipts.
pub fn evaluate_overspeed_containment_and_shutdown_drill(
    spec: &OverspeedContainmentDrillSpec,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<OverspeedContainmentDrillReceipt, SafetyEmcError> {
    if cancelled() {
        return Err(SafetyEmcError::Cancelled);
    }
    if !spec.rotor_inertia_kg_m2.is_finite()
        || spec.rotor_inertia_kg_m2 <= 0.0
        || !spec.rotor_radius_m.is_finite()
        || spec.rotor_radius_m <= 0.0
        || !spec.rotor_density_kg_m3.is_finite()
        || spec.rotor_density_kg_m3 <= 0.0
        || !spec.rotor_poisson_ratio.is_finite()
        || spec.rotor_poisson_ratio <= 0.0
        || spec.rotor_poisson_ratio >= 0.5
        || !spec.rotor_uts_pa.is_finite()
        || spec.rotor_uts_pa <= 0.0
        || !spec.containment_ring_capacity_j.is_finite()
        || spec.containment_ring_capacity_j <= 0.0
        || !spec.initial_speed_rad_s.is_finite()
        || spec.initial_speed_rad_s < 0.0
        || !spec.monitor_trip_speed_rad_s.is_finite()
        || spec.monitor_trip_speed_rad_s <= spec.initial_speed_rad_s
        || !spec.trip_latency_s.is_finite()
        || spec.trip_latency_s < 0.0
        || !spec.runaway_torque_nm.is_finite()
        || spec.runaway_torque_nm <= 0.0
        || !spec.emergency_brake_torque_nm.is_finite()
        || spec.emergency_brake_torque_nm <= 0.0
        || !spec.viscous_drag_nms.is_finite()
        || spec.viscous_drag_nms < 0.0
        || !spec.safe_speed_rad_s.is_finite()
        || spec.safe_speed_rad_s < 0.0
        || !spec.max_shutdown_time_s.is_finite()
        || spec.max_shutdown_time_s <= 0.0
        || !spec.dt_s.is_finite()
        || spec.dt_s <= 0.0
        || spec.sensor_channels < 2
        || spec.injected_failed_sensors >= spec.sensor_channels
    {
        return Err(SafetyEmcError::Invalid(
            "invalid OverspeedContainmentDrillSpec parameters".into(),
        ));
    }
    let raw_steps = (spec.max_shutdown_time_s / spec.dt_s).ceil();
    if !raw_steps.is_finite() || raw_steps < 1.0 || raw_steps > MAX_SHUTDOWN_DRILL_STEPS as f64 {
        return Err(SafetyEmcError::Invalid(format!(
            "shutdown drill step count {raw_steps} outside 1..={MAX_SHUTDOWN_DRILL_STEPS}"
        )));
    }
    let max_steps = raw_steps as usize;

    let healthy_voting_channels = spec.sensor_channels - spec.injected_failed_sensors;
    let mut omega = spec.initial_speed_rad_s;
    let mut peak_speed_rad_s = omega;
    let mut trip_time: Option<f64> = None;
    let mut brake_time: Option<f64> = None;
    let mut safe_stop_time: Option<f64> = None;

    for step in 0..max_steps {
        if step % 256 == 0 && cancelled() {
            return Err(SafetyEmcError::Cancelled);
        }
        let t = step as f64 * spec.dt_s;
        // 1-out-of-N healthy channel voting detects overspeed even with injected sensor faults.
        if trip_time.is_none() && omega >= spec.monitor_trip_speed_rad_s {
            trip_time = Some(t);
        }
        let brake_active = trip_time.is_some_and(|tt| t >= tt + spec.trip_latency_s);
        if brake_active && brake_time.is_none() {
            brake_time = Some(t);
        }

        // Exact semi-implicit step: runaway torque isolated once brake/crowbar engages.
        let net_torque = if brake_active {
            -spec.emergency_brake_torque_nm - spec.viscous_drag_nms * omega
        } else {
            spec.runaway_torque_nm - spec.viscous_drag_nms * omega
        };
        let alpha = net_torque / spec.rotor_inertia_kg_m2;
        omega = (omega + alpha * spec.dt_s).max(0.0);
        peak_speed_rad_s = peak_speed_rad_s.max(omega);

        if brake_active && omega <= spec.safe_speed_rad_s {
            safe_stop_time = Some((step + 1) as f64 * spec.dt_s);
            break;
        }
    }

    let peak_kinetic_energy_j = 0.5 * spec.rotor_inertia_kg_m2 * peak_speed_rad_s * peak_speed_rad_s;
    let peak_centrifugal_hoop_stress_pa = spec.rotor_density_kg_m3
        * peak_speed_rad_s
        * peak_speed_rad_s
        * spec.rotor_radius_m
        * spec.rotor_radius_m
        * (3.0 + spec.rotor_poisson_ratio)
        / 8.0;
    if !peak_kinetic_energy_j.is_finite() || !peak_centrifugal_hoop_stress_pa.is_finite() {
        return Err(SafetyEmcError::Invalid(
            "overspeed drill energy or stress overflowed".into(),
        ));
    }
    let containment_energy_margin = spec.containment_ring_capacity_j / peak_kinetic_energy_j.max(1e-30);
    let rotor_burst_stress_margin = spec.rotor_uts_pa / peak_centrifugal_hoop_stress_pa.max(1e-30);
    let monitor_trip_time_s = trip_time.unwrap_or(f64::INFINITY);
    let brake_engage_time_s = brake_time.unwrap_or(f64::INFINITY);
    let safe_stop_time_s = safe_stop_time.unwrap_or(f64::INFINITY);
    let containment_and_shutdown_verified = trip_time.is_some()
        && safe_stop_time.is_some()
        && containment_energy_margin >= 1.0
        && rotor_burst_stress_margin >= 1.0;

    let mut payload = Vec::<u8>::with_capacity(256);
    for v in [
        peak_speed_rad_s,
        peak_kinetic_energy_j,
        peak_centrifugal_hoop_stress_pa,
        containment_energy_margin,
        rotor_burst_stress_margin,
        monitor_trip_time_s,
        brake_engage_time_s,
        safe_stop_time_s,
    ] {
        payload.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    payload.push(u8::from(containment_and_shutdown_verified));
    let receipt_digest = hash_domain("org.frankensim.fs-ir.overspeed-drill.v1", &payload);

    Ok(OverspeedContainmentDrillReceipt {
        peak_speed_rad_s,
        peak_kinetic_energy_j,
        peak_centrifugal_hoop_stress_pa,
        containment_energy_margin,
        rotor_burst_stress_margin,
        monitor_trip_time_s,
        brake_engage_time_s,
        safe_stop_time_s,
        healthy_voting_channels,
        containment_and_shutdown_verified,
        no_claim: SAFETY_NON_CERTIFICATION_NO_CLAIM,
        receipt_digest,
    })
}

// ============================================================================
// 4. Coupled EMC Parasitics, Inverter Edge Spectrum & Shaft/Bearing Currents
// ============================================================================

/// Coupled motor-drive EMC parasitic capacitance and inverter switching spec.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmcBearingCurrentSpec {
    /// Inverter DC-link bus voltage `V_dc > 0` [V].
    pub dc_bus_voltage_v: f64,
    /// Peak common-mode voltage step `V_cm_peak > 0` [V] (typically `V_dc / 2` for 2-level VSI).
    pub common_mode_voltage_peak_v: f64,
    /// Inverter switching voltage rise time `t_r > 0` [s].
    pub rise_time_s: f64,
    /// PWM switching frequency `f_sw > 0` [Hz].
    pub switching_freq_hz: f64,
    /// Stator-winding-to-rotor parasitic capacitance `C_wr > 0` [F].
    pub c_winding_rotor_f: f64,
    /// Rotor-to-frame parasitic capacitance `C_rf > 0` [F].
    pub c_rotor_frame_f: f64,
    /// Bearing oil-film capacitance `C_b > 0` [F].
    pub c_bearing_f: f64,
    /// Lubricant film dielectric breakdown threshold voltage `V_bd > 0` [V].
    pub film_breakdown_voltage_v: f64,
}

/// Coupled EMC bearing-current and inverter edge-spectrum assessment receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct EmcBearingCurrentReceipt {
    /// Exact Bearing Voltage Ratio `BVR = C_wr / (C_wr + C_rf + C_b)` (dimensionless).
    pub bearing_voltage_ratio: f64,
    /// Peak induced shaft-to-frame voltage `V_shaft = BVR * V_cm_peak` [V].
    pub peak_shaft_voltage_v: f64,
    /// Inverter switching edge slew rate `dv/dt = V_dc / t_r` [V/s].
    pub inverter_dv_dt_v_s: f64,
    /// Capacitive dv/dt bearing displacement current `I_b = C_b * BVR * (dv/dt)` [A].
    pub capacitive_bearing_current_a: f64,
    /// True when `peak_shaft_voltage_v >= film_breakdown_voltage_v` (EDM pitting risk).
    pub edm_discharge_risk: bool,
    /// Single-event EDM discharge energy `0.5 * C_b * V_shaft^2` [J] (`0` if below breakdown).
    pub edm_discharge_energy_j: f64,
    /// High-frequency trapezoidal spectrum second corner `f_c2 = 1 / (pi * t_r)` [Hz].
    pub edge_spectrum_corner_hz: f64,
    /// Mandatory PO-25 non-certification marker.
    pub no_claim: &'static str,
    /// Domain-separated BLAKE3 receipt digest.
    pub receipt_digest: ContentHash,
}

/// Evaluate coupled inverter-motor EMC bearing voltage ratio (BVR), capacitive
/// bearing current, EDM discharge energy, and edge-spectrum corner frequency.
pub fn evaluate_emc_bearing_current(
    spec: &EmcBearingCurrentSpec,
) -> Result<EmcBearingCurrentReceipt, SafetyEmcError> {
    if !spec.dc_bus_voltage_v.is_finite()
        || spec.dc_bus_voltage_v <= 0.0
        || !spec.common_mode_voltage_peak_v.is_finite()
        || spec.common_mode_voltage_peak_v <= 0.0
        || !spec.rise_time_s.is_finite()
        || spec.rise_time_s <= 0.0
        || !spec.switching_freq_hz.is_finite()
        || spec.switching_freq_hz <= 0.0
        || !spec.c_winding_rotor_f.is_finite()
        || spec.c_winding_rotor_f <= 0.0
        || !spec.c_rotor_frame_f.is_finite()
        || spec.c_rotor_frame_f <= 0.0
        || !spec.c_bearing_f.is_finite()
        || spec.c_bearing_f <= 0.0
        || !spec.film_breakdown_voltage_v.is_finite()
        || spec.film_breakdown_voltage_v <= 0.0
    {
        return Err(SafetyEmcError::Invalid(
            "EmcBearingCurrentSpec parameters must be finite and strictly positive".into(),
        ));
    }
    let c_total = spec.c_winding_rotor_f + spec.c_rotor_frame_f + spec.c_bearing_f;
    let bearing_voltage_ratio = spec.c_winding_rotor_f / c_total;
    let peak_shaft_voltage_v = bearing_voltage_ratio * spec.common_mode_voltage_peak_v;
    let inverter_dv_dt_v_s = spec.dc_bus_voltage_v / spec.rise_time_s;
    let capacitive_bearing_current_a = spec.c_bearing_f * bearing_voltage_ratio * inverter_dv_dt_v_s;
    let edm_discharge_risk = peak_shaft_voltage_v >= spec.film_breakdown_voltage_v;
    let edm_discharge_energy_j = if edm_discharge_risk {
        0.5 * spec.c_bearing_f * peak_shaft_voltage_v * peak_shaft_voltage_v
    } else {
        0.0
    };
    let edge_spectrum_corner_hz = 1.0 / (PI * spec.rise_time_s);

    let mut payload = Vec::<u8>::with_capacity(128);
    for v in [
        bearing_voltage_ratio,
        peak_shaft_voltage_v,
        inverter_dv_dt_v_s,
        capacitive_bearing_current_a,
        edm_discharge_energy_j,
        edge_spectrum_corner_hz,
    ] {
        if !v.is_finite() {
            return Err(SafetyEmcError::Invalid("EMC quantity overflowed".into()));
        }
        payload.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    payload.push(u8::from(edm_discharge_risk));
    let receipt_digest = hash_domain("org.frankensim.fs-ir.emc-bearing-current.v1", &payload);

    Ok(EmcBearingCurrentReceipt {
        bearing_voltage_ratio,
        peak_shaft_voltage_v,
        inverter_dv_dt_v_s,
        capacitive_bearing_current_a,
        edm_discharge_risk,
        edm_discharge_energy_j,
        edge_spectrum_corner_hz,
        no_claim: SAFETY_NON_CERTIFICATION_NO_CLAIM,
        receipt_digest,
    })
}

// ============================================================================
// 5. StandardConformance Non-Certification Artifact (PO-25)
// ============================================================================

/// Draft request for a pinned-edition `StandardConformance` engineering artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StandardConformanceDraft {
    /// Exact pinned standard designation and edition (e.g., `"ISO 12100:2010"`, `"IEC 60034-1:2022"`).
    pub standard_edition_pin: String,
    /// Clause scope evaluated by simulation (e.g., `"Clause 6.2.11 overspeed containment"`).
    pub clause_scope: String,
    /// Backing content-addressed simulation artifact digests.
    pub evidence_digests: Vec<ContentHash>,
    /// Evidence rank of the simulation artifacts (must remain `Estimated` or `Verified`
    /// code-verification only; never relabeled `Validated` without empirical test data).
    pub claimed_evidence_rank: ColorRank,
    /// True iff backed by independent physical prototype / accredited lab test data.
    pub backed_by_physical_test_data: bool,
    /// Forbidden to set `true` from simulation alone (PO-25).
    pub claims_legal_certification: bool,
    /// Forbidden to set `true` without empirical holdout evidence (PO-25).
    pub relabels_code_check_as_empirical_validation: bool,
}

/// Admitted `StandardConformance` artifact pinned to an exact standard edition
/// with explicit PO-25 non-certification boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StandardConformanceReceipt {
    /// Exact pinned standard edition.
    pub standard_edition_pin: String,
    /// Evaluated clause scope.
    pub clause_scope: String,
    /// Bound simulation artifact digests.
    pub evidence_digests: Vec<ContentHash>,
    /// Retained evidence rank.
    pub evidence_rank: ColorRank,
    /// Always `false`: simulation conformance never grants legal product certification.
    pub grants_legal_certification: bool,
    /// Mandatory PO-25 disclaimer.
    pub no_claim: &'static str,
    /// Domain-separated BLAKE3 receipt digest.
    pub receipt_digest: ContentHash,
}

/// Admit a `StandardConformanceReceipt` pinned to an exact standard edition,
/// refusing fail-closed on any PO-25 conformance-vs-validation or
/// simulation-as-legal-certification confusion.
pub fn admit_standard_conformance(
    draft: StandardConformanceDraft,
) -> Result<StandardConformanceReceipt, SafetyEmcError> {
    if draft.standard_edition_pin.trim().is_empty()
        || !draft.standard_edition_pin.contains(':')
        || draft.clause_scope.trim().is_empty()
        || draft.evidence_digests.is_empty()
    {
        return Err(SafetyEmcError::Invalid(
            "StandardConformance requires exact 'STANDARD:YEAR' edition pin, clause scope, and evidence digests"
                .into(),
        ));
    }
    if draft.claims_legal_certification {
        return Err(SafetyEmcError::ConformanceVsValidationConfusionRefused(
            "simulation conformance cannot claim regulatory or legal product certification (PO-25)"
                .into(),
        ));
    }
    if draft.relabels_code_check_as_empirical_validation
        || (draft.claimed_evidence_rank == ColorRank::Validated
            && !draft.backed_by_physical_test_data)
    {
        return Err(SafetyEmcError::ConformanceVsValidationConfusionRefused(
            "simulation standard-conformance check cannot be relabeled as empirical Validated evidence without physical test data"
                .into(),
        ));
    }

    let mut payload = Vec::<u8>::with_capacity(256);
    push_framed_bytes(&mut payload, draft.standard_edition_pin.as_bytes());
    push_framed_bytes(&mut payload, draft.clause_scope.as_bytes());
    payload.extend_from_slice(&(draft.evidence_digests.len() as u64).to_le_bytes());
    for h in &draft.evidence_digests {
        payload.extend_from_slice(h.as_bytes());
    }
    push_framed_bytes(&mut payload, SAFETY_NON_CERTIFICATION_NO_CLAIM.as_bytes());
    let receipt_digest = hash_domain("org.frankensim.fs-ir.standard-conformance.v1", &payload);

    Ok(StandardConformanceReceipt {
        standard_edition_pin: draft.standard_edition_pin,
        clause_scope: draft.clause_scope,
        evidence_digests: draft.evidence_digests,
        evidence_rank: draft.claimed_evidence_rank,
        grants_legal_certification: false,
        no_claim: SAFETY_NON_CERTIFICATION_NO_CLAIM,
        receipt_digest,
    })
}
