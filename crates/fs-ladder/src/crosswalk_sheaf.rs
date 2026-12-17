//! `ModelCrosswalk`, `FidelitySheaf`, anti-thrashing router audit, and
//! `ProofCarryingMachineTwin` for `frankensim-ext-fidelity-crosswalk-t2td`.
//!
//! This module composes directly over [`crate::FidelityGraph`] and
//! [`fs_evidence::ColorRank`] to turn multi-fidelity selection into a bounded,
//! audited, replayable planning problem:
//! - [`evaluate_model_crosswalk`]: records whether two model representations
//!   commute on conserved quantities and QoIs by measuring the exact naturality
//!   defect (never hand-waved calibration) and hashing the receipt with
//!   domain-separated BLAKE3.
//! - [`solve_fidelity_sheaf`]: selects locally admissible models across
//!   operating-regime/spacetime cells, checks glueing compatibility across every
//!   adjacent cell overlap, detects [`SheafObstruction`]s when adjacent cells
//!   cannot close conservation or error budgets, triggers bounded model
//!   escalation along [`FidelityGraph`] edges (or refuses fail-closed), and
//!   strictly enforces evidence monotonicity (`ColorRank` can never be silently
//!   strengthened by routing).
//! - [`audit_router_trajectory`] & [`compare_router_vs_fixed_fidelity`]: enforce
//!   anti-thrashing dwell/switch limits and the strict activation/kill metric
//!   against a fixed-fidelity baseline replay.
//! - [`ProofCarryingMachineTwin`]: content-addressed twin snapshot binding
//!   geometry, material/process posterior, controller, model graph, sensor
//!   history, receipts, unresolved discrepancies, downstream-only provenance
//!   invalidation on new measurements, and deterministic OED next-test ranking.

#![forbid(unsafe_code)]

use crate::{
    EdgeEvidenceResolver, FidelityGraph, FidelityGraphId, ModelId, QueryContext, QueryRefusal,
    TransferRef,
};
use core::fmt;
use fs_blake3::{ContentHash, hash_domain};
use fs_evidence::ColorRank;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Explicit no-claim marker on every [`ModelCrosswalkReceipt`]: commutation at
/// one operating state is local measured evidence, never global equivalence.
pub const CROSSWALK_LOCAL_NO_CLAIM: &str =
    "ModelCrosswalk/LocalMeasuredNaturalityOnly:NotGlobalModelEquivalence";

/// Explicit no-claim marker on routed sections: routing allocates compute
/// without minting physical validation or elevating evidence authority.
pub const SHEAF_ROUTER_NO_CLAIM: &str =
    "FidelitySheafRouter/NoSilentEvidenceElevation:ComputeRoutingDoesNotValidatePhysics";

/// Maximum quantities compared in one [`ModelCrosswalkSpec`].
pub const MAX_CROSSWALK_QUANTITIES: usize = 256;
/// Maximum operating-regime / spacetime cells in one [`FidelitySheafProblem`].
pub const MAX_SHEAF_CELLS: usize = 256;
/// Maximum overlap adjacency edges in one [`FidelitySheafProblem`].
pub const MAX_SHEAF_OVERLAPS: usize = 1024;
/// Maximum trajectory steps audited by [`audit_router_trajectory`].
pub const MAX_ROUTER_TRAJECTORY_STEPS: usize = 65_536;
/// Maximum claim nodes retained inside one [`ProofCarryingMachineTwin`].
pub const MAX_TWIN_CLAIMS: usize = 4_096;

/// Explicit typed refusal surface for crosswalk, sheaf routing, and twin ops.
#[derive(Debug, Clone, PartialEq)]
pub enum CrosswalkSheafError {
    /// Invalid scalar, empty required collection, non-finite value, or cap breach.
    Invalid(String),
    /// Source and target quantity names or declared units do not match.
    UnitOrNameMismatch {
        /// Quantity slot index or name where mismatch occurred.
        name: String,
        /// Source unit tag.
        source_unit: String,
        /// Target unit tag.
        target_unit: String,
    },
    /// Evidence monotonicity violation: claimed output rank exceeds the weakest
    /// admitted input cell or baseline rank.
    EvidenceLaunderingRefused {
        /// Weakest admissible rank present in the routed inputs.
        max_admissible_rank: ColorRank,
        /// Higher rank improperly claimed by the caller/router.
        claimed_rank: ColorRank,
    },
    /// Neighboring sheaf cells could not glue compatibly within declared
    /// naturality/conservation budgets even after bounded escalation.
    UnresolvedObstruction {
        /// Ordered list of remaining glueing obstructions.
        obstructions: Vec<SheafObstruction>,
    },
    /// Underlying [`FidelityGraph`] refused selection on a cell.
    GraphQueryRefused {
        /// Cell identifier where selection failed.
        cell_id: String,
        /// Refusal reported by [`FidelityGraph`].
        refusal: QueryRefusal,
    },
    /// Router trajectory violated minimum dwell or maximum switch-rate limits.
    ThrashDetected {
        /// Cell identifier that thrashed.
        cell_id: String,
        /// Measured switch count in the evaluated window.
        switches: usize,
        /// Shortest dwell length observed between transitions.
        min_observed_dwell: usize,
    },
    /// Cyclic claim dependency graph inside [`ProofCarryingMachineTwin`].
    CyclicClaimGraph {
        /// Claim node involved in the cycle.
        claim_id: String,
    },
    /// Caller requested cooperative cancellation.
    Cancelled,
}

impl fmt::Display for CrosswalkSheafError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(msg) => write!(f, "crosswalk/sheaf invalid input: {msg}"),
            Self::UnitOrNameMismatch {
                name,
                source_unit,
                target_unit,
            } => write!(
                f,
                "crosswalk unit/name mismatch on '{name}': source '{source_unit}' vs target '{target_unit}'"
            ),
            Self::EvidenceLaunderingRefused {
                max_admissible_rank,
                claimed_rank,
            } => write!(
                f,
                "evidence monotonicity refused: claimed {claimed_rank:?} exceeds admissible {max_admissible_rank:?}"
            ),
            Self::UnresolvedObstruction { obstructions } => write!(
                f,
                "fidelity sheaf has {} unresolved glueing obstruction(s)",
                obstructions.len()
            ),
            Self::GraphQueryRefused { cell_id, refusal } => {
                write!(f, "cell '{cell_id}' fidelity graph query refused: {refusal}")
            }
            Self::ThrashDetected {
                cell_id,
                switches,
                min_observed_dwell,
            } => write!(
                f,
                "router thrash detected on cell '{cell_id}' (switches={switches}, min_dwell={min_observed_dwell})"
            ),
            Self::CyclicClaimGraph { claim_id } => {
                write!(f, "proof-carrying twin claim DAG contains cycle at '{claim_id}'")
            }
            Self::Cancelled => f.write_str("crosswalk/sheaf evaluation cancelled"),
        }
    }
}

impl std::error::Error for CrosswalkSheafError {}

/// Explicit monotonic numeric order for [`ColorRank`] without relying on
/// implicit Rust enum discriminants.
#[must_use]
pub const fn color_rank_order(rank: ColorRank) -> u8 {
    match rank {
        ColorRank::Estimated => 0,
        ColorRank::Validated => 1,
        ColorRank::Verified => 2,
    }
}

/// Weakest-link meet of two evidence ranks.
#[must_use]
pub const fn weakest_rank(a: ColorRank, b: ColorRank) -> ColorRank {
    if color_rank_order(a) <= color_rank_order(b) {
        a
    } else {
        b
    }
}

/// Enforce evidence monotonicity: a composite/routed claim may never exceed
/// the weakest input evidence rank.
pub fn enforce_evidence_monotonicity(
    input_ranks: &[ColorRank],
    claimed_rank: ColorRank,
) -> Result<ColorRank, CrosswalkSheafError> {
    if input_ranks.is_empty() {
        return Err(CrosswalkSheafError::Invalid(
            "evidence monotonicity check requires at least one input rank".into(),
        ));
    }
    let mut bound = ColorRank::Verified;
    for &r in input_ranks {
        bound = weakest_rank(bound, r);
    }
    if color_rank_order(claimed_rank) > color_rank_order(bound) {
        return Err(CrosswalkSheafError::EvidenceLaunderingRefused {
            max_admissible_rank: bound,
            claimed_rank,
        });
    }
    Ok(bound)
}

// ============================================================================
// 1. ModelCrosswalk — Measured Naturality Defect on Conserved Quantities & QoIs
// ============================================================================

/// Kind of physical or decision quantity audited by a [`ModelCrosswalkSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CrosswalkQuantityKind {
    /// Strict conservation invariant (mass, momentum, energy, charge, species).
    Conserved,
    /// Decision-relevant quantity of interest.
    Qoi,
}

/// Single measured value with explicit name, kind, unit, and tolerance.
#[derive(Debug, Clone, PartialEq)]
pub struct MeasuredQuantity {
    /// Stable quantity name (e.g., `"total_mass"`, `"total_energy"`, `"peak_pressure"`).
    pub name: String,
    /// Conserved invariant vs decision QoI.
    pub kind: CrosswalkQuantityKind,
    /// Explicit physical unit tag (must match verbatim between source and target).
    pub unit: String,
    /// Measured finite scalar value in `unit`.
    pub value: f64,
    /// Maximum admitted absolute defect `|target - source|` in `unit` (`>= 0`).
    pub abs_tolerance: f64,
    /// Maximum admitted relative defect `|target - source| / max(|source|, |target|, 1e-30)` (`>= 0`).
    pub rel_tolerance: f64,
}

/// Specification of one directed crosswalk evaluation between two model
/// representations with explicit state projection/lifting artifact identities.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelCrosswalkSpec {
    /// Source (typically coarser) model identity.
    pub source_model: ModelId,
    /// Target (typically finer or alternative) model identity.
    pub target_model: ModelId,
    /// Content-addressed identity of the state lifting/prolongation map.
    pub lifting_map: TransferRef,
    /// Content-addressed identity of the state projection/restriction map.
    pub projection_map: TransferRef,
    /// Operating-regime / case tag where commutation was measured.
    pub operating_label: String,
}

/// Per-quantity measured naturality defect row.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantityDefectRow {
    /// Quantity name.
    pub name: String,
    /// Conserved vs QoI role.
    pub kind: CrosswalkQuantityKind,
    /// Physical unit tag.
    pub unit: String,
    /// Source model value.
    pub source_value: f64,
    /// Target model value.
    pub target_value: f64,
    /// Absolute naturality defect `|target - source|`.
    pub abs_defect: f64,
    /// Relative naturality defect `|target - source| / max(|source|, |target|, 1e-30)`.
    pub rel_defect: f64,
    /// True iff `abs_defect <= abs_tolerance && rel_defect <= rel_tolerance`.
    pub within_tolerance: bool,
}

/// Immutable, content-addressed receipt recording measured commutation between
/// two model representations at one operating point.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelCrosswalkReceipt {
    /// Governing crosswalk specification.
    pub spec: ModelCrosswalkSpec,
    /// Per-quantity measured naturality defects (sorted deterministically by name).
    pub rows: Vec<QuantityDefectRow>,
    /// Worst relative naturality defect across all `Conserved` rows.
    pub max_conserved_rel_defect: f64,
    /// Worst relative naturality defect across all `Qoi` rows.
    pub max_qoi_rel_defect: f64,
    /// True iff every conserved and QoI row closed within its declared tolerances.
    pub commutes_within_tolerance: bool,
    /// Weakest-link evidence rank admitted for this comparison.
    pub evidence_rank: ColorRank,
    /// Explicit local-only no-claim boundary.
    pub no_claim: &'static str,
    /// Domain-separated BLAKE3 receipt digest.
    pub receipt_digest: ContentHash,
}

fn push_framed_bytes(buf: &mut Vec<u8>, bytes: &[u8]) {
    buf.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    buf.extend_from_slice(bytes);
}

fn validate_measured_quantity(q: &MeasuredQuantity) -> Result<(), CrosswalkSheafError> {
    if q.name.trim().is_empty() || q.unit.trim().is_empty() {
        return Err(CrosswalkSheafError::Invalid(
            "measured quantity name and unit must be non-empty".into(),
        ));
    }
    if !q.value.is_finite()
        || !q.abs_tolerance.is_finite()
        || q.abs_tolerance < 0.0
        || !q.rel_tolerance.is_finite()
        || q.rel_tolerance < 0.0
    {
        return Err(CrosswalkSheafError::Invalid(format!(
            "non-finite or negative tolerance/value in quantity '{}'",
            q.name
        )));
    }
    Ok(())
}

/// Evaluate measured naturality defects between `source_quantities` and
/// `target_quantities`, refusing mismatched units/names, non-finite scalars,
/// empty comparisons, or cancellation fail-closed.
pub fn evaluate_model_crosswalk(
    spec: ModelCrosswalkSpec,
    source_quantities: &[MeasuredQuantity],
    target_quantities: &[MeasuredQuantity],
    source_rank: ColorRank,
    target_rank: ColorRank,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<ModelCrosswalkReceipt, CrosswalkSheafError> {
    if cancelled() {
        return Err(CrosswalkSheafError::Cancelled);
    }
    if spec.operating_label.trim().is_empty() {
        return Err(CrosswalkSheafError::Invalid(
            "crosswalk operating_label must be non-empty".into(),
        ));
    }
    if source_quantities.is_empty()
        || source_quantities.len() != target_quantities.len()
        || source_quantities.len() > MAX_CROSSWALK_QUANTITIES
    {
        return Err(CrosswalkSheafError::Invalid(
            "crosswalk requires matching non-empty quantity sets within MAX_CROSSWALK_QUANTITIES"
                .into(),
        ));
    }

    let mut src_map = BTreeMap::<String, &MeasuredQuantity>::new();
    for q in source_quantities {
        validate_measured_quantity(q)?;
        if src_map.insert(q.name.clone(), q).is_some() {
            return Err(CrosswalkSheafError::Invalid(format!(
                "duplicate source crosswalk quantity '{}'",
                q.name
            )));
        }
    }
    let mut tgt_map = BTreeMap::<String, &MeasuredQuantity>::new();
    for q in target_quantities {
        validate_measured_quantity(q)?;
        if tgt_map.insert(q.name.clone(), q).is_some() {
            return Err(CrosswalkSheafError::Invalid(format!(
                "duplicate target crosswalk quantity '{}'",
                q.name
            )));
        }
    }

    let mut rows = Vec::with_capacity(src_map.len());
    let mut max_conserved_rel_defect = 0.0_f64;
    let mut max_qoi_rel_defect = 0.0_f64;
    let mut commutes_within_tolerance = true;
    let mut payload = Vec::<u8>::with_capacity(1024);
    payload.extend_from_slice(spec.source_model.as_bytes());
    payload.extend_from_slice(spec.target_model.as_bytes());
    payload.extend_from_slice(spec.lifting_map.as_bytes());
    payload.extend_from_slice(spec.projection_map.as_bytes());
    push_framed_bytes(&mut payload, spec.operating_label.as_bytes());

    for (name, sq) in &src_map {
        if cancelled() {
            return Err(CrosswalkSheafError::Cancelled);
        }
        let Some(tq) = tgt_map.get(name) else {
            return Err(CrosswalkSheafError::UnitOrNameMismatch {
                name: name.clone(),
                source_unit: sq.unit.clone(),
                target_unit: "<missing>".into(),
            });
        };
        if sq.unit != tq.unit || sq.kind != tq.kind {
            return Err(CrosswalkSheafError::UnitOrNameMismatch {
                name: name.clone(),
                source_unit: sq.unit.clone(),
                target_unit: tq.unit.clone(),
            });
        }
        let abs_defect = (tq.value - sq.value).abs();
        let scale = sq.value.abs().max(tq.value.abs()).max(1.0e-30);
        let rel_defect = abs_defect / scale;
        if !abs_defect.is_finite() || !rel_defect.is_finite() {
            return Err(CrosswalkSheafError::Invalid(format!(
                "crosswalk defect overflowed on quantity '{name}'"
            )));
        }
        let abs_tol = sq.abs_tolerance.min(tq.abs_tolerance);
        let rel_tol = sq.rel_tolerance.min(tq.rel_tolerance);
        let within_tolerance = abs_defect <= abs_tol && rel_defect <= rel_tol;
        commutes_within_tolerance &= within_tolerance;
        match sq.kind {
            CrosswalkQuantityKind::Conserved => {
                max_conserved_rel_defect = max_conserved_rel_defect.max(rel_defect);
            }
            CrosswalkQuantityKind::Qoi => {
                max_qoi_rel_defect = max_qoi_rel_defect.max(rel_defect);
            }
        }
        push_framed_bytes(&mut payload, name.as_bytes());
        push_framed_bytes(&mut payload, sq.unit.as_bytes());
        payload.extend_from_slice(&sq.value.to_bits().to_le_bytes());
        payload.extend_from_slice(&tq.value.to_bits().to_le_bytes());
        payload.extend_from_slice(&abs_defect.to_bits().to_le_bytes());
        payload.extend_from_slice(&rel_defect.to_bits().to_le_bytes());
        payload.push(u8::from(within_tolerance));
        rows.push(QuantityDefectRow {
            name: name.clone(),
            kind: sq.kind,
            unit: sq.unit.clone(),
            source_value: sq.value,
            target_value: tq.value,
            abs_defect,
            rel_defect,
            within_tolerance,
        });
    }

    let evidence_rank = weakest_rank(source_rank, target_rank);
    payload.push(color_rank_order(evidence_rank));
    let receipt_digest = hash_domain("org.frankensim.fs-ladder.model-crosswalk.v1", &payload);

    Ok(ModelCrosswalkReceipt {
        spec,
        rows,
        max_conserved_rel_defect,
        max_qoi_rel_defect,
        commutes_within_tolerance,
        evidence_rank,
        no_claim: CROSSWALK_LOCAL_NO_CLAIM,
        receipt_digest,
    })
}

// ============================================================================
// 2. FidelitySheaf — Regime/Spacetime Section Selection, Obstruction & Escalation
// ============================================================================

/// One operating-regime / spacetime cell in a [`FidelitySheafProblem`].
#[derive(Debug, Clone)]
pub struct SheafCell {
    /// Stable cell identifier (e.g., `"intake_plenum"`, `"exhaust_shock_zone"`).
    pub cell_id: String,
    /// Starting model node in the [`FidelityGraph`] for this cell.
    pub start_model: ModelId,
    /// Contextual query (QoI, regime coordinates, cost budget, max discrepancy).
    pub context: QueryContext,
    /// Evidence authority rank of this cell's resolved model evidence.
    pub evidence_rank: ColorRank,
}

/// Glueing overlap between two neighboring sheaf cells.
#[derive(Debug, Clone, PartialEq)]
pub struct SheafOverlap {
    /// First cell identifier.
    pub cell_a: String,
    /// Second cell identifier.
    pub cell_b: String,
    /// Maximum allowed conserved-quantity relative naturality defect across the boundary.
    pub max_conserved_rel_defect: f64,
    /// Maximum allowed QoI relative naturality defect across the boundary.
    pub max_qoi_rel_defect: f64,
}

/// Measured glueing obstruction between two neighboring sheaf cells whose
/// assigned models do not compatibly commute within budget.
#[derive(Debug, Clone, PartialEq)]
pub struct SheafObstruction {
    /// First cell identifier.
    pub cell_a: String,
    /// Second cell identifier.
    pub cell_b: String,
    /// Assigned model on `cell_a`.
    pub model_a: ModelId,
    /// Assigned model on `cell_b`.
    pub model_b: ModelId,
    /// Measured conserved-quantity defect (`INFINITY` if no crosswalk exists).
    pub measured_conserved_defect: f64,
    /// Measured QoI defect (`INFINITY` if no crosswalk exists).
    pub measured_qoi_defect: f64,
    /// Human-readable reason for obstruction.
    pub reason: String,
}

/// Recorded model escalation taken to resolve a [`SheafObstruction`].
#[derive(Debug, Clone, PartialEq)]
pub struct SheafEscalationAction {
    /// Cell upgraded to resolve an overlap obstruction.
    pub cell_id: String,
    /// Previous assigned model.
    pub from_model: ModelId,
    /// Upgraded model selected to restore sheaf glueing.
    pub to_model: ModelId,
    /// Overlap neighbor that triggered escalation.
    pub obstructing_neighbor: String,
}

/// Complete sheaf routing problem over a [`FidelityGraph`].
#[derive(Debug, Clone)]
pub struct FidelitySheafProblem {
    /// Cells requiring local model assignment.
    pub cells: Vec<SheafCell>,
    /// Adjacency overlaps enforcing compatible state/conservation glueing.
    pub overlaps: Vec<SheafOverlap>,
    /// Claimed evidence rank for the routed whole-machine section (checked
    /// strictly against weakest input rank to prevent laundering).
    pub claimed_section_rank: ColorRank,
    /// Whether obstruction resolution may escalate mismatched cells to match
    /// a higher-fidelity neighbor along admitted graph edges.
    pub allow_obstruction_escalation: bool,
}

/// Solved, content-addressed [`FidelitySheaf`] section receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct FidelitySheafReceipt {
    /// Governing fidelity graph identity.
    pub graph_id: FidelityGraphId,
    /// Final model assignment per cell (sorted deterministically by `cell_id`).
    pub section: BTreeMap<String, ModelId>,
    /// Initial pre-escalation obstructions detected on the raw local selection.
    pub initial_obstructions: Vec<SheafObstruction>,
    /// Escalations executed to clear obstructions.
    pub escalations: Vec<SheafEscalationAction>,
    /// Verified evidence rank of the glued section (`<= weakest cell rank`).
    pub section_evidence_rank: ColorRank,
    /// Explicit no-claim boundary.
    pub no_claim: &'static str,
    /// Domain-separated BLAKE3 receipt digest.
    pub receipt_digest: ContentHash,
}

fn find_crosswalk<'a>(
    crosswalks: &'a [ModelCrosswalkReceipt],
    a: ModelId,
    b: ModelId,
) -> Option<&'a ModelCrosswalkReceipt> {
    crosswalks.iter().find(|cw| {
        (cw.spec.source_model == a && cw.spec.target_model == b)
            || (cw.spec.source_model == b && cw.spec.target_model == a)
    })
}

fn inspect_overlaps(
    section: &BTreeMap<String, ModelId>,
    overlaps: &[SheafOverlap],
    crosswalks: &[ModelCrosswalkReceipt],
) -> Vec<SheafObstruction> {
    let mut obstructions = Vec::new();
    for ov in overlaps {
        let Some(&ma) = section.get(&ov.cell_a) else {
            continue;
        };
        let Some(&mb) = section.get(&ov.cell_b) else {
            continue;
        };
        if ma == mb {
            continue;
        }
        match find_crosswalk(crosswalks, ma, mb) {
            None => obstructions.push(SheafObstruction {
                cell_a: ov.cell_a.clone(),
                cell_b: ov.cell_b.clone(),
                model_a: ma,
                model_b: mb,
                measured_conserved_defect: f64::INFINITY,
                measured_qoi_defect: f64::INFINITY,
                reason: "no admitted ModelCrosswalk between adjacent cell models".into(),
            }),
            Some(cw) => {
                if !cw.commutes_within_tolerance
                    || cw.max_conserved_rel_defect > ov.max_conserved_rel_defect
                    || cw.max_qoi_rel_defect > ov.max_qoi_rel_defect
                {
                    obstructions.push(SheafObstruction {
                        cell_a: ov.cell_a.clone(),
                        cell_b: ov.cell_b.clone(),
                        model_a: ma,
                        model_b: mb,
                        measured_conserved_defect: cw.max_conserved_rel_defect,
                        measured_qoi_defect: cw.max_qoi_rel_defect,
                        reason: format!(
                            "crosswalk defect exceeded overlap budget (cons={:.3e} > {:.3e} or qoi={:.3e} > {:.3e})",
                            cw.max_conserved_rel_defect,
                            ov.max_conserved_rel_defect,
                            cw.max_qoi_rel_defect,
                            ov.max_qoi_rel_defect
                        ),
                    });
                }
            }
        }
    }
    obstructions
}

/// Solve local model assignment across sheaf cells, check overlap glueing
/// against measured [`ModelCrosswalkReceipt`]s, escalate obstructed cells along
/// admitted [`FidelityGraph`] edges when allowed, and enforce evidence
/// monotonicity fail-closed.
pub fn solve_fidelity_sheaf<R: EdgeEvidenceResolver>(
    graph: &FidelityGraph,
    problem: &FidelitySheafProblem,
    resolver: &R,
    crosswalks: &[ModelCrosswalkReceipt],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<FidelitySheafReceipt, CrosswalkSheafError> {
    if cancelled() {
        return Err(CrosswalkSheafError::Cancelled);
    }
    if problem.cells.is_empty() || problem.cells.len() > MAX_SHEAF_CELLS {
        return Err(CrosswalkSheafError::Invalid(
            "sheaf requires 1..=MAX_SHEAF_CELLS cells".into(),
        ));
    }
    if problem.overlaps.len() > MAX_SHEAF_OVERLAPS {
        return Err(CrosswalkSheafError::Invalid(
            "sheaf overlaps exceed MAX_SHEAF_OVERLAPS".into(),
        ));
    }

    let mut cell_map = BTreeMap::<String, &SheafCell>::new();
    let mut input_ranks = Vec::with_capacity(problem.cells.len());
    for cell in &problem.cells {
        if cell.cell_id.trim().is_empty() {
            return Err(CrosswalkSheafError::Invalid(
                "sheaf cell_id must be non-empty".into(),
            ));
        }
        if cell_map.insert(cell.cell_id.clone(), cell).is_some() {
            return Err(CrosswalkSheafError::Invalid(format!(
                "duplicate sheaf cell_id '{}'",
                cell.cell_id
            )));
        }
        input_ranks.push(cell.evidence_rank);
    }
    for ov in &problem.overlaps {
        if ov.cell_a == ov.cell_b {
            return Err(CrosswalkSheafError::Invalid(format!(
                "sheaf overlap cannot connect cell '{}' to itself",
                ov.cell_a
            )));
        }
        if !cell_map.contains_key(&ov.cell_a) || !cell_map.contains_key(&ov.cell_b) {
            return Err(CrosswalkSheafError::Invalid(format!(
                "sheaf overlap references unknown cell ('{}', '{}')",
                ov.cell_a, ov.cell_b
            )));
        }
        if !ov.max_conserved_rel_defect.is_finite()
            || ov.max_conserved_rel_defect < 0.0
            || !ov.max_qoi_rel_defect.is_finite()
            || ov.max_qoi_rel_defect < 0.0
        {
            return Err(CrosswalkSheafError::Invalid(
                "sheaf overlap tolerances must be finite and >= 0".into(),
            ));
        }
    }

    let section_evidence_rank =
        enforce_evidence_monotonicity(&input_ranks, problem.claimed_section_rank)?;

    // 1. Initial local selection per cell: cheapest adequate model, falling back
    // to the reachable graph maximum within budget when the coarse start model
    // is inadequate for the cell's discrepancy tolerance.
    let mut section = BTreeMap::<String, ModelId>::new();
    for (cell_id, cell) in &cell_map {
        if cancelled() {
            return Err(CrosswalkSheafError::Cancelled);
        }
        let rec = match graph.cheapest_adequate(cell.start_model, &cell.context, resolver) {
            Ok(rec) => rec,
            Err(QueryRefusal::NoAdequateModel { .. }) => graph
                .best_model_for(cell.start_model, &cell.context, resolver)
                .map_err(|refusal| CrosswalkSheafError::GraphQueryRefused {
                    cell_id: cell_id.clone(),
                    refusal,
                })?,
            Err(refusal) => {
                return Err(CrosswalkSheafError::GraphQueryRefused {
                    cell_id: cell_id.clone(),
                    refusal,
                });
            }
        };
        section.insert(cell_id.clone(), rec.model);
    }

    // 2. Check glueing compatibility across overlaps.
    let initial_obstructions = inspect_overlaps(&section, &problem.overlaps, crosswalks);
    let mut escalations = Vec::<SheafEscalationAction>::new();

    if !initial_obstructions.is_empty() {
        if !problem.allow_obstruction_escalation {
            return Err(CrosswalkSheafError::UnresolvedObstruction {
                obstructions: initial_obstructions,
            });
        }

        // Bounded deterministic escalation: upgrade obstructed cells via `best_model_for`
        // until every overlap glues or no progress is possible.
        for _round in 0..=cell_map.len() {
            if cancelled() {
                return Err(CrosswalkSheafError::Cancelled);
            }
            let current = inspect_overlaps(&section, &problem.overlaps, crosswalks);
            if current.is_empty() {
                break;
            }
            let mut progressed = false;
            for obs in &current {
                for (target_cell_id, neighbor_id, current_model) in [
                    (&obs.cell_a, &obs.cell_b, obs.model_a),
                    (&obs.cell_b, &obs.cell_a, obs.model_b),
                ] {
                    let cell = cell_map[target_cell_id];
                    if let Ok(best) = graph.best_model_for(current_model, &cell.context, resolver) {
                        if best.model != current_model {
                            section.insert(target_cell_id.clone(), best.model);
                            escalations.push(SheafEscalationAction {
                                cell_id: target_cell_id.clone(),
                                from_model: current_model,
                                to_model: best.model,
                                obstructing_neighbor: neighbor_id.clone(),
                            });
                            progressed = true;
                        }
                    }
                }
            }
            if !progressed {
                break;
            }
        }

        let remaining = inspect_overlaps(&section, &problem.overlaps, crosswalks);
        if !remaining.is_empty() {
            return Err(CrosswalkSheafError::UnresolvedObstruction {
                obstructions: remaining,
            });
        }
    }

    // Re-check evidence monotonicity including every crosswalk actually relied upon
    // to glue distinct models across an overlap boundary.
    let mut all_ranks = input_ranks;
    for ov in &problem.overlaps {
        if let (Some(&ma), Some(&mb)) = (section.get(&ov.cell_a), section.get(&ov.cell_b)) {
            if ma != mb {
                if let Some(cw) = find_crosswalk(crosswalks, ma, mb) {
                    all_ranks.push(cw.evidence_rank);
                }
            }
        }
    }
    let section_evidence_rank =
        enforce_evidence_monotonicity(&all_ranks, problem.claimed_section_rank)?;

    let mut payload = Vec::<u8>::with_capacity(512);
    payload.extend_from_slice(graph.identity().as_bytes());
    for (cell_id, model_id) in &section {
        push_framed_bytes(&mut payload, cell_id.as_bytes());
        payload.extend_from_slice(model_id.as_bytes());
    }
    payload.push(color_rank_order(section_evidence_rank));
    let receipt_digest = hash_domain("org.frankensim.fs-ladder.fidelity-sheaf.v1", &payload);

    Ok(FidelitySheafReceipt {
        graph_id: graph.identity(),
        section,
        initial_obstructions,
        escalations,
        section_evidence_rank,
        no_claim: SHEAF_ROUTER_NO_CLAIM,
        receipt_digest,
    })
}

// ============================================================================
// 3. Anti-Thrashing Guard & Router vs Fixed-Fidelity Activation/Kill Harness
// ============================================================================

/// Hysteresis policy preventing rapid model-switching thrash.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AntiThrashPolicy {
    /// Minimum consecutive steps a newly selected model must dwell before switching again.
    pub min_dwell_steps: usize,
    /// Maximum total model switches permitted over the trajectory window.
    pub max_total_switches: usize,
}

/// Summary of an anti-thrashing trajectory audit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThrashAuditSummary {
    /// Total trajectory steps inspected.
    pub steps: usize,
    /// Total model transitions observed.
    pub total_switches: usize,
    /// Shortest dwell length between consecutive switches (`steps` if zero switches).
    pub min_observed_dwell: usize,
}

/// Audit a per-step model-selection trajectory against [`AntiThrashPolicy`],
/// returning [`CrosswalkSheafError::ThrashDetected`] if hysteresis is violated.
pub fn audit_router_trajectory(
    cell_id: &str,
    trajectory: &[ModelId],
    policy: AntiThrashPolicy,
) -> Result<ThrashAuditSummary, CrosswalkSheafError> {
    if cell_id.trim().is_empty()
        || trajectory.is_empty()
        || trajectory.len() > MAX_ROUTER_TRAJECTORY_STEPS
        || policy.min_dwell_steps == 0
    {
        return Err(CrosswalkSheafError::Invalid(
            "anti-thrash audit requires non-empty cell_id, bounded trajectory, and min_dwell_steps >= 1"
                .into(),
        ));
    }
    let mut total_switches = 0usize;
    let mut current_dwell = 1usize;
    let mut min_observed_dwell = trajectory.len();
    for i in 1..trajectory.len() {
        if trajectory[i] != trajectory[i - 1] {
            total_switches += 1;
            min_observed_dwell = min_observed_dwell.min(current_dwell);
            current_dwell = 1;
        } else {
            current_dwell += 1;
        }
    }
    if total_switches > 0 {
        min_observed_dwell = min_observed_dwell.min(current_dwell);
    }
    if total_switches > policy.max_total_switches
        || (total_switches > 0 && min_observed_dwell < policy.min_dwell_steps)
    {
        return Err(CrosswalkSheafError::ThrashDetected {
            cell_id: cell_id.to_string(),
            switches: total_switches,
            min_observed_dwell,
        });
    }
    Ok(ThrashAuditSummary {
        steps: trajectory.len(),
        total_switches,
        min_observed_dwell,
    })
}

/// One step record comparing a routed model selection against a fixed-fidelity
/// baseline replay on a held-out transient.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransientStepComparison {
    /// Model selected by the router at this step.
    pub routed_model: ModelId,
    /// Compute cost of the routed step [s].
    pub routed_cost_s: f64,
    /// Decision error `|routed_qoi - reference_qoi|` at this step.
    pub routed_decision_error: f64,
    /// Evidence authority rank emitted by the routed step.
    pub routed_rank: ColorRank,
    /// Compute cost of the fixed-fidelity baseline replay at this step [s].
    pub fixed_cost_s: f64,
    /// Decision error `|fixed_qoi - reference_qoi|` at this step.
    pub fixed_decision_error: f64,
    /// Evidence authority rank emitted by the fixed-fidelity baseline.
    pub fixed_rank: ColorRank,
}

/// Receipt adjudicating `t2td`'s activation/kill metric against a fixed-fidelity replay.
#[derive(Debug, Clone, PartialEq)]
pub struct RouterVsFixedReceipt {
    /// Total compute cost of the routed trajectory [s].
    pub total_routed_cost_s: f64,
    /// Total compute cost of the fixed-fidelity baseline [s].
    pub total_fixed_cost_s: f64,
    /// Cost reduction ratio `1.0 - total_routed_cost_s / total_fixed_cost_s`.
    pub cost_savings_fraction: f64,
    /// Worst-case decision error across held-out steps for the router.
    pub max_routed_decision_error: f64,
    /// Worst-case decision error across held-out steps for the fixed baseline.
    pub max_fixed_decision_error: f64,
    /// Verified thrash summary on the routed sequence.
    pub thrash_audit: ThrashAuditSummary,
    /// True iff router beats fixed-fidelity cost at equal-or-better decision
    /// error without thrashing or evidence laundering.
    pub activation_gate_passed: bool,
    /// Content-addressed receipt digest.
    pub receipt_digest: ContentHash,
}

/// Compare a routed transient against its fixed-fidelity baseline replay,
/// refusing evidence laundering, thrashing, or non-finite costs/errors.
pub fn compare_router_vs_fixed_fidelity(
    cell_id: &str,
    steps: &[TransientStepComparison],
    decision_error_tolerance: f64,
    policy: AntiThrashPolicy,
) -> Result<RouterVsFixedReceipt, CrosswalkSheafError> {
    if steps.is_empty()
        || steps.len() > MAX_ROUTER_TRAJECTORY_STEPS
        || !decision_error_tolerance.is_finite()
        || decision_error_tolerance < 0.0
    {
        return Err(CrosswalkSheafError::Invalid(
            "router comparison requires bounded non-empty steps and finite non-negative tolerance"
                .into(),
        ));
    }

    let mut trajectory = Vec::with_capacity(steps.len());
    let mut total_routed_cost_s = 0.0_f64;
    let mut total_fixed_cost_s = 0.0_f64;
    let mut max_routed_decision_error = 0.0_f64;
    let mut max_fixed_decision_error = 0.0_f64;
    let mut payload = Vec::<u8>::with_capacity(steps.len() * 32);

    for step in steps {
        if !step.routed_cost_s.is_finite()
            || step.routed_cost_s <= 0.0
            || !step.fixed_cost_s.is_finite()
            || step.fixed_cost_s <= 0.0
            || !step.routed_decision_error.is_finite()
            || step.routed_decision_error < 0.0
            || !step.fixed_decision_error.is_finite()
            || step.fixed_decision_error < 0.0
        {
            return Err(CrosswalkSheafError::Invalid(
                "non-finite or non-positive cost / negative error in transient comparison".into(),
            ));
        }
        // Evidence monotonicity: routed step cannot exceed fixed baseline authority.
        enforce_evidence_monotonicity(&[step.fixed_rank], step.routed_rank)?;
        trajectory.push(step.routed_model);
        total_routed_cost_s += step.routed_cost_s;
        total_fixed_cost_s += step.fixed_cost_s;
        max_routed_decision_error = max_routed_decision_error.max(step.routed_decision_error);
        max_fixed_decision_error = max_fixed_decision_error.max(step.fixed_decision_error);

        payload.extend_from_slice(step.routed_model.as_bytes());
        payload.extend_from_slice(&step.routed_cost_s.to_bits().to_le_bytes());
        payload.extend_from_slice(&step.routed_decision_error.to_bits().to_le_bytes());
        payload.extend_from_slice(&step.fixed_cost_s.to_bits().to_le_bytes());
        payload.extend_from_slice(&step.fixed_decision_error.to_bits().to_le_bytes());
    }

    let thrash_audit = audit_router_trajectory(cell_id, &trajectory, policy)?;
    let cost_savings_fraction = 1.0 - (total_routed_cost_s / total_fixed_cost_s);
    let activation_gate_passed = total_routed_cost_s < total_fixed_cost_s
        && max_routed_decision_error <= max_fixed_decision_error + decision_error_tolerance;
    let receipt_digest = hash_domain("org.frankensim.fs-ladder.router-vs-fixed.v1", &payload);

    Ok(RouterVsFixedReceipt {
        total_routed_cost_s,
        total_fixed_cost_s,
        cost_savings_fraction,
        max_routed_decision_error,
        max_fixed_decision_error,
        thrash_audit,
        activation_gate_passed,
        receipt_digest,
    })
}

// ============================================================================
// 4. ProofCarryingMachineTwin — Self-Adjusting Provenance & OED Test Ranking
// ============================================================================

/// Validity status of one claim inside a [`ProofCarryingMachineTwin`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClaimValidity {
    /// Claim is backed by current upstream receipts.
    Valid,
    /// An upstream measurement or posterior changed; recomputation is required.
    StaleNeedsRecompute,
}

/// One node in the twin's self-adjusting provenance DAG.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TwinClaimNode {
    /// Stable claim identifier.
    pub claim_id: String,
    /// Upstream claim IDs whose updates invalidate this claim.
    pub upstream_deps: Vec<String>,
    /// Current evidence rank of this claim.
    pub evidence_rank: ColorRank,
    /// Content hash of the claim's backing receipt.
    pub receipt_hash: ContentHash,
    /// Current validity state.
    pub validity: ClaimValidity,
}

/// Candidate coupon, sensor, or dyno experiment evaluated by OED.
#[derive(Debug, Clone, PartialEq)]
pub struct OedExperimentCandidate {
    /// Stable experiment identifier.
    pub experiment_id: String,
    /// Expected decision value of information (`>= 0`).
    pub expected_decision_value: f64,
    /// Monetary / schedule / compute cost (`> 0`).
    pub cost: f64,
}

/// Deterministic OED recommendation selecting the next experiment.
#[derive(Debug, Clone, PartialEq)]
pub struct OedRecommendation {
    /// Selected highest value-per-cost experiment identifier.
    pub selected_experiment_id: String,
    /// Value-per-cost score `expected_decision_value / cost`.
    pub value_per_cost: f64,
    /// Full deterministic ranking `(experiment_id, value_per_cost)` descending.
    pub ranking: Vec<(String, f64)>,
}

/// Immutable, content-addressed `ProofCarryingMachineTwin` state with
/// downstream-only selective invalidation on new measurements.
#[derive(Debug, Clone, PartialEq)]
pub struct ProofCarryingMachineTwin {
    /// Nominal/as-built geometry artifact digest.
    pub geometry_digest: ContentHash,
    /// Material/process posterior digest.
    pub material_posterior_digest: ContentHash,
    /// Controller artifact version tag.
    pub controller_version: String,
    /// Governing fidelity graph identity.
    pub model_graph_id: FidelityGraphId,
    /// Chronological sensor/measurement digests ingested so far.
    pub sensor_history: Vec<ContentHash>,
    /// Admitted crosswalk receipt digests bound into the twin.
    pub crosswalk_digests: Vec<ContentHash>,
    /// Recorded unresolved discrepancy tags (never silently hidden).
    pub unresolved_discrepancies: Vec<String>,
    /// Provenance DAG of claims keyed by `claim_id`.
    claims: BTreeMap<String, TwinClaimNode>,
}

impl ProofCarryingMachineTwin {
    /// Construct and validate a new twin snapshot, verifying acyclicity and
    /// upstream closure of its claim dependency DAG.
    pub fn new(
        geometry_digest: ContentHash,
        material_posterior_digest: ContentHash,
        controller_version: impl Into<String>,
        model_graph_id: FidelityGraphId,
        crosswalk_digests: Vec<ContentHash>,
        unresolved_discrepancies: Vec<String>,
        claim_nodes: Vec<TwinClaimNode>,
    ) -> Result<Self, CrosswalkSheafError> {
        let controller_version = controller_version.into();
        if controller_version.trim().is_empty() {
            return Err(CrosswalkSheafError::Invalid(
                "controller_version must be non-empty".into(),
            ));
        }
        if claim_nodes.len() > MAX_TWIN_CLAIMS {
            return Err(CrosswalkSheafError::Invalid(
                "twin claim count exceeds MAX_TWIN_CLAIMS".into(),
            ));
        }

        let mut claims = BTreeMap::<String, TwinClaimNode>::new();
        for node in claim_nodes {
            if node.claim_id.trim().is_empty() {
                return Err(CrosswalkSheafError::Invalid(
                    "twin claim_id must be non-empty".into(),
                ));
            }
            if claims.insert(node.claim_id.clone(), node).is_some() {
                return Err(CrosswalkSheafError::Invalid(
                    "duplicate twin claim_id".into(),
                ));
            }
        }
        // Verify all upstream references exist and the graph is a DAG (Kahn's algorithm).
        let mut indegree = BTreeMap::<String, usize>::new();
        let mut children = BTreeMap::<String, Vec<String>>::new();
        for (id, node) in &claims {
            indegree.insert(id.clone(), node.upstream_deps.len());
            for up in &node.upstream_deps {
                if !claims.contains_key(up) {
                    return Err(CrosswalkSheafError::Invalid(format!(
                        "claim '{id}' references unknown upstream claim '{up}'"
                    )));
                }
                children.entry(up.clone()).or_default().push(id.clone());
            }
        }
        let mut queue = VecDeque::new();
        for (id, &deg) in &indegree {
            if deg == 0 {
                queue.push_back(id.clone());
            }
        }
        let mut visited = 0usize;
        while let Some(u) = queue.pop_front() {
            visited += 1;
            if let Some(kids) = children.get(&u) {
                for v in kids {
                    if let Some(deg) = indegree.get_mut(v) {
                        *deg -= 1;
                        if *deg == 0 {
                            queue.push_back(v.clone());
                        }
                    }
                }
            }
        }
        if visited != claims.len() {
            let cyc = indegree
                .into_iter()
                .find(|(_, d)| *d > 0)
                .map(|(k, _)| k)
                .unwrap_or_default();
            return Err(CrosswalkSheafError::CyclicClaimGraph { claim_id: cyc });
        }

        Ok(Self {
            geometry_digest,
            material_posterior_digest,
            controller_version,
            model_graph_id,
            sensor_history: Vec::new(),
            crosswalk_digests,
            unresolved_discrepancies,
            claims,
        })
    }

    /// Borrow all claims in canonical sorted order.
    #[must_use]
    pub fn claims(&self) -> &BTreeMap<String, TwinClaimNode> {
        &self.claims
    }

    /// Ingest one new sensor/measurement artifact and selectively invalidate
    /// **only** `affected_root_claims` plus their transitive downstream
    /// dependents, returning the sorted list of invalidated claim IDs.
    pub fn ingest_measurement(
        &mut self,
        measurement_digest: ContentHash,
        affected_root_claims: &[&str],
    ) -> Result<Vec<String>, CrosswalkSheafError> {
        if affected_root_claims.is_empty() {
            return Err(CrosswalkSheafError::Invalid(
                "ingest_measurement requires at least one affected root claim".into(),
            ));
        }
        for &root in affected_root_claims {
            if !self.claims.contains_key(root) {
                return Err(CrosswalkSheafError::Invalid(format!(
                    "unknown affected root claim '{root}'"
                )));
            }
        }

        let mut children = BTreeMap::<String, Vec<String>>::new();
        for (id, node) in &self.claims {
            for up in &node.upstream_deps {
                children.entry(up.clone()).or_default().push(id.clone());
            }
        }

        let mut invalidated = BTreeSet::<String>::new();
        let mut queue = VecDeque::<String>::new();
        for &root in affected_root_claims {
            if invalidated.insert(root.to_string()) {
                queue.push_back(root.to_string());
            }
        }
        while let Some(u) = queue.pop_front() {
            if let Some(kids) = children.get(&u) {
                for v in kids {
                    if invalidated.insert(v.clone()) {
                        queue.push_back(v.clone());
                    }
                }
            }
        }

        for id in &invalidated {
            if let Some(node) = self.claims.get_mut(id) {
                node.validity = ClaimValidity::StaleNeedsRecompute;
            }
        }
        self.sensor_history.push(measurement_digest);
        Ok(invalidated.into_iter().collect())
    }

    /// Deterministically select the next OED coupon/sensor/dyno experiment by
    /// expected decision value per unit cost (tie-broken lexicographically by ID).
    pub fn select_next_experiment_oed(
        &self,
        candidates: &[OedExperimentCandidate],
    ) -> Result<OedRecommendation, CrosswalkSheafError> {
        if candidates.is_empty() {
            return Err(CrosswalkSheafError::Invalid(
                "OED selection requires at least one experiment candidate".into(),
            ));
        }
        let mut seen = BTreeSet::<String>::new();
        let mut ranking = Vec::<(String, f64)>::with_capacity(candidates.len());
        for c in candidates {
            if c.experiment_id.trim().is_empty()
                || !seen.insert(c.experiment_id.clone())
                || !c.expected_decision_value.is_finite()
                || c.expected_decision_value < 0.0
                || !c.cost.is_finite()
                || c.cost <= 0.0
            {
                return Err(CrosswalkSheafError::Invalid(format!(
                    "invalid OED candidate '{}'",
                    c.experiment_id
                )));
            }
            let score = c.expected_decision_value / c.cost;
            if !score.is_finite() {
                return Err(CrosswalkSheafError::Invalid(format!(
                    "OED score overflowed for '{}'",
                    c.experiment_id
                )));
            }
            ranking.push((c.experiment_id.clone(), score));
        }
        ranking.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let (selected_experiment_id, value_per_cost) = ranking[0].clone();
        Ok(OedRecommendation {
            selected_experiment_id,
            value_per_cost,
            ranking,
        })
    }

    /// Domain-separated BLAKE3 identity of the complete twin state.
    #[must_use]
    pub fn content_hash(&self) -> ContentHash {
        let mut payload = Vec::<u8>::with_capacity(1024);
        payload.extend_from_slice(self.geometry_digest.as_bytes());
        payload.extend_from_slice(self.material_posterior_digest.as_bytes());
        payload.extend_from_slice(self.controller_version.as_bytes());
        payload.extend_from_slice(self.model_graph_id.as_bytes());
        for h in &self.sensor_history {
            payload.extend_from_slice(h.as_bytes());
        }
        for h in &self.crosswalk_digests {
            payload.extend_from_slice(h.as_bytes());
        }
        for d in &self.unresolved_discrepancies {
            push_framed_bytes(&mut payload, d.as_bytes());
        }
        for (id, node) in &self.claims {
            push_framed_bytes(&mut payload, id.as_bytes());
            payload.extend_from_slice(node.receipt_hash.as_bytes());
            payload.push(color_rank_order(node.evidence_rank));
            payload.push(match node.validity {
                ClaimValidity::Valid => 1,
                ClaimValidity::StaleNeedsRecompute => 0,
            });
        }
        hash_domain("org.frankensim.fs-ladder.proof-carrying-twin.v1", &payload)
    }
}
