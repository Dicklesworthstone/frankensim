//! Gated Pareto-front sheaf, simplicial topology, and continuation theorem
//! ratchets with independent checkers, constructive counterexamples, and
//! executable `Unknown` / no-claim outputs (bead `frankensim-epic-ascent-7tv.24.18`).
//!
//! ## Authority & Isolation Contract
//! - Gated behind Cargo feature `pareto-topology-ratchets` (disabled by default).
//! - Baseline NSGA-III, WFG1-9 quality profiles, and MOO portfolios are strictly
//!   independent of and ungated by this module.
//! - Every ratchet freezes an exact restricted theorem statement, explicit
//!   assumptions, domain, trusted computing base (TCB), independent checker,
//!   constructive counterexample generator, activation/kill criteria, and
//!   executable `ExecutableNoClaim` behavior whenever hypotheses are unmet,
//!   unverified, numerically unstable, cancelled, or budget-capped.
//! - No empirical benchmark score or green test harness may promote a theorem;
//!   [`attempt_empirical_promotion`] unconditionally refuses with
//!   [`RatchetError::EmpiricalPromotionForbidden`].

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use fs_blake3::Blake3 as Hasher;

/// Frozen receipt schema identifier bound into every BLAKE3 seal.
pub const RECEIPT_SCHEMA_VERSION: &str = "frankensim.fs-dfo.pareto-topology-ratchet.v1";
/// Frozen Cargo feature gate name.
pub const RATCHET_FEATURE_GATE: &str = "pareto-topology-ratchets";

/// Exact identifier of each frozen Pareto topology / sheaf / continuation ratchet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RatchetId {
    /// R1: Finite-sample Vietoris-Rips / Cech 2-skeleton GF(2) homology (`beta_0`, `beta_1`)
    /// with edge-stability margin and constructive component/cycle witnesses.
    CechConnectednessAndHomology,
    /// R2: Cellular sheaf 0-cocycle gluing & 1-cocycle holonomy compatibility
    /// over a local Pareto chart cover.
    CellularSheafGluingCocycle,
    /// R3: Parameterized KKT continuation regularity, determinant-sign persistence,
    /// tangent alignment, and Kantorovich local-uniqueness certificate.
    KktContinuationBranch,
}

impl RatchetId {
    /// Stable wire tag.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CechConnectednessAndHomology => "R1_CECH_CONNECTEDNESS_AND_H0_H1",
            Self::CellularSheafGluingCocycle => "R2_CELLULAR_SHEAF_GLUING_COCYCLE",
            Self::KktContinuationBranch => "R3_KKT_CONTINUATION_BRANCH",
        }
    }

    /// Frozen semantic version of this ratchet's statement and checker contract.
    #[must_use]
    pub const fn version(self) -> &'static str {
        match self {
            Self::CechConnectednessAndHomology => "1.0.0",
            Self::CellularSheafGluingCocycle => "1.0.0",
            Self::KktContinuationBranch => "1.0.0",
        }
    }
}

/// Immutable, frozen mathematical specification of one theorem ratchet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RatchetSpec {
    /// Unique ratchet identifier.
    pub id: RatchetId,
    /// Frozen ratchet semantic version.
    pub version: &'static str,
    /// Required Cargo feature gate.
    pub feature_gate: &'static str,
    /// Exact restricted mathematical theorem statement.
    pub exact_statement: &'static str,
    /// Explicit necessary hypotheses; violating or leaving any unverified forces NoClaim or Refutation.
    pub assumptions: &'static [&'static str],
    /// Admissible mathematical domain.
    pub domain: &'static str,
    /// Explicit trusted computing base (TCB) boundary.
    pub tcb_boundary: &'static str,
    /// Activation criteria required to emit `RestrictedTheoremVerified`.
    pub activation_criteria: &'static str,
    /// Kill / falsification criteria that emit `ObstructionRefuted` or retire a claim.
    pub kill_criteria: &'static str,
}

/// Return the complete frozen registry of all three Pareto topology ratchets.
#[must_use]
pub fn frozen_ratchet_registry() -> [RatchetSpec; 3] {
    [
        RatchetSpec {
            id: RatchetId::CechConnectednessAndHomology,
            version: RatchetId::CechConnectednessAndHomology.version(),
            feature_gate: RATCHET_FEATURE_GATE,
            exact_statement: "For a finite mutually non-dominated set P in R^M (M >= 2) with \
                verified Hausdorff sampling radius h <= r/2 and no pairwise distance within \
                [r - margin, r + margin], the Vietoris-Rips 2-skeleton K(P, r) has exact GF(2) \
                Betti numbers beta_0 = |V| - rank(d_1) and beta_1 = (|E| - rank(d_1)) - rank(d_2); \
                beta_0 = 1 and beta_1 = 0 certifies single-component 1-cycle-free nerve topology \
                strictly at scale r.",
            assumptions: &[
                "M >= 2 and |P| >= 3 finite objective vectors",
                "all points in P are mutually non-dominated (strict Pareto front sample)",
                "scale r > 0 and stability margin >= 0 are finite with no edge in [r - margin, r + margin]",
                "density_assumption_verified == true and verified_hausdorff_radius <= r / 2",
            ],
            domain: "Finite subsets P of R^M (M >= 2) under Euclidean metric, simplicial 2-skeleton over GF(2).",
            tcb_boundary: "IEEE-754 f64 Euclidean distance evaluation with explicit stability margin \
                + exact GF(2) integer bitset Gaussian elimination for d_1 and d_2 ranks + BLAKE3 sealing.",
            activation_criteria: "All assumptions verified, zero edge-margin ambiguity, beta_0 == 1, beta_1 == 0.",
            kill_criteria: "beta_0 > 1 (emits constructive DisconnectedComponents witness) or \
                beta_1 > 0 (emits constructive non-bounding 1-cycle TopologicalHoleCycle witness).",
        },
        RatchetSpec {
            id: RatchetId::CellularSheafGluingCocycle,
            version: RatchetId::CellularSheafGluingCocycle.version(),
            feature_gate: RATCHET_FEATURE_GATE,
            exact_statement: "For a finite cover {U_a} of local Pareto charts carrying sections \
                s_a in R^k with invertible overlap transition maps G_{ab} in GL(k, R) on each \
                non-empty overlap, a globally consistent glued section exists within residual \
                eps_glue iff the cover nerve is connected (beta_0 = 1), every overlap satisfies \
                ||G_{ab} s_b - s_a||_2 <= eps_glue, and every triple overlap satisfies the \
                1-cocycle identity ||G_{ab} G_{bc} - G_{ac}||_F <= eps_cocycle.",
            assumptions: &[
                "section dimension k >= 1 and chart count >= 2",
                "every local chart is marked full_rank_verified == true with finite s_a",
                "every overlap carries finite transition matrix G_{ab} with |det(G_{ab})| >= det_floor > 0",
                "eps_glue >= 0 and eps_cocycle >= 0 are finite explicit tolerances",
            ],
            domain: "Finite cellular sheaf of real vector-valued local Pareto sections over an overlap nerve.",
            tcb_boundary: "IEEE-754 f64 dense matrix-vector and Frobenius-norm arithmetic + pivoted LU \
                determinant check + exact graph connectivity + BLAKE3 sealing.",
            activation_criteria: "All chart ranks verified, connected cover nerve, zero 0-cocycle gluing \
                violations, zero 1-cocycle triple-overlap holonomy violations.",
            kill_criteria: "Disconnected cover nerve, pairwise gluing residual > eps_glue, or triple \
                cocycle holonomy error > eps_cocycle (including orientation-reversing Mobius twists).",
        },
        RatchetSpec {
            id: RatchetId::KktContinuationBranch,
            version: RatchetId::KktContinuationBranch.version(),
            feature_gate: RATCHET_FEATURE_GATE,
            exact_statement: "Along a strictly monotone continuation schedule s_0 < ... < s_T of \
                parameterized KKT states (s_k, x_k, F_k, H_k, J_k) with verified Lipschitz constant \
                L > 0, if ||H_k||_inf <= eps_kkt, sigma_min(J_k) >= sigma_floor > 0, det(J_k) keeps \
                constant nonzero sign, consecutive steps satisfy ||dx_k|| <= max_step and tangent \
                alignment >= cos_min with mutually non-dominated objectives F_k, and Kantorovich \
                contraction L * ||dx_k|| / sigma_min(J_k)^2 < 0.5 holds on every step, then the \
                sampled branch stays on a single regular non-singular KKT continuation stratum.",
            assumptions: &[
                "at least 2 continuation checkpoints with strictly increasing finite parameters s_k",
                "consistent state dimension d >= 1 and objective dimension M >= 2",
                "lipschitz_verified == true with finite L > 0",
                "eps_kkt > 0, sigma_floor > 0, max_step > 0, cos_min in [-1, 1] are finite",
            ],
            domain: "Discrete parameterized smooth KKT continuation branches in R^d x R^M.",
            tcb_boundary: "IEEE-754 f64 dense pivoted LU (sign of det(J)), symmetric Jacobi eigenvalues \
                of J^T J for sigma_min(J), and explicit Kantorovich step margin + BLAKE3 sealing.",
            activation_criteria: "All KKT residuals <= eps_kkt, sigma_min >= sigma_floor, constant \
                nonzero det sign, non-dominated monotone branch alignment, and Kantorovich ratio < 0.5.",
            kill_criteria: "Singular/fold Jacobian (sigma_min < sigma_floor), orientation-reversal \
                bifurcation (det sign flip), branch jump / intersection switch, or KKT residual failure.",
        },
    ]
}

/// Lookup one frozen specification by [`RatchetId`].
#[must_use]
pub fn ratchet_spec(id: RatchetId) -> RatchetSpec {
    let reg = frozen_ratchet_registry();
    match id {
        RatchetId::CechConnectednessAndHomology => reg[0].clone(),
        RatchetId::CellularSheafGluingCocycle => reg[1].clone(),
        RatchetId::KktContinuationBranch => reg[2].clone(),
    }
}

/// Deterministic BLAKE3 digest of a frozen [`RatchetSpec`] (binds statement, assumptions, domain, TCB).
#[must_use]
pub fn spec_digest(spec: &RatchetSpec) -> [u8; 32] {
    let mut h = Hasher::new();
    h.update(b"fs-dfo.pareto-topology.spec.v1");
    h.update(spec.id.as_str().as_bytes());
    h.update(b"|");
    h.update(spec.version.as_bytes());
    h.update(b"|");
    h.update(spec.feature_gate.as_bytes());
    h.update(b"|");
    h.update(spec.exact_statement.as_bytes());
    h.update(b"|");
    h.update(spec.domain.as_bytes());
    h.update(b"|");
    h.update(spec.tcb_boundary.as_bytes());
    h.update(b"|");
    h.update(spec.activation_criteria.as_bytes());
    h.update(b"|");
    h.update(spec.kill_criteria.as_bytes());
    for a in spec.assumptions {
        h.update(b"|A:");
        h.update(a.as_bytes());
    }
    *h.finalize().as_bytes()
}

/// Explicit resource/work caps enforced before and during ratchet checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RatchetBudget {
    /// Maximum Pareto sample vertices for R1.
    pub max_vertices: usize,
    /// Maximum total simplices (|V| + |E| + |T|) for R1.
    pub max_simplices: usize,
    /// Maximum local cover charts for R2.
    pub max_charts: usize,
    /// Maximum continuation steps for R3.
    pub max_steps: usize,
    /// Maximum elementary reduction / linear-algebra operations.
    pub max_ops: usize,
}

impl Default for RatchetBudget {
    fn default() -> Self {
        Self {
            max_vertices: 256,
            max_simplices: 65_536,
            max_charts: 128,
            max_steps: 512,
            max_ops: 2_000_000,
        }
    }
}

/// Explicit typed reasons why a ratchet refuses to claim either a theorem or an obstruction.
#[derive(Debug, Clone, PartialEq)]
pub enum NoClaimReason {
    /// Sample size or cover/trace cardinality is below the theorem's minimum.
    InsufficientSample { found: usize, required: usize },
    /// Non-finite or out-of-domain numerical parameter/input.
    InvalidOrNonFiniteInput { detail: String },
    /// Objective dimension or vector lengths are inconsistent.
    DimensionMismatch { expected: usize, found: usize },
    /// Sample contains a strictly dominated point, violating the Pareto-front hypothesis.
    DominatedPointsPresent { dominator: usize, dominated: usize },
    /// Sampling density / Hausdorff radius assumption was not supplied or exceeds `r / 2`.
    DensityAssumptionUnverified {
        verified: bool,
        hausdorff_radius: f64,
        required_max: f64,
    },
    /// An edge length falls inside the numerical perturbation uncertainty band `[r - margin, r + margin]`.
    ScaleNearDegenerateEdge {
        vertex_a: usize,
        vertex_b: usize,
        distance: f64,
        scale_r: f64,
        margin: f64,
    },
    /// A local chart did not certify full Jacobian rank or has near-singular overlap transition map.
    ChartAssumptionUnverified { chart_or_overlap: String },
    /// Lipschitz constant required for Kantorovich continuation contraction was unverified or non-positive.
    LipschitzAssumptionUnverified,
    /// Continuation parameter schedule is not strictly increasing.
    NonMonotoneContinuationParameter { step: usize, prev_s: f64, next_s: f64 },
    /// Regularity holds pointwise, but step size is too coarse for the Kantorovich contraction bound `< 0.5`.
    KantorovichMarginUnmet {
        step: usize,
        contraction_ratio: f64,
        limit: f64,
    },
    /// Explicit work or simplex budget cap reached before completion.
    BudgetExceeded {
        resource: &'static str,
        used: usize,
        limit: usize,
    },
    /// Cooperative cancellation callback triggered before completion.
    Cancelled,
}

/// Constructive mathematical obstruction / counterexample witness refuting global structure.
#[derive(Debug, Clone, PartialEq)]
pub enum ObstructionWitness {
    /// R1: Front splits into `beta_0 > 1` disconnected components at scale `r`.
    DisconnectedComponents {
        beta_0: usize,
        component_sizes: Vec<usize>,
        min_inter_component_gap: f64,
        witness_pair: (usize, usize),
    },
    /// R1: Front has `beta_1 > 0` non-bounding 1-cycles (holes / perforations).
    TopologicalHoleCycle {
        beta_0: usize,
        beta_1: usize,
        /// Edge indices `(u, v)` forming an explicit non-bounding GF(2) 1-cycle (`d_1(c) = 0`, `c not in im(d_2)`).
        cycle_edges: Vec<(usize, usize)>,
    },
    /// R2: Cover nerve itself is disconnected; global sheaf gluing across disjoint strata is refused.
    DisconnectedCoverNerve {
        beta_0: usize,
        component_sizes: Vec<usize>,
    },
    /// R2: Pairwise overlap transition fails 0-cocycle gluing `||G_{ab} s_b - s_a||_2 > eps_glue`.
    GluingMismatch {
        chart_a: usize,
        chart_b: usize,
        residual: f64,
        tolerance: f64,
    },
    /// R2: Triple overlap transition fails 1-cocycle compatibility `||G_{ab} G_{bc} - G_{ac}||_F > eps_cocycle`.
    CocycleObstruction {
        triple: [usize; 3],
        holonomy_error: f64,
        tolerance: f64,
    },
    /// R3: Jacobian minimum singular value drops below regularity floor (fold / turning point / bifurcation).
    FoldOrBifurcationSingularity {
        step: usize,
        s: f64,
        sigma_min: f64,
        floor: f64,
    },
    /// R3: Jacobian determinant changes sign between consecutive steps (simple bifurcation / orientation flip).
    OrientationReversalBifurcation {
        step: usize,
        det_prev: f64,
        det_next: f64,
    },
    /// R3: Trace jumps across disconnected or intersecting strata (excessive step, tangent reversal, or dominance break).
    ContinuationBranchJump {
        step: usize,
        step_norm: f64,
        tangent_alignment: f64,
        reason: &'static str,
    },
    /// R3: KKT optimality residual violates tolerance along continuation branch.
    KktResidualViolation {
        step: usize,
        residual_inf: f64,
        tolerance: f64,
    },
}

/// Restricted theorem certificate emitted ONLY when all hypotheses hold and zero obstructions exist.
#[derive(Debug, Clone, PartialEq)]
pub enum TheoremCertificate {
    /// R1 verified certificate at scale `r`.
    CechSingleComponentSimplyConnected {
        vertices: usize,
        edges: usize,
        triangles: usize,
        beta_0: usize,
        beta_1: usize,
        scale_r: f64,
        min_edge_margin_distance: f64,
    },
    /// R2 verified cellular sheaf global section gluing certificate.
    CellularSheafGlued {
        charts: usize,
        overlaps: usize,
        triples: usize,
        max_gluing_residual: f64,
        max_cocycle_error: f64,
    },
    /// R3 verified regular non-singular KKT continuation certificate.
    KktContinuationRegular {
        steps: usize,
        min_sigma_min: f64,
        det_sign: i8,
        max_kkt_residual: f64,
        max_kantorovich_ratio: f64,
    },
}

/// Complete trichotomy of ratchet outcomes: restricted theorem, constructive refutation, or executable no-claim.
#[derive(Debug, Clone, PartialEq)]
pub enum RatchetOutcome {
    /// Restricted theorem verified under explicit frozen hypotheses and TCB.
    RestrictedTheoremVerified(TheoremCertificate),
    /// Constructive obstruction / counterexample found refuting the claimed global structure.
    ObstructionRefuted(ObstructionWitness),
    /// Executable `Unknown` / no-claim: hypotheses unmet, unverified, ambiguous, cancelled, or budget-capped.
    ExecutableNoClaim(NoClaimReason),
}

/// Summary of an empirical benchmark profile (e.g. WFG1-9 HV/IGD+ or green CI run).
/// Exists explicitly to enforce that empirical green results CANNOT promote theorems.
#[derive(Debug, Clone, PartialEq)]
pub struct EmpiricalProfileSummary {
    /// Benchmark suite identifier.
    pub suite_id: String,
    /// Empirical quality score (e.g. hypervolume or IGD+).
    pub empirical_score: f64,
    /// Whether the empirical harness reported green.
    pub harness_green: bool,
}

/// Errors returned by receipt verification or illegal promotion attempts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RatchetError {
    /// Empirical profiles or green harnesses can NEVER promote a mathematical theorem.
    EmpiricalPromotionForbidden,
    /// Receipt schema version does not match [`RECEIPT_SCHEMA_VERSION`].
    SchemaVersionMismatch { found: String, expected: String },
    /// Receipt ratchet id or version does not match the frozen registry.
    IdentityVersionMismatch {
        ratchet: String,
        found_version: String,
        expected_version: String,
    },
    /// Receipt feature gate does not match [`RATCHET_FEATURE_GATE`].
    FeatureGateMismatch { found: String, expected: String },
    /// Frozen specification digest mismatch (stale assumptions/TCB).
    SpecDigestMismatch,
    /// Input digest mismatch (receipt bound to different input data).
    InputDigestMismatch,
    /// BLAKE3 receipt seal mismatch (tampered un-resealed receipt).
    SealDigestMismatch,
    /// Independent checker recomputed a different outcome than the receipt claimed (catches resealed forgery!).
    IndependentVerificationDiverged { claimed: String, recomputed: String },
    /// Independent verification failed a structural witness check (e.g. claimed cycle has `d_1(c) != 0`).
    InvalidWitnessStructure { detail: String },
}

impl fmt::Display for RatchetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for RatchetError {}

/// Unconditionally refuses to promote any empirical profile or green harness into theorem authority.
pub fn attempt_empirical_promotion(
    _profile: &EmpiricalProfileSummary,
    _target: RatchetId,
) -> Result<TheoremCertificate, RatchetError> {
    Err(RatchetError::EmpiricalPromotionForbidden)
}

/// Input bundle for R1 (`CechConnectednessAndHomology`).
#[derive(Debug, Clone, PartialEq)]
pub struct CechTopologyInput {
    /// Finite objective vectors `P = {y_1, ..., y_N}` (minimization convention).
    pub points: Vec<Vec<f64>>,
    /// Vietoris-Rips / Cech scale radius `r > 0`.
    pub scale_r: f64,
    /// Explicit perturbation stability margin around `r`: edges with `|dist - r| <= margin` force NoClaim.
    pub edge_stability_margin: f64,
    /// Explicit caller attestation that sampling Hausdorff radius was independently bounded.
    pub density_assumption_verified: bool,
    /// Declared Hausdorff covering radius `h` (theorem requires `h <= r / 2`).
    pub verified_hausdorff_radius: f64,
}

/// One local Pareto chart section `s_a in R^k` for R2.
#[derive(Debug, Clone, PartialEq)]
pub struct SheafChart {
    /// Local section vector `s_a in R^k`.
    pub section: Vec<f64>,
    /// Explicit attestation that the local chart Jacobian has full rank.
    pub full_rank_verified: bool,
}

/// Directed overlap transition `G_{ab}` mapping `chart_b`'s frame into `chart_a`'s frame (`s_a ~= G_{ab} s_b`).
#[derive(Debug, Clone, PartialEq)]
pub struct SheafOverlap {
    /// Target chart index `a`.
    pub chart_a: usize,
    /// Source chart index `b`.
    pub chart_b: usize,
    /// Row-major `k x k` transition matrix `G_{ab}`.
    pub transition_row_major: Vec<f64>,
}

/// Input bundle for R2 (`CellularSheafGluingCocycle`).
#[derive(Debug, Clone, PartialEq)]
pub struct CellularSheafInput {
    /// Fiber dimension `k >= 1`.
    pub fiber_dim: usize,
    /// Local Pareto charts.
    pub charts: Vec<SheafChart>,
    /// Pairwise overlap transitions.
    pub overlaps: Vec<SheafOverlap>,
    /// Minimum admissible `|det(G_{ab})|` to confirm invertibility.
    pub det_floor: f64,
    /// Maximum admissible pairwise 0-cocycle gluing discrepancy `||G_{ab} s_b - s_a||_2`.
    pub eps_glue: f64,
    /// Maximum admissible triple 1-cocycle holonomy error `||G_{ab} G_{bc} - G_{ac}||_F`.
    pub eps_cocycle: f64,
}

/// One checkpoint along a parameterized KKT continuation branch for R3.
#[derive(Debug, Clone, PartialEq)]
pub struct ContinuationCheckpoint {
    /// Continuation parameter `s_k` (must be strictly increasing).
    pub s: f64,
    /// Decision/KKT state vector `x_k in R^d`.
    pub x: Vec<f64>,
    /// Objective vector `F(x_k) in R^M` (minimization).
    pub objectives: Vec<f64>,
    /// KKT residual vector `H(x_k, s_k) in R^d`.
    pub kkt_residual: Vec<f64>,
    /// Row-major `d x d` KKT Jacobian `J_k = dH/dx`.
    pub jacobian_row_major: Vec<f64>,
    /// Unit (or nonzero) predictor tangent vector `t_k in R^d` along the branch.
    pub tangent: Vec<f64>,
}

/// Input bundle for R3 (`KktContinuationBranch`).
#[derive(Debug, Clone, PartialEq)]
pub struct ContinuationBranchInput {
    /// Ordered continuation checkpoints.
    pub checkpoints: Vec<ContinuationCheckpoint>,
    /// Explicit attestation that the Jacobian Lipschitz bound `L` is verified.
    pub lipschitz_verified: bool,
    /// Verified Jacobian Lipschitz constant `L > 0`.
    pub lipschitz_constant: f64,
    /// Maximum admissible `||H_k||_inf`.
    pub eps_kkt: f64,
    /// Minimum admissible `sigma_min(J_k)`.
    pub sigma_floor: f64,
    /// Maximum admissible step norm `||x_{k+1} - x_k||_2`.
    pub max_step: f64,
    /// Minimum admissible cosine similarity between secant `dx_k` and predictor tangent `t_k`.
    pub cos_min: f64,
}

/// Unified typed input for independent receipt replay.
#[derive(Debug, Clone, PartialEq)]
pub enum RatchetInput {
    /// R1 input.
    Cech(CechTopologyInput),
    /// R2 input.
    Sheaf(CellularSheafInput),
    /// R3 input.
    Continuation(ContinuationBranchInput),
}

impl RatchetInput {
    /// Ratchet ID corresponding to this input variant.
    #[must_use]
    pub const fn ratchet_id(&self) -> RatchetId {
        match self {
            Self::Cech(_) => RatchetId::CechConnectednessAndHomology,
            Self::Sheaf(_) => RatchetId::CellularSheafGluingCocycle,
            Self::Continuation(_) => RatchetId::KktContinuationBranch,
        }
    }
}

/// Content-addressed BLAKE3-sealed receipt emitted by a ratchet evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct RatchetReceipt {
    /// Schema version string.
    pub schema_version: String,
    /// Ratchet identifier.
    pub ratchet_id: RatchetId,
    /// Ratchet semantic version at evaluation time.
    pub ratchet_version: String,
    /// Required feature gate at evaluation time.
    pub feature_gate: String,
    /// BLAKE3 digest of the frozen [`RatchetSpec`].
    pub spec_digest: [u8; 32],
    /// BLAKE3 digest of the exact input payload.
    pub input_digest: [u8; 32],
    /// Outcome (`RestrictedTheoremVerified`, `ObstructionRefuted`, or `ExecutableNoClaim`).
    pub outcome: RatchetOutcome,
    /// Operations executed within [`RatchetBudget`].
    pub ops_used: usize,
    /// BLAKE3 seal binding all fields above.
    pub seal_digest: [u8; 32],
}

// ============================================================================
// Canonical Hashing Helpers
// ============================================================================

fn hash_f64(h: &mut Hasher, v: f64) {
    let bits = if v == 0.0 { 0.0_f64.to_bits() } else { v.to_bits() };
    h.update(&bits.to_le_bytes());
}

fn hash_usize(h: &mut Hasher, v: usize) {
    h.update(&(v as u64).to_le_bytes());
}

fn hash_str(h: &mut Hasher, s: &str) {
    hash_usize(h, s.len());
    h.update(s.as_bytes());
}

/// Compute canonical BLAKE3 digest of a [`RatchetInput`].
#[must_use]
pub fn input_digest(input: &RatchetInput) -> [u8; 32] {
    let mut h = Hasher::new();
    h.update(b"fs-dfo.pareto-topology.input.v1");
    match input {
        RatchetInput::Cech(c) => {
            h.update(b"R1");
            hash_usize(&mut h, c.points.len());
            for pt in &c.points {
                hash_usize(&mut h, pt.len());
                for &v in pt {
                    hash_f64(&mut h, v);
                }
            }
            hash_f64(&mut h, c.scale_r);
            hash_f64(&mut h, c.edge_stability_margin);
            h.update(&[u8::from(c.density_assumption_verified)]);
            hash_f64(&mut h, c.verified_hausdorff_radius);
        }
        RatchetInput::Sheaf(s) => {
            h.update(b"R2");
            hash_usize(&mut h, s.fiber_dim);
            hash_usize(&mut h, s.charts.len());
            for ch in &s.charts {
                h.update(&[u8::from(ch.full_rank_verified)]);
                hash_usize(&mut h, ch.section.len());
                for &v in &ch.section {
                    hash_f64(&mut h, v);
                }
            }
            hash_usize(&mut h, s.overlaps.len());
            for ov in &s.overlaps {
                hash_usize(&mut h, ov.chart_a);
                hash_usize(&mut h, ov.chart_b);
                hash_usize(&mut h, ov.transition_row_major.len());
                for &v in &ov.transition_row_major {
                    hash_f64(&mut h, v);
                }
            }
            hash_f64(&mut h, s.det_floor);
            hash_f64(&mut h, s.eps_glue);
            hash_f64(&mut h, s.eps_cocycle);
        }
        RatchetInput::Continuation(b) => {
            h.update(b"R3");
            hash_usize(&mut h, b.checkpoints.len());
            for cp in &b.checkpoints {
                hash_f64(&mut h, cp.s);
                hash_usize(&mut h, cp.x.len());
                for &v in &cp.x {
                    hash_f64(&mut h, v);
                }
                hash_usize(&mut h, cp.objectives.len());
                for &v in &cp.objectives {
                    hash_f64(&mut h, v);
                }
                hash_usize(&mut h, cp.kkt_residual.len());
                for &v in &cp.kkt_residual {
                    hash_f64(&mut h, v);
                }
                hash_usize(&mut h, cp.jacobian_row_major.len());
                for &v in &cp.jacobian_row_major {
                    hash_f64(&mut h, v);
                }
                hash_usize(&mut h, cp.tangent.len());
                for &v in &cp.tangent {
                    hash_f64(&mut h, v);
                }
            }
            h.update(&[u8::from(b.lipschitz_verified)]);
            hash_f64(&mut h, b.lipschitz_constant);
            hash_f64(&mut h, b.eps_kkt);
            hash_f64(&mut h, b.sigma_floor);
            hash_f64(&mut h, b.max_step);
            hash_f64(&mut h, b.cos_min);
        }
    }
    *h.finalize().as_bytes()
}

fn hash_outcome(h: &mut Hasher, outcome: &RatchetOutcome) {
    match outcome {
        RatchetOutcome::RestrictedTheoremVerified(cert) => {
            h.update(b"VERIFIED");
            match cert {
                TheoremCertificate::CechSingleComponentSimplyConnected {
                    vertices,
                    edges,
                    triangles,
                    beta_0,
                    beta_1,
                    scale_r,
                    min_edge_margin_distance,
                } => {
                    h.update(b"C1");
                    hash_usize(h, *vertices);
                    hash_usize(h, *edges);
                    hash_usize(h, *triangles);
                    hash_usize(h, *beta_0);
                    hash_usize(h, *beta_1);
                    hash_f64(h, *scale_r);
                    hash_f64(h, *min_edge_margin_distance);
                }
                TheoremCertificate::CellularSheafGlued {
                    charts,
                    overlaps,
                    triples,
                    max_gluing_residual,
                    max_cocycle_error,
                } => {
                    h.update(b"C2");
                    hash_usize(h, *charts);
                    hash_usize(h, *overlaps);
                    hash_usize(h, *triples);
                    hash_f64(h, *max_gluing_residual);
                    hash_f64(h, *max_cocycle_error);
                }
                TheoremCertificate::KktContinuationRegular {
                    steps,
                    min_sigma_min,
                    det_sign,
                    max_kkt_residual,
                    max_kantorovich_ratio,
                } => {
                    h.update(b"C3");
                    hash_usize(h, *steps);
                    hash_f64(h, *min_sigma_min);
                    h.update(&[*det_sign as u8]);
                    hash_f64(h, *max_kkt_residual);
                    hash_f64(h, *max_kantorovich_ratio);
                }
            }
        }
        RatchetOutcome::ObstructionRefuted(obs) => {
            h.update(b"OBSTRUCTION");
            match obs {
                ObstructionWitness::DisconnectedComponents {
                    beta_0,
                    component_sizes,
                    min_inter_component_gap,
                    witness_pair,
                } => {
                    h.update(b"O1");
                    hash_usize(h, *beta_0);
                    hash_usize(h, component_sizes.len());
                    for &sz in component_sizes {
                        hash_usize(h, sz);
                    }
                    hash_f64(h, *min_inter_component_gap);
                    hash_usize(h, witness_pair.0);
                    hash_usize(h, witness_pair.1);
                }
                ObstructionWitness::TopologicalHoleCycle {
                    beta_0,
                    beta_1,
                    cycle_edges,
                } => {
                    h.update(b"O2");
                    hash_usize(h, *beta_0);
                    hash_usize(h, *beta_1);
                    hash_usize(h, cycle_edges.len());
                    for &(u, v) in cycle_edges {
                        hash_usize(h, u);
                        hash_usize(h, v);
                    }
                }
                ObstructionWitness::DisconnectedCoverNerve {
                    beta_0,
                    component_sizes,
                } => {
                    h.update(b"O3");
                    hash_usize(h, *beta_0);
                    hash_usize(h, component_sizes.len());
                    for &sz in component_sizes {
                        hash_usize(h, sz);
                    }
                }
                ObstructionWitness::GluingMismatch {
                    chart_a,
                    chart_b,
                    residual,
                    tolerance,
                } => {
                    h.update(b"O4");
                    hash_usize(h, *chart_a);
                    hash_usize(h, *chart_b);
                    hash_f64(h, *residual);
                    hash_f64(h, *tolerance);
                }
                ObstructionWitness::CocycleObstruction {
                    triple,
                    holonomy_error,
                    tolerance,
                } => {
                    h.update(b"O5");
                    for &idx in triple {
                        hash_usize(h, idx);
                    }
                    hash_f64(h, *holonomy_error);
                    hash_f64(h, *tolerance);
                }
                ObstructionWitness::FoldOrBifurcationSingularity {
                    step,
                    s,
                    sigma_min,
                    floor,
                } => {
                    h.update(b"O6");
                    hash_usize(h, *step);
                    hash_f64(h, *s);
                    hash_f64(h, *sigma_min);
                    hash_f64(h, *floor);
                }
                ObstructionWitness::OrientationReversalBifurcation {
                    step,
                    det_prev,
                    det_next,
                } => {
                    h.update(b"O7");
                    hash_usize(h, *step);
                    hash_f64(h, *det_prev);
                    hash_f64(h, *det_next);
                }
                ObstructionWitness::ContinuationBranchJump {
                    step,
                    step_norm,
                    tangent_alignment,
                    reason,
                } => {
                    h.update(b"O8");
                    hash_usize(h, *step);
                    hash_f64(h, *step_norm);
                    hash_f64(h, *tangent_alignment);
                    hash_str(h, reason);
                }
                ObstructionWitness::KktResidualViolation {
                    step,
                    residual_inf,
                    tolerance,
                } => {
                    h.update(b"O9");
                    hash_usize(h, *step);
                    hash_f64(h, *residual_inf);
                    hash_f64(h, *tolerance);
                }
            }
        }
        RatchetOutcome::ExecutableNoClaim(reason) => {
            h.update(b"NOCLAIM");
            match reason {
                NoClaimReason::InsufficientSample { found, required } => {
                    h.update(b"N1");
                    hash_usize(h, *found);
                    hash_usize(h, *required);
                }
                NoClaimReason::InvalidOrNonFiniteInput { detail } => {
                    h.update(b"N2");
                    hash_str(h, detail);
                }
                NoClaimReason::DimensionMismatch { expected, found } => {
                    h.update(b"N3");
                    hash_usize(h, *expected);
                    hash_usize(h, *found);
                }
                NoClaimReason::DominatedPointsPresent {
                    dominator,
                    dominated,
                } => {
                    h.update(b"N4");
                    hash_usize(h, *dominator);
                    hash_usize(h, *dominated);
                }
                NoClaimReason::DensityAssumptionUnverified {
                    verified,
                    hausdorff_radius,
                    required_max,
                } => {
                    h.update(b"N5");
                    h.update(&[u8::from(*verified)]);
                    hash_f64(h, *hausdorff_radius);
                    hash_f64(h, *required_max);
                }
                NoClaimReason::ScaleNearDegenerateEdge {
                    vertex_a,
                    vertex_b,
                    distance,
                    scale_r,
                    margin,
                } => {
                    h.update(b"N6");
                    hash_usize(h, *vertex_a);
                    hash_usize(h, *vertex_b);
                    hash_f64(h, *distance);
                    hash_f64(h, *scale_r);
                    hash_f64(h, *margin);
                }
                NoClaimReason::ChartAssumptionUnverified { chart_or_overlap } => {
                    h.update(b"N7");
                    hash_str(h, chart_or_overlap);
                }
                NoClaimReason::LipschitzAssumptionUnverified => {
                    h.update(b"N8");
                }
                NoClaimReason::NonMonotoneContinuationParameter {
                    step,
                    prev_s,
                    next_s,
                } => {
                    h.update(b"N9");
                    hash_usize(h, *step);
                    hash_f64(h, *prev_s);
                    hash_f64(h, *next_s);
                }
                NoClaimReason::KantorovichMarginUnmet {
                    step,
                    contraction_ratio,
                    limit,
                } => {
                    h.update(b"N10");
                    hash_usize(h, *step);
                    hash_f64(h, *contraction_ratio);
                    hash_f64(h, *limit);
                }
                NoClaimReason::BudgetExceeded {
                    resource,
                    used,
                    limit,
                } => {
                    h.update(b"N11");
                    hash_str(h, resource);
                    hash_usize(h, *used);
                    hash_usize(h, *limit);
                }
                NoClaimReason::Cancelled => {
                    h.update(b"N12");
                }
            }
        }
    }
}

/// Compute the BLAKE3 seal for a [`RatchetReceipt`] (excluding `seal_digest` itself).
#[must_use]
pub fn compute_receipt_seal(receipt: &RatchetReceipt) -> [u8; 32] {
    let mut h = Hasher::new();
    h.update(b"fs-dfo.pareto-topology.receipt-seal.v1");
    hash_str(&mut h, &receipt.schema_version);
    hash_str(&mut h, receipt.ratchet_id.as_str());
    hash_str(&mut h, &receipt.ratchet_version);
    hash_str(&mut h, &receipt.feature_gate);
    h.update(&receipt.spec_digest);
    h.update(&receipt.input_digest);
    hash_outcome(&mut h, &receipt.outcome);
    hash_usize(&mut h, receipt.ops_used);
    *h.finalize().as_bytes()
}

fn build_receipt(input: &RatchetInput, outcome: RatchetOutcome, ops_used: usize) -> RatchetReceipt {
    let id = input.ratchet_id();
    let spec = ratchet_spec(id);
    let mut receipt = RatchetReceipt {
        schema_version: RECEIPT_SCHEMA_VERSION.to_string(),
        ratchet_id: id,
        ratchet_version: spec.version.to_string(),
        feature_gate: spec.feature_gate.to_string(),
        spec_digest: spec_digest(&spec),
        input_digest: input_digest(input),
        outcome,
        ops_used,
        seal_digest: [0u8; 32],
    };
    receipt.seal_digest = compute_receipt_seal(&receipt);
    receipt
}

// ============================================================================
// Pure Linear Algebra & GF(2) Exact Bitset Primitives (Safe, Deterministic)
// ============================================================================

fn euclidean_dist(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        sum += d * d;
    }
    sum.sqrt()
}

/// Returns `true` iff `a` strictly Pareto-dominates `b` under minimization.
fn dominates_min(a: &[f64], b: &[f64]) -> bool {
    let mut strictly_better = false;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x > y {
            return false;
        }
        if x < y {
            strictly_better = true;
        }
    }
    strictly_better
}

/// Dense GF(2) bitset vector stored in `u64` words.
#[derive(Debug, Clone, PartialEq, Eq)]
struct BitVec {
    words: Vec<u64>,
}

impl BitVec {
    fn zeros(bits: usize) -> Self {
        let n_words = bits.div_ceil(64);
        Self {
            words: vec![0u64; n_words],
        }
    }

    fn set(&mut self, bit: usize) {
        let w = bit / 64;
        let b = bit % 64;
        if let Some(slot) = self.words.get_mut(w) {
            *slot |= 1u64 << b;
        }
    }

    fn xor_assign(&mut self, other: &Self) {
        for (dst, &src) in self.words.iter_mut().zip(other.words.iter()) {
            *dst ^= src;
        }
    }

    fn highest_bit(&self) -> Option<usize> {
        for (idx, &w) in self.words.iter().enumerate().rev() {
            if w != 0 {
                let bit_in_word = 63 - (w.leading_zeros() as usize);
                return Some(idx * 64 + bit_in_word);
            }
        }
        None
    }

    fn set_indices(&self) -> Vec<usize> {
        let mut out = Vec::new();
        for (w_idx, &word) in self.words.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                out.push(w_idx * 64 + tz);
                w &= w - 1;
            }
        }
        out
    }
}

/// GF(2) column-echelon basis indexed by pivot row (`highest_bit`).
#[derive(Debug, Clone)]
struct Gf2Basis {
    pivots: BTreeMap<usize, BitVec>,
}

impl Gf2Basis {
    fn new() -> Self {
        Self {
            pivots: BTreeMap::new(),
        }
    }

    /// Reduce `col` against existing pivots; returns `true` if `col` was linearly independent and inserted.
    fn insert(&mut self, mut col: BitVec, ops: &mut usize, max_ops: usize) -> Result<bool, ()> {
        while let Some(p) = col.highest_bit() {
            *ops = ops.saturating_add(1);
            if *ops > max_ops {
                return Err(());
            }
            if let Some(basis_col) = self.pivots.get(&p) {
                col.xor_assign(basis_col);
            } else {
                self.pivots.insert(p, col);
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Returns `true` iff `vec` lies in the span of this basis.
    fn contains(&self, mut vec: BitVec, ops: &mut usize, max_ops: usize) -> Result<bool, ()> {
        while let Some(p) = vec.highest_bit() {
            *ops = ops.saturating_add(1);
            if *ops > max_ops {
                return Err(());
            }
            if let Some(basis_col) = self.pivots.get(&p) {
                vec.xor_assign(basis_col);
            } else {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn rank(&self) -> usize {
        self.pivots.len()
    }
}

/// Exact pivoted LU determinant for a row-major `n x n` matrix. Returns `None` on non-finite or bad shape.
fn matrix_determinant(n: usize, mat: &[f64]) -> Option<f64> {
    if n == 0 || mat.len() != n * n || mat.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let mut a = mat.to_vec();
    let mut sign = 1.0_f64;
    for k in 0..n {
        let mut pivot_row = k;
        let mut pivot_abs = a[k * n + k].abs();
        for r in (k + 1)..n {
            let v = a[r * n + k].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = r;
            }
        }
        if pivot_abs == 0.0 {
            return Some(0.0);
        }
        if pivot_row != k {
            for c in 0..n {
                a.swap(k * n + c, pivot_row * n + c);
            }
            sign = -sign;
        }
        let diag = a[k * n + k];
        for r in (k + 1)..n {
            let factor = a[r * n + k] / diag;
            a[r * n + k] = 0.0;
            for c in (k + 1)..n {
                a[r * n + c] -= factor * a[k * n + c];
            }
        }
    }
    let mut det = sign;
    for i in 0..n {
        det *= a[i * n + i];
    }
    det.is_finite().then_some(det)
}

/// Compute `sigma_min(J) = sqrt(max(0, lambda_min(J^T J)))` via cyclic Jacobi symmetric eigensolver.
fn smallest_singular_value(n: usize, mat: &[f64], ops: &mut usize, max_ops: usize) -> Option<f64> {
    if n == 0 || mat.len() != n * n || mat.iter().any(|v| !v.is_finite()) {
        return None;
    }
    // Form symmetric Gram matrix G = J^T J.
    let mut g = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in i..n {
            let mut sum = 0.0_f64;
            for k in 0..n {
                sum += mat[k * n + i] * mat[k * n + j];
            }
            g[i * n + j] = sum;
            g[j * n + i] = sum;
            *ops = ops.saturating_add(1);
            if *ops > max_ops {
                return None;
            }
        }
    }
    if n == 1 {
        return Some(g[0].max(0.0).sqrt());
    }
    let scale = g
        .iter()
        .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
        .max(1e-300);
    let tol = 1e-14 * scale;
    let max_sweeps = 64usize;
    for _ in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = g[p * n + q];
                max_off = max_off.max(apq.abs());
                if apq.abs() <= tol {
                    continue;
                }
                let app = g[p * n + p];
                let aqq = g[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                g[p * n + p] = app - t * apq;
                g[q * n + q] = aqq + t * apq;
                g[p * n + q] = 0.0;
                g[q * n + p] = 0.0;
                for r in 0..n {
                    if r != p && r != q {
                        let arp = g[r * n + p];
                        let arq = g[r * n + q];
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        g[r * n + p] = nrp;
                        g[p * n + r] = nrp;
                        g[r * n + q] = nrq;
                        g[q * n + r] = nrq;
                    }
                }
                *ops = ops.saturating_add(n);
                if *ops > max_ops {
                    return None;
                }
            }
        }
        if max_off <= tol {
            break;
        }
    }
    let mut min_eig = f64::INFINITY;
    for i in 0..n {
        min_eig = min_eig.min(g[i * n + i]);
    }
    if !min_eig.is_finite() {
        return None;
    }
    Some(min_eig.max(0.0).sqrt())
}

fn mat_vec_mul(k: usize, m: &[f64], v: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; k];
    for r in 0..k {
        let mut s = 0.0_f64;
        for c in 0..k {
            s += m[r * k + c] * v[c];
        }
        out[r] = s;
    }
    out
}

fn mat_mat_mul(k: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; k * k];
    for r in 0..k {
        for c in 0..k {
            let mut s = 0.0_f64;
            for t in 0..k {
                s += a[r * k + t] * b[t * k + c];
            }
            out[r * k + c] = s;
        }
    }
    out
}

fn frobenius_diff(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        s += d * d;
    }
    s.sqrt()
}

/// Disjoint-set union for connected-component counting and independent cross-checks.
struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        if ra < rb {
            self.parent[rb] = ra;
        } else {
            self.parent[ra] = rb;
        }
        true
    }
}

// ============================================================================
// Ratchet 1: Cech / Vietoris-Rips Connectedness & GF(2) H0 / H1 Homology
// ============================================================================

/// Evaluate Ratchet 1 (`R1_CECH_CONNECTEDNESS_AND_H0_H1`) and return a sealed [`RatchetReceipt`].
pub fn evaluate_cech_topology(
    input: &CechTopologyInput,
    budget: RatchetBudget,
    mut cancelled: impl FnMut() -> bool,
) -> RatchetReceipt {
    let wrapped = RatchetInput::Cech(input.clone());
    let (outcome, ops) = run_cech_topology(input, budget, &mut cancelled);
    build_receipt(&wrapped, outcome, ops)
}

fn run_cech_topology(
    input: &CechTopologyInput,
    budget: RatchetBudget,
    cancelled: &mut dyn FnMut() -> bool,
) -> (RatchetOutcome, usize) {
    let mut ops = 0usize;
    if cancelled() {
        return (RatchetOutcome::ExecutableNoClaim(NoClaimReason::Cancelled), ops);
    }
    let n = input.points.len();
    if n < 3 {
        return (
            RatchetOutcome::ExecutableNoClaim(NoClaimReason::InsufficientSample {
                found: n,
                required: 3,
            }),
            ops,
        );
    }
    if n > budget.max_vertices {
        return (
            RatchetOutcome::ExecutableNoClaim(NoClaimReason::BudgetExceeded {
                resource: "vertices",
                used: n,
                limit: budget.max_vertices,
            }),
            ops,
        );
    }
    let m = input.points[0].len();
    if m < 2 {
        return (
            RatchetOutcome::ExecutableNoClaim(NoClaimReason::InvalidOrNonFiniteInput {
                detail: format!("objective dimension M must be >= 2, got {m}"),
            }),
            ops,
        );
    }
    for pt in &input.points {
        if pt.len() != m {
            return (
                RatchetOutcome::ExecutableNoClaim(NoClaimReason::DimensionMismatch {
                    expected: m,
                    found: pt.len(),
                }),
                ops,
            );
        }
        if pt.iter().any(|v| !v.is_finite()) {
            return (
                RatchetOutcome::ExecutableNoClaim(NoClaimReason::InvalidOrNonFiniteInput {
                    detail: "non-finite objective coordinate".to_string(),
                }),
                ops,
            );
        }
    }
    if !(input.scale_r.is_finite()
        && input.scale_r > 0.0
        && input.edge_stability_margin.is_finite()
        && input.edge_stability_margin >= 0.0
        && input.edge_stability_margin < input.scale_r)
    {
        return (
            RatchetOutcome::ExecutableNoClaim(NoClaimReason::InvalidOrNonFiniteInput {
                detail: "scale_r > 0 and 0 <= edge_stability_margin < scale_r required".to_string(),
            }),
            ops,
        );
    }
    let required_max_h = 0.5 * input.scale_r;
    if !input.density_assumption_verified
        || !input.verified_hausdorff_radius.is_finite()
        || input.verified_hausdorff_radius <= 0.0
        || input.verified_hausdorff_radius > required_max_h
    {
        return (
            RatchetOutcome::ExecutableNoClaim(NoClaimReason::DensityAssumptionUnverified {
                verified: input.density_assumption_verified,
                hausdorff_radius: input.verified_hausdorff_radius,
                required_max: required_max_h,
            }),
            ops,
        );
    }

    // Check mutual non-dominance (strict Pareto front sample hypothesis).
    for i in 0..n {
        if cancelled() {
            return (RatchetOutcome::ExecutableNoClaim(NoClaimReason::Cancelled), ops);
        }
        for j in (i + 1)..n {
            ops = ops.saturating_add(1);
            if ops > budget.max_ops {
                return (
                    RatchetOutcome::ExecutableNoClaim(NoClaimReason::BudgetExceeded {
                        resource: "ops",
                        used: ops,
                        limit: budget.max_ops,
                    }),
                    ops,
                );
            }
            if dominates_min(&input.points[i], &input.points[j]) {
                return (
                    RatchetOutcome::ExecutableNoClaim(NoClaimReason::DominatedPointsPresent {
                        dominator: i,
                        dominated: j,
                    }),
                    ops,
                );
            }
            if dominates_min(&input.points[j], &input.points[i]) {
                return (
                    RatchetOutcome::ExecutableNoClaim(NoClaimReason::DominatedPointsPresent {
                        dominator: j,
                        dominated: i,
                    }),
                    ops,
                );
            }
        }
    }

    // Build distance matrix, stability margin check, and 1-skeleton edges.
    let mut dists = vec![0.0_f64; n * n];
    let mut edges: Vec<(usize, usize)> = Vec::new();
    let mut edge_index: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut min_margin_dist = f64::INFINITY;

    for i in 0..n {
        if cancelled() {
            return (RatchetOutcome::ExecutableNoClaim(NoClaimReason::Cancelled), ops);
        }
        for j in (i + 1)..n {
            let d = euclidean_dist(&input.points[i], &input.points[j]);
            dists[i * n + j] = d;
            dists[j * n + i] = d;
            let gap = (d - input.scale_r).abs();
            min_margin_dist = min_margin_dist.min(gap);
            if gap <= input.edge_stability_margin {
                return (
                    RatchetOutcome::ExecutableNoClaim(NoClaimReason::ScaleNearDegenerateEdge {
                        vertex_a: i,
                        vertex_b: j,
                        distance: d,
                        scale_r: input.scale_r,
                        margin: input.edge_stability_margin,
                    }),
                    ops,
                );
            }
            if d < input.scale_r {
                let eid = edges.len();
                edges.push((i, j));
                edge_index.insert((i, j), eid);
                adj[i].push(j);
                adj[j].push(i);
                if n + edges.len() > budget.max_simplices {
                    return (
                        RatchetOutcome::ExecutableNoClaim(NoClaimReason::BudgetExceeded {
                            resource: "simplices",
                            used: n + edges.len(),
                            limit: budget.max_simplices,
                        }),
                        ops,
                    );
                }
            }
        }
    }

    // Compute exact d_1 rank and fundamental 1-cycle basis over GF(2) simultaneously.
    let mut d1_basis = Gf2Basis::new();
    let mut tree_adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    let mut non_tree_edges: Vec<usize> = Vec::new();

    for (eid, &(u, v)) in edges.iter().enumerate() {
        if cancelled() {
            return (RatchetOutcome::ExecutableNoClaim(NoClaimReason::Cancelled), ops);
        }
        let mut col = BitVec::zeros(n);
        col.set(u);
        col.set(v);
        match d1_basis.insert(col, &mut ops, budget.max_ops) {
            Ok(true) => {
                tree_adj[u].push((v, eid));
                tree_adj[v].push((u, eid));
            }
            Ok(false) => {
                non_tree_edges.push(eid);
            }
            Err(()) => {
                return (
                    RatchetOutcome::ExecutableNoClaim(NoClaimReason::BudgetExceeded {
                        resource: "ops",
                        used: ops,
                        limit: budget.max_ops,
                    }),
                    ops,
                );
            }
        }
    }
    let rank_d1 = d1_basis.rank();
    let beta_0 = n - rank_d1;

    // If disconnected (`beta_0 > 1`), emit constructive DisconnectedComponents witness immediately.
    if beta_0 > 1 {
        let mut comp_id = vec![usize::MAX; n];
        let mut comp_sizes = Vec::new();
        for start in 0..n {
            if comp_id[start] != usize::MAX {
                continue;
            }
            let cid = comp_sizes.len();
            let mut stack = vec![start];
            comp_id[start] = cid;
            let mut sz = 0usize;
            while let Some(u) = stack.pop() {
                sz += 1;
                for &w in &adj[u] {
                    if comp_id[w] == usize::MAX {
                        comp_id[w] = cid;
                        stack.push(w);
                    }
                }
            }
            comp_sizes.push(sz);
        }
        comp_sizes.sort_unstable();
        let mut min_gap = f64::INFINITY;
        let mut witness_pair = (0usize, 1usize);
        for i in 0..n {
            for j in (i + 1)..n {
                if comp_id[i] != comp_id[j] {
                    let d = dists[i * n + j];
                    if d < min_gap {
                        min_gap = d;
                        witness_pair = (i, j);
                    }
                }
            }
        }
        return (
            RatchetOutcome::ObstructionRefuted(ObstructionWitness::DisconnectedComponents {
                beta_0,
                component_sizes: comp_sizes,
                min_inter_component_gap: min_gap,
                witness_pair,
            }),
            ops,
        );
    }

    // Enumerate 2-simplices (triangles) and compute exact rank(d_2) over GF(2).
    let mut triangles = 0usize;
    let mut d2_basis = Gf2Basis::new();
    let e_count = edges.len();
    for i in 0..n {
        if cancelled() {
            return (RatchetOutcome::ExecutableNoClaim(NoClaimReason::Cancelled), ops);
        }
        for &j in &adj[i] {
            if j <= i {
                continue;
            }
            for &k in &adj[j] {
                if k <= j {
                    continue;
                }
                if dists[i * n + k] < input.scale_r {
                    triangles += 1;
                    if n + e_count + triangles > budget.max_simplices {
                        return (
                            RatchetOutcome::ExecutableNoClaim(NoClaimReason::BudgetExceeded {
                                resource: "simplices",
                                used: n + e_count + triangles,
                                limit: budget.max_simplices,
                            }),
                            ops,
                        );
                    }
                    let mut col = BitVec::zeros(e_count);
                    if let (Some(&e_ij), Some(&e_ik), Some(&e_jk)) = (
                        edge_index.get(&(i, j)),
                        edge_index.get(&(i, k)),
                        edge_index.get(&(j, k)),
                    ) {
                        col.set(e_ij);
                        col.set(e_ik);
                        col.set(e_jk);
                    }
                    if d2_basis.insert(col, &mut ops, budget.max_ops).is_err() {
                        return (
                            RatchetOutcome::ExecutableNoClaim(NoClaimReason::BudgetExceeded {
                                resource: "ops",
                                used: ops,
                                limit: budget.max_ops,
                            }),
                            ops,
                        );
                    }
                }
            }
        }
    }

    let nullity_d1 = e_count - rank_d1;
    let rank_d2 = d2_basis.rank();
    let beta_1 = nullity_d1.saturating_sub(rank_d2);

    if beta_1 > 0 {
        // Construct an explicit non-bounding fundamental 1-cycle witness:
        // for each non-tree edge (u, v), trace unique spanning-tree path u -> v and test `c not in im(d_2)`.
        let mut witness_edges = Vec::new();
        for &chord_eid in &non_tree_edges {
            let (u, v) = edges[chord_eid];
            let path_edges = find_tree_path_edges(n, &tree_adj, u, v);
            let mut cycle = BitVec::zeros(e_count);
            cycle.set(chord_eid);
            for &pe in &path_edges {
                cycle.set(pe);
            }
            match d2_basis.contains(cycle.clone(), &mut ops, budget.max_ops) {
                Ok(false) => {
                    witness_edges = cycle.set_indices().into_iter().map(|idx| edges[idx]).collect();
                    break;
                }
                Ok(true) => {}
                Err(()) => {
                    return (
                        RatchetOutcome::ExecutableNoClaim(NoClaimReason::BudgetExceeded {
                            resource: "ops",
                            used: ops,
                            limit: budget.max_ops,
                        }),
                        ops,
                    );
                }
            }
        }
        return (
            RatchetOutcome::ObstructionRefuted(ObstructionWitness::TopologicalHoleCycle {
                beta_0,
                beta_1,
                cycle_edges: witness_edges,
            }),
            ops,
        );
    }

    (
        RatchetOutcome::RestrictedTheoremVerified(
            TheoremCertificate::CechSingleComponentSimplyConnected {
                vertices: n,
                edges: e_count,
                triangles,
                beta_0,
                beta_1,
                scale_r: input.scale_r,
                min_edge_margin_distance: min_margin_dist,
            },
        ),
        ops,
    )
}

fn find_tree_path_edges(n: usize, tree_adj: &[Vec<(usize, usize)>], start: usize, goal: usize) -> Vec<usize> {
    let mut parent: Vec<Option<(usize, usize)>> = vec![None; n];
    let mut visited = vec![false; n];
    let mut queue = std::collections::VecDeque::new();
    visited[start] = true;
    queue.push_back(start);
    while let Some(u) = queue.pop_front() {
        if u == goal {
            break;
        }
        for &(w, eid) in &tree_adj[u] {
            if !visited[w] {
                visited[w] = true;
                parent[w] = Some((u, eid));
                queue.push_back(w);
            }
        }
    }
    let mut out = Vec::new();
    let mut cur = goal;
    while let Some((p, eid)) = parent[cur] {
        out.push(eid);
        cur = p;
    }
    out
}

// ============================================================================
// Ratchet 2: Cellular Sheaf 0-Cocycle Gluing & 1-Cocycle Holonomy Obstruction
// ============================================================================

/// Evaluate Ratchet 2 (`R2_CELLULAR_SHEAF_GLUING_COCYCLE`) and return a sealed [`RatchetReceipt`].
pub fn evaluate_cellular_sheaf(
    input: &CellularSheafInput,
    budget: RatchetBudget,
    mut cancelled: impl FnMut() -> bool,
) -> RatchetReceipt {
    let wrapped = RatchetInput::Sheaf(input.clone());
    let (outcome, ops) = run_cellular_sheaf(input, budget, &mut cancelled);
    build_receipt(&wrapped, outcome, ops)
}

fn run_cellular_sheaf(
    input: &CellularSheafInput,
    budget: RatchetBudget,
    cancelled: &mut dyn FnMut() -> bool,
) -> (RatchetOutcome, usize) {
    let mut ops = 0usize;
    if cancelled() {
        return (RatchetOutcome::ExecutableNoClaim(NoClaimReason::Cancelled), ops);
    }
    let k = input.fiber_dim;
    if k == 0 {
        return (
            RatchetOutcome::ExecutableNoClaim(NoClaimReason::InvalidOrNonFiniteInput {
                detail: "fiber_dim must be >= 1".to_string(),
            }),
            ops,
        );
    }
    let c_count = input.charts.len();
    if c_count < 2 {
        return (
            RatchetOutcome::ExecutableNoClaim(NoClaimReason::InsufficientSample {
                found: c_count,
                required: 2,
            }),
            ops,
        );
    }
    if c_count > budget.max_charts {
        return (
            RatchetOutcome::ExecutableNoClaim(NoClaimReason::BudgetExceeded {
                resource: "charts",
                used: c_count,
                limit: budget.max_charts,
            }),
            ops,
        );
    }
    if !(input.det_floor.is_finite()
        && input.det_floor > 0.0
        && input.eps_glue.is_finite()
        && input.eps_glue >= 0.0
        && input.eps_cocycle.is_finite()
        && input.eps_cocycle >= 0.0)
    {
        return (
            RatchetOutcome::ExecutableNoClaim(NoClaimReason::InvalidOrNonFiniteInput {
                detail: "det_floor > 0, eps_glue >= 0, eps_cocycle >= 0 must be finite".to_string(),
            }),
            ops,
        );
    }

    for (idx, ch) in input.charts.iter().enumerate() {
        if ch.section.len() != k {
            return (
                RatchetOutcome::ExecutableNoClaim(NoClaimReason::DimensionMismatch {
                    expected: k,
                    found: ch.section.len(),
                }),
                ops,
            );
        }
        if ch.section.iter().any(|v| !v.is_finite()) {
            return (
                RatchetOutcome::ExecutableNoClaim(NoClaimReason::InvalidOrNonFiniteInput {
                    detail: format!("non-finite section value in chart {idx}"),
                }),
                ops,
            );
        }
        if !ch.full_rank_verified {
            return (
                RatchetOutcome::ExecutableNoClaim(NoClaimReason::ChartAssumptionUnverified {
                    chart_or_overlap: format!("chart_{idx}_rank_unverified"),
                }),
                ops,
            );
        }
    }

    let mut transition_map: BTreeMap<(usize, usize), &[f64]> = BTreeMap::new();
    let mut uf = UnionFind::new(c_count);

    for (ov_idx, ov) in input.overlaps.iter().enumerate() {
        if cancelled() {
            return (RatchetOutcome::ExecutableNoClaim(NoClaimReason::Cancelled), ops);
        }
        if ov.chart_a >= c_count || ov.chart_b >= c_count || ov.chart_a == ov.chart_b {
            return (
                RatchetOutcome::ExecutableNoClaim(NoClaimReason::InvalidOrNonFiniteInput {
                    detail: format!("invalid overlap endpoints ({}, {})", ov.chart_a, ov.chart_b),
                }),
                ops,
            );
        }
        if ov.transition_row_major.len() != k * k {
            return (
                RatchetOutcome::ExecutableNoClaim(NoClaimReason::DimensionMismatch {
                    expected: k * k,
                    found: ov.transition_row_major.len(),
                }),
                ops,
            );
        }
        let Some(det) = matrix_determinant(k, &ov.transition_row_major) else {
            return (
                RatchetOutcome::ExecutableNoClaim(NoClaimReason::InvalidOrNonFiniteInput {
                    detail: format!("non-finite transition matrix on overlap {ov_idx}"),
                }),
                ops,
            );
        };
        ops = ops.saturating_add(k * k);
        if ops > budget.max_ops {
            return (
                RatchetOutcome::ExecutableNoClaim(NoClaimReason::BudgetExceeded {
                    resource: "ops",
                    used: ops,
                    limit: budget.max_ops,
                }),
                ops,
            );
        }
        if det.abs() < input.det_floor {
            return (
                RatchetOutcome::ExecutableNoClaim(NoClaimReason::ChartAssumptionUnverified {
                    chart_or_overlap: format!("overlap_{}_{}_singular_transition", ov.chart_a, ov.chart_b),
                }),
                ops,
            );
        }
        if transition_map
            .insert((ov.chart_a, ov.chart_b), ov.transition_row_major.as_slice())
            .is_some()
        {
            return (
                RatchetOutcome::ExecutableNoClaim(NoClaimReason::InvalidOrNonFiniteInput {
                    detail: format!("duplicate overlap ({}, {})", ov.chart_a, ov.chart_b),
                }),
                ops,
            );
        }
        uf.union(ov.chart_a, ov.chart_b);
    }

    // 1. Check cover nerve connectivity (`beta_0 == 1`).
    let mut comp_counts: BTreeMap<usize, usize> = BTreeMap::new();
    for i in 0..c_count {
        let root = uf.find(i);
        *comp_counts.entry(root).or_insert(0) += 1;
    }
    if comp_counts.len() > 1 {
        let mut sizes: Vec<usize> = comp_counts.into_values().collect();
        sizes.sort_unstable();
        return (
            RatchetOutcome::ObstructionRefuted(ObstructionWitness::DisconnectedCoverNerve {
                beta_0: sizes.len(),
                component_sizes: sizes,
            }),
            ops,
        );
    }

    // 2. Check 1-cocycle compatibility on all triple overlaps (a, b, c) where G_ab, G_bc, G_ac exist,
    //    AND reciprocal pairs (a, b) + (b, a) where G_ab * G_ba must equal I_k.
    let mut triples_checked = 0usize;
    let mut max_cocycle_err = 0.0_f64;

    // Check inverse consistency on reciprocal pairs (a, b) & (b, a).
    let mut identity = vec![0.0_f64; k * k];
    for d in 0..k {
        identity[d * k + d] = 1.0;
    }
    for (&(a, b), &g_ab) in &transition_map {
        if let Some(&g_ba) = transition_map.get(&(b, a)) {
            let prod = mat_mat_mul(k, g_ab, g_ba);
            let err = frobenius_diff(&prod, &identity);
            ops = ops.saturating_add(k * k * k);
            if ops > budget.max_ops {
                return (
                    RatchetOutcome::ExecutableNoClaim(NoClaimReason::BudgetExceeded {
                        resource: "ops",
                        used: ops,
                        limit: budget.max_ops,
                    }),
                    ops,
                );
            }
            max_cocycle_err = max_cocycle_err.max(err);
            if err > input.eps_cocycle {
                return (
                    RatchetOutcome::ObstructionRefuted(ObstructionWitness::CocycleObstruction {
                        triple: [a, b, a],
                        holonomy_error: err,
                        tolerance: input.eps_cocycle,
                    }),
                    ops,
                );
            }
        }
    }

    // Check triple overlaps G_ab * G_bc == G_ac and cyclic holonomy G_ab * G_bc * G_ca == I.
    for a in 0..c_count {
        if cancelled() {
            return (RatchetOutcome::ExecutableNoClaim(NoClaimReason::Cancelled), ops);
        }
        for b in 0..c_count {
            if b == a {
                continue;
            }
            let Some(&g_ab) = transition_map.get(&(a, b)) else {
                continue;
            };
            for c in 0..c_count {
                if c == a || c == b {
                    continue;
                }
                let Some(&g_bc) = transition_map.get(&(b, c)) else {
                    continue;
                };
                if let Some(&g_ac) = transition_map.get(&(a, c)) {
                    triples_checked += 1;
                    let prod = mat_mat_mul(k, g_ab, g_bc);
                    let err = frobenius_diff(&prod, g_ac);
                    ops = ops.saturating_add(k * k * k);
                    if ops > budget.max_ops {
                        return (
                            RatchetOutcome::ExecutableNoClaim(NoClaimReason::BudgetExceeded {
                                resource: "ops",
                                used: ops,
                                limit: budget.max_ops,
                            }),
                            ops,
                        );
                    }
                    max_cocycle_err = max_cocycle_err.max(err);
                    if err > input.eps_cocycle {
                        return (
                            RatchetOutcome::ObstructionRefuted(
                                ObstructionWitness::CocycleObstruction {
                                    triple: [a, b, c],
                                    holonomy_error: err,
                                    tolerance: input.eps_cocycle,
                                },
                            ),
                            ops,
                        );
                    }
                }
                if let Some(&g_ca) = transition_map.get(&(c, a)) {
                    triples_checked += 1;
                    let g_abc = mat_mat_mul(k, g_ab, g_bc);
                    let loop_hol = mat_mat_mul(k, &g_abc, g_ca);
                    let err = frobenius_diff(&loop_hol, &identity);
                    ops = ops.saturating_add(2 * k * k * k);
                    if ops > budget.max_ops {
                        return (
                            RatchetOutcome::ExecutableNoClaim(NoClaimReason::BudgetExceeded {
                                resource: "ops",
                                used: ops,
                                limit: budget.max_ops,
                            }),
                            ops,
                        );
                    }
                    max_cocycle_err = max_cocycle_err.max(err);
                    if err > input.eps_cocycle {
                        return (
                            RatchetOutcome::ObstructionRefuted(
                                ObstructionWitness::CocycleObstruction {
                                    triple: [a, b, c],
                                    holonomy_error: err,
                                    tolerance: input.eps_cocycle,
                                },
                            ),
                            ops,
                        );
                    }
                }
            }
        }
    }

    // 3. Check 0-cocycle gluing `||G_{ab} s_b - s_a||_2 <= eps_glue`.
    let mut max_glue_res = 0.0_f64;
    for (&(a, b), &g_ab) in &transition_map {
        let mapped = mat_vec_mul(k, g_ab, &input.charts[b].section);
        let res = euclidean_dist(&mapped, &input.charts[a].section);
        ops = ops.saturating_add(k * k);
        max_glue_res = max_glue_res.max(res);
        if res > input.eps_glue {
            return (
                RatchetOutcome::ObstructionRefuted(ObstructionWitness::GluingMismatch {
                    chart_a: a,
                    chart_b: b,
                    residual: res,
                    tolerance: input.eps_glue,
                }),
                ops,
            );
        }
    }

    (
        RatchetOutcome::RestrictedTheoremVerified(TheoremCertificate::CellularSheafGlued {
            charts: c_count,
            overlaps: input.overlaps.len(),
            triples: triples_checked,
            max_gluing_residual: max_glue_res,
            max_cocycle_error: max_cocycle_err,
        }),
        ops,
    )
}

// ============================================================================
// Ratchet 3: KKT Continuation Regularity & Fold/Bifurcation Obstruction
// ============================================================================

/// Evaluate Ratchet 3 (`R3_KKT_CONTINUATION_BRANCH`) and return a sealed [`RatchetReceipt`].
pub fn evaluate_kkt_continuation(
    input: &ContinuationBranchInput,
    budget: RatchetBudget,
    mut cancelled: impl FnMut() -> bool,
) -> RatchetReceipt {
    let wrapped = RatchetInput::Continuation(input.clone());
    let (outcome, ops) = run_kkt_continuation(input, budget, &mut cancelled);
    build_receipt(&wrapped, outcome, ops)
}

fn run_kkt_continuation(
    input: &ContinuationBranchInput,
    budget: RatchetBudget,
    cancelled: &mut dyn FnMut() -> bool,
) -> (RatchetOutcome, usize) {
    let mut ops = 0usize;
    if cancelled() {
        return (RatchetOutcome::ExecutableNoClaim(NoClaimReason::Cancelled), ops);
    }
    let steps = input.checkpoints.len();
    if steps < 2 {
        return (
            RatchetOutcome::ExecutableNoClaim(NoClaimReason::InsufficientSample {
                found: steps,
                required: 2,
            }),
            ops,
        );
    }
    if steps > budget.max_steps {
        return (
            RatchetOutcome::ExecutableNoClaim(NoClaimReason::BudgetExceeded {
                resource: "steps",
                used: steps,
                limit: budget.max_steps,
            }),
            ops,
        );
    }
    if !(input.eps_kkt.is_finite()
        && input.eps_kkt > 0.0
        && input.sigma_floor.is_finite()
        && input.sigma_floor > 0.0
        && input.max_step.is_finite()
        && input.max_step > 0.0
        && input.cos_min.is_finite()
        && (-1.0..=1.0).contains(&input.cos_min))
    {
        return (
            RatchetOutcome::ExecutableNoClaim(NoClaimReason::InvalidOrNonFiniteInput {
                detail: "continuation tolerances must be finite and positive".to_string(),
            }),
            ops,
        );
    }
    if !input.lipschitz_verified
        || !input.lipschitz_constant.is_finite()
        || input.lipschitz_constant <= 0.0
    {
        return (
            RatchetOutcome::ExecutableNoClaim(NoClaimReason::LipschitzAssumptionUnverified),
            ops,
        );
    }

    let d = input.checkpoints[0].x.len();
    let m = input.checkpoints[0].objectives.len();
    if d == 0 || m < 2 {
        return (
            RatchetOutcome::ExecutableNoClaim(NoClaimReason::InvalidOrNonFiniteInput {
                detail: format!("state dim d >= 1 and objective dim M >= 2 required, got d={d}, M={m}"),
            }),
            ops,
        );
    }

    for (idx, cp) in input.checkpoints.iter().enumerate() {
        if cp.x.len() != d {
            return (
                RatchetOutcome::ExecutableNoClaim(NoClaimReason::DimensionMismatch {
                    expected: d,
                    found: cp.x.len(),
                }),
                ops,
            );
        }
        if cp.objectives.len() != m {
            return (
                RatchetOutcome::ExecutableNoClaim(NoClaimReason::DimensionMismatch {
                    expected: m,
                    found: cp.objectives.len(),
                }),
                ops,
            );
        }
        if cp.kkt_residual.len() != d || cp.tangent.len() != d {
            return (
                RatchetOutcome::ExecutableNoClaim(NoClaimReason::DimensionMismatch {
                    expected: d,
                    found: cp.kkt_residual.len().min(cp.tangent.len()),
                }),
                ops,
            );
        }
        if cp.jacobian_row_major.len() != d * d {
            return (
                RatchetOutcome::ExecutableNoClaim(NoClaimReason::DimensionMismatch {
                    expected: d * d,
                    found: cp.jacobian_row_major.len(),
                }),
                ops,
            );
        }
        if !cp.s.is_finite()
            || cp
                .x
                .iter()
                .chain(&cp.objectives)
                .chain(&cp.kkt_residual)
                .chain(&cp.jacobian_row_major)
                .chain(&cp.tangent)
                .any(|v| !v.is_finite())
        {
            return (
                RatchetOutcome::ExecutableNoClaim(NoClaimReason::InvalidOrNonFiniteInput {
                    detail: format!("non-finite checkpoint entry at step {idx}"),
                }),
                ops,
            );
        }
        if idx > 0 {
            let prev_s = input.checkpoints[idx - 1].s;
            if cp.s <= prev_s {
                return (
                    RatchetOutcome::ExecutableNoClaim(
                        NoClaimReason::NonMonotoneContinuationParameter {
                            step: idx,
                            prev_s,
                            next_s: cp.s,
                        },
                    ),
                    ops,
                );
            }
        }
    }

    let mut min_sigma = f64::INFINITY;
    let mut max_kkt = 0.0_f64;
    let mut max_kant = 0.0_f64;
    let mut first_kantorovich_unmet: Option<(usize, f64)> = None;
    let mut first_det_sign: i8 = 0;
    let mut prev_det = 0.0_f64;

    for (idx, cp) in input.checkpoints.iter().enumerate() {
        if cancelled() {
            return (RatchetOutcome::ExecutableNoClaim(NoClaimReason::Cancelled), ops);
        }
        // 1. KKT residual check.
        let res_inf = cp.kkt_residual.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        max_kkt = max_kkt.max(res_inf);
        if res_inf > input.eps_kkt {
            return (
                RatchetOutcome::ObstructionRefuted(ObstructionWitness::KktResidualViolation {
                    step: idx,
                    residual_inf: res_inf,
                    tolerance: input.eps_kkt,
                }),
                ops,
            );
        }

        // 2. Jacobian regularity (`sigma_min >= sigma_floor`).
        let Some(sigma_min) =
            smallest_singular_value(d, &cp.jacobian_row_major, &mut ops, budget.max_ops)
        else {
            return (
                RatchetOutcome::ExecutableNoClaim(NoClaimReason::BudgetExceeded {
                    resource: "ops",
                    used: ops,
                    limit: budget.max_ops,
                }),
                ops,
            );
        };
        min_sigma = min_sigma.min(sigma_min);
        if sigma_min < input.sigma_floor {
            return (
                RatchetOutcome::ObstructionRefuted(
                    ObstructionWitness::FoldOrBifurcationSingularity {
                        step: idx,
                        s: cp.s,
                        sigma_min,
                        floor: input.sigma_floor,
                    },
                ),
                ops,
            );
        }

        // 3. Determinant sign persistence (catches simple bifurcation / orientation reversal).
        let Some(det) = matrix_determinant(d, &cp.jacobian_row_major) else {
            return (
                RatchetOutcome::ExecutableNoClaim(NoClaimReason::InvalidOrNonFiniteInput {
                    detail: format!("determinant failed at step {idx}"),
                }),
                ops,
            );
        };
        let sign: i8 = if det > 0.0 {
            1
        } else if det < 0.0 {
            -1
        } else {
            0
        };
        if sign == 0 {
            return (
                RatchetOutcome::ObstructionRefuted(
                    ObstructionWitness::FoldOrBifurcationSingularity {
                        step: idx,
                        s: cp.s,
                        sigma_min,
                        floor: input.sigma_floor,
                    },
                ),
                ops,
            );
        }
        if idx == 0 {
            first_det_sign = sign;
        } else if sign != first_det_sign {
            return (
                RatchetOutcome::ObstructionRefuted(
                    ObstructionWitness::OrientationReversalBifurcation {
                        step: idx,
                        det_prev: prev_det,
                        det_next: det,
                    },
                ),
                ops,
            );
        }
        prev_det = det;

        // 4. Step continuity, predictor-tangent alignment, Pareto trade-off non-dominance, and Kantorovich bound.
        if idx > 0 {
            let prev = &input.checkpoints[idx - 1];
            let dx: Vec<f64> = cp.x.iter().zip(&prev.x).map(|(&a, &b)| a - b).collect();
            let step_norm = dx.iter().map(|&v| v * v).sum::<f64>().sqrt();
            let t_norm = prev.tangent.iter().map(|&v| v * v).sum::<f64>().sqrt();
            let cos_align = if step_norm > 0.0 && t_norm > 0.0 {
                let dot: f64 = dx.iter().zip(&prev.tangent).map(|(&a, &b)| a * b).sum();
                (dot / (step_norm * t_norm)).clamp(-1.0, 1.0)
            } else {
                0.0
            };

            if step_norm > input.max_step {
                return (
                    RatchetOutcome::ObstructionRefuted(
                        ObstructionWitness::ContinuationBranchJump {
                            step: idx,
                            step_norm,
                            tangent_alignment: cos_align,
                            reason: "step_norm_exceeded_max_step",
                        },
                    ),
                    ops,
                );
            }
            if cos_align < input.cos_min {
                return (
                    RatchetOutcome::ObstructionRefuted(
                        ObstructionWitness::ContinuationBranchJump {
                            step: idx,
                            step_norm,
                            tangent_alignment: cos_align,
                            reason: "secant_tangent_alignment_broken",
                        },
                    ),
                    ops,
                );
            }
            if dominates_min(&prev.objectives, &cp.objectives)
                || dominates_min(&cp.objectives, &prev.objectives)
            {
                return (
                    RatchetOutcome::ObstructionRefuted(
                        ObstructionWitness::ContinuationBranchJump {
                            step: idx,
                            step_norm,
                            tangent_alignment: cos_align,
                            reason: "adjacent_checkpoint_pareto_dominance_violation",
                        },
                    ),
                    ops,
                );
            }
            let kant_ratio = (input.lipschitz_constant * step_norm) / (sigma_min * sigma_min);
            max_kant = max_kant.max(kant_ratio);
            if (!kant_ratio.is_finite() || kant_ratio >= 0.5) && first_kantorovich_unmet.is_none() {
                first_kantorovich_unmet = Some((idx, kant_ratio));
            }
        }
    }

    // Constructive obstructions above take strict precedence over step-margin NoClaim.
    if let Some((step, contraction_ratio)) = first_kantorovich_unmet {
        return (
            RatchetOutcome::ExecutableNoClaim(NoClaimReason::KantorovichMarginUnmet {
                step,
                contraction_ratio,
                limit: 0.5,
            }),
            ops,
        );
    }

    (
        RatchetOutcome::RestrictedTheoremVerified(TheoremCertificate::KktContinuationRegular {
            steps,
            min_sigma_min: min_sigma,
            det_sign: first_det_sign,
            max_kkt_residual: max_kkt,
            max_kantorovich_ratio: max_kant,
        }),
        ops,
    )
}

// ============================================================================
// Independent Receipt Checker (Detects Both Stale Tampering & Resealed Forgery)
// ============================================================================

/// Independently verify a [`RatchetReceipt`] against its raw [`RatchetInput`] and frozen registry.
///
/// Recomputes `spec_digest`, `input_digest`, `seal_digest`, independently checks witness
/// algebraic invariants (e.g. `d_1(cycle) == 0 mod 2` and union-find `beta_0`), and
/// independently replays the full ratchet check to reject resealed fraudulent receipts.
pub fn verify_ratchet_receipt_independently(
    receipt: &RatchetReceipt,
    input: &RatchetInput,
    budget: RatchetBudget,
    mut cancelled: impl FnMut() -> bool,
) -> Result<(), RatchetError> {
    if receipt.schema_version != RECEIPT_SCHEMA_VERSION {
        return Err(RatchetError::SchemaVersionMismatch {
            found: receipt.schema_version.clone(),
            expected: RECEIPT_SCHEMA_VERSION.to_string(),
        });
    }
    if receipt.feature_gate != RATCHET_FEATURE_GATE {
        return Err(RatchetError::FeatureGateMismatch {
            found: receipt.feature_gate.clone(),
            expected: RATCHET_FEATURE_GATE.to_string(),
        });
    }
    let expected_id = input.ratchet_id();
    let expected_spec = ratchet_spec(expected_id);
    if receipt.ratchet_id != expected_id || receipt.ratchet_version != expected_spec.version {
        return Err(RatchetError::IdentityVersionMismatch {
            ratchet: receipt.ratchet_id.as_str().to_string(),
            found_version: receipt.ratchet_version.clone(),
            expected_version: expected_spec.version.to_string(),
        });
    }
    if receipt.spec_digest != spec_digest(&expected_spec) {
        return Err(RatchetError::SpecDigestMismatch);
    }
    if receipt.input_digest != input_digest(input) {
        return Err(RatchetError::InputDigestMismatch);
    }
    if receipt.seal_digest != compute_receipt_seal(receipt) {
        return Err(RatchetError::SealDigestMismatch);
    }

    // Independent structural witness verification for R1 witnesses.
    if let (
        RatchetInput::Cech(c),
        RatchetOutcome::ObstructionRefuted(ObstructionWitness::TopologicalHoleCycle {
            cycle_edges,
            ..
        }),
    ) = (input, &receipt.outcome)
    {
        if cycle_edges.len() < 3 {
            return Err(RatchetError::InvalidWitnessStructure {
                detail: "1-cycle witness must have at least 3 edges".to_string(),
            });
        }
        // Independently verify `d_1(cycle) == 0 mod 2` (every vertex has even degree) and every edge < r.
        let mut degree: BTreeMap<usize, usize> = BTreeMap::new();
        for &(u, v) in cycle_edges {
            if u >= c.points.len() || v >= c.points.len() || u == v {
                return Err(RatchetError::InvalidWitnessStructure {
                    detail: "cycle edge references invalid vertex".to_string(),
                });
            }
            if euclidean_dist(&c.points[u], &c.points[v]) >= c.scale_r {
                return Err(RatchetError::InvalidWitnessStructure {
                    detail: "cycle edge exceeds Cech scale_r".to_string(),
                });
            }
            *degree.entry(u).or_insert(0) += 1;
            *degree.entry(v).or_insert(0) += 1;
        }
        if degree.values().any(|&deg| deg % 2 != 0) {
            return Err(RatchetError::InvalidWitnessStructure {
                detail: "claimed 1-cycle fails d_1(c) = 0 mod 2 (odd vertex degree)".to_string(),
            });
        }
    }

    // Independent Union-Find cross-check of `beta_0` for R1 verified/disconnected receipts.
    if let RatchetInput::Cech(c) = input {
        if matches!(
            receipt.outcome,
            RatchetOutcome::RestrictedTheoremVerified(_)
                | RatchetOutcome::ObstructionRefuted(ObstructionWitness::DisconnectedComponents { .. })
        ) {
            let mut uf = UnionFind::new(c.points.len());
            for i in 0..c.points.len() {
                for j in (i + 1)..c.points.len() {
                    if euclidean_dist(&c.points[i], &c.points[j]) < c.scale_r {
                        uf.union(i, j);
                    }
                }
            }
            let mut roots = BTreeSet::new();
            for i in 0..c.points.len() {
                roots.insert(uf.find(i));
            }
            let uf_beta_0 = roots.len();
            match &receipt.outcome {
                RatchetOutcome::RestrictedTheoremVerified(
                    TheoremCertificate::CechSingleComponentSimplyConnected { beta_0, .. },
                ) if *beta_0 != uf_beta_0 => {
                    return Err(RatchetError::InvalidWitnessStructure {
                        detail: format!("claimed beta_0={beta_0} disagrees with Union-Find beta_0={uf_beta_0}"),
                    });
                }
                RatchetOutcome::ObstructionRefuted(
                    ObstructionWitness::DisconnectedComponents { beta_0, .. },
                ) if *beta_0 != uf_beta_0 => {
                    return Err(RatchetError::InvalidWitnessStructure {
                        detail: format!("claimed disconnected beta_0={beta_0} disagrees with Union-Find beta_0={uf_beta_0}"),
                    });
                }
                _ => {}
            }
        }
    }

    // Independent full replay comparison (rejects resealed fraudulent claims).
    let (recomputed, _) = match input {
        RatchetInput::Cech(c) => run_cech_topology(c, budget, &mut cancelled),
        RatchetInput::Sheaf(s) => run_cellular_sheaf(s, budget, &mut cancelled),
        RatchetInput::Continuation(b) => run_kkt_continuation(b, budget, &mut cancelled),
    };
    if recomputed != receipt.outcome {
        return Err(RatchetError::IndependentVerificationDiverged {
            claimed: format!("{:?}", receipt.outcome),
            recomputed: format!("{recomputed:?}"),
        });
    }
    Ok(())
}

// ============================================================================
// Constructive Counterexample Generators (Frozen Falsifiers)
// ============================================================================

/// Constructive R1 counterexample: two disjoint Pareto trade-off arcs (WFG2-like disconnected strata).
#[must_use]
pub fn counterexample_disconnected_front() -> CechTopologyInput {
    // Arc 1 near (0.0..0.3, 1.0..0.85), Arc 2 near (0.7..1.0, 0.35..0.0): mutually non-dominated, gap > 0.6.
    let points = vec![
        vec![0.00, 1.00],
        vec![0.10, 0.94],
        vec![0.20, 0.89],
        vec![0.30, 0.85],
        vec![0.75, 0.30],
        vec![0.84, 0.20],
        vec![0.92, 0.10],
        vec![1.00, 0.00],
    ];
    CechTopologyInput {
        points,
        scale_r: 0.25,
        edge_stability_margin: 1e-4,
        density_assumption_verified: true,
        verified_hausdorff_radius: 0.10,
    }
}

/// Constructive R1 counterexample: 3D Pareto ring around a punctured hole on `f1 + f2 + f3 = 3` (`beta_0 = 1, beta_1 = 1`).
#[must_use]
pub fn counterexample_punctured_annulus_front() -> CechTopologyInput {
    // 8 points on a circle of radius R = 0.6 inside the simplex plane x + y + z = 3.
    // All points lie on x + y + z = 3, hence are strictly mutually non-dominated!
    // Adjacent chord length = 2 * R * sin(pi/8) ~= 0.4592; skip-1 chord = 2 * R * sin(pi/4) ~= 0.8485.
    // At scale_r = 0.60, only the 8 cycle edges exist (no triangles), giving exact beta_0 = 1, beta_1 = 1!
    let r_ring = 0.6_f64;
    let e1 = [1.0 / 2.0_f64.sqrt(), -1.0 / 2.0_f64.sqrt(), 0.0];
    let e2 = [
        1.0 / 6.0_f64.sqrt(),
        1.0 / 6.0_f64.sqrt(),
        -2.0 / 6.0_f64.sqrt(),
    ];
    let n = 8usize;
    let mut points = Vec::with_capacity(n);
    for i in 0..n {
        let theta = 2.0 * core::f64::consts::PI * (i as f64) / (n as f64);
        let c = theta.cos();
        let s = theta.sin();
        points.push(vec![
            1.0 + r_ring * (c * e1[0] + s * e2[0]),
            1.0 + r_ring * (c * e1[1] + s * e2[1]),
            1.0 + r_ring * (c * e1[2] + s * e2[2]),
        ]);
    }
    CechTopologyInput {
        points,
        scale_r: 0.60,
        edge_stability_margin: 1e-4,
        density_assumption_verified: true,
        verified_hausdorff_radius: 0.25,
    }
}

/// Constructive R2 counterexample: 3-chart cyclic cover with Mobius orientation-reversing 1-cocycle (`G_01 * G_12 * G_20 = -1`).
#[must_use]
pub fn counterexample_twisted_sheaf_cocycle() -> CellularSheafInput {
    CellularSheafInput {
        fiber_dim: 1,
        charts: vec![
            SheafChart {
                section: vec![1.0],
                full_rank_verified: true,
            },
            SheafChart {
                section: vec![1.0],
                full_rank_verified: true,
            },
            SheafChart {
                section: vec![1.0],
                full_rank_verified: true,
            },
        ],
        overlaps: vec![
            SheafOverlap {
                chart_a: 0,
                chart_b: 1,
                transition_row_major: vec![1.0],
            },
            SheafOverlap {
                chart_a: 1,
                chart_b: 2,
                transition_row_major: vec![1.0],
            },
            SheafOverlap {
                chart_a: 2,
                chart_b: 0,
                transition_row_major: vec![-1.0],
            },
        ],
        det_floor: 0.1,
        eps_glue: 1e-6,
        eps_cocycle: 1e-6,
    }
}

/// Constructive R3 counterexample: continuation trace hitting a fold singularity (`J(s) -> 0`).
#[must_use]
pub fn counterexample_fold_singularity_branch() -> ContinuationBranchInput {
    ContinuationBranchInput {
        checkpoints: vec![
            ContinuationCheckpoint {
                s: 0.0,
                x: vec![0.50],
                objectives: vec![0.25, 0.75],
                kkt_residual: vec![0.0],
                jacobian_row_major: vec![1.0],
                tangent: vec![-1.0],
            },
            ContinuationCheckpoint {
                s: 0.25,
                x: vec![0.25],
                objectives: vec![0.40, 0.55],
                kkt_residual: vec![0.0],
                jacobian_row_major: vec![0.5],
                tangent: vec![-1.0],
            },
            ContinuationCheckpoint {
                s: 0.50,
                x: vec![0.00],
                objectives: vec![0.60, 0.30],
                kkt_residual: vec![0.0],
                jacobian_row_major: vec![1e-6],
                tangent: vec![-1.0],
            },
        ],
        lipschitz_verified: true,
        lipschitz_constant: 1.0,
        eps_kkt: 1e-6,
        sigma_floor: 1e-2,
        max_step: 0.5,
        cos_min: 0.5,
    }
}

/// Constructive R3 counterexample: continuation trace jumping across an intersecting branch (reversing tangent).
#[must_use]
pub fn counterexample_branch_jump_intersection() -> ContinuationBranchInput {
    ContinuationBranchInput {
        checkpoints: vec![
            ContinuationCheckpoint {
                s: 0.0,
                x: vec![0.10, 0.00],
                objectives: vec![0.10, 0.90],
                kkt_residual: vec![0.0, 0.0],
                jacobian_row_major: vec![2.0, 0.0, 0.0, 2.0],
                tangent: vec![1.0, 0.0],
            },
            ContinuationCheckpoint {
                s: 0.2,
                x: vec![0.25, 0.00],
                objectives: vec![0.25, 0.70],
                kkt_residual: vec![0.0, 0.0],
                jacobian_row_major: vec![2.0, 0.0, 0.0, 2.0],
                tangent: vec![1.0, 0.0],
            },
            ContinuationCheckpoint {
                s: 0.4,
                x: vec![0.10, 0.15],
                objectives: vec![0.40, 0.50],
                kkt_residual: vec![0.0, 0.0],
                jacobian_row_major: vec![2.0, 0.0, 0.0, 2.0],
                tangent: vec![-1.0, 1.0],
            },
        ],
        lipschitz_verified: true,
        lipschitz_constant: 0.5,
        eps_kkt: 1e-6,
        sigma_floor: 0.5,
        max_step: 0.5,
        cos_min: 0.5,
    }
}
