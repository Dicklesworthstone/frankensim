//! Decision-priced sensor placement and experiment-design optimization
//! (bead `frankensim-extreal-program-f85xj.12.7`).
//!
//! Answers the canonical product question — *"Would a thermocouple at location
//! A or B (or a dedicated TIM characterization, or a mesh refinement, or NO
//! experiment at all) reduce decision uncertainty most per unit cost?"* — by
//! composing:
//!
//! 1. **Simulated Bayesian assimilation** (exact Gaussian Kalman Schur
//!    complement with Joseph-form PSD covariance update and optional
//!    cross-sensor correlated noise `R_SS`, so redundant or correlated sensors
//!    are never double-counted);
//! 2. **Actual decision-value pricing** via exact Frazier–Powell–Dayanik
//!    correlated Gaussian Knowledge Gradient (`crate::knowledge_gradient`) for
//!    any rank-1 update or two-alternative decision, and deterministic
//!    antithetic normal integration over the exact active subspace for
//!    higher-rank multi-sensor menus;
//! 3. **Unified priced experiment menus** with explicit installation/operating
//!    costs, accessibility/wiring/power/mounting-slot constraints, honest
//!    `STOP` recommendations when the decision is already robust or cost
//!    dominates information value, indistinguishable-design reporting, and
//!    cooperative budget/cancellation incumbent retention;
//! 4. **Realized-vs-predicted calibration tracking** comparing predicted
//!    decision-uncertainty reduction against observed rig outcomes.
//!
//! ## Authority and no-claim boundary
//!
//! Every recommendation carries [`Color::Estimated`]: a selected placement is a
//! budgeted recommendation under the declared linearized Gaussian model and
//! supplied cost/noise inputs — NOT a certified global optimum, NOT guaranteed
//! physical observability, and NOT a validation proof.

use std::collections::{BTreeMap, BTreeSet};

use fs_blake3::hash_domain;
use fs_evidence::Color;
use fs_math::det;

use crate::knowledge_gradient::{
    self, KnowledgeGradientError, MAX_ALTERNATIVES as KG_MAX_ALTERNATIVES,
};

/// Semantic version of the sensor-design optimization algebra.
pub const SENSOR_DESIGN_SEMANTICS_VERSION: u32 = 1;

/// Maximum latent state dimension admitted by the dense Gaussian twin model.
pub const MAX_STATE_DIM: usize = 64;

/// Maximum number of decision alternatives admitted (matches `knowledge_gradient`).
pub const MAX_ALTERNATIVES: usize = KG_MAX_ALTERNATIVES;

/// Maximum number of candidate experiments admitted in a single menu.
pub const MAX_CANDIDATES: usize = 128;

/// Maximum total stacked observation rows across one evaluated subset.
pub const MAX_SUBSET_CHANNELS: usize = 64;

/// Maximum number of exhaustive combinations attempted without explicit budget
/// truncation (always bounded further by `SensorDesignConfig::max_evals`).
pub const MAX_EXHAUSTIVE_SUBSETS: usize = 65_536;

/// Canonical no-claim statement attached to every [`SensorDesignReceipt`].
pub const SENSOR_DESIGN_NO_CLAIM: &str = "Budgeted decision-value recommendation under linearized Gaussian assumptions; not a certified global optimum or guaranteed physical observability.";

const SYMMETRY_REL_TOL: f64 = 1e-11;
const CHOLESKY_PIVOT_FLOOR: f64 = 1e-15;
const RANK_REL_TOL: f64 = 1e-12;
const RECEIPT_DOMAIN: &str = "frankensim.fs_voi.sensor_design.receipt.v1";
const TRACE_DOMAIN: &str = "frankensim.fs_voi.sensor_design.trace.v1";
const CALIBRATION_DOMAIN: &str = "frankensim.fs_voi.sensor_design.calibration.v1";

/// Typed refusal errors for invalid problem, candidate, correlation, or config inputs.
#[derive(Debug, Clone, PartialEq)]
pub enum SensorDesignError {
    /// Dimension, count, or length mismatch.
    InvalidShape {
        /// Human-readable shape mismatch detail.
        detail: String,
    },
    /// Non-finite or out-of-range numeric parameter.
    InvalidNumber {
        /// Offending field name.
        field: String,
        /// Rejected numeric value.
        value: f64,
    },
    /// Empty or duplicate identifier.
    InvalidIdentifier {
        /// Identifier category (`"alternative"`, `"candidate"`, etc.).
        kind: &'static str,
        /// Rejected identifier string.
        id: String,
    },
    /// Prior covariance is not symmetric positive semidefinite.
    InvalidPriorCovariance {
        /// Cholesky / symmetry failure detail.
        detail: String,
    },
    /// Observation noise covariance (single or cross-correlated) is not symmetric positive definite.
    NonSpdNoiseCovariance {
        /// Cholesky / symmetry failure detail.
        detail: String,
    },
    /// Cross-candidate correlation specification is invalid or inconsistent.
    InvalidCorrelation {
        /// Validation failure detail.
        detail: String,
    },
    /// Underlying Knowledge Gradient numerical failure.
    KnowledgeGradient(KnowledgeGradientError),
}

impl core::fmt::Display for SensorDesignError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidShape { detail } => write!(f, "invalid shape: {detail}"),
            Self::InvalidNumber { field, value } => {
                write!(f, "invalid numeric value for {field}: {value}")
            }
            Self::InvalidIdentifier { kind, id } => {
                write!(f, "invalid or duplicate {kind} id: {id:?}")
            }
            Self::InvalidPriorCovariance { detail } => {
                write!(f, "invalid prior covariance: {detail}")
            }
            Self::NonSpdNoiseCovariance { detail } => {
                write!(f, "non-SPD observation noise covariance: {detail}")
            }
            Self::InvalidCorrelation { detail } => {
                write!(f, "invalid cross-candidate correlation: {detail}")
            }
            Self::KnowledgeGradient(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for SensorDesignError {}

impl From<KnowledgeGradientError> for SensorDesignError {
    fn from(value: KnowledgeGradientError) -> Self {
        Self::KnowledgeGradient(value)
    }
}

/// One candidate design alternative in the engineering decision (minimizing).
///
/// Its linearized objective around the prior mean is
/// `d_j(theta) = baseline_mean + sensitivity^T (theta - prior_mean)`.
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionAlternative {
    /// Unique non-empty alternative identifier.
    pub id: String,
    /// Prior expected objective `E[d_j(theta)]` (lower is better).
    pub baseline_mean: f64,
    /// Gradient `g_j = d(d_j)/d(theta)` with length `state_dim`.
    pub sensitivity: Vec<f64>,
}

/// Linearized Gaussian engineering decision problem over latent parameters `theta`.
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionProblem {
    /// Latent uncertain parameter dimension `n`.
    pub state_dim: usize,
    /// Row-major `n x n` symmetric PSD prior covariance `Sigma_0`.
    pub prior_cov: Vec<f64>,
    /// At least two competing decision alternatives (minimizing).
    pub alternatives: Vec<DecisionAlternative>,
    /// Physical or economic unit of the decision objective (e.g., `"K"`, `"USD"`).
    pub objective_unit: String,
    /// Unit of experiment installation/operating costs (e.g., `"USD"`).
    pub cost_unit: String,
    /// Positive conversion factor from 1 unit of objective regret reduction to `cost_unit`.
    pub value_per_objective_unit: f64,
}

/// Unified experiment category (sensors, material tests, mesh refinements, bench tests).
#[derive(Debug, Clone, PartialEq)]
pub enum ExperimentKind {
    /// Physical sensor mounted at a named location (e.g. thermocouple at A or B).
    SensorPlacement {
        /// Human-readable location label.
        location_label: String,
        /// Physical coordinates `[x, y, z]` in meters.
        coordinates_m: [f64; 3],
    },
    /// Dedicated material-property characterization (e.g. TIM bond-line test).
    MaterialCharacterization {
        /// Property name being characterized.
        material_property: String,
    },
    /// Numerical mesh refinement or solver-fidelity action (E08_5 unification).
    MeshRefinement {
        /// Target region or discretization label.
        target_region: String,
    },
    /// General bench or rig test fixture.
    BenchTest {
        /// Fixture identifier.
        fixture_name: String,
    },
}

/// Physical and resource feasibility constraints for a single candidate experiment.
#[derive(Debug, Clone, PartialEq)]
pub struct FeasibilitySpec {
    /// Whether the location/region is physically accessible for installation.
    pub accessible: bool,
    /// Optional mutually exclusive mounting slot (at most one candidate per slot).
    pub mounting_slot: Option<String>,
    /// Additional wiring/harness cost (`>= 0`, subject to optional `max_wiring_cost`).
    pub wiring_cost: f64,
    /// Electrical power draw in watts (`>= 0`, subject to optional `max_power_w`).
    pub power_w: f64,
}

impl Default for FeasibilitySpec {
    fn default() -> Self {
        Self {
            accessible: true,
            mounting_slot: None,
            wiring_cost: 0.0,
            power_w: 0.0,
        }
    }
}

/// One candidate sensor placement or experiment action in the priced menu.
#[derive(Debug, Clone, PartialEq)]
pub struct ExperimentCandidate {
    /// Unique non-empty candidate identifier.
    pub id: String,
    /// Experiment category and metadata.
    pub kind: ExperimentKind,
    /// Linear observation rows `H_c` (`r_c` rows, each of length `state_dim`).
    pub observation_rows: Vec<Vec<f64>>,
    /// Row-major `r_c x r_c` symmetric positive-definite observation noise covariance `R_c`.
    pub noise_cov: Vec<f64>,
    /// One-time installation or setup cost in `cost_unit` (`>= 0`).
    pub installation_cost: f64,
    /// Recurring operating or execution cost in `cost_unit` (`>= 0`).
    pub operating_cost: f64,
    /// Physical/resource feasibility constraints.
    pub constraints: FeasibilitySpec,
}

impl ExperimentCandidate {
    /// Combined installation + operating cost.
    #[must_use]
    pub fn total_cost(&self) -> f64 {
        canonical_zero(self.installation_cost + self.operating_cost)
    }
}

/// Off-diagonal measurement-noise correlation between two distinct candidates' channels.
///
/// Populates `R[(a, ch_a), (b, ch_b)] = correlation * sqrt(R_a[ch_a, ch_a] * R_b[ch_b, ch_b])`.
#[derive(Debug, Clone, PartialEq)]
pub struct CrossCandidateCorrelation {
    /// First candidate identifier.
    pub candidate_a: String,
    /// Channel index within `candidate_a` (`0..r_a`).
    pub channel_a: usize,
    /// Second candidate identifier (must differ from `candidate_a`).
    pub candidate_b: String,
    /// Channel index within `candidate_b` (`0..r_b`).
    pub channel_b: usize,
    /// Pearson correlation coefficient strictly in `(-1, 1)`.
    pub correlation: f64,
}

/// Discrete search strategy over feasible candidate subsets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchStrategy {
    /// Evaluate individual feasible candidates only (1-experiment menu, e.g. A vs B).
    SingleBest,
    /// Exhaustively enumerate all feasible subsets up to `max_sensors` (subject to `max_evals`).
    Exhaustive,
    /// Budgeted greedy forward selection maximizing marginal net decision value.
    GreedyMarginal,
}

/// Governance, budget, constraint, and logging configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct SensorDesignConfig {
    /// Maximum total experiment cost (`installation + operating`) allowed (`>= 0`).
    pub budget_cap: f64,
    /// Maximum number of candidates in a selected subset (`>= 1`).
    pub max_sensors: usize,
    /// Optional total wiring cost cap across the selected subset.
    pub max_wiring_cost: Option<f64>,
    /// Optional total power draw cap (watts) across the selected subset.
    pub max_power_w: Option<f64>,
    /// Stop without experimenting when current decision EVPI `<= stop_evpi_threshold`.
    pub stop_evpi_threshold: f64,
    /// Minimum net decision value (`value_per_objective_unit * evsi - total_cost`) required to act.
    pub min_net_value_to_act: f64,
    /// Tolerance band for flagging runner-up designs as indistinguishable from the winner.
    pub indistinguishability_tol: f64,
    /// Discrete subset search strategy.
    pub search_strategy: SearchStrategy,
    /// Hard cap on admitted candidate menu size (`<= MAX_CANDIDATES`).
    pub max_candidates: usize,
    /// Hard cap on subset evaluations before halting and returning incumbent.
    pub max_evals: usize,
    /// Maximum JSONL records retained inline (terminal summary is always preserved).
    pub max_log_records: usize,
    /// Maximum diagnostic notes retained inline.
    pub max_diagnostics: usize,
    /// Deterministic seed for higher-rank (`rank >= 2`) antithetic normal integration.
    pub seed: u64,
    /// Number of antithetic normal pairs used when active subspace rank `>= 2`.
    pub evsi_mc_pairs: usize,
}

impl Default for SensorDesignConfig {
    fn default() -> Self {
        Self {
            budget_cap: f64::MAX,
            max_sensors: 1,
            max_wiring_cost: None,
            max_power_w: None,
            stop_evpi_threshold: 0.0,
            min_net_value_to_act: 0.0,
            indistinguishability_tol: 1e-6,
            search_strategy: SearchStrategy::SingleBest,
            max_candidates: 64,
            max_evals: 1024,
            max_log_records: 256,
            max_diagnostics: 64,
            seed: 0x5E50_4D51_u64,
            evsi_mc_pairs: 1024,
        }
    }
}

/// Specific reason a candidate or subset was marked infeasible.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InfeasibilityReason {
    /// Physical region or surface is inaccessible.
    InaccessibleRegion,
    /// Total cost exceeds `budget_cap`.
    ExceedsCostBudget,
    /// Wiring cost exceeds `max_wiring_cost`.
    ExceedsWiringBudget,
    /// Power draw exceeds `max_power_w`.
    ExceedsPowerBudget,
    /// Two or more candidates compete for the same exclusive mounting slot.
    MountingSlotConflict {
        /// Conflicting mounting-slot identifier.
        slot: String,
    },
    /// Subset size exceeds `max_sensors`.
    ExceedsMaxSensors,
}

/// Exact numerical method used to compute expected decision value (EVSI).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EvsiMethod {
    /// Exact Frazier–Powell–Dayanik lower-envelope Knowledge Gradient (zero sampling error).
    ExactKnowledgeGradient,
    /// Deterministic antithetic normal integration on the active `r`-dimensional subspace.
    DeterministicAntitheticMc {
        /// Active predictive mean-shift subspace rank `r >= 2`.
        active_rank: usize,
        /// Number of antithetic standard-normal pairs (`2 * pairs` samples).
        pairs: usize,
        /// Estimated Monte Carlo standard error in objective units.
        stderr: f64,
    },
}

/// Evaluated decision-value summary for one feasible subset of candidates.
#[derive(Debug, Clone, PartialEq)]
pub struct SubsetEvaluation {
    /// Canonical sorted list of candidate IDs in this subset.
    pub candidate_ids: Vec<String>,
    /// Expected decision-value improvement (EVSI) in `objective_unit` (`>= 0`).
    pub evsi: f64,
    /// Gross economic decision value (`value_per_objective_unit * evsi`) in `cost_unit`.
    pub gross_value: f64,
    /// Combined installation + operating cost in `cost_unit`.
    pub total_cost: f64,
    /// Combined wiring cost in `cost_unit`.
    pub total_wiring_cost: f64,
    /// Combined power draw in watts.
    pub total_power_w: f64,
    /// Net decision value (`gross_value - total_cost`) in `cost_unit`.
    pub net_value: f64,
    /// Decision-value efficiency (`gross_value / total_cost`; `+inf` when `total_cost == 0 && gross_value > 0`).
    pub value_per_cost: f64,
    /// Mean posterior standard-deviation reduction across all alternatives (in `objective_unit`).
    pub mean_posterior_std_reduction: f64,
    /// Posterior standard deviation of the top-two decision gap `d_runner - d_best`.
    pub posterior_boundary_std: f64,
    /// Reduction in top-two decision-boundary std (`prior_boundary_std - posterior_boundary_std`).
    pub boundary_std_reduction: f64,
    /// Method used to compute `evsi`.
    pub method: EvsiMethod,
    /// Whether this subset includes correlated cross-candidate observation noise.
    pub has_cross_correlation: bool,
}

/// Disposition of a single candidate in the menu table.
#[derive(Debug, Clone, PartialEq)]
pub enum CandidateDisposition {
    /// Candidate satisfied all single-item feasibility checks and was evaluated.
    Evaluated(SubsetEvaluation),
    /// Candidate violated a feasibility constraint and was excluded from selection.
    Infeasible {
        /// All feasibility constraints violated by this candidate.
        reasons: Vec<InfeasibilityReason>,
    },
    /// Candidate was not evaluated because evaluation budget or cancellation halted the run.
    NotEvaluatedBudgetOrCancel,
}

/// Per-candidate record in the menu summary.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateReport {
    /// Candidate identifier.
    pub candidate_id: String,
    /// Experiment category.
    pub kind: ExperimentKind,
    /// Total cost (`installation + operating`).
    pub total_cost: f64,
    /// Evaluation or infeasibility outcome.
    pub disposition: CandidateDisposition,
}

/// Near-tied alternative flagged so the caller never sees a misleading naked optimum.
#[derive(Debug, Clone, PartialEq)]
pub struct IndistinguishableDesign {
    /// Canonical sorted candidate IDs of the near-tied subset.
    pub candidate_ids: Vec<String>,
    /// Net decision value of this alternative.
    pub net_value: f64,
    /// Non-negative gap `winner.net_value - alternative.net_value`.
    pub net_value_gap: f64,
    /// Deterministic tie-break note explaining why the winner preceded this design.
    pub tie_break_note: String,
}

/// Honest reason the optimizer recommended taking no new experiment/sensor action.
#[derive(Debug, Clone, PartialEq)]
pub enum StopReason {
    /// Current prior EVPI is already at or below `stop_evpi_threshold`.
    DecisionAlreadyRobust {
        /// Evaluated correlated prior EVPI in `objective_unit`.
        prior_evpi: f64,
        /// Configured stop threshold in `objective_unit`.
        threshold: f64,
    },
    /// Menu had no feasible candidates (empty or all infeasible).
    NoFeasibleCandidates,
    /// No feasible subset achieved net decision value above `min_net_value_to_act`.
    NoPositiveNetValue {
        /// Highest net decision value found across feasible subsets.
        best_feasible_net_value: f64,
        /// Configured minimum net value required to act.
        min_required: f64,
    },
    /// Execution was interrupted or exhausted budget before evaluating any feasible subset.
    NoEvaluatedIncumbent,
}

/// Top-level action recommendation.
#[derive(Debug, Clone, PartialEq)]
pub enum SensorDesignRecommendation {
    /// Execute the selected experiment/sensor subset.
    Select(SubsetEvaluation),
    /// Do not invest in new measurements; act on the current decision posture.
    Stop {
        /// Specific reason no experiment action is recommended.
        reason: StopReason,
    },
}

/// Honest search-completion status (never claims global optimality on heuristic/partial runs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptimalityStatus {
    /// Exact exhaustive search completed over all feasible subsets of the admitted menu
    /// (still conditional on the linearized Gaussian model, not a physical certification).
    ExhaustiveOverAdmittedMenu,
    /// Single-candidate menu completely evaluated.
    CompleteSingleCandidateMenu,
    /// Budgeted greedy forward heuristic completed (not guaranteed globally optimal).
    BudgetedGreedyHeuristic,
    /// Halted on `max_evals` cap while retaining the best feasible incumbent found so far.
    BudgetExhaustedRetainingIncumbent,
    /// Halted on cooperative cancellation while retaining the best feasible incumbent found so far.
    InterruptedRetainingIncumbent,
    /// Stopped prior to search because the decision was already robust.
    StoppedBeforeSearch,
}

/// Prior decision posture derived directly from the correlated Gaussian model.
#[derive(Debug, Clone, PartialEq)]
pub struct PriorDecisionSummary {
    /// Lowest-prior-mean alternative ID.
    pub best_alternative: String,
    /// Runner-up alternative ID.
    pub runner_up_alternative: String,
    /// Exact Gaussian flip probability `P(d_runner < d_best)` accounting for prior correlation!
    pub boundary_flip_probability: f64,
    /// Exact prior std of the top-two gap `d_runner - d_best`.
    pub prior_boundary_std: f64,
    /// Correlated full-menu prior EVPI (`min_j a_j - E[min_j d_j(theta)]`).
    pub prior_evpi: f64,
    /// Method used for `prior_evpi`.
    pub prior_evpi_method: EvsiMethod,
}

/// Full audited receipt emitted by [`optimize_sensor_design_controlled`].
#[derive(Debug, Clone, PartialEq)]
pub struct SensorDesignReceipt {
    /// Semantic version (`SENSOR_DESIGN_SEMANTICS_VERSION`).
    pub semantics_version: u32,
    /// Authority color (always [`Color::Estimated`]).
    pub authority_color: Color,
    /// Explicit no-claim statement.
    pub no_claim_notice: &'static str,
    /// Objective physical/economic unit.
    pub objective_unit: String,
    /// Cost unit.
    pub cost_unit: String,
    /// Prior decision posture and EVPI.
    pub prior: PriorDecisionSummary,
    /// Action recommendation (`Select` or honest `Stop`).
    pub recommendation: SensorDesignRecommendation,
    /// Honest search-completion / optimality disposition.
    pub optimality_status: OptimalityStatus,
    /// Ranked per-candidate disposition table (including infeasible candidates).
    pub candidate_reports: Vec<CandidateReport>,
    /// Runner-up feasible designs within `indistinguishability_tol` of the winner.
    pub indistinguishable_alternatives: Vec<IndistinguishableDesign>,
    /// Number of subset evaluations actually performed.
    pub evals_consumed: usize,
    /// Configured evaluation budget.
    pub evals_budget: usize,
    /// Bounded diagnostic notes.
    pub diagnostics: Vec<String>,
    /// Number of diagnostic notes omitted due to `max_diagnostics`.
    pub omitted_diagnostics: usize,
    /// Bounded inline canonical JSONL log (`run_start`, eval rows, `run_terminal`).
    pub jsonl_log: Vec<String>,
    /// Number of intermediate evaluation log rows omitted due to `max_log_records`.
    pub omitted_log_records: usize,
    /// Domain-separated BLAKE3 digest over the COMPLETE evaluation trace (untruncated).
    pub trace_digest_hex: String,
    /// Domain-separated BLAKE3 digest over canonical receipt authority fields.
    pub receipt_digest_hex: String,
}

/// Observed outcome after a recommended sensor/experiment is physically executed (e.g. Level-E rig).
#[derive(Debug, Clone, PartialEq)]
pub struct RealizedExperimentOutcome {
    /// Canonical sorted candidate IDs that were actually executed.
    pub executed_candidate_ids: Vec<String>,
    /// Realized top-two decision-boundary std reduction (`prior_boundary_std - realized_posterior_std`).
    pub realized_boundary_std_reduction: f64,
    /// Realized standardized innovation norm `||L_y^{-1}(y_obs - y_pred)||_2 / sqrt(m)`.
    pub realized_rms_innovation_zscore: f64,
    /// Whether the observed measurement flipped the top-ranked engineering decision.
    pub decision_flipped: bool,
    /// Realized decision-objective regret avoided (if retrospectively known), else `None`.
    pub realized_objective_gain: Option<f64>,
}

/// Calibration verdict comparing planner prediction against realized experiment outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalibrationVerdict {
    /// Realized uncertainty reduction and innovation z-score agree with the linearized model.
    WellCalibrated,
    /// Planner predicted materially more uncertainty reduction than realized, or innovation exceeded `3 sigma`.
    Overconfident,
    /// Realized uncertainty reduction exceeded planner prediction by > 25%.
    Conservative,
}

/// Audited realized-vs-predicted planner calibration receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct PlannerCalibrationReceipt {
    /// Always `Color::Estimated`.
    pub authority_color: Color,
    /// Predicted boundary std reduction from the design receipt.
    pub predicted_boundary_std_reduction: f64,
    /// Realized boundary std reduction from physical measurement.
    pub realized_boundary_std_reduction: f64,
    /// Ratio `realized / predicted` (or `1.0` when both are zero).
    pub reduction_ratio: f64,
    /// Signed prediction error `realized - predicted`.
    pub signed_error: f64,
    /// RMS normalized innovation z-score (`~1.0` expected for well-calibrated Gaussian noise).
    pub realized_rms_innovation_zscore: f64,
    /// Whether the realized measurement flipped the decision.
    pub decision_flipped: bool,
    /// Calibration classification.
    pub verdict: CalibrationVerdict,
    /// Domain-separated BLAKE3 digest over the calibration record.
    pub digest_hex: String,
}

/// Convenience wrapper without cancellation (runs until completion or `max_evals`).
pub fn optimize_sensor_design(
    problem: &DecisionProblem,
    candidates: &[ExperimentCandidate],
    correlations: &[CrossCandidateCorrelation],
    config: &SensorDesignConfig,
) -> Result<SensorDesignReceipt, SensorDesignError> {
    optimize_sensor_design_controlled(problem, candidates, correlations, config, || true)
}

/// Optimize sensor placement / experiment design under explicit constraints,
/// correlated observation noise, hard evaluation caps, and cooperative
/// cancellation (`keep_going`).
pub fn optimize_sensor_design_controlled(
    problem: &DecisionProblem,
    candidates: &[ExperimentCandidate],
    correlations: &[CrossCandidateCorrelation],
    config: &SensorDesignConfig,
    mut keep_going: impl FnMut() -> bool,
) -> Result<SensorDesignReceipt, SensorDesignError> {
    validate_config(config)?;
    let (canon_alts, prior_factor) = validate_problem(problem)?;
    let canon_cands = validate_candidates(problem.state_dim, candidates, config.max_candidates)?;
    let corr_map = validate_correlations(&canon_cands, correlations)?;

    // Compute exact prior decision posture and correlated prior EVPI.
    let prior = compute_prior_summary(problem, &canon_alts, &prior_factor, config, &mut keep_going)?;

    let mut diagnostics: Vec<String> = Vec::new();
    let mut omitted_diagnostics: usize = 0;
    let mut push_diag = |msg: String| {
        if diagnostics.len() < config.max_diagnostics {
            diagnostics.push(msg);
        } else {
            omitted_diagnostics += 1;
        }
    };

    let mut trace_buf = Vec::<u8>::new();
    let mut jsonl_log: Vec<String> = Vec::new();
    let mut omitted_log_records: usize = 0;

    let run_start = format!(
        "{{\"event\":\"run_start\",\"semantics_version\":{},\"state_dim\":{},\"alternatives\":{},\"candidates\":{},\"strategy\":\"{:?}\",\"prior_evpi\":{:.12e},\"evals_budget\":{},\"seed\":{}}}",
        SENSOR_DESIGN_SEMANTICS_VERSION,
        problem.state_dim,
        canon_alts.len(),
        canon_cands.len(),
        config.search_strategy,
        prior.prior_evpi,
        config.max_evals,
        config.seed
    );
    trace_buf.extend_from_slice(run_start.as_bytes());
    trace_buf.push(b'\n');
    // Always reserve 1 slot for run_terminal when max_log_records >= 1.
    let max_non_terminal_logs = config.max_log_records.saturating_sub(1);
    if jsonl_log.len() < max_non_terminal_logs {
        jsonl_log.push(run_start);
    }

    let mut record_eval_log = |line: String| {
        trace_buf.extend_from_slice(line.as_bytes());
        trace_buf.push(b'\n');
        if jsonl_log.len() < max_non_terminal_logs {
            jsonl_log.push(line);
        } else {
            omitted_log_records += 1;
        }
    };

    // Fast-path STOP gate: if current decision is already robust, do not spend evaluation budget.
    if prior.prior_evpi <= config.stop_evpi_threshold {
        let prior_evpi = prior.prior_evpi;
        let candidate_reports = canon_cands
            .iter()
            .map(|c| {
                let reasons = single_candidate_infeasibilities(c, config);
                let disposition = if reasons.is_empty() {
                    CandidateDisposition::NotEvaluatedBudgetOrCancel
                } else {
                    CandidateDisposition::Infeasible { reasons }
                };
                CandidateReport {
                    candidate_id: c.id.clone(),
                    kind: c.kind.clone(),
                    total_cost: c.total_cost(),
                    disposition,
                }
            })
            .collect();
        push_diag(format!(
            "STOP before search: prior EVPI ({:.6e} {}) <= threshold ({:.6e} {})",
            prior_evpi, problem.objective_unit, config.stop_evpi_threshold, problem.objective_unit
        ));
        return finalize_receipt(
            problem,
            prior,
            SensorDesignRecommendation::Stop {
                reason: StopReason::DecisionAlreadyRobust {
                    prior_evpi,
                    threshold: config.stop_evpi_threshold,
                },
            },
            OptimalityStatus::StoppedBeforeSearch,
            candidate_reports,
            Vec::new(),
            0,
            config,
            diagnostics,
            omitted_diagnostics,
            jsonl_log,
            omitted_log_records,
            trace_buf,
        );
    }

    // Evaluate single candidates first (also provides full menu report & feasibility screening).
    let mut evals_consumed: usize = 0;
    let mut halted_by_cancel = false;
    let mut halted_by_budget = false;

    let mut candidate_reports: Vec<CandidateReport> = Vec::with_capacity(canon_cands.len());
    let mut feasible_indices: Vec<usize> = Vec::new();
    let mut evaluated_subsets: BTreeMap<Vec<usize>, SubsetEvaluation> = BTreeMap::new();

    for (idx, cand) in canon_cands.iter().enumerate() {
        let reasons = single_candidate_infeasibilities(cand, config);
        if !reasons.is_empty() {
            let line = format!(
                "{{\"event\":\"candidate_infeasible\",\"candidate_id\":{},\"reasons\":{}}}",
                json_quote(&cand.id),
                reasons.len()
            );
            record_eval_log(line);
            candidate_reports.push(CandidateReport {
                candidate_id: cand.id.clone(),
                kind: cand.kind.clone(),
                total_cost: cand.total_cost(),
                disposition: CandidateDisposition::Infeasible { reasons },
            });
            continue;
        }
        feasible_indices.push(idx);
        if !keep_going() {
            halted_by_cancel = true;
            candidate_reports.push(CandidateReport {
                candidate_id: cand.id.clone(),
                kind: cand.kind.clone(),
                total_cost: cand.total_cost(),
                disposition: CandidateDisposition::NotEvaluatedBudgetOrCancel,
            });
            continue;
        }
        if evals_consumed >= config.max_evals {
            halted_by_budget = true;
            candidate_reports.push(CandidateReport {
                candidate_id: cand.id.clone(),
                kind: cand.kind.clone(),
                total_cost: cand.total_cost(),
                disposition: CandidateDisposition::NotEvaluatedBudgetOrCancel,
            });
            continue;
        }
        let subset = vec![idx];
        match evaluate_subset(
            problem,
            &canon_alts,
            &canon_cands,
            &corr_map,
            &subset,
            &prior,
            config,
            &mut keep_going,
        ) {
            Ok(eval) => {
                evals_consumed += 1;
                let line = format_subset_eval_log(&eval);
                record_eval_log(line);
                evaluated_subsets.insert(subset, eval.clone());
                candidate_reports.push(CandidateReport {
                    candidate_id: cand.id.clone(),
                    kind: cand.kind.clone(),
                    total_cost: cand.total_cost(),
                    disposition: CandidateDisposition::Evaluated(eval),
                });
            }
            Err(SensorDesignError::KnowledgeGradient(KnowledgeGradientError::Interrupted)) => {
                halted_by_cancel = true;
                candidate_reports.push(CandidateReport {
                    candidate_id: cand.id.clone(),
                    kind: cand.kind.clone(),
                    total_cost: cand.total_cost(),
                    disposition: CandidateDisposition::NotEvaluatedBudgetOrCancel,
                });
            }
            Err(err) => return Err(err),
        }
    }

    // Multi-sensor search when requested and single-candidate scan was not halted.
    let mut optimality_status = if halted_by_cancel {
        OptimalityStatus::InterruptedRetainingIncumbent
    } else if halted_by_budget {
        OptimalityStatus::BudgetExhaustedRetainingIncumbent
    } else if config.search_strategy == SearchStrategy::SingleBest || config.max_sensors <= 1 {
        OptimalityStatus::CompleteSingleCandidateMenu
    } else if config.search_strategy == SearchStrategy::Exhaustive {
        let mut exhaustive_complete = true;
        let max_k = config.max_sensors.min(feasible_indices.len());
        'k_loop: for k in 2..=max_k {
            let mut combo: Vec<usize> = (0..k).collect();
            loop {
                let subset: Vec<usize> = combo.iter().map(|&p| feasible_indices[p]).collect();
                if subset_feasibility_reasons(&subset, &canon_cands, config).is_empty() {
                    if !keep_going() {
                        halted_by_cancel = true;
                        exhaustive_complete = false;
                        break 'k_loop;
                    }
                    if evals_consumed >= config.max_evals
                        || evals_consumed >= MAX_EXHAUSTIVE_SUBSETS
                    {
                        halted_by_budget = true;
                        exhaustive_complete = false;
                        break 'k_loop;
                    }
                    match evaluate_subset(
                        problem,
                        &canon_alts,
                        &canon_cands,
                        &corr_map,
                        &subset,
                        &prior,
                        config,
                        &mut keep_going,
                    ) {
                        Ok(eval) => {
                            evals_consumed += 1;
                            record_eval_log(format_subset_eval_log(&eval));
                            evaluated_subsets.insert(subset, eval);
                        }
                        Err(SensorDesignError::KnowledgeGradient(
                            KnowledgeGradientError::Interrupted,
                        )) => {
                            halted_by_cancel = true;
                            exhaustive_complete = false;
                            break 'k_loop;
                        }
                        Err(err) => return Err(err),
                    }
                }
                if !next_combination(&mut combo, feasible_indices.len()) {
                    break;
                }
            }
        }
        if halted_by_cancel {
            OptimalityStatus::InterruptedRetainingIncumbent
        } else if halted_by_budget || !exhaustive_complete {
            OptimalityStatus::BudgetExhaustedRetainingIncumbent
        } else {
            OptimalityStatus::ExhaustiveOverAdmittedMenu
        }
    } else {
        // GreedyMarginal: start from best single feasible subset (if any) and greedily add.
        let mut current_subset: Vec<usize> = evaluated_subsets
            .iter()
            .max_by(|(_, a), (_, b)| compare_subset_evals(a, b))
            .map(|(k, _)| k.clone())
            .unwrap_or_default();

        if !current_subset.is_empty() {
            while current_subset.len() < config.max_sensors {
                let current_best = evaluated_subsets
                    .get(&current_subset)
                    .expect("current subset was evaluated")
                    .clone();
                let mut best_extension: Option<(Vec<usize>, SubsetEvaluation)> = None;

                for &cand_idx in &feasible_indices {
                    if current_subset.contains(&cand_idx) {
                        continue;
                    }
                    let mut trial = current_subset.clone();
                    trial.push(cand_idx);
                    trial.sort_unstable();
                    if !subset_feasibility_reasons(&trial, &canon_cands, config).is_empty() {
                        continue;
                    }
                    if let Some(existing) = evaluated_subsets.get(&trial) {
                        if best_extension
                            .as_ref()
                            .is_none_or(|(_, b)| compare_subset_evals(existing, b).is_gt())
                        {
                            best_extension = Some((trial, existing.clone()));
                        }
                        continue;
                    }
                    if !keep_going() {
                        halted_by_cancel = true;
                        break;
                    }
                    if evals_consumed >= config.max_evals {
                        halted_by_budget = true;
                        break;
                    }
                    match evaluate_subset(
                        problem,
                        &canon_alts,
                        &canon_cands,
                        &corr_map,
                        &trial,
                        &prior,
                        config,
                        &mut keep_going,
                    ) {
                        Ok(eval) => {
                            evals_consumed += 1;
                            record_eval_log(format_subset_eval_log(&eval));
                            evaluated_subsets.insert(trial.clone(), eval.clone());
                            if best_extension
                                .as_ref()
                                .is_none_or(|(_, b)| compare_subset_evals(&eval, b).is_gt())
                            {
                                best_extension = Some((trial, eval));
                            }
                        }
                        Err(SensorDesignError::KnowledgeGradient(
                            KnowledgeGradientError::Interrupted,
                        )) => {
                            halted_by_cancel = true;
                            break;
                        }
                        Err(err) => return Err(err),
                    }
                }
                if halted_by_cancel || halted_by_budget {
                    break;
                }
                match best_extension {
                    Some((next_sub, next_eval))
                        if compare_subset_evals(&next_eval, &current_best).is_gt() =>
                    {
                        current_subset = next_sub;
                    }
                    _ => break,
                }
            }
        }
        if halted_by_cancel {
            OptimalityStatus::InterruptedRetainingIncumbent
        } else if halted_by_budget {
            OptimalityStatus::BudgetExhaustedRetainingIncumbent
        } else {
            OptimalityStatus::BudgetedGreedyHeuristic
        }
    };

    if feasible_indices.is_empty() {
        optimality_status = OptimalityStatus::CompleteSingleCandidateMenu;
        push_diag("No feasible candidates in menu; recommending STOP.".to_owned());
        return finalize_receipt(
            problem,
            prior,
            SensorDesignRecommendation::Stop {
                reason: StopReason::NoFeasibleCandidates,
            },
            optimality_status,
            candidate_reports,
            Vec::new(),
            evals_consumed,
            config,
            diagnostics,
            omitted_diagnostics,
            jsonl_log,
            omitted_log_records,
            trace_buf,
        );
    }

    // Rank all evaluated feasible subsets deterministically.
    let mut ranked: Vec<SubsetEvaluation> = evaluated_subsets.into_values().collect();
    ranked.sort_by(|a, b| compare_subset_evals(b, a));

    let Some(best) = ranked.first().cloned() else {
        push_diag("Budget or cancellation halted search before evaluating any feasible subset.".to_owned());
        return finalize_receipt(
            problem,
            prior,
            SensorDesignRecommendation::Stop {
                reason: StopReason::NoEvaluatedIncumbent,
            },
            optimality_status,
            candidate_reports,
            Vec::new(),
            evals_consumed,
            config,
            diagnostics,
            omitted_diagnostics,
            jsonl_log,
            omitted_log_records,
            trace_buf,
        );
    };

    // Flag near-tied runner-up designs within indistinguishability_tol.
    let tol_band = config
        .indistinguishability_tol
        .max(config.indistinguishability_tol * best.net_value.abs());
    let mut indistinguishable = Vec::new();
    for alt in ranked.iter().skip(1) {
        let gap = canonical_zero((best.net_value - alt.net_value).max(0.0));
        if gap <= tol_band {
            let note = explain_tie_break(&best, alt);
            indistinguishable.push(IndistinguishableDesign {
                candidate_ids: alt.candidate_ids.clone(),
                net_value: alt.net_value,
                net_value_gap: gap,
                tie_break_note: note,
            });
        }
    }
    if !indistinguishable.is_empty() {
        push_diag(format!(
            "{} runner-up design(s) are within indistinguishability tolerance {:.3e} of winner {:?}.",
            indistinguishable.len(),
            tol_band,
            best.candidate_ids
        ));
    }

    let recommendation = if best.net_value > config.min_net_value_to_act {
        SensorDesignRecommendation::Select(best)
    } else {
        push_diag(format!(
            "STOP: best feasible net value ({:.6e} {}) <= minimum threshold ({:.6e} {}).",
            best.net_value, problem.cost_unit, config.min_net_value_to_act, problem.cost_unit
        ));
        SensorDesignRecommendation::Stop {
            reason: StopReason::NoPositiveNetValue {
                best_feasible_net_value: best.net_value,
                min_required: config.min_net_value_to_act,
            },
        }
    };

    finalize_receipt(
        problem,
        prior,
        recommendation,
        optimality_status,
        candidate_reports,
        indistinguishable,
        evals_consumed,
        config,
        diagnostics,
        omitted_diagnostics,
        jsonl_log,
        omitted_log_records,
        trace_buf,
    )
}

/// Compare a realized post-experiment outcome against the planner's predicted
/// uncertainty reduction and innovation scale.
pub fn evaluate_calibration_outcome(
    predicted: &SubsetEvaluation,
    observed: &RealizedExperimentOutcome,
) -> Result<PlannerCalibrationReceipt, SensorDesignError> {
    if observed.executed_candidate_ids.is_empty() {
        return Err(SensorDesignError::InvalidShape {
            detail: "executed_candidate_ids must be non-empty".to_owned(),
        });
    }
    let mut sorted_exec = observed.executed_candidate_ids.clone();
    sorted_exec.sort();
    if sorted_exec != predicted.candidate_ids {
        return Err(SensorDesignError::InvalidShape {
            detail: format!(
                "executed candidates {:?} do not match predicted design {:?}",
                sorted_exec, predicted.candidate_ids
            ),
        });
    }
    if !observed.realized_boundary_std_reduction.is_finite()
        || observed.realized_boundary_std_reduction < 0.0
    {
        return Err(SensorDesignError::InvalidNumber {
            field: "realized_boundary_std_reduction".to_owned(),
            value: observed.realized_boundary_std_reduction,
        });
    }
    if !observed.realized_rms_innovation_zscore.is_finite()
        || observed.realized_rms_innovation_zscore < 0.0
    {
        return Err(SensorDesignError::InvalidNumber {
            field: "realized_rms_innovation_zscore".to_owned(),
            value: observed.realized_rms_innovation_zscore,
        });
    }
    if let Some(gain) = observed.realized_objective_gain
        && !gain.is_finite()
    {
        return Err(SensorDesignError::InvalidNumber {
            field: "realized_objective_gain".to_owned(),
            value: gain,
        });
    }

    let pred_red = canonical_zero(predicted.boundary_std_reduction.max(0.0));
    let real_red = canonical_zero(observed.realized_boundary_std_reduction);
    let signed_error = canonical_zero(real_red - pred_red);
    let reduction_ratio = if pred_red == 0.0 {
        if real_red == 0.0 {
            1.0
        } else {
            f64::INFINITY
        }
    } else {
        canonical_zero(real_red / pred_red)
    };

    let verdict = if observed.realized_rms_innovation_zscore > 3.0 || reduction_ratio < 0.75 {
        CalibrationVerdict::Overconfident
    } else if reduction_ratio > 1.25 {
        CalibrationVerdict::Conservative
    } else {
        CalibrationVerdict::WellCalibrated
    };

    let payload = format!(
        "v1|{:?}|{:.16e}|{:.16e}|{:.16e}|{}|{:?}",
        predicted.candidate_ids,
        pred_red,
        real_red,
        observed.realized_rms_innovation_zscore,
        observed.decision_flipped,
        verdict
    );
    let digest_hex = hash_domain(CALIBRATION_DOMAIN, payload.as_bytes()).to_hex();

    Ok(PlannerCalibrationReceipt {
        authority_color: Color::Estimated {
            estimator: "fs-voi::sensor_design::calibration".to_owned(),
            dispersion: signed_error.abs(),
        },
        predicted_boundary_std_reduction: pred_red,
        realized_boundary_std_reduction: real_red,
        reduction_ratio,
        signed_error,
        realized_rms_innovation_zscore: canonical_zero(observed.realized_rms_innovation_zscore),
        decision_flipped: observed.decision_flipped,
        verdict,
        digest_hex,
    })
}

// ---------------------------------------------------------------------------
// Validation & canonicalization
// ---------------------------------------------------------------------------

fn validate_config(config: &SensorDesignConfig) -> Result<(), SensorDesignError> {
    if !config.budget_cap.is_finite() || config.budget_cap < 0.0 {
        return Err(SensorDesignError::InvalidNumber {
            field: "budget_cap".to_owned(),
            value: config.budget_cap,
        });
    }
    if config.max_sensors == 0 || config.max_sensors > MAX_CANDIDATES {
        return Err(SensorDesignError::InvalidShape {
            detail: format!("max_sensors must be in 1..={MAX_CANDIDATES}"),
        });
    }
    if let Some(w) = config.max_wiring_cost
        && (!w.is_finite() || w < 0.0)
    {
        return Err(SensorDesignError::InvalidNumber {
            field: "max_wiring_cost".to_owned(),
            value: w,
        });
    }
    if let Some(p) = config.max_power_w
        && (!p.is_finite() || p < 0.0)
    {
        return Err(SensorDesignError::InvalidNumber {
            field: "max_power_w".to_owned(),
            value: p,
        });
    }
    if !config.stop_evpi_threshold.is_finite() || config.stop_evpi_threshold < 0.0 {
        return Err(SensorDesignError::InvalidNumber {
            field: "stop_evpi_threshold".to_owned(),
            value: config.stop_evpi_threshold,
        });
    }
    if !config.min_net_value_to_act.is_finite() {
        return Err(SensorDesignError::InvalidNumber {
            field: "min_net_value_to_act".to_owned(),
            value: config.min_net_value_to_act,
        });
    }
    if !config.indistinguishability_tol.is_finite() || config.indistinguishability_tol < 0.0 {
        return Err(SensorDesignError::InvalidNumber {
            field: "indistinguishability_tol".to_owned(),
            value: config.indistinguishability_tol,
        });
    }
    if config.max_candidates == 0 || config.max_candidates > MAX_CANDIDATES {
        return Err(SensorDesignError::InvalidShape {
            detail: format!("max_candidates must be in 1..={MAX_CANDIDATES}"),
        });
    }
    if config.evsi_mc_pairs == 0 {
        return Err(SensorDesignError::InvalidShape {
            detail: "evsi_mc_pairs must be >= 1".to_owned(),
        });
    }
    Ok(())
}

fn validate_problem(
    problem: &DecisionProblem,
) -> Result<(Vec<DecisionAlternative>, Vec<f64>), SensorDesignError> {
    let n = problem.state_dim;
    if n == 0 || n > MAX_STATE_DIM {
        return Err(SensorDesignError::InvalidShape {
            detail: format!("state_dim must be in 1..={MAX_STATE_DIM}, got {n}"),
        });
    }
    if problem.prior_cov.len() != n * n {
        return Err(SensorDesignError::InvalidShape {
            detail: format!(
                "prior_cov length {} != state_dim^2 ({})",
                problem.prior_cov.len(),
                n * n
            ),
        });
    }
    if problem.alternatives.len() < 2 || problem.alternatives.len() > MAX_ALTERNATIVES {
        return Err(SensorDesignError::InvalidShape {
            detail: format!(
                "alternatives count must be in 2..={MAX_ALTERNATIVES}, got {}",
                problem.alternatives.len()
            ),
        });
    }
    if problem.objective_unit.trim().is_empty() {
        return Err(SensorDesignError::InvalidIdentifier {
            kind: "objective_unit",
            id: problem.objective_unit.clone(),
        });
    }
    if problem.cost_unit.trim().is_empty() {
        return Err(SensorDesignError::InvalidIdentifier {
            kind: "cost_unit",
            id: problem.cost_unit.clone(),
        });
    }
    if !problem.value_per_objective_unit.is_finite() || problem.value_per_objective_unit <= 0.0 {
        return Err(SensorDesignError::InvalidNumber {
            field: "value_per_objective_unit".to_owned(),
            value: problem.value_per_objective_unit,
        });
    }

    let prior_factor = validate_symmetric_psd(&problem.prior_cov, n)
        .map_err(|detail| SensorDesignError::InvalidPriorCovariance { detail })?;

    let mut seen_ids = BTreeSet::new();
    let mut canon_alts = Vec::with_capacity(problem.alternatives.len());
    for alt in &problem.alternatives {
        if alt.id.trim().is_empty() || !seen_ids.insert(alt.id.clone()) {
            return Err(SensorDesignError::InvalidIdentifier {
                kind: "alternative",
                id: alt.id.clone(),
            });
        }
        if !alt.baseline_mean.is_finite() {
            return Err(SensorDesignError::InvalidNumber {
                field: format!("alternatives[{}].baseline_mean", alt.id),
                value: alt.baseline_mean,
            });
        }
        if alt.sensitivity.len() != n {
            return Err(SensorDesignError::InvalidShape {
                detail: format!(
                    "alternative {} sensitivity length {} != state_dim {n}",
                    alt.id,
                    alt.sensitivity.len()
                ),
            });
        }
        for (k, &v) in alt.sensitivity.iter().enumerate() {
            if !v.is_finite() {
                return Err(SensorDesignError::InvalidNumber {
                    field: format!("alternatives[{}].sensitivity[{k}]", alt.id),
                    value: v,
                });
            }
        }
        canon_alts.push(alt.clone());
    }
    // Canonical ID ordering ensures strict permutation invariance.
    canon_alts.sort_by(|a, b| a.id.cmp(&b.id));
    Ok((canon_alts, prior_factor))
}

fn validate_candidates(
    state_dim: usize,
    candidates: &[ExperimentCandidate],
    max_candidates: usize,
) -> Result<Vec<ExperimentCandidate>, SensorDesignError> {
    if candidates.len() > max_candidates {
        return Err(SensorDesignError::InvalidShape {
            detail: format!(
                "candidate count {} exceeds configured cap {max_candidates}",
                candidates.len()
            ),
        });
    }
    let mut seen = BTreeSet::new();
    let mut canon = Vec::with_capacity(candidates.len());
    for cand in candidates {
        if cand.id.trim().is_empty() || !seen.insert(cand.id.clone()) {
            return Err(SensorDesignError::InvalidIdentifier {
                kind: "candidate",
                id: cand.id.clone(),
            });
        }
        if !cand.installation_cost.is_finite() || cand.installation_cost < 0.0 {
            return Err(SensorDesignError::InvalidNumber {
                field: format!("candidates[{}].installation_cost", cand.id),
                value: cand.installation_cost,
            });
        }
        if !cand.operating_cost.is_finite() || cand.operating_cost < 0.0 {
            return Err(SensorDesignError::InvalidNumber {
                field: format!("candidates[{}].operating_cost", cand.id),
                value: cand.operating_cost,
            });
        }
        if !(cand.installation_cost + cand.operating_cost).is_finite() {
            return Err(SensorDesignError::InvalidNumber {
                field: format!("candidates[{}].total_cost", cand.id),
                value: cand.installation_cost + cand.operating_cost,
            });
        }
        if !cand.constraints.wiring_cost.is_finite() || cand.constraints.wiring_cost < 0.0 {
            return Err(SensorDesignError::InvalidNumber {
                field: format!("candidates[{}].wiring_cost", cand.id),
                value: cand.constraints.wiring_cost,
            });
        }
        if !cand.constraints.power_w.is_finite() || cand.constraints.power_w < 0.0 {
            return Err(SensorDesignError::InvalidNumber {
                field: format!("candidates[{}].power_w", cand.id),
                value: cand.constraints.power_w,
            });
        }
        if let ExperimentKind::SensorPlacement { coordinates_m, .. } = &cand.kind {
            for (axis, &coord) in coordinates_m.iter().enumerate() {
                if !coord.is_finite() {
                    return Err(SensorDesignError::InvalidNumber {
                        field: format!("candidates[{}].coordinates_m[{axis}]", cand.id),
                        value: coord,
                    });
                }
            }
        }
        let r = cand.observation_rows.len();
        if r == 0 || r > MAX_SUBSET_CHANNELS {
            return Err(SensorDesignError::InvalidShape {
                detail: format!(
                    "candidate {} observation row count must be in 1..={MAX_SUBSET_CHANNELS}, got {r}",
                    cand.id
                ),
            });
        }
        for (row_idx, row) in cand.observation_rows.iter().enumerate() {
            if row.len() != state_dim {
                return Err(SensorDesignError::InvalidShape {
                    detail: format!(
                        "candidate {} observation row {row_idx} has length {} != state_dim {state_dim}",
                        cand.id,
                        row.len()
                    ),
                });
            }
            for (col_idx, &val) in row.iter().enumerate() {
                if !val.is_finite() {
                    return Err(SensorDesignError::InvalidNumber {
                        field: format!("candidates[{}].observation_rows[{row_idx}][{col_idx}]", cand.id),
                        value: val,
                    });
                }
            }
        }
        if cand.noise_cov.len() != r * r {
            return Err(SensorDesignError::InvalidShape {
                detail: format!(
                    "candidate {} noise_cov len {} != r^2 ({})",
                    cand.id,
                    cand.noise_cov.len(),
                    r * r
                ),
            });
        }
        cholesky_spd(&cand.noise_cov, r).map_err(|detail| {
            SensorDesignError::NonSpdNoiseCovariance {
                detail: format!("candidate {}: {detail}", cand.id),
            }
        })?;
        canon.push(cand.clone());
    }
    // Canonical ID ordering ensures strict permutation invariance.
    canon.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(canon)
}

type CorrKey = (usize, usize, usize, usize);

fn validate_correlations(
    canon_cands: &[ExperimentCandidate],
    correlations: &[CrossCandidateCorrelation],
) -> Result<BTreeMap<CorrKey, f64>, SensorDesignError> {
    let mut id_to_idx: BTreeMap<&str, usize> = BTreeMap::new();
    for (idx, c) in canon_cands.iter().enumerate() {
        id_to_idx.insert(c.id.as_str(), idx);
    }
    let mut map: BTreeMap<CorrKey, f64> = BTreeMap::new();
    for entry in correlations {
        let Some(&ia) = id_to_idx.get(entry.candidate_a.as_str()) else {
            return Err(SensorDesignError::InvalidCorrelation {
                detail: format!("unknown candidate_a {:?}", entry.candidate_a),
            });
        };
        let Some(&ib) = id_to_idx.get(entry.candidate_b.as_str()) else {
            return Err(SensorDesignError::InvalidCorrelation {
                detail: format!("unknown candidate_b {:?}", entry.candidate_b),
            });
        };
        if ia == ib {
            return Err(SensorDesignError::InvalidCorrelation {
                detail: format!(
                    "within-candidate correlation for {:?} belongs in candidate.noise_cov",
                    entry.candidate_a
                ),
            });
        }
        if entry.channel_a >= canon_cands[ia].observation_rows.len() {
            return Err(SensorDesignError::InvalidCorrelation {
                detail: format!(
                    "channel_a {} out of bounds for {:?}",
                    entry.channel_a, entry.candidate_a
                ),
            });
        }
        if entry.channel_b >= canon_cands[ib].observation_rows.len() {
            return Err(SensorDesignError::InvalidCorrelation {
                detail: format!(
                    "channel_b {} out of bounds for {:?}",
                    entry.channel_b, entry.candidate_b
                ),
            });
        }
        if !entry.correlation.is_finite() || entry.correlation.abs() >= 1.0 {
            return Err(SensorDesignError::InvalidCorrelation {
                detail: format!(
                    "correlation {} must be finite with |rho| < 1.0",
                    entry.correlation
                ),
            });
        }
        let key = if (ia, entry.channel_a) < (ib, entry.channel_b) {
            (ia, entry.channel_a, ib, entry.channel_b)
        } else {
            (ib, entry.channel_b, ia, entry.channel_a)
        };
        if let Some(&prev) = map.get(&key)
            && (prev - entry.correlation).abs() > 1e-12
        {
            return Err(SensorDesignError::InvalidCorrelation {
                detail: format!(
                    "conflicting duplicate correlation between {:?} and {:?}",
                    entry.candidate_a, entry.candidate_b
                ),
            });
        }
        map.insert(key, canonical_zero(entry.correlation));
    }
    Ok(map)
}

// ---------------------------------------------------------------------------
// Feasibility & search helpers
// ---------------------------------------------------------------------------

fn single_candidate_infeasibilities(
    cand: &ExperimentCandidate,
    config: &SensorDesignConfig,
) -> Vec<InfeasibilityReason> {
    let mut reasons = Vec::new();
    if !cand.constraints.accessible {
        reasons.push(InfeasibilityReason::InaccessibleRegion);
    }
    if cand.total_cost() > config.budget_cap {
        reasons.push(InfeasibilityReason::ExceedsCostBudget);
    }
    if let Some(cap) = config.max_wiring_cost
        && cand.constraints.wiring_cost > cap
    {
        reasons.push(InfeasibilityReason::ExceedsWiringBudget);
    }
    if let Some(cap) = config.max_power_w
        && cand.constraints.power_w > cap
    {
        reasons.push(InfeasibilityReason::ExceedsPowerBudget);
    }
    reasons
}

fn subset_feasibility_reasons(
    subset: &[usize],
    cands: &[ExperimentCandidate],
    config: &SensorDesignConfig,
) -> Vec<InfeasibilityReason> {
    let mut reasons = Vec::new();
    if subset.len() > config.max_sensors {
        reasons.push(InfeasibilityReason::ExceedsMaxSensors);
    }
    let mut total_cost = 0.0;
    let mut total_wiring = 0.0;
    let mut total_power = 0.0;
    let mut slots: BTreeSet<&str> = BTreeSet::new();
    for &idx in subset {
        let c = &cands[idx];
        if !c.constraints.accessible && !reasons.contains(&InfeasibilityReason::InaccessibleRegion)
        {
            reasons.push(InfeasibilityReason::InaccessibleRegion);
        }
        total_cost += c.total_cost();
        total_wiring += c.constraints.wiring_cost;
        total_power += c.constraints.power_w;
        if let Some(slot) = c.constraints.mounting_slot.as_deref()
            && !slots.insert(slot)
        {
            let conflict = InfeasibilityReason::MountingSlotConflict {
                slot: slot.to_owned(),
            };
            if !reasons.contains(&conflict) {
                reasons.push(conflict);
            }
        }
    }
    if total_cost > config.budget_cap {
        reasons.push(InfeasibilityReason::ExceedsCostBudget);
    }
    if let Some(cap) = config.max_wiring_cost
        && total_wiring > cap
    {
        reasons.push(InfeasibilityReason::ExceedsWiringBudget);
    }
    if let Some(cap) = config.max_power_w
        && total_power > cap
    {
        reasons.push(InfeasibilityReason::ExceedsPowerBudget);
    }
    reasons
}

fn next_combination(combo: &mut [usize], n: usize) -> bool {
    let k = combo.len();
    for i in (0..k).rev() {
        if combo[i] < n - k + i {
            combo[i] += 1;
            for j in (i + 1)..k {
                combo[j] = combo[j - 1] + 1;
            }
            return true;
        }
    }
    false
}

/// Canonical total ordering: `Greater` means `a` is strictly preferred over `b`.
fn compare_subset_evals(a: &SubsetEvaluation, b: &SubsetEvaluation) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    match a.net_value.total_cmp(&b.net_value) {
        Ordering::Equal => {}
        ord => return ord,
    }
    match a.value_per_cost.total_cmp(&b.value_per_cost) {
        Ordering::Equal => {}
        ord => return ord,
    }
    match b.total_cost.total_cmp(&a.total_cost) {
        Ordering::Equal => {}
        ord => return ord,
    }
    match b.candidate_ids.len().cmp(&a.candidate_ids.len()) {
        Ordering::Equal => {}
        ord => return ord,
    }
    b.candidate_ids.cmp(&a.candidate_ids)
}

fn explain_tie_break(winner: &SubsetEvaluation, other: &SubsetEvaluation) -> String {
    if winner.net_value > other.net_value {
        format!(
            "higher net_value ({:.6e} vs {:.6e})",
            winner.net_value, other.net_value
        )
    } else if winner.value_per_cost > other.value_per_cost {
        format!(
            "equal net_value; higher value_per_cost ({:.6e} vs {:.6e})",
            winner.value_per_cost, other.value_per_cost
        )
    } else if winner.total_cost < other.total_cost {
        format!(
            "equal net_value and value_per_cost; lower total_cost ({:.6e} vs {:.6e})",
            winner.total_cost, other.total_cost
        )
    } else if winner.candidate_ids.len() < other.candidate_ids.len() {
        format!(
            "equal value and cost; fewer sensors ({} vs {})",
            winner.candidate_ids.len(),
            other.candidate_ids.len()
        )
    } else {
        format!(
            "exact numerical tie; canonical lexicographic id order ({:?} < {:?})",
            winner.candidate_ids, other.candidate_ids
        )
    }
}

// ---------------------------------------------------------------------------
// Gaussian twin-experiment math & exact decision value
// ---------------------------------------------------------------------------

fn compute_prior_summary(
    problem: &DecisionProblem,
    canon_alts: &[DecisionAlternative],
    prior_factor: &[f64],
    config: &SensorDesignConfig,
    keep_going: &mut impl FnMut() -> bool,
) -> Result<PriorDecisionSummary, SensorDesignError> {
    let n = problem.state_dim;
    let m_alts = canon_alts.len();

    // Order alternatives by baseline_mean ascending, breaking ties by canonical id order.
    let mut order: Vec<usize> = (0..m_alts).collect();
    order.sort_by(|&i, &j| {
        canon_alts[i]
            .baseline_mean
            .total_cmp(&canon_alts[j].baseline_mean)
            .then_with(|| canon_alts[i].id.cmp(&canon_alts[j].id))
    });
    let best_idx = order[0];
    let runner_idx = order[1];

    // Exact correlated top-two boundary std: sqrt((g_runner - g_best)^T Sigma_0 (g_runner - g_best)).
    let diff_g: Vec<f64> = (0..n)
        .map(|k| canon_alts[runner_idx].sensitivity[k] - canon_alts[best_idx].sensitivity[k])
        .collect();
    let prior_boundary_var = quad_form(&diff_g, &problem.prior_cov, n).max(0.0);
    let prior_boundary_std = canonical_zero(prior_boundary_var.sqrt());
    let gap = canon_alts[best_idx].baseline_mean - canon_alts[runner_idx].baseline_mean;
    let boundary_flip_probability = if prior_boundary_std <= 0.0 {
        f64::from(u8::from(gap > 0.0))
    } else {
        canonical_zero(normal_cdf(gap / prior_boundary_std))
    };

    // Correlated full-menu prior EVPI: B_prior = G L_0 (m_alts x n), Z ~ N(0, I_n).
    let means: Vec<f64> = canon_alts.iter().map(|a| a.baseline_mean).collect();
    let mut b_prior = vec![0.0; m_alts * n];
    for i in 0..m_alts {
        for col in 0..n {
            let mut acc = 0.0;
            for k in col..n {
                acc += canon_alts[i].sensitivity[k] * prior_factor[k * n + col];
            }
            b_prior[i * n + col] = canonical_zero(acc);
        }
    }

    let (prior_evpi, prior_evpi_method) = compute_multivariate_evsi(
        &means,
        &b_prior,
        m_alts,
        n,
        config.seed ^ 0xA5A5_5A5A_u64,
        config.evsi_mc_pairs,
        keep_going,
    )?;

    Ok(PriorDecisionSummary {
        best_alternative: canon_alts[best_idx].id.clone(),
        runner_up_alternative: canon_alts[runner_idx].id.clone(),
        boundary_flip_probability,
        prior_boundary_std,
        prior_evpi: canonical_zero(prior_evpi),
        prior_evpi_method,
    })
}

#[allow(clippy::too_many_arguments)]
fn evaluate_subset(
    problem: &DecisionProblem,
    canon_alts: &[DecisionAlternative],
    canon_cands: &[ExperimentCandidate],
    corr_map: &BTreeMap<CorrKey, f64>,
    subset: &[usize],
    prior: &PriorDecisionSummary,
    config: &SensorDesignConfig,
    keep_going: &mut impl FnMut() -> bool,
) -> Result<SubsetEvaluation, SensorDesignError> {
    let n = problem.state_dim;
    let m_alts = canon_alts.len();

    // Stack H_S (m_obs x n) and joint R_SS (m_obs x m_obs).
    let mut offsets: Vec<(usize, usize)> = Vec::with_capacity(subset.len());
    let mut m_obs = 0usize;
    for &c_idx in subset {
        let r = canon_cands[c_idx].observation_rows.len();
        offsets.push((c_idx, m_obs));
        m_obs += r;
    }
    if m_obs == 0 || m_obs > MAX_SUBSET_CHANNELS {
        return Err(SensorDesignError::InvalidShape {
            detail: format!(
                "subset total channel count {m_obs} outside 1..={MAX_SUBSET_CHANNELS}"
            ),
        });
    }

    let mut h_mat = vec![0.0; m_obs * n];
    let mut r_mat = vec![0.0; m_obs * m_obs];
    let mut total_cost = 0.0;
    let mut total_wiring_cost = 0.0;
    let mut total_power_w = 0.0;
    let mut candidate_ids = Vec::with_capacity(subset.len());

    for &(c_idx, base) in &offsets {
        let cand = &canon_cands[c_idx];
        candidate_ids.push(cand.id.clone());
        total_cost += cand.total_cost();
        total_wiring_cost += cand.constraints.wiring_cost;
        total_power_w += cand.constraints.power_w;
        let r = cand.observation_rows.len();
        for i in 0..r {
            for j in 0..n {
                h_mat[(base + i) * n + j] = cand.observation_rows[i][j];
            }
            for j in 0..r {
                r_mat[(base + i) * m_obs + (base + j)] = cand.noise_cov[i * r + j];
            }
        }
    }

    // Apply cross-candidate noise correlations (symmetric off-diagonal blocks).
    let mut has_cross_correlation = false;
    for p in 0..offsets.len() {
        let (ca, base_a) = offsets[p];
        let ra = canon_cands[ca].observation_rows.len();
        for q in (p + 1)..offsets.len() {
            let (cb, base_b) = offsets[q];
            let rb = canon_cands[cb].observation_rows.len();
            for ch_a in 0..ra {
                for ch_b in 0..rb {
                    let key = if (ca, ch_a) < (cb, ch_b) {
                        (ca, ch_a, cb, ch_b)
                    } else {
                        (cb, ch_b, ca, ch_a)
                    };
                    if let Some(&rho) = corr_map.get(&key) {
                        has_cross_correlation = true;
                        let var_a = canon_cands[ca].noise_cov[ch_a * ra + ch_a];
                        let var_b = canon_cands[cb].noise_cov[ch_b * rb + ch_b];
                        let cov = rho * (var_a * var_b).sqrt();
                        r_mat[(base_a + ch_a) * m_obs + (base_b + ch_b)] = cov;
                        r_mat[(base_b + ch_b) * m_obs + (base_a + ch_a)] = cov;
                    }
                }
            }
        }
    }

    // Validate joint R_SS is SPD when cross-candidate correlations are present.
    if has_cross_correlation {
        cholesky_spd(&r_mat, m_obs).map_err(|detail| SensorDesignError::NonSpdNoiseCovariance {
            detail: format!("correlated subset {:?}: {detail}", candidate_ids),
        })?;
    }

    // Compute H_S Sigma_0 (m_obs x n) and S_yy = H_S Sigma_0 H_S^T + R_SS (m_obs x m_obs).
    let mut h_sigma = vec![0.0; m_obs * n];
    for i in 0..m_obs {
        for j in 0..n {
            let mut acc = 0.0;
            for k in 0..n {
                acc += h_mat[i * n + k] * problem.prior_cov[k * n + j];
            }
            h_sigma[i * n + j] = acc;
        }
    }

    let mut s_yy = r_mat.clone();
    for i in 0..m_obs {
        for j in 0..=i {
            let mut acc = 0.0;
            for k in 0..n {
                acc += h_sigma[i * n + k] * h_mat[j * n + k];
            }
            let val = s_yy[i * m_obs + j] + acc;
            s_yy[i * m_obs + j] = val;
            s_yy[j * m_obs + i] = val;
        }
    }

    let l_y = cholesky_spd(&s_yy, m_obs).map_err(|detail| {
        SensorDesignError::NonSpdNoiseCovariance {
            detail: format!("innovation covariance for {:?}: {detail}", candidate_ids),
        }
    })?;

    // Solve L_y W = H_S Sigma_0  (W is m_obs x n).
    // Then Sigma_0 - Sigma_post = W^T W (guaranteed PSD!), and B_S = G W^T (m_alts x m_obs).
    let mut w_mat = vec![0.0; m_obs * n];
    for col in 0..n {
        for i in 0..m_obs {
            let mut sum = h_sigma[i * n + col];
            for k in 0..i {
                sum -= l_y[i * m_obs + k] * w_mat[k * n + col];
            }
            w_mat[i * n + col] = sum / l_y[i * m_obs + i];
        }
    }

    let mut b_mat = vec![0.0; m_alts * m_obs];
    for a in 0..m_alts {
        for j in 0..m_obs {
            let mut acc = 0.0;
            for k in 0..n {
                acc += canon_alts[a].sensitivity[k] * w_mat[j * n + k];
            }
            b_mat[a * m_obs + j] = canonical_zero(acc);
        }
    }

    let means: Vec<f64> = canon_alts.iter().map(|a| a.baseline_mean).collect();
    let subset_seed = derive_subset_seed(config.seed, &candidate_ids);
    let (raw_evsi, method) = compute_multivariate_evsi(
        &means,
        &b_mat,
        m_alts,
        m_obs,
        subset_seed,
        config.evsi_mc_pairs,
        keep_going,
    )?;

    // EVSI can never exceed exact prior EVPI (clamp when prior EVPI is exact).
    let evsi = match prior.prior_evpi_method {
        EvsiMethod::ExactKnowledgeGradient => canonical_zero(raw_evsi.clamp(0.0, prior.prior_evpi)),
        EvsiMethod::DeterministicAntitheticMc { .. } => canonical_zero(raw_evsi.max(0.0)),
    };
    let gross_value = canonical_zero(problem.value_per_objective_unit * evsi);
    let total_cost = canonical_zero(total_cost);
    let net_value = canonical_zero(gross_value - total_cost);
    let value_per_cost = if total_cost == 0.0 {
        if gross_value > 0.0 {
            f64::INFINITY
        } else {
            0.0
        }
    } else {
        canonical_zero(gross_value / total_cost)
    };

    // Posterior std reductions via exact Schur complement Sigma_post = Sigma_0 - W^T W
    // (evaluated directly per alternative via var_post = max(var_prior - ||b_a||^2, 0)).
    let mut std_red_sum = 0.0;
    for a in 0..m_alts {
        let var_prior = quad_form(&canon_alts[a].sensitivity, &problem.prior_cov, n).max(0.0);
        let mut var_drop = 0.0;
        for j in 0..m_obs {
            let bij = b_mat[a * m_obs + j];
            var_drop += bij * bij;
        }
        let var_post = (var_prior - var_drop).max(0.0);
        std_red_sum += (var_prior.sqrt() - var_post.sqrt()).max(0.0);
    }
    let mean_posterior_std_reduction = canonical_zero(std_red_sum / (m_alts as f64));

    // Exact posterior boundary std on the prior top-two gap (d_runner - d_best).
    let best_idx = canon_alts
        .iter()
        .position(|a| a.id == prior.best_alternative)
        .expect("prior best alternative exists");
    let runner_idx = canon_alts
        .iter()
        .position(|a| a.id == prior.runner_up_alternative)
        .expect("prior runner-up alternative exists");
    let mut boundary_var_drop = 0.0;
    for j in 0..m_obs {
        let db = b_mat[runner_idx * m_obs + j] - b_mat[best_idx * m_obs + j];
        boundary_var_drop += db * db;
    }
    let prior_b_var = prior.prior_boundary_std * prior.prior_boundary_std;
    let posterior_boundary_std = canonical_zero((prior_b_var - boundary_var_drop).max(0.0).sqrt());
    let boundary_std_reduction =
        canonical_zero((prior.prior_boundary_std - posterior_boundary_std).max(0.0));

    Ok(SubsetEvaluation {
        candidate_ids,
        evsi,
        gross_value,
        total_cost,
        total_wiring_cost: canonical_zero(total_wiring_cost),
        total_power_w: canonical_zero(total_power_w),
        net_value,
        value_per_cost,
        mean_posterior_std_reduction,
        posterior_boundary_std,
        boundary_std_reduction,
        method,
        has_cross_correlation,
    })
}

/// Compute `min_j means[j] - E_Z[min_j (means[j] + (B Z)_j)]`, `Z ~ N(0, I_m)`.
///
/// Uses exact Frazier–Powell–Dayanik Knowledge Gradient whenever the effective
/// difference matrix `(B_j - B_0)` has rank `<= 1` (which ALWAYS holds for:
/// - any single scalar sensor `m == 1`,
/// - any two-alternative decision `M == 2` with ANY number of correlated sensors,
/// - any collection of redundant/collinear sensors).
///
/// For genuine multi-alternative (`M >= 3`) + multi-rank (`r >= 2`) cases,
/// compresses `B` onto an orthonormal basis of its `r`-dimensional row-difference
/// subspace and integrates with deterministic antithetic standard normals built
/// exclusively on `fs_math::det` elementary functions.
fn compute_multivariate_evsi(
    means: &[f64],
    b_mat: &[f64],
    m_alts: usize,
    m_obs: usize,
    seed: u64,
    mc_pairs: usize,
    keep_going: &mut impl FnMut() -> bool,
) -> Result<(f64, EvsiMethod), SensorDesignError> {
    if m_obs == 1 {
        let slopes: Vec<f64> = (0..m_alts).map(|i| b_mat[i]).collect();
        let kg = knowledge_gradient::expected_minimum_improvement_controlled(
            means,
            &slopes,
            keep_going,
        )?;
        return Ok((
            canonical_zero(kg.expected_improvement()),
            EvsiMethod::ExactKnowledgeGradient,
        ));
    }

    if m_alts == 2 {
        let mut sq = 0.0;
        for j in 0..m_obs {
            let d = b_mat[m_obs + j] - b_mat[j];
            sq += d * d;
        }
        let kg = knowledge_gradient::expected_minimum_improvement_controlled(
            means,
            &[0.0, sq.sqrt()],
            keep_going,
        )?;
        return Ok((
            canonical_zero(kg.expected_improvement()),
            EvsiMethod::ExactKnowledgeGradient,
        ));
    }

    // Shift all rows by row 0 (adding a common zero-mean Gaussian to every alternative
    // leaves `min(a) - E[min(a + B Z)]` mathematically invariant) and build an
    // orthonormal basis Q (r x m_obs) for the row-difference subspace via MGS.
    let mut diff_rows: Vec<Vec<f64>> = Vec::with_capacity(m_alts);
    let mut max_row_norm = 0.0_f64;
    for i in 0..m_alts {
        let mut row = vec![0.0; m_obs];
        let mut sq = 0.0;
        for j in 0..m_obs {
            let v = b_mat[i * m_obs + j] - b_mat[j];
            row[j] = v;
            sq += v * v;
        }
        max_row_norm = max_row_norm.max(sq.sqrt());
        diff_rows.push(row);
    }

    if max_row_norm == 0.0 {
        return Ok((0.0, EvsiMethod::ExactKnowledgeGradient));
    }

    let mut basis: Vec<Vec<f64>> = Vec::new();
    let tol = RANK_REL_TOL * max_row_norm;
    for row in &diff_rows {
        let mut v = row.clone();
        for q in &basis {
            let dot = dot_vec(&v, q);
            for (vk, &qk) in v.iter_mut().zip(q.iter()) {
                *vk -= dot * qk;
            }
        }
        // Second MGS pass for orthogonality stability.
        for q in &basis {
            let dot = dot_vec(&v, q);
            for (vk, &qk) in v.iter_mut().zip(q.iter()) {
                *vk -= dot * qk;
            }
        }
        let norm = dot_vec(&v, &v).sqrt();
        if norm > tol {
            for vk in &mut v {
                *vk /= norm;
            }
            basis.push(v);
        }
    }

    let rank = basis.len();
    if rank == 0 {
        return Ok((0.0, EvsiMethod::ExactKnowledgeGradient));
    }
    if rank == 1 {
        let q0 = &basis[0];
        let slopes: Vec<f64> = diff_rows.iter().map(|r| dot_vec(r, q0)).collect();
        let kg = knowledge_gradient::expected_minimum_improvement_controlled(
            means,
            &slopes,
            keep_going,
        )?;
        return Ok((
            canonical_zero(kg.expected_improvement()),
            EvsiMethod::ExactKnowledgeGradient,
        ));
    }

    // Project diff_rows onto the r-dimensional orthonormal basis: C (m_alts x rank).
    let mut c_proj = vec![0.0; m_alts * rank];
    for i in 0..m_alts {
        for r_idx in 0..rank {
            c_proj[i * rank + r_idx] = dot_vec(&diff_rows[i], &basis[r_idx]);
        }
    }

    // Antithetic deterministic standard-normal integration:
    // For each pair z and -z, `h(z) = min_j a_j - 0.5*(min_j(a_j + (Cz)_j) + min_j(a_j - (Cz)_j))`.
    // By concavity of `min`, `h(z) >= 0` POINTWISE for every z! That eliminates cancellation
    // and cuts variance dramatically.
    let min_prior = means
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let mut rng = DetNormalRng::new(seed);
    let mut z = vec![0.0; rank];
    let mut mean_acc = 0.0;
    let mut m2_acc = 0.0;

    for pair_idx in 0..mc_pairs {
        if pair_idx % 64 == 0 && !keep_going() {
            return Err(SensorDesignError::KnowledgeGradient(
                KnowledgeGradientError::Interrupted,
            ));
        }
        for zk in &mut z {
            *zk = rng.next_normal();
        }
        let mut min_pos = f64::INFINITY;
        let mut min_neg = f64::INFINITY;
        for i in 0..m_alts {
            let mut shift = 0.0;
            for r_idx in 0..rank {
                shift += c_proj[i * rank + r_idx] * z[r_idx];
            }
            let vp = means[i] + shift;
            let vn = means[i] - shift;
            if vp < min_pos {
                min_pos = vp;
            }
            if vn < min_neg {
                min_neg = vn;
            }
        }
        let sample = (min_prior - 0.5 * (min_pos + min_neg)).max(0.0);
        let count = (pair_idx + 1) as f64;
        let delta = sample - mean_acc;
        mean_acc += delta / count;
        let delta2 = sample - mean_acc;
        m2_acc += delta * delta2;
    }

    let stderr = if mc_pairs > 1 {
        ((m2_acc / ((mc_pairs - 1) as f64)) / (mc_pairs as f64))
            .max(0.0)
            .sqrt()
    } else {
        0.0
    };

    Ok((
        canonical_zero(mean_acc.max(0.0)),
        EvsiMethod::DeterministicAntitheticMc {
            active_rank: rank,
            pairs: mc_pairs,
            stderr: canonical_zero(stderr),
        },
    ))
}

// ---------------------------------------------------------------------------
// Finalization, logging, & hashing
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn finalize_receipt(
    problem: &DecisionProblem,
    prior: PriorDecisionSummary,
    recommendation: SensorDesignRecommendation,
    optimality_status: OptimalityStatus,
    candidate_reports: Vec<CandidateReport>,
    indistinguishable_alternatives: Vec<IndistinguishableDesign>,
    evals_consumed: usize,
    config: &SensorDesignConfig,
    diagnostics: Vec<String>,
    omitted_diagnostics: usize,
    mut jsonl_log: Vec<String>,
    omitted_log_records: usize,
    mut trace_buf: Vec<u8>,
) -> Result<SensorDesignReceipt, SensorDesignError> {
    let rec_summary = match &recommendation {
        SensorDesignRecommendation::Select(sel) => format!(
            "select:{}:{:.12e}:{:.12e}:{:.12e}",
            sel.candidate_ids.join("+"),
            sel.evsi,
            sel.total_cost,
            sel.net_value
        ),
        SensorDesignRecommendation::Stop { reason } => format!("stop:{reason:?}"),
    };

    let canonical_trace_terminal = format!(
        "{{\"event\":\"run_terminal\",\"optimality_status\":\"{:?}\",\"recommendation\":{},\"evals_consumed\":{},\"evals_budget\":{},\"authority_color\":\"Estimated\"}}",
        optimality_status,
        json_quote(&rec_summary),
        evals_consumed,
        config.max_evals
    );
    trace_buf.extend_from_slice(canonical_trace_terminal.as_bytes());
    trace_buf.push(b'\n');

    let inline_terminal_line = format!(
        "{{\"event\":\"run_terminal\",\"optimality_status\":\"{:?}\",\"recommendation\":{},\"evals_consumed\":{},\"evals_budget\":{},\"omitted_log_records\":{},\"authority_color\":\"Estimated\"}}",
        optimality_status,
        json_quote(&rec_summary),
        evals_consumed,
        config.max_evals,
        omitted_log_records
    );
    if config.max_log_records >= 1 {
        jsonl_log.push(inline_terminal_line);
    }

    let trace_digest_hex = hash_domain(TRACE_DOMAIN, &trace_buf).to_hex();

    let mut canonical_receipt = String::new();
    canonical_receipt.push_str(&format!(
        "v{}|{}|{}|best={}|runner={}|evpi={:.16e}|bstd={:.16e}|opt={:?}|rec={}|evals={}/{}|trace={}|indist={}",
        SENSOR_DESIGN_SEMANTICS_VERSION,
        problem.objective_unit,
        problem.cost_unit,
        prior.best_alternative,
        prior.runner_up_alternative,
        prior.prior_evpi,
        prior.prior_boundary_std,
        optimality_status,
        rec_summary,
        evals_consumed,
        config.max_evals,
        trace_digest_hex,
        indistinguishable_alternatives.len()
    ));
    for rep in &candidate_reports {
        canonical_receipt.push_str(&format!("|cand:{}={:.12e}", rep.candidate_id, rep.total_cost));
    }
    let receipt_digest_hex = hash_domain(RECEIPT_DOMAIN, canonical_receipt.as_bytes()).to_hex();

    let authority_dispersion = match &recommendation {
        SensorDesignRecommendation::Select(sel) => match sel.method {
            EvsiMethod::ExactKnowledgeGradient => 0.0,
            EvsiMethod::DeterministicAntitheticMc { stderr, .. } => stderr,
        },
        SensorDesignRecommendation::Stop { .. } => f64::INFINITY,
    };

    Ok(SensorDesignReceipt {
        semantics_version: SENSOR_DESIGN_SEMANTICS_VERSION,
        authority_color: Color::Estimated {
            estimator: "fs-voi::sensor_design::v1".to_owned(),
            dispersion: authority_dispersion,
        },
        no_claim_notice: SENSOR_DESIGN_NO_CLAIM,
        objective_unit: problem.objective_unit.clone(),
        cost_unit: problem.cost_unit.clone(),
        prior,
        recommendation,
        optimality_status,
        candidate_reports,
        indistinguishable_alternatives,
        evals_consumed,
        evals_budget: config.max_evals,
        diagnostics,
        omitted_diagnostics,
        jsonl_log,
        omitted_log_records,
        trace_digest_hex,
        receipt_digest_hex,
    })
}

fn format_subset_eval_log(eval: &SubsetEvaluation) -> String {
    format!(
        "{{\"event\":\"subset_eval\",\"candidates\":{},\"evsi\":{:.12e},\"gross_value\":{:.12e},\"total_cost\":{:.12e},\"net_value\":{:.12e},\"boundary_std_reduction\":{:.12e},\"correlated\":{}}}",
        json_quote(&eval.candidate_ids.join("+")),
        eval.evsi,
        eval.gross_value,
        eval.total_cost,
        eval.net_value,
        eval.boundary_std_reduction,
        eval.has_cross_correlation
    )
}

fn json_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

// ---------------------------------------------------------------------------
// Pure deterministic linear algebra & RNG helpers (zero libm)
// ---------------------------------------------------------------------------

fn canonical_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn normal_cdf(z: f64) -> f64 {
    0.5 * det::erfc(-z / std::f64::consts::SQRT_2)
}

fn dot_vec(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn quad_form(v: &[f64], mat: &[f64], n: usize) -> f64 {
    let mut acc = 0.0;
    for i in 0..n {
        let mut row_dot = 0.0;
        for j in 0..n {
            row_dot += mat[i * n + j] * v[j];
        }
        acc += v[i] * row_dot;
    }
    acc
}

fn check_symmetric(mat: &[f64], n: usize) -> Result<f64, String> {
    let mut scale = 0.0_f64;
    for &v in mat {
        if !v.is_finite() {
            return Err("contains non-finite entry".to_owned());
        }
        scale = scale.max(v.abs());
    }
    let tol = if scale == 0.0 {
        0.0
    } else {
        SYMMETRY_REL_TOL * scale
    };
    for i in 0..n {
        for j in (i + 1)..n {
            let diff = (mat[i * n + j] - mat[j * n + i]).abs();
            if diff > tol {
                return Err(format!(
                    "asymmetric at ({i},{j}): {} vs {} (diff {diff:.3e})",
                    mat[i * n + j],
                    mat[j * n + i]
                ));
            }
        }
    }
    Ok(scale)
}

/// Strict symmetric positive-definite Cholesky factor `L` (`A = L L^T`).
fn cholesky_spd(mat: &[f64], n: usize) -> Result<Vec<f64>, String> {
    let scale = check_symmetric(mat, n)?;
    if scale == 0.0 {
        return Err("zero matrix is not strictly positive definite".to_owned());
    }
    let pivot_tol = CHOLESKY_PIVOT_FLOOR * scale;
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.5 * (mat[i * n + j] + mat[j * n + i]);
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum <= pivot_tol {
                    return Err(format!(
                        "non-positive Cholesky pivot at row {i}: {sum:.3e} <= {pivot_tol:.3e}"
                    ));
                }
                l[i * n + i] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Ok(l)
}

/// Symmetric positive-semidefinite factor `L` (`A = L L^T`), permitting zero
/// eigenvalues (e.g. a known/fixed parameter with zero prior variance) while
/// strictly refusing negative eigenvalues.
fn validate_symmetric_psd(mat: &[f64], n: usize) -> Result<Vec<f64>, String> {
    let scale = check_symmetric(mat, n)?;
    let zero_tol = if scale == 0.0 { 0.0 } else { 1e-12 * scale };
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.5 * (mat[i * n + j] + mat[j * n + i]);
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum < -zero_tol {
                    return Err(format!(
                        "negative eigenvalue detected at row {i}: pivot {sum:.3e}"
                    ));
                }
                l[i * n + i] = if sum <= zero_tol { 0.0 } else { sum.sqrt() };
            } else if l[j * n + j] == 0.0 {
                if sum.abs() > zero_tol {
                    return Err(format!(
                        "nonzero off-diagonal residual {sum:.3e} on zero-variance axis {j}"
                    ));
                }
                l[i * n + j] = 0.0;
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Ok(l)
}

fn derive_subset_seed(base_seed: u64, candidate_ids: &[String]) -> u64 {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&base_seed.to_le_bytes());
    for id in candidate_ids {
        bytes.extend_from_slice(id.as_bytes());
        bytes.push(0);
    }
    let hash = hash_domain("frankensim.fs_voi.sensor_design.subset_seed.v1", &bytes);
    let b = hash.as_bytes();
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

/// Cross-ISA bit-identical deterministic standard-normal generator (SplitMix64 +
/// Box–Muller using strictly deterministic `fs_math::det::{ln, sin, cos}`).
struct DetNormalRng {
    state: u64,
    spare: Option<f64>,
}

impl DetNormalRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
            spare: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_open01(&mut self) -> f64 {
        // Strictly in (0, 1) using 53 uniform bits, never hitting 0.0 or 1.0.
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    fn next_normal(&mut self) -> f64 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let u1 = self.next_open01();
        let u2 = self.next_open01();
        let r = (-2.0 * det::ln(u1)).sqrt();
        let theta = std::f64::consts::TAU * u2;
        let z0 = r * det::cos(theta);
        let z1 = r * det::sin(theta);
        self.spare = Some(z1);
        z0
    }
}
