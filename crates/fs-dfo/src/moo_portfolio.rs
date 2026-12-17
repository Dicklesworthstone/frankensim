//! Exact-budget multiobjective optimizer portfolio and restart allocation with
//! anytime-valid e-process decisions (`frankensim-epic-ascent-7tv.24.15`).
//!
//! # Key invariants
//! - Strictly enforces evaluation, work, memory, and round ceilings without
//!   overshoot or budget reissuance across restarts, pauses, resumes, and forks.
//! - Keys every arm's RNG stream to its logical identity
//!   `(root_seed, arm_id, restart_index, round_index)`.
//! - Uses a preregistered predictable betting e-process (Ville's inequality:
//!   `P(exists t: E_t >= 1/alpha) <= alpha` under `H_0`) whenever optional
//!   stopping adapts allocation or eliminates an arm.
//! - Retains every eliminated, restarted, cancelled, faulted, and unsupported
//!   candidate in the sealed receipt; exposes honest `NoData` / `NoClaim`
//!   states when evidence has not crossed the preregistered threshold.
//! - Separates calibration rounds from evaluation rounds so calibration data
//!   never inflates or promotes evaluation authority.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use fs_blake3::Blake3 as Blake3Hasher;
use fs_exec::Cx;
use fs_math::det;

use crate::moo::{NsgaParams, das_dennis, nsga2, nsga3};
use crate::wfg_profile::{
    WfgAlgorithm, WfgFamilyProblemSpec, WfgProfileError, generate_reference_front,
    independent_igd_plus, independent_nondominated_dedup,
};

/// Canonical schema version for multiobjective portfolio receipts.
pub const MOO_PORTFOLIO_SCHEMA_VERSION: &str = "fs-dfo.moo-portfolio.v1";
/// Maximum admitted portfolio arms before preflight refusal.
pub const MAX_PORTFOLIO_ARMS: usize = 16;

/// Typed refusals from portfolio admission, stepping, and independent replay.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PortfolioError {
    /// Invalid schema, bounds, alpha, or hyperparameter contract.
    InvalidContract(&'static str),
    /// Arm count is zero or exceeds `MAX_PORTFOLIO_ARMS`, or duplicate arm IDs.
    InvalidPortfolioSize(&'static str),
    /// Evaluation, work, memory, or round budget invalid, exhausted, or overshot.
    BudgetExceeded(&'static str),
    /// Observation arrived for a prior round or prior restart epoch.
    StaleObservation {
        /// Arm identifier.
        arm_id: u32,
        /// Expected round.
        expected_round: usize,
        /// Observed round.
        observed_round: usize,
    },
    /// Outcome lay outside the bounded `[0, 1]` e-process domain.
    UnboundedObservation(&'static str),
    /// Cooperative cancellation observed cleanly at a round boundary.
    Cancelled,
    /// Underlying WFG problem or metric failure.
    ProblemError(WfgProfileError),
    /// Independent replay detected tamper, digest mismatch, or authority laundering.
    ReplayVerificationFailed(&'static str),
}

impl core::fmt::Display for PortfolioError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidContract(msg) => write!(f, "invalid portfolio contract: {msg}"),
            Self::InvalidPortfolioSize(msg) => write!(f, "invalid portfolio size: {msg}"),
            Self::BudgetExceeded(msg) => write!(f, "portfolio budget exceeded: {msg}"),
            Self::StaleObservation {
                arm_id,
                expected_round,
                observed_round,
            } => write!(
                f,
                "stale observation on arm {arm_id}: observed round {observed_round} < expected {expected_round}"
            ),
            Self::UnboundedObservation(msg) => write!(f, "unbounded observation: {msg}"),
            Self::Cancelled => f.write_str("portfolio execution cancelled"),
            Self::ProblemError(e) => write!(f, "portfolio WFG error: {e}"),
            Self::ReplayVerificationFailed(msg) => {
                write!(f, "portfolio replay verification failed: {msg}")
            }
        }
    }
}

impl std::error::Error for PortfolioError {}

impl From<WfgProfileError> for PortfolioError {
    fn from(value: WfgProfileError) -> Self {
        Self::ProblemError(value)
    }
}

/// Predictable one-sided betting e-process for bounded outcomes in `[0, 1]`,
/// testing `H_0: E[X_t] <= null_mean` against `E[X_t] > null_mean`.
///
/// Structural validity: `lambda_t` is computed strictly from past observations
/// `0..t` (predictability), so `E[wealth_t | F_{t-1}] <= wealth_{t-1}` under
/// `H_0`, guaranteeing Ville's inequality `P(exists t: E_t >= 1/alpha) <= alpha`
/// at ANY stopping time.
#[derive(Debug, Clone, PartialEq)]
pub struct AnytimeBettingEProcess {
    null_mean: f64,
    aggressiveness: f64,
    log_wealth: f64,
    observations: u64,
    sum: f64,
    sum_sq: f64,
}

impl AnytimeBettingEProcess {
    /// Construct a fresh betting e-process for `H_0: E[X] <= null_mean`.
    pub fn new(null_mean: f64, aggressiveness: f64) -> Result<Self, PortfolioError> {
        if !null_mean.is_finite() || !(0.0..1.0).contains(&null_mean) || null_mean <= 0.0 {
            return Err(PortfolioError::InvalidContract(
                "null_mean must lie strictly inside (0, 1)",
            ));
        }
        if !aggressiveness.is_finite() || aggressiveness <= 0.0 || aggressiveness >= 1.0 {
            return Err(PortfolioError::InvalidContract(
                "aggressiveness must lie strictly inside (0, 1)",
            ));
        }
        Ok(Self {
            null_mean,
            aggressiveness,
            log_wealth: 0.0,
            observations: 0,
            sum: 0.0,
            sum_sq: 0.0,
        })
    }

    fn predictable_lambda(&self) -> f64 {
        let n = self.observations as f64;
        let mu = (self.sum + self.null_mean) / (n + 1.0);
        let var = ((self.sum_sq + self.null_mean * self.null_mean) / (n + 1.0) - mu * mu).max(1e-4);
        let raw = (mu - self.null_mean) / var;
        let cap = self.aggressiveness / self.null_mean.max(1.0 - self.null_mean);
        raw.clamp(0.0, cap)
    }

    /// Update the process with one bounded observation `x in [0, 1]`.
    pub fn observe(&mut self, x: f64) -> Result<f64, PortfolioError> {
        if !x.is_finite() || !(0.0..=1.0).contains(&x) {
            return Err(PortfolioError::UnboundedObservation(
                "e-process observation must lie in [0, 1]",
            ));
        }
        let lambda = self.predictable_lambda();
        let factor = lambda.mul_add(x - self.null_mean, 1.0);
        if !factor.is_finite() || factor <= 0.0 {
            return Err(PortfolioError::UnboundedObservation(
                "betting wealth factor became non-positive",
            ));
        }
        self.log_wealth += det::ln(factor);
        self.observations += 1;
        self.sum += x;
        self.sum_sq += x * x;
        Ok(self.log_wealth)
    }

    /// Current log e-value (`ln(E_t)`).
    #[must_use]
    pub const fn log_e_value(&self) -> f64 {
        self.log_wealth
    }

    /// Number of observations ingested.
    #[must_use]
    pub const fn count(&self) -> u64 {
        self.observations
    }

    /// True iff `E_t >= 1/alpha` (i.e. `log_e_value >= -ln(alpha)`).
    #[must_use]
    pub fn rejects_at(&self, alpha: f64) -> bool {
        alpha.is_finite() && alpha > 0.0 && alpha < 1.0 && self.log_wealth >= -det::ln(alpha)
    }
}

/// Restart strategy attached to a portfolio arm.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RestartPolicy {
    /// Maximum number of restarts permitted for this arm.
    pub max_restarts: usize,
    /// Number of consecutive stagnant evaluation rounds before triggering a restart.
    pub stagnation_window: usize,
    /// Minimum score improvement required to reset the stagnation counter.
    pub min_improvement: f64,
}

impl RestartPolicy {
    /// Validate restart policy bounds.
    pub fn validate(&self) -> Result<(), PortfolioError> {
        if self.stagnation_window == 0
            || !self.min_improvement.is_finite()
            || self.min_improvement < 0.0
        {
            return Err(PortfolioError::InvalidContract(
                "invalid restart policy parameters",
            ));
        }
        Ok(())
    }
}

/// Configuration of one arm inside the multiobjective optimizer portfolio.
#[derive(Debug, Clone, PartialEq)]
pub struct PortfolioArmSpec {
    /// Unique stable logical arm identifier (controls RNG keying & deterministic tie-breaks).
    pub arm_id: u32,
    /// Human-readable arm label.
    pub label: String,
    /// Optimizer algorithm (`Nsga3` or `Nsga2`).
    pub algorithm: WfgAlgorithm,
    /// Population size per round (even, >= 4).
    pub population_size: usize,
    /// Generations per round (>= 1).
    pub generations_per_round: usize,
    /// SBX crossover index.
    pub eta_c: f64,
    /// Polynomial mutation index.
    pub eta_m: f64,
    /// Das-Dennis divisions (used by NSGA-III).
    pub das_dennis_divisions: usize,
    /// Arm-specific restart policy.
    pub restart_policy: RestartPolicy,
    /// Whether this arm is supported on the current runtime.
    pub supported: bool,
}

impl PortfolioArmSpec {
    /// Exact evaluations consumed by one round of this arm.
    #[must_use]
    pub fn evals_per_round(&self) -> Option<usize> {
        self.population_size
            .checked_mul(self.generations_per_round.checked_add(1)?)
    }

    /// Validate arm hyperparameters.
    pub fn validate(&self) -> Result<(), PortfolioError> {
        if self.label.is_empty() {
            return Err(PortfolioError::InvalidContract("arm label cannot be empty"));
        }
        if self.population_size < 4 || !self.population_size.is_multiple_of(2) {
            return Err(PortfolioError::InvalidContract(
                "arm population_size must be even and >= 4",
            ));
        }
        if self.generations_per_round == 0
            || !self.eta_c.is_finite()
            || self.eta_c <= 0.0
            || !self.eta_m.is_finite()
            || self.eta_m <= 0.0
            || self.das_dennis_divisions == 0
        {
            return Err(PortfolioError::InvalidContract("invalid arm hyperparameters"));
        }
        self.restart_policy.validate()?;
        Ok(())
    }
}

/// Hard resource ceilings enforced strictly across all rounds, restarts, and resumes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PortfolioBudget {
    /// Hard total objective-evaluation ceiling.
    pub max_evaluations: usize,
    /// Hard total logical work-unit ceiling (one work unit per arm round executed).
    pub max_work_units: usize,
    /// Hard logical scratch memory ceiling in bytes.
    pub max_memory_bytes: usize,
    /// Maximum portfolio rounds (logical deadline).
    pub max_rounds: usize,
}

impl PortfolioBudget {
    /// Validate budget ceilings.
    pub fn validate(&self) -> Result<(), PortfolioError> {
        if self.max_memory_bytes == 0 {
            return Err(PortfolioError::BudgetExceeded(
                "max_memory_bytes must be positive",
            ));
        }
        Ok(())
    }
}

/// Complete preregistered multiobjective portfolio configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct MooPortfolioConfig {
    /// Schema version.
    pub schema_version: String,
    /// Root seed for logical-identity RNG derivation.
    pub root_seed: u64,
    /// Admitted arms (1..=MAX_PORTFOLIO_ARMS, unique `arm_id`).
    pub arms: Vec<PortfolioArmSpec>,
    /// Hard budget ceilings.
    pub budget: PortfolioBudget,
    /// Number of initial calibration rounds separated from evaluation rounds.
    pub calibration_rounds: usize,
    /// Preregistered familywise significance level `alpha in (0, 1)` for e-process decisions.
    pub alpha: f64,
    /// Betting aggressiveness in `(0, 1)` (default 0.5).
    pub e_aggressiveness: f64,
}

impl MooPortfolioConfig {
    /// Validate complete portfolio contract before execution.
    pub fn validate(&self) -> Result<(), PortfolioError> {
        if self.schema_version != MOO_PORTFOLIO_SCHEMA_VERSION {
            return Err(PortfolioError::InvalidContract(
                "unsupported portfolio schema version",
            ));
        }
        if self.arms.is_empty() {
            return Err(PortfolioError::InvalidPortfolioSize(
                "portfolio requires at least one arm",
            ));
        }
        if self.arms.len() > MAX_PORTFOLIO_ARMS {
            return Err(PortfolioError::InvalidPortfolioSize(
                "portfolio arm count exceeds MAX_PORTFOLIO_ARMS",
            ));
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 || self.alpha >= 1.0 {
            return Err(PortfolioError::InvalidContract(
                "alpha must lie strictly inside (0, 1)",
            ));
        }
        if !self.e_aggressiveness.is_finite()
            || self.e_aggressiveness <= 0.0
            || self.e_aggressiveness >= 1.0
        {
            return Err(PortfolioError::InvalidContract(
                "e_aggressiveness must lie strictly inside (0, 1)",
            ));
        }
        self.budget.validate()?;
        let mut seen = BTreeSet::new();
        for arm in &self.arms {
            arm.validate()?;
            if !seen.insert(arm.arm_id) {
                return Err(PortfolioError::InvalidPortfolioSize(
                    "duplicate arm_id in portfolio",
                ));
            }
        }
        let estimated_mem = self.arms.len().saturating_mul(256);
        if estimated_mem > self.budget.max_memory_bytes {
            return Err(PortfolioError::BudgetExceeded(
                "portfolio arm state exceeds max_memory_bytes",
            ));
        }
        Ok(())
    }

    /// Derive a unique deterministic seed strictly from logical identity
    /// `(root_seed, arm_id, restart_index, round_index)`.
    #[must_use]
    pub fn derive_logical_seed(
        root_seed: u64,
        arm_id: u32,
        restart_index: usize,
        round_index: usize,
    ) -> u64 {
        let mut h = Blake3Hasher::new();
        h.update(b"fs-dfo/moo-portfolio/logical-seed/v1");
        h.update(&root_seed.to_le_bytes());
        h.update(&arm_id.to_le_bytes());
        h.update(&(restart_index as u64).to_le_bytes());
        h.update(&(round_index as u64).to_le_bytes());
        let bytes = h.finalize();
        u64::from_le_bytes([
            bytes.as_bytes()[0],
            bytes.as_bytes()[1],
            bytes.as_bytes()[2],
            bytes.as_bytes()[3],
            bytes.as_bytes()[4],
            bytes.as_bytes()[5],
            bytes.as_bytes()[6],
            bytes.as_bytes()[7],
        ])
    }

    /// Canonical BLAKE3 identity of the preregistered portfolio contract.
    #[must_use]
    pub fn config_digest(&self) -> [u8; 32] {
        let mut h = Blake3Hasher::new();
        h.update(b"fs-dfo/moo-portfolio/config/v1");
        h.update(self.schema_version.as_bytes());
        h.update(&[0xff]);
        h.update(&self.root_seed.to_le_bytes());
        h.update(&(self.budget.max_evaluations as u64).to_le_bytes());
        h.update(&(self.budget.max_work_units as u64).to_le_bytes());
        h.update(&(self.budget.max_memory_bytes as u64).to_le_bytes());
        h.update(&(self.budget.max_rounds as u64).to_le_bytes());
        h.update(&(self.calibration_rounds as u64).to_le_bytes());
        h.update(&self.alpha.to_bits().to_le_bytes());
        h.update(&self.e_aggressiveness.to_bits().to_le_bytes());
        h.update(&(self.arms.len() as u64).to_le_bytes());
        for arm in &self.arms {
            h.update(&arm.arm_id.to_le_bytes());
            h.update(arm.label.as_bytes());
            h.update(&[0]);
            h.update(arm.algorithm.as_str().as_bytes());
            h.update(&[0]);
            h.update(&(arm.population_size as u64).to_le_bytes());
            h.update(&(arm.generations_per_round as u64).to_le_bytes());
            h.update(&arm.eta_c.to_bits().to_le_bytes());
            h.update(&arm.eta_m.to_bits().to_le_bytes());
            h.update(&(arm.das_dennis_divisions as u64).to_le_bytes());
            h.update(&(arm.restart_policy.max_restarts as u64).to_le_bytes());
            h.update(&(arm.restart_policy.stagnation_window as u64).to_le_bytes());
            h.update(&arm.restart_policy.min_improvement.to_bits().to_le_bytes());
            h.update(&[u8::from(arm.supported)]);
        }
        *h.finalize().as_bytes()
    }
}

/// Lifecycle state of an arm retained in the portfolio receipt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArmStatus {
    /// Actively eligible for allocation.
    Active,
    /// Eliminated by an anytime-valid pairwise e-process crossing `1/alpha_pair`.
    EliminatedByEProcess,
    /// Stopped because remaining budget cannot fund another full round.
    BudgetExhausted,
    /// Stopped after an evaluation fault; candidate retained for audit.
    Faulted,
    /// Stopped due to cooperative cancellation.
    Cancelled,
    /// Declared unsupported at admission; receives zero evaluations.
    Unsupported,
}

/// Retained per-arm execution state (cloneable for exact pause/resume/fork).
#[derive(Debug, Clone, PartialEq)]
pub struct ArmRuntimeState {
    /// Immutable arm configuration.
    pub spec: PortfolioArmSpec,
    /// Current lifecycle state.
    pub status: ArmStatus,
    /// Completed evaluation rounds (post-calibration).
    pub eval_rounds_completed: usize,
    /// Completed calibration rounds.
    pub calibration_rounds_completed: usize,
    /// Number of restarts triggered.
    pub restart_count: usize,
    /// Consecutive non-improving evaluation rounds in current restart epoch.
    pub stagnant_rounds: usize,
    /// Exact objective evaluations charged to this arm.
    pub evaluations_used: usize,
    /// Exact work units charged to this arm.
    pub work_units_used: usize,
    /// Best bounded quality score in `[0, 1]` observed during evaluation rounds (higher is better).
    pub best_eval_score: Option<f64>,
    /// Last bounded quality score in `[0, 1]` observed during evaluation rounds.
    pub last_eval_score: Option<f64>,
    /// All bounded evaluation-phase scores retained for independent e-process replay.
    pub eval_scores: Vec<f64>,
    /// All bounded calibration-phase scores (kept strictly separate from evaluation).
    pub calibration_scores: Vec<f64>,
}

/// One observation fed to a portfolio round (supports delayed/faulted/synthetic or live WFG runs).
#[derive(Debug, Clone, PartialEq)]
pub struct RoundObservation {
    /// Logical arm identifier.
    pub arm_id: u32,
    /// Logical round index (must match current portfolio round; older rounds are refused as stale).
    pub round_index: usize,
    /// Logical restart epoch of the arm.
    pub restart_index: usize,
    /// Evaluations actually spent to obtain this observation.
    pub evaluations_spent: usize,
    /// Bounded quality score in `[0, 1]` (higher is better; e.g. `1 / (1 + normalized_igd_plus)`),
    /// or `None` if the evaluation faulted.
    pub bounded_score: Option<f64>,
}

/// One logged portfolio decision event (eliminations, restarts, calibration vs evaluation rounds).
#[derive(Debug, Clone, PartialEq)]
pub struct PortfolioDecisionEvent {
    /// Round index when this event occurred.
    pub round_index: usize,
    /// Whether this round was calibration (never promotes authority) or evaluation.
    pub is_calibration: bool,
    /// Arm identifier.
    pub arm_id: u32,
    /// Restart epoch during this round.
    pub restart_index: usize,
    /// Logical seed derived for this `(arm_id, restart_index, round_index)`.
    pub logical_seed: u64,
    /// Evaluations charged in this event.
    pub evals_charged: usize,
    /// Bounded score recorded (if non-faulted).
    pub score: Option<f64>,
    /// Action taken after observing this round.
    pub action: String,
}

/// Honest authority state of the portfolio decision.
#[derive(Debug, Clone, PartialEq)]
pub enum PortfolioAuthority {
    /// At least one arm beat every rival with anytime-valid e-process `log_e >= -ln(alpha_pair)`.
    AnytimeValidWinner {
        /// Winning arm identifier.
        winner_arm_id: u32,
        /// Minimum pairwise log e-value against all eliminated rivals.
        min_log_e_value: f64,
        /// Per-pair Bonferroni-adjusted significance level used for Ville's bound.
        pair_alpha: f64,
    },
    /// Evaluation rounds completed honestly without crossing the anytime-valid threshold.
    NoClaimInsufficientEvidence {
        /// Deterministically tie-broken empirical leader (diagnostic only, not certified winner).
        empirical_leader_arm_id: u32,
        /// Best evaluation score observed.
        leader_best_score: f64,
    },
    /// Zero evaluation-phase observations (e.g., calibration-only, all unsupported, or zero budget).
    NoData,
    /// Execution cancelled cleanly before completing the portfolio.
    Cancelled,
}

/// Sealed receipt emitted by [`MooPortfolioState::receipt`].
#[derive(Debug, Clone, PartialEq)]
pub struct PortfolioReceipt {
    /// Bound preregistered configuration digest.
    pub config_digest: [u8; 32],
    /// Schema version.
    pub schema_version: String,
    /// Total completed rounds.
    pub rounds_completed: usize,
    /// Total evaluations spent across all arms (including rejected/faulted/restarted).
    pub total_evaluations_used: usize,
    /// Total work units spent.
    pub total_work_units_used: usize,
    /// All arms retained (active, eliminated, faulted, cancelled, unsupported).
    pub arms: Vec<ArmRuntimeState>,
    /// Retained decision log.
    pub decision_log: Vec<PortfolioDecisionEvent>,
    /// Honest authority disposition.
    pub authority: PortfolioAuthority,
    /// Canonical BLAKE3 digest of the receipt.
    pub receipt_digest: [u8; 32],
}

/// Resumable, clone-forkable exact-budget multiobjective portfolio engine.
#[derive(Debug, Clone, PartialEq)]
pub struct MooPortfolioState {
    config: MooPortfolioConfig,
    config_digest: [u8; 32],
    current_round: usize,
    total_evaluations_used: usize,
    total_work_units_used: usize,
    arms: BTreeMap<u32, ArmRuntimeState>,
    /// Pairwise betting e-processes keyed by `(challenger_arm_id, rival_arm_id)` testing
    /// `H_0: E[(score_challenger - score_rival + 1)/2] <= 0.5`.
    pairwise_e: BTreeMap<(u32, u32), AnytimeBettingEProcess>,
    decision_log: Vec<PortfolioDecisionEvent>,
    cancelled: bool,
}

impl MooPortfolioState {
    /// Admit a preregistered portfolio configuration and initialize deterministic state.
    pub fn new(config: MooPortfolioConfig) -> Result<Self, PortfolioError> {
        config.validate()?;
        let config_digest = config.config_digest();
        let mut arms = BTreeMap::new();
        for spec in &config.arms {
            let status = if spec.supported {
                ArmStatus::Active
            } else {
                ArmStatus::Unsupported
            };
            arms.insert(
                spec.arm_id,
                ArmRuntimeState {
                    spec: spec.clone(),
                    status,
                    eval_rounds_completed: 0,
                    calibration_rounds_completed: 0,
                    restart_count: 0,
                    stagnant_rounds: 0,
                    evaluations_used: 0,
                    work_units_used: 0,
                    best_eval_score: None,
                    last_eval_score: None,
                    eval_scores: Vec::new(),
                    calibration_scores: Vec::new(),
                },
            );
        }
        let mut pairwise_e = BTreeMap::new();
        for a in &config.arms {
            for b in &config.arms {
                if a.arm_id != b.arm_id && a.supported && b.supported {
                    pairwise_e.insert(
                        (a.arm_id, b.arm_id),
                        AnytimeBettingEProcess::new(0.5, config.e_aggressiveness)?,
                    );
                }
            }
        }
        Ok(Self {
            config,
            config_digest,
            current_round: 0,
            total_evaluations_used: 0,
            total_work_units_used: 0,
            arms,
            pairwise_e,
            decision_log: Vec::new(),
            cancelled: false,
        })
    }

    /// Current logical round index.
    #[must_use]
    pub const fn current_round(&self) -> usize {
        self.current_round
    }

    /// Cumulative objective evaluations spent (never refunded across resume/fork).
    #[must_use]
    pub const fn total_evaluations_used(&self) -> usize {
        self.total_evaluations_used
    }

    /// Cumulative work units spent.
    #[must_use]
    pub const fn total_work_units_used(&self) -> usize {
        self.total_work_units_used
    }

    /// Active arm IDs in deterministic ascending `arm_id` order.
    #[must_use]
    pub fn active_arm_ids(&self) -> Vec<u32> {
        self.arms
            .values()
            .filter(|a| a.status == ArmStatus::Active)
            .map(|a| a.spec.arm_id)
            .collect()
    }

    /// Plan the next round's eligible arms that strictly fit within remaining budgets,
    /// returning `(arm_id, restart_index, logical_seed, evals_needed)` in deterministic order.
    /// Pure/side-effect-free: repeated queries never mutate portfolio state or receipt digests.
    pub fn plan_next_round(&self) -> Result<Vec<(u32, usize, u64, usize)>, PortfolioError> {
        if self.cancelled {
            return Err(PortfolioError::Cancelled);
        }
        if self.current_round >= self.config.budget.max_rounds {
            return Ok(Vec::new());
        }
        let mut planned = Vec::new();
        let mut rem_evals = self
            .config
            .budget
            .max_evaluations
            .saturating_sub(self.total_evaluations_used);
        let mut rem_work = self
            .config
            .budget
            .max_work_units
            .saturating_sub(self.total_work_units_used);

        for arm in self.arms.values() {
            if arm.status != ArmStatus::Active {
                continue;
            }
            let needed = arm
                .spec
                .evals_per_round()
                .ok_or(PortfolioError::BudgetExceeded("arm evals_per_round overflow"))?;
            if needed <= rem_evals && rem_work >= 1 {
                rem_evals -= needed;
                rem_work -= 1;
                let seed = MooPortfolioConfig::derive_logical_seed(
                    self.config.root_seed,
                    arm.spec.arm_id,
                    arm.restart_count,
                    self.current_round,
                );
                planned.push((arm.spec.arm_id, arm.restart_count, seed, needed));
            }
        }
        Ok(planned)
    }

    /// Ingest one complete round's observations, enforce exact budgets and stale
    /// observation checks, update restarts, and apply preregistered pairwise
    /// e-process eliminations strictly on post-calibration evaluation rounds.
    pub fn ingest_round(
        &mut self,
        cx: &Cx<'_>,
        observations: &[RoundObservation],
    ) -> Result<(), PortfolioError> {
        if cx.checkpoint().is_err() {
            self.cancelled = true;
            for arm in self.arms.values_mut() {
                if arm.status == ArmStatus::Active {
                    arm.status = ArmStatus::Cancelled;
                }
            }
            return Err(PortfolioError::Cancelled);
        }
        if self.current_round >= self.config.budget.max_rounds {
            return Err(PortfolioError::BudgetExceeded(
                "portfolio max_rounds reached",
            ));
        }

        // Validate every observation BEFORE mutating state (atomic round admission).
        let mut seen_arms = BTreeSet::new();
        let mut round_evals = 0usize;
        let mut round_work = 0usize;
        for obs in observations {
            if !seen_arms.insert(obs.arm_id) {
                return Err(PortfolioError::InvalidContract(
                    "duplicate arm observation in one round",
                ));
            }
            let arm = self.arms.get(&obs.arm_id).ok_or(
                PortfolioError::InvalidContract("observation references unknown arm_id"),
            )?;
            if arm.status != ArmStatus::Active {
                return Err(PortfolioError::InvalidContract(
                    "observation targets non-active arm",
                ));
            }
            if obs.round_index != self.current_round || obs.restart_index != arm.restart_count {
                return Err(PortfolioError::StaleObservation {
                    arm_id: obs.arm_id,
                    expected_round: self.current_round,
                    observed_round: obs.round_index,
                });
            }
            if let Some(score) = obs.bounded_score {
                if !score.is_finite() || !(0.0..=1.0).contains(&score) {
                    return Err(PortfolioError::UnboundedObservation(
                        "round observation score must lie in [0, 1]",
                    ));
                }
            }
            round_evals = round_evals
                .checked_add(obs.evaluations_spent)
                .ok_or(PortfolioError::BudgetExceeded("evaluation count overflow"))?;
            round_work += 1;
        }
        if self.total_evaluations_used.saturating_add(round_evals)
            > self.config.budget.max_evaluations
        {
            return Err(PortfolioError::BudgetExceeded(
                "round observations exceed max_evaluations",
            ));
        }
        if self.total_work_units_used.saturating_add(round_work)
            > self.config.budget.max_work_units
        {
            return Err(PortfolioError::BudgetExceeded(
                "round observations exceed max_work_units",
            ));
        }

        let is_calibration = self.current_round < self.config.calibration_rounds;
        let mut round_scores: BTreeMap<u32, f64> = BTreeMap::new();

        // Apply observations in deterministic arm_id order.
        let mut ordered = observations.to_vec();
        ordered.sort_by_key(|o| o.arm_id);
        for obs in &ordered {
            let arm = self
                .arms
                .get_mut(&obs.arm_id)
                .ok_or(PortfolioError::InvalidContract("missing arm"))?;
            let logical_seed = MooPortfolioConfig::derive_logical_seed(
                self.config.root_seed,
                obs.arm_id,
                obs.restart_index,
                obs.round_index,
            );
            arm.evaluations_used += obs.evaluations_spent;
            arm.work_units_used += 1;
            self.total_evaluations_used += obs.evaluations_spent;
            self.total_work_units_used += 1;

            let mut action = if is_calibration {
                "calibration_recorded".to_string()
            } else {
                "evaluation_recorded".to_string()
            };

            match obs.bounded_score {
                None => {
                    arm.status = ArmStatus::Faulted;
                    action = "arm_faulted_retained".to_string();
                }
                Some(score) => {
                    if is_calibration {
                        arm.calibration_rounds_completed += 1;
                        arm.calibration_scores.push(score);
                    } else {
                        arm.eval_rounds_completed += 1;
                        arm.eval_scores.push(score);
                        arm.last_eval_score = Some(score);
                        let improved = match arm.best_eval_score {
                            None => true,
                            Some(prev) => score > prev + arm.spec.restart_policy.min_improvement,
                        };
                        if improved {
                            arm.best_eval_score = Some(score);
                            arm.stagnant_rounds = 0;
                        } else {
                            arm.stagnant_rounds += 1;
                            if arm.stagnant_rounds >= arm.spec.restart_policy.stagnation_window
                                && arm.restart_count < arm.spec.restart_policy.max_restarts
                            {
                                arm.restart_count += 1;
                                arm.stagnant_rounds = 0;
                                action = format!("adaptive_restart_epoch_{}", arm.restart_count);
                            }
                        }
                        round_scores.insert(obs.arm_id, score);
                    }
                }
            }

            self.decision_log.push(PortfolioDecisionEvent {
                round_index: self.current_round,
                is_calibration,
                arm_id: obs.arm_id,
                restart_index: obs.restart_index,
                logical_seed,
                evals_charged: obs.evaluations_spent,
                score: obs.bounded_score,
                action,
            });
        }

        // Pairwise anytime-valid e-process updates ONLY on post-calibration evaluation rounds!
        if !is_calibration && round_scores.len() >= 2 {
            let supported_count = self
                .config
                .arms
                .iter()
                .filter(|a| a.supported)
                .count();
            let total_ordered_pairs = supported_count.saturating_mul(supported_count.saturating_sub(1));
            let pair_alpha = self.config.alpha / (total_ordered_pairs.max(1) as f64);

            let mut to_eliminate: BTreeSet<u32> = BTreeSet::new();
            let ids: Vec<u32> = round_scores.keys().copied().collect();
            for &a in &ids {
                for &b in &ids {
                    if a == b {
                        continue;
                    }
                    let sa = round_scores[&a];
                    let sb = round_scores[&b];
                    // Bounded paired comparison outcome in [0, 1] with null mean 0.5.
                    let x = (0.5 * (sa - sb + 1.0)).clamp(0.0, 1.0);
                    if let Some(proc) = self.pairwise_e.get_mut(&(a, b)) {
                        proc.observe(x)?;
                        if proc.rejects_at(pair_alpha) {
                            to_eliminate.insert(b);
                        }
                    }
                }
            }
            // Deterministic elimination: never eliminate ALL active arms simultaneously.
            let active_now: Vec<u32> = self.active_arm_ids();
            if to_eliminate.len() < active_now.len() {
                for elim_id in to_eliminate {
                    if let Some(arm) = self.arms.get_mut(&elim_id) {
                        if arm.status == ArmStatus::Active {
                            arm.status = ArmStatus::EliminatedByEProcess;
                            self.decision_log.push(PortfolioDecisionEvent {
                                round_index: self.current_round,
                                is_calibration: false,
                                arm_id: elim_id,
                                restart_index: arm.restart_count,
                                logical_seed: 0,
                                evals_charged: 0,
                                score: arm.last_eval_score,
                                action: "eliminated_by_e_process".to_string(),
                            });
                        }
                    }
                }
            }
        }

        self.current_round += 1;
        // Deterministically transition active arms that can no longer fit in remaining budget.
        let mut rem_evals = self
            .config
            .budget
            .max_evaluations
            .saturating_sub(self.total_evaluations_used);
        let mut rem_work = self
            .config
            .budget
            .max_work_units
            .saturating_sub(self.total_work_units_used);
        for arm in self.arms.values_mut() {
            if arm.status != ArmStatus::Active {
                continue;
            }
            let needed = arm.spec.evals_per_round().unwrap_or(usize::MAX);
            if needed <= rem_evals && rem_work >= 1 {
                rem_evals -= needed;
                rem_work -= 1;
            } else {
                arm.status = ArmStatus::BudgetExhausted;
            }
        }
        Ok(())
    }

    /// Execute live WFG optimization rounds until budget exhaustion, cancellation,
    /// or single surviving certified arm.
    pub fn run_live_wfg(
        &mut self,
        spec: &WfgFamilyProblemSpec,
        cx: &Cx<'_>,
    ) -> Result<PortfolioReceipt, PortfolioError> {
        let problem = spec.instantiate()?;
        let rf = generate_reference_front(spec, if spec.objectives == 2 { 32 } else { 8 })?;
        let scales = spec.objective_scales();
        let dim = spec.dimension();

        while self.current_round < self.config.budget.max_rounds {
            if cx.checkpoint().is_err() {
                self.cancelled = true;
                for arm in self.arms.values_mut() {
                    if arm.status == ArmStatus::Active {
                        arm.status = ArmStatus::Cancelled;
                    }
                }
                return Err(PortfolioError::Cancelled);
            }
            let planned = self.plan_next_round()?;
            if planned.is_empty() {
                break;
            }
            let mut obs = Vec::with_capacity(planned.len());
            for (arm_id, restart_index, seed, expected_evals) in planned {
                let arm_spec = self.arms[&arm_id].spec.clone();
                let params = NsgaParams {
                    pop: arm_spec.population_size,
                    generations: arm_spec.generations_per_round,
                    eta_c: arm_spec.eta_c,
                    eta_m: arm_spec.eta_m,
                    p_mut: 1.0 / dim as f64,
                    seed,
                };
                let mut count = 0usize;
                let mut eval_fn = |x: &[f64]| -> Vec<f64> {
                    count += 1;
                    match problem.evaluate_normalized(x) {
                        Ok(ev) => ev.into_objectives(),
                        Err(_) => vec![f64::NAN; spec.objectives],
                    }
                };
                let raw_front = match arm_spec.algorithm {
                    WfgAlgorithm::Nsga3 => {
                        let dirs = das_dennis(spec.objectives, arm_spec.das_dennis_divisions);
                        nsga3(&mut eval_fn, dim, (0.0, 1.0), &dirs, &params)
                    }
                    WfgAlgorithm::Nsga2 => nsga2(&mut eval_fn, dim, (0.0, 1.0), &params),
                };
                if count != expected_evals {
                    return Err(PortfolioError::BudgetExceeded(
                        "live arm evaluation count disagreed with planned budget",
                    ));
                }
                let pts: Vec<Vec<f64>> = raw_front.iter().map(|i| i.f.clone()).collect();
                let nd = independent_nondominated_dedup(&pts, 1e-12)?;
                let igd = independent_igd_plus(&nd, &rf, Some(&scales))?;
                // Monotone bounded quality score in (0, 1]: higher is strictly better.
                let score = (1.0 / (1.0 + igd.max(0.0))).clamp(0.0, 1.0);
                obs.push(RoundObservation {
                    arm_id,
                    round_index: self.current_round,
                    restart_index,
                    evaluations_spent: count,
                    bounded_score: Some(score),
                });
            }
            self.ingest_round(cx, &obs)?;
            // Stop early if only one active arm remains and all supported rivals were eliminated by e-process.
            let active = self.active_arm_ids();
            let supported_total = self.config.arms.iter().filter(|a| a.supported).count();
            let elim_count = self
                .arms
                .values()
                .filter(|a| a.status == ArmStatus::EliminatedByEProcess)
                .count();
            if active.len() == 1 && supported_total >= 2 && elim_count == supported_total - 1 {
                break;
            }
        }
        Ok(self.receipt())
    }

    /// Build a sealed, independently replayable [`PortfolioReceipt`].
    #[must_use]
    pub fn receipt(&self) -> PortfolioReceipt {
        let authority = self.determine_authority();
        let arms: Vec<ArmRuntimeState> = self.arms.values().cloned().collect();
        let mut rec = PortfolioReceipt {
            config_digest: self.config_digest,
            schema_version: self.config.schema_version.clone(),
            rounds_completed: self.current_round,
            total_evaluations_used: self.total_evaluations_used,
            total_work_units_used: self.total_work_units_used,
            arms,
            decision_log: self.decision_log.clone(),
            authority,
            receipt_digest: [0u8; 32],
        };
        rec.receipt_digest = compute_portfolio_receipt_digest(&rec);
        rec
    }

    fn determine_authority(&self) -> PortfolioAuthority {
        if self.cancelled {
            return PortfolioAuthority::Cancelled;
        }
        let evaluated_arms: Vec<&ArmRuntimeState> = self
            .arms
            .values()
            .filter(|a| !a.eval_scores.is_empty())
            .collect();
        if evaluated_arms.is_empty() {
            return PortfolioAuthority::NoData;
        }

        let supported: Vec<u32> = self
            .config
            .arms
            .iter()
            .filter(|a| a.supported)
            .map(|a| a.arm_id)
            .collect();
        let total_pairs = supported.len().saturating_mul(supported.len().saturating_sub(1));
        let pair_alpha = self.config.alpha / (total_pairs.max(1) as f64);

        // Check if a unique surviving arm beat every supported rival via e-process >= 1/pair_alpha.
        let survivors: Vec<u32> = self
            .arms
            .values()
            .filter(|a| a.status == ArmStatus::Active || a.status == ArmStatus::BudgetExhausted)
            .filter(|a| !a.eval_scores.is_empty())
            .map(|a| a.spec.arm_id)
            .collect();
        if survivors.len() == 1 && supported.len() >= 2 {
            let winner = survivors[0];
            let mut min_log_e = f64::INFINITY;
            let mut all_beaten = true;
            for &rival in &supported {
                if rival == winner {
                    continue;
                }
                if let Some(proc) = self.pairwise_e.get(&(winner, rival)) {
                    if proc.rejects_at(pair_alpha) {
                        min_log_e = min_log_e.min(proc.log_e_value());
                    } else {
                        all_beaten = false;
                        break;
                    }
                } else {
                    all_beaten = false;
                    break;
                }
            }
            if all_beaten && min_log_e.is_finite() {
                return PortfolioAuthority::AnytimeValidWinner {
                    winner_arm_id: winner,
                    min_log_e_value: min_log_e,
                    pair_alpha,
                };
            }
        }

        // Deterministic tie-breaking on empirical leader: highest best_eval_score, then lowest arm_id.
        let mut best: Option<(f64, u32)> = None;
        for arm in evaluated_arms {
            let score = arm.best_eval_score.unwrap_or(0.0);
            let better = match best {
                None => true,
                Some((bs, bid)) => {
                    match score.total_cmp(&bs) {
                        core::cmp::Ordering::Greater => true,
                        core::cmp::Ordering::Equal => arm.spec.arm_id < bid,
                        core::cmp::Ordering::Less => false,
                    }
                }
            };
            if better {
                best = Some((score, arm.spec.arm_id));
            }
        }
        match best {
            Some((leader_best_score, empirical_leader_arm_id)) => {
                PortfolioAuthority::NoClaimInsufficientEvidence {
                    empirical_leader_arm_id,
                    leader_best_score,
                }
            }
            None => PortfolioAuthority::NoData,
        }
    }
}

/// Compute the canonical BLAKE3 digest of a [`PortfolioReceipt`].
#[must_use]
pub fn compute_portfolio_receipt_digest(receipt: &PortfolioReceipt) -> [u8; 32] {
    let mut h = Blake3Hasher::new();
    h.update(b"fs-dfo/moo-portfolio/receipt/v1");
    h.update(&receipt.config_digest);
    h.update(receipt.schema_version.as_bytes());
    h.update(&[0xff]);
    h.update(&(receipt.rounds_completed as u64).to_le_bytes());
    h.update(&(receipt.total_evaluations_used as u64).to_le_bytes());
    h.update(&(receipt.total_work_units_used as u64).to_le_bytes());
    h.update(&(receipt.arms.len() as u64).to_le_bytes());
    for arm in &receipt.arms {
        h.update(&arm.spec.arm_id.to_le_bytes());
        h.update(&[arm.status as u8]);
        h.update(&(arm.eval_rounds_completed as u64).to_le_bytes());
        h.update(&(arm.calibration_rounds_completed as u64).to_le_bytes());
        h.update(&(arm.restart_count as u64).to_le_bytes());
        h.update(&(arm.evaluations_used as u64).to_le_bytes());
        h.update(&(arm.work_units_used as u64).to_le_bytes());
        h.update(&(arm.eval_scores.len() as u64).to_le_bytes());
        for &s in &arm.eval_scores {
            h.update(&s.to_bits().to_le_bytes());
        }
        h.update(&(arm.calibration_scores.len() as u64).to_le_bytes());
        for &s in &arm.calibration_scores {
            h.update(&s.to_bits().to_le_bytes());
        }
    }
    h.update(&(receipt.decision_log.len() as u64).to_le_bytes());
    for ev in &receipt.decision_log {
        h.update(&(ev.round_index as u64).to_le_bytes());
        h.update(&[u8::from(ev.is_calibration)]);
        h.update(&ev.arm_id.to_le_bytes());
        h.update(&(ev.restart_index as u64).to_le_bytes());
        h.update(&ev.logical_seed.to_le_bytes());
        h.update(&(ev.evals_charged as u64).to_le_bytes());
        match ev.score {
            Some(v) => {
                h.update(&[1]);
                h.update(&v.to_bits().to_le_bytes());
            }
            None => h.update(&[0]),
        }
        h.update(ev.action.as_bytes());
        h.update(&[0]);
    }
    match &receipt.authority {
        PortfolioAuthority::AnytimeValidWinner {
            winner_arm_id,
            min_log_e_value,
            pair_alpha,
        } => {
            h.update(&[1]);
            h.update(&winner_arm_id.to_le_bytes());
            h.update(&min_log_e_value.to_bits().to_le_bytes());
            h.update(&pair_alpha.to_bits().to_le_bytes());
        }
        PortfolioAuthority::NoClaimInsufficientEvidence {
            empirical_leader_arm_id,
            leader_best_score,
        } => {
            h.update(&[2]);
            h.update(&empirical_leader_arm_id.to_le_bytes());
            h.update(&leader_best_score.to_bits().to_le_bytes());
        }
        PortfolioAuthority::NoData => h.update(&[3]),
        PortfolioAuthority::Cancelled => h.update(&[4]),
    }
    *h.finalize().as_bytes()
}

/// Independently replay and audit a [`PortfolioReceipt`] against its preregistered
/// [`MooPortfolioConfig`]: checks digest, exact budget conservation, logical seed
/// derivation, calibration/evaluation separation, pairwise e-process wealth
/// reconstruction, deterministic tie-breaking, and honest authority claims.
pub fn verify_portfolio_receipt(
    config: &MooPortfolioConfig,
    receipt: &PortfolioReceipt,
) -> Result<(), PortfolioError> {
    config.validate()?;
    if receipt.schema_version != MOO_PORTFOLIO_SCHEMA_VERSION {
        return Err(PortfolioError::ReplayVerificationFailed(
            "schema version mismatch",
        ));
    }
    if receipt.config_digest != config.config_digest() {
        return Err(PortfolioError::ReplayVerificationFailed(
            "config_digest disagrees with preregistered portfolio",
        ));
    }
    if compute_portfolio_receipt_digest(receipt) != receipt.receipt_digest {
        return Err(PortfolioError::ReplayVerificationFailed(
            "receipt_digest mismatch (tampered receipt)",
        ));
    }
    if receipt.arms.len() != config.arms.len() {
        return Err(PortfolioError::ReplayVerificationFailed(
            "retained arms list dropped or added candidates",
        ));
    }

    // Exact budget conservation across all retained arms (including eliminated/faulted).
    let sum_evals: usize = receipt.arms.iter().map(|a| a.evaluations_used).sum();
    let sum_work: usize = receipt.arms.iter().map(|a| a.work_units_used).sum();
    if sum_evals != receipt.total_evaluations_used || sum_work != receipt.total_work_units_used {
        return Err(PortfolioError::ReplayVerificationFailed(
            "arm budget sum disagrees with total receipt counters",
        ));
    }
    if receipt.total_evaluations_used > config.budget.max_evaluations
        || receipt.total_work_units_used > config.budget.max_work_units
        || receipt.rounds_completed > config.budget.max_rounds
    {
        return Err(PortfolioError::BudgetExceeded(
            "receipt counters exceed preregistered portfolio budget",
        ));
    }

    // Verify logical seed keying and calibration/evaluation separation on every log event.
    for ev in &receipt.decision_log {
        if ev.evals_charged > 0 {
            let expected_seed = MooPortfolioConfig::derive_logical_seed(
                config.root_seed,
                ev.arm_id,
                ev.restart_index,
                ev.round_index,
            );
            if ev.logical_seed != expected_seed {
                return Err(PortfolioError::ReplayVerificationFailed(
                    "logical seed disagrees with (root_seed, arm_id, restart, round)",
                ));
            }
        }
        let expected_cal = ev.round_index < config.calibration_rounds;
        if ev.is_calibration != expected_cal {
            return Err(PortfolioError::ReplayVerificationFailed(
                "calibration/evaluation boundary violated in decision log",
            ));
        }
    }

    // Reconstruct pairwise e-processes purely from retained evaluation-phase scores.
    let mut by_id: BTreeMap<u32, &ArmRuntimeState> = BTreeMap::new();
    for arm in &receipt.arms {
        by_id.insert(arm.spec.arm_id, arm);
    }

    match &receipt.authority {
        PortfolioAuthority::AnytimeValidWinner {
            winner_arm_id,
            min_log_e_value,
            pair_alpha,
        } => {
            let supported: Vec<u32> = config
                .arms
                .iter()
                .filter(|a| a.supported)
                .map(|a| a.arm_id)
                .collect();
            if supported.len() < 2 {
                return Err(PortfolioError::ReplayVerificationFailed(
                    "AnytimeValidWinner requires at least 2 supported arms",
                ));
            }
            let expected_pair_alpha =
                config.alpha / ((supported.len() * (supported.len() - 1)) as f64);
            if (pair_alpha - expected_pair_alpha).abs() > 1e-15 {
                return Err(PortfolioError::ReplayVerificationFailed(
                    "pair_alpha disagrees with Bonferroni-adjusted portfolio alpha",
                ));
            }
            let winner = by_id.get(winner_arm_id).ok_or(
                PortfolioError::ReplayVerificationFailed("winner arm missing from receipt"),
            )?;
            if winner.eval_scores.is_empty() {
                return Err(PortfolioError::ReplayVerificationFailed(
                    "cannot certify winner with zero evaluation-phase observations",
                ));
            }
            // Group evaluation-phase non-faulted scores by round_index for exact paired replay.
            let mut by_round: BTreeMap<usize, BTreeMap<u32, f64>> = BTreeMap::new();
            for ev in &receipt.decision_log {
                if !ev.is_calibration && ev.action != "eliminated_by_e_process" {
                    if let Some(score) = ev.score {
                        by_round.entry(ev.round_index).or_default().insert(ev.arm_id, score);
                    }
                }
            }
            let mut recomputed_min = f64::INFINITY;
            for &rival_id in &supported {
                if rival_id == *winner_arm_id {
                    continue;
                }
                if !by_id.contains_key(&rival_id) {
                    return Err(PortfolioError::ReplayVerificationFailed("rival arm missing"));
                }
                let mut eproc = AnytimeBettingEProcess::new(0.5, config.e_aggressiveness)?;
                for round_map in by_round.values() {
                    if let (Some(&sw), Some(&sr)) = (round_map.get(winner_arm_id), round_map.get(&rival_id)) {
                        let x = (0.5 * (sw - sr + 1.0)).clamp(0.0, 1.0);
                        eproc.observe(x)?;
                    }
                }
                if !eproc.rejects_at(expected_pair_alpha) {
                    return Err(PortfolioError::ReplayVerificationFailed(
                        "claimed AnytimeValidWinner did not cross 1/pair_alpha against rival",
                    ));
                }
                recomputed_min = recomputed_min.min(eproc.log_e_value());
            }
            if (recomputed_min - min_log_e_value).abs() > 1e-9 {
                return Err(PortfolioError::ReplayVerificationFailed(
                    "claimed min_log_e_value disagrees with replayed e-process",
                ));
            }
        }
        PortfolioAuthority::NoClaimInsufficientEvidence {
            empirical_leader_arm_id,
            leader_best_score,
        } => {
            let mut best: Option<(f64, u32)> = None;
            for arm in &receipt.arms {
                if arm.eval_scores.is_empty() {
                    continue;
                }
                let s = arm
                    .eval_scores
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);
                let better = match best {
                    None => true,
                    Some((bs, bid)) => match s.total_cmp(&bs) {
                        core::cmp::Ordering::Greater => true,
                        core::cmp::Ordering::Equal => arm.spec.arm_id < bid,
                        core::cmp::Ordering::Less => false,
                    },
                };
                if better {
                    best = Some((s, arm.spec.arm_id));
                }
            }
            match best {
                Some((exp_s, exp_id))
                    if exp_id == *empirical_leader_arm_id
                        && (exp_s - leader_best_score).abs() <= 1e-12 => {}
                _ => {
                    return Err(PortfolioError::ReplayVerificationFailed(
                        "empirical leader or tie-break disagrees with retained evaluation scores",
                    ));
                }
            }
        }
        PortfolioAuthority::NoData => {
            if receipt.arms.iter().any(|a| !a.eval_scores.is_empty()) {
                return Err(PortfolioError::ReplayVerificationFailed(
                    "NoData claimed despite non-empty evaluation observations",
                ));
            }
        }
        PortfolioAuthority::Cancelled => {
            if !receipt.arms.iter().any(|a| a.status == ArmStatus::Cancelled) {
                return Err(PortfolioError::ReplayVerificationFailed(
                    "Cancelled authority claimed without any cancelled arm state",
                ));
            }
        }
    }

    Ok(())
}
