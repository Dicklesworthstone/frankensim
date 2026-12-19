//! Stochastic UQ runner bridge executing `fs-opt` `Expr::Expectation`,
//! `Expr::Cvar`, and `Expr::Quantile` nodes via `fs-uq::tail_risk` with exact
//! reverse-mode adjoint aggregation (bead `frankensim-alien-w2-root-wbmsu.9`).
//!
//! Preserves `fs-opt`'s strict architectural separation (`fs-opt/src/eval.rs`
//! remains purely deterministic on deterministic IR sub-DAGs):
//! - Compiles the inner deterministic sub-DAG `of` ONCE with
//!   `fs_opt::reverse::ReverseProgram`.
//! - Evaluates each admitted scenario `(xi_i, p_i)` with `Cx` cancellation
//!   polling and exact `ReverseEvaluation::pullback(&[1.0], cx)` gradients.
//! - Aggregates realizations via [`crate::tail_risk::weighted_cvar_with_adjoints`]
//!   (and optional 1-Wasserstein DRO inflation via [`crate::tail_risk::wasserstein_dro_cvar`]).
//! - Combines per-scenario design gradients via exact canonical adjoint weights
//!   `grad_x = sum_i w_i * g_i` (deterministic index order `0..N`), ready to
//!   plug directly into gradient-based robust optimization (e.g. `fs_opt::eval::descend_fn`).
//! - Honestly refuses smooth gradients on `Expr::Quantile`
//!   (`GradientAvailability::NonSmoothSubgradientUnavailable`) and refuses
//!   uncolored objectives or `uq_config` tag mismatches!

use fs_evidence::Color;
use fs_exec::Cx;
use fs_opt::{Expr, NodeId, OptError, Problem, VarId};
use fs_opt::reverse::{ReverseError, ReverseLimits, ReverseProgram};
use fs_robust::weakest_color;

use crate::tail_risk::{
    TailRiskError, WassersteinDroCertificate, wasserstein_dro_cvar, weighted_cvar_with_adjoints,
    weighted_quantile,
};

/// Which stochastic operator was evaluated at the root `NodeId`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StochasticNodeMode {
    /// `Expr::Expectation { of, uq_config }`.
    Expectation,
    /// `Expr::Cvar { of, alpha, uq_config }` without Wasserstein inflation (`eps == 0`).
    Cvar,
    /// `Expr::Cvar { of, alpha, uq_config }` with 1-Wasserstein DRO worst-case dual (`eps > 0`).
    DroCvar,
    /// `Expr::Quantile { of, q, uq_config }`.
    Quantile,
}

/// Honest disposition of design gradients returned by [`StochasticOptRunner`].
#[derive(Clone, Debug, PartialEq)]
pub enum GradientAvailability {
    /// Exact reverse-mode aggregated gradient per variable in `problem.vars()`.
    Available(Vec<Vec<f64>>),
    /// `Expr::Quantile` has a jump-discontinuous step indicator and no smooth
    /// sample-path subgradient; refused honestly rather than returning zero or noise.
    NonSmoothSubgradientUnavailable(&'static str),
}

/// Explicit scenario ensemble bound to one named `uq_config` and uncertain
/// variable IDs inside an `fs-opt` [`Problem`].
#[derive(Clone, Debug, PartialEq)]
pub struct AdmittedScenarioEnsemble {
    /// Must match the `uq_config` string on the `fs-opt` stochastic node!
    pub uq_config: String,
    /// Uncertain parameter variable IDs in `problem` supplied by each scenario.
    pub uncertain_vars: Vec<VarId>,
    /// Scenario values: `scenarios[s][k]` is the value vector for `uncertain_vars[k]`.
    pub scenarios: Vec<Vec<Vec<f64>>>,
    /// Optional normalized probability weights (`None` => uniform `1/N`).
    pub weights: Option<Vec<f64>>,
    /// Declared input epistemic colors (must be non-empty per `fs-robust`).
    pub input_colors: Vec<Color>,
    /// Optional 1-Wasserstein ambiguity radius `eps >= 0` for `Expr::Cvar` DRO bounds.
    pub wasserstein_radius: f64,
    /// Lipschitz bound `L_Z >= 0` used when `wasserstein_radius > 0`.
    pub lipschitz_bound: f64,
}

/// Explicit resource and work limits for stochastic IR execution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StochasticRunnerBudget {
    /// Hard cap on admitted scenario count.
    pub max_scenarios: usize,
    /// Reverse-tape limits passed to `fs_opt::reverse::ReverseProgram::new`.
    pub reverse_limits: ReverseLimits,
}

impl Default for StochasticRunnerBudget {
    fn default() -> Self {
        Self {
            max_scenarios: 4_096,
            reverse_limits: ReverseLimits {
                max_nodes: 4_096,
                max_scalar_slots: 16_384,
            },
        }
    }
}

/// Structured refusal from [`StochasticOptRunner`].
#[derive(Clone, Debug, PartialEq)]
pub enum StochasticOptError {
    /// Root `NodeId` is not a stochastic node (`Expectation`, `Cvar`, or `Quantile`).
    NotStochasticNode(NodeId),
    /// `ensemble.uq_config` did not match the `uq_config` recorded on the IR node.
    UqConfigMismatch {
        /// Config tag on the `fs-opt` IR node.
        expected: String,
        /// Config tag on the supplied scenario ensemble.
        actual: String,
    },
    /// Invalid ensemble shape, empty scenarios, or exceeded scenario budget.
    InvalidEnsemble(&'static str),
    /// Uncolored objective/ensemble (violates `fs-robust` coloring contract).
    UncoloredObjective,
    /// Underlying `fs-opt` IR or reverse-tape refusal.
    Opt(OptError),
    /// Reverse compilation/evaluation failure (including cancellation).
    Reverse(ReverseError),
    /// Underlying `fs-uq::tail_risk` failure.
    TailRisk(TailRiskError),
    /// Cooperative cancellation observed before or between scenarios.
    Cancelled,
    /// Gradient-based descent was requested on a node without smooth subgradients (e.g. `Expr::Quantile`).
    GradientUnavailable(&'static str),
}

impl From<OptError> for StochasticOptError {
    fn from(err: OptError) -> Self {
        Self::Opt(err)
    }
}

impl From<ReverseError> for StochasticOptError {
    fn from(err: ReverseError) -> Self {
        Self::Reverse(err)
    }
}

impl From<TailRiskError> for StochasticOptError {
    fn from(err: TailRiskError) -> Self {
        Self::TailRisk(err)
    }
}

/// Complete result + provenance receipt for one stochastic IR evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct StochasticEvalReceipt {
    /// Objective value (expectation, CVaR, DRO-CVaR upper bound, or quantile).
    pub value: f64,
    /// Exact design gradients (or honest `NonSmoothSubgradientUnavailable` for quantiles).
    pub gradients: GradientAvailability,
    /// Stochastic operator mode executed.
    pub mode: StochasticNodeMode,
    /// Confidence/quantile parameter (`None` for `Expectation`).
    pub level: Option<f64>,
    /// Matched `uq_config` identifier.
    pub uq_config: String,
    /// Total scenarios evaluated.
    pub scenarios_evaluated: usize,
    /// Count of scenarios with strictly positive adjoint weight.
    pub active_tail_scenarios: usize,
    /// Attached 1-Wasserstein DRO certificate when `mode` is `Cvar` or `DroCvar`.
    pub dro_certificate: Option<WassersteinDroCertificate>,
    /// Weakest-input epistemic color across declared ensemble inputs.
    pub headline_color: Color,
}

/// Controls for projected Armijo gradient descent over stochastic `fs-opt`
/// objectives (`Expectation`, `Cvar`, or 1-Wasserstein `DroCvar`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StochasticDescentConfig {
    /// Maximum outer descent iterations (`>= 1`).
    pub max_iterations: usize,
    /// Initial step size before Armijo backtracking (`> 0`).
    pub initial_step: f64,
    /// Armijo sufficient-decrease constant `c1 in (0, 1)` (default `1e-4`).
    pub armijo_c1: f64,
    /// Step contraction factor `beta in (0, 1)` (default `0.5`).
    pub backtrack_factor: f64,
    /// Minimum admissible step size before declaring line-search stall (`> 0`).
    pub min_step: f64,
    /// Projected-gradient Euclidean norm tolerance (`>= 0`).
    pub grad_tol: f64,
}

impl Default for StochasticDescentConfig {
    fn default() -> Self {
        Self {
            max_iterations: 64,
            initial_step: 1.0,
            armijo_c1: 1.0e-4,
            backtrack_factor: 0.5,
            min_step: 1.0e-12,
            grad_tol: 1.0e-6,
        }
    }
}

/// Terminal status of [`StochasticOptRunner::minimize`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StochasticDescentTermination {
    /// Projected gradient norm fell below `grad_tol`.
    Converged,
    /// Reached `max_iterations` with valid monotonically non-increasing iterates.
    IterationLimit,
    /// Backtracking reached `min_step` without further Armijo decrease (e.g. kink
    /// at a CVaR active-set boundary).
    LineSearchMinimumStep,
}

/// Complete optimization result and provenance receipt from
/// [`StochasticOptRunner::minimize`].
#[derive(Clone, Debug, PartialEq)]
pub struct StochasticDescentReport {
    /// Final variable bindings for all `problem.vars()`.
    pub bindings: Vec<Vec<f64>>,
    /// Initial evaluation receipt at the projected starting point.
    pub initial: StochasticEvalReceipt,
    /// Final evaluation receipt at `bindings`.
    pub final_receipt: StochasticEvalReceipt,
    /// Outer descent iterations accepted.
    pub iterations: usize,
    /// Total calls to [`StochasticOptRunner::eval_and_grad`] (including line-search trials).
    pub evaluations: usize,
    /// Final projected gradient norm `||x - P(x - g)||_2` over `design_vars`.
    pub projected_grad_norm: f64,
    /// Terminal stopping reason.
    pub termination: StochasticDescentTermination,
}

/// Reusable runner that compiles the inner deterministic `fs-opt` expression
/// once and evaluates stochastic objectives + adjoint gradients across design
/// iterates without mutating `fs-opt`'s deterministic IR semantics.
pub struct StochasticOptRunner<'problem> {
    problem: &'problem Problem,
    mode: StochasticNodeMode,
    level: Option<f64>,
    uq_config: String,
    program: ReverseProgram<'problem>,
    budget: StochasticRunnerBudget,
}

impl<'problem> StochasticOptRunner<'problem> {
    /// Compile a stochastic runner for `root` (`Expr::Expectation`, `Expr::Cvar`,
    /// or `Expr::Quantile`) inside `problem`.
    pub fn compile(
        problem: &'problem Problem,
        root: NodeId,
        budget: StochasticRunnerBudget,
    ) -> Result<Self, StochasticOptError> {
        let (inner, mode, level, uq_config) = match problem.expr(root)? {
            Expr::Expectation { of, uq_config } => (
                *of,
                StochasticNodeMode::Expectation,
                None,
                uq_config.clone(),
            ),
            Expr::Cvar {
                of,
                alpha,
                uq_config,
            } => (
                *of,
                StochasticNodeMode::Cvar,
                Some(*alpha),
                uq_config.clone(),
            ),
            Expr::Quantile { of, q, uq_config } => (
                *of,
                StochasticNodeMode::Quantile,
                Some(*q),
                uq_config.clone(),
            ),
            _ => return Err(StochasticOptError::NotStochasticNode(root)),
        };

        let program = ReverseProgram::new(problem, &[inner], budget.reverse_limits)?;
        Ok(Self {
            problem,
            mode,
            level,
            uq_config,
            program,
            budget,
        })
    }

    /// Evaluate the stochastic objective and (for `Expectation`/`Cvar`/`DroCvar`)
    /// its exact reverse-mode gradient at `base_bindings` (which supplies design
    /// variable values; `ensemble.uncertain_vars` slots are overwritten per scenario).
    pub fn eval_and_grad(
        &self,
        base_bindings: &[Vec<f64>],
        ensemble: &AdmittedScenarioEnsemble,
        cx: Option<&Cx<'_>>,
    ) -> Result<StochasticEvalReceipt, StochasticOptError> {
        if let Some(cx) = cx
            && cx.checkpoint().is_err()
        {
            return Err(StochasticOptError::Cancelled);
        }
        if ensemble.uq_config != self.uq_config {
            return Err(StochasticOptError::UqConfigMismatch {
                expected: self.uq_config.clone(),
                actual: ensemble.uq_config.clone(),
            });
        }
        let n_scen = ensemble.scenarios.len();
        if n_scen == 0 || n_scen > self.budget.max_scenarios {
            return Err(StochasticOptError::InvalidEnsemble(
                "scenario count must be in 1..=max_scenarios",
            ));
        }
        let headline_color = weakest_color(&ensemble.input_colors)
            .ok_or(StochasticOptError::UncoloredObjective)?;

        let n_vars = self.problem.vars().len();
        if base_bindings.len() != n_vars {
            return Err(StochasticOptError::InvalidEnsemble(
                "base_bindings length must equal problem.vars().len()",
            ));
        }
        for &vid in &ensemble.uncertain_vars {
            if (vid.0 as usize) >= n_vars {
                return Err(StochasticOptError::InvalidEnsemble(
                    "uncertain_vars contains out-of-range VarId",
                ));
            }
        }
        for scen in &ensemble.scenarios {
            if scen.len() != ensemble.uncertain_vars.len() {
                return Err(StochasticOptError::InvalidEnsemble(
                    "scenario tuple length must equal uncertain_vars.len()",
                ));
            }
        }

        let need_grad = !matches!(self.mode, StochasticNodeMode::Quantile);
        let mut working_bindings = base_bindings.to_vec();
        let mut realizations = Vec::with_capacity(n_scen);
        let mut per_scen_grads: Vec<Vec<Vec<f64>>> = if need_grad {
            Vec::with_capacity(n_scen)
        } else {
            Vec::new()
        };

        for scen in &ensemble.scenarios {
            if let Some(cx) = cx
                && cx.checkpoint().is_err()
            {
                return Err(StochasticOptError::Cancelled);
            }
            for (&vid, val) in ensemble.uncertain_vars.iter().zip(scen) {
                working_bindings[vid.0 as usize] = val.clone();
            }
            let ev = self.program.evaluate(&working_bindings, cx)?;
            let scalar = ev.values()[0];
            if !scalar.is_finite() {
                return Err(StochasticOptError::InvalidEnsemble(
                    "scenario produced non-finite objective realization",
                ));
            }
            realizations.push(scalar);
            if need_grad {
                let pb = ev.pullback(&[1.0], cx)?;
                per_scen_grads.push(pb);
            }
        }

        let weights_slice = ensemble.weights.as_deref();

        match self.mode {
            StochasticNodeMode::Expectation => {
                let probs: Vec<f64> = match weights_slice {
                    None => vec![1.0 / (n_scen as f64); n_scen],
                    Some(w) => {
                        let sum: f64 = w.iter().sum();
                        if w.len() != n_scen
                            || w.iter().any(|&p| !p.is_finite() || p < 0.0)
                            || (sum - 1.0).abs() > 1e-9
                        {
                            return Err(StochasticOptError::TailRisk(
                                TailRiskError::InvalidProbabilityWeights,
                            ));
                        }
                        w.iter().map(|&p| p / sum).collect()
                    }
                };
                let mut value = 0.0;
                for (z, p) in realizations.iter().zip(&probs) {
                    value = p.mul_add(*z, value);
                }
                let agg_grad = combine_gradients(base_bindings, &per_scen_grads, &probs)?;
                let active = probs.iter().filter(|&&p| p > 0.0).count();
                Ok(StochasticEvalReceipt {
                    value,
                    gradients: GradientAvailability::Available(agg_grad),
                    mode: StochasticNodeMode::Expectation,
                    level: None,
                    uq_config: self.uq_config.clone(),
                    scenarios_evaluated: n_scen,
                    active_tail_scenarios: active,
                    dro_certificate: None,
                    headline_color,
                })
            }
            StochasticNodeMode::Cvar | StochasticNodeMode::DroCvar => {
                let alpha = self.level.expect("cvar has alpha");
                let (value, weights, active, dro_cert, eff_mode) = if ensemble.wasserstein_radius
                    > 0.0
                {
                    let (cert, rep) = wasserstein_dro_cvar(
                        &realizations,
                        weights_slice,
                        alpha,
                        ensemble.wasserstein_radius,
                        ensemble.lipschitz_bound,
                        &ensemble.input_colors,
                    )?;
                    (
                        cert.dro_cvar_upper_bound,
                        rep.adjoint_weights,
                        rep.active_tail_count,
                        Some(cert),
                        StochasticNodeMode::DroCvar,
                    )
                } else {
                    let rep = weighted_cvar_with_adjoints(&realizations, weights_slice, alpha)?;
                    let cert = WassersteinDroCertificate {
                        alpha,
                        empirical_var: rep.var,
                        empirical_cvar: rep.cvar,
                        wasserstein_radius: 0.0,
                        lipschitz_bound: ensemble.lipschitz_bound.max(0.0),
                        dro_cvar_upper_bound: rep.cvar,
                        sample_count: n_scen,
                        headline_color: headline_color.clone(),
                    };
                    (
                        rep.cvar,
                        rep.adjoint_weights,
                        rep.active_tail_count,
                        Some(cert),
                        StochasticNodeMode::Cvar,
                    )
                };
                let agg_grad = combine_gradients(base_bindings, &per_scen_grads, &weights)?;
                Ok(StochasticEvalReceipt {
                    value,
                    gradients: GradientAvailability::Available(agg_grad),
                    mode: eff_mode,
                    level: Some(alpha),
                    uq_config: self.uq_config.clone(),
                    scenarios_evaluated: n_scen,
                    active_tail_scenarios: active,
                    dro_certificate: dro_cert,
                    headline_color,
                })
            }
            StochasticNodeMode::Quantile => {
                let q = self.level.expect("quantile has q");
                let val = weighted_quantile(&realizations, weights_slice, q)?;
                Ok(StochasticEvalReceipt {
                    value: val,
                    gradients: GradientAvailability::NonSmoothSubgradientUnavailable(
                        "empirical quantile is piecewise-constant/non-differentiable w.r.t. sample weights; use Expr::Cvar for exact tail subgradients",
                    ),
                    mode: StochasticNodeMode::Quantile,
                    level: Some(q),
                    uq_config: self.uq_config.clone(),
                    scenarios_evaluated: n_scen,
                    active_tail_scenarios: 1,
                    dro_certificate: None,
                    headline_color,
                })
            }
        }
    }

    /// Minimize a smooth/subdifferentiable stochastic objective (`Expectation`,
    /// `Cvar`, or 1-Wasserstein `DroCvar`) over `design_vars` using projected
    /// Armijo backtracking descent powered by exact reverse-mode scenario
    /// adjoints.
    ///
    /// Optional `box_bounds` supplies `(lower, upper)` slices matching
    /// `design_vars` in length and component dimension; `None` solves
    /// unconstrained over `design_vars`. Every iterate is monotonically
    /// non-increasing in the true stochastic objective, respects `Cx`
    /// cancellation at every trial, and refuses `Expr::Quantile` honestly with
    /// [`StochasticOptError::GradientUnavailable`].
    #[allow(clippy::too_many_arguments)]
    pub fn minimize(
        &self,
        initial_bindings: &[Vec<f64>],
        design_vars: &[VarId],
        box_bounds: Option<&[(Vec<f64>, Vec<f64>)]>,
        ensemble: &AdmittedScenarioEnsemble,
        config: StochasticDescentConfig,
        cx: Option<&Cx<'_>>,
    ) -> Result<StochasticDescentReport, StochasticOptError> {
        if config.max_iterations == 0
            || !config.initial_step.is_finite()
            || config.initial_step <= 0.0
            || !config.armijo_c1.is_finite()
            || !(0.0 < config.armijo_c1 && config.armijo_c1 < 1.0)
            || !config.backtrack_factor.is_finite()
            || !(0.0 < config.backtrack_factor && config.backtrack_factor < 1.0)
            || !config.min_step.is_finite()
            || config.min_step <= 0.0
            || config.min_step > config.initial_step
            || !config.grad_tol.is_finite()
            || config.grad_tol < 0.0
        {
            return Err(StochasticOptError::InvalidEnsemble(
                "invalid StochasticDescentConfig parameters",
            ));
        }
        if design_vars.is_empty() {
            return Err(StochasticOptError::InvalidEnsemble(
                "design_vars must be non-empty",
            ));
        }
        let n_vars = self.problem.vars().len();
        if initial_bindings.len() != n_vars {
            return Err(StochasticOptError::InvalidEnsemble(
                "initial_bindings length must equal problem.vars().len()",
            ));
        }
        for (idx, &dv) in design_vars.iter().enumerate() {
            if (dv.0 as usize) >= n_vars {
                return Err(StochasticOptError::InvalidEnsemble(
                    "design_vars contains out-of-range VarId",
                ));
            }
            if ensemble.uncertain_vars.contains(&dv) {
                return Err(StochasticOptError::InvalidEnsemble(
                    "design_vars must be disjoint from ensemble.uncertain_vars",
                ));
            }
            if design_vars[..idx].contains(&dv) {
                return Err(StochasticOptError::InvalidEnsemble(
                    "design_vars must not contain duplicates",
                ));
            }
        }
        if let Some(bounds) = box_bounds {
            if bounds.len() != design_vars.len() {
                return Err(StochasticOptError::InvalidEnsemble(
                    "box_bounds length must equal design_vars.len()",
                ));
            }
            for (&dv, (lo, hi)) in design_vars.iter().zip(bounds) {
                let dim = initial_bindings[dv.0 as usize].len();
                if lo.len() != dim || hi.len() != dim {
                    return Err(StochasticOptError::InvalidEnsemble(
                        "box_bounds component dimension mismatch",
                    ));
                }
                for (&l, &u) in lo.iter().zip(hi) {
                    if !l.is_finite() || !u.is_finite() || l > u {
                        return Err(StochasticOptError::InvalidEnsemble(
                            "box_bounds must satisfy finite lower <= upper",
                        ));
                    }
                }
            }
        }

        if initial_bindings
            .iter()
            .any(|v| v.iter().any(|x| !x.is_finite()))
        {
            return Err(StochasticOptError::InvalidEnsemble(
                "initial_bindings must contain only finite values",
            ));
        }

        let project = |bindings: &mut [Vec<f64>]| {
            if let Some(bounds) = box_bounds {
                for (&dv, (lo, hi)) in design_vars.iter().zip(bounds) {
                    for ((v, &l), &u) in bindings[dv.0 as usize].iter_mut().zip(lo).zip(hi) {
                        *v = v.clamp(l, u);
                    }
                }
            }
        };

        let mut bindings = initial_bindings.to_vec();
        project(&mut bindings);

        let mut current = self.eval_and_grad(&bindings, ensemble, cx)?;
        let initial = current.clone();
        let mut evaluations = 1usize;

        fn extract_grad(
            receipt: &StochasticEvalReceipt,
        ) -> Result<&[Vec<f64>], StochasticOptError> {
            match &receipt.gradients {
                GradientAvailability::Available(g) => Ok(g.as_slice()),
                GradientAvailability::NonSmoothSubgradientUnavailable(reason) => {
                    Err(StochasticOptError::GradientUnavailable(reason))
                }
            }
        }

        let projected_grad_norm = |x: &[Vec<f64>], g: &[Vec<f64>]| -> f64 {
            let mut sum_sq = 0.0_f64;
            for (slot, &dv) in design_vars.iter().enumerate() {
                let vid = dv.0 as usize;
                for (i, (&xi, &gi)) in x[vid].iter().zip(&g[vid]).enumerate() {
                    let mut stepped = xi - gi;
                    if let Some(bounds) = box_bounds {
                        let (lo, hi) = &bounds[slot];
                        stepped = stepped.clamp(lo[i], hi[i]);
                    }
                    let d = xi - stepped;
                    sum_sq += d * d;
                }
            }
            fs_math::det::sqrt(sum_sq)
        };

        let mut grad_norm = projected_grad_norm(&bindings, extract_grad(&current)?);
        let mut iterations = 0usize;
        let mut termination = StochasticDescentTermination::IterationLimit;

        if grad_norm <= config.grad_tol {
            return Ok(StochasticDescentReport {
                bindings,
                initial,
                final_receipt: current,
                iterations: 0,
                evaluations,
                projected_grad_norm: grad_norm,
                termination: StochasticDescentTermination::Converged,
            });
        }

        let mut step_hint = config.initial_step;
        let mut trial = bindings.clone();
        let nonsmooth_cvar = matches!(
            self.mode,
            StochasticNodeMode::Cvar | StochasticNodeMode::DroCvar
        );

        // Flatten/unflatten helpers over `design_vars` for Clarke-subdifferential
        // bundle projection at nonsmooth CVaR/DRO-CVaR kinks.
        let design_dim: usize = design_vars
            .iter()
            .map(|dv| bindings[dv.0 as usize].len())
            .sum();
        let flatten_design = |vals: &[Vec<f64>]| -> Vec<f64> {
            let mut out = Vec::with_capacity(design_dim);
            for &dv in design_vars {
                out.extend_from_slice(&vals[dv.0 as usize]);
            }
            out
        };
        let flat_bounds: Option<(Vec<f64>, Vec<f64>)> = box_bounds.map(|bounds| {
            let mut lo = Vec::with_capacity(design_dim);
            let mut hi = Vec::with_capacity(design_dim);
            for (l, u) in bounds {
                lo.extend_from_slice(l);
                hi.extend_from_slice(u);
            }
            (lo, hi)
        });

        const MAX_CLARKE_BUNDLE: usize = 16;

        for _iter in 0..config.max_iterations {
            if let Some(cx) = cx
                && cx.checkpoint().is_err()
            {
                return Err(StochasticOptError::Cancelled);
            }
            let base_grad = extract_grad(&current)?.to_vec();
            let x_flat = flatten_design(&bindings);
            let x_norm = fs_math::det::sqrt(x_flat.iter().map(|v| v * v).sum::<f64>());
            let local_kink_radius = 1.0e-6 * (1.0 + x_norm);

            let mut dir = base_grad.clone();
            let mut bundle: Vec<Vec<f64>> = Vec::new();
            let mut accepted: Option<(Vec<Vec<f64>>, StochasticEvalReceipt, f64)> = None;
            let mut clarke_converged: Option<f64> = None;

            for enrich in 0..MAX_CLARKE_BUNDLE {
                let mut step = if enrich == 0 {
                    step_hint
                } else {
                    config.initial_step
                };
                let mut last_local_subgrad: Option<Vec<f64>> = None;

                while step >= config.min_step {
                    if let Some(cx) = cx
                        && cx.checkpoint().is_err()
                    {
                        return Err(StochasticOptError::Cancelled);
                    }
                    for (dst, src) in trial.iter_mut().zip(&bindings) {
                        dst.copy_from_slice(src);
                    }
                    for &dv in design_vars {
                        let vid = dv.0 as usize;
                        for (xi, &gi) in trial[vid].iter_mut().zip(&dir[vid]) {
                            *xi = (-step).mul_add(gi, *xi);
                        }
                    }
                    project(&mut trial);

                    let mut directional_slope = 0.0_f64;
                    let mut step_sq = 0.0_f64;
                    for &dv in design_vars {
                        let vid = dv.0 as usize;
                        for ((&xt, &xc), &gi) in
                            trial[vid].iter().zip(&bindings[vid]).zip(&dir[vid])
                        {
                            let d = xt - xc;
                            directional_slope += gi * d;
                            step_sq += d * d;
                        }
                    }
                    if step_sq == 0.0 {
                        break;
                    }

                    let candidate = self.eval_and_grad(&trial, ensemble, cx)?;
                    evaluations += 1;

                    let required_decrease = config.armijo_c1 * directional_slope;
                    if candidate.value <= current.value + required_decrease
                        && candidate.value <= current.value
                    {
                        accepted = Some((trial.clone(), candidate, step));
                        break;
                    }
                    if nonsmooth_cvar {
                        let step_dist = fs_math::det::sqrt(step_sq);
                        if step_dist <= local_kink_radius
                            && let Ok(cand_g) = extract_grad(&candidate)
                        {
                            last_local_subgrad = Some(flatten_design(cand_g));
                        }
                    }
                    step *= config.backtrack_factor;
                }

                if accepted.is_some() || !nonsmooth_cvar {
                    break;
                }
                let Some(cand_flat) = last_local_subgrad else {
                    break;
                };
                if bundle.is_empty() {
                    bundle.push(flatten_design(&base_grad));
                }
                let duplicate = bundle.iter().any(|g| {
                    let diff_sq: f64 = g
                        .iter()
                        .zip(&cand_flat)
                        .map(|(a, b)| {
                            let d = a - b;
                            d * d
                        })
                        .sum();
                    diff_sq <= 1.0e-24 * (1.0 + g.iter().map(|v| v * v).sum::<f64>())
                });
                if duplicate {
                    break;
                }
                bundle.push(cand_flat);

                let g_star_flat = solve_clarke_bundle_direction(
                    &x_flat,
                    &bundle,
                    flat_bounds.as_ref().map(|(l, u)| (l.as_slice(), u.as_slice())),
                );
                let mut offset = 0usize;
                for &dv in design_vars {
                    let vid = dv.0 as usize;
                    let len = dir[vid].len();
                    dir[vid].copy_from_slice(&g_star_flat[offset..offset + len]);
                    offset += len;
                }
                let bundle_norm = projected_grad_norm(&bindings, &dir);
                if bundle_norm <= config.grad_tol {
                    clarke_converged = Some(bundle_norm);
                    break;
                }
            }

            if let Some(bundle_norm) = clarke_converged {
                grad_norm = bundle_norm;
                termination = StochasticDescentTermination::Converged;
                break;
            }

            let Some((next_bindings, next_receipt, used_step)) = accepted else {
                termination = StochasticDescentTermination::LineSearchMinimumStep;
                break;
            };
            bindings = next_bindings;
            current = next_receipt;
            iterations += 1;
            step_hint = (used_step * 1.5).min(config.initial_step);
            grad_norm = projected_grad_norm(&bindings, extract_grad(&current)?);
            if grad_norm <= config.grad_tol {
                termination = StochasticDescentTermination::Converged;
                break;
            }
        }

        Ok(StochasticDescentReport {
            bindings,
            initial,
            final_receipt: current,
            iterations,
            evaluations,
            projected_grad_norm: grad_norm,
            termination,
        })
    }
}

fn combine_gradients(
    template: &[Vec<f64>],
    per_scen_grads: &[Vec<Vec<f64>>],
    weights: &[f64],
) -> Result<Vec<Vec<f64>>, StochasticOptError> {
    let mut agg: Vec<Vec<f64>> = template.iter().map(|v| vec![0.0; v.len()]).collect();
    for (grad_s, &w) in per_scen_grads.iter().zip(weights) {
        if w == 0.0 {
            continue;
        }
        for (dst_var, src_var) in agg.iter_mut().zip(grad_s) {
            for (d, &g) in dst_var.iter_mut().zip(src_var) {
                let next = w.mul_add(g, *d);
                if !next.is_finite() {
                    return Err(StochasticOptError::InvalidEnsemble(
                        "aggregated stochastic gradient overflowed",
                    ));
                }
                *d = next;
            }
        }
    }
    Ok(agg)
}

/// Tangent-cone residual `argmin_{nu in N_B(x)} ||g + nu||_2`:
/// equals `g` on strictly interior coordinates, `min(g, 0)` at a lower bound,
/// `max(g, 0)` at an upper bound, and `0` on fixed (`lo == hi`) coordinates.
fn tangent_cone_residual(
    x: &[f64],
    g: &[f64],
    bounds: Option<(&[f64], &[f64])>,
    out: &mut [f64],
) {
    if let Some((lo, hi)) = bounds {
        for j in 0..x.len() {
            out[j] = if lo[j] == hi[j] {
                0.0
            } else if x[j] <= lo[j] {
                g[j].min(0.0)
            } else if x[j] >= hi[j] {
                g[j].max(0.0)
            } else {
                g[j]
            };
        }
    } else {
        out.copy_from_slice(g);
    }
}

/// Deterministic Away-Step Frank-Wolfe solver computing the minimum-norm
/// element `g* in conv(bundle)` relative to the box normal cone `N_B(x)`
/// (minimizing `0.5 * ||tangent_cone_residual(x, sum_k lambda_k g^(k))||_2^2`
/// over the probability simplex `Delta_m`).
fn solve_clarke_bundle_direction(
    x: &[f64],
    bundle: &[Vec<f64>],
    bounds: Option<(&[f64], &[f64])>,
) -> Vec<f64> {
    let m = bundle.len();
    let d = x.len();
    if m == 1 || d == 0 {
        return bundle[0].clone();
    }

    let mut v = vec![0.0_f64; d];
    let mut best_k = 0usize;
    let mut best_val = f64::INFINITY;
    for (k, gk) in bundle.iter().enumerate() {
        tangent_cone_residual(x, gk, bounds, &mut v);
        let val: f64 = v.iter().map(|c| c * c).sum();
        if val < best_val {
            best_val = val;
            best_k = k;
        }
    }

    let mut lambda = vec![0.0_f64; m];
    lambda[best_k] = 1.0;
    let mut g_cur = bundle[best_k].clone();
    let mut delta_g = vec![0.0_f64; d];
    let mut g_try = vec![0.0_f64; d];
    let mut v_try = vec![0.0_f64; d];

    for _ in 0..64 {
        tangent_cone_residual(x, &g_cur, bounds, &mut v);
        let v_sq: f64 = v.iter().map(|c| c * c).sum();
        if v_sq == 0.0 {
            break;
        }
        let s_cur: f64 = v.iter().zip(&g_cur).map(|(a, b)| a * b).sum();

        let mut k_fw = 0usize;
        let mut s_fw = f64::INFINITY;
        let mut k_aw: Option<usize> = None;
        let mut s_aw = f64::NEG_INFINITY;
        for (k, gk) in bundle.iter().enumerate() {
            let s_k: f64 = v.iter().zip(gk).map(|(a, b)| a * b).sum();
            if s_k < s_fw {
                s_fw = s_k;
                k_fw = k;
            }
            if lambda[k] > 0.0 && s_k > s_aw {
                s_aw = s_k;
                k_aw = Some(k);
            }
        }
        let fw_gap = s_cur - s_fw;
        if fw_gap <= 1.0e-18 * (1.0 + v_sq) {
            break;
        }

        let (use_fw, away_idx, alpha_max) = match k_aw {
            Some(ka) if lambda[ka] < 1.0 - 1.0e-15 && (s_aw - s_cur) > fw_gap => {
                (false, ka, lambda[ka] / (1.0 - lambda[ka]))
            }
            _ => (true, 0usize, 1.0),
        };

        if use_fw {
            for j in 0..d {
                delta_g[j] = bundle[k_fw][j] - g_cur[j];
            }
        } else {
            for j in 0..d {
                delta_g[j] = g_cur[j] - bundle[away_idx][j];
            }
        }

        let v_dot_dg: f64 = v.iter().zip(&delta_g).map(|(a, b)| a * b).sum();
        let dg_sq: f64 = delta_g.iter().map(|c| c * c).sum();
        if v_dot_dg >= 0.0 || dg_sq <= 1.0e-30 {
            break;
        }

        let mut alpha = (-v_dot_dg / dg_sq).clamp(0.0, alpha_max);
        let mut improved = false;
        for _ in 0..24 {
            for j in 0..d {
                g_try[j] = alpha.mul_add(delta_g[j], g_cur[j]);
            }
            tangent_cone_residual(x, &g_try, bounds, &mut v_try);
            let try_sq: f64 = v_try.iter().map(|c| c * c).sum();
            if try_sq < v_sq {
                improved = true;
                break;
            }
            alpha *= 0.5;
            if alpha <= 1.0e-15 {
                break;
            }
        }
        if !improved {
            break;
        }

        if use_fw {
            for l in &mut lambda {
                *l *= 1.0 - alpha;
            }
            lambda[k_fw] += alpha;
        } else {
            for l in &mut lambda {
                *l *= 1.0 + alpha;
            }
            lambda[away_idx] = (lambda[away_idx] - alpha).max(0.0);
        }
        let sum_l: f64 = lambda.iter().sum();
        if sum_l > 0.0 {
            for l in &mut lambda {
                *l /= sum_l;
            }
        }
        for c in &mut g_cur {
            *c = 0.0;
        }
        for (k, &lk) in lambda.iter().enumerate() {
            if lk == 0.0 {
                continue;
            }
            for j in 0..d {
                g_cur[j] = lk.mul_add(bundle[k][j], g_cur[j]);
            }
        }
    }

    g_cur
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_opt::{Manifold, ProblemBuilder, Sense};
    use fs_qty::Dims;

    fn build_two_var_stochastic_problem() -> (Problem, NodeId, NodeId, NodeId, VarId, VarId) {
        // Use pure polynomial f(x, xi) = (x - xi)^2 + 4.0 * xi^2 * (x - 2.0)^2
        // so ReverseProgram differentiates smoothly.
        let mut b = ProblemBuilder::new();
        let x = b
            .var("x", Manifold::Rn { dim: 1 }, Dims::NONE)
            .expect("x");
        let xi = b
            .var("xi", Manifold::Rn { dim: 1 }, Dims::NONE)
            .expect("xi");
        let nx_vec = b.var_ref(x).expect("rx");
        let nxi_vec = b.var_ref(xi).expect("rxi");
        let nx = b.component(nx_vec, 0).expect("cx");
        let nxi = b.component(nxi_vec, 0).expect("cxi");
        let diff = b.sub(nx, nxi).expect("sub");
        let sq1 = b.mul(diff, diff).expect("sq1");
        let c_two = b.konst(2.0, Dims::NONE).expect("c2");
        let dx2 = b.sub(nx, c_two).expect("dx2");
        let sq2 = b.mul(dx2, dx2).expect("sq2");
        let xi_sq = b.mul(nxi, nxi).expect("xisq");
        let c_four = b.konst(4.0, Dims::NONE).expect("c4");
        let w_xi = b.mul(c_four, xi_sq).expect("wxi");
        let tail_term = b.mul(w_xi, sq2).expect("tail");
        let loss = b.add(sq1, tail_term).expect("loss");

        let exp_node = b.expectation(loss, "uq_demo_v1").expect("exp");
        let cvar_node = b.cvar(loss, 0.8, "uq_demo_v1").expect("cvar");
        let quant_node = b.quantile(loss, 0.8, "uq_demo_v1").expect("quant");
        b.objective(cvar_node, Sense::Minimize, 1.0)
            .expect("minimize");
        let problem = b.finish();
        (problem, exp_node, cvar_node, quant_node, x, xi)
    }

    fn demo_ensemble(xi_vals: &[f64], eps: f64) -> AdmittedScenarioEnsemble {
        let scenarios = xi_vals.iter().map(|&v| vec![vec![v]]).collect();
        AdmittedScenarioEnsemble {
            uq_config: "uq_demo_v1".into(),
            uncertain_vars: vec![VarId(1)],
            scenarios,
            weights: None,
            input_colors: vec![Color::Estimated {
                estimator: "fs-uq:synthetic-load-ensemble:v1".into(),
                dispersion: 0.1,
            }],
            wasserstein_radius: eps,
            lipschitz_bound: 3.0,
        }
    }

    #[test]
    fn opt_cvar_runner_gradient_matches_fd_and_quantile_refuses_grad() {
        let (problem, _exp_n, cvar_n, quant_n, _x, _xi) = build_two_var_stochastic_problem();
        let runner = StochasticOptRunner::compile(&problem, cvar_n, StochasticRunnerBudget::default())
            .expect("compile cvar");
        let xi_vals: Vec<f64> = (0..25).map(|i| -0.4 + 0.08 * (i as f64)).collect();
        let ens = demo_ensemble(&xi_vals, 0.0);

        let x0 = 0.73;
        let h = 1e-6;
        let r0 = runner
            .eval_and_grad(&[vec![x0], vec![0.0]], &ens, None)
            .expect("eval0");
        let rp = runner
            .eval_and_grad(&[vec![x0 + h], vec![0.0]], &ens, None)
            .expect("eval+");
        let rm = runner
            .eval_and_grad(&[vec![x0 - h], vec![0.0]], &ens, None)
            .expect("eval-");
        let fd = (rp.value - rm.value) / (2.0 * h);
        let grad_x = match &r0.gradients {
            GradientAvailability::Available(g) => g[0][0],
            other => panic!("expected Available gradient, got {other:?}"),
        };
        assert!((grad_x - fd).abs() < 1e-8, "grad_x={grad_x} vs fd={fd}");

        // Quantile must honestly refuse smooth gradient.
        let q_runner =
            StochasticOptRunner::compile(&problem, quant_n, StochasticRunnerBudget::default())
                .expect("compile quantile");
        let rq = q_runner
            .eval_and_grad(&[vec![x0], vec![0.0]], &ens, None)
            .expect("eval q");
        assert!(matches!(
            rq.gradients,
            GradientAvailability::NonSmoothSubgradientUnavailable(_)
        ));
        assert!(rq.value <= r0.value + 1e-12);
    }

    #[test]
    fn opt_uq_config_mismatch_and_uncolored_refusal() {
        let (problem, _exp_n, cvar_n, _quant_n, _x, _xi) = build_two_var_stochastic_problem();
        let runner = StochasticOptRunner::compile(&problem, cvar_n, StochasticRunnerBudget::default())
            .expect("compile");
        let mut ens = demo_ensemble(&[0.1, 0.5, 0.9], 0.0);
        ens.uq_config = "wrong_config".into();
        assert!(matches!(
            runner.eval_and_grad(&[vec![1.0], vec![0.0]], &ens, None),
            Err(StochasticOptError::UqConfigMismatch { .. })
        ));

        ens.uq_config = "uq_demo_v1".into();
        ens.input_colors.clear();
        assert!(matches!(
            runner.eval_and_grad(&[vec![1.0], vec![0.0]], &ens, None),
            Err(StochasticOptError::UncoloredObjective)
        ));
    }

    #[test]
    fn opt_cvar_dro_vs_mean_design_e2e() {
        let (problem, exp_n, cvar_n, _quant_n, _x, _xi) = build_two_var_stochastic_problem();
        let mean_runner =
            StochasticOptRunner::compile(&problem, exp_n, StochasticRunnerBudget::default())
                .expect("mean runner");
        let cvar_runner =
            StochasticOptRunner::compile(&problem, cvar_n, StochasticRunnerBudget::default())
                .expect("cvar runner");

        // Nominal distribution: 80% calm loads near 0.1, 20% severe loads near 1.2.
        let mut xi_nom = vec![0.1; 40];
        xi_nom.extend(vec![1.2; 10]);
        let ens_mean = demo_ensemble(&xi_nom, 0.0);
        let ens_dro = demo_ensemble(&xi_nom, 0.05);

        // Simple deterministic projected gradient descent on 1D design variable `x`
        // comparing Mean-optimal vs CVaR+DRO-optimal designs!
        let mut x_mean = 0.5;
        let mut x_dro = 0.5;
        for _ in 0..80 {
            let rm = mean_runner
                .eval_and_grad(&[vec![x_mean], vec![0.0]], &ens_mean, None)
                .expect("mean step");
            if let GradientAvailability::Available(g) = rm.gradients {
                x_mean -= 0.05 * g[0][0];
            }
            let rd = cvar_runner
                .eval_and_grad(&[vec![x_dro], vec![0.0]], &ens_dro, None)
                .expect("dro step");
            if let GradientAvailability::Available(g) = rd.gradients {
                x_dro -= 0.02 * g[0][0];
            }
        }

        // Evaluate both designs on a shifted test environment (+0.15 heavier severe loads).
        let mut xi_shift = vec![0.1; 35];
        xi_shift.extend(vec![1.35; 15]);
        let ens_test = demo_ensemble(&xi_shift, 0.0);

        let mean_design_tail = cvar_runner
            .eval_and_grad(&[vec![x_mean], vec![0.0]], &ens_test, None)
            .expect("eval mean design")
            .value;
        let dro_design_tail = cvar_runner
            .eval_and_grad(&[vec![x_dro], vec![0.0]], &ens_test, None)
            .expect("eval dro design")
            .value;

        eprintln!(
            "OPT_CVAR_DRO_E2E x_mean={x_mean:.4} x_dro={x_dro:.4} mean_design_shifted_cvar80={mean_design_tail:.4} dro_design_shifted_cvar80={dro_design_tail:.4} reduction_pct={:.1}%",
            100.0 * (1.0 - dro_design_tail / mean_design_tail),
        );
        assert!(
            dro_design_tail < mean_design_tail,
            "CVaR/DRO design ({dro_design_tail}) should beat mean design ({mean_design_tail}) under tail shift"
        );
    }

    #[test]
    fn opt_minimize_converges_with_box_bounds_and_refuses_quantile_or_overlap() {
        use fs_alloc::{ArenaConfig, ArenaPool};
        use fs_exec::{Budget, CancelGate, ExecMode, StreamKey};

        let (problem, exp_n, cvar_n, quant_n, x_var, xi_var) = build_two_var_stochastic_problem();
        let mean_runner =
            StochasticOptRunner::compile(&problem, exp_n, StochasticRunnerBudget::default())
                .expect("mean runner");
        let cvar_runner =
            StochasticOptRunner::compile(&problem, cvar_n, StochasticRunnerBudget::default())
                .expect("cvar runner");
        let quant_runner =
            StochasticOptRunner::compile(&problem, quant_n, StochasticRunnerBudget::default())
                .expect("quantile runner");

        let mut xi_nom = vec![0.1; 40];
        xi_nom.extend(vec![1.2; 10]);
        let ens_mean = demo_ensemble(&xi_nom, 0.0);
        let ens_dro = demo_ensemble(&xi_nom, 0.05);

        let gate = CancelGate::new_clock_free();
        let pool = ArenaPool::new(ArenaConfig::default());
        pool.scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 7,
                    kernel_id: 9,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );

            // 1. Box-constrained automatic Armijo descent for both Mean and DRO-CVaR.
            let bounds = vec![(vec![0.0], vec![1.95])];
            let rep_mean = mean_runner
                .minimize(
                    &[vec![0.5], vec![0.0]],
                    &[x_var],
                    Some(&bounds),
                    &ens_mean,
                    StochasticDescentConfig::default(),
                    Some(&cx),
                )
                .expect("mean minimize");
            let rep_dro = cvar_runner
                .minimize(
                    &[vec![0.5], vec![0.0]],
                    &[x_var],
                    Some(&bounds),
                    &ens_dro,
                    StochasticDescentConfig::default(),
                    Some(&cx),
                )
                .expect("dro cvar minimize");

            assert!(rep_mean.final_receipt.value < rep_mean.initial.value);
            assert!(rep_dro.final_receipt.value < rep_dro.initial.value);
            assert_eq!(rep_dro.termination, StochasticDescentTermination::Converged);
            assert!(rep_dro.projected_grad_norm <= 1e-6);
            assert!(rep_dro.final_receipt.dro_certificate.is_some());
            // DRO-CVaR design moves closer to the severe-tail optimum than mean design.
            assert!(rep_dro.bindings[0][0] > rep_mean.bindings[0][0] + 0.1);
            assert!(rep_dro.bindings[0][0] <= 1.95);

            // 2. Quantile refuses gradient-based descent honestly.
            let q_err = quant_runner
                .minimize(
                    &[vec![0.5], vec![0.0]],
                    &[x_var],
                    None,
                    &ens_mean,
                    StochasticDescentConfig::default(),
                    Some(&cx),
                )
                .expect_err("quantile cannot run gradient descent");
            assert!(matches!(q_err, StochasticOptError::GradientUnavailable(_)));

            // 3. Overlapping design & uncertain variable refuses.
            let overlap = cvar_runner
                .minimize(
                    &[vec![0.5], vec![0.0]],
                    &[xi_var],
                    None,
                    &ens_dro,
                    StochasticDescentConfig::default(),
                    Some(&cx),
                )
                .expect_err("overlapping design and uncertain vars must refuse");
            assert!(matches!(overlap, StochasticOptError::InvalidEnsemble(_)));

            // 4. Cooperative cancellation aborts immediately.
            gate.request();
            let cancelled = cvar_runner
                .minimize(
                    &[vec![0.5], vec![0.0]],
                    &[x_var],
                    None,
                    &ens_dro,
                    StochasticDescentConfig::default(),
                    Some(&cx),
                )
                .expect_err("cancelled cx must abort");
            assert!(matches!(cancelled, StochasticOptError::Cancelled));
        });
    }

    #[test]
    fn opt_minimize_descends_along_2d_cvar_crease_to_analytic_optimum() {
        // 2D nonsmooth CVaR ridge: f(x, y, xi) = (x - xi)^2 + 4*xi^2*(x - 2)^2 + (y - 0.75)^2.
        // With 80% xi=0.1 and 20% xi=1.2 at alpha=0.80, CVaR has a 1D non-differentiable crease
        // at x* (~1.44634) where f_1(x*) == f_2(x*). Clarke bundle projection must slide along
        // the crease to (x*, y=0.75) and certify Converged!
        let mut b = ProblemBuilder::new();
        let x = b
            .var("x", Manifold::Rn { dim: 2 }, Dims::NONE)
            .expect("x");
        let xi = b
            .var("xi", Manifold::Rn { dim: 1 }, Dims::NONE)
            .expect("xi");
        let nx_vec = b.var_ref(x).expect("rx");
        let nxi_vec = b.var_ref(xi).expect("rxi");
        let nx0 = b.component(nx_vec, 0).expect("x0");
        let nx1 = b.component(nx_vec, 1).expect("x1");
        let nxi = b.component(nxi_vec, 0).expect("xi0");
        let d0 = b.sub(nx0, nxi).expect("d0");
        let sq1 = b.mul(d0, d0).expect("sq1");
        let c_two = b.konst(2.0, Dims::NONE).expect("c2");
        let dx2 = b.sub(nx0, c_two).expect("dx2");
        let sq2 = b.mul(dx2, dx2).expect("sq2");
        let xi_sq = b.mul(nxi, nxi).expect("xisq");
        let c_four = b.konst(4.0, Dims::NONE).expect("c4");
        let w_xi = b.mul(c_four, xi_sq).expect("wxi");
        let tail_term = b.mul(w_xi, sq2).expect("tail");
        let c_y = b.konst(0.75, Dims::NONE).expect("cy");
        let dy = b.sub(nx1, c_y).expect("dy");
        let sq_y = b.mul(dy, dy).expect("sqy");
        let sum1 = b.add(sq1, tail_term).expect("sum1");
        let loss = b.add(sum1, sq_y).expect("loss");
        let cvar_node = b.cvar(loss, 0.8, "uq_demo_v1").expect("cvar");
        b.objective(cvar_node, Sense::Minimize, 1.0).expect("obj");
        let problem = b.finish();

        let runner =
            StochasticOptRunner::compile(&problem, cvar_node, StochasticRunnerBudget::default())
                .expect("compile 2d cvar");
        let mut xi_nom = vec![0.1; 40];
        xi_nom.extend(vec![1.2; 10]);
        let ens = demo_ensemble(&xi_nom, 0.05);

        // Start right next to the x* crease with y far from 0.75 so descent MUST slide along
        // the nonsmooth crease via Clarke bundle projection!
        let rep = runner
            .minimize(
                &[vec![1.446_34, -0.5], vec![0.0]],
                &[x],
                Some(&[(vec![0.0, -2.0], vec![1.95, 2.0])]),
                &ens,
                StochasticDescentConfig::default(),
                None,
            )
            .expect("2d crease minimize");
        assert_eq!(rep.termination, StochasticDescentTermination::Converged);
        assert!(rep.projected_grad_norm <= 1.0e-6);
        assert!(
            (rep.bindings[0][1] - 0.75).abs() < 1.0e-5,
            "expected y* = 0.75 along crease, got {}",
            rep.bindings[0][1]
        );
        // Check analytic x* where f_1(x*) == f_2(x*).
        let x_star = rep.bindings[0][0];
        let f1 = (x_star - 0.1) * (x_star - 0.1) + 0.04 * (x_star - 2.0) * (x_star - 2.0);
        let f2 = (x_star - 1.2) * (x_star - 1.2) + 5.76 * (x_star - 2.0) * (x_star - 2.0);
        assert!(
            (f1 - f2).abs() < 1.0e-5,
            "expected equalized tail kink f1={f1} vs f2={f2} at x={x_star}"
        );
    }

    #[test]
    fn opt_minimize_box_boundary_active_constraint_converges_cleanly() {
        let (problem, _exp_n, cvar_n, _quant_n, x_var, _xi_var) =
            build_two_var_stochastic_problem();
        let cvar_runner =
            StochasticOptRunner::compile(&problem, cvar_n, StochasticRunnerBudget::default())
                .expect("cvar runner");
        let mut xi_nom = vec![0.1; 40];
        xi_nom.extend(vec![1.2; 10]);
        let ens_dro = demo_ensemble(&xi_nom, 0.05);

        // Upper bound 1.30 lies strictly below the unconstrained kink (~1.44634), so
        // the constrained optimum sits on the upper box face x = 1.30 with negative slope.
        let rep = cvar_runner
            .minimize(
                &[vec![0.5], vec![0.0]],
                &[x_var],
                Some(&[(vec![0.0], vec![1.30])]),
                &ens_dro,
                StochasticDescentConfig::default(),
                None,
            )
            .expect("box-constrained minimize");
        assert_eq!(rep.termination, StochasticDescentTermination::Converged);
        assert!(rep.projected_grad_norm <= 1.0e-6);
        assert!((rep.bindings[0][0] - 1.30).abs() < 1.0e-12);
    }
}
