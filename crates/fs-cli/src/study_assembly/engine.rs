//! Design optimization (verified discrete adjoint + projected augmented
//! Lagrangian; `fs-dfo` `NelderMeadState` fallback) and uncertainty propagation
//! (`fs-uq` LHS / QMC / anytime-valid stopping / tangent) engines (`3gc12.11.12`,
//! `3gc12.17.2`).

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::time::Instant;

use fs_adjoint::verify::{GradientVerdict, verify_gradient};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::ContentHash;
use fs_dfo::neldermead::state::{
    NelderMeadConfig, NelderMeadRunError, NelderMeadState, NelderMeadStop,
};
use fs_evidence::uncertainty::RequirementRelation;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_fsim::codec::{AdmittedAssembly, AssemblyAnalysisMode};
use fs_matdb::ClaimId;
use fs_uq::anytime::{
    AnytimeAdvanceStatus, AnytimeEstimate, AnytimeProbabilityState, AnytimeStepError,
};
use fs_uq::{
    CorrelationModel, LhsExecution, LhsPlan, ParameterUncertainty, PropagationMethod, QmcConfig,
    QmcExecution, UqCheckpointError, UqPlan, UqStatus,
};

use super::adjoint::{
    ProbeGradientVerification, VerifiedGradientRecord, check_probe_adjoint_eligibility,
    compute_probe_adjoint_gradient, compute_uq_tangent_gradient,
    objective_verification_directions_with_scales,
};
use super::eval::{
    CardUncertaintyParam, DesignEvalPoint, evaluate_design_point, evaluate_optimum_verdict_table,
    evaluate_uq_sample, scalarize_objective,
};
use super::goodhart::{GoodhartAssessment, evaluate_design_goodhart};
use super::spec::{AdmittedStudy, Failure, OptimizerMethod, ProbeStatistic, Result, UqMethod};
use crate::assembly_run::StudyEvalOutcome;
use crate::assembly_run::budget::BudgetEvalOut;

/// Semantics version for assembly UQ statistical outputs (`3gc12.17.3`):
/// - v1 (legacy): tangent centered at `:initial`, boolean `compliance_prob`, card drop, overloaded `standard_error`.
/// - v2: tangent expanded about distribution mean `mu`, mixed card+continuous propagation (or explicit refusal),
///   separated `nominal_value`/`nominal_compliant`, linearized-uniform CDF/quantiles, distinct `variance`,
///   model spread `std_dev`, honest `standard_error` (+ reason when `None`), explicit `anytime_cs.half_width`,
///   and `None` + reason for unsupported small-sample empirical tails (`n < 20`).
pub(super) const UQ_SEMANTICS_VERSION: u32 = 2;

/// Explicit budget accounting reported on every design or UQ study outcome.
#[derive(Debug, Clone)]
pub(super) struct BudgetSummary {
    pub(super) max_evals: usize,
    pub(super) evals_used: usize,
    pub(super) evals_remaining: usize,
    pub(super) verification_evals: usize,
    pub(super) failed_trial_evals: usize,
    pub(super) effective_wall_budget_s: f64,
    pub(super) wall_consumed_s: f64,
    pub(super) wall_remaining_s: f64,
    pub(super) effective_mem_budget_bytes: u64,
    pub(super) estimated_mem_bytes: u64,
}

/// Internal evaluator boundary enabling deterministic counted-evaluator and
/// controlled-clock unit verification without changing production physics paths.
pub(super) trait StudyEvaluator {
    fn check_adjoint_eligibility(
        &mut self,
        study: &AdmittedStudy,
        x: &[f64],
        discrete: &[usize],
        probe: &str,
        stat: ProbeStatistic,
    ) -> std::result::Result<(), String>;

    fn evaluate_design(
        &mut self,
        study: &AdmittedStudy,
        x: &[f64],
        discrete: &[usize],
    ) -> Result<(
        DesignEvalPoint,
        Option<(AdmittedAssembly, StudyEvalOutcome)>,
    )>;

    fn evaluate_probe_adjoint(
        &mut self,
        study: &AdmittedStudy,
        x: &[f64],
        discrete: &[usize],
        probe: &str,
        stat: ProbeStatistic,
    ) -> std::result::Result<(f64, Vec<f64>), String>;

    fn evaluate_uq_tangent_adjoint(
        &mut self,
        study: &AdmittedStudy,
        x_cont: &[f64],
        card_params: &[CardUncertaintyParam],
        probe: &str,
        stat: ProbeStatistic,
    ) -> std::result::Result<(f64, Vec<f64>), String>;

    fn evaluate_uq(
        &mut self,
        study: &AdmittedStudy,
        x_cont: &[f64],
        card_edits: &BTreeMap<(ContentHash, ClaimId), f64>,
        probe: &str,
        stat: ProbeStatistic,
    ) -> Result<(f64, String, Option<f64>)>;

    fn evaluate_optimum_budget(
        &mut self,
        asm: &AdmittedAssembly,
        analysis: AssemblyAnalysisMode,
        eval: &StudyEvalOutcome,
        consumed_wall_s: f64,
    ) -> Result<Option<BudgetEvalOut>> {
        evaluate_optimum_verdict_table(asm, analysis, eval, consumed_wall_s)
    }

    /// Re-materialize the 8-term QoI verdict table at an accepted incumbent from an
    /// earlier resumed invocation without charging a design evaluation (`3gc12.17.5`).
    fn evaluate_optimum_budget_at_best(
        &mut self,
        _study: &AdmittedStudy,
        _best: &DesignEvalPoint,
        _consumed_wall_s: f64,
    ) -> Result<Option<BudgetEvalOut>> {
        Ok(None)
    }

    /// Bounded post-optimum `±delta` perturbation probe for the anti-Goodhart guard
    /// (`f85xj.6.14.3`). Returns `Ok(None)` when unavailable (keeping optimizer
    /// evaluation counts and mock test ceilings exact).
    fn probe_goodhart_perturbation(
        &mut self,
        _study: &AdmittedStudy,
        _x: &[f64],
        _discrete: &[usize],
    ) -> Result<Option<DesignEvalPoint>> {
        Ok(None)
    }
}

/// Production evaluator backed directly by `assembly_run` and `fs-system` adjoints.
pub(super) struct LiveStudyEvaluator(std::sync::Arc<CancelGate>);

impl StudyEvaluator for LiveStudyEvaluator {
    fn check_adjoint_eligibility(
        &mut self,
        study: &AdmittedStudy,
        x: &[f64],
        discrete: &[usize],
        probe: &str,
        stat: ProbeStatistic,
    ) -> std::result::Result<(), String> {
        check_probe_adjoint_eligibility(study, x, discrete, probe, stat, &self.0)
    }

    fn evaluate_design(
        &mut self,
        study: &AdmittedStudy,
        x: &[f64],
        discrete: &[usize],
    ) -> Result<(
        DesignEvalPoint,
        Option<(AdmittedAssembly, StudyEvalOutcome)>,
    )> {
        let (pt, asm, outcome) = evaluate_design_point(study, x, discrete, &self.0)?;
        Ok((pt, Some((asm, outcome))))
    }

    fn evaluate_optimum_budget_at_best(
        &mut self,
        study: &AdmittedStudy,
        best: &DesignEvalPoint,
        consumed_wall_s: f64,
    ) -> Result<Option<BudgetEvalOut>> {
        let start = Instant::now();
        let rebuilt = evaluate_design_point(study, &best.x, &best.discrete, &self.0);
        let spent = consumed_wall_s + start.elapsed().as_secs_f64();
        if spent >= study.effective_wall_budget_s {
            return Ok(None);
        }
        let (actual, opt_asm, opt_eval) = rebuilt?;
        if actual != *best {
            return Err(Failure::refused(
                "cli-assembly-study-resume-corrupt",
                "reconstructed design disagrees with the retained winner. Run the study afresh.",
            ));
        }
        evaluate_optimum_verdict_table(&opt_asm, study.spec.analysis, &opt_eval, spent)
    }

    fn probe_goodhart_perturbation(
        &mut self,
        study: &AdmittedStudy,
        x: &[f64],
        discrete: &[usize],
    ) -> Result<Option<DesignEvalPoint>> {
        let (pt, _, _) = evaluate_design_point(study, x, discrete, &self.0)?;
        Ok(Some(pt))
    }

    fn evaluate_probe_adjoint(
        &mut self,
        study: &AdmittedStudy,
        x: &[f64],
        discrete: &[usize],
        probe: &str,
        stat: ProbeStatistic,
    ) -> std::result::Result<(f64, Vec<f64>), String> {
        compute_probe_adjoint_gradient(study, x, discrete, probe, stat, &self.0)
    }

    fn evaluate_uq_tangent_adjoint(
        &mut self,
        study: &AdmittedStudy,
        x_cont: &[f64],
        card_params: &[CardUncertaintyParam],
        probe: &str,
        stat: ProbeStatistic,
    ) -> std::result::Result<(f64, Vec<f64>), String> {
        compute_uq_tangent_gradient(study, x_cont, card_params, probe, stat, &self.0)
    }

    fn evaluate_uq(
        &mut self,
        study: &AdmittedStudy,
        x_cont: &[f64],
        card_edits: &BTreeMap<(ContentHash, ClaimId), f64>,
        probe: &str,
        stat: ProbeStatistic,
    ) -> Result<(f64, String, Option<f64>)> {
        evaluate_uq_sample(study, x_cont, card_edits, probe, stat, &self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BudgetStop {
    WallExhausted,
    MaxEvalsReached,
    CallLimitReached,
}

impl BudgetStop {
    const fn status_and_reason(self) -> (&'static str, &'static str) {
        match self {
            Self::WallExhausted => ("budget-exhausted", "wall-time budget exhausted"),
            Self::MaxEvalsReached => ("budget-exhausted", "max-evals"),
            Self::CallLimitReached => ("paused", "evaluation-limit-this-invocation"),
        }
    }
}

enum Guarded<T, E> {
    Ok(T),
    Stopped(BudgetStop),
    Err(E),
}

/// Enforces `max_evals`, per-invocation `--budget` ceilings, and wall-clock
/// limits around every forward, adjoint, verification, or trial call.
struct BudgetGuard<'a, E: StudyEvaluator> {
    eval: &'a mut E,
    evals_used: usize,
    evals_used_this_call: usize,
    max_evals: usize,
    call_eval_limit: Option<usize>,
    verification_evals: usize,
    failed_trial_evals: usize,
    consumed_wall_s: f64,
    wall_budget_s: f64,
    effective_mem_budget_bytes: u64,
    estimated_mem_bytes: u64,
    total_steps: u64,
    total_unknown_steps: u64,
    fine_unit_steps: u64,
    fine_unit_unknowns: u64,
    wall_elapsed_fn: &'a dyn Fn() -> f64,
}

impl<'a, E: StudyEvaluator> BudgetGuard<'a, E> {
    fn new(
        eval: &'a mut E,
        study: &AdmittedStudy,
        prior_evals: usize,
        prior_verif: usize,
        prior_failed: usize,
        call_eval_limit: Option<usize>,
        consumed_wall_s: f64,
        wall_elapsed_fn: &'a dyn Fn() -> f64,
    ) -> Self {
        Self {
            eval,
            evals_used: prior_evals,
            evals_used_this_call: 0,
            max_evals: study.spec.max_evals,
            call_eval_limit,
            verification_evals: prior_verif,
            failed_trial_evals: prior_failed,
            consumed_wall_s,
            wall_budget_s: study.effective_wall_budget_s,
            effective_mem_budget_bytes: study.effective_mem_budget_bytes,
            estimated_mem_bytes: study.estimated_mem_bytes,
            total_steps: 0,
            total_unknown_steps: 0,
            fine_unit_steps: 0,
            fine_unit_unknowns: 0,
            wall_elapsed_fn,
        }
    }

    fn wall_elapsed_total(&self) -> f64 {
        let now = (self.wall_elapsed_fn)();
        self.consumed_wall_s
            + if now.is_finite() && now > 0.0 {
                now
            } else {
                0.0
            }
    }

    fn wall_exhausted(&self) -> bool {
        self.wall_elapsed_total() >= self.wall_budget_s
    }

    fn evals_remaining(&self) -> usize {
        self.max_evals.saturating_sub(self.evals_used)
    }

    fn remaining_for_this_call(&self) -> usize {
        let total_rem = self.evals_remaining();
        match self.call_eval_limit {
            Some(lim) => total_rem.min(lim.saturating_sub(self.evals_used_this_call)),
            None => total_rem,
        }
    }

    fn check_eval_budget_for(&self, cost: usize) -> std::result::Result<(), BudgetStop> {
        if self.wall_exhausted() {
            return Err(BudgetStop::WallExhausted);
        }
        if self.evals_used.saturating_add(cost) > self.max_evals {
            return Err(BudgetStop::MaxEvalsReached);
        }
        if let Some(lim) = self.call_eval_limit
            && self.evals_used_this_call.saturating_add(cost) > lim
        {
            return Err(BudgetStop::CallLimitReached);
        }
        Ok(())
    }

    fn check_eval_budget(&self) -> std::result::Result<(), BudgetStop> {
        self.check_eval_budget_for(1)
    }

    fn summary(&self) -> BudgetSummary {
        let wall_consumed_s = self.wall_elapsed_total();
        BudgetSummary {
            max_evals: self.max_evals,
            evals_used: self.evals_used,
            evals_remaining: self.evals_remaining(),
            verification_evals: self.verification_evals,
            failed_trial_evals: self.failed_trial_evals,
            effective_wall_budget_s: self.wall_budget_s,
            wall_consumed_s,
            wall_remaining_s: (self.wall_budget_s - wall_consumed_s).max(0.0),
            effective_mem_budget_bytes: self.effective_mem_budget_bytes,
            estimated_mem_bytes: self.estimated_mem_bytes,
        }
    }

    // An attempt consumes its slot even if the solver returns too late.
    // A result exactly on the deadline counts, but cannot start another call.
    fn finish_eval<T, ErrT>(&mut self, result: std::result::Result<T, ErrT>) -> Guarded<T, ErrT> {
        let elapsed = self.wall_elapsed_total();
        if elapsed > self.wall_budget_s || (result.is_err() && elapsed >= self.wall_budget_s) {
            self.failed_trial_evals += 1;
            return Guarded::Stopped(BudgetStop::WallExhausted);
        }
        match result {
            Ok(out) => Guarded::Ok(out),
            Err(e) => {
                self.failed_trial_evals += 1;
                Guarded::Err(e)
            }
        }
    }

    fn spend_design(
        &mut self,
        study: &AdmittedStudy,
        x: &[f64],
        discrete: &[usize],
        is_verification: bool,
    ) -> Guarded<
        (
            DesignEvalPoint,
            Option<(AdmittedAssembly, StudyEvalOutcome)>,
        ),
        Failure,
    > {
        let cost = study.spec.scenarios.len().max(1);
        if let Err(stop) = self.check_eval_budget_for(cost) {
            return Guarded::Stopped(stop);
        }
        self.evals_used += cost;
        self.evals_used_this_call += cost;
        if is_verification {
            self.verification_evals += cost;
        }
        let result = self.eval.evaluate_design(study, x, discrete);
        if let Ok((ref pt, ref art)) = result {
            let st = pt.steps.max(1) as u64;
            let unk = art.as_ref().map_or(1u64, |(_, o)| o.unknowns.max(1) as u64);
            let mult = cost as u64;
            let eval_steps = st.saturating_mul(mult);
            self.total_steps = self.total_steps.saturating_add(eval_steps);
            self.total_unknown_steps = self
                .total_unknown_steps
                .saturating_add(eval_steps.saturating_mul(unk));
            self.fine_unit_steps = st;
            self.fine_unit_unknowns = unk;
        }
        self.finish_eval(result)
    }

    fn spend_probe_adjoint(
        &mut self,
        study: &AdmittedStudy,
        x: &[f64],
        discrete: &[usize],
        probe: &str,
        stat: ProbeStatistic,
        is_verification: bool,
    ) -> Guarded<(f64, Vec<f64>), String> {
        if let Err(stop) = self.check_eval_budget() {
            return Guarded::Stopped(stop);
        }
        self.evals_used += 1;
        self.evals_used_this_call += 1;
        if is_verification {
            self.verification_evals += 1;
        }
        let result = self
            .eval
            .evaluate_probe_adjoint(study, x, discrete, probe, stat);
        self.finish_eval(result)
    }

    fn spend_uq_tangent_adjoint(
        &mut self,
        study: &AdmittedStudy,
        x_cont: &[f64],
        card_params: &[CardUncertaintyParam],
        probe: &str,
        stat: ProbeStatistic,
        is_verification: bool,
    ) -> Guarded<(f64, Vec<f64>), String> {
        if let Err(stop) = self.check_eval_budget() {
            return Guarded::Stopped(stop);
        }
        self.evals_used += 1;
        self.evals_used_this_call += 1;
        if is_verification {
            self.verification_evals += 1;
        }
        let result = self
            .eval
            .evaluate_uq_tangent_adjoint(study, x_cont, card_params, probe, stat);
        self.finish_eval(result)
    }

    fn spend_uq(
        &mut self,
        study: &AdmittedStudy,
        x_cont: &[f64],
        card_edits: &BTreeMap<(ContentHash, ClaimId), f64>,
        probe: &str,
        stat: ProbeStatistic,
        is_verification: bool,
    ) -> Guarded<(f64, String, Option<f64>), Failure> {
        if let Err(stop) = self.check_eval_budget() {
            return Guarded::Stopped(stop);
        }
        self.evals_used += 1;
        self.evals_used_this_call += 1;
        if is_verification {
            self.verification_evals += 1;
        }
        let result = self
            .eval
            .evaluate_uq(study, x_cont, card_edits, probe, stat);
        self.finish_eval(result)
    }
}

/// Complete KKT optimality residuals bound strictly to a specific
/// `(design_x, discrete, multipliers, rho)` state.
#[derive(Debug, Clone)]
pub(super) struct KktState {
    pub(super) design_x: Vec<f64>,
    pub(super) discrete: Vec<usize>,
    pub(super) multipliers: Vec<f64>,
    pub(super) rho: f64,
    pub(super) stationarity: f64,
    pub(super) primal_feasibility: f64,
    pub(super) dual_sign: f64,
    pub(super) complementarity: f64,
    pub(super) max_residual: f64,
    pub(super) converged: bool,
}

/// Summary of an unaccepted line-search trial candidate (explicitly separated from
/// accepted incumbents and terminal iterates; never promoted to `best_point`).
#[derive(Debug, Clone)]
pub(super) struct RejectedTrial {
    pub(super) iter: usize,
    pub(super) x: Vec<f64>,
    pub(super) discrete: Vec<usize>,
    pub(super) scalar_objective: f64,
    pub(super) max_violation: f64,
    pub(super) feasible: bool,
    pub(super) al_value: f64,
    pub(super) reason: String,
}

/// One retained accepted design optimization iterate.
#[derive(Debug, Clone)]
pub(super) struct DesignIterate {
    pub(super) iter: usize,
    pub(super) evals_used: usize,
    pub(super) x: Vec<f64>,
    pub(super) discrete: Vec<usize>,
    pub(super) raw_objective_qoi: f64,
    pub(super) scalar_objective: f64,
    pub(super) max_violation: f64,
    pub(super) feasible: bool,
    pub(super) kkt_residual: Option<f64>,
    pub(super) kkt_state: Option<KktState>,
    pub(super) step_norm: f64,
    pub(super) energy_residual_j: Option<f64>,
    pub(super) worst_scenario: Option<String>,
}

/// One paid-for DFO Nelder-Mead evaluation retained for exact zero-re-evaluation
/// simplex reconstruction across `--resume` boundaries (`3gc12.17.5`).
#[derive(Debug, Clone, PartialEq)]
pub(super) struct DfoReplayEntry {
    pub(super) coords: Vec<f64>,
    pub(super) merit: f64,
}

/// Resumable state retained across `--budget <N>` / `--resume` invocations.
#[derive(Debug, Clone)]
pub(super) struct DesignCheckpoint {
    pub(super) study_id: String,
    pub(super) solver_used: String,
    pub(super) adjoint_refusal_reason: Option<String>,
    pub(super) gradient_verification: Option<VerifiedGradientRecord>,
    pub(super) probe_gradient_verifications: Vec<ProbeGradientVerification>,
    pub(super) x_cur: Vec<f64>,
    pub(super) discrete_cur: Vec<usize>,
    /// Already-evaluated forward point at `(x_cur, discrete_cur)` so `--resume`
    /// never re-evaluates the accepted point or charges an extra evaluation.
    pub(super) cur_pt: Option<DesignEvalPoint>,
    pub(super) multipliers: Vec<f64>,
    pub(super) rho: f64,
    /// Outer augmented-Lagrangian update count carried across resume.
    pub(super) outer_updates: usize,
    /// Previous outer feasibility/complementarity scale carried across resume.
    pub(super) prev_outer_kkt: Option<f64>,
    /// Previous accepted continuous iterate for Barzilai-Borwein step sizing.
    pub(super) prev_x: Option<Vec<f64>>,
    /// Previous augmented-Lagrangian gradient for Barzilai-Borwein step sizing.
    pub(super) prev_grad: Option<Vec<f64>>,
    /// Cached AL gradient at `(x_cur, multipliers, rho)` to avoid redundant adjoint solves.
    pub(super) cached_al_grad: Option<Vec<f64>>,
    /// Cached true Lagrangian gradient at `(x_cur, multipliers)` paired with `cached_al_grad`.
    pub(super) cached_lag_grad: Option<Vec<f64>>,
    /// Active discrete combination index for DFO Nelder-Mead continuation.
    pub(super) dfo_combo_idx: usize,
    /// Ordered paid-for evaluations in the active DFO combo for exact simplex replay.
    pub(super) dfo_combo_entries: Vec<DfoReplayEntry>,
    pub(super) completed_iters: usize,
    pub(super) evals_used: usize,
    pub(super) verification_evals: usize,
    pub(super) failed_trial_evals: usize,
    pub(super) rejected_trial_count: usize,
    pub(super) last_rejected_trial: Option<RejectedTrial>,
    pub(super) iterates: Vec<DesignIterate>,
    pub(super) best_point: Option<DesignEvalPoint>,
    /// KKT state strictly bound to `best_point` (never borrowed from a different terminal iterate).
    pub(super) incumbent_kkt: Option<KktState>,
    /// Cumulative solver time-steps executed across all evaluations of this study.
    pub(super) total_steps: u64,
    /// Cumulative solver unknown-steps (`sum(steps * unknowns)`) across all evaluations.
    pub(super) total_unknown_steps: u64,
    /// Steps taken by one fine-resolution evaluation.
    pub(super) fine_unit_steps: u64,
    /// State unknowns per fine-resolution evaluation.
    pub(super) fine_unit_unknowns: u64,
    /// Resumable live multifidelity race state (`--multifidelity-prune`, bead `.29.13`).
    pub(super) multifidelity: Option<super::multifidelity::MultifidelityRaceState>,
}

/// Resumable state retained across `--budget <N>` / `--resume` invocations for
/// physically resumable UQ methods (`lhs`, `qmc`, `anytime-pass-prob`).
/// Atomic `tangent` UQ yields `None` and is explicitly refused on `--resume`.
#[derive(Debug, Clone)]
pub(super) struct UqCheckpoint {
    pub(super) study_id: String,
    pub(super) method: String,
    pub(super) uq_dim: usize,
    pub(super) samples_planned: usize,
    pub(super) replicates: usize,
    pub(super) samples_per_replicate: usize,
    pub(super) samples_completed: usize,
    pub(super) evals_used: usize,
    pub(super) verification_evals: usize,
    pub(super) failed_trial_evals: usize,
    pub(super) unit: String,
    pub(super) max_energy_residual_j: Option<f64>,
    pub(super) sample_values: Vec<f64>,
    /// BLAKE3-checksummed native `fs-uq` checkpoint bytes (`LhsExecution::checkpoint` /
    /// `QmcExecution::checkpoint`) bound to `study.study_id`, plan, and replicate partition.
    pub(super) native_uq_bytes: Option<Vec<u8>>,
}

/// Complete output of one design study invocation (completed, paused, or budget-exhausted).
pub(super) struct DesignRunOutcome {
    pub(super) status: &'static str,
    pub(super) stop_reason: String,
    pub(super) checkpoint: DesignCheckpoint,
    pub(super) optimum_budget: Option<BudgetEvalOut>,
    /// Explicitly identifies which design point received the 8-term QoI uncertainty budget
    /// (`Some("accepted-incumbent")` when evaluated at `checkpoint.best_point`, else `None`).
    pub(super) optimum_budget_target: Option<&'static str>,
    /// Extra forward solve for a retained winner, separate from optimizer trials.
    pub(super) incumbent_rebuilt: bool,
    pub(super) budget: BudgetSummary,
    /// Four-step [`fs_opt::GoodhartGuard`] anti-Goodhart assessment on the candidate optimum.
    pub(super) goodhart: GoodhartAssessment,
    /// Pruning mode label (`"exhaustive"`, `"multifidelity"`, or `"multifidelity-audit"`).
    pub(super) pruning_mode: &'static str,
    /// Live multifidelity race report when run under `--multifidelity-prune`.
    pub(super) multifidelity_report: Option<super::multifidelity::MultifidelityRaceReport>,
}

/// Complete output of one uncertainty study invocation.
#[derive(Debug, Clone)]
pub(super) struct UqRunOutcome {
    pub(super) uq_semantics_version: u32,
    pub(super) status: &'static str,
    pub(super) stop_reason: String,
    pub(super) method: String,
    pub(super) probe: String,
    pub(super) stat: String,
    pub(super) unit: String,
    pub(super) parameters: Vec<(String, f64, f64, String)>,
    pub(super) samples_completed: usize,
    pub(super) samples_planned: usize,
    /// QoI value at the declared `:initial` point when evaluated (distinct from distribution mean).
    pub(super) nominal_value: Option<f64>,
    /// Deterministic requirement pass/fail verdict at the nominal point (never conflated with probability).
    pub(super) nominal_compliant: Option<bool>,
    pub(super) mean: f64,
    /// Model variance `Var(Y)` (`NaN` -> `null` when undefined, e.g., `< 2` empirical draws).
    pub(super) variance: f64,
    /// Model spread `sqrt(Var(Y))` (`NaN` -> `null` when undefined).
    pub(super) std_dev: f64,
    /// Sampling estimator standard error of the mean (`None` for deterministic tangent or `< 2` replicates/draws).
    pub(super) standard_error: Option<f64>,
    pub(super) standard_error_reason: Option<String>,
    pub(super) min: f64,
    pub(super) max: f64,
    pub(super) q05: Option<f64>,
    pub(super) q50: Option<f64>,
    pub(super) q95: Option<f64>,
    pub(super) tail_quantiles_reason: Option<String>,
    pub(super) compliance_prob: Option<f64>,
    pub(super) compliance_prob_model: Option<String>,
    pub(super) anytime_cs: Option<AnytimeEstimate>,
    pub(super) tangent_verification: Option<VerifiedGradientRecord>,
    pub(super) sample_values: Vec<f64>,
    pub(super) max_energy_residual_j: Option<f64>,
    pub(super) budget: BudgetSummary,
    /// Resumable UQ state for `lhs`/`qmc`/`anytime-pass-prob`; `None` for atomic `tangent`.
    pub(super) checkpoint: Option<UqCheckpoint>,
}

/// Execute or resume a design study over an admitted assembly using the live physics path.
pub(super) fn run_design_study(
    study: &AdmittedStudy,
    resume_from: Option<DesignCheckpoint>,
    step_limit_this_invocation: Option<usize>,
    consumed_wall_s: f64,
    wall_elapsed_fn: &dyn Fn() -> f64,
) -> Result<DesignRunOutcome> {
    let gate = std::sync::Arc::new(CancelGate::new_clock_free());
    let remaining = study.effective_wall_budget_s - consumed_wall_s - wall_elapsed_fn();
    crate::assembly_run::with_wall_limit(&gate, remaining, || {
        run_design_study_with_evaluator(
            study,
            resume_from,
            step_limit_this_invocation,
            consumed_wall_s,
            wall_elapsed_fn,
            &mut LiveStudyEvaluator(gate.clone()),
        )
    })
}

/// Execute or resume a design study through an explicit `StudyEvaluator`.
#[allow(clippy::too_many_lines)]
pub(super) fn run_design_study_with_evaluator<E: StudyEvaluator>(
    study: &AdmittedStudy,
    resume_from: Option<DesignCheckpoint>,
    step_limit_this_invocation: Option<usize>,
    consumed_wall_s: f64,
    wall_elapsed_fn: &dyn Fn() -> f64,
    evaluator: &mut E,
) -> Result<DesignRunOutcome> {
    let n = study.spec.continuous_vars.len();
    let m = study.spec.constraints.len();
    let lo: Vec<f64> = study
        .spec
        .continuous_vars
        .iter()
        .map(|v| v.lower.value)
        .collect();
    let hi: Vec<f64> = study
        .spec
        .continuous_vars
        .iter()
        .map(|v| v.upper.value)
        .collect();
    let x_init: Vec<f64> = study
        .spec
        .continuous_vars
        .iter()
        .map(|v| v.initial.value)
        .collect();
    let d_init: Vec<usize> = study
        .spec
        .discrete_vars
        .iter()
        .map(|v| v.initial_index)
        .collect();

    // Validate resumed checkpoint identity, capabilities, dimensions, and cursors
    // BEFORE doing any work or checking mutable wall/eval state (`3gc12.17.5`).
    if let Some(prev) = &resume_from {
        validate_design_checkpoint(study, prev, &lo, &hi)?;
    }

    let (prior_evals, prior_verif, prior_failed) = resume_from.as_ref().map_or((0, 0, 0), |c| {
        (c.evals_used, c.verification_evals, c.failed_trial_evals)
    });
    let mut guard = BudgetGuard::new(
        evaluator,
        study,
        prior_evals,
        prior_verif,
        prior_failed,
        None,
        consumed_wall_s,
        wall_elapsed_fn,
    );
    if let Some(prev) = &resume_from {
        guard.total_steps = prev.total_steps;
        guard.total_unknown_steps = prev.total_unknown_steps;
        guard.fine_unit_steps = prev.fine_unit_steps;
        guard.fine_unit_unknowns = prev.fine_unit_unknowns;
    }

    if guard.wall_exhausted() {
        let ckpt = resume_from.unwrap_or_else(|| DesignCheckpoint {
            study_id: study.study_id.to_hex(),
            solver_used: match study.spec.optimizer.method {
                OptimizerMethod::Adjoint => "adjoint-projected-al".to_owned(),
                OptimizerMethod::Dfo => "fs-dfo-nelder-mead".to_owned(),
                OptimizerMethod::Doe => "fs-uq-lhs-doe".to_owned(),
                OptimizerMethod::Auto => {
                    if !study.spec.scenarios.is_empty() || !study.adjoint_granted {
                        "fs-dfo-nelder-mead".to_owned()
                    } else {
                        "adjoint-projected-al".to_owned()
                    }
                }
            },
            adjoint_refusal_reason: None,
            gradient_verification: None,
            probe_gradient_verifications: Vec::new(),
            x_cur: x_init,
            discrete_cur: d_init,
            cur_pt: None,
            multipliers: vec![0.0_f64; m],
            rho: 0.0,
            outer_updates: 0,
            prev_outer_kkt: None,
            prev_x: None,
            prev_grad: None,
            cached_al_grad: None,
            cached_lag_grad: None,
            dfo_combo_idx: 0,
            dfo_combo_entries: Vec::new(),
            completed_iters: 0,
            evals_used: guard.evals_used,
            verification_evals: guard.verification_evals,
            failed_trial_evals: guard.failed_trial_evals,
            rejected_trial_count: 0,
            last_rejected_trial: None,
            iterates: Vec::new(),
            best_point: None,
            incumbent_kkt: None,
            total_steps: guard.total_steps,
            total_unknown_steps: guard.total_unknown_steps,
            fine_unit_steps: guard.fine_unit_steps,
            fine_unit_unknowns: guard.fine_unit_unknowns,
            multifidelity: None,
        });
        let budget = guard.summary();
        let goodhart = evaluate_design_goodhart(
            &study.spec.name,
            "budget-exhausted",
            "wall-time budget exhausted",
            &lo,
            &hi,
            ckpt.iterates.first().map(|r| r.scalar_objective),
            ckpt.best_point.as_ref(),
            None,
            0,
            true,
            |_| Ok(None),
        );
        return Ok(DesignRunOutcome {
            status: "budget-exhausted",
            stop_reason: "wall-time budget exhausted".to_owned(),
            checkpoint: ckpt,
            optimum_budget: None,
            optimum_budget_target: None,
            incumbent_rebuilt: false,
            budget,
            goodhart,
            pruning_mode: "exhaustive",
            multifidelity_report: None,
        });
    }

    // Initialize or restore checkpoint state.
    let mut ckpt = if let Some(prev) = resume_from {
        prev
    } else {
        match select_design_solver(study, &x_init, &d_init, &mut guard)? {
            SolverSelection::Selected {
                solver_used,
                adjoint_refusal_reason,
                gradient_verification,
                probe_gradient_verifications,
            } => DesignCheckpoint {
                study_id: study.study_id.to_hex(),
                solver_used,
                adjoint_refusal_reason,
                gradient_verification,
                probe_gradient_verifications,
                x_cur: x_init,
                discrete_cur: d_init,
                cur_pt: None,
                multipliers: vec![0.0_f64; m],
                rho: 0.0,
                outer_updates: 0,
                prev_outer_kkt: None,
                prev_x: None,
                prev_grad: None,
                cached_al_grad: None,
                cached_lag_grad: None,
                dfo_combo_idx: 0,
                dfo_combo_entries: Vec::new(),
                completed_iters: 0,
                evals_used: guard.evals_used,
                verification_evals: guard.verification_evals,
                failed_trial_evals: guard.failed_trial_evals,
                rejected_trial_count: 0,
                last_rejected_trial: None,
                iterates: Vec::new(),
                best_point: None,
                incumbent_kkt: None,
                total_steps: guard.total_steps,
                total_unknown_steps: guard.total_unknown_steps,
                fine_unit_steps: guard.fine_unit_steps,
                fine_unit_unknowns: guard.fine_unit_unknowns,
                multifidelity: None,
            },
            SolverSelection::Stopped {
                status,
                stop_reason,
                gradient_verification,
                probe_gradient_verifications,
            } => {
                let ckpt = DesignCheckpoint {
                    study_id: study.study_id.to_hex(),
                    solver_used: "adjoint-projected-al".to_owned(),
                    adjoint_refusal_reason: Some(stop_reason.clone()),
                    gradient_verification,
                    probe_gradient_verifications,
                    x_cur: x_init,
                    discrete_cur: d_init,
                    cur_pt: None,
                    multipliers: vec![0.0_f64; m],
                    rho: 0.0,
                    outer_updates: 0,
                    prev_outer_kkt: None,
                    prev_x: None,
                    prev_grad: None,
                    cached_al_grad: None,
                    cached_lag_grad: None,
                    dfo_combo_idx: 0,
                    dfo_combo_entries: Vec::new(),
                    completed_iters: 0,
                    evals_used: guard.evals_used,
                    verification_evals: guard.verification_evals,
                    failed_trial_evals: guard.failed_trial_evals,
                    rejected_trial_count: 0,
                    last_rejected_trial: None,
                    iterates: Vec::new(),
                    best_point: None,
                    incumbent_kkt: None,
                    total_steps: guard.total_steps,
                    total_unknown_steps: guard.total_unknown_steps,
                    fine_unit_steps: guard.fine_unit_steps,
                    fine_unit_unknowns: guard.fine_unit_unknowns,
                    multifidelity: None,
                };
                let budget = guard.summary();
                let goodhart = evaluate_design_goodhart(
                    &study.spec.name,
                    status,
                    &stop_reason,
                    &lo,
                    &hi,
                    ckpt.iterates.first().map(|r| r.scalar_objective),
                    ckpt.best_point.as_ref(),
                    None,
                    0,
                    guard.wall_exhausted(),
                    |_| Ok(None),
                );
                return Ok(DesignRunOutcome {
                    status,
                    stop_reason,
                    checkpoint: ckpt,
                    optimum_budget: None,
                    optimum_budget_target: None,
                    incumbent_rebuilt: false,
                    budget,
                    goodhart,
                    pruning_mode: "exhaustive",
                    multifidelity_report: None,
                });
            }
        }
    };

    let mut best_artifacts: Option<(AdmittedAssembly, StudyEvalOutcome)> = None;

    let (status, stop_reason) = if ckpt.solver_used == "adjoint-projected-al" {
        run_adjoint_projected_al(
            study,
            &lo,
            &hi,
            &mut ckpt,
            step_limit_this_invocation,
            &mut guard,
            &mut best_artifacts,
        )?
    } else if ckpt.solver_used == "fs-uq-lhs-doe" {
        run_doe_sweep(
            study,
            &lo,
            &hi,
            &mut ckpt,
            step_limit_this_invocation,
            &mut guard,
            &mut best_artifacts,
        )?
    } else if n == 0 {
        guard.call_eval_limit = step_limit_this_invocation;
        run_discrete_only_sweep(
            study,
            &mut ckpt,
            step_limit_this_invocation,
            &mut guard,
            &mut best_artifacts,
        )?
    } else {
        guard.call_eval_limit = step_limit_this_invocation;
        run_dfo_nelder_mead(study, &lo, &hi, &mut ckpt, &mut guard, &mut best_artifacts)?
    };

    ckpt.evals_used = guard.evals_used;
    ckpt.verification_evals = guard.verification_evals;
    ckpt.failed_trial_evals = guard.failed_trial_evals;

    // On completion, evaluate the full 8-term QoI verdict table at the optimum
    // using the already-computed optimum artifacts (zero extra design evaluations!).
    // When the incumbent came from an earlier resumed invocation, re-materialize its
    // verdict table via `evaluate_optimum_budget_at_best` without charging an extra
    // design evaluation so split and uninterrupted runs report identical `evals_used`.
    let has_requirements =
        !study.base_assembly.requirements.is_empty() || !study.spec.constraints.is_empty();
    let mut incumbent_rebuilt = false;
    let optimum_budget = if status == "completed"
        && has_requirements
        && !guard.wall_exhausted()
        && let Some(best) = &ckpt.best_point
    {
        let wall_now = guard.wall_elapsed_total();
        if let Some((opt_asm, opt_eval)) = best_artifacts {
            guard.eval.evaluate_optimum_budget(
                &opt_asm,
                study.spec.analysis,
                &opt_eval,
                wall_now,
            )?
        } else {
            incumbent_rebuilt = true;
            guard
                .eval
                .evaluate_optimum_budget_at_best(study, best, wall_now)?
        }
    } else {
        None
    };

    ckpt.evals_used = guard.evals_used;
    ckpt.verification_evals = guard.verification_evals;
    ckpt.failed_trial_evals = guard.failed_trial_evals;
    ckpt.total_steps = guard.total_steps;
    ckpt.total_unknown_steps = guard.total_unknown_steps;
    ckpt.fine_unit_steps = guard.fine_unit_steps;
    ckpt.fine_unit_unknowns = guard.fine_unit_unknowns;
    let optimum_budget_target = optimum_budget.as_ref().map(|_| "accepted-incumbent");
    let budget = guard.summary();
    let (status, stop_reason) = if status == "completed" && budget.wall_remaining_s <= 0.0 {
        ("budget-exhausted", "wall-time budget exhausted".to_owned())
    } else {
        (status, stop_reason)
    };
    let initial_scalar = ckpt.iterates.first().map(|r| r.scalar_objective);
    let best_discrete = ckpt
        .best_point
        .as_ref()
        .map_or_else(Vec::new, |b| b.discrete.clone());
    let wall_exhausted_now = guard.wall_exhausted() || budget.wall_remaining_s <= 0.0;
    let goodhart = evaluate_design_goodhart(
        &study.spec.name,
        status,
        &stop_reason,
        &lo,
        &hi,
        initial_scalar,
        ckpt.best_point.as_ref(),
        optimum_budget.as_ref().map(|(qb, _, _)| qb),
        budget.evals_remaining,
        wall_exhausted_now,
        |probe_x| {
            if guard.wall_exhausted() {
                return Ok(None);
            }
            guard
                .eval
                .probe_goodhart_perturbation(study, probe_x, &best_discrete)
                .map_err(|e| format!("{}: {}", e.code, e.message))
        },
    );

    Ok(DesignRunOutcome {
        status,
        stop_reason,
        checkpoint: ckpt,
        optimum_budget,
        optimum_budget_target,
        incumbent_rebuilt,
        budget,
        goodhart,
        pruning_mode: "exhaustive",
        multifidelity_report: None,
    })
}

/// Deterministic lifetime per-combo evaluation allocation across discrete combos,
/// independent of per-invocation `--budget` splits (`3gc12.17.5`).
fn dfo_combo_budget(dfo_total_budget: usize, num_combos: usize, combo_idx: usize) -> usize {
    let k = num_combos.max(1);
    let base = dfo_total_budget / k;
    let rem = dfo_total_budget % k;
    base + usize::from(combo_idx < rem)
}

/// Strictly validate identity, capabilities, dimensions, bounds, and cursors on
/// any resumed `DesignCheckpoint` before consuming budget (`3gc12.17.5`).
#[allow(clippy::too_many_lines)]
pub(super) fn validate_design_checkpoint(
    study: &AdmittedStudy,
    ckpt: &DesignCheckpoint,
    lo: &[f64],
    hi: &[f64],
) -> Result<()> {
    let expected_id = study.study_id.to_hex();
    if ckpt.study_id != expected_id {
        return Err(Failure::refused(
            "cli-assembly-study-resume-identity",
            format!(
                "design checkpoint study_id `{}` does not match reconstructed study `{expected_id}`",
                ckpt.study_id
            ),
        ));
    }
    if ckpt.solver_used == "adjoint-projected-al" && !study.adjoint_granted {
        return Err(Failure::refused(
            "cli-assembly-study-capability",
            "resumed adjoint checkpoint lacks required `fs-adjoint`/model `assembly.adjoint` capability",
        ));
    }
    if ckpt.solver_used == "fs-dfo-nelder-mead" && !study.dfo_granted {
        return Err(Failure::refused(
            "cli-assembly-study-capability",
            "resumed DFO checkpoint lacks required `fs-dfo` capability",
        ));
    }
    if ckpt.solver_used == "fs-uq-lhs-doe" && !study.uq_granted {
        return Err(Failure::refused(
            "cli-assembly-study-capability",
            "resumed DOE checkpoint lacks required `fs-uq` capability",
        ));
    }
    if ckpt.solver_used != "adjoint-projected-al"
        && ckpt.solver_used != "fs-dfo-nelder-mead"
        && ckpt.solver_used != "fs-uq-lhs-doe"
        && ckpt.solver_used != super::multifidelity::MULTIFIDELITY_SOLVER_NAME
    {
        return Err(Failure::refused(
            "cli-assembly-study-resume",
            format!("unrecognized checkpoint solver `{}`", ckpt.solver_used),
        ));
    }

    let n = study.spec.continuous_vars.len();
    let d = study.spec.discrete_vars.len();
    let m = study.spec.constraints.len();
    let check_discrete = |disc: &[usize], label: &str| -> Result<()> {
        if disc.len() != d {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                format!(
                    "checkpoint `{label}` discrete dimension {} != admitted {d}",
                    disc.len()
                ),
            ));
        }
        for (i, &idx) in disc.iter().enumerate() {
            if idx >= study.spec.discrete_vars[i].option_paths.len() {
                return Err(Failure::refused(
                    "cli-assembly-study-resume",
                    format!(
                        "checkpoint `{label}` discrete index {idx} out of bounds for variable `{}`",
                        study.spec.discrete_vars[i].name
                    ),
                ));
            }
        }
        Ok(())
    };
    let check_point = |pt: &DesignEvalPoint, label: &str| -> Result<()> {
        if pt.x.len() != n || pt.x.iter().any(|v| !v.is_finite()) {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                format!("checkpoint `{label}` continuous coordinates invalid or wrong dimension"),
            ));
        }
        check_discrete(&pt.discrete, label)?;
        if pt.constraint_values.len() != m || pt.constraint_violations.len() != m {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                format!("checkpoint `{label}` constraint dimension != admitted {m}"),
            ));
        }
        let mut violation = 0.0_f64;
        for ((c, &value), &residual) in study
            .spec
            .constraints
            .iter()
            .zip(&pt.constraint_values)
            .zip(&pt.constraint_violations)
        {
            if residual != super::eval::constraint_residual(c, value) || !residual.is_finite() {
                return Err(Failure::refused(
                    "cli-assembly-study-resume-corrupt",
                    format!(
                        "checkpoint `{label}` disagrees with constraint `{}`",
                        c.name
                    ),
                ));
            }
            violation = violation.max(residual);
        }
        if pt.max_violation != violation || pt.feasible != (violation == 0.0) {
            return Err(Failure::refused(
                "cli-assembly-study-resume-corrupt",
                format!(
                    "checkpoint `{label}` has inconsistent nominal feasibility. Run the study afresh."
                ),
            ));
        }
        if !pt.raw_objective_qoi.is_finite()
            || !pt.scalar_objective.is_finite()
            || !pt.max_violation.is_finite()
        {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                format!("checkpoint `{label}` contains non-finite objective or violation"),
            ));
        }
        Ok(())
    };

    if ckpt.x_cur.len() != n {
        return Err(Failure::refused(
            "cli-assembly-study-resume",
            format!(
                "checkpoint `x_cur` dimension {} != admitted {n}",
                ckpt.x_cur.len()
            ),
        ));
    }
    for j in 0..n {
        let v = ckpt.x_cur[j];
        let span = (hi[j] - lo[j]).abs().max(1.0);
        if !v.is_finite() || v < lo[j] - 1.0e-12 * span || v > hi[j] + 1.0e-12 * span {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                format!(
                    "checkpoint `x_cur[{j}]` = {v} lies outside admitted bounds [{}, {}]",
                    lo[j], hi[j]
                ),
            ));
        }
    }
    check_discrete(&ckpt.discrete_cur, "discrete_cur")?;
    if ckpt.multipliers.len() != m || ckpt.multipliers.iter().any(|v| !v.is_finite()) {
        return Err(Failure::refused(
            "cli-assembly-study-resume",
            format!(
                "checkpoint `multipliers` dimension {} != admitted {m} or non-finite",
                ckpt.multipliers.len()
            ),
        ));
    }
    if !ckpt.rho.is_finite() || ckpt.rho < 0.0 {
        return Err(Failure::refused(
            "cli-assembly-study-resume",
            format!("checkpoint `rho` ({}) is invalid", ckpt.rho),
        ));
    }
    if ckpt.evals_used > study.spec.max_evals {
        return Err(Failure::refused(
            "cli-assembly-study-resume",
            format!(
                "checkpoint `evals_used` ({}) exceeds admitted `max_evals` ({})",
                ckpt.evals_used, study.spec.max_evals
            ),
        ));
    }
    if ckpt.verification_evals > ckpt.evals_used || ckpt.failed_trial_evals > ckpt.evals_used {
        return Err(Failure::refused(
            "cli-assembly-study-resume",
            format!(
                "checkpoint verification ({}) or failed ({}) evals exceed evals_used ({})",
                ckpt.verification_evals, ckpt.failed_trial_evals, ckpt.evals_used
            ),
        ));
    }
    if let Some(pt) = &ckpt.cur_pt {
        check_point(pt, "cur_pt")?;
        if !same_design_point(pt, &ckpt.x_cur, &ckpt.discrete_cur) {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                "checkpoint `cur_pt` coordinates disagree with `(x_cur, discrete_cur)`",
            ));
        }
    }
    if let Some(bp) = &ckpt.best_point {
        check_point(bp, "best_point")?;
    }
    if let Some(ks) = &ckpt.incumbent_kkt {
        if ks.design_x.len() != n || ks.multipliers.len() != m {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                "checkpoint `incumbent_kkt` dimension mismatch",
            ));
        }
        check_discrete(&ks.discrete, "incumbent_kkt")?;
        if let Some(bp) = &ckpt.best_point
            && !same_design_point(bp, &ks.design_x, &ks.discrete)
        {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                "checkpoint `incumbent_kkt` is not bound to `best_point`",
            ));
        }
    }
    let mut prev_iter = 0usize;
    let mut prev_evals = 0usize;
    for (idx, r) in ckpt.iterates.iter().enumerate() {
        if r.x.len() != n || r.x.iter().any(|v| !v.is_finite()) {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                format!("checkpoint iterate {idx} continuous dimension mismatch"),
            ));
        }
        check_discrete(&r.discrete, "iterate")?;
        if r.max_violation < 0.0 || r.feasible != (r.max_violation == 0.0) {
            return Err(Failure::refused(
                "cli-assembly-study-resume-corrupt",
                format!(
                    "iterate {idx} has inconsistent nominal feasibility. Run the study afresh."
                ),
            ));
        }
        if idx > 0 && (r.iter < prev_iter || r.evals_used < prev_evals) {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                format!("checkpoint iterate {idx} cursor is non-monotonic"),
            ));
        }
        if r.evals_used > ckpt.evals_used {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                format!(
                    "checkpoint iterate {idx} evals_used ({}) exceeds total evals_used ({})",
                    r.evals_used, ckpt.evals_used
                ),
            ));
        }
        if let Some(ks) = &r.kkt_state {
            if ks.design_x.len() != n || ks.multipliers.len() != m {
                return Err(Failure::refused(
                    "cli-assembly-study-resume",
                    format!("checkpoint iterate {idx} kkt_state dimension mismatch"),
                ));
            }
            check_discrete(&ks.discrete, "iterate.kkt_state")?;
        }
        prev_iter = r.iter;
        prev_evals = r.evals_used;
    }

    if ckpt.solver_used == "adjoint-projected-al" {
        if n == 0 {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                "adjoint checkpoint cannot target a zero-continuous-variable study",
            ));
        }
        if ckpt.dfo_combo_idx != 0 || !ckpt.dfo_combo_entries.is_empty() {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                "adjoint checkpoint carries unexpected DFO continuation state",
            ));
        }
        if ckpt.completed_iters > study.spec.optimizer.max_iters {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                format!(
                    "adjoint checkpoint completed_iters ({}) exceeds max_iters ({})",
                    ckpt.completed_iters, study.spec.optimizer.max_iters
                ),
            ));
        }
        if let Some(last) = ckpt.iterates.last()
            && last.iter > ckpt.completed_iters
        {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                format!(
                    "adjoint checkpoint iterate cursor ({}) exceeds completed_iters ({})",
                    last.iter, ckpt.completed_iters
                ),
            ));
        }
        if ckpt.prev_x.is_some() != ckpt.prev_grad.is_some() {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                "adjoint checkpoint has unpaired Barzilai-Borwein history (`prev_x`/`prev_grad`)",
            ));
        }
        if let Some(px) = &ckpt.prev_x
            && (px.len() != n || px.iter().any(|v| !v.is_finite()))
        {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                "adjoint checkpoint `prev_x` dimension or finiteness invalid",
            ));
        }
        if let Some(pg) = &ckpt.prev_grad
            && (pg.len() != n || pg.iter().any(|v| !v.is_finite()))
        {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                "adjoint checkpoint `prev_grad` dimension or finiteness invalid",
            ));
        }
        if ckpt.cached_al_grad.is_some() != ckpt.cached_lag_grad.is_some() {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                "adjoint checkpoint has unpaired cached gradients",
            ));
        }
        if let Some(ag) = &ckpt.cached_al_grad
            && (ag.len() != n || ag.iter().any(|v| !v.is_finite()))
        {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                "adjoint checkpoint `cached_al_grad` dimension or finiteness invalid",
            ));
        }
        if let Some(lg) = &ckpt.cached_lag_grad
            && (lg.len() != n || lg.iter().any(|v| !v.is_finite()))
        {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                "adjoint checkpoint `cached_lag_grad` dimension or finiteness invalid",
            ));
        }
        if let Some(pok) = ckpt.prev_outer_kkt
            && (!pok.is_finite() || pok < 0.0)
        {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                "adjoint checkpoint `prev_outer_kkt` is invalid",
            ));
        }
        if ckpt.cur_pt.is_none() && ckpt.gradient_verification.is_none() {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                "adjoint checkpoint stopped before completing gradient verification and cannot be resumed",
            ));
        }
        if (ckpt.completed_iters > 0 || !ckpt.iterates.is_empty())
            && (ckpt.cur_pt.is_none() || ckpt.rho <= 0.0)
        {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                "adjoint checkpoint with progress is missing `cur_pt` or positive penalty `rho`",
            ));
        }
    } else if ckpt.solver_used == super::multifidelity::MULTIFIDELITY_SOLVER_NAME {
        if ckpt.multifidelity.is_none() {
            return Err(Failure::refused(
                "cli-assembly-study-resume-corrupt",
                "multifidelity checkpoint is missing `multifidelity` race state",
            ));
        }
    } else if ckpt.solver_used == "fs-uq-lhs-doe" {
        if let Some(first) = ckpt.iterates.first()
            && first.discrete != discrete_combo(study, 0)
        {
            return Err(Failure::refused(
                "cli-assembly-study-resume-version",
                "DOE checkpoint did not start with the declared card choices. Run the study afresh.",
            ));
        }
        if ckpt.completed_iters != ckpt.iterates.len() {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                format!(
                    "DOE checkpoint completed_iters ({}) disagrees with retained iterates ({})",
                    ckpt.completed_iters,
                    ckpt.iterates.len()
                ),
            ));
        }
        if ckpt.dfo_combo_idx != 0 || !ckpt.dfo_combo_entries.is_empty() {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                "DOE checkpoint carries unexpected DFO simplex state",
            ));
        }
        if ckpt.evals_used < ckpt.verification_evals.saturating_add(ckpt.completed_iters) {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                format!(
                    "DOE checkpoint evals_used ({}) < verification ({}) + completed_iters ({})",
                    ckpt.evals_used, ckpt.verification_evals, ckpt.completed_iters
                ),
            ));
        }
    } else {
        let combo_count = study.discrete_combos;
        if let Some(first) = ckpt.iterates.first()
            && first.discrete != discrete_combo(study, 0)
        {
            return Err(Failure::refused(
                "cli-assembly-study-resume-version",
                "checkpoint did not start with the declared card choices. Run the study afresh.",
            ));
        }
        if n == 0 {
            if ckpt.completed_iters > combo_count || ckpt.iterates.len() != ckpt.completed_iters {
                return Err(Failure::refused(
                    "cli-assembly-study-resume",
                    format!(
                        "discrete sweep cursor mismatch: completed_iters={}, iterates={}, combos={combo_count}",
                        ckpt.completed_iters,
                        ckpt.iterates.len()
                    ),
                ));
            }
            if ckpt.dfo_combo_idx != 0 || !ckpt.dfo_combo_entries.is_empty() {
                return Err(Failure::refused(
                    "cli-assembly-study-resume",
                    "discrete-only checkpoint carries unexpected DFO simplex state",
                ));
            }
        } else {
            if ckpt.dfo_combo_idx > combo_count {
                return Err(Failure::refused(
                    "cli-assembly-study-resume",
                    format!(
                        "DFO checkpoint combo cursor {} exceeds {combo_count} discrete combinations",
                        ckpt.dfo_combo_idx
                    ),
                ));
            }
            if ckpt.completed_iters != ckpt.iterates.len() {
                return Err(Failure::refused(
                    "cli-assembly-study-resume",
                    format!(
                        "DFO checkpoint completed_iters ({}) disagrees with retained iterates ({})",
                        ckpt.completed_iters,
                        ckpt.iterates.len()
                    ),
                ));
            }
            if ckpt.evals_used < ckpt.verification_evals.saturating_add(ckpt.completed_iters) {
                return Err(Failure::refused(
                    "cli-assembly-study-resume",
                    format!(
                        "DFO checkpoint evals_used ({}) < verification ({}) + completed_iters ({})",
                        ckpt.evals_used, ckpt.verification_evals, ckpt.completed_iters
                    ),
                ));
            }
            if ckpt.dfo_combo_idx == combo_count {
                if !ckpt.dfo_combo_entries.is_empty() {
                    return Err(Failure::refused(
                        "cli-assembly-study-resume",
                        "completed DFO checkpoint carries trailing simplex replay entries",
                    ));
                }
            } else {
                let scenario_cost = study.spec.scenarios.len().max(1);
                let dfo_total =
                    study.spec.max_evals.saturating_sub(ckpt.verification_evals) / scenario_cost;
                let combo_budget = dfo_combo_budget(dfo_total, combo_count, ckpt.dfo_combo_idx);
                if ckpt.dfo_combo_entries.len() > combo_budget
                    || ckpt.dfo_combo_entries.len() > ckpt.completed_iters
                {
                    return Err(Failure::refused(
                        "cli-assembly-study-resume",
                        format!(
                            "DFO checkpoint replay entry count ({}) exceeds combo budget ({combo_budget}) or completed_iters ({})",
                            ckpt.dfo_combo_entries.len(),
                            ckpt.completed_iters
                        ),
                    ));
                }
                for (ei, entry) in ckpt.dfo_combo_entries.iter().enumerate() {
                    if entry.coords.len() != n
                        || entry.coords.iter().any(|v| !v.is_finite())
                        || !entry.merit.is_finite()
                    {
                        return Err(Failure::refused(
                            "cli-assembly-study-resume",
                            format!(
                                "DFO checkpoint replay entry {ei} has invalid coordinates or merit"
                            ),
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

enum SolverSelection {
    Selected {
        solver_used: String,
        adjoint_refusal_reason: Option<String>,
        gradient_verification: Option<VerifiedGradientRecord>,
        probe_gradient_verifications: Vec<ProbeGradientVerification>,
    },
    Stopped {
        status: &'static str,
        stop_reason: String,
        gradient_verification: Option<VerifiedGradientRecord>,
        probe_gradient_verifications: Vec<ProbeGradientVerification>,
    },
}

#[allow(clippy::too_many_lines)]
fn select_design_solver<E: StudyEvaluator>(
    study: &AdmittedStudy,
    x0: &[f64],
    d0: &[usize],
    guard: &mut BudgetGuard<'_, E>,
) -> Result<SolverSelection> {
    if study.spec.optimizer.method == OptimizerMethod::Dfo {
        return Ok(SolverSelection::Selected {
            solver_used: "fs-dfo-nelder-mead".to_owned(),
            adjoint_refusal_reason: Some(
                "derivative-free optimizer explicitly requested via `:method dfo`".to_owned(),
            ),
            gradient_verification: None,
            probe_gradient_verifications: Vec::new(),
        });
    }
    if study.spec.optimizer.method == OptimizerMethod::Doe {
        return Ok(SolverSelection::Selected {
            solver_used: "fs-uq-lhs-doe".to_owned(),
            adjoint_refusal_reason: Some(
                "space-filling Latin Hypercube DOE sweep explicitly requested via `:method doe`"
                    .to_owned(),
            ),
            gradient_verification: None,
            probe_gradient_verifications: Vec::new(),
        });
    }
    if !study.spec.scenarios.is_empty() {
        return Ok(SolverSelection::Selected {
            solver_used: "fs-dfo-nelder-mead".to_owned(),
            adjoint_refusal_reason: Some(
                "multi-scenario minimax operating-envelope objective is nonsmooth across declared scenarios; using authorized `fs-dfo` fallback"
                    .to_owned(),
            ),
            gradient_verification: None,
            probe_gradient_verifications: Vec::new(),
        });
    }

    if !study.adjoint_granted {
        // Preflight already guaranteed `dfo_granted` when `method == Auto` and `!adjoint_granted`.
        return Ok(SolverSelection::Selected {
            solver_used: "fs-dfo-nelder-mead".to_owned(),
            adjoint_refusal_reason: Some(
                "capability `fs-adjoint` (or model `assembly.adjoint`) not granted; using authorized `fs-dfo` fallback"
                    .to_owned(),
            ),
            gradient_verification: None,
            probe_gradient_verifications: Vec::new(),
        });
    }

    let obj =
        study.spec.objective.as_ref().ok_or_else(|| {
            Failure::refused("cli-assembly-study-admit", "study has no objective")
        })?;

    // Eligibility lowers the model without charging a solve. A timeout
    // during lowering says nothing about the model's differentiability.
    let constraints = study
        .spec
        .constraints
        .iter()
        .map(|c| (&c.probe, c.stat, Some(&c.name)));
    for (probe, stat, name) in std::iter::once((&obj.probe, obj.stat, None)).chain(constraints) {
        let result = guard
            .eval
            .check_adjoint_eligibility(study, x0, d0, probe, stat);
        if guard.wall_exhausted() {
            let (status, reason) = BudgetStop::WallExhausted.status_and_reason();
            return Ok(SolverSelection::Stopped {
                status,
                stop_reason: reason.to_owned(),
                gradient_verification: None,
                probe_gradient_verifications: Vec::new(),
            });
        }
        if let Err(reason) = result {
            let reason = match name {
                Some(name) => format!("constraint `{name}`: {reason}"),
                None => reason,
            };
            return fallback_or_refuse_adjoint(study, reason, None, Vec::new(), false);
        }
    }

    // 1. Objective adjoint gradient solve (charged explicitly as verification work).
    let (raw_q, dq_dx) = match guard.spend_probe_adjoint(study, x0, d0, &obj.probe, obj.stat, true)
    {
        Guarded::Ok(pair) => pair,
        Guarded::Stopped(stop) => {
            let (status, reason) = stop.status_and_reason();
            return Ok(SolverSelection::Stopped {
                status,
                stop_reason: reason.to_owned(),
                gradient_verification: None,
                probe_gradient_verifications: Vec::new(),
            });
        }
        Guarded::Err(reason) => {
            return fallback_or_refuse_adjoint(study, reason, None, Vec::new(), false);
        }
    };
    let (_, dj_dq) = scalarize_objective(obj, raw_q);
    let dj_dx: Vec<f64> = dq_dx.iter().map(|&g| dj_dq * g).collect();

    // 2. Verify objective AND EVERY inequality constraint against the unmodified forward
    //    evaluator via `fs_adjoint::verify_gradient`. Perturbed forward points `x0 ± eps*d`
    //    return all probe values simultaneously, so caching the exact unmodified forward
    //    `DesignEvalPoint` by coordinate bits verifies objective + all constraints with zero
    //    redundant forward re-evaluations while checking every signed derivative independently!
    let eps = 1.0e-5_f64;
    let tol = study.spec.optimizer.gradient_tol;
    let (dirs, dir_scales) = objective_verification_directions_with_scales(study, x0, eps);

    let guard_cell = RefCell::new(guard);
    let stopped_cell: RefCell<Option<BudgetStop>> = RefCell::new(None);
    let forward_cache: RefCell<BTreeMap<Vec<u64>, DesignEvalPoint>> = RefCell::new(BTreeMap::new());
    let eval_cached_point = |p: &[f64]| -> Option<DesignEvalPoint> {
        if stopped_cell.borrow().is_some() {
            return None;
        }
        let key: Vec<u64> = p.iter().map(|v| v.to_bits()).collect();
        if let Some(cached) = forward_cache.borrow().get(&key) {
            return Some(cached.clone());
        }
        let mut g = guard_cell.borrow_mut();
        match g.spend_design(study, p, d0, true) {
            Guarded::Ok((pt, _)) => {
                forward_cache.borrow_mut().insert(key, pt.clone());
                Some(pt)
            }
            Guarded::Stopped(s) => {
                *stopped_cell.borrow_mut() = Some(s);
                None
            }
            Guarded::Err(_) => None,
        }
    };

    let verify_raw_q = dj_dq.abs() < 1.0e-12;
    let eval_obj = |p: &[f64]| -> f64 {
        eval_cached_point(p).map_or(f64::NAN, |pt| {
            if verify_raw_q {
                pt.raw_objective_qoi
            } else {
                pt.scalar_objective
            }
        })
    };
    let obj_verdict: GradientVerdict = if verify_raw_q {
        verify_gradient(&eval_obj, x0, &dq_dx, &dirs, eps, tol)
    } else {
        verify_gradient(&eval_obj, x0, &dj_dx, &dirs, eps, tol)
    };
    if let Some(s) = *stopped_cell.borrow() {
        let (status, reason) = s.status_and_reason();
        return Ok(SolverSelection::Stopped {
            status,
            stop_reason: reason.to_owned(),
            gradient_verification: None,
            probe_gradient_verifications: Vec::new(),
        });
    }

    let obj_rec = VerifiedGradientRecord {
        gradient: if verify_raw_q { dq_dx } else { dj_dx },
        max_rel_err: obj_verdict.max_rel_err,
        informative_directions: obj_verdict.informative_directions,
        pairs: obj_verdict.pairs,
        pass: obj_verdict.pass,
        tolerance: tol,
        fd_eps: eps,
    };
    let mut probe_verifications = vec![ProbeGradientVerification {
        role: "objective".to_owned(),
        probe: obj.probe.clone(),
        stat: obj.stat.as_str().to_owned(),
        sign: if verify_raw_q { 1.0 } else { dj_dq },
        direction_scales: dir_scales.clone(),
        record: obj_rec.clone(),
    }];
    if !obj_verdict.pass {
        let reason = format!(
            "objective `{}` gradient verification gate failed: max_rel_err={:.3e} (tol={:.3e}, informative_dirs={}/{})",
            obj.probe,
            obj_verdict.max_rel_err,
            tol,
            obj_verdict.informative_directions,
            dirs.len()
        );
        return fallback_or_refuse_adjoint(study, reason, Some(obj_rec), probe_verifications, true);
    }

    // 3. Solve AND independently verify EVERY inequality constraint's signed derivative
    //    (`at-most` -> `+dq/dx`, `at-least` -> `-dq/dx`) against the unmodified forward
    //    evaluator's signed residual `g_ci(p) = pt.constraint_violations[ci]`.
    for (ci, c) in study.spec.constraints.iter().enumerate() {
        let cdq_dx = {
            let mut g = guard_cell.borrow_mut();
            match g.spend_probe_adjoint(study, x0, d0, &c.probe, c.stat, true) {
                Guarded::Ok((_, grad)) => grad,
                Guarded::Stopped(s) => {
                    let (status, reason) = s.status_and_reason();
                    return Ok(SolverSelection::Stopped {
                        status,
                        stop_reason: reason.to_owned(),
                        gradient_verification: Some(obj_rec),
                        probe_gradient_verifications: probe_verifications,
                    });
                }
                Guarded::Err(reason) => {
                    return fallback_or_refuse_adjoint(
                        study,
                        format!("constraint `{}`: {reason}", c.name),
                        Some(obj_rec),
                        probe_verifications,
                        false,
                    );
                }
            }
        };
        let sign = match c.relation {
            RequirementRelation::AtMost => 1.0,
            RequirementRelation::AtLeast => -1.0,
        };
        let dg_dx: Vec<f64> = cdq_dx.iter().map(|&v| sign * v).collect();
        let eval_c = |p: &[f64]| -> f64 {
            eval_cached_point(p).map_or(f64::NAN, |pt| {
                pt.constraint_violations
                    .get(ci)
                    .copied()
                    .unwrap_or(f64::NAN)
            })
        };
        let c_verdict = verify_gradient(&eval_c, x0, &dg_dx, &dirs, eps, tol);
        if let Some(s) = *stopped_cell.borrow() {
            let (status, reason) = s.status_and_reason();
            return Ok(SolverSelection::Stopped {
                status,
                stop_reason: reason.to_owned(),
                gradient_verification: Some(obj_rec),
                probe_gradient_verifications: probe_verifications,
            });
        }
        let c_rec = VerifiedGradientRecord {
            gradient: dg_dx,
            max_rel_err: c_verdict.max_rel_err,
            informative_directions: c_verdict.informative_directions,
            pairs: c_verdict.pairs,
            pass: c_verdict.pass,
            tolerance: tol,
            fd_eps: eps,
        };
        probe_verifications.push(ProbeGradientVerification {
            role: format!("constraint:{}", c.name),
            probe: c.probe.clone(),
            stat: c.stat.as_str().to_owned(),
            sign,
            direction_scales: dir_scales.clone(),
            record: c_rec,
        });
        if !c_verdict.pass {
            let reason = format!(
                "constraint `{}` (probe `{}`, relation `{}`) gradient verification gate failed: max_rel_err={:.3e} (tol={:.3e}, informative_dirs={}/{})",
                c.name,
                c.probe,
                match c.relation {
                    RequirementRelation::AtMost => "at-most",
                    RequirementRelation::AtLeast => "at-least",
                },
                c_verdict.max_rel_err,
                tol,
                c_verdict.informative_directions,
                dirs.len()
            );
            return fallback_or_refuse_adjoint(
                study,
                reason,
                Some(obj_rec),
                probe_verifications,
                true,
            );
        }
    }
    let _ = guard_cell.into_inner();

    Ok(SolverSelection::Selected {
        solver_used: "adjoint-projected-al".to_owned(),
        adjoint_refusal_reason: None,
        gradient_verification: Some(obj_rec),
        probe_gradient_verifications: probe_verifications,
    })
}

fn fallback_or_refuse_adjoint(
    study: &AdmittedStudy,
    reason: String,
    verified: Option<VerifiedGradientRecord>,
    probe_verifications: Vec<ProbeGradientVerification>,
    verification_failed: bool,
) -> Result<SolverSelection> {
    if study.spec.optimizer.method == OptimizerMethod::Adjoint {
        let code = if verification_failed || verified.as_ref().is_some_and(|v| !v.pass) {
            "cli-assembly-study-gradient-verification-failed"
        } else {
            "cli-assembly-study-adjoint-unavailable"
        };
        return Err(Failure::refused(code, reason));
    }
    if !study.dfo_granted {
        return Err(Failure::refused(
            "cli-assembly-study-capability",
            format!(
                "adjoint solver unavailable ({reason}) and derivative-free fallback capability `fs-dfo` is not granted"
            ),
        ));
    }
    Ok(SolverSelection::Selected {
        solver_used: "fs-dfo-nelder-mead".to_owned(),
        adjoint_refusal_reason: Some(reason),
        gradient_verification: verified,
        probe_gradient_verifications: probe_verifications,
    })
}

/// Compute BOTH the Augmented Lagrangian gradient (for inner line-search descent) AND the
/// true Lagrangian gradient `grad J(x) + sum_i lambda_i * grad g_i(x)` (for exact KKT
/// stationarity) in one pass with zero duplicate constraint adjoint solves.
fn compute_al_and_lagrangian_gradients<E: StudyEvaluator>(
    study: &AdmittedStudy,
    x: &[f64],
    discrete: &[usize],
    cur_pt: &DesignEvalPoint,
    lambda: &[f64],
    rho: f64,
    guard: &mut BudgetGuard<'_, E>,
) -> Result<std::result::Result<(Vec<f64>, Vec<f64>), BudgetStop>> {
    let n = x.len();
    let obj = study
        .spec
        .objective
        .as_ref()
        .ok_or_else(|| Failure::refused("cli-assembly-study-adjoint", "missing objective"))?;
    let (raw_q, dq_dx) =
        match guard.spend_probe_adjoint(study, x, discrete, &obj.probe, obj.stat, false) {
            Guarded::Ok(pair) => pair,
            Guarded::Stopped(stop) => return Ok(Err(stop)),
            Guarded::Err(e) => return Err(Failure::refused("cli-assembly-study-adjoint", e)),
        };
    let (_, dj_dq) = scalarize_objective(obj, raw_q);
    let mut al_grad: Vec<f64> = dq_dx.into_iter().map(|g| dj_dq * g).collect();
    let mut lag_grad = al_grad.clone();
    for (ci, c) in study.spec.constraints.iter().enumerate() {
        let g_val = cur_pt.constraint_violations[ci];
        let active = (lambda[ci] + rho * g_val).max(0.0);
        let lam = lambda[ci];
        if active > 0.0 || lam.abs() > 0.0 {
            let (_, cdq_dx) =
                match guard.spend_probe_adjoint(study, x, discrete, &c.probe, c.stat, false) {
                    Guarded::Ok(pair) => pair,
                    Guarded::Stopped(stop) => return Ok(Err(stop)),
                    Guarded::Err(e) => {
                        return Err(Failure::refused("cli-assembly-study-adjoint", e));
                    }
                };
            let sign = match c.relation {
                RequirementRelation::AtMost => 1.0,
                RequirementRelation::AtLeast => -1.0,
            };
            for j in 0..n {
                let dg = sign * cdq_dx[j];
                if active > 0.0 {
                    al_grad[j] += active * dg;
                }
                if lam.abs() > 0.0 {
                    lag_grad[j] += lam * dg;
                }
            }
        }
    }
    Ok(Ok((al_grad, lag_grad)))
}

/// Evaluate all four KKT optimality residuals strictly bound to `(x, discrete, lambda, rho)`:
/// 1. Projected Lagrangian stationarity `||(x - P(x - s^2 * grad_x L(x, lambda))) / s||_inf`
/// 2. Primal feasibility `max_i max(0, g_i(x))`
/// 3. Dual sign (non-negativity) `max_i max(0, -lambda_i)`
/// 4. Complementarity `max_i |lambda_i * g_i(x)|`
#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate_kkt_state(
    x: &[f64],
    discrete: &[usize],
    pt: &DesignEvalPoint,
    lambda: &[f64],
    rho: f64,
    lag_grad: &[f64],
    lo: &[f64],
    hi: &[f64],
    scale: &[f64],
    kkt_tol: f64,
) -> KktState {
    let stationarity = projected_kkt_residual(x, lag_grad, lo, hi, scale);
    let primal_feasibility = pt.max_violation;
    let dual_sign = lambda
        .iter()
        .map(|&l| (-l).max(0.0))
        .fold(0.0_f64, f64::max);
    let complementarity = pt
        .constraint_violations
        .iter()
        .zip(lambda)
        .map(|(&g, &l)| (l * g).abs())
        .fold(0.0_f64, f64::max);
    let max_residual = stationarity
        .max(primal_feasibility)
        .max(dual_sign)
        .max(complementarity);
    let converged = stationarity.is_finite()
        && primal_feasibility.is_finite()
        && dual_sign.is_finite()
        && complementarity.is_finite()
        && stationarity <= kkt_tol
        && primal_feasibility <= kkt_tol
        && dual_sign <= kkt_tol
        && complementarity <= kkt_tol;
    KktState {
        design_x: x.to_vec(),
        discrete: discrete.to_vec(),
        multipliers: lambda.to_vec(),
        rho,
        stationarity,
        primal_feasibility,
        dual_sign,
        complementarity,
        max_residual,
        converged,
    }
}

pub(super) fn same_design_point(pt: &DesignEvalPoint, x: &[f64], discrete: &[usize]) -> bool {
    // Retained coordinates round-trip exactly. A convergence tolerance
    // cannot establish ownership of a forward solve or its KKT residual.
    pt.discrete == discrete && pt.x == x
}

#[allow(clippy::too_many_lines)]
fn run_adjoint_projected_al<E: StudyEvaluator>(
    study: &AdmittedStudy,
    lo: &[f64],
    hi: &[f64],
    ckpt: &mut DesignCheckpoint,
    iter_limit_this_invocation: Option<usize>,
    guard: &mut BudgetGuard<'_, E>,
    best_artifacts: &mut Option<(AdmittedAssembly, StudyEvalOutcome)>,
) -> Result<(&'static str, String)> {
    let n = lo.len();
    let max_iters = study.spec.optimizer.max_iters;
    let kkt_tol = study.spec.optimizer.kkt_tol;
    let scale: Vec<f64> = lo
        .iter()
        .zip(hi)
        .map(|(&a, &b)| (b - a).abs().max(1.0e-6))
        .collect();

    let mut x = ckpt.x_cur.clone();
    let discrete = ckpt.discrete_cur.clone();
    let mut lambda = ckpt.multipliers.clone();
    let mut rho = ckpt.rho;
    let mut outer_updates = ckpt.outer_updates;
    let max_outer_updates = max_iters.max(20);
    let mut prev_x = ckpt.prev_x.clone();
    let mut prev_grad = ckpt.prev_grad.clone();
    let mut cached_grads: Option<(Vec<f64>, Vec<f64>)> =
        match (ckpt.cached_al_grad.as_ref(), ckpt.cached_lag_grad.as_ref()) {
            (Some(al), Some(lag)) => Some((al.clone(), lag.clone())),
            _ => None,
        };

    // Restore the paid-for accepted point directly on resume (ZERO re-evaluation!).
    // Evaluate `(x, discrete)` only on a fresh start when `ckpt.cur_pt` is `None`.
    let mut cur_artifacts: Option<(AdmittedAssembly, StudyEvalOutcome)> = None;
    let mut cur_pt = if let Some(saved_pt) = ckpt.cur_pt.clone() {
        saved_pt
    } else {
        match guard.spend_design(study, &x, &discrete, false) {
            Guarded::Ok((pt, mut art)) => {
                if !update_best(
                    &mut ckpt.best_point,
                    best_artifacts,
                    &pt,
                    &mut art,
                    &mut ckpt.incumbent_kkt,
                ) {
                    cur_artifacts = art;
                }
                pt
            }
            Guarded::Stopped(stop) => {
                sync_adjoint_ckpt(
                    ckpt,
                    &x,
                    None,
                    &lambda,
                    rho,
                    outer_updates,
                    ckpt.prev_outer_kkt,
                    prev_x.as_deref(),
                    prev_grad.as_deref(),
                    cached_grads.as_ref(),
                    guard,
                );
                let (status, reason) = stop.status_and_reason();
                return Ok((status, reason.to_owned()));
            }
            Guarded::Err(e) => {
                sync_adjoint_ckpt(
                    ckpt,
                    &x,
                    None,
                    &lambda,
                    rho,
                    outer_updates,
                    ckpt.prev_outer_kkt,
                    prev_x.as_deref(),
                    prev_grad.as_deref(),
                    cached_grads.as_ref(),
                    guard,
                );
                return Err(e);
            }
        }
    };

    // Auto-scale initial AL penalty parameter `rho` to match the objective vs
    // constraint curvature scale so the first inner subproblem is well-conditioned.
    if rho <= 0.0 {
        rho = if study.spec.constraints.is_empty() {
            1.0
        } else {
            let j0 = cur_pt.scalar_objective.abs().max(1.0e-12);
            let g_scale = study
                .spec
                .constraints
                .iter()
                .map(|c| c.limit.value.abs().max(1.0e-3))
                .fold(0.0_f64, f64::max);
            (2.0 * j0 / (g_scale * g_scale)).clamp(1.0e-4, 10.0)
        };
    }

    let mut iters_done_now = 0usize;
    let mut prev_outer_kkt = ckpt.prev_outer_kkt.unwrap_or_else(|| {
        cur_pt.max_violation.max(
            cur_pt
                .constraint_violations
                .iter()
                .zip(&lambda)
                .map(|(&g, &l)| (l * g).abs())
                .fold(0.0_f64, f64::max),
        )
    });

    loop {
        if guard.wall_exhausted() {
            sync_adjoint_ckpt(
                ckpt,
                &x,
                Some(&cur_pt),
                &lambda,
                rho,
                outer_updates,
                Some(prev_outer_kkt),
                prev_x.as_deref(),
                prev_grad.as_deref(),
                cached_grads.as_ref(),
                guard,
            );
            return Ok(("budget-exhausted", "wall-time budget exhausted".to_owned()));
        }

        // Compute (or reuse cached) exact adjoint gradients for both AL descent and true KKT.
        let (al_grad, lag_grad) = if let Some(pair) = cached_grads.take() {
            pair
        } else {
            match compute_al_and_lagrangian_gradients(
                study, &x, &discrete, &cur_pt, &lambda, rho, guard,
            )? {
                Ok(pair) => pair,
                Err(stop) => {
                    sync_adjoint_ckpt(
                        ckpt,
                        &x,
                        Some(&cur_pt),
                        &lambda,
                        rho,
                        outer_updates,
                        Some(prev_outer_kkt),
                        prev_x.as_deref(),
                        prev_grad.as_deref(),
                        None,
                        guard,
                    );
                    let (status, reason) = stop.status_and_reason();
                    return Ok((status, reason.to_owned()));
                }
            }
        };

        let al_stat_res = projected_kkt_residual(&x, &al_grad, lo, hi, &scale);
        let kkt_state = evaluate_kkt_state(
            &x, &discrete, &cur_pt, &lambda, rho, &lag_grad, lo, hi, &scale, kkt_tol,
        );

        // Record iterate 0 once if starting fresh, or keep the latest iterate's bound KKT
        // state synchronized after an outer multiplier update at the same design point `x`.
        if ckpt.iterates.is_empty() {
            ckpt.iterates.push(DesignIterate {
                iter: 0,
                evals_used: guard.evals_used,
                x: x.clone(),
                discrete: discrete.clone(),
                raw_objective_qoi: cur_pt.raw_objective_qoi,
                scalar_objective: cur_pt.scalar_objective,
                max_violation: cur_pt.max_violation,
                feasible: cur_pt.feasible,
                kkt_residual: Some(kkt_state.max_residual),
                kkt_state: Some(kkt_state.clone()),
                step_norm: 0.0,
                energy_residual_j: cur_pt.energy_residual_j,
                worst_scenario: cur_pt.worst_scenario.clone(),
            });
        } else if let Some(last) = ckpt.iterates.last_mut()
            && last.discrete == discrete
            && last.x == x
        {
            last.kkt_residual = Some(kkt_state.max_residual);
            last.kkt_state = Some(kkt_state.clone());
        }
        if ckpt
            .best_point
            .as_ref()
            .is_some_and(|b| same_design_point(b, &x, &discrete))
        {
            ckpt.incumbent_kkt = Some(kkt_state.clone());
        }

        // Strict four-part KKT convergence check: stationarity + primal feasibility +
        // dual non-negativity + complementarity, bound specifically to the reported design!
        if kkt_state.converged {
            let lag_val = |p: &DesignEvalPoint| -> f64 {
                let pen: f64 = p
                    .constraint_violations
                    .iter()
                    .zip(&lambda)
                    .map(|(&g, &l)| l.max(0.0) * g.max(0.0))
                    .sum();
                p.scalar_objective + pen
            };
            let incumbent_already_kkt = ckpt.incumbent_kkt.as_ref().is_some_and(|k| k.converged);
            let promote_kkt = match &ckpt.best_point {
                None => true,
                Some(b) if same_design_point(b, &x, &discrete) => true,
                Some(b) if b.max_violation > kkt_tol => true,
                Some(b) if !incumbent_already_kkt => {
                    let lb = lag_val(b);
                    let lc = lag_val(&cur_pt);
                    lc <= lb + kkt_tol * (1.0 + lb.abs())
                }
                Some(_) => false,
            };
            if promote_kkt {
                let changed_point = ckpt
                    .best_point
                    .as_ref()
                    .is_none_or(|b| !same_design_point(b, &x, &discrete));
                ckpt.best_point = Some(cur_pt.clone());
                if let Some(art) = cur_artifacts.take() {
                    *best_artifacts = Some(art);
                } else if changed_point {
                    *best_artifacts = None;
                }
                ckpt.incumbent_kkt = Some(kkt_state.clone());
            }
            let retained_grads = (al_grad, lag_grad);
            sync_adjoint_ckpt(
                ckpt,
                &x,
                Some(&cur_pt),
                &lambda,
                rho,
                outer_updates,
                Some(prev_outer_kkt),
                prev_x.as_deref(),
                prev_grad.as_deref(),
                Some(&retained_grads),
                guard,
            );
            let incumbent_matches_terminal = ckpt
                .best_point
                .as_ref()
                .is_some_and(|b| same_design_point(b, &x, &discrete));
            let stop = if incumbent_matches_terminal {
                "kkt-converged"
            } else {
                "terminal-kkt-nonincumbent"
            };
            return Ok(("completed", stop.to_owned()));
        }

        // Outer Augmented Lagrangian multiplier update once the current inner subproblem is
        // stationary (`al_stat_res <= inner_tol`), driving BOTH primal feasibility AND
        // complementarity (clearing positive multipliers on feasible slack constraints!).
        let cur_feas_comp = kkt_state.primal_feasibility.max(kkt_state.complementarity);
        let inner_tol = if cur_feas_comp > kkt_tol {
            (0.05 * cur_feas_comp).max(kkt_tol)
        } else {
            kkt_tol
        };
        if !study.spec.constraints.is_empty()
            && al_stat_res <= inner_tol
            && outer_updates < max_outer_updates
        {
            let mut changed = false;
            for (ci, l) in lambda.iter_mut().enumerate() {
                let next_l = (*l + rho * cur_pt.constraint_violations[ci]).max(0.0);
                if (next_l - *l).abs() > 1.0e-14 {
                    changed = true;
                }
                *l = next_l;
            }
            if cur_feas_comp > 0.25 * prev_outer_kkt.max(kkt_tol) && rho < 1.0e8 {
                rho *= 4.0;
                changed = true;
            }
            prev_outer_kkt = cur_feas_comp;
            if changed {
                outer_updates += 1;
                prev_x = None;
                prev_grad = None;
                cached_grads = None;
                continue;
            }
        }
        if ckpt.completed_iters >= max_iters {
            let retained_grads = (al_grad, lag_grad);
            sync_adjoint_ckpt(
                ckpt,
                &x,
                Some(&cur_pt),
                &lambda,
                rho,
                outer_updates,
                Some(prev_outer_kkt),
                prev_x.as_deref(),
                prev_grad.as_deref(),
                Some(&retained_grads),
                guard,
            );
            return Ok(("completed", "max-iters".to_owned()));
        }
        if guard.evals_used >= guard.max_evals {
            let retained_grads = (al_grad, lag_grad);
            sync_adjoint_ckpt(
                ckpt,
                &x,
                Some(&cur_pt),
                &lambda,
                rho,
                outer_updates,
                Some(prev_outer_kkt),
                prev_x.as_deref(),
                prev_grad.as_deref(),
                Some(&retained_grads),
                guard,
            );
            return Ok(("completed", "max-evals".to_owned()));
        }
        if let Some(lim) = iter_limit_this_invocation
            && iters_done_now >= lim
        {
            let retained_grads = (al_grad, lag_grad);
            sync_adjoint_ckpt(
                ckpt,
                &x,
                Some(&cur_pt),
                &lambda,
                rho,
                outer_updates,
                Some(prev_outer_kkt),
                prev_x.as_deref(),
                prev_grad.as_deref(),
                Some(&retained_grads),
                guard,
            );
            return Ok(("paused", "iteration-limit-this-invocation".to_owned()));
        }

        // Barzilai-Borwein initial step (scaled coordinates), falling back to normalized Cauchy step.
        let mut alpha = if let (Some(px), Some(pg)) = (&prev_x, &prev_grad) {
            let mut ss = 0.0_f64;
            let mut sy = 0.0_f64;
            for j in 0..n {
                let sj = (x[j] - px[j]) / scale[j];
                let yj = (al_grad[j] - pg[j]) * scale[j];
                ss += sj * sj;
                sy += sj * yj;
            }
            if sy > 1.0e-18 && ss > 0.0 {
                (ss / sy).clamp(1.0e-6, 1.0e4)
            } else {
                initial_step_scale(&al_grad, &scale)
            }
        } else {
            initial_step_scale(&al_grad, &scale)
        };

        let cur_al = aug_lagrangian(&cur_pt, &lambda, rho);
        let mut accepted: Option<(
            Vec<f64>,
            DesignEvalPoint,
            Option<(AdmittedAssembly, StudyEvalOutcome)>,
            f64,
        )> = None;
        let mut line_stop: Option<BudgetStop> = None;
        for _ in 0..24 {
            if let Err(stop) = guard.check_eval_budget() {
                line_stop = Some(stop);
                break;
            }
            let cand: Vec<f64> = (0..n)
                .map(|j| (x[j] - alpha * scale[j] * scale[j] * al_grad[j]).clamp(lo[j], hi[j]))
                .collect();
            let dir_dot: f64 = (0..n).map(|j| al_grad[j] * (cand[j] - x[j])).sum();
            let step_n = (0..n)
                .map(|j| ((cand[j] - x[j]) / scale[j]).abs())
                .fold(0.0_f64, f64::max);
            if step_n <= 1.0e-14 {
                break;
            }
            match guard.spend_design(study, &cand, &discrete, false) {
                Guarded::Ok((cand_pt, art)) => {
                    let cand_al = aug_lagrangian(&cand_pt, &lambda, rho);
                    if cand_al <= cur_al + 1.0e-4 * dir_dot {
                        accepted = Some((cand, cand_pt, art, step_n));
                        break;
                    }
                    // Explicitly record rejected trial WITHOUT promoting it to `best_point`.
                    ckpt.rejected_trial_count += 1;
                    ckpt.last_rejected_trial = Some(RejectedTrial {
                        iter: ckpt.completed_iters + 1,
                        x: cand,
                        discrete: discrete.clone(),
                        scalar_objective: cand_pt.scalar_objective,
                        max_violation: cand_pt.max_violation,
                        feasible: cand_pt.feasible,
                        al_value: cand_al,
                        reason: "armijo-rejected".to_owned(),
                    });
                    alpha *= 0.4;
                }
                Guarded::Stopped(stop) => {
                    line_stop = Some(stop);
                    break;
                }
                Guarded::Err(_) => {
                    // Failed trial is already explicitly charged in `guard.evals_used` and
                    // `guard.failed_trial_evals`; backtrack without synthesizing any value.
                    ckpt.rejected_trial_count += 1;
                    ckpt.last_rejected_trial = Some(RejectedTrial {
                        iter: ckpt.completed_iters + 1,
                        x: cand,
                        discrete: discrete.clone(),
                        scalar_objective: f64::NAN,
                        max_violation: f64::NAN,
                        feasible: false,
                        al_value: f64::NAN,
                        reason: "eval-failed".to_owned(),
                    });
                    alpha *= 0.4;
                }
            }
        }

        let Some((next_x, next_pt, next_art, step_n)) = accepted else {
            if let Some(BudgetStop::WallExhausted) = line_stop {
                let retained_grads = (al_grad, lag_grad);
                sync_adjoint_ckpt(
                    ckpt,
                    &x,
                    Some(&cur_pt),
                    &lambda,
                    rho,
                    outer_updates,
                    Some(prev_outer_kkt),
                    prev_x.as_deref(),
                    prev_grad.as_deref(),
                    Some(&retained_grads),
                    guard,
                );
                return Ok(("budget-exhausted", "wall-time budget exhausted".to_owned()));
            }
            if guard.evals_used >= guard.max_evals {
                let retained_grads = (al_grad, lag_grad);
                sync_adjoint_ckpt(
                    ckpt,
                    &x,
                    Some(&cur_pt),
                    &lambda,
                    rho,
                    outer_updates,
                    Some(prev_outer_kkt),
                    prev_x.as_deref(),
                    prev_grad.as_deref(),
                    Some(&retained_grads),
                    guard,
                );
                return Ok(("completed", "max-evals".to_owned()));
            }
            // Multiplier update if constraints are still violated or complementary slackness fails.
            if !study.spec.constraints.is_empty()
                && (cur_pt.max_violation > kkt_tol || kkt_state.complementarity > kkt_tol)
                && rho < 1.0e8
            {
                for (ci, l) in lambda.iter_mut().enumerate() {
                    *l = (*l + rho * cur_pt.constraint_violations[ci]).max(0.0);
                }
                rho *= 4.0;
                prev_x = None;
                prev_grad = None;
                cached_grads = None;
                ckpt.completed_iters += 1;
                iters_done_now += 1;
                continue;
            }
            let retained_grads = (al_grad, lag_grad);
            sync_adjoint_ckpt(
                ckpt,
                &x,
                Some(&cur_pt),
                &lambda,
                rho,
                outer_updates,
                Some(prev_outer_kkt),
                prev_x.as_deref(),
                prev_grad.as_deref(),
                Some(&retained_grads),
                guard,
            );
            return Ok(("completed", "step-small".to_owned()));
        };

        // ONLY promote accepted steps to `best_point` (never unaccepted trials!).
        let mut next_art = next_art;
        if update_best(
            &mut ckpt.best_point,
            best_artifacts,
            &next_pt,
            &mut next_art,
            &mut ckpt.incumbent_kkt,
        ) {
            cur_artifacts = None;
        } else {
            cur_artifacts = next_art;
        }

        prev_x = Some(x);
        prev_grad = Some(al_grad);
        x = next_x;
        cur_pt = next_pt;
        ckpt.completed_iters += 1;
        iters_done_now += 1;

        // Recompute full 4-part KKT at the newly accepted iterate ONLY within budget,
        // and cache `(next_al_grad, next_lag_grad)` for the next loop iteration (zero redundant solves!).
        let next_kkt_state = if guard.check_eval_budget().is_ok() {
            match compute_al_and_lagrangian_gradients(
                study, &x, &discrete, &cur_pt, &lambda, rho, guard,
            )? {
                Ok((n_al, n_lag)) => {
                    let ks = evaluate_kkt_state(
                        &x, &discrete, &cur_pt, &lambda, rho, &n_lag, lo, hi, &scale, kkt_tol,
                    );
                    cached_grads = Some((n_al, n_lag));
                    Some(ks)
                }
                Err(BudgetStop::WallExhausted) => {
                    ckpt.iterates.push(DesignIterate {
                        iter: ckpt.completed_iters,
                        evals_used: guard.evals_used,
                        x: x.clone(),
                        discrete: discrete.clone(),
                        raw_objective_qoi: cur_pt.raw_objective_qoi,
                        scalar_objective: cur_pt.scalar_objective,
                        max_violation: cur_pt.max_violation,
                        feasible: cur_pt.feasible,
                        kkt_residual: None,
                        kkt_state: None,
                        step_norm: step_n,
                        energy_residual_j: cur_pt.energy_residual_j,
                        worst_scenario: cur_pt.worst_scenario.clone(),
                    });
                    sync_adjoint_ckpt(
                        ckpt,
                        &x,
                        Some(&cur_pt),
                        &lambda,
                        rho,
                        outer_updates,
                        Some(prev_outer_kkt),
                        prev_x.as_deref(),
                        prev_grad.as_deref(),
                        None,
                        guard,
                    );
                    return Ok(("budget-exhausted", "wall-time budget exhausted".to_owned()));
                }
                Err(_) => None,
            }
        } else {
            None
        };

        if ckpt
            .best_point
            .as_ref()
            .is_some_and(|b| same_design_point(b, &x, &discrete))
            && let Some(ks) = &next_kkt_state
        {
            ckpt.incumbent_kkt = Some(ks.clone());
        }

        ckpt.iterates.push(DesignIterate {
            iter: ckpt.completed_iters,
            evals_used: guard.evals_used,
            x: x.clone(),
            discrete: discrete.clone(),
            raw_objective_qoi: cur_pt.raw_objective_qoi,
            scalar_objective: cur_pt.scalar_objective,
            max_violation: cur_pt.max_violation,
            feasible: cur_pt.feasible,
            kkt_residual: next_kkt_state.as_ref().map(|k| k.max_residual),
            kkt_state: next_kkt_state.clone(),
            step_norm: step_n,
            energy_residual_j: cur_pt.energy_residual_j,
            worst_scenario: cur_pt.worst_scenario.clone(),
        });

        if next_kkt_state.is_none() && guard.evals_used >= guard.max_evals {
            sync_adjoint_ckpt(
                ckpt,
                &x,
                Some(&cur_pt),
                &lambda,
                rho,
                outer_updates,
                Some(prev_outer_kkt),
                prev_x.as_deref(),
                prev_grad.as_deref(),
                None,
                guard,
            );
            return Ok(("completed", "max-evals".to_owned()));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sync_adjoint_ckpt<E: StudyEvaluator>(
    ckpt: &mut DesignCheckpoint,
    x: &[f64],
    cur_pt: Option<&DesignEvalPoint>,
    lambda: &[f64],
    rho: f64,
    outer_updates: usize,
    prev_outer_kkt: Option<f64>,
    prev_x: Option<&[f64]>,
    prev_grad: Option<&[f64]>,
    cached_grads: Option<&(Vec<f64>, Vec<f64>)>,
    guard: &BudgetGuard<'_, E>,
) {
    ckpt.x_cur = x.to_vec();
    ckpt.cur_pt = cur_pt.cloned();
    ckpt.multipliers = lambda.to_vec();
    ckpt.rho = rho;
    ckpt.outer_updates = outer_updates;
    ckpt.prev_outer_kkt = prev_outer_kkt;
    ckpt.prev_x = prev_x.map(<[f64]>::to_vec);
    ckpt.prev_grad = prev_grad.map(<[f64]>::to_vec);
    ckpt.cached_al_grad = cached_grads.map(|(a, _)| a.clone());
    ckpt.cached_lag_grad = cached_grads.map(|(_, l)| l.clone());
    ckpt.evals_used = guard.evals_used;
    ckpt.verification_evals = guard.verification_evals;
    ckpt.failed_trial_evals = guard.failed_trial_evals;
}

fn aug_lagrangian(pt: &DesignEvalPoint, lambda: &[f64], rho: f64) -> f64 {
    let mut val = pt.scalar_objective;
    for (&g, &l) in pt.constraint_violations.iter().zip(lambda) {
        let pos = (l + rho * g).max(0.0);
        val += 0.5 * (pos * pos - l * l) / rho;
    }
    val
}

fn projected_kkt_residual(x: &[f64], grad: &[f64], lo: &[f64], hi: &[f64], scale: &[f64]) -> f64 {
    let mut res = 0.0_f64;
    for j in 0..x.len() {
        let step_trial = (x[j] - scale[j] * scale[j] * grad[j]).clamp(lo[j], hi[j]);
        res = res.max(((x[j] - step_trial) / scale[j]).abs());
    }
    res
}

fn initial_step_scale(grad: &[f64], scale: &[f64]) -> f64 {
    let gnorm = grad
        .iter()
        .zip(scale)
        .map(|(&g, &s)| (g * s).abs())
        .fold(0.0_f64, f64::max);
    if gnorm > 1.0e-12 {
        (0.1 / gnorm).clamp(1.0e-6, 1.0)
    } else {
        0.1
    }
}

fn update_best(
    best: &mut Option<DesignEvalPoint>,
    best_artifacts: &mut Option<(AdmittedAssembly, StudyEvalOutcome)>,
    cand: &DesignEvalPoint,
    artifacts: &mut Option<(AdmittedAssembly, StudyEvalOutcome)>,
    incumbent_kkt: &mut Option<KktState>,
) -> bool {
    // Feasible points have zero violation. Prefer them to every violation,
    // then minimize the objective, keeping the first point on an exact tie.
    // Penalties steer trial generation only.
    let replace = best.as_ref().is_none_or(|cur| {
        (cand.max_violation, cand.scalar_objective) < (cur.max_violation, cur.scalar_objective)
    });
    if replace {
        let changed_point = best
            .as_ref()
            .is_none_or(|cur| !same_design_point(cur, &cand.x, &cand.discrete));
        *best = Some(cand.clone());
        if let Some(art) = artifacts.take() {
            *best_artifacts = Some(art);
        } else if changed_point {
            *best_artifacts = None;
        }
        if changed_point {
            *incumbent_kkt = None;
        }
    }
    replace
}

/// Visit the declared starting tuple first, then the remaining options in
/// declaration order, last variable varying fastest. Admission checked the
/// full product and every index, so the mixed-radix rank fits in usize.
pub(super) fn discrete_combo(study: &AdmittedStudy, cursor: usize) -> Vec<usize> {
    debug_assert!(cursor < study.discrete_combos);
    let vars = &study.spec.discrete_vars;
    let initial = vars
        .iter()
        .fold(0, |rank, v| rank * v.option_paths.len() + v.initial_index);
    let mut rank = match cursor {
        0 => initial,
        i if i <= initial => i - 1,
        i => i,
    };
    let mut choices = vec![0; vars.len()];
    for (choice, v) in choices.iter_mut().zip(vars).rev() {
        *choice = rank % v.option_paths.len();
        rank /= v.option_paths.len();
    }
    choices
}

fn run_discrete_only_sweep<E: StudyEvaluator>(
    study: &AdmittedStudy,
    ckpt: &mut DesignCheckpoint,
    limit_this_invocation: Option<usize>,
    guard: &mut BudgetGuard<'_, E>,
    best_artifacts: &mut Option<(AdmittedAssembly, StudyEvalOutcome)>,
) -> Result<(&'static str, String)> {
    let mut ran_now = 0usize;
    while ckpt.completed_iters < study.discrete_combos {
        if guard.wall_exhausted() {
            if let Some(best) = &ckpt.best_point {
                ckpt.discrete_cur.clone_from(&best.discrete);
            }
            return Ok(("budget-exhausted", "wall-time budget exhausted".to_owned()));
        }
        if guard.evals_used >= guard.max_evals {
            if let Some(best) = &ckpt.best_point {
                ckpt.discrete_cur.clone_from(&best.discrete);
            }
            return Ok(("completed", "max-evals".to_owned()));
        }
        if let Some(lim) = limit_this_invocation
            && ran_now >= lim
        {
            if let Some(best) = &ckpt.best_point {
                ckpt.discrete_cur.clone_from(&best.discrete);
            }
            return Ok(("paused", "iteration-limit-this-invocation".to_owned()));
        }
        let disc = discrete_combo(study, ckpt.completed_iters);
        let (pt, mut art) = match guard.spend_design(study, &[], &disc, false) {
            Guarded::Ok(pair) => pair,
            Guarded::Stopped(stop) => {
                if let Some(best) = &ckpt.best_point {
                    ckpt.discrete_cur.clone_from(&best.discrete);
                }
                let (status, reason) = stop.status_and_reason();
                return Ok((status, reason.to_owned()));
            }
            Guarded::Err(e) => return Err(e),
        };
        ckpt.completed_iters += 1;
        ran_now += 1;
        ckpt.discrete_cur.clone_from(&disc);
        let _ = update_best(
            &mut ckpt.best_point,
            best_artifacts,
            &pt,
            &mut art,
            &mut ckpt.incumbent_kkt,
        );
        ckpt.iterates.push(DesignIterate {
            iter: ckpt.completed_iters,
            evals_used: guard.evals_used,
            x: Vec::new(),
            discrete: disc,
            raw_objective_qoi: pt.raw_objective_qoi,
            scalar_objective: pt.scalar_objective,
            max_violation: pt.max_violation,
            feasible: pt.feasible,
            kkt_residual: None,
            kkt_state: None,
            step_norm: 0.0,
            energy_residual_j: pt.energy_residual_j,
            worst_scenario: pt.worst_scenario.clone(),
        });
    }
    if let Some(best) = &ckpt.best_point {
        ckpt.discrete_cur.clone_from(&best.discrete);
    }
    Ok(("completed", "discrete-enumeration-complete".to_owned()))
}

/// Deterministic stratified Latin Hypercube design points via Layer-L4
/// [`fs_uq::LhsPlan`] + [`fs_uq::LhsExecution`], pinning any fixed (`lo == hi`)
/// dimensions and handling `samples_per_combo == 1` (box midpoint) or `n == 0`
/// (discrete-only sweep) cleanly.
pub(super) fn generate_doe_lhs_points(
    study: &AdmittedStudy,
    lo: &[f64],
    hi: &[f64],
    samples_per_combo: usize,
) -> Result<Vec<Vec<f64>>> {
    let n = lo.len();
    if n == 0 {
        return Ok(vec![Vec::new(); samples_per_combo.max(1)]);
    }
    let count = samples_per_combo.max(1);
    let active_dims: Vec<usize> = (0..n).filter(|&j| hi[j] > lo[j]).collect();
    if active_dims.is_empty() {
        return Ok(vec![lo.to_vec(); count]);
    }
    if count == 1 {
        let mid: Vec<f64> = (0..n).map(|j| 0.5 * (lo[j] + hi[j])).collect();
        return Ok(vec![mid]);
    }

    let params: Vec<ParameterUncertainty> = active_dims
        .iter()
        .map(|&j| {
            let v = &study.spec.continuous_vars[j];
            ParameterUncertainty::uniform(v.name.clone(), lo[j], hi[j], "SI")
        })
        .collect();
    let plan = LhsPlan {
        target_qoi: study
            .spec
            .objective
            .as_ref()
            .map_or_else(|| "objective".to_owned(), |o| o.probe.clone()),
        compliance_threshold: None,
        parameters: params,
        correlation: CorrelationModel::Independent,
        replicates: 2,
        samples_per_replicate: count,
        seed: study.spec.seed,
    };
    let mut exec = LhsExecution::new(&plan)
        .map_err(|e| Failure::refused("cli-assembly-study-doe", e))?;
    let mut drawn: Vec<Vec<f64>> = Vec::with_capacity(count);
    let _ = exec.advance_interruptible(
        count,
        || false,
        |coords| -> std::result::Result<Option<f64>, String> {
            let mut full = lo.to_vec();
            for (&dim, &val) in active_dims.iter().zip(coords.iter()) {
                full[dim] = val.clamp(lo[dim], hi[dim]);
            }
            drawn.push(full);
            Ok(Some(0.0))
        },
    );
    if drawn.len() != count {
        return Err(Failure::refused(
            "cli-assembly-study-doe",
            format!(
                "LHS DOE generator returned {} points for requested count {count}",
                drawn.len()
            ),
        ));
    }
    Ok(drawn)
}

/// Deterministic space-filling Latin Hypercube DOE sweep across continuous and
/// discrete design variables, ranking feasible candidates ahead of infeasible
/// ones with exact `--budget` / `--resume` split parity (`f85xj.6.14.2`).
fn run_doe_sweep<E: StudyEvaluator>(
    study: &AdmittedStudy,
    lo: &[f64],
    hi: &[f64],
    ckpt: &mut DesignCheckpoint,
    limit_this_invocation: Option<usize>,
    guard: &mut BudgetGuard<'_, E>,
    best_artifacts: &mut Option<(AdmittedAssembly, StudyEvalOutcome)>,
) -> Result<(&'static str, String)> {
    let combo_count = study.discrete_combos.max(1);
    let scenario_cost = study.spec.scenarios.len().max(1);
    let max_design_points = study.spec.max_evals / scenario_cost;
    let total_planned = if lo.is_empty() {
        combo_count.min(max_design_points)
    } else {
        study.spec.optimizer.max_iters.min(max_design_points)
    };
    let samples_per_combo = total_planned.div_ceil(combo_count).max(1);
    let lhs_points = generate_doe_lhs_points(study, lo, hi, samples_per_combo)?;

    let mut ran_now = 0usize;
    while ckpt.completed_iters < total_planned {
        if guard.wall_exhausted() {
            if let Some(best) = &ckpt.best_point {
                ckpt.x_cur.clone_from(&best.x);
                ckpt.discrete_cur.clone_from(&best.discrete);
            }
            return Ok(("budget-exhausted", "wall-time budget exhausted".to_owned()));
        }
        if guard.evals_used.saturating_add(scenario_cost) > guard.max_evals {
            if let Some(best) = &ckpt.best_point {
                ckpt.x_cur.clone_from(&best.x);
                ckpt.discrete_cur.clone_from(&best.discrete);
            }
            return Ok(("completed", "max-evals".to_owned()));
        }
        if let Some(lim) = limit_this_invocation
            && ran_now >= lim
        {
            if let Some(best) = &ckpt.best_point {
                ckpt.x_cur.clone_from(&best.x);
                ckpt.discrete_cur.clone_from(&best.discrete);
            }
            return Ok(("paused", "iteration-limit-this-invocation".to_owned()));
        }

        let cursor = ckpt.completed_iters;
        let combo_idx = cursor % combo_count;
        let sample_idx = cursor / combo_count;
        let disc = discrete_combo(study, combo_idx);
        let x = &lhs_points[sample_idx];

        let (pt, mut art) = match guard.spend_design(study, x, &disc, false) {
            Guarded::Ok(pair) => pair,
            Guarded::Stopped(stop) => {
                if let Some(best) = &ckpt.best_point {
                    ckpt.x_cur.clone_from(&best.x);
                    ckpt.discrete_cur.clone_from(&best.discrete);
                }
                let (status, reason) = stop.status_and_reason();
                return Ok((status, reason.to_owned()));
            }
            Guarded::Err(e) => return Err(e),
        };
        ckpt.completed_iters += 1;
        ran_now += 1;
        ckpt.x_cur.clone_from(&pt.x);
        ckpt.discrete_cur.clone_from(&disc);
        let _ = update_best(
            &mut ckpt.best_point,
            best_artifacts,
            &pt,
            &mut art,
            &mut ckpt.incumbent_kkt,
        );
        ckpt.iterates.push(DesignIterate {
            iter: ckpt.completed_iters,
            evals_used: guard.evals_used,
            x: pt.x.clone(),
            discrete: disc,
            raw_objective_qoi: pt.raw_objective_qoi,
            scalar_objective: pt.scalar_objective,
            max_violation: pt.max_violation,
            feasible: pt.feasible,
            kkt_residual: None,
            kkt_state: None,
            step_norm: 0.0,
            energy_residual_j: pt.energy_residual_j,
            worst_scenario: pt.worst_scenario.clone(),
        });
    }

    if let Some(best) = &ckpt.best_point {
        ckpt.x_cur.clone_from(&best.x);
        ckpt.discrete_cur.clone_from(&best.discrete);
    }
    Ok(("completed", "doe-sweep-complete".to_owned()))
}

#[allow(clippy::too_many_lines)]
fn run_dfo_nelder_mead<E: StudyEvaluator>(
    study: &AdmittedStudy,
    lo: &[f64],
    hi: &[f64],
    ckpt: &mut DesignCheckpoint,
    guard: &mut BudgetGuard<'_, E>,
    best_artifacts: &mut Option<(AdmittedAssembly, StudyEvalOutcome)>,
) -> Result<(&'static str, String)> {
    let n = lo.len();
    if ckpt.dfo_combo_idx >= study.discrete_combos {
        if let Some(best) = &ckpt.best_point {
            ckpt.x_cur.clone_from(&best.x);
            ckpt.discrete_cur.clone_from(&best.discrete);
        }
        return Ok(("completed", "dfo-complete".to_owned()));
    }
    let scenario_cost = study.spec.scenarios.len().max(1);
    let remaining_total = guard.evals_remaining() / scenario_cost;
    if remaining_total == 0 {
        return Ok(("completed", "max-evals".to_owned()));
    }
    if guard.remaining_for_this_call() / scenario_cost == 0 {
        return Ok(("paused", "evaluation-limit-this-invocation".to_owned()));
    }

    // Start every discrete combination from the declared `:initial` point with a fixed
    // lifetime per-combo budget so split and uninterrupted runs generate bit-identical
    // Nelder-Mead simplices and candidate sequences (`3gc12.17.5`).
    let x_init: Vec<f64> = study
        .spec
        .continuous_vars
        .iter()
        .map(|v| v.initial.value)
        .collect();
    let steps: Vec<f64> = (0..n)
        .map(|j| {
            let span = (hi[j] - lo[j]).abs();
            let mut h = 0.15 * span;
            if x_init[j] + h > hi[j] {
                h = -h;
            }
            if ((x_init[j] + h).clamp(lo[j], hi[j]) - x_init[j]).abs() <= 1.0e-15 {
                h = 0.25 * (lo[j] - x_init[j]);
            }
            h
        })
        .collect();
    let dfo_total_budget =
        study.spec.max_evals.saturating_sub(ckpt.verification_evals) / scenario_cost;
    let bounds: Vec<[f64; 2]> = lo.iter().zip(hi).map(|(&a, &b)| [a, b]).collect();
    let x_tol = study.spec.optimizer.kkt_tol.max(1.0e-9);
    let mut last_stop = "dfo-complete";

    while ckpt.dfo_combo_idx < study.discrete_combos {
        if guard.wall_exhausted() {
            if let Some(best) = &ckpt.best_point {
                ckpt.x_cur.clone_from(&best.x);
                ckpt.discrete_cur.clone_from(&best.discrete);
            }
            return Ok(("budget-exhausted", "wall-time budget exhausted".to_owned()));
        }
        if guard.evals_used.saturating_add(scenario_cost) > guard.max_evals {
            if let Some(best) = &ckpt.best_point {
                ckpt.x_cur.clone_from(&best.x);
                ckpt.discrete_cur.clone_from(&best.discrete);
            }
            return Ok(("completed", "max-evals".to_owned()));
        }
        let call_rem = guard.remaining_for_this_call() / scenario_cost;
        if call_rem == 0 {
            if let Some(best) = &ckpt.best_point {
                ckpt.x_cur.clone_from(&best.x);
                ckpt.discrete_cur.clone_from(&best.discrete);
            }
            return Ok(("paused", "evaluation-limit-this-invocation".to_owned()));
        }

        let combo_idx = ckpt.dfo_combo_idx;
        let disc = discrete_combo(study, combo_idx);
        let combo_budget = dfo_combo_budget(dfo_total_budget, study.discrete_combos, combo_idx);
        if combo_budget == 0 {
            if let Some(best) = &ckpt.best_point {
                ckpt.x_cur.clone_from(&best.x);
                ckpt.discrete_cur.clone_from(&best.discrete);
            }
            return Ok(("completed", "max-evals".to_owned()));
        }

        let cfg = NelderMeadConfig {
            max_evaluations: combo_budget,
            max_simplex_entries: (n + 1) * n + 16,
            target: None,
            x_tolerance: x_tol,
            f_tolerance: x_tol,
            bounds: Some(bounds.clone()),
        };
        let mut nm = NelderMeadState::new(&x_init, &steps, cfg)
            .map_err(|e| Failure::refused("cli-assembly-study-dfo", e.to_string()))?;

        // Deterministically replay already-paid evaluations for this combo with ZERO live
        // physics calls, verifying bit-exact candidate coordinates at every step.
        if !ckpt.dfo_combo_entries.is_empty() {
            let gate = CancelGate::new_clock_free();
            let replay_res: Result<()> = ArenaPool::new(ArenaConfig::default()).scope(|arena| {
                let cx = Cx::new(
                    &gate,
                    arena,
                    StreamKey {
                        seed: study.spec.seed,
                        kernel_id: 1112,
                        tile: 0,
                        iteration: combo_idx as u64,
                    },
                    Budget::INFINITE,
                    ExecMode::Deterministic,
                );
                let total_entries = ckpt.dfo_combo_entries.len();
                for (ei, entry) in ckpt.dfo_combo_entries.iter().enumerate() {
                    let mut invoked = false;
                    let step_out =
                        nm.advance(&cx, 1, &mut |cand: &[f64]| -> std::result::Result<f64, String> {
                            if cand.len() != entry.coords.len()
                                || cand
                                    .iter()
                                    .zip(&entry.coords)
                                    .any(|(&a, &b)| a.to_bits() != b.to_bits())
                            {
                                return Err(format!(
                                    "DFO resume replay coordinate mismatch at combo {combo_idx} entry {ei}"
                                ));
                            }
                            invoked = true;
                            Ok(entry.merit)
                        });
                    let rep = step_out.map_err(|e| {
                        Failure::refused(
                            "cli-assembly-study-resume",
                            format!("DFO simplex replay failed at combo {combo_idx} entry {ei}: {e}"),
                        )
                    })?;
                    if !invoked {
                        return Err(Failure::refused(
                            "cli-assembly-study-resume",
                            format!(
                                "DFO checkpoint carries excess replay entry {ei}/{total_entries} after terminal stop {:?}",
                                rep.stop
                            ),
                        ));
                    }
                    if rep.stop != NelderMeadStop::Paused {
                        return Err(Failure::refused(
                            "cli-assembly-study-resume",
                            format!(
                                "DFO checkpoint combo {combo_idx} reached terminal stop {:?} during replay at entry {ei}/{total_entries}",
                                rep.stop
                            ),
                        ));
                    }
                }
                Ok(())
            });
            replay_res?;
        }

        let combo_remaining = combo_budget.saturating_sub(nm.evaluations());
        let allowance = combo_remaining.min(call_rem);
        if allowance == 0 {
            if let Some(best) = &ckpt.best_point {
                ckpt.x_cur.clone_from(&best.x);
                ckpt.discrete_cur.clone_from(&best.discrete);
            }
            return Ok(("paused", "evaluation-limit-this-invocation".to_owned()));
        }

        let mut nm_stop: Option<BudgetStop> = None;
        let gate = CancelGate::new_clock_free();
        let res = ArenaPool::new(ArenaConfig::default()).scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: study.spec.seed,
                    kernel_id: 1112,
                    tile: 0,
                    iteration: ckpt.completed_iters as u64,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            nm.advance(&cx, allowance, &mut |cand: &[f64]| -> std::result::Result<
                f64,
                String,
            > {
                match guard.spend_design(study, cand, &disc, false) {
                    Guarded::Ok((pt, mut art)) => {
                        let merit =
                            pt.scalar_objective + 1.0e4 * pt.max_violation * pt.max_violation;
                        if !merit.is_finite() {
                            return Err("non-finite penalized DFO objective".to_owned());
                        }
                        ckpt.completed_iters += 1;
                        let prev_best_x = ckpt.best_point.as_ref().map(|b| b.x.clone());
                        let _ = update_best(
                            &mut ckpt.best_point,
                            best_artifacts,
                            &pt,
                            &mut art,
                            &mut ckpt.incumbent_kkt,
                        );
                        let step_n = prev_best_x.map_or(0.0, |bx| {
                            bx.iter()
                                .zip(&pt.x)
                                .map(|(&a, &b)| (a - b).abs())
                                .fold(0.0_f64, f64::max)
                        });
                        ckpt.iterates.push(DesignIterate {
                            iter: ckpt.completed_iters,
                            evals_used: guard.evals_used,
                            x: pt.x.clone(),
                            discrete: disc.clone(),
                            raw_objective_qoi: pt.raw_objective_qoi,
                            scalar_objective: pt.scalar_objective,
                            max_violation: pt.max_violation,
                            feasible: pt.feasible,
                            kkt_residual: None,
                            kkt_state: None,
                            step_norm: step_n,
                            energy_residual_j: pt.energy_residual_j,
                            worst_scenario: pt.worst_scenario.clone(),
                        });
                        ckpt.dfo_combo_entries.push(DfoReplayEntry {
                            coords: cand.to_vec(),
                            merit,
                        });
                        Ok(merit)
                    }
                    Guarded::Stopped(stop) => {
                        nm_stop = Some(stop);
                        Err(stop.status_and_reason().1.to_owned())
                    }
                    Guarded::Err(e) => Err(e.message),
                }
            })
        });
        match res {
            Ok(rep) => {
                if let Some(best_nm) = rep.best {
                    ckpt.x_cur = best_nm.coordinates;
                    ckpt.discrete_cur.clone_from(&disc);
                }
                last_stop = match rep.stop {
                    NelderMeadStop::TargetReached => "dfo-target-reached",
                    NelderMeadStop::SimplexSmall => "dfo-simplex-small",
                    NelderMeadStop::EvaluationLimit => "dfo-evaluation-limit",
                    NelderMeadStop::Paused => "dfo-paused",
                };
                match rep.stop {
                    NelderMeadStop::TargetReached
                    | NelderMeadStop::SimplexSmall
                    | NelderMeadStop::EvaluationLimit => {
                        ckpt.dfo_combo_idx += 1;
                        ckpt.dfo_combo_entries.clear();
                    }
                    NelderMeadStop::Paused => {
                        if let Some(best) = &ckpt.best_point {
                            ckpt.x_cur.clone_from(&best.x);
                            ckpt.discrete_cur.clone_from(&best.discrete);
                        }
                        if guard.wall_exhausted() {
                            return Ok((
                                "budget-exhausted",
                                "wall-time budget exhausted".to_owned(),
                            ));
                        }
                        if guard.evals_used >= guard.max_evals {
                            return Ok(("completed", "max-evals".to_owned()));
                        }
                        return Ok(("paused", "evaluation-limit-this-invocation".to_owned()));
                    }
                }
            }
            Err(NelderMeadRunError::Evaluation(_)) if nm_stop.is_some() => {
                if let Some(best) = &ckpt.best_point {
                    ckpt.x_cur.clone_from(&best.x);
                    ckpt.discrete_cur.clone_from(&best.discrete);
                }
                let stop = nm_stop.expect("checked");
                let (status, reason) = stop.status_and_reason();
                return Ok((status, reason.to_owned()));
            }
            Err(e) => {
                return Err(Failure::refused("cli-assembly-study-dfo", e.to_string()));
            }
        }
    }

    if let Some(best) = &ckpt.best_point {
        ckpt.x_cur.clone_from(&best.x);
        ckpt.discrete_cur.clone_from(&best.discrete);
    }
    Ok(("completed", last_stop.to_owned()))
}

/// Validate identity, method, dimensions, replicate layout, and cursors on any
/// resumed `UqCheckpoint` before touching the evaluator (`3gc12.17.5`).
pub(super) fn validate_uq_checkpoint(
    study: &AdmittedStudy,
    uq: &super::spec::UncertaintySpec,
    ckpt: &UqCheckpoint,
) -> Result<()> {
    if uq.method == UqMethod::Tangent {
        return Err(Failure::refused(
            "cli-assembly-study-resume-unsupported",
            "first-order tangent UQ is atomic and has no resumable mid-run boundary; re-run fresh with sufficient budget",
        ));
    }
    let expected_id = study.study_id.to_hex();
    if ckpt.study_id != expected_id {
        return Err(Failure::refused(
            "cli-assembly-study-resume-identity",
            format!(
                "UQ checkpoint study_id `{}` does not match reconstructed study `{expected_id}`",
                ckpt.study_id
            ),
        ));
    }
    if ckpt.method != uq.method.as_str() {
        return Err(Failure::refused(
            "cli-assembly-study-resume",
            format!(
                "UQ checkpoint method `{}` does not match admitted method `{}`",
                ckpt.method,
                uq.method.as_str()
            ),
        ));
    }
    if ckpt.uq_dim != study.uq_dim {
        return Err(Failure::refused(
            "cli-assembly-study-resume",
            format!(
                "UQ checkpoint parameter dimension {} != admitted {}",
                ckpt.uq_dim, study.uq_dim
            ),
        ));
    }
    if ckpt.samples_planned != study.uq_planned_samples
        || ckpt.replicates != study.uq_replicates
        || ckpt.samples_per_replicate != study.uq_samples_per_replicate
    {
        return Err(Failure::refused(
            "cli-assembly-study-resume",
            format!(
                "UQ checkpoint layout (planned={}, replicates={}, spr={}) disagrees with admitted ({}, {}, {})",
                ckpt.samples_planned,
                ckpt.replicates,
                ckpt.samples_per_replicate,
                study.uq_planned_samples,
                study.uq_replicates,
                study.uq_samples_per_replicate
            ),
        ));
    }
    if ckpt.samples_completed != ckpt.sample_values.len()
        || ckpt.samples_completed > ckpt.samples_planned
    {
        return Err(Failure::refused(
            "cli-assembly-study-resume",
            format!(
                "UQ checkpoint sample cursor {} inconsistent with {} stored values / {} planned",
                ckpt.samples_completed,
                ckpt.sample_values.len(),
                ckpt.samples_planned
            ),
        ));
    }
    if ckpt.sample_values.iter().any(|v| !v.is_finite()) {
        return Err(Failure::refused(
            "cli-assembly-study-resume-corrupt",
            "UQ checkpoint contains non-finite retained observation",
        ));
    }
    if ckpt.evals_used > study.spec.max_evals {
        return Err(Failure::refused(
            "cli-assembly-study-resume",
            format!(
                "UQ checkpoint evals_used ({}) exceeds admitted max_evals ({})",
                ckpt.evals_used, study.spec.max_evals
            ),
        ));
    }
    if ckpt.evals_used < ckpt.samples_completed
        || ckpt.verification_evals > ckpt.evals_used
        || ckpt.failed_trial_evals > ckpt.evals_used
    {
        return Err(Failure::refused(
            "cli-assembly-study-resume",
            format!(
                "UQ checkpoint counters inconsistent: evals_used={}, samples_completed={}, verif={}, failed={}",
                ckpt.evals_used,
                ckpt.samples_completed,
                ckpt.verification_evals,
                ckpt.failed_trial_evals
            ),
        ));
    }
    match uq.method {
        UqMethod::Lhs | UqMethod::Qmc => {
            if ckpt.native_uq_bytes.as_ref().is_none_or(Vec::is_empty) {
                return Err(Failure::refused(
                    "cli-assembly-study-resume",
                    format!(
                        "UQ checkpoint for `{}` is missing required native fs-uq checkpoint state",
                        uq.method.as_str()
                    ),
                ));
            }
        }
        UqMethod::AnytimePassProb => {
            if ckpt.native_uq_bytes.is_some() {
                return Err(Failure::refused(
                    "cli-assembly-study-resume",
                    "anytime-pass-prob checkpoint carried unexpected binary QMC/LHS payload",
                ));
            }
        }
        UqMethod::Tangent => unreachable!("refused above"),
    }
    Ok(())
}

fn map_uq_ckpt_err(method: &str, err: UqCheckpointError) -> Failure {
    match err {
        UqCheckpointError::IdentityMismatch => Failure::refused(
            "cli-assembly-study-resume-identity",
            format!(
                "{method} native checkpoint identity mismatch (source, pack, plan, or layout changed)"
            ),
        ),
        UqCheckpointError::IntegrityMismatch => Failure::refused(
            "cli-assembly-study-resume-corrupt",
            format!("{method} native checkpoint BLAKE3 integrity check failed"),
        ),
        other => Failure::refused(
            "cli-assembly-study-resume",
            format!("{method} native checkpoint refused: {other:?}"),
        ),
    }
}

/// Verify a deserialized `UqCheckpoint` (including native `fs-uq` BLAKE3 integrity,
/// identity, observation bit-equality, and paused-vs-completed status consistency)
/// before resuming or returning a completed receipt idempotently (`3gc12.17.5`).
pub(super) fn verify_uq_checkpoint_for_resume(
    study: &AdmittedStudy,
    ckpt: &UqCheckpoint,
    receipt_completed: bool,
) -> Result<()> {
    let uq = study.spec.uncertainty.as_ref().ok_or_else(|| {
        Failure::refused(
            "cli-assembly-study-uq",
            "uncertainty study missing `(uncertainty ...)`",
        )
    })?;
    validate_uq_checkpoint(study, uq, ckpt)?;

    let card_params = &study.card_params;
    let mut uq_params: Vec<ParameterUncertainty> = Vec::new();
    for v in &study.spec.continuous_vars {
        let unit = fs_fsim::dims_to_unit(v.initial.dims)
            .unwrap_or("1")
            .to_owned();
        uq_params.push(ParameterUncertainty::uniform(
            &v.name,
            v.lower.value,
            v.upper.value,
            &unit,
        ));
    }
    for cp in card_params {
        let lo = cp.nominal - cp.half_width;
        let hi = cp.nominal + cp.half_width;
        uq_params.push(ParameterUncertainty::uniform(&cp.name, lo, hi, &cp.unit));
    }
    if uq_params.is_empty() || uq_params.len() != study.uq_dim {
        return Err(Failure::refused(
            "cli-assembly-study-resume",
            format!(
                "UQ parameter dimension mismatch (discovered {}, admitted {})",
                uq_params.len(),
                study.uq_dim
            ),
        ));
    }
    let compliance_threshold = uq
        .requirement
        .as_ref()
        .filter(|r| r.relation == RequirementRelation::AtMost)
        .map(|r| r.limit.value);

    match uq.method {
        UqMethod::Lhs => {
            let plan = LhsPlan {
                target_qoi: uq.probe.clone(),
                compliance_threshold,
                parameters: uq_params,
                correlation: CorrelationModel::Independent,
                replicates: study.uq_replicates,
                samples_per_replicate: study.uq_samples_per_replicate,
                seed: study.spec.seed,
            };
            let native_bytes = ckpt.native_uq_bytes.as_deref().ok_or_else(|| {
                Failure::refused(
                    "cli-assembly-study-resume",
                    "LHS checkpoint missing native fs-uq state",
                )
            })?;
            let restored = LhsExecution::restore(&plan, study.study_id, native_bytes)
                .map_err(|e| map_uq_ckpt_err("LHS", e))?;
            if restored.observations().len() != ckpt.sample_values.len()
                || restored
                    .observations()
                    .iter()
                    .zip(&ckpt.sample_values)
                    .any(|(&a, &b)| a.to_bits() != b.to_bits())
            {
                return Err(Failure::refused(
                    "cli-assembly-study-resume-corrupt",
                    "LHS checkpoint sample values disagree with restored fs-uq observations",
                ));
            }
            let is_complete = restored.report().status == UqStatus::Complete;
            if receipt_completed != is_complete {
                return Err(Failure::refused(
                    "cli-assembly-study-resume",
                    format!(
                        "LHS receipt completion state ({receipt_completed}) disagrees with native checkpoint ({is_complete})"
                    ),
                ));
            }
        }
        UqMethod::Qmc => {
            let plan = UqPlan {
                target_qoi: uq.probe.clone(),
                compliance_threshold,
                parameters: uq_params,
                correlation: CorrelationModel::Independent,
                method: PropagationMethod::QuasiMonteCarlo,
                budget_max_samples: study.uq_planned_samples,
                seed: study.spec.seed,
            };
            let cfg = QmcConfig {
                replicates: study.uq_replicates,
                samples_per_replicate: study.uq_samples_per_replicate,
            };
            let native_bytes = ckpt.native_uq_bytes.as_deref().ok_or_else(|| {
                Failure::refused(
                    "cli-assembly-study-resume",
                    "QMC checkpoint missing native fs-uq state",
                )
            })?;
            let restored = QmcExecution::restore(&plan, cfg, study.study_id, native_bytes)
                .map_err(|e| map_uq_ckpt_err("QMC", e))?;
            if restored.observations().len() != ckpt.sample_values.len()
                || restored
                    .observations()
                    .iter()
                    .zip(&ckpt.sample_values)
                    .any(|(&a, &b)| a.to_bits() != b.to_bits())
            {
                return Err(Failure::refused(
                    "cli-assembly-study-resume-corrupt",
                    "QMC checkpoint sample values disagree with restored fs-uq observations",
                ));
            }
            let is_complete = restored.report().status == UqStatus::Complete;
            if receipt_completed != is_complete {
                return Err(Failure::refused(
                    "cli-assembly-study-resume",
                    format!(
                        "QMC receipt completion state ({receipt_completed}) disagrees with native checkpoint ({is_complete})"
                    ),
                ));
            }
        }
        UqMethod::AnytimePassProb => {
            let req = uq.requirement.as_ref().ok_or_else(|| {
                Failure::refused(
                    "cli-assembly-study-resume",
                    "anytime-pass-prob study missing requirement",
                )
            })?;
            let indicators: Vec<f64> = ckpt
                .sample_values
                .iter()
                .map(|&v| {
                    let pass = match req.relation {
                        RequirementRelation::AtMost => v <= req.limit.value,
                        RequirementRelation::AtLeast => v >= req.limit.value,
                    };
                    if pass { 1.0 } else { 0.0 }
                })
                .collect();
            let state =
                AnytimeProbabilityState::from_observations(uq.alpha, uq.half_width, &indicators)
                    .map_err(|e| Failure::refused("cli-assembly-study-resume", e))?;
            let is_complete =
                state.is_converged() || ckpt.samples_completed >= study.uq_planned_samples;
            if receipt_completed != is_complete {
                return Err(Failure::refused(
                    "cli-assembly-study-resume",
                    format!(
                        "anytime-pass-prob receipt completion state ({receipt_completed}) disagrees with restored observation state ({is_complete})"
                    ),
                ));
            }
        }
        UqMethod::Tangent => unreachable!("refused in validate_uq_checkpoint"),
    }
    Ok(())
}

/// Execute an uncertainty propagation study over an admitted assembly via `fs-uq`.
#[cfg(test)]
pub(super) fn run_uncertainty_study(
    study: &AdmittedStudy,
    step_limit_this_invocation: Option<usize>,
    consumed_wall_s: f64,
    wall_elapsed_fn: &dyn Fn() -> f64,
) -> Result<UqRunOutcome> {
    run_uncertainty_study_resuming(
        study,
        None,
        step_limit_this_invocation,
        consumed_wall_s,
        wall_elapsed_fn,
    )
}

/// Execute or resume an uncertainty propagation study over an admitted assembly via `fs-uq`.
pub(super) fn run_uncertainty_study_resuming(
    study: &AdmittedStudy,
    resume_from: Option<UqCheckpoint>,
    step_limit_this_invocation: Option<usize>,
    consumed_wall_s: f64,
    wall_elapsed_fn: &dyn Fn() -> f64,
) -> Result<UqRunOutcome> {
    let gate = std::sync::Arc::new(CancelGate::new_clock_free());
    let remaining = study.effective_wall_budget_s - consumed_wall_s - wall_elapsed_fn();
    crate::assembly_run::with_wall_limit(&gate, remaining, || {
        run_uncertainty_study_with_evaluator_resuming(
            study,
            resume_from,
            step_limit_this_invocation,
            consumed_wall_s,
            wall_elapsed_fn,
            &mut LiveStudyEvaluator(gate.clone()),
        )
    })
}

/// Execute an uncertainty study through an explicit `StudyEvaluator`.
#[cfg(test)]
pub(super) fn run_uncertainty_study_with_evaluator<E: StudyEvaluator>(
    study: &AdmittedStudy,
    step_limit_this_invocation: Option<usize>,
    consumed_wall_s: f64,
    wall_elapsed_fn: &dyn Fn() -> f64,
    evaluator: &mut E,
) -> Result<UqRunOutcome> {
    run_uncertainty_study_with_evaluator_resuming(
        study,
        None,
        step_limit_this_invocation,
        consumed_wall_s,
        wall_elapsed_fn,
        evaluator,
    )
}

/// Execute or resume an uncertainty study through an explicit `StudyEvaluator`.
#[allow(clippy::too_many_lines)]
pub(super) fn run_uncertainty_study_with_evaluator_resuming<E: StudyEvaluator>(
    study: &AdmittedStudy,
    resume_from: Option<UqCheckpoint>,
    step_limit_this_invocation: Option<usize>,
    consumed_wall_s: f64,
    wall_elapsed_fn: &dyn Fn() -> f64,
    evaluator: &mut E,
) -> Result<UqRunOutcome> {
    if !study.uq_granted {
        return Err(Failure::refused(
            "cli-assembly-study-capability",
            "uncertainty execution lacks required `fs-uq` capability",
        ));
    }
    let uq = study.spec.uncertainty.as_ref().ok_or_else(|| {
        Failure::refused(
            "cli-assembly-study-uq",
            "uncertainty study missing `(uncertainty ...)`",
        )
    })?;
    if uq.method == UqMethod::Tangent && !study.adjoint_granted {
        return Err(Failure::refused(
            "cli-assembly-study-capability",
            "tangent UQ execution lacks required `fs-adjoint`/model `assembly.adjoint` capability",
        ));
    }
    if let Some(prev) = &resume_from {
        validate_uq_checkpoint(study, uq, prev)?;
    }

    let card_params = &study.card_params;

    // Build joint parameter list: continuous study vars first, then discovered card claims.
    let mut uq_params: Vec<ParameterUncertainty> = Vec::new();
    let mut param_meta: Vec<(String, f64, f64, String)> = Vec::new();
    for v in &study.spec.continuous_vars {
        let unit = fs_fsim::dims_to_unit(v.initial.dims)
            .unwrap_or("1")
            .to_owned();
        uq_params.push(ParameterUncertainty::uniform(
            &v.name,
            v.lower.value,
            v.upper.value,
            &unit,
        ));
        param_meta.push((v.name.clone(), v.lower.value, v.upper.value, unit));
    }
    for cp in card_params {
        let lo = cp.nominal - cp.half_width;
        let hi = cp.nominal + cp.half_width;
        uq_params.push(ParameterUncertainty::uniform(&cp.name, lo, hi, &cp.unit));
        param_meta.push((cp.name.clone(), lo, hi, cp.unit.clone()));
    }
    if uq_params.is_empty() || uq_params.len() != study.uq_dim {
        return Err(Failure::refused(
            "cli-assembly-study-uq",
            format!(
                "uncertainty parameter dimension mismatch (discovered {}, preflight admitted {})",
                uq_params.len(),
                study.uq_dim
            ),
        ));
    }

    let n_cont = study.spec.continuous_vars.len();
    let unit_default = if uq.resolved_unit.is_empty() {
        "SI".to_owned()
    } else {
        uq.resolved_unit.clone()
    };

    let (prior_evals, prior_verif, prior_failed) = resume_from.as_ref().map_or((0, 0, 0), |c| {
        (c.evals_used, c.verification_evals, c.failed_trial_evals)
    });
    let mut guard = BudgetGuard::new(
        evaluator,
        study,
        prior_evals,
        prior_verif,
        prior_failed,
        step_limit_this_invocation,
        consumed_wall_s,
        wall_elapsed_fn,
    );

    let empty_stopped =
        |guard: &BudgetGuard<'_, E>,
         status: &'static str,
         stop_reason: &str,
         planned: usize,
         params: Vec<(String, f64, f64, String)>| UqRunOutcome {
            uq_semantics_version: UQ_SEMANTICS_VERSION,
            status,
            stop_reason: stop_reason.to_owned(),
            method: uq.method.as_str().to_owned(),
            probe: uq.probe.clone(),
            stat: uq.stat.as_str().to_owned(),
            unit: unit_default.clone(),
            parameters: params,
            samples_completed: 0,
            samples_planned: planned,
            nominal_value: None,
            nominal_compliant: None,
            mean: f64::NAN,
            variance: f64::NAN,
            std_dev: f64::NAN,
            standard_error: None,
            standard_error_reason: Some("no completed samples".to_owned()),
            min: f64::NAN,
            max: f64::NAN,
            q05: None,
            q50: None,
            q95: None,
            tail_quantiles_reason: Some("no completed samples".to_owned()),
            compliance_prob: None,
            compliance_prob_model: None,
            anytime_cs: None,
            tangent_verification: None,
            sample_values: Vec::new(),
            max_energy_residual_j: None,
            budget: guard.summary(),
            checkpoint: None,
        };

    // Expired wall clock on a FRESH entry: execute zero draws and synthesize zero observations.
    // On a RESUMED entry, fall through to the method arm with `allowance = 0` so the paid-for
    // prefix observations and checkpoint stay intact.
    if resume_from.is_none() && guard.wall_exhausted() {
        return Ok(empty_stopped(
            &guard,
            "budget-exhausted",
            "wall-time budget exhausted",
            study.uq_planned_samples,
            param_meta,
        ));
    }

    let compliance_threshold = uq
        .requirement
        .as_ref()
        .filter(|r| r.relation == RequirementRelation::AtMost)
        .map(|r| r.limit.value);
    let passes_req = |val: f64| -> Option<bool> {
        uq.requirement.as_ref().map(|r| match r.relation {
            RequirementRelation::AtMost => val <= r.limit.value,
            RequirementRelation::AtLeast => val >= r.limit.value,
        })
    };

    match uq.method {
        UqMethod::Lhs => {
            let reps = study.uq_replicates;
            let spr = study.uq_samples_per_replicate;
            let total = study.uq_planned_samples;
            let plan = LhsPlan {
                target_qoi: uq.probe.clone(),
                compliance_threshold,
                parameters: uq_params,
                correlation: CorrelationModel::Independent,
                replicates: reps,
                samples_per_replicate: spr,
                seed: study.spec.seed,
            };
            let (mut exec, mut sample_values, mut unit_out, mut max_res) = if let Some(prev) =
                resume_from
            {
                let native_bytes = prev.native_uq_bytes.as_deref().ok_or_else(|| {
                    Failure::refused(
                        "cli-assembly-study-resume",
                        "LHS checkpoint missing native fs-uq state",
                    )
                })?;
                let restored = LhsExecution::restore(&plan, study.study_id, native_bytes)
                    .map_err(|e| map_uq_ckpt_err("LHS", e))?;
                if restored.observations().len() != prev.sample_values.len()
                    || restored
                        .observations()
                        .iter()
                        .zip(&prev.sample_values)
                        .any(|(&a, &b)| a.to_bits() != b.to_bits())
                {
                    return Err(Failure::refused(
                        "cli-assembly-study-resume-corrupt",
                        "LHS checkpoint sample values disagree with restored fs-uq observations",
                    ));
                }
                (
                    restored,
                    prev.sample_values,
                    prev.unit,
                    prev.max_energy_residual_j,
                )
            } else {
                let fresh = LhsExecution::new(&plan)
                    .map_err(|e| Failure::refused("cli-assembly-study-uq", e))?;
                (fresh, Vec::new(), unit_default.clone(), None)
            };

            let remaining = total.saturating_sub(sample_values.len());
            let allowance = if guard.wall_exhausted() {
                0
            } else {
                remaining.min(guard.remaining_for_this_call())
            };
            let guard_cell = RefCell::new(guard);
            let mut first_err: Option<Failure> = None;
            let mut stopped_during_cb: Option<BudgetStop> = None;

            let rep = exec.advance_interruptible(
                allowance,
                || guard_cell.borrow().check_eval_budget().is_err(),
                |coords| -> std::result::Result<Option<f64>, String> {
                    let x_cont = &coords[..n_cont];
                    let mut edits = BTreeMap::new();
                    for (idx, cp) in card_params.iter().enumerate() {
                        edits.insert(
                            (cp.card_hash, cp.claim_id),
                            coords[n_cont + idx] - cp.nominal,
                        );
                    }
                    let mut g = guard_cell.borrow_mut();
                    match g.spend_uq(study, x_cont, &edits, &uq.probe, uq.stat, false) {
                        Guarded::Ok((v, u, r)) => {
                            sample_values.push(v);
                            unit_out = u;
                            if let Some(d) = r {
                                max_res = Some(max_res.map_or(d.abs(), |prev| prev.max(d.abs())));
                            }
                            Ok(Some(v))
                        }
                        Guarded::Stopped(stop) => {
                            stopped_during_cb = Some(stop);
                            Ok(None)
                        }
                        Guarded::Err(e) => {
                            let msg = e.message.clone();
                            first_err = Some(e);
                            Err(msg)
                        }
                    }
                },
            );
            let guard = guard_cell.into_inner();
            if let Some(err) = first_err {
                return Err(err);
            }
            if stopped_during_cb.is_none() && rep.status == UqStatus::Refused {
                return Err(Failure::refused(
                    "cli-assembly-study-uq",
                    rep.rejection_reason
                        .unwrap_or_else(|| "LHS propagation refused".to_owned()),
                ));
            }
            let (status, stop_reason) = if let Some(stop) = stopped_during_cb {
                stop.status_and_reason()
            } else {
                classify_uq_stop(
                    rep.status == UqStatus::Complete,
                    "lhs-complete",
                    &guard,
                    step_limit_this_invocation,
                )
            };
            let native_bytes = exec.checkpoint(study.study_id).map_err(|e| {
                Failure::refused(
                    "cli-assembly-study-uq",
                    format!("failed to seal LHS checkpoint: {e:?}"),
                )
            })?;
            let stats = summarize_samples(&sample_values);
            let se = rep.estimate.and_then(|e| e.standard_error);
            let se_reason = if se.is_some() {
                None
            } else {
                Some(format!(
                    "replicated LHS mean SE requires at least 2 complete replicates (completed {})",
                    rep.completed_replicates
                ))
            };
            let comp = compute_empirical_pass_prob(&sample_values, passes_req);
            let uq_ckpt = UqCheckpoint {
                study_id: study.study_id.to_hex(),
                method: uq.method.as_str().to_owned(),
                uq_dim: study.uq_dim,
                samples_planned: total,
                replicates: reps,
                samples_per_replicate: spr,
                samples_completed: sample_values.len(),
                evals_used: guard.evals_used,
                verification_evals: guard.verification_evals,
                failed_trial_evals: guard.failed_trial_evals,
                unit: unit_out.clone(),
                max_energy_residual_j: max_res,
                sample_values: sample_values.clone(),
                native_uq_bytes: Some(native_bytes),
            };
            Ok(UqRunOutcome {
                uq_semantics_version: UQ_SEMANTICS_VERSION,
                status,
                stop_reason: stop_reason.to_owned(),
                method: uq.method.as_str().to_owned(),
                probe: uq.probe.clone(),
                stat: uq.stat.as_str().to_owned(),
                unit: unit_out,
                parameters: param_meta,
                samples_completed: sample_values.len(),
                samples_planned: total,
                nominal_value: None,
                nominal_compliant: None,
                mean: stats.mean,
                variance: stats.variance,
                std_dev: stats.std_dev,
                standard_error: se,
                standard_error_reason: se_reason,
                min: stats.min,
                max: stats.max,
                q05: stats.q05,
                q50: stats.q50,
                q95: stats.q95,
                tail_quantiles_reason: stats.tail_reason,
                compliance_prob: comp,
                compliance_prob_model: comp.map(|_| "empirical-lhs".to_owned()),
                anytime_cs: None,
                tangent_verification: None,
                sample_values,
                max_energy_residual_j: max_res,
                budget: guard.summary(),
                checkpoint: Some(uq_ckpt),
            })
        }
        UqMethod::Qmc => {
            let reps = study.uq_replicates;
            let spr = study.uq_samples_per_replicate;
            let total = study.uq_planned_samples;
            let plan = UqPlan {
                target_qoi: uq.probe.clone(),
                compliance_threshold,
                parameters: uq_params,
                correlation: CorrelationModel::Independent,
                method: PropagationMethod::QuasiMonteCarlo,
                budget_max_samples: total,
                seed: study.spec.seed,
            };
            let cfg = QmcConfig {
                replicates: reps,
                samples_per_replicate: spr,
            };
            let (mut exec, mut sample_values, mut unit_out, mut max_res) = if let Some(prev) =
                resume_from
            {
                let native_bytes = prev.native_uq_bytes.as_deref().ok_or_else(|| {
                    Failure::refused(
                        "cli-assembly-study-resume",
                        "QMC checkpoint missing native fs-uq state",
                    )
                })?;
                let restored = QmcExecution::restore(&plan, cfg, study.study_id, native_bytes)
                    .map_err(|e| map_uq_ckpt_err("QMC", e))?;
                if restored.observations().len() != prev.sample_values.len()
                    || restored
                        .observations()
                        .iter()
                        .zip(&prev.sample_values)
                        .any(|(&a, &b)| a.to_bits() != b.to_bits())
                {
                    return Err(Failure::refused(
                        "cli-assembly-study-resume-corrupt",
                        "QMC checkpoint sample values disagree with restored fs-uq observations",
                    ));
                }
                (
                    restored,
                    prev.sample_values,
                    prev.unit,
                    prev.max_energy_residual_j,
                )
            } else {
                let fresh = QmcExecution::new(&plan, cfg)
                    .map_err(|e| Failure::refused("cli-assembly-study-uq", e))?;
                (fresh, Vec::new(), unit_default.clone(), None)
            };

            let remaining = total.saturating_sub(sample_values.len());
            let allowance = if guard.wall_exhausted() {
                0
            } else {
                remaining.min(guard.remaining_for_this_call())
            };
            let guard_cell = RefCell::new(guard);
            let mut first_err: Option<Failure> = None;
            let mut stopped_during_cb: Option<BudgetStop> = None;

            let rep = exec.advance_interruptible(
                allowance,
                || guard_cell.borrow().check_eval_budget().is_err(),
                |coords| -> std::result::Result<Option<f64>, String> {
                    let x_cont = &coords[..n_cont];
                    let mut edits = BTreeMap::new();
                    for (idx, cp) in card_params.iter().enumerate() {
                        edits.insert(
                            (cp.card_hash, cp.claim_id),
                            coords[n_cont + idx] - cp.nominal,
                        );
                    }
                    let mut g = guard_cell.borrow_mut();
                    match g.spend_uq(study, x_cont, &edits, &uq.probe, uq.stat, false) {
                        Guarded::Ok((v, u, r)) => {
                            sample_values.push(v);
                            unit_out = u;
                            if let Some(d) = r {
                                max_res = Some(max_res.map_or(d.abs(), |prev| prev.max(d.abs())));
                            }
                            Ok(Some(v))
                        }
                        Guarded::Stopped(stop) => {
                            stopped_during_cb = Some(stop);
                            Ok(None)
                        }
                        Guarded::Err(e) => {
                            let msg = e.message.clone();
                            first_err = Some(e);
                            Err(msg)
                        }
                    }
                },
            );
            let guard = guard_cell.into_inner();
            if let Some(err) = first_err {
                return Err(err);
            }
            if stopped_during_cb.is_none() && rep.status == UqStatus::Refused {
                return Err(Failure::refused(
                    "cli-assembly-study-uq",
                    rep.rejection_reason
                        .unwrap_or_else(|| "QMC propagation refused".to_owned()),
                ));
            }
            let (status, stop_reason) = if let Some(stop) = stopped_during_cb {
                stop.status_and_reason()
            } else {
                classify_uq_stop(
                    rep.status == UqStatus::Complete,
                    "qmc-complete",
                    &guard,
                    step_limit_this_invocation,
                )
            };
            let native_bytes = exec.checkpoint(study.study_id).map_err(|e| {
                Failure::refused(
                    "cli-assembly-study-uq",
                    format!("failed to seal QMC checkpoint: {e:?}"),
                )
            })?;
            let stats = summarize_samples(&sample_values);
            let se = rep.estimate.and_then(|e| e.standard_error);
            let se_reason = if se.is_some() {
                None
            } else {
                Some(format!(
                    "replicated QMC mean SE requires at least 2 complete replicates (completed {})",
                    rep.completed_replicates
                ))
            };
            let comp = compute_empirical_pass_prob(&sample_values, passes_req);
            let uq_ckpt = UqCheckpoint {
                study_id: study.study_id.to_hex(),
                method: uq.method.as_str().to_owned(),
                uq_dim: study.uq_dim,
                samples_planned: total,
                replicates: reps,
                samples_per_replicate: spr,
                samples_completed: sample_values.len(),
                evals_used: guard.evals_used,
                verification_evals: guard.verification_evals,
                failed_trial_evals: guard.failed_trial_evals,
                unit: unit_out.clone(),
                max_energy_residual_j: max_res,
                sample_values: sample_values.clone(),
                native_uq_bytes: Some(native_bytes),
            };
            Ok(UqRunOutcome {
                uq_semantics_version: UQ_SEMANTICS_VERSION,
                status,
                stop_reason: stop_reason.to_owned(),
                method: uq.method.as_str().to_owned(),
                probe: uq.probe.clone(),
                stat: uq.stat.as_str().to_owned(),
                unit: unit_out,
                parameters: param_meta,
                samples_completed: sample_values.len(),
                samples_planned: total,
                nominal_value: None,
                nominal_compliant: None,
                mean: stats.mean,
                variance: stats.variance,
                std_dev: stats.std_dev,
                standard_error: se,
                standard_error_reason: se_reason,
                min: stats.min,
                max: stats.max,
                q05: stats.q05,
                q50: stats.q50,
                q95: stats.q95,
                tail_quantiles_reason: stats.tail_reason,
                compliance_prob: comp,
                compliance_prob_model: comp.map(|_| "empirical-qmc".to_owned()),
                anytime_cs: None,
                tangent_verification: None,
                sample_values,
                max_energy_residual_j: max_res,
                budget: guard.summary(),
                checkpoint: Some(uq_ckpt),
            })
        }
        UqMethod::AnytimePassProb => {
            let req = uq.requirement.as_ref().expect("validated requirement");
            let dim = param_meta.len();
            let seed = study.spec.seed;
            let planned = study.uq_planned_samples;
            let max_n = planned.min(study.spec.max_evals) as u64;
            let (mut state, mut sample_values, mut unit_out, mut max_res) =
                if let Some(prev) = resume_from {
                    let indicators: Vec<f64> = prev
                        .sample_values
                        .iter()
                        .map(|&v| {
                            let pass = match req.relation {
                                RequirementRelation::AtMost => v <= req.limit.value,
                                RequirementRelation::AtLeast => v >= req.limit.value,
                            };
                            if pass { 1.0 } else { 0.0 }
                        })
                        .collect();
                    let restored = AnytimeProbabilityState::from_observations(
                        uq.alpha,
                        uq.half_width,
                        &indicators,
                    )
                    .map_err(|e| Failure::refused("cli-assembly-study-resume", e))?;
                    (
                        restored,
                        prev.sample_values,
                        prev.unit,
                        prev.max_energy_residual_j,
                    )
                } else {
                    let fresh = AnytimeProbabilityState::new(uq.alpha, uq.half_width)
                        .map_err(|e| Failure::refused("cli-assembly-study-uq", e))?;
                    (fresh, Vec::new(), unit_default.clone(), None)
                };

            let remaining = planned.saturating_sub(sample_values.len());
            let allowance = if guard.wall_exhausted() {
                0
            } else {
                remaining.min(guard.remaining_for_this_call()) as u64
            };
            let guard_cell = RefCell::new(guard);
            let mut stopped_during_cb: Option<BudgetStop> = None;

            let step_res = state.advance_interruptible(
                allowance,
                max_n,
                || guard_cell.borrow().check_eval_budget().is_err(),
                |draw_idx: u64| -> std::result::Result<Option<f64>, Failure> {
                    let mut coords = Vec::with_capacity(dim);
                    for (j, &(_, lo, hi, _)) in param_meta.iter().enumerate() {
                        let u01 = keyed_uniform01(seed, draw_idx, j as u64);
                        coords.push(lo + u01 * (hi - lo));
                    }
                    let x_cont = &coords[..n_cont];
                    let mut edits = BTreeMap::new();
                    for (idx, cp) in card_params.iter().enumerate() {
                        edits.insert(
                            (cp.card_hash, cp.claim_id),
                            coords[n_cont + idx] - cp.nominal,
                        );
                    }
                    let mut g = guard_cell.borrow_mut();
                    match g.spend_uq(study, x_cont, &edits, &uq.probe, uq.stat, false) {
                        Guarded::Ok((v, u, r)) => {
                            sample_values.push(v);
                            unit_out = u;
                            if let Some(d) = r {
                                max_res = Some(max_res.map_or(d.abs(), |prev| prev.max(d.abs())));
                            }
                            let pass = match req.relation {
                                RequirementRelation::AtMost => v <= req.limit.value,
                                RequirementRelation::AtLeast => v >= req.limit.value,
                            };
                            Ok(Some(if pass { 1.0 } else { 0.0 }))
                        }
                        Guarded::Stopped(stop) => {
                            stopped_during_cb = Some(stop);
                            Ok(None)
                        }
                        Guarded::Err(e) => Err(e),
                    }
                },
            );
            let guard = guard_cell.into_inner();
            let outcome = match step_res {
                Ok(out) => out,
                Err(AnytimeStepError::Callback(failure)) => return Err(failure),
                Err(AnytimeStepError::InvalidObservation(value)) => {
                    return Err(Failure::refused(
                        "cli-assembly-study-uq",
                        format!("anytime draw produced invalid indicator {value}"),
                    ));
                }
            };

            let (status, stop_reason) = if let Some(stop) = stopped_during_cb {
                stop.status_and_reason()
            } else {
                match outcome.status {
                    AnytimeAdvanceStatus::Converged => ("completed", "anytime-converged"),
                    AnytimeAdvanceStatus::BudgetTruncated => {
                        if sample_values.len() >= planned {
                            ("completed", "anytime-max-samples")
                        } else if guard.wall_exhausted() {
                            ("budget-exhausted", "wall-time budget exhausted")
                        } else if guard.evals_used >= guard.max_evals {
                            ("budget-exhausted", "max-evals")
                        } else if step_limit_this_invocation.is_some() {
                            ("paused", "evaluation-limit-this-invocation")
                        } else {
                            ("budget-exhausted", "max-evals")
                        }
                    }
                    AnytimeAdvanceStatus::Cancelled => {
                        if guard.wall_exhausted() {
                            ("budget-exhausted", "wall-time budget exhausted")
                        } else if guard.evals_used >= guard.max_evals {
                            ("budget-exhausted", "max-evals")
                        } else {
                            ("paused", "evaluation-limit-this-invocation")
                        }
                    }
                }
            };
            let est = outcome.estimate;
            let stats = summarize_samples(&sample_values);
            // Honest iid QoI mean SE (s / sqrt(n)), strictly distinct from the Bernoulli
            // compliance confidence-sequence radius `0.5 * (est.hi - est.lo)` in `anytime_cs`.
            let (se, se_reason) = if sample_values.len() >= 2 && stats.std_dev.is_finite() {
                (
                    Some(stats.std_dev / (sample_values.len() as f64).sqrt()),
                    None,
                )
            } else {
                (
                    None,
                    Some(format!(
                        "iid QoI mean SE requires at least 2 completed samples (got {}); probability bounds live in `anytime_cs`",
                        sample_values.len()
                    )),
                )
            };
            let comp = est.map(|e| e.mean);
            let uq_ckpt = UqCheckpoint {
                study_id: study.study_id.to_hex(),
                method: uq.method.as_str().to_owned(),
                uq_dim: study.uq_dim,
                samples_planned: planned,
                replicates: study.uq_replicates,
                samples_per_replicate: study.uq_samples_per_replicate,
                samples_completed: sample_values.len(),
                evals_used: guard.evals_used,
                verification_evals: guard.verification_evals,
                failed_trial_evals: guard.failed_trial_evals,
                unit: unit_out.clone(),
                max_energy_residual_j: max_res,
                sample_values: sample_values.clone(),
                native_uq_bytes: None,
            };
            Ok(UqRunOutcome {
                uq_semantics_version: UQ_SEMANTICS_VERSION,
                status,
                stop_reason: stop_reason.to_owned(),
                method: uq.method.as_str().to_owned(),
                probe: uq.probe.clone(),
                stat: uq.stat.as_str().to_owned(),
                unit: unit_out,
                parameters: param_meta,
                samples_completed: sample_values.len(),
                samples_planned: planned,
                nominal_value: None,
                nominal_compliant: None,
                mean: stats.mean,
                variance: stats.variance,
                std_dev: stats.std_dev,
                standard_error: se,
                standard_error_reason: se_reason,
                min: stats.min,
                max: stats.max,
                q05: stats.q05,
                q50: stats.q50,
                q95: stats.q95,
                tail_quantiles_reason: stats.tail_reason,
                compliance_prob: comp,
                compliance_prob_model: comp.map(|_| "anytime-valid-cs".to_owned()),
                anytime_cs: est,
                tangent_verification: None,
                sample_values,
                max_energy_residual_j: max_res,
                budget: guard.summary(),
                checkpoint: Some(uq_ckpt),
            })
        }
        UqMethod::Tangent => {
            // Expand first-order tangent propagation about the EXACT distribution means `mu`:
            // - continuous Uniform(lo, hi) -> midpoint `0.5 * (lo + hi)` (invariant to `:initial`)
            // - material-card Uniform(nominal - hw, nominal + hw) -> `nominal` (`delta = 0`)
            let mu_cont: Vec<f64> = study
                .spec
                .continuous_vars
                .iter()
                .map(|v| v.lower.value.midpoint(v.upper.value))
                .collect();
            let x_init: Vec<f64> = study
                .spec
                .continuous_vars
                .iter()
                .map(|v| v.initial.value)
                .collect();
            // A distinct nominal input can cross an inclusive requirement
            // even when its distance to the midpoint is tiny.
            let is_asymmetric = x_init != mu_cont;
            let mut mu_joint = mu_cont.clone();
            let mut half_widths: Vec<f64> = study
                .spec
                .continuous_vars
                .iter()
                .map(|v| v.upper.value.midpoint(-v.lower.value))
                .collect();
            for cp in card_params {
                mu_joint.push(cp.nominal);
                half_widths.push(cp.half_width);
            }
            let total_dim = mu_joint.len();

            // 1. Joint adjoint gradient solve at distribution mean `mu` (charged explicitly).
            let (_q_adj, grad) = match guard.spend_uq_tangent_adjoint(
                study,
                &mu_cont,
                card_params,
                &uq.probe,
                uq.stat,
                false,
            ) {
                Guarded::Ok(pair) => pair,
                Guarded::Stopped(stop) => {
                    let (status, reason) = stop.status_and_reason();
                    return Ok(empty_stopped(&guard, status, reason, 1, param_meta));
                }
                Guarded::Err(e) => return Err(Failure::refused("cli-assembly-study-uq", e)),
            };
            if grad.len() != total_dim {
                return Err(Failure::refused(
                    "cli-assembly-study-uq",
                    format!(
                        "tangent gradient length {} does not match total uncertain dimension {total_dim}",
                        grad.len()
                    ),
                ));
            }

            // 2. Verify ALL joint tangent derivatives (continuous + card) at `mu` via
            //    `fs_adjoint::verify_gradient`, charging every FD perturbation through `BudgetGuard`.
            let eps = 1.0e-5_f64;
            let dirs: Vec<Vec<f64>> = (0..total_dim)
                .map(|i| {
                    let mut d = vec![0.0; total_dim];
                    let mut s = (2.0 * half_widths[i])
                        .abs()
                        .max(mu_joint[i].abs())
                        .max(1.0e-6);
                    if i < n_cont
                        && matches!(
                            study.spec.continuous_vars[i].target,
                            super::spec::VarTarget::Geometry { .. }
                        )
                        && mu_joint[i] > 0.0
                        && eps * s >= 0.25 * mu_joint[i]
                    {
                        s = (0.25 * mu_joint[i]) / eps;
                    } else if i >= n_cont && mu_joint[i] > 0.0 && eps * s >= 0.25 * mu_joint[i] {
                        s = (0.25 * mu_joint[i]) / eps;
                    }
                    d[i] = s;
                    d
                })
                .collect();

            let guard_cell = RefCell::new(guard);
            let stopped_cell: RefCell<Option<BudgetStop>> = RefCell::new(None);
            let eval_q = |p: &[f64]| -> f64 {
                if stopped_cell.borrow().is_some() {
                    return f64::NAN;
                }
                let p_cont = &p[..n_cont];
                let mut edits = BTreeMap::new();
                for (idx, cp) in card_params.iter().enumerate() {
                    edits.insert((cp.card_hash, cp.claim_id), p[n_cont + idx] - cp.nominal);
                }
                let mut g = guard_cell.borrow_mut();
                match g.spend_uq(study, p_cont, &edits, &uq.probe, uq.stat, true) {
                    Guarded::Ok((v, _, _)) => v,
                    Guarded::Stopped(s) => {
                        *stopped_cell.borrow_mut() = Some(s);
                        f64::NAN
                    }
                    Guarded::Err(_) => f64::NAN,
                }
            };
            let verdict = verify_gradient(
                &eval_q,
                &mu_joint,
                &grad,
                &dirs,
                eps,
                study.spec.optimizer.gradient_tol,
            );
            let stopped = *stopped_cell.borrow();
            let mut guard = guard_cell.into_inner();
            if let Some(s) = stopped {
                let (status, reason) = s.status_and_reason();
                return Ok(empty_stopped(&guard, status, reason, 1, param_meta));
            }
            if !verdict.pass {
                return Err(Failure::refused(
                    "cli-assembly-study-gradient-verification-failed",
                    format!(
                        "tangent UQ gradient failed verify_gradient (max_rel_err={:.3e})",
                        verdict.max_rel_err
                    ),
                ));
            }

            // 3. Forward evaluation at distribution mean `mu` (charged explicitly).
            let (mean_val, mean_unit, mean_res) = match guard.spend_uq(
                study,
                &mu_cont,
                &BTreeMap::new(),
                &uq.probe,
                uq.stat,
                false,
            ) {
                Guarded::Ok(triple) => triple,
                Guarded::Stopped(s) => {
                    let (status, reason) = s.status_and_reason();
                    return Ok(empty_stopped(&guard, status, reason, 1, param_meta));
                }
                Guarded::Err(e) => return Err(e),
            };

            // 4. Separate nominal evaluation at `:initial` ONLY when asymmetric (`x_init != mu`).
            let (nominal_val, max_res) = if is_asymmetric {
                match guard.spend_uq(study, &x_init, &BTreeMap::new(), &uq.probe, uq.stat, false) {
                    Guarded::Ok((nv, _, nr)) => {
                        let mr = match (mean_res, nr) {
                            (Some(a), Some(b)) => Some(a.abs().max(b.abs())),
                            (Some(a), None) | (None, Some(a)) => Some(a.abs()),
                            (None, None) => None,
                        };
                        (nv, mr)
                    }
                    Guarded::Stopped(s) => {
                        let (status, reason) = s.status_and_reason();
                        return Ok(empty_stopped(&guard, status, reason, 1, param_meta));
                    }
                    Guarded::Err(e) => return Err(e),
                }
            } else {
                (mean_val, mean_res.map(f64::abs))
            };

            let mut var_sum = 0.0_f64;
            let mut active_half_widths: Vec<f64> = Vec::with_capacity(total_dim);
            let mut half_span = 0.0_f64;
            for (&hw, &g) in half_widths.iter().zip(&grad) {
                let a = (g * hw).abs();
                // For Uniform(-hw, +hw), Var(g * X) = (g * 2*hw)^2 / 12 = a^2 / 3.
                var_sum += (a * a) / 3.0;
                half_span += a;
                if !a.is_finite() || (a == 0.0 && g != 0.0 && hw != 0.0) {
                    return Err(Failure::refused(
                        "cli-assembly-study-uq",
                        "unrepresentable tangent contribution. Rescale the inputs or use sampling.",
                    ));
                }
                if a > 0.0 {
                    active_half_widths.push(a);
                }
            }
            if !var_sum.is_finite()
                || (!active_half_widths.is_empty() && var_sum == 0.0)
                || !(mean_val.abs() + half_span).is_finite()
            {
                return Err(Failure::refused(
                    "cli-assembly-study-uq",
                    "tangent variance or support exceeds numeric range",
                ));
            }
            let std_dev = var_sum.sqrt();
            let offset =
                uniform_quantile_offset(&active_half_widths, 0.05, || guard.wall_exhausted());
            if guard.wall_exhausted() {
                return Ok(empty_stopped(
                    &guard,
                    "budget-exhausted",
                    "wall-time budget exhausted",
                    1,
                    param_meta,
                ));
            }
            let (q05, q50, q95) = (
                offset.is_finite().then_some(mean_val + offset),
                Some(mean_val),
                offset.is_finite().then_some(mean_val - offset),
            );
            let (comp_prob, comp_model) = match &uq.requirement {
                Some(req) => {
                    let p = linear_uniform_compliance_prob(
                        mean_val,
                        &active_half_widths,
                        req.relation,
                        req.limit.value,
                    );
                    let model = if active_half_widths.is_empty() {
                        "deterministic-degenerate"
                    } else {
                        "linearized-uniform-tangent"
                    };
                    if p.is_finite() {
                        (Some(p), Some(model.to_owned()))
                    } else {
                        (
                            None,
                            Some("unavailable: tangent inversion accuracy budget".to_owned()),
                        )
                    }
                }
                None => (None, None),
            };
            let ver_rec = VerifiedGradientRecord {
                gradient: grad,
                max_rel_err: verdict.max_rel_err,
                informative_directions: verdict.informative_directions,
                pairs: verdict.pairs,
                pass: verdict.pass,
                tolerance: study.spec.optimizer.gradient_tol,
                fd_eps: eps,
            };
            Ok(UqRunOutcome {
                uq_semantics_version: UQ_SEMANTICS_VERSION,
                status: "completed",
                stop_reason: "tangent-complete".to_owned(),
                method: uq.method.as_str().to_owned(),
                probe: uq.probe.clone(),
                stat: uq.stat.as_str().to_owned(),
                unit: mean_unit,
                parameters: param_meta,
                samples_completed: 1,
                samples_planned: 1,
                nominal_value: Some(nominal_val),
                nominal_compliant: passes_req(nominal_val),
                mean: mean_val,
                variance: var_sum,
                std_dev,
                standard_error: None,
                standard_error_reason: Some(
                    "deterministic first-order tangent propagation has no sampling estimator SE"
                        .to_owned(),
                ),
                min: mean_val - half_span,
                max: mean_val + half_span,
                q05,
                q50,
                q95,
                tail_quantiles_reason: (!offset.is_finite())
                    .then(|| "tangent inversion accuracy budget exceeded".to_owned()),
                compliance_prob: comp_prob,
                compliance_prob_model: comp_model,
                anytime_cs: None,
                tangent_verification: Some(ver_rec),
                sample_values: vec![mean_val],
                max_energy_residual_j: max_res,
                budget: guard.summary(),
                checkpoint: None,
            })
        }
    }
}

fn classify_uq_stop<E: StudyEvaluator>(
    complete: bool,
    complete_reason: &'static str,
    guard: &BudgetGuard<'_, E>,
    step_limit_this_invocation: Option<usize>,
) -> (&'static str, &'static str) {
    if complete {
        ("completed", complete_reason)
    } else if guard.wall_exhausted() {
        ("budget-exhausted", "wall-time budget exhausted")
    } else if guard.evals_used >= guard.max_evals {
        ("budget-exhausted", "max-evals")
    } else if step_limit_this_invocation.is_some() {
        ("paused", "evaluation-limit-this-invocation")
    } else {
        ("budget-exhausted", "budget-truncated")
    }
}

/// Deterministic keyed SplitMix64 uniform draw in `(0, 1)` for anytime-valid CS sampling.
fn keyed_uniform01(seed: u64, draw: u64, dim: u64) -> f64 {
    let mut z = seed
        .wrapping_add(draw.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(dim.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    // Open interval (0, 1) with 53 bits of significand.
    #[allow(clippy::cast_precision_loss)]
    let u = ((z >> 11) as f64 + 0.5) * (1.0 / (1_u64 << 53) as f64);
    u
}

const EMPIRICAL_TAIL_MIN_SAMPLES: usize = 20;

struct EmpiricalSummary {
    mean: f64,
    variance: f64,
    std_dev: f64,
    min: f64,
    max: f64,
    q05: Option<f64>,
    q50: Option<f64>,
    q95: Option<f64>,
    tail_reason: Option<String>,
}

fn summarize_samples(vals: &[f64]) -> EmpiricalSummary {
    if vals.is_empty() {
        return EmpiricalSummary {
            mean: f64::NAN,
            variance: f64::NAN,
            std_dev: f64::NAN,
            min: f64::NAN,
            max: f64::NAN,
            q05: None,
            q50: None,
            q95: None,
            tail_reason: Some("no completed samples".to_owned()),
        };
    }
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    let (variance, std_dev) = if vals.len() > 1 {
        let var = vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0);
        (var, var.sqrt())
    } else {
        (f64::NAN, f64::NAN)
    };
    let mut sorted = vals.to_vec();
    sorted.sort_by(f64::total_cmp);
    // Type-7 linear-interpolated empirical quantile matching R / NumPy default.
    let q_interp = |p: f64| -> f64 {
        let h = p * (sorted.len() - 1) as f64;
        let lo = h.floor() as usize;
        let hi = h.ceil() as usize;
        let frac = h - lo as f64;
        sorted[lo] + frac * (sorted[hi] - sorted[lo])
    };
    let q50 = Some(q_interp(0.50));
    let (q05, q95, tail_reason) = if sorted.len() >= EMPIRICAL_TAIL_MIN_SAMPLES {
        (Some(q_interp(0.05)), Some(q_interp(0.95)), None)
    } else {
        (
            None,
            None,
            Some(format!(
                "empirical 5th/95th tail quantiles require at least {EMPIRICAL_TAIL_MIN_SAMPLES} completed samples (got {})",
                sorted.len()
            )),
        )
    };
    EmpiricalSummary {
        mean,
        variance,
        std_dev,
        min: sorted[0],
        max: *sorted.last().unwrap(),
        q05,
        q50,
        q95,
        tail_reason,
    }
}

/// 8-point Gauss-Legendre nodes and weights on `[-1, 1]`.
const GL8_NODES: [f64; 8] = [
    -0.960_289_856_497_536_3,
    -0.796_666_477_413_626_7,
    -0.525_532_409_916_329,
    -0.183_434_642_495_649_8,
    0.183_434_642_495_649_8,
    0.525_532_409_916_329,
    0.796_666_477_413_626_7,
    0.960_289_856_497_536_3,
];
const GL8_WEIGHTS: [f64; 8] = [
    0.101_228_536_290_376_26,
    0.222_381_034_453_374_47,
    0.313_706_645_877_887_3,
    0.362_683_783_378_361_98,
    0.362_683_783_378_361_98,
    0.313_706_645_877_887_3,
    0.222_381_034_453_374_47,
    0.101_228_536_290_376_26,
];

fn gl8_integrate(lo: f64, hi: f64, mut f: impl FnMut(f64) -> f64) -> f64 {
    if !(hi > lo) {
        return 0.0;
    }
    let mid = 0.5 * (lo + hi);
    let half = 0.5 * (hi - lo);
    let mut sum = 0.0;
    for i in 0..8 {
        sum += GL8_WEIGHTS[i] * f(mid + half * GL8_NODES[i]);
    }
    half * sum
}

fn sinc(u: f64) -> f64 {
    let a = u.abs();
    if a < 1.0e-4 {
        let u2 = u * u;
        1.0 - u2 / 6.0 + (u2 * u2) / 120.0
    } else {
        u.sin() / u
    }
}

// G1. For S a sum of independent centered uniforms, integrate the widest
// variable first. H_p(x) = E[(x+S)_+^p]/p! satisfies
// H_p(x) = (H_{p+1}(x+a) - H_{p+1}(x-a))/(2a) on the remaining variables.
// Stop as soon as the entire suffix lies on one side of zero. In particular,
// never subtract nearly equal powers across a narrow width far from a knot.
const EXACT_UNIFORM_DIM: usize = 10;

fn uniform_positive_part(x: f64, a: &[f64], p: usize) -> f64 {
    let radius = a.iter().sum::<f64>();
    if x <= -radius {
        return 0.0;
    }
    if x >= radius {
        // Coefficient of t^p in exp(x t) product sinh(a_i t)/(a_i t).
        // All terms are nonnegative. Descend to convolve in place.
        let mut c = [1.0; EXACT_UNIFORM_DIM + 1];
        for k in 1..=p {
            c[k] = c[k - 1] * x / k as f64;
        }
        for &width in a {
            for k in (2..=p).rev() {
                let mut term = 1.0;
                for j in (2..=k).step_by(2) {
                    term *= width * width / (j * (j + 1)) as f64;
                    c[k] += term * c[k - j];
                }
            }
        }
        return c[p];
    }
    let width = a[0];
    let rest = &a[1..];
    (uniform_positive_part(x + width, rest, p + 1) - uniform_positive_part(x - width, rest, p + 1))
        / (2.0 * width)
}

// Higher dimensions use bounded Fourier inversion. For any m leading factors,
// |sinc(a t)| <= min(1,1/(a t)) bounds the omitted integral above T by
// 1/(pi m T^m product(a_1..a_m)). Integrating sin((x+S)t)/t is equivalent
// to integrating cos(u t) for u between zero and x+S. Limiting panel phase
// to 2 bounds the GL8 truncation per panel by 2^17 (8!)^4 / (17^2 (16!)^3).
// These are numerical estimates for the tangent law, not interval certificates.
fn uniform_fourier(x: f64, a: &[f64], radius: f64) -> f64 {
    let mut log_product = 0.0;
    let mut cutoff = f64::INFINITY;
    for (i, &width) in a.iter().enumerate() {
        let m = (i + 1) as f64;
        log_product += width.ln();
        cutoff = cutoff.min(((-(std::f64::consts::PI * m * 1e-13).ln() - log_product) / m).exp());
    }
    let panels = (cutoff * (x.abs() + radius) / 2.0).ceil() as usize;
    if panels == 0 || panels.saturating_mul(a.len()) > 131_072 {
        return f64::NAN;
    }
    let step = cutoff / panels as f64;
    let (mut sum, mut correction) = (0.0, 0.0);
    for i in 0..panels {
        let area = gl8_integrate(i as f64 * step, (i + 1) as f64 * step, |t| {
            x * sinc(x * t) * a.iter().map(|w| sinc(w * t)).product::<f64>()
        });
        let y = area - correction;
        let next = sum + y;
        correction = (next - sum) - y;
        sum = next;
    }
    0.5 + sum / std::f64::consts::PI
}

fn normalized_uniform_widths(widths: &[f64]) -> Option<(f64, Vec<f64>)> {
    if widths.iter().any(|&a| !a.is_finite() || a < 0.0) {
        return None;
    }
    let scale = widths.iter().copied().fold(0.0, f64::max);
    let mut a: Vec<_> = widths
        .iter()
        .copied()
        .filter(|&w| w > 0.0)
        .map(|w| w / scale)
        .collect();
    a.sort_by(|x, y| y.total_cmp(x));
    // The widest normalized uniform bounds the density by 1/2. Omitting
    // this entire suffix changes any probability by at most EPSILON/2.
    let floor = f64::EPSILON / a.len().max(1) as f64;
    a.retain(|&w| w > floor);
    Some((scale, a))
}

fn uniform_cdf_sorted(x: f64, a: &[f64]) -> f64 {
    // A nonempty sum is continuous and symmetric even when the numerical
    // inversion away from the center would exceed its work limit.
    if x == 0.0 {
        return 0.5;
    }
    let radius: f64 = a.iter().sum();
    if x.abs() >= radius {
        return if x < 0.0 { 0.0 } else { 1.0 };
    }
    if x.abs() <= a[0] - a[1..].iter().sum::<f64>() {
        return (x + a[0]) / (2.0 * a[0]);
    }
    let tail = if a.len() <= EXACT_UNIFORM_DIM {
        uniform_positive_part(-x.abs(), a, 0)
    } else {
        uniform_fourier(-x.abs(), a, radius)
    };
    if !(-1e-12..=0.5 + 1e-12).contains(&tail) {
        return f64::NAN;
    }
    let tail = tail.clamp(0.0, 0.5);
    if x > 0.0 { 1.0 - tail } else { tail }
}

pub(super) fn linear_uniform_cdf_centered(x: f64, half_widths: &[f64]) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let Some((scale, a)) = normalized_uniform_widths(half_widths) else {
        return f64::NAN;
    };
    if a.is_empty() {
        return if x >= 0.0 { 1.0 } else { 0.0 };
    }
    uniform_cdf_sorted(x / scale, &a)
}

#[cfg(test)]
fn linear_uniform_quantile(mean: f64, half_widths: &[f64], p: f64) -> f64 {
    mean + uniform_quantile_offset(half_widths, p, || false)
}

fn uniform_quantile_offset(half_widths: &[f64], p: f64, expired: impl Fn() -> bool) -> f64 {
    let Some((scale, a)) = normalized_uniform_widths(half_widths) else {
        return f64::NAN;
    };
    if a.is_empty() || p == 0.5 {
        return 0.0;
    }
    let mut lo = -a.iter().sum::<f64>();
    let mut hi = 0.0;
    let target = p.min(1.0 - p);
    if target > 0.0 {
        for _ in 0..64 {
            if expired() {
                return f64::NAN;
            }
            let mid = lo.midpoint(hi);
            let cdf = uniform_cdf_sorted(mid, &a);
            if !cdf.is_finite() {
                return f64::NAN;
            }
            if cdf < target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo = lo.midpoint(hi);
    }
    scale * if p < 0.5 { lo } else { -lo }
}

pub(super) fn linear_uniform_compliance_prob(
    mean: f64,
    half_widths: &[f64],
    relation: RequirementRelation,
    limit: f64,
) -> f64 {
    // Reflect the entire centered law so tiny upper tails survive, and
    // equality at a deterministic atom counts for either inclusive limit.
    let x = match relation {
        RequirementRelation::AtMost => limit - mean,
        RequirementRelation::AtLeast => mean - limit,
    };
    linear_uniform_cdf_centered(x, half_widths)
}

fn compute_empirical_pass_prob(vals: &[f64], passes: impl Fn(f64) -> Option<bool>) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    let mut count = 0usize;
    for &v in vals {
        if passes(v)? {
            count += 1;
        }
    }
    Some(count as f64 / vals.len() as f64)
}

#[cfg(test)]
mod budget_and_limits_tests {
    use std::cell::Cell;

    use fs_blake3::hash_bytes;
    use fs_fsim::codec::{PackCatalog, admit_assembly_source};
    use fs_uq::anytime::AnytimeProbabilityState;

    use super::super::eval::{constraint_residual, materialize_assembly};
    use super::super::spec::{admit_study_source_in_memory, validate_step_override};
    use super::*;

    fn admit_slab_study(study_src: &str, asm_override: Option<&str>) -> Result<AdmittedStudy> {
        let asm_bytes = asm_override.map_or_else(
            || include_bytes!("../../../../examples/assemblies/srm1453_slab.fsim").to_vec(),
            |s| s.as_bytes().to_vec(),
        );
        let pack_bytes =
            include_bytes!("../../../../examples/assemblies/packs/eps-nist-srm1453-2013.fsmcdpk")
                .to_vec();
        let pack_hash = hash_bytes(&pack_bytes);
        let catalog = PackCatalog::from_raw_bytes(&[pack_bytes.as_slice()]).unwrap();
        let base_asm = admit_assembly_source(&asm_bytes, &catalog).unwrap();
        admit_study_source_in_memory(
            study_src,
            asm_bytes,
            vec![pack_bytes],
            &[pack_hash],
            Vec::new(),
            base_asm,
        )
    }

    fn admit_oscillator_study(
        study_src: &str,
        asm_override: Option<&str>,
        discrete_groups: Vec<Vec<Vec<u8>>>,
    ) -> Result<AdmittedStudy> {
        let asm_bytes = asm_override.map_or_else(
            || include_bytes!("../../../../examples/assemblies/forced_oscillator.fsim").to_vec(),
            |s| s.as_bytes().to_vec(),
        );
        let pack_bytes = include_bytes!(
            "../../../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
        )
        .to_vec();
        let pack_hash = hash_bytes(&pack_bytes);
        let catalog = PackCatalog::from_raw_bytes(&[pack_bytes.as_slice()]).unwrap();
        let base_asm = admit_assembly_source(&asm_bytes, &catalog).unwrap();
        admit_study_source_in_memory(
            study_src,
            asm_bytes,
            vec![pack_bytes],
            &[pack_hash],
            discrete_groups,
            base_asm,
        )
    }

    #[test]
    fn study_deadline_reaches_transient_and_stationary_adjoints() {
        // G4. No timing race. The watchdog requests cancellation before
        // the real kernels see the gate, including the tangent UQ route.
        let oscillator = admit_oscillator_study(
            include_str!("../../../../examples/studies/forced_oscillator_adjoint.fsim"),
            None,
            vec![],
        )
        .unwrap();
        let slab = admit_slab_study(
            include_str!("../../../../examples/studies/srm1453_slab_adjoint.fsim"),
            None,
        )
        .unwrap();
        let gate = std::sync::Arc::new(CancelGate::new_clock_free());
        let mut live = LiveStudyEvaluator(gate.clone());
        crate::assembly_run::with_wall_limit(&gate, 0.0, || {
            assert!(gate.is_requested());
            let stat = ProbeStatistic::Final;
            for result in [
                live.evaluate_probe_adjoint(&oscillator, &[10.0], &[], "mass_pos", stat),
                live.evaluate_uq_tangent_adjoint(&slab, &[0.0133], &[], "slab_heat_rate", stat),
            ] {
                let err = result.unwrap_err();
                assert!(err.to_lowercase().contains("cancel"), "{err}");
            }
        });
    }

    #[test]
    fn eligibility_deadline_precedes_refusal_and_fallback() {
        // G4. A non-smooth constraint would normally force refusal or DFO.
        // Expire during that check, before any forward or reverse solve.
        let mut study = admit_oscillator_study(
            include_str!("../../../../examples/studies/forced_oscillator_adjoint.fsim"),
            None,
            vec![],
        )
        .unwrap();
        study.spec.constraints[0].stat = ProbeStatistic::Max;
        for method in [OptimizerMethod::Adjoint, OptimizerMethod::Auto] {
            study.spec.optimizer.method = method;
            let mut eval = CountedEvaluator::new(0);
            let clock = Cell::new(0.0);
            eval.clock = Some(&clock);
            eval.eligibility_cost_s = study.effective_wall_budget_s / 2.0;
            let elapsed = || clock.get();
            let out = run_design_study_with_evaluator(&study, None, None, 0.0, &elapsed, &mut eval)
                .unwrap();
            assert_eq!(out.status, "budget-exhausted");
            assert_eq!(out.stop_reason, "wall-time budget exhausted");
            assert_eq!(out.budget.evals_used, 0);
            assert_eq!(clock.get(), study.effective_wall_budget_s);
            assert!(out.checkpoint.best_point.is_none());
            assert_eq!(eval.total_calls(), 0);
        }
    }

    /// Strict counted evaluator with hard ceiling assertion, optional clock ticking,
    /// optional injected failures, and optional deliberately wrong adjoint gradient.
    struct CountedEvaluator<'a> {
        hard_ceiling: usize,
        design_calls: usize,
        adjoint_calls: usize,
        uq_calls: usize,
        fail_on_call: Option<usize>,
        wrong_adjoint: bool,
        clock: Option<&'a Cell<f64>>,
        clock_step_s: f64,
        eligibility_cost_s: f64,
        recorded_uq_coords: Vec<Vec<f64>>,
    }

    impl<'a> CountedEvaluator<'a> {
        fn new(hard_ceiling: usize) -> Self {
            Self {
                hard_ceiling,
                design_calls: 0,
                adjoint_calls: 0,
                uq_calls: 0,
                fail_on_call: None,
                wrong_adjoint: false,
                clock: None,
                clock_step_s: 0.0,
                eligibility_cost_s: 0.0,
                recorded_uq_coords: Vec::new(),
            }
        }

        fn total_calls(&self) -> usize {
            self.design_calls + self.adjoint_calls + self.uq_calls
        }

        fn bump_and_check(&mut self) -> std::result::Result<usize, Failure> {
            let cur = self.total_calls();
            assert!(
                cur <= self.hard_ceiling,
                "evaluator exceeded admitted ceiling {} (attempted call #{cur})",
                self.hard_ceiling
            );
            if let Some(clk) = self.clock {
                clk.set(clk.get() + self.clock_step_s);
            }
            if self.fail_on_call == Some(cur) {
                return Err(Failure::refused(
                    "cli-assembly-study-eval",
                    format!("injected solver failure on trial #{cur}"),
                ));
            }
            Ok(cur)
        }
    }

    impl StudyEvaluator for CountedEvaluator<'_> {
        fn check_adjoint_eligibility(
            &mut self,
            study: &AdmittedStudy,
            _x: &[f64],
            _discrete: &[usize],
            _probe: &str,
            stat: ProbeStatistic,
        ) -> std::result::Result<(), String> {
            if let Some(clock) = self.clock {
                clock.set(clock.get() + self.eligibility_cost_s);
            }
            if !study.spec.discrete_vars.is_empty() {
                return Err(
                    "discrete card variables require derivative-free outer search".to_owned(),
                );
            }
            if stat != ProbeStatistic::Final {
                return Err(format!("non-smooth stat {}", stat.as_str()));
            }
            Ok(())
        }

        fn evaluate_design(
            &mut self,
            study: &AdmittedStudy,
            x: &[f64],
            discrete: &[usize],
        ) -> Result<(
            DesignEvalPoint,
            Option<(AdmittedAssembly, StudyEvalOutcome)>,
        )> {
            self.design_calls += 1;
            let _ = self.bump_and_check()?;
            let obj = study.spec.objective.as_ref().unwrap();
            // Smooth linear probe response: q(x, d) = 0.001 * x[0] + 0.002 * d[0].
            let x0 = x.first().copied().unwrap_or(0.0);
            let d0 = discrete.first().copied().unwrap_or(0) as f64;
            let raw_q = 0.001 * x0 + 0.002 * d0;
            let (scalar_j, _) = scalarize_objective(obj, raw_q);
            let mut c_vals = Vec::with_capacity(study.spec.constraints.len());
            let mut c_units = Vec::with_capacity(study.spec.constraints.len());
            let mut c_viols = Vec::with_capacity(study.spec.constraints.len());
            let mut max_viol = 0.0_f64;
            for c in &study.spec.constraints {
                let cv = 0.02 * x0;
                let g = constraint_residual(c, cv);
                c_vals.push(cv);
                c_units.push(c.resolved_unit.clone());
                c_viols.push(g);
                max_viol = max_viol.max(g.max(0.0));
            }
            Ok((
                DesignEvalPoint {
                    x: x.to_vec(),
                    discrete: discrete.to_vec(),
                    raw_objective_qoi: raw_q,
                    objective_unit: obj.resolved_unit.clone(),
                    scalar_objective: scalar_j,
                    constraint_values: c_vals,
                    constraint_units: c_units,
                    constraint_violations: c_viols,
                    max_violation: max_viol,
                    feasible: max_viol == 0.0,
                    energy_residual_j: Some(0.0),
                    steps: 1,
                    plan_hash: "0".repeat(64),
                    worst_scenario: None,
                    scenario_results: Vec::new(),
                },
                None,
            ))
        }

        fn evaluate_probe_adjoint(
            &mut self,
            study: &AdmittedStudy,
            x: &[f64],
            _discrete: &[usize],
            probe: &str,
            _stat: ProbeStatistic,
        ) -> std::result::Result<(f64, Vec<f64>), String> {
            self.adjoint_calls += 1;
            self.bump_and_check().map_err(|e| e.message)?;
            if study.spec.kind == super::super::spec::StudyKind::Uncertainty {
                // Linear UQ probe: q(x) = 3.16 + sum_i (i + 1) * (x[i] - x0[i]).
                let q: f64 = 3.16
                    + x.iter()
                        .zip(&study.spec.continuous_vars)
                        .enumerate()
                        .map(|(i, (&xi, v))| (i + 1) as f64 * (xi - v.initial.value))
                        .sum::<f64>();
                let grad: Vec<f64> = (0..x.len())
                    .map(|i| {
                        if self.wrong_adjoint {
                            999.0
                        } else {
                            (i + 1) as f64
                        }
                    })
                    .collect();
                return Ok((q, grad));
            }
            let x0 = x.first().copied().unwrap_or(0.0);
            if study
                .spec
                .objective
                .as_ref()
                .is_some_and(|o| o.probe == probe)
            {
                let g = if self.wrong_adjoint { 5.0 } else { 0.001 };
                Ok((0.001 * x0, vec![g; x.len()]))
            } else {
                Ok((0.02 * x0, vec![0.02; x.len()]))
            }
        }

        fn evaluate_uq(
            &mut self,
            study: &AdmittedStudy,
            x_cont: &[f64],
            card_edits: &BTreeMap<(ContentHash, ClaimId), f64>,
            _probe: &str,
            _stat: ProbeStatistic,
        ) -> Result<(f64, String, Option<f64>)> {
            self.uq_calls += 1;
            let _ = self.bump_and_check()?;
            self.recorded_uq_coords.push(x_cont.to_vec());
            let mut val = 3.16;
            for (i, (&xi, v)) in x_cont.iter().zip(&study.spec.continuous_vars).enumerate() {
                val += (i + 1) as f64 * (xi - v.initial.value);
            }
            for &delta in card_edits.values() {
                val += 5.0 * delta;
            }
            let unit = study
                .spec
                .uncertainty
                .as_ref()
                .map_or_else(|| "W".to_owned(), |u| u.resolved_unit.clone());
            Ok((val, unit, Some(0.0)))
        }

        fn evaluate_uq_tangent_adjoint(
            &mut self,
            study: &AdmittedStudy,
            x_cont: &[f64],
            card_params: &[CardUncertaintyParam],
            probe: &str,
            stat: ProbeStatistic,
        ) -> std::result::Result<(f64, Vec<f64>), String> {
            let (q, mut grad) = self.evaluate_probe_adjoint(study, x_cont, &[], probe, stat)?;
            for _ in card_params {
                grad.push(if self.wrong_adjoint { 999.0 } else { 5.0 });
            }
            Ok((q, grad))
        }
    }

    #[test]
    fn preflight_refuses_grant_omissions_model_restrictions_qmc_rounding_overflow_and_small_memory()
    {
        let uq_base = include_str!("../../../../examples/studies/srm1453_slab_uq.fsim");
        let adj_base = include_str!("../../../../examples/studies/forced_oscillator_adjoint.fsim");
        let slab_asm = include_str!("../../../../examples/assemblies/srm1453_slab.fsim");
        let osc_asm = include_str!("../../../../examples/assemblies/forced_oscillator.fsim");

        // 1. Study capability omissions (one capability removed at a time).
        let no_sys = admit_slab_study(&uq_base.replace("(allow \"fs-system\") ", ""), None)
            .err()
            .expect("missing fs-system must refuse");
        assert_eq!(no_sys.code, "cli-assembly-study-capability");
        assert!(no_sys.message.contains("fs-system"), "{}", no_sys.message);

        let no_uq = admit_slab_study(&uq_base.replace(" (allow \"fs-uq\")", ""), None)
            .err()
            .expect("missing fs-uq must refuse");
        assert_eq!(no_uq.code, "cli-assembly-study-capability");
        assert!(no_uq.message.contains("fs-uq"), "{}", no_uq.message);

        let tangent_no_adj = admit_slab_study(
            &uq_base
                .replace(":method anytime-pass-prob", ":method tangent")
                .replace(":propagate-cards true", ":propagate-cards false"),
            None,
        )
        .err()
        .expect("tangent without fs-adjoint must refuse");
        assert_eq!(tangent_no_adj.code, "cli-assembly-study-capability");
        assert!(
            tangent_no_adj.message.contains("fs-adjoint"),
            "{}",
            tangent_no_adj.message
        );

        let adj_no_adj = admit_oscillator_study(
            &adj_base.replace("(allow \"fs-adjoint\") ", ""),
            None,
            Vec::new(),
        )
        .err()
        .expect("design :method adjoint without fs-adjoint must refuse");
        assert_eq!(adj_no_adj.code, "cli-assembly-study-capability");

        let dfo_no_dfo = admit_oscillator_study(
            &adj_base
                .replace(":method adjoint", ":method dfo")
                .replace(" (allow \"fs-dfo\")", ""),
            None,
            Vec::new(),
        )
        .err()
        .expect("design :method dfo without fs-dfo must refuse");
        assert_eq!(dfo_no_dfo.code, "cli-assembly-study-capability");

        let auto_neither = admit_oscillator_study(
            &adj_base
                .replace(":method adjoint", ":method auto")
                .replace(" (allow \"fs-adjoint\") (allow \"fs-dfo\")", ""),
            None,
            Vec::new(),
        )
        .err()
        .expect("design :method auto without fs-adjoint or fs-dfo must refuse");
        assert_eq!(auto_neither.code, "cli-assembly-study-capability");

        // 2. Model-and-study restriction intersection (wall, memory, ops).
        let wrong_model_op = admit_oscillator_study(
            adj_base,
            Some(&osc_asm.replace(":ops (assembly.*)", ":ops (assembly.stationary)")),
            Vec::new(),
        )
        .err()
        .expect("model omitting assembly.transient must refuse transient study");
        assert_eq!(wrong_model_op.code, "cli-assembly-study-capability");

        let no_model_adj = admit_oscillator_study(
            adj_base,
            Some(&osc_asm.replace(":ops (assembly.*)", ":ops (assembly.transient)")),
            Vec::new(),
        )
        .err()
        .expect("model omitting assembly.adjoint must refuse :method adjoint");
        assert_eq!(no_model_adj.code, "cli-assembly-study-capability");
        assert!(
            no_model_adj.message.contains("assembly.adjoint"),
            "{}",
            no_model_adj.message
        );

        // Tighter study wall/memory + narrowed model ops must propagate through materialize_assembly.
        let narrowed = admit_oscillator_study(
            &adj_base
                .replace(":method adjoint", ":method auto")
                .replace("(wall-time 60s)", "(wall-time 7s)")
                .replace("(memory 256MiB)", "(memory 32MiB)"),
            Some(&osc_asm.replace(":ops (assembly.*)", ":ops (assembly.transient)")),
            Vec::new(),
        )
        .expect("auto with fs-dfo admits when model only grants assembly.transient");
        assert!(!narrowed.adjoint_granted);
        assert!(narrowed.dfo_granted);
        assert_eq!(narrowed.effective_wall_budget_s, 7.0);
        assert_eq!(narrowed.effective_mem_budget_bytes, 32 * 1024 * 1024);
        assert_eq!(narrowed.effective_assembly_ops, vec!["assembly.transient"]);
        let mat = materialize_assembly(&narrowed, &[10.0], &[], &BTreeMap::new()).unwrap();
        assert_eq!(mat.wall_budget_s, 7.0);
        assert_eq!(mat.mem_budget_bytes, 32 * 1024 * 1024);
        assert_eq!(mat.granted_ops, vec!["assembly.transient"]);

        // 3. QMC samples=10, replicates=2, max-evals=10 MUST refuse preflight (never schedule 16).
        let qmc_10 = admit_slab_study(
            &uq_base
                .replace("(max-evals 128)", "(max-evals 10)")
                .replace(":method anytime-pass-prob", ":method qmc")
                .replace(":samples 128", ":samples 10 :replicates 2"),
            None,
        )
        .err()
        .expect("QMC samples=10 replicates=2 must refuse preflight");
        assert_eq!(qmc_10.code, "cli-assembly-study-budget");
        assert!(
            qmc_10.message.contains("power-of-two"),
            "{}",
            qmc_10.message
        );

        // 4. LHS invalid replicates, indivisible samples, and checked overflow.
        for bad_lhs in [
            ":samples 8 :replicates 1",
            ":samples 8 :replicates 300",
            ":samples 5 :replicates 2",
            ":samples 2 :replicates 2",
            ":samples 9000000000000000000 :replicates 2",
        ] {
            let err = admit_slab_study(
                &uq_base
                    .replace(":method anytime-pass-prob", ":method lhs")
                    .replace(":samples 128", bad_lhs),
                None,
            )
            .err()
            .unwrap_or_else(|| panic!("expected preflight refusal for `{bad_lhs}`"));
            assert_eq!(
                err.code, "cli-assembly-study-budget",
                "{bad_lhs}: {}",
                err.message
            );
        }

        // The slab's decimal lx differs by one ULP from the computed midpoint.
        let tangent_ok_src = uq_base
            .replace(
                "(allow \"fs-uq\")",
                "(allow \"fs-uq\") (allow \"fs-adjoint\")",
            )
            .replace(":method anytime-pass-prob", ":method tangent")
            .replace(":propagate-cards true", ":propagate-cards false");
        let tangent_small_max = admit_slab_study(
            &tangent_ok_src.replace("(max-evals 128)", "(max-evals 5)"),
            None,
        )
        .err()
        .expect("tangent with max-evals=5 < 9 must refuse preflight");
        assert_eq!(tangent_small_max.code, "cli-assembly-study-budget");

        let tangent_admitted = admit_slab_study(&tangent_ok_src, None).unwrap();
        let bad_partial = validate_step_override(&tangent_admitted, Some("4"))
            .err()
            .expect("tangent --budget 4 < 9 must refuse preflight");
        assert_eq!(bad_partial.code, "cli-assembly-study-budget");
        assert!(validate_step_override(&tangent_admitted, Some("8")).is_err());
        assert_eq!(
            validate_step_override(&tangent_admitted, Some("9")).unwrap(),
            Some(9)
        );
        let centered = tangent_ok_src.replace("0.01343m", "0.013430000000000001m");
        let centered = admit_slab_study(&centered, None).unwrap();
        assert_eq!(
            validate_step_override(&centered, Some("8")).unwrap(),
            Some(8)
        );
        assert_eq!(
            validate_step_override(&tangent_admitted, Some("0"))
                .err()
                .unwrap()
                .code,
            "cli-assembly-study-budget"
        );

        // 6. Small memory ceiling (both study-side and model-side).
        let tiny_study_mem =
            admit_slab_study(&uq_base.replace("(memory 256MiB)", "(memory 8KiB)"), None)
                .err()
                .expect("tiny study memory must refuse preflight");
        assert_eq!(tiny_study_mem.code, "cli-assembly-study-memory-budget");

        let tiny_model_mem = admit_slab_study(uq_base, Some(&slab_asm.replace("64MiB", "8KiB")))
            .err()
            .expect("tiny base assembly memory must refuse preflight");
        assert_eq!(tiny_model_mem.code, "cli-assembly-study-memory-budget");
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn all_uq_estimators_obey_expired_clock_eval_caps_partial_budget_same_seed_and_zero_synthetic_obs()
     {
        let uq_base = include_str!("../../../../examples/studies/srm1453_slab_uq.fsim");

        let make_uq = |method: &str, samples: usize, max_evals: usize, extra_cap: &str| {
            let mut s = uq_base
                .replace("(max-evals 128)", &format!("(max-evals {max_evals})"))
                .replace(":method anytime-pass-prob", &format!(":method {method}"))
                .replace(":samples 128", &format!(":samples {samples}"));
            if !extra_cap.is_empty() {
                s = s.replace(
                    "(allow \"fs-uq\")",
                    &format!("(allow \"fs-uq\") {extra_cap}"),
                );
            }
            if method == "tangent" {
                s = s.replace(":propagate-cards true", ":propagate-cards false");
            }
            admit_slab_study(&s, None).unwrap()
        };

        // 1. Expired clock on entry across ALL 4 UQ estimators -> 0 evals, 0 synthetic observations.
        for (method, samples, max_evals, cap) in [
            ("lhs", 8, 8, ""),
            ("qmc", 8, 8, ""),
            ("anytime-pass-prob", 32, 32, ""),
            ("tangent", 8, 16, "(allow \"fs-adjoint\")"),
        ] {
            let study = make_uq(method, samples, max_evals, cap);
            let mut eval = CountedEvaluator::new(0);
            let expired = || study.effective_wall_budget_s + 1.0;
            let out = run_uncertainty_study_with_evaluator(&study, None, 0.0, &expired, &mut eval)
                .unwrap();
            assert_eq!(out.status, "budget-exhausted", "{method}");
            assert_eq!(
                eval.total_calls(),
                0,
                "{method} executed work on expired clock"
            );
            assert_eq!(out.samples_completed, 0, "{method}");
            assert!(
                out.sample_values.is_empty(),
                "{method} synthesized observations"
            );
            assert!(out.anytime_cs.is_none(), "{method}");
            assert!(out.compliance_prob.is_none(), "{method}");
            assert!(out.standard_error.is_none(), "{method}");
            assert!(out.mean.is_nan(), "{method}");
            assert_eq!(out.budget.evals_used, 0, "{method}");
            assert_eq!(out.budget.evals_remaining, max_evals, "{method}");
            assert_eq!(out.budget.wall_remaining_s, 0.0, "{method}");
        }

        // G4. The final draw finishes at 64 s on a 60 s grant. Charge the
        // attempt but keep just the seven timely observations in both states.
        let check = super::super::check_completion_wall;
        assert!(check("completed", 60.0, 60.0).is_ok());
        assert!(check("completed", 64.0, 60.0).is_err());
        assert!(check("budget-exhausted", 64.0, 60.0).is_ok());
        for method in ["lhs", "qmc", "anytime-pass-prob"] {
            let study = make_uq(method, 8, 8, "");
            let clk = Cell::new(0.0);
            let mut eval = CountedEvaluator::new(8);
            eval.clock = Some(&clk);
            eval.clock_step_s = 8.0;
            let out =
                run_uncertainty_study_with_evaluator(&study, None, 0.0, &|| clk.get(), &mut eval)
                    .unwrap();
            assert_eq!(out.status, "budget-exhausted", "{method}");
            assert_eq!(out.budget.evals_used, 8, "{method}");
            assert_eq!(out.budget.failed_trial_evals, 1, "{method}");
            assert_eq!(out.samples_completed, 7, "{method}");
            verify_uq_checkpoint_for_resume(&study, out.checkpoint.as_ref().unwrap(), false)
                .unwrap();
        }

        // 2. LHS & QMC: max_evals ceiling < planned samples, partial --budget, mid-run clock stop,
        //    same-seed order preservation, and failed draw without synthetic 0.0.
        for method in ["lhs", "qmc"] {
            let capped = make_uq(method, 8, 5, "");
            let mut eval = CountedEvaluator::new(5);
            let zero_clk = || 0.0;
            let out =
                run_uncertainty_study_with_evaluator(&capped, None, 0.0, &zero_clk, &mut eval)
                    .unwrap();
            assert_eq!(out.status, "budget-exhausted", "{method}");
            assert_eq!(eval.total_calls(), 5, "{method}");
            assert_eq!(out.samples_completed, 5, "{method}");
            assert_eq!(out.samples_planned, 8, "{method}");
            assert_eq!(out.budget.evals_used, 5, "{method}");
            assert_eq!(out.budget.evals_remaining, 0, "{method}");
            assert!(
                out.standard_error.is_none(),
                "{method} must not report SE with <2 complete replicates"
            );

            // Partial --budget 3 vs uninterrupted full 8: exact same-seed prefix order.
            let full_study = make_uq(method, 8, 8, "");
            let mut eval_part = CountedEvaluator::new(3);
            let part = run_uncertainty_study_with_evaluator(
                &full_study,
                Some(3),
                0.0,
                &zero_clk,
                &mut eval_part,
            )
            .unwrap();
            assert_eq!(part.status, "paused", "{method}");
            assert_eq!(eval_part.total_calls(), 3, "{method}");
            assert_eq!(part.samples_completed, 3, "{method}");
            assert_eq!(part.budget.evals_remaining, 5, "{method}");

            let mut eval_full = CountedEvaluator::new(8);
            let full = run_uncertainty_study_with_evaluator(
                &full_study,
                None,
                0.0,
                &zero_clk,
                &mut eval_full,
            )
            .unwrap();
            assert_eq!(full.status, "completed", "{method}");
            assert_eq!(eval_full.total_calls(), 8, "{method}");
            assert_eq!(
                &part.sample_values[..],
                &full.sample_values[..3],
                "{method} prefix order"
            );
            assert_eq!(
                &eval_part.recorded_uq_coords[..],
                &eval_full.recorded_uq_coords[..3],
                "{method} same-seed draw coordinates"
            );

            // Mid-run clock expiry after 2 draws.
            let clk = Cell::new(0.0_f64);
            let mut eval_clk = CountedEvaluator::new(2);
            eval_clk.clock = Some(&clk);
            eval_clk.clock_step_s = 30.0; // hits 60s after 2 calls
            let read_clk = || clk.get();
            let stopped = run_uncertainty_study_with_evaluator(
                &full_study,
                None,
                0.0,
                &read_clk,
                &mut eval_clk,
            )
            .unwrap();
            assert_eq!(stopped.status, "budget-exhausted", "{method}");
            assert_eq!(eval_clk.total_calls(), 2, "{method}");
            assert_eq!(stopped.samples_completed, 2, "{method}");
            assert_eq!(stopped.budget.wall_remaining_s, 0.0, "{method}");

            // Failed draw #2 aborts immediately without executing #3.
            let mut eval_fail = CountedEvaluator::new(2);
            eval_fail.fail_on_call = Some(2);
            let err = run_uncertainty_study_with_evaluator(
                &full_study,
                None,
                0.0,
                &zero_clk,
                &mut eval_fail,
            )
            .err()
            .expect("injected failure must propagate");
            assert_eq!(eval_fail.total_calls(), 2, "{method}");
            assert!(err.message.contains("trial #2"), "{}", err.message);
        }

        // 3. AnytimePassProb: max_evals cap, partial --budget, mid-run clock stop, CS over ONLY
        //    completed draws (zero synthetic zeros), and callback failure propagation.
        let any_capped = make_uq("anytime-pass-prob", 64, 4, "");
        let zero_clk = || 0.0;
        let mut eval_any = CountedEvaluator::new(4);
        let out_any =
            run_uncertainty_study_with_evaluator(&any_capped, None, 0.0, &zero_clk, &mut eval_any)
                .unwrap();
        assert_eq!(out_any.status, "budget-exhausted");
        assert_eq!(eval_any.total_calls(), 4);
        assert_eq!(out_any.samples_completed, 4);
        assert_eq!(out_any.budget.evals_used, 4);
        assert_eq!(out_any.budget.evals_remaining, 0);
        let cs = out_any.anytime_cs.expect("4 completed draws produce CS");
        assert_eq!(cs.n, 4);
        let expected_cs = AnytimeProbabilityState::from_observations(0.05, 0.15, &[1.0; 4])
            .unwrap()
            .estimate()
            .unwrap();
        assert_eq!(cs, expected_cs);

        // Partial --budget 3 pauses with exact remaining budget and same-seed prefix.
        let any_full = make_uq("anytime-pass-prob", 64, 64, "");
        let mut eval_p3 = CountedEvaluator::new(3);
        let out_p3 =
            run_uncertainty_study_with_evaluator(&any_full, Some(3), 0.0, &zero_clk, &mut eval_p3)
                .unwrap();
        assert_eq!(out_p3.status, "paused");
        assert_eq!(out_p3.samples_completed, 3);
        assert_eq!(out_p3.anytime_cs.unwrap().n, 3);
        assert_eq!(out_p3.budget.evals_remaining, 61);
        assert_eq!(&out_p3.sample_values[..], &out_any.sample_values[..3]);

        // Mid-run clock expiry after 2 draws -> CS covers ONLY 2 draws, 0 synthetic observations.
        let clk = Cell::new(0.0_f64);
        let mut eval_clk = CountedEvaluator::new(2);
        eval_clk.clock = Some(&clk);
        eval_clk.clock_step_s = 30.0;
        let read_clk = || clk.get();
        let out_clk =
            run_uncertainty_study_with_evaluator(&any_full, None, 0.0, &read_clk, &mut eval_clk)
                .unwrap();
        assert_eq!(out_clk.status, "budget-exhausted");
        assert_eq!(eval_clk.total_calls(), 2);
        assert_eq!(out_clk.samples_completed, 2);
        assert_eq!(out_clk.anytime_cs.unwrap().n, 2);
        assert_eq!(out_clk.budget.evals_used, 2);
        assert_eq!(out_clk.budget.evals_remaining, 62);
        assert_eq!(out_clk.budget.wall_consumed_s, 60.0);
        assert_eq!(out_clk.budget.wall_remaining_s, 0.0);

        // Callback error on draw #2 stops immediately without synthesizing 0.0.
        let mut eval_err = CountedEvaluator::new(2);
        eval_err.fail_on_call = Some(2);
        assert!(
            run_uncertainty_study_with_evaluator(&any_full, None, 0.0, &zero_clk, &mut eval_err)
                .is_err()
        );
        assert_eq!(eval_err.total_calls(), 2);

        // 4. Tangent UQ: 1 adjoint + 2*3 verification + mean + distinct nominal,
        //    and stops cleanly mid-verification when clock expires.
        let tan_study = make_uq("tangent", 8, 12, "(allow \"fs-adjoint\")");
        let mut eval_tan = CountedEvaluator::new(9);
        let out_tan =
            run_uncertainty_study_with_evaluator(&tan_study, None, 0.0, &zero_clk, &mut eval_tan)
                .unwrap();
        assert_eq!(out_tan.status, "completed");
        assert_eq!(eval_tan.total_calls(), 9);
        assert_eq!(out_tan.budget.evals_used, 9);
        assert_eq!(out_tan.budget.verification_evals, 6);
        assert_eq!(out_tan.budget.evals_remaining, 3);
        assert!(out_tan.tangent_verification.as_ref().unwrap().pass);

        let clk_tan = Cell::new(0.0_f64);
        let mut eval_tan_stop = CountedEvaluator::new(3);
        eval_tan_stop.clock = Some(&clk_tan);
        eval_tan_stop.clock_step_s = 20.0; // hits 60s after 1 adjoint + 2 FD evals
        let read_tan_clk = || clk_tan.get();
        let stopped_tan = run_uncertainty_study_with_evaluator(
            &tan_study,
            None,
            0.0,
            &read_tan_clk,
            &mut eval_tan_stop,
        )
        .unwrap();
        assert_eq!(stopped_tan.status, "budget-exhausted");
        assert_eq!(eval_tan_stop.total_calls(), 3);
        assert_eq!(stopped_tan.samples_completed, 0);
        assert!(stopped_tan.sample_values.is_empty());
        assert!(stopped_tan.tangent_verification.is_none());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn all_design_optimizers_obey_counted_caps_clock_expiry_failed_trials_fallback_and_resume() {
        let adj_base = include_str!("../../../../examples/studies/forced_oscillator_adjoint.fsim");
        let steel = include_bytes!(
            "../../../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
        )
        .to_vec();
        let alum = include_bytes!(
            "../../../../examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk"
        )
        .to_vec();
        let discrete_src = r#"(assembly-study "disc_budget"
  (units si)
  (seed 0x111299)
  (versions (schema 1))
  (budget (wall-time 60s) (memory 256MiB) (max-evals 4))
  (capability (allow "fs-system") (allow "fs-dfo"))
  (model
    :assembly "../assemblies/forced_oscillator.fsim"
    :materials ("../assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk")
    :interfaces ()
    :analysis transient)
  (kind design)
  (variables
    (var "mat" :target (card "mass")
      :options ("steel.fsmcdpk" "alum.fsmcdpk")
      :initial 0))
  (objective :probe "mass_pos" :stat final :sense maximize)
  (optimizer :method auto :max-iters 4)
)"#;

        let s_adj = admit_oscillator_study(adj_base, None, Vec::new()).unwrap();
        let s_auto_dfo_cap = admit_oscillator_study(
            &adj_base
                .replace(":method adjoint", ":method auto")
                .replace("(allow \"fs-adjoint\") ", ""),
            None,
            Vec::new(),
        )
        .unwrap();
        let s_dfo = admit_oscillator_study(
            &adj_base
                .replace(":method adjoint", ":method dfo")
                .replace("(max-evals 60)", "(max-evals 8)"),
            None,
            Vec::new(),
        )
        .unwrap();
        let s_disc =
            admit_oscillator_study(discrete_src, None, vec![vec![steel.clone(), alum.clone()]])
                .unwrap();

        // 1. Expired clock on entry across ALL design paths -> 0 calls, 0 iterates.
        for (label, study) in [
            ("adjoint", &s_adj),
            ("auto-dfo", &s_auto_dfo_cap),
            ("dfo", &s_dfo),
            ("discrete", &s_disc),
        ] {
            let mut eval = CountedEvaluator::new(0);
            let expired = || study.effective_wall_budget_s + 5.0;
            let out = run_design_study_with_evaluator(study, None, None, 0.0, &expired, &mut eval)
                .unwrap();
            assert_eq!(out.status, "budget-exhausted", "{label}");
            assert_eq!(eval.total_calls(), 0, "{label}");
            assert!(out.checkpoint.iterates.is_empty(), "{label}");
            assert!(out.checkpoint.best_point.is_none(), "{label}");
            assert_eq!(out.budget.evals_used, 0, "{label}");
        }

        let zero_clk = || 0.0;

        // 2. Adjoint with tiny max-evals=2 stops cleanly during verification without 3rd call.
        let s_adj_tiny = admit_oscillator_study(
            &adj_base.replace("(max-evals 60)", "(max-evals 2)"),
            None,
            Vec::new(),
        )
        .unwrap();
        let mut eval_tiny = CountedEvaluator::new(2);
        let out_tiny = run_design_study_with_evaluator(
            &s_adj_tiny,
            None,
            None,
            0.0,
            &zero_clk,
            &mut eval_tiny,
        )
        .unwrap();
        assert_eq!(out_tiny.status, "budget-exhausted");
        assert_eq!(eval_tiny.total_calls(), 2);
        assert_eq!(out_tiny.budget.evals_used, 2);
        assert_eq!(out_tiny.budget.verification_evals, 2);
        assert_eq!(out_tiny.budget.evals_remaining, 0);

        // 3. Adjoint failed line-search trial is charged explicitly + split --budget 1 & resume
        //    preserves cumulative evaluation count strictly within max_evals.
        let mut eval_p1 = CountedEvaluator::new(60);
        // Verification takes 4 calls (1 obj adj + 2 FD + 1 constraint adj), x0=5, grad0=6,
        // first line-search trial = call #7 -> inject failure on #7 so it backtracks and retries!
        eval_p1.fail_on_call = Some(7);
        let p1 =
            run_design_study_with_evaluator(&s_adj, None, Some(1), 0.0, &zero_clk, &mut eval_p1)
                .unwrap();
        assert_eq!(p1.status, "paused");
        assert_eq!(eval_p1.total_calls(), p1.budget.evals_used);
        assert_eq!(p1.budget.verification_evals, 4);
        assert_eq!(p1.budget.failed_trial_evals, 1);

        let mut eval_p2 = CountedEvaluator::new(p1.budget.evals_remaining);
        let p2 = run_design_study_with_evaluator(
            &s_adj,
            Some(p1.checkpoint.clone()),
            None,
            0.0,
            &zero_clk,
            &mut eval_p2,
        )
        .unwrap();
        assert_eq!(p2.status, "completed");
        assert_eq!(p2.stop_reason, "kkt-converged");
        assert_eq!(
            eval_p1.total_calls() + eval_p2.total_calls(),
            p2.budget.evals_used
        );
        assert_eq!(p2.budget.verification_evals, 4);
        assert_eq!(p2.budget.failed_trial_evals, 1);
        assert!(p2.budget.evals_used <= s_adj.spec.max_evals);

        // 4. `:method auto` without `fs-adjoint` skips adjoint (0 adjoint calls) and preserves
        //    same-seed DFO evaluation order; `:method auto` without `fs-dfo` refuses unauthorized fallback.
        let mut eval_fb1 = CountedEvaluator::new(8);
        let s_auto_dfo_8 = admit_oscillator_study(
            &adj_base
                .replace(":method adjoint", ":method auto")
                .replace("(allow \"fs-adjoint\") ", "")
                .replace("(max-evals 60)", "(max-evals 8)"),
            None,
            Vec::new(),
        )
        .unwrap();
        let fb1 = run_design_study_with_evaluator(
            &s_auto_dfo_8,
            None,
            None,
            0.0,
            &zero_clk,
            &mut eval_fb1,
        )
        .unwrap();
        assert_eq!(fb1.checkpoint.solver_used, "fs-dfo-nelder-mead");
        assert_eq!(eval_fb1.adjoint_calls, 0);
        assert!(eval_fb1.total_calls() <= 8);
        let mut eval_fb2 = CountedEvaluator::new(8);
        let fb2 = run_design_study_with_evaluator(
            &s_auto_dfo_8,
            None,
            None,
            0.0,
            &zero_clk,
            &mut eval_fb2,
        )
        .unwrap();
        assert_eq!(
            fb1.checkpoint
                .iterates
                .iter()
                .map(|r| r.x.clone())
                .collect::<Vec<_>>(),
            fb2.checkpoint
                .iterates
                .iter()
                .map(|r| r.x.clone())
                .collect::<Vec<_>>(),
            "same-seed DFO fallback order must be bit-identical"
        );

        // `:method auto` with ONLY fs-adjoint (no fs-dfo): failed gradient verification must refuse
        // instead of falling back to unauthorized fs-dfo!
        let s_auto_adj_only = admit_oscillator_study(
            &adj_base
                .replace(":method adjoint", ":method auto")
                .replace(" (allow \"fs-dfo\")", ""),
            None,
            Vec::new(),
        )
        .unwrap();
        let mut eval_wrong = CountedEvaluator::new(10);
        eval_wrong.wrong_adjoint = true;
        let refused_fb = run_design_study_with_evaluator(
            &s_auto_adj_only,
            None,
            None,
            0.0,
            &zero_clk,
            &mut eval_wrong,
        )
        .err()
        .expect("unauthorized DFO fallback must refuse");
        assert_eq!(refused_fb.code, "cli-assembly-study-capability");
        assert!(
            refused_fb.message.contains("fs-dfo"),
            "{}",
            refused_fb.message
        );

        // `:method auto` with BOTH grants when verification fails: verification evals (3) are charged
        // against max-evals (7), so DFO receives ONLY the remaining 4 evals!
        let s_auto_both_7 = admit_oscillator_study(
            &adj_base
                .replace(":method adjoint", ":method auto")
                .replace("(max-evals 60)", "(max-evals 7)"),
            None,
            Vec::new(),
        )
        .unwrap();
        let mut eval_fb_budget = CountedEvaluator::new(7);
        eval_fb_budget.wrong_adjoint = true;
        let out_fb = run_design_study_with_evaluator(
            &s_auto_both_7,
            None,
            None,
            0.0,
            &zero_clk,
            &mut eval_fb_budget,
        )
        .unwrap();
        assert_eq!(out_fb.checkpoint.solver_used, "fs-dfo-nelder-mead");
        assert_eq!(eval_fb_budget.total_calls(), 7);
        assert_eq!(out_fb.budget.verification_evals, 3);
        assert_eq!(out_fb.budget.evals_used, 7);
        assert_eq!(out_fb.budget.evals_remaining, 0);

        // 5. DFO partial --budget 3 + mid-run clock stop.
        let mut eval_dfo3 = CountedEvaluator::new(3);
        let dfo3 =
            run_design_study_with_evaluator(&s_dfo, None, Some(3), 0.0, &zero_clk, &mut eval_dfo3)
                .unwrap();
        assert_eq!(dfo3.status, "paused");
        assert_eq!(eval_dfo3.total_calls(), 3);
        assert_eq!(dfo3.budget.evals_remaining, 5);

        let clk_dfo = Cell::new(0.0_f64);
        let mut eval_dfo_clk = CountedEvaluator::new(2);
        eval_dfo_clk.clock = Some(&clk_dfo);
        eval_dfo_clk.clock_step_s = 30.0;
        let read_dfo_clk = || clk_dfo.get();
        let dfo_clk = run_design_study_with_evaluator(
            &s_dfo,
            None,
            None,
            0.0,
            &read_dfo_clk,
            &mut eval_dfo_clk,
        )
        .unwrap();
        assert_eq!(dfo_clk.status, "budget-exhausted");
        assert_eq!(eval_dfo_clk.total_calls(), 2);

        // 6. Discrete-only partial --budget 1 then resume to completion (1 + 1 = 2 calls).
        let mut eval_disc1 = CountedEvaluator::new(1);
        let disc1 = run_design_study_with_evaluator(
            &s_disc,
            None,
            Some(1),
            0.0,
            &zero_clk,
            &mut eval_disc1,
        )
        .unwrap();
        assert_eq!(disc1.status, "paused");
        assert_eq!(eval_disc1.total_calls(), 1);
        assert_eq!(disc1.budget.evals_remaining, 3);

        let mut eval_disc2 = CountedEvaluator::new(1);
        let disc2 = run_design_study_with_evaluator(
            &s_disc,
            Some(disc1.checkpoint),
            None,
            0.0,
            &zero_clk,
            &mut eval_disc2,
        )
        .unwrap();
        assert_eq!(disc2.status, "completed");
        assert_eq!(eval_disc2.total_calls(), 1);
        assert_eq!(disc2.budget.evals_used, 2);
        assert_eq!(disc2.budget.evals_remaining, 2);
    }

    #[test]
    fn linear_uniform_cdf_and_quantiles_match_analytic_irwin_hall_and_trapezoid_formulas() {
        // 1. Degenerate deterministic (k = 0).
        assert_eq!(
            linear_uniform_compliance_prob(2.0, &[], RequirementRelation::AtMost, 2.0),
            1.0
        );
        assert_eq!(
            linear_uniform_compliance_prob(2.0, &[], RequirementRelation::AtMost, 1.9),
            0.0
        );
        assert_eq!(
            linear_uniform_compliance_prob(2.0, &[], RequirementRelation::AtLeast, 2.0),
            1.0
        );
        assert_eq!(
            linear_uniform_compliance_prob(2.0, &[], RequirementRelation::AtLeast, 2.1),
            0.0
        );
        assert_eq!(linear_uniform_quantile(2.0, &[], 0.05), 2.0);
        assert_eq!(linear_uniform_quantile(2.0, &[], 0.95), 2.0);

        // 2. Single uniform X ~ Uniform(0, 2): mean=1, half_width=1.
        assert!(
            (linear_uniform_compliance_prob(1.0, &[1.0], RequirementRelation::AtMost, 1.0) - 0.5)
                .abs()
                < 1.0e-14
        );
        assert!(
            (linear_uniform_compliance_prob(1.0, &[1.0], RequirementRelation::AtLeast, 1.5) - 0.25)
                .abs()
                < 1.0e-14
        );
        assert!((linear_uniform_quantile(1.0, &[1.0], 0.05) - 0.1).abs() < 1.0e-14);
        assert!((linear_uniform_quantile(1.0, &[1.0], 0.50) - 1.0).abs() < 1.0e-14);
        assert!((linear_uniform_quantile(1.0, &[1.0], 0.95) - 1.9).abs() < 1.0e-14);

        // 3. Asymmetric trapezoid Uniform(0, 2) + Uniform(0, 0.5): a=[1.0, 0.25], mean=1.25.
        // At z = 0.25 (x = -1.0): 0.5 * 0.25^2 / (0.5 * 2.0) = 0.03125.
        assert!((linear_uniform_cdf_centered(-1.0, &[1.0, 0.25]) - 0.03125).abs() < 1.0e-14);
        // At z = 1.0 (x = -0.25): (1.0 - 0.25) / 2.0 = 0.375.
        assert!((linear_uniform_cdf_centered(-0.25, &[1.0, 0.25]) - 0.375).abs() < 1.0e-14);
        // At z = 2.25 (x = +1.0): 1 - 0.03125 = 0.96875.
        assert!((linear_uniform_cdf_centered(1.0, &[1.0, 0.25]) - 0.96875).abs() < 1.0e-14);

        // 4. Exact Irwin-Hall n=3: sum of 3 Uniform(-0.5, 0.5), support [-1.5, 1.5].
        // F(z - 1.5) = z^3 / 6 on [0, 1], (z^3 - 3(z-1)^3) / 6 on [1, 2], 1 - (3-z)^3/6 on [2, 3].
        for z in [0.25_f64, 0.75, 1.0, 1.25, 1.5, 2.25, 2.75] {
            let exact = if z <= 1.0 {
                z.powi(3) / 6.0
            } else if z <= 2.0 {
                (z.powi(3) - 3.0 * (z - 1.0).powi(3)) / 6.0
            } else {
                1.0 - (3.0 - z).powi(3) / 6.0
            };
            let got = linear_uniform_cdf_centered(z - 1.5, &[0.5, 0.5, 0.5]);
            assert!(
                (got - exact).abs() < 1.0e-12,
                "Irwin-Hall n=3 mismatch at z={z}: got={got}, exact={exact}"
            );
        }

        // 5. Exact Irwin-Hall n=4: sum of 4 Uniform(-0.5, 0.5), support [-2, 2].
        for z in [0.5_f64, 1.5, 2.0, 3.2] {
            let mut exact = 0.0;
            for k in 0..=4usize {
                let t = z - k as f64;
                if t > 0.0 {
                    let binom = match k {
                        0 | 4 => 1.0,
                        1 | 3 => 4.0,
                        2 => 6.0,
                        _ => unreachable!(),
                    };
                    let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                    exact += sign * binom * t.powi(4) / 24.0;
                }
            }
            let got = linear_uniform_cdf_centered(z - 2.0, &[0.5, 0.5, 0.5, 0.5]);
            assert!(
                (got - exact).abs() < 1.0e-10,
                "Irwin-Hall n=4 mismatch at z={z}: got={got}, exact={exact}"
            );
        }

        // 6. Extreme scale ratio a=[1.0, 1e-6, 1e-8] stays cancellation-free & matches Uniform(-1, 1).
        let got_skew = linear_uniform_cdf_centered(-0.2, &[1.0, 1.0e-6, 1.0e-8]);
        assert!(
            (got_skew - 0.4).abs() < 1.0e-12,
            "extreme scale ratio drift: got={got_skew}"
        );

        // 7. k = 6: symmetry F(x) + F(-x) == 1 and monotone quantile inversion.
        let a6 = [0.5; 6];
        let p_neg = linear_uniform_cdf_centered(-0.8, &a6);
        let p_pos = linear_uniform_cdf_centered(0.8, &a6);
        assert!((p_neg + p_pos - 1.0).abs() < 1.0e-10);
        let q05 = linear_uniform_quantile(10.0, &a6, 0.05);
        assert!((linear_uniform_cdf_centered(q05 - 10.0, &a6) - 0.05).abs() < 1.0e-9);
    }

    #[test]
    fn uniform_probability_matches_conditional_and_simplex_oracles() {
        // G1/G3. Conditioning on the other five uniforms leaves a linear
        // CDF through the entire central band. No numerical inverse as oracle.
        for b in [0.00999, 0.01, 0.01001] {
            for scale in [1e-110, 1.0, 1e110] {
                let w = b * scale;
                let a = [w, w, 0.0, scale, w, w, w];
                let p = linear_uniform_cdf_centered(0.9 * scale, &a);
                assert!((p - 0.95).abs() < 1e-12, "b={b}, scale={scale}, p={p}");
                for (prob, expected) in [(0.05, -0.9), (0.95, 0.9)] {
                    let q = linear_uniform_quantile(0.0, &a, prob) / scale;
                    assert!((q - expected).abs() < 1e-12, "b={b}, scale={scale}, q={q}");
                }
            }
        }
        let widths = [1.0, 0.01, 0.01, 0.01, 0.01, 0.01];
        let tail = 0.01_f64.powi(6) / (720.0 * 2.0 * 0.02_f64.powi(5));
        let got = linear_uniform_compliance_prob(0.0, &widths, RequirementRelation::AtLeast, 1.04);
        assert!((got - tail).abs() < 1e-18, "got={got}, tail={tail}");
        // Irwin-Hall on the first two intervals, including the Fourier path.
        for n in [6_usize, 10, 11, 15] {
            let factorial = (1..=n).product::<usize>() as f64;
            let expected =
                (1.75_f64.powi(n as i32) - n as f64 * 0.75_f64.powi(n as i32)) / factorial;
            let got = linear_uniform_cdf_centered(1.75 - n as f64 / 2.0, &vec![0.5; n]);
            assert!((got - expected).abs() < 1e-12, "n={n}: {got} vs {expected}");
        }
        assert!(uniform_quantile_offset(&widths, 0.05, || true).is_nan());
        assert!(linear_uniform_cdf_centered(0.0, &[1.0, f64::INFINITY]).is_nan());
        assert!(linear_uniform_cdf_centered(f64::NAN, &widths).is_nan());
        let mut unequal = [1e-8; 12];
        unequal[0] = 1.0;
        // Outside the linear central band the Fourier work budget is insufficient.
        assert!(linear_uniform_cdf_centered(1.0, &unequal).is_nan());
        unequal[1] = 1.0;
        for relation in [RequirementRelation::AtMost, RequirementRelation::AtLeast] {
            assert_eq!(
                linear_uniform_compliance_prob(7.0, &unequal, relation, 7.0),
                0.5
            );
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn tangent_v2_centers_on_distribution_mean_propagates_cards_and_separates_nominal_from_prob() {
        let uq_base = include_str!("../../../../examples/studies/srm1453_slab_uq.fsim");

        // 1. Exact affine asymmetric test (3gc12.17.3 / .17.9):
        //    X ~ Uniform(0, 2) on a single continuous variable, Y(X) = X, threshold Y <= 1 and Y >= 1.5.
        //    Moving :initial between 0.25 and 1.75 MUST NOT change distribution mean (1), variance (1/3),
        //    q05 (0.1), q50 (1.0), q95 (1.9), or compliance_prob (0.5 / 0.25), while nominal_value &
        //    nominal_compliant reflect the declared initial point honestly!
        struct AffineUnitEval;
        impl StudyEvaluator for AffineUnitEval {
            fn check_adjoint_eligibility(
                &mut self,
                _: &AdmittedStudy,
                _: &[f64],
                _: &[usize],
                _: &str,
                _: ProbeStatistic,
            ) -> std::result::Result<(), String> {
                unreachable!()
            }
            fn evaluate_uq_tangent_adjoint(
                &mut self,
                study: &AdmittedStudy,
                x: &[f64],
                cards: &[CardUncertaintyParam],
                probe: &str,
                stat: ProbeStatistic,
            ) -> std::result::Result<(f64, Vec<f64>), String> {
                assert!(cards.is_empty());
                self.evaluate_probe_adjoint(study, x, &[], probe, stat)
            }
            fn evaluate_design(
                &mut self,
                _: &AdmittedStudy,
                _: &[f64],
                _: &[usize],
            ) -> Result<(
                DesignEvalPoint,
                Option<(AdmittedAssembly, StudyEvalOutcome)>,
            )> {
                unreachable!()
            }
            fn evaluate_probe_adjoint(
                &mut self,
                _: &AdmittedStudy,
                x: &[f64],
                _: &[usize],
                _: &str,
                _: ProbeStatistic,
            ) -> std::result::Result<(f64, Vec<f64>), String> {
                Ok((x[0], vec![1.0]))
            }
            fn evaluate_uq(
                &mut self,
                _: &AdmittedStudy,
                x_cont: &[f64],
                _: &BTreeMap<(ContentHash, ClaimId), f64>,
                _: &str,
                _: ProbeStatistic,
            ) -> Result<(f64, String, Option<f64>)> {
                Ok((x_cont[0], "W".to_owned(), Some(0.0)))
            }
        }

        let make_affine = |initial: &str, relation: &str, limit: &str| {
            let src = format!(
                r#"(assembly-study "affine_tangent"
  (units si)
  (seed 0x170301)
  (versions (schema 1))
  (budget (wall-time 60s) (memory 256MiB) (max-evals 32))
  (capability (allow "fs-system") (allow "fs-uq") (allow "fs-adjoint"))
  (model
    :assembly "../assemblies/srm1453_slab.fsim"
    :materials ("../assemblies/packs/eps-nist-srm1453-2013.fsmcdpk")
    :interfaces ()
    :analysis stationary)
  (kind uncertainty)
  (variables
    (var "x" :target (source "hot_face") :initial {initial} :bounds (0K 2K)))
  (uncertainty
    :method tangent
    :probe "slab_heat_rate"
    :stat final
    :samples 1
    :propagate-cards false
    :requirement (requirement "cut" :probe "slab_heat_rate" :stat final :relation {relation} :limit {limit}))
)"#
            );
            admit_slab_study(&src, None).unwrap()
        };

        let zero_clk = || 0.0;
        let mut affine_eval = AffineUnitEval;
        for (initial, compliant, calls) in [("1K", true, 4), ("1.000000000001K", false, 5)] {
            let study = make_affine(initial, "at-most", "1W");
            let out = run_uncertainty_study_with_evaluator(
                &study,
                None,
                0.0,
                &zero_clk,
                &mut affine_eval,
            )
            .unwrap();
            assert_eq!(out.nominal_compliant, Some(compliant));
            assert_eq!(out.compliance_prob, Some(0.5));
            assert_eq!(study.tangent_required_evals, calls);
            assert_eq!(out.budget.evals_used, calls);
        }

        let s_lo = make_affine("0.25K", "at-most", "1.0W");
        let o_lo =
            run_uncertainty_study_with_evaluator(&s_lo, None, 0.0, &zero_clk, &mut affine_eval)
                .unwrap();
        let s_hi = make_affine("1.75K", "at-most", "1000mW"); // SI rescaled 1000mW == 1.0W!
        let o_hi =
            run_uncertainty_study_with_evaluator(&s_hi, None, 0.0, &zero_clk, &mut affine_eval)
                .unwrap();

        for o in [&o_lo, &o_hi] {
            assert_eq!(o.uq_semantics_version, 2);
            assert!((o.mean - 1.0).abs() < 1.0e-12, "mean={}", o.mean);
            assert!(
                (o.variance - 1.0 / 3.0).abs() < 1.0e-12,
                "var={}",
                o.variance
            );
            assert!((o.std_dev - (1.0_f64 / 3.0).sqrt()).abs() < 1.0e-12);
            assert!((o.q05.unwrap() - 0.1).abs() < 1.0e-12, "q05={:?}", o.q05);
            assert!((o.q50.unwrap() - 1.0).abs() < 1.0e-12, "q50={:?}", o.q50);
            assert!((o.q95.unwrap() - 1.9).abs() < 1.0e-12, "q95={:?}", o.q95);
            assert!(
                (o.compliance_prob.unwrap() - 0.5).abs() < 1.0e-12,
                "prob={:?}",
                o.compliance_prob
            );
            assert_eq!(
                o.compliance_prob_model.as_deref(),
                Some("linearized-uniform-tangent")
            );
            assert!(
                o.standard_error.is_none(),
                "tangent must not mislabel model SD as estimator SE"
            );
            assert!(o.standard_error_reason.is_some());
        }
        assert!((o_lo.nominal_value.unwrap() - 0.25).abs() < 1.0e-12);
        assert_eq!(o_lo.nominal_compliant, Some(true));
        assert!((o_hi.nominal_value.unwrap() - 1.75).abs() < 1.0e-12);
        assert_eq!(o_hi.nominal_compliant, Some(false));

        // Opposite inequality direction: P(Y >= 1.5) == 0.25 while nominal at 0.25 fails (>= 1.5).
        let s_ge = make_affine("0.25K", "at-least", "1.5W");
        let o_ge =
            run_uncertainty_study_with_evaluator(&s_ge, None, 0.0, &zero_clk, &mut affine_eval)
                .unwrap();
        assert!((o_ge.compliance_prob.unwrap() - 0.25).abs() < 1.0e-12);
        assert_eq!(o_ge.nominal_compliant, Some(false));

        // Deterministic support boundaries: P(Y <= 3.0) == 1.0, P(Y <= -0.5) == 0.0,
        // and P(Y >= -0.5) == 1.0, P(Y >= 3.0) == 0.0.
        let o_all = run_uncertainty_study_with_evaluator(
            &make_affine("0.25K", "at-most", "3.0W"),
            None,
            0.0,
            &zero_clk,
            &mut affine_eval,
        )
        .unwrap();
        assert_eq!(o_all.compliance_prob, Some(1.0));
        assert_eq!(o_all.nominal_compliant, Some(true));
        let o_none = run_uncertainty_study_with_evaluator(
            &make_affine("0.25K", "at-most", "-0.5W"),
            None,
            0.0,
            &zero_clk,
            &mut affine_eval,
        )
        .unwrap();
        assert_eq!(o_none.compliance_prob, Some(0.0));
        assert_eq!(o_none.nominal_compliant, Some(false));

        // Empty partial (expired wall clock on entry): zero evals, all uncomputed stats null+reason.
        let o_empty = run_uncertainty_study_with_evaluator(
            &s_lo,
            None,
            s_lo.effective_wall_budget_s + 1.0,
            &zero_clk,
            &mut affine_eval,
        )
        .unwrap();
        assert_eq!(o_empty.status, "budget-exhausted");
        assert_eq!(o_empty.samples_completed, 0);
        assert_eq!(o_empty.budget.evals_used, 0);
        assert!(o_empty.mean.is_nan() && o_empty.variance.is_nan() && o_empty.std_dev.is_nan());
        assert!(o_empty.standard_error.is_none() && o_empty.standard_error_reason.is_some());
        assert!(o_empty.q05.is_none() && o_empty.q50.is_none() && o_empty.q95.is_none());
        assert!(o_empty.tail_quantiles_reason.is_some());
        assert!(o_empty.compliance_prob.is_none());

        // 2. Real live physics mixed continuous + material-card propagation on srm1453_slab.fsim!
        //    Card thermal conductivity uncertainty MUST be propagated (NOT dropped!), verified by
        //    verify_gradient, and strictly increase variance over `:propagate-cards false`.
        let slab_tan_no_cards = admit_slab_study(
            &uq_base
                .replace(
                    "(allow \"fs-uq\")",
                    "(allow \"fs-uq\") (allow \"fs-adjoint\")",
                )
                .replace(":method anytime-pass-prob", ":method tangent")
                .replace(":propagate-cards true", ":propagate-cards false")
                .replace(":limit 3.35W", ":limit 3.16W"),
            None,
        )
        .unwrap();
        let slab_tan_with_cards = admit_slab_study(
            &uq_base
                .replace(
                    "(allow \"fs-uq\")",
                    "(allow \"fs-uq\") (allow \"fs-adjoint\")",
                )
                .replace(":method anytime-pass-prob", ":method tangent")
                .replace(":limit 3.35W", ":limit 3.16W"),
            None,
        )
        .unwrap();
        let out_no = run_uncertainty_study(&slab_tan_no_cards, None, 0.0, &zero_clk).unwrap();
        let out_with = run_uncertainty_study(&slab_tan_with_cards, None, 0.0, &zero_clk).unwrap();
        assert_eq!(out_no.parameters.len(), 3);
        assert_eq!(out_with.parameters.len(), 4);
        assert!(
            out_with.parameters.iter().any(|(n, _, _, _)| {
                n.contains("thermal-conductivity") || n.contains("thermal_conductivity")
            }),
            "card coordinate must appear in propagated parameters: {:?}",
            out_with.parameters
        );
        let tv_with = out_with.tangent_verification.as_ref().unwrap();
        assert!(tv_with.pass);
        assert_eq!(tv_with.gradient.len(), 4);
        assert_eq!(tv_with.informative_directions, 4);
        assert!(
            out_with.variance > out_no.variance * 1.1,
            "mixed card+continuous variance ({}) must exceed continuous-only ({})",
            out_with.variance,
            out_no.variance
        );
        // Threshold 3.16W cuts inside the slab heat-rate range -> non-boolean probability in (0, 1)!
        let p_cut = out_with.compliance_prob.unwrap();
        assert!(
            p_cut > 0.05 && p_cut < 0.95,
            "expected interior pass probability for 3.16W threshold, got {p_cut}"
        );

        // 3. Unsupported mixed card+continuous tangent (e.g. srm1453_slab under transient analysis,
        //    where `card.slab.thermal-conductivity` has positive half-width) MUST refuse explicitly
        //    at preflight instead of silently dropping the material-card uncertainty!
        let unsupported_tan_err = admit_slab_study(
            &uq_base
                .replace(
                    "(allow \"fs-uq\")",
                    "(allow \"fs-uq\") (allow \"fs-adjoint\")",
                )
                .replace(":analysis stationary", ":analysis transient")
                .replace(":method anytime-pass-prob", ":method tangent"),
            None,
        )
        .err()
        .expect("unsupported transient card+continuous tangent must refuse preflight");
        assert_eq!(unsupported_tan_err.code, "cli-assembly-study-uq");
        assert!(
            unsupported_tan_err
                .message
                .contains("cannot propagate material-card uncertainty"),
            "{}",
            unsupported_tan_err.message
        );

        // 4. Unsupported empirical tails (< 20 draws) vs supported tails (>= 20 draws),
        //    plus AnytimePassProb honest iid QoI mean SE vs anytime_cs half-width separation.
        let lhs_small = admit_slab_study(
            &uq_base
                .replace(":method anytime-pass-prob", ":method lhs")
                .replace(":samples 128", ":samples 8 :replicates 2"),
            None,
        )
        .unwrap();
        let mut eval8 = CountedEvaluator::new(8);
        let out8 =
            run_uncertainty_study_with_evaluator(&lhs_small, None, 0.0, &zero_clk, &mut eval8)
                .unwrap();
        assert!(out8.q50.is_some());
        assert!(out8.q05.is_none() && out8.q95.is_none());
        assert!(
            out8.tail_quantiles_reason
                .as_deref()
                .is_some_and(|r| r.contains("20")),
            "{:?}",
            out8.tail_quantiles_reason
        );

        let lhs_24 = admit_slab_study(
            &uq_base
                .replace(":method anytime-pass-prob", ":method lhs")
                .replace(":samples 128", ":samples 24 :replicates 2"),
            None,
        )
        .unwrap();
        let mut eval24 = CountedEvaluator::new(24);
        let out24 =
            run_uncertainty_study_with_evaluator(&lhs_24, None, 0.0, &zero_clk, &mut eval24)
                .unwrap();
        assert!(out24.q05.is_some() && out24.q50.is_some() && out24.q95.is_some());
        assert!(out24.tail_quantiles_reason.is_none());

        // Single-sample partial: mean & q50 defined, variance/std_dev/SE/tails undefined with reasons.
        let mut eval1 = CountedEvaluator::new(1);
        let out1 =
            run_uncertainty_study_with_evaluator(&lhs_small, Some(1), 0.0, &zero_clk, &mut eval1)
                .unwrap();
        assert!(out1.mean.is_finite());
        assert!(out1.variance.is_nan() && out1.std_dev.is_nan());
        assert!(out1.standard_error.is_none() && out1.standard_error_reason.is_some());
        assert!(out1.q50.is_some() && out1.q05.is_none() && out1.q95.is_none());

        // AnytimePassProb: standard_error is s/sqrt(n), NOT 0.5*(cs.hi - cs.lo).
        let any_s = admit_slab_study(&uq_base.replace(":samples 128", ":samples 8"), None).unwrap();
        let mut eval_any = CountedEvaluator::new(8);
        let out_any =
            run_uncertainty_study_with_evaluator(&any_s, None, 0.0, &zero_clk, &mut eval_any)
                .unwrap();
        let cs = out_any.anytime_cs.unwrap();
        let cs_hw = 0.5 * (cs.hi - cs.lo);
        let expected_se = out_any.std_dev / (out_any.samples_completed as f64).sqrt();
        assert!(
            (out_any.standard_error.unwrap() - expected_se).abs() < 1.0e-14,
            "anytime SE must be QoI mean SE s/sqrt(n), not CS half-width {cs_hw}"
        );
        assert!((out_any.standard_error.unwrap() - cs_hw).abs() > 1.0e-3);
    }

    /// Exact quadratic constrained problem:
    ///   raw objective q_obj(x) = x (with `:sense target :target 2.0m` -> J(x) = 0.5 * (x - 2)^2!)
    ///   constraint probe q_con(x) = x (so `at-most 1.0m/s` -> g(x) = x - 1 <= 0,
    ///                                  and `at-least 3.0m/s` -> g(x) = 3 - x <= 0)
    /// Supports toggling wrong-sign or perturbed constraint adjoint derivatives.
    struct QuadConstrainedEval {
        constraint_grad_scale: f64,
        reject_first_line_trial: bool,
        evals: usize,
    }

    impl StudyEvaluator for QuadConstrainedEval {
        fn check_adjoint_eligibility(
            &mut self,
            _study: &AdmittedStudy,
            _x: &[f64],
            _discrete: &[usize],
            _probe: &str,
            _stat: ProbeStatistic,
        ) -> std::result::Result<(), String> {
            Ok(())
        }

        fn evaluate_design(
            &mut self,
            study: &AdmittedStudy,
            x: &[f64],
            discrete: &[usize],
        ) -> Result<(
            DesignEvalPoint,
            Option<(AdmittedAssembly, StudyEvalOutcome)>,
        )> {
            self.evals += 1;
            let obj = study.spec.objective.as_ref().unwrap();
            let x0 = x[0];
            let raw_q = x0;
            // Optional spike on the first oversized trial to force Armijo rejection cleanly.
            let (mut scalar_j, _) = scalarize_objective(obj, raw_q);
            if self.reject_first_line_trial && (x0 - 1.0).abs() < 0.08 {
                scalar_j += 1.0e3;
            }
            let mut c_vals = Vec::with_capacity(study.spec.constraints.len());
            let mut c_units = Vec::with_capacity(study.spec.constraints.len());
            let mut c_viols = Vec::with_capacity(study.spec.constraints.len());
            let mut max_viol = 0.0_f64;
            for c in &study.spec.constraints {
                let cv = x0;
                let g = constraint_residual(c, cv);
                c_vals.push(cv);
                c_units.push(c.resolved_unit.clone());
                c_viols.push(g);
                max_viol = max_viol.max(g.max(0.0));
            }
            Ok((
                DesignEvalPoint {
                    x: x.to_vec(),
                    discrete: discrete.to_vec(),
                    raw_objective_qoi: raw_q,
                    objective_unit: obj.resolved_unit.clone(),
                    scalar_objective: scalar_j,
                    constraint_values: c_vals,
                    constraint_units: c_units,
                    constraint_violations: c_viols,
                    max_violation: max_viol,
                    feasible: max_viol == 0.0,
                    energy_residual_j: Some(0.0),
                    steps: 1,
                    plan_hash: "0".repeat(64),
                    worst_scenario: None,
                    scenario_results: Vec::new(),
                },
                None,
            ))
        }

        fn evaluate_probe_adjoint(
            &mut self,
            study: &AdmittedStudy,
            x: &[f64],
            _discrete: &[usize],
            probe: &str,
            _stat: ProbeStatistic,
        ) -> std::result::Result<(f64, Vec<f64>), String> {
            let x0 = x[0];
            if study
                .spec
                .objective
                .as_ref()
                .is_some_and(|o| o.probe == probe)
            {
                Ok((x0, vec![1.0]))
            } else {
                Ok((x0, vec![self.constraint_grad_scale]))
            }
        }

        fn evaluate_uq(
            &mut self,
            _study: &AdmittedStudy,
            _x_cont: &[f64],
            _card_edits: &BTreeMap<(ContentHash, ClaimId), f64>,
            _probe: &str,
            _stat: ProbeStatistic,
        ) -> Result<(f64, String, Option<f64>)> {
            unreachable!()
        }

        fn evaluate_uq_tangent_adjoint(
            &mut self,
            _study: &AdmittedStudy,
            _x_cont: &[f64],
            _card_params: &[CardUncertaintyParam],
            _probe: &str,
            _stat: ProbeStatistic,
        ) -> std::result::Result<(f64, Vec<f64>), String> {
            unreachable!()
        }

        fn evaluate_optimum_budget(
            &mut self,
            _asm: &AdmittedAssembly,
            _analysis: AssemblyAnalysisMode,
            _eval: &StudyEvalOutcome,
            _consumed_wall_s: f64,
        ) -> Result<Option<BudgetEvalOut>> {
            Ok(None)
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn constraint_gradient_verification_four_part_kkt_and_incumbent_binding() {
        let make_quad =
            |method: &str, relation: &str, limit: &str, initial: &str| -> AdmittedStudy {
                let src = format!(
                    r#"(assembly-study "quad_kkt_test"
  (units si)
  (seed 0x170401)
  (versions (schema 1))
  (budget (wall-time 60s) (memory 256MiB) (max-evals 120))
  (capability (allow "fs-system") (allow "fs-adjoint") (allow "fs-dfo"))
  (model
    :assembly "../assemblies/forced_oscillator.fsim"
    :materials ("../assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk")
    :interfaces ()
    :analysis transient)
  (kind design)
  (variables
    (var "x" :target (source "load") :initial {initial} :bounds (0N 5N)))
  (objective :probe "mass_pos" :stat final :sense target :target 2.0m)
  (constraint "c_active" :probe "mass_vel" :stat final :relation {relation} :limit {limit})
  (optimizer :method {method} :gradient-tol 1e-4 :kkt-tol 1e-6 :max-iters 40)
)"#
                );
                admit_oscillator_study(&src, None, Vec::new()).unwrap()
            };
        let zero_clk = || 0.0;

        // 1. Exact constrained optimum: minimize 0.5*(x-2)^2 s.t. x <= 1 (`at-most`) -> x = 1, lambda = 1!
        let s_ub = make_quad("adjoint", "at-most", "1.0m/s", "0.25N");
        let mut ev_ub = QuadConstrainedEval {
            constraint_grad_scale: 1.0,
            reject_first_line_trial: false,
            evals: 0,
        };
        let out_ub =
            run_design_study_with_evaluator(&s_ub, None, None, 0.0, &zero_clk, &mut ev_ub).unwrap();
        assert_eq!(out_ub.status, "completed");
        assert_eq!(out_ub.stop_reason, "kkt-converged");
        assert_eq!(out_ub.checkpoint.probe_gradient_verifications.len(), 2);
        assert_eq!(
            out_ub.checkpoint.probe_gradient_verifications[0].role,
            "objective"
        );
        assert_eq!(
            out_ub.checkpoint.probe_gradient_verifications[1].role,
            "constraint:c_active"
        );
        assert!((out_ub.checkpoint.probe_gradient_verifications[1].sign - 1.0).abs() < 1.0e-12);
        assert!(
            out_ub.checkpoint.probe_gradient_verifications[1]
                .record
                .pass
        );
        assert_eq!(
            out_ub.checkpoint.probe_gradient_verifications[1]
                .record
                .informative_directions,
            1
        );
        assert_eq!(
            out_ub.checkpoint.probe_gradient_verifications[1]
                .direction_scales
                .len(),
            1
        );
        let best_ub = out_ub.checkpoint.best_point.as_ref().unwrap();
        let kkt_ub = out_ub.checkpoint.incumbent_kkt.as_ref().unwrap();
        assert!((best_ub.x[0] - 1.0).abs() < 1.0e-6, "x={}", best_ub.x[0]);
        assert!(
            (kkt_ub.multipliers[0] - 1.0).abs() < 1.0e-5,
            "lambda={}",
            kkt_ub.multipliers[0]
        );
        assert!(kkt_ub.converged);
        assert!(kkt_ub.stationarity <= 1.0e-6);
        assert!(kkt_ub.primal_feasibility <= 1.0e-6);
        assert!(kkt_ub.dual_sign <= 1.0e-6);
        assert!(kkt_ub.complementarity <= 1.0e-6);

        // 2. Signed `at-least` constrained optimum: minimize 0.5*(x-2)^2 s.t. x >= 3 -> x = 3, lambda = 1!
        let s_lb = make_quad("adjoint", "at-least", "3.0m/s", "4.25N");
        let mut ev_lb = QuadConstrainedEval {
            constraint_grad_scale: 1.0,
            reject_first_line_trial: false,
            evals: 0,
        };
        let out_lb =
            run_design_study_with_evaluator(&s_lb, None, None, 0.0, &zero_clk, &mut ev_lb).unwrap();
        assert_eq!(
            out_lb.stop_reason,
            "kkt-converged",
            "best={:?} x_cur={:?} lam={:?} iters={:?}",
            out_lb.checkpoint.best_point.as_ref().map(|b| (
                &b.x,
                b.scalar_objective,
                b.max_violation,
                b.feasible
            )),
            out_lb.checkpoint.x_cur,
            out_lb.checkpoint.multipliers,
            out_lb
                .checkpoint
                .iterates
                .iter()
                .map(|i| (
                    i.iter,
                    &i.x,
                    i.scalar_objective,
                    i.max_violation,
                    i.feasible,
                    i.kkt_residual
                ))
                .collect::<Vec<_>>()
        );
        assert!((out_lb.checkpoint.probe_gradient_verifications[1].sign + 1.0).abs() < 1.0e-12);
        assert!(
            out_lb.checkpoint.probe_gradient_verifications[1]
                .record
                .pass
        );
        let best_lb = out_lb.checkpoint.best_point.as_ref().unwrap();
        let kkt_lb = out_lb.checkpoint.incumbent_kkt.as_ref().unwrap();
        assert!((best_lb.x[0] - 3.0).abs() < 1.0e-6, "x={}", best_lb.x[0]);
        assert!(
            (kkt_lb.multipliers[0] - 1.0).abs() < 1.0e-5,
            "lambda={}",
            kkt_lb.multipliers[0]
        );

        // 3. Wrong-sign (-1.0) AND perturbed (1.15) constraint derivative:
        //    - `:method adjoint` MUST refuse with `cli-assembly-study-gradient-verification-failed`.
        //    - `:method auto` MUST fall back to `fs-dfo-nelder-mead` with failing constraint record retained!
        for bad_scale in [-1.0_f64, 1.15_f64] {
            let mut ev_bad_adj = QuadConstrainedEval {
                constraint_grad_scale: bad_scale,
                reject_first_line_trial: false,
                evals: 0,
            };
            let err =
                run_design_study_with_evaluator(&s_ub, None, None, 0.0, &zero_clk, &mut ev_bad_adj)
                    .err()
                    .expect("explicit adjoint must refuse wrong/perturbed constraint gradient");
            assert_eq!(err.code, "cli-assembly-study-gradient-verification-failed");
            assert!(
                err.message.contains("constraint `c_active`"),
                "{}",
                err.message
            );

            let s_auto = make_quad("auto", "at-most", "1.0m/s", "0.25N");
            let mut ev_bad_auto = QuadConstrainedEval {
                constraint_grad_scale: bad_scale,
                reject_first_line_trial: false,
                evals: 0,
            };
            let out_auto = run_design_study_with_evaluator(
                &s_auto,
                None,
                Some(8),
                0.0,
                &zero_clk,
                &mut ev_bad_auto,
            )
            .unwrap();
            assert_eq!(out_auto.checkpoint.solver_used, "fs-dfo-nelder-mead");
            assert!(
                out_auto
                    .checkpoint
                    .adjoint_refusal_reason
                    .as_deref()
                    .is_some_and(|r| r.contains("constraint `c_active`"))
            );
            assert_eq!(out_auto.checkpoint.probe_gradient_verifications.len(), 2);
            assert!(
                out_auto.checkpoint.probe_gradient_verifications[0]
                    .record
                    .pass
            );
            assert!(
                !out_auto.checkpoint.probe_gradient_verifications[1]
                    .record
                    .pass
            );
        }

        // 4. Feasible slack constraint with positive multiplier (g = -1.0, lambda = +1.0)
        //    AND negative multiplier (dual sign violation) MUST NOT pass KKT!
        let slack_pt = DesignEvalPoint {
            x: vec![2.0],
            discrete: Vec::new(),
            raw_objective_qoi: 2.0,
            objective_unit: "m".to_owned(),
            scalar_objective: 0.0,
            constraint_values: vec![2.0],
            constraint_units: vec!["m/s".to_owned()],
            constraint_violations: vec![-1.0], // feasible & strictly slack (`x <= 3.0`)
            max_violation: 0.0,
            feasible: true,
            energy_residual_j: Some(0.0),
            steps: 1,
            plan_hash: "0".repeat(64),
            worst_scenario: None,
            scenario_results: Vec::new(),
        };
        let ks_slack = evaluate_kkt_state(
            &[2.0],
            &[],
            &slack_pt,
            &[1.0], // positive multiplier on a slack constraint!
            4.0,
            &[1.0], // grad J(2) + 1.0 * grad g(2) = 0 + 1 = 1
            &[0.0],
            &[5.0],
            &[5.0],
            1.0e-6,
        );
        assert!(
            !ks_slack.converged,
            "slack positive multiplier cannot pass KKT"
        );
        assert!((ks_slack.complementarity - 1.0).abs() < 1.0e-12);
        assert_eq!(ks_slack.primal_feasibility, 0.0);
        assert_eq!(ks_slack.dual_sign, 0.0);

        let ks_neg_dual = evaluate_kkt_state(
            &[1.0],
            &[],
            &DesignEvalPoint {
                constraint_violations: vec![0.0],
                ..slack_pt.clone()
            },
            &[-0.5], // negative dual multiplier!
            4.0,
            &[0.0],
            &[0.0],
            &[5.0],
            &[5.0],
            1.0e-6,
        );
        assert!(
            !ks_neg_dual.converged,
            "negative dual multiplier cannot pass KKT"
        );
        assert!((ks_neg_dual.dual_sign - 0.5).abs() < 1.0e-12);

        // Resuming AL from (x=2.0, lambda=1.0) on slack constraint `x <= 3.0` clears lambda -> 0.0!
        let s_slack = make_quad("adjoint", "at-most", "3.0m/s", "2.0N");
        let slack_cur = DesignEvalPoint {
            x: vec![2.0],
            discrete: Vec::new(),
            raw_objective_qoi: 2.0,
            objective_unit: "m".to_owned(),
            scalar_objective: 0.0,
            constraint_values: vec![2.0],
            constraint_units: vec!["m/s".to_owned()],
            constraint_violations: vec![-1.0],
            max_violation: 0.0,
            feasible: true,
            energy_residual_j: Some(0.0),
            steps: 1,
            plan_hash: "0".repeat(64),
            worst_scenario: None,
            scenario_results: Vec::new(),
        };
        let ckpt_slack = DesignCheckpoint {
            study_id: s_slack.study_id.to_hex(),
            solver_used: "adjoint-projected-al".to_owned(),
            adjoint_refusal_reason: None,
            gradient_verification: None,
            probe_gradient_verifications: Vec::new(),
            x_cur: vec![2.0],
            discrete_cur: Vec::new(),
            cur_pt: Some(slack_cur),
            multipliers: vec![1.0],
            rho: 2.0,
            outer_updates: 0,
            prev_outer_kkt: None,
            prev_x: None,
            prev_grad: None,
            cached_al_grad: None,
            cached_lag_grad: None,
            dfo_combo_idx: 0,
            dfo_combo_entries: Vec::new(),
            completed_iters: 1,
            evals_used: 4,
            verification_evals: 4,
            failed_trial_evals: 0,
            rejected_trial_count: 0,
            last_rejected_trial: None,
            iterates: Vec::new(),
            best_point: None,
            incumbent_kkt: None,
            total_steps: 0,
            total_unknown_steps: 0,
            fine_unit_steps: 0,
            fine_unit_unknowns: 0,
            multifidelity: None,
        };
        let mut ev_slack = QuadConstrainedEval {
            constraint_grad_scale: 1.0,
            reject_first_line_trial: false,
            evals: 0,
        };
        let out_slack = run_design_study_with_evaluator(
            &s_slack,
            Some(ckpt_slack),
            None,
            0.0,
            &zero_clk,
            &mut ev_slack,
        )
        .unwrap();
        assert_eq!(out_slack.stop_reason, "kkt-converged");
        let kkt_after = out_slack.checkpoint.incumbent_kkt.as_ref().unwrap();
        assert!(
            kkt_after.multipliers[0].abs() <= 1.0e-12,
            "lambda={}",
            kkt_after.multipliers[0]
        );
        assert!(kkt_after.complementarity <= 1.0e-6);

        // 5. Rejected line-search trial MUST NOT become `best_point` (even when feasible while
        //    the starting point is infeasible!), AND a terminal KKT iterate that differs from an
        //    earlier better accepted incumbent MUST narrow stop_reason to `"terminal-kkt-nonincumbent"`
        //    without overwriting `incumbent_kkt`!
        let s_rej = make_quad("adjoint", "at-most", "3.0m/s", "0.5N");
        let mut ev_rej = QuadConstrainedEval {
            constraint_grad_scale: 1.0,
            reject_first_line_trial: true,
            evals: 0,
        };
        let out_rej =
            run_design_study_with_evaluator(&s_rej, None, None, 0.0, &zero_clk, &mut ev_rej)
                .unwrap();
        assert_eq!(out_rej.stop_reason, "kkt-converged");
        assert!(
            out_rej.checkpoint.rejected_trial_count >= 1,
            "expected at least one Armijo-rejected trial"
        );
        let rt = out_rej.checkpoint.last_rejected_trial.as_ref().unwrap();
        assert_eq!(rt.reason, "armijo-rejected");
        assert!(
            !same_design_point(
                out_rej.checkpoint.best_point.as_ref().unwrap(),
                &rt.x,
                &rt.discrete
            ),
            "rejected trial must never become best_point"
        );

        // Different incumbent vs terminal KKT point: seed an earlier feasible incumbent with
        // strictly better objective (-10.0) at x=0.0, while terminal iterate is KKT at x=1.0!
        let earlier_best = DesignEvalPoint {
            x: vec![0.0],
            discrete: Vec::new(),
            raw_objective_qoi: 0.0,
            objective_unit: "m".to_owned(),
            scalar_objective: -10.0,
            constraint_values: vec![0.0],
            constraint_units: vec!["m/s".to_owned()],
            constraint_violations: vec![-1.0],
            max_violation: 0.0,
            feasible: true,
            energy_residual_j: Some(0.0),
            steps: 1,
            plan_hash: "0".repeat(64),
            worst_scenario: None,
            scenario_results: Vec::new(),
        };
        assert!(same_design_point(&earlier_best, &[0.0], &[]));
        assert!(!same_design_point(&earlier_best, &[5.0e-13], &[]));
        let earlier_kkt = evaluate_kkt_state(
            &[0.0],
            &[],
            &earlier_best,
            &[0.0],
            4.0,
            &[-2.0],
            &[0.0],
            &[5.0],
            &[5.0],
            1.0e-6,
        );
        assert!(!earlier_kkt.converged);
        let diff_cur = DesignEvalPoint {
            x: vec![1.0],
            discrete: Vec::new(),
            raw_objective_qoi: 1.0,
            objective_unit: "m".to_owned(),
            scalar_objective: 0.5,
            constraint_values: vec![1.0],
            constraint_units: vec!["m/s".to_owned()],
            constraint_violations: vec![0.0],
            max_violation: 0.0,
            feasible: true,
            energy_residual_j: Some(0.0),
            steps: 1,
            plan_hash: "0".repeat(64),
            worst_scenario: None,
            scenario_results: Vec::new(),
        };
        let ckpt_diff_inc = DesignCheckpoint {
            study_id: s_ub.study_id.to_hex(),
            solver_used: "adjoint-projected-al".to_owned(),
            adjoint_refusal_reason: None,
            gradient_verification: None,
            probe_gradient_verifications: Vec::new(),
            x_cur: vec![1.0],
            discrete_cur: Vec::new(),
            cur_pt: Some(diff_cur),
            multipliers: vec![1.0],
            rho: 4.0,
            outer_updates: 0,
            prev_outer_kkt: None,
            prev_x: None,
            prev_grad: None,
            cached_al_grad: None,
            cached_lag_grad: None,
            dfo_combo_idx: 0,
            dfo_combo_entries: Vec::new(),
            completed_iters: 2,
            evals_used: 6,
            verification_evals: 4,
            failed_trial_evals: 0,
            rejected_trial_count: 0,
            last_rejected_trial: None,
            iterates: Vec::new(),
            best_point: Some(earlier_best),
            incumbent_kkt: Some(earlier_kkt.clone()),
            total_steps: 0,
            total_unknown_steps: 0,
            fine_unit_steps: 0,
            fine_unit_unknowns: 0,
            multifidelity: None,
        };
        let mut ev_diff = QuadConstrainedEval {
            constraint_grad_scale: 1.0,
            reject_first_line_trial: false,
            evals: 0,
        };
        let out_diff = run_design_study_with_evaluator(
            &s_ub,
            Some(ckpt_diff_inc),
            None,
            0.0,
            &zero_clk,
            &mut ev_diff,
        )
        .unwrap();
        assert_eq!(out_diff.stop_reason, "terminal-kkt-nonincumbent");
        assert!((out_diff.checkpoint.best_point.as_ref().unwrap().x[0] - 0.0).abs() < 1.0e-12);
        let inc_kkt = out_diff.checkpoint.incumbent_kkt.as_ref().unwrap();
        assert!((inc_kkt.design_x[0] - 0.0).abs() < 1.0e-12);
        assert!(!inc_kkt.converged);
        let term_kkt = out_diff
            .checkpoint
            .iterates
            .last()
            .unwrap()
            .kkt_state
            .as_ref()
            .unwrap();
        assert!((term_kkt.design_x[0] - 1.0).abs() < 1.0e-12);
        assert!(term_kkt.converged);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn exact_prefix_resume_matches_uninterrupted_across_all_solvers_and_refuses_tampering() {
        let zero_clk = || 0.0_f64;

        // 1. Constrained adjoint AL: split 1 iter at a time vs uninterrupted must match
        //    bit-for-bit on objective, every iterate, multipliers, rho, KKT, stop_reason,
        //    and spend ZERO extra evaluations!
        let base_fo = include_str!("../../../../examples/studies/forced_oscillator_adjoint.fsim");
        let steel = include_bytes!(
            "../../../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
        )
        .to_vec();
        let alum = include_bytes!(
            "../../../../examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk"
        )
        .to_vec();
        let s_adj = admit_oscillator_study(
            &base_fo
                .replace("(max-evals 60)", "(max-evals 120)")
                .replace(
                    ":initial 10N :bounds (2N 25N)",
                    ":initial 0.5N :bounds (0N 5N)",
                )
                .replace(":target 0.009m", ":target 2.0m")
                .replace(":limit 0.32m/s", ":limit 1.0m/s")
                .replace(":max-iters 30", ":max-iters 35"),
            None,
            Vec::new(),
        )
        .unwrap();
        let mut ev_full = QuadConstrainedEval {
            constraint_grad_scale: 1.0,
            reject_first_line_trial: false,
            evals: 0,
        };
        let full_adj =
            run_design_study_with_evaluator(&s_adj, None, None, 0.0, &zero_clk, &mut ev_full)
                .unwrap();
        assert_eq!(full_adj.status, "completed");
        assert_eq!(full_adj.stop_reason, "kkt-converged");
        assert!(full_adj.checkpoint.completed_iters >= 2);

        let mut ev_split = QuadConstrainedEval {
            constraint_grad_scale: 1.0,
            reject_first_line_trial: false,
            evals: 0,
        };
        let mut cur_ckpt: Option<DesignCheckpoint> = None;
        let mut hops = 0usize;
        let split_adj = loop {
            hops += 1;
            assert!(hops <= 40, "split adjoint loop failed to terminate");
            let step = run_design_study_with_evaluator(
                &s_adj,
                cur_ckpt.take(),
                Some(1),
                0.0,
                &zero_clk,
                &mut ev_split,
            )
            .unwrap();
            if step.status == "completed" {
                break step;
            }
            assert_eq!(step.status, "paused");
            cur_ckpt = Some(step.checkpoint);
        };
        assert!(hops >= 3, "expected multiple pause/resume hops, got {hops}");
        assert_eq!(split_adj.stop_reason, full_adj.stop_reason);
        assert_eq!(
            split_adj.budget.evals_used, full_adj.budget.evals_used,
            "split adjoint must spend zero extra evaluations"
        );
        assert_eq!(
            split_adj.budget.evals_remaining,
            full_adj.budget.evals_remaining
        );
        assert_eq!(
            ev_split.evals, ev_full.evals,
            "underlying evaluator call count must match exactly"
        );
        assert_eq!(
            split_adj.checkpoint.completed_iters,
            full_adj.checkpoint.completed_iters
        );
        assert_eq!(
            split_adj.checkpoint.iterates.len(),
            full_adj.checkpoint.iterates.len()
        );
        for (a, b) in split_adj
            .checkpoint
            .iterates
            .iter()
            .zip(&full_adj.checkpoint.iterates)
        {
            assert_eq!(a.iter, b.iter);
            assert_eq!(a.evals_used, b.evals_used);
            assert_eq!(a.x.len(), b.x.len());
            for (&xa, &xb) in a.x.iter().zip(&b.x) {
                assert_eq!(xa.to_bits(), xb.to_bits());
            }
            assert_eq!(a.scalar_objective.to_bits(), b.scalar_objective.to_bits());
            assert_eq!(a.step_norm.to_bits(), b.step_norm.to_bits());
        }
        assert_eq!(
            split_adj.checkpoint.best_point.as_ref().unwrap().x[0].to_bits(),
            full_adj.checkpoint.best_point.as_ref().unwrap().x[0].to_bits()
        );
        assert_eq!(
            split_adj.checkpoint.multipliers[0].to_bits(),
            full_adj.checkpoint.multipliers[0].to_bits()
        );
        assert_eq!(
            split_adj.checkpoint.rho.to_bits(),
            full_adj.checkpoint.rho.to_bits()
        );

        // 2. DFO Nelder-Mead across 2 discrete combinations: split 4 + 5 + rest vs uninterrupted!
        let s_dfo = admit_oscillator_study(
            &base_fo
                .replace("(max-evals 60)", "(max-evals 14)")
                .replace(":method adjoint", ":method dfo")
                .replace(
                    "(var \"load\" :target (source \"load\") :initial 10N :bounds (2N 25N))",
                    "(var \"load\" :target (source \"load\") :initial 10N :bounds (2N 25N))\n    (var \"mat\" :target (card \"mass\") :options (\"steel.fsmcdpk\" \"alum.fsmcdpk\") :initial 0)",
                ),
            None,
            vec![vec![steel.clone(), alum.clone()]],
        )
        .unwrap();
        let mut ev_dfo_full = CountedEvaluator::new(14);
        let full_dfo =
            run_design_study_with_evaluator(&s_dfo, None, None, 0.0, &zero_clk, &mut ev_dfo_full)
                .unwrap();
        assert_eq!(full_dfo.status, "completed");

        let mut ev_dfo_split = CountedEvaluator::new(14);
        let d1 = run_design_study_with_evaluator(
            &s_dfo,
            None,
            Some(4),
            0.0,
            &zero_clk,
            &mut ev_dfo_split,
        )
        .unwrap();
        assert_eq!(d1.status, "paused");
        assert_eq!(d1.budget.evals_used, 4);
        assert_eq!(d1.checkpoint.dfo_combo_idx, 0);
        assert_eq!(d1.checkpoint.dfo_combo_entries.len(), 4);

        let d2 = run_design_study_with_evaluator(
            &s_dfo,
            Some(d1.checkpoint.clone()),
            Some(5),
            0.0,
            &zero_clk,
            &mut ev_dfo_split,
        )
        .unwrap();
        assert_eq!(d2.status, "paused");
        assert_eq!(d2.budget.evals_used, 9);
        assert_eq!(d2.checkpoint.dfo_combo_idx, 1);
        assert_eq!(d2.checkpoint.dfo_combo_entries.len(), 2);

        let d3 = run_design_study_with_evaluator(
            &s_dfo,
            Some(d2.checkpoint.clone()),
            None,
            0.0,
            &zero_clk,
            &mut ev_dfo_split,
        )
        .unwrap();
        assert_eq!(d3.status, "completed");
        assert_eq!(d3.stop_reason, full_dfo.stop_reason);
        assert_eq!(d3.budget.evals_used, full_dfo.budget.evals_used);
        assert_eq!(ev_dfo_split.design_calls, ev_dfo_full.design_calls);
        assert_eq!(
            d3.checkpoint.iterates.len(),
            full_dfo.checkpoint.iterates.len()
        );
        for (a, b) in d3
            .checkpoint
            .iterates
            .iter()
            .zip(&full_dfo.checkpoint.iterates)
        {
            assert_eq!(a.discrete, b.discrete);
            assert_eq!(a.evals_used, b.evals_used);
            assert_eq!(a.x[0].to_bits(), b.x[0].to_bits());
            assert_eq!(a.scalar_objective.to_bits(), b.scalar_objective.to_bits());
        }
        assert_eq!(
            d3.checkpoint.best_point.as_ref().unwrap().x[0].to_bits(),
            full_dfo.checkpoint.best_point.as_ref().unwrap().x[0].to_bits()
        );

        // Tampered DFO replay coordinate must refuse without executing any live eval.
        let mut bad_dfo = d1.checkpoint.clone();
        bad_dfo.dfo_combo_entries[1].coords[0] += 0.123;
        let mut ev_tamper = CountedEvaluator::new(14);
        let err_dfo = run_design_study_with_evaluator(
            &s_dfo,
            Some(bad_dfo),
            None,
            0.0,
            &zero_clk,
            &mut ev_tamper,
        )
        .err()
        .expect("tampered DFO replay coordinate must refuse");
        assert_eq!(err_dfo.code, "cli-assembly-study-resume");
        assert_eq!(ev_tamper.design_calls, 0);

        // Failed adjoint verification under `:method auto` (where verification_evals and
        // failed_trial_evals overlap on the same call!) must still pause & resume cleanly
        // through DFO without tripping false counter validation!
        let s_auto_fail_verif = admit_oscillator_study(
            &base_fo
                .replace("(max-evals 60)", "(max-evals 6)")
                .replace(":method adjoint", ":method auto"),
            None,
            Vec::new(),
        )
        .unwrap();
        let mut ev_verif_fail = CountedEvaluator::new(6);
        ev_verif_fail.fail_on_call = Some(1);
        let vf1 = run_design_study_with_evaluator(
            &s_auto_fail_verif,
            None,
            Some(1),
            0.0,
            &zero_clk,
            &mut ev_verif_fail,
        )
        .unwrap();
        assert_eq!(vf1.status, "paused");
        assert_eq!(vf1.checkpoint.solver_used, "fs-dfo-nelder-mead");
        assert_eq!(vf1.checkpoint.verification_evals, 1);
        assert_eq!(vf1.checkpoint.failed_trial_evals, 1);
        // Verification and failed_trial overlap on the same single failed verification call!
        assert_eq!(vf1.checkpoint.evals_used, 1);
        let vf2 = run_design_study_with_evaluator(
            &s_auto_fail_verif,
            Some(vf1.checkpoint),
            None,
            0.0,
            &zero_clk,
            &mut ev_verif_fail,
        )
        .unwrap();
        assert_eq!(vf2.status, "completed");
        assert_eq!(vf2.budget.evals_used, 6);

        // 2b. Discrete-only sweep: split 1 + 1 vs uninterrupted must match identically.
        let disc_src = r#"(assembly-study "disc_split_exact"
  (units si)
  (seed 0x170501)
  (versions (schema 1))
  (budget (wall-time 60s) (memory 256MiB) (max-evals 4))
  (capability (allow "fs-system") (allow "fs-dfo"))
  (model
    :assembly "../assemblies/forced_oscillator.fsim"
    :materials ("../assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk")
    :interfaces ()
    :analysis transient)
  (kind design)
  (variables
    (var "mat" :target (card "mass") :options ("steel.fsmcdpk" "alum.fsmcdpk") :initial 0))
  (objective :probe "mass_pos" :stat final :sense maximize)
  (optimizer :method auto :max-iters 4)
)"#;
        let s_disc = admit_oscillator_study(disc_src, None, vec![vec![steel, alum]]).unwrap();
        let mut ev_disc_full = CountedEvaluator::new(4);
        let full_disc =
            run_design_study_with_evaluator(&s_disc, None, None, 0.0, &zero_clk, &mut ev_disc_full)
                .unwrap();
        let mut ev_disc_split = CountedEvaluator::new(4);
        let ds1 = run_design_study_with_evaluator(
            &s_disc,
            None,
            Some(1),
            0.0,
            &zero_clk,
            &mut ev_disc_split,
        )
        .unwrap();
        assert_eq!(ds1.status, "paused");
        let ds2 = run_design_study_with_evaluator(
            &s_disc,
            Some(ds1.checkpoint),
            None,
            0.0,
            &zero_clk,
            &mut ev_disc_split,
        )
        .unwrap();
        assert_eq!(ds2.status, "completed");
        assert_eq!(ds2.stop_reason, full_disc.stop_reason);
        assert_eq!(ds2.budget.evals_used, full_disc.budget.evals_used);
        assert_eq!(ev_disc_split.design_calls, ev_disc_full.design_calls);
        assert_eq!(
            ds2.checkpoint.best_point.as_ref().unwrap().discrete,
            full_disc.checkpoint.best_point.as_ref().unwrap().discrete
        );

        // 3. LHS, QMC, and AnytimePassProb mid-replicate / mid-stream resume vs uninterrupted!
        let slab_src = include_str!("../../../../examples/studies/srm1453_slab_uq.fsim");
        let mk_uq = |method_block: &str| {
            let s = slab_src
                .replace("(max-evals 128)", "(max-evals 64)")
                .replace(":propagate-cards true", ":propagate-cards false");
            let idx = s.find("(uncertainty").unwrap();
            let mut out = s[..idx].to_owned();
            out.push_str(method_block);
            out.push_str("\n)\n");
            admit_slab_study(&out, None).unwrap()
        };

        // 3a. LHS (2 replicates x 4 spr = 8, split 3 + 3 + 2 across replicate boundary)
        let s_lhs = mk_uq(
            "(uncertainty :method lhs :probe \"slab_heat_rate\" :stat final :samples 8 :replicates 2 :propagate-cards false :requirement (requirement \"cap\" :probe \"slab_heat_rate\" :stat final :relation at-most :limit 3.35W))",
        );
        let mut ev_l_full = CountedEvaluator::new(64);
        let l_full =
            run_uncertainty_study_with_evaluator(&s_lhs, None, 0.0, &zero_clk, &mut ev_l_full)
                .unwrap();
        assert_eq!(l_full.status, "completed");
        assert_eq!(l_full.samples_completed, 8);
        assert!(l_full.standard_error.is_some());

        let mut ev_l_split = CountedEvaluator::new(64);
        let l1 = run_uncertainty_study_with_evaluator_resuming(
            &s_lhs,
            None,
            Some(3),
            0.0,
            &zero_clk,
            &mut ev_l_split,
        )
        .unwrap();
        assert_eq!(l1.status, "paused");
        assert_eq!(l1.samples_completed, 3);
        assert!(l1.standard_error.is_none());
        let l2 = run_uncertainty_study_with_evaluator_resuming(
            &s_lhs,
            l1.checkpoint.clone(),
            Some(3),
            0.0,
            &zero_clk,
            &mut ev_l_split,
        )
        .unwrap();
        assert_eq!(l2.status, "paused");
        assert_eq!(l2.samples_completed, 6);
        let l3 = run_uncertainty_study_with_evaluator_resuming(
            &s_lhs,
            l2.checkpoint.clone(),
            None,
            0.0,
            &zero_clk,
            &mut ev_l_split,
        )
        .unwrap();
        assert_eq!(l3.status, "completed");
        assert_eq!(l3.stop_reason, l_full.stop_reason);
        assert_eq!(l3.budget.evals_used, l_full.budget.evals_used);
        assert_eq!(ev_l_split.uq_calls, ev_l_full.uq_calls);
        assert_eq!(l3.sample_values.len(), l_full.sample_values.len());
        for (&a, &b) in l3.sample_values.iter().zip(&l_full.sample_values) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(l3.mean.to_bits(), l_full.mean.to_bits());
        assert_eq!(
            l3.standard_error.unwrap().to_bits(),
            l_full.standard_error.unwrap().to_bits()
        );
        assert_eq!(
            l3.compliance_prob.unwrap().to_bits(),
            l_full.compliance_prob.unwrap().to_bits()
        );

        // Expired wall clock on resumed LHS retains paid-for prefix without zeroing observations!
        let expired = || 100.0_f64;
        let mut ev_exp = CountedEvaluator::new(64);
        let l_exp = run_uncertainty_study_with_evaluator_resuming(
            &s_lhs,
            l1.checkpoint.clone(),
            None,
            0.0,
            &expired,
            &mut ev_exp,
        )
        .unwrap();
        assert_eq!(l_exp.status, "budget-exhausted");
        assert_eq!(l_exp.samples_completed, 3);
        assert_eq!(ev_exp.uq_calls, 0);

        // Tampered LHS native bytes refuse with integrity error and zero evals!
        let mut bad_lhs = l1.checkpoint.clone().unwrap();
        bad_lhs.native_uq_bytes.as_mut().unwrap()[12] ^= 0x55;
        let err_lhs = run_uncertainty_study_with_evaluator_resuming(
            &s_lhs,
            Some(bad_lhs),
            None,
            0.0,
            &zero_clk,
            &mut ev_exp,
        )
        .err()
        .expect("corrupted LHS native bytes must refuse");
        assert_eq!(err_lhs.code, "cli-assembly-study-resume-corrupt");
        assert_eq!(ev_exp.uq_calls, 0);

        // 3b. QMC (2 replicates x 4 spr = 8, split 3 + 3 + 2 across replicate boundary)
        let s_qmc = mk_uq(
            "(uncertainty :method qmc :probe \"slab_heat_rate\" :stat final :samples 8 :replicates 2 :propagate-cards false :requirement (requirement \"cap\" :probe \"slab_heat_rate\" :stat final :relation at-most :limit 3.35W))",
        );
        let mut ev_q_full = CountedEvaluator::new(64);
        let q_full =
            run_uncertainty_study_with_evaluator(&s_qmc, None, 0.0, &zero_clk, &mut ev_q_full)
                .unwrap();
        assert_eq!(q_full.status, "completed");

        let mut ev_q_split = CountedEvaluator::new(64);
        let q1 = run_uncertainty_study_with_evaluator_resuming(
            &s_qmc,
            None,
            Some(3),
            0.0,
            &zero_clk,
            &mut ev_q_split,
        )
        .unwrap();
        let q2 = run_uncertainty_study_with_evaluator_resuming(
            &s_qmc,
            q1.checkpoint,
            Some(3),
            0.0,
            &zero_clk,
            &mut ev_q_split,
        )
        .unwrap();
        let q3 = run_uncertainty_study_with_evaluator_resuming(
            &s_qmc,
            q2.checkpoint,
            None,
            0.0,
            &zero_clk,
            &mut ev_q_split,
        )
        .unwrap();
        assert_eq!(q3.status, "completed");
        assert_eq!(q3.stop_reason, q_full.stop_reason);
        assert_eq!(ev_q_split.uq_calls, ev_q_full.uq_calls);
        for (&a, &b) in q3.sample_values.iter().zip(&q_full.sample_values) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(
            q3.standard_error.unwrap().to_bits(),
            q_full.standard_error.unwrap().to_bits()
        );

        // 3c. AnytimePassProb (split 5 + 5 + rest vs uninterrupted)
        let s_any = mk_uq(
            "(uncertainty :method anytime-pass-prob :probe \"slab_heat_rate\" :stat final :samples 40 :alpha 0.05 :half-width 0.25 :propagate-cards false :requirement (requirement \"cap\" :probe \"slab_heat_rate\" :stat final :relation at-most :limit 3.35W))",
        );
        let mut ev_a_full = CountedEvaluator::new(64);
        let a_full =
            run_uncertainty_study_with_evaluator(&s_any, None, 0.0, &zero_clk, &mut ev_a_full)
                .unwrap();
        assert_eq!(a_full.status, "completed");

        let mut ev_a_split = CountedEvaluator::new(64);
        let a1 = run_uncertainty_study_with_evaluator_resuming(
            &s_any,
            None,
            Some(5),
            0.0,
            &zero_clk,
            &mut ev_a_split,
        )
        .unwrap();
        assert_eq!(a1.status, "paused");
        let a2 = run_uncertainty_study_with_evaluator_resuming(
            &s_any,
            a1.checkpoint,
            Some(5),
            0.0,
            &zero_clk,
            &mut ev_a_split,
        )
        .unwrap();
        let a_final = if a2.status == "completed" {
            a2
        } else {
            run_uncertainty_study_with_evaluator_resuming(
                &s_any,
                a2.checkpoint,
                None,
                0.0,
                &zero_clk,
                &mut ev_a_split,
            )
            .unwrap()
        };
        assert_eq!(a_final.status, "completed");
        assert_eq!(a_final.stop_reason, a_full.stop_reason);
        assert_eq!(ev_a_split.uq_calls, ev_a_full.uq_calls);
        assert_eq!(a_final.sample_values.len(), a_full.sample_values.len());
        for (&a, &b) in a_final.sample_values.iter().zip(&a_full.sample_values) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(a_final.anytime_cs, a_full.anytime_cs);

        // 3d. Atomic Tangent UQ explicitly refuses resume!
        let s_tan = admit_slab_study(
            &slab_src
                .replace(
                    "(capability (allow \"fs-system\") (allow \"fs-uq\"))",
                    "(capability (allow \"fs-system\") (allow \"fs-uq\") (allow \"fs-adjoint\"))",
                )
                .replace(":method anytime-pass-prob", ":method tangent")
                .replace(":propagate-cards true", ":propagate-cards false"),
            None,
        )
        .unwrap();
        let dummy_ckpt = UqCheckpoint {
            study_id: s_tan.study_id.to_hex(),
            method: "tangent".to_owned(),
            uq_dim: s_tan.uq_dim,
            samples_planned: 1,
            replicates: 1,
            samples_per_replicate: 1,
            samples_completed: 0,
            evals_used: 0,
            verification_evals: 0,
            failed_trial_evals: 0,
            unit: "W".to_owned(),
            max_energy_residual_j: None,
            sample_values: Vec::new(),
            native_uq_bytes: None,
        };
        let err_tan = run_uncertainty_study_with_evaluator_resuming(
            &s_tan,
            Some(dummy_ckpt),
            None,
            0.0,
            &zero_clk,
            &mut ev_exp,
        )
        .err()
        .expect("tangent UQ resume must refuse");
        assert_eq!(err_tan.code, "cli-assembly-study-resume-unsupported");
    }

    #[test]
    fn doe_sweep_is_deterministic_seed_sensitive_constraint_ranked_and_split_resume_exact() {
        let zero_clk = || 0.0_f64;
        let base_src = include_str!("../../../../examples/studies/srm1453_slab_adjoint.fsim");

        // 1. Capability refusal without (allow "fs-uq").
        let no_uq_src = base_src
            .replace("(allow \"fs-adjoint\")", "(allow \"fs-dfo\")")
            .replace(":method adjoint", ":method doe")
            .replace(":max-iters 15", ":max-iters 6");
        let err_cap = admit_slab_study(&no_uq_src, None)
            .err()
            .expect("DOE without fs-uq must refuse");
        assert_eq!(err_cap.code, "cli-assembly-study-capability");

        // 2. Deterministic DOE sweep with constraint filtering + exact split-vs-uninterrupted parity.
        let make_doe_src = |seed: &str, max_iters: usize| {
            base_src
                .replace("0x111202", seed)
                .replace("(allow \"fs-adjoint\")", "(allow \"fs-uq\")")
                .replace(
                    "(objective :probe \"slab_heat_rate\" :stat final :sense target :target 3.16W)",
                    "(objective :probe \"slab_heat_rate\" :stat final :sense minimize)\n  (constraint \"min_heat\" :probe \"slab_heat_rate\" :stat final :relation at-least :limit 0.000268W)",
                )
                .replace(":method adjoint", ":method doe")
                .replace(":max-iters 15", &format!(":max-iters {max_iters}"))
        };
        let study = admit_slab_study(&make_doe_src("0xA11CE", 6), None).unwrap();
        let mut ev_full = CountedEvaluator::new(64);
        let full =
            run_design_study_with_evaluator(&study, None, None, 0.0, &zero_clk, &mut ev_full)
                .unwrap();
        assert_eq!(full.status, "completed");
        assert_eq!(full.stop_reason, "doe-sweep-complete");
        assert_eq!(full.checkpoint.solver_used, "fs-uq-lhs-doe");
        assert_eq!(full.checkpoint.completed_iters, 6);
        assert_eq!(full.checkpoint.iterates.len(), 6);
        let best = full.checkpoint.best_point.as_ref().expect("best DOE point");
        assert!(best.feasible, "DOE must rank feasible design ahead of infeasible");
        let min_infeasible = full
            .checkpoint
            .iterates
            .iter()
            .filter(|it| !it.feasible)
            .map(|it| it.scalar_objective)
            .reduce(f64::min)
            .expect("LHS sweep must visit at least one infeasible point to prove constraint filtering");
        assert!(
            best.scalar_objective > min_infeasible,
            "feasible incumbent ({}) must beat lower-objective infeasible point ({min_infeasible}) on feasibility",
            best.scalar_objective
        );
        for it in &full.checkpoint.iterates {
            if it.feasible {
                assert!(best.scalar_objective <= it.scalar_objective + 1e-12);
            }
        }

        // Split 2 + 2 + remaining must match uninterrupted bit-for-bit!
        let mut ev_split = CountedEvaluator::new(64);
        let p1 =
            run_design_study_with_evaluator(&study, None, Some(2), 0.0, &zero_clk, &mut ev_split)
                .unwrap();
        assert_eq!(p1.status, "paused");
        assert_eq!(p1.checkpoint.completed_iters, 2);
        let p2 = run_design_study_with_evaluator(
            &study,
            Some(p1.checkpoint),
            Some(2),
            0.0,
            &zero_clk,
            &mut ev_split,
        )
        .unwrap();
        assert_eq!(p2.status, "paused");
        assert_eq!(p2.checkpoint.completed_iters, 4);
        let p3 = run_design_study_with_evaluator(
            &study,
            Some(p2.checkpoint),
            None,
            0.0,
            &zero_clk,
            &mut ev_split,
        )
        .unwrap();
        assert_eq!(p3.status, "completed");
        assert_eq!(p3.checkpoint.evals_used, full.checkpoint.evals_used);
        assert_eq!(p3.checkpoint.iterates.len(), full.checkpoint.iterates.len());
        for (a, b) in p3.checkpoint.iterates.iter().zip(&full.checkpoint.iterates) {
            assert_eq!(a.x[0].to_bits(), b.x[0].to_bits());
            assert_eq!(a.raw_objective_qoi.to_bits(), b.raw_objective_qoi.to_bits());
        }

        // Distinct seed produces a distinct LHS sample sequence.
        let study_other = admit_slab_study(&make_doe_src("0xB0B0", 6), None).unwrap();
        let mut ev_other = CountedEvaluator::new(64);
        let other = run_design_study_with_evaluator(
            &study_other,
            None,
            None,
            0.0,
            &zero_clk,
            &mut ev_other,
        )
        .unwrap();
        assert_ne!(
            other.checkpoint.iterates[0].x[0].to_bits(),
            full.checkpoint.iterates[0].x[0].to_bits(),
            "different seeds must generate distinct DOE schedules"
        );

        // Boundary case: max-iters = 1 evaluates the exact box midpoint.
        let study_one = admit_slab_study(&make_doe_src("0xA11CE", 1), None).unwrap();
        let mut ev_one = CountedEvaluator::new(16);
        let one =
            run_design_study_with_evaluator(&study_one, None, None, 0.0, &zero_clk, &mut ev_one)
                .unwrap();
        assert_eq!(one.status, "completed");
        assert_eq!(one.checkpoint.completed_iters, 1);
        let expected_mid = 0.5 * (0.01286 + 0.01388);
        assert!((one.checkpoint.iterates[0].x[0] - expected_mid).abs() < 1e-12);
    }
}
