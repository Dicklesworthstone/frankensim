//! Design optimization (verified discrete adjoint + projected augmented
//! Lagrangian; `fs-dfo` `NelderMeadState` fallback) and uncertainty propagation
//! (`fs-uq` LHS / QMC / anytime-valid stopping / tangent) engines (`3gc12.11.12`).

use std::collections::BTreeMap;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_dfo::neldermead::state::{
    NelderMeadConfig, NelderMeadRunError, NelderMeadState, NelderMeadStop,
};
use fs_evidence::uncertainty::RequirementRelation;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_uq::anytime::{AnytimeEstimate, estimate_probability_anytime};
use fs_uq::{
    CorrelationModel, LhsExecution, LhsPlan, ParameterUncertainty, PropagationMethod, QmcConfig,
    QmcExecution, UqPlan, UqStatus,
};

use super::adjoint::{
    VerifiedGradientRecord, compute_and_verify_objective_adjoint, compute_probe_adjoint_gradient,
    evaluate_objective_adjoint_gradient,
};
use super::eval::{
    CardUncertaintyParam, DesignEvalPoint, discover_card_uncertainties, evaluate_design_point,
    evaluate_optimum_verdict_table, evaluate_uq_sample,
};
use super::spec::{AdmittedStudy, Failure, OptimizerMethod, Result, UqMethod};
use crate::assembly_run::budget::EvaluatedQoiBudget;

/// One retained design optimization iterate.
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
    pub(super) step_norm: f64,
    pub(super) energy_residual_j: Option<f64>,
}

/// Resumable state retained across `--budget <N>` / `--resume` invocations.
#[derive(Debug, Clone)]
pub(super) struct DesignCheckpoint {
    pub(super) solver_used: String,
    pub(super) adjoint_refusal_reason: Option<String>,
    pub(super) gradient_verification: Option<VerifiedGradientRecord>,
    pub(super) x_cur: Vec<f64>,
    pub(super) discrete_cur: Vec<usize>,
    pub(super) multipliers: Vec<f64>,
    pub(super) rho: f64,
    pub(super) completed_iters: usize,
    pub(super) evals_used: usize,
    pub(super) iterates: Vec<DesignIterate>,
    pub(super) best_point: Option<DesignEvalPoint>,
}

/// Complete output of one design study invocation (completed or paused).
pub(super) struct DesignRunOutcome {
    pub(super) status: &'static str,
    pub(super) stop_reason: String,
    pub(super) checkpoint: DesignCheckpoint,
    pub(super) optimum_budget: Option<(EvaluatedQoiBudget, String)>,
}

/// Complete output of one uncertainty study invocation.
#[derive(Debug, Clone)]
pub(super) struct UqRunOutcome {
    pub(super) status: &'static str,
    pub(super) method: String,
    pub(super) probe: String,
    pub(super) stat: String,
    pub(super) unit: String,
    pub(super) parameters: Vec<(String, f64, f64, String)>,
    pub(super) samples_completed: usize,
    pub(super) samples_planned: usize,
    pub(super) mean: f64,
    pub(super) std_dev: f64,
    pub(super) standard_error: Option<f64>,
    pub(super) min: f64,
    pub(super) max: f64,
    pub(super) q05: f64,
    pub(super) q50: f64,
    pub(super) q95: f64,
    pub(super) compliance_prob: Option<f64>,
    pub(super) anytime_cs: Option<AnytimeEstimate>,
    pub(super) tangent_verification: Option<VerifiedGradientRecord>,
    pub(super) sample_values: Vec<f64>,
    pub(super) max_energy_residual_j: Option<f64>,
}

/// Execute or resume a design study over an admitted assembly.
#[allow(clippy::too_many_lines)]
pub(super) fn run_design_study(
    study: &AdmittedStudy,
    resume_from: Option<DesignCheckpoint>,
    step_limit_this_invocation: Option<usize>,
    consumed_wall_s: f64,
    wall_elapsed_fn: &dyn Fn() -> f64,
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

    // Initialize or restore checkpoint state.
    let mut ckpt = if let Some(prev) = resume_from {
        prev
    } else {
        let (solver_used, adjoint_refusal_reason, gradient_verification) =
            select_design_solver(study, &x_init, &d_init)?;
        DesignCheckpoint {
            solver_used,
            adjoint_refusal_reason,
            gradient_verification,
            x_cur: x_init,
            discrete_cur: d_init,
            multipliers: vec![0.0_f64; m],
            rho: 0.0,
            completed_iters: 0,
            evals_used: 0,
            iterates: Vec::new(),
            best_point: None,
        }
    };

    let (status, stop_reason) = if ckpt.solver_used == "adjoint-projected-al" {
        run_adjoint_projected_al(
            study,
            &lo,
            &hi,
            &mut ckpt,
            step_limit_this_invocation,
            consumed_wall_s,
            wall_elapsed_fn,
        )?
    } else if n == 0 {
        run_discrete_only_sweep(
            study,
            &mut ckpt,
            step_limit_this_invocation,
            consumed_wall_s,
            wall_elapsed_fn,
        )?
    } else {
        run_dfo_nelder_mead(
            study,
            &lo,
            &hi,
            &mut ckpt,
            step_limit_this_invocation,
            consumed_wall_s,
            wall_elapsed_fn,
        )?
    };

    // On completion, evaluate the full 8-term QoI verdict table at the optimum.
    let optimum_budget = if status == "completed"
        && let Some(best) = &ckpt.best_point
    {
        let (_, opt_asm, opt_eval) = evaluate_design_point(study, &best.x, &best.discrete)?;
        let wall_now = consumed_wall_s + wall_elapsed_fn();
        evaluate_optimum_verdict_table(&opt_asm, study.spec.analysis, &opt_eval, wall_now)?
    } else {
        None
    };

    Ok(DesignRunOutcome {
        status,
        stop_reason,
        checkpoint: ckpt,
        optimum_budget,
    })
}

fn select_design_solver(
    study: &AdmittedStudy,
    x0: &[f64],
    d0: &[usize],
) -> Result<(String, Option<String>, Option<VerifiedGradientRecord>)> {
    if study.spec.optimizer.method == OptimizerMethod::Dfo {
        return Ok((
            "fs-dfo-nelder-mead".to_owned(),
            Some("derivative-free optimizer explicitly requested via `:method dfo`".to_owned()),
            None,
        ));
    }
    let obj_check = compute_and_verify_objective_adjoint(study, x0, d0);
    // Also verify all constraints are differentiable by adjoint when present.
    let mut refusal = obj_check.refusal_reason.clone();
    if refusal.is_none() {
        for c in &study.spec.constraints {
            if let Err(reason) = compute_probe_adjoint_gradient(study, x0, d0, &c.probe, c.stat) {
                refusal = Some(format!("constraint `{}`: {reason}", c.name));
                break;
            }
        }
    }
    if refusal.is_none() && obj_check.verified.as_ref().is_some_and(|v| v.pass) {
        return Ok(("adjoint-projected-al".to_owned(), None, obj_check.verified));
    }
    let reason = refusal.unwrap_or_else(|| "adjoint gradient verification did not pass".to_owned());
    if study.spec.optimizer.method == OptimizerMethod::Adjoint {
        let code = if obj_check.verified.is_some() {
            "cli-assembly-study-gradient-verification-failed"
        } else {
            "cli-assembly-study-adjoint-unavailable"
        };
        return Err(Failure::refused(code, reason));
    }
    Ok((
        "fs-dfo-nelder-mead".to_owned(),
        Some(reason),
        obj_check.verified,
    ))
}

#[allow(clippy::too_many_lines)]
fn run_adjoint_projected_al(
    study: &AdmittedStudy,
    lo: &[f64],
    hi: &[f64],
    ckpt: &mut DesignCheckpoint,
    iter_limit_this_invocation: Option<usize>,
    consumed_wall_s: f64,
    wall_elapsed_fn: &dyn Fn() -> f64,
) -> Result<(&'static str, String)> {
    let n = lo.len();
    let max_iters = study.spec.optimizer.max_iters;
    let max_evals = study.spec.max_evals;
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

    // Evaluate current point if this is iteration 0.
    let (mut cur_pt, _, _) = evaluate_design_point(study, &x, &discrete)?;
    ckpt.evals_used += 1;
    update_best(&mut ckpt.best_point, &cur_pt);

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
    let mut outer_updates = 0usize;
    let mut prev_x: Option<Vec<f64>> = None;
    let mut prev_grad: Option<Vec<f64>> = None;
    let mut prev_outer_viol = cur_pt.max_violation;

    loop {
        if consumed_wall_s + wall_elapsed_fn() >= study.spec.wall_budget_s {
            sync_ckpt(ckpt, &x, &lambda, rho);
            return Ok(("budget-exhausted", "wall-time budget exhausted".to_owned()));
        }

        // Compute exact adjoint gradient of the augmented Lagrangian:
        // L_rho(x, lambda) = J(x) + sum_i (1/(2*rho)) * (max(0, lambda_i + rho*g_i(x))^2 - lambda_i^2)
        let mut grad = evaluate_objective_adjoint_gradient(study, &x, &discrete)?;
        for (ci, c) in study.spec.constraints.iter().enumerate() {
            let g_val = cur_pt.constraint_violations[ci];
            let active = lambda[ci] + rho * g_val;
            if active > 0.0 {
                let (_, dq_dx) =
                    compute_probe_adjoint_gradient(study, &x, &discrete, &c.probe, c.stat)
                        .map_err(|e| Failure::refused("cli-assembly-study-adjoint", e))?;
                let sign = match c.relation {
                    RequirementRelation::AtMost => 1.0,
                    RequirementRelation::AtLeast => -1.0,
                };
                for j in 0..n {
                    grad[j] += active * sign * dq_dx[j];
                }
            }
        }

        // Scaled projected KKT stationarity residual: ||(x - P(x - s^2 * g)) / s||_inf.
        let kkt_res = projected_kkt_residual(&x, &grad, lo, hi, &scale);

        // Record iterate 0 once if starting fresh.
        if ckpt.iterates.is_empty() {
            ckpt.iterates.push(DesignIterate {
                iter: 0,
                evals_used: ckpt.evals_used,
                x: x.clone(),
                discrete: discrete.clone(),
                raw_objective_qoi: cur_pt.raw_objective_qoi,
                scalar_objective: cur_pt.scalar_objective,
                max_violation: cur_pt.max_violation,
                feasible: cur_pt.feasible,
                kkt_residual: Some(kkt_res),
                step_norm: 0.0,
                energy_residual_j: cur_pt.energy_residual_j,
            });
        }

        if kkt_res <= kkt_tol && cur_pt.max_violation <= kkt_tol {
            sync_ckpt(ckpt, &x, &lambda, rho);
            return Ok(("completed", "kkt-converged".to_owned()));
        }
        // Outer Augmented Lagrangian multiplier update once the current inner
        // subproblem is solved (or stationary for the current (lambda, rho)).
        let inner_tol = if cur_pt.max_violation > kkt_tol {
            (0.05 * cur_pt.max_violation).max(kkt_tol)
        } else {
            kkt_tol
        };
        if !study.spec.constraints.is_empty() && kkt_res <= inner_tol && outer_updates < max_iters {
            let mut changed = false;
            for (ci, l) in lambda.iter_mut().enumerate() {
                let next_l = (*l + rho * cur_pt.constraint_violations[ci]).max(0.0);
                if (next_l - *l).abs() > 1.0e-14 {
                    changed = true;
                }
                *l = next_l;
            }
            if cur_pt.max_violation > 0.25 * prev_outer_viol.max(kkt_tol) && rho < 1.0e8 {
                rho *= 4.0;
                changed = true;
            }
            prev_outer_viol = cur_pt.max_violation;
            if changed {
                outer_updates += 1;
                prev_x = None;
                prev_grad = None;
                continue;
            }
        }
        if ckpt.completed_iters >= max_iters {
            sync_ckpt(ckpt, &x, &lambda, rho);
            return Ok(("completed", "max-iters".to_owned()));
        }
        if ckpt.evals_used >= max_evals {
            sync_ckpt(ckpt, &x, &lambda, rho);
            return Ok(("completed", "max-evals".to_owned()));
        }
        if let Some(lim) = iter_limit_this_invocation
            && iters_done_now >= lim
        {
            sync_ckpt(ckpt, &x, &lambda, rho);
            return Ok(("paused", "iteration-limit-this-invocation".to_owned()));
        }

        // Barzilai-Borwein initial step (scaled coordinates), falling back to normalized Cauchy step.
        let mut alpha = if let (Some(px), Some(pg)) = (&prev_x, &prev_grad) {
            let mut ss = 0.0_f64;
            let mut sy = 0.0_f64;
            for j in 0..n {
                let sj = (x[j] - px[j]) / scale[j];
                let yj = (grad[j] - pg[j]) * scale[j];
                ss += sj * sj;
                sy += sj * yj;
            }
            if sy > 1.0e-18 && ss > 0.0 {
                (ss / sy).clamp(1.0e-6, 1.0e4)
            } else {
                initial_step_scale(&grad, &scale)
            }
        } else {
            initial_step_scale(&grad, &scale)
        };

        let cur_al = aug_lagrangian(&cur_pt, &lambda, rho);
        let mut accepted: Option<(Vec<f64>, DesignEvalPoint, f64)> = None;
        for _ in 0..24 {
            if ckpt.evals_used >= max_evals {
                break;
            }
            let cand: Vec<f64> = (0..n)
                .map(|j| (x[j] - alpha * scale[j] * scale[j] * grad[j]).clamp(lo[j], hi[j]))
                .collect();
            let dir_dot: f64 = (0..n).map(|j| grad[j] * (cand[j] - x[j])).sum();
            let step_n = (0..n)
                .map(|j| ((cand[j] - x[j]) / scale[j]).abs())
                .fold(0.0_f64, f64::max);
            if step_n <= 1.0e-14 {
                break;
            }
            let (cand_pt, _, _) = evaluate_design_point(study, &cand, &discrete)?;
            ckpt.evals_used += 1;
            update_best(&mut ckpt.best_point, &cand_pt);
            let cand_al = aug_lagrangian(&cand_pt, &lambda, rho);
            if cand_al <= cur_al + 1.0e-4 * dir_dot {
                accepted = Some((cand, cand_pt, step_n));
                break;
            }
            alpha *= 0.4;
        }

        let Some((next_x, next_pt, step_n)) = accepted else {
            if ckpt.evals_used >= max_evals {
                sync_ckpt(ckpt, &x, &lambda, rho);
                return Ok(("completed", "max-evals".to_owned()));
            }
            // Multiplier update if constraints are still violated, else stop.
            if cur_pt.max_violation > kkt_tol && rho < 1.0e8 {
                for (ci, l) in lambda.iter_mut().enumerate() {
                    *l = (*l + rho * cur_pt.constraint_violations[ci]).max(0.0);
                }
                rho *= 4.0;
                prev_x = None;
                prev_grad = None;
                ckpt.completed_iters += 1;
                iters_done_now += 1;
                continue;
            }
            sync_ckpt(ckpt, &x, &lambda, rho);
            return Ok(("completed", "step-small".to_owned()));
        };

        prev_x = Some(x);
        prev_grad = Some(grad);
        x = next_x;
        cur_pt = next_pt;
        ckpt.completed_iters += 1;
        iters_done_now += 1;

        // Recompute projected KKT at the newly accepted iterate for honest reporting.
        let mut next_grad = evaluate_objective_adjoint_gradient(study, &x, &discrete)?;
        for (ci, c) in study.spec.constraints.iter().enumerate() {
            let active = lambda[ci] + rho * cur_pt.constraint_violations[ci];
            if active > 0.0 {
                let (_, dq_dx) =
                    compute_probe_adjoint_gradient(study, &x, &discrete, &c.probe, c.stat)
                        .map_err(|e| Failure::refused("cli-assembly-study-adjoint", e))?;
                let sign = match c.relation {
                    RequirementRelation::AtMost => 1.0,
                    RequirementRelation::AtLeast => -1.0,
                };
                for j in 0..n {
                    next_grad[j] += active * sign * dq_dx[j];
                }
            }
        }
        let next_kkt = projected_kkt_residual(&x, &next_grad, lo, hi, &scale);

        ckpt.iterates.push(DesignIterate {
            iter: ckpt.completed_iters,
            evals_used: ckpt.evals_used,
            x: x.clone(),
            discrete: discrete.clone(),
            raw_objective_qoi: cur_pt.raw_objective_qoi,
            scalar_objective: cur_pt.scalar_objective,
            max_violation: cur_pt.max_violation,
            feasible: cur_pt.feasible,
            kkt_residual: Some(next_kkt),
            step_norm: step_n,
            energy_residual_j: cur_pt.energy_residual_j,
        });
    }
}

fn sync_ckpt(ckpt: &mut DesignCheckpoint, x: &[f64], lambda: &[f64], rho: f64) {
    ckpt.x_cur = x.to_vec();
    ckpt.multipliers = lambda.to_vec();
    ckpt.rho = rho;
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

fn update_best(best: &mut Option<DesignEvalPoint>, cand: &DesignEvalPoint) {
    let replace = match best {
        None => true,
        Some(cur) => match (cand.feasible, cur.feasible) {
            (true, false) => true,
            (false, true) => false,
            (true, true) => cand.scalar_objective < cur.scalar_objective,
            (false, false) => {
                cand.max_violation < cur.max_violation
                    || (cand.max_violation <= cur.max_violation + 1.0e-12
                        && cand.scalar_objective < cur.scalar_objective)
            }
        },
    };
    if replace {
        *best = Some(cand.clone());
    }
}

fn enumerate_discrete_combos(study: &AdmittedStudy) -> Vec<Vec<usize>> {
    if study.spec.discrete_vars.is_empty() {
        return vec![Vec::new()];
    }
    let mut combos = vec![Vec::new()];
    for dv in &study.spec.discrete_vars {
        let mut next = Vec::new();
        for base in &combos {
            for idx in 0..dv.option_paths.len() {
                let mut row = base.clone();
                row.push(idx);
                next.push(row);
            }
        }
        combos = next;
    }
    combos
}

fn run_discrete_only_sweep(
    study: &AdmittedStudy,
    ckpt: &mut DesignCheckpoint,
    limit_this_invocation: Option<usize>,
    consumed_wall_s: f64,
    wall_elapsed_fn: &dyn Fn() -> f64,
) -> Result<(&'static str, String)> {
    let combos = enumerate_discrete_combos(study);
    let mut ran_now = 0usize;
    while ckpt.completed_iters < combos.len() {
        if consumed_wall_s + wall_elapsed_fn() >= study.spec.wall_budget_s {
            return Ok(("budget-exhausted", "wall-time budget exhausted".to_owned()));
        }
        if ckpt.evals_used >= study.spec.max_evals {
            return Ok(("completed", "max-evals".to_owned()));
        }
        if let Some(lim) = limit_this_invocation
            && ran_now >= lim
        {
            return Ok(("paused", "iteration-limit-this-invocation".to_owned()));
        }
        let disc = &combos[ckpt.completed_iters];
        let (pt, _, _) = evaluate_design_point(study, &[], disc)?;
        ckpt.evals_used += 1;
        ckpt.completed_iters += 1;
        ran_now += 1;
        update_best(&mut ckpt.best_point, &pt);
        ckpt.iterates.push(DesignIterate {
            iter: ckpt.completed_iters,
            evals_used: ckpt.evals_used,
            x: Vec::new(),
            discrete: disc.clone(),
            raw_objective_qoi: pt.raw_objective_qoi,
            scalar_objective: pt.scalar_objective,
            max_violation: pt.max_violation,
            feasible: pt.feasible,
            kkt_residual: None,
            step_norm: 0.0,
            energy_residual_j: pt.energy_residual_j,
        });
    }
    Ok(("completed", "discrete-enumeration-complete".to_owned()))
}

#[allow(clippy::too_many_lines)]
fn run_dfo_nelder_mead(
    study: &AdmittedStudy,
    lo: &[f64],
    hi: &[f64],
    ckpt: &mut DesignCheckpoint,
    eval_limit_this_invocation: Option<usize>,
    consumed_wall_s: f64,
    wall_elapsed_fn: &dyn Fn() -> f64,
) -> Result<(&'static str, String)> {
    let combos = enumerate_discrete_combos(study);
    let n = lo.len();
    let remaining_total = study.spec.max_evals.saturating_sub(ckpt.evals_used);
    if remaining_total == 0 {
        return Ok(("completed", "max-evals".to_owned()));
    }
    let this_budget = eval_limit_this_invocation
        .map_or(remaining_total, |l| l.min(remaining_total))
        .max(1);
    let per_combo = (this_budget / combos.len().max(1)).max(1);
    let bounds: Vec<[f64; 2]> = lo.iter().zip(hi).map(|(&a, &b)| [a, b]).collect();
    let x_tol = study.spec.optimizer.kkt_tol.max(1.0e-9);
    let mut last_stop = "dfo-complete";
    let mut evals_this_call = 0usize;

    for disc in &combos {
        if evals_this_call >= this_budget || ckpt.evals_used >= study.spec.max_evals {
            break;
        }
        if consumed_wall_s + wall_elapsed_fn() >= study.spec.wall_budget_s {
            return Ok(("budget-exhausted", "wall-time budget exhausted".to_owned()));
        }
        let x0 = ckpt.x_cur.clone();
        let steps: Vec<f64> = (0..n)
            .map(|j| {
                let span = (hi[j] - lo[j]).abs();
                let mut h = 0.15 * span;
                if x0[j] + h > hi[j] {
                    h = -h;
                }
                if ((x0[j] + h).clamp(lo[j], hi[j]) - x0[j]).abs() <= 1.0e-15 {
                    h = 0.25 * (lo[j] - x0[j]);
                }
                h
            })
            .collect();
        let allowance = per_combo.min(this_budget - evals_this_call);
        let cfg = NelderMeadConfig {
            max_evaluations: allowance,
            max_simplex_entries: (n + 1) * n + 16,
            target: None,
            x_tolerance: x_tol,
            f_tolerance: x_tol,
            bounds: Some(bounds.clone()),
        };
        let mut nm = NelderMeadState::new(&x0, &steps, cfg)
            .map_err(|e| Failure::refused("cli-assembly-study-dfo", e.to_string()))?;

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
                if consumed_wall_s + wall_elapsed_fn() >= study.spec.wall_budget_s {
                    return Err("wall-time budget exhausted".to_owned());
                }
                let (pt, _, _) = evaluate_design_point(study, cand, disc).map_err(|e| e.message)?;
                ckpt.evals_used += 1;
                evals_this_call += 1;
                ckpt.completed_iters += 1;
                let prev_best_x = ckpt.best_point.as_ref().map(|b| b.x.clone());
                update_best(&mut ckpt.best_point, &pt);
                let step_n = prev_best_x.map_or(0.0, |bx| {
                    bx.iter()
                        .zip(&pt.x)
                        .map(|(&a, &b)| (a - b).abs())
                        .fold(0.0_f64, f64::max)
                });
                ckpt.iterates.push(DesignIterate {
                    iter: ckpt.completed_iters,
                    evals_used: ckpt.evals_used,
                    x: pt.x.clone(),
                    discrete: disc.clone(),
                    raw_objective_qoi: pt.raw_objective_qoi,
                    scalar_objective: pt.scalar_objective,
                    max_violation: pt.max_violation,
                    feasible: pt.feasible,
                    kkt_residual: None,
                    step_norm: step_n,
                    energy_residual_j: pt.energy_residual_j,
                });
                // Penalize constraint violations cleanly while tracking strictly feasible best.
                let merit = pt.scalar_objective + 1.0e4 * pt.max_violation * pt.max_violation;
                Ok(merit)
            })
        });
        match res {
            Ok(rep) => {
                if let Some(best_nm) = rep.best {
                    ckpt.x_cur = best_nm.coordinates;
                    ckpt.discrete_cur.clone_from(disc);
                }
                last_stop = match rep.stop {
                    NelderMeadStop::TargetReached => "dfo-target-reached",
                    NelderMeadStop::SimplexSmall => "dfo-simplex-small",
                    NelderMeadStop::EvaluationLimit => "dfo-evaluation-limit",
                    NelderMeadStop::Paused => "dfo-paused",
                };
            }
            Err(NelderMeadRunError::Evaluation(msg)) if msg.contains("wall-time budget") => {
                return Ok(("budget-exhausted", msg));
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
    if eval_limit_this_invocation.is_some()
        && ckpt.evals_used < study.spec.max_evals
        && last_stop != "dfo-simplex-small"
    {
        return Ok(("paused", "evaluation-limit-this-invocation".to_owned()));
    }
    Ok(("completed", last_stop.to_owned()))
}

/// Execute an uncertainty propagation study over an admitted assembly via `fs-uq`.
#[allow(clippy::too_many_lines)]
pub(super) fn run_uncertainty_study(
    study: &AdmittedStudy,
    consumed_wall_s: f64,
    wall_elapsed_fn: &dyn Fn() -> f64,
) -> Result<UqRunOutcome> {
    let uq = study.spec.uncertainty.as_ref().ok_or_else(|| {
        Failure::refused(
            "cli-assembly-study-uq",
            "uncertainty study missing `(uncertainty ...)`",
        )
    })?;
    let card_params: Vec<CardUncertaintyParam> = if uq.propagate_cards {
        discover_card_uncertainties(study)?
    } else {
        Vec::new()
    };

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
    for cp in &card_params {
        let lo = cp.nominal - cp.half_width;
        let hi = cp.nominal + cp.half_width;
        uq_params.push(ParameterUncertainty::uniform(&cp.name, lo, hi, &cp.unit));
        param_meta.push((cp.name.clone(), lo, hi, cp.unit.clone()));
    }
    if uq_params.is_empty() {
        return Err(Failure::refused(
            "cli-assembly-study-uq",
            "uncertainty study found zero uncertain variables or uncertain material-card claims",
        ));
    }

    let n_cont = study.spec.continuous_vars.len();
    let eval_joint = |coords: &[f64]| -> Result<(f64, String, Option<f64>)> {
        let x_cont = &coords[..n_cont];
        let mut edits = BTreeMap::new();
        for (idx, cp) in card_params.iter().enumerate() {
            let draw_val = coords[n_cont + idx];
            edits.insert((cp.card_hash, cp.claim_id), draw_val - cp.nominal);
        }
        evaluate_uq_sample(study, x_cont, &edits, &uq.probe, uq.stat)
    };

    let mut sample_values: Vec<f64> = Vec::new();
    let mut unit_out = if uq.resolved_unit.is_empty() {
        "SI".to_owned()
    } else {
        uq.resolved_unit.clone()
    };
    let mut max_res: Option<f64> = None;
    let mut record_sample = |v: f64, u: String, r: Option<f64>| {
        sample_values.push(v);
        unit_out = u;
        if let Some(d) = r {
            max_res = Some(max_res.map_or(d.abs(), |prev| prev.max(d.abs())));
        }
    };

    let compliance_threshold = uq.requirement.as_ref().map(|r| r.limit.value);
    let passes_req = |val: f64| -> Option<bool> {
        uq.requirement.as_ref().map(|r| match r.relation {
            RequirementRelation::AtMost => val <= r.limit.value,
            RequirementRelation::AtLeast => val >= r.limit.value,
        })
    };

    match uq.method {
        UqMethod::Lhs => {
            let reps = uq.replicates.clamp(2, 256);
            let spr = (uq.samples / reps).max(2);
            let plan = LhsPlan {
                target_qoi: uq.probe.clone(),
                compliance_threshold,
                parameters: uq_params,
                correlation: CorrelationModel::Independent,
                replicates: reps,
                samples_per_replicate: spr,
                seed: study.spec.seed,
            };
            let mut exec = LhsExecution::new(&plan)
                .map_err(|e| Failure::refused("cli-assembly-study-uq", e))?;
            let total = reps * spr;
            let rep = exec.advance(
                total,
                || consumed_wall_s + wall_elapsed_fn() >= study.spec.wall_budget_s,
                |coords| -> std::result::Result<f64, String> {
                    let (v, u, r) = eval_joint(coords).map_err(|e| e.message)?;
                    record_sample(v, u, r);
                    Ok(v)
                },
            );
            if rep.status == UqStatus::Refused {
                return Err(Failure::refused(
                    "cli-assembly-study-uq",
                    rep.rejection_reason
                        .unwrap_or_else(|| "LHS propagation refused".to_owned()),
                ));
            }
            let (mean, std_dev, min, max, q05, q50, q95) = summarize_samples(&sample_values);
            let se = rep.estimate.and_then(|e| e.standard_error);
            let comp = compute_empirical_pass_prob(&sample_values, passes_req);
            Ok(UqRunOutcome {
                status: if rep.status == UqStatus::Complete {
                    "completed"
                } else {
                    "budget-exhausted"
                },
                method: uq.method.as_str().to_owned(),
                probe: uq.probe.clone(),
                stat: uq.stat.as_str().to_owned(),
                unit: unit_out,
                parameters: param_meta,
                samples_completed: sample_values.len(),
                samples_planned: total,
                mean,
                std_dev,
                standard_error: se,
                min,
                max,
                q05,
                q50,
                q95,
                compliance_prob: comp,
                anytime_cs: None,
                tangent_verification: None,
                sample_values,
                max_energy_residual_j: max_res,
            })
        }
        UqMethod::Qmc => {
            let reps = uq.replicates.clamp(2, 256);
            let raw_spr = (uq.samples / reps).max(2);
            let spr = raw_spr.next_power_of_two();
            let total = reps * spr;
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
            let mut exec = QmcExecution::new(&plan, cfg)
                .map_err(|e| Failure::refused("cli-assembly-study-uq", e))?;
            let rep = exec.advance(
                total,
                || consumed_wall_s + wall_elapsed_fn() >= study.spec.wall_budget_s,
                |coords| -> std::result::Result<f64, String> {
                    let (v, u, r) = eval_joint(coords).map_err(|e| e.message)?;
                    record_sample(v, u, r);
                    Ok(v)
                },
            );
            if rep.status == UqStatus::Refused {
                return Err(Failure::refused(
                    "cli-assembly-study-uq",
                    rep.rejection_reason
                        .unwrap_or_else(|| "QMC propagation refused".to_owned()),
                ));
            }
            let (mean, std_dev, min, max, q05, q50, q95) = summarize_samples(&sample_values);
            let se = rep.estimate.and_then(|e| e.standard_error);
            let comp = compute_empirical_pass_prob(&sample_values, passes_req);
            Ok(UqRunOutcome {
                status: if rep.status == UqStatus::Complete {
                    "completed"
                } else {
                    "budget-exhausted"
                },
                method: uq.method.as_str().to_owned(),
                probe: uq.probe.clone(),
                stat: uq.stat.as_str().to_owned(),
                unit: unit_out,
                parameters: param_meta,
                samples_completed: sample_values.len(),
                samples_planned: total,
                mean,
                std_dev,
                standard_error: se,
                min,
                max,
                q05,
                q50,
                q95,
                compliance_prob: comp,
                anytime_cs: None,
                tangent_verification: None,
                sample_values,
                max_energy_residual_j: max_res,
            })
        }
        UqMethod::AnytimePassProb => {
            let req = uq.requirement.as_ref().expect("validated requirement");
            let mut first_err: Option<Failure> = None;
            let dim = param_meta.len();
            let seed = study.spec.seed;
            let max_n = uq.samples as u64;
            let est = estimate_probability_anytime(
                |draw_idx: u64| -> f64 {
                    if first_err.is_some() {
                        return 0.0;
                    }
                    let mut coords = Vec::with_capacity(dim);
                    for (j, &(_, lo, hi, _)) in param_meta.iter().enumerate() {
                        let u01 = keyed_uniform01(seed, draw_idx, j as u64);
                        coords.push(lo + u01 * (hi - lo));
                    }
                    match eval_joint(&coords) {
                        Ok((v, u, r)) => {
                            record_sample(v, u, r);
                            let pass = match req.relation {
                                RequirementRelation::AtMost => v <= req.limit.value,
                                RequirementRelation::AtLeast => v >= req.limit.value,
                            };
                            if pass { 1.0 } else { 0.0 }
                        }
                        Err(e) => {
                            first_err = Some(e);
                            0.0
                        }
                    }
                },
                uq.alpha,
                uq.half_width,
                max_n,
            );
            if let Some(err) = first_err {
                return Err(err);
            }
            let (mean, std_dev, min, max, q05, q50, q95) = summarize_samples(&sample_values);
            Ok(UqRunOutcome {
                status: "completed",
                method: uq.method.as_str().to_owned(),
                probe: uq.probe.clone(),
                stat: uq.stat.as_str().to_owned(),
                unit: unit_out,
                parameters: param_meta,
                samples_completed: sample_values.len(),
                samples_planned: uq.samples,
                mean,
                std_dev,
                standard_error: Some(0.5 * (est.hi - est.lo)),
                min,
                max,
                q05,
                q50,
                q95,
                compliance_prob: Some(est.mean),
                anytime_cs: Some(est),
                tangent_verification: None,
                sample_values,
                max_energy_residual_j: max_res,
            })
        }
        UqMethod::Tangent => {
            if !card_params.is_empty() && study.spec.continuous_vars.is_empty() {
                return Err(Failure::refused(
                    "cli-assembly-study-uq",
                    "tangent UQ requires continuous study variables with verified adjoints; use lhs, qmc, or anytime-pass-prob for card-only uncertainty",
                ));
            }
            let x0: Vec<f64> = study
                .spec
                .continuous_vars
                .iter()
                .map(|v| v.initial.value)
                .collect();
            let (q0, grad) = compute_probe_adjoint_gradient(study, &x0, &[], &uq.probe, uq.stat)
                .map_err(|e| Failure::refused("cli-assembly-study-uq", e))?;
            // Verify tangent gradient via fs_adjoint::verify_gradient before propagating!
            let dirs: Vec<Vec<f64>> = (0..x0.len())
                .map(|i| {
                    let mut d = vec![0.0; x0.len()];
                    let s = (study.spec.continuous_vars[i].upper.value
                        - study.spec.continuous_vars[i].lower.value)
                        .abs()
                        .max(1.0e-6);
                    d[i] = s;
                    d
                })
                .collect();
            let eval_q = |p: &[f64]| -> f64 {
                evaluate_uq_sample(study, p, &BTreeMap::new(), &uq.probe, uq.stat)
                    .map_or(f64::NAN, |(v, _, _)| v)
            };
            let verdict = fs_adjoint::verify::verify_gradient(
                &eval_q,
                &x0,
                &grad,
                &dirs,
                1.0e-5,
                study.spec.optimizer.gradient_tol,
            );
            if !verdict.pass {
                return Err(Failure::refused(
                    "cli-assembly-study-gradient-verification-failed",
                    format!(
                        "tangent UQ gradient failed verify_gradient (max_rel_err={:.3e})",
                        verdict.max_rel_err
                    ),
                ));
            }
            let (nom_val, nom_unit, nom_res) =
                evaluate_uq_sample(study, &x0, &BTreeMap::new(), &uq.probe, uq.stat)?;
            let mut var_sum = 0.0_f64;
            let mut half_span = 0.0_f64;
            for (v, &g) in study.spec.continuous_vars.iter().zip(&grad) {
                let width = v.upper.value - v.lower.value;
                let sigma = width / 12.0_f64.sqrt();
                var_sum += (g * sigma) * (g * sigma);
                half_span += (g * 0.5 * width).abs();
            }
            let std_dev = var_sum.sqrt();
            let ver_rec = VerifiedGradientRecord {
                gradient: grad,
                max_rel_err: verdict.max_rel_err,
                informative_directions: verdict.informative_directions,
                pairs: verdict.pairs,
                pass: verdict.pass,
                tolerance: study.spec.optimizer.gradient_tol,
                fd_eps: 1.0e-5,
            };
            Ok(UqRunOutcome {
                status: "completed",
                method: uq.method.as_str().to_owned(),
                probe: uq.probe.clone(),
                stat: uq.stat.as_str().to_owned(),
                unit: nom_unit,
                parameters: param_meta[..n_cont].to_vec(),
                samples_completed: 1,
                samples_planned: 1,
                mean: q0,
                std_dev,
                standard_error: Some(std_dev),
                min: nom_val - half_span,
                max: nom_val + half_span,
                q05: nom_val - 1.644_853_6 * std_dev,
                q50: nom_val,
                q95: nom_val + 1.644_853_6 * std_dev,
                compliance_prob: passes_req(nom_val).map(|p| if p { 1.0 } else { 0.0 }),
                anytime_cs: None,
                tangent_verification: Some(ver_rec),
                sample_values: vec![nom_val],
                max_energy_residual_j: nom_res.map(f64::abs),
            })
        }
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

fn summarize_samples(vals: &[f64]) -> (f64, f64, f64, f64, f64, f64, f64) {
    if vals.is_empty() {
        return (
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
        );
    }
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    let var = if vals.len() > 1 {
        vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0)
    } else {
        0.0
    };
    let mut sorted = vals.to_vec();
    sorted.sort_by(f64::total_cmp);
    let q = |p: f64| -> f64 {
        let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    };
    (
        mean,
        var.sqrt(),
        sorted[0],
        *sorted.last().unwrap(),
        q(0.05),
        q(0.50),
        q(0.95),
    )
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
