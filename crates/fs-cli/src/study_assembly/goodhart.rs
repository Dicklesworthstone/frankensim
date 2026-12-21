//! Anti-Goodhart escalation guard wired over [`fs_opt::GoodhartGuard`] for
//! assembly design optimization (`frankensim-extreal-program-f85xj.6.14.3`,
//! Proposal D).
//!
//! Every converged design candidate is scrutinized through the fixed four-step
//! [`fs_opt::GoodhartGuard`] ladder:
//! 1. `rung-k+1`: verifies constraint feasibility, conservative 8-term
//!    requirement verdicts, and the anti-Goodhart dominance rule (if
//!    `discretization + model-form` uncertainty exceeds the claimed objective
//!    improvement, the candidate is vetoed with `escalation_required = true`
//!    and `evidence_demoted = true`; unmeasured model/discretization terms
//!    keep the optimum `Provisional` with `escalation_required = true`).
//! 2. `cross-representation`: honestly `NotPerformed` in single-representation
//!    assembly studies (never falsely cleared).
//! 3. `delta-perturbation`: runs deterministic box-clamped `±delta` coordinate
//!    probes (dimensionless box-span fraction `1e-3`) around `best_point`,
//!    vetoing sharp discretization cracks, non-finite probes, or missed
//!    feasible neighbors without inflating optimizer `evals_used` or exceeding
//!    declared evaluation/wall budgets.
//! 4. `estimator-independence`: honestly `NotPerformed` until an independent
//!    estimator family is registered.

#![forbid(unsafe_code)]

use std::cell::RefCell;
use std::fmt::Write as _;

use fs_opt::{
    Endpoint, EscalationKind, EscalationStep, GoodhartGuard, GuardReport, GuardStatus, StepOutcome,
};

use super::eval::DesignEvalPoint;
use crate::assembly_run::budget::EvaluatedQoiBudget;

/// Dimensionless box-span fraction for deterministic `±delta` robustness probes.
pub(super) const GOODHART_DELTA_FRACTION: f64 = 1.0e-3;
/// Maximum continuous dimension for automatic post-optimum `±delta` probes.
pub(super) const GOODHART_MAX_PROBE_DIM: usize = 8;
/// Relative spike threshold (`5%`) above which an optimum is vetoed as living
/// in a sharp discretization crack.
const GOODHART_SHARPNESS_REL: f64 = 0.05;
/// Relative threshold (`1%`) for flagging a feasible `±delta` neighbor that
/// strictly beats the candidate optimum.
const GOODHART_BETTER_REL: f64 = 0.01;

/// Complete anti-Goodhart assessment attached to every [`super::engine::DesignRunOutcome`].
#[derive(Debug, Clone)]
pub(super) struct GoodhartAssessment {
    /// Canonical four-step guard report from [`fs_opt::GoodhartGuard`].
    pub(super) report: GuardReport,
    /// True iff any escalation step vetoed the candidate optimum.
    pub(super) evidence_demoted: bool,
    /// True iff fidelity escalation is required before honoring the optimum
    /// (any veto, model-error dominance, or unmeasured model/discretization terms).
    pub(super) escalation_required: bool,
    /// Claimed scalar-objective reduction (`initial - best`) when both exist.
    pub(super) claimed_improvement: Option<f64>,
    /// Sum of finite `discretization` + `model-form` half-widths at the optimum.
    pub(super) model_and_discretization_half_width: Option<f64>,
    /// Names of `discretization`/`model-form` terms still `unknown` (`NO-DATA`).
    pub(super) unmeasured_model_terms: Vec<String>,
    /// Number of bounded post-optimum `±delta` probes actually executed.
    pub(super) probe_evals: usize,
    /// Box-span perturbation fraction used for `delta-perturbation`.
    pub(super) delta_fraction: f64,
}

impl GoodhartAssessment {
    /// Stable lowercase status label matching [`GuardStatus`].
    #[must_use]
    pub(super) const fn status_label(&self) -> &'static str {
        match self.report.status {
            GuardStatus::Cleared => "cleared",
            GuardStatus::Provisional => "provisional",
            GuardStatus::Failed => "failed",
        }
    }
}

struct ModelErrorEscalationStep {
    outcome: StepOutcome,
}

impl EscalationStep for ModelErrorEscalationStep {
    fn kind(&self) -> EscalationKind {
        EscalationKind::RungKPlus1
    }

    fn evaluate(&self, _endpoint: &Endpoint) -> StepOutcome {
        self.outcome.clone()
    }
}

struct BoundedDeltaStep<'a, F>
where
    F: FnMut(&[f64]) -> std::result::Result<Option<DesignEvalPoint>, String>,
{
    lo: &'a [f64],
    hi: &'a [f64],
    best: &'a DesignEvalPoint,
    delta_fraction: f64,
    probe_fn: RefCell<F>,
    probe_evals: RefCell<usize>,
    skip_reason: Option<String>,
}

impl<F> EscalationStep for BoundedDeltaStep<'_, F>
where
    F: FnMut(&[f64]) -> std::result::Result<Option<DesignEvalPoint>, String>,
{
    fn kind(&self) -> EscalationKind {
        EscalationKind::DeltaPerturbation
    }

    fn evaluate(&self, endpoint: &Endpoint) -> StepOutcome {
        if let Some(reason) = &self.skip_reason {
            return StepOutcome::NotPerformed {
                reason: reason.clone(),
            };
        }
        if endpoint.design.is_empty() {
            return StepOutcome::Passed;
        }
        if endpoint.design.len() != self.lo.len() || endpoint.design.len() != self.hi.len() {
            return StepOutcome::Vetoed {
                reason: "delta-perturbation design dimension disagrees with variable bounds"
                    .to_owned(),
            };
        }
        let f0 = endpoint.objective;
        if !f0.is_finite() {
            return StepOutcome::Vetoed {
                reason: "candidate optimum scalar objective is non-finite".to_owned(),
            };
        }
        let scale = f0.abs().max(1.0);
        let sharpness_tol = GOODHART_SHARPNESS_REL * scale + 1.0e-9;
        let better_tol = GOODHART_BETTER_REL * scale + 1.0e-9;
        let mut evaluated_any = false;
        let mut worst_rise = 0.0_f64;
        let mut worst_rise_coord = 0usize;
        let mut best_feasible_drop = 0.0_f64;
        let mut best_drop_coord = 0usize;

        for k in 0..endpoint.design.len() {
            let span = self.hi[k] - self.lo[k];
            if !span.is_finite() || span <= 0.0 {
                continue;
            }
            let step = span * self.delta_fraction;
            if !step.is_finite() || step <= 0.0 {
                continue;
            }
            for dir in [1.0_f64, -1.0_f64] {
                let candidate_k = endpoint.design[k] + dir * step;
                // Skip out-of-box directions when sitting on an active box constraint.
                if candidate_k < self.lo[k] || candidate_k > self.hi[k] {
                    continue;
                }
                if candidate_k.to_bits() == endpoint.design[k].to_bits() {
                    continue;
                }
                let mut probe_x = endpoint.design.clone();
                probe_x[k] = candidate_k;
                let probed = match (self.probe_fn.borrow_mut())(&probe_x) {
                    Ok(Some(pt)) => pt,
                    Ok(None) => {
                        return StepOutcome::NotPerformed {
                            reason: "post-optimum delta-perturbation probe unavailable for this evaluator"
                                .to_owned(),
                        };
                    }
                    Err(err) => {
                        return StepOutcome::Vetoed {
                            reason: format!(
                                "delta-perturbation probe failed at coord {k} (dir={dir:+}): {err}"
                            ),
                        };
                    }
                };
                *self.probe_evals.borrow_mut() += 1;
                evaluated_any = true;
                let fp = probed.scalar_objective;
                if !fp.is_finite() {
                    return StepOutcome::Vetoed {
                        reason: format!(
                            "delta-perturbation at coord {k} produced non-finite scalar objective"
                        ),
                    };
                }
                let diff = fp - f0;
                if !diff.is_finite() {
                    return StepOutcome::Vetoed {
                        reason: format!(
                            "delta-perturbation objective difference at coord {k} overflowed"
                        ),
                    };
                }
                if diff > worst_rise {
                    worst_rise = diff;
                    worst_rise_coord = k;
                }
                if probed.feasible
                    && probed.max_violation <= self.best.max_violation + 1.0e-9
                    && diff < best_feasible_drop
                {
                    best_feasible_drop = diff;
                    best_drop_coord = k;
                }
            }
        }

        if !evaluated_any {
            return StepOutcome::NotPerformed {
                reason: "no interior box-feasible delta-perturbation probe could be formed"
                    .to_owned(),
            };
        }
        if best_feasible_drop < -better_tol {
            return StepOutcome::Vetoed {
                reason: format!(
                    "feasible delta-perturbation at coord {best_drop_coord} improved scalar objective by {:.3e} (exceeding tolerance {:.3e}); candidate is not a robust minimum",
                    -best_feasible_drop, better_tol
                ),
            };
        }
        if worst_rise > sharpness_tol {
            return StepOutcome::Vetoed {
                reason: format!(
                    "scalar objective spiked by +{worst_rise:.3e} (exceeding sharpness tolerance {sharpness_tol:.3e}) under delta-perturbation at coord {worst_rise_coord}; candidate sits in a sharp crack"
                ),
            };
        }
        StepOutcome::Passed
    }
}

/// Evaluate the four-step [`fs_opt::GoodhartGuard`] ladder on a design-study
/// outcome using the retained 8-term optimum budget and bounded `±delta` probes.
#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate_design_goodhart<F>(
    study_name: &str,
    status: &str,
    stop_reason: &str,
    lo: &[f64],
    hi: &[f64],
    initial_scalar_objective: Option<f64>,
    best_point: Option<&DesignEvalPoint>,
    optimum_budget: Option<&EvaluatedQoiBudget>,
    evals_remaining: usize,
    wall_exhausted: bool,
    probe_fn: F,
) -> GoodhartAssessment
where
    F: FnMut(&[f64]) -> std::result::Result<Option<DesignEvalPoint>, String>,
{
    let claimed_improvement = match (initial_scalar_objective, best_point) {
        (Some(init), Some(best)) if init.is_finite() && best.scalar_objective.is_finite() => {
            Some((init - best.scalar_objective).max(0.0))
        }
        _ => None,
    };

    let mut model_disc_hw: Option<f64> = None;
    let mut unmeasured_model_terms: Vec<String> = Vec::new();
    let mut escalation_required = false;

    let model_step_outcome = if status != "completed" {
        StepOutcome::NotPerformed {
            reason: format!(
                "run terminated with status `{status}` ({stop_reason}); non-completed runs never certify optimality"
            ),
        }
    } else if let Some(best) = best_point {
        if !best.feasible || best.max_violation > 0.0 {
            escalation_required = true;
            StepOutcome::Vetoed {
                reason: format!(
                    "candidate optimum violates declared constraints (max_violation={:.3e}); infeasible design demoted",
                    best.max_violation
                ),
            }
        } else if let Some(qb) = optimum_budget {
            let mut hw_sum = 0.0_f64;
            let mut any_measured = false;
            for term in &qb.terms {
                if term.kind == "discretization" || term.kind == "model-form" {
                    if let Some(v) = term.value
                        && v.is_finite()
                        && term.state != "unknown"
                    {
                        hw_sum += v.abs();
                        any_measured = true;
                    } else if term.state == "unknown" || term.value.is_none() {
                        unmeasured_model_terms.push(term.kind.clone());
                    }
                }
            }
            if any_measured {
                model_disc_hw = Some(hw_sum);
            }
            let failing_reqs: Vec<&str> = qb
                .requirements
                .iter()
                .filter(|r| matches!(r.outcome.as_str(), "fail" | "non-compliant"))
                .map(|r| r.id.as_str())
                .collect();
            let indeterminate_reqs: Vec<&str> = qb
                .requirements
                .iter()
                .filter(|r| r.outcome == "indeterminate")
                .map(|r| r.id.as_str())
                .collect();

            if !failing_reqs.is_empty() {
                escalation_required = true;
                StepOutcome::Vetoed {
                    reason: format!(
                        "candidate optimum fails requirement(s) [{}] under conservative 8-term uncertainty budget; evidence demoted",
                        failing_reqs.join(", ")
                    ),
                }
            } else if let (Some(impr), Some(hw)) = (claimed_improvement, model_disc_hw)
                && impr > 0.0
                && hw > impr
            {
                escalation_required = true;
                StepOutcome::Vetoed {
                    reason: format!(
                        "model-form + discretization uncertainty half-width ({hw:.3e}) exceeds claimed objective improvement ({impr:.3e}); fidelity escalation required and optimum evidence demoted"
                    ),
                }
            } else if !unmeasured_model_terms.is_empty() || !indeterminate_reqs.is_empty() {
                escalation_required = true;
                StepOutcome::NotPerformed {
                    reason: format!(
                        "unmeasured model/discretization terms ([{}]) or indeterminate requirement(s) ([{}]) prevent rung clearance; fidelity escalation recommended",
                        unmeasured_model_terms.join(", "),
                        indeterminate_reqs.join(", ")
                    ),
                }
            } else {
                StepOutcome::Passed
            }
        } else {
            StepOutcome::NotPerformed {
                reason: "no 8-term optimum QoI uncertainty budget was evaluated for this study"
                    .to_owned(),
            }
        }
    } else {
        StepOutcome::NotPerformed {
            reason: "no accepted candidate design point".to_owned(),
        }
    };

    let endpoint = match best_point {
        Some(best) => Endpoint::new(study_name, best.x.clone(), best.scalar_objective),
        None => Endpoint::new(study_name, Vec::new(), f64::NAN),
    };

    let delta_skip_reason = if status != "completed" {
        Some(format!(
            "run terminated with status `{status}`; post-optimum perturbation probes skipped"
        ))
    } else if best_point.is_none() {
        Some("no accepted candidate design point".to_owned())
    } else if wall_exhausted {
        Some("wall-time budget exhausted before delta-perturbation robustness check".to_owned())
    } else if lo.len() > GOODHART_MAX_PROBE_DIM {
        Some(format!(
            "continuous dimension {} exceeds automatic post-optimum delta-probe cap {}",
            lo.len(),
            GOODHART_MAX_PROBE_DIM
        ))
    } else if !lo.is_empty() && evals_remaining < 2 * lo.len() {
        Some(format!(
            "insufficient remaining evaluation budget ({evals_remaining} < {}) for bounded delta-perturbation probes",
            2 * lo.len()
        ))
    } else {
        None
    };

    let dummy_best = DesignEvalPoint {
        x: Vec::new(),
        discrete: Vec::new(),
        raw_objective_qoi: f64::NAN,
        objective_unit: String::new(),
        scalar_objective: f64::NAN,
        constraint_values: Vec::new(),
        constraint_units: Vec::new(),
        constraint_violations: Vec::new(),
        max_violation: f64::INFINITY,
        feasible: false,
        energy_residual_j: None,
        steps: 0,
        plan_hash: String::new(),
        worst_scenario: None,
        scenario_results: Vec::new(),
    };
    let best_ref = best_point.unwrap_or(&dummy_best);
    let probe_evals_cell = RefCell::new(0usize);
    let probe_fn_cell = RefCell::new(probe_fn);

    let report = {
        let step_probe_evals = &probe_evals_cell;
        let step_probe_fn = &probe_fn_cell;
        let delta_step = BoundedDeltaStep {
            lo,
            hi,
            best: best_ref,
            delta_fraction: GOODHART_DELTA_FRACTION,
            probe_fn: RefCell::new(move |x: &[f64]| (step_probe_fn.borrow_mut())(x)),
            probe_evals: RefCell::new(0),
            skip_reason: delta_skip_reason,
        };
        let delta_outcome = delta_step.evaluate(&endpoint);
        *step_probe_evals.borrow_mut() = *delta_step.probe_evals.borrow();

        struct FixedStep {
            kind: EscalationKind,
            outcome: StepOutcome,
        }
        impl EscalationStep for FixedStep {
            fn kind(&self) -> EscalationKind {
                self.kind
            }
            fn evaluate(&self, _endpoint: &Endpoint) -> StepOutcome {
                self.outcome.clone()
            }
        }

        GoodhartGuard::new()
            .with_step(Box::new(ModelErrorEscalationStep {
                outcome: model_step_outcome,
            }))
            .with_step(Box::new(FixedStep {
                kind: EscalationKind::DeltaPerturbation,
                outcome: delta_outcome,
            }))
            .evaluate(&endpoint)
    };

    let evidence_demoted = report.status == GuardStatus::Failed;
    if evidence_demoted {
        escalation_required = true;
    }

    GoodhartAssessment {
        report,
        evidence_demoted,
        escalation_required,
        claimed_improvement,
        model_and_discretization_half_width: model_disc_hw,
        unmeasured_model_terms,
        probe_evals: *probe_evals_cell.borrow(),
        delta_fraction: GOODHART_DELTA_FRACTION,
    }
}

fn json_quoted(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    crate::push_json_string(&mut out, s);
    out
}

fn opt_f64_json(v: Option<f64>) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{x:.17e}"),
        _ => "null".to_owned(),
    }
}

/// Serialize [`GoodhartAssessment`] as a deterministic JSON object.
#[must_use]
pub(super) fn serialize_goodhart_assessment(a: &GoodhartAssessment) -> String {
    let mut out = String::new();
    let _ = write!(
        out,
        "{{\"status\":{},\"honored\":{},\"evidence_demoted\":{},\"escalation_required\":{},\"diagnosis\":{},\"probe_evals\":{},\"delta_fraction\":{:.6e},\"claimed_improvement\":{},\"model_and_discretization_half_width\":{},\"unmeasured_model_terms\":[",
        json_quoted(a.status_label()),
        a.report.is_honored(),
        a.evidence_demoted,
        a.escalation_required,
        json_quoted(&a.report.diagnosis()),
        a.probe_evals,
        a.delta_fraction,
        opt_f64_json(a.claimed_improvement),
        opt_f64_json(a.model_and_discretization_half_width),
    );
    for (i, t) in a.unmeasured_model_terms.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&json_quoted(t));
    }
    out.push_str("],\"steps\":[");
    for (i, step) in a.report.steps.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let (outcome_tag, reason) = match &step.outcome {
            StepOutcome::Passed => ("passed", None),
            StepOutcome::Vetoed { reason } => ("vetoed", Some(reason.as_str())),
            StepOutcome::NotPerformed { reason } => ("not-performed", Some(reason.as_str())),
        };
        let _ = write!(
            out,
            "{{\"kind\":{},\"outcome\":{},\"reason\":{}}}",
            json_quoted(step.kind.name()),
            json_quoted(outcome_tag),
            reason.map_or_else(|| "null".to_owned(), json_quoted),
        );
    }
    out.push_str("],\"findings\":[");
    for (i, finding) in a.report.findings.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"step\":{},\"reason\":{},\"summary\":{}}}",
            json_quoted(finding.step.name()),
            json_quoted(&finding.reason),
            json_quoted(&finding.summary()),
        );
    }
    out.push_str("]}");
    out
}

fn escape_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Render [`GoodhartAssessment`] as an HTML section for the study report.
#[must_use]
pub(super) fn render_goodhart_html(a: &GoodhartAssessment) -> String {
    let mut html = String::new();
    let _ = write!(
        html,
        "<h2>Goodhart Guard (Anti-Goodhart Escalation)</h2><p>Status: <code>{}</code> | Honored: {} | Evidence demoted: {} | Escalation required: {} | Robustness probes: {}.</p><p>{}</p><table><tr><th>Step</th><th>Outcome</th><th>Detail</th></tr>",
        escape_html(a.status_label()),
        a.report.is_honored(),
        a.evidence_demoted,
        a.escalation_required,
        a.probe_evals,
        escape_html(&a.report.diagnosis()),
    );
    for step in &a.report.steps {
        let (outcome_tag, detail) = match &step.outcome {
            StepOutcome::Passed => ("passed", "survived"),
            StepOutcome::Vetoed { reason } => ("vetoed", reason.as_str()),
            StepOutcome::NotPerformed { reason } => ("not-performed", reason.as_str()),
        };
        let _ = write!(
            html,
            "<tr><td><code>{}</code></td><td><code>{}</code></td><td>{}</td></tr>",
            escape_html(step.kind.name()),
            escape_html(outcome_tag),
            escape_html(detail),
        );
    }
    html.push_str("</table>");
    html
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_report::{BudgetTermItem, RequirementReportItem};

    fn point(x: Vec<f64>, obj: f64, feasible: bool, max_violation: f64) -> DesignEvalPoint {
        DesignEvalPoint {
            x,
            discrete: Vec::new(),
            raw_objective_qoi: obj,
            objective_unit: "K".to_owned(),
            scalar_objective: obj,
            constraint_values: Vec::new(),
            constraint_units: Vec::new(),
            constraint_violations: Vec::new(),
            max_violation,
            feasible,
            energy_residual_j: None,
            steps: 1,
            plan_hash: String::new(),
            worst_scenario: None,
            scenario_results: Vec::new(),
        }
    }

    fn budget_with_terms(disc: Option<f64>, model: Option<f64>, outcome: &str) -> EvaluatedQoiBudget {
        EvaluatedQoiBudget {
            requirements: vec![RequirementReportItem {
                id: "req-1".to_owned(),
                qoi: "t_max".to_owned(),
                region: "core".to_owned(),
                effective_limit: 350.0,
                required_margin: 5.0,
                nominal_margin: 12.0,
                decision_headroom: Some(7.0),
                outcome: outcome.to_owned(),
                unit: "K".to_owned(),
                unmeasured_terms: if model.is_none() {
                    vec!["model-form".to_owned()]
                } else {
                    Vec::new()
                },
            }],
            terms: vec![
                BudgetTermItem {
                    qoi: "t_max".to_owned(),
                    kind: "discretization".to_owned(),
                    state: if disc.is_some() { "measured" } else { "unknown" }.to_owned(),
                    value: disc,
                    reason: "richardson".to_owned(),
                    owner: "fs-ladder".to_owned(),
                },
                BudgetTermItem {
                    qoi: "t_max".to_owned(),
                    kind: "model-form".to_owned(),
                    state: if model.is_some() { "measured" } else { "unknown" }.to_owned(),
                    value: model,
                    reason: "validation-corpus".to_owned(),
                    owner: "fs-vvreg".to_owned(),
                },
            ],
            krawczyk_contraction_ratio: None,
        }
    }

    #[test]
    fn smooth_optimum_passes_rung_and_delta_stays_honestly_provisional() {
        let best = point(vec![0.5], 1.0, true, 0.0);
        let qb = budget_with_terms(Some(0.05), Some(0.05), "pass");
        let assessment = evaluate_design_goodhart(
            "smooth-study",
            "completed",
            "kkt-converged",
            &[0.0],
            &[1.0],
            Some(5.0),
            Some(&best),
            Some(&qb),
            10,
            false,
            |x| {
                let d = x[0] - 0.5;
                Ok(Some(point(x.to_vec(), 1.0 + d * d, true, 0.0)))
            },
        );
        assert_eq!(assessment.report.status, GuardStatus::Provisional);
        assert!(!assessment.report.is_honored());
        assert!(!assessment.evidence_demoted);
        assert!(!assessment.escalation_required);
        assert_eq!(assessment.probe_evals, 2);
        assert!(assessment.report.steps[0].outcome.is_pass());
        assert!(assessment.report.steps[2].outcome.is_pass());
        assert!(assessment.report.steps[1].outcome.is_not_performed());
        assert!(assessment.report.steps[3].outcome.is_not_performed());
    }

    #[test]
    fn sharp_crack_optimum_is_vetoed_and_demoted() {
        let best = point(vec![0.5], 1.0, true, 0.0);
        let qb = budget_with_terms(Some(0.01), Some(0.01), "pass");
        let assessment = evaluate_design_goodhart(
            "crack-study",
            "completed",
            "kkt-converged",
            &[0.0],
            &[1.0],
            Some(4.0),
            Some(&best),
            Some(&qb),
            10,
            false,
            // Sharp discretization exploit: value jumps from 1.0 to 10.0 at x ± 1e-3.
            |x| Ok(Some(point(x.to_vec(), 10.0, true, 0.0))),
        );
        assert_eq!(assessment.report.status, GuardStatus::Failed);
        assert!(assessment.evidence_demoted);
        assert!(assessment.escalation_required);
        assert_eq!(assessment.report.findings.len(), 1);
        assert_eq!(
            assessment.report.findings[0].step,
            EscalationKind::DeltaPerturbation
        );
    }

    #[test]
    fn model_error_dominated_optimum_vetoes_and_requests_escalation() {
        let best = point(vec![0.5], 4.8, true, 0.0);
        // Claimed improvement is 5.0 - 4.8 = 0.2, while discretization + model-form = 0.35 > 0.2!
        let qb = budget_with_terms(Some(0.15), Some(0.20), "pass");
        let assessment = evaluate_design_goodhart(
            "goodhart-model-dom",
            "completed",
            "kkt-converged",
            &[0.0],
            &[1.0],
            Some(5.0),
            Some(&best),
            Some(&qb),
            10,
            false,
            |x| Ok(Some(point(x.to_vec(), 4.8, true, 0.0))),
        );
        assert_eq!(assessment.report.status, GuardStatus::Failed);
        assert!(assessment.evidence_demoted);
        assert!(assessment.escalation_required);
        assert_eq!(assessment.report.findings[0].step, EscalationKind::RungKPlus1);
        assert!(
            assessment.report.findings[0]
                .reason
                .contains("exceeds claimed objective improvement")
        );
    }

    #[test]
    fn boundary_optimum_probes_interior_only_and_budget_exhausted_never_clears() {
        // Active box boundary at lo[0] = 0.0: probes only +delta (1 probe).
        let at_lo = point(vec![0.0], 2.0, true, 0.0);
        let qb_unmeasured = budget_with_terms(Some(0.01), None, "indeterminate");
        let a_lo = evaluate_design_goodhart(
            "box-bound<study>",
            "completed",
            "kkt-converged",
            &[0.0],
            &[1.0],
            Some(5.0),
            Some(&at_lo),
            Some(&qb_unmeasured),
            10,
            false,
            |x| {
                assert!(x[0] >= 0.0 && x[0] <= 1.0);
                Ok(Some(point(x.to_vec(), 2.0 + 0.01 * x[0], true, 0.0)))
            },
        );
        assert_eq!(a_lo.probe_evals, 1);
        assert_eq!(a_lo.report.status, GuardStatus::Provisional);
        assert!(a_lo.escalation_required);
        assert_eq!(a_lo.unmeasured_model_terms, vec!["model-form".to_owned()]);
        let html = render_goodhart_html(&a_lo);
        assert!(!html.contains("box-bound<study>"));
        assert!(html.contains("box-bound&lt;study&gt;"));
        let json = serialize_goodhart_assessment(&a_lo);
        assert!(json.contains("\"status\":\"provisional\""), "{json}");

        // Budget-exhausted run: zero probes, never cleared.
        let exhausted = evaluate_design_goodhart(
            "exhausted",
            "budget-exhausted",
            "evaluation budget exhausted",
            &[0.0],
            &[1.0],
            Some(5.0),
            Some(&at_lo),
            None,
            0,
            false,
            |_| panic!("exhausted run must not invoke probes"),
        );
        assert_eq!(exhausted.probe_evals, 0);
        assert_eq!(exhausted.report.status, GuardStatus::Provisional);
        assert!(!exhausted.report.is_honored());
    }
}
