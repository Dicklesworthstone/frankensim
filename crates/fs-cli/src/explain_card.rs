//! Artifact G12: 4-Level Galaxy-Brain Progressive-Disclosure `--explain-level 0..3`
//! CLI integration backed by [`fs_report::DecisionCard`] and linked
//! `apps/*/demo.yaml` manifests (beads `.28.34` and `.28.40`).

use std::ffi::OsString;
use std::fmt::Write as _;
use std::path::Path;

use fs_blake3::{ContentHash, hash_bytes};
use fs_evidence::ColorRank;
use fs_evidence::uncertainty::EngineeringUncertaintyKind as Uk;
use fs_ledger::Ledger;
use fs_report::{DecisionCard, DecisionCardWitness, DecisionOutcome, ExplainLevel};

use crate::assembly_run::adaptive::{
    ActionCostModel, BudgetRefinementState, RefinementAction, RefinementLossMatrix,
    select_min_expected_loss_action,
};
use crate::assembly_run::budget::EvaluatedQoiBudget;
use crate::assembly_run::certified_enclosure::EnclosureAuthority;
use crate::assembly_run::cli::{ExplainedRun, load_explained_run};
use crate::assembly_run::ldfi_hdd::analyze_explained_run_ldfi_cutsets;
use crate::cli_output::{CommandOutput, Diagnostic, OutputMode, exit, figure, refusal};
use crate::json_read::JsonValue;
use crate::solve::SolveRunId;

/// Extract optional global `--explain-level {0|1|2|3}` (or `--explain-level={0|1|2|3}`)
/// from raw CLI arguments while leaving all other arguments untouched.
///
/// # Errors
/// Returns a structured usage [`Diagnostic`] if the flag is duplicated, missing
/// its level operand, or outside `0..=3`.
pub(crate) fn strip_explain_level_flag(
    args: impl IntoIterator<Item = OsString>,
) -> Result<(Option<ExplainLevel>, Vec<OsString>), Diagnostic> {
    let mut explain_level: Option<ExplainLevel> = None;
    let mut rest = Vec::new();
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        let Some(s) = arg.to_str() else {
            rest.push(arg);
            continue;
        };
        if s == "--explain-level" {
            if explain_level.is_some() {
                return Err(Diagnostic::new(
                    "arguments",
                    "cli-duplicate-explain-level",
                    "`--explain-level` was provided more than once",
                    "provide `--explain-level` at most once with a value in 0..=3",
                ));
            }
            let Some(next) = iter.next() else {
                return Err(Diagnostic::new(
                    "arguments",
                    "cli-invalid-explain-level",
                    "`--explain-level` requires an integer in 0..=3",
                    "pass `--explain-level 0`, `1`, `2`, or `3`",
                ));
            };
            let raw = next.to_string_lossy();
            let Some(level) = ExplainLevel::parse(&raw) else {
                return Err(Diagnostic::new(
                    "arguments",
                    "cli-invalid-explain-level",
                    format!("invalid `--explain-level` value `{raw}`"),
                    "choose one of 0 (executive), 1 (diagnostic), 2 (math witness), or 3 (cryptographic replay)",
                ));
            };
            explain_level = Some(level);
        } else if let Some(raw) = s.strip_prefix("--explain-level=") {
            if explain_level.is_some() {
                return Err(Diagnostic::new(
                    "arguments",
                    "cli-duplicate-explain-level",
                    "`--explain-level` was provided more than once",
                    "provide `--explain-level` at most once with a value in 0..=3",
                ));
            }
            let Some(level) = ExplainLevel::parse(raw) else {
                return Err(Diagnostic::new(
                    "arguments",
                    "cli-invalid-explain-level",
                    format!("invalid `--explain-level` value `{raw}`"),
                    "choose one of 0 (executive), 1 (diagnostic), 2 (math witness), or 3 (cryptographic replay)",
                ));
            };
            explain_level = Some(level);
        } else {
            rest.push(arg);
        }
    }
    Ok((explain_level, rest))
}

fn summarize_requirements<'a>(
    requirements: &'a [fs_report::RequirementReportItem],
    terms: &[fs_report::BudgetTermItem],
    selected: Option<&str>,
) -> (
    DecisionOutcome,
    Option<f64>,
    String,
    Vec<String>,
    Option<String>,
    Vec<(String, f64)>,
    Option<&'a fs_report::RequirementReportItem>,
) {
    if requirements.is_empty() {
        return (
            DecisionOutcome::NotAssessed,
            None,
            "SI".to_string(),
            Vec::new(),
            Some("no requirements declared in run".to_string()),
            Vec::new(),
            None,
        );
    }

    let parsed: Vec<(DecisionOutcome, &fs_report::RequirementReportItem)> = requirements
        .iter()
        .map(|r| {
            let outcome = DecisionOutcome::parse_engine_str(&r.outcome)
                .unwrap_or(DecisionOutcome::RunIncomplete);
            (outcome, r)
        })
        .collect();
    let composed = DecisionOutcome::compose(parsed.iter().map(|(o, _)| *o));

    // Collect every unique unmeasured uncertainty term across indeterminate requirements.
    let mut unmeasured_terms = Vec::new();
    for (outcome, req) in &parsed {
        if *outcome == DecisionOutcome::Indeterminate {
            for u in &req.unmeasured_terms {
                if !u.trim().is_empty() && !unmeasured_terms.contains(u) {
                    unmeasured_terms.push(u.clone());
                }
            }
            if req.unmeasured_terms.is_empty() {
                for t in terms
                    .iter()
                    .filter(|t| t.qoi == req.qoi && t.state.eq_ignore_ascii_case("no-data"))
                {
                    if !t.kind.trim().is_empty() && !unmeasured_terms.contains(&t.kind) {
                        unmeasured_terms.push(t.kind.clone());
                    }
                }
            }
        }
    }

    // The settlement witness has the same units as its own margin. Raw
    // margins across different quantities have no common ordering.
    unmeasured_terms.sort();
    let governing = parsed
        .iter()
        .filter(|(o, _)| *o == composed)
        .map(|(_, r)| *r)
        .min_by_key(|r| (Some(r.id.as_str()) != selected, r.id.as_str()));

    let mut nominal_margin = None;
    let mut margin_unit = "SI".to_string();
    let mut dominant_uncertainties = Vec::new();
    if let Some(req) = governing {
        if req.nominal_margin.is_finite() {
            nominal_margin = Some(req.nominal_margin);
        }
        if !req.unit.trim().is_empty() {
            margin_unit = req.unit.clone();
        }
        let mut widths = std::collections::BTreeMap::new();
        for t in terms.iter().filter(|t| t.qoi == req.qoi) {
            let width = t.value.filter(|v| v.is_finite() && *v >= 0.0);
            widths
                .entry(&t.kind)
                .and_modify(|v| {
                    if *v != width {
                        *v = None;
                    }
                })
                .or_insert(width);
        }
        let total_mag: f64 = widths.values().flatten().sum();
        if total_mag > 0.0 {
            for (kind, width) in widths {
                if let Some(v) = width {
                    dominant_uncertainties.push((kind.clone(), v / total_mag));
                }
            }
        }
    }

    let outcome_detail = if composed == DecisionOutcome::Indeterminate && unmeasured_terms.is_empty()
    {
        Some("engine recorded indeterminate outcome".to_string())
    } else {
        None
    };

    (
        composed,
        nominal_margin,
        margin_unit,
        unmeasured_terms,
        outcome_detail,
        dominant_uncertainties,
        governing,
    )
}

/// Build a [`DecisionCard`] directly from a retained `frankensim explain <run-id> <ledger.db>`
/// record (assembly `run`, `solve`, or FrankenScript `program-*`), strictly projecting the
/// engine's stored requirement outcome without inferring compliance from margin sign.
pub(crate) fn render_explain_decision_card(
    run_id: &str,
    ledger_path: Option<&Path>,
    level: ExplainLevel,
    mode: OutputMode,
) -> CommandOutput {
    let Some(path) = ledger_path else {
        let d = Diagnostic::new(
            "explain",
            "cli-export-ledger-required",
            "no ledger path was given",
            "pass `frankensim explain <run-id> <ledger.db> --explain-level <0..3>`",
        )
        .with_subject(run_id);
        return refusal(mode, exit::INPUT, &d, None);
    };
    if !run_id.starts_with("program-") && SolveRunId::parse_hex(run_id).is_none() {
        let d = Diagnostic::new(
            "explain",
            "cli-explain-run-id",
            format!("invalid run id `{run_id}`"),
            "pass a 64-character lowercase hex run id or `program-<64-hex>`",
        )
        .with_subject(run_id);
        return refusal(mode, exit::USAGE, &d, None);
    }
    let Some(path_str) = path.to_str() else {
        let d = Diagnostic::new(
            "explain",
            "cli-explain-ledger-path",
            "ledger path must be valid UTF-8",
            "pass a UTF-8 path to the SQLite ledger file",
        )
        .with_subject(run_id);
        return refusal(mode, exit::INPUT, &d, None);
    };
    let ledger = match Ledger::open(path_str) {
        Ok(l) => l,
        Err(err) => {
            let d = Diagnostic::new(
                "explain",
                "cli-explain-ledger-open",
                format!("failed to open ledger `{}`: {err}", path.display()),
                "pass an existing ledger written by `frankensim run` or `frankensim solve`",
            )
            .with_subject(run_id);
            return refusal(mode, exit::INPUT, &d, None);
        }
    };
    let explained = match load_explained_run(&ledger, run_id) {
        Ok(e) => e,
        Err(err) => {
            let d = Diagnostic::new(
                "explain",
                "cli-explain-failed",
                err.to_string(),
                "verify the run id exists in this ledger",
            )
            .with_subject(run_id);
            return refusal(mode, exit::INPUT, &d, None);
        }
    };

    let short_run = &run_id[..run_id.len().min(16)];
    let witness = match explained {
        ExplainedRun::Assembly {
            explanation: exp, ..
        } => {
            let mut engine_outcome = DecisionOutcome::NotAssessed;
            let mut nominal_margin = None;
            let mut margin_unit = "SI".to_string();
            let mut unmeasured_terms = Vec::new();
            let mut outcome_detail = Some("no QoI budget retained for run".to_string());
            let mut dominant_uncertainties: Vec<(String, f64)> = Vec::new();
            let mut voi_action: Option<String> = None;
            let mut krawczyk_contraction_ratio: Option<f64> = None;

            if let Some(raw_qb) = &exp.qoi_budget_json
                && let Ok(qb) = EvaluatedQoiBudget::from_json(raw_qb)
            {
                krawczyk_contraction_ratio = qb.krawczyk_contraction_ratio;
                let settlement = crate::voi_settle::inspect_assembly_budget(&ledger, &exp, &qb, None, None);
                let (
                    composed,
                    margin,
                    unit,
                    unm,
                    detail,
                    dom,
                    governing,
                ) = summarize_requirements(
                    &qb.requirements, &qb.terms,
                    settlement.as_ref().map(|s| s.3.requirement_id.as_str()),
                );
                engine_outcome = composed;
                nominal_margin = margin;
                margin_unit = unit;
                unmeasured_terms = unm;
                outcome_detail = detail;
                dominant_uncertainties = dom;
                if composed == DecisionOutcome::Indeterminate && let Some(req) = governing {
                    voi_action = settlement.and_then(|(_, adv, _, _)| adv)
                        .or_else(|| recommend_voi_refinement_action(&qb, req));
                }
            }

            let mut why_provenance_sets: Vec<Vec<String>> = Vec::new();
            let mut last_receipt_hash: Option<String> = None;
            if let Some((_, _, receipt_hex)) = exp.stages.last() {
                last_receipt_hash = Some(receipt_hex.clone());
                if let Some(h) = ContentHash::from_hex(receipt_hex)
                    && let Ok(Some(why)) = ledger.explain_why_provenance(&h, 8)
                {
                    why_provenance_sets = why.minimal_input_sets;
                }
            }

            let ldfi_cutsets: Vec<Vec<String>> = analyze_explained_run_ldfi_cutsets(&ledger, &exp)
                .filter(|rep| !rep.minimal_cutset_names.is_empty())
                .map(|rep| vec![rep.minimal_cutset_names])
                .unwrap_or_default();

            DecisionCardWitness {
                title: "FrankenSim Assembly Explain Decision Card".into(),
                subject: run_id.to_string(),
                engine_outcome,
                unmeasured_terms,
                outcome_detail,
                requires_certified: false,
                nominal_margin,
                margin_unit,
                authority_color: ColorRank::Estimated,
                claim_id: Some(format!("claim:assembly:{short_run}")),
                evidence_id: last_receipt_hash.clone().or_else(|| exp.plan_hash.clone()),
                policy_id: Some("policy:frankensim-assembly-v1".into()),
                trace_id: Some(format!("trace:run:{run_id}")),
                dominant_uncertainties,
                recommended_action: voi_action.or_else(|| {
                    Some(format!(
                        "verify retained ledger offline via `frankensim replay-audit {} {}`",
                        path.display(),
                        path.display()
                    ))
                }),
                no_claim: "Assembly explain card displays the retained engine outcome only; unmeasured uncertainty terms render on L0/L1 and never upgrade authority.".into(),
                why_provenance_sets,
                ldfi_cutsets,
                krawczyk_contraction_ratio,
                mondrian_coverage: None,
                ville_e_value: None,
                false_acceptance_count: None,
                dro_cvar_upper_bound: None,
                sos_barrier_margin: None,
                package_merkle_root: last_receipt_hash,
                offline_checker_cmd: Some(format!(
                    "frankensim replay-audit {} {}",
                    path.display(),
                    path.display()
                )),
                hdd_reproducer_cmd: Some(format!(
                    "frankensim run <assembly.fsim> {} --shrink-counterexample",
                    path.display()
                )),
                demo_id: Some("observatory".into()),
            }
        }
        ExplainedRun::Solve(solve_exp) => {
            let (
                engine_outcome,
                nominal_margin,
                margin_unit,
                unmeasured_terms,
                outcome_detail,
                dominant_uncertainties,
                governing,
            ) = summarize_requirements(&solve_exp.requirements, &solve_exp.terms, None);

            let qb = EvaluatedQoiBudget {
                requirements: solve_exp.requirements.clone(),
                terms: solve_exp.terms.clone(),
                krawczyk_contraction_ratio: None,
            };
            let voi_action = governing.filter(|_| engine_outcome == DecisionOutcome::Indeterminate).and_then(|req| {
                let cooling_advice = if !unmeasured_terms.is_empty() {
                    crate::voi_settle::inspect_cooling_budget(
                        &ledger,
                        &solve_exp,
                        None,
                        None,
                        None,
                    )
                    .and_then(|(_, adv, _, _)| adv)
                } else {
                    None
                };
                cooling_advice.or_else(|| recommend_voi_refinement_action(&qb, req))
            });

            let mut why_provenance_sets: Vec<Vec<String>> = Vec::new();
            let last_receipt_hash = solve_exp.stages.last().map(|(_, _, h)| h.clone());
            if let Some(receipt_hex) = &last_receipt_hash
                && let Some(h) = ContentHash::from_hex(receipt_hex)
                && let Ok(Some(why)) = ledger.explain_why_provenance(&h, 8)
            {
                why_provenance_sets = why.minimal_input_sets;
            }

            DecisionCardWitness {
                title: "FrankenSim Solve Explain Decision Card".into(),
                subject: run_id.to_string(),
                engine_outcome,
                unmeasured_terms,
                outcome_detail,
                requires_certified: false,
                nominal_margin,
                margin_unit,
                authority_color: ColorRank::Estimated,
                claim_id: Some(format!("claim:solve:{short_run}")),
                evidence_id: solve_exp
                    .report_content_hash
                    .clone()
                    .or_else(|| last_receipt_hash.clone()),
                policy_id: Some("policy:frankensim-solve-v1".into()),
                trace_id: Some(format!("trace:solve:{}", solve_exp.run)),
                dominant_uncertainties,
                recommended_action: voi_action.or_else(|| {
                    Some(format!(
                        "verify retained package offline via `frankensim package {} {}`",
                        solve_exp.run,
                        path.display()
                    ))
                }),
                no_claim: "Solve explain card displays the retained qoi/report engine outcome only; Estimated authority is preserved and checker pass proves package integrity only.".into(),
                why_provenance_sets,
                ldfi_cutsets: Vec::new(),
                krawczyk_contraction_ratio: None,
                mondrian_coverage: None,
                ville_e_value: None,
                false_acceptance_count: None,
                dro_cvar_upper_bound: None,
                sos_barrier_margin: None,
                package_merkle_root: solve_exp.package_root.clone(),
                offline_checker_cmd: Some(format!(
                    "frankensim package {} {}",
                    solve_exp.run,
                    path.display()
                )),
                hdd_reproducer_cmd: None,
                demo_id: Some("observatory".into()),
            }
        }
        ExplainedRun::ProgramIncomplete {
            program_id,
            stages_committed,
            detail,
        } => DecisionCardWitness {
            title: "FrankenSim Program Explain Decision Card".into(),
            subject: program_id.clone(),
            engine_outcome: DecisionOutcome::RunIncomplete,
            unmeasured_terms: Vec::new(),
            outcome_detail: Some(format!(
                "completed {stages_committed} stage(s); {detail}"
            )),
            requires_certified: false,
            nominal_margin: None,
            margin_unit: "SI".into(),
            authority_color: ColorRank::Estimated,
            claim_id: Some(format!("claim:program:{short_run}")),
            evidence_id: None,
            policy_id: Some("policy:frankensim-program-v1".into()),
            trace_id: Some(format!("trace:program:{program_id}")),
            dominant_uncertainties: Vec::new(),
            recommended_action: Some(format!(
                "resume with `frankensim run <program.fs> {} --resume {program_id}`",
                path.display()
            )),
            no_claim: "FrankenScript program has not completed; no compliance margin is claimed.".into(),
            why_provenance_sets: Vec::new(),
            ldfi_cutsets: Vec::new(),
            krawczyk_contraction_ratio: None,
            mondrian_coverage: None,
            ville_e_value: None,
            false_acceptance_count: None,
            dro_cvar_upper_bound: None,
            sos_barrier_margin: None,
            package_merkle_root: None,
            offline_checker_cmd: None,
            hdd_reproducer_cmd: None,
            demo_id: Some("observatory".into()),
        },
    };

    render_card_output(DecisionCard::new(witness), level, mode, exit::SUCCESS)
}

/// Compute the decision-theoretic min-expected-loss next refinement action (or
/// [`crate::assembly_run::adaptive::IrreducibleUnknownCertificate`] halt) for an
/// evaluated requirement's 8-term uncertainty budget.
fn recommend_voi_refinement_action(
    qb: &EvaluatedQoiBudget,
    req: &fs_report::RequirementReportItem,
) -> Option<String> {
    let mut term_widths: [Option<f64>; 8] = [None; 8];
    for term in qb.terms.iter().filter(|t| t.qoi == req.qoi) {
        let Some(idx) = Uk::ALL.iter().position(|k| k.name() == term.kind) else {
            continue;
        };
        term_widths[idx] = match term.state.as_str() {
            "no-data" => None,
            "negligible" => Some(0.0),
            _ => term.value.filter(|v| v.is_finite() && *v >= 0.0),
        };
    }

    let state = BudgetRefinementState::from_terms(
        req.nominal_margin,
        term_widths,
        EnclosureAuthority::Estimate,
    );
    if !state.verdict.is_indeterminate() {
        return None;
    }

    let model_idx = Uk::ALL
        .iter()
        .position(|k| *k == Uk::ModelForm)
        .unwrap_or(6);
    let param_idx = Uk::ALL
        .iter()
        .position(|k| *k == Uk::Parameters)
        .unwrap_or(4);
    let costs = [
        ActionCostModel {
            action: RefinementAction::PromoteDdEft,
            expected_reduction_fraction: 0.99,
            estimated_wall_s: 0.25,
            available: true,
        },
        ActionCostModel {
            action: RefinementAction::TightenNewton,
            expected_reduction_fraction: 0.90,
            estimated_wall_s: 0.5,
            available: true,
        },
        ActionCostModel {
            action: RefinementAction::HalveDt,
            expected_reduction_fraction: 0.75,
            estimated_wall_s: 2.0,
            available: true,
        },
        ActionCostModel {
            action: RefinementAction::BisectKrawczyk,
            expected_reduction_fraction: 0.50,
            estimated_wall_s: 3.0,
            available: term_widths[param_idx].is_some_and(|w| w > 0.0),
        },
        ActionCostModel {
            action: RefinementAction::RaiseRung,
            expected_reduction_fraction: 0.50,
            estimated_wall_s: 8.0,
            available: term_widths[model_idx].is_some_and(|w| w > 0.0),
        },
    ];

    let (action, expected_loss, cert) =
        select_min_expected_loss_action(&state, &costs, RefinementLossMatrix::default());
    if let Some(cert) = cert {
        Some(format!(
            "irreducible uncertainty certificate ({}): {}",
            state.authority.as_str(),
            cert.reason
        ))
    } else {
        let target = action.target_term().map(Uk::name).unwrap_or("unknown");
        Some(format!(
            "expected-loss VOI next action: `{}` targeting `{target}` (E[L]={expected_loss:.2})",
            action.as_str()
        ))
    }
}

/// The comparisons of a scorecard for a reader: each prediction, what it was compared with, how far off it was, and
/// the start of its run identity, which `vv-harvest --row` takes.
fn scorecard_page(card: &JsonValue) -> String {
    let count = |key: &str| json_get(card, key).and_then(extract_counted_field);
    let items = |value: &JsonValue, key: &str| match json_get(value, key) {
        Some(JsonValue::Array(items)) => items.clone(),
        _ => Vec::new(),
    };
    let mut groups = [
        ("with measurements", Vec::new()),
        ("with an exact formula or another code", Vec::new()),
    ];
    for cell in items(card, "cells") {
        let quantity = json_get(&cell, "qoi")
            .and_then(json_as_str)
            .unwrap_or("?")
            .to_owned();
        for run in items(&cell, "runs") {
            let measured =
                json_get(&run, "compared_with_measurement").and_then(json_as_bool) == Some(true);
            groups[usize::from(!measured)]
                .1
                .push((quantity.clone(), run));
        }
    }
    let mut out = format!(
        "Runs of the solvers compared with a known value: {}, of which {} with measurements.\n",
        count("ledgered_run_records").unwrap_or(0),
        groups[0].1.len(),
    );
    let _ = match extract_scorecard_mondrian_coverage(card) {
        Some(held) => writeln!(
            out,
            "The stated error intervals held for {} % of the measurements.",
            figure(100.0 * held)
        ),
        None => writeln!(
            out,
            "That is too few measurements to say how often a stated error interval holds."
        ),
    };
    if let (Some(run), Some(wrong)) = (
        count("executed_assessments"),
        extract_scorecard_false_accepts(card),
    ) {
        let _ = writeln!(
            out,
            "Cases made to mislead a solver: {run} run, {wrong} answered wrongly without a warning."
        );
    }
    let mut example = None;
    for (title, runs) in &groups {
        if runs.is_empty() {
            continue;
        }
        let _ = writeln!(
            out,
            "\nCompared {title}\n  {:<30} {:>10} {:>16} {:>13}   run",
            "quantity", "solver", "known value", "difference"
        );
        for (quantity, run) in runs {
            let number = |path: &[&str]| json_path(run, path).and_then(json_as_f64);
            let (Some(found), Some(known)) = (number(&["predicted"]), number(&["reference"]))
            else {
                continue;
            };
            let known_text = match number(&["reference_uncertainty", "half_width"]) {
                Some(half) => format!("{} ± {}", figure(known), figure(half)),
                None => figure(known),
            };
            let off = 100.0 * (found - known) / known.abs();
            let off = if !off.is_finite() {
                figure(found - known)
            } else if off.abs() < 0.01 {
                "under 0.01 %".to_owned()
            } else {
                format!("{off:+.2} %")
            };
            let id: String = json_get(run, "run_identity")
                .and_then(json_as_str)
                .unwrap_or("?")
                .chars()
                .take(12)
                .collect();
            let _ = writeln!(
                out,
                "  {quantity:<30} {:>10} {known_text:>16} {off:>13}   {id}",
                figure(found)
            );
            example.get_or_insert(id);
        }
    }
    if let Some(id) = example {
        let _ = writeln!(
            out,
            "\nSolve one of them again:  frankensim vv-harvest --row {id}"
        );
    }
    out
}

/// Execute `frankensim vv-scorecard [<scorecard.json>]`: the comparisons as a page, or with `--explain-level 0..3`
/// (and in JSON) a DecisionCard that shows what the scorecard does not have as `NO-DATA`.
pub(crate) fn run_vv_scorecard_command(
    args: &[String],
    explain_level: Option<ExplainLevel>,
    mode: OutputMode,
) -> CommandOutput {
    let scorecard_path = args
        .first()
        .map(String::as_str)
        .unwrap_or("vv-scorecard.json");
    let raw = match std::fs::read_to_string(scorecard_path) {
        Ok(s) => s,
        Err(err) => {
            let d = Diagnostic::new(
                "vv-scorecard",
                "cli-vv-scorecard-missing",
                format!("failed to read `{scorecard_path}`: {err}"),
                "name the scorecard file; without a name it is vv-scorecard.json in this folder",
            )
            .with_subject(scorecard_path);
            return refusal(mode, exit::INPUT, &d, None);
        }
    };
    let parsed = match JsonValue::parse(&raw) {
        Ok(v) => v,
        Err(err) => {
            let d = Diagnostic::new(
                "vv-scorecard",
                "cli-vv-scorecard-json",
                format!("invalid JSON in `{scorecard_path}`: {err}"),
                "regenerate vv-scorecard.json via `xtask generate-vv-scorecard`",
            )
            .with_subject(scorecard_path);
            return refusal(mode, exit::INPUT, &d, None);
        }
    };
    if explain_level.is_none() && mode == OutputMode::Text {
        return CommandOutput {
            exit_code: exit::SUCCESS,
            stdout: scorecard_page(&parsed),
            stderr: String::new(),
        };
    }

    let ledgered_runs = json_path(&parsed, &["ledgered_run_records"])
        .and_then(json_as_u64)
        .unwrap_or(0);
    let false_accepts = extract_scorecard_false_accepts(&parsed);
    let mondrian = extract_scorecard_mondrian_coverage(&parsed);
    let ville = extract_scorecard_ville_e_value(&parsed);
    let e_process_rejected = json_path(&parsed, &["calibration", "e_process", "any_rejected"])
        .and_then(json_as_bool)
        .unwrap_or(false);
    let conformal_recalibrating =
        json_path(&parsed, &["calibration", "conformal", "recalibrating"])
            .and_then(json_as_bool)
            .unwrap_or(false);
    let measured_runs = json_path(&parsed, &["runs_compared_with_measurements"])
        .and_then(json_as_u64)
        .unwrap_or(0);
    let authority_color = if ledgered_runs > 0
        && mondrian.is_some()
        && false_accepts == Some(0)
        && !e_process_rejected
        && !conformal_recalibrating
    {
        ColorRank::Validated
    } else {
        ColorRank::Estimated
    };
    let recommended_action = if ledgered_runs == 0 {
        Some("populate vv-scorecard.json from real ledgered Level-C runs (bead .28.4)".into())
    } else if false_accepts.is_some_and(|c| c > 0) {
        Some("investigate non-zero adversarial false acceptances before claiming validation".into())
    } else if e_process_rejected || conformal_recalibrating {
        Some("recalibrate conformal / e-process strata after drift alarm via `frankensim vv-harvest`".into())
    } else if mondrian.is_none() {
        Some("compare more runs with measurements".into())
    } else {
        Some("re-verify scorecard integrity via `cargo run -p xtask -- check-vv-scorecard`".into())
    };
    let (engine_outcome, outcome_detail) = if ledgered_runs == 0 {
        (
            DecisionOutcome::Indeterminate,
            Some("0 ledgered runs in scorecard".into()),
        )
    } else if false_accepts.is_some_and(|c| c > 0) {
        (
            DecisionOutcome::Violated,
            Some("non-zero false acceptances on retained adversarial challenges".into()),
        )
    } else if e_process_rejected || conformal_recalibrating {
        (
            DecisionOutcome::Indeterminate,
            Some("e-process drift alarm or conformal recalibration active".into()),
        )
    } else if mondrian.is_none() {
        (
            DecisionOutcome::Indeterminate,
            Some(format!(
                "{measured_runs} of {ledgered_runs} runs are compared with measurements, too few to say how often a stated error interval holds"
            )),
        )
    } else {
        (DecisionOutcome::Satisfied, None)
    };
    let digest_hex = hash_bytes(raw.as_bytes()).to_hex();

    let witness = DecisionCardWitness {
        title: "FrankenSim V&V Empirical Scorecard Decision Card".into(),
        subject: scorecard_path.to_string(),
        engine_outcome,
        unmeasured_terms: Vec::new(),
        outcome_detail,
        requires_certified: false,
        nominal_margin: None,
        margin_unit: "1".into(),
        authority_color,
        claim_id: Some("claim:vv-scorecard:empirical-calibration".into()),
        evidence_id: Some(format!("blake3:{digest_hex}")),
        policy_id: Some("policy:xtask-check-vv-scorecard-v1".into()),
        trace_id: Some(format!("trace:vv-scorecard:{}", &digest_hex[..16])),
        dominant_uncertainties: Vec::new(),
        recommended_action,
        no_claim: "V&V scorecard card strictly reflects retained vv-scorecard.json records; 0 ledgered runs projects INDETERMINATE with explicit NO-DATA slots.".into(),
        why_provenance_sets: vec![vec![scorecard_path.to_string()]],
        ldfi_cutsets: Vec::new(),
        krawczyk_contraction_ratio: None,
        mondrian_coverage: mondrian,
        ville_e_value: ville,
        false_acceptance_count: false_accepts,
        dro_cvar_upper_bound: None,
        sos_barrier_margin: None,
        package_merkle_root: Some(digest_hex),
        offline_checker_cmd: Some("cargo run -p xtask -- check-vv-scorecard".into()),
        hdd_reproducer_cmd: None,
        demo_id: Some("observatory".into()),
    };

    let level = explain_level.unwrap_or(ExplainLevel::Level1Diagnostic);
    render_card_output(DecisionCard::new(witness), level, mode, exit::SUCCESS)
}

/// Text-mode study output may name the run without listing its counts.
fn study_receipt(run_id: &str, ledger_path: &str) -> Option<JsonValue> {
    let hash = ContentHash::from_hex(run_id.strip_prefix("study-")?)?;
    if !Path::new(ledger_path).is_file() {
        return None;
    }
    let ledger = Ledger::open(ledger_path).ok()?;
    let bytes = ledger
        .get_artifact_bounded(&hash, 16 * 1024 * 1024)
        .ok()??;
    let receipt = JsonValue::parse(std::str::from_utf8(&bytes).ok()?).ok()?;
    (receipt.str_field("schema") == Some(crate::study::STUDY_RUN_RECEIPT_SCHEMA)).then_some(receipt)
}

/// Project any executed CLI verb's [`CommandOutput`] (`run`, `solve`, `study`,
/// `cooling-cht`, `kitchen-run`, etc.) into a Galaxy-Brain [`DecisionCard`]
/// rendered at `level` (`0..=3`) when `--explain-level` was requested.
///
/// Strictly honors `.29.1`:
/// - Never scrapes arbitrary `"margin"` / `"safety_margin"` / `"sos_barrier_margin"` into `nominal_margin`.
/// - Never fabricates `-1.0` on non-zero exit codes.
/// - Never upgrades authority to `Verified` from `checker=pass`.
/// - Reports `RUN INCOMPLETE` with completed iteration count and resume hint when budget-paused/cancelled.
pub(crate) fn wrap_command_output_as_decision_card(
    verb: &str,
    subject: &str,
    ledger_hint: Option<&str>,
    output: CommandOutput,
    level: ExplainLevel,
    mode: OutputMode,
) -> CommandOutput {
    let raw = output.stdout.as_str();
    let parsed_json = JsonValue::parse(raw).ok();

    let run_id = parsed_json
        .as_ref()
        .and_then(|v| {
            v.str_field("run")
                .or_else(|| v.str_field("run_id"))
                .map(str::to_owned)
                .or_else(|| json_find_str(v, "run"))
                .or_else(|| json_find_str(v, "run_id"))
                .or_else(|| json_find_str(v, "trace_id"))
        })
        .or_else(|| extract_kv_line(raw, "run"))
        .or_else(|| extract_kv_line(raw, "run_id"));

    // For a completed `run` (assembly or FrankenScript) or `solve`, upgrade directly
    // to the real ledger-backed explain DecisionCard so `--explain-level` displays the
    // exact retained engine outcome, unmeasured terms, VOI actions, and provenance.
    if matches!(verb, "run" | "solve")
        && output.exit_code == exit::SUCCESS
        && let (Some(rid), Some(lpath)) = (&run_id, ledger_hint)
        && let Ok(ledger) = Ledger::open(lpath)
        && load_explained_run(&ledger, rid).is_ok()
    {
        return render_explain_decision_card(rid, Some(Path::new(lpath)), level, mode);
    }

    let krawczyk_contraction_ratio = parsed_json.as_ref().and_then(|v| {
        json_find_f64(v, "krawczyk_contraction_ratio")
            .or_else(|| json_find_f64(v, "krawczyk_ratio"))
    });
    let sos_barrier_margin = parsed_json
        .as_ref()
        .and_then(|v| json_find_f64(v, "sos_barrier_margin"));
    let dro_cvar_upper_bound = parsed_json.as_ref().and_then(|v| {
        json_find_f64(v, "dro_cvar_upper_bound")
            .or_else(|| json_find_f64(v, "dro_cvar_upper_bound_k"))
    });
    let mondrian_coverage = parsed_json.as_ref().and_then(|v| {
        json_find_f64(v, "empirical_coverage").or_else(|| json_find_f64(v, "band_coverage"))
    });
    let ville_e_value = parsed_json.as_ref().and_then(|v| {
        json_find_f64(v, "ville_e_value")
            .or_else(|| json_find_f64(v, "max_log_e_value").map(fs_math::det::exp))
    });
    let false_acceptance_count = parsed_json.as_ref().and_then(|v| {
        json_find_f64(v, "false_acceptance_count")
            .or_else(|| json_find_f64(v, "false_safe_count"))
            .filter(|x| x.is_finite() && *x >= 0.0)
            .map(|x| x as u64)
    });

    let package_root = parsed_json
        .as_ref()
        .and_then(|v| {
            json_find_str(v, "package_merkle_root")
                .or_else(|| json_find_str(v, "package_root"))
                .or_else(|| json_find_str(v, "witness_root"))
        })
        .or_else(|| extract_kv_line(raw, "package_merkle_root"))
        .or_else(|| extract_kv_line(raw, "package_root"));

    let receipt = parsed_json
        .as_ref()
        .and_then(|v| v.get("receipt"))
        .filter(|_| verb == "study");
    let status_str = receipt
        .and_then(|v| v.str_field("status"))
        .map(str::to_owned)
        .or_else(|| {
            parsed_json
                .as_ref()
                .and_then(|v| json_find_str(v, "status"))
        })
        .or_else(|| extract_kv_line(raw, "study_status"))
        .or_else(|| extract_kv_line(raw, "status"));

    // A verdict about a single sample or constraint is not a verdict on the whole study.
    let explicit_outcome_str = if let Some(study) = receipt {
        study
            .str_field("outcome")
            .or_else(|| study.str_field("verdict"))
            .map(str::to_owned)
    } else {
        parsed_json
            .as_ref()
            .and_then(|v| json_find_str(v, "outcome").or_else(|| json_find_str(v, "verdict")))
            .or_else(|| extract_kv_line(raw, "outcome"))
            .or_else(|| extract_kv_line(raw, "verdict"))
    };

    let is_incomplete = output.exit_code == exit::BUDGET
        || output.exit_code == exit::CANCELLED
        || status_str.as_deref().is_some_and(|s| {
            matches!(
                s.to_ascii_lowercase().as_str(),
                "budget-exceeded"
                    | "budget_exceeded"
                    | "budget-exhausted"
                    | "paused"
                    | "cancelled"
                    | "canceled"
            ) || (verb == "study" && s == "running")
        });

    let (engine_outcome, outcome_detail, recommended_action) = if is_incomplete {
        let saved = match (receipt, &run_id, ledger_hint) {
            (None, Some(rid), Some(path)) if verb == "study" => study_receipt(rid, path),
            _ => None,
        };
        let stored = receipt.or(saved.as_ref());
        let detail = stored
            .or(parsed_json.as_ref())
            .and_then(crate::study::progress)
            .unwrap_or_else(|| {
                format!(
                    "`{verb}` stopped before completion (exit {})",
                    output.exit_code
                )
            });
        let resume_action = match (&run_id, ledger_hint) {
            (Some(rid), Some(lpath)) if verb == "study" => stored.map_or_else(
                || format!("resume with `frankensim study --resume {rid} {lpath}`"),
                |v| crate::study::next_step(v, rid, lpath),
            ),
            (Some(rid), Some(lpath)) if verb == "run" => {
                format!("resume with `frankensim run --resume {rid} {lpath}`")
            }
            (Some(rid), Some(lpath)) if verb == "solve" => {
                format!("resume with `frankensim solve --resume {rid} {lpath}`")
            }
            _ => format!("raise budget and resume `{verb}`"),
        };
        (
            DecisionOutcome::RunIncomplete,
            Some(detail),
            Some(resume_action),
        )
    } else if false_acceptance_count.is_some_and(|c| c > 0)
        || explicit_outcome_str
            .as_deref()
            .is_some_and(|s| s.eq_ignore_ascii_case("unsafe"))
    {
        (
            DecisionOutcome::Violated,
            Some(format!("`{verb}` reported a safety or false-acceptance violation")),
            Some(format!("inspect `{verb}` violation details before proceeding")),
        )
    } else if verb == "as-built"
        && output.exit_code == exit::SUCCESS
        && let Some(fit) = parsed_json
            .as_ref()
            .filter(|j| j.str_field("schema") == Some("frankensim.as-built-result.v1"))
    {
        // This applies only to the declared distance at the paired points.
        let (outcome, detail) = match fit.str_field("verdict") {
            Some("fits") => (
                DecisionOutcome::Satisfied,
                "one alignment meets the stated point tolerance",
            ),
            Some("does-not-fit") => (
                DecisionOutcome::Violated,
                "every alignment exceeds the point tolerance",
            ),
            None if matches!(fit.get("tolerance"), Some(JsonValue::Null)) => (
                DecisionOutcome::NotAssessed,
                "no point tolerance was supplied",
            ),
            _ => (
                DecisionOutcome::Indeterminate,
                "the bounds do not settle the point tolerance",
            ),
        };
        (outcome, Some(detail.into()), None)
    } else if output.exit_code == exit::SUCCESS
        && parsed_json
            .as_ref()
            .is_some_and(|j| match (verb, j.str_field("schema")) {
                ("modes", Some("frankensim.modes-result.v1")) => true,
                ("layers", Some("frankensim.layers-result.v1")) => {
                    matches!(j.get("requirements"), Some(JsonValue::Array(rows)) if rows.is_empty())
                }
                _ => false,
            })
    {
        (
            DecisionOutcome::NotAssessed,
            Some("no acceptance limit was specified".into()),
            None,
        )
    } else if let Some(parsed_outcome) = explicit_outcome_str
        .as_deref()
        .and_then(DecisionOutcome::parse_engine_str)
    {
        let detail = (parsed_outcome == DecisionOutcome::Indeterminate)
            .then(|| format!("`{verb}` reported indeterminate outcome"));
        (parsed_outcome, detail, None)
    } else if explicit_outcome_str
        .as_deref()
        .is_some_and(|s| matches!(s.to_ascii_lowercase().as_str(), "safe" | "warning"))
    {
        (
            DecisionOutcome::NotAssessed,
            Some(format!("`{verb}` evaluated a point/trajectory barrier, not a full compliance budget")),
            None,
        )
    } else if output.exit_code != exit::SUCCESS {
        (
            DecisionOutcome::Indeterminate,
            Some(format!(
                "`{verb}` exited with code {} without a compliance decision",
                output.exit_code
            )),
            Some(format!("inspect `{verb}` refusal diagnostics")),
        )
    } else {
        (
            DecisionOutcome::Indeterminate,
            Some(format!("no engine compliance outcome recorded by `{verb}`")),
            None,
        )
    };

    let claim_id = parsed_json
        .as_ref()
        .and_then(|v| json_find_str(v, "claim_id"))
        .or_else(|| Some(format!("claim:{verb}:{}", short_digest(subject))));
    let evidence_id = parsed_json
        .as_ref()
        .and_then(|v| json_find_str(v, "evidence_id"))
        .or_else(|| package_root.clone())
        .or_else(|| Some(format!("blake3:{}", hash_bytes(raw.as_bytes()).to_hex())));
    let policy_id = parsed_json
        .as_ref()
        .and_then(|v| json_find_str(v, "policy_id"))
        .or_else(|| Some(format!("policy:frankensim-{verb}-v1")));
    let trace_id = parsed_json
        .as_ref()
        .and_then(|v| json_find_str(v, "trace_id"))
        .or_else(|| run_id.as_ref().map(|r| format!("trace:{verb}:{r}")))
        .or_else(|| Some(format!("trace:{verb}:{}", short_digest(raw))));

    // Only surface `nominal_margin` when the engine explicitly recorded a requirement
    // `nominal_margin` AND the run is not incomplete. Never scrape arbitrary `margin`
    // or `sos_barrier_margin` fields, and never fabricate `-1.0`.
    let nominal_margin = if is_incomplete {
        None
    } else if let Some(study) = receipt {
        study.f64_field("nominal_margin")
    } else {
        parsed_json
            .as_ref()
            .and_then(|v| json_find_f64(v, "nominal_margin"))
    };

    // Checker pass proves package integrity only — never promote authority to `Verified`.
    let authority_color = ColorRank::Estimated;

    let demo_id = infer_demo_id(verb, subject);
    let offline_checker_cmd = match (&run_id, ledger_hint) {
        (Some(_), Some(lpath)) if verb == "run" || verb == "study" => {
            Some(format!("frankensim replay-audit {lpath} {lpath}"))
        }
        (Some(rid), Some(lpath)) => Some(format!("frankensim package {rid} {lpath}")),
        _ => None,
    };
    let hdd_reproducer_cmd = if verb == "run" {
        Some(format!(
            "frankensim run {subject} {} --shrink-counterexample",
            ledger_hint.unwrap_or("<ledger.db>")
        ))
    } else {
        None
    };

    let mut why_sets = Vec::new();
    if !subject.trim().is_empty() {
        why_sets.push(vec![subject.to_string()]);
    }

    let witness = DecisionCardWitness {
        title: format!("FrankenSim `{verb}` Decision Card"),
        subject: subject.to_string(),
        engine_outcome,
        unmeasured_terms: Vec::new(),
        outcome_detail,
        requires_certified: false,
        nominal_margin,
        margin_unit: "SI".into(),
        authority_color,
        claim_id,
        evidence_id,
        policy_id,
        trace_id,
        dominant_uncertainties: Vec::new(),
        recommended_action: recommended_action.or_else(|| {
            if let Some(cmd) = &offline_checker_cmd {
                Some(format!("verify sealed witness offline via `{cmd}`"))
            } else {
                Some(
                    "pass `--ledger <path.db>` to seal a format-9 fs-package verifiable offline by fs-checker"
                        .to_string(),
                )
            }
        }),
        no_claim: format!(
            "DecisionCard projects the real `{verb}` execution witness only; checker pass proves package integrity only, and uncomputed metrics render explicit NO-DATA."
        ),
        why_provenance_sets: why_sets,
        ldfi_cutsets: Vec::new(),
        krawczyk_contraction_ratio,
        mondrian_coverage,
        ville_e_value,
        false_acceptance_count,
        dro_cvar_upper_bound,
        sos_barrier_margin,
        package_merkle_root: package_root,
        offline_checker_cmd,
        hdd_reproducer_cmd,
        demo_id,
    };

    render_card_output(DecisionCard::new(witness), level, mode, output.exit_code)
}

fn render_card_output(
    card: DecisionCard,
    level: ExplainLevel,
    mode: OutputMode,
    exit_code: u8,
) -> CommandOutput {
    let stdout = match mode {
        OutputMode::Text => card.render_markdown(level),
        OutputMode::Json => format!("{}\n", card.render_json(level)),
    };
    CommandOutput {
        exit_code,
        stdout,
        stderr: String::new(),
    }
}

fn short_digest(s: &str) -> String {
    let hex = hash_bytes(s.as_bytes()).to_hex();
    hex[..12].to_string()
}

fn infer_demo_id(verb: &str, subject: &str) -> Option<String> {
    let low = format!("{verb} {subject}").to_ascii_lowercase();
    if low.contains("kitchen") {
        Some("kitchen-lab".into())
    } else if low.contains("wright") || low.contains("flyer") {
        Some("wright-flyer".into())
    } else if low.contains("watch") || low.contains("escapement") {
        Some("pocket-watch".into())
    } else if low.contains("turbine") || low.contains("steam") {
        Some("steam-turbine".into())
    } else if low.contains("piano") || low.contains("instrument") {
        Some("instrument-lab".into())
    } else {
        Some("observatory".into())
    }
}

fn extract_kv_line(text: &str, key: &str) -> Option<String> {
    let prefix = format!("{key}=");
    for line in text.lines() {
        if let Some(rest) = line.trim().strip_prefix(&prefix) {
            let trimmed = rest.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

fn json_get<'a>(val: &'a JsonValue, key: &str) -> Option<&'a JsonValue> {
    let JsonValue::Object(entries) = val else {
        return None;
    };
    entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn json_path<'a>(mut val: &'a JsonValue, path: &[&str]) -> Option<&'a JsonValue> {
    for seg in path {
        val = json_get(val, seg)?;
    }
    Some(val)
}

fn json_as_str(val: &JsonValue) -> Option<&str> {
    match val {
        JsonValue::Str(s) => Some(s.as_str()),
        _ => None,
    }
}

fn json_as_bool(val: &JsonValue) -> Option<bool> {
    match val {
        JsonValue::Bool(b) => Some(*b),
        _ => None,
    }
}

fn json_as_f64(val: &JsonValue) -> Option<f64> {
    match val {
        JsonValue::Number { value, .. } if value.is_finite() => Some(*value),
        JsonValue::Object(_) => json_get(val, "display")
            .and_then(json_as_str)
            .and_then(|s| s.trim().parse::<f64>().ok())
            .filter(|n| n.is_finite()),
        _ => None,
    }
}

fn json_as_u64(val: &JsonValue) -> Option<u64> {
    json_as_f64(val).and_then(|n| {
        if n >= 0.0 && n.fract() == 0.0 {
            Some(n as u64)
        } else {
            None
        }
    })
}

fn extract_counted_field(val: &JsonValue) -> Option<u64> {
    if let Some(n) = json_as_u64(val) {
        return Some(n);
    }
    if json_get(val, "status").and_then(json_as_str) == Some("counted") {
        return json_get(val, "count").and_then(json_as_u64);
    }
    None
}

fn extract_scorecard_false_accepts(parsed: &JsonValue) -> Option<u64> {
    json_path(parsed, &["false_acceptance_total"])
        .and_then(extract_counted_field)
        .or_else(|| {
            json_path(parsed, &["adversarial", "false_acceptance_count"])
                .and_then(extract_counted_field)
        })
        .or_else(|| json_path(parsed, &["false_acceptance_count"]).and_then(extract_counted_field))
}

fn extract_scorecard_mondrian_coverage(parsed: &JsonValue) -> Option<f64> {
    json_path(parsed, &["calibration", "conformal", "empirical_coverage"])
        .and_then(json_as_f64)
        .or_else(|| {
            let ic = json_path(parsed, &["interval_coverage"])?;
            (json_get(ic, "status").and_then(json_as_str) == Some("calibrated"))
                .then(|| json_get(ic, "empirical_coverage").and_then(json_as_f64))
                .flatten()
        })
        .or_else(|| json_path(parsed, &["mondrian_coverage"]).and_then(json_as_f64))
}

fn extract_scorecard_ville_e_value(parsed: &JsonValue) -> Option<f64> {
    json_path(parsed, &["calibration", "e_process", "max_log_e_value"])
        .and_then(json_as_f64)
        .map(fs_math::det::exp)
        .filter(|v| v.is_finite())
        .or_else(|| json_path(parsed, &["ville_e_value"]).and_then(json_as_f64))
}

fn json_find_str(val: &JsonValue, key: &str) -> Option<String> {
    match val {
        JsonValue::Object(entries) => {
            for (k, v) in entries {
                if k == key
                    && let JsonValue::Str(s) = v
                    && !s.trim().is_empty()
                {
                    return Some(s.clone());
                }
                if let Some(found) = json_find_str(v, key) {
                    return Some(found);
                }
            }
            None
        }
        JsonValue::Array(items) => items.iter().find_map(|i| json_find_str(i, key)),
        _ => None,
    }
}

fn json_find_f64(val: &JsonValue, key: &str) -> Option<f64> {
    match val {
        JsonValue::Object(entries) => {
            for (k, v) in entries {
                if k == key
                    && let JsonValue::Number { value: n, .. } = v
                    && n.is_finite()
                {
                    return Some(*n);
                }
                if let Some(found) = json_find_f64(v, key) {
                    return Some(found);
                }
            }
            None
        }
        JsonValue::Array(items) => items.iter().find_map(|i| json_find_f64(i, key)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::path::PathBuf;

    #[test]
    fn strip_explain_level_flag_parses_and_rejects_invalid_levels() {
        let (lvl, rest) = strip_explain_level_flag([
            OsString::from("explain"),
            OsString::from("--explain-level"),
            OsString::from("2"),
            OsString::from("abc"),
        ])
        .expect("parse level 2");
        assert_eq!(lvl, Some(ExplainLevel::Level2MathWitness));
        assert_eq!(rest, vec![OsString::from("explain"), OsString::from("abc")]);

        let (lvl_eq, _) =
            strip_explain_level_flag([OsString::from("--explain-level=3")]).expect("parse =3");
        assert_eq!(lvl_eq, Some(ExplainLevel::Level3CryptographicReplay));

        let err = strip_explain_level_flag([OsString::from("--explain-level=9")])
            .expect_err("level 9 must fail");
        assert_eq!(err.code, "cli-invalid-explain-level");
    }

    #[test]
    fn all_ten_flagship_apps_have_valid_claim_linked_demo_yaml_manifests() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let expected_apps = [
            "wright-flyer",
            "pocket-watch",
            "steam-turbine",
            "kitchen-web",
            "kitchen-studio",
            "kitchen-lab",
            "kitchen-explorer",
            "instrument-lab",
            "instrument-explorer",
            "observatory",
        ];
        let mut seen_demo_ids = BTreeSet::new();
        let mut seen_claim_ids = BTreeSet::new();

        for app in expected_apps {
            let p = root.join("apps").join(app).join("demo.yaml");
            let text = std::fs::read_to_string(&p)
                .unwrap_or_else(|e| panic!("missing or unreadable {}: {e}", p.display()));
            for req_key in [
                "demo_id:",
                "claim_id:",
                "evidence_id:",
                "policy_id:",
                "trace_id:",
                "verify_cmd:",
                "no_claim:",
            ] {
                assert!(
                    text.contains(req_key),
                    "{} missing required key `{req_key}`",
                    p.display()
                );
            }
            let demo_id = text
                .lines()
                .find_map(|l| l.trim().strip_prefix("demo_id:").map(str::trim))
                .expect("demo_id line");
            let claim_id = text
                .lines()
                .find_map(|l| l.trim().strip_prefix("claim_id:").map(str::trim))
                .expect("claim_id line");
            assert!(
                seen_demo_ids.insert(demo_id.to_string()),
                "duplicate demo_id `{demo_id}`"
            );
            assert!(
                seen_claim_ids.insert(claim_id.to_string()),
                "duplicate claim_id `{claim_id}`"
            );
        }
        assert_eq!(seen_demo_ids.len(), 10);
        assert_eq!(seen_claim_ids.len(), 10);
    }

    #[test]
    fn cli_explain_levels_0_to_3_work_on_real_assembly_run_and_vv_scorecard() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let tmp = std::env::temp_dir().join(format!("fs_g12_explain_test_{}", std::process::id()));
        std::fs::create_dir_all(&tmp).expect("create temp dir");
        let ledger = tmp.join("g12.db");
        let assembly = root.join("examples/assemblies/steel316_heated_bar.fsim");
        let mat_pack = root.join("examples/system/steel316/stainless-316-nasa.fsmcdpk");

        // 1. Run real assembly and get its run_id.
        let run_out = crate::run([
            "run".into(),
            assembly.to_string_lossy().into_owned(),
            ledger.to_string_lossy().into_owned(),
            "--materials".into(),
            mat_pack.to_string_lossy().into_owned(),
        ]);
        assert_eq!(
            run_out.exit_code,
            exit::SUCCESS,
            "stderr={}",
            run_out.stderr
        );
        let run_id = extract_kv_line(&run_out.stdout, "run").expect("run id present");

        // 2. Render L0..L3 via `frankensim explain <run-id> <ledger.db> --explain-level N`.
        for lvl in 0..=3u8 {
            let out = crate::run([
                "explain".into(),
                run_id.clone(),
                ledger.to_string_lossy().into_owned(),
                "--explain-level".into(),
                lvl.to_string(),
            ]);
            assert_eq!(
                out.exit_code,
                exit::SUCCESS,
                "level {lvl} failed: {}",
                out.stderr
            );
            assert!(
                out.stdout.contains("**[L0 "),
                "missing L0 header at level {lvl}"
            );
            if lvl == 0 {
                assert!(
                    out.stdout.len() <= fs_report::MAX_LEVEL0_BYTES,
                    "L0 exceeded 512 B cap"
                );
            }
            if lvl >= 1 {
                assert!(out.stdout.contains("### L1 Diagnostic Attribution"));
            }
            if lvl >= 2 {
                assert!(
                    out.stdout
                        .contains("### L2 Mathematical & Provenance Witness")
                );
                assert!(out.stdout.contains("NO-DATA"));
            }
            if lvl == 3 {
                assert!(out.stdout.contains("### L3 Offline Cryptographic Replay"));
                assert!(out.stdout.contains("frankensim replay-audit"));
            }
        }

        // 3. Render `--json --explain-level 3` containing all 4 levels in structured JSON.
        let json_out = crate::run([
            "--json".into(),
            "explain".into(),
            run_id.clone(),
            ledger.to_string_lossy().into_owned(),
            "--explain-level".into(),
            "3".into(),
        ]);
        assert_eq!(json_out.exit_code, exit::SUCCESS);
        assert!(
            json_out
                .stdout
                .contains("\"schema\":\"frankensim.report.decision-card.v1\"")
        );
        assert!(json_out.stdout.contains("\"explain_level\":3"));
        assert!(json_out.stdout.contains("\"offline_checker_cmd\":"));

        // 4. Render `frankensim vv-scorecard <path> --explain-level 2`.
        let sc_path = root.join("vv-scorecard.json");
        let sc_out = crate::run([
            "vv-scorecard".into(),
            sc_path.to_string_lossy().into_owned(),
            "--explain-level".into(),
            "2".into(),
        ]);
        assert_eq!(sc_out.exit_code, exit::SUCCESS, "stderr={}", sc_out.stderr);
        assert!(
            sc_out
                .stdout
                .contains("claim:vv-scorecard:empirical-calibration")
        );
        assert!(sc_out.stdout.contains("NO-DATA"));
    }

    #[test]
    fn explain_card_wires_voi_expected_loss_irreducible_cert_ldfi_and_live_run_ledger() {
        use fs_report::{BudgetTermItem, RequirementReportItem};

        // 1. Numerical-dominated indeterminate budget selects exact VOI min-expected-loss action.
        let req = RequirementReportItem {
            id: "r_temp".into(),
            qoi: "tip.max".into(),
            region: "tip".into(),
            effective_limit: 400.0,
            required_margin: 0.0,
            nominal_margin: 2.0,
            unit: "K".into(),
            outcome: "indeterminate".into(),
            unmeasured_terms: Vec::new(),
            decision_headroom: Some(0.5),
        };
        let make_term = |kind: &str, state: &str, value: Option<f64>| BudgetTermItem {
            qoi: "tip.max".into(),
            kind: kind.into(),
            state: state.into(),
            value,
            reason: "test".into(),
            owner: "test".into(),
        };
        let num_qb = EvaluatedQoiBudget {
            requirements: vec![req.clone()],
            terms: vec![
                make_term("roundoff", "negligible", Some(0.0)),
                make_term("solver-algebraic", "measured", Some(3.0)),
                make_term("discretization", "measured", Some(0.5)),
                make_term("geometry", "negligible", Some(0.0)),
                make_term("parameters", "negligible", Some(0.0)),
                make_term("boundary-conditions", "negligible", Some(0.0)),
                make_term("model-form", "negligible", Some(0.0)),
                make_term("measurement", "negligible", Some(0.0)),
            ],
            krawczyk_contraction_ratio: None,
        };
        let num_rec = recommend_voi_refinement_action(&num_qb, &req)
            .expect("indeterminate numerical budget recommends VOI action");
        assert!(
            num_rec.contains("expected-loss VOI next action: `tighten_newton`"),
            "expected tighten_newton VOI recommendation, got: {num_rec}"
        );

        // 2. Unstated physical uncertainty emits an IrreducibleUnknownCertificate instead of futile refinement.
        let phys_qb = EvaluatedQoiBudget {
            requirements: vec![req.clone()],
            terms: vec![
                make_term("roundoff", "negligible", Some(0.0)),
                make_term("solver-algebraic", "measured", Some(0.2)),
                make_term("discretization", "measured", Some(0.2)),
                make_term("geometry", "no-data", None),
                make_term("parameters", "negligible", Some(0.0)),
                make_term("boundary-conditions", "negligible", Some(0.0)),
                make_term("model-form", "negligible", Some(0.0)),
                make_term("measurement", "negligible", Some(0.0)),
            ],
            krawczyk_contraction_ratio: None,
        };
        let phys_rec = recommend_voi_refinement_action(&phys_qb, &req)
            .expect("unstated physical budget emits irreducible certificate");
        assert!(
            phys_rec.contains("irreducible uncertainty certificate (Estimate)"),
            "expected irreducible certificate, got: {phys_rec}"
        );

        // 3. Live `frankensim run ... --explain-level 2` delegates to the retained ledger card.
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let tmp = std::env::temp_dir().join(format!("fs_g12_live_run_card_{}", std::process::id()));
        std::fs::create_dir_all(&tmp).expect("create temp dir");
        let ledger = tmp.join("live_run_card.db");
        let assembly = root.join("examples/assemblies/steel316_heated_bar.fsim");
        let mat_pack = root.join("examples/system/steel316/stainless-316-nasa.fsmcdpk");

        let run_card = crate::run([
            "--json".into(),
            "run".into(),
            assembly.to_string_lossy().into_owned(),
            ledger.to_string_lossy().into_owned(),
            "--materials".into(),
            mat_pack.to_string_lossy().into_owned(),
            "--explain-level".into(),
            "2".into(),
        ]);
        assert_eq!(run_card.exit_code, exit::SUCCESS, "stderr={}", run_card.stderr);
        assert!(
            run_card.stdout.contains("\"claim_id\":\"claim:assembly:"),
            "live run --explain-level 2 must upgrade to ledger-backed assembly DecisionCard: {}",
            run_card.stdout
        );
        assert!(
            run_card.stdout.contains("Cannot tell yet:")
                || run_card.stdout.contains("irreducible uncertainty certificate")
                || run_card.stdout.contains("expected-loss VOI next action")
                || run_card.stdout.contains("frankensim replay-audit"),
            "missing VOI/replay recommendation: {}",
            run_card.stdout
        );

        // 4. `study --explain-level 2` surfaces real DRO-CVaR upper bound from JSON output.
        let study_out = CommandOutput {
            exit_code: exit::SUCCESS,
            stdout: r#"{"study":"uq_demo","run":"study-deadbeef","dro_cvar_upper_bound":361.25}"#
                .into(),
            stderr: String::new(),
        };
        let wrapped = wrap_command_output_as_decision_card(
            "study",
            "uq_demo.fsim",
            Some("/tmp/study.db"),
            study_out,
            ExplainLevel::Level2MathWitness,
            OutputMode::Json,
        );
        assert_eq!(wrapped.exit_code, exit::SUCCESS);
        assert!(
            wrapped.stdout.contains("361.25"),
            "study DecisionCard must preserve dro_cvar_upper_bound: {}",
            wrapped.stdout
        );
    }

    #[test]
    fn vv_scorecard_parses_real_nested_schema_and_demotes_on_eprocess_or_empty() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let sc_path = root.join("vv-scorecard.json");

        // 1. The tracked scorecard has too few measurements for a coverage figure, so its card claims none.
        let real_out = crate::run([
            "--json".into(),
            "vv-scorecard".into(),
            sc_path.to_string_lossy().into_owned(),
            "--explain-level".into(),
            "2".into(),
        ]);
        assert_eq!(real_out.exit_code, exit::SUCCESS, "stderr={}", real_out.stderr);
        assert!(
            real_out.stdout.contains("\"verdict\":\"INDETERMINATE\""),
            "without a coverage figure nothing is satisfied: {}",
            real_out.stdout
        );
        assert!(
            real_out.stdout.contains("\"authority\":\"Estimated\""),
            "without a coverage figure nothing is validated: {}",
            real_out.stdout
        );
        assert!(
            real_out.stdout.contains("\"false_acceptance_count\":0"),
            "live vv-scorecard must extract nested false_acceptance_total.count=0: {}",
            real_out.stdout
        );
        assert!(
            real_out
                .stdout
                .contains("\"mondrian_coverage\":\"NO-DATA\""),
            "a missing coverage figure is shown as missing: {}",
            real_out.stdout
        );
        assert!(
            real_out.stdout.contains("\"ville_e_value\":\"1.0000\""),
            "live vv-scorecard must extract exp(calibration.e_process.max_log_e_value): {}",
            real_out.stdout
        );

        let tmp = std::env::temp_dir().join(format!("fs_vv_card_nested_{}", std::process::id()));
        std::fs::create_dir_all(&tmp).expect("create temp dir");

        // 2. E-process drift rejection MUST demote authority to Estimated even with 0 false acceptances.
        let drift_path = tmp.join("drift_vv.json");
        std::fs::write(
            &drift_path,
            r#"{
  "ledgered_run_records": 12,
  "false_acceptance_total": {"status": "counted", "count": 0},
  "calibration": {
    "conformal": {"empirical_coverage": {"display": "0.92"}, "recalibrating": false},
    "e_process": {"max_log_e_value": {"display": "3.2"}, "any_rejected": true}
  }
}"#,
        )
        .expect("write drift scorecard");
        let drift_out = crate::run([
            "--json".into(),
            "vv-scorecard".into(),
            drift_path.to_string_lossy().into_owned(),
            "--explain-level".into(),
            "2".into(),
        ]);
        assert_eq!(drift_out.exit_code, exit::SUCCESS);
        assert!(
            drift_out.stdout.contains("\"authority\":\"Estimated\""),
            "e-process rejection must demote Validated -> Estimated: {}",
            drift_out.stdout
        );
        assert!(
            drift_out.stdout.contains("recalibrate"),
            "e-process rejection must recommend recalibration: {}",
            drift_out.stdout
        );
        assert!(drift_out.stdout.contains("\"mondrian_coverage\":\"0.9200\""));

        // The same scorecard without the alarm is satisfied and validated, so the alarm alone decided.
        let calm = std::fs::read_to_string(&drift_path)
            .expect("read drift scorecard")
            .replace("\"any_rejected\": true", "\"any_rejected\": false");
        let calm_path = tmp.join("calm_vv.json");
        std::fs::write(&calm_path, calm).expect("write calm scorecard");
        let calm_out = crate::run([
            "--json".into(),
            "vv-scorecard".into(),
            calm_path.to_string_lossy().into_owned(),
            "--explain-level".into(),
            "2".into(),
        ]);
        assert!(
            calm_out.stdout.contains("\"verdict\":\"SATISFIED\""),
            "{}",
            calm_out.stdout
        );
        assert!(
            calm_out.stdout.contains("\"authority\":\"Validated\""),
            "{}",
            calm_out.stdout
        );

        // 3. Unpopulated 0-run scorecard stays strictly INDETERMINATE with explicit NO-DATA slots.
        let empty_path = tmp.join("empty_vv.json");
        std::fs::write(
            &empty_path,
            r#"{"ledgered_run_records":0,"false_acceptance_total":{"status":"no-data"}}"#,
        )
        .expect("write empty scorecard");
        let empty_out = crate::run([
            "--json".into(),
            "vv-scorecard".into(),
            empty_path.to_string_lossy().into_owned(),
            "--explain-level".into(),
            "2".into(),
        ]);
        assert_eq!(empty_out.exit_code, exit::SUCCESS);
        assert!(empty_out.stdout.contains("\"verdict\":\"INDETERMINATE\""));
        assert!(empty_out.stdout.contains("\"authority\":\"Estimated\""));
        assert!(empty_out.stdout.contains("\"false_acceptance_count\":\"NO-DATA\""));
        assert!(empty_out.stdout.contains("\"mondrian_coverage\":\"NO-DATA\""));
        assert!(empty_out.stdout.contains("\"ville_e_value\":\"NO-DATA\""));
    }

    /// The page names each comparison with its error and the run to solve again, measurements first.
    #[test]
    fn a_scorecard_reads_as_a_page_of_comparisons() {
        let card = r#"{"ledgered_run_records": 2, "executed_assessments": 4,
            "false_acceptance_total": {"status": "counted", "count": 1},
            "cells": [
              {"qoi": "flux", "runs": [{"compared_with_measurement": false, "run_identity": "aaaaaaaaaaaabbbb",
                "predicted": {"display": "2"}, "reference": {"display": "2"}}]},
              {"qoi": "nusselt", "runs": [{"compared_with_measurement": true, "run_identity": "ccccccccccccdddd",
                "predicted": {"display": "4.4"}, "reference": {"display": "4"},
                "reference_uncertainty": {"status": "bounded", "half_width": {"display": "0.15"}}}]}]}"#;
        let page = scorecard_page(&JsonValue::parse(card).expect("card"));
        assert_eq!(
            page,
            "\
Runs of the solvers compared with a known value: 2, of which 1 with measurements.
That is too few measurements to say how often a stated error interval holds.
Cases made to mislead a solver: 4 run, 1 answered wrongly without a warning.

Compared with measurements
  quantity                           solver      known value    difference   run
  nusselt                               4.4         4 ± 0.15      +10.00 %   cccccccccccc

Compared with an exact formula or another code
  quantity                           solver      known value    difference   run
  flux                                    2                2  under 0.01 %   aaaaaaaaaaaa

Solve one of them again:  frankensim vv-harvest --row cccccccccccc
"
        );
        // The tracked scorecard: one line for each of its runs, and no verdict about the solvers as a whole.
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../vv-scorecard.json");
        let shown = crate::run(["vv-scorecard".into(), path.to_string_lossy().into_owned()]);
        assert_eq!(shown.exit_code, exit::SUCCESS, "{}", shown.stderr);
        let runs = JsonValue::parse(&std::fs::read_to_string(&path).expect("scorecard"))
            .ok()
            .and_then(|card| json_get(&card, "ledgered_run_records").and_then(json_as_u64));
        let lines = shown
            .stdout
            .lines()
            .filter(|line| line.contains(" %   "))
            .count();
        assert_eq!(Some(lines as u64), runs, "{}", shown.stdout);
        assert!(!shown.stdout.contains("SATISFIED"), "{}", shown.stdout);
    }

    #[test]
    fn engine_verdict_honesty_enforces_indeterminate_steel316_and_run_incomplete_study() {
        use fs_report::ProjectedVerdict;

        // 1. Live `steel316_heated_bar.fsim` has 6 unmeasured uncertainty terms and engine outcome
        //    `indeterminate` — MUST render `[L0 INDETERMINATE]` naming unmeasured terms (NEVER COMPLIANT!).
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let tmp = std::env::temp_dir().join(format!("fs_29_1_honesty_{}", std::process::id()));
        std::fs::create_dir_all(&tmp).expect("create temp dir");
        let ledger = tmp.join("steel316.db");
        let assembly = root.join("examples/assemblies/steel316_heated_bar.fsim");
        let mat_pack = root.join("examples/system/steel316/stainless-316-nasa.fsmcdpk");

        let run_l0 = crate::run([
            "--explain-level".into(),
            "0".into(),
            "run".into(),
            assembly.to_string_lossy().into_owned(),
            ledger.to_string_lossy().into_owned(),
            "--materials".into(),
            mat_pack.to_string_lossy().into_owned(),
        ]);
        assert_eq!(run_l0.exit_code, exit::SUCCESS, "stderr={}", run_l0.stderr);
        assert!(
            run_l0.stdout.contains("[L0 INDETERMINATE]"),
            "steel316_heated_bar must render INDETERMINATE on L0: {}",
            run_l0.stdout
        );
        assert!(
            run_l0.stdout.contains("unmeasured=["),
            "steel316_heated_bar L0 must name unmeasured terms: {}",
            run_l0.stdout
        );

        // 2. Budget-interrupted study (exit 6) MUST render `[L0 RUN INCOMPLETE]` with
        //    `margin=NO-DATA` (NEVER `NON-COMPLIANT` or `-1.0000 SI`) and a resume command!
        let paused_study = CommandOutput {
            exit_code: exit::BUDGET,
            stdout: r#"{"command":"study","status":"budget-exceeded","run":"study-abc123","receipt":{"iterations_completed":1,"target_iterations":8}}"#
                .into(),
            stderr: String::new(),
        };
        let paused_l0 = wrap_command_output_as_decision_card(
            "study",
            "examples/marquee/bracket-2d.fsim",
            Some("/tmp/bracket.db"),
            paused_study,
            ExplainLevel::Level0Executive,
            OutputMode::Text,
        );
        assert_eq!(paused_l0.exit_code, exit::BUDGET);
        assert!(
            paused_l0.stdout.contains("[L0 RUN INCOMPLETE]"),
            "interrupted study must say RUN INCOMPLETE: {}",
            paused_l0.stdout
        );
        assert!(
            paused_l0.stdout.contains("margin=NO-DATA")
                && !paused_l0.stdout.contains("-1.0000"),
            "interrupted study must never fabricate -1.0 margin: {}",
            paused_l0.stdout
        );
        assert!(
            paused_l0.stdout.contains("completed 1/8 iterations")
                && paused_l0.stdout.contains("frankensim study --resume study-abc123 /tmp/bracket.db"),
            "interrupted study must show completed iterations and resume hint: {}",
            paused_l0.stdout
        );

        // 3. Non-contracting Krawczyk witness (r >= 1.0) still demotes a Satisfied card to INDETERMINATE.
        let card_ok = DecisionCard::new(DecisionCardWitness {
            title: "Krawczyk Gate Test".into(),
            subject: "cond-1d".into(),
            engine_outcome: DecisionOutcome::Satisfied,
            unmeasured_terms: Vec::new(),
            outcome_detail: None,
            requires_certified: false,
            nominal_margin: Some(10.0),
            margin_unit: "W".into(),
            authority_color: ColorRank::Estimated,
            claim_id: None,
            evidence_id: None,
            policy_id: None,
            trace_id: None,
            dominant_uncertainties: Vec::new(),
            recommended_action: None,
            no_claim: "test".into(),
            why_provenance_sets: Vec::new(),
            ldfi_cutsets: Vec::new(),
            krawczyk_contraction_ratio: Some(0.25),
            mondrian_coverage: None,
            ville_e_value: None,
            false_acceptance_count: None,
            dro_cvar_upper_bound: None,
            sos_barrier_margin: None,
            package_merkle_root: None,
            offline_checker_cmd: None,
            hdd_reproducer_cmd: None,
            demo_id: None,
        });
        assert_eq!(card_ok.project_verdict(), ProjectedVerdict::Satisfied);
        let mut w_bad = card_ok.witness;
        w_bad.krawczyk_contraction_ratio = Some(1.0);
        assert_eq!(
            DecisionCard::new(w_bad).project_verdict(),
            ProjectedVerdict::Indeterminate
        );
    }
}
