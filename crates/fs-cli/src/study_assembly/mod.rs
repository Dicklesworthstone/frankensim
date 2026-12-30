//! Generic assembly design & uncertainty studies (`frankensim study <study.fsim>`,
//! bead `frankensim-rc-1109-root-3gc12.11.12`).
//!
//! Runs over ANY admitted `.fsim` assembly through `assembly_run`, `fs-system`
//! discrete adjoints (`System::trajectory_adjoint_to` / `step_sensitivity_adjoint`),
//! `fs-adjoint::verify::verify_gradient`, `fs-dfo`'s Nelder-Mead simplex (`simplex`),
//! and `fs-uq` (`LhsExecution`, `QmcExecution`, `estimate_probability_anytime`),
//! retaining iterates, resume checkpoints, reports, optimum 8-term verdict tables,
//! and format-9 `EvidencePackage`s in the shared study ledger format.

mod adjoint;
pub(crate) mod dro_cvar;
mod engine;
mod eval;
pub(super) mod found;
pub(crate) mod galois_symmetry;
mod goodhart;
pub(crate) mod multifidelity;
mod simplex;
mod spec;

pub(crate) use self::multifidelity::{PruneOptions, compare_study_runs};

use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use fs_blake3::{ContentHash, hash_bytes};
use fs_evidence::uncertainty::RequirementRelation;
use fs_fsim::codec::{PackCatalog, admit_assembly_source};
use fs_ledger::{EdgeRole, FiveExplicits, Ledger, LedgerError, OpOutcome};
use fs_package::{Claim, EvidencePackage, Provenance};

use crate::assembly_run::ASSEMBLY_SOURCE_KIND;
use crate::cards::CardPackKind;
use crate::json_read::JsonValue;
use crate::study::{
    STUDY_OP_END_T, STUDY_OP_START_T, STUDY_RUN_RECEIPT_SCHEMA, record_study_wall_s,
    resolve_study_wall_s, retained_study_receipts,
};
use crate::{
    CommandOutput, Diagnostic, MAX_PROJECT_BYTES, OutputMode, exit, push_json_string, refusal,
};

use self::adjoint::{ProbeGradientVerification, VerifiedGradientRecord};
use self::engine::{
    BudgetSummary, DesignCheckpoint, DesignIterate, DesignRunOutcome, DfoReplayEntry, KktState,
    RejectedTrial, UQ_SEMANTICS_VERSION, UqCheckpoint, UqRunOutcome, run_design_study,
    run_uncertainty_study_resuming, same_design_point, validate_design_checkpoint,
    verify_uq_checkpoint_for_resume,
};
use self::eval::DesignEvalPoint;
use self::spec::{
    AdmittedStudy, Failure, MAX_STUDY_ARTIFACT_BYTES, Result, StudyKind, UqMethod,
    load_study_from_path, validate_step_override,
};

const DRIVER: &str = "assembly-study-v1";
// Old reports remain readable, but their incomplete decisions and old
// probability calculations must never shadow a corrected same-ledger run.
const DESIGN_REVISION: &str = "assembly-decision-v4";
const INITIAL_CARD_REVISION: &str = "assembly-decision-v5";
const PROBE_CLOCK_REVISION: &str = "assembly-decision-v6";
const ENDPOINT_REVISION: &str = "assembly-decision-v7";
const SENSOR_REVISION: &str = "assembly-decision-v8";
const CAVITY_REVISION: &str = "assembly-decision-v9";
const CARD_CURVE_REVISION: &str = "assembly-decision-v11";
/// Each limit is answered by the operating case that is worst for it, not by the one worst for the goal.
const SCENARIO_REVISION: &str = "assembly-decision-v12";
const UQ_REVISION: &str = "assembly-decision-v3";
/// Raised when a design search itself changes. 2: both searches measure in the study's own sizes.
const SEARCH_REVISION: u32 = 2;

/// Whether the search behind a receipt is the one this program runs. A sweep of listed designs has none.
fn current_search(receipt: &JsonValue) -> bool {
    !receipt.str_field("solver_used").is_some_and(searches)
        || receipt.f64_field("search_revision") == Some(f64::from(SEARCH_REVISION))
}

fn searches(solver: &str) -> bool {
    matches!(
        solver,
        "adjoint-projected-al" | "fs-dfo-nelder-mead" | multifidelity::MULTIFIDELITY_SOLVER_NAME
    )
}

fn decision_revision(study: &AdmittedStudy) -> &'static str {
    use crate::assembly_run::report::{fixed_probe_stride, plan_step_s};
    use fs_scenario::assembly::draft::{DraftPartKind, PhysicsDomain, ProbeKind};
    use spec::ProbeStatistic::{BeatFrequency, Final};
    let spec = &study.spec;
    let input = study.base_assembly.draft.input();
    if spec.kind == StudyKind::Design && !spec.scenarios.is_empty() {
        return SCENARIO_REVISION;
    }
    // The heat through a slab follows the curve of its card.
    if input
        .parts
        .iter()
        .any(crate::assembly_run::may_follow_thermal_card)
    {
        return CARD_CURVE_REVISION;
    }
    // A formerly refused gradient can change an automatic solver choice.
    let terminal_adjoint = match spec.kind {
        StudyKind::Design => {
            !matches!(
                spec.optimizer.method,
                spec::OptimizerMethod::Dfo | spec::OptimizerMethod::Doe
            ) && spec.discrete_vars.is_empty()
                && spec.objective.as_ref().is_some_and(|o| o.stat == Final)
                && spec.constraints.iter().all(|c| c.stat == Final)
        }
        StudyKind::Uncertainty => spec
            .uncertainty
            .as_ref()
            .is_some_and(|u| u.method == UqMethod::Tangent && u.stat == Final),
    };
    if terminal_adjoint
        && study.adjoint_granted
        && spec.analysis == fs_fsim::codec::AssemblyAnalysisMode::Transient
        && plan_step_s(&input.time_plan).is_some()
    {
        // The gas volume coordinate affects every coupled state, including
        // a piston-only observation of a mechanical part.
        if input.parts.iter().any(|part| {
            part.kind == DraftPartKind::Cavity
                && part.physics.contains(&PhysicsDomain::Fluid)
                && !part.physics.contains(&PhysicsDomain::Chemistry)
        }) {
            return CAVITY_REVISION;
        }
        let selected = |name: &str| {
            spec.objective.as_ref().is_some_and(|o| o.probe == name)
                || spec.constraints.iter().any(|c| c.probe == name)
                || spec.uncertainty.as_ref().is_some_and(|u| u.probe == name)
        };
        // A previously unsupported sensor or split mechanical/thermal
        // state can now take the verified adjoint route instead of DFO.
        if input.probes.iter().any(|p| {
            selected(&p.name)
                && match &p.kind {
                    ProbeKind::Thermocouple { .. } => true,
                    ProbeKind::FieldQuantity { quantity, .. } => matches!(
                        quantity.name.as_str(),
                        "temperature" | "displacement" | "angular-velocity"
                    ),
                    _ => false,
                }
        }) || spec
            .continuous_vars
            .iter()
            .any(|v| matches!(v.target, spec::VarTarget::Initial { .. }))
        {
            return SENSOR_REVISION;
        }
        return ENDPOINT_REVISION;
    }
    let uses_clock = |name: &str, stat| {
        if stat != Final || spec.analysis != fs_fsim::codec::AssemblyAnalysisMode::Transient {
            return stat == BeatFrequency;
        }
        let Some(dt) = plan_step_s(&input.time_plan) else {
            return false;
        };
        input.probes.iter().filter(|p| p.name == name).any(|p| {
            fixed_probe_stride(p, dt).is_ok_and(|n| n > 1.0)
                || matches!(
                    p.kind,
                    ProbeKind::Thermocouple {
                        time_constant: Some(_),
                        ..
                    }
                )
        })
    };
    if spec
        .objective
        .as_ref()
        .is_some_and(|o| uses_clock(&o.probe, o.stat))
        || spec
            .constraints
            .iter()
            .any(|c| uses_clock(&c.probe, c.stat))
        || spec
            .uncertainty
            .as_ref()
            .is_some_and(|u| uses_clock(&u.probe, u.stat))
    {
        return PROBE_CLOCK_REVISION;
    }
    match spec.kind {
        // Only nonzero starting indices change the search order.
        StudyKind::Design if spec.discrete_vars.iter().any(|v| v.initial_index != 0) => {
            INITIAL_CARD_REVISION
        }
        StudyKind::Design => DESIGN_REVISION,
        StudyKind::Uncertainty => UQ_REVISION,
    }
}

fn relation_label(relation: RequirementRelation) -> &'static str {
    match relation {
        RequirementRelation::AtMost => "at-most",
        RequirementRelation::AtLeast => "at-least",
    }
}

fn objective_label(sense: spec::ObjectiveSense) -> &'static str {
    match sense {
        spec::ObjectiveSense::Minimize => "minimize",
        spec::ObjectiveSense::Maximize => "maximize",
        spec::ObjectiveSense::Target => "target",
    }
}

const RECEIPT_KIND: &str = "study-run-receipt";
const DESIGN_CHECKPOINT_SCHEMA_V2: &str = "assembly-study-checkpoint-v2";
const LEGACY_DESIGN_CHECKPOINT_SCHEMA_V1: &str = "assembly-study-checkpoint-v1";
const UQ_CHECKPOINT_SCHEMA_V1: &str = "assembly-study-uq-checkpoint-v1";
const MAX_ARTIFACT_BYTES: u64 = MAX_STUDY_ARTIFACT_BYTES;
const NO_CLAIM: &str = "Estimated for the declared inputs and model. A nominal margin does not establish robustness. A comparison at one geometry does not validate changed geometry. Search termination does not establish global optimality. Tangent spread excludes nonlinear response error.";

enum ResumePayload {
    Design(DesignCheckpoint),
    Uncertainty(UqCheckpoint),
}

impl From<LedgerError> for Failure {
    fn from(e: LedgerError) -> Self {
        Failure::refused("cli-assembly-study-ledger", e.to_string())
    }
}

/// Self-contained prepared assembly study for FrankenScript `(study.run ...)` and CLI dispatch.
pub(crate) struct PreparedStudy {
    admitted: AdmittedStudy,
}

impl PreparedStudy {
    pub(crate) fn parse_source(
        path: &Path,
        source: &str,
        input_limit: u64,
    ) -> std::result::Result<Self, (&'static str, String)> {
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
        let admitted = spec::admit_study_source(source, base_dir, input_limit)
            .map_err(|e| (e.code, e.message))?;
        Ok(Self { admitted })
    }

    pub(crate) fn source(&self) -> &str {
        &self.admitted.study_source
    }

    pub(crate) fn is_design(&self) -> bool {
        self.admitted.spec.kind == StudyKind::Design
    }

    pub(crate) fn identity(&self) -> ContentHash {
        self.admitted.study_id
    }

    pub(crate) fn budget_limits(&self) -> (f64, u64) {
        (
            self.admitted.effective_wall_budget_s,
            self.admitted.effective_mem_budget_bytes,
        )
    }

    /// All input bytes retained by this prepared producer, including material
    /// alternatives. Saturation makes an unrepresentable total refuse against
    /// any finite caller allowance rather than wrapping into a smaller charge.
    pub(crate) fn input_bytes(&self) -> u64 {
        std::iter::once(self.admitted.study_source.len())
            .chain(std::iter::once(self.admitted.assembly_bytes.len()))
            .chain(self.admitted.base_pack_bytes.iter().map(Vec::len))
            .chain(
                self.admitted
                    .spec
                    .discrete_vars
                    .iter()
                    .flat_map(|variable| variable.option_bytes.iter().map(Vec::len)),
            )
            .fold(0u64, |total, size| total.saturating_add(size as u64))
    }

    pub(crate) fn seed(&self) -> u64 {
        self.admitted.spec.seed
    }

    pub(crate) fn check_budget(&self, text: Option<&str>) -> std::result::Result<(), String> {
        validate_step_override(&self.admitted, text).map_err(|e| e.message)?;
        Ok(())
    }

    pub(crate) fn run(
        &self,
        ledger_path: &Path,
        override_text: Option<&str>,
        mode: OutputMode,
    ) -> CommandOutput {
        run_admitted(
            &self.admitted,
            ledger_path,
            override_text,
            PruneOptions::default(),
            None,
            mode,
        )
    }
}

pub(crate) fn looks_like_source(source: &str) -> bool {
    spec::looks_like_source(source)
}

pub(crate) fn looks_like(path: &Path) -> bool {
    spec::looks_like_path(path)
}

pub(crate) fn owns_run(pointer: &str, ledger_path: &Path) -> bool {
    let Some(hash) = pointer
        .strip_prefix("study-")
        .and_then(ContentHash::from_hex)
    else {
        return false;
    };
    let Some(path_str) = ledger_path.to_str() else {
        return false;
    };
    let Ok(ledger) = Ledger::open(path_str) else {
        return false;
    };
    let Ok(Some(bytes)) = ledger.get_artifact_bounded(&hash, MAX_ARTIFACT_BYTES) else {
        return false;
    };
    let Ok(text) = std::str::from_utf8(&bytes) else {
        return false;
    };
    let Ok(val) = JsonValue::parse(text) else {
        return false;
    };
    val.str_field("schema") == Some(STUDY_RUN_RECEIPT_SCHEMA)
        && val.str_field("driver") == Some(DRIVER)
}

#[allow(dead_code)]
pub(crate) fn study_path(
    path: &Path,
    ledger_path: &Path,
    override_text: Option<&str>,
    mode: OutputMode,
) -> CommandOutput {
    study_path_with_prune(path, ledger_path, override_text, PruneOptions::default(), mode)
}

pub(crate) fn study_path_with_prune(
    path: &Path,
    ledger_path: &Path,
    override_text: Option<&str>,
    prune: PruneOptions,
    mode: OutputMode,
) -> CommandOutput {
    match load_study_from_path(path, MAX_PROJECT_BYTES) {
        Ok(admitted) => run_admitted(&admitted, ledger_path, override_text, prune, None, mode),
        Err(e) => failure_output("study", mode, e),
    }
}

pub(crate) fn resume_path(
    pointer: &str,
    ledger_path: &Path,
    override_text: Option<&str>,
    mode: OutputMode,
) -> CommandOutput {
    read_or_resume(pointer, ledger_path, override_text, mode, None)
}

// The final charge includes estimator work and draining the solve after
// the last evaluator call. Enforce the same boundary on write and replay.
fn check_completion_wall(status: &str, wall_s: f64, limit_s: f64) -> Result<()> {
    if status == "completed" && wall_s > limit_s {
        return Err(Failure::budget(
            "cli-assembly-study-budget",
            format!("study consumed {wall_s}s beyond its {limit_s}s wall budget"),
        ));
    }
    Ok(())
}

// Same-ledger replay must check the seal, wall charge, checkpoint and
// stopping reason just like explicit resume. Reuse the caller's admission.
#[allow(clippy::too_many_lines)]
fn read_or_resume(
    pointer: &str,
    ledger_path: &Path,
    override_text: Option<&str>,
    mode: OutputMode,
    replay: Option<&AdmittedStudy>,
) -> CommandOutput {
    let res = (|| -> Result<CommandOutput> {
        let ledger = open_ledger(ledger_path)?;
        let loaded = load_receipt(&ledger, pointer)?;
        let prev_wall = resolve_study_wall_s(&ledger, &loaded.hash, &loaded.value)
            .map_err(|e| Failure::budget("cli-study-resume-budget", e))?;
        let reconstructed;
        let admitted = if let Some(study) = replay {
            study
        } else {
            reconstructed = reconstruct_admitted_from_ledger(&ledger, &loaded.value)?;
            &reconstructed
        };

        // 1. Validate content-addressed study identity against the receipt BEFORE any resume work.
        let expected_study_id = admitted.study_id.to_hex();
        let receipt_study_id = loaded.value.str_field("study_id").ok_or_else(|| {
            Failure::refused(
                "cli-assembly-study-resume-identity",
                "receipt missing `study_id`",
            )
        })?;
        if receipt_study_id != expected_study_id {
            return Err(Failure::refused(
                "cli-assembly-study-resume-identity",
                format!(
                    "reconstructed study_id `{expected_study_id}` disagrees with receipt study_id `{receipt_study_id}` (retained source, assembly, or card packs altered)"
                ),
            ));
        }

        let revision = decision_revision(admitted);
        if revision == CARD_CURVE_REVISION
            && loaded.value.str_field("decision_revision") != Some(revision)
        {
            return Err(Failure::refused(
                "cli-assembly-study-resume-version",
                "the checkpoint predates temperature-dependent slab conductivity and heat storage. Run the study afresh.",
            ));
        }
        if matches!(
            revision,
            PROBE_CLOCK_REVISION | ENDPOINT_REVISION | SENSOR_REVISION | CAVITY_REVISION
                | SCENARIO_REVISION
        ) && loaded.value.str_field("decision_revision") != Some(revision)
        {
            return Err(Failure::refused(
                "cli-assembly-study-resume-version",
                "checkpoint predates the current probe, state or work accounting. Run the study afresh.",
            ));
        }
        if !current_search(&loaded.value) {
            return Err(Failure::refused(
                "cli-assembly-study-resume-version",
                "checkpoint comes from an earlier design search, which could stop away from the optimum. Run the study afresh.",
            ));
        }
        // 2. Validate study kind and receipt status.
        let receipt_kind = loaded.value.str_field("kind").ok_or_else(|| {
            Failure::refused("cli-assembly-study-resume", "receipt missing `kind`")
        })?;
        if receipt_kind != admitted.spec.kind.as_str() {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                format!(
                    "receipt kind `{receipt_kind}` disagrees with reconstructed study kind `{}`",
                    admitted.spec.kind.as_str()
                ),
            ));
        }
        let receipt_status = loaded.value.str_field("status").ok_or_else(|| {
            Failure::refused("cli-assembly-study-resume", "receipt missing `status`")
        })?;
        if !matches!(receipt_status, "paused" | "completed" | "budget-exhausted") {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                format!("receipt status `{receipt_status}` is not resumable"),
            ));
        }
        let _ = validate_step_override(admitted, override_text)?;
        check_completion_wall(receipt_status, prev_wall, admitted.effective_wall_budget_s)?;

        let payload = match admitted.spec.kind {
            StudyKind::Design => {
                let ckpt_bytes = linked(&ledger, &loaded.value, "checkpoint", "study-checkpoint")?;
                let ckpt_txt = std::str::from_utf8(&ckpt_bytes)
                    .map_err(|e| Failure::refused("cli-assembly-study-resume", e.to_string()))?;
                let parsed = parse_design_checkpoint(ckpt_txt, &loaded.value)?;
                let lo: Vec<f64> = admitted
                    .spec
                    .continuous_vars
                    .iter()
                    .map(|v| v.lower.value)
                    .collect();
                let hi: Vec<f64> = admitted
                    .spec
                    .continuous_vars
                    .iter()
                    .map(|v| v.upper.value)
                    .collect();
                validate_design_checkpoint(admitted, &parsed, &lo, &hi)?;
                // The first adjoint solve can pause before iterate zero is
                // recorded. Once there is a trace, the winner must be in it.
                if !parsed.iterates.is_empty()
                    && !parsed.best_point.as_ref().is_some_and(|best| {
                        parsed.iterates.iter().any(|row| {
                            same_design_point(best, &row.x, &row.discrete)
                                && row.raw_objective_qoi == best.raw_objective_qoi
                                && row.scalar_objective == best.scalar_objective
                                && row.max_violation == best.max_violation
                                && row.feasible == best.feasible
                        })
                    })
                {
                    return Err(Failure::refused(
                        "cli-assembly-study-resume-corrupt",
                        "selected design is absent from the accepted iteration trace",
                    ));
                }
                if matches!(
                    loaded.value.str_field("decision_revision"),
                    Some(
                        SCENARIO_REVISION
                            | CARD_CURVE_REVISION
                            | CAVITY_REVISION
                            | SENSOR_REVISION
                            | ENDPOINT_REVISION
                            | PROBE_CLOCK_REVISION
                            | INITIAL_CARD_REVISION
                            | DESIGN_REVISION
                            | "assembly-decision-v3"
                    )
                ) {
                    let (cards, _) = design_cards(admitted, parsed.best_point.as_ref())?;
                    let expected = JsonValue::parse(&format!("[{cards}]"))
                        .map_err(|e| Failure::refused("cli-assembly-study-pack", e.to_string()))?;
                    if loaded.value.get("card_variables") != Some(&expected) {
                        return Err(Failure::refused(
                            "cli-assembly-study-resume-corrupt",
                            "receipt material choices disagree with the selected design",
                        ));
                    }
                }

                // Cross-check receipt counters, budget summary, solver, status/stop_reason
                // consistency, linked `iterations` artifact, and `trace_hash` against checkpoint.
                let rec_evals = parse_usize_field(&loaded.value, "evaluations_used")?;
                let rec_iters = parse_usize_field(&loaded.value, "iterations_completed")?;
                let rec_solver = loaded.value.str_field("solver_used").ok_or_else(|| {
                    Failure::refused("cli-assembly-study-resume", "receipt missing `solver_used`")
                })?;
                let rec_stop = loaded.value.str_field("stop_reason").ok_or_else(|| {
                    Failure::refused("cli-assembly-study-resume", "receipt missing `stop_reason`")
                })?;
                if rec_evals != parsed.evals_used
                    || rec_iters != parsed.completed_iters
                    || rec_solver != parsed.solver_used
                {
                    return Err(Failure::refused(
                        "cli-assembly-study-resume-corrupt",
                        format!(
                            "receipt metadata (solver={rec_solver}, iters={rec_iters}, evals={rec_evals}) disagrees with checkpoint (solver={}, iters={}, evals={})",
                            parsed.solver_used, parsed.completed_iters, parsed.evals_used
                        ),
                    ));
                }
                if let Some(bs) = loaded.value.get("budget_summary") {
                    let bs_verif = parse_usize_field(bs, "verification_evals")?;
                    let bs_failed = parse_usize_field(bs, "failed_trial_evals")?;
                    if bs_verif != parsed.verification_evals
                        || bs_failed != parsed.failed_trial_evals
                    {
                        return Err(Failure::refused(
                            "cli-assembly-study-resume-corrupt",
                            format!(
                                "receipt budget_summary (verif={bs_verif}, failed={bs_failed}) disagrees with checkpoint (verif={}, failed={})",
                                parsed.verification_evals, parsed.failed_trial_evals
                            ),
                        ));
                    }
                }
                let rec_trace = loaded.value.str_field("trace_hash").ok_or_else(|| {
                    Failure::refused("cli-assembly-study-resume", "receipt missing `trace_hash`")
                })?;
                let actual_trace =
                    hash_bytes(serialize_design_iterates(admitted, &parsed.iterates).as_bytes())
                        .to_hex();
                if actual_trace != rec_trace {
                    return Err(Failure::refused(
                        "cli-assembly-study-resume-corrupt",
                        format!(
                            "design checkpoint iterate trace hash `{actual_trace}` disagrees with receipt `{rec_trace}`"
                        ),
                    ));
                }
                if let Some(iters_art_hash) = loaded.value.str_field("iterations")
                    && iters_art_hash != actual_trace
                {
                    return Err(Failure::refused(
                        "cli-assembly-study-resume-corrupt",
                        format!(
                            "receipt `iterations` artifact hash `{iters_art_hash}` disagrees with checkpoint trace `{actual_trace}`"
                        ),
                    ));
                }

                let total_combos = admitted.discrete_combos;
                let is_pause_stop = matches!(
                    rec_stop,
                    "iteration-limit-this-invocation" | "evaluation-limit-this-invocation"
                ) || (rec_stop == "evaluation-interrupted"
                    && parsed.solver_used == multifidelity::MULTIFIDELITY_SOLVER_NAME);
                if receipt_status == "paused" {
                    if !is_pause_stop {
                        return Err(Failure::refused(
                            "cli-assembly-study-resume-corrupt",
                            format!(
                                "paused design receipt carries non-pause stop_reason `{rec_stop}`"
                            ),
                        ));
                    }
                    let already_terminal = if parsed.solver_used
                        == multifidelity::MULTIFIDELITY_SOLVER_NAME
                    {
                        parsed
                            .multifidelity
                            .as_ref()
                            .is_some_and(|m| m.phase == multifidelity::RacePhase::Complete)
                    } else if parsed.solver_used == "adjoint-projected-al" {
                        parsed.completed_iters >= admitted.spec.optimizer.max_iters
                            || parsed
                                .iterates
                                .last()
                                .and_then(|r| r.kkt_state.as_ref())
                                .is_some_and(|k| k.converged)
                    } else if admitted.spec.continuous_vars.is_empty() {
                        parsed.completed_iters >= total_combos
                    } else {
                        parsed.dfo_combo_idx >= total_combos
                    };
                    if already_terminal {
                        return Err(Failure::refused(
                            "cli-assembly-study-resume-corrupt",
                            "paused design receipt already reached terminal completion state",
                        ));
                    }
                } else if receipt_status == "completed" {
                    if is_pause_stop || rec_stop == "wall-time budget exhausted" {
                        return Err(Failure::refused(
                            "cli-assembly-study-resume-corrupt",
                            format!(
                                "completed design receipt carries non-terminal stop_reason `{rec_stop}`"
                            ),
                        ));
                    }
                    if parsed.solver_used == "fs-dfo-nelder-mead"
                        && parsed.evals_used < admitted.spec.max_evals
                    {
                        let incomplete = if admitted.spec.continuous_vars.is_empty() {
                            parsed.completed_iters < total_combos
                        } else {
                            parsed.dfo_combo_idx < total_combos
                        };
                        if incomplete {
                            return Err(Failure::refused(
                                "cli-assembly-study-resume-corrupt",
                                "completed DFO/discrete receipt has unfinished combinations below max_evals",
                            ));
                        }
                    }
                } else if receipt_status == "budget-exhausted"
                    && !matches!(rec_stop, "wall-time budget exhausted" | "max-evals")
                {
                    return Err(Failure::refused(
                        "cli-assembly-study-resume-corrupt",
                        format!(
                            "budget-exhausted design receipt carries incompatible stop_reason `{rec_stop}`"
                        ),
                    ));
                }

                if receipt_status == "completed" {
                    return Ok(format_study_output(
                        &ledger,
                        ledger_path,
                        pointer,
                        &loaded.text,
                        "completed",
                        prev_wall,
                        (admitted.effective_wall_budget_s - prev_wall).max(0.0),
                        mode,
                    ));
                }
                if prev_wall >= admitted.effective_wall_budget_s {
                    return Err(Failure::budget(
                        "cli-study-resume-budget",
                        format!(
                            "effective wall budget {:.3}s already exhausted on {pointer} (consumed {:.3}s)",
                            admitted.effective_wall_budget_s, prev_wall
                        ),
                    ));
                }
                if parsed.evals_used >= admitted.spec.max_evals {
                    return Err(Failure::budget(
                        "cli-study-resume-budget",
                        format!(
                            "evaluation budget {} already exhausted on {pointer} (used {})",
                            admitted.spec.max_evals, parsed.evals_used
                        ),
                    ));
                }
                ResumePayload::Design(parsed)
            }
            StudyKind::Uncertainty => {
                let uq = admitted.spec.uncertainty.as_ref().ok_or_else(|| {
                    Failure::refused(
                        "cli-assembly-study-resume",
                        "reconstructed uncertainty study missing `(uncertainty ...)`",
                    )
                })?;
                if uq.method == UqMethod::Tangent {
                    if replay.is_some()
                        && receipt_status == "completed"
                        && loaded.value.str_field("method") == Some(uq.method.as_str())
                        && loaded.value.str_field("stop_reason") == Some("tangent-complete")
                    {
                        // Atomic tangent runs retain a single mean and no native checkpoint.
                        let samples =
                            linked(&ledger, &loaded.value, "samples", "study-uq-samples")?;
                        let mean = parse_f64_field(&loaded.value, "mean")?;
                        let trace = hash_bytes(&samples).to_hex();
                        // The receipt normalizes signed zero, the sample trace preserves it.
                        let mean_matches = samples
                            == serialize_uq_samples(admitted, &[mean]).as_bytes()
                            || (mean == 0.0
                                && samples == serialize_uq_samples(admitted, &[-0.0]).as_bytes());
                        if loaded.value.f64_field("samples_completed") != Some(1.0)
                            || loaded.value.str_field("trace_hash") != Some(trace.as_str())
                            || !mean_matches
                        {
                            return Err(Failure::refused(
                                "cli-assembly-study-resume-corrupt",
                                "tangent study mean disagrees with the retained sample trace",
                            ));
                        }
                        return Ok(format_study_output(
                            &ledger,
                            ledger_path,
                            pointer,
                            &loaded.text,
                            "completed",
                            prev_wall,
                            (admitted.effective_wall_budget_s - prev_wall).max(0.0),
                            mode,
                        ));
                    }
                    return Err(Failure::refused(
                        "cli-assembly-study-resume-unsupported",
                        "first-order tangent UQ is atomic and has no resumable mid-run boundary; existing outcomes remain readable via `report`/`package`, or re-run fresh with sufficient budget",
                    ));
                }
                // Wall-exhausted 0-sample fresh UQ receipts emit no checkpoint; surface budget error directly.
                if loaded.value.str_field("uq_checkpoint").is_none() {
                    if receipt_status == "budget-exhausted"
                        && prev_wall >= admitted.effective_wall_budget_s
                        && loaded.value.f64_field("samples_completed") == Some(0.0)
                    {
                        return Err(Failure::budget(
                            "cli-study-resume-budget",
                            format!(
                                "effective wall budget {:.3}s already exhausted on {pointer} (consumed {:.3}s)",
                                admitted.effective_wall_budget_s, prev_wall
                            ),
                        ));
                    }
                    return Err(Failure::refused(
                        "cli-assembly-study-resume-version",
                        format!(
                            "legacy uncertainty study receipt {pointer} lacks `uq_checkpoint` (`{UQ_CHECKPOINT_SCHEMA_V1}`); existing reports and packages remain readable via `report`/`package`, re-run study fresh to create a resumable checkpoint"
                        ),
                    ));
                }
                let ckpt_bytes = linked(
                    &ledger,
                    &loaded.value,
                    "uq_checkpoint",
                    "study-uq-checkpoint",
                )?;
                let ckpt_txt = std::str::from_utf8(&ckpt_bytes)
                    .map_err(|e| Failure::refused("cli-assembly-study-resume", e.to_string()))?;
                let parsed = parse_uq_checkpoint(ckpt_txt)?;

                let rec_evals = parse_usize_field(&loaded.value, "evaluations_used")?;
                let rec_samples = parse_usize_field(&loaded.value, "samples_completed")?;
                let rec_method = loaded.value.str_field("method").ok_or_else(|| {
                    Failure::refused("cli-assembly-study-resume", "receipt missing `method`")
                })?;
                if rec_evals != parsed.evals_used
                    || rec_samples != parsed.samples_completed
                    || rec_method != parsed.method
                {
                    return Err(Failure::refused(
                        "cli-assembly-study-resume-corrupt",
                        format!(
                            "UQ receipt metadata (method={rec_method}, samples={rec_samples}, evals={rec_evals}) disagrees with checkpoint (method={}, samples={}, evals={})",
                            parsed.method, parsed.samples_completed, parsed.evals_used
                        ),
                    ));
                }
                if let Some(bs) = loaded.value.get("budget_summary") {
                    let bs_verif = parse_usize_field(bs, "verification_evals")?;
                    let bs_failed = parse_usize_field(bs, "failed_trial_evals")?;
                    if bs_verif != parsed.verification_evals
                        || bs_failed != parsed.failed_trial_evals
                    {
                        return Err(Failure::refused(
                            "cli-assembly-study-resume-corrupt",
                            format!(
                                "UQ receipt budget_summary (verif={bs_verif}, failed={bs_failed}) disagrees with checkpoint (verif={}, failed={})",
                                parsed.verification_evals, parsed.failed_trial_evals
                            ),
                        ));
                    }
                }
                let rec_trace = loaded.value.str_field("trace_hash").ok_or_else(|| {
                    Failure::refused("cli-assembly-study-resume", "receipt missing `trace_hash`")
                })?;
                let actual_trace =
                    hash_bytes(serialize_uq_samples(admitted, &parsed.sample_values).as_bytes())
                        .to_hex();
                if actual_trace != rec_trace {
                    return Err(Failure::refused(
                        "cli-assembly-study-resume-corrupt",
                        format!(
                            "UQ checkpoint sample trace hash `{actual_trace}` disagrees with receipt `{rec_trace}`"
                        ),
                    ));
                }
                if let Some(samples_art_hash) = loaded.value.str_field("samples")
                    && samples_art_hash != actual_trace
                {
                    return Err(Failure::refused(
                        "cli-assembly-study-resume-corrupt",
                        format!(
                            "UQ receipt `samples` artifact hash `{samples_art_hash}` disagrees with checkpoint trace `{actual_trace}`"
                        ),
                    ));
                }
                let rec_stop = loaded.value.str_field("stop_reason").ok_or_else(|| {
                    Failure::refused(
                        "cli-assembly-study-resume",
                        "UQ receipt missing `stop_reason`",
                    )
                })?;
                let stop_matches_status = match receipt_status {
                    "paused" => rec_stop == "evaluation-limit-this-invocation",
                    "completed" => matches!(
                        (uq.method, rec_stop),
                        (UqMethod::Lhs, "lhs-complete")
                            | (UqMethod::Qmc, "qmc-complete")
                            | (
                                UqMethod::AnytimePassProb,
                                "anytime-converged" | "anytime-max-samples"
                            )
                    ),
                    "budget-exhausted" => matches!(
                        rec_stop,
                        "wall-time budget exhausted" | "max-evals" | "budget-truncated"
                    ),
                    _ => false,
                };
                if !stop_matches_status {
                    return Err(Failure::refused(
                        "cli-assembly-study-resume-corrupt",
                        format!(
                            "UQ receipt status `{receipt_status}` disagrees with stop_reason `{rec_stop}` for method `{}`",
                            uq.method.as_str()
                        ),
                    ));
                }
                verify_uq_checkpoint_for_resume(admitted, &parsed, receipt_status == "completed")?;

                if receipt_status == "completed" {
                    return Ok(format_study_output(
                        &ledger,
                        ledger_path,
                        pointer,
                        &loaded.text,
                        "completed",
                        prev_wall,
                        (admitted.effective_wall_budget_s - prev_wall).max(0.0),
                        mode,
                    ));
                }
                if prev_wall >= admitted.effective_wall_budget_s {
                    return Err(Failure::budget(
                        "cli-study-resume-budget",
                        format!(
                            "effective wall budget {:.3}s already exhausted on {pointer} (consumed {:.3}s)",
                            admitted.effective_wall_budget_s, prev_wall
                        ),
                    ));
                }
                if parsed.evals_used >= admitted.spec.max_evals {
                    return Err(Failure::budget(
                        "cli-study-resume-budget",
                        format!(
                            "evaluation budget {} already exhausted on {pointer} (used {})",
                            admitted.spec.max_evals, parsed.evals_used
                        ),
                    ));
                }
                ResumePayload::Uncertainty(parsed)
            }
        };

        let resume_prune = match &payload {
            ResumePayload::Design(d) => match &d.multifidelity {
                Some(mf) => PruneOptions {
                    enabled: true,
                    audit: mf.audit_enabled,
                },
                None => PruneOptions::default(),
            },
            ResumePayload::Uncertainty(_) => PruneOptions::default(),
        };
        Ok(run_admitted(
            admitted,
            ledger_path,
            override_text,
            resume_prune,
            Some((loaded.hash, prev_wall, payload)),
            mode,
        ))
    })();
    match res {
        Ok(out) => out,
        Err(e) => failure_output("study", mode, e),
    }
}

pub(crate) fn export(
    command: &'static str,
    pointer: &str,
    ledger_path: Option<&Path>,
    mode: OutputMode,
) -> CommandOutput {
    let res = (|| -> Result<String> {
        let Some(path) = ledger_path else {
            return Err(Failure::input(
                "cli-export-ledger-required",
                format!("{command} requires a ledger path"),
            ));
        };
        let ledger = open_ledger(path)?;
        let loaded = load_receipt(&ledger, pointer)?;
        let dir = path.parent().unwrap_or_else(|| Path::new("."));
        let mut paths = String::new();
        let fields: &[(&str, &str, &str)] = if command == "package" {
            &[("package", "study-package", "fspkg")]
        } else {
            &[
                ("report_html", "study-report-html", "html"),
                ("report_json", "study-report-json", "json"),
            ]
        };
        for &(key, kind, ext) in fields {
            let bytes = linked(&ledger, &loaded.value, key, kind)?;
            if key == "package" {
                let text = std::str::from_utf8(&bytes)
                    .map_err(|e| Failure::refused("cli-assembly-study-package", e.to_string()))?;
                let package = EvidencePackage::from_json(text)
                    .map_err(|e| Failure::refused("cli-assembly-study-package", e.to_string()))?;
                if !fs_checker::check(&package).passed() {
                    return Err(Failure::refused(
                        "cli-assembly-study-package",
                        "retained study package failed structural verification",
                    ));
                }
            }
            let dest = dir.join(format!("{pointer}.{ext}"));
            crate::report::write_retained(&dest, &bytes)
                .map_err(|e| Failure::refused("cli-assembly-study-export", e))?;
            let _ = write!(paths, ",{key:?}:{}", quoted(&dest.to_string_lossy()));
        }
        let uq_ver_extra = if loaded.value.str_field("kind") == Some("uncertainty") {
            let v = loaded
                .value
                .f64_field("uq_semantics_version")
                .map_or(1u32, |n| {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    {
                        n.round().max(1.0) as u32
                    }
                });
            format!(",\"uq_semantics_version\":{v}")
        } else {
            String::new()
        };
        Ok(format!(
            "{{\"command\":{command:?},\"status\":\"ok\",\"run\":{pointer:?},\"driver\":{DRIVER:?},\"study_status\":{},\"authority\":\"projection-of-retained-estimates\",\"verification\":\"sealed-evidence\"{uq_ver_extra}{}{paths}}}\n",
            quoted(loaded.value.str_field("status").unwrap_or("unknown")),
            if command == "package" {
                ",\"checker\":\"pass\",\"checker_authority\":\"structural-integrity-only\""
            } else {
                ""
            }
        ))
    })();
    match res {
        Ok(mut stdout) => {
            if matches!(mode, OutputMode::Text) {
                let value = JsonValue::parse(&stdout).expect("generated export JSON");
                stdout = format!(
                    "command={command}\nstatus=ok\nrun={pointer}\ndriver={DRIVER}\nauthority=projection-of-retained-estimates\n"
                );
                for field in [
                    "study_status",
                    "report_html",
                    "report_json",
                    "package",
                    "checker",
                    "checker_authority",
                ] {
                    if let Some(v) = value.str_field(field) {
                        let _ = writeln!(stdout, "{field}={}", crate::escape_text(v));
                    }
                }
            }
            CommandOutput {
                exit_code: exit::SUCCESS,
                stdout,
                stderr: String::new(),
            }
        }
        Err(e) => failure_output(command, mode, e),
    }
}

#[allow(clippy::too_many_lines)]
fn run_admitted(
    admitted: &AdmittedStudy,
    ledger_path: &Path,
    override_text: Option<&str>,
    prune: PruneOptions,
    resume_ctx: Option<(ContentHash, f64, ResumePayload)>,
    mode: OutputMode,
) -> CommandOutput {
    let res = (|| -> Result<CommandOutput> {
        let step_override = validate_step_override(admitted, override_text)?;
        if prune.enabled && admitted.spec.kind != StudyKind::Design {
            return Err(Failure::refused(
                "cli-study-multifidelity-unsupported",
                "live `--multifidelity-prune` applies only to design studies, not uncertainty studies",
            ));
        }
        let ledger = open_ledger(ledger_path)?;

        // Idempotent same-ledger rerun when not resuming and no partial override is set.
        // For uncertainty studies, require matching `UQ_SEMANTICS_VERSION` so legacy v1
        // receipts stay identifiable via `report`/`package` without shadowing v2 reruns.
        // For design studies, require matching `pruning_mode` so exhaustive and pruned
        // runs coexist in the same ledger for `frankensim compare`, and the current search.
        if resume_ctx.is_none() && step_override.is_none() {
            for hash in retained_study_receipts(&ledger, admitted.study_id, RECEIPT_KIND)? {
                if let Ok(Some(bytes)) = ledger.get_artifact_bounded(&hash, MAX_ARTIFACT_BYTES)
                    && let Ok(text) = std::str::from_utf8(&bytes)
                    && let Ok(val) = JsonValue::parse(text)
                    && val.str_field("driver") == Some(DRIVER)
                    && val.str_field("decision_revision") == Some(decision_revision(admitted))
                    && val.str_field("status") == Some("completed")
                {
                    if admitted.spec.kind == StudyKind::Uncertainty
                        && val.f64_field("uq_semantics_version")
                            != Some(f64::from(UQ_SEMANTICS_VERSION))
                    {
                        continue;
                    }
                    if admitted.spec.kind == StudyKind::Design
                        && (val.str_field("pruning_mode").unwrap_or("exhaustive")
                            != prune.mode_label()
                            || !current_search(&val)
                            || (prune.enabled && !multifidelity::current_race(&val)))
                    {
                        continue;
                    }
                    let pointer = format!("study-{}", hash.to_hex());
                    drop(ledger);
                    return Ok(read_or_resume(
                        &pointer,
                        ledger_path,
                        None,
                        mode,
                        Some(admitted),
                    ));
                }
            }
        }

        let (predecessor, prev_wall, prev_design, prev_uq) = match resume_ctx {
            Some((h, w, ResumePayload::Design(d))) => (Some(h), w, Some(d), None),
            Some((h, w, ResumePayload::Uncertainty(u))) => (Some(h), w, None, Some(u)),
            None => (None, 0.0, None, None),
        };
        let planned_evals = match admitted.spec.kind {
            StudyKind::Design => admitted.spec.max_evals.max(1),
            StudyKind::Uncertainty => admitted
                .uq_planned_samples
                .saturating_mul(admitted.uq_replicates.max(1))
                .max(1),
        };
        let preflight_pipe = crate::preflight_budget::pipeline_for_study(
            &admitted.spec.name,
            &admitted.base_assembly,
            admitted.spec.analysis,
            planned_evals,
            admitted.estimated_mem_bytes,
        );
        let preflight_cfg = crate::preflight_budget::PreflightConfig::default();
        if let crate::preflight_budget::PreflightVerdict::Refused { refusal, .. } =
            crate::preflight_budget::evaluate_preflight(&preflight_pipe, &preflight_cfg)
        {
            return Err(Failure::budget(
                "cli-assembly-study-budget",
                format!(
                    "tropical pre-flight refused study `{}`: {} ({}) — {}",
                    admitted.spec.name, refusal.message, refusal.code, refusal.fix
                ),
            ));
        }
        let t0 = Instant::now();
        let elapsed = || admitted.setup_wall_s + t0.elapsed().as_secs_f64();

        let (pointer, receipt_json, status, wall_consumed, wall_remaining) = match admitted
            .spec
            .kind
        {
            StudyKind::Design => {
                let use_mf = prune.enabled
                    || prev_design
                        .as_ref()
                        .is_some_and(|c| c.multifidelity.is_some());
                let out = if use_mf {
                    let eff_prune = PruneOptions {
                        enabled: true,
                        audit: prune.audit
                            || prev_design
                                .as_ref()
                                .and_then(|c| c.multifidelity.as_ref())
                                .is_some_and(|m| m.audit_enabled),
                    };
                    multifidelity::run_multifidelity_design_study(
                        admitted,
                        eff_prune,
                        prev_design,
                        step_override,
                        prev_wall,
                        &elapsed,
                    )?
                } else {
                    run_design_study(admitted, prev_design, step_override, prev_wall, &elapsed)?
                };
                let total_wall = out.budget.wall_consumed_s.max(prev_wall + elapsed());
                let (p, r, s) =
                    persist_design_study(admitted, &ledger, predecessor, &out, total_wall)?;
                (
                    p,
                    r,
                    s,
                    total_wall,
                    out.budget
                        .wall_remaining_s
                        .min((admitted.effective_wall_budget_s - total_wall).max(0.0)),
                )
            }
            StudyKind::Uncertainty => {
                let out = run_uncertainty_study_resuming(
                    admitted,
                    prev_uq,
                    step_override,
                    prev_wall,
                    &elapsed,
                )?;
                let total_wall = out.budget.wall_consumed_s.max(prev_wall + elapsed());
                let (p, r, s) = persist_uq_study(admitted, &ledger, predecessor, &out, total_wall)?;
                (
                    p,
                    r,
                    s,
                    total_wall,
                    out.budget
                        .wall_remaining_s
                        .min((admitted.effective_wall_budget_s - total_wall).max(0.0)),
                )
            }
        };
        Ok(format_study_output(
            &ledger,
            ledger_path,
            &pointer,
            &receipt_json,
            status,
            wall_consumed,
            wall_remaining,
            mode,
        ))
    })();
    match res {
        Ok(out) => out,
        Err(e) => failure_output("study", mode, e),
    }
}

// Use one decode of the selected option for the JSON decision and its HTML label.
fn design_cards(
    a: &AdmittedStudy,
    best: Option<&DesignEvalPoint>,
) -> Result<(String, Vec<String>)> {
    let mut cards = Vec::new();
    let mut labels = Vec::new();
    for (i, v) in a.spec.discrete_vars.iter().enumerate() {
        let (pack_hash, card_hash) = if let Some(best) = best {
            let bytes = best
                .discrete
                .get(i)
                .and_then(|&idx| v.option_bytes.get(idx))
                .ok_or_else(|| {
                    Failure::refused("cli-assembly-study-pack", "missing selected material pack")
                })?;
            let pack = fs_matdb::NormalizedMaterialCardPack::from_bytes(bytes)
                .map_err(|e| Failure::refused("cli-assembly-study-pack", e.to_string()))?;
            let artifact = hash_bytes(bytes).to_hex();
            let material = pack.card().content_hash().to_hex();
            labels.push(format!(
                "{} on {} = card {material}, pack {artifact}",
                v.name, v.part
            ));
            (quoted(&artifact), quoted(&material))
        } else {
            ("null".to_owned(), "null".to_owned())
        };
        cards.push(format!(
            "{{\"name\":{},\"part\":{},\"pack_hash\":{pack_hash},\"card_hash\":{card_hash}}}",
            quoted(&v.name),
            quoted(&v.part),
        ));
    }
    Ok((cards.join(","), labels))
}

#[allow(clippy::too_many_lines)]
fn persist_design_study(
    a: &AdmittedStudy,
    ledger: &Ledger,
    predecessor: Option<ContentHash>,
    out: &DesignRunOutcome,
    wall_s: f64,
) -> Result<(String, String, &'static str)> {
    let ckpt = &out.checkpoint;
    let iters_json = serialize_design_iterates(a, &ckpt.iterates);
    let ckpt_json = serialize_design_checkpoint(ckpt);
    let trace_hash = hash_bytes(iters_json.as_bytes()).to_hex();
    let best_json = ckpt
        .best_point
        .as_ref()
        .map_or_else(|| "null".to_owned(), serialize_design_point);
    let gv_json = ckpt
        .gradient_verification
        .as_ref()
        .map_or_else(|| "null".to_owned(), serialize_gradient_verification);
    let probe_gvs_json = serialize_probe_gradient_verifications(&ckpt.probe_gradient_verifications);
    let (optimum_budget_json, metrics) = match &out.optimum_budget {
        Some((_, artifact, metrics)) => (
            std::str::from_utf8(&artifact.bytes)
                .map_err(|e| Failure::refused("cli-assembly-study-budget", e.to_string()))?,
            metrics.as_slice(),
        ),
        None => ("null", &[][..]),
    };
    let optimum_budget_target_json = out
        .optimum_budget_target
        .map_or_else(|| "null".to_owned(), quoted);
    let optimum_budget_x_json = if out.optimum_budget.is_some()
        && let Some(best) = &ckpt.best_point
    {
        fmt_f64_vec(&best.x)
    } else {
        "null".to_owned()
    };
    let verdict_summary = out.optimum_budget.as_ref().map(|(qb, _, _)| {
        qb.requirements
            .iter()
            .map(|it| format!("{}:{}", it.id, it.outcome))
            .collect::<Vec<_>>()
            .join(", ")
    });
    // Strictly bind `incumbent_kkt` to `best_point` (never borrow terminal iterate's residual
    // when `best_point` differs from the terminal iterate!).
    let bound_incumbent_kkt = ckpt.incumbent_kkt.as_ref().filter(|k| {
        ckpt.best_point
            .as_ref()
            .is_some_and(|b| same_design_point(b, &k.design_x, &k.discrete))
    });
    let terminal_iter = ckpt.iterates.last();
    let terminal_kkt = terminal_iter.and_then(|r| r.kkt_state.as_ref());
    let final_kkt = bound_incumbent_kkt.map(|k| k.max_residual);
    let incumbent_kkt_json =
        bound_incumbent_kkt.map_or_else(|| "null".to_owned(), serialize_kkt_state);
    let terminal_kkt_json = terminal_kkt.map_or_else(|| "null".to_owned(), serialize_kkt_state);
    let terminal_iter_json =
        terminal_iter.map_or_else(|| "null".to_owned(), serialize_design_iterate);
    let last_rejected_json = ckpt
        .last_rejected_trial
        .as_ref()
        .map_or_else(|| "null".to_owned(), serialize_rejected_trial);
    let obj_probe = a.spec.objective.as_ref().map_or("", |o| o.probe.as_str());
    let obj_stat = a.spec.objective.as_ref().map_or("", |o| o.stat.as_str());
    let obj_unit = ckpt
        .best_point
        .as_ref()
        .map(|b| b.objective_unit.as_str())
        .or_else(|| a.spec.objective.as_ref().map(|o| o.resolved_unit.as_str()))
        .unwrap_or("SI");
    let mut constraints_meta_json = String::from("[");
    let mut constraints_claim_summary = Vec::with_capacity(a.spec.constraints.len());
    for (i, c) in a.spec.constraints.iter().enumerate() {
        if i > 0 {
            constraints_meta_json.push(',');
        }
        let cunit = ckpt
            .best_point
            .as_ref()
            .and_then(|b| b.constraint_units.get(i))
            .map(String::as_str)
            .filter(|u| !u.is_empty())
            .unwrap_or(c.resolved_unit.as_str());
        let value = ckpt
            .best_point
            .as_ref()
            .and_then(|b| b.constraint_values.get(i))
            .copied();
        let margin = value.map(|v| -eval::constraint_residual(c, v));
        let nominal = margin.map_or("null", |m| if m >= 0.0 { "true" } else { "false" });
        let id = eval::constraint_id(a, i);
        let assessed = out
            .optimum_budget
            .as_ref()
            .and_then(|(budget, _, _)| budget.requirements.iter().find(|r| r.id == id));
        let _ = write!(
            constraints_meta_json,
            "{{\"name\":{},\"probe\":{},\"stat\":{},\"unit\":{},\"limit\":{},\"relation\":{},\"value\":{},\"nominal_margin\":{},\"nominal_compliant\":{nominal},\"budget_id\":{},\"robust_status\":{}}}",
            quoted(&c.name),
            quoted(&c.probe),
            quoted(c.stat.as_str()),
            quoted(cunit),
            fmt_f64_json(c.limit.value),
            quoted(relation_label(c.relation)),
            opt_f64_json(value),
            opt_f64_json(margin),
            assessed.map_or_else(|| "null".to_owned(), |_| quoted(&id)),
            quoted(assessed.map_or("unassessed", |r| r.outcome.as_str())),
        );
        constraints_claim_summary.push(format!("{}:{cunit}", c.name));
    }
    constraints_meta_json.push(']');
    let obj = a
        .spec
        .objective
        .as_ref()
        .expect("admitted design objective");
    let sense = objective_label(obj.sense);
    let target = opt_f64_json(obj.target.map(|t| t.value));
    let variables = a.spec.continuous_vars.iter().enumerate().map(|(i, v)| {
        let selected = ckpt.best_point.as_ref().and_then(|b| b.x.get(i)).copied();
        let (kind, owner, field) = match &v.target {
            spec::VarTarget::Source { name } => ("source", name, "constant"),
            spec::VarTarget::Geometry { part, field } => ("geometry", part, field.as_str()),
            spec::VarTarget::Joint { name, field } => ("joint", name, field.as_str()),
            spec::VarTarget::Initial { part, field } => ("initial", part, field.as_str()),
            spec::VarTarget::Card { .. } => unreachable!("card variables are discrete"),
        };
        format!(
            "{{\"name\":{},\"kind\":\"{kind}\",\"owner\":{},\"field\":{},\"si_dimensions\":{},\"lower\":{},\"upper\":{},\"selected\":{}}}",
            quoted(&v.name), quoted(owner), quoted(field), quoted(&spec::fmt_dims(v.initial.dims)),
            fmt_f64_json(v.lower.value), fmt_f64_json(v.upper.value), opt_f64_json(selected),
        )
    }).collect::<Vec<_>>().join(",");
    let (cards, card_labels) = design_cards(a, ckpt.best_point.as_ref())?;
    let question = format!(
        r#""analysis":"{}","objective_sense":"{sense}","objective_target":{target},"variables":[{variables}],"card_variables":[{cards}],"constraints":{constraints_meta_json},"incumbent_rebuilt":{}"#,
        a.spec.analysis.as_str(),
        out.incumbent_rebuilt,
    );

    let budget_json = serialize_budget_summary(&out.budget);
    let goodhart_json = goodhart::serialize_goodhart_assessment(&out.goodhart);
    let doe_ranking_json = serialize_doe_ranking(ckpt);
    let solver_work_json = format!(
        "{{\"steps\":{},\"unknown_steps\":{},\"fine_unit_steps\":{},\"fine_unit_unknowns\":{}}}",
        ckpt.total_steps,
        ckpt.total_unknown_steps,
        ckpt.fine_unit_steps,
        ckpt.fine_unit_unknowns,
    );
    let mf_race_json = out
        .multifidelity_report
        .as_ref()
        .map(multifidelity::MultifidelityRaceReport::to_json);
    let mf_summary_json = out
        .multifidelity_report
        .as_ref()
        .map_or_else(|| "null".to_owned(), |r| quoted(&r.summary));
    let mf_prune_json = out
        .multifidelity_report
        .as_ref()
        .map_or_else(
            || "null".to_owned(),
            multifidelity::MultifidelityRaceReport::to_summary_json,
        );
    let report_json = format!(
        "{{\"schema\":\"frankensim.cli.assembly-study-report.v1\",\"driver\":{DRIVER:?},\"kind\":\"design\",\"name\":{},\"study_id\":{},\"status\":{},\"stop_reason\":{},\"solver_used\":{},\"pruning_mode\":{},\"solver_work\":{solver_work_json},\"multifidelity_summary\":{mf_summary_json},\"multifidelity_prune\":{mf_prune_json},\"adjoint_refusal_reason\":{},\"objective_probe\":{},\"objective_stat\":{},\"objective_unit\":{},{question},\"gradient_verification\":{gv_json},\"probe_gradient_verifications\":{probe_gvs_json},\"iterations_completed\":{},\"evaluations_used\":{},\"evaluations_remaining\":{},\"rejected_trials_count\":{},\"last_rejected_trial\":{last_rejected_json},\"budget_summary\":{budget_json},\"final_kkt_residual\":{},\"incumbent_kkt\":{incumbent_kkt_json},\"terminal_kkt\":{terminal_kkt_json},\"best_design\":{best_json},\"terminal_iterate\":{terminal_iter_json},\"optimum_budget_target\":{optimum_budget_target_json},\"optimum_budget_design_x\":{optimum_budget_x_json},\"optimum_qoi_budget\":{optimum_budget_json},\"goodhart_guard\":{goodhart_json},\"doe_ranking\":{doe_ranking_json},\"trace_hash\":{},\"authority\":\"Estimated\",\"no_claim\":{}}}",
        quoted(&a.spec.name),
        quoted(&a.study_id.to_hex()),
        quoted(out.status),
        quoted(&out.stop_reason),
        quoted(&ckpt.solver_used),
        quoted(out.pruning_mode),
        ckpt.adjoint_refusal_reason
            .as_deref()
            .map_or_else(|| "null".to_owned(), quoted),
        quoted(obj_probe),
        quoted(obj_stat),
        quoted(obj_unit),
        ckpt.completed_iters,
        out.budget.evals_used,
        out.budget.evals_remaining,
        ckpt.rejected_trial_count,
        opt_f64_json(final_kkt),
        quoted(&trace_hash),
        quoted(NO_CLAIM),
    );
    let report_html = build_design_html(a, out, &trace_hash, card_labels);

    let mut package = EvidencePackage::new(Provenance::new(
        format!("fs-cli/{}+{DRIVER}", env!("CARGO_PKG_VERSION")),
        hash_bytes(include_bytes!("../../../../constellation.lock")).to_hex(),
    ));
    let constraints_claim = if constraints_claim_summary.is_empty() {
        "none".to_owned()
    } else {
        constraints_claim_summary.join(", ")
    };
    let claim_stmt = format!(
        "Assembly design study `{}` status={} solver={} stop={} objective={obj_probe}.{obj_stat}[{obj_unit}] constraints=[{constraints_claim}] iters={} evals={} kkt={} verdict=[{}] goodhart={} trace={}. {NO_CLAIM}\n{report_json}",
        a.spec.name,
        out.status,
        ckpt.solver_used,
        out.stop_reason,
        ckpt.completed_iters,
        ckpt.evals_used,
        final_kkt.map_or_else(|| "n/a".to_owned(), |v| format!("{v:.3e}")),
        verdict_summary.as_deref().unwrap_or("none"),
        out.goodhart.status_label(),
        trace_hash,
    );
    package = package.with_claim(Claim::estimated(
        "assembly.design-study",
        claim_stmt,
        &ckpt.solver_used,
        // The energy residual is a diagnostic in joules. It cannot quantify
        // dispersion of an objective or an optimum in arbitrary probe units.
        f64::INFINITY,
    ));
    let package_json = package
        .to_json()
        .map_err(|e| Failure::refused("cli-assembly-study-package", e.to_string()))?;
    let checked = fs_checker::check(&package);
    if !checked.passed() {
        return Err(Failure::refused(
            "cli-assembly-study-package",
            format!("checker refused study package: {:?}", checked.findings()),
        ));
    }

    let mut extra_artifacts: Vec<(&str, &str, &[u8])> = vec![
        ("iterations", "study-iterations", iters_json.as_bytes()),
        ("checkpoint", "study-checkpoint", ckpt_json.as_bytes()),
        (
            "optimum_budget",
            "study-optimum-budget",
            optimum_budget_json.as_bytes(),
        ),
        ("report_html", "study-report-html", report_html.as_bytes()),
        ("report_json", "study-report-json", report_json.as_bytes()),
        ("package", "study-package", package_json.as_bytes()),
    ];
    if let Some(race_s) = mf_race_json.as_deref() {
        extra_artifacts.push((
            "multifidelity_race",
            multifidelity::MULTIFIDELITY_RACE_KIND,
            race_s.as_bytes(),
        ));
    }
    let search = if searches(&ckpt.solver_used) {
        format!(",\"search_revision\":{SEARCH_REVISION}")
    } else {
        String::new()
    };
    let receipt_extra = format!(
        ",\"kind\":\"design\",\"authority\":\"Estimated\",{question},\"solver_used\":{}{search},\"pruning_mode\":{},\"solver_work\":{solver_work_json},\"multifidelity_summary\":{mf_summary_json},\"multifidelity_prune\":{mf_prune_json},\"stop_reason\":{},\"adjoint_refusal_reason\":{},\"iterations_completed\":{},\"evaluations_used\":{},\"evaluations_remaining\":{},\"rejected_trials_count\":{},\"last_rejected_trial\":{last_rejected_json},\"budget_summary\":{budget_json},\"final_kkt_residual\":{},\"incumbent_kkt\":{incumbent_kkt_json},\"terminal_kkt\":{terminal_kkt_json},\"gradient_verification\":{gv_json},\"probe_gradient_verifications\":{probe_gvs_json},\"best_design\":{best_json},\"terminal_iterate\":{terminal_iter_json},\"optimum_budget_target\":{optimum_budget_target_json},\"optimum_budget_design_x\":{optimum_budget_x_json},\"optimum_verdicts\":{},\"goodhart_guard\":{goodhart_json},\"doe_ranking\":{doe_ranking_json},\"trace_hash\":{}",
        quoted(&ckpt.solver_used),
        quoted(out.pruning_mode),
        quoted(&out.stop_reason),
        ckpt.adjoint_refusal_reason
            .as_deref()
            .map_or_else(|| "null".to_owned(), quoted),
        ckpt.completed_iters,
        out.budget.evals_used,
        out.budget.evals_remaining,
        ckpt.rejected_trial_count,
        opt_f64_json(final_kkt),
        verdict_summary
            .as_deref()
            .map_or_else(|| "null".to_owned(), quoted),
        quoted(&trace_hash),
    );
    commit_study_op(
        a,
        ledger,
        predecessor,
        out.status,
        wall_s,
        metrics,
        &extra_artifacts,
        &receipt_extra,
    )
}

#[allow(clippy::too_many_lines)]
fn persist_uq_study(
    a: &AdmittedStudy,
    ledger: &Ledger,
    predecessor: Option<ContentHash>,
    out: &UqRunOutcome,
    wall_s: f64,
) -> Result<(String, String, &'static str)> {
    let samples_json = serialize_uq_samples(a, &out.sample_values);
    let trace_hash = hash_bytes(samples_json.as_bytes()).to_hex();

    let cs_json = out.anytime_cs.map_or_else(
        || "null".to_owned(),
        |cs| {
            let half_width = 0.5 * (cs.hi - cs.lo);
            format!(
                "{{\"mean\":{:.17e},\"lo\":{:.17e},\"hi\":{:.17e},\"half_width\":{:.17e},\"n\":{},\"converged\":{}}}",
                cs.mean, cs.lo, cs.hi, half_width, cs.n, cs.converged
            )
        },
    );
    let tv_json = out
        .tangent_verification
        .as_ref()
        .map_or_else(|| "null".to_owned(), serialize_gradient_verification);
    let uq_for_dro = a.spec.uncertainty.as_ref().expect("admitted UQ study");
    let dro_cvar_report = dro_cvar::assess_uq_samples(
        &out.sample_values,
        uq_for_dro.alpha,
        uq_for_dro.dro_radius,
        uq_for_dro
            .requirement
            .as_ref()
            .map(|r| (r.relation, r.limit.value)),
    );
    let dro_cvar_json = dro_cvar_report
        .as_ref()
        .map_or_else(|| "null".to_owned(), dro_cvar::StudyDroCvarReport::to_json);
    let dro_cvar_summary = dro_cvar_report.as_ref().map_or_else(
        || "not-applicable (<2 empirical samples or >256 sample matrix cap)".to_owned(),
        |rep| {
            format!(
                "verdict={}, alpha={:.4}, radius={:.6e}, empirical_cvar={:.6e}, dro_cvar_upper_bound={:.6e}, duality_gap={:.3e}, shift_alarm={} (color={})",
                rep.policy_verdict,
                rep.dro_cvar.alpha,
                rep.radius_report.effective_radius,
                rep.dro_cvar.empirical_cvar,
                rep.dro_cvar.dro_cvar_upper_bound,
                rep.duality_gap,
                rep.radius_report.shift_alarm,
                rep.dro_cvar.headline_color.name(),
            )
        },
    );
    let dro_cvar_verdict_tag = dro_cvar_report
        .as_ref()
        .map_or("none", |rep| rep.policy_verdict);
    let mut params_json = String::from("[");
    for (i, (nm, lo, hi, u)) in out.parameters.iter().enumerate() {
        if i > 0 {
            params_json.push(',');
        }
        let _ = write!(
            params_json,
            "{{\"name\":{},\"lo\":{lo:.17e},\"hi\":{hi:.17e},\"unit\":{}}}",
            quoted(nm),
            quoted(u)
        );
    }
    params_json.push(']');

    let req_id_json = a
        .spec
        .uncertainty
        .as_ref()
        .and_then(|u| u.requirement.as_ref())
        .map_or_else(|| "null".to_owned(), |r| quoted(&r.id));
    let req_unit_json = a
        .spec
        .uncertainty
        .as_ref()
        .and_then(|u| u.requirement.as_ref())
        .map_or_else(|| "null".to_owned(), |r| quoted(&r.resolved_unit));
    let uq = a.spec.uncertainty.as_ref().expect("admitted UQ study");
    let requirement = uq.requirement.as_ref();
    let relation =
        requirement.map_or_else(|| "null".to_owned(), |r| quoted(relation_label(r.relation)));
    let threshold = opt_f64_json(requirement.map(|r| r.limit.value));
    let question = format!(
        r#""analysis":"{}","requirement_id":{req_id_json},"requirement_unit":{req_unit_json},"requirement_relation":{relation},"requirement_limit":{threshold},"propagate_cards":{},"alpha":{},"half_width":{}"#,
        a.spec.analysis.as_str(),
        uq.propagate_cards,
        fmt_f64_json(uq.alpha),
        fmt_f64_json(uq.half_width)
    );
    let opt_str_json = |s: Option<&str>| s.map_or_else(|| "null".to_owned(), quoted);
    let opt_bool_json = |b: Option<bool>| match b {
        Some(true) => "true".to_owned(),
        Some(false) => "false".to_owned(),
        None => "null".to_owned(),
    };

    let budget_json = serialize_budget_summary(&out.budget);
    let report_json = format!(
        "{{\"schema\":\"frankensim.cli.assembly-study-uq-report.v2\",\"uq_semantics_version\":{},\"driver\":{DRIVER:?},\"kind\":\"uncertainty\",\"name\":{},\"study_id\":{},\"status\":{},\"stop_reason\":{},\"method\":{},\"probe\":{},\"stat\":{},\"unit\":{},{question},\"parameters\":{params_json},\"samples_completed\":{},\"samples_planned\":{},\"evaluations_used\":{},\"evaluations_remaining\":{},\"budget_summary\":{budget_json},\"nominal_value\":{},\"nominal_compliant\":{},\"mean\":{},\"variance\":{},\"std_dev\":{},\"estimator_se\":{},\"standard_error\":{},\"standard_error_reason\":{},\"min\":{},\"max\":{},\"q05\":{},\"q50\":{},\"q95\":{},\"tail_quantiles_reason\":{},\"compliance_prob\":{},\"compliance_prob_model\":{},\"anytime_cs\":{cs_json},\"tangent_verification\":{tv_json},\"dro_cvar\":{dro_cvar_json},\"max_energy_residual_j\":{},\"trace_hash\":{},\"authority\":\"Estimated\",\"no_claim\":{}}}",
        out.uq_semantics_version,
        quoted(&a.spec.name),
        quoted(&a.study_id.to_hex()),
        quoted(out.status),
        quoted(&out.stop_reason),
        quoted(&out.method),
        quoted(&out.probe),
        quoted(&out.stat),
        quoted(&out.unit),
        out.samples_completed,
        out.samples_planned,
        out.budget.evals_used,
        out.budget.evals_remaining,
        opt_f64_json(out.nominal_value),
        opt_bool_json(out.nominal_compliant),
        fmt_f64_json(out.mean),
        fmt_f64_json(out.variance),
        fmt_f64_json(out.std_dev),
        opt_f64_json(out.standard_error),
        opt_f64_json(out.standard_error),
        opt_str_json(out.standard_error_reason.as_deref()),
        fmt_f64_json(out.min),
        fmt_f64_json(out.max),
        opt_f64_json(out.q05),
        opt_f64_json(out.q50),
        opt_f64_json(out.q95),
        opt_str_json(out.tail_quantiles_reason.as_deref()),
        opt_f64_json(out.compliance_prob),
        opt_str_json(out.compliance_prob_model.as_deref()),
        opt_f64_json(out.max_energy_residual_j),
        quoted(&trace_hash),
        quoted(NO_CLAIM),
    );
    let req_label = a
        .spec
        .uncertainty
        .as_ref()
        .and_then(|u| u.requirement.as_ref())
        .map_or_else(
            || "none".to_owned(),
            |r| {
                format!(
                    "{}({}.{}[{}]) {} {} {}",
                    r.id,
                    r.probe,
                    r.stat.as_str(),
                    r.resolved_unit,
                    relation_label(r.relation),
                    r.limit.value,
                    r.resolved_unit
                )
            },
        );
    let fmt_opt = |v: f64| {
        if v.is_finite() {
            v.to_string()
        } else {
            "n/a".to_owned()
        }
    };
    let fmt_maybe = |v: Option<f64>| v.map_or_else(|| "n/a".to_owned(), fmt_opt);
    let nom_verdict_str = match out.nominal_compliant {
        Some(true) => "pass",
        Some(false) => "fail",
        None => "n/a",
    };

    let report_html = format!(
        "<!doctype html><html lang=\"en\"><meta charset=\"utf-8\"><title>Assembly UQ study: {}</title><body><h1>Assembly uncertainty study: {}</h1><p>Semantics: v{}. Authority: Estimated. Status: {} ({}). Method: {}. Probe: {}.{} [{}]. Requirement: {}. Samples: {}/{} (evals {}/{}).</p><p>Nominal: {} ({}). Distribution mean: {}, Variance: {}, Model spread (SD): {}, Estimator SE: {} ({}).</p><p>Range: [{}, {}], Quantiles (q05/q50/q95): [{}, {}, {}] ({}). Pass probability: {} ({}).</p><p>Anytime CS: {}</p><p>DRO-CVaR: {}</p><p>{}</p><p>Trace: {}</p></body></html>",
        escape_html(&a.spec.name),
        escape_html(&a.spec.name),
        out.uq_semantics_version,
        escape_html(out.status),
        escape_html(&out.stop_reason),
        escape_html(&out.method),
        escape_html(&out.probe),
        escape_html(&out.stat),
        escape_html(&out.unit),
        escape_html(&req_label),
        out.samples_completed,
        out.samples_planned,
        out.budget.evals_used,
        out.budget.max_evals,
        fmt_maybe(out.nominal_value),
        nom_verdict_str,
        fmt_opt(out.mean),
        fmt_opt(out.variance),
        fmt_opt(out.std_dev),
        fmt_maybe(out.standard_error),
        escape_html(out.standard_error_reason.as_deref().unwrap_or("computed")),
        fmt_opt(out.min),
        fmt_opt(out.max),
        fmt_maybe(out.q05),
        fmt_maybe(out.q50),
        fmt_maybe(out.q95),
        escape_html(out.tail_quantiles_reason.as_deref().unwrap_or("computed")),
        out.compliance_prob
            .map_or_else(|| "n/a".to_owned(), |p| p.to_string()),
        escape_html(out.compliance_prob_model.as_deref().unwrap_or("none")),
        escape_html(&cs_json),
        escape_html(&dro_cvar_summary),
        escape_html(NO_CLAIM),
        escape_html(&trace_hash),
    );

    let mut package = EvidencePackage::new(Provenance::new(
        format!("fs-cli/{}+{DRIVER}", env!("CARGO_PKG_VERSION")),
        hash_bytes(include_bytes!("../../../../constellation.lock")).to_hex(),
    ));
    let claim_disp = if out.std_dev.is_finite() {
        out.std_dev.abs()
    } else {
        f64::INFINITY
    };
    package = package.with_claim(Claim::estimated(
        "assembly.uncertainty-study",
        format!(
            "Assembly UQ study `{}` uq_v={} status={} stop={} method={} probe={}.{} unit={} requirement={req_label} samples={}/{} evals={}/{} nominal={}({}) mean={} var={} sd={} se={} prob={}({}) cs={cs_json} dro_cvar={dro_cvar_verdict_tag} trace={trace_hash}. {NO_CLAIM}\n{report_json}",
            a.spec.name,
            out.uq_semantics_version,
            out.status,
            out.stop_reason,
            out.method,
            out.probe,
            out.stat,
            out.unit,
            out.samples_completed,
            out.samples_planned,
            out.budget.evals_used,
            out.budget.max_evals,
            fmt_maybe(out.nominal_value),
            nom_verdict_str,
            fmt_opt(out.mean),
            fmt_opt(out.variance),
            fmt_opt(out.std_dev),
            fmt_maybe(out.standard_error),
            fmt_maybe(out.compliance_prob),
            out.compliance_prob_model.as_deref().unwrap_or("none"),
        ),
        &out.method,
        claim_disp,
    ));
    let package_json = package
        .to_json()
        .map_err(|e| Failure::refused("cli-assembly-study-package", e.to_string()))?;
    let checked = fs_checker::check(&package);
    if !checked.passed() {
        return Err(Failure::refused(
            "cli-assembly-study-package",
            format!("checker refused UQ package: {:?}", checked.findings()),
        ));
    }

    let uq_ckpt_json = out.checkpoint.as_ref().map(serialize_uq_checkpoint);
    let mut extra_artifacts: Vec<(&str, &str, &[u8])> = vec![
        ("samples", "study-uq-samples", samples_json.as_bytes()),
        ("report_html", "study-report-html", report_html.as_bytes()),
        ("report_json", "study-report-json", report_json.as_bytes()),
        ("package", "study-package", package_json.as_bytes()),
    ];
    if let Some(ckpt_s) = uq_ckpt_json.as_deref() {
        extra_artifacts.push(("uq_checkpoint", "study-uq-checkpoint", ckpt_s.as_bytes()));
    }
    let receipt_extra = format!(
        ",\"kind\":\"uncertainty\",\"authority\":\"Estimated\",\"uq_semantics_version\":{},\"stop_reason\":{},{question},\"method\":{},\"probe\":{},\"stat\":{},\"unit\":{},\"samples_completed\":{},\"samples_planned\":{},\"evaluations_used\":{},\"evaluations_remaining\":{},\"budget_summary\":{budget_json},\"nominal_value\":{},\"nominal_compliant\":{},\"mean\":{},\"variance\":{},\"std_dev\":{},\"estimator_se\":{},\"standard_error\":{},\"standard_error_reason\":{},\"q05\":{},\"q50\":{},\"q95\":{},\"tail_quantiles_reason\":{},\"compliance_prob\":{},\"compliance_prob_model\":{},\"anytime_cs\":{cs_json},\"tangent_verification\":{tv_json},\"dro_cvar\":{dro_cvar_json},\"trace_hash\":{}",
        out.uq_semantics_version,
        quoted(&out.stop_reason),
        quoted(&out.method),
        quoted(&out.probe),
        quoted(&out.stat),
        quoted(&out.unit),
        out.samples_completed,
        out.samples_planned,
        out.budget.evals_used,
        out.budget.evals_remaining,
        opt_f64_json(out.nominal_value),
        opt_bool_json(out.nominal_compliant),
        fmt_f64_json(out.mean),
        fmt_f64_json(out.variance),
        fmt_f64_json(out.std_dev),
        opt_f64_json(out.standard_error),
        opt_f64_json(out.standard_error),
        opt_str_json(out.standard_error_reason.as_deref()),
        opt_f64_json(out.q05),
        opt_f64_json(out.q50),
        opt_f64_json(out.q95),
        opt_str_json(out.tail_quantiles_reason.as_deref()),
        opt_f64_json(out.compliance_prob),
        opt_str_json(out.compliance_prob_model.as_deref()),
        quoted(&trace_hash),
    );
    commit_study_op(
        a,
        ledger,
        predecessor,
        out.status,
        wall_s,
        &[],
        &extra_artifacts,
        &receipt_extra,
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn commit_study_op(
    a: &AdmittedStudy,
    ledger: &Ledger,
    predecessor: Option<ContentHash>,
    status: &'static str,
    wall_s: f64,
    metrics: &[(i64, String, f64)],
    extra_artifacts: &[(&str, &str, &[u8])],
    receipt_extra: &str,
) -> Result<(String, String, &'static str)> {
    check_completion_wall(status, wall_s, a.effective_wall_budget_s)?;
    // Defense-in-depth artifact size check before mutating ledger.
    let mut output_bytes: u64 = 0;
    for &(key, _, bytes) in extra_artifacts {
        let len = bytes.len() as u64;
        if len > MAX_ARTIFACT_BYTES {
            return Err(Failure::refused(
                "cli-assembly-study-memory-budget",
                format!(
                    "study output artifact `{key}` ({len} B) exceeds maximum artifact limit {MAX_ARTIFACT_BYTES} B"
                ),
            ));
        }
        output_bytes = output_bytes.saturating_add(len);
    }
    if output_bytes > a.effective_mem_budget_bytes {
        return Err(Failure::refused(
            "cli-assembly-study-memory-budget",
            format!(
                "study output artifacts ({output_bytes} B) exceed effective memory budget {} B",
                a.effective_mem_budget_bytes
            ),
        ));
    }

    let versions = format!(
        "{{\"driver\":{DRIVER:?},\"crate\":{:?},\"constellation_lock\":\"{}\"}}",
        env!("CARGO_PKG_VERSION"),
        hash_bytes(include_bytes!("../../../../constellation.lock")).to_hex()
    );
    let budget_json = format!(
        "{{\"wall_s\":{},\"memory_bytes\":{},\"max_evals\":{}}}",
        a.effective_wall_budget_s, a.effective_mem_budget_bytes, a.spec.max_evals
    );
    let cap_json = format!(
        "{{\"ops\":[{}]}}",
        a.effective_study_grants
            .iter()
            .map(|o| quoted(o))
            .collect::<Vec<_>>()
            .join(",")
    );
    let seed = a.spec.seed.to_le_bytes();
    let ir_json = format!(
        "{{\"op\":\"assembly-study\",\"study_id\":{},\"name\":{},\"kind\":{}}}",
        quoted(&a.study_id.to_hex()),
        quoted(&a.spec.name),
        quoted(a.spec.kind.as_str())
    );

    ledger.begin_write()?;
    let res = (|| -> Result<(String, Option<String>)> {
        let op = ledger.begin_op(
            Some(a.study_id.as_bytes()),
            &ir_json,
            &FiveExplicits {
                seed: &seed,
                versions: &versions,
                budget: &budget_json,
                capability: &cap_json,
            },
            STUDY_OP_START_T,
        )?;
        let mut linked_in = std::collections::BTreeSet::new();
        let mut link_in = |hash: ContentHash| -> Result<()> {
            if linked_in.insert(hash) {
                ledger.link(op, &hash, EdgeRole::In)?;
            }
            Ok(())
        };
        if let Some(prev) = predecessor {
            link_in(prev)?;
        }
        let src_art = ledger.put_artifact("study-source", a.study_source.as_bytes(), None)?;
        link_in(src_art.hash)?;
        let asm_hash = retain_input(ledger, "study-assembly-source", &a.assembly_bytes)?;
        link_in(asm_hash)?;

        let mut pack_hashes_json = String::from("[");
        for (i, bytes) in a.base_pack_bytes.iter().enumerate() {
            let hash = retain_input(ledger, "study-card-pack", bytes)?;
            link_in(hash)?;
            if i > 0 {
                pack_hashes_json.push(',');
            }
            pack_hashes_json.push_str(&quoted(&hash.to_hex()));
        }
        pack_hashes_json.push(']');

        let mut disc_packs_json = String::from("[");
        for (i, dv) in a.spec.discrete_vars.iter().enumerate() {
            if i > 0 {
                disc_packs_json.push(',');
            }
            disc_packs_json.push('[');
            for (j, bytes) in dv.option_bytes.iter().enumerate() {
                let hash = retain_input(ledger, "study-card-pack", bytes)?;
                link_in(hash)?;
                if j > 0 {
                    disc_packs_json.push(',');
                }
                disc_packs_json.push_str(&quoted(&hash.to_hex()));
            }
            disc_packs_json.push(']');
        }
        disc_packs_json.push(']');

        let mut linked_out = std::collections::BTreeSet::new();
        let mut refs = String::new();
        for &(key, kind, bytes) in extra_artifacts {
            let art = ledger.put_artifact(kind, bytes, None)?;
            if linked_out.insert(art.hash) {
                ledger.link(op, &art.hash, EdgeRole::Out)?;
            }
            let _ = write!(refs, ",{key:?}:{}", quoted(&art.hash.to_hex()));
        }

        let revision = decision_revision(a);
        let receipt = format!(
            "{{\"schema\":{STUDY_RUN_RECEIPT_SCHEMA:?},\"driver\":{DRIVER:?},\"decision_revision\":{revision:?},\"study_id\":{},\"name\":{},\"status\":{},\"source\":{},\"assembly_source\":{},\"card_packs\":{pack_hashes_json},\"discrete_option_packs\":{disc_packs_json},\"predecessor\":{}{receipt_extra}{refs}}}",
            quoted(&a.study_id.to_hex()),
            quoted(&a.spec.name),
            quoted(status),
            quoted(&src_art.hash.to_hex()),
            quoted(&asm_hash.to_hex()),
            predecessor.map_or_else(|| "null".to_owned(), |h| quoted(&h.to_hex())),
        );
        // A restart can reproduce an already sealed step byte for byte.
        // Keep its sole producer and wall metric. Discard this attempt's
        // provisional operation and edges before reading that receipt.
        let hash = hash_bytes(receipt.as_bytes());
        let pointer = format!("study-{}", hash.to_hex());
        if ledger.artifact_output_seal(&hash)?.is_some() {
            return Ok((pointer, None));
        }
        let rec_art = ledger.put_artifact(RECEIPT_KIND, receipt.as_bytes(), None)?;
        if linked_out.insert(rec_art.hash) {
            ledger.link(op, &rec_art.hash, EdgeRole::Out)?;
        }
        ledger.seal_artifact_output(&rec_art.hash, op)?;
        record_study_wall_s(ledger, op, wall_s)?;
        for (_, name, value) in metrics {
            ledger.record_metric(op, STUDY_OP_END_T, name, *value)?;
        }
        ledger.finish_op(op, OpOutcome::Ok, None, STUDY_OP_END_T)?;
        Ok((pointer, Some(receipt)))
    })();
    match res {
        Ok((pointer, None)) => {
            ledger.rollback()?;
            let held = load_receipt(ledger, &pointer)?;
            Ok((pointer, held.text, status))
        }
        Ok((pointer, Some(receipt))) => {
            ledger.commit()?;
            Ok((pointer, receipt, status))
        }
        Err(e) => {
            let _ = ledger.rollback();
            Err(e)
        }
    }
}

fn build_design_html(
    a: &AdmittedStudy,
    out: &DesignRunOutcome,
    trace_hash: &str,
    card_labels: Vec<String>,
) -> String {
    let ckpt = &out.checkpoint;
    let mut checks = String::new();
    if let Some((budget, artifact, _)) = &out.optimum_budget {
        let stored = std::str::from_utf8(&artifact.bytes)
            .ok()
            .and_then(|text| JsonValue::parse(text).ok());
        checks.push_str("<table><tr><th>Requirement</th><th>Probe</th><th>Limit</th><th>Nominal margin</th><th>Outcome</th><th>Missing bounds</th></tr>");
        for (i, r) in budget.requirements.iter().enumerate() {
            let case = stored
                .as_ref()
                .and_then(|table| {
                    let rows = table.get("requirements")?.as_array()?;
                    rows.get(i)?.str_field("scenario")
                })
                .map_or_else(String::new, |case| {
                    format!(" in the case {}", escape_html(case))
                });
            let unit = escape_html(&r.unit);
            let relation = a
                .base_assembly
                .requirements
                .iter()
                .find(|req| req.id == r.id)
                .map(|req| req.relation)
                .or_else(|| {
                    a.spec
                        .constraints
                        .iter()
                        .enumerate()
                        .find(|(i, _)| eval::constraint_id(a, *i) == r.id)
                        .map(|(_, c)| c.relation)
                })
                .map_or("", relation_label);
            let _ = write!(
                checks,
                "<tr><td>{}{case}</td><td>{}</td><td>{relation} {} {unit}</td><td>{} {unit}</td><td>{}</td><td>{}</td></tr>",
                escape_html(&r.id),
                escape_html(&r.qoi),
                r.effective_limit,
                r.nominal_margin,
                escape_html(&r.outcome),
                escape_html(&r.unmeasured_terms.join(", ")),
            );
        }
        checks.push_str("</table>");
    } else {
        checks.push_str("<p>No uncertainty budget was evaluated.</p>");
    }
    let mut rows = String::new();
    for r in &ckpt.iterates {
        let _ = writeln!(
            rows,
            "<tr><td>{}</td><td>{}</td><td>{:.6e}</td><td>{:.6e}</td><td>{:.3e}</td><td>{}</td><td>{}</td></tr>",
            r.iter,
            r.evals_used,
            r.raw_objective_qoi,
            r.scalar_objective,
            r.max_violation,
            r.feasible,
            r.kkt_residual
                .map_or_else(|| "n/a".to_owned(), |k| format!("{k:.3e}"))
        );
    }
    let obj_label = a.spec.objective.as_ref().map_or_else(
        || "n/a".to_owned(),
        |o| {
            let u = ckpt
                .best_point
                .as_ref()
                .map_or(o.resolved_unit.as_str(), |b| b.objective_unit.as_str());
            let intent = objective_label(o.sense);
            let target = o
                .target
                .map_or_else(String::new, |t| format!(" {} {u}", t.value));
            let achieved = ckpt.best_point.as_ref().map_or_else(
                || "no selected design".to_owned(),
                |p| format!("selected value {} {u}", p.raw_objective_qoi),
            );
            format!(
                "{}.{} [{u}] {intent}{target}, {achieved}",
                o.probe,
                o.stat.as_str()
            )
        },
    );
    let selected = ckpt.best_point.as_ref().map_or_else(
        || "none".to_owned(),
        |best| {
            a.spec
                .continuous_vars
                .iter()
                .zip(&best.x)
                .map(|(v, x)| format!("{} = {x} SI {}", v.name, spec::fmt_dims(v.initial.dims)))
                .chain(card_labels)
                .collect::<Vec<_>>()
                .join(", ")
        },
    );
    let constraints_html = if a.spec.constraints.is_empty() {
        "none".to_owned()
    } else {
        a.spec
            .constraints
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let u = ckpt
                    .best_point
                    .as_ref()
                    .and_then(|b| b.constraint_units.get(i))
                    .map(String::as_str)
                    .filter(|u| !u.is_empty())
                    .unwrap_or(c.resolved_unit.as_str());
                let observed = ckpt
                    .best_point
                    .as_ref()
                    .and_then(|b| b.constraint_values.get(i))
                    .map_or_else(
                        || "no selected design".to_owned(),
                        |&v| {
                            format!(
                                "selected value {v} {u}, nominal margin {} {u}",
                                -eval::constraint_residual(c, v)
                            )
                        },
                    );
                format!(
                    "{}:{}.{} [{u}] {} {} {u}, {observed}",
                    c.name,
                    c.probe,
                    c.stat.as_str(),
                    relation_label(c.relation),
                    c.limit.value
                )
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    let goodhart_html = goodhart::render_goodhart_html(&out.goodhart);
    let doe_html = render_doe_ranking_html(ckpt);
    let mf_html = out.multifidelity_report.as_ref().map_or_else(String::new, |rep| {
        format!(
            "<h2>Multifidelity pruning ({})</h2><p>{}</p>",
            escape_html(&rep.axis),
            escape_html(&rep.summary),
        )
    });
    format!(
        "<!doctype html><html lang=\"en\"><meta charset=\"utf-8\"><title>Assembly design study: {}</title><body><h1>Assembly design study: {}</h1><p>Authority: Estimated. Status: {}. Solver: {}. Stop: {}. Objective: {}. Selected inputs: {}. Constraints: {}. Iterations: {}. Evaluations: {}. Rejected trials: {}.</p><h2>Requirement checks ({})</h2>{checks}{mf_html}{goodhart_html}{doe_html}<p>{}</p><table><tr><th>Iter</th><th>Evals</th><th>Raw QoI</th><th>Scalar J</th><th>Max Viol</th><th>Feasible</th><th>KKT</th></tr>{rows}</table><p>Trace: {}</p></body></html>",
        escape_html(&a.spec.name),
        escape_html(&a.spec.name),
        escape_html(out.status),
        escape_html(&ckpt.solver_used),
        escape_html(&out.stop_reason),
        escape_html(&obj_label),
        escape_html(&selected),
        escape_html(&constraints_html),
        ckpt.completed_iters,
        ckpt.evals_used,
        ckpt.rejected_trial_count,
        escape_html(out.optimum_budget_target.unwrap_or("none")),
        escape_html(NO_CLAIM),
        escape_html(trace_hash),
    )
}

fn sorted_doe_iterates(ckpt: &DesignCheckpoint) -> Vec<&engine::DesignIterate> {
    let mut ranked: Vec<&engine::DesignIterate> = ckpt.iterates.iter().collect();
    ranked.sort_by(|a, b| {
        (!a.feasible)
            .cmp(&(!b.feasible))
            .then_with(|| a.max_violation.total_cmp(&b.max_violation))
            .then_with(|| a.scalar_objective.total_cmp(&b.scalar_objective))
            .then_with(|| a.iter.cmp(&b.iter))
    });
    ranked
}

fn serialize_doe_ranking(ckpt: &DesignCheckpoint) -> String {
    if ckpt.solver_used != "fs-uq-lhs-doe" {
        return "null".to_owned();
    }
    let ranked = sorted_doe_iterates(ckpt);
    let mut out = String::from("[");
    for (idx, r) in ranked.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let xs = r
            .x
            .iter()
            .map(|&v| fmt_f64_json(v))
            .collect::<Vec<_>>()
            .join(",");
        let ds = r
            .discrete
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let ws_suffix = r
            .worst_scenario
            .as_deref()
            .map(|w| format!(",\"worst_scenario\":{}", quoted(w)))
            .unwrap_or_default();
        let _ = write!(
            out,
            "{{\"rank\":{},\"iter\":{},\"feasible\":{},\"max_violation\":{},\"raw_objective_qoi\":{},\"scalar_objective\":{},\"x\":[{xs}],\"discrete\":[{ds}]{ws_suffix}}}",
            idx + 1,
            r.iter,
            r.feasible,
            fmt_f64_json(r.max_violation),
            fmt_f64_json(r.raw_objective_qoi),
            fmt_f64_json(r.scalar_objective),
        );
    }
    out.push(']');
    out
}

fn render_doe_ranking_html(ckpt: &DesignCheckpoint) -> String {
    if ckpt.solver_used != "fs-uq-lhs-doe" {
        return String::new();
    }
    let ranked = sorted_doe_iterates(ckpt);
    let mut out = String::from(
        "<h2>DOE Ranking (Feasible First)</h2><table><tr><th>Rank</th><th>Iter</th><th>Feasible</th><th>Max Viol</th><th>Raw QoI</th><th>Scalar J</th></tr>",
    );
    for (idx, r) in ranked.iter().enumerate() {
        let _ = write!(
            out,
            "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
            idx + 1,
            r.iter,
            r.feasible,
            r.max_violation,
            r.raw_objective_qoi,
            r.scalar_objective,
        );
    }
    out.push_str("</table>");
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

fn reconstruct_admitted_from_ledger(ledger: &Ledger, receipt: &JsonValue) -> Result<AdmittedStudy> {
    let src_bytes = linked(ledger, receipt, "source", "study-source")?;
    let src_text = std::str::from_utf8(&src_bytes)
        .map_err(|e| Failure::refused("cli-assembly-study-resume", e.to_string()))?;
    let asm_bytes = linked(ledger, receipt, "assembly_source", "study-assembly-source")?;
    let pack_hashes = receipt
        .get("card_packs")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| Failure::refused("cli-assembly-study-resume", "missing card_packs array"))?;
    let mut base_pack_bytes = Vec::with_capacity(pack_hashes.len());
    let mut base_pack_hashes = Vec::with_capacity(pack_hashes.len());
    for item in pack_hashes {
        let hex = item
            .as_str()
            .ok_or_else(|| Failure::refused("cli-assembly-study-resume", "invalid pack hash"))?;
        let h = ContentHash::from_hex(hex)
            .ok_or_else(|| Failure::refused("cli-assembly-study-resume", "malformed pack hash"))?;
        let b = artifact(ledger, h, "study-card-pack")?;
        base_pack_hashes.push(hash_bytes(&b));
        base_pack_bytes.push(b);
    }

    // Re-parse the study spec using a temp snapshot dir containing only in-memory bytes:
    // we write no files; instead we parse spec fields from a temporary Path or re-admit via
    // a tiny in-memory override. Simplest source-free path: write nothing; reconstruct directly!
    let mut disc_bytes_groups: Vec<Vec<Vec<u8>>> = Vec::new();
    if let Some(groups) = receipt
        .get("discrete_option_packs")
        .and_then(JsonValue::as_array)
    {
        for grp in groups {
            let arr = grp.as_array().ok_or_else(|| {
                Failure::refused("cli-assembly-study-resume", "invalid discrete_option_packs")
            })?;
            let mut row = Vec::with_capacity(arr.len());
            for item in arr {
                let hex = item.as_str().ok_or_else(|| {
                    Failure::refused("cli-assembly-study-resume", "invalid discrete pack hash")
                })?;
                let h = ContentHash::from_hex(hex).ok_or_else(|| {
                    Failure::refused("cli-assembly-study-resume", "malformed discrete pack hash")
                })?;
                row.push(artifact(ledger, h, "study-card-pack")?);
            }
            disc_bytes_groups.push(row);
        }
    }

    // Parse study metadata without re-reading external filesystem paths.
    reconstruct_study_from_retained_bytes(
        src_text,
        asm_bytes,
        base_pack_bytes,
        &base_pack_hashes,
        disc_bytes_groups,
    )
}

fn reconstruct_study_from_retained_bytes(
    src_text: &str,
    asm_bytes: Vec<u8>,
    base_pack_bytes: Vec<Vec<u8>>,
    base_pack_hashes: &[ContentHash],
    disc_bytes_groups: Vec<Vec<Vec<u8>>>,
) -> Result<AdmittedStudy> {
    // Parse study structure without touching the filesystem.
    let pack_refs: Vec<&[u8]> = base_pack_bytes.iter().map(Vec::as_slice).collect();
    let catalog =
        PackCatalog::from_raw_bytes(&pack_refs).map_err(|e| Failure::refused(e.code, e.what))?;
    let base_assembly = admit_assembly_source(&asm_bytes, &catalog)
        .map_err(|e| Failure::refused(e.code, e.what))?;
    admit_retained_spec(
        src_text,
        asm_bytes,
        base_pack_bytes,
        base_pack_hashes,
        disc_bytes_groups,
        base_assembly,
    )
}

fn admit_retained_spec(
    src_text: &str,
    asm_bytes: Vec<u8>,
    base_pack_bytes: Vec<Vec<u8>>,
    base_pack_hashes: &[ContentHash],
    disc_bytes_groups: Vec<Vec<Vec<u8>>>,
    base_assembly: fs_fsim::codec::AdmittedAssembly,
) -> Result<AdmittedStudy> {
    // Parse directly from the retained s-expression without touching the filesystem.
    spec::admit_study_source_in_memory(
        src_text,
        asm_bytes,
        base_pack_bytes,
        base_pack_hashes,
        disc_bytes_groups,
        base_assembly,
    )
}

struct LoadedReceipt {
    hash: ContentHash,
    text: String,
    value: JsonValue,
}

fn open_ledger(path: &Path) -> Result<Ledger> {
    let s = path
        .to_str()
        .ok_or_else(|| Failure::input("cli-study-ledger-path", "ledger path is not UTF-8"))?;
    Ok(Ledger::open(s)?)
}

fn load_receipt(ledger: &Ledger, pointer: &str) -> Result<LoadedReceipt> {
    let hash = pointer
        .strip_prefix("study-")
        .and_then(ContentHash::from_hex)
        .ok_or_else(|| {
            Failure::refused(
                "cli-study-run-id",
                "expected study- followed by a 64-digit receipt hash",
            )
        })?;
    let bytes = artifact(ledger, hash, RECEIPT_KIND)?;
    let text = String::from_utf8(bytes)
        .map_err(|e| Failure::refused("cli-study-receipt", e.to_string()))?;
    let value = JsonValue::parse(&text)
        .map_err(|e| Failure::refused("cli-study-receipt", format!("invalid receipt JSON: {e}")))?;
    if value.str_field("schema") != Some(STUDY_RUN_RECEIPT_SCHEMA)
        || value.str_field("driver") != Some(DRIVER)
    {
        return Err(Failure::refused(
            "cli-study-receipt",
            format!("run {pointer} is not an `{DRIVER}` receipt"),
        ));
    }
    Ok(LoadedReceipt { hash, text, value })
}

// One ledger assigns one envelope to each content hash. Derive the pack kind
// from the same wire tags as PackCatalog, never from a filename or variable.
fn shared_input_kind(role: &str, bytes: &[u8]) -> Option<&'static str> {
    match role {
        "study-assembly-source" => Some(ASSEMBLY_SOURCE_KIND),
        "study-card-pack" => match bytes.get(..8) {
            Some(b"FSMCDPK\0") => Some(CardPackKind::Material.artifact_kind()),
            Some(b"FSINTPK\0") => Some(CardPackKind::Interface.artifact_kind()),
            _ => None,
        },
        _ => None,
    }
}

fn retain_input(ledger: &Ledger, role: &str, bytes: &[u8]) -> Result<ContentHash> {
    // An existing study-only ledger must still resume without rewriting history.
    let kind = if ledger
        .artifact_info(&hash_bytes(bytes))?
        .is_some_and(|i| i.kind == role)
    {
        role
    } else {
        shared_input_kind(role, bytes).ok_or_else(|| {
            Failure::refused("cli-assembly-study-pack", "unknown assembly input format")
        })?
    };
    Ok(ledger.put_artifact(kind, bytes, None)?.hash)
}

fn artifact(ledger: &Ledger, hash: ContentHash, kind: &str) -> Result<Vec<u8>> {
    let info = ledger
        .artifact_info(&hash)?
        .ok_or_else(|| Failure::refused("cli-study-artifact", "missing study artifact"))?;
    let bytes = ledger
        .get_artifact_bounded(&hash, MAX_ARTIFACT_BYTES)?
        .ok_or_else(|| Failure::refused("cli-study-artifact", "missing study artifact bytes"))?;
    if info.kind != kind && shared_input_kind(kind, &bytes) != Some(info.kind.as_str()) {
        return Err(Failure::refused(
            "cli-study-artifact",
            format!("expected artifact kind `{kind}`, found `{}`", info.kind),
        ));
    }
    Ok(bytes)
}

fn linked(ledger: &Ledger, value: &JsonValue, key: &str, kind: &str) -> Result<Vec<u8>> {
    let hash = value
        .str_field(key)
        .and_then(ContentHash::from_hex)
        .ok_or_else(|| Failure::refused("cli-study-receipt", format!("missing `{key}` hash")))?;
    artifact(ledger, hash, kind)
}

#[allow(clippy::too_many_arguments)]
fn format_study_output(
    ledger: &Ledger,
    ledger_path: &Path,
    pointer: &str,
    receipt_json: &str,
    status: &str,
    wall_consumed_s: f64,
    wall_remaining_s: f64,
    mode: OutputMode,
) -> CommandOutput {
    let stdout = if matches!(mode, OutputMode::Json) {
        format!(
            "{{\"command\":\"study\",\"status\":\"ok\",\"run\":{},\"driver\":{DRIVER:?},\"authority\":\"Estimated\",\"study_status\":{},\"wall_consumed_s\":{},\"wall_remaining_s\":{},\"receipt\":{receipt_json}}}\n",
            quoted(pointer),
            quoted(status),
            fmt_f64_json(wall_consumed_s),
            fmt_f64_json(wall_remaining_s),
        )
    } else {
        let mut text = format!(
            "command=study\nstatus=ok\nrun={pointer}\ndriver={DRIVER}\nauthority=Estimated\nstudy_status={status}\nwall_consumed_s={wall_consumed_s:.6}\nwall_remaining_s={wall_remaining_s:.6}\n"
        );
        if let Ok(val) = JsonValue::parse(receipt_json) {
            if let Some(pm) = val.str_field("pruning_mode")
                && pm != "exhaustive"
            {
                let _ = writeln!(text, "pruning_mode={pm}");
            }
            if let Some(sw) = val.get("solver_work") {
                if let Some(st) = sw.f64_field("steps") {
                    let _ = writeln!(text, "solver_steps={}", st.round() as u64);
                }
                if let Some(us) = sw.f64_field("unknown_steps") {
                    let _ = writeln!(text, "solver_unknown_steps={}", us.round() as u64);
                }
            }
            if let Some(sum) = val.str_field("multifidelity_summary") {
                let _ = writeln!(text, "multifidelity_summary={}", crate::escape_text(sum));
            }
        }
        text
    };
    let exit_code = if status == "budget-exhausted" {
        exit::BUDGET
    } else {
        exit::SUCCESS
    };
    let mut out = CommandOutput {
        exit_code,
        stdout,
        stderr: String::new(),
    };
    found::add(&mut out, ledger, ledger_path, pointer, receipt_json, mode);
    out
}

/// Deterministic budget summary persisted inside content-addressed receipts & reports.
/// Wall-clock consumption lives in the ledger's `study.consumed_wall_s` metric and
/// the top-level CLI envelope to preserve content-addressed receipt determinism.
fn serialize_budget_summary(b: &BudgetSummary) -> String {
    format!(
        "{{\"max_evals\":{},\"evals_used\":{},\"evals_remaining\":{},\"verification_evals\":{},\"failed_trial_evals\":{},\"effective_wall_budget_s\":{},\"effective_mem_budget_bytes\":{},\"estimated_mem_bytes\":{}}}",
        b.max_evals,
        b.evals_used,
        b.evals_remaining,
        b.verification_evals,
        b.failed_trial_evals,
        fmt_f64_json(b.effective_wall_budget_s),
        b.effective_mem_budget_bytes,
        b.estimated_mem_bytes,
    )
}

fn failure_output(command: &'static str, mode: OutputMode, e: Failure) -> CommandOutput {
    refusal(
        mode,
        e.exit,
        &Diagnostic::new(
            command,
            e.code,
            e.message,
            "inspect the assembly study declaration, model cards, or ledger receipt",
        ),
        None,
    )
}

fn quoted(s: &str) -> String {
    let mut out = String::new();
    push_json_string(&mut out, s);
    out
}

fn fmt_f64_json(v: f64) -> String {
    if v.is_finite() {
        format!("{:.17e}", if v == 0.0 { 0.0 } else { v })
    } else {
        "null".to_owned()
    }
}

fn opt_f64_json(v: Option<f64>) -> String {
    v.map_or_else(|| "null".to_owned(), fmt_f64_json)
}

fn fmt_f64_vec(xs: &[f64]) -> String {
    let mut out = String::from("[");
    for (i, &v) in xs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&fmt_f64_json(v));
    }
    out.push(']');
    out
}

fn fmt_usize_vec(xs: &[usize]) -> String {
    let mut out = String::from("[");
    for (i, &v) in xs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{v}");
    }
    out.push(']');
    out
}

fn serialize_gradient_verification(v: &VerifiedGradientRecord) -> String {
    let mut pairs_s = String::from("[");
    for (i, &(a, fd)) in v.pairs.iter().enumerate() {
        if i > 0 {
            pairs_s.push(',');
        }
        let _ = write!(pairs_s, "[{},{}]", fmt_f64_json(a), fmt_f64_json(fd));
    }
    pairs_s.push(']');
    format!(
        "{{\"pass\":{},\"max_rel_err\":{},\"informative_directions\":{},\"tolerance\":{},\"fd_eps\":{},\"gradient\":{},\"pairs\":{pairs_s}}}",
        v.pass,
        fmt_f64_json(v.max_rel_err),
        v.informative_directions,
        fmt_f64_json(v.tolerance),
        fmt_f64_json(v.fd_eps),
        fmt_f64_vec(&v.gradient),
    )
}

fn serialize_probe_gradient_verifications(items: &[ProbeGradientVerification]) -> String {
    let mut out = String::from("[");
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let rec = serialize_gradient_verification(&item.record);
        let _ = write!(
            out,
            "{{\"role\":{},\"probe\":{},\"stat\":{},\"sign\":{},\"direction_scales\":{},\"verification\":{rec}}}",
            quoted(&item.role),
            quoted(&item.probe),
            quoted(&item.stat),
            fmt_f64_json(item.sign),
            fmt_f64_vec(&item.direction_scales),
        );
    }
    out.push(']');
    out
}

fn serialize_kkt_state(k: &KktState) -> String {
    format!(
        "{{\"design_x\":{},\"discrete\":{},\"multipliers\":{},\"rho\":{},\"stationarity\":{},\"primal_feasibility\":{},\"dual_sign\":{},\"complementarity\":{},\"max_residual\":{},\"converged\":{}}}",
        fmt_f64_vec(&k.design_x),
        fmt_usize_vec(&k.discrete),
        fmt_f64_vec(&k.multipliers),
        fmt_f64_json(k.rho),
        fmt_f64_json(k.stationarity),
        fmt_f64_json(k.primal_feasibility),
        fmt_f64_json(k.dual_sign),
        fmt_f64_json(k.complementarity),
        fmt_f64_json(k.max_residual),
        k.converged,
    )
}

fn serialize_rejected_trial(t: &RejectedTrial) -> String {
    format!(
        "{{\"iter\":{},\"x\":{},\"discrete\":{},\"scalar_objective\":{},\"max_violation\":{},\"feasible\":{},\"al_value\":{},\"reason\":{}}}",
        t.iter,
        fmt_f64_vec(&t.x),
        fmt_usize_vec(&t.discrete),
        fmt_f64_json(t.scalar_objective),
        fmt_f64_json(t.max_violation),
        t.feasible,
        fmt_f64_json(t.al_value),
        quoted(&t.reason),
    )
}

fn serialize_design_iterate(r: &DesignIterate) -> String {
    let ks = r
        .kkt_state
        .as_ref()
        .map_or_else(|| "null".to_owned(), serialize_kkt_state);
    let ws = r
        .worst_scenario
        .as_deref()
        .map(|w| format!(",\"worst_scenario\":{}", quoted(w)))
        .unwrap_or_default();
    format!(
        "{{\"iter\":{},\"evals_used\":{},\"x\":{},\"discrete\":{},\"raw_objective_qoi\":{},\"scalar_objective\":{},\"max_violation\":{},\"feasible\":{},\"kkt_residual\":{},\"kkt_state\":{ks},\"step_norm\":{},\"energy_residual_j\":{}{ws}}}",
        r.iter,
        r.evals_used,
        fmt_f64_vec(&r.x),
        fmt_usize_vec(&r.discrete),
        fmt_f64_json(r.raw_objective_qoi),
        fmt_f64_json(r.scalar_objective),
        fmt_f64_json(r.max_violation),
        r.feasible,
        opt_f64_json(r.kkt_residual),
        fmt_f64_json(r.step_norm),
        opt_f64_json(r.energy_residual_j),
    )
}

fn fmt_str_vec(xs: &[String]) -> String {
    let mut out = String::from("[");
    for (i, s) in xs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&quoted(s));
    }
    out.push(']');
    out
}

fn serialize_design_point(p: &DesignEvalPoint) -> String {
    let mut scenario_suffix = String::new();
    if let Some(ws) = p.worst_scenario.as_deref() {
        let _ = write!(scenario_suffix, ",\"worst_scenario\":{}", quoted(ws));
    }
    if !p.scenario_results.is_empty() {
        scenario_suffix.push_str(",\"scenario_results\":[");
        for (idx, s) in p.scenario_results.iter().enumerate() {
            if idx > 0 {
                scenario_suffix.push(',');
            }
            let _ = write!(
                scenario_suffix,
                "{{\"name\":{},\"raw_objective_qoi\":{},\"scalar_objective\":{},\"max_violation\":{},\"feasible\":{},\"steps\":{},\"unknowns\":{}}}",
                quoted(&s.name),
                fmt_f64_json(s.raw_objective_qoi),
                fmt_f64_json(s.scalar_objective),
                fmt_f64_json(s.max_violation),
                s.feasible,
                s.steps,
                s.unknowns,
            );
        }
        scenario_suffix.push(']');
    }
    format!(
        "{{\"x\":{},\"discrete\":{},\"raw_objective_qoi\":{},\"objective_unit\":{},\"scalar_objective\":{},\"constraint_values\":{},\"constraint_units\":{},\"constraint_violations\":{},\"max_violation\":{},\"feasible\":{},\"energy_residual_j\":{},\"steps\":{},\"plan_hash\":{}{scenario_suffix}}}",
        fmt_f64_vec(&p.x),
        fmt_usize_vec(&p.discrete),
        fmt_f64_json(p.raw_objective_qoi),
        quoted(&p.objective_unit),
        fmt_f64_json(p.scalar_objective),
        fmt_f64_vec(&p.constraint_values),
        fmt_str_vec(&p.constraint_units),
        fmt_f64_vec(&p.constraint_violations),
        fmt_f64_json(p.max_violation),
        p.feasible,
        opt_f64_json(p.energy_residual_j),
        p.steps,
        quoted(&p.plan_hash),
    )
}

fn serialize_design_iterates(a: &AdmittedStudy, rows: &[DesignIterate]) -> String {
    let mut out = format!(
        "{{\"schema\":\"assembly-study-iterations-v1\",\"study_id\":{},\"iterations\":[",
        quoted(&a.study_id.to_hex())
    );
    for (i, r) in rows.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&serialize_design_iterate(r));
    }
    out.push_str("]}");
    out
}

fn serialize_uq_samples(a: &AdmittedStudy, sample_values: &[f64]) -> String {
    let mut samples_json = format!(
        "{{\"schema\":\"assembly-study-uq-samples-v1\",\"study_id\":{},\"samples\":[",
        quoted(&a.study_id.to_hex())
    );
    for (i, &v) in sample_values.iter().enumerate() {
        if i > 0 {
            samples_json.push(',');
        }
        let _ = write!(samples_json, "{v:.17e}");
    }
    samples_json.push_str("]}");
    samples_json
}

fn fmt_f64_bits(v: f64) -> String {
    format!("\"{:016x}\"", v.to_bits())
}

fn fmt_f64_bits_vec(xs: &[f64]) -> String {
    let mut out = String::from("[");
    for (i, &v) in xs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "\"{:016x}\"", v.to_bits());
    }
    out.push(']');
    out
}

fn parse_f64_bits_str(s: &str, label: &str) -> Result<f64> {
    if s.len() != 16 {
        return Err(Failure::refused(
            "cli-assembly-study-resume-corrupt",
            format!("invalid IEEE-754 hex width in `{label}`"),
        ));
    }
    let bits = u64::from_str_radix(s, 16).map_err(|_| {
        Failure::refused(
            "cli-assembly-study-resume-corrupt",
            format!("invalid IEEE-754 hex encoding in `{label}`"),
        )
    })?;
    let val = f64::from_bits(bits);
    if !val.is_finite() {
        return Err(Failure::refused(
            "cli-assembly-study-resume-corrupt",
            format!("non-finite IEEE-754 value in `{label}`"),
        ));
    }
    Ok(val)
}

fn parse_f64_bits_arr(v: &JsonValue, key: &str) -> Result<Vec<f64>> {
    let arr = v.get(key).and_then(JsonValue::as_array).ok_or_else(|| {
        Failure::refused(
            "cli-assembly-study-resume",
            format!("missing hex-float array `{key}`"),
        )
    })?;
    arr.iter()
        .map(|item| {
            let s = item.as_str().ok_or_else(|| {
                Failure::refused(
                    "cli-assembly-study-resume-corrupt",
                    format!("non-string item in `{key}`"),
                )
            })?;
            parse_f64_bits_str(s, key)
        })
        .collect()
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn hex_decode(s: &str, label: &str) -> Result<Vec<u8>> {
    if !s.len().is_multiple_of(2) {
        return Err(Failure::refused(
            "cli-assembly-study-resume-corrupt",
            format!("odd-length hex payload in `{label}`"),
        ));
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let raw = s.as_bytes();
    for pair in raw.chunks_exact(2) {
        let pair_str = std::str::from_utf8(pair).map_err(|_| {
            Failure::refused(
                "cli-assembly-study-resume-corrupt",
                format!("non-ASCII hex payload in `{label}`"),
            )
        })?;
        let byte = u8::from_str_radix(pair_str, 16).map_err(|_| {
            Failure::refused(
                "cli-assembly-study-resume-corrupt",
                format!("invalid hex byte in `{label}`"),
            )
        })?;
        out.push(byte);
    }
    Ok(out)
}

fn serialize_dfo_entries(entries: &[DfoReplayEntry]) -> String {
    let mut out = String::from("[");
    for (i, e) in entries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"coords_bits\":{},\"objective_bits\":{},\"residuals_bits\":{}}}",
            fmt_f64_bits_vec(&e.coords),
            fmt_f64_bits(e.objective),
            fmt_f64_bits_vec(&e.residuals),
        );
    }
    out.push(']');
    out
}

fn serialize_opt_f64_bits_vec(xs: Option<&[f64]>) -> String {
    xs.map_or_else(|| "null".to_owned(), fmt_f64_bits_vec)
}

fn serialize_design_checkpoint(c: &DesignCheckpoint) -> String {
    let cur = c
        .cur_pt
        .as_ref()
        .map_or_else(|| "null".to_owned(), serialize_design_point);
    let best = c
        .best_point
        .as_ref()
        .map_or_else(|| "null".to_owned(), serialize_design_point);
    let gv = c
        .gradient_verification
        .as_ref()
        .map_or_else(|| "null".to_owned(), serialize_gradient_verification);
    let pgv = serialize_probe_gradient_verifications(&c.probe_gradient_verifications);
    let inc_kkt = c
        .incumbent_kkt
        .as_ref()
        .map_or_else(|| "null".to_owned(), serialize_kkt_state);
    let last_rej = c
        .last_rejected_trial
        .as_ref()
        .map_or_else(|| "null".to_owned(), serialize_rejected_trial);
    let dfo_entries = serialize_dfo_entries(&c.dfo_combo_entries);
    let mf_json = c
        .multifidelity
        .as_ref()
        .map_or_else(|| "null".to_owned(), multifidelity::serialize_race_state);
    let mut iters = String::from("[");
    for (i, r) in c.iterates.iter().enumerate() {
        if i > 0 {
            iters.push(',');
        }
        iters.push_str(&serialize_design_iterate(r));
    }
    iters.push(']');
    format!(
        "{{\"schema\":{DESIGN_CHECKPOINT_SCHEMA_V2:?},\"study_id\":{},\"solver_used\":{},\"adjoint_refusal_reason\":{},\"gradient_verification\":{gv},\"probe_gradient_verifications\":{pgv},\"x_cur\":{},\"discrete_cur\":{},\"cur_pt\":{cur},\"multipliers\":{},\"rho\":{},\"outer_updates\":{},\"prev_outer_kkt\":{},\"prev_x_bits\":{},\"prev_grad_bits\":{},\"cached_al_grad_bits\":{},\"cached_lag_grad_bits\":{},\"dfo_combo_idx\":{},\"dfo_combo_entries\":{dfo_entries},\"completed_iters\":{},\"evals_used\":{},\"verification_evals\":{},\"failed_trial_evals\":{},\"rejected_trial_count\":{},\"last_rejected_trial\":{last_rej},\"iterates\":{iters},\"best_point\":{best},\"incumbent_kkt\":{inc_kkt},\"total_steps\":{},\"total_unknown_steps\":{},\"fine_unit_steps\":{},\"fine_unit_unknowns\":{},\"multifidelity\":{mf_json}}}",
        quoted(&c.study_id),
        quoted(&c.solver_used),
        c.adjoint_refusal_reason
            .as_deref()
            .map_or_else(|| "null".to_owned(), quoted),
        fmt_f64_vec(&c.x_cur),
        fmt_usize_vec(&c.discrete_cur),
        fmt_f64_vec(&c.multipliers),
        fmt_f64_json(c.rho),
        c.outer_updates,
        opt_f64_json(c.prev_outer_kkt),
        serialize_opt_f64_bits_vec(c.prev_x.as_deref()),
        serialize_opt_f64_bits_vec(c.prev_grad.as_deref()),
        serialize_opt_f64_bits_vec(c.cached_al_grad.as_deref()),
        serialize_opt_f64_bits_vec(c.cached_lag_grad.as_deref()),
        c.dfo_combo_idx,
        c.completed_iters,
        c.evals_used,
        c.verification_evals,
        c.failed_trial_evals,
        c.rejected_trial_count,
        c.total_steps,
        c.total_unknown_steps,
        c.fine_unit_steps,
        c.fine_unit_unknowns,
    )
}

fn serialize_uq_checkpoint(c: &UqCheckpoint) -> String {
    let native_hex = c
        .native_uq_bytes
        .as_deref()
        .map_or_else(|| "null".to_owned(), |b| quoted(&hex_encode(b)));
    format!(
        "{{\"schema\":{UQ_CHECKPOINT_SCHEMA_V1:?},\"study_id\":{},\"method\":{},\"uq_dim\":{},\"samples_planned\":{},\"replicates\":{},\"samples_per_replicate\":{},\"samples_completed\":{},\"evals_used\":{},\"verification_evals\":{},\"failed_trial_evals\":{},\"unit\":{},\"max_energy_residual_j\":{},\"sample_bits\":{},\"native_uq_hex\":{native_hex}}}",
        quoted(&c.study_id),
        quoted(&c.method),
        c.uq_dim,
        c.samples_planned,
        c.replicates,
        c.samples_per_replicate,
        c.samples_completed,
        c.evals_used,
        c.verification_evals,
        c.failed_trial_evals,
        quoted(&c.unit),
        opt_f64_json(c.max_energy_residual_j),
        fmt_f64_bits_vec(&c.sample_values),
    )
}

fn parse_design_point(bp: &JsonValue) -> Result<DesignEvalPoint> {
    let worst_scenario = bp.str_field("worst_scenario").map(str::to_owned);
    let mut scenario_results = Vec::new();
    if let Some(arr) = bp.get("scenario_results").and_then(JsonValue::as_array) {
        for item in arr {
            scenario_results.push(eval::ScenarioEvalSummary {
                name: item.str_field("name").unwrap_or("").to_owned(),
                steps: parse_usize_field(item, "steps")?,
                unknowns: parse_usize_field(item, "unknowns")?,
                raw_objective_qoi: parse_f64_field(item, "raw_objective_qoi")?,
                scalar_objective: parse_f64_field(item, "scalar_objective")?,
                max_violation: parse_f64_field(item, "max_violation")?,
                feasible: parse_bool_field(item, "feasible"),
            });
        }
    }
    Ok(DesignEvalPoint {
        x: parse_f64_arr(bp, "x")?,
        discrete: parse_usize_arr(bp, "discrete")?,
        raw_objective_qoi: parse_f64_field(bp, "raw_objective_qoi")?,
        objective_unit: bp.str_field("objective_unit").unwrap_or("SI").to_owned(),
        scalar_objective: parse_f64_field(bp, "scalar_objective")?,
        constraint_values: parse_f64_arr(bp, "constraint_values")?,
        constraint_units: bp
            .get("constraint_units")
            .and_then(JsonValue::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(JsonValue::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default(),
        constraint_violations: parse_f64_arr(bp, "constraint_violations")?,
        max_violation: parse_f64_field(bp, "max_violation")?,
        feasible: parse_bool_field(bp, "feasible"),
        energy_residual_j: bp.get("energy_residual_j").and_then(JsonValue::as_f64),
        steps: parse_usize_field(bp, "steps")?,
        plan_hash: bp.str_field("plan_hash").unwrap_or("").to_owned(),
        worst_scenario,
        scenario_results,
    })
}

fn parse_opt_f64_bits_arr(v: &JsonValue, key: &str) -> Result<Option<Vec<f64>>> {
    match v.get(key) {
        Some(JsonValue::Null) => Ok(None),
        Some(_) => parse_f64_bits_arr(v, key).map(Some),
        None => Err(Failure::refused(
            "cli-assembly-study-resume",
            format!("missing `{key}`"),
        )),
    }
}

#[allow(clippy::too_many_lines)]
fn parse_design_checkpoint(raw: &str, receipt: &JsonValue) -> Result<DesignCheckpoint> {
    let v = JsonValue::parse(raw).map_err(|e| {
        Failure::refused(
            "cli-assembly-study-resume",
            format!("bad checkpoint JSON: {e}"),
        )
    })?;
    let schema = v.str_field("schema").unwrap_or("<missing>");
    if schema == LEGACY_DESIGN_CHECKPOINT_SCHEMA_V1 {
        return Err(Failure::refused(
            "cli-assembly-study-resume-version",
            format!(
                "legacy design checkpoint schema `{LEGACY_DESIGN_CHECKPOINT_SCHEMA_V1}` lacks exact continuation state required by `{DESIGN_CHECKPOINT_SCHEMA_V2}`; existing reports and packages remain readable via `report`/`package`, re-run study fresh to create a resumable v2 checkpoint"
            ),
        ));
    }
    if schema != DESIGN_CHECKPOINT_SCHEMA_V2 {
        return Err(Failure::refused(
            "cli-assembly-study-resume-version",
            format!(
                "unsupported design checkpoint schema `{schema}`; expected `{DESIGN_CHECKPOINT_SCHEMA_V2}`"
            ),
        ));
    }

    let study_id = v
        .str_field("study_id")
        .ok_or_else(|| Failure::refused("cli-assembly-study-resume-identity", "missing study_id"))?
        .to_owned();
    let solver_used = v
        .str_field("solver_used")
        .ok_or_else(|| Failure::refused("cli-assembly-study-resume", "missing solver_used"))?
        .to_owned();
    let adjoint_refusal_reason = v.str_field("adjoint_refusal_reason").map(str::to_owned);
    let x_cur = parse_f64_arr(&v, "x_cur")?;
    let discrete_cur = parse_usize_arr(&v, "discrete_cur")?;
    let cur_pt = match v.get("cur_pt") {
        Some(JsonValue::Null) => None,
        Some(cp) => Some(parse_design_point(cp)?),
        None => {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                "missing `cur_pt` in v2 design checkpoint",
            ));
        }
    };
    let multipliers = parse_f64_arr(&v, "multipliers")?;
    let rho = parse_f64_field(&v, "rho")?;
    let outer_updates = parse_usize_field(&v, "outer_updates")?;
    let prev_outer_kkt = match v.get("prev_outer_kkt") {
        Some(JsonValue::Null) => None,
        Some(val) => Some(val.as_f64().ok_or_else(|| {
            Failure::refused("cli-assembly-study-resume", "invalid `prev_outer_kkt`")
        })?),
        None => {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                "missing `prev_outer_kkt`",
            ));
        }
    };
    let prev_x = parse_opt_f64_bits_arr(&v, "prev_x_bits")?;
    let prev_grad = parse_opt_f64_bits_arr(&v, "prev_grad_bits")?;
    let cached_al_grad = parse_opt_f64_bits_arr(&v, "cached_al_grad_bits")?;
    let cached_lag_grad = parse_opt_f64_bits_arr(&v, "cached_lag_grad_bits")?;
    let dfo_combo_idx = parse_usize_field(&v, "dfo_combo_idx")?;
    let dfo_entries_arr = v
        .get("dfo_combo_entries")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| {
            Failure::refused(
                "cli-assembly-study-resume",
                "missing `dfo_combo_entries` array",
            )
        })?;
    let mut dfo_combo_entries = Vec::with_capacity(dfo_entries_arr.len());
    for item in dfo_entries_arr {
        let coords = parse_f64_bits_arr(item, "coords_bits")?;
        let objective_s = item.str_field("objective_bits").ok_or_else(|| {
            Failure::refused(
                "cli-assembly-study-resume-corrupt",
                "missing `objective_bits` in DFO replay entry",
            )
        })?;
        dfo_combo_entries.push(DfoReplayEntry {
            coords,
            objective: parse_f64_bits_str(objective_s, "objective_bits")?,
            residuals: parse_f64_bits_arr(item, "residuals_bits")?,
        });
    }
    let completed_iters = parse_usize_field(&v, "completed_iters")?;
    let evals_used = parse_usize_field(&v, "evals_used")?;
    let verification_evals = parse_usize_field(&v, "verification_evals")?;
    let failed_trial_evals = parse_usize_field(&v, "failed_trial_evals")?;
    let iters_arr = v
        .get("iterates")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| Failure::refused("cli-assembly-study-resume", "missing `iterates` array"))?;
    let mut iterates = Vec::with_capacity(iters_arr.len());
    for item in iters_arr {
        let kkt_state = match item.get("kkt_state") {
            Some(ks) if !matches!(ks, JsonValue::Null) => Some(parse_kkt_state(ks)?),
            _ => None,
        };
        iterates.push(DesignIterate {
            iter: parse_usize_field(item, "iter")?,
            evals_used: parse_usize_field(item, "evals_used")?,
            x: parse_f64_arr(item, "x")?,
            discrete: parse_usize_arr(item, "discrete")?,
            raw_objective_qoi: parse_f64_field(item, "raw_objective_qoi")?,
            scalar_objective: parse_f64_field(item, "scalar_objective")?,
            max_violation: parse_f64_field(item, "max_violation")?,
            feasible: parse_bool_field(item, "feasible"),
            kkt_residual: item.get("kkt_residual").and_then(JsonValue::as_f64),
            kkt_state,
            step_norm: parse_f64_field(item, "step_norm")?,
            energy_residual_j: item.get("energy_residual_j").and_then(JsonValue::as_f64),
            worst_scenario: item.str_field("worst_scenario").map(str::to_owned),
        });
    }
    if v.get("best_point") != receipt.get("best_design") {
        return Err(Failure::refused(
            "cli-assembly-study-resume-corrupt",
            "receipt best_design disagrees with the checkpoint incumbent",
        ));
    }
    let best_point = match v.get("best_point") {
        Some(JsonValue::Null) => None,
        Some(bp) => Some(parse_design_point(bp)?),
        None => {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                "missing `best_point`",
            ));
        }
    };
    let gradient_verification = match v.get("gradient_verification") {
        Some(gv) if !matches!(gv, JsonValue::Null) => Some(parse_verified_gradient_record(gv)?),
        _ => None,
    };
    let mut probe_gradient_verifications = Vec::new();
    if let Some(arr) = v
        .get("probe_gradient_verifications")
        .and_then(JsonValue::as_array)
    {
        for item in arr {
            let role = item.str_field("role").unwrap_or("unknown").to_owned();
            let probe = item.str_field("probe").unwrap_or("").to_owned();
            let stat = item.str_field("stat").unwrap_or("final").to_owned();
            let sign = parse_f64_field(item, "sign").unwrap_or(1.0);
            let direction_scales = parse_f64_arr(item, "direction_scales").unwrap_or_default();
            if let Some(vr) = item.get("verification")
                && !matches!(vr, JsonValue::Null)
            {
                probe_gradient_verifications.push(ProbeGradientVerification {
                    role,
                    probe,
                    stat,
                    sign,
                    direction_scales,
                    record: parse_verified_gradient_record(vr)?,
                });
            }
        }
    }
    let incumbent_kkt = match v.get("incumbent_kkt") {
        Some(ks) if !matches!(ks, JsonValue::Null) => Some(parse_kkt_state(ks)?),
        _ => None,
    };
    let rejected_trial_count = parse_usize_field(&v, "rejected_trial_count")?;
    let last_rejected_trial = match v.get("last_rejected_trial") {
        Some(rt) if !matches!(rt, JsonValue::Null) => Some(RejectedTrial {
            iter: parse_usize_field(rt, "iter")?,
            x: parse_f64_arr(rt, "x")?,
            discrete: parse_usize_arr(rt, "discrete")?,
            scalar_objective: rt
                .get("scalar_objective")
                .and_then(JsonValue::as_f64)
                .unwrap_or(f64::NAN),
            max_violation: rt
                .get("max_violation")
                .and_then(JsonValue::as_f64)
                .unwrap_or(f64::NAN),
            feasible: parse_bool_field(rt, "feasible"),
            al_value: rt
                .get("al_value")
                .and_then(JsonValue::as_f64)
                .unwrap_or(f64::NAN),
            reason: rt
                .str_field("reason")
                .unwrap_or("armijo-rejected")
                .to_owned(),
        }),
        _ => None,
    };
    let total_steps = v
        .f64_field("total_steps")
        .map_or(0u64, |n| n.round().max(0.0) as u64);
    let total_unknown_steps = v
        .f64_field("total_unknown_steps")
        .map_or(0u64, |n| n.round().max(0.0) as u64);
    let fine_unit_steps = v
        .f64_field("fine_unit_steps")
        .map_or(0u64, |n| n.round().max(0.0) as u64);
    let fine_unit_unknowns = v
        .f64_field("fine_unit_unknowns")
        .map_or(0u64, |n| n.round().max(0.0) as u64);
    let multifidelity = match v.get("multifidelity") {
        Some(mf) if !matches!(mf, JsonValue::Null) => Some(multifidelity::parse_race_state(mf)?),
        _ => None,
    };
    Ok(DesignCheckpoint {
        study_id,
        solver_used,
        adjoint_refusal_reason,
        gradient_verification,
        probe_gradient_verifications,
        x_cur,
        discrete_cur,
        cur_pt,
        multipliers,
        rho,
        outer_updates,
        prev_outer_kkt,
        prev_x,
        prev_grad,
        cached_al_grad,
        cached_lag_grad,
        dfo_combo_idx,
        dfo_combo_entries,
        completed_iters,
        evals_used,
        verification_evals,
        failed_trial_evals,
        rejected_trial_count,
        last_rejected_trial,
        iterates,
        best_point,
        incumbent_kkt,
        total_steps,
        total_unknown_steps,
        fine_unit_steps,
        fine_unit_unknowns,
        multifidelity,
    })
}

fn parse_uq_checkpoint(raw: &str) -> Result<UqCheckpoint> {
    let v = JsonValue::parse(raw).map_err(|e| {
        Failure::refused(
            "cli-assembly-study-resume",
            format!("bad UQ checkpoint JSON: {e}"),
        )
    })?;
    let schema = v.str_field("schema").unwrap_or("<missing>");
    if schema != UQ_CHECKPOINT_SCHEMA_V1 {
        return Err(Failure::refused(
            "cli-assembly-study-resume-version",
            format!(
                "unsupported UQ checkpoint schema `{schema}`; expected `{UQ_CHECKPOINT_SCHEMA_V1}`"
            ),
        ));
    }
    let study_id = v
        .str_field("study_id")
        .ok_or_else(|| {
            Failure::refused(
                "cli-assembly-study-resume-identity",
                "UQ checkpoint missing `study_id`",
            )
        })?
        .to_owned();
    let method = v
        .str_field("method")
        .ok_or_else(|| {
            Failure::refused(
                "cli-assembly-study-resume",
                "UQ checkpoint missing `method`",
            )
        })?
        .to_owned();
    let uq_dim = parse_usize_field(&v, "uq_dim")?;
    let samples_planned = parse_usize_field(&v, "samples_planned")?;
    let replicates = parse_usize_field(&v, "replicates")?;
    let samples_per_replicate = parse_usize_field(&v, "samples_per_replicate")?;
    let samples_completed = parse_usize_field(&v, "samples_completed")?;
    let evals_used = parse_usize_field(&v, "evals_used")?;
    let verification_evals = parse_usize_field(&v, "verification_evals")?;
    let failed_trial_evals = parse_usize_field(&v, "failed_trial_evals")?;
    let unit = v
        .str_field("unit")
        .ok_or_else(|| {
            Failure::refused("cli-assembly-study-resume", "UQ checkpoint missing `unit`")
        })?
        .to_owned();
    let max_energy_residual_j = match v.get("max_energy_residual_j") {
        Some(JsonValue::Null) => None,
        Some(val) => Some(val.as_f64().ok_or_else(|| {
            Failure::refused(
                "cli-assembly-study-resume",
                "invalid `max_energy_residual_j`",
            )
        })?),
        None => {
            return Err(Failure::refused(
                "cli-assembly-study-resume",
                "UQ checkpoint missing `max_energy_residual_j`",
            ));
        }
    };
    let sample_values = parse_f64_bits_arr(&v, "sample_bits")?;
    let native_uq_bytes = match v.get("native_uq_hex") {
        Some(JsonValue::Null) => None,
        Some(JsonValue::Str(s)) => Some(hex_decode(s, "native_uq_hex")?),
        _ => {
            return Err(Failure::refused(
                "cli-assembly-study-resume-corrupt",
                "invalid or missing `native_uq_hex` in UQ checkpoint",
            ));
        }
    };
    Ok(UqCheckpoint {
        study_id,
        method,
        uq_dim,
        samples_planned,
        replicates,
        samples_per_replicate,
        samples_completed,
        evals_used,
        verification_evals,
        failed_trial_evals,
        unit,
        max_energy_residual_j,
        sample_values,
        native_uq_bytes,
    })
}

fn parse_verified_gradient_record(gv: &JsonValue) -> Result<VerifiedGradientRecord> {
    let mut pairs = Vec::new();
    if let Some(arr) = gv.get("pairs").and_then(JsonValue::as_array) {
        for row in arr {
            if let Some(items) = row.as_array()
                && items.len() == 2
                && let (Some(a), Some(b)) = (items[0].as_f64(), items[1].as_f64())
            {
                pairs.push((a, b));
            }
        }
    }
    Ok(VerifiedGradientRecord {
        gradient: parse_f64_arr(gv, "gradient")?,
        max_rel_err: gv
            .get("max_rel_err")
            .and_then(JsonValue::as_f64)
            .unwrap_or(f64::INFINITY),
        informative_directions: parse_usize_field(gv, "informative_directions")?,
        pairs,
        pass: parse_bool_field(gv, "pass"),
        tolerance: parse_f64_field(gv, "tolerance")?,
        fd_eps: parse_f64_field(gv, "fd_eps")?,
    })
}

fn parse_kkt_state(ks: &JsonValue) -> Result<KktState> {
    Ok(KktState {
        design_x: parse_f64_arr(ks, "design_x")?,
        discrete: parse_usize_arr(ks, "discrete")?,
        multipliers: parse_f64_arr(ks, "multipliers")?,
        rho: parse_f64_field(ks, "rho")?,
        stationarity: parse_f64_field(ks, "stationarity")?,
        primal_feasibility: parse_f64_field(ks, "primal_feasibility")?,
        dual_sign: parse_f64_field(ks, "dual_sign")?,
        complementarity: parse_f64_field(ks, "complementarity")?,
        max_residual: parse_f64_field(ks, "max_residual")?,
        converged: parse_bool_field(ks, "converged"),
    })
}

fn parse_bool_field(v: &JsonValue, key: &str) -> bool {
    matches!(v.get(key), Some(JsonValue::Bool(true)))
}

fn parse_f64_field(v: &JsonValue, key: &str) -> Result<f64> {
    v.get(key).and_then(JsonValue::as_f64).ok_or_else(|| {
        Failure::refused("cli-assembly-study-resume", format!("missing f64 `{key}`"))
    })
}

fn parse_usize_field(v: &JsonValue, key: &str) -> Result<usize> {
    v.get(key)
        .and_then(JsonValue::number_raw)
        .and_then(|s| s.parse::<usize>().ok())
        .ok_or_else(|| {
            Failure::refused(
                "cli-assembly-study-resume",
                format!("missing usize `{key}`"),
            )
        })
}

fn parse_f64_arr(v: &JsonValue, key: &str) -> Result<Vec<f64>> {
    let arr = v.get(key).and_then(JsonValue::as_array).ok_or_else(|| {
        Failure::refused(
            "cli-assembly-study-resume",
            format!("missing array `{key}`"),
        )
    })?;
    arr.iter()
        .map(|item| {
            item.as_f64().ok_or_else(|| {
                Failure::refused(
                    "cli-assembly-study-resume",
                    format!("non-numeric item in `{key}`"),
                )
            })
        })
        .collect()
}

fn parse_usize_arr(v: &JsonValue, key: &str) -> Result<Vec<usize>> {
    let arr = v.get(key).and_then(JsonValue::as_array).ok_or_else(|| {
        Failure::refused(
            "cli-assembly-study-resume",
            format!("missing array `{key}`"),
        )
    })?;
    arr.iter()
        .map(|item| {
            item.number_raw()
                .and_then(|s| s.parse::<usize>().ok())
                .ok_or_else(|| {
                    Failure::refused(
                        "cli-assembly-study-resume",
                        format!("non-integer item in `{key}`"),
                    )
                })
        })
        .collect()
}
