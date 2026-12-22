//! CLI handlers for `frankensim run <assembly>`, `frankensim run --resume`,
//! and `frankensim explain <run-id> [<ledger.db>]` (`.11.7` Stage 3).

use std::fmt::Write as _;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use fs_blake3::{ContentHash, hash_bytes};
use fs_ir::ast::{CountUnit, Node, NodeKind};
use fs_ledger::Ledger;

use super::{
    AssemblyAnalysisMode, AssemblyCancelPlan, explain_assembly_run, resume_assembly, run_assembly,
};
use crate::cards::CardPackKind;
use crate::json_read::JsonValue;
use crate::solve::{SolveOutcome, SolveRefusal, SolveRunId, SolveRunStatus};
use crate::{
    CommandOutput, Diagnostic, MAX_PROJECT_BYTES, OutputMode, RESULT_SCHEMA, admit_card_packs,
    escape_text, exit, format_diagnostic, open_solve_ledger, push_json_string, refusal,
};

fn push_kv(out: &mut String, key: &str, val: &str) {
    let _ = write!(out, ",\"{key}\":");
    push_json_string(out, val);
}

/// Classify a direct `run` input and retain the bounded snapshot for execution.
pub(crate) fn read_run_assembly(path: &Path, mode: OutputMode) -> Option<Vec<u8>> {
    let ext = path.extension()?.to_str()?;
    if !matches!(ext, "fsim" | "json") {
        return None;
    }
    let bytes = read_assembly_bytes(path, "run", mode).ok()?;
    let text = std::str::from_utf8(&bytes);
    let prefix = match text {
        Ok(text) => text,
        // Let the assembly handler diagnose invalid UTF-8 after a known head.
        Err(error) => std::str::from_utf8(bytes.get(..error.valid_up_to())?).ok()?,
    };
    let is_assembly = fs_ir::sexpr::first_list_atom(prefix) == Some("assembly")
        || (ext == "json"
            && prefix.trim_start().starts_with(['{', '['])
            && text
                .ok()
                .and_then(|text| fs_ir::json::parse(text).ok())
                .is_some_and(|ast| ast.head() == Some("assembly")));
    is_assembly.then_some(bytes)
}

/// Bounded read of an assembly `.fsim` or `.json` file.
pub(crate) fn read_assembly_bytes(
    path: &Path,
    command: &'static str,
    mode: OutputMode,
) -> Result<Vec<u8>, CommandOutput> {
    let label = path.to_string_lossy();
    let refuse = |code: &str, msg: String, fix: &str| {
        let d = Diagnostic::new(command, code, msg, fix).with_subject(label.to_string());
        refusal(
            mode,
            exit::INPUT,
            &d,
            Some((command, "refused", &label, None, 0)),
        )
    };
    let meta = std::fs::metadata(path).map_err(|e| {
        refuse(
            "cli-input-read",
            format!("cannot inspect assembly `{label}`: {e}"),
            "provide a readable regular UTF-8 assembly file",
        )
    })?;
    if !meta.is_file() || meta.len() > MAX_PROJECT_BYTES {
        return Err(refuse(
            "cli-input-too-large",
            format!("assembly `{label}` must be a regular file within {MAX_PROJECT_BYTES} bytes"),
            "provide a bounded canonical assembly file",
        ));
    }
    let file = std::fs::File::open(path).map_err(|e| {
        refuse(
            "cli-input-read",
            format!("cannot open assembly `{label}`: {e}"),
            "provide a readable regular UTF-8 assembly file",
        )
    })?;
    let mut bytes = Vec::new();
    file.take(MAX_PROJECT_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|e| {
            refuse(
                "cli-input-read",
                format!("cannot read assembly `{label}`: {e}"),
                "provide a readable regular UTF-8 assembly file",
            )
        })?;
    if !u64::try_from(bytes.len()).is_ok_and(|n| n <= MAX_PROJECT_BYTES) {
        return Err(refuse(
            "cli-input-too-large",
            format!("assembly `{label}` exceeded {MAX_PROJECT_BYTES} bytes while being read"),
            "retry against a stable file inside the documented cap",
        ));
    }
    Ok(bytes)
}

/// Canonical assembly header metadata used by FrankenScript `assembly.run`.
pub(crate) struct AssemblyHeader {
    pub(crate) source_hash: ContentHash,
    pub(crate) seed: Option<u64>,
    pub(crate) wall_budget_s: Option<f64>,
    pub(crate) mem_budget_bytes: Option<u64>,
}

const TIME_DIMS: fs_qty::Dims = fs_qty::Dims([0, 0, 1, 0, 0, 0]);

fn mem_bytes_of(node: &Node) -> Option<u64> {
    let NodeKind::Count { value, unit } = node.kind else {
        return None;
    };
    if unit == CountUnit::Cores {
        return None;
    }
    value.integral_bytes(unit)
}

pub(crate) fn parse_assembly_header(source: &[u8]) -> Result<AssemblyHeader, String> {
    let text = std::str::from_utf8(source).map_err(|e| format!("non-UTF-8 source: {e}"))?;
    let ast = if text.trim_start().starts_with(['{', '[']) {
        fs_ir::json::parse(text)
    } else {
        fs_ir::sexpr::parse(text)
    }
    .map_err(|e| format!("assembly parse failed: {e}"))?;
    let canonical =
        fs_ir::sexpr::print_checked(&ast).map_err(|e| format!("canonicalization failed: {e}"))?;
    let items = ast
        .items()
        .ok_or_else(|| "assembly must be an s-expression list".to_string())?;
    if ast.head() != Some("assembly") || items.len() < 3 {
        return Err("top-level form must be (assembly \"name\" ...)".to_string());
    }
    let (mut seed, mut wall_budget_s, mut mem_budget_bytes) = (None, None, None);
    for clause in &items[2..] {
        let Some(sub) = clause.items() else { continue };
        match clause.head() {
            Some("seed") if sub.len() == 2 => {
                if let NodeKind::Seed(s) = sub[1].kind {
                    seed = Some(s);
                }
            }
            Some("budget") => {
                for entry in &sub[1..] {
                    let Some(pair) = entry.items() else { continue };
                    match (entry.head(), pair.get(1).map(|n| &n.kind)) {
                        (Some("wall"), Some(NodeKind::Qty { value, dims, .. }))
                            if *dims == TIME_DIMS && value.is_finite() =>
                        {
                            wall_budget_s = Some(*value);
                        }
                        (Some("mem"), Some(_)) => mem_budget_bytes = mem_bytes_of(&pair[1]),
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    Ok(AssemblyHeader {
        source_hash: hash_bytes(canonical.as_bytes()),
        seed,
        wall_budget_s,
        mem_budget_bytes,
    })
}

fn render_assembly_refusal(
    command: &'static str,
    mode: OutputMode,
    subject: &str,
    err: &SolveRefusal,
) -> CommandOutput {
    let (status, exit_code) = if err.dependency.is_some() {
        ("unavailable", exit::UNAVAILABLE)
    } else if err.code == "cli-solve-cancelled" {
        ("cancelled", exit::CANCELLED)
    } else if err.code == "cli-solve-budget" {
        ("budget_exceeded", exit::BUDGET)
    } else {
        ("refused", exit::REFUSED)
    };
    let mut message = err.what.clone();
    if let Some(op) = err.recorded_op {
        let _ = write!(message, "; refusal retained as ledger operation {op}");
    }
    let diag = Diagnostic::new(command, err.code, message, err.fix.clone()).with_subject(subject);
    let stderr = format_diagnostic(mode, &diag);
    let stdout = match mode {
        OutputMode::Json => {
            let mut out = String::from("{\"schema\":");
            push_json_string(&mut out, RESULT_SCHEMA);
            push_kv(&mut out, "command", command);
            push_kv(&mut out, "status", status);
            push_kv(&mut out, "subject", subject);
            if let Some(run) = &err.run {
                push_kv(&mut out, "run", run);
            }
            if let Some(stage) = err.stage {
                push_kv(&mut out, "stage", stage);
            }
            out.push_str("}\n");
            out
        }
        OutputMode::Text => {
            let mut out = format!(
                "status={status}\ncommand={command}\nsubject={}\n",
                escape_text(subject)
            );
            if let Some(run) = &err.run {
                let _ = writeln!(out, "run={run}");
            }
            if let Some(stage) = err.stage {
                let _ = writeln!(out, "stage={stage}");
            }
            out
        }
    };
    CommandOutput {
        exit_code,
        stdout,
        stderr,
    }
}

fn read_report_fields(
    ledger: &Ledger,
    outcome: &SolveOutcome,
) -> (Option<String>, Option<String>, Option<String>) {
    let Some(rep) = outcome.stages.iter().find(|s| s.stage == "report") else {
        return (None, None, None);
    };
    let Some(val) = ContentHash::from_hex(&rep.receipt)
        .and_then(|h| ledger.get_artifact(&h).ok().flatten())
        .and_then(|b| String::from_utf8(b).ok())
        .and_then(|t| JsonValue::parse(&t).ok())
    else {
        return (None, None, None);
    };
    (
        val.str_field("plan_hash").map(str::to_string),
        val.str_field("report_content_hash").map(str::to_string),
        val.str_field("package_root").map(str::to_string),
    )
}

fn render_assembly_outcome(
    ledger: &Ledger,
    mode: OutputMode,
    subject: &str,
    analysis: Option<AssemblyAnalysisMode>,
    outcome: &SolveOutcome,
    progress: &[String],
) -> CommandOutput {
    let mut stderr = String::new();
    for line in progress {
        stderr.push_str(line);
        stderr.push('\n');
    }
    let (status, exit_code) = match outcome.status {
        SolveRunStatus::Completed => ("completed", exit::SUCCESS),
        SolveRunStatus::BudgetExceeded { .. } => ("budget_exceeded", exit::BUDGET),
        SolveRunStatus::Cancelled => ("cancelled", exit::CANCELLED),
    };
    let stages_completed = outcome.prior_stages as usize + outcome.stages.len();
    let (plan_hash, report_hash, pkg_root) = read_report_fields(ledger, outcome);
    let stdout = match mode {
        OutputMode::Json => {
            let mut out = String::from("{\"schema\":");
            push_json_string(&mut out, RESULT_SCHEMA);
            push_kv(&mut out, "command", "run");
            push_kv(&mut out, "kind", "assembly");
            push_kv(&mut out, "status", status);
            push_kv(&mut out, "subject", subject);
            if let Some(a) = analysis {
                push_kv(&mut out, "analysis", a.as_str());
            }
            push_kv(&mut out, "run", &outcome.run);
            let _ = write!(out, ",\"stages_completed\":{stages_completed}");
            if let Some(ph) = &plan_hash {
                push_kv(&mut out, "plan_hash", ph);
            }
            if let Some(rh) = &report_hash {
                push_kv(&mut out, "report_content_hash", rh);
            }
            if let Some(pr) = &pkg_root {
                push_kv(&mut out, "package_root", pr);
                push_kv(&mut out, "checker", "pass");
            }
            crate::recompute_fork::push_recompute_json_fields(&mut out, &outcome.recompute);
            out.push_str("}\n");
            out
        }
        OutputMode::Text => {
            let mut out = format!(
                "status={status}\ncommand=run\nkind=assembly\nsubject={}\nrun={}\nstages_completed={stages_completed}\n",
                escape_text(subject),
                outcome.run,
            );
            if let Some(a) = analysis {
                let _ = writeln!(out, "analysis={}", a.as_str());
            }
            if let Some(ph) = &plan_hash {
                let _ = writeln!(out, "plan_hash={ph}");
            }
            if let Some(rh) = &report_hash {
                let _ = writeln!(out, "report_content_hash={rh}");
            }
            if let Some(pr) = &pkg_root {
                let _ = writeln!(out, "package_root={pr}\nchecker=pass");
            }
            out.push_str(&crate::recompute_fork::format_recompute_log_text(
                &outcome.recompute,
            ));
            out
        }
    };
    CommandOutput {
        exit_code,
        stdout,
        stderr,
    }
}

/// Execute `frankensim run <assembly.fsim|assembly.json> <ledger.db> ...`
/// against already-read canonical bytes (used both by CLI and FrankenScript so
/// the exact hash-pinned bytes execute with no TOCTOU re-read).
pub(crate) fn run_assembly_bytes(
    path: &Path,
    bytes: &[u8],
    ledger_path: &Path,
    declared_cards: &[(CardPackKind, PathBuf)],
    analysis: AssemblyAnalysisMode,
    mode: OutputMode,
) -> CommandOutput {
    run_assembly_bytes_with_settle(
        path,
        bytes,
        ledger_path,
        declared_cards,
        analysis,
        crate::voi_settle::SettleOptions::default(),
        mode,
    )
}

/// Execute `frankensim run <assembly> <ledger.db>` with optional
/// `--until-decided [--within <time>] [--memory <size>]` settlement loop and
/// live VOI advice when the verdict is indeterminate.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_assembly_bytes_with_settle(
    path: &Path,
    bytes: &[u8],
    ledger_path: &Path,
    declared_cards: &[(CardPackKind, PathBuf)],
    analysis: AssemblyAnalysisMode,
    settle: crate::voi_settle::SettleOptions,
    mode: OutputMode,
) -> CommandOutput {
    run_assembly_bytes_with_options(
        path,
        bytes,
        ledger_path,
        declared_cards,
        analysis,
        settle,
        crate::recompute_fork::RecomputeOptions::default(),
        mode,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_assembly_bytes_with_options(
    path: &Path,
    bytes: &[u8],
    ledger_path: &Path,
    declared_cards: &[(CardPackKind, PathBuf)],
    analysis: AssemblyAnalysisMode,
    settle: crate::voi_settle::SettleOptions,
    recompute_opts: crate::recompute_fork::RecomputeOptions,
    mode: OutputMode,
) -> CommandOutput {
    let packs = match admit_card_packs(declared_cards, mode) {
        Ok(p) => p,
        Err(out) => return out,
    };
    let label = path.to_string_lossy();
    let ledger = match open_solve_ledger(ledger_path, &label, mode) {
        Ok(l) => l,
        Err(out) => return out,
    };
    let template = crate::voi_settle::CommandTemplate::from_cli(
        "run",
        path,
        ledger_path,
        declared_cards,
        Some(analysis),
    );
    if settle.until_decided {
        match crate::voi_settle::run_assembly_until_decided(
            &ledger,
            bytes,
            &packs,
            analysis,
            settle,
            &template,
            false,
        ) {
            Ok(settled) => {
                let mut out = render_assembly_outcome(
                    &ledger,
                    mode,
                    &label,
                    Some(analysis),
                    &settled.final_outcome,
                    &settled.final_progress,
                );
                crate::append_settle_summary(
                    &mut out,
                    mode,
                    settled.coarse.as_ref(),
                    &settled.steps,
                    Some(settled.stop_reason),
                    settled.advice.as_deref(),
                    settled.next_command.as_deref(),
                );
                return out;
            }
            Err(err) => return render_assembly_refusal("run", mode, &label, &err),
        }
    }

    let eff_bytes: std::borrow::Cow<'_, [u8]> =
        if (settle.within_s.is_some() || settle.memory_bytes.is_some())
            && let Ok(header) = parse_assembly_header(bytes)
            && let Ok(src) = std::str::from_utf8(bytes)
            && let Ok(rewritten) = crate::voi_settle::escalate_assembly_source(
                src,
                None,
                settle.within_s.unwrap_or(header.wall_budget_s.unwrap_or(60.0)),
                settle
                    .memory_bytes
                    .unwrap_or(header.mem_budget_bytes.unwrap_or(64 * 1024 * 1024)),
            )
        {
            std::borrow::Cow::Owned(rewritten)
        } else {
            std::borrow::Cow::Borrowed(bytes)
        };

    let started = std::time::Instant::now();
    let mut clock = move || started.elapsed().as_secs_f64();
    match super::run_assembly_with_options(
        &ledger,
        &eff_bytes,
        &packs,
        analysis,
        &mut clock,
        AssemblyCancelPlan::default(),
        recompute_opts,
    ) {
        Ok((outcome, progress)) => {
            let mut out = render_assembly_outcome(
                &ledger,
                mode,
                &label,
                Some(analysis),
                &outcome,
                &progress,
            );
            if matches!(outcome.status, SolveRunStatus::Completed)
                && let Ok(header) = parse_assembly_header(&eff_bytes)
                && let Some((_, advice, next_cmd, _)) =
                    crate::voi_settle::inspect_completed_assembly_run(
                        &ledger,
                        &outcome.run,
                        std::str::from_utf8(&eff_bytes).ok(),
                        analysis.as_str(),
                        header.wall_budget_s.unwrap_or(60.0),
                        header.mem_budget_bytes.unwrap_or(64 * 1024 * 1024),
                        Some(&outcome.stages),
                        Some(&template),
                    )
                && advice.is_some()
            {
                crate::append_settle_summary(
                    &mut out,
                    mode,
                    None,
                    &[],
                    None,
                    advice.as_deref(),
                    next_cmd.as_deref(),
                );
            }
            out
        }
        Err(err) => render_assembly_refusal("run", mode, &label, &err),
    }
}

/// Execute the same producer using the source and card snapshots admitted by
/// program binding. No declared input path is reopened here.
pub(crate) fn run_assembly_prepared(
    path: &Path,
    bytes: &[u8],
    ledger_path: &Path,
    packs: &crate::CardPackSet,
    analysis: AssemblyAnalysisMode,
    mode: OutputMode,
) -> CommandOutput {
    let label = path.to_string_lossy();
    let ledger = match open_solve_ledger(ledger_path, &label, mode) {
        Ok(l) => l,
        Err(out) => return out,
    };
    let started = std::time::Instant::now();
    let mut clock = move || started.elapsed().as_secs_f64();
    match run_assembly(
        &ledger,
        bytes,
        packs,
        analysis,
        &mut clock,
        AssemblyCancelPlan::default(),
    ) {
        Ok((outcome, progress)) => {
            render_assembly_outcome(&ledger, mode, &label, Some(analysis), &outcome, &progress)
        }
        Err(err) => render_assembly_refusal("run", mode, &label, &err),
    }
}

/// Execute `frankensim run --resume <run-id> <ledger.db>`.
pub(crate) fn resume_assembly_path(
    run_id: &str,
    ledger_path: &Path,
    mode: OutputMode,
) -> CommandOutput {
    let Some(parsed) = SolveRunId::parse_hex(run_id) else {
        let diag = Diagnostic::new(
            "run",
            "cli-run-resume-id",
            format!("invalid assembly run id `{run_id}`"),
            "pass a 64-character lowercase hex run id",
        )
        .with_subject(run_id);
        return refusal(
            mode,
            exit::USAGE,
            &diag,
            Some(("run", "refused", run_id, None, 1)),
        );
    };
    let ledger = match open_solve_ledger(ledger_path, run_id, mode) {
        Ok(l) => l,
        Err(out) => return out,
    };
    let started = std::time::Instant::now();
    let mut clock = move || started.elapsed().as_secs_f64();
    match resume_assembly(&ledger, parsed, &mut clock, AssemblyCancelPlan::default()) {
        Ok((outcome, progress)) => {
            render_assembly_outcome(&ledger, mode, run_id, None, &outcome, &progress)
        }
        Err(err) => render_assembly_refusal("run", mode, run_id, &err),
    }
}

fn render_explanation(run_id: &str, exp: &super::AssemblyExplanation, mode: OutputMode) -> String {
    match mode {
        OutputMode::Json => {
            let mut out = String::from("{\"schema\":");
            push_json_string(&mut out, RESULT_SCHEMA);
            push_kv(&mut out, "command", "explain");
            push_kv(&mut out, "status", "ok");
            push_kv(&mut out, "subject", run_id);
            push_kv(&mut out, "run", &exp.run);
            let _ = write!(out, ",\"stages_completed\":{}", exp.stages_completed);
            match &exp.plan_hash {
                Some(ph) => push_kv(&mut out, "plan_hash", ph),
                None => out.push_str(",\"plan_hash\":null"),
            }
            let _ = write!(
                out,
                ",\"lowering_receipt\":{},\"execution_plan\":{},\"causalization_audit\":{},\"window_ledger\":{},\"probe_series\":{},\"qoi_budget\":{},\"stages\":[",
                exp.lowering_receipt_json
                    .as_deref()
                    .map_or("null", str::trim),
                exp.plan_json.as_deref().map_or("null", str::trim),
                exp.causalization_audit_json
                    .as_deref()
                    .map_or("null", str::trim),
                exp.window_ledger_json.as_deref().map_or("null", str::trim),
                exp.probe_series_json.as_deref().map_or("null", str::trim),
                exp.qoi_budget_json.as_deref().map_or("null", str::trim),
            );
            for (i, (stage, op_id, receipt)) in exp.stages.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str("{\"stage\":");
                push_json_string(&mut out, stage);
                let _ = write!(out, ",\"op_id\":{op_id}");
                push_kv(&mut out, "receipt", receipt);
                out.push('}');
            }
            out.push_str("]}\n");
            out
        }
        OutputMode::Text => {
            let mut out = format!(
                "status=ok\ncommand=explain\nsubject={}\nrun={}\nstages_completed={}\n",
                escape_text(run_id),
                exp.run,
                exp.stages_completed,
            );
            if let Some(ph) = &exp.plan_hash {
                let _ = writeln!(out, "plan_hash={ph}");
            }
            let _ = writeln!(
                out,
                "lowering_receipt_present={}\nexecution_plan_present={}\ncausalization_audit_present={}\nwindow_ledger_present={}\nprobe_series_present={}\nqoi_budget_present={}",
                exp.lowering_receipt_json.is_some(),
                exp.plan_json.is_some(),
                exp.causalization_audit_json.is_some(),
                exp.window_ledger_json.is_some(),
                exp.probe_series_json.is_some(),
                exp.qoi_budget_json.is_some(),
            );
            if let Some(raw) = &exp.qoi_budget_json
                && let Ok(qb) = super::budget::EvaluatedQoiBudget::from_json(raw)
            {
                for r in &qb.requirements {
                    let unm = r.unmeasured_terms.join(",");
                    let _ = writeln!(
                        out,
                        "requirement={} qoi={} outcome={} limit={:.6e} margin={:.6e} unit={} unmeasured=[{unm}]",
                        r.id, r.qoi, r.outcome, r.effective_limit, r.nominal_margin, r.unit
                    );
                }
                for t in &qb.terms {
                    let val = t
                        .value
                        .map_or_else(|| "NO-DATA".into(), |v| format!("{v:.6e}"));
                    let _ = writeln!(
                        out,
                        "budget_term qoi={} kind={} state={} value={val} reason={}",
                        t.qoi,
                        t.kind,
                        t.state,
                        escape_text(&t.reason)
                    );
                }
            }
            for (stage, op_id, receipt) in &exp.stages {
                let _ = writeln!(out, "stage={stage} op_id={op_id} receipt={receipt}");
            }
            out
        }
    }
}

/// Retained `solve` run explanation parsed from the sealed `report` stage
/// artifacts (`CompletedRunExport`) so `frankensim explain` and `--explain-level`
/// accept runs from `solve` and FrankenScript in addition to `run <assembly>`.
#[derive(Debug)]
pub(crate) struct SolveRunExplanation {
    pub(crate) run: String,
    pub(crate) program_run: Option<String>,
    pub(crate) project_hash: String,
    pub(crate) stages: Vec<(&'static str, i64, String)>,
    pub(crate) report_content_hash: Option<String>,
    pub(crate) package_root: Option<String>,
    pub(crate) report_json_str: String,
    pub(crate) requirements: Vec<fs_report::RequirementReportItem>,
    pub(crate) terms: Vec<fs_report::BudgetTermItem>,
}

/// Unified run explanation returned by [`load_explained_run`].
#[derive(Debug)]
pub(crate) enum ExplainedRun {
    Assembly {
        explanation: super::AssemblyExplanation,
        program_run: Option<String>,
    },
    Solve(SolveRunExplanation),
    ProgramIncomplete {
        program_id: String,
        stages_committed: usize,
        detail: String,
    },
}

fn parse_solve_requirements_and_terms(
    report_json_str: &str,
) -> (
    Vec<fs_report::RequirementReportItem>,
    Vec<fs_report::BudgetTermItem>,
) {
    let Ok(root) = JsonValue::parse(report_json_str) else {
        return (Vec::new(), Vec::new());
    };
    let mut requirements = Vec::new();
    for r in root
        .get("requirements")
        .and_then(JsonValue::as_array)
        .into_iter()
        .flatten()
    {
        let unmeasured_terms = r
            .get("unmeasured_terms")
            .and_then(JsonValue::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        requirements.push(fs_report::RequirementReportItem {
            id: r.str_field("id").unwrap_or("").to_string(),
            qoi: r.str_field("qoi").unwrap_or("").to_string(),
            region: r.str_field("region").unwrap_or("").to_string(),
            effective_limit: r.f64_field("effective_limit").unwrap_or(f64::NAN),
            required_margin: r.f64_field("required_margin").unwrap_or(0.0),
            nominal_margin: r.f64_field("nominal_margin").unwrap_or(f64::NAN),
            unit: r.str_field("unit").unwrap_or("SI").to_string(),
            outcome: r.str_field("outcome").unwrap_or("indeterminate").to_string(),
            unmeasured_terms,
            decision_headroom: r.f64_field("decision_headroom"),
        });
    }
    let mut terms = Vec::new();
    for t in root
        .get("budget_terms")
        .and_then(JsonValue::as_array)
        .into_iter()
        .flatten()
    {
        terms.push(fs_report::BudgetTermItem {
            qoi: t.str_field("qoi").unwrap_or("").to_string(),
            kind: t.str_field("kind").unwrap_or("").to_string(),
            state: t.str_field("state").unwrap_or("no-data").to_string(),
            value: t.f64_field("value"),
            reason: t.str_field("reason").unwrap_or("").to_string(),
            owner: t.str_field("owner").unwrap_or("").to_string(),
        });
    }
    (requirements, terms)
}

fn load_solve_explanation(
    ledger: &Ledger,
    run_id: &str,
    program_run: Option<String>,
) -> Result<SolveRunExplanation, SolveRefusal> {
    let export = crate::solve::load_completed_run(ledger, run_id)?;
    let report_json_str = String::from_utf8(export.report_json).map_err(|_| {
        SolveRefusal::plain(
            "cli-explain-report-utf8",
            "retained solve report JSON is not valid UTF-8",
            "rerun or restore the ledger",
        )
    })?;
    let receipt_val = JsonValue::parse(&export.report_receipt).ok();
    let report_content_hash = receipt_val
        .as_ref()
        .and_then(|v| v.str_field("report_content_hash"))
        .map(str::to_string);
    let package_root = receipt_val
        .as_ref()
        .and_then(|v| v.str_field("package_root"))
        .map(str::to_string);
    let (requirements, terms) = parse_solve_requirements_and_terms(&report_json_str);
    Ok(SolveRunExplanation {
        run: export.run,
        program_run,
        project_hash: export.project_hash,
        stages: export.stages,
        report_content_hash,
        package_root,
        report_json_str,
        requirements,
        terms,
    })
}

fn extract_child_run_id_from_stage_stdout(stdout: &str) -> Option<String> {
    if let Ok(val) = JsonValue::parse(stdout) {
        for key in ["run", "run_id"] {
            if let Some(s) = val.str_field(key)
                && SolveRunId::parse_hex(s).is_some()
            {
                return Some(s.to_string());
            }
        }
    }
    for line in stdout.lines() {
        for prefix in ["run=", "run_id="] {
            if let Some(rest) = line.trim().strip_prefix(prefix) {
                let candidate = rest.trim();
                if SolveRunId::parse_hex(candidate).is_some() {
                    return Some(candidate.to_string());
                }
            }
        }
    }
    None
}

fn load_program_explanation(ledger: &Ledger, program_id: &str) -> Result<ExplainedRun, SolveRefusal> {
    const PROGRAM_VERBS: &[&str] = &[
        "cooling.solve",
        "cooling.run",
        "assembly.run",
        "cooling.import",
        "cooling.study",
        "study.run",
        "ascent.optimize",
    ];
    let Some(plan_hex) = program_id.strip_prefix("program-") else {
        return Err(SolveRefusal::plain(
            "cli-explain-run-id",
            format!("invalid program run id `{program_id}`"),
            "pass a 64-character hex run id or `program-<64-hex>` id",
        ));
    };
    let Some(plan_hash) = ContentHash::from_hex(plan_hex) else {
        return Err(SolveRefusal::plain(
            "cli-explain-run-id",
            format!("invalid program run id `{program_id}`"),
            "pass `program-` followed by a 64-character lowercase hex digest",
        ));
    };
    let info = ledger
        .artifact_info(&plan_hash)
        .map_err(|e| SolveRefusal::plain("cli-explain-ledger", e.to_string(), "check ledger"))?;
    if !info.is_some_and(|i| i.kind == "frankenscript-program-plan-v1") {
        return Err(SolveRefusal::plain(
            "cli-explain-unknown-run",
            format!("program `{program_id}` was not found in this ledger"),
            "pass the ledger written by `frankensim run <program.fs> <ledger.db>`",
        ));
    }

    let mut committed_stages = 0usize;
    let mut last_child_run: Option<String> = None;
    let mut failed_detail: Option<String> = None;

    for index in 0..64usize {
        let mut matched_op: Option<(i64, ContentHash, &str)> = None;
        for &verb in PROGRAM_VERBS {
            let mut claim = format!(
                "{{\"schema\":\"frankensim.frankenscript.stage-claim.v1\",\"program\":",
            );
            push_json_string(&mut claim, program_id);
            let _ = write!(claim, ",\"index\":{index},\"verb\":");
            push_json_string(&mut claim, verb);
            claim.push('}');
            let claim_hash = hash_bytes(claim.as_bytes());
            if let Ok(Some(op)) = ledger.artifact_output_seal(&claim_hash) {
                matched_op = Some((op, claim_hash, verb));
                break;
            }
        }
        let Some((op, claim_hash, verb)) = matched_op else {
            break;
        };
        let row = ledger
            .op(op)
            .map_err(|e| SolveRefusal::plain("cli-explain-ledger", e.to_string(), "check ledger"))?
            .ok_or_else(|| {
                SolveRefusal::plain(
                    "cli-explain-ledger",
                    "program stage claim has no operation",
                    "check ledger integrity",
                )
            })?;
        if row.outcome.is_none() || row.t_end.is_none() {
            return Ok(ExplainedRun::ProgramIncomplete {
                program_id: program_id.to_string(),
                stages_committed: committed_stages,
                detail: format!("stage {index} (`{verb}`) did not finish"),
            });
        }
        committed_stages += 1;
        if let Ok(edges) = ledger.op_artifact_edges_bounded(op, 8)
            && let Some(res_edge) = edges
                .edges
                .iter()
                .find(|e| e.role == fs_ledger::EdgeRole::Out && e.artifact != claim_hash)
            && let Ok(Some(bytes)) = ledger.get_artifact(&res_edge.artifact)
            && let Ok(text) = std::str::from_utf8(&bytes)
            && let Ok(val) = JsonValue::parse(text)
        {
            let exit_code = val
                .get("exit")
                .and_then(JsonValue::number_raw)
                .and_then(|s| s.parse::<u8>().ok())
                .unwrap_or(0);
            if exit_code != exit::SUCCESS {
                failed_detail = Some(format!("stage {index} (`{verb}`) exited with code {exit_code}"));
            }
            if let Some(stdout) = val.str_field("stdout")
                && let Some(child_id) = extract_child_run_id_from_stage_stdout(stdout)
            {
                last_child_run = Some(child_id);
            }
        }
    }

    if let Some(detail) = failed_detail {
        return Ok(ExplainedRun::ProgramIncomplete {
            program_id: program_id.to_string(),
            stages_committed: committed_stages,
            detail,
        });
    }

    if let Some(child_hex) = last_child_run
        && let Some(parsed_child) = SolveRunId::parse_hex(&child_hex)
    {
        if let Ok(exp) = explain_assembly_run(ledger, parsed_child) {
            return Ok(ExplainedRun::Assembly {
                explanation: exp,
                program_run: Some(program_id.to_string()),
            });
        }
        if let Ok(solve_exp) =
            load_solve_explanation(ledger, &child_hex, Some(program_id.to_string()))
        {
            return Ok(ExplainedRun::Solve(solve_exp));
        }
    }

    Ok(ExplainedRun::ProgramIncomplete {
        program_id: program_id.to_string(),
        stages_committed: committed_stages,
        detail: format!(
            "program has {committed_stages} committed stage(s) and no completed solve/assembly run"
        ),
    })
}

/// Load a retained run explanation from `ledger` for an assembly `run`, a
/// `solve` run (e.g. `heatsink-fan-ladder.fsim`), or a FrankenScript `program-*` run.
pub(crate) fn load_explained_run(ledger: &Ledger, run_id: &str) -> Result<ExplainedRun, SolveRefusal> {
    if run_id.starts_with("program-") {
        return load_program_explanation(ledger, run_id);
    }
    let Some(parsed) = SolveRunId::parse_hex(run_id) else {
        return Err(SolveRefusal::plain(
            "cli-explain-run-id",
            format!("invalid run id `{run_id}`"),
            "pass a 64-character lowercase hex run id (from `run` or `solve`) or `program-<64-hex>`",
        ));
    };
    match explain_assembly_run(ledger, parsed) {
        Ok(explanation) => Ok(ExplainedRun::Assembly {
            explanation,
            program_run: None,
        }),
        Err(asm_err) => {
            if let Ok(solve_exp) = load_solve_explanation(ledger, run_id, None) {
                return Ok(ExplainedRun::Solve(solve_exp));
            }
            Err(asm_err)
        }
    }
}

fn render_solve_explanation(run_id: &str, exp: &SolveRunExplanation, mode: OutputMode) -> String {
    match mode {
        OutputMode::Json => {
            let mut out = String::from("{\"schema\":");
            push_json_string(&mut out, RESULT_SCHEMA);
            push_kv(&mut out, "command", "explain");
            push_kv(&mut out, "kind", "solve");
            push_kv(&mut out, "status", "ok");
            push_kv(&mut out, "subject", run_id);
            push_kv(&mut out, "run", &exp.run);
            if let Some(prog) = &exp.program_run {
                push_kv(&mut out, "program_run", prog);
            }
            push_kv(&mut out, "project_hash", &exp.project_hash);
            let _ = write!(out, ",\"stages_completed\":{}", exp.stages.len());
            if let Some(rh) = &exp.report_content_hash {
                push_kv(&mut out, "report_content_hash", rh);
            }
            if let Some(pr) = &exp.package_root {
                push_kv(&mut out, "package_root", pr);
            }
            let _ = write!(out, ",\"report\":{},\"stages\":[", exp.report_json_str.trim());
            for (i, (stage, op_id, receipt)) in exp.stages.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str("{\"stage\":");
                push_json_string(&mut out, stage);
                let _ = write!(out, ",\"op_id\":{op_id}");
                push_kv(&mut out, "receipt", receipt);
                out.push('}');
            }
            out.push_str("]}\n");
            out
        }
        OutputMode::Text => {
            let mut out = format!(
                "status=ok\ncommand=explain\nkind=solve\nsubject={}\nrun={}\nstages_completed={}\n",
                escape_text(run_id),
                exp.run,
                exp.stages.len(),
            );
            if let Some(prog) = &exp.program_run {
                let _ = writeln!(out, "program_run={prog}");
            }
            if let Some(rh) = &exp.report_content_hash {
                let _ = writeln!(out, "report_content_hash={rh}");
            }
            if let Some(pr) = &exp.package_root {
                let _ = writeln!(out, "package_root={pr}");
            }
            for r in &exp.requirements {
                let unm = r.unmeasured_terms.join(",");
                let _ = writeln!(
                    out,
                    "requirement={} qoi={} outcome={} limit={:.6e} margin={:.6e} unit={} unmeasured=[{unm}]",
                    r.id, r.qoi, r.outcome, r.effective_limit, r.nominal_margin, r.unit
                );
            }
            for t in &exp.terms {
                let val = t
                    .value
                    .map_or_else(|| "NO-DATA".into(), |v| format!("{v:.6e}"));
                let _ = writeln!(
                    out,
                    "budget_term qoi={} kind={} state={} value={val} reason={}",
                    t.qoi,
                    t.kind,
                    t.state,
                    escape_text(&t.reason)
                );
            }
            for (stage, op_id, receipt) in &exp.stages {
                let _ = writeln!(out, "stage={stage} op_id={op_id} receipt={receipt}");
            }
            out
        }
    }
}

fn render_program_incomplete_explanation(
    program_id: &str,
    stages_committed: usize,
    detail: &str,
    mode: OutputMode,
) -> String {
    match mode {
        OutputMode::Json => {
            let mut out = String::from("{\"schema\":");
            push_json_string(&mut out, RESULT_SCHEMA);
            push_kv(&mut out, "command", "explain");
            push_kv(&mut out, "kind", "program");
            push_kv(&mut out, "status", "run-incomplete");
            push_kv(&mut out, "subject", program_id);
            push_kv(&mut out, "run", program_id);
            let _ = write!(out, ",\"stages_completed\":{stages_committed}");
            push_kv(&mut out, "detail", detail);
            out.push_str("}\n");
            out
        }
        OutputMode::Text => format!(
            "status=run-incomplete\ncommand=explain\nkind=program\nsubject={}\nrun={}\nstages_completed={stages_committed}\ndetail={}\n",
            escape_text(program_id),
            escape_text(program_id),
            escape_text(detail),
        ),
    }
}

/// Execute `frankensim explain <run-id> [<ledger.db>]`.
pub(crate) fn explain_assembly_path(
    run_id: &str,
    ledger_path: Option<&Path>,
    mode: OutputMode,
) -> CommandOutput {
    let err_out = |code: &str, exit_code: u8, msg: String, fix: &str, errs: usize| {
        let d = Diagnostic::new("explain", code, msg, fix).with_subject(run_id);
        refusal(
            mode,
            exit_code,
            &d,
            Some(("explain", "refused", run_id, None, errs)),
        )
    };
    let Some(path) = ledger_path else {
        return err_out(
            "cli-export-ledger-required",
            exit::INPUT,
            "no ledger path was given".to_string(),
            "pass the ledger the run wrote into: `frankensim explain <run-id> <ledger.db>`",
            0,
        );
    };
    if !path.is_file() {
        return err_out(
            "cli-explain-ledger-missing",
            exit::INPUT,
            format!("ledger `{}` does not exist", path.display()),
            "pass an existing ledger file written by `frankensim run` or `frankensim solve`",
            0,
        );
    }
    if !run_id.starts_with("program-") && SolveRunId::parse_hex(run_id).is_none() {
        return err_out(
            "cli-explain-run-id",
            exit::USAGE,
            format!("invalid run id `{run_id}`"),
            "pass a 64-character lowercase hex run id or `program-<64-hex>`",
            1,
        );
    }
    let ledger = match open_solve_ledger(path, run_id, mode) {
        Ok(l) => l,
        Err(out) => return out,
    };
    match load_explained_run(&ledger, run_id) {
        Ok(ExplainedRun::Assembly { explanation, .. }) => CommandOutput {
            exit_code: exit::SUCCESS,
            stdout: render_explanation(run_id, &explanation, mode),
            stderr: String::new(),
        },
        Ok(ExplainedRun::Solve(solve_exp)) => CommandOutput {
            exit_code: exit::SUCCESS,
            stdout: render_solve_explanation(run_id, &solve_exp, mode),
            stderr: String::new(),
        },
        Ok(ExplainedRun::ProgramIncomplete {
            program_id,
            stages_committed,
            detail,
        }) => CommandOutput {
            exit_code: exit::SUCCESS,
            stdout: render_program_incomplete_explanation(
                &program_id,
                stages_committed,
                &detail,
                mode,
            ),
            stderr: String::new(),
        },
        Err(err) => render_assembly_refusal("explain", mode, run_id, &err),
    }
}
