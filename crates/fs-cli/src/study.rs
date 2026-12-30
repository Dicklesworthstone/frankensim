//! Canonical `frankensim study` routing.
//!
//! Thermal, free-boundary elasticity and native uncertainty studies share one
//! command while retaining distinct numerical producers and authority claims.

use std::path::Path;

use crate::{CommandOutput, OutputMode};

#[path = "study_assembly/mod.rs"]
pub(crate) mod assembly;
#[path = "study_elasticity.rs"]
mod elasticity;
#[path = "study_linkage.rs"]
mod linkage;
#[path = "study_seismic_frame.rs"]
pub mod seismic_frame;
#[path = "study_thermal.rs"]
mod thermal;
#[path = "study_truss.rs"]
mod truss;
#[path = "study_uncertainty.rs"]
mod uncertainty;
pub(crate) use elasticity::limit_words;
pub(crate) use uncertainty::{PreparedStudy, StudyPins, read_input_snapshot};

#[allow(clippy::large_enum_variant)]
enum StudyFileModel {
    Assembly(Box<assembly::PreparedStudy>),
    Thermal(thermal::PreparedStudy),
    Elasticity(elasticity::PreparedStudy),
    Linkage(linkage::PreparedStudy),
    SeismicFrame(seismic_frame::PreparedStudy),
    Truss(truss::PreparedStudy),
}

/// The actual self-contained study model admitted by `study.run`.
/// The source path is consumed only while loading; execution borrows this state.
pub(crate) struct PreparedStudyFile {
    source_hash: fs_blake3::ContentHash,
    model: StudyFileModel,
}

impl std::fmt::Debug for PreparedStudyFile {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PreparedStudyFile")
            .field("source_hash", &self.source_hash.to_hex())
            .field("seed", &self.seed())
            .finish_non_exhaustive()
    }
}

impl PreparedStudyFile {
    pub(crate) fn load(
        path: &Path,
        input_limit: u64,
    ) -> Result<Self, (Option<&'static str>, String)> {
        let bytes =
            uncertainty::read_input_snapshot(path, input_limit.min(crate::MAX_PROJECT_BYTES))
                .map_err(|e| (None, e))?;
        let source_hash = fs_blake3::hash_bytes(&bytes);
        let source = std::str::from_utf8(&bytes).map_err(|error| (None, error.to_string()))?;
        let model = if assembly::looks_like_source(source) {
            StudyFileModel::Assembly(Box::new(
                assembly::PreparedStudy::parse_source(path, source, input_limit)
                    .map_err(|(code, msg)| (Some(code), msg))?,
            ))
        } else if elasticity::looks_like_source(source) {
            StudyFileModel::Elasticity(
                elasticity::PreparedStudy::parse(source).map_err(|e| (None, e))?,
            )
        } else if linkage::looks_like_source(source) {
            StudyFileModel::Linkage(linkage::PreparedStudy::parse(source).map_err(|e| (None, e))?)
        } else if seismic_frame::looks_like_source(source) {
            StudyFileModel::SeismicFrame(
                seismic_frame::PreparedStudy::parse(source).map_err(|e| (None, e))?,
            )
        } else if truss::looks_like_source(source) {
            StudyFileModel::Truss(truss::PreparedStudy::parse(source).map_err(|e| (None, e))?)
        } else {
            StudyFileModel::Thermal(thermal::PreparedStudy::parse(source).map_err(|e| (None, e))?)
        };
        let prepared = Self { source_hash, model };
        if prepared.input_bytes() > input_limit {
            return Err((
                None,
                "canonical study exceeds the remaining input-storage allowance".into(),
            ));
        }
        Ok(prepared)
    }

    pub(crate) fn source_hash(&self) -> fs_blake3::ContentHash {
        self.source_hash
    }

    pub(crate) fn identity(&self) -> fs_blake3::ContentHash {
        match &self.model {
            StudyFileModel::Assembly(study) => study.identity(),
            StudyFileModel::Thermal(_)
            | StudyFileModel::Elasticity(_)
            | StudyFileModel::Linkage(_)
            | StudyFileModel::SeismicFrame(_)
            | StudyFileModel::Truss(_) => self.source_hash,
        }
    }

    pub(crate) fn budget_limits(&self) -> (f64, u64) {
        match &self.model {
            StudyFileModel::Assembly(study) => study.budget_limits(),
            StudyFileModel::Thermal(study) => study.budget_limits(),
            StudyFileModel::Elasticity(study) => study.budget_limits(),
            StudyFileModel::Linkage(study) => study.budget_limits(),
            StudyFileModel::SeismicFrame(study) => study.budget_limits(),
            StudyFileModel::Truss(study) => study.budget_limits(),
        }
    }

    /// Retained canonical input bytes, not a peak-RSS or decoded-state bound.
    pub(crate) fn input_bytes(&self) -> u64 {
        match &self.model {
            StudyFileModel::Assembly(study) => study.input_bytes(),
            StudyFileModel::Thermal(study) => study.source().len() as u64,
            StudyFileModel::Elasticity(study) => study.source().len() as u64,
            StudyFileModel::Linkage(study) => study.source().len() as u64,
            StudyFileModel::SeismicFrame(study) => study.source().len() as u64,
            StudyFileModel::Truss(study) => study.source().len() as u64,
        }
    }

    pub(crate) fn seed(&self) -> u64 {
        match &self.model {
            StudyFileModel::Assembly(study) => study.seed(),
            StudyFileModel::Thermal(study) => study.seed(),
            StudyFileModel::Elasticity(study) => study.seed(),
            StudyFileModel::Linkage(study) => study.seed(),
            StudyFileModel::SeismicFrame(study) => study.seed(),
            StudyFileModel::Truss(study) => study.seed(),
        }
    }

    pub(crate) fn check_budget(&self, text: Option<&str>) -> Result<(), String> {
        match &self.model {
            StudyFileModel::Assembly(study) => study.check_budget(text),
            StudyFileModel::Thermal(study) => study.check_budget(text),
            StudyFileModel::Elasticity(study) => study.check_budget(text),
            StudyFileModel::Linkage(study) => study.check_budget(text),
            StudyFileModel::SeismicFrame(study) => study.check_budget(text),
            StudyFileModel::Truss(study) => study.check_budget(text),
        }
    }

    /// `ascent.optimize` may execute only a prepared optimization producer.
    /// An uncertainty campaign remains executable through `study.run`, but
    /// cannot acquire optimization semantics by changing the calling verb.
    pub(crate) fn check_optimization(&self) -> Result<(), String> {
        match &self.model {
            StudyFileModel::Assembly(study) if !study.is_design() => Err(
                "ascent.optimize requires a design study; use study.run for an assembly uncertainty study"
                    .into(),
            ),
            _ => Ok(()),
        }
    }

    pub(crate) fn run(
        &self,
        ledger_path: &Path,
        override_text: Option<&str>,
        mode: OutputMode,
    ) -> CommandOutput {
        match &self.model {
            StudyFileModel::Assembly(study) => study.run(ledger_path, override_text, mode),
            StudyFileModel::Thermal(study) => study.run(ledger_path, override_text, mode),
            StudyFileModel::Elasticity(study) => study.run(ledger_path, override_text, mode),
            StudyFileModel::Linkage(study) => study.run(ledger_path, override_text, mode),
            StudyFileModel::SeismicFrame(study) => study.run(ledger_path, override_text, mode),
            StudyFileModel::Truss(study) => study.run(ledger_path, override_text, mode),
        }
    }
}

/// Shared retained-study receipt envelope. Numerical producer identity remains
/// an explicit `driver` field inside every receipt.
pub const STUDY_RUN_RECEIPT_SCHEMA: &str = "frankensim.cli.study-run-receipt.v1";

/// Logical begin/end timestamps of one study persistence op (carries no other metrics).
pub(crate) const STUDY_OP_START_T: i64 = 0;
pub(crate) const STUDY_OP_END_T: i64 = 1;
/// Reserved metric key recording cumulative study wall-seconds outside content-addressed
/// `ops.budget` and `study-run-receipt` bytes (bead `frankensim-4fs7g`).
pub(crate) const STUDY_CONSUMED_WALL_S_METRIC: &str = "study.consumed_wall_s";

/// Atomically persist cumulative study wall-seconds on `op` at `STUDY_OP_END_T`.
#[allow(clippy::result_large_err)]
pub(crate) fn record_study_wall_s(
    ledger: &fs_ledger::Ledger,
    op: i64,
    wall_s: f64,
) -> Result<(), fs_ledger::LedgerError> {
    if !wall_s.is_finite() || wall_s < 0.0 {
        return Err(fs_ledger::LedgerError::Invalid {
            field: STUDY_CONSUMED_WALL_S_METRIC.to_string(),
            problem: format!("study wall charge {wall_s} must be finite and nonnegative"),
        });
    }
    ledger.record_metric(op, STUDY_OP_END_T, STUDY_CONSUMED_WALL_S_METRIC, wall_s)
}

/// Resolve and validate cumulative wall-seconds for an attested study receipt from its
/// producing op's atomic `metrics` row (`study.consumed_wall_s` at `STUDY_OP_END_T`) or
/// legacy pre-`4fs7g` JSON field. Fail-closed on unsealed, missing, duplicate, mistimed,
/// conflicting, negative, or non-finite values.
#[allow(clippy::float_cmp)]
pub(crate) fn resolve_study_wall_s(
    ledger: &fs_ledger::Ledger,
    receipt_hash: &fs_blake3::ContentHash,
    receipt: &crate::json_read::JsonValue,
) -> Result<f64, String> {
    let op_id = ledger
        .artifact_output_seal(receipt_hash)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "unsealed study receipt lacks producing operation".to_string())?;
    let mut metric_wall: Option<f64> = None;
    for (t, name, value) in ledger.metrics_for_op(op_id).map_err(|e| e.to_string())? {
        if name == STUDY_CONSUMED_WALL_S_METRIC
            && (t != STUDY_OP_END_T || metric_wall.replace(value).is_some())
        {
            return Err(format!(
                "study op {op_id} carries duplicate or mistimed `{STUDY_CONSUMED_WALL_S_METRIC}` metric"
            ));
        }
    }
    let legacy_wall = match receipt.get("consumed_wall_s") {
        Some(v) => Some(v.as_f64().ok_or_else(|| {
            format!("study op {op_id} receipt has non-numeric `consumed_wall_s` field")
        })?),
        None => None,
    };
    let wall_s = match (metric_wall, legacy_wall) {
        (Some(m), Some(l)) if m != l => {
            return Err(format!(
                "study op {op_id} wall metric conflicts with legacy receipt field"
            ));
        }
        (Some(m), _) => m,
        (None, Some(l)) => l,
        (None, None) => {
            return Err(format!(
                "study op {op_id} lacks retained `{STUDY_CONSUMED_WALL_S_METRIC}` metric"
            ));
        }
    };
    if !wall_s.is_finite() || wall_s < 0.0 {
        return Err(format!("study op {op_id} carries invalid wall charge"));
    }
    Ok(wall_s)
}

/// Return retained `receipt_kind` output artifact hashes for completed ops of `study_id`
/// on `MAIN_BRANCH`, newest first, for same-ledger idempotent rerun re-attestation.
#[allow(clippy::result_large_err)]
pub(crate) fn retained_study_receipts(
    ledger: &fs_ledger::Ledger,
    study_id: fs_blake3::ContentHash,
    receipt_kind: &str,
) -> Result<Vec<fs_blake3::ContentHash>, fs_ledger::LedgerError> {
    let mut out = Vec::new();
    for id in ledger
        .visible_op_ids(fs_ledger::MAIN_BRANCH, None)?
        .into_iter()
        .rev()
    {
        let Some(row) = ledger.op(id)? else { continue };
        if row.session.as_deref() != Some(study_id.as_bytes().as_slice())
            || row.outcome.as_deref() != Some("ok")
        {
            continue;
        }
        for edge in ledger.op_artifact_edges_bounded(id, 64)?.edges {
            if edge.role == fs_ledger::EdgeRole::Out
                && ledger
                    .artifact_info(&edge.artifact)?
                    .is_some_and(|info| info.kind == receipt_kind)
                && !out.contains(&edge.artifact)
            {
                out.push(edge.artifact);
            }
        }
    }
    Ok(out)
}

pub(crate) fn study_path(
    path: &Path,
    ledger_path: &Path,
    override_text: Option<&str>,
    mode: OutputMode,
) -> CommandOutput {
    study_path_with_prune(
        path,
        ledger_path,
        override_text,
        assembly::PruneOptions::default(),
        mode,
    )
}

pub(crate) fn study_path_with_prune(
    path: &Path,
    ledger_path: &Path,
    override_text: Option<&str>,
    prune: assembly::PruneOptions,
    mode: OutputMode,
) -> CommandOutput {
    if assembly::looks_like(path) {
        assembly::study_path_with_prune(path, ledger_path, override_text, prune, mode)
    } else if prune.enabled {
        crate::refusal(
            mode,
            crate::exit::REFUSED,
            &crate::Diagnostic::new(
                "study",
                "cli-study-multifidelity-unsupported",
                "live `--multifidelity-prune` is implemented for `(assembly-study ...)` studies with a variable resolution ladder",
                "run an `(assembly-study ...)` file or omit `--multifidelity-prune`",
            ),
            None,
        )
    } else if let Some(out) = uncertainty::system::try_start(path, ledger_path, override_text, mode)
    {
        out
    } else if uncertainty::looks_like(path) {
        uncertainty::study_path(path, ledger_path, override_text, mode)
    } else if elasticity::looks_like(path) {
        elasticity::study_path(path, ledger_path, override_text, mode)
    } else if linkage::looks_like(path) {
        linkage::study_path(path, ledger_path, override_text, mode)
    } else if seismic_frame::looks_like(path) {
        seismic_frame::study_path(path, ledger_path, override_text, mode)
    } else if truss::looks_like(path) {
        truss::study_path(path, ledger_path, override_text, mode)
    } else {
        thermal::study_path(path, ledger_path, override_text, mode)
    }
}

pub(crate) fn resume_path(
    pointer: &str,
    path: &Path,
    override_text: Option<&str>,
    mode: OutputMode,
) -> CommandOutput {
    if assembly::owns_run(pointer, path) {
        assembly::resume_path(pointer, path, override_text, mode)
    } else if uncertainty::owns_run(pointer, path) {
        uncertainty::resume_path(pointer, path, override_text, mode)
    } else if elasticity::owns_run(pointer, path) {
        elasticity::resume_path(pointer, path, override_text, mode)
    } else if linkage::owns_run(pointer, path) {
        linkage::resume_path(pointer, path, override_text, mode)
    } else if seismic_frame::owns_run(pointer, path) {
        seismic_frame::resume_path(pointer, path, override_text, mode)
    } else if truss::owns_run(pointer, path) {
        truss::resume_path(pointer, path, override_text, mode)
    } else {
        thermal::resume_path(pointer, path, override_text, mode)
    }
}

pub(crate) struct SavedStudy {
    pub(crate) driver: String,
    pub(crate) kind: Option<String>,
    pub(crate) run: crate::kept_run::KeptRun,
}

/// Read the common receipt and its own report without running a solver or exporting files.
/// A completed ledger operation can represent a study that paused before its final solve.
pub(crate) fn kept(ledger: &fs_ledger::Ledger, run: &str) -> Result<SavedStudy, String> {
    use crate::json_read::JsonValue;
    use fs_blake3::ContentHash;
    use fs_ledger::EdgeRole;

    let hash = run
        .strip_prefix("study-")
        .and_then(ContentHash::from_hex)
        .ok_or("expected study- and the 64-digit hash of a study receipt")?;
    let err = |e: fs_ledger::LedgerError| e.to_string();
    let id = ledger
        .artifact_output_seal(&hash)
        .map_err(err)?
        .ok_or("the ledger has no sealed receipt for this study")?;
    let op = ledger
        .op(id)
        .map_err(err)?
        .ok_or("missing study operation")?;
    let read = |h: &ContentHash, kind: &str| -> Result<String, String> {
        if !ledger.edge_exists(id, h, EdgeRole::Out).map_err(err)?
            || ledger
                .artifact_info(h)
                .map_err(err)?
                .is_none_or(|a| a.kind != kind)
        {
            return Err(format!("the producing operation has no matching {kind}"));
        }
        let bytes = ledger
            .get_artifact_bounded(h, 16 * 1024 * 1024)
            .map_err(err)?
            .ok_or_else(|| format!("missing {kind}"))?;
        String::from_utf8(bytes).map_err(|e| e.to_string())
    };
    let receipt = read(&hash, "study-run-receipt")?;
    let value = JsonValue::parse(&receipt).map_err(|e| e.to_string())?;
    let study_id = value
        .str_field("study_id")
        .and_then(ContentHash::from_hex)
        .ok_or("missing study identity")?;
    if value.str_field("schema") != Some(STUDY_RUN_RECEIPT_SCHEMA)
        || op.session.as_deref() != Some(study_id.as_bytes().as_slice())
        || op.outcome.as_deref() != Some("ok")
    {
        return Err("study receipt does not match its completed operation".into());
    }
    let driver = value.str_field("driver").ok_or("missing study driver")?;
    let status = value.str_field("status").ok_or("missing study status")?;
    let wall = resolve_study_wall_s(ledger, &hash, &value)?;
    let report = match value
        .str_field("report_json")
        .and_then(ContentHash::from_hex)
    {
        Some(h) => read(&h, "study-report-json")?,
        // Recorded motions have only a checkpoint until the final evaluation.
        None if driver == "seismic-frame-recorded-study-v1" && status == "budget_exceeded" => {
            "null".into()
        }
        None => return Err("missing study report hash".into()),
    };
    let data = JsonValue::parse(&report).map_err(|e| e.to_string())?;
    let kept = crate::kept_run::KeptRun {
        verb: "study".into(),
        asked: value.str_field("name").or_else(|| data.str_field("name")).map(str::to_owned),
        input: study_id.to_hex(),
        result: format!(r#"{{"wall_consumed_s":{wall},"receipt":{receipt},"report":{report}}}"#),
        authority: "projection-of-retained-estimates".into(),
        no_claim: data.str_field("no_claim").or_else(|| data.str_field("scope"))
            .unwrap_or("the retained study gives estimates. Completing a study alone establishes no compliance").into(),
    };
    Ok(SavedStudy {
        driver: driver.to_owned(),
        kind: value.str_field("kind").map(str::to_owned),
        run: kept,
    })
}

/// Study progress is measured in the units declared by its owner.
pub(crate) fn progress(receipt: &crate::json_read::JsonValue) -> Option<String> {
    let count = |key| receipt.get(key)?.number_raw()?.parse::<u64>().ok();
    for (done, total, unit) in [
        ("samples_completed", "samples_planned", "samples"),
        (
            "evaluations_completed",
            "evaluations_planned",
            "evaluations",
        ),
        ("iterations_completed", "target_iterations", "iterations"),
    ] {
        if let Some(n) = count(done) {
            let end = count(total).or_else(|| count("evaluations_total"));
            return Some(match end {
                Some(t) => format!("completed {n}/{t} {unit}"),
                None if n == 1 => format!("completed 1 {}", unit.trim_end_matches('s')),
                None => format!("completed {n} {unit}"),
            });
        }
    }
    None
}

/// Explain the actual stopping condition. Resuming an exhausted lifetime budget cannot add work.
pub(crate) fn next_step(receipt: &crate::json_read::JsonValue, run: &str, path: &str) -> String {
    let path = if path
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b"/._-".contains(&b))
    {
        path.to_owned()
    } else {
        format!("'{}'", path.replace('\'', "'\\''"))
    };
    let reason = receipt
        .str_field("termination")
        .or_else(|| receipt.str_field("stop_reason"));
    match reason {
        Some(
            "wall-budget"
            | "wall-time budget exhausted"
            | "max-evals"
            | "lifetime-sample-budget"
            | "lifetime-evaluation-budget",
        ) => "increase the exhausted limit in the study file and start a new study".into(),
        _ => format!("resume with `frankensim study --resume {run} {path}`"),
    }
}

pub(crate) fn findings(
    result: &crate::json_read::JsonValue,
    run: &str,
    ledger: &Path,
) -> Vec<String> {
    let Some(receipt) = result.get("receipt") else {
        return Vec::new();
    };
    let driver = receipt.str_field("driver").unwrap_or("study");
    let status = receipt.str_field("status").unwrap_or("unknown");
    let path = ledger.to_string_lossy();
    let mut lines = vec![format!("{driver} {status}")];
    lines.extend(progress(receipt));
    if let Some(report) = result.get("report") {
        if driver == "assembly-study-v1" {
            lines.extend(assembly::found::lines(report, run, &path));
            return lines;
        }
        for key in ["headline", "summary", "failure"] {
            if let Some(summary) = report.str_field(key) {
                lines.extend(summary.lines().map(str::to_owned));
            }
        }
    }
    if let Some(reason) = receipt.str_field("termination") {
        lines.push(reason.to_owned());
    }
    if matches!(
        status,
        "budget-exhausted" | "budget_exceeded" | "paused" | "cancelled" | "running"
    ) {
        lines.push(next_step(receipt, run, &path));
    }
    lines
}

pub(crate) fn export(
    command: &'static str,
    pointer: &str,
    path: Option<&Path>,
    mode: OutputMode,
) -> CommandOutput {
    if path.is_some_and(|ledger| assembly::owns_run(pointer, ledger)) {
        assembly::export(command, pointer, path, mode)
    } else if path.is_some_and(|ledger| uncertainty::owns_run(pointer, ledger)) {
        uncertainty::export(command, pointer, path, mode)
    } else if path.is_some_and(|ledger| elasticity::owns_run(pointer, ledger)) {
        elasticity::export(command, pointer, path, mode)
    } else if path.is_some_and(|ledger| linkage::owns_run(pointer, ledger)) {
        linkage::export(command, pointer, path, mode)
    } else if path.is_some_and(|ledger| seismic_frame::owns_run(pointer, ledger)) {
        seismic_frame::export(command, pointer, path, mode)
    } else if path.is_some_and(|ledger| truss::owns_run(pointer, ledger)) {
        truss::export(command, pointer, path, mode)
    } else {
        thermal::export(command, pointer, path, mode)
    }
}
