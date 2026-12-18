//! Shared design-ledger recording and format-9 [`EvidencePackage`] sealing
//! for file-driven CLI workflows (`cooling-cht` and `kitchen-run`, bead
//! `frankensim-rc-1109-root-3gc12.28.3`).
//!
//! Both workflows admit inputs and execute completely BEFORE touching or
//! creating a ledger (refusal atomicity: an invalid or refused request writes
//! zero rows). On success, all input sources (scene/request plus external
//! material packs, gas packs, STL meshes, or equipment tables) and deterministic
//! outputs (result JSON, format-9 `EvidencePackage`, and bound run receipt) are
//! committed atomically in one `fs-ledger` transaction with Five Explicits.
//! Wall-clock time (`driver.consumed_wall_s`) is recorded strictly as a ledger
//! metric outside content-addressed artifacts so identical runs pass
//! `frankensim replay-audit` cleanly regardless of host speed.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use fs_blake3::{ContentHash, hash_bytes, hash_domain};
use fs_ledger::{EdgeRole, FiveExplicits, Ledger, LedgerError, OpOutcome};
use fs_package::{Claim, EvidencePackage, Provenance};

use crate::json_read::JsonValue;
use crate::package::PackageExport;
use crate::report::write_retained;
use crate::stage_driver::DRIVER_CONSUMED_WALL_S_METRIC;
use crate::{
    CommandOutput, Diagnostic, OutputMode, RESULT_SCHEMA, escape_text, exit, format_diagnostic,
    format_result, push_json_string,
};

/// Schema of the sealed ledger receipt for a `cooling-cht` run.
pub const COOLING_CHT_RUN_RECEIPT_SCHEMA: &str = "frankensim.cli.cooling-cht-run-receipt.v1";
/// Schema of the sealed ledger receipt for a `kitchen-run` run.
pub const KITCHEN_RUN_RECEIPT_SCHEMA: &str = "frankensim.cli.kitchen-run-receipt.v1";

const MAX_ARTIFACT_BYTES: u64 = 64 * 1024 * 1024;

/// Which file-driven workflow owns a ledger run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WorkflowKind {
    CoolingCht,
    KitchenRun,
}

impl WorkflowKind {
    pub(crate) fn from_run_id(run_id: &str) -> Option<Self> {
        if run_id.starts_with("cht-") {
            Some(Self::CoolingCht)
        } else if run_id.starts_with("kitchen-") {
            Some(Self::KitchenRun)
        } else {
            None
        }
    }

    const fn prefix(self) -> &'static str {
        match self {
            Self::CoolingCht => "cht-",
            Self::KitchenRun => "kitchen-",
        }
    }

    const fn driver(self) -> &'static str {
        match self {
            Self::CoolingCht => "cli.cooling-cht",
            Self::KitchenRun => "cli.kitchen-run",
        }
    }

    const fn receipt_schema(self) -> &'static str {
        match self {
            Self::CoolingCht => COOLING_CHT_RUN_RECEIPT_SCHEMA,
            Self::KitchenRun => KITCHEN_RUN_RECEIPT_SCHEMA,
        }
    }

    const fn op_domain(self) -> &'static str {
        match self {
            Self::CoolingCht => "org.frankensim.fs-cli.cooling-cht-run-op.v1",
            Self::KitchenRun => "org.frankensim.fs-cli.kitchen-run-op.v1",
        }
    }

    const fn source_kind(self) -> &'static str {
        match self {
            Self::CoolingCht => "cht-scene-source",
            Self::KitchenRun => "kitchen-request-source",
        }
    }

    const fn result_kind(self) -> &'static str {
        match self {
            Self::CoolingCht => "cht-result-json",
            Self::KitchenRun => "kitchen-report-json",
        }
    }

    const fn package_kind(self) -> &'static str {
        match self {
            Self::CoolingCht => "cht-package",
            Self::KitchenRun => "kitchen-package",
        }
    }

    const fn receipt_kind(self) -> &'static str {
        match self {
            Self::CoolingCht => "cht-run-receipt",
            Self::KitchenRun => "kitchen-run-receipt",
        }
    }

    const fn capability_json(self) -> &'static str {
        match self {
            Self::CoolingCht => {
                "{\"ops\":[\"cooling-cht.admit\",\"cooling-cht.solve\",\"cooling-cht.package\"]}"
            }
            Self::KitchenRun => {
                "{\"ops\":[\"kitchen-run.admit\",\"kitchen-run.screen\",\"kitchen-run.package\"]}"
            }
        }
    }

    const fn stages_json(self) -> &'static str {
        match self {
            Self::CoolingCht => "[\"cooling-cht-admit\",\"cooling-cht-solve\",\"cooling-cht-package\"]",
            Self::KitchenRun => "[\"kitchen-run-admit\",\"kitchen-run-screen\",\"kitchen-run-package\"]",
        }
    }
}

/// Returns `true` when `run_id` belongs to a `cooling-cht` or `kitchen-run`
/// sealed workflow run.
#[must_use]
pub(crate) fn is_workflow_run_id(run_id: &str) -> bool {
    WorkflowKind::from_run_id(run_id).is_some()
}

/// Additional content-addressed input artifact linked via `EdgeRole::In`
/// (e.g., material pack, gas source pack, STL geometry, or equipment spec table).
pub(crate) struct ExtraInput {
    pub(crate) kind: &'static str,
    pub(crate) bytes: Vec<u8>,
}

/// Inputs to seal one completed deterministic workflow execution into a ledger.
pub(crate) struct SealRequest<'a> {
    pub(crate) kind: WorkflowKind,
    pub(crate) ledger_path: &'a Path,
    pub(crate) source_bytes: &'a [u8],
    pub(crate) extra_inputs: Vec<ExtraInput>,
    pub(crate) deterministic_result_json: &'a [u8],
    pub(crate) seed: u64,
    pub(crate) budget_json: &'a str,
    pub(crate) authority: &'a str,
    pub(crate) evidence: &'a str,
    pub(crate) no_claim: &'a str,
    pub(crate) claims: Vec<Claim>,
    pub(crate) wall_s: f64,
}

/// Result returned after sealing a workflow run into `fs-ledger` and exporting
/// its format-9 `EvidencePackage` next to the ledger.
pub(crate) struct SealedWorkflowRun {
    pub(crate) run_id: String,
    pub(crate) source_hash: ContentHash,
    pub(crate) result_hash: ContentHash,
    pub(crate) package_root: ContentHash,
    pub(crate) package_path: PathBuf,
}

/// Structured ledger/packaging failure surfaced back to the calling command.
#[derive(Debug)]
pub(crate) struct WorkflowLedgerError {
    pub(crate) exit_code: u8,
    pub(crate) code: &'static str,
    pub(crate) message: String,
    pub(crate) fix: &'static str,
}

impl WorkflowLedgerError {
    fn new(exit_code: u8, code: &'static str, message: impl Into<String>, fix: &'static str) -> Self {
        Self {
            exit_code,
            code,
            message: message.into(),
            fix,
        }
    }
}

impl From<LedgerError> for WorkflowLedgerError {
    fn from(error: LedgerError) -> Self {
        Self::new(
            exit::REFUSED,
            "cli-workflow-ledger",
            error.to_string(),
            "check ledger path permissions and integrity",
        )
    }
}

fn quote(s: &str) -> String {
    let mut out = String::new();
    push_json_string(&mut out, s);
    out
}

fn constellation_lock_hex() -> String {
    hash_bytes(include_bytes!("../../../constellation.lock")).to_hex()
}

fn input_closure_hash(
    kind: WorkflowKind,
    source_hash: ContentHash,
    extra_hashes: &[(&str, ContentHash)],
) -> ContentHash {
    let mut payload = Vec::with_capacity(32 + extra_hashes.len() * 64);
    payload.extend_from_slice(source_hash.as_bytes());
    for (extra_kind, hash) in extra_hashes {
        payload.extend_from_slice(&(extra_kind.len() as u64).to_le_bytes());
        payload.extend_from_slice(extra_kind.as_bytes());
        payload.extend_from_slice(hash.as_bytes());
    }
    hash_domain(kind.op_domain(), &payload)
}

fn op_ir(kind: WorkflowKind, closure_hash: ContentHash) -> String {
    format!(
        "{{\"driver\":{},\"op_hash\":{},\"units\":\"SI\"}}",
        quote(kind.driver()),
        quote(&closure_hash.to_hex())
    )
}

fn seal_package(
    kind: WorkflowKind,
    claims: Vec<Claim>,
) -> Result<(String, ContentHash), WorkflowLedgerError> {
    let mut package = EvidencePackage::new(Provenance::new(
        format!("fs-cli/{}+{}", env!("CARGO_PKG_VERSION"), kind.driver()),
        constellation_lock_hex(),
    ));
    for claim in claims {
        package = package.with_claim(claim);
    }
    let root = package.try_merkle_root().map_err(|error| {
        WorkflowLedgerError::new(
            exit::REFUSED,
            "cli-workflow-package",
            format!("failed to seal format-9 evidence package: {error}"),
            "report the packaging defect",
        )
    })?;
    let json = package.to_json().map_err(|error| {
        WorkflowLedgerError::new(
            exit::REFUSED,
            "cli-workflow-package",
            format!("failed to serialize format-9 evidence package: {error}"),
            "report the packaging defect",
        )
    })?;
    let roundtrip = EvidencePackage::from_json(&json).map_err(|error| {
        WorkflowLedgerError::new(
            exit::REFUSED,
            "cli-workflow-package-check",
            format!("sealed package did not round-trip: {error}"),
            "report the packaging defect",
        )
    })?;
    let check = fs_checker::check(&roundtrip);
    if !check.passed() || check.merkle_root() != root {
        return Err(WorkflowLedgerError::new(
            exit::REFUSED,
            "cli-workflow-package-check",
            "solver-free checker refused the produced format-9 evidence package",
            "report the packaging defect; a refused package is never sealed",
        ));
    }
    Ok((json, root))
}

/// Seal one completed workflow run into `req.ledger_path` atomically and export
/// `<run_id>.fspkg` next to the ledger.
#[allow(clippy::too_many_lines)] // one linear atomic seal + export sequence
pub(crate) fn seal_run(req: SealRequest<'_>) -> Result<SealedWorkflowRun, WorkflowLedgerError> {
    let kind = req.kind;
    let source_hash = hash_bytes(req.source_bytes);
    let result_hash = hash_bytes(req.deterministic_result_json);

    // Deduplicate and deterministically order external inputs by (kind, hash).
    let mut extra_entries: Vec<(&'static str, ContentHash, Vec<u8>)> = req
        .extra_inputs
        .into_iter()
        .map(|item| {
            let h = hash_bytes(&item.bytes);
            (item.kind, h, item.bytes)
        })
        .collect();
    extra_entries.sort_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.as_bytes().cmp(b.1.as_bytes())));
    let mut seen_extra: BTreeSet<(&'static str, [u8; 32])> = BTreeSet::new();
    extra_entries.retain(|(k, h, _)| seen_extra.insert((*k, *h.as_bytes())));
    let extra_hashes: Vec<(&str, ContentHash)> =
        extra_entries.iter().map(|(k, h, _)| (*k, *h)).collect();

    // Build and verify the format-9 EvidencePackage BEFORE opening the ledger.
    let (package_json, package_root) = seal_package(kind, req.claims)?;
    let package_hash = hash_bytes(package_json.as_bytes());
    let closure_hash = input_closure_hash(kind, source_hash, &extra_hashes);

    let mut extra_json = String::from("[");
    for (idx, (ekind, ehash)) in extra_hashes.iter().enumerate() {
        if idx > 0 {
            extra_json.push(',');
        }
        let _ = write!(
            extra_json,
            "{{\"kind\":{},\"hash\":{}}}",
            quote(ekind),
            quote(&ehash.to_hex())
        );
    }
    extra_json.push(']');

    let receipt = format!(
        "{{\"schema\":{},\"driver\":{},\"input_closure_hash\":{},\"source\":{},\"extra_inputs\":{extra_json},\"result_json\":{},\"package\":{},\"package_root\":{},\"stages\":{},\"units\":\"SI\",\"authority\":{},\"evidence\":{},\"no_claim\":{}}}",
        quote(kind.receipt_schema()),
        quote(kind.driver()),
        quote(&closure_hash.to_hex()),
        quote(&source_hash.to_hex()),
        quote(&result_hash.to_hex()),
        quote(&package_hash.to_hex()),
        quote(&package_root.to_hex()),
        kind.stages_json(),
        quote(req.authority),
        quote(req.evidence),
        quote(req.no_claim),
    );
    let receipt_hash = hash_bytes(receipt.as_bytes());
    let run_id = format!("{}{}", kind.prefix(), receipt_hash.to_hex());

    let ledger_str = req.ledger_path.to_str().ok_or_else(|| {
        WorkflowLedgerError::new(
            exit::INPUT,
            "cli-workflow-ledger-path",
            "ledger path is not valid UTF-8",
            "provide a UTF-8 ledger path",
        )
    })?;
    if let Some(parent) = req.ledger_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|error| {
            WorkflowLedgerError::new(
                exit::INPUT,
                "cli-workflow-ledger-dir",
                format!("cannot create ledger directory `{}`: {error}", parent.display()),
                "check ledger directory permissions",
            )
        })?;
    }
    let ledger = Ledger::open(ledger_str)?;

    if ledger.artifact_output_seal(&receipt_hash)?.is_some() {
        // Deterministic replay into the same ledger: verify existing sealed run
        // and reuse it without minting a duplicate producer op.
        let _loaded = load_workflow_run(&ledger, kind, &run_id)?;
    } else {
        let seed_bytes = req.seed.to_le_bytes();
        let versions = format!(
            "{{\"driver\":{},\"crate\":{},\"constellation_lock\":{},\"units\":\"SI\"}}",
            quote(kind.driver()),
            quote(env!("CARGO_PKG_VERSION")),
            quote(&constellation_lock_hex()),
        );
        let ir = op_ir(kind, closure_hash);
        ledger.begin()?;
        let committed = (|| -> Result<(), WorkflowLedgerError> {
            let op = ledger.begin_op(
                Some(closure_hash.as_bytes()),
                &ir,
                &FiveExplicits {
                    seed: &seed_bytes,
                    versions: &versions,
                    budget: req.budget_json,
                    capability: kind.capability_json(),
                },
                0,
            )?;
            let source_art = ledger.put_artifact(kind.source_kind(), req.source_bytes, None)?;
            ledger.link(op, &source_art.hash, EdgeRole::In)?;
            for (extra_kind, _, extra_bytes) in &extra_entries {
                let extra_art = ledger.put_artifact(extra_kind, extra_bytes, None)?;
                ledger.link(op, &extra_art.hash, EdgeRole::In)?;
            }
            let result_art =
                ledger.put_artifact(kind.result_kind(), req.deterministic_result_json, None)?;
            ledger.link(op, &result_art.hash, EdgeRole::Out)?;
            let pkg_art =
                ledger.put_artifact(kind.package_kind(), package_json.as_bytes(), None)?;
            ledger.link(op, &pkg_art.hash, EdgeRole::Out)?;
            let receipt_art = ledger.put_artifact(kind.receipt_kind(), receipt.as_bytes(), None)?;
            ledger.link(op, &receipt_art.hash, EdgeRole::Out)?;
            if ledger.artifact_output_seal(&receipt_art.hash)?.is_none() {
                ledger.seal_artifact_output(&receipt_art.hash, op)?;
            }
            // Wall-clock time lives strictly as a non-replay-semantic metric,
            // never inside content-addressed checkpoints, receipts, or packages.
            if req.wall_s.is_finite() && req.wall_s >= 0.0 {
                ledger.record_metric(op, 1, DRIVER_CONSUMED_WALL_S_METRIC, req.wall_s)?;
            }
            ledger.finish_op(op, OpOutcome::Ok, None, 1)?;
            Ok(())
        })();
        match committed {
            Ok(()) => {
                if let Err(error) = ledger.commit() {
                    let _ = ledger.rollback();
                    return Err(error.into());
                }
            }
            Err(error) => {
                let _ = ledger.rollback();
                return Err(error);
            }
        }
    }

    let dir = req
        .ledger_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    let package_path = dir.join(format!("{run_id}.fspkg"));
    write_retained(&package_path, package_json.as_bytes()).map_err(|why| {
        WorkflowLedgerError::new(
            exit::REFUSED,
            "cli-export-output-conflict",
            why,
            "move the conflicting file aside; exports never overwrite a differing artifact",
        )
    })?;

    Ok(SealedWorkflowRun {
        run_id,
        source_hash,
        result_hash,
        package_root,
        package_path,
    })
}

struct LoadedWorkflowRun {
    result_json: Vec<u8>,
    package_json: Vec<u8>,
    package_root: String,
}

fn read_kind(
    ledger: &Ledger,
    hash: ContentHash,
    expected_kind: &str,
) -> Result<Vec<u8>, WorkflowLedgerError> {
    let info = ledger.artifact_info(&hash)?.ok_or_else(|| {
        WorkflowLedgerError::new(
            exit::REFUSED,
            "cli-workflow-artifact-missing",
            format!("missing `{expected_kind}` artifact {}", hash.to_hex()),
            "regenerate the run in this ledger",
        )
    })?;
    if info.kind != expected_kind {
        return Err(WorkflowLedgerError::new(
            exit::REFUSED,
            "cli-workflow-artifact-kind",
            format!(
                "expected artifact kind `{expected_kind}`, found `{}`",
                info.kind
            ),
            "regenerate the run; retained receipt points to a mismatched artifact",
        ));
    }
    ledger
        .get_artifact_bounded(&hash, MAX_ARTIFACT_BYTES)?
        .ok_or_else(|| {
            WorkflowLedgerError::new(
                exit::REFUSED,
                "cli-workflow-artifact-missing",
                format!("missing bytes for `{expected_kind}` artifact {}", hash.to_hex()),
                "regenerate the run in this ledger",
            )
        })
}

#[allow(clippy::too_many_lines)] // one linear fail-closed receipt and lineage verification
fn load_workflow_run(
    ledger: &Ledger,
    kind: WorkflowKind,
    run_id: &str,
) -> Result<LoadedWorkflowRun, WorkflowLedgerError> {
    let hash = run_id
        .strip_prefix(kind.prefix())
        .and_then(ContentHash::from_hex)
        .ok_or_else(|| {
            WorkflowLedgerError::new(
                exit::INPUT,
                "cli-workflow-run-id",
                format!(
                    "`{run_id}` is not `{}` followed by a 64-digit receipt hash",
                    kind.prefix()
                ),
                "pass the run id printed when executing with `--ledger <ledger.db>`",
            )
        })?;
    let receipt_bytes = read_kind(ledger, hash, kind.receipt_kind())?;
    let receipt_text = std::str::from_utf8(&receipt_bytes).map_err(|error| {
        WorkflowLedgerError::new(
            exit::REFUSED,
            "cli-workflow-receipt",
            format!("retained workflow receipt is not UTF-8: {error}"),
            "regenerate the run",
        )
    })?;
    let receipt = JsonValue::parse(receipt_text).map_err(|error| {
        WorkflowLedgerError::new(
            exit::REFUSED,
            "cli-workflow-receipt",
            format!("retained workflow receipt does not parse: {error}"),
            "regenerate the run",
        )
    })?;
    if receipt.str_field("schema") != Some(kind.receipt_schema()) {
        return Err(WorkflowLedgerError::new(
            exit::REFUSED,
            "cli-workflow-receipt",
            "unsupported workflow receipt schema",
            "regenerate the run with the current CLI",
        ));
    }
    let closure_hash = receipt
        .str_field("input_closure_hash")
        .and_then(ContentHash::from_hex)
        .ok_or_else(|| {
            WorkflowLedgerError::new(
                exit::REFUSED,
                "cli-workflow-receipt",
                "workflow receipt missing valid `input_closure_hash`",
                "regenerate the run",
            )
        })?;
    let producer = ledger.artifact_output_seal(&hash)?.ok_or_else(|| {
        WorkflowLedgerError::new(
            exit::REFUSED,
            "cli-workflow-receipt-unsealed",
            "workflow receipt has no sealed producing operation",
            "regenerate the run; exports refuse unsealed receipts",
        )
    })?;
    let op = ledger.op(producer)?.ok_or_else(|| {
        WorkflowLedgerError::new(
            exit::REFUSED,
            "cli-workflow-receipt-unsealed",
            "producing operation for workflow receipt is missing",
            "regenerate the run",
        )
    })?;
    if op.session.as_deref() != Some(closure_hash.as_bytes().as_slice())
        || op.ir != op_ir(kind, closure_hash)
        || op.outcome.as_deref() != Some("ok")
        || !ledger.edge_exists(producer, &hash, EdgeRole::Out)?
    {
        return Err(WorkflowLedgerError::new(
            exit::REFUSED,
            "cli-workflow-receipt-binding",
            "workflow receipt is not bound to its sealed producing operation",
            "regenerate the run",
        ));
    }

    let load_linked = |key: &str, expected_kind: &str, role: EdgeRole| -> Result<Vec<u8>, WorkflowLedgerError> {
        let h = receipt
            .str_field(key)
            .and_then(ContentHash::from_hex)
            .ok_or_else(|| {
                WorkflowLedgerError::new(
                    exit::REFUSED,
                    "cli-workflow-receipt",
                    format!("workflow receipt missing `{key}` hash"),
                    "regenerate the run",
                )
            })?;
        if !ledger.edge_exists(producer, &h, role)? {
            return Err(WorkflowLedgerError::new(
                exit::REFUSED,
                "cli-workflow-receipt-binding",
                format!("workflow receipt `{key}` lacks ledger lineage edge"),
                "regenerate the run",
            ));
        }
        read_kind(ledger, h, expected_kind)
    };
    let _source = load_linked("source", kind.source_kind(), EdgeRole::In)?;
    if let Some(extras) = receipt.get("extra_inputs").and_then(JsonValue::as_array) {
        for item in extras {
            let Some(ekind) = item.str_field("kind") else {
                return Err(WorkflowLedgerError::new(
                    exit::REFUSED,
                    "cli-workflow-receipt",
                    "workflow receipt `extra_inputs` item missing `kind`",
                    "regenerate the run",
                ));
            };
            let Some(ehash) = item.str_field("hash").and_then(ContentHash::from_hex) else {
                return Err(WorkflowLedgerError::new(
                    exit::REFUSED,
                    "cli-workflow-receipt",
                    "workflow receipt `extra_inputs` item missing valid `hash`",
                    "regenerate the run",
                ));
            };
            if !ledger.edge_exists(producer, &ehash, EdgeRole::In)? {
                return Err(WorkflowLedgerError::new(
                    exit::REFUSED,
                    "cli-workflow-receipt-binding",
                    format!("workflow receipt extra input `{ekind}` lacks ledger lineage edge"),
                    "regenerate the run",
                ));
            }
            let _ = read_kind(ledger, ehash, ekind)?;
        }
    }
    let result_json = load_linked("result_json", kind.result_kind(), EdgeRole::Out)?;
    let package_json = load_linked("package", kind.package_kind(), EdgeRole::Out)?;
    let package_root = receipt
        .str_field("package_root")
        .ok_or_else(|| {
            WorkflowLedgerError::new(
                exit::REFUSED,
                "cli-workflow-receipt",
                "workflow receipt missing `package_root`",
                "regenerate the run",
            )
        })?
        .to_owned();

    Ok(LoadedWorkflowRun {
        result_json,
        package_json,
        package_root,
    })
}

fn open_existing_ledger(ledger_path: Option<&Path>) -> Result<(Ledger, PathBuf), WorkflowLedgerError> {
    let path = ledger_path.filter(|p| p.is_file()).ok_or_else(|| {
        WorkflowLedgerError::new(
            exit::INPUT,
            "cli-workflow-ledger-missing",
            "export of a cht-* or kitchen-* run requires an existing ledger file",
            "pass the ledger path that `--ledger` wrote into",
        )
    })?;
    let path_str = path.to_str().ok_or_else(|| {
        WorkflowLedgerError::new(
            exit::INPUT,
            "cli-workflow-ledger-path",
            "ledger path is not valid UTF-8",
            "provide a UTF-8 ledger path",
        )
    })?;
    let ledger = Ledger::open(path_str)?;
    let dir = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    Ok((ledger, dir))
}

fn render_failure(
    command: &'static str,
    subject: &str,
    mode: OutputMode,
    err: WorkflowLedgerError,
) -> CommandOutput {
    let diagnostic = Diagnostic::new(command, err.code, err.message, err.fix).with_subject(subject);
    CommandOutput {
        exit_code: err.exit_code,
        stdout: format_result(mode, command, "refused", subject, None, 1),
        stderr: format_diagnostic(mode, &diagnostic),
    }
}

/// Export the sealed format-9 `EvidencePackage` for a `cht-*` or `kitchen-*` run
/// and re-check it with `fs_checker::check`.
pub(crate) fn export_package(
    command: &'static str,
    run_id: &str,
    ledger_path: Option<&Path>,
    mode: OutputMode,
) -> Result<PackageExport, CommandOutput> {
    let result = (|| -> Result<PackageExport, WorkflowLedgerError> {
        let Some(kind) = WorkflowKind::from_run_id(run_id) else {
            return Err(WorkflowLedgerError::new(
                exit::INPUT,
                "cli-workflow-run-id",
                format!("unsupported workflow run id `{run_id}`"),
                "pass a `cht-<hash>` or `kitchen-<hash>` run id",
            ));
        };
        let (ledger, dir) = open_existing_ledger(ledger_path)?;
        let loaded = load_workflow_run(&ledger, kind, run_id)?;
        let text = std::str::from_utf8(&loaded.package_json).map_err(|_| {
            WorkflowLedgerError::new(
                exit::REFUSED,
                "cli-export-package-parse",
                "retained workflow package is not UTF-8",
                "regenerate the run",
            )
        })?;
        let package = EvidencePackage::from_json(text).map_err(|error| {
            WorkflowLedgerError::new(
                exit::REFUSED,
                "cli-export-package-parse",
                format!("retained workflow package does not parse: {error}"),
                "regenerate the run",
            )
        })?;
        let check = fs_checker::check(&package);
        if !check.passed() {
            return Err(WorkflowLedgerError::new(
                exit::REFUSED,
                "cli-export-package-check",
                "solver-free checker refused the retained workflow package",
                "regenerate the run; a refused package is never exported",
            ));
        }
        let merkle_root = check.merkle_root().to_hex();
        if merkle_root != loaded.package_root {
            return Err(WorkflowLedgerError::new(
                exit::REFUSED,
                "cli-export-package-check",
                format!(
                    "receipt records package root {} but retained bytes hash to {merkle_root}",
                    loaded.package_root
                ),
                "regenerate the run; receipt and retained package disagree",
            ));
        }
        let path = dir.join(format!("{run_id}.fspkg"));
        write_retained(&path, &loaded.package_json).map_err(|why| {
            WorkflowLedgerError::new(
                exit::REFUSED,
                "cli-export-output-conflict",
                why,
                "move the existing file aside; exports never overwrite a differing artifact",
            )
        })?;
        let claim_count = package.declared_claims_unverified().len();
        Ok(PackageExport {
            path,
            merkle_root,
            claim_count,
            package,
        })
    })();
    result.map_err(|err| render_failure(command, run_id, mode, err))
}

/// Export the deterministic JSON result retained for a `cht-*` or `kitchen-*` run.
pub(crate) fn export_report(
    run_id: &str,
    ledger_path: Option<&Path>,
    mode: OutputMode,
) -> CommandOutput {
    let result = (|| -> Result<CommandOutput, WorkflowLedgerError> {
        let Some(kind) = WorkflowKind::from_run_id(run_id) else {
            return Err(WorkflowLedgerError::new(
                exit::INPUT,
                "cli-workflow-run-id",
                format!("unsupported workflow run id `{run_id}`"),
                "pass a `cht-<hash>` or `kitchen-<hash>` run id",
            ));
        };
        let (ledger, dir) = open_existing_ledger(ledger_path)?;
        let loaded = load_workflow_run(&ledger, kind, run_id)?;
        let json_dest = dir.join(format!("{run_id}.report.json"));
        write_retained(&json_dest, &loaded.result_json).map_err(|why| {
            WorkflowLedgerError::new(
                exit::REFUSED,
                "cli-export-output-conflict",
                why,
                "move the existing file aside; exports never overwrite a differing artifact",
            )
        })?;
        let content_hash = hash_bytes(&loaded.result_json).to_hex();
        let stdout = match mode {
            OutputMode::Json => format!(
                "{{\"schema\":{},\"command\":\"report\",\"status\":\"ok\",\"subject\":{},\"run\":{},\"report_json\":{},\"content_hash\":{},\"authority\":\"projection-of-retained-receipts\",\"verification\":\"sealed-evidence\"}}\n",
                quote(RESULT_SCHEMA),
                quote(run_id),
                quote(run_id),
                quote(&json_dest.to_string_lossy()),
                quote(&content_hash),
            ),
            OutputMode::Text => format!(
                "status=ok\ncommand=report\nsubject={run_id}\nrun={run_id}\nreport_json={}\ncontent_hash={content_hash}\nauthority=projection-of-retained-receipts\nverification=sealed-evidence\n",
                escape_text(&json_dest.to_string_lossy()),
            ),
        };
        Ok(CommandOutput {
            exit_code: exit::SUCCESS,
            stdout,
            stderr: String::new(),
        })
    })();
    match result {
        Ok(out) => out,
        Err(err) => render_failure("report", run_id, mode, err),
    }
}
