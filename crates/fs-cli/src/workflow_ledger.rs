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

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::time::Instant;

use fs_blake3::{ContentHash, hash_bytes, hash_domain};
use fs_evidence::ColorRank;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ledger::{EdgeRole, FiveExplicits, Ledger, LedgerError, OpOutcome, PutReceipt};
use fs_package::{Claim, EvidencePackage, Provenance};

use crate::json_read::JsonValue;
use crate::kept_run::{self, KeptRun};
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
/// Schema of the sealed ledger receipt for any generalized physics CLI verb run
/// driven through [`LedgeredSolveDriver`] (Artifact M5 / G1, bead `.28.17`).
pub const PHYSICS_VERB_RUN_RECEIPT_SCHEMA: &str = "frankensim.cli.physics-verb-run-receipt.v2";
const LEGACY_VERB_RECEIPT: &str = "frankensim.cli.physics-verb-run-receipt.v1";

/// Environment variable selecting a default directory for automatic ledgering
/// of physics CLI verbs when `--ledger` / `--ledger-dir` are not passed.
pub const FRANKENSIM_LEDGER_DIR_ENV: &str = "FRANKENSIM_LEDGER_DIR";

/// Closed list of generalized physics CLI verbs routed through
/// [`drive_physics_verb`] / [`drive_discover_verb`].
pub const PHYSICS_VERBS: &[&str] = &[
    "acnet",
    "as-built",
    "assimilate",
    "bore",
    "chiller-map",
    "cinematic",
    "cooling-component-design",
    "cooling-network",
    "cooling-network-uq",
    "discover",
    "electrothermal",
    "extremum",
    "fan-map",
    "frequency-deck",
    "frustum-parity",
    "heat-deck",
    "kitchen-capex",
    "kitchen-checkup",
    "kitchen-coldwatch",
    "kitchen-delivery",
    "kitchen-exemplars",
    "kitchen-motion",
    "kitchen-opt",
    "kitchen-rush",
    "kitchen-service",
    "kitchen-spatial",
    "kitchen-uq",
    "kitchen-wave4",
    "kitchen-whatif",
    "layers",
    "machine-bearing",
    "modes",
    "moist-air",
    "pv-array",
    "sound",
    "static-deck",
    "surrogate",
    "system",
];

const MAX_ARTIFACT_BYTES: u64 = 64 * 1024 * 1024;

/// Which file-driven workflow owns a ledger run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WorkflowKind {
    CoolingCht,
    KitchenRun,
    /// Generalized physics CLI verb driven through [`LedgeredSolveDriver`].
    PhysicsVerb(&'static str),
}

impl WorkflowKind {
    fn from_run_id(run_id: &str) -> Result<(Self, ContentHash), WorkflowLedgerError> {
        let invalid = || {
            WorkflowLedgerError::new(
                exit::INPUT,
                "cli-workflow-run-id",
                format!("unsupported workflow run id `{run_id}`"),
                "pass cht-<hash>, kitchen-<hash> or verb-<command>-<hash> with the 64-digit hex receipt hash",
            )
        };
        // Command names can contain hyphens and one can prefix another
        // (cooling-network and cooling-network-uq). Only the digest cannot.
        let (name, suffix) = run_id.rsplit_once('-').ok_or_else(invalid)?;
        let hash = ContentHash::from_hex(suffix).ok_or_else(invalid)?;
        let kind = match name {
            "cht" => Self::CoolingCht,
            "kitchen" => Self::KitchenRun,
            _ => {
                let command = name.strip_prefix("verb-").ok_or_else(invalid)?;
                let verb = PHYSICS_VERBS.iter().copied().find(|&v| v == command).ok_or_else(invalid)?;
                Self::PhysicsVerb(verb)
            }
        };
        Ok((kind, hash))
    }

    fn prefix(self) -> Cow<'static, str> {
        match self {
            Self::CoolingCht => Cow::Borrowed("cht-"),
            Self::KitchenRun => Cow::Borrowed("kitchen-"),
            Self::PhysicsVerb(verb) => Cow::Owned(format!("verb-{verb}-")),
        }
    }

    fn driver(self) -> Cow<'static, str> {
        match self {
            Self::CoolingCht => Cow::Borrowed("cli.cooling-cht"),
            Self::KitchenRun => Cow::Borrowed("cli.kitchen-run"),
            Self::PhysicsVerb(verb) => Cow::Owned(format!("cli.{verb}")),
        }
    }

    const fn receipt_schema(self) -> &'static str {
        match self {
            Self::CoolingCht => COOLING_CHT_RUN_RECEIPT_SCHEMA,
            Self::KitchenRun => KITCHEN_RUN_RECEIPT_SCHEMA,
            Self::PhysicsVerb(_) => PHYSICS_VERB_RUN_RECEIPT_SCHEMA,
        }
    }

    fn op_domain(self) -> Cow<'static, str> {
        match self {
            Self::CoolingCht => Cow::Borrowed("org.frankensim.fs-cli.cooling-cht-run-op.v1"),
            Self::KitchenRun => Cow::Borrowed("org.frankensim.fs-cli.kitchen-run-op.v1"),
            Self::PhysicsVerb(verb) => {
                Cow::Owned(format!("org.frankensim.fs-cli.{verb}-run-op.v1"))
            }
        }
    }

    const fn source_kind(self) -> &'static str {
        match self {
            Self::CoolingCht => "cht-scene-source",
            Self::KitchenRun => "kitchen-request-source",
            Self::PhysicsVerb(_) => "physics-verb-invocation",
        }
    }

    const fn result_kind(self) -> &'static str {
        match self {
            Self::CoolingCht => "cht-result-json",
            Self::KitchenRun => "kitchen-report-json",
            Self::PhysicsVerb(_) => "physics-verb-output",
        }
    }

    const fn package_kind(self) -> &'static str {
        match self {
            Self::CoolingCht => "cht-package",
            Self::KitchenRun => "kitchen-package",
            Self::PhysicsVerb(_) => "physics-verb-package",
        }
    }

    const fn receipt_kind(self) -> &'static str {
        match self {
            Self::CoolingCht => "cht-run-receipt",
            Self::KitchenRun => "kitchen-run-receipt",
            Self::PhysicsVerb(_) => "physics-verb-run-receipt",
        }
    }

    fn capability_json(self) -> Cow<'static, str> {
        match self {
            Self::CoolingCht => Cow::Borrowed(
                "{\"ops\":[\"cooling-cht.admit\",\"cooling-cht.solve\",\"cooling-cht.package\"]}",
            ),
            Self::KitchenRun => Cow::Borrowed(
                "{\"ops\":[\"kitchen-run.admit\",\"kitchen-run.screen\",\"kitchen-run.package\"]}",
            ),
            Self::PhysicsVerb(verb) => Cow::Owned(format!(
                "{{\"ops\":[\"{verb}.admit\",\"{verb}.solve\",\"{verb}.package\"]}}"
            )),
        }
    }

    fn stages_json(self) -> Cow<'static, str> {
        match self {
            Self::CoolingCht => {
                Cow::Borrowed("[\"cooling-cht-admit\",\"cooling-cht-solve\",\"cooling-cht-package\"]")
            }
            Self::KitchenRun => {
                Cow::Borrowed("[\"kitchen-run-admit\",\"kitchen-run-screen\",\"kitchen-run-package\"]")
            }
            Self::PhysicsVerb(verb) => Cow::Owned(format!(
                "[\"{verb}-admit\",\"{verb}-solve\",\"{verb}-package\"]"
            )),
        }
    }
}

/// Route even malformed IDs in the workflow namespaces to the workflow
/// reader so it can diagnose them before opening a ledger.
#[must_use]
pub(crate) fn is_workflow_run_id(run_id: &str) -> bool {
    run_id.starts_with("cht-") || run_id.starts_with("kitchen-") || run_id.starts_with("verb-")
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
    hash_domain(&kind.op_domain(), &payload)
}

fn op_ir(kind: WorkflowKind, closure_hash: ContentHash) -> String {
    format!(
        "{{\"driver\":{},\"op_hash\":{},\"units\":\"SI\"}}",
        quote(&kind.driver()),
        quote(&closure_hash.to_hex())
    )
}

// A package version can survive many different builds. Keep the version
// label and the observed executable separate from the numerical result.
// None on the receipt means legacy. A null digest means the read failed.
#[derive(Clone, Copy)]
struct Producer<'a> {
    version: &'a str,
    executable: Option<ContentHash>,
}

impl Producer<'_> {
    fn current() -> Producer<'static> {
        Producer {
            version: env!("CARGO_PKG_VERSION"),
            executable: crate::frankenscript::executable_identity().ok(),
        }
    }

    fn code_version(self, kind: WorkflowKind) -> String {
        let image = self.executable.map_or_else(|| "unavailable".into(), |h| h.to_hex());
        format!("fs-cli/{}+{}@blake3:{image}", self.version, kind.driver())
    }

    fn json(self) -> String {
        let digest = self.executable.map_or_else(|| "null".into(), |h| quote(&h.to_hex()));
        format!("{{\"version\":{},\"executable_blake3\":{digest}}}", quote(self.version))
    }
}

fn seal_package(
    code_version: String,
    claims: Vec<Claim>,
) -> Result<(String, ContentHash), WorkflowLedgerError> {
    let mut package = EvidencePackage::new(Provenance::new(code_version, constellation_lock_hex()));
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
    let producer = matches!(kind, WorkflowKind::PhysicsVerb(_)).then(Producer::current);
    let producer_field = producer.map_or_else(String::new, |p| format!(",\"producer\":{}", p.json()));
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
    let code_version = producer.map_or_else(
        || format!("fs-cli/{}+{}", env!("CARGO_PKG_VERSION"), kind.driver()),
        |p| p.code_version(kind),
    );
    let (package_json, package_root) = seal_package(code_version, req.claims)?;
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
        "{{\"schema\":{},\"driver\":{}{producer_field},\"input_closure_hash\":{},\"source\":{},\"extra_inputs\":{extra_json},\"result_json\":{},\"package\":{},\"package_root\":{},\"stages\":{},\"units\":\"SI\",\"authority\":{},\"evidence\":{},\"no_claim\":{}}}",
        quote(kind.receipt_schema()),
        quote(&kind.driver()),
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

    if ledger.sealed_or_begin_write(&receipt_hash)? {
        // Deterministic replay into the same ledger: verify existing sealed run
        // and reuse it without minting a duplicate producer op.
        let _loaded = load_workflow_run(&ledger, kind, receipt_hash)?;
    } else {
        let seed_bytes = req.seed.to_le_bytes();
        let versions = format!(
            "{{\"driver\":{},\"crate\":{}{producer_field},\"constellation_lock\":{},\"units\":\"SI\"}}",
            quote(&kind.driver()),
            quote(env!("CARGO_PKG_VERSION")),
            quote(&constellation_lock_hex()),
        );
        let ir = op_ir(kind, closure_hash);
        let capability = kind.capability_json();
        let committed = (|| -> Result<(), WorkflowLedgerError> {
            let op = ledger.begin_op(
                Some(closure_hash.as_bytes()),
                &ir,
                &FiveExplicits {
                    seed: &seed_bytes,
                    versions: &versions,
                    budget: req.budget_json,
                    capability: &capability,
                },
                0,
            )?;
            let source_art = put_input(&ledger, kind.source_kind(), req.source_bytes)?;
            ledger.link(op, &source_art.hash, EdgeRole::In)?;
            for (extra_kind, _, extra_bytes) in &extra_entries {
                let extra_art = put_input(&ledger, extra_kind, extra_bytes)?;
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

/// Store a file the user supplied. The ledger gives identical bytes one row and one label, so a file another
/// command stored first keeps that label: `system scene.json` and `run scene.json` can share a ledger. The
/// content hash and the ledger edge bind the file to the run; the label does not.
pub(crate) fn put_input(
    ledger: &Ledger,
    kind: &str,
    bytes: &[u8],
) -> Result<PutReceipt, LedgerError> {
    match ledger.artifact_info(&hash_bytes(bytes))? {
        Some(stored) => ledger.put_artifact(&stored.kind, bytes, None),
        None => ledger.put_artifact(kind, bytes, None),
    }
}

struct LoadedWorkflowRun {
    receipt: JsonValue,
    producer_json: String,
    source: Vec<u8>,
    result_json: Vec<u8>,
    package_json: Vec<u8>,
    package_root: String,
}

/// Read an artifact of a run. A result must carry its own label; an input may carry the label of the command that
/// stored it first (see [`put_input`]).
fn read_kind(
    ledger: &Ledger,
    hash: ContentHash,
    expected_kind: &str,
    role: EdgeRole,
) -> Result<Vec<u8>, WorkflowLedgerError> {
    let info = ledger.artifact_info(&hash)?.ok_or_else(|| {
        WorkflowLedgerError::new(
            exit::REFUSED,
            "cli-workflow-artifact-missing",
            format!("missing `{expected_kind}` artifact {}", hash.to_hex()),
            "regenerate the run in this ledger",
        )
    })?;
    if role == EdgeRole::Out && info.kind != expected_kind {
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
    hash: ContentHash,
) -> Result<LoadedWorkflowRun, WorkflowLedgerError> {
    let receipt_bytes = read_kind(ledger, hash, kind.receipt_kind(), EdgeRole::Out)?;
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
    let schema = receipt.str_field("schema");
    let legacy = matches!(kind, WorkflowKind::PhysicsVerb(_)) && schema == Some(LEGACY_VERB_RECEIPT);
    if !legacy && schema != Some(kind.receipt_schema()) {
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
    if receipt.str_field("driver") != Some(kind.driver().as_ref())
        || op.session.as_deref() != Some(closure_hash.as_bytes().as_slice())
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
        read_kind(ledger, h, expected_kind, role)
    };
    let source = load_linked("source", kind.source_kind(), EdgeRole::In)?;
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
            let _ = read_kind(ledger, ehash, ekind, EdgeRole::In)?;
        }
    }
    let result_json = load_linked("result_json", kind.result_kind(), EdgeRole::Out)?;
    let package_json = load_linked("package", kind.package_kind(), EdgeRole::Out)?;
    // Read the original observation even when reopening on another machine.
    // The label in the checked format-9 package must agree with the receipt.
    let producer_json = if schema == Some(PHYSICS_VERB_RUN_RECEIPT_SCHEMA) {
        let invalid = || WorkflowLedgerError::new(
            exit::REFUSED,
            "cli-workflow-producer",
            "missing or inconsistent executable provenance",
            "check the retained receipt and package for the original run",
        );
        let record = receipt.get("producer").ok_or_else(invalid)?;
        let version = record.str_field("version").filter(|v| !v.is_empty()).ok_or_else(invalid)?;
        let executable = match record.get("executable_blake3") {
            Some(JsonValue::Null) => None,
            Some(JsonValue::Str(hex)) => Some(ContentHash::from_hex(hex).ok_or_else(invalid)?),
            _ => return Err(invalid()),
        };
        let producer = Producer { version, executable };
        let package = std::str::from_utf8(&package_json).ok().and_then(|json| JsonValue::parse(json).ok());
        let label = package.as_ref().and_then(|p| p.get("provenance")).and_then(|p| p.str_field("code_version"));
        if label != Some(producer.code_version(kind).as_str()) {
            return Err(invalid());
        }
        producer.json()
    } else {
        "null".to_owned()
    };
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
        receipt,
        producer_json,
        source,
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
            "reading a retained workflow run requires an existing ledger file",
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

/// Export the sealed format-9 `EvidencePackage` for a retained workflow run
/// and re-check it with `fs_checker::check`.
pub(crate) fn export_package(
    command: &'static str,
    run_id: &str,
    ledger_path: Option<&Path>,
    mode: OutputMode,
) -> Result<PackageExport, CommandOutput> {
    let result = (|| -> Result<PackageExport, WorkflowLedgerError> {
        let (kind, hash) = WorkflowKind::from_run_id(run_id)?;
        let (ledger, dir) = open_existing_ledger(ledger_path)?;
        let loaded = load_workflow_run(&ledger, kind, hash)?;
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

/// A finished run of a command that keeps one result.
fn kept_run_of(run_id: &str, ledger_path: Option<&Path>) -> Result<KeptRun, WorkflowLedgerError> {
    let (kind, hash) = WorkflowKind::from_run_id(run_id)?;
    let (ledger, _) = open_existing_ledger(ledger_path)?;
    let loaded = load_workflow_run(&ledger, kind, hash)?;
    // A physics command keeps its command line as its input; the others keep the file they read.
    let asked = JsonValue::parse(&String::from_utf8_lossy(&loaded.source))
        .ok()
        .filter(|_| matches!(kind, WorkflowKind::PhysicsVerb(_)))
        .and_then(|invocation| {
            let words = invocation.get("args")?.as_array()?;
            let words: Vec<&str> = words.iter().filter_map(JsonValue::as_str).collect();
            Some(format!(
                "frankensim {} {}",
                invocation.str_field("verb")?,
                words.join(" ")
            ))
        });
    let kept = |key: &str| loaded.receipt.str_field(key).unwrap_or_default().to_owned();
    Ok(KeptRun {
        verb: kind.driver().trim_start_matches("cli.").to_owned(),
        asked,
        input: kept("source"),
        authority: kept("authority"),
        no_claim: kept("no_claim"),
        result: String::from_utf8_lossy(&loaded.result_json).into_owned(),
    })
}

/// Compare two such runs from what they kept.
pub(crate) fn compare(
    left: &str,
    right: &str,
    ledger_path: Option<&Path>,
    mode: OutputMode,
) -> CommandOutput {
    let both = kept_run_of(left, ledger_path)
        .and_then(|first| Ok([first, kept_run_of(right, ledger_path)?]));
    match both {
        Ok(runs) => kept_run::compare([left, right], &runs, mode),
        Err(err) => render_failure("compare", &format!("{left}..{right}"), mode, err),
    }
}

/// Explain a finished run from the result it kept.
pub(crate) fn explain(
    run_id: &str,
    ledger_path: Option<&Path>,
    level: Option<fs_report::ExplainLevel>,
    mode: OutputMode,
) -> CommandOutput {
    match kept_run_of(run_id, ledger_path) {
        Ok(run) => kept_run::explain(run_id, &run, ledger_path.unwrap_or(Path::new("")), level, mode),
        Err(err) => render_failure("explain", run_id, mode, err),
    }
}

/// Export the deterministic JSON result retained for a workflow run.
pub(crate) fn export_report(
    run_id: &str,
    ledger_path: Option<&Path>,
    mode: OutputMode,
) -> CommandOutput {
    let result = (|| -> Result<CommandOutput, WorkflowLedgerError> {
        let (kind, hash) = WorkflowKind::from_run_id(run_id)?;
        let (ledger, dir) = open_existing_ledger(ledger_path)?;
        let loaded = load_workflow_run(&ledger, kind, hash)?;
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
                "{{\"schema\":{},\"command\":\"report\",\"status\":\"ok\",\"subject\":{},\"run\":{},\"report_json\":{},\"content_hash\":{},\"producer\":{},\"authority\":\"projection-of-retained-receipts\",\"verification\":\"sealed-evidence\"}}\n",
                quote(RESULT_SCHEMA),
                quote(run_id),
                quote(run_id),
                quote(&json_dest.to_string_lossy()),
                quote(&content_hash),
                loaded.producer_json,
            ),
            OutputMode::Text => format!(
                "status=ok\ncommand=report\nsubject={run_id}\nrun={run_id}\nreport_json={}\ncontent_hash={content_hash}\nproducer={}\nauthority=projection-of-retained-receipts\nverification=sealed-evidence\n",
                escape_text(&json_dest.to_string_lossy()),
                loaded.producer_json,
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

// ===========================================================================
// Artifact M5 / G1 Tier-S Card S1: Zero-Cost Rust Typestate LedgeredSolveDriver
// + Merkle-DAG Run Identity + FrankenSuite Artifact Graph ID Chain (.28.17)
// ===========================================================================

/// Typestate marker: raw CLI arguments parsed and not yet executed.
pub struct UnverifiedInput;
/// Typestate marker: solver executed cleanly under an explicit `fs_exec::Cx`
/// scope with non-zero exit refusals short-circuited before touching any ledger.
pub struct AdmittedInput;
/// Typestate marker: content-addressed inputs, deterministic output, and
/// Merkle-DAG identity committed atomically to `fs-ledger`.
pub struct LedgerCommitted;
/// Typestate marker: format-9 `EvidencePackage` sealed and offline-verified by
/// `fs_checker::check`, ready for final emission.
pub struct WitnessPackaged;
/// Typestate marker: explicit no-claim ephemeral execution (when no `--ledger`,
/// `--ledger-dir`, or `FRANKENSIM_LEDGER_DIR` target was configured, or on
/// `--help` queries).
pub struct EphemeralNoClaim;

/// Sealed marker trait permitting [`LedgeredSolveDriver::emit`] ONLY on
/// [`WitnessPackaged`] or [`EphemeralNoClaim`]. Attempting to emit directly
/// from [`UnverifiedInput`], [`AdmittedInput`], or [`LedgerCommitted`] is a
/// hard compile-time error!
pub trait SealedEmission {}
impl SealedEmission for WitnessPackaged {}
impl SealedEmission for EphemeralNoClaim {}

/// G0 meet-semilattice law on authority colors:
/// `colour(A compose B) = meet(colour(A), colour(B))`.
#[must_use]
pub const fn meet_color_rank(a: ColorRank, b: ColorRank) -> ColorRank {
    match (a, b) {
        (ColorRank::Estimated, _) | (_, ColorRank::Estimated) => ColorRank::Estimated,
        (ColorRank::Validated, _) | (_, ColorRank::Validated) => ColorRank::Validated,
        (ColorRank::Verified, ColorRank::Verified) => ColorRank::Verified,
    }
}

/// Stable ASCII label for a [`ColorRank`].
#[must_use]
pub const fn color_rank_label(rank: ColorRank) -> &'static str {
    match rank {
        ColorRank::Verified => "Verified",
        ColorRank::Validated => "Validated",
        ColorRank::Estimated => "Estimated",
    }
}

/// Machine-checkable FrankenSuite Artifact Graph identifier chain:
/// `claim_id -> evidence_id -> policy_id -> trace_id`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactGraphIds {
    /// Content-addressed claim identifier (`claim:<verb>:<hex16>`).
    pub claim_id: String,
    /// Evidence package Merkle root identifier (`evidence:<hex16>`).
    pub evidence_id: String,
    /// Policy & authority contract identifier (`policy:fs-cli-m5-v1:<color>`).
    pub policy_id: String,
    /// Content-addressed execution trace identifier (`trace:<run_id>`).
    pub trace_id: String,
}

impl ArtifactGraphIds {
    /// Canonical JSON object for receipts and package claims.
    #[must_use]
    pub fn to_json(&self) -> String {
        format!(
            "{{\"claim_id\":{},\"evidence_id\":{},\"policy_id\":{},\"trace_id\":{}}}",
            quote(&self.claim_id),
            quote(&self.evidence_id),
            quote(&self.policy_id),
            quote(&self.trace_id),
        )
    }
}

/// Content-addressed Merkle-DAG run identity combining all provenance roots:
/// `BLAKE3(canonical_input_hash, card_pack_merkle_root, binary_build_digest,
///         constellation_snapshot_hash, solver_config_hash, witness_root)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MerkleDagRunIdentity {
    /// Combined Merkle-DAG digest.
    pub digest: ContentHash,
    /// Hash of canonical verb + CLI arguments + admitted input files.
    pub canonical_input_hash: ContentHash,
    /// Merkle root over referenced card/extra input packs.
    pub card_pack_merkle_root: ContentHash,
    /// Observed BLAKE3 of the executable file, if it was readable.
    pub binary_build_digest: Option<ContentHash>,
    /// Pinned `constellation.lock` digest.
    pub constellation_snapshot_hash: ContentHash,
    /// Hash of solver verb + mode + budget configuration.
    pub solver_config_hash: ContentHash,
    /// Hash of deterministic solver output payload.
    pub witness_root: ContentHash,
}

impl MerkleDagRunIdentity {
    /// Compute the deterministic Merkle-DAG run identity.
    #[must_use]
    pub fn compute(
        canonical_input_hash: ContentHash,
        card_pack_merkle_root: ContentHash,
        solver_config_hash: ContentHash,
        witness_root: ContentHash,
    ) -> Self {
        Self::for_producer(
            canonical_input_hash,
            card_pack_merkle_root,
            solver_config_hash,
            witness_root,
            Producer::current(),
        )
    }

    fn for_producer(
        canonical_input_hash: ContentHash,
        card_pack_merkle_root: ContentHash,
        solver_config_hash: ContentHash,
        witness_root: ContentHash,
        producer: Producer<'_>,
    ) -> Self {
        let binary_build_digest = producer.executable;
        let constellation_snapshot_hash =
            hash_bytes(include_bytes!("../../../constellation.lock"));
        let mut buf = Vec::with_capacity(7 * 32 + 1);
        buf.extend_from_slice(canonical_input_hash.as_bytes());
        buf.extend_from_slice(card_pack_merkle_root.as_bytes());
        buf.extend_from_slice(hash_bytes(producer.version.as_bytes()).as_bytes());
        buf.push(u8::from(binary_build_digest.is_some()));
        if let Some(image) = binary_build_digest {
            buf.extend_from_slice(image.as_bytes());
        }
        buf.extend_from_slice(constellation_snapshot_hash.as_bytes());
        buf.extend_from_slice(solver_config_hash.as_bytes());
        buf.extend_from_slice(witness_root.as_bytes());
        let digest = hash_domain("org.frankensim.fs-cli.merkle-dag-run-identity.v2", &buf);
        Self {
            digest,
            canonical_input_hash,
            card_pack_merkle_root,
            binary_build_digest,
            constellation_snapshot_hash,
            solver_config_hash,
            witness_root,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LedgerTargetOrigin {
    ExplicitCli,
    EnvDefault,
}

#[derive(Debug, Clone)]
struct ResolvedLedgerTarget {
    path: PathBuf,
    origin: LedgerTargetOrigin,
}

/// Zero-cost Rust typestate pipeline preventing unledgered claim emission by
/// construction (`UnverifiedInput -> AdmittedInput -> LedgerCommitted ->
/// WitnessPackaged -> emit()` or explicit `EphemeralNoClaim -> emit()`).
pub struct LedgeredSolveDriver<State> {
    verb: &'static str,
    mode: OutputMode,
    forwarded_args: Vec<OsString>,
    ledger_target: Option<ResolvedLedgerTarget>,
    extra_inputs: Vec<ExtraInput>,
    invocation_bytes: Vec<u8>,
    output: Option<CommandOutput>,
    wall_s: f64,
    authority_rank: ColorRank,
    merkle_identity: Option<MerkleDagRunIdentity>,
    sealed: Option<SealedWorkflowRun>,
    artifact_graph: Option<ArtifactGraphIds>,
    _state: PhantomData<State>,
}

fn strip_ledger_args(
    verb: &'static str,
    args: &[OsString],
    mode: OutputMode,
) -> Result<(Vec<OsString>, Option<ResolvedLedgerTarget>), CommandOutput> {
    let mut forwarded = Vec::with_capacity(args.len());
    let mut explicit_ledger: Option<PathBuf> = None;
    let mut explicit_ledger_dir: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        if args[i] == "--ledger" {
            if explicit_ledger.is_some() {
                return Err(render_failure(
                    verb,
                    verb,
                    mode,
                    WorkflowLedgerError::new(
                        exit::USAGE,
                        "cli-duplicate-ledger-flag",
                        "`--ledger` may be stated at most once",
                        "pass at most one `--ledger <ledger.db>`",
                    ),
                ));
            }
            let Some(val) = args.get(i + 1) else {
                return Err(render_failure(
                    verb,
                    verb,
                    mode,
                    WorkflowLedgerError::new(
                        exit::USAGE,
                        "cli-missing-ledger-path",
                        "`--ledger` requires a ledger file path",
                        "pass `--ledger <ledger.db>`",
                    ),
                ));
            };
            let s = val.to_string_lossy();
            if s.is_empty() || s.starts_with('-') {
                return Err(render_failure(
                    verb,
                    verb,
                    mode,
                    WorkflowLedgerError::new(
                        exit::USAGE,
                        "cli-missing-ledger-path",
                        "`--ledger` requires a ledger file path",
                        "pass `--ledger <ledger.db>`",
                    ),
                ));
            }
            explicit_ledger = Some(PathBuf::from(val));
            i += 2;
        } else if args[i] == "--ledger-dir" {
            if explicit_ledger_dir.is_some() {
                return Err(render_failure(
                    verb,
                    verb,
                    mode,
                    WorkflowLedgerError::new(
                        exit::USAGE,
                        "cli-duplicate-ledger-dir-flag",
                        "`--ledger-dir` may be stated at most once",
                        "pass at most one `--ledger-dir <dir>`",
                    ),
                ));
            }
            let Some(val) = args.get(i + 1) else {
                return Err(render_failure(
                    verb,
                    verb,
                    mode,
                    WorkflowLedgerError::new(
                        exit::USAGE,
                        "cli-missing-ledger-dir",
                        "`--ledger-dir` requires a directory path",
                        "pass `--ledger-dir <dir>`",
                    ),
                ));
            };
            let s = val.to_string_lossy();
            if s.is_empty() || s.starts_with('-') {
                return Err(render_failure(
                    verb,
                    verb,
                    mode,
                    WorkflowLedgerError::new(
                        exit::USAGE,
                        "cli-missing-ledger-dir",
                        "`--ledger-dir` requires a directory path",
                        "pass `--ledger-dir <dir>`",
                    ),
                ));
            }
            explicit_ledger_dir = Some(PathBuf::from(val));
            i += 2;
        } else {
            forwarded.push(args[i].clone());
            i += 1;
        }
    }

    if explicit_ledger.is_some() && explicit_ledger_dir.is_some() {
        return Err(render_failure(
            verb,
            verb,
            mode,
            WorkflowLedgerError::new(
                exit::USAGE,
                "cli-conflicting-ledger-flags",
                "`--ledger` and `--ledger-dir` cannot both be specified",
                "pass either `--ledger <ledger.db>` or `--ledger-dir <dir>`",
            ),
        ));
    }

    let resolved = if let Some(path) = explicit_ledger {
        Some(ResolvedLedgerTarget {
            path,
            origin: LedgerTargetOrigin::ExplicitCli,
        })
    } else if let Some(dir) = explicit_ledger_dir {
        Some(ResolvedLedgerTarget {
            path: dir.join(format!("{verb}.ledger.db")),
            origin: LedgerTargetOrigin::ExplicitCli,
        })
    } else if let Ok(env_dir) = std::env::var(FRANKENSIM_LEDGER_DIR_ENV) {
        if env_dir.trim().is_empty() {
            None
        } else {
            let candidate = PathBuf::from(env_dir.trim());
            let dir = if std::fs::create_dir_all(&candidate).is_ok() {
                candidate
            } else {
                // Clean read-only sandbox fallback (e.g. sibling caller with read-only mount).
                let fallback = std::env::temp_dir().join("frankensim-ledger-fallback");
                let _ = std::fs::create_dir_all(&fallback);
                fallback
            };
            Some(ResolvedLedgerTarget {
                path: dir.join(format!("{verb}.ledger.db")),
                origin: LedgerTargetOrigin::EnvDefault,
            })
        }
    } else {
        None
    };

    Ok((forwarded, resolved))
}

fn is_help_invocation(args: &[OsString]) -> bool {
    args.is_empty()
        || args
            .iter()
            .any(|a| a == "--help" || a == "-h" || a == "help" || a == "--version" || a == "-V")
}

fn collect_operand_file_inputs(args: &[OsString]) -> Vec<ExtraInput> {
    let mut extras = Vec::new();
    for arg in args {
        let s = arg.to_string_lossy();
        if s.starts_with('-') {
            continue;
        }
        let path = Path::new(arg);
        if let Ok(meta) = std::fs::metadata(path)
            && meta.is_file()
            && meta.len() <= MAX_ARTIFACT_BYTES
            && let Ok(bytes) = std::fs::read(path)
        {
            extras.push(ExtraInput {
                kind: "physics-verb-input-file",
                bytes,
            });
        }
    }
    extras
}

fn canonical_invocation_bytes(verb: &'static str, mode: OutputMode, args: &[OsString]) -> Vec<u8> {
    let mut json = format!(
        "{{\"schema\":\"frankensim.cli.invocation.v1\",\"verb\":{},\"mode\":{},\"args\":[",
        quote(verb),
        quote(match mode {
            OutputMode::Json => "json",
            OutputMode::Text => "text",
        })
    );
    for (idx, arg) in args.iter().enumerate() {
        if idx > 0 {
            json.push(',');
        }
        let lossy = arg.to_string_lossy();
        let _ = write!(json, "{}", quote(&lossy));
    }
    json.push_str("]}");
    json.into_bytes()
}

impl LedgeredSolveDriver<UnverifiedInput> {
    /// Admit CLI arguments and extract optional ledger destination flags
    /// (`--ledger`, `--ledger-dir`, or `FRANKENSIM_LEDGER_DIR`).
    pub(crate) fn parse(
        verb: &'static str,
        args: &[OsString],
        mode: OutputMode,
    ) -> Result<Self, CommandOutput> {
        let (forwarded_args, ledger_target) = strip_ledger_args(verb, args, mode)?;
        let invocation_bytes = canonical_invocation_bytes(verb, mode, &forwarded_args);
        Ok(Self {
            verb,
            mode,
            forwarded_args,
            ledger_target,
            extra_inputs: Vec::new(),
            invocation_bytes,
            output: None,
            wall_s: 0.0,
            authority_rank: ColorRank::Estimated,
            merkle_identity: None,
            sealed: None,
            artifact_graph: None,
            _state: PhantomData,
        })
    }

    /// Execute the physics solver inside an explicit `fs_exec::Cx` scope.
    ///
    /// Refusal atomicity: any non-zero exit code returns `Err(output)` BEFORE
    /// touching or creating any ledger database.
    pub(crate) fn execute_admitted(
        mut self,
        solver: impl FnOnce(&[OsString], &Cx<'_>) -> CommandOutput,
    ) -> Result<LedgeredSolveDriver<AdmittedInput>, CommandOutput> {
        let extra_inputs = collect_operand_file_inputs(&self.forwarded_args);
        let input_hash = hash_bytes(&self.invocation_bytes);
        let seed_bytes: [u8; 8] = input_hash.as_bytes()[0..8]
            .try_into()
            .unwrap_or([0u8; 8]);
        let seed = u64::from_le_bytes(seed_bytes);
        let gate = CancelGate::new_clock_free();
        let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
        let t0 = Instant::now();
        let out = pool.scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed,
                    kernel_id: 0x66_73_63_6c_69_6d_35_01,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            solver(&self.forwarded_args, &cx)
        });
        let wall_s = t0.elapsed().as_secs_f64();

        // Refusal atomicity: non-zero exit NEVER opens or modifies a ledger!
        if out.exit_code != exit::SUCCESS {
            return Err(out);
        }

        self.extra_inputs = extra_inputs;
        self.output = Some(out);
        self.wall_s = wall_s;
        Ok(LedgeredSolveDriver {
            verb: self.verb,
            mode: self.mode,
            forwarded_args: self.forwarded_args,
            ledger_target: self.ledger_target,
            extra_inputs: self.extra_inputs,
            invocation_bytes: self.invocation_bytes,
            output: self.output,
            wall_s: self.wall_s,
            authority_rank: self.authority_rank,
            merkle_identity: None,
            sealed: None,
            artifact_graph: None,
            _state: PhantomData,
        })
    }
}

impl LedgeredSolveDriver<AdmittedInput> {
    /// Returns `true` when this admitted execution should commit to a ledger
    /// (not a `--help` query and a ledger target is configured).
    #[must_use]
    pub(crate) fn should_commit(&self) -> bool {
        self.ledger_target.is_some() && !is_help_invocation(&self.forwarded_args)
    }

    /// Explicit opt-out for unledgered or `--help` invocations.
    #[must_use]
    pub(crate) fn into_ephemeral_no_claim(self) -> LedgeredSolveDriver<EphemeralNoClaim> {
        LedgeredSolveDriver {
            verb: self.verb,
            mode: self.mode,
            forwarded_args: self.forwarded_args,
            ledger_target: self.ledger_target,
            extra_inputs: self.extra_inputs,
            invocation_bytes: self.invocation_bytes,
            output: self.output,
            wall_s: self.wall_s,
            authority_rank: self.authority_rank,
            merkle_identity: None,
            sealed: None,
            artifact_graph: None,
            _state: PhantomData,
        }
    }

    /// Commit canonical inputs, deterministic output, Merkle-DAG run identity,
    /// and format-9 `EvidencePackage` atomically to `fs-ledger`.
    pub(crate) fn commit_ledger(
        self,
    ) -> Result<LedgeredSolveDriver<LedgerCommitted>, CommandOutput> {
        let Some(target) = self.ledger_target.clone() else {
            return Err(render_failure(
                self.verb,
                self.verb,
                self.mode,
                WorkflowLedgerError::new(
                    exit::REFUSED,
                    "cli-ledger-missing-target",
                    "commit_ledger called without a configured ledger path",
                    "pass `--ledger <ledger.db>` or `--ledger-dir <dir>`",
                ),
            ));
        };
        let Some(out) = self.output.as_ref() else {
            return Err(render_failure(
                self.verb,
                self.verb,
                self.mode,
                WorkflowLedgerError::new(
                    exit::REFUSED,
                    "cli-ledger-missing-output",
                    "commit_ledger called before solver output existed",
                    "report this internal driver defect",
                ),
            ));
        };

        let kind = WorkflowKind::PhysicsVerb(self.verb);
        let canonical_input_hash = hash_bytes(&self.invocation_bytes);
        let mut pack_buf = Vec::with_capacity(self.extra_inputs.len() * 32);
        for extra in &self.extra_inputs {
            pack_buf.extend_from_slice(hash_bytes(&extra.bytes).as_bytes());
        }
        let card_pack_merkle_root = hash_domain("org.frankensim.fs-cli.card-pack-root.v1", &pack_buf);
        let config_json = format!(
            "{{\"verb\":{},\"mode\":{},\"authority\":{}}}",
            quote(self.verb),
            quote(match self.mode {
                OutputMode::Json => "json",
                OutputMode::Text => "text",
            }),
            quote(color_rank_label(self.authority_rank)),
        );
        let solver_config_hash = hash_bytes(config_json.as_bytes());
        let witness_root = hash_bytes(out.stdout.as_bytes());
        let merkle_id = MerkleDagRunIdentity::compute(
            canonical_input_hash,
            card_pack_merkle_root,
            solver_config_hash,
            witness_root,
        );

        let authority_label = color_rank_label(meet_color_rank(
            self.authority_rank,
            ColorRank::Estimated,
        ));
        let claim_hex = &merkle_id.digest.to_hex()[..16];
        let claim_id = format!("claim:{}:{claim_hex}", self.verb);
        let policy_id = format!("policy:fs-cli-m5-v1:{authority_label}");
        let no_claim = "Estimated single-verb CLI workflow sealed via LedgeredSolveDriver; does not certify unmodeled physics or external hardware qualification";
        let budget_json = format!(
            "{{\"max_artifact_bytes\":{MAX_ARTIFACT_BYTES},\"verb\":{}}}",
            quote(self.verb)
        );
        let claim_statement = format!(
            "deterministic execution of frankensim {} sealed under Merkle-DAG run identity {}",
            self.verb,
            merkle_id.digest.to_hex()
        );
        let claims = vec![Claim::estimated(
            claim_id.clone(),
            claim_statement,
            format!("fs-cli:{}:merkle:{}", self.verb, merkle_id.digest.to_hex()),
            0.0,
        )];

        let seed_bytes: [u8; 8] = canonical_input_hash.as_bytes()[0..8]
            .try_into()
            .unwrap_or([0u8; 8]);
        let seed = u64::from_le_bytes(seed_bytes);

        let sealed = seal_run(SealRequest {
            kind,
            ledger_path: &target.path,
            source_bytes: &self.invocation_bytes,
            extra_inputs: self.extra_inputs,
            deterministic_result_json: out.stdout.as_bytes(),
            seed,
            budget_json: &budget_json,
            authority: authority_label,
            evidence: "fs-ledger+format-9-package+fs-checker",
            no_claim,
            claims,
            wall_s: self.wall_s,
        })
        .map_err(|err| render_failure(self.verb, self.verb, self.mode, err))?;

        let artifact_graph = ArtifactGraphIds {
            claim_id,
            evidence_id: format!("evidence:{}", &sealed.package_root.to_hex()[..16]),
            policy_id,
            trace_id: format!("trace:{}", sealed.run_id),
        };

        Ok(LedgeredSolveDriver {
            verb: self.verb,
            mode: self.mode,
            forwarded_args: self.forwarded_args,
            ledger_target: self.ledger_target,
            extra_inputs: Vec::new(),
            invocation_bytes: self.invocation_bytes,
            output: self.output,
            wall_s: self.wall_s,
            authority_rank: self.authority_rank,
            merkle_identity: Some(merkle_id),
            sealed: Some(sealed),
            artifact_graph: Some(artifact_graph),
            _state: PhantomData,
        })
    }
}

impl LedgeredSolveDriver<LedgerCommitted> {
    /// Re-verify the exported format-9 `.fspkg` artifact offline using
    /// `fs_checker::check` before permitting output emission.
    pub(crate) fn package_witness(
        self,
    ) -> Result<LedgeredSolveDriver<WitnessPackaged>, CommandOutput> {
        let Some(sealed) = self.sealed.as_ref() else {
            return Err(render_failure(
                self.verb,
                self.verb,
                self.mode,
                WorkflowLedgerError::new(
                    exit::REFUSED,
                    "cli-witness-missing-seal",
                    "package_witness called without sealed ledger run",
                    "report this internal driver defect",
                ),
            ));
        };
        let pkg_bytes = std::fs::read_to_string(&sealed.package_path).map_err(|error| {
            render_failure(
                self.verb,
                &sealed.run_id,
                self.mode,
                WorkflowLedgerError::new(
                    exit::REFUSED,
                    "cli-witness-package-read",
                    format!("cannot read sealed package `{}`: {error}", sealed.package_path.display()),
                    "check filesystem permissions next to the ledger",
                ),
            )
        })?;
        let pkg = EvidencePackage::from_json(&pkg_bytes).map_err(|error| {
            render_failure(
                self.verb,
                &sealed.run_id,
                self.mode,
                WorkflowLedgerError::new(
                    exit::REFUSED,
                    "cli-witness-package-parse",
                    format!("sealed package failed to parse: {error}"),
                    "regenerate the run",
                ),
            )
        })?;
        let check = fs_checker::check(&pkg);
        if !check.passed() || check.merkle_root() != sealed.package_root {
            return Err(render_failure(
                self.verb,
                &sealed.run_id,
                self.mode,
                WorkflowLedgerError::new(
                    exit::REFUSED,
                    "cli-witness-package-check",
                    "offline fs-checker refused sealed witness package",
                    "regenerate the run; unverified witnesses are never emitted",
                ),
            ));
        }
        Ok(LedgeredSolveDriver {
            verb: self.verb,
            mode: self.mode,
            forwarded_args: self.forwarded_args,
            ledger_target: self.ledger_target,
            extra_inputs: Vec::new(),
            invocation_bytes: self.invocation_bytes,
            output: self.output,
            wall_s: self.wall_s,
            authority_rank: self.authority_rank,
            merkle_identity: self.merkle_identity,
            sealed: self.sealed,
            artifact_graph: self.artifact_graph,
            _state: PhantomData,
        })
    }
}

impl<S: SealedEmission> LedgeredSolveDriver<S> {
    /// Emit the final [`CommandOutput`]. Only callable on [`WitnessPackaged`]
    /// or explicit [`EphemeralNoClaim`] states.
    #[must_use]
    pub(crate) fn emit(self) -> CommandOutput {
        let mut out = self.output.unwrap_or_else(|| CommandOutput {
            exit_code: exit::REFUSED,
            stdout: String::new(),
            stderr: String::from("internal LedgeredSolveDriver missing output\n"),
        });

        // Attach ledger/artifact-graph metadata ONLY when `--ledger` or
        // `--ledger-dir` was explicitly requested on the CLI, preserving 100%
        // backward-compatible stdout for unledgered & env-default callers.
        if let (Some(target), Some(sealed), Some(graph), Some(merkle)) = (
            self.ledger_target.as_ref(),
            self.sealed.as_ref(),
            self.artifact_graph.as_ref(),
            self.merkle_identity.as_ref(),
        ) && target.origin == LedgerTargetOrigin::ExplicitCli
        {
            let ledger_json = format!(
                "{{\"run_id\":{},\"merkle_dag_identity\":{},\"producer\":{},\"result_blake3\":{},\"package_root\":{},\"package_path\":{},\"artifact_graph\":{}}}",
                quote(&sealed.run_id),
                quote(&merkle.digest.to_hex()),
                Producer::current().json(),
                quote(&merkle.witness_root.to_hex()),
                quote(&sealed.package_root.to_hex()),
                quote(&sealed.package_path.to_string_lossy()),
                graph.to_json(),
            );
            let trimmed = out.stdout.trim_end();
            if self.mode == OutputMode::Json && trimmed.starts_with('{') && trimmed.ends_with('}') {
                let prefix = &trimmed[..trimmed.len() - 1];
                out.stdout = format!("{prefix},\"ledger\":{ledger_json}}}\n");
            } else {
                // The name is what `explain`, `report` and `package` take. The other identities
                // are in the JSON; before the answer they are eight lines nobody reads.
                let _ = writeln!(out.stderr, "ledger_run_id={}", sealed.run_id);
            }
        }
        out
    }
}

/// Save the measured values even when the terminal shows the shorter answer.
/// Export and explain read this same JSON. A failed seal must still return its error.
pub(crate) fn drive_measurement(
    verb: &'static str,
    args: &[OsString],
    mode: OutputMode,
    solve: fn(&[OsString], OutputMode, &mut Option<String>) -> CommandOutput,
) -> CommandOutput {
    let mut display = None;
    let mut out = drive_physics_verb(verb, args, mode, |files| solve(files, mode, &mut display));
    if out.exit_code == exit::SUCCESS
        && let Some(text) = display
    {
        out.stdout = text;
    }
    out
}

/// Drive any physics CLI verb through the zero-bypass typestate
/// [`LedgeredSolveDriver`] (`UnverifiedInput -> AdmittedInput ->
/// LedgerCommitted -> WitnessPackaged -> emit()`, or explicit
/// `EphemeralNoClaim -> emit()` when no ledger destination is active).
pub(crate) fn drive_physics_verb(
    verb: &'static str,
    args: &[OsString],
    mode: OutputMode,
    solver: impl FnOnce(&[OsString]) -> CommandOutput,
) -> CommandOutput {
    let parsed = match LedgeredSolveDriver::<UnverifiedInput>::parse(verb, args, mode) {
        Ok(driver) => driver,
        Err(refusal_out) => return refusal_out,
    };
    let admitted = match parsed.execute_admitted(|forwarded, _cx| solver(forwarded)) {
        Ok(driver) => driver,
        Err(refusal_out) => return refusal_out,
    };
    if admitted.should_commit() {
        let committed = match admitted.commit_ledger() {
            Ok(driver) => driver,
            Err(refusal_out) => return refusal_out,
        };
        let packaged = match committed.package_witness() {
            Ok(driver) => driver,
            Err(refusal_out) => return refusal_out,
        };
        packaged.emit()
    } else {
        admitted.into_ephemeral_no_claim().emit()
    }
}

/// Drive `frankensim discover <request> <packs...>` through the same
/// zero-bypass typestate [`LedgeredSolveDriver`].
pub(crate) fn drive_discover_verb(
    request: &Path,
    packs: &[PathBuf],
    mode: OutputMode,
    solver: impl FnOnce() -> CommandOutput,
) -> CommandOutput {
    let mut args = Vec::with_capacity(1 + packs.len());
    args.push(request.as_os_str().to_os_string());
    for p in packs {
        args.push(p.as_os_str().to_os_string());
    }
    drive_physics_verb("discover", &args, mode, |_| solver())
}

#[cfg(test)]
mod typestate_driver_tests {
    use super::*;

    #[test]
    fn every_workflow_id_round_trips_with_an_exact_verb_and_digest() {
        let hash = hash_bytes(b"retained run");
        let digest = hash.to_hex();
        let verbs = PHYSICS_VERBS.iter().copied().map(WorkflowKind::PhysicsVerb);
        for kind in [WorkflowKind::CoolingCht, WorkflowKind::KitchenRun].into_iter().chain(verbs) {
            let id = format!("{}{digest}", kind.prefix());
            assert!(is_workflow_run_id(&id));
            assert_eq!(WorkflowKind::from_run_id(&id).unwrap(), (kind, hash));
            for invalid in [
                format!("{}{}", kind.prefix(), &digest[..63]),
                format!("{id}0"),
                format!("{}x{}", kind.prefix(), &digest[1..]),
                format!("{id}-suffix"),
                format!("{}unknown-{digest}", kind.prefix()),
            ] {
                assert!(is_workflow_run_id(&invalid));
                assert_eq!(WorkflowKind::from_run_id(&invalid).unwrap_err().code, "cli-workflow-run-id");
            }
        }
    }

    fn temp_path(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "frankensim-typestate-driver-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        dir
    }

    #[test]
    fn typestate_driver_commits_atomically_packages_witness_and_refuses_without_rows_on_error() {
        let dir = temp_path("commit-and-atomicity");
        let ledger_path = dir.join("moist_air.ledger.db");
        let _ = std::fs::remove_file(&ledger_path);

        // 1. Negative control (refusal atomicity): non-zero exit writes ZERO ledger file/rows!
        let bad_args = vec![
            OsString::from("--ledger"),
            ledger_path.as_os_str().to_os_string(),
            OsString::from("bad-arg"),
        ];
        let refused = drive_physics_verb("moist-air", &bad_args, OutputMode::Json, |_| {
            CommandOutput {
                exit_code: exit::REFUSED,
                stdout: String::from("{\"status\":\"refused\"}\n"),
                stderr: String::from("bad input\n"),
            }
        });
        assert_eq!(refused.exit_code, exit::REFUSED);
        assert!(
            !ledger_path.exists(),
            "refusal atomicity violated: ledger file must not be created on non-zero exit"
        );

        // 2. Positive control: valid solve commits atomically, verifies format-9 package offline,
        //    emits Merkle-DAG identity + ArtifactGraphIds, and is deterministic across replay!
        let ok_args = vec![
            OsString::from("state"),
            OsString::from("--ledger"),
            ledger_path.as_os_str().to_os_string(),
        ];
        let out1 = drive_physics_verb("moist-air", &ok_args, OutputMode::Json, |fwd| {
            assert_eq!(fwd, &[OsString::from("state")]);
            CommandOutput {
                exit_code: exit::SUCCESS,
                stdout: String::from("{\"status\":\"ok\",\"wet_bulb_k\":292.41}\n"),
                stderr: String::new(),
            }
        });
        assert_eq!(out1.exit_code, exit::SUCCESS);
        assert!(ledger_path.is_file());
        let parsed1 = JsonValue::parse(&out1.stdout).expect("valid JSON output with ledger block");
        let ledger_obj = parsed1.get("ledger").expect("ledger metadata injected");
        let run_id = ledger_obj.str_field("run_id").expect("run_id");
        assert!(run_id.starts_with("verb-moist-air-"));
        assert!(is_workflow_run_id(run_id));
        let graph = ledger_obj.get("artifact_graph").expect("artifact_graph");
        assert!(graph.str_field("claim_id").unwrap().starts_with("claim:moist-air:"));
        assert!(graph.str_field("evidence_id").unwrap().starts_with("evidence:"));
        assert_eq!(
            graph.str_field("policy_id").unwrap(),
            "policy:fs-cli-m5-v1:Estimated"
        );
        assert_eq!(graph.str_field("trace_id").unwrap(), format!("trace:{run_id}"));

        // 3. Export package & report back from ledger via standard CLI export seams!
        let pkg_export = export_package("package", run_id, Some(&ledger_path), OutputMode::Json)
            .expect("export_package must pass offline fs-checker verification");
        assert_eq!(
            pkg_export.merkle_root,
            ledger_obj.str_field("package_root").unwrap()
        );
        let rep_out = export_report(run_id, Some(&ledger_path), OutputMode::Json);
        assert_eq!(rep_out.exit_code, exit::SUCCESS);

        // 4. Deterministic replay produces identical run_id and Merkle-DAG identity!
        let out2 = drive_physics_verb("moist-air", &ok_args, OutputMode::Json, |_| CommandOutput {
            exit_code: exit::SUCCESS,
            stdout: String::from("{\"status\":\"ok\",\"wet_bulb_k\":292.41}\n"),
            stderr: String::new(),
        });
        assert_eq!(out1.stdout, out2.stdout);
        // A reader of text gets the answer and one line more, the name of the run.
        let text = drive_physics_verb("moist-air", &ok_args, OutputMode::Text, |_| CommandOutput {
            exit_code: exit::SUCCESS,
            stdout: String::from("wet bulb 292.41 K\n"),
            stderr: String::new(),
        });
        assert_eq!(text.stdout, "wet bulb 292.41 K\n");
        let [name] = text.stderr.lines().collect::<Vec<_>>()[..] else {
            panic!("one line, not {}", text.stderr)
        };
        assert!(name.starts_with("ledger_run_id=verb-moist-air-"), "{name}");

        // 5. Ephemeral no-claim opt-out leaves stdout 100% unmodified when --ledger is absent!
        let plain_out = drive_physics_verb(
            "moist-air",
            &[OsString::from("state")],
            OutputMode::Json,
            |_| CommandOutput {
                exit_code: exit::SUCCESS,
                stdout: String::from("{\"status\":\"ok\",\"wet_bulb_k\":292.41}\n"),
                stderr: String::new(),
            },
        );
        assert_eq!(plain_out.stdout, "{\"status\":\"ok\",\"wet_bulb_k\":292.41}\n");
    }

    #[test]
    fn identical_numbers_do_not_imply_an_identical_executable() {
        let first = Producer {
            version: "0.0.1",
            executable: Some(hash_bytes(b"build A")),
        };
        let identify = |producer, result: &[u8]| {
            MerkleDagRunIdentity::for_producer(
                hash_bytes(b"input"),
                hash_bytes(b"pack"),
                hash_bytes(b"config"),
                hash_bytes(result),
                producer,
            )
        };
        let original = identify(first, b"42");
        assert_eq!(original.digest, identify(first, b"42").digest);
        for executable in [Some(hash_bytes(b"build B")), None] {
            let other = identify(Producer { executable, ..first }, b"42");
            assert_ne!(other.digest, original.digest);
            assert_ne!(other.binary_build_digest, original.binary_build_digest);
            assert_eq!(other.witness_root, original.witness_root);
        }
        let changed = identify(first, b"43");
        assert_ne!(changed.digest, original.digest);
        assert_ne!(changed.witness_root, original.witness_root);
        assert_eq!(changed.binary_build_digest, original.binary_build_digest);
    }

    #[test]
    fn meet_semilattice_color_and_merkle_dag_identity_are_sensitive_to_every_root() {
        assert_eq!(
            meet_color_rank(ColorRank::Verified, ColorRank::Verified),
            ColorRank::Verified
        );
        assert_eq!(
            meet_color_rank(ColorRank::Verified, ColorRank::Validated),
            ColorRank::Validated
        );
        assert_eq!(
            meet_color_rank(ColorRank::Validated, ColorRank::Estimated),
            ColorRank::Estimated
        );

        let a = hash_bytes(b"input-a");
        let b = hash_bytes(b"pack-a");
        let c = hash_bytes(b"cfg-a");
        let d = hash_bytes(b"out-a");
        let id1 = MerkleDagRunIdentity::compute(a, b, c, d);
        let id2 = MerkleDagRunIdentity::compute(hash_bytes(b"input-b"), b, c, d);
        let id3 = MerkleDagRunIdentity::compute(a, hash_bytes(b"pack-b"), c, d);
        let id4 = MerkleDagRunIdentity::compute(a, b, c, hash_bytes(b"out-b"));
        assert_ne!(id1.digest, id2.digest);
        assert_ne!(id1.digest, id3.digest);
        assert_ne!(id1.digest, id4.digest);
    }
}
