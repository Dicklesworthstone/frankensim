//! Durable HELM / `fs-ledger` integration for purpose-typed calibration and
//! validation partition enforcement (bead `frankensim-extreal-program-f85xj.7.1`).
//!
//! Bridges `fs-vvreg::partition` (pure UTIL state machine and canonical binary
//! `PartitionReceiptRecord` wire codec) into `fs-ledger` (HELM SQLite WAL
//! persistence):
//! - Every admitted receipt (`DatasetAccess`, `Repartition`, `BlindRelease`,
//!   `ModelTaint`, `Validation`) is serialized with `PartitionReceiptRecord::encode`,
//!   stored under `PARTITION_RECEIPT_ARTIFACT_KIND` (`"vv-partition-receipt-v1"`),
//!   linked to a `FiveExplicits` op, and sealed via `seal_artifact_output` in
//!   one atomic `fs-ledger` transaction alongside the updated manifest.
//! - Every prohibited access, machine-minted/unsigned governance attempt,
//!   stale-generation reuse, or transitive calibration-taint intersection is
//!   recorded as an atomic refusal audit event (`"vv-partition-refusal-audit"`)
//!   BEFORE returning the typed refusal.
//! - Restart/crash recovery (`DurablePartitionStore::open_or_recover`) reloads
//!   the manifest and sealed transition artifacts from disk, verifies output
//!   seals and wire decoding, and replays through `PartitionLedger::replay`
//!   against the independently retained `history_identity()`, refusing missing
//!   tails, reordered records, or corrupted artifact bytes fail-closed.

#![forbid(unsafe_code)]

use core::fmt;
use std::fmt::Write as _;
use std::path::Path;

use fs_blake3::{ContentHash, hash_bytes, hash_domain};
use fs_ledger::{EdgeRole, EventRow, ExtensionTable, FiveExplicits, Ledger, OpOutcome};
use fs_vvreg::corpus::{ContextValue, CorpusRegistry, DatasetPartition};
use fs_vvreg::partition::{
    BlindReleaseReceipt, DatasetAccess, DatasetPurpose, ModelTaint,
    PARTITION_RECEIPT_ARTIFACT_KIND, PartitionLedger, PartitionReceiptRecord, PartitionRecordError,
    PartitionRefusal, RepartitionReceipt, TaintValidationReceipt,
};

use crate::json_read::JsonValue;
use crate::push_json_string;

const MANIFEST_EXTENSION_NAME: &str = "vv-partition-manifest-v1";
const MANIFEST_SCHEMA: &str = "frankensim.cli.vv-partition-manifest.v1";
const RECEIPT_OP_DOMAIN: &str = "org.frankensim.fs-cli.vv-partition-receipt-op.v1";
const REFUSAL_AUDIT_ARTIFACT_KIND: &str = "vv-partition-refusal-audit-v1";
const REFUSAL_OP_DOMAIN: &str = "org.frankensim.fs-cli.vv-partition-refusal-op.v1";

/// Independent human/reviewer authorization required for governed partition
/// transitions (repartitioning and Level-D blind-holdout releases).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartitionGovernanceAuth {
    /// Reviewer/owner identity (blank and machine-minted tokens are refused).
    pub authorized_by: String,
    /// Non-zero cryptographic approval signature/digest.
    pub authorization_digest: ContentHash,
    /// Explicit non-blank justification bound into the transition receipt.
    pub justification: String,
}

/// Fail-closed refusal for durable HELM partition governance.
#[derive(Debug, Clone, PartialEq)]
pub enum DurablePartitionError {
    /// Governance authorization was blank, unsigned, or machine-minted.
    UnauthorizedGovernance {
        /// Diagnostic detail.
        detail: String,
    },
    /// Underlying `fs-vvreg::partition` refusal (purpose mismatch, taint, replay, etc.).
    Partition(PartitionRefusal),
    /// Wire decode or canonicality error on a persisted receipt artifact.
    Wire(PartitionRecordError),
    /// Missing/unsealed artifact, corrupt manifest, or `fs-ledger` storage error.
    Ledger(String),
}

impl fmt::Display for DurablePartitionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnauthorizedGovernance { detail } => {
                write!(f, "partition governance authorization refused: {detail}")
            }
            Self::Partition(err) => write!(f, "partition policy refused: {err}"),
            Self::Wire(err) => write!(f, "partition receipt wire error: {err}"),
            Self::Ledger(msg) => write!(f, "durable partition ledger error: {msg}"),
        }
    }
}

impl std::error::Error for DurablePartitionError {}

impl From<PartitionRefusal> for DurablePartitionError {
    fn from(err: PartitionRefusal) -> Self {
        Self::Partition(err)
    }
}

impl From<PartitionRecordError> for DurablePartitionError {
    fn from(err: PartitionRecordError) -> Self {
        Self::Wire(err)
    }
}

/// Durable HELM-backed partition governance store (`f85xj.7.1`).
pub struct DurablePartitionStore<'a> {
    registry: &'a CorpusRegistry,
    ledger: Ledger,
    state: PartitionLedger,
    transition_artifacts: Vec<ContentHash>,
    receipt_count: usize,
    refusal_audit_count: usize,
    logical_t: i64,
}

fn quote(s: &str) -> String {
    let mut out = String::new();
    push_json_string(&mut out, s);
    out
}

fn is_zero_hash(h: ContentHash) -> bool {
    h.as_bytes().iter().all(|&b| b == 0)
}

fn validate_governance_auth(auth: &PartitionGovernanceAuth) -> Result<(), String> {
    let who = auth.authorized_by.trim();
    if who.is_empty() {
        return Err("authorized_by must be non-blank".into());
    }
    let lower = who.to_ascii_lowercase();
    if lower.starts_with("machine") || lower == "auto" || lower == "agent-self" {
        return Err(format!("machine-minted governance actor `{who}` refused"));
    }
    if is_zero_hash(auth.authorization_digest) {
        return Err("unsigned zero authorization_digest refused".into());
    }
    if auth.justification.trim().is_empty() {
        return Err("governance justification must be non-blank".into());
    }
    Ok(())
}

fn render_manifest_json(
    history_identity: ContentHash,
    transition_artifacts: &[ContentHash],
    receipt_count: usize,
    refusal_audit_count: usize,
    logical_t: i64,
) -> String {
    let mut out = String::with_capacity(256 + transition_artifacts.len() * 68);
    let _ = write!(
        out,
        "{{\"schema\":{},\"history_identity\":{},\"receipt_count\":{},\"refusal_audit_count\":{},\"logical_t\":{},\"transition_artifacts\":[",
        quote(MANIFEST_SCHEMA),
        quote(&history_identity.to_hex()),
        receipt_count,
        refusal_audit_count,
        logical_t,
    );
    for (idx, h) in transition_artifacts.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&quote(&h.to_hex()));
    }
    out.push_str("]}");
    out
}

struct ParsedManifest {
    history_identity: ContentHash,
    transition_artifacts: Vec<ContentHash>,
    receipt_count: usize,
    refusal_audit_count: usize,
    logical_t: i64,
}

fn json_nonneg_u64(v: &JsonValue) -> Option<u64> {
    let x = v.as_f64()?;
    if x.is_finite() && x >= 0.0 && x.fract() == 0.0 && x <= (1u64 << 53) as f64 {
        Some(x as u64)
    } else {
        None
    }
}

fn parse_manifest_json(raw: &str) -> Result<ParsedManifest, DurablePartitionError> {
    let root = JsonValue::parse(raw)
        .map_err(|e| DurablePartitionError::Ledger(format!("corrupt partition manifest: {e}")))?;
    let schema = root.str_field("schema").unwrap_or("");
    if schema != MANIFEST_SCHEMA {
        return Err(DurablePartitionError::Ledger(format!(
            "unexpected partition manifest schema `{schema}`"
        )));
    }
    let history_hex = root.str_field("history_identity").ok_or_else(|| {
        DurablePartitionError::Ledger("partition manifest missing history_identity".into())
    })?;
    let history_identity = ContentHash::from_hex(history_hex).ok_or_else(|| {
        DurablePartitionError::Ledger("partition manifest history_identity invalid hex".into())
    })?;
    let receipt_count = root
        .get("receipt_count")
        .and_then(json_nonneg_u64)
        .ok_or_else(|| {
            DurablePartitionError::Ledger("partition manifest missing receipt_count".into())
        })? as usize;
    let refusal_audit_count = root
        .get("refusal_audit_count")
        .and_then(json_nonneg_u64)
        .ok_or_else(|| {
            DurablePartitionError::Ledger("partition manifest missing refusal_audit_count".into())
        })? as usize;
    let logical_t = root
        .get("logical_t")
        .and_then(json_nonneg_u64)
        .ok_or_else(|| DurablePartitionError::Ledger("partition manifest missing logical_t".into()))?
        as i64;
    let arr = root
        .get("transition_artifacts")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| {
            DurablePartitionError::Ledger("partition manifest missing transition_artifacts".into())
        })?;
    let mut transition_artifacts = Vec::with_capacity(arr.len());
    for item in arr {
        let hex = item.as_str().ok_or_else(|| {
            DurablePartitionError::Ledger("transition_artifacts entry is not a string".into())
        })?;
        let hash = ContentHash::from_hex(hex).ok_or_else(|| {
            DurablePartitionError::Ledger(format!("invalid transition artifact hex `{hex}`"))
        })?;
        transition_artifacts.push(hash);
    }
    Ok(ParsedManifest {
        history_identity,
        transition_artifacts,
        receipt_count,
        refusal_audit_count,
        logical_t,
    })
}

impl<'a> DurablePartitionStore<'a> {
    /// Open or crash-recover a durable HELM partition ledger at `ledger_path`.
    ///
    /// On recovery from an existing ledger, every persisted transition artifact
    /// is read back from SQLite, checked for output-seal membership, decoded
    /// through `PartitionReceiptRecord::decode`, and replayed via
    /// `PartitionLedger::replay` against the retained `history_identity`.
    ///
    /// # Errors
    /// Fails closed on corrupt manifests, missing/unsealed artifacts, wire
    /// tampering, replay/history mismatches, or SQLite errors.
    pub fn open_or_recover(
        registry: &'a CorpusRegistry,
        ledger_path: &Path,
    ) -> Result<Self, DurablePartitionError> {
        if let Some(parent) = ledger_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| {
                DurablePartitionError::Ledger(format!(
                    "cannot create ledger directory {}: {e}",
                    parent.display()
                ))
            })?;
        }
        let path_str = ledger_path.to_str().ok_or_else(|| {
            DurablePartitionError::Ledger("ledger path is not valid UTF-8".into())
        })?;
        let ledger = Ledger::open(path_str)
            .map_err(|e| DurablePartitionError::Ledger(format!("cannot open ledger: {e}")))?;

        if let Some(raw_manifest) = ledger
            .get_extension(ExtensionTable::Evidence, MANIFEST_EXTENSION_NAME)
            .map_err(|e| DurablePartitionError::Ledger(format!("manifest read failed: {e}")))?
        {
            let parsed = parse_manifest_json(&raw_manifest)?;
            let mut transitions = Vec::with_capacity(parsed.transition_artifacts.len());
            for (idx, art_hash) in parsed.transition_artifacts.iter().enumerate() {
                if ledger
                    .artifact_output_seal(art_hash)
                    .map_err(|e| {
                        DurablePartitionError::Ledger(format!("seal check failed at {idx}: {e}"))
                    })?
                    .is_none()
                {
                    return Err(DurablePartitionError::Ledger(format!(
                        "transition artifact {idx} ({}) lacks an authenticated output seal",
                        art_hash.to_hex()
                    )));
                }
                let bytes = ledger
                    .get_artifact(art_hash)
                    .map_err(|e| {
                        DurablePartitionError::Ledger(format!("artifact read failed at {idx}: {e}"))
                    })?
                    .ok_or_else(|| {
                        DurablePartitionError::Ledger(format!(
                            "transition artifact {idx} ({}) missing from ledger",
                            art_hash.to_hex()
                        ))
                    })?;
                if hash_bytes(&bytes) != *art_hash {
                    return Err(DurablePartitionError::Ledger(format!(
                        "transition artifact {idx} ({}) digest mismatch (corrupted storage)",
                        art_hash.to_hex()
                    )));
                }
                let record = PartitionReceiptRecord::decode(&bytes)?;
                transitions.push(record);
            }
            let state =
                PartitionLedger::capture(registry).replay(&transitions, parsed.history_identity)?;
            return Ok(Self {
                registry,
                ledger,
                state,
                transition_artifacts: parsed.transition_artifacts,
                receipt_count: parsed.receipt_count,
                refusal_audit_count: parsed.refusal_audit_count,
                logical_t: parsed.logical_t,
            });
        }

        let state = PartitionLedger::capture(registry);
        let manifest_json = render_manifest_json(state.history_identity(), &[], 0, 0, 1);
        let init_payload = format!(
            "{{\"history_identity\":{}}}",
            quote(&state.history_identity().to_hex())
        );
        ledger
            .begin_write()
            .map_err(|e| DurablePartitionError::Ledger(format!("init begin failed: {e}")))?;
        let tx = (|| -> Result<(), DurablePartitionError> {
            ledger
                .put_extension(
                    ExtensionTable::Evidence,
                    MANIFEST_EXTENSION_NAME,
                    &manifest_json,
                )
                .map_err(|e| DurablePartitionError::Ledger(format!("init manifest failed: {e}")))?;
            ledger
                .append_event(&EventRow {
                    session: None,
                    t: 1,
                    kind: "vv-partition-initialized",
                    payload: Some(&init_payload),
                })
                .map_err(|e| DurablePartitionError::Ledger(format!("init event failed: {e}")))?;
            Ok(())
        })();
        match tx {
            Ok(()) => {
                if let Err(e) = ledger.commit() {
                    let _ = ledger.rollback();
                    return Err(DurablePartitionError::Ledger(format!(
                        "init commit failed: {e}"
                    )));
                }
            }
            Err(err) => {
                let _ = ledger.rollback();
                return Err(err);
            }
        }
        Ok(Self {
            registry,
            ledger,
            state,
            transition_artifacts: Vec::new(),
            receipt_count: 0,
            refusal_audit_count: 0,
            logical_t: 1,
        })
    }

    /// Current governed in-memory [`PartitionLedger`] state (synchronized with disk).
    #[must_use]
    pub const fn state(&self) -> &PartitionLedger {
        &self.state
    }

    /// Current retained `history_identity()` matching the persisted manifest.
    #[must_use]
    pub const fn history_identity(&self) -> ContentHash {
        self.state.history_identity()
    }

    /// Count of persisted sealed receipt records across all 5 families.
    #[must_use]
    pub const fn receipt_count(&self) -> usize {
        self.receipt_count
    }

    /// Count of durably logged refusal audit events.
    #[must_use]
    pub const fn refusal_audit_count(&self) -> usize {
        self.refusal_audit_count
    }

    /// Underlying `fs-ledger` handle for audit/integrity inspection.
    #[must_use]
    pub const fn ledger(&self) -> &Ledger {
        &self.ledger
    }

    /// Verify both referential hygiene (`ledger.lint()`) and full artifact
    /// digest integrity (`ledger.verify_artifact_integrity()`).
    ///
    /// # Errors
    /// Returns [`DurablePartitionError::Ledger`] if hygiene or integrity fails.
    pub fn verify_ledger_hygiene(&self) -> Result<(), DurablePartitionError> {
        let lint = self
            .ledger
            .lint()
            .map_err(|e| DurablePartitionError::Ledger(format!("ledger lint failed: {e}")))?;
        if !lint.is_clean() {
            return Err(DurablePartitionError::Ledger(format!(
                "ledger hygiene not clean: {lint:?}"
            )));
        }
        let integrity = self
            .ledger
            .verify_artifact_integrity()
            .map_err(|e| DurablePartitionError::Ledger(format!("integrity check failed: {e}")))?;
        if !integrity.is_clean() {
            return Err(DurablePartitionError::Ledger(format!(
                "ledger artifact integrity failed: {integrity:?}"
            )));
        }
        Ok(())
    }

    fn persist_receipt_tx(
        &mut self,
        record: &PartitionReceiptRecord,
        next_history: ContentHash,
        is_state_transition: bool,
        actor: &str,
    ) -> Result<ContentHash, DurablePartitionError> {
        let encoded = record.encode();
        let art_hash = hash_bytes(&encoded);
        let next_t = self.logical_t + 1;
        let next_receipt_count = self.receipt_count + 1;
        let mut next_transitions = self.transition_artifacts.clone();
        if is_state_transition {
            next_transitions.push(art_hash);
        }
        let manifest_json = render_manifest_json(
            next_history,
            &next_transitions,
            next_receipt_count,
            self.refusal_audit_count,
            next_t,
        );

        let op_preimage = format!(
            "{}|{}|{}|{}|{}",
            record.record_type(),
            record.semantic_identity().to_hex(),
            art_hash.to_hex(),
            next_t,
            actor,
        );
        let op_hash = hash_domain(RECEIPT_OP_DOMAIN, op_preimage.as_bytes());
        let seed_bytes = 7100_u64.to_le_bytes();
        let versions = format!(
            "{{\"driver\":\"cli.partition-ledger\",\"crate\":{}}}",
            quote(env!("CARGO_PKG_VERSION")),
        );
        let op_ir = format!(
            "{{\"driver\":\"cli.partition-ledger\",\"record_type\":{},\"actor\":{},\"semantic_identity\":{}}}",
            quote(record.record_type()),
            quote(actor),
            quote(&record.semantic_identity().to_hex()),
        );
        let event_payload = format!(
            "{{\"record_type\":{},\"artifact_hash\":{},\"semantic_identity\":{},\"actor\":{},\"history_identity\":{}}}",
            quote(record.record_type()),
            quote(&art_hash.to_hex()),
            quote(&record.semantic_identity().to_hex()),
            quote(actor),
            quote(&next_history.to_hex()),
        );

        self.ledger
            .begin_write()
            .map_err(|e| DurablePartitionError::Ledger(format!("begin failed: {e}")))?;
        let tx = (|| -> Result<(), DurablePartitionError> {
            let op_id = self
                .ledger
                .begin_op(
                    Some(op_hash.as_bytes()),
                    &op_ir,
                    &FiveExplicits {
                        seed: &seed_bytes,
                        versions: &versions,
                        budget: "{\"ram_gib\":1.0,\"cores\":1,\"wall_time_s\":10.0}",
                        capability: "{\"ops\":[\"vv-partition.persist\"]}",
                    },
                    next_t,
                )
                .map_err(|e| DurablePartitionError::Ledger(format!("begin_op failed: {e}")))?;
            let put = self
                .ledger
                .put_artifact(PARTITION_RECEIPT_ARTIFACT_KIND, &encoded, None)
                .map_err(|e| DurablePartitionError::Ledger(format!("put_artifact failed: {e}")))?;
            self.ledger
                .link(op_id, &put.hash, EdgeRole::Out)
                .map_err(|e| DurablePartitionError::Ledger(format!("link failed: {e}")))?;
            if self
                .ledger
                .artifact_output_seal(&put.hash)
                .map_err(|e| DurablePartitionError::Ledger(format!("seal check failed: {e}")))?
                .is_none()
            {
                self.ledger
                    .seal_artifact_output(&put.hash, op_id)
                    .map_err(|e| {
                        DurablePartitionError::Ledger(format!("seal_output failed: {e}"))
                    })?;
            }
            self.ledger
                .finish_op(op_id, OpOutcome::Ok, None, next_t)
                .map_err(|e| DurablePartitionError::Ledger(format!("finish_op failed: {e}")))?;
            self.ledger
                .put_extension(
                    ExtensionTable::Evidence,
                    MANIFEST_EXTENSION_NAME,
                    &manifest_json,
                )
                .map_err(|e| {
                    DurablePartitionError::Ledger(format!("manifest update failed: {e}"))
                })?;
            self.ledger
                .append_event(&EventRow {
                    session: None,
                    t: next_t,
                    kind: "vv-partition-receipt",
                    payload: Some(&event_payload),
                })
                .map_err(|e| DurablePartitionError::Ledger(format!("append_event failed: {e}")))?;
            Ok(())
        })();
        match tx {
            Ok(()) => {
                if let Err(e) = self.ledger.commit() {
                    let _ = self.ledger.rollback();
                    return Err(DurablePartitionError::Ledger(format!("commit failed: {e}")));
                }
            }
            Err(err) => {
                let _ = self.ledger.rollback();
                return Err(err);
            }
        }
        self.transition_artifacts = next_transitions;
        self.receipt_count = next_receipt_count;
        self.logical_t = next_t;
        Ok(art_hash)
    }

    fn record_refusal_audit(
        &mut self,
        action: &str,
        actor: &str,
        detail: &str,
    ) -> Result<(), DurablePartitionError> {
        let next_t = self.logical_t + 1;
        let next_refusals = self.refusal_audit_count + 1;
        let audit_json = format!(
            "{{\"action\":{},\"actor\":{},\"detail\":{},\"logical_t\":{},\"history_identity\":{}}}",
            quote(action),
            quote(actor),
            quote(detail),
            next_t,
            quote(&self.state.history_identity().to_hex()),
        );
        let op_hash = hash_domain(REFUSAL_OP_DOMAIN, audit_json.as_bytes());
        let manifest_json = render_manifest_json(
            self.state.history_identity(),
            &self.transition_artifacts,
            self.receipt_count,
            next_refusals,
            next_t,
        );
        let seed_bytes = 7101_u64.to_le_bytes();
        let versions = format!(
            "{{\"driver\":\"cli.partition-ledger\",\"crate\":{}}}",
            quote(env!("CARGO_PKG_VERSION")),
        );
        let op_ir = format!(
            "{{\"driver\":\"cli.partition-ledger\",\"refusal_action\":{},\"actor\":{}}}",
            quote(action),
            quote(actor),
        );

        self.ledger
            .begin_write()
            .map_err(|e| DurablePartitionError::Ledger(format!("audit begin failed: {e}")))?;
        let tx = (|| -> Result<(), DurablePartitionError> {
            let op_id = self
                .ledger
                .begin_op(
                    Some(op_hash.as_bytes()),
                    &op_ir,
                    &FiveExplicits {
                        seed: &seed_bytes,
                        versions: &versions,
                        budget: "{\"ram_gib\":1.0,\"cores\":1,\"wall_time_s\":10.0}",
                        capability: "{\"ops\":[\"vv-partition.refusal-audit\"]}",
                    },
                    next_t,
                )
                .map_err(|e| {
                    DurablePartitionError::Ledger(format!("audit begin_op failed: {e}"))
                })?;
            let put = self
                .ledger
                .put_artifact(REFUSAL_AUDIT_ARTIFACT_KIND, audit_json.as_bytes(), None)
                .map_err(|e| {
                    DurablePartitionError::Ledger(format!("audit put_artifact failed: {e}"))
                })?;
            self.ledger
                .link(op_id, &put.hash, EdgeRole::Out)
                .map_err(|e| DurablePartitionError::Ledger(format!("audit link failed: {e}")))?;
            if self
                .ledger
                .artifact_output_seal(&put.hash)
                .map_err(|e| DurablePartitionError::Ledger(format!("audit seal check failed: {e}")))?
                .is_none()
            {
                self.ledger
                    .seal_artifact_output(&put.hash, op_id)
                    .map_err(|e| {
                        DurablePartitionError::Ledger(format!("audit seal_output failed: {e}"))
                    })?;
            }
            self.ledger
                .finish_op(op_id, OpOutcome::Error, Some(&audit_json), next_t)
                .map_err(|e| {
                    DurablePartitionError::Ledger(format!("audit finish_op failed: {e}"))
                })?;
            self.ledger
                .put_extension(
                    ExtensionTable::Evidence,
                    MANIFEST_EXTENSION_NAME,
                    &manifest_json,
                )
                .map_err(|e| {
                    DurablePartitionError::Ledger(format!("audit manifest update failed: {e}"))
                })?;
            self.ledger
                .append_event(&EventRow {
                    session: None,
                    t: next_t,
                    kind: "vv-partition-refusal-audit",
                    payload: Some(&audit_json),
                })
                .map_err(|e| DurablePartitionError::Ledger(format!("audit event failed: {e}")))?;
            Ok(())
        })();
        match tx {
            Ok(()) => {
                if let Err(e) = self.ledger.commit() {
                    let _ = self.ledger.rollback();
                    return Err(DurablePartitionError::Ledger(format!(
                        "audit commit failed: {e}"
                    )));
                }
            }
            Err(err) => {
                let _ = self.ledger.rollback();
                return Err(err);
            }
        }
        self.refusal_audit_count = next_refusals;
        self.logical_t = next_t;
        Ok(())
    }

    /// Purpose-checked dataset access with durable receipt or refusal audit logging.
    ///
    /// # Errors
    /// Records an atomic refusal audit event and returns the typed refusal if
    /// the dataset purpose, partition, or blind release check fails.
    pub fn query_dataset(
        &mut self,
        dataset_id: &str,
        purpose: DatasetPurpose,
        context: &[ContextValue],
        actor: &str,
    ) -> Result<DatasetAccess<'a>, DurablePartitionError> {
        match self.registry.query(&self.state, dataset_id, purpose, context) {
            Ok(access) => {
                let rec = PartitionReceiptRecord::DatasetAccess(access.receipt().clone());
                self.persist_receipt_tx(&rec, self.state.history_identity(), false, actor)?;
                Ok(access)
            }
            Err(refusal) => {
                self.record_refusal_audit("query-dataset", actor, &refusal.to_string())?;
                Err(DurablePartitionError::Partition(refusal))
            }
        }
    }

    /// Authorized versioned repartition persisted atomically with crash-safe replay.
    ///
    /// # Errors
    /// Refuses blank/machine-minted/unsigned authorizations or invalid partition
    /// transitions after recording a durable refusal audit event.
    pub fn repartition(
        &mut self,
        dataset_id: &str,
        to: DatasetPartition,
        auth: &PartitionGovernanceAuth,
    ) -> Result<RepartitionReceipt, DurablePartitionError> {
        if let Err(detail) = validate_governance_auth(auth) {
            self.record_refusal_audit("repartition", &auth.authorized_by, &detail)?;
            return Err(DurablePartitionError::UnauthorizedGovernance { detail });
        }
        let mut candidate = self.state.clone();
        let receipt = match candidate.repartition(dataset_id, to, auth.justification.clone()) {
            Ok(r) => r,
            Err(refusal) => {
                self.record_refusal_audit("repartition", &auth.authorized_by, &refusal.to_string())?;
                return Err(DurablePartitionError::Partition(refusal));
            }
        };
        let rec = PartitionReceiptRecord::Repartition(receipt.clone());
        self.persist_receipt_tx(&rec, candidate.history_identity(), true, &auth.authorized_by)?;
        self.state = candidate;
        Ok(receipt)
    }

    /// Authorized Level-D blind-holdout release persisted atomically for replay.
    ///
    /// # Errors
    /// Refuses unauthorized governance actors or invalid blind release transitions
    /// after recording a durable refusal audit event.
    pub fn release_blind(
        &mut self,
        dataset_id: &str,
        preregistration: ContentHash,
        blind_manifest: ContentHash,
        auth: &PartitionGovernanceAuth,
    ) -> Result<BlindReleaseReceipt, DurablePartitionError> {
        if let Err(detail) = validate_governance_auth(auth) {
            self.record_refusal_audit("release-blind", &auth.authorized_by, &detail)?;
            return Err(DurablePartitionError::UnauthorizedGovernance { detail });
        }
        let before = self.state.history_identity();
        let mut candidate = self.state.clone();
        let receipt = match candidate.release_blind(
            dataset_id,
            preregistration,
            blind_manifest,
            auth.justification.clone(),
        ) {
            Ok(r) => r,
            Err(refusal) => {
                self.record_refusal_audit(
                    "release-blind",
                    &auth.authorized_by,
                    &refusal.to_string(),
                )?;
                return Err(DurablePartitionError::Partition(refusal));
            }
        };
        let changed = candidate.history_identity() != before;
        let rec = PartitionReceiptRecord::BlindRelease(receipt.clone());
        self.persist_receipt_tx(
            &rec,
            candidate.history_identity(),
            changed,
            &auth.authorized_by,
        )?;
        self.state = candidate;
        Ok(receipt)
    }

    /// Register a model artifact's transitive calibration-taint closure durably.
    ///
    /// # Errors
    /// Records a durable refusal audit event if any direct access is stale or invalid.
    pub fn register_model(
        &mut self,
        artifact: ContentHash,
        direct: &[&DatasetAccess<'_>],
        parents: &[&ModelTaint],
        actor: &str,
    ) -> Result<ModelTaint, DurablePartitionError> {
        match self.state.register_model(artifact, direct, parents) {
            Ok(taint) => {
                let rec = PartitionReceiptRecord::ModelTaint(taint.clone());
                self.persist_receipt_tx(&rec, self.state.history_identity(), false, actor)?;
                Ok(taint)
            }
            Err(refusal) => {
                self.record_refusal_audit("register-model", actor, &refusal.to_string())?;
                Err(DurablePartitionError::Partition(refusal))
            }
        }
    }

    /// Validate a model against held-out accesses, refusing direct or transitive
    /// calibration taint leakage and recording a durable audit event on refusal.
    ///
    /// # Errors
    /// Returns [`DurablePartitionError::Partition`] after recording a durable refusal
    /// audit event whenever taint intersection, stale access, or wrong purpose occurs.
    pub fn validate_model(
        &mut self,
        model: &ModelTaint,
        evaluation: &[&DatasetAccess<'_>],
        actor: &str,
    ) -> Result<TaintValidationReceipt, DurablePartitionError> {
        match self.state.validate_model(model, evaluation) {
            Ok(receipt) => {
                let rec = PartitionReceiptRecord::Validation(receipt.clone());
                self.persist_receipt_tx(&rec, self.state.history_identity(), false, actor)?;
                Ok(receipt)
            }
            Err(refusal) => {
                self.record_refusal_audit("validate-model", actor, &refusal.to_string())?;
                Err(DurablePartitionError::Partition(refusal))
            }
        }
    }
}
