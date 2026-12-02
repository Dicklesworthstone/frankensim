//! Retained Level-C published-experiment validation receipts and known-red
//! comparison registry (bead `frankensim-rc-1109-root-3gc12.14.3`).
//!
//! Persists executed Level-C validation receipts
//! (`data/vv-corpus/level-c/receipts-v1.jsonl`) and the workspace known-red
//! comparison list (`data/vv-corpus/level-c/known-red-comparisons.json`) inside
//! `fs-vvreg` so capability-maturity checks (`xtask check-maturity`) and
//! downstream consumers can query retained validation evidence fail-closed.
//!
//! Every admitted receipt must:
//! - carry schema `frankensim.level-c-validation-receipt.v1`;
//! - name a `dataset_id` registered in [`crate::corpus::corpus`] at
//!   [`crate::corpus::EvidenceLevel::PublishedExperiment`];
//! - carry a refinement ladder of at least two rungs with finite residuals and
//!   errors, a non-empty `machine_fingerprint` with a 64-hex `binary_sha256`,
//!   and a 64-hex `plan_or_run_hash`;
//! - satisfy its declared acceptance envelope on recomputation (tampering with
//!   `verdict` or `observed_max_rel` refuses admission).

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::LazyLock;

use crate::corpus::{EvidenceLevel, corpus};

/// Repository-relative path to the committed Level-C validation receipt ledger.
pub const LEVEL_C_RECEIPTS_LOCATOR: &str = "data/vv-corpus/level-c/receipts-v1.jsonl";
/// Repository-relative path to the committed known-red comparison registry.
pub const KNOWN_RED_LOCATOR: &str = "data/vv-corpus/level-c/known-red-comparisons.json";
/// Expected schema identifier on every Level-C validation receipt row.
pub const LEVEL_C_RECEIPT_SCHEMA: &str = "frankensim.level-c-validation-receipt.v1";
/// Expected schema identifier on the known-red comparison registry.
pub const KNOWN_RED_SCHEMA: &str = "frankensim.known-red-comparisons.v1";

const COMMITTED_RECEIPTS: &str = include_str!("../../../data/vv-corpus/level-c/receipts-v1.jsonl");
const COMMITTED_KNOWN_RED: &str =
    include_str!("../../../data/vv-corpus/level-c/known-red-comparisons.json");

/// Fail-closed parse or validation error for Level-C receipts or known-red rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LevelCReceiptError {
    /// 1-based line number (0 for whole-file errors).
    pub line: usize,
    /// Human-readable refusal message.
    pub detail: String,
}

impl fmt::Display for LevelCReceiptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.line == 0 {
            write!(f, "level-c receipt error: {}", self.detail)
        } else {
            write!(f, "level-c receipt line {}: {}", self.line, self.detail)
        }
    }
}

impl std::error::Error for LevelCReceiptError {}

fn err(line: usize, detail: impl Into<String>) -> LevelCReceiptError {
    LevelCReceiptError {
        line,
        detail: detail.into(),
    }
}

/// One refinement rung recorded inside a Level-C validation receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct LevelCRung {
    /// Zero-based refinement rung ordinal.
    pub rung: usize,
    /// Mesh or time-step resolution descriptor.
    pub resolution: String,
    /// Maximum relative deviation against measured points on this rung.
    pub max_rel_err: f64,
    /// Energy/conservation balance residual on this rung (0.0 for modal eigenproblems).
    pub energy_balance_residual: f64,
    /// Measured wall-clock duration in seconds.
    pub wall_s: f64,
}

/// Acceptance envelope derived from experimental uncertainty and digitization error.
#[derive(Debug, Clone, PartialEq)]
pub struct LevelCAcceptanceEnvelope {
    /// Written derivation basis (citing paper table / instrument uncertainty / digitization).
    pub basis: String,
    /// Tightest allowed relative error across points in the regime.
    pub min_allowed_rel: f64,
    /// Widest allowed relative error across points in the regime.
    pub max_allowed_rel: f64,
    /// Observed maximum relative deviation on the finest rung.
    pub observed_max_rel: f64,
}

/// Machine and binary provenance fingerprint recorded at execution time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineFingerprint {
    /// Operating system name (e.g. `Darwin`, `Linux`).
    pub system: String,
    /// Target architecture (e.g. `arm64`, `x86_64`).
    pub machine: String,
    /// SHA-256 hex digest of the executed solver binary or test executable.
    pub binary_sha256: String,
}

/// One validated Level-C published-experiment comparison receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct LevelCReceipt {
    /// Seeded `fs-vvreg::corpus` dataset id at `EvidenceLevel::PublishedExperiment`.
    pub dataset_id: String,
    /// Product capability id in `capability-maturity.json` backed by this receipt.
    pub capability_id: String,
    /// Compared physical metric (e.g. `average-nusselt-number`).
    pub metric: String,
    /// Declared operating regime covered by the validation points.
    pub regime: String,
    /// Asserted verdict (`"pass"` or `"fail"`).
    pub verdict: String,
    /// Derived acceptance envelope and observed finest-rung deviation.
    pub acceptance_envelope: LevelCAcceptanceEnvelope,
    /// Quantified model-form discrepancy statement.
    pub model_form_discrepancy: String,
    /// Ordered refinement ladder (at least 2 rungs).
    pub ladder: Vec<LevelCRung>,
    /// Relative drift between the two finest ladder rungs.
    pub grid_convergence_rel: f64,
    /// 64-hex content hash of the executed plan or finest-rung result payload.
    pub plan_or_run_hash: String,
    /// Repository-relative lane script or test locator that produced this receipt.
    pub lane_script: String,
    /// Execution host and binary fingerprint.
    pub machine_fingerprint: MachineFingerprint,
}

/// Collection of validated Level-C receipts keyed by `dataset_id`.
#[derive(Debug, Clone, PartialEq)]
pub struct LevelCReceiptStore {
    receipts: BTreeMap<String, LevelCReceipt>,
}

impl LevelCReceiptStore {
    /// Look up the retained receipt for a Level-C dataset id.
    #[must_use]
    pub fn get(&self, dataset_id: &str) -> Option<&LevelCReceipt> {
        self.receipts.get(dataset_id)
    }

    /// Return a passing receipt suitable for L4 promotion gating, or `None` if
    /// missing or non-passing.
    #[must_use]
    pub fn passing_for_dataset(&self, dataset_id: &str) -> Option<&LevelCReceipt> {
        self.receipts
            .get(dataset_id)
            .filter(|r| r.verdict == "pass" && r.ladder.len() >= 2)
    }

    /// Return all passing receipts that support a given capability id.
    #[must_use]
    pub fn passing_for_capability(&self, capability_id: &str) -> Vec<&LevelCReceipt> {
        self.receipts
            .values()
            .filter(|r| {
                r.capability_id == capability_id && r.verdict == "pass" && r.ladder.len() >= 2
            })
            .collect()
    }

    /// Iterate over all retained receipts in deterministic dataset-id order.
    pub fn iter(&self) -> impl Iterator<Item = &LevelCReceipt> {
        self.receipts.values()
    }

    /// Number of retained receipts.
    #[must_use]
    pub fn len(&self) -> usize {
        self.receipts.len()
    }

    /// Whether the receipt store is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.receipts.is_empty()
    }
}

/// One explicit known-red or diagnostic-tracked non-asserted comparison entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KnownRedEntry {
    /// Unique stable entry identifier.
    pub id: String,
    /// Repository-relative path of the file containing the comparison or dataset.
    pub file: String,
    /// Test symbol, dataset id, or capability name.
    pub symbol: String,
    /// Optional `fs-vvreg::corpus` dataset id.
    pub dataset_id: Option<String>,
    /// Status tag (`known-red-model-gap`, `known-red-coarse-lattice`, `diagnostic-tracked`).
    pub status: String,
    /// Named accountable owner.
    pub owner: String,
    /// Tracking bead identifier.
    pub bead: String,
    /// Concise physical or numerical explanation.
    pub reason: String,
}

/// Validated registry of known-red and tracked diagnostic comparisons.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KnownRedRegistry {
    entries: BTreeMap<String, KnownRedEntry>,
}

impl KnownRedRegistry {
    /// Look up an entry by stable id.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&KnownRedEntry> {
        self.entries.get(id)
    }

    /// Iterate over all known-red entries in deterministic id order.
    pub fn iter(&self) -> impl Iterator<Item = &KnownRedEntry> {
        self.entries.values()
    }

    /// Number of entries in the known-red registry.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the known-red registry is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

static SEEDED_RECEIPTS: LazyLock<LevelCReceiptStore> = LazyLock::new(|| {
    parse_level_c_receipts(COMMITTED_RECEIPTS).unwrap_or_else(|e| {
        panic!("committed {LEVEL_C_RECEIPTS_LOCATOR} failed fail-closed validation: {e}")
    })
});

static SEEDED_KNOWN_RED: LazyLock<KnownRedRegistry> = LazyLock::new(|| {
    parse_known_red_comparisons(COMMITTED_KNOWN_RED).unwrap_or_else(|e| {
        panic!("committed {KNOWN_RED_LOCATOR} failed fail-closed validation: {e}")
    })
});

/// Committed, fail-closed validated Level-C validation receipt store.
#[must_use]
pub fn level_c_receipts() -> &'static LevelCReceiptStore {
    &SEEDED_RECEIPTS
}

/// Query the seeded receipt store for a passing L4-eligible receipt by dataset id.
#[must_use]
pub fn query_l4_receipt(dataset_id: &str) -> Option<&'static LevelCReceipt> {
    level_c_receipts().passing_for_dataset(dataset_id)
}

/// Committed, fail-closed validated known-red comparison registry.
#[must_use]
pub fn known_red_comparisons() -> &'static KnownRedRegistry {
    &SEEDED_KNOWN_RED
}

fn is_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn req_str<'a>(
    obj: &'a BTreeMap<String, JsonVal>,
    key: &str,
    line: usize,
) -> Result<&'a str, LevelCReceiptError> {
    let val = obj
        .get(key)
        .and_then(JsonVal::as_str)
        .ok_or_else(|| err(line, format!("missing string field `{key}`")))?;
    if val.trim().is_empty() {
        return Err(err(line, format!("field `{key}` must be non-empty")));
    }
    Ok(val)
}

fn req_f64(
    obj: &BTreeMap<String, JsonVal>,
    key: &str,
    line: usize,
) -> Result<f64, LevelCReceiptError> {
    let v = obj
        .get(key)
        .and_then(JsonVal::as_f64)
        .ok_or_else(|| err(line, format!("missing finite number `{key}`")))?;
    if !v.is_finite() {
        return Err(err(line, format!("field `{key}` must be finite")));
    }
    Ok(v)
}

/// Parse and fail-closed validate a JSONL Level-C validation receipt file.
///
/// Every row is cross-checked against [`crate::corpus::corpus`] to ensure its
/// `dataset_id` is a registered Level-C (`PublishedExperiment`) record and its
/// declared verdict agrees with its acceptance envelope and finest ladder rung.
///
/// # Errors
/// Returns [`LevelCReceiptError`] on malformed JSON, wrong schema, duplicate
/// dataset ids, unknown or non-Level-C dataset ids, missing ladder rungs,
/// invalid hex digests, or envelope/verdict mismatch.
pub fn parse_level_c_receipts(source: &str) -> Result<LevelCReceiptStore, LevelCReceiptError> {
    let reg = corpus();
    let mut receipts = BTreeMap::new();
    for (idx, raw) in source.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let receipt = parse_receipt_row(line_no, trimmed, reg)?;
        if receipts.contains_key(&receipt.dataset_id) {
            return Err(err(
                line_no,
                format!("duplicate receipt for dataset `{}`", receipt.dataset_id),
            ));
        }
        receipts.insert(receipt.dataset_id.clone(), receipt);
    }
    Ok(LevelCReceiptStore { receipts })
}

fn parse_receipt_row(
    line_no: usize,
    trimmed: &str,
    reg: &crate::corpus::CorpusRegistry,
) -> Result<LevelCReceipt, LevelCReceiptError> {
    let val = parse_json(trimmed).map_err(|m| err(line_no, format!("invalid JSON: {m}")))?;
    let obj = val
        .as_object()
        .ok_or_else(|| err(line_no, "receipt row must be a JSON object"))?;
    let schema = req_str(obj, "schema", line_no)?;
    if schema != LEVEL_C_RECEIPT_SCHEMA {
        return Err(err(
            line_no,
            format!("unexpected schema `{schema}`, expected `{LEVEL_C_RECEIPT_SCHEMA}`"),
        ));
    }
    let dataset_id = req_str(obj, "dataset_id", line_no)?.to_string();
    let Some(ds) = reg.dataset(&dataset_id) else {
        return Err(err(
            line_no,
            format!("dataset `{dataset_id}` is not registered in fs-vvreg::corpus"),
        ));
    };
    if ds.evidence_level() != EvidenceLevel::PublishedExperiment {
        return Err(err(
            line_no,
            format!(
                "dataset `{dataset_id}` has level {:?}, expected PublishedExperiment (Level-C)",
                ds.evidence_level()
            ),
        ));
    }
    let verdict = req_str(obj, "verdict", line_no)?.to_string();
    if verdict != "pass" && verdict != "fail" {
        return Err(err(
            line_no,
            format!("verdict must be `pass` or `fail`, got `{verdict}`"),
        ));
    }
    let plan_or_run_hash = req_str(obj, "plan_or_run_hash", line_no)?.to_string();
    if !is_hex64(&plan_or_run_hash) {
        return Err(err(
            line_no,
            "plan_or_run_hash must be a 64-character lowercase hex digest",
        ));
    }
    let grid_convergence_rel = req_f64(obj, "grid_convergence_rel", line_no)?;
    if grid_convergence_rel < 0.0 {
        return Err(err(line_no, "grid_convergence_rel must be non-negative"));
    }
    let env = parse_envelope(obj, line_no)?;
    let machine_fingerprint = parse_fingerprint(obj, line_no)?;
    let ladder = parse_ladder(obj, line_no)?;
    verify_verdict_against_envelope(obj, &verdict, &env, &ladder, line_no)?;
    Ok(LevelCReceipt {
        dataset_id,
        capability_id: req_str(obj, "capability_id", line_no)?.to_string(),
        metric: req_str(obj, "metric", line_no)?.to_string(),
        regime: req_str(obj, "regime", line_no)?.to_string(),
        verdict,
        acceptance_envelope: env,
        model_form_discrepancy: req_str(obj, "model_form_discrepancy", line_no)?.to_string(),
        ladder,
        grid_convergence_rel,
        plan_or_run_hash,
        lane_script: req_str(obj, "lane_script", line_no)?.to_string(),
        machine_fingerprint,
    })
}

fn parse_envelope(
    obj: &BTreeMap<String, JsonVal>,
    line_no: usize,
) -> Result<LevelCAcceptanceEnvelope, LevelCReceiptError> {
    let env_obj = obj
        .get("acceptance_envelope")
        .and_then(JsonVal::as_object)
        .ok_or_else(|| err(line_no, "missing object `acceptance_envelope`"))?;
    let env = LevelCAcceptanceEnvelope {
        basis: req_str(env_obj, "basis", line_no)?.to_string(),
        min_allowed_rel: req_f64(env_obj, "min_allowed_rel", line_no)?,
        max_allowed_rel: req_f64(env_obj, "max_allowed_rel", line_no)?,
        observed_max_rel: req_f64(env_obj, "observed_max_rel", line_no)?,
    };
    if env.min_allowed_rel <= 0.0
        || env.max_allowed_rel < env.min_allowed_rel
        || env.observed_max_rel < 0.0
    {
        return Err(err(line_no, "invalid acceptance_envelope bounds"));
    }
    Ok(env)
}

fn parse_fingerprint(
    obj: &BTreeMap<String, JsonVal>,
    line_no: usize,
) -> Result<MachineFingerprint, LevelCReceiptError> {
    let fp_obj = obj
        .get("machine_fingerprint")
        .and_then(JsonVal::as_object)
        .ok_or_else(|| err(line_no, "missing object `machine_fingerprint`"))?;
    let binary_sha256 = req_str(fp_obj, "binary_sha256", line_no)?.to_string();
    if !is_hex64(&binary_sha256) {
        return Err(err(
            line_no,
            "machine_fingerprint.binary_sha256 must be a 64-character lowercase hex digest",
        ));
    }
    Ok(MachineFingerprint {
        system: req_str(fp_obj, "system", line_no)?.to_string(),
        machine: req_str(fp_obj, "machine", line_no)?.to_string(),
        binary_sha256,
    })
}

fn parse_ladder(
    obj: &BTreeMap<String, JsonVal>,
    line_no: usize,
) -> Result<Vec<LevelCRung>, LevelCReceiptError> {
    let ladder_arr = obj
        .get("ladder")
        .and_then(JsonVal::as_array)
        .ok_or_else(|| err(line_no, "missing array `ladder`"))?;
    if ladder_arr.len() < 2 {
        return Err(err(
            line_no,
            "ladder must contain at least 2 refinement rungs",
        ));
    }
    let mut ladder = Vec::with_capacity(ladder_arr.len());
    for (i, item) in ladder_arr.iter().enumerate() {
        let r_obj = item
            .as_object()
            .ok_or_else(|| err(line_no, format!("ladder[{i}] must be an object")))?;
        let rung_num = req_f64(r_obj, "rung", line_no)?;
        if (rung_num - i as f64).abs() > 1e-12 {
            return Err(err(
                line_no,
                format!("ladder[{i}].rung must be contiguous 0-based index {i}"),
            ));
        }
        let max_rel_err = req_f64(r_obj, "max_rel_err", line_no)?;
        let energy_balance_residual = req_f64(r_obj, "energy_balance_residual", line_no)?;
        let wall_s = req_f64(r_obj, "wall_s", line_no)?;
        if max_rel_err < 0.0 || energy_balance_residual < 0.0 || wall_s < 0.0 {
            return Err(err(
                line_no,
                format!("ladder[{i}] has negative error, residual, or wall_s"),
            ));
        }
        ladder.push(LevelCRung {
            rung: i,
            resolution: req_str(r_obj, "resolution", line_no)?.to_string(),
            max_rel_err,
            energy_balance_residual,
            wall_s,
        });
    }
    Ok(ladder)
}

fn verify_verdict_against_envelope(
    obj: &BTreeMap<String, JsonVal>,
    verdict: &str,
    env: &LevelCAcceptanceEnvelope,
    ladder: &[LevelCRung],
    line_no: usize,
) -> Result<(), LevelCReceiptError> {
    let finest = ladder.last().expect("ladder len >= 2");
    if (finest.max_rel_err - env.observed_max_rel).abs() > 1e-6 {
        return Err(err(
            line_no,
            format!(
                "finest ladder max_rel_err {} disagrees with acceptance_envelope.observed_max_rel {}",
                finest.max_rel_err, env.observed_max_rel
            ),
        ));
    }
    if verdict == "pass" && env.observed_max_rel > env.max_allowed_rel {
        return Err(err(
            line_no,
            format!(
                "verdict is `pass` but observed_max_rel {} exceeds max_allowed_rel {}",
                env.observed_max_rel, env.max_allowed_rel
            ),
        ));
    }
    if let Some(points) = obj.get("points").and_then(JsonVal::as_array) {
        for (pi, pt) in points.iter().enumerate() {
            let p_obj = pt
                .as_object()
                .ok_or_else(|| err(line_no, format!("points[{pi}] must be an object")))?;
            if let (Some(rel), Some(allowed)) = (
                p_obj.get("rel_err").and_then(JsonVal::as_f64),
                p_obj.get("envelope_rel").and_then(JsonVal::as_f64),
            ) && verdict == "pass"
                && rel > allowed
            {
                return Err(err(
                    line_no,
                    format!(
                        "verdict is `pass` but points[{pi}] rel_err {rel} exceeds envelope_rel {allowed}"
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Parse and fail-closed validate `data/vv-corpus/level-c/known-red-comparisons.json`.
///
/// # Errors
/// Returns [`LevelCReceiptError`] on malformed JSON, wrong schema, duplicate
/// ids, missing owner/reason/file/symbol, or unknown status tags.
pub fn parse_known_red_comparisons(source: &str) -> Result<KnownRedRegistry, LevelCReceiptError> {
    let val = parse_json(source).map_err(|m| err(0, format!("invalid known-red JSON: {m}")))?;
    let obj = val
        .as_object()
        .ok_or_else(|| err(0, "known-red registry must be a JSON object"))?;
    let schema = req_str(obj, "schema", 0)?;
    if schema != KNOWN_RED_SCHEMA {
        return Err(err(
            0,
            format!("unexpected schema `{schema}`, expected `{KNOWN_RED_SCHEMA}`"),
        ));
    }
    let arr = obj
        .get("entries")
        .and_then(JsonVal::as_array)
        .ok_or_else(|| err(0, "missing array `entries`"))?;
    let valid_statuses: BTreeSet<&str> = [
        "known-red-model-gap",
        "known-red-coarse-lattice",
        "diagnostic-tracked",
    ]
    .into_iter()
    .collect();
    let mut entries = BTreeMap::new();
    for (idx, item) in arr.iter().enumerate() {
        let e_obj = item
            .as_object()
            .ok_or_else(|| err(idx + 1, "known-red entry must be a JSON object"))?;
        let id = req_str(e_obj, "id", idx + 1)?.to_string();
        if entries.contains_key(&id) {
            return Err(err(idx + 1, format!("duplicate known-red entry `{id}`")));
        }
        let status = req_str(e_obj, "status", idx + 1)?.to_string();
        if !valid_statuses.contains(status.as_str()) {
            return Err(err(idx + 1, format!("unknown known-red status `{status}`")));
        }
        let dataset_id = match e_obj.get("dataset_id") {
            None | Some(JsonVal::Null) => None,
            Some(JsonVal::Str(s)) if !s.trim().is_empty() => Some(s.clone()),
            _ => {
                return Err(err(
                    idx + 1,
                    "dataset_id must be null or a non-empty string",
                ));
            }
        };
        entries.insert(
            id.clone(),
            KnownRedEntry {
                id,
                file: req_str(e_obj, "file", idx + 1)?.to_string(),
                symbol: req_str(e_obj, "symbol", idx + 1)?.to_string(),
                dataset_id,
                status,
                owner: req_str(e_obj, "owner", idx + 1)?.to_string(),
                bead: req_str(e_obj, "bead", idx + 1)?.to_string(),
                reason: req_str(e_obj, "reason", idx + 1)?.to_string(),
            },
        );
    }
    Ok(KnownRedRegistry { entries })
}

// ---------------------------------------------------------------------------
// Minimal pure-std RFC 8259 JSON parser (no external crate dependency).
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum JsonVal {
    Null,
    Bool,
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn as_object(&self) -> Option<&BTreeMap<String, JsonVal>> {
        match self {
            Self::Obj(m) => Some(m),
            _ => None,
        }
    }
    fn as_array(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Arr(a) => Some(a),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Num(n) => Some(*n),
            _ => None,
        }
    }
}

const MAX_JSON_DEPTH: usize = 64;

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

fn parse_json(src: &str) -> Result<JsonVal, String> {
    let mut p = Parser {
        bytes: src.as_bytes(),
        pos: 0,
        depth: 0,
    };
    let val = p.parse_val()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(format!("trailing bytes at offset {}", p.pos));
    }
    Ok(val)
}

impl Parser<'_> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_val(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => self.parse_str().map(JsonVal::Str),
            Some(b't') => self.expect_lit(b"true", JsonVal::Bool),
            Some(b'f') => self.expect_lit(b"false", JsonVal::Bool),
            Some(b'n') => self.expect_lit(b"null", JsonVal::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_num(),
            other => Err(format!("unexpected byte {other:?} at offset {}", self.pos)),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: JsonVal) -> Result<JsonVal, String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("invalid literal at offset {}", self.pos))
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected '\"' at offset {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| "unterminated escape".to_string())?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        let ch = char::from_u32(u32::from(code))
                            .ok_or_else(|| "invalid unicode scalar".to_string())?;
                        out.push(ch);
                    }
                    other => return Err(format!("invalid escape byte 0x{other:02x}")),
                }
            } else {
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && self.bytes[self.pos] != b'"'
                    && self.bytes[self.pos] != b'\\'
                {
                    if self.bytes[self.pos] < 0x20 {
                        return Err(format!("control byte in string at offset {}", self.pos));
                    }
                    self.pos += 1;
                }
                let s = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| "invalid UTF-8 in string".to_string())?;
                out.push_str(s);
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("truncated \\u escape".to_string());
        }
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| "invalid \\u escape".to_string())?;
        self.pos += 4;
        u16::from_str_radix(s, 16).map_err(|_| format!("invalid hex escape `{s}`"))
    }

    fn parse_num(&mut self) -> Result<JsonVal, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while self.pos < self.bytes.len()
            && matches!(
                self.bytes[self.pos],
                b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-'
            )
        {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid number bytes".to_string())?;
        let n: f64 = s
            .parse()
            .map_err(|_| format!("invalid number `{s}` at offset {start}"))?;
        if !n.is_finite() {
            return Err(format!("non-finite number `{s}`"));
        }
        Ok(JsonVal::Num(n))
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err("JSON nesting depth exceeded".to_string());
        }
        self.pos += 1;
        let mut out = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonVal::Arr(out));
        }
        loop {
            out.push(self.parse_val()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonVal::Arr(out));
                }
                other => return Err(format!("expected ',' or ']', got {other:?}")),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err("JSON nesting depth exceeded".to_string());
        }
        self.pos += 1;
        let mut out = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonVal::Obj(out));
        }
        loop {
            self.skip_ws();
            let k = self.parse_str()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at offset {}", self.pos));
            }
            self.pos += 1;
            let v = self.parse_val()?;
            if out.insert(k.clone(), v).is_some() {
                return Err(format!("duplicate JSON key `{k}`"));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonVal::Obj(out));
                }
                other => return Err(format!("expected ',' or '}}', got {other:?}")),
            }
        }
    }
}
