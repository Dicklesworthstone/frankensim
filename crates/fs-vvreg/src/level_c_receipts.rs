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
use std::fmt::{self, Write as _};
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
const COMMITTED_PIRES_FONSECA_TSV: &str =
    include_str!("../../../data/vv-corpus/level-c/pires-fonseca-2024/digitized.tsv");
const PIRES_FONSECA_DATASET_ID: &str = "pires-fonseca-2024-flat-strip-fins";
const PIRES_FONSECA_REQUIRED_RE: [u32; 4] = [820, 1200, 1600, 2000];
const PIRES_FONSECA_MAX_GRID_DRIFT: f64 = 0.005;
const PIRES_FONSECA_MAX_ENERGY_RESIDUAL: f64 = 1.0e-10;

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
    validate_optional_binary_provenance(obj, "receipt", line_no)?;
    let ladder = parse_ladder(obj, line_no)?;
    let capability_id = req_str(obj, "capability_id", line_no)?.to_string();
    let metric = req_str(obj, "metric", line_no)?.to_string();
    let regime = req_str(obj, "regime", line_no)?.to_string();
    verify_verdict_against_envelope(obj, &verdict, &env, &ladder, line_no)?;
    if dataset_id == PIRES_FONSECA_DATASET_ID && verdict == "pass" {
        validate_pires_fonseca_fin_row(
            obj,
            &capability_id,
            &metric,
            &regime,
            &env,
            &ladder,
            grid_convergence_rel,
            &plan_or_run_hash,
            line_no,
        )?;
    }
    Ok(LevelCReceipt {
        dataset_id,
        capability_id,
        metric,
        regime,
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
    validate_optional_binary_provenance(fp_obj, "machine_fingerprint", line_no)?;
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

fn validate_optional_binary_provenance(
    obj: &BTreeMap<String, JsonVal>,
    context: &str,
    line_no: usize,
) -> Result<(), LevelCReceiptError> {
    let Some(val) = obj.get("binary_provenance") else {
        return Ok(());
    };
    let status = match val {
        JsonVal::Str(s) => s.as_str(),
        JsonVal::Obj(inner) => inner
            .get("source")
            .and_then(JsonVal::as_str)
            .unwrap_or("unknown"),
        _ => {
            return Err(err(
                line_no,
                format!("{context}.binary_provenance must be a string or object with `source`"),
            ));
        }
    };
    let lc = status.trim().to_ascii_lowercase();
    if lc.is_empty() || lc.contains("unknown") || lc.contains("unverified") || lc == "arbitrary" {
        return Err(err(
            line_no,
            format!("{context}.binary_provenance `{status}` is unknown or unverified"),
        ));
    }
    Ok(())
}

fn round6(value: f64) -> f64 {
    (value * 1_000_000.0).round() / 1_000_000.0
}

fn format_py_decimal_6(value: f64) -> String {
    let mut s = format!("{:.6}", round6(value));
    if s == "-0.000000" {
        return "0.0".to_string();
    }
    while s.ends_with('0') {
        s.pop();
    }
    if s.ends_with('.') {
        s.push('0');
    }
    s
}

/// Pure-Rust FIPS 180-4 SHA-256 hex digest (zero external deps, `#![deny(unsafe_code)]`).
fn sha256_hex(bytes: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1,
        0x923f_82a4, 0xab1c_5ed5, 0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3,
        0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174, 0xe49b_69c1, 0xefbe_4786,
        0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
        0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7, 0xc6e0_0bf3, 0xd5a7_9147,
        0x06ca_6351, 0x1429_2967, 0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13,
        0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85, 0xa2bf_e8a1, 0xa81a_664b,
        0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
        0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a,
        0x5b9c_ca4f, 0x682e_6ff3, 0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208,
        0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
    ];
    let mut state: [u32; 8] = [
        0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a,
        0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19,
    ];
    let compress = |st: &mut [u32; 8], block: &[u8]| {
        let mut w = [0_u32; 64];
        for (i, chunk) in block.chunks_exact(4).take(16).enumerate() {
            w[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *st;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        st[0] = st[0].wrapping_add(a);
        st[1] = st[1].wrapping_add(b);
        st[2] = st[2].wrapping_add(c);
        st[3] = st[3].wrapping_add(d);
        st[4] = st[4].wrapping_add(e);
        st[5] = st[5].wrapping_add(f);
        st[6] = st[6].wrapping_add(g);
        st[7] = st[7].wrapping_add(h);
    };
    let mut chunks = bytes.chunks_exact(64);
    for blk in chunks.by_ref() {
        compress(&mut state, blk);
    }
    let rem = chunks.remainder();
    let mut tail = [0_u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let padded_len = if rem.len() < 56 { 64 } else { 128 };
    let bit_len = (bytes.len() as u64).wrapping_mul(8);
    tail[padded_len - 8..padded_len].copy_from_slice(&bit_len.to_be_bytes());
    for blk in tail[..padded_len].chunks_exact(64) {
        compress(&mut state, blk);
    }
    let mut hex = String::with_capacity(64);
    for word in state {
        let _ = write!(hex, "{word:08x}");
    }
    hex
}

const FIN_HEIGHT_M: f64 = 0.0113;
const CHANNEL_M: f64 = 0.00186;
const HYDRAULIC_M: f64 = 2.0 * CHANNEL_M * FIN_HEIGHT_M / (CHANNEL_M + FIN_HEIGHT_M);

// Invert the half-channel energy balance by bracketing, independently of
// the writer's fixed point iteration. Ignoring the fin gives an upper bound.
fn pires_heat_balance(watts: f64) -> (f64, f64) {
    let base = 0.090 * CHANNEL_M / 2.0;
    let fin = 0.090 * FIN_HEIGHT_M;
    let efficiency = |h: f64| {
        let mh = (2.0 * h / (200.0 * 0.00086)).sqrt() * FIN_HEIGHT_M;
        mh.tanh() / mh
    };
    let (mut lo, mut hi) = (0.0, watts / (22.0 * base));
    for _ in 0..64 {
        let h = f64::midpoint(lo, hi);
        if 22.0 * h * (base + efficiency(h) * fin) < watts {
            lo = h;
        } else {
            hi = h;
        }
    }
    (hi * HYDRAULIC_M / 0.02514, efficiency(hi))
}

/// Check the compact numerical table against the exact bytes named by
/// each finest-grid workflow. Old numerical-only rows carry no run links.
fn check_pires_runs(
    row: &BTreeMap<String, JsonVal>,
    points: &BTreeMap<u32, (f64, f64)>,
    line: usize,
) -> Result<(), LevelCReceiptError> {
    if !row.contains_key("ledger_runs") && !row.contains_key("package_root") {
        return Ok(());
    }
    let runs = row
        .get("ledger_runs")
        .and_then(JsonVal::as_array)
        .filter(|runs| runs.len() == points.len())
        .ok_or_else(|| err(line, "expected one ledger run per Pires-Fonseca point"))?;
    let digest = |s: &str| fs_blake3::hash_bytes(s.as_bytes()).to_hex();
    let mut seen = BTreeSet::new();
    for run in runs {
        let run = run
            .as_object()
            .ok_or_else(|| err(line, "invalid ledger run"))?;
        let key = req_f64(run, "re", line)?;
        let Some((&re, &(nu, eta))) = points.iter().find(|(re, _)| f64::from(**re) == key) else {
            return Err(err(line, format!("unexpected ledger Re={key}")));
        };
        let bad = |why: &str| err(line, format!("Pires-Fonseca Re={re}: {why}"));
        if !seen.insert(re) {
            return Err(bad("duplicate ledger run"));
        }
        let receipt = req_str(run, "workflow_receipt", line)?;
        let scene = req_str(run, "scene_json", line)?;
        let result = req_str(run, "result_json", line)?;
        let root = req_str(run, "package_root", line)?;
        if req_str(run, "run_id", line)? != format!("cht-{}", digest(receipt)) {
            return Err(bad("run_id does not identify the workflow receipt"));
        }
        let receipt = parse_json(receipt).map_err(|_| bad("invalid workflow receipt"))?;
        let receipt = receipt
            .as_object()
            .ok_or_else(|| bad("expected workflow object"))?;
        if req_str(receipt, "schema", line)? != "frankensim.cli.cooling-cht-run-receipt.v1"
            || req_str(receipt, "driver", line)? != "cli.cooling-cht"
            || req_str(receipt, "source", line)? != digest(scene)
        {
            return Err(bad("workflow does not identify this cooling scene"));
        }
        if !is_hex64(root)
            || req_str(receipt, "package_root", line)? != root
            || (re == 2000 && req_str(row, "package_root", line)? != root)
        {
            return Err(bad("package root differs from the workflow"));
        }
        let artifact = req_str(run, "result_artifact", line)?;
        if req_str(receipt, "result_json", line)? != artifact || digest(result) != artifact {
            return Err(bad("result artifact differs from the workflow"));
        }
        let scene = parse_json(scene).map_err(|_| bad("invalid scene JSON"))?;
        let velocity = scene
            .as_object()
            .and_then(|s| s.get("faces")?.as_object()?.get("x-")?.as_object())
            .and_then(|face| face.get("velocity_m_s")?.as_array()?.first()?.as_f64())
            .ok_or_else(|| bad("missing inlet velocity"))?;
        if (velocity * HYDRAULIC_M / 1.516e-5 - key).abs() > 1e-8 {
            return Err(bad(
                "scene inlet velocity belongs to another Reynolds number",
            ));
        }
        let result = parse_json(result).map_err(|_| bad("invalid result JSON"))?;
        let result = result
            .as_object()
            .ok_or_else(|| bad("expected result object"))?;
        if req_str(result, "schema", line)? != "frankensim.cooling-cht.result.v1"
            || req_f64(result, "cells", line)? != 4860.0
        {
            return Err(bad("expected finest 4860-cell cooling result"));
        }
        let energy = result
            .get("energy")
            .and_then(JsonVal::as_object)
            .ok_or_else(|| bad("missing energy balance"))?;
        let q = req_f64(energy, "advective_outflow_w", line)?;
        let residual = req_f64(energy, "balance_relative_residual", line)?;
        if q <= 0.0 || !(0.0..=PIRES_FONSECA_MAX_ENERGY_RESIDUAL).contains(&residual) {
            return Err(bad("invalid outflow or energy residual"));
        }
        let (prediction, efficiency) = pires_heat_balance(q);
        if round6(prediction) != nu || round6(efficiency) != eta {
            return Err(bad("Nu or fin efficiency disagrees with retained outflow"));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn validate_pires_fonseca_fin_row(
    obj: &BTreeMap<String, JsonVal>,
    capability_id: &str,
    metric: &str,
    regime: &str,
    env: &LevelCAcceptanceEnvelope,
    ladder: &[LevelCRung],
    grid_convergence_rel: f64,
    plan_or_run_hash: &str,
    line_no: usize,
) -> Result<(), LevelCReceiptError> {
    if capability_id != "cli.cooling-cht" {
        return Err(err(
            line_no,
            format!("pires-fonseca capability_id must be `cli.cooling-cht`, got `{capability_id}`"),
        ));
    }
    if metric != "average-nusselt-number" {
        return Err(err(
            line_no,
            format!("pires-fonseca metric must be `average-nusselt-number`, got `{metric}`"),
        ));
    }
    let regime_lc = regime.to_ascii_lowercase();
    if !regime_lc.contains("laminar")
        || !regime_lc.contains("flat-plate-fins")
        || !regime_lc.contains("820")
        || !regime_lc.contains("2000")
    {
        return Err(err(
            line_no,
            format!("pires-fonseca regime `{regime}` must stay scoped to laminar flat-plate-fins Re in [820, 2000]"),
        ));
    }
    for forbidden in ["turbulent", "pressure", "peak-temp", "peak temp", "optimized"] {
        if regime_lc.contains(forbidden) {
            return Err(err(
                line_no,
                format!("pires-fonseca regime `{regime}` over-claims unsupported scope `{forbidden}`"),
            ));
        }
    }

    // Parse committed digitized.tsv measured points (Re <= 2000 laminar flat-plate-fins).
    let mut measured: BTreeMap<u32, (f64, f64)> = BTreeMap::new();
    for line in COMMITTED_PIRES_FONSECA_TSV.lines().skip(1) {
        let cols: Vec<&str> = line.trim().split('\t').collect();
        if cols.len() >= 5 && cols[0] == "flat-plate-fins" {
            let re_f: f64 = cols[1].parse().unwrap_or(0.0);
            if re_f > 0.0 && re_f <= 2000.0 + 1e-9 {
                let nu: f64 = cols[2].parse().unwrap_or(0.0);
                let re_hw: f64 = cols[3].parse().unwrap_or(0.0);
                let nu_hw: f64 = cols[4].parse().unwrap_or(0.0);
                let env_rel = 0.030 + 0.52 * 0.052 + (nu_hw / nu) + 0.52 * (re_hw / re_f);
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                measured.insert(re_f.round() as u32, (nu, env_rel));
            }
        }
    }

    let points = obj
        .get("points")
        .and_then(JsonVal::as_array)
        .ok_or_else(|| err(line_no, "pires-fonseca receipt missing `points` array"))?;
    if points.len() != PIRES_FONSECA_REQUIRED_RE.len() {
        return Err(err(
            line_no,
            format!("pires-fonseca receipt must contain exactly 4 points, found {}", points.len()),
        ));
    }

    let expected_keys: BTreeSet<&str> = [
        "envelope_rel",
        "fin_efficiency",
        "nu_computed",
        "nu_measured",
        "re",
        "rel_err",
    ]
    .into_iter()
    .collect();
    let mut predictions = BTreeMap::new();
    let mut max_rel = 0.0_f64;
    let mut min_env = f64::INFINITY;
    let mut max_env = 0.0_f64;
    let mut nu_sum = 0.0_f64;
    let mut canonical = String::from("[");
    for (idx, item) in points.iter().enumerate() {
        let pt = item
            .as_object()
            .ok_or_else(|| err(line_no, format!("points[{idx}] must be an object")))?;
        let keys: BTreeSet<&str> = pt.keys().map(String::as_str).collect();
        if keys != expected_keys {
            return Err(err(
                line_no,
                format!("points[{idx}] keys {keys:?} do not match canonical schema {expected_keys:?}"),
            ));
        }
        let re_f = req_f64(pt, "re", line_no)?;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let re_u32 = re_f.round() as u32;
        if (re_f - f64::from(re_u32)).abs() > 1e-9 || !measured.contains_key(&re_u32) {
            return Err(err(
                line_no,
                format!("points[{idx}] unexpected Re={re_f}; expected one of {:?}", PIRES_FONSECA_REQUIRED_RE),
            ));
        }
        if predictions.contains_key(&re_u32) {
            return Err(err(line_no, format!("duplicate point for Re={re_u32}")));
        }
        let (exp_nu, exp_env) = measured[&re_u32];
        let nu_meas = req_f64(pt, "nu_measured", line_no)?;
        if (nu_meas - exp_nu).abs() > 1e-9 {
            return Err(err(
                line_no,
                format!("Re={re_u32} nu_measured {nu_meas} disagrees with digitized.tsv {exp_nu}"),
            ));
        }
        let nu_comp = req_f64(pt, "nu_computed", line_no)?;
        let fin_eff = req_f64(pt, "fin_efficiency", line_no)?;
        predictions.insert(re_u32, (nu_comp, fin_eff));
        let rel_err = req_f64(pt, "rel_err", line_no)?;
        let env_rel = req_f64(pt, "envelope_rel", line_no)?;
        if !(nu_comp > 0.0 && fin_eff > 0.0 && fin_eff <= 1.0 && rel_err >= 0.0 && env_rel > 0.0) {
            return Err(err(line_no, format!("Re={re_u32} has out-of-range physical values")));
        }
        let exact_rel = (nu_comp - exp_nu).abs() / exp_nu;
        if (rel_err - round6(exact_rel)).abs() > 2e-6 {
            return Err(err(
                line_no,
                format!("Re={re_u32} rel_err {rel_err} disagrees with recomputed {}", round6(exact_rel)),
            ));
        }
        let exp_env_6 = round6(exp_env);
        if (env_rel - exp_env_6).abs() > 1e-6 {
            return Err(err(
                line_no,
                format!("Re={re_u32} envelope_rel {env_rel} disagrees with derived limit {exp_env_6}"),
            ));
        }
        if rel_err > exp_env_6 || exact_rel > exp_env + 1e-6 {
            return Err(err(
                line_no,
                format!("Re={re_u32} rel_err {rel_err} exceeds individual derived point allowance {exp_env_6}"),
            ));
        }
        for (k, v) in [
            ("envelope_rel", env_rel),
            ("fin_efficiency", fin_eff),
            ("nu_computed", nu_comp),
            ("nu_measured", nu_meas),
            ("re", re_f),
            ("rel_err", rel_err),
        ] {
            if (v - round6(v)).abs() > 1e-12 {
                return Err(err(
                    line_no,
                    format!("Re={re_u32} field {k}={v} exceeds 6-decimal digest precision"),
                ));
            }
        }
        if idx > 0 {
            canonical.push_str(", ");
        }
        let _ = write!(
            canonical,
            "{{\"envelope_rel\": {}, \"fin_efficiency\": {}, \"nu_computed\": {}, \"nu_measured\": {}, \"re\": {}, \"rel_err\": {}}}",
            format_py_decimal_6(env_rel),
            format_py_decimal_6(fin_eff),
            format_py_decimal_6(nu_comp),
            format_py_decimal_6(nu_meas),
            format_py_decimal_6(re_f),
            format_py_decimal_6(rel_err),
        );
        max_rel = max_rel.max(rel_err);
        min_env = min_env.min(env_rel);
        max_env = max_env.max(env_rel);
        nu_sum += nu_comp;
    }
    canonical.push(']');

    let required_re: BTreeSet<u32> = PIRES_FONSECA_REQUIRED_RE.into_iter().collect();
    let seen_re = predictions.keys().copied().collect::<BTreeSet<_>>();
    if seen_re != required_re {
        return Err(err(
            line_no,
            format!(
                "pires-fonseca missing required Re points: got {seen_re:?}, expected {required_re:?}"
            ),
        ));
    }
    check_pires_runs(obj, &predictions, line_no)?;
    let digest = sha256_hex(canonical.as_bytes());
    if digest != plan_or_run_hash {
        return Err(err(
            line_no,
            format!("pires-fonseca plan_or_run_hash {plan_or_run_hash} does not match recomputed point digest {digest}"),
        ));
    }
    if (env.observed_max_rel - max_rel).abs() > 1e-6
        || (env.max_allowed_rel - max_env).abs() > 1e-6
        || (env.min_allowed_rel - min_env).abs() > 1e-6
    {
        return Err(err(
            line_no,
            "pires-fonseca acceptance_envelope extrema disagree with per-point values",
        ));
    }

    if ladder.len() != 3 {
        return Err(err(
            line_no,
            format!("pires-fonseca ladder requires exactly 3 rungs, found {}", ladder.len()),
        ));
    }
    let raw_ladder = obj
        .get("ladder")
        .and_then(JsonVal::as_array)
        .ok_or_else(|| err(line_no, "missing array `ladder`"))?;
    let mut prev_cells = 0.0_f64;
    let mut mean_nus = Vec::with_capacity(3);
    for (i, (rung, raw_rung)) in ladder.iter().zip(raw_ladder.iter()).enumerate() {
        if rung.energy_balance_residual > PIRES_FONSECA_MAX_ENERGY_RESIDUAL {
            return Err(err(
                line_no,
                format!("ladder[{i}] energy_balance_residual {:.3e} exceeds 1e-10", rung.energy_balance_residual),
            ));
        }
        let r_obj = raw_rung
            .as_object()
            .ok_or_else(|| err(line_no, format!("ladder[{i}] must be an object")))?;
        let cells = req_f64(r_obj, "cells", line_no)?;
        if !(cells > prev_cells) {
            return Err(err(
                line_no,
                format!("ladder[{i}] cells {cells} must strictly exceed previous {prev_cells}"),
            ));
        }
        prev_cells = cells;
        let max_env_frac = req_f64(r_obj, "max_envelope_fraction", line_no)?;
        if max_env_frac > 1.0 + 1e-9 || max_env_frac < 0.0 {
            return Err(err(
                line_no,
                format!("ladder[{i}] max_envelope_fraction {max_env_frac} out of [0, 1]"),
            ));
        }
        let mean_nu = req_f64(r_obj, "mean_nu_computed", line_no)?;
        if !(mean_nu > 0.0) {
            return Err(err(line_no, format!("ladder[{i}] mean_nu_computed must be positive")));
        }
        mean_nus.push(mean_nu);
    }
    let pts_mean = round6(nu_sum / PIRES_FONSECA_REQUIRED_RE.len() as f64);
    if (mean_nus[2] - pts_mean).abs() > 2e-6 {
        return Err(err(
            line_no,
            format!("finest rung mean_nu_computed {} disagrees with point mean {pts_mean}", mean_nus[2]),
        ));
    }
    let drift = (mean_nus[2] - mean_nus[1]).abs() / mean_nus[2];
    if drift > PIRES_FONSECA_MAX_GRID_DRIFT
        || grid_convergence_rel > PIRES_FONSECA_MAX_GRID_DRIFT
        || (grid_convergence_rel - round6(drift)).abs() > 2e-6
    {
        return Err(err(
            line_no,
            format!("mean Nu grid drift {drift:.6} / recorded {grid_convergence_rel} exceeds 0.005 or disagrees"),
        ));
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
