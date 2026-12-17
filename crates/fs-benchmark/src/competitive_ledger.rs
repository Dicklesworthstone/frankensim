//! `CompetitiveCapabilityLedger` and license-respecting black-box comparison
//! suite for `frankensim-ext-competitive-ledger-9651` (`e7.competitive_ledger`).
//!
//! Untestable universal-superiority claims are refused by design: every
//! comparison binds exact named tool versions, hardware fingerprints, settings
//! digests, frozen decks, matched QoI error bands, conservation/event misses,
//! modeling effort, coupling stability, provenance transparency, scale, and
//! compute cost. Competitors run strictly as black-box external oracles with
//! zero license-violating internal inspection.

#![forbid(unsafe_code)]

use core::fmt;
use fs_blake3::{ContentHash, hash_domain};
use fs_evidence::ColorRank;
use std::collections::BTreeSet;

/// Current canonical schema version for [`CompetitiveCapabilityLedger`].
pub const COMPETITIVE_LEDGER_SCHEMA_VERSION: u32 = 1;

/// Mandatory no-claim boundary: deck-level comparisons hold strictly on the
/// named frozen decks, exact tool versions, hardware, and settings recorded;
/// universal superiority is explicitly disclaimed.
pub const COMPETITIVE_LEDGER_NO_CLAIM: &str =
    "CompetitiveCapabilityLedger/DeckAndVersionScopedOnly:NoUniversalSuperiorityClaim";

/// Maximum rows admitted in one [`CompetitiveCapabilityLedger`].
pub const MAX_COMPETITIVE_LEDGER_ROWS: usize = 512;

/// Typed fail-closed error surface for [`crate::competitive_ledger`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompetitiveLedgerError {
    /// Invalid scalar, empty identifier, duplicate row, or cap breach.
    Invalid(String),
    /// Competitor or FrankenSim entry lacked an exact pinned version string.
    UnversionedToolRefused {
        /// Tool name lacking a concrete version pin.
        tool_name: String,
    },
    /// Attempted to inspect competitor internals rather than running a
    /// license-respecting black-box external oracle.
    LicenseBoundaryViolated {
        /// Tool name whose license isolation mode was violated.
        tool_name: String,
    },
    /// Attempted to record a universal-superiority claim beyond tested decks.
    UniversalSuperiorityClaimRefused,
    /// Comparison tried to compare speed/cost without matching declared QoI units
    /// or meeting the deck's matched-QoI error band.
    UnmatchedQoiComparisonRefused {
        /// Deck identifier.
        deck_id: String,
        /// Explanation of unit or QoI-error mismatch.
        reason: String,
    },
    /// Canonical transport decode failed (unknown version, truncation, digest drift).
    CorruptEncoding(String),
    /// Caller requested cooperative cancellation.
    Cancelled,
}

impl fmt::Display for CompetitiveLedgerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(msg) => write!(f, "competitive_ledger invalid input: {msg}"),
            Self::UnversionedToolRefused { tool_name } => {
                write!(f, "unversioned tool entry refused: '{tool_name}' requires exact version pin")
            }
            Self::LicenseBoundaryViolated { tool_name } => {
                write!(f, "license-respecting black-box boundary violated for '{tool_name}'")
            }
            Self::UniversalSuperiorityClaimRefused => {
                f.write_str("universal superiority claim refused: comparisons are deck/version-scoped")
            }
            Self::UnmatchedQoiComparisonRefused { deck_id, reason } => {
                write!(f, "unmatched QoI comparison refused on deck '{deck_id}': {reason}")
            }
            Self::CorruptEncoding(msg) => write!(f, "corrupt competitive ledger encoding: {msg}"),
            Self::Cancelled => f.write_str("competitive ledger evaluation cancelled"),
        }
    }
}

impl std::error::Error for CompetitiveLedgerError {}

/// Execution isolation mode for external competitor comparisons.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompetitorIsolationMode {
    /// License-respecting black-box external oracle execution only.
    BlackBoxExternalOracle,
    /// Prohibited internal binary/source inspection or reverse engineering.
    InternalInspectionForbidden,
}

/// Exact versioned identity of a tool execution environment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolVersionPin {
    /// Named tool identifier (e.g., `"FrankenSim"`, `"OpenFOAM"`, `"ANSYS-Fluent"`).
    pub tool_name: String,
    /// Exact pinned release/commit version (never blank, `"latest"`, or `"unversioned"`).
    pub exact_version: String,
    /// License isolation mode (must be [`CompetitorIsolationMode::BlackBoxExternalOracle`]).
    pub isolation_mode: CompetitorIsolationMode,
    /// Hardware fingerprint string (CPU/ISA/RAM/cores).
    pub hardware_fingerprint: String,
    /// Content-addressed digest of exact solver/mesh/tolerance settings.
    pub settings_digest: ContentHash,
}

/// Measured performance, accuracy, integrity, and provenance metrics for one
/// tool on one frozen deck.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolDeckMeasurement {
    /// Exact tool version, hardware, and settings pin.
    pub tool: ToolVersionPin,
    /// Physical unit of the primary matched QoI (must match across tools).
    pub qoi_unit: String,
    /// Relative QoI error vs independent pinned reference (`>= 0`).
    pub qoi_rel_error: f64,
    /// Worst normalized conservation defect (`>= 0`).
    pub conservation_defect: f64,
    /// Count of missed discrete events or uncaptured mode transitions.
    pub event_misses: u32,
    /// True iff coupled multi-physics solve remained numerically stable without manual rescue.
    pub coupling_stable: bool,
    /// Engineer modeling/setup effort [hours] (`>= 0`).
    pub modeling_effort_hours: f64,
    /// Wall-clock runtime for the deck at matched QoI accuracy [s] (`> 0`).
    pub wall_seconds: f64,
    /// Optimization / UQ throughput [evaluations / hour] (`>= 0`).
    pub uq_opt_evals_per_hour: f64,
    /// Compute cost [USD] (`>= 0`).
    pub compute_cost_usd: f64,
    /// Problem scale (DOFs / cells / bodies).
    pub scale_dofs: u64,
    /// Evidence transparency rank emitted by the tool run.
    pub evidence_rank: ColorRank,
    /// True iff independent replay reproduced the exact reported numbers.
    pub replay_verified: bool,
}

/// One frozen whole-machine or single-physics competitive comparison row.
#[derive(Debug, Clone, PartialEq)]
pub struct CompetitiveDeckRow {
    /// Stable deck identifier (e.g., `"e7.deck.genset_transient"`, `"e7.deck.motor_drive_cycle"`).
    pub deck_id: String,
    /// True for whole-machine multi-physics decks; false for single-physics decks.
    pub whole_machine: bool,
    /// Frozen deck content digest.
    pub deck_digest: ContentHash,
    /// Maximum matched-QoI relative error band required for fair speed/cost comparison.
    pub matched_qoi_band: f64,
    /// FrankenSim measurement on this deck.
    pub frankensim: ToolDeckMeasurement,
    /// Named, versioned black-box competitor measurement on the exact same deck.
    pub competitor: ToolDeckMeasurement,
}

/// Deterministic adjudicated summary for one competitive row.
#[derive(Debug, Clone, PartialEq)]
pub struct DeckComparisonSummary {
    /// Deck identifier.
    pub deck_id: String,
    /// Competitor name and exact version (`"name@version"`).
    pub competitor_label: String,
    /// Speedup ratio `competitor.wall_seconds / frankensim.wall_seconds`.
    pub matched_qoi_speedup: f64,
    /// Cost reduction ratio `1 - frankensim_cost / competitor_cost` (`0` if competitor cost is 0).
    pub cost_reduction_fraction: f64,
    /// Modeling effort reduction ratio `1 - fs_hours / comp_hours` (`0` if comp_hours is 0).
    pub modeling_effort_reduction: f64,
    /// True iff FrankenSim had zero event misses and equal-or-lower conservation defect.
    pub integrity_advantage: bool,
}

/// Admitted, content-addressed `CompetitiveCapabilityLedger`.
#[derive(Debug, Clone, PartialEq)]
pub struct CompetitiveCapabilityLedger {
    /// Schema version.
    pub schema_version: u32,
    /// Sorted frozen deck comparison rows.
    pub rows: Vec<CompetitiveDeckRow>,
    /// Per-deck deterministic comparison summaries.
    pub summaries: Vec<DeckComparisonSummary>,
    /// Mandatory scope-limiting no-claim boundary.
    pub no_claim: &'static str,
    /// Domain-separated BLAKE3 ledger digest.
    pub ledger_digest: ContentHash,
}

const fn rank_tag(rank: ColorRank) -> u8 {
    match rank {
        ColorRank::Estimated => 0,
        ColorRank::Validated => 1,
        ColorRank::Verified => 2,
    }
}

fn tag_to_rank(tag: u8) -> Result<ColorRank, CompetitiveLedgerError> {
    match tag {
        0 => Ok(ColorRank::Estimated),
        1 => Ok(ColorRank::Validated),
        2 => Ok(ColorRank::Verified),
        _ => Err(CompetitiveLedgerError::CorruptEncoding(format!(
            "invalid ColorRank tag {tag}"
        ))),
    }
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_f64(buf: &mut Vec<u8>, v: f64) {
    buf.extend_from_slice(&v.to_bits().to_le_bytes());
}

fn read_u64(bytes: &[u8], off: &mut usize) -> Result<u64, CompetitiveLedgerError> {
    if *off + 8 > bytes.len() {
        return Err(CompetitiveLedgerError::CorruptEncoding("truncated u64".into()));
    }
    let arr: [u8; 8] = bytes[*off..*off + 8]
        .try_into()
        .map_err(|_| CompetitiveLedgerError::CorruptEncoding("u64 slice".into()))?;
    *off += 8;
    Ok(u64::from_le_bytes(arr))
}

fn read_u32(bytes: &[u8], off: &mut usize) -> Result<u32, CompetitiveLedgerError> {
    if *off + 4 > bytes.len() {
        return Err(CompetitiveLedgerError::CorruptEncoding("truncated u32".into()));
    }
    let arr: [u8; 4] = bytes[*off..*off + 4]
        .try_into()
        .map_err(|_| CompetitiveLedgerError::CorruptEncoding("u32 slice".into()))?;
    *off += 4;
    Ok(u32::from_le_bytes(arr))
}

fn read_u8(bytes: &[u8], off: &mut usize) -> Result<u8, CompetitiveLedgerError> {
    if *off + 1 > bytes.len() {
        return Err(CompetitiveLedgerError::CorruptEncoding("truncated u8".into()));
    }
    let v = bytes[*off];
    *off += 1;
    Ok(v)
}

fn read_f64(bytes: &[u8], off: &mut usize) -> Result<f64, CompetitiveLedgerError> {
    Ok(f64::from_bits(read_u64(bytes, off)?))
}

fn read_hash(bytes: &[u8], off: &mut usize) -> Result<ContentHash, CompetitiveLedgerError> {
    if *off + 32 > bytes.len() {
        return Err(CompetitiveLedgerError::CorruptEncoding("truncated hash".into()));
    }
    let arr: [u8; 32] = bytes[*off..*off + 32]
        .try_into()
        .map_err(|_| CompetitiveLedgerError::CorruptEncoding("hash slice".into()))?;
    *off += 32;
    Ok(ContentHash(arr))
}

fn read_str(bytes: &[u8], off: &mut usize) -> Result<String, CompetitiveLedgerError> {
    let len = read_u64(bytes, off)? as usize;
    if len > 4096 || *off + len > bytes.len() {
        return Err(CompetitiveLedgerError::CorruptEncoding(
            "invalid or truncated string length".into(),
        ));
    }
    let s = core::str::from_utf8(&bytes[*off..*off + len])
        .map_err(|_| CompetitiveLedgerError::CorruptEncoding("non-utf8 string".into()))?
        .to_string();
    *off += len;
    Ok(s)
}

fn validate_pin(pin: &ToolVersionPin) -> Result<(), CompetitiveLedgerError> {
    if pin.tool_name.trim().is_empty() || pin.hardware_fingerprint.trim().is_empty() {
        return Err(CompetitiveLedgerError::Invalid(
            "tool_name and hardware_fingerprint must be non-empty".into(),
        ));
    }
    let ver = pin.exact_version.trim();
    let lower = ver.to_ascii_lowercase();
    if ver.is_empty()
        || lower == "latest"
        || lower == "unversioned"
        || lower == "unknown"
        || !ver.chars().any(|c| c.is_ascii_digit())
    {
        return Err(CompetitiveLedgerError::UnversionedToolRefused {
            tool_name: pin.tool_name.clone(),
        });
    }
    if pin.isolation_mode != CompetitorIsolationMode::BlackBoxExternalOracle {
        return Err(CompetitiveLedgerError::LicenseBoundaryViolated {
            tool_name: pin.tool_name.clone(),
        });
    }
    Ok(())
}

fn validate_measurement(m: &ToolDeckMeasurement) -> Result<(), CompetitiveLedgerError> {
    validate_pin(&m.tool)?;
    if m.qoi_unit.trim().is_empty()
        || !m.qoi_rel_error.is_finite()
        || m.qoi_rel_error < 0.0
        || !m.conservation_defect.is_finite()
        || m.conservation_defect < 0.0
        || !m.modeling_effort_hours.is_finite()
        || m.modeling_effort_hours < 0.0
        || !m.wall_seconds.is_finite()
        || m.wall_seconds <= 0.0
        || !m.uq_opt_evals_per_hour.is_finite()
        || m.uq_opt_evals_per_hour < 0.0
        || !m.compute_cost_usd.is_finite()
        || m.compute_cost_usd < 0.0
        || m.scale_dofs == 0
    {
        return Err(CompetitiveLedgerError::Invalid(format!(
            "invalid measurement fields for tool '{}'",
            m.tool.tool_name
        )));
    }
    Ok(())
}

fn encode_measurement(buf: &mut Vec<u8>, m: &ToolDeckMeasurement) {
    push_str(buf, &m.tool.tool_name);
    push_str(buf, &m.tool.exact_version);
    push_str(buf, &m.tool.hardware_fingerprint);
    buf.extend_from_slice(m.tool.settings_digest.as_bytes());
    push_str(buf, &m.qoi_unit);
    push_f64(buf, m.qoi_rel_error);
    push_f64(buf, m.conservation_defect);
    buf.extend_from_slice(&m.event_misses.to_le_bytes());
    buf.push(u8::from(m.coupling_stable));
    push_f64(buf, m.modeling_effort_hours);
    push_f64(buf, m.wall_seconds);
    push_f64(buf, m.uq_opt_evals_per_hour);
    push_f64(buf, m.compute_cost_usd);
    buf.extend_from_slice(&m.scale_dofs.to_le_bytes());
    buf.push(rank_tag(m.evidence_rank));
    buf.push(u8::from(m.replay_verified));
}

fn decode_measurement(
    bytes: &[u8],
    off: &mut usize,
) -> Result<ToolDeckMeasurement, CompetitiveLedgerError> {
    let tool_name = read_str(bytes, off)?;
    let exact_version = read_str(bytes, off)?;
    let hardware_fingerprint = read_str(bytes, off)?;
    let settings_digest = read_hash(bytes, off)?;
    let qoi_unit = read_str(bytes, off)?;
    let qoi_rel_error = read_f64(bytes, off)?;
    let conservation_defect = read_f64(bytes, off)?;
    let event_misses = read_u32(bytes, off)?;
    let coupling_stable = read_u8(bytes, off)? != 0;
    let modeling_effort_hours = read_f64(bytes, off)?;
    let wall_seconds = read_f64(bytes, off)?;
    let uq_opt_evals_per_hour = read_f64(bytes, off)?;
    let compute_cost_usd = read_f64(bytes, off)?;
    let scale_dofs = read_u64(bytes, off)?;
    let evidence_rank = tag_to_rank(read_u8(bytes, off)?)?;
    let replay_verified = read_u8(bytes, off)? != 0;
    Ok(ToolDeckMeasurement {
        tool: ToolVersionPin {
            tool_name,
            exact_version,
            isolation_mode: CompetitorIsolationMode::BlackBoxExternalOracle,
            hardware_fingerprint,
            settings_digest,
        },
        qoi_unit,
        qoi_rel_error,
        conservation_defect,
        event_misses,
        coupling_stable,
        modeling_effort_hours,
        wall_seconds,
        uq_opt_evals_per_hour,
        compute_cost_usd,
        scale_dofs,
        evidence_rank,
        replay_verified,
    })
}

impl CompetitiveCapabilityLedger {
    /// Admit a set of frozen competitive comparison rows into an immutable,
    /// deterministically ordered, content-addressed ledger.
    ///
    /// Refuses unversioned tools, non-black-box inspection, universal-superiority
    /// flags, unit/QoI-band mismatches, duplicates, cap breaches, or cancellation.
    pub fn admit(
        mut rows: Vec<CompetitiveDeckRow>,
        claims_universal_superiority: bool,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Self, CompetitiveLedgerError> {
        if cancelled() {
            return Err(CompetitiveLedgerError::Cancelled);
        }
        if claims_universal_superiority {
            return Err(CompetitiveLedgerError::UniversalSuperiorityClaimRefused);
        }
        if rows.is_empty() || rows.len() > MAX_COMPETITIVE_LEDGER_ROWS {
            return Err(CompetitiveLedgerError::Invalid(
                "competitive ledger requires 1..=MAX_COMPETITIVE_LEDGER_ROWS rows".into(),
            ));
        }

        // Canonical deterministic ordering independent of input row permutation.
        rows.sort_by(|a, b| {
            a.deck_id
                .cmp(&b.deck_id)
                .then_with(|| a.competitor.tool.tool_name.cmp(&b.competitor.tool.tool_name))
                .then_with(|| {
                    a.competitor
                        .tool
                        .exact_version
                        .cmp(&b.competitor.tool.exact_version)
                })
        });

        let mut seen = BTreeSet::<(String, String, String)>::new();
        let mut summaries = Vec::with_capacity(rows.len());

        for row in &rows {
            if cancelled() {
                return Err(CompetitiveLedgerError::Cancelled);
            }
            if row.deck_id.trim().is_empty()
                || !row.matched_qoi_band.is_finite()
                || row.matched_qoi_band < 0.0
            {
                return Err(CompetitiveLedgerError::Invalid(
                    "deck_id must be non-empty and matched_qoi_band finite >= 0".into(),
                ));
            }
            validate_measurement(&row.frankensim)?;
            validate_measurement(&row.competitor)?;
            let key = (
                row.deck_id.clone(),
                row.competitor.tool.tool_name.clone(),
                row.competitor.tool.exact_version.clone(),
            );
            if !seen.insert(key) {
                return Err(CompetitiveLedgerError::Invalid(format!(
                    "duplicate competitive row for deck '{}'",
                    row.deck_id
                )));
            }
            if row.frankensim.qoi_unit != row.competitor.qoi_unit {
                return Err(CompetitiveLedgerError::UnmatchedQoiComparisonRefused {
                    deck_id: row.deck_id.clone(),
                    reason: format!(
                        "QoI unit mismatch '{}' vs '{}'",
                        row.frankensim.qoi_unit, row.competitor.qoi_unit
                    ),
                });
            }
            if row.frankensim.qoi_rel_error > row.matched_qoi_band
                || row.competitor.qoi_rel_error > row.matched_qoi_band
            {
                return Err(CompetitiveLedgerError::UnmatchedQoiComparisonRefused {
                    deck_id: row.deck_id.clone(),
                    reason: format!(
                        "QoI error exceeds matched band {:.3e} (fs={:.3e}, comp={:.3e})",
                        row.matched_qoi_band,
                        row.frankensim.qoi_rel_error,
                        row.competitor.qoi_rel_error
                    ),
                });
            }

            let matched_qoi_speedup = row.competitor.wall_seconds / row.frankensim.wall_seconds;
            let cost_reduction_fraction = if row.competitor.compute_cost_usd > 0.0 {
                1.0 - (row.frankensim.compute_cost_usd / row.competitor.compute_cost_usd)
            } else {
                0.0
            };
            let modeling_effort_reduction = if row.competitor.modeling_effort_hours > 0.0 {
                1.0 - (row.frankensim.modeling_effort_hours / row.competitor.modeling_effort_hours)
            } else {
                0.0
            };
            let integrity_advantage = row.frankensim.event_misses == 0
                && row.frankensim.conservation_defect <= row.competitor.conservation_defect
                && row.frankensim.replay_verified;
            summaries.push(DeckComparisonSummary {
                deck_id: row.deck_id.clone(),
                competitor_label: format!(
                    "{}@{}",
                    row.competitor.tool.tool_name, row.competitor.tool.exact_version
                ),
                matched_qoi_speedup,
                cost_reduction_fraction,
                modeling_effort_reduction,
                integrity_advantage,
            });
        }

        let body = encode_rows_body(COMPETITIVE_LEDGER_SCHEMA_VERSION, &rows);
        let ledger_digest = hash_domain("org.frankensim.fs-benchmark.competitive-ledger.v1", &body);

        Ok(Self {
            schema_version: COMPETITIVE_LEDGER_SCHEMA_VERSION,
            rows,
            summaries,
            no_claim: COMPETITIVE_LEDGER_NO_CLAIM,
            ledger_digest,
        })
    }

    /// Encode this ledger to canonical deterministic binary transport bytes
    /// with trailing BLAKE3 integrity digest.
    #[must_use]
    pub fn to_canonical_bytes(&self) -> Vec<u8> {
        let mut out = encode_rows_body(self.schema_version, &self.rows);
        out.extend_from_slice(self.ledger_digest.as_bytes());
        out
    }

    /// Decode and verify canonical binary transport bytes, refusing unknown
    /// schema versions, trailing bytes, or digest tampering fail-closed.
    pub fn from_canonical_bytes(bytes: &[u8]) -> Result<Self, CompetitiveLedgerError> {
        if bytes.len() < 40 {
            return Err(CompetitiveLedgerError::CorruptEncoding(
                "payload shorter than header + digest".into(),
            ));
        }
        let body_len = bytes.len() - 32;
        let body = &bytes[..body_len];
        let stored_digest = ContentHash(
            bytes[body_len..]
                .try_into()
                .map_err(|_| CompetitiveLedgerError::CorruptEncoding("digest tail".into()))?,
        );
        let expected_digest =
            hash_domain("org.frankensim.fs-benchmark.competitive-ledger.v1", body);
        if stored_digest != expected_digest {
            return Err(CompetitiveLedgerError::CorruptEncoding(
                "ledger BLAKE3 integrity digest mismatch (tampered bytes)".into(),
            ));
        }
        let mut off = 0usize;
        let version = read_u32(body, &mut off)?;
        if version != COMPETITIVE_LEDGER_SCHEMA_VERSION {
            return Err(CompetitiveLedgerError::CorruptEncoding(format!(
                "unsupported competitive ledger schema version {version}"
            )));
        }
        let count = read_u64(body, &mut off)? as usize;
        if count == 0 || count > MAX_COMPETITIVE_LEDGER_ROWS {
            return Err(CompetitiveLedgerError::CorruptEncoding(format!(
                "invalid row count {count}"
            )));
        }
        let mut rows = Vec::with_capacity(count);
        for _ in 0..count {
            let deck_id = read_str(body, &mut off)?;
            let whole_machine = read_u8(body, &mut off)? != 0;
            let deck_digest = read_hash(body, &mut off)?;
            let matched_qoi_band = read_f64(body, &mut off)?;
            let frankensim = decode_measurement(body, &mut off)?;
            let competitor = decode_measurement(body, &mut off)?;
            rows.push(CompetitiveDeckRow {
                deck_id,
                whole_machine,
                deck_digest,
                matched_qoi_band,
                frankensim,
                competitor,
            });
        }
        if off != body.len() {
            return Err(CompetitiveLedgerError::CorruptEncoding(
                "trailing unconsumed bytes in ledger encoding".into(),
            ));
        }
        let admitted = Self::admit(rows, false, &mut || false)?;
        if admitted.ledger_digest != stored_digest {
            return Err(CompetitiveLedgerError::CorruptEncoding(
                "non-canonical row ordering detected in encoded ledger".into(),
            ));
        }
        Ok(admitted)
    }
}

fn encode_rows_body(schema_version: u32, rows: &[CompetitiveDeckRow]) -> Vec<u8> {
    let mut buf = Vec::<u8>::with_capacity(rows.len() * 256 + 16);
    buf.extend_from_slice(&schema_version.to_le_bytes());
    buf.extend_from_slice(&(rows.len() as u64).to_le_bytes());
    for row in rows {
        push_str(&mut buf, &row.deck_id);
        buf.push(u8::from(row.whole_machine));
        buf.extend_from_slice(row.deck_digest.as_bytes());
        push_f64(&mut buf, row.matched_qoi_band);
        encode_measurement(&mut buf, &row.frankensim);
        encode_measurement(&mut buf, &row.competitor);
    }
    buf
}
