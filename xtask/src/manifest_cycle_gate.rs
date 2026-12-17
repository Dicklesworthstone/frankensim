//! Canonical crate-edge manifest and directed cycle gate (`frankensim-ext-manifest-fixture-r56j`,
//! canonical phase contribution `e0b.manifest_cycle_gate`).
//!
//! This module validates governance mechanics only (typed crate-edge records, layer
//! direction legality, forbidden lateral rules, schema migration, deterministic
//! canonicalization/content identity, and canonical directed cycle witness
//! selection). It makes NO claim about scientific correctness of any represented
//! physics domain.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use fs_blake3::hash_bytes;

/// Current frozen canonical edge-graph schema version.
pub const SCHEMA_VERSION_V2: &str = "frankensim.manifest-edge-graph.v2";
/// Legacy schema version admitted exclusively via explicit migration [`migrate_v1_to_v2`].
pub const SCHEMA_VERSION_V1: &str = "frankensim.manifest-edge-graph.v1";
/// Structured deterministic receipt/log schema version.
pub const LOG_SCHEMA_VERSION: &str = "frankensim.manifest-cycle-gate-log.v1";
/// Maximum admitted nodes in one canonical manifest graph.
pub const MAX_CANONICAL_NODES: usize = 256;
/// Maximum admitted edges in one canonical manifest graph.
pub const MAX_CANONICAL_EDGES: usize = 2_048;
/// Maximum features per edge record.
pub const MAX_FEATURES_PER_EDGE: usize = 32;
/// Maximum aliases per node record.
pub const MAX_ALIASES_PER_NODE: usize = 8;
/// Maximum input fixture byte size (1 MiB).
pub const MAX_FIXTURE_BYTES: usize = 1_048_576;
/// Maximum cycle witness nodes retained in structured logs.
pub const MAX_CYCLE_WITNESS_LEN: usize = 64;
/// Default work-unit budget for bounded graph checks.
pub const DEFAULT_WORK_BUDGET: usize = 200_000;
/// Default byte ceiling for redacted deterministic structured logs.
pub const DEFAULT_MAX_LOG_BYTES: usize = 16_384;

/// FrankenSim architectural layer (AGENTS.md dependency direction).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ArchLayer {
    /// Utility layer (`fs-qty`, `fs-obs`, `fs-blake3`, `fs-evidence`) usable by all layers.
    Util,
    /// L0 SUBSTRATE.
    L0,
    /// L1 BEDROCK.
    L1,
    /// L2 MORPH.
    L2,
    /// L3 FLUX.
    L3,
    /// L4 ASCENT (optimization; lateral sibling to L5 LUMEN).
    L4,
    /// L5 LUMEN (rendering/viz; lateral sibling to L4 ASCENT).
    L5,
    /// L6 HELM (orchestration/apps).
    L6,
}

impl ArchLayer {
    /// Parse a strict layer string.
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "UTIL" => Some(Self::Util),
            "L0" => Some(Self::L0),
            "L1" => Some(Self::L1),
            "L2" => Some(Self::L2),
            "L3" => Some(Self::L3),
            "L4" => Some(Self::L4),
            "L5" => Some(Self::L5),
            "L6" => Some(Self::L6),
            _ => None,
        }
    }

    /// Canonical wire label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Util => "UTIL",
            Self::L0 => "L0",
            Self::L1 => "L1",
            Self::L2 => "L2",
            Self::L3 => "L3",
            Self::L4 => "L4",
            Self::L5 => "L5",
            Self::L6 => "L6",
        }
    }

    /// Check whether `self` may depend on `target` under FrankenSim layer rules.
    /// Returns `Ok(())` or distinguishes upward vs forbidden lateral (`L4 <-> L5`) violation.
    pub const fn check_direction(self, target: Self) -> Result<(), DirectionViolation> {
        use ArchLayer::{L0, L1, L2, L3, L4, L5, L6, Util};
        match (self, target) {
            (L4, L5) | (L5, L4) => Err(DirectionViolation::ForbiddenLateralSibling),
            (Util, Util) => Ok(()),
            (L0, Util | L0) => Ok(()),
            (L1, Util | L0 | L1) => Ok(()),
            (L2, Util | L0 | L1 | L2) => Ok(()),
            (L3, Util | L0 | L1 | L2 | L3) => Ok(()),
            (L4, Util | L0 | L1 | L2 | L3 | L4) => Ok(()),
            (L5, Util | L0 | L1 | L2 | L3 | L5) => Ok(()),
            (L6, _) => Ok(()),
            _ => Err(DirectionViolation::ForbiddenUpward),
        }
    }
}

/// Reason a layer edge direction is illegal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectionViolation {
    /// Lower layer depends upward on a higher layer.
    ForbiddenUpward,
    /// L4 ASCENT and L5 LUMEN may not depend laterally on each other.
    ForbiddenLateralSibling,
}

/// Cargo dependency edge kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DependencyKind {
    /// Runtime `[dependencies]`.
    Normal,
    /// Build-script `[build-dependencies]`.
    Build,
    /// Test/example `[dev-dependencies]`.
    Dev,
}

impl DependencyKind {
    /// Parse a strict dependency kind.
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "normal" => Some(Self::Normal),
            "build" => Some(Self::Build),
            "dev" => Some(Self::Dev),
            _ => None,
        }
    }

    /// Canonical wire label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Build => "build",
            Self::Dev => "dev",
        }
    }
}

/// Typed canonical node record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanonicalNodeRecord {
    /// Stable crate/package identity.
    pub id: String,
    /// Owning architecture layer.
    pub layer: ArchLayer,
    /// Declared optional aliases canonicalized into `id`.
    pub aliases: Vec<String>,
    /// Repository-relative provenance string (e.g. `crates/fs-motion/Cargo.toml`).
    pub provenance: String,
}

/// Typed canonical crate-edge record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanonicalEdgeRecord {
    /// Source crate identity.
    pub source: String,
    /// Target crate identity.
    pub target: String,
    /// Cargo dependency kind.
    pub kind: DependencyKind,
    /// Optional Cargo `cfg(...)` target predicate.
    pub target_cfg: Option<String>,
    /// Explicitly enabled features (sorted & deduplicated in canonical form).
    pub features: Vec<String>,
    /// Provenance attribution for this edge.
    pub provenance: String,
}

/// Explicit forbidden same-layer lateral pair `(source, target)`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ForbiddenLateralRule {
    /// Forbidden source crate.
    pub source: String,
    /// Forbidden target crate.
    pub target: String,
}

/// Complete typed crate-edge manifest graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanonicalManifestGraph {
    /// Schema version string (`SCHEMA_VERSION_V2`).
    pub schema_version: String,
    /// Owning bead identifier.
    pub bead_id: String,
    /// Repository-relative provenance anchor.
    pub provenance: String,
    /// Declared nodes.
    pub nodes: Vec<CanonicalNodeRecord>,
    /// Declared directed edges.
    pub edges: Vec<CanonicalEdgeRecord>,
    /// Explicit forbidden lateral pairs (e.g. `fs-couple -> fs-solid`, `fs-contact -> fs-mbd`).
    pub forbidden_lateral: Vec<ForbiddenLateralRule>,
}

/// Execution budget caps for bounded evaluation and redacted log emission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GateBudget {
    /// Maximum node/edge inspection work units admitted.
    pub max_work_units: usize,
    /// Maximum serialized log byte budget.
    pub max_log_bytes: usize,
}

impl Default for GateBudget {
    fn default() -> Self {
        Self {
            max_work_units: DEFAULT_WORK_BUDGET,
            max_log_bytes: DEFAULT_MAX_LOG_BYTES,
        }
    }
}

/// Evaluation options controlling strict canonical ordering enforcement and logging metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GateOptions {
    /// Phase slug for structured logs (e.g. `"e0b"`).
    pub phase_id: String,
    /// Semantic case slug (e.g. `"e0b.manifest_cycle_gate"`).
    pub case_id: String,
    /// Stage label (e.g. `"positive_dag"` or `"hostile_cycle"`).
    pub stage_id: String,
    /// Attempt number (`>= 1`).
    pub attempt_id: u32,
    /// Deterministic seed recorded in receipt/log.
    pub seed: u64,
    /// When true, refuses non-canonical ordering or un-resolved aliases instead of normalizing.
    pub require_already_canonical: bool,
    /// Bounded resource limits.
    pub budget: GateBudget,
    /// Repository-relative reproduction command recorded in redacted log.
    pub repro_command: String,
}

impl Default for GateOptions {
    fn default() -> Self {
        Self {
            phase_id: "e0b".to_string(),
            case_id: "e0b.manifest_cycle_gate".to_string(),
            stage_id: "evaluate".to_string(),
            attempt_id: 1,
            seed: 0,
            require_already_canonical: false,
            budget: GateBudget::default(),
            repro_command: "cargo test --locked --offline --release -p xtask --test manifest_cycle_gate_e0b".to_string(),
        }
    }
}

/// Frozen stable refusal codes for the manifest cycle gate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ManifestGateError {
    /// Input exceeded byte cap or was malformed/truncated JSON.
    MalformedFixture(String),
    /// Schema version string is syntactically malformed.
    MalformedVersion(String),
    /// Schema version is unsupported or incompatible (migration required or unknown major).
    IncompatibleSchema {
        /// Offered schema string.
        offered: String,
        /// Expected schema string.
        expected: String,
    },
    /// Unknown architecture layer label.
    UnknownLayer {
        /// Node id carrying invalid layer.
        node: String,
        /// Invalid layer text.
        offered: String,
    },
    /// Invalid Cargo dependency kind label.
    InvalidDependencyKind {
        /// Source crate.
        source: String,
        /// Target crate.
        target: String,
        /// Invalid kind text.
        offered: String,
    },
    /// Node ID, alias, feature, or provenance field is invalid or contains forbidden syntax.
    InvalidIdentifier {
        /// Field name.
        field: &'static str,
        /// Detail.
        detail: String,
    },
    /// Node count, edge count, alias count, or feature count exceeded hard bound.
    BoundExceeded {
        /// Bounded resource name.
        what: &'static str,
        /// Observed count.
        offered: usize,
        /// Maximum admitted count.
        limit: usize,
    },
    /// Duplicate canonical node identity.
    DuplicateNode(String),
    /// Alias maps to multiple nodes or collides with another node's canonical identity.
    AmbiguousAlias {
        /// Conflicting alias.
        alias: String,
        /// First node claiming it.
        first_owner: String,
        /// Second node claiming it.
        second_owner: String,
    },
    /// Edge references a source or target not declared in `nodes`.
    UnknownNode {
        /// Edge endpoint role (`"source"` or `"target"`).
        role: &'static str,
        /// Missing node identifier.
        node: String,
    },
    /// Self-loop edge `source == target`.
    SelfEdge {
        /// Offending node.
        node: String,
        /// Dependency kind.
        kind: DependencyKind,
    },
    /// Duplicate semantic edge `(source, target, kind, target_cfg)`.
    DuplicateEdge {
        /// Source node.
        source: String,
        /// Target node.
        target: String,
        /// Dependency kind.
        kind: DependencyKind,
    },
    /// Forbidden upward layer dependency (`L_low -> L_high`).
    ForbiddenUpwardLayer {
        /// Source node.
        source: String,
        /// Source layer.
        source_layer: ArchLayer,
        /// Target node.
        target: String,
        /// Target layer.
        target_layer: ArchLayer,
    },
    /// Forbidden lateral dependency (`L4 <-> L5` or explicit `forbidden_lateral` rule).
    ForbiddenLateralEdge {
        /// Source node.
        source: String,
        /// Target node.
        target: String,
        /// Reason detail.
        reason: &'static str,
    },
    /// Input violated strict canonical ordering or contained un-resolved aliases.
    NonCanonicalOrder(String),
    /// Directed dependency cycle detected with deterministic canonical witness.
    DirectedCycle {
        /// Lexicographically minimal rotated elementary cycle `[n0, n1, ..., n0]`.
        witness: Vec<String>,
        /// Total distinct elementary cycles discovered within bound.
        cycle_count: usize,
    },
    /// Work-unit budget exhausted before completion (no partial publication).
    WorkBudgetExceeded {
        /// Consumed work units.
        consumed: usize,
        /// Admitted budget.
        limit: usize,
    },
    /// Redacted structured log exceeded `max_log_bytes` (no partial publication).
    OutputBudgetExceeded {
        /// Required log bytes.
        bytes: usize,
        /// Admitted limit.
        limit: usize,
    },
    /// Cooperative cancellation observed (no partial publication).
    Cancelled,
    /// Independent replay verification detected tamper, drift, or missing evidence.
    ReplayTamper(String),
}

impl ManifestGateError {
    /// Frozen machine-readable refusal code string.
    #[must_use]
    pub const fn reason_code(&self) -> &'static str {
        match self {
            Self::MalformedFixture(_) => "REFUSED_MALFORMED_FIXTURE",
            Self::MalformedVersion(_) => "REFUSED_MALFORMED_VERSION",
            Self::IncompatibleSchema { .. } => "REFUSED_INCOMPATIBLE_SCHEMA",
            Self::UnknownLayer { .. } => "REFUSED_UNKNOWN_LAYER",
            Self::InvalidDependencyKind { .. } => "REFUSED_INVALID_DEPENDENCY_KIND",
            Self::InvalidIdentifier { .. } => "REFUSED_INVALID_IDENTIFIER",
            Self::BoundExceeded { .. } => "REFUSED_BOUND_EXCEEDED",
            Self::DuplicateNode(_) => "REFUSED_DUPLICATE_NODE",
            Self::AmbiguousAlias { .. } => "REFUSED_AMBIGUOUS_ALIAS",
            Self::UnknownNode { .. } => "REFUSED_UNKNOWN_NODE",
            Self::SelfEdge { .. } => "REFUSED_SELF_EDGE",
            Self::DuplicateEdge { .. } => "REFUSED_DUPLICATE_EDGE",
            Self::ForbiddenUpwardLayer { .. } => "REFUSED_FORBIDDEN_UPWARD_LAYER",
            Self::ForbiddenLateralEdge { .. } => "REFUSED_FORBIDDEN_LATERAL_EDGE",
            Self::NonCanonicalOrder(_) => "REFUSED_NONCANONICAL_ORDER",
            Self::DirectedCycle { .. } => "REFUSED_DIRECTED_CYCLE",
            Self::WorkBudgetExceeded { .. } => "REFUSED_WORK_BUDGET_EXCEEDED",
            Self::OutputBudgetExceeded { .. } => "REFUSED_OUTPUT_BUDGET_EXCEEDED",
            Self::Cancelled => "REFUSED_CANCELLED",
            Self::ReplayTamper(_) => "REFUSED_REPLAY_TAMPER",
        }
    }
}

impl fmt::Display for ManifestGateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {self:?}", self.reason_code())
    }
}

impl std::error::Error for ManifestGateError {}

/// Terminal receipt emitted for an evaluated canonical manifest graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestGateReceipt {
    /// Schema version of the evaluated graph.
    pub schema_version: String,
    /// BLAKE3 hex content identity of `canonical_bytes` (64 lowercase hex chars).
    pub graph_content_id: String,
    /// Canonical deterministic JSON bytes of the normalized graph.
    pub canonical_bytes: Vec<u8>,
    /// Number of declared nodes.
    pub node_count: usize,
    /// Number of declared edges.
    pub edge_count: usize,
    /// Deterministic Kahn topological order (dependencies precede dependents) when acyclic.
    pub topological_order: Vec<String>,
    /// Stable verdict reason code (`"ADMITTED_ACYCLIC_DAG"` or refusal code).
    pub reason_code: &'static str,
    /// Bounded canonical cycle witness when a cycle was detected.
    pub cycle_witness: Option<Vec<String>>,
    /// First divergence diagnostic when refused.
    pub first_divergence: Option<String>,
    /// Ranked deterministic repair suggestions when refused.
    pub ranked_repairs: Vec<String>,
    /// Work units consumed during bounded evaluation.
    pub work_units_consumed: usize,
    /// Always `false`: governance mechanics never claim scientific correctness of domains.
    pub scientific_claim_authority: bool,
    /// Redacted, bounded, deterministic single-line JSON log record.
    pub structured_log_json: String,
}

// ---------------------------------------------------------------------------
// Minimal zero-dependency deterministic JSON parser (for standalone fixture loading)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum JVal {
    Null,
    Bool(bool),
    Str(String),
    Arr(Vec<JVal>),
    Obj(BTreeMap<String, JVal>),
}

struct JParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> JParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
            depth: 0,
        }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_root(mut self) -> Result<JVal, ManifestGateError> {
        let val = self.parse_value()?;
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(ManifestGateError::MalformedFixture(
                "trailing bytes after JSON root".into(),
            ));
        }
        Ok(val)
    }

    fn parse_value(&mut self) -> Result<JVal, ManifestGateError> {
        self.skip_ws();
        self.depth += 1;
        if self.depth > 32 {
            return Err(ManifestGateError::MalformedFixture(
                "JSON nesting depth exceeded".into(),
            ));
        }
        let res = match self.bytes.get(self.pos).copied() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => self.parse_str().map(JVal::Str),
            Some(b'n') => self.expect_lit(b"null").map(|()| JVal::Null),
            Some(b't') => self.expect_lit(b"true").map(|()| JVal::Bool(true)),
            Some(b'f') => self.expect_lit(b"false").map(|()| JVal::Bool(false)),
            Some(ch) => Err(ManifestGateError::MalformedFixture(format!(
                "unexpected JSON token byte 0x{ch:02x} at offset {}",
                self.pos
            ))),
            None => Err(ManifestGateError::MalformedFixture(
                "unexpected EOF in JSON fixture".into(),
            )),
        };
        self.depth -= 1;
        res
    }

    fn expect_lit(&mut self, lit: &[u8]) -> Result<(), ManifestGateError> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(ManifestGateError::MalformedFixture(
                "malformed JSON literal".into(),
            ))
        }
    }

    fn parse_str(&mut self) -> Result<String, ManifestGateError> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(ManifestGateError::MalformedFixture("expected '\"'".into()));
        }
        self.pos += 1;
        let mut out = String::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self.bytes.get(self.pos).copied().ok_or_else(|| {
                        ManifestGateError::MalformedFixture("truncated string escape".into())
                    })?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        _ => {
                            return Err(ManifestGateError::MalformedFixture(
                                "unsupported JSON escape sequence".into(),
                            ));
                        }
                    }
                }
                0x00..=0x1F => {
                    return Err(ManifestGateError::MalformedFixture(
                        "unescaped control character in JSON string".into(),
                    ));
                }
                _ => {
                    // Copy full UTF-8 sequence starting at pos - 1.
                    let start = self.pos - 1;
                    let s = std::str::from_utf8(&self.bytes[start..]).map_err(|_| {
                        ManifestGateError::MalformedFixture("invalid UTF-8 in JSON string".into())
                    })?;
                    let ch = s.chars().next().ok_or_else(|| {
                        ManifestGateError::MalformedFixture("truncated UTF-8 char".into())
                    })?;
                    out.push(ch);
                    self.pos = start + ch.len_utf8();
                }
            }
        }
        Err(ManifestGateError::MalformedFixture(
            "unterminated JSON string".into(),
        ))
    }

    fn parse_arr(&mut self) -> Result<JVal, ManifestGateError> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            return Ok(JVal::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.bytes.get(self.pos).copied() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JVal::Arr(items));
                }
                _ => {
                    return Err(ManifestGateError::MalformedFixture(
                        "expected ',' or ']' in JSON array".into(),
                    ));
                }
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JVal, ManifestGateError> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Ok(JVal::Obj(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_str()?;
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return Err(ManifestGateError::MalformedFixture(
                    "expected ':' after JSON object key".into(),
                ));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            if map.insert(key.clone(), val).is_some() {
                return Err(ManifestGateError::MalformedFixture(format!(
                    "duplicate JSON key {key:?}"
                )));
            }
            self.skip_ws();
            match self.bytes.get(self.pos).copied() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JVal::Obj(map));
                }
                _ => {
                    return Err(ManifestGateError::MalformedFixture(
                        "expected ',' or '}' in JSON object".into(),
                    ));
                }
            }
        }
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {}
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn as_obj<'a>(v: &'a JVal, ctx: &str) -> Result<&'a BTreeMap<String, JVal>, ManifestGateError> {
    match v {
        JVal::Obj(m) => Ok(m),
        _ => Err(ManifestGateError::MalformedFixture(format!(
            "{ctx} must be a JSON object"
        ))),
    }
}

fn as_arr<'a>(v: &'a JVal, ctx: &str) -> Result<&'a [JVal], ManifestGateError> {
    match v {
        JVal::Arr(a) => Ok(a),
        _ => Err(ManifestGateError::MalformedFixture(format!(
            "{ctx} must be a JSON array"
        ))),
    }
}

fn as_str<'a>(v: &'a JVal, ctx: &str) -> Result<&'a str, ManifestGateError> {
    match v {
        JVal::Str(s) => Ok(s),
        _ => Err(ManifestGateError::MalformedFixture(format!(
            "{ctx} must be a JSON string"
        ))),
    }
}

fn req<'a>(
    obj: &'a BTreeMap<String, JVal>,
    key: &str,
    ctx: &str,
) -> Result<&'a JVal, ManifestGateError> {
    obj.get(key).ok_or_else(|| {
        ManifestGateError::MalformedFixture(format!("{ctx} is missing required field {key:?}"))
    })
}

fn check_exact_keys(
    obj: &BTreeMap<String, JVal>,
    allowed: &[&str],
    ctx: &str,
) -> Result<(), ManifestGateError> {
    let set: BTreeSet<&str> = allowed.iter().copied().collect();
    for k in obj.keys() {
        if !set.contains(k.as_str()) {
            return Err(ManifestGateError::MalformedFixture(format!(
                "{ctx} has undeclared field {k:?}"
            )));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Identifier, version, and provenance validation
// ---------------------------------------------------------------------------

fn validate_schema_version_syntax(version: &str) -> Result<(), ManifestGateError> {
    let t = version.trim();
    if t != version || t.is_empty() || !t.starts_with("frankensim.manifest-edge-graph.v") {
        return Err(ManifestGateError::MalformedVersion(format!(
            "schema_version must match frankensim.manifest-edge-graph.v<N>, got {version:?}"
        )));
    }
    let suffix = &t["frankensim.manifest-edge-graph.v".len()..];
    if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
        return Err(ManifestGateError::MalformedVersion(format!(
            "schema_version suffix must be digits, got {version:?}"
        )));
    }
    Ok(())
}

fn validate_crate_id(raw: &str, field: &'static str) -> Result<String, ManifestGateError> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > 64
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || !trimmed
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
        || !trimmed.as_bytes()[0].is_ascii_lowercase()
    {
        return Err(ManifestGateError::InvalidIdentifier {
            field,
            detail: format!("invalid crate identifier {raw:?}"),
        });
    }
    Ok(trimmed.to_string())
}

fn validate_feature_name(raw: &str) -> Result<String, ManifestGateError> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > 64
        || !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(ManifestGateError::InvalidIdentifier {
            field: "features",
            detail: format!("invalid feature identifier {raw:?}"),
        });
    }
    Ok(trimmed.to_string())
}

fn validate_relative_provenance(raw: &str, field: &'static str) -> Result<String, ManifestGateError> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > 160
        || trimmed.starts_with('/')
        || trimmed.contains('\\')
        || trimmed.contains("..")
        || trimmed.bytes().any(|b| b < 0x20 || b == 0x7F)
    {
        return Err(ManifestGateError::InvalidIdentifier {
            field,
            detail: format!("provenance must be safe repo-relative string, got {raw:?}"),
        });
    }
    Ok(trimmed.to_string())
}

/// Redact any accidental absolute path or secret-shaped token before buffering or hashing logs.
fn redact_text(raw: &str) -> String {
    let mut tokens = Vec::new();
    for tok in raw.split_whitespace() {
        let lower = tok.to_ascii_lowercase();
        if tok.starts_with('/')
            || tok.contains(":\\")
            || lower.contains("token=")
            || lower.contains("secret=")
            || lower.contains("password=")
            || lower.contains("apikey=")
            || lower.contains("bearer")
        {
            tokens.push("[REDACTED]");
        } else {
            tokens.push(tok);
        }
    }
    tokens.join(" ")
}

// ---------------------------------------------------------------------------
// Parsing (v2 strict) and Explicit Schema Migration (v1 -> v2)
// ---------------------------------------------------------------------------

/// Parse a `v2` canonical manifest graph from JSON bytes.
pub fn parse_manifest_graph_v2(bytes: &[u8]) -> Result<CanonicalManifestGraph, ManifestGateError> {
    if bytes.len() > MAX_FIXTURE_BYTES {
        return Err(ManifestGateError::BoundExceeded {
            what: "fixture_bytes",
            offered: bytes.len(),
            limit: MAX_FIXTURE_BYTES,
        });
    }
    let text = std::str::from_utf8(bytes)
        .map_err(|_| ManifestGateError::MalformedFixture("fixture is not valid UTF-8".into()))?;
    let root = JParser::new(text).parse_root()?;
    let obj = as_obj(&root, "graph")?;
    check_exact_keys(
        obj,
        &[
            "schema_version",
            "bead_id",
            "provenance",
            "nodes",
            "edges",
            "forbidden_lateral",
        ],
        "graph",
    )?;
    let schema_version = as_str(req(obj, "schema_version", "graph")?, "graph.schema_version")?;
    validate_schema_version_syntax(schema_version)?;
    if schema_version != SCHEMA_VERSION_V2 {
        return Err(ManifestGateError::IncompatibleSchema {
            offered: schema_version.to_string(),
            expected: SCHEMA_VERSION_V2.to_string(),
        });
    }
    let bead_id = validate_relative_provenance(
        as_str(req(obj, "bead_id", "graph")?, "graph.bead_id")?,
        "bead_id",
    )?;
    let provenance = validate_relative_provenance(
        as_str(req(obj, "provenance", "graph")?, "graph.provenance")?,
        "provenance",
    )?;

    let nodes_arr = as_arr(req(obj, "nodes", "graph")?, "graph.nodes")?;
    if nodes_arr.len() > MAX_CANONICAL_NODES {
        return Err(ManifestGateError::BoundExceeded {
            what: "nodes",
            offered: nodes_arr.len(),
            limit: MAX_CANONICAL_NODES,
        });
    }
    let mut nodes = Vec::with_capacity(nodes_arr.len());
    for (idx, nv) in nodes_arr.iter().enumerate() {
        let ctx = format!("graph.nodes[{idx}]");
        let nobj = as_obj(nv, &ctx)?;
        check_exact_keys(nobj, &["id", "layer", "aliases", "provenance"], &ctx)?;
        let raw_id = as_str(req(nobj, "id", &ctx)?, &format!("{ctx}.id"))?;
        let raw_layer = as_str(req(nobj, "layer", &ctx)?, &format!("{ctx}.layer"))?;
        let layer = ArchLayer::parse(raw_layer).ok_or_else(|| ManifestGateError::UnknownLayer {
            node: raw_id.trim().to_string(),
            offered: raw_layer.to_string(),
        })?;
        let aliases_arr = match nobj.get("aliases") {
            Some(v) => as_arr(v, &format!("{ctx}.aliases"))?,
            None => &[],
        };
        if aliases_arr.len() > MAX_ALIASES_PER_NODE {
            return Err(ManifestGateError::BoundExceeded {
                what: "aliases",
                offered: aliases_arr.len(),
                limit: MAX_ALIASES_PER_NODE,
            });
        }
        let mut aliases = Vec::with_capacity(aliases_arr.len());
        for (aidx, av) in aliases_arr.iter().enumerate() {
            aliases.push(
                as_str(av, &format!("{ctx}.aliases[{aidx}]"))?.to_string(),
            );
        }
        let nprov = as_str(req(nobj, "provenance", &ctx)?, &format!("{ctx}.provenance"))?
            .to_string();
        nodes.push(CanonicalNodeRecord {
            id: raw_id.to_string(),
            layer,
            aliases,
            provenance: nprov,
        });
    }

    let edges_arr = as_arr(req(obj, "edges", "graph")?, "graph.edges")?;
    if edges_arr.len() > MAX_CANONICAL_EDGES {
        return Err(ManifestGateError::BoundExceeded {
            what: "edges",
            offered: edges_arr.len(),
            limit: MAX_CANONICAL_EDGES,
        });
    }
    let mut edges = Vec::with_capacity(edges_arr.len());
    for (idx, ev) in edges_arr.iter().enumerate() {
        let ctx = format!("graph.edges[{idx}]");
        let eobj = as_obj(ev, &ctx)?;
        check_exact_keys(
            eobj,
            &["source", "target", "kind", "target_cfg", "features", "provenance"],
            &ctx,
        )?;
        let source = as_str(req(eobj, "source", &ctx)?, &format!("{ctx}.source"))?.to_string();
        let target = as_str(req(eobj, "target", &ctx)?, &format!("{ctx}.target"))?.to_string();
        let raw_kind = as_str(req(eobj, "kind", &ctx)?, &format!("{ctx}.kind"))?;
        let kind = DependencyKind::parse(raw_kind).ok_or_else(|| {
            ManifestGateError::InvalidDependencyKind {
                source: source.clone(),
                target: target.clone(),
                offered: raw_kind.to_string(),
            }
        })?;
        let target_cfg = match eobj.get("target_cfg") {
            None | Some(JVal::Null) => None,
            Some(v) => Some(as_str(v, &format!("{ctx}.target_cfg"))?.to_string()),
        };
        let feats_arr = match eobj.get("features") {
            Some(v) => as_arr(v, &format!("{ctx}.features"))?,
            None => &[],
        };
        if feats_arr.len() > MAX_FEATURES_PER_EDGE {
            return Err(ManifestGateError::BoundExceeded {
                what: "features",
                offered: feats_arr.len(),
                limit: MAX_FEATURES_PER_EDGE,
            });
        }
        let mut features = Vec::with_capacity(feats_arr.len());
        for (fidx, fv) in feats_arr.iter().enumerate() {
            features.push(as_str(fv, &format!("{ctx}.features[{fidx}]"))?.to_string());
        }
        let eprov = as_str(req(eobj, "provenance", &ctx)?, &format!("{ctx}.provenance"))?
            .to_string();
        edges.push(CanonicalEdgeRecord {
            source,
            target,
            kind,
            target_cfg,
            features,
            provenance: eprov,
        });
    }

    let mut forbidden_lateral = Vec::new();
    if let Some(fv) = obj.get("forbidden_lateral") {
        let farr = as_arr(fv, "graph.forbidden_lateral")?;
        if farr.len() > MAX_CANONICAL_EDGES {
            return Err(ManifestGateError::BoundExceeded {
                what: "forbidden_lateral",
                offered: farr.len(),
                limit: MAX_CANONICAL_EDGES,
            });
        }
        for (idx, rv) in farr.iter().enumerate() {
            let ctx = format!("graph.forbidden_lateral[{idx}]");
            let robj = as_obj(rv, &ctx)?;
            check_exact_keys(robj, &["source", "target"], &ctx)?;
            forbidden_lateral.push(ForbiddenLateralRule {
                source: as_str(req(robj, "source", &ctx)?, &format!("{ctx}.source"))?.to_string(),
                target: as_str(req(robj, "target", &ctx)?, &format!("{ctx}.target"))?.to_string(),
            });
        }
    }

    Ok(CanonicalManifestGraph {
        schema_version: schema_version.to_string(),
        bead_id,
        provenance,
        nodes,
        edges,
        forbidden_lateral,
    })
}

/// Explicitly migrate a frozen `v1` fixture (`SCHEMA_VERSION_V1`) into `SCHEMA_VERSION_V2`,
/// preserving exact node layers, aliases, target predicates, and feature sets.
/// Refuses non-`v1` or malformed schemas instead of silently rewriting.
pub fn migrate_v1_to_v2(bytes: &[u8]) -> Result<CanonicalManifestGraph, ManifestGateError> {
    if bytes.len() > MAX_FIXTURE_BYTES {
        return Err(ManifestGateError::BoundExceeded {
            what: "fixture_bytes",
            offered: bytes.len(),
            limit: MAX_FIXTURE_BYTES,
        });
    }
    let text = std::str::from_utf8(bytes)
        .map_err(|_| ManifestGateError::MalformedFixture("v1 fixture is not valid UTF-8".into()))?;
    let root = JParser::new(text).parse_root()?;
    let obj = as_obj(&root, "v1_graph")?;
    check_exact_keys(
        obj,
        &[
            "schema_version",
            "bead_id",
            "provenance",
            "crates",
            "edges",
            "forbidden_lateral",
        ],
        "v1_graph",
    )?;
    let schema_version = as_str(
        req(obj, "schema_version", "v1_graph")?,
        "v1_graph.schema_version",
    )?;
    validate_schema_version_syntax(schema_version)?;
    if schema_version != SCHEMA_VERSION_V1 {
        return Err(ManifestGateError::IncompatibleSchema {
            offered: schema_version.to_string(),
            expected: SCHEMA_VERSION_V1.to_string(),
        });
    }
    let bead_id = validate_relative_provenance(
        as_str(req(obj, "bead_id", "v1_graph")?, "v1_graph.bead_id")?,
        "bead_id",
    )?;
    let orig_prov = validate_relative_provenance(
        as_str(req(obj, "provenance", "v1_graph")?, "v1_graph.provenance")?,
        "provenance",
    )?;

    let crates_arr = as_arr(req(obj, "crates", "v1_graph")?, "v1_graph.crates")?;
    if crates_arr.len() > MAX_CANONICAL_NODES {
        return Err(ManifestGateError::BoundExceeded {
            what: "nodes",
            offered: crates_arr.len(),
            limit: MAX_CANONICAL_NODES,
        });
    }
    let mut nodes = Vec::with_capacity(crates_arr.len());
    for (idx, cv) in crates_arr.iter().enumerate() {
        let ctx = format!("v1_graph.crates[{idx}]");
        let cobj = as_obj(cv, &ctx)?;
        check_exact_keys(cobj, &["crate_id", "owning_layer", "aliases", "provenance"], &ctx)?;
        let cid = as_str(req(cobj, "crate_id", &ctx)?, &format!("{ctx}.crate_id"))?;
        let raw_layer = as_str(req(cobj, "owning_layer", &ctx)?, &format!("{ctx}.owning_layer"))?;
        let layer = ArchLayer::parse(raw_layer).ok_or_else(|| ManifestGateError::UnknownLayer {
            node: cid.trim().to_string(),
            offered: raw_layer.to_string(),
        })?;
        let aliases = match cobj.get("aliases") {
            Some(v) => {
                let arr = as_arr(v, &format!("{ctx}.aliases"))?;
                if arr.len() > MAX_ALIASES_PER_NODE {
                    return Err(ManifestGateError::BoundExceeded {
                        what: "aliases",
                        offered: arr.len(),
                        limit: MAX_ALIASES_PER_NODE,
                    });
                }
                arr.iter()
                    .enumerate()
                    .map(|(i, a)| as_str(a, &format!("{ctx}.aliases[{i}]")).map(str::to_string))
                    .collect::<Result<Vec<_>, _>>()?
            }
            None => Vec::new(),
        };
        let nprov = as_str(req(cobj, "provenance", &ctx)?, &format!("{ctx}.provenance"))?
            .to_string();
        nodes.push(CanonicalNodeRecord {
            id: cid.to_string(),
            layer,
            aliases,
            provenance: nprov,
        });
    }

    let edges_arr = as_arr(req(obj, "edges", "v1_graph")?, "v1_graph.edges")?;
    if edges_arr.len() > MAX_CANONICAL_EDGES {
        return Err(ManifestGateError::BoundExceeded {
            what: "edges",
            offered: edges_arr.len(),
            limit: MAX_CANONICAL_EDGES,
        });
    }
    let mut edges = Vec::with_capacity(edges_arr.len());
    for (idx, ev) in edges_arr.iter().enumerate() {
        let ctx = format!("v1_graph.edges[{idx}]");
        let eobj = as_obj(ev, &ctx)?;
        check_exact_keys(
            eobj,
            &["from", "to", "dep_kind", "target_cfg", "enabled_features", "provenance"],
            &ctx,
        )?;
        let source = as_str(req(eobj, "from", &ctx)?, &format!("{ctx}.from"))?.to_string();
        let target = as_str(req(eobj, "to", &ctx)?, &format!("{ctx}.to"))?.to_string();
        let raw_kind = as_str(req(eobj, "dep_kind", &ctx)?, &format!("{ctx}.dep_kind"))?;
        let kind = DependencyKind::parse(raw_kind).ok_or_else(|| {
            ManifestGateError::InvalidDependencyKind {
                source: source.clone(),
                target: target.clone(),
                offered: raw_kind.to_string(),
            }
        })?;
        let target_cfg = match eobj.get("target_cfg") {
            None | Some(JVal::Null) => None,
            Some(v) => Some(as_str(v, &format!("{ctx}.target_cfg"))?.to_string()),
        };
        let features = match eobj.get("enabled_features") {
            Some(v) => {
                let arr = as_arr(v, &format!("{ctx}.enabled_features"))?;
                if arr.len() > MAX_FEATURES_PER_EDGE {
                    return Err(ManifestGateError::BoundExceeded {
                        what: "features",
                        offered: arr.len(),
                        limit: MAX_FEATURES_PER_EDGE,
                    });
                }
                arr.iter()
                    .enumerate()
                    .map(|(i, f)| {
                        as_str(f, &format!("{ctx}.enabled_features[{i}]")).map(str::to_string)
                    })
                    .collect::<Result<Vec<_>, _>>()?
            }
            None => Vec::new(),
        };
        let eprov = as_str(req(eobj, "provenance", &ctx)?, &format!("{ctx}.provenance"))?
            .to_string();
        edges.push(CanonicalEdgeRecord {
            source,
            target,
            kind,
            target_cfg,
            features,
            provenance: eprov,
        });
    }

    let mut forbidden_lateral = Vec::new();
    if let Some(fv) = obj.get("forbidden_lateral") {
        let farr = as_arr(fv, "v1_graph.forbidden_lateral")?;
        if farr.len() > MAX_CANONICAL_EDGES {
            return Err(ManifestGateError::BoundExceeded {
                what: "forbidden_lateral",
                offered: farr.len(),
                limit: MAX_CANONICAL_EDGES,
            });
        }
        for (idx, rv) in farr.iter().enumerate() {
            let ctx = format!("v1_graph.forbidden_lateral[{idx}]");
            let robj = as_obj(rv, &ctx)?;
            check_exact_keys(robj, &["source", "target"], &ctx)?;
            forbidden_lateral.push(ForbiddenLateralRule {
                source: as_str(req(robj, "source", &ctx)?, &format!("{ctx}.source"))?.to_string(),
                target: as_str(req(robj, "target", &ctx)?, &format!("{ctx}.target"))?.to_string(),
            });
        }
    }

    Ok(CanonicalManifestGraph {
        schema_version: SCHEMA_VERSION_V2.to_string(),
        bead_id,
        provenance: orig_prov,
        nodes,
        edges,
        forbidden_lateral,
    })
}

// ---------------------------------------------------------------------------
// Canonicalization, Serialization, Content Identity & Cycle Witnessing
// ---------------------------------------------------------------------------

/// Serialize an already-canonicalized graph to deterministic minimal JSON bytes.
#[must_use]
pub fn serialize_canonical_json(graph: &CanonicalManifestGraph) -> Vec<u8> {
    let mut s = String::with_capacity(2048);
    s.push_str("{\"bead_id\":");
    s.push_str(&json_escape(&graph.bead_id));
    s.push_str(",\"edges\":[");
    for (i, e) in graph.edges.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str("{\"features\":[");
        for (fi, feat) in e.features.iter().enumerate() {
            if fi > 0 {
                s.push(',');
            }
            s.push_str(&json_escape(feat));
        }
        s.push_str("],\"kind\":");
        s.push_str(&json_escape(e.kind.as_str()));
        s.push_str(",\"provenance\":");
        s.push_str(&json_escape(&e.provenance));
        s.push_str(",\"source\":");
        s.push_str(&json_escape(&e.source));
        s.push_str(",\"target\":");
        s.push_str(&json_escape(&e.target));
        s.push_str(",\"target_cfg\":");
        match &e.target_cfg {
            Some(cfg) => s.push_str(&json_escape(cfg)),
            None => s.push_str("null"),
        }
        s.push('}');
    }
    s.push_str("],\"forbidden_lateral\":[");
    for (i, r) in graph.forbidden_lateral.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str("{\"source\":");
        s.push_str(&json_escape(&r.source));
        s.push_str(",\"target\":");
        s.push_str(&json_escape(&r.target));
        s.push('}');
    }
    s.push_str("],\"nodes\":[");
    for (i, n) in graph.nodes.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str("{\"aliases\":[");
        for (ai, al) in n.aliases.iter().enumerate() {
            if ai > 0 {
                s.push(',');
            }
            s.push_str(&json_escape(al));
        }
        s.push_str("],\"id\":");
        s.push_str(&json_escape(&n.id));
        s.push_str(",\"layer\":");
        s.push_str(&json_escape(n.layer.as_str()));
        s.push_str(",\"provenance\":");
        s.push_str(&json_escape(&n.provenance));
        s.push('}');
    }
    s.push_str("],\"provenance\":");
    s.push_str(&json_escape(&graph.provenance));
    s.push_str(",\"schema_version\":");
    s.push_str(&json_escape(&graph.schema_version));
    s.push('}');
    s.into_bytes()
}

fn hex_blake3(bytes: &[u8]) -> String {
    let digest = hash_bytes(bytes);
    let mut out = String::with_capacity(64);
    for b in digest.as_bytes() {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn charge_work(
    work: &mut usize,
    limit: usize,
    delta: usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(), ManifestGateError> {
    if cancelled() {
        return Err(ManifestGateError::Cancelled);
    }
    *work = work.saturating_add(delta);
    if *work > limit {
        return Err(ManifestGateError::WorkBudgetExceeded {
            consumed: *work,
            limit,
        });
    }
    Ok(())
}

/// Canonicalize a manifest graph (validating identifiers, bounds, aliases, duplicates,
/// unknown nodes, self-edges, and optionally enforcing pre-existing canonical ordering).
pub fn canonicalize_graph(
    input: &CanonicalManifestGraph,
    require_already_canonical: bool,
    budget: GateBudget,
    work: &mut usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(CanonicalManifestGraph, Vec<u8>, String), ManifestGateError> {
    charge_work(work, budget.max_work_units, 1, cancelled)?;
    validate_schema_version_syntax(&input.schema_version)?;
    if input.schema_version != SCHEMA_VERSION_V2 {
        return Err(ManifestGateError::IncompatibleSchema {
            offered: input.schema_version.clone(),
            expected: SCHEMA_VERSION_V2.to_string(),
        });
    }
    let bead_id = validate_relative_provenance(&input.bead_id, "bead_id")?;
    let provenance = validate_relative_provenance(&input.provenance, "provenance")?;
    if input.nodes.len() > MAX_CANONICAL_NODES {
        return Err(ManifestGateError::BoundExceeded {
            what: "nodes",
            offered: input.nodes.len(),
            limit: MAX_CANONICAL_NODES,
        });
    }
    if input.edges.len() > MAX_CANONICAL_EDGES {
        return Err(ManifestGateError::BoundExceeded {
            what: "edges",
            offered: input.edges.len(),
            limit: MAX_CANONICAL_EDGES,
        });
    }

    // 1. Validate nodes and build unambiguous canonical ID + alias resolution map.
    let mut node_map: BTreeMap<String, CanonicalNodeRecord> = BTreeMap::new();
    let mut alias_to_id: BTreeMap<String, String> = BTreeMap::new();
    let mut input_node_ids = Vec::with_capacity(input.nodes.len());

    for n in &input.nodes {
        charge_work(work, budget.max_work_units, 1, cancelled)?;
        let id = validate_crate_id(&n.id, "node.id")?;
        if require_already_canonical && id != n.id {
            return Err(ManifestGateError::NonCanonicalOrder(format!(
                "node id {:?} contains non-canonical whitespace",
                n.id
            )));
        }
        let nprov = validate_relative_provenance(&n.provenance, "node.provenance")?;
        if n.aliases.len() > MAX_ALIASES_PER_NODE {
            return Err(ManifestGateError::BoundExceeded {
                what: "aliases",
                offered: n.aliases.len(),
                limit: MAX_ALIASES_PER_NODE,
            });
        }
        let mut canon_aliases = Vec::with_capacity(n.aliases.len());
        let mut seen_local = BTreeSet::new();
        for raw_al in &n.aliases {
            let al = validate_crate_id(raw_al, "node.aliases")?;
            if al == id {
                return Err(ManifestGateError::AmbiguousAlias {
                    alias: al,
                    first_owner: id.clone(),
                    second_owner: id.clone(),
                });
            }
            if !seen_local.insert(al.clone()) {
                return Err(ManifestGateError::AmbiguousAlias {
                    alias: al,
                    first_owner: id.clone(),
                    second_owner: id.clone(),
                });
            }
            canon_aliases.push(al);
        }
        let mut sorted_aliases = canon_aliases.clone();
        sorted_aliases.sort();
        if require_already_canonical && sorted_aliases != n.aliases {
            return Err(ManifestGateError::NonCanonicalOrder(format!(
                "aliases for node {id} are not canonically sorted"
            )));
        }
        if node_map
            .insert(
                id.clone(),
                CanonicalNodeRecord {
                    id: id.clone(),
                    layer: n.layer,
                    aliases: sorted_aliases,
                    provenance: nprov,
                },
            )
            .is_some()
        {
            return Err(ManifestGateError::DuplicateNode(id));
        }
        input_node_ids.push(id);
    }

    // Check strict node ordering if requested.
    if require_already_canonical {
        let mut sorted_ids = input_node_ids.clone();
        sorted_ids.sort();
        if sorted_ids != input_node_ids {
            return Err(ManifestGateError::NonCanonicalOrder(
                "nodes are not in canonical lexicographic order".into(),
            ));
        }
    }

    // Verify aliases never collide with each other or with any canonical node ID.
    for (owner, node) in &node_map {
        for al in &node.aliases {
            if let Some(existing_node) = node_map.get(al) {
                return Err(ManifestGateError::AmbiguousAlias {
                    alias: al.clone(),
                    first_owner: existing_node.id.clone(),
                    second_owner: owner.clone(),
                });
            }
            if let Some(prev_owner) = alias_to_id.insert(al.clone(), owner.clone()) {
                return Err(ManifestGateError::AmbiguousAlias {
                    alias: al.clone(),
                    first_owner: prev_owner,
                    second_owner: owner.clone(),
                });
            }
        }
    }

    let resolve_endpoint = |raw: &str, role: &'static str| -> Result<String, ManifestGateError> {
        let trimmed = raw.trim();
        if require_already_canonical && trimmed != raw {
            return Err(ManifestGateError::NonCanonicalOrder(format!(
                "edge {role} {raw:?} contains non-canonical whitespace"
            )));
        }
        let cid = validate_crate_id(trimmed, role)?;
        if node_map.contains_key(&cid) {
            return Ok(cid);
        }
        if let Some(canon) = alias_to_id.get(&cid) {
            if require_already_canonical {
                return Err(ManifestGateError::NonCanonicalOrder(format!(
                    "edge {role} uses unresolved alias {cid:?} instead of {canon:?}"
                )));
            }
            return Ok(canon.clone());
        }
        Err(ManifestGateError::UnknownNode { role, node: cid })
    };

    // 2. Canonicalize & validate edges.
    type EdgeIdentityKey = (String, String, DependencyKind, Option<String>);
    let mut seen_edges: BTreeSet<EdgeIdentityKey> = BTreeSet::new();
    let mut canon_edges = Vec::with_capacity(input.edges.len());

    for e in &input.edges {
        charge_work(work, budget.max_work_units, 1, cancelled)?;
        let source = resolve_endpoint(&e.source, "source")?;
        let target = resolve_endpoint(&e.target, "target")?;
        if source == target {
            return Err(ManifestGateError::SelfEdge {
                node: source,
                kind: e.kind,
            });
        }
        let target_cfg = match &e.target_cfg {
            None => None,
            Some(c) => {
                let ct = c.trim();
                if ct.is_empty() || ct.len() > 128 || ct.bytes().any(|b| b < 0x20 || b == 0x7F) {
                    return Err(ManifestGateError::InvalidIdentifier {
                        field: "target_cfg",
                        detail: format!("invalid target_cfg {c:?}"),
                    });
                }
                if require_already_canonical && ct != c {
                    return Err(ManifestGateError::NonCanonicalOrder(
                        "target_cfg contains non-canonical whitespace".into(),
                    ));
                }
                Some(ct.to_string())
            }
        };
        if e.features.len() > MAX_FEATURES_PER_EDGE {
            return Err(ManifestGateError::BoundExceeded {
                what: "features",
                offered: e.features.len(),
                limit: MAX_FEATURES_PER_EDGE,
            });
        }
        let mut feat_set = BTreeSet::new();
        for f in &e.features {
            feat_set.insert(validate_feature_name(f)?);
        }
        let features: Vec<String> = feat_set.into_iter().collect();
        if require_already_canonical && features != e.features {
            return Err(ManifestGateError::NonCanonicalOrder(format!(
                "features on {source} -> {target} are not canonically sorted/deduplicated"
            )));
        }
        let eprov = validate_relative_provenance(&e.provenance, "edge.provenance")?;
        let key = (source.clone(), target.clone(), e.kind, target_cfg.clone());
        if !seen_edges.insert(key) {
            return Err(ManifestGateError::DuplicateEdge {
                source,
                target,
                kind: e.kind,
            });
        }
        canon_edges.push(CanonicalEdgeRecord {
            source,
            target,
            kind: e.kind,
            target_cfg,
            features,
            provenance: eprov,
        });
    }

    let edge_sort_key = |e: &CanonicalEdgeRecord| {
        (
            e.source.clone(),
            e.target.clone(),
            e.kind,
            e.target_cfg.clone(),
        )
    };
    let mut sorted_edges = canon_edges.clone();
    sorted_edges.sort_by_key(edge_sort_key);
    if require_already_canonical {
        let raw_keys: Vec<_> = canon_edges.iter().map(edge_sort_key).collect();
        let sorted_keys: Vec<_> = sorted_edges.iter().map(edge_sort_key).collect();
        if raw_keys != sorted_keys {
            return Err(ManifestGateError::NonCanonicalOrder(
                "edges are not in canonical sorted order".into(),
            ));
        }
    }

    // 3. Canonicalize forbidden_lateral rules (resolving declared aliases and enforcing strict canonical order if requested).
    if input.forbidden_lateral.len() > MAX_CANONICAL_EDGES {
        return Err(ManifestGateError::BoundExceeded {
            what: "forbidden_lateral",
            offered: input.forbidden_lateral.len(),
            limit: MAX_CANONICAL_EDGES,
        });
    }
    let mut forbidden_set = BTreeSet::new();
    let mut raw_forbidden = Vec::with_capacity(input.forbidden_lateral.len());
    for r in &input.forbidden_lateral {
        charge_work(work, budget.max_work_units, 1, cancelled)?;
        let src_id = validate_crate_id(&r.source, "forbidden_lateral.source")?;
        let dst_id = validate_crate_id(&r.target, "forbidden_lateral.target")?;
        if require_already_canonical && (src_id != r.source || dst_id != r.target) {
            return Err(ManifestGateError::NonCanonicalOrder(
                "forbidden_lateral entry contains non-canonical whitespace".into(),
            ));
        }
        let src = if let Some(canon) = alias_to_id.get(&src_id) {
            if require_already_canonical {
                return Err(ManifestGateError::NonCanonicalOrder(format!(
                    "forbidden_lateral source uses unresolved alias {src_id:?} instead of {canon:?}"
                )));
            }
            canon.clone()
        } else {
            src_id
        };
        let dst = if let Some(canon) = alias_to_id.get(&dst_id) {
            if require_already_canonical {
                return Err(ManifestGateError::NonCanonicalOrder(format!(
                    "forbidden_lateral target uses unresolved alias {dst_id:?} instead of {canon:?}"
                )));
            }
            canon.clone()
        } else {
            dst_id
        };
        let rule = ForbiddenLateralRule {
            source: src,
            target: dst,
        };
        raw_forbidden.push(rule.clone());
        forbidden_set.insert(rule);
    }
    let forbidden_lateral: Vec<ForbiddenLateralRule> = forbidden_set.into_iter().collect();
    if require_already_canonical && raw_forbidden != forbidden_lateral {
        return Err(ManifestGateError::NonCanonicalOrder(
            "forbidden_lateral rules are not canonically sorted/deduplicated".into(),
        ));
    }

    let canonical = CanonicalManifestGraph {
        schema_version: SCHEMA_VERSION_V2.to_string(),
        bead_id,
        provenance,
        nodes: node_map.into_values().collect(),
        edges: sorted_edges,
        forbidden_lateral,
    };
    let bytes = serialize_canonical_json(&canonical);
    let content_id = hex_blake3(&bytes);
    Ok((canonical, bytes, content_id))
}

/// Rotate a closed cycle `[v_0, v_1, ..., v_{k-1}]` (without repeated closing vertex)
/// so its lexicographically smallest node appears first, then append `v_min` at the end.
fn canonicalize_cycle_witness(cycle_open: &[String]) -> Vec<String> {
    if cycle_open.is_empty() {
        return Vec::new();
    }
    let mut min_idx = 0usize;
    for i in 1..cycle_open.len() {
        if cycle_open[i] < cycle_open[min_idx] {
            min_idx = i;
        }
    }
    let mut out = Vec::with_capacity(cycle_open.len() + 1);
    for offset in 0..cycle_open.len() {
        out.push(cycle_open[(min_idx + offset) % cycle_open.len()].clone());
    }
    out.push(cycle_open[min_idx].clone());
    out
}

/// Deterministically find the lexicographically smallest elementary directed cycle witness
/// across the entire graph (independent of node or edge insertion ordering!).
fn find_canonical_directed_cycle(
    nodes: &[CanonicalNodeRecord],
    edges: &[CanonicalEdgeRecord],
    budget: GateBudget,
    work: &mut usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Option<(Vec<String>, usize)>, ManifestGateError> {
    let mut adj: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for n in nodes {
        adj.insert(n.id.as_str(), BTreeSet::new());
    }
    for e in edges {
        if let Some(set) = adj.get_mut(e.source.as_str()) {
            set.insert(e.target.as_str());
        }
    }

    // Deterministic Kahn peel first: if every node peels cleanly, the graph is a DAG in O(V+E)!
    let mut in_deg: BTreeMap<&str, usize> = nodes.iter().map(|n| (n.id.as_str(), 0usize)).collect();
    for targets in adj.values() {
        for &t in targets {
            if let Some(d) = in_deg.get_mut(t) {
                *d += 1;
            }
        }
    }
    let mut ready: BTreeSet<&str> = in_deg
        .iter()
        .filter_map(|(&k, &d)| (d == 0).then_some(k))
        .collect();
    let mut peeled = 0usize;
    while let Some(u) = ready.pop_first() {
        charge_work(work, budget.max_work_units, 1, cancelled)?;
        peeled += 1;
        if let Some(targets) = adj.get(u) {
            for &v in targets {
                if let Some(d) = in_deg.get_mut(v) {
                    *d -= 1;
                    if *d == 0 {
                        ready.insert(v);
                    }
                }
            }
        }
    }
    if peeled == nodes.len() {
        return Ok(None);
    }

    // Graph has at least one cycle. Enumerate elementary cycles rooted at each start vertex `s`
    // restricted to vertices >= `s` in canonical lexicographic order (Johnson's ordering), so
    // every elementary cycle is discovered in its canonical min-node rotation!
    // Picking the first start vertex `s` that lies on a cycle and selecting the lexicographically
    // smallest cycle through `s` (by bounded DFS over sorted neighbors) yields the unique globally
    // lexicographically minimal canonical witness regardless of input permutation!
    let sorted_ids: Vec<&str> = nodes.iter().map(|n| n.id.as_str()).collect();
    let mut best_witness: Option<Vec<String>> = None;
    let mut total_cycles = 0usize;
    const MAX_ENUM_CYCLES: usize = 64;

    #[allow(clippy::too_many_arguments)]
    fn dfs_cycles<'a>(
        start: &'a str,
        curr: &'a str,
        adj: &BTreeMap<&'a str, BTreeSet<&'a str>>,
        path: &mut Vec<&'a str>,
        in_path: &mut BTreeSet<&'a str>,
        best: &mut Option<Vec<String>>,
        total: &mut usize,
        budget: GateBudget,
        work: &mut usize,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(), ManifestGateError> {
        charge_work(work, budget.max_work_units, 1, cancelled)?;
        if *total >= MAX_ENUM_CYCLES || path.len() >= MAX_CYCLE_WITNESS_LEN {
            return Ok(());
        }
        if let Some(neighbors) = adj.get(curr) {
            for &nxt in neighbors {
                if nxt < start {
                    continue;
                }
                if nxt == start {
                    let open: Vec<String> = path.iter().map(|s| (*s).to_string()).collect();
                    let witness = canonicalize_cycle_witness(&open);
                    *total += 1;
                    if best.as_ref().is_none_or(|b| witness < *b) {
                        *best = Some(witness);
                    }
                } else if !in_path.contains(nxt) {
                    in_path.insert(nxt);
                    path.push(nxt);
                    dfs_cycles(
                        start, nxt, adj, path, in_path, best, total, budget, work, cancelled,
                    )?;
                    path.pop();
                    in_path.remove(nxt);
                    if *total >= MAX_ENUM_CYCLES {
                        return Ok(());
                    }
                }
            }
        }
        Ok(())
    }

    for &s in &sorted_ids {
        // Once we found a cycle starting at an earlier `s_prev < s`, no cycle starting at `s`
        // can have a lexicographically smaller first vertex, though we keep counting up to bound.
        if best_witness.is_some() && total_cycles >= MAX_ENUM_CYCLES {
            break;
        }
        let mut path = vec![s];
        let mut in_path = BTreeSet::from([s]);
        dfs_cycles(
            s,
            s,
            &adj,
            &mut path,
            &mut in_path,
            &mut best_witness,
            &mut total_cycles,
            budget,
            work,
            cancelled,
        )?;
    }

    Ok(best_witness.map(|w| (w, total_cycles)))
}

/// Compute deterministic Kahn topological order where dependencies appear BEFORE dependents
/// (if `A -> B` means `A` depends on `B`, then `B` precedes `A`).
fn deterministic_topo_order(
    nodes: &[CanonicalNodeRecord],
    edges: &[CanonicalEdgeRecord],
) -> Vec<String> {
    let mut deps_remaining: BTreeMap<&str, usize> =
        nodes.iter().map(|n| (n.id.as_str(), 0usize)).collect();
    let mut rev_adj: BTreeMap<&str, BTreeSet<&str>> =
        nodes.iter().map(|n| (n.id.as_str(), BTreeSet::new())).collect();

    let mut uniq_pairs: BTreeSet<(&str, &str)> = BTreeSet::new();
    for e in edges {
        uniq_pairs.insert((e.source.as_str(), e.target.as_str()));
    }
    for (src, dst) in uniq_pairs {
        if let Some(c) = deps_remaining.get_mut(src) {
            *c += 1;
        }
        if let Some(r) = rev_adj.get_mut(dst) {
            r.insert(src);
        }
    }
    let mut ready: BTreeSet<&str> = deps_remaining
        .iter()
        .filter_map(|(&k, &d)| (d == 0).then_some(k))
        .collect();
    let mut order = Vec::with_capacity(nodes.len());
    while let Some(u) = ready.pop_first() {
        order.push(u.to_string());
        if let Some(dependents) = rev_adj.get(u) {
            for &dep in dependents {
                if let Some(c) = deps_remaining.get_mut(dep) {
                    *c -= 1;
                    if *c == 0 {
                        ready.insert(dep);
                    }
                }
            }
        }
    }
    order
}

fn format_structured_log(
    opts: &GateOptions,
    schema_version: &str,
    content_id: &str,
    node_count: usize,
    edge_count: usize,
    work_consumed: usize,
    reason_code: &str,
    cycle_witness: Option<&[String]>,
    first_divergence: Option<&str>,
    ranked_repairs: &[String],
) -> Result<String, ManifestGateError> {
    let mut s = String::with_capacity(512);
    s.push_str("{\"attempt_id\":");
    s.push_str(&opts.attempt_id.to_string());
    s.push_str(",\"budget_limit_work\":");
    s.push_str(&opts.budget.max_work_units.to_string());
    s.push_str(",\"budget_used_work\":");
    s.push_str(&work_consumed.to_string());
    s.push_str(",\"case_id\":");
    s.push_str(&json_escape(&redact_text(&opts.case_id)));
    s.push_str(",\"cycle_witness\":[");
    if let Some(w) = cycle_witness {
        for (i, n) in w.iter().take(MAX_CYCLE_WITNESS_LEN).enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&json_escape(n));
        }
    }
    s.push_str("],\"edge_count\":");
    s.push_str(&edge_count.to_string());
    s.push_str(",\"first_divergence\":");
    match first_divergence {
        Some(fd) => s.push_str(&json_escape(&redact_text(fd))),
        None => s.push_str("null"),
    }
    s.push_str(",\"graph_content_id\":");
    s.push_str(&json_escape(content_id));
    s.push_str(",\"log_schema\":");
    s.push_str(&json_escape(LOG_SCHEMA_VERSION));
    s.push_str(",\"node_count\":");
    s.push_str(&node_count.to_string());
    s.push_str(",\"phase_id\":");
    s.push_str(&json_escape(&redact_text(&opts.phase_id)));
    s.push_str(",\"ranked_repairs\":[");
    for (i, r) in ranked_repairs.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&json_escape(&redact_text(r)));
    }
    s.push_str("],\"reason_code\":");
    s.push_str(&json_escape(reason_code));
    s.push_str(",\"repro_command\":");
    s.push_str(&json_escape(&redact_text(&opts.repro_command)));
    s.push_str(",\"schema_version\":");
    s.push_str(&json_escape(schema_version));
    s.push_str(",\"scientific_claim_authority\":false,\"seed\":");
    s.push_str(&opts.seed.to_string());
    s.push_str(",\"stage_id\":");
    s.push_str(&json_escape(&redact_text(&opts.stage_id)));
    s.push('}');
    if s.len() > opts.budget.max_log_bytes {
        return Err(ManifestGateError::OutputBudgetExceeded {
            bytes: s.len(),
            limit: opts.budget.max_log_bytes,
        });
    }
    Ok(s)
}

/// Evaluate a canonical manifest graph against all schema, layer-direction, forbidden-lateral,
/// acyclicity, cancellation, and budget contracts.
///
/// On directed cycle detection, returns `Err(ManifestGateError::DirectedCycle { .. })`; callers
/// requiring the redacted refusal receipt (such as hostile-twin adjudication) may call
/// [`evaluate_manifest_graph_with_refusal_receipt`].
pub fn evaluate_manifest_graph(
    input: &CanonicalManifestGraph,
    opts: &GateOptions,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<ManifestGateReceipt, ManifestGateError> {
    let (receipt, terminal_err) =
        evaluate_manifest_graph_inner(input, opts, cancelled)?;
    if let Some(err) = terminal_err {
        return Err(err);
    }
    Ok(receipt)
}

/// Evaluate a canonical manifest graph, returning the bounded redacted receipt even for
/// semantic refusals (`DirectedCycle`, `ForbiddenUpwardLayer`, `ForbiddenLateralEdge`) alongside
/// the typed error so hostile-twin runners can audit and replay exact refusal receipts.
/// Cancellation and budget exhaustion still fail closed with no partial receipt publication.
pub fn evaluate_manifest_graph_with_refusal_receipt(
    input: &CanonicalManifestGraph,
    opts: &GateOptions,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(ManifestGateReceipt, Option<ManifestGateError>), ManifestGateError> {
    evaluate_manifest_graph_inner(input, opts, cancelled)
}

fn evaluate_manifest_graph_inner(
    input: &CanonicalManifestGraph,
    opts: &GateOptions,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(ManifestGateReceipt, Option<ManifestGateError>), ManifestGateError> {
    let mut work = 0usize;
    let (canon, bytes, content_id) = canonicalize_graph(
        input,
        opts.require_already_canonical,
        opts.budget,
        &mut work,
        cancelled,
    )?;

    let layers: BTreeMap<&str, ArchLayer> = canon
        .nodes
        .iter()
        .map(|n| (n.id.as_str(), n.layer))
        .collect();
    let forbidden_pairs: BTreeSet<(&str, &str)> = canon
        .forbidden_lateral
        .iter()
        .map(|r| (r.source.as_str(), r.target.as_str()))
        .collect();

    // 1. Layer-direction and explicit forbidden-lateral legality.
    for e in &canon.edges {
        charge_work(&mut work, opts.budget.max_work_units, 1, cancelled)?;
        let src_layer = layers[e.source.as_str()];
        let dst_layer = layers[e.target.as_str()];
        if let Err(dir_err) = src_layer.check_direction(dst_layer) {
            let err = match dir_err {
                DirectionViolation::ForbiddenUpward => ManifestGateError::ForbiddenUpwardLayer {
                    source: e.source.clone(),
                    source_layer: src_layer,
                    target: e.target.clone(),
                    target_layer: dst_layer,
                },
                DirectionViolation::ForbiddenLateralSibling => {
                    ManifestGateError::ForbiddenLateralEdge {
                        source: e.source.clone(),
                        target: e.target.clone(),
                        reason: "L4_ASCENT_L5_LUMEN_SIBLING_EDGE_FORBIDDEN",
                    }
                }
            };
            let fd = format!(
                "{}({}) -> {}({}) violates layer direction",
                e.source,
                src_layer.as_str(),
                e.target,
                dst_layer.as_str()
            );
            let repairs = vec![format!(
                "remove or invert edge {} -> {}",
                e.source, e.target
            )];
            let log = format_structured_log(
                opts,
                &canon.schema_version,
                &content_id,
                canon.nodes.len(),
                canon.edges.len(),
                work,
                err.reason_code(),
                None,
                Some(&fd),
                &repairs,
            )?;
            let rcpt = ManifestGateReceipt {
                schema_version: canon.schema_version,
                graph_content_id: content_id,
                canonical_bytes: bytes,
                node_count: canon.nodes.len(),
                edge_count: canon.edges.len(),
                topological_order: Vec::new(),
                reason_code: err.reason_code(),
                cycle_witness: None,
                first_divergence: Some(fd),
                ranked_repairs: repairs,
                work_units_consumed: work,
                scientific_claim_authority: false,
                structured_log_json: log,
            };
            return Ok((rcpt, Some(err)));
        }
        if forbidden_pairs.contains(&(e.source.as_str(), e.target.as_str())) {
            let err = ManifestGateError::ForbiddenLateralEdge {
                source: e.source.clone(),
                target: e.target.clone(),
                reason: "DECLARED_FORBIDDEN_LATERAL_PAIR",
            };
            let fd = format!("{} -> {} violates forbidden_lateral rule", e.source, e.target);
            let repairs = vec![format!("remove forbidden edge {} -> {}", e.source, e.target)];
            let log = format_structured_log(
                opts,
                &canon.schema_version,
                &content_id,
                canon.nodes.len(),
                canon.edges.len(),
                work,
                err.reason_code(),
                None,
                Some(&fd),
                &repairs,
            )?;
            let rcpt = ManifestGateReceipt {
                schema_version: canon.schema_version,
                graph_content_id: content_id,
                canonical_bytes: bytes,
                node_count: canon.nodes.len(),
                edge_count: canon.edges.len(),
                topological_order: Vec::new(),
                reason_code: err.reason_code(),
                cycle_witness: None,
                first_divergence: Some(fd),
                ranked_repairs: repairs,
                work_units_consumed: work,
                scientific_claim_authority: false,
                structured_log_json: log,
            };
            return Ok((rcpt, Some(err)));
        }
    }

    // 2. Deterministic directed cycle detection & canonical witness selection.
    if let Some((witness, cycle_count)) =
        find_canonical_directed_cycle(&canon.nodes, &canon.edges, opts.budget, &mut work, cancelled)?
    {
        let fd = format!("directed cycle witness: {}", witness.join(" -> "));
        let mut repairs = Vec::new();
        for win in witness.windows(2) {
            repairs.push(format!("break cycle edge {} -> {}", win[0], win[1]));
        }
        let err = ManifestGateError::DirectedCycle {
            witness: witness.clone(),
            cycle_count,
        };
        let log = format_structured_log(
            opts,
            &canon.schema_version,
            &content_id,
            canon.nodes.len(),
            canon.edges.len(),
            work,
            err.reason_code(),
            Some(&witness),
            Some(&fd),
            &repairs,
        )?;
        let rcpt = ManifestGateReceipt {
            schema_version: canon.schema_version,
            graph_content_id: content_id,
            canonical_bytes: bytes,
            node_count: canon.nodes.len(),
            edge_count: canon.edges.len(),
            topological_order: Vec::new(),
            reason_code: err.reason_code(),
            cycle_witness: Some(witness),
            first_divergence: Some(fd),
            ranked_repairs: repairs,
            work_units_consumed: work,
            scientific_claim_authority: false,
            structured_log_json: log,
        };
        return Ok((rcpt, Some(err)));
    }

    // 3. Acyclic DAG admitted: emit deterministic topological order & redacted receipt.
    let topo = deterministic_topo_order(&canon.nodes, &canon.edges);
    let log = format_structured_log(
        opts,
        &canon.schema_version,
        &content_id,
        canon.nodes.len(),
        canon.edges.len(),
        work,
        "ADMITTED_ACYCLIC_DAG",
        None,
        None,
        &[],
    )?;
    let rcpt = ManifestGateReceipt {
        schema_version: canon.schema_version,
        graph_content_id: content_id,
        canonical_bytes: bytes,
        node_count: canon.nodes.len(),
        edge_count: canon.edges.len(),
        topological_order: topo,
        reason_code: "ADMITTED_ACYCLIC_DAG",
        cycle_witness: None,
        first_divergence: None,
        ranked_repairs: Vec::new(),
        work_units_consumed: work,
        scientific_claim_authority: false,
        structured_log_json: log,
    };
    Ok((rcpt, None))
}

/// Independently reconstruct topology, layer legality, canonical bytes, BLAKE3 content
/// identity, and exact cycle witness from retained raw fixture bytes and verify agreement
/// with a previously emitted [`ManifestGateReceipt`]. Refuses any missing, tampered, stale,
/// or semantically altered evidence.
pub fn verify_retained_receipt(
    raw_fixture_bytes: &[u8],
    retained: &ManifestGateReceipt,
    opts: &GateOptions,
) -> Result<(), ManifestGateError> {
    if raw_fixture_bytes.is_empty() {
        return Err(ManifestGateError::ReplayTamper(
            "missing or empty fixture bytes during replay".into(),
        ));
    }
    let parsed = parse_manifest_graph_v2(raw_fixture_bytes)?;
    let (recomputed, _) =
        evaluate_manifest_graph_with_refusal_receipt(&parsed, opts, &mut || false)?;
    if recomputed.schema_version != retained.schema_version {
        return Err(ManifestGateError::ReplayTamper(
            "schema_version mismatch during replay".into(),
        ));
    }
    if recomputed.canonical_bytes != retained.canonical_bytes {
        return Err(ManifestGateError::ReplayTamper(
            "canonical_bytes mismatch during replay".into(),
        ));
    }
    if recomputed.graph_content_id != retained.graph_content_id {
        return Err(ManifestGateError::ReplayTamper(
            "graph_content_id BLAKE3 digest mismatch during replay".into(),
        ));
    }
    if recomputed.reason_code != retained.reason_code {
        return Err(ManifestGateError::ReplayTamper(format!(
            "reason_code mismatch: retained {} vs recomputed {}",
            retained.reason_code, recomputed.reason_code
        )));
    }
    if recomputed.cycle_witness != retained.cycle_witness {
        return Err(ManifestGateError::ReplayTamper(
            "canonical cycle_witness mismatch during replay".into(),
        ));
    }
    if recomputed.topological_order != retained.topological_order {
        return Err(ManifestGateError::ReplayTamper(
            "topological_order mismatch during replay".into(),
        ));
    }
    if recomputed.structured_log_json != retained.structured_log_json {
        return Err(ManifestGateError::ReplayTamper(
            "structured_log_json mismatch during replay".into(),
        ));
    }
    if retained.scientific_claim_authority {
        return Err(ManifestGateError::ReplayTamper(
            "retained receipt illegally claimed scientific_claim_authority=true".into(),
        ));
    }
    Ok(())
}
