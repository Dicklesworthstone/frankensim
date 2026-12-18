//! Generated semantic-identity registry and owner-declaration policy gate.

use super::depgraph::{JsonParser, JsonValue};
use super::{Violation, json_escape};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;
use std::io::{BufRead, BufReader};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, ExitCode};

#[cfg(unix)]
use std::os::unix::fs::MetadataExt as _;

const DECLARATION_MARKER: &str = concat!("frankensim-identity-", "schema-v1");
const REGISTRY_FILE: &str = "identity-schemas.json";
const REGISTRY_SCHEMA_V1: &str = "frankensim-identity-schemas-v1";
const REGISTRY_SCHEMA_V2: &str = "frankensim-identity-schemas-v2";
const AUTHORITY_FILE: &str = "identity-authorities.json";
const AUTHORITY_SCHEMA: &str = "frankensim-identity-authorities-v1";
const BEADS_ISSUES_FILE: &str = ".beads/issues.jsonl";
const MAX_BEADS_BYTES: u64 = 64 * 1024 * 1024;
const MAX_BEAD_ROW_BYTES: usize = 1024 * 1024;
const UNRATIFIED_CANDIDATE_REASON_PREFIX: &str = "unratified-candidate-identity@";
const UNRATIFIED_CANDIDATE_SOURCE_MARKER_PREFIX: &str = "frankensim-unratified-candidate-identity:";
const GOLDEN_COUPLING_SCHEMA: &str = "frankensim-golden-couplings-v1";
const SCHEMA_FINGERPRINT_DOMAIN: &str =
    "org.frankensim.xtask.semantic-identity-schema-fingerprint.v1";
const SCHEMA_FINGERPRINT_ALGORITHM: &str = "blake3-256-domain-separated-v1";
const BYTE_SCHEMA_FINGERPRINT_DOMAIN: &str =
    "org.frankensim.xtask.semantic-identity-byte-schema-fingerprint.v1";
const BYTE_SCHEMA_FINGERPRINT_ALGORITHM: &str = "blake3-256-domain-separated-v1";
const GATE_IMPLEMENTATION_PATH: &str = "xtask/src/identities.rs";
const MAX_SOURCE_BYTES: u64 = 4 * 1024 * 1024;
const MAX_DECLARATIONS: usize = 4_096;
const REQUIRED_IDENTITY_IDS: &[&str] = &[
    "ci:content-snapshot",
    "ci:quality-proof-record",
    "ci:x86-cross-verdict",
    "ci:x86-runtime-verdict",
    "fs-adjoint:dwr-accept",
    "fs-adjoint:dwr-bracket",
    "fs-adjoint:dwr-output",
    "fs-adjoint:explanation-node",
    "fs-adjoint:explanation-receipt",
    "fs-alloc:hugepage-decision",
    "fs-bisect:compound-family",
    "fs-blake3:canonical-identity-frame",
    "fs-blake3:schema-id",
    "fs-checker:decision-report",
    "fs-checker:semantic-plugin",
    "fs-checker:semantic-registry",
    "fs-checker:semantic-report",
    "fs-dfo:bipop-callback-trace",
    "fs-dfo:bipop-full-study",
    "fs-dfo:bipop-root-inputs",
    "fs-euler-disc-e2e:claim-evidence-packet",
    "fs-euler-disc-e2e:claim-graph",
    "fs-euler-disc-e2e:claim-policy-assessment",
    "fs-euler-disc-e2e:claim-policy-assessment-log",
    "fs-euler-disc-e2e:contract-check-receipt",
    "fs-euler-disc-e2e:hypothesis-source",
    "fs-euler-disc-e2e:owner-matrix",
    "fs-euler-disc-e2e:prerequisite-assessment-receipt",
    "fs-euler-disc-e2e:scientific-contract",
    "fs-evidence:observation-manifest",
    "fs-evidence:vv-artifact",
    "fs-evidence:vv-blind-holdout",
    "fs-evidence:vv-case",
    "fs-evidence:vv-schema-admission-receipt",
    "fs-exec:gemm-tune-key",
    "fs-exec:solver-resume",
    "fs-exec:solver-snapshot-authority-subject",
    "fs-exec:tilepool-placement",
    "fs-exec:tune-row",
    "fs-exec:tuning-decision",
    "fs-govern:lane-request-digest",
    "fs-ir:planner-cache-key",
    "fs-la:depgraph-receipt",
    "fs-la:gemm-build-fingerprint",
    "fs-ledger:artifact-content",
    "fs-ledger:color-admission-policy",
    "fs-ledger:color-node",
    "fs-ledger:derived-color-waiver-subject",
    "fs-ledger:physical-instance",
    "fs-ledger:session-flush-batch",
    "fs-ledger:session-mutation-claim",
    "fs-ledger:session-terminal-events",
    "fs-ledger:solver-checkpoint-receipt",
    "fs-ledger:source-color-waiver-subject",
    "fs-ledger:source-origin-request",
    "fs-ledger:state-checkpoint-receipt",
    "fs-ledger:vcs-commit-envelope",
    "fs-ledger:vcs-commit-leaf",
    "fs-ledger:vcs-commit-root",
    "fs-ledger:vcs-ledger-lineage",
    "fs-matdb:canonical-parameter-block",
    "fs-matdb:property-usage-receipt",
    "fs-material:identifiability-assessment",
    "fs-material:identifiability-execution",
    "fs-material:identifiability-problem",
    "fs-material:identifiability-source-admission",
    "fs-obs:event-content",
    "fs-obs:replay-identity-frame",
    "fs-package:claim-declaration",
    "fs-package:claim-verification-subject",
    "fs-package:coverage-decision",
    "fs-package:package-root",
    "fs-package:presence-decision",
    "fs-package:receipt-schema-catalog",
    "fs-package:receipt-schema-descriptor",
    "fs-package:release-admission-context",
    "fs-package:semantic-witness",
    "fs-package:signature-subject",
    "fs-package:source-certificate-subject",
    "fs-package:verification-receipt",
    "fs-package:waiver-authorization-subject",
    "fs-plan:voi-audit-context",
    "fs-plan:voi-ranked-menu",
    "fs-plan:voi-ranked-source",
    "fs-rand:stream-checkpoint",
    "fs-rand:stream-position",
    "fs-recompute:artifact-content",
    "fs-recompute:node-record",
    "fs-roofline:baseline-record",
    "fs-roofline:dependency-authority-policy",
    "fs-roofline:executable-build",
    "fs-roofline:execution-binding",
    "fs-roofline:finalized-run",
    "fs-roofline:production-axes-receipt",
    "fs-roofline:promotion-authority-policy",
    "fs-roofline:staleness-checkpoint-chain",
    "fs-roofline:staleness-row-content",
    "fs-session:durable-governor-id",
    "fs-session:gate-binding-id",
    "fs-session:gemm-execution-receipt",
    "fs-session:gemm-tune-row-receipt",
    "fs-session:long-job-request",
    "fs-session:meter-receipt",
    "fs-session:meter-report-id",
    "fs-session:pause-acknowledgement-id",
    "fs-session:pause-acknowledgement-receipt",
    "fs-session:pressure-action-id",
    "fs-session:pressure-receipt",
    "fs-session:program-risk-report-id",
    "fs-session:resume-activation-id",
    "fs-session:resume-activation-receipt",
    "fs-session:retained-evidence",
    "fs-session:session-open-id",
    "fs-session:session-open-receipt",
    "fs-session:session-token-identity",
    "fs-session:submission-agent-key",
    "fs-session:submission-program",
    "fs-session:submission-receipt",
    "fs-session:submission-request-id",
    "fs-verify:verifier-receipt",
    "fs-verify:fem1d-mms-class",
    "fs-verify:fem1d-mms-problem",
    "fs-vskeleton:artifact-content",
    "xtask:constellation-bootstrap-provenance",
    "xtask:constellation-lock",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FieldClass {
    Semantic,
    Derived,
    Nonsemantic,
}

impl FieldClass {
    fn parse(value: &str) -> Option<Self> {
        match value {
            "semantic" => Some(Self::Semantic),
            "derived" => Some(Self::Derived),
            "nonsemantic" => Some(Self::Nonsemantic),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Semantic => "semantic",
            Self::Derived => "derived",
            Self::Nonsemantic => "nonsemantic",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SourceField {
    qualified: String,
    class: FieldClass,
    reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Mutation {
    field: String,
    test_path: String,
    test_symbol: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SourceBinding {
    source_field: String,
    semantic_fields: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct SchemaConstant {
    path: Option<String>,
    symbol: String,
}

impl SchemaConstant {
    fn canonical(&self) -> String {
        self.path.as_ref().map_or_else(
            || self.symbol.clone(),
            |path| format!("{path}#{}", self.symbol),
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct SchemaFunction {
    path: Option<String>,
    symbol: String,
}

impl SchemaFunction {
    fn canonical(&self) -> String {
        self.path.as_ref().map_or_else(
            || self.symbol.clone(),
            |path| format!("{path}#{}", self.symbol),
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct SchemaType {
    path: Option<String>,
    symbol: String,
}

impl SchemaType {
    fn canonical(&self) -> String {
        self.path.as_ref().map_or_else(
            || self.symbol.clone(),
            |path| format!("{path}#{}", self.symbol),
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct IdentityDecl {
    id: String,
    owner: String,
    version_const: String,
    version: u32,
    domain: String,
    domain_const: Option<String>,
    encoder: String,
    encoder_helpers: Vec<String>,
    schema_functions: Vec<SchemaFunction>,
    schema_constants: Vec<SchemaConstant>,
    schema_types: Vec<SchemaType>,
    schema_dependencies: Vec<String>,
    digest: String,
    encoding: String,
    sources: Vec<String>,
    source_fields: Vec<SourceField>,
    source_bindings: Vec<SourceBinding>,
    external_semantic_fields: Vec<String>,
    semantic_fields: Vec<String>,
    excluded_fields: Vec<(String, String)>,
    consumers: Vec<String>,
    mutations: Vec<Mutation>,
    nonsemantic_mutations: Vec<Mutation>,
    field_guard: String,
    transport_guard: String,
    version_guard: String,
    coupling_surface: String,
    schema_base_hash: Option<[u8; 32]>,
    schema_fingerprint: String,
    byte_schema_base_hash: Option<[u8; 32]>,
    byte_schema_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CouplingSurface {
    Rust {
        file: String,
        version_const: String,
        version: u32,
        domain_const: Option<String>,
        domain: Option<String>,
        schema_fingerprint: Option<String>,
    },
    External {
        file: String,
        symbol: String,
        version: u32,
        domain: String,
        schema_fingerprint: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ExternalOwner {
    id: String,
    path: String,
    symbol: String,
    version: u32,
    domain: String,
    /// Explicitly declared roots (for example `std`, or an imported type
    /// name) whose paths the producer closure may reference. The closure
    /// analysis refuses any undeclared extern-prelude or imported authority.
    authorities: BTreeSet<String>,
    rust_source_unit: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct IdentityExemption {
    path: String,
    symbol: String,
    reason: String,
    covered_by: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct AuthorityManifest {
    required_ids: BTreeSet<String>,
    external_owners: Vec<ExternalOwner>,
    exemptions: Vec<IdentityExemption>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct IdentityCandidate {
    path: String,
    symbol: String,
    identity_signal: String,
    sink_signal: String,
}

fn identity_violation(owner: &str, detail: impl Into<String>) -> Violation {
    Violation {
        check: "semantic-identities",
        crate_name: owner.to_string(),
        detail: detail.into(),
    }
}

fn source_files(root: &Path) -> (Vec<PathBuf>, Vec<Violation>) {
    fn visit(
        root: &Path,
        path: &Path,
        allow_missing: bool,
        files: &mut Vec<PathBuf>,
        violations: &mut Vec<Violation>,
    ) {
        let context = path
            .strip_prefix(root)
            .ok()
            .filter(|relative| !relative.as_os_str().is_empty())
            .map_or_else(
                || "<repo>".to_string(),
                |relative| relative.display().to_string(),
            );
        let metadata = match std::fs::symlink_metadata(path) {
            Ok(metadata) => metadata,
            Err(error) if allow_missing && error.kind() == std::io::ErrorKind::NotFound => return,
            Err(error) => {
                violations.push(identity_violation(
                    &context,
                    format!("identity source discovery cannot inspect path: {error}"),
                ));
                return;
            }
        };
        if metadata.file_type().is_symlink() {
            violations.push(identity_violation(
                &context,
                "identity source discovery refuses symlinked paths",
            ));
            return;
        }
        if !metadata.is_dir() {
            violations.push(identity_violation(
                &context,
                "identity source discovery root is not a directory",
            ));
            return;
        }
        let read_dir = match std::fs::read_dir(path) {
            Ok(read_dir) => read_dir,
            Err(error) => {
                violations.push(identity_violation(
                    &context,
                    format!("identity source discovery cannot read directory: {error}"),
                ));
                return;
            }
        };
        let mut entries = Vec::new();
        for entry in read_dir {
            match entry {
                Ok(entry) => entries.push(entry),
                Err(error) => violations.push(identity_violation(
                    &context,
                    format!("identity source discovery cannot read directory entry: {error}"),
                )),
            }
        }
        entries.sort_by_key(std::fs::DirEntry::file_name);
        for entry in entries {
            let path = entry.path();
            let relative = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .display()
                .to_string();
            let file_type = match entry.file_type() {
                Ok(file_type) => file_type,
                Err(error) => {
                    violations.push(identity_violation(
                        &relative,
                        format!("identity source discovery cannot inspect file type: {error}"),
                    ));
                    continue;
                }
            };
            if file_type.is_symlink() {
                violations.push(identity_violation(
                    &relative,
                    "identity source discovery refuses symlinked paths",
                ));
            } else if file_type.is_dir() {
                if entry.file_name() != "target" {
                    visit(root, &path, false, files, violations);
                }
            } else if file_type.is_file() && path.extension().is_some_and(|ext| ext == "rs") {
                files.push(path);
            } else if !file_type.is_file() {
                violations.push(identity_violation(
                    &relative,
                    "identity source discovery refuses non-file paths",
                ));
            }
        }
    }

    let mut files = Vec::new();
    let mut violations = Vec::new();
    visit(
        root,
        &root.join("crates"),
        true,
        &mut files,
        &mut violations,
    );
    visit(root, &root.join("xtask"), true, &mut files, &mut violations);
    files.sort();
    (files, violations)
}

fn quoted_literal(line: &str) -> Option<&str> {
    let start = line.find('"')? + 1;
    let end = line.rfind('"')?;
    (end >= start).then_some(&line[start..end])
}

fn identity_marker_lines(text: &str) -> BTreeSet<usize> {
    #[derive(Clone, Copy)]
    enum State {
        Normal,
        Quoted {
            escaped: bool,
            start: usize,
            line: usize,
        },
        Raw {
            hashes: usize,
        },
        LineComment,
        BlockComment {
            depth: usize,
        },
    }

    let bytes = text.as_bytes();
    let mut lines = BTreeSet::new();
    let mut state = State::Normal;
    let mut line = 0usize;
    let mut index = 0usize;
    while index < bytes.len() {
        let byte = bytes[index];
        match state {
            State::Normal => {
                if byte == b'/' && bytes.get(index + 1) == Some(&b'/') {
                    state = State::LineComment;
                    index += 2;
                    continue;
                }
                if byte == b'/' && bytes.get(index + 1) == Some(&b'*') {
                    state = State::BlockComment { depth: 1 };
                    index += 2;
                    continue;
                }
                if byte == b'r' {
                    let mut quote = index + 1;
                    while bytes.get(quote) == Some(&b'#') {
                        quote += 1;
                    }
                    if bytes.get(quote) == Some(&b'"') {
                        state = State::Raw {
                            hashes: quote - index - 1,
                        };
                        index = quote + 1;
                        continue;
                    }
                }
                if byte == b'"' {
                    state = State::Quoted {
                        escaped: false,
                        start: index + 1,
                        line,
                    };
                    index += 1;
                    continue;
                }
                if byte == b'\''
                    && let Some(end) = char_literal_end(bytes, index)
                {
                    index = end + 1;
                    continue;
                }
                if byte == b'\n' {
                    line += 1;
                }
                index += 1;
            }
            State::Quoted {
                escaped,
                start,
                line: start_line,
            } => {
                if escaped {
                    // An escaped byte may BE the newline of a string
                    // continuation (`\` at end of line): count it, or every
                    // marker after it maps one line early (the fs-blake3 x20
                    // false-violation cluster, 2026-07-18).
                    if byte == b'\n' {
                        line += 1;
                    }
                    state = State::Quoted {
                        escaped: false,
                        start,
                        line: start_line,
                    };
                } else if byte == b'\\' {
                    state = State::Quoted {
                        escaped: true,
                        start,
                        line: start_line,
                    };
                } else if byte == b'"' {
                    if text.get(start..index) == Some(DECLARATION_MARKER) {
                        lines.insert(start_line);
                    }
                    state = State::Normal;
                } else {
                    if byte == b'\n' {
                        line += 1;
                    }
                    state = State::Quoted {
                        escaped: false,
                        start,
                        line: start_line,
                    };
                }
                index += 1;
            }
            State::Raw { hashes } => {
                index += 1;
                if byte == b'\n' {
                    line += 1;
                }
                if byte == b'"'
                    && bytes
                        .get(index..index.saturating_add(hashes))
                        .is_some_and(|suffix| suffix.iter().all(|byte| *byte == b'#'))
                {
                    index += hashes;
                    state = State::Normal;
                }
            }
            State::LineComment => {
                index += 1;
                if byte == b'\n' {
                    line += 1;
                    state = State::Normal;
                }
            }
            State::BlockComment { depth } => {
                if byte == b'/' && bytes.get(index + 1) == Some(&b'*') {
                    state = State::BlockComment { depth: depth + 1 };
                    index += 2;
                } else if byte == b'*' && bytes.get(index + 1) == Some(&b'/') {
                    let depth = depth - 1;
                    state = if depth == 0 {
                        State::Normal
                    } else {
                        State::BlockComment { depth }
                    };
                    index += 2;
                } else {
                    if byte == b'\n' {
                        line += 1;
                    }
                    index += 1;
                }
            }
        }
    }
    lines
}

fn list(value: &str) -> Vec<String> {
    if value == "none" {
        Vec::new()
    } else {
        value.split(',').map(str::to_string).collect()
    }
}

fn safe_relative(path: &str) -> bool {
    !path.is_empty()
        && !Path::new(path).is_absolute()
        && Path::new(path)
            .components()
            .all(|component| matches!(component, Component::Normal(_)))
}

fn checked_repo_file_with_limit(
    root: &Path,
    relative: &str,
    purpose: &str,
    max_bytes: u64,
) -> Result<PathBuf, String> {
    if !safe_relative(relative) {
        return Err(format!(
            "{purpose} path {relative:?} must be a canonical repo-relative path"
        ));
    }
    let canonical_root = root
        .canonicalize()
        .map_err(|error| format!("repository root is not canonicalizable: {error}"))?;
    let mut target = root.to_path_buf();
    for component in Path::new(relative).components() {
        let Component::Normal(component) = component else {
            return Err(format!(
                "{purpose} path {relative:?} contains a forbidden component"
            ));
        };
        target.push(component);
        let metadata = std::fs::symlink_metadata(&target).map_err(|error| {
            format!("{purpose} path {relative:?} is missing or unreadable: {error}")
        })?;
        if metadata.file_type().is_symlink() {
            return Err(format!(
                "{purpose} path {relative:?} traverses symlink component {:?}",
                target.strip_prefix(root).unwrap_or(&target)
            ));
        }
    }
    let canonical_target = target
        .canonicalize()
        .map_err(|error| format!("{purpose} path {relative:?} is not canonicalizable: {error}"))?;
    if !canonical_target.starts_with(&canonical_root) {
        return Err(format!(
            "{purpose} path {relative:?} escapes the repository root"
        ));
    }
    let metadata = std::fs::metadata(&canonical_target)
        .map_err(|error| format!("{purpose} path {relative:?} is unreadable: {error}"))?;
    if !metadata.is_file() {
        return Err(format!("{purpose} path {relative:?} is not a regular file"));
    }
    if metadata.len() > max_bytes {
        return Err(format!(
            "{purpose} path {relative:?} exceeds the {max_bytes}-byte scan cap"
        ));
    }
    Ok(canonical_target)
}

fn checked_repo_file(root: &Path, relative: &str, purpose: &str) -> Result<PathBuf, String> {
    checked_repo_file_with_limit(root, relative, purpose, MAX_SOURCE_BYTES)
}

fn read_repo_utf8(root: &Path, relative: &str, purpose: &str) -> Result<String, String> {
    let path = checked_repo_file(root, relative, purpose)?;
    std::fs::read_to_string(path)
        .map_err(|error| format!("{purpose} path {relative:?} is not readable UTF-8: {error}"))
}

fn canonical_symbol(symbol: &str) -> bool {
    let mut chars = symbol.chars();
    chars
        .next()
        .is_some_and(|first| first == '_' || first.is_ascii_alphabetic())
        && chars.all(|ch| ch == '_' || ch.is_ascii_alphanumeric())
}

fn canonical_function_reference(reference: &str) -> bool {
    !reference.is_empty() && reference.split("::").all(canonical_symbol)
}

fn parse_schema_functions(value: &str) -> Result<Vec<SchemaFunction>, String> {
    let mut functions = Vec::new();
    for item in list(value) {
        let function = if let Some((path, symbol)) = item.split_once('#') {
            if path.contains('#') || symbol.contains('#') || !safe_relative(path) {
                return Err(format!(
                    "schema authority {item:?} must be repo-relative path#function-or-Type::method-or-external-bare-macro_rules"
                ));
            }
            SchemaFunction {
                path: Some(path.to_string()),
                symbol: symbol.to_string(),
            }
        } else {
            SchemaFunction {
                path: None,
                symbol: item.clone(),
            }
        };
        if !canonical_function_reference(&function.symbol) {
            return Err(format!(
                "schema authority {item:?} must name a canonical function or Type::method; only repo-relative references may instead name an external bare macro_rules symbol"
            ));
        }
        functions.push(function);
    }
    functions.sort();
    if functions.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err("schema_functions contains duplicates".to_string());
    }
    Ok(functions)
}

fn parse_schema_constants(value: &str) -> Result<Vec<SchemaConstant>, String> {
    let mut constants = Vec::new();
    for item in list(value) {
        let constant = if let Some((path, symbol)) = item.split_once('#') {
            if path.contains('#') || symbol.contains('#') || !safe_relative(path) {
                return Err(format!(
                    "schema constant {item:?} must be repo-relative path#SYMBOL"
                ));
            }
            SchemaConstant {
                path: Some(path.to_string()),
                symbol: symbol.to_string(),
            }
        } else {
            SchemaConstant {
                path: None,
                symbol: item.clone(),
            }
        };
        if !canonical_symbol(&constant.symbol) {
            return Err(format!(
                "schema constant {item:?} must name a bare Rust identifier"
            ));
        }
        constants.push(constant);
    }
    constants.sort();
    if constants.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err("schema_constants contains duplicates".to_string());
    }
    Ok(constants)
}

/// Fixed std/core/alloc prelude type-authority table for `schema_types`
/// pseudo-paths ("std#Vec", "core#str", ...). Deliberately minimal and
/// bead-gated: only names with demonstrated registration need are admitted,
/// keeping the extern-prelude trust surface explicit rather than blanket.
const STDLIB_PRELUDE_TYPES: &[&str] = &[
    "Arc",
    "BTreeSet",
    "Box",
    "Cow",
    "HashMap",
    "HashSet",
    "PhantomData",
    "Rc",
    "String",
    "Vec",
    "bool",
    "char",
    "f32",
    "f64",
    "i8",
    "i16",
    "i32",
    "i64",
    "i128",
    "isize",
    "u8",
    "u16",
    "u32",
    "u64",
    "u128",
    "usize",
    "str",
];

fn parse_schema_types(value: &str) -> Result<Vec<SchemaType>, String> {
    let mut types = Vec::new();
    for item in list(value) {
        let declared_type = if let Some((path, symbol)) = item.split_once('#') {
            if path.contains('#') || symbol.contains('#') {
                return Err(format!(
                    "schema type {item:?} must be repo-relative path#TypeName, a std/core/alloc prelude path#TypeName, or a bare Rust identifier"
                ));
            }
            if matches!(path, "std" | "core" | "alloc") {
                if !STDLIB_PRELUDE_TYPES.contains(&symbol) {
                    return Err(format!(
                        "schema type {item:?} names {symbol:?}, which is not in the fixed std/core/alloc prelude authority table"
                    ));
                }
            } else if !safe_relative(path) {
                return Err(format!(
                    "schema type {item:?} must be a repo-relative path#TypeName or a bare Rust identifier"
                ));
            }
            SchemaType {
                path: Some(path.to_string()),
                symbol: symbol.to_string(),
            }
        } else {
            SchemaType {
                path: None,
                symbol: item.clone(),
            }
        };
        if !canonical_symbol(&declared_type.symbol) {
            return Err(format!(
                "schema type {item:?} must name a bare Rust type identifier"
            ));
        }
        types.push(declared_type);
    }
    types.sort();
    if types.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err("schema_types contains duplicates".to_string());
    }
    Ok(types)
}

fn rust_named_type_declaration_bytes(
    text: &str,
    index: &RustSourceIndex<'_>,
    symbol: &str,
) -> Result<Vec<u8>, String> {
    let lexical = index.lexical.as_ref().map_err(|detail| detail.clone())?;
    let Some(starts) = index.direct_type_declarations.get(symbol) else {
        return Err(format!(
            "type {symbol:?} has no top-level struct/enum/union/trait/type declaration"
        ));
    };
    let [start] = starts.as_slice() else {
        return Err(format!(
            "type {symbol:?} must resolve to exactly one direct declaration; found {}",
            starts.len()
        ));
    };
    let Some(keyword_index) = lexical.token_indexes_by_start.get(start).copied() else {
        return Err(format!(
            "type {symbol:?} declaration start does not resolve to a token"
        ));
    };
    let keyword_depth = lexical.outer_depth[keyword_index];
    let Some(open) = (keyword_index + 1..lexical.tokens.len()).find(|candidate| {
        lexical.outer_depth[*candidate] == keyword_depth
            && matches!(lexical.tokens[*candidate].text, "{" | ";")
    }) else {
        return Err(format!(
            "type {symbol:?} declaration has no top-level body delimiter"
        ));
    };
    let end = match lexical.tokens[open].text {
        ";" => lexical.tokens[open].end,
        _ => {
            let Some(close) = lexical.pairs[open] else {
                return Err(format!("type {symbol:?} declaration braces are unbalanced"));
            };
            lexical.tokens[close].end
        }
    };
    let item_start = lexical.tokens[lexical.item_leaders[keyword_index]].start;
    Ok(normalized_rust_fragment(&text[item_start..end]))
}

fn parse_schema_constant_reference(value: &str) -> Result<SchemaConstant, String> {
    let constants = parse_schema_constants(value)?;
    let [constant] = constants.as_slice() else {
        return Err(format!(
            "schema constant reference {value:?} must name exactly one constant"
        ));
    };
    Ok(constant.clone())
}

fn parse_schema_dependencies(value: &str, id: &str) -> Result<Vec<String>, String> {
    let mut dependencies = list(value);
    for dependency in &dependencies {
        if !dependency.contains(':') || dependency.chars().any(char::is_whitespace) {
            return Err(format!(
                "identity {id}: schema dependency {dependency:?} is not a canonical identity id"
            ));
        }
        if dependency == id {
            return Err(format!(
                "identity {id}: schema_dependencies may not contain a self-dependency"
            ));
        }
    }
    dependencies.sort();
    if dependencies.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(format!(
            "identity {id}: schema_dependencies contains duplicates"
        ));
    }
    Ok(dependencies)
}

fn domain_carries_version(domain: &str, version: u32) -> bool {
    let version = format!("v{version}");
    domain == "fsid"
        || domain
            .split(['.', ':', '-'])
            .any(|segment| segment == version.as_str())
}

fn parse_source_fields(value: &str) -> Result<Vec<SourceField>, String> {
    let mut fields = Vec::new();
    for item in list(value) {
        let mut parts = item.splitn(3, ':');
        let qualified = parts.next().unwrap_or_default();
        let class_name = parts.next().unwrap_or_default();
        let reason = parts.next().map(str::to_string);
        let Some(class) = FieldClass::parse(class_name) else {
            return Err(format!(
                "source field {qualified:?} has unknown class {class_name:?}"
            ));
        };
        if qualified.split_once('.').is_none() {
            return Err(format!(
                "source field {qualified:?} must be qualified as Type.field"
            ));
        }
        if class == FieldClass::Semantic && reason.is_some() {
            return Err(format!(
                "semantic source field {qualified:?} must not carry an exclusion reason"
            ));
        }
        if class != FieldClass::Semantic && reason.as_deref().is_none_or(str::is_empty) {
            return Err(format!(
                "{} source field {qualified:?} needs a non-empty reason",
                class.name()
            ));
        }
        fields.push(SourceField {
            qualified: qualified.to_string(),
            class,
            reason,
        });
    }
    Ok(fields)
}

fn parse_reasoned(value: &str) -> Result<Vec<(String, String)>, String> {
    let mut fields = Vec::new();
    for item in list(value) {
        let Some((field, reason)) = item.split_once(':') else {
            return Err(format!("excluded field {item:?} needs field:reason"));
        };
        if field.is_empty() || reason.is_empty() {
            return Err(format!(
                "excluded field {item:?} contains an empty component"
            ));
        }
        fields.push((field.to_string(), reason.to_string()));
    }
    Ok(fields)
}

fn parse_mutations(value: &str) -> Result<Vec<Mutation>, String> {
    let mut mutations = Vec::new();
    for item in list(value) {
        let Some((field, target)) = item.split_once(':') else {
            return Err(format!("mutation {item:?} needs field:path#test_symbol"));
        };
        let Some((test_path, test_symbol)) = target.split_once('#') else {
            return Err(format!("mutation {item:?} needs path#test_symbol"));
        };
        if field.is_empty()
            || test_symbol.is_empty()
            || !safe_relative(test_path)
            || !test_symbol
                .chars()
                .all(|ch| ch == '_' || ch.is_ascii_alphanumeric())
        {
            return Err(format!("mutation target {item:?} is not canonical"));
        }
        mutations.push(Mutation {
            field: field.to_string(),
            test_path: test_path.to_string(),
            test_symbol: test_symbol.to_string(),
        });
    }
    Ok(mutations)
}

fn parse_source_bindings(value: &str) -> Result<Vec<SourceBinding>, String> {
    let mut bindings = Vec::new();
    for item in list(value) {
        let Some((source_field, semantic_fields)) = item.split_once('>') else {
            return Err(format!(
                "source binding {item:?} needs Type.field>semantic-field[+semantic-field]"
            ));
        };
        let semantic_fields = semantic_fields
            .split('+')
            .map(str::to_string)
            .collect::<Vec<_>>();
        if source_field.split_once('.').is_none()
            || semantic_fields.is_empty()
            || semantic_fields.iter().any(String::is_empty)
        {
            return Err(format!("source binding {item:?} is not canonical"));
        }
        bindings.push(SourceBinding {
            source_field: source_field.to_string(),
            semantic_fields,
        });
    }
    Ok(bindings)
}

fn take_required(fields: &mut BTreeMap<String, String>, key: &str) -> Result<String, String> {
    fields
        .remove(key)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| format!("missing or empty declaration key {key:?}"))
}

fn parse_declaration(owner: &str, raw: BTreeMap<String, String>) -> Result<IdentityDecl, String> {
    let mut fields = raw;
    let id = take_required(&mut fields, "id")?;
    let version_const = take_required(&mut fields, "version_const")?;
    let version = take_required(&mut fields, "version")?
        .parse::<u32>()
        .map_err(|_| "version must be an unsigned 32-bit integer".to_string())?;
    let domain = take_required(&mut fields, "domain")?;
    let domain_const = match take_required(&mut fields, "domain_const")?.as_str() {
        "none" => None,
        value => Some(parse_schema_constant_reference(value)?.canonical()),
    };
    if domain_const.is_none() {
        return Err(format!(
            "identity {id}: domain_const must name the encoded domain source of truth"
        ));
    }
    let encoder = take_required(&mut fields, "encoder")?;
    let encoder_helpers = list(&take_required(&mut fields, "encoder_helpers")?);
    let schema_functions =
        parse_schema_functions(&take_required(&mut fields, "schema_functions")?)?;
    let schema_constants =
        parse_schema_constants(&take_required(&mut fields, "schema_constants")?)?;
    let schema_types = match fields.remove("schema_types") {
        Some(value) => parse_schema_types(&value)?,
        None => Vec::new(),
    };
    let schema_dependencies =
        parse_schema_dependencies(&take_required(&mut fields, "schema_dependencies")?, &id)?;
    let digest = take_required(&mut fields, "digest")?;
    let encoding = take_required(&mut fields, "encoding")?;
    if !matches!(
        encoding.as_str(),
        "typed-binary" | "fixed-width-key" | "canonical-transport-exact-bits"
    ) {
        return Err(format!("identity {id}: unsupported encoding {encoding:?}"));
    }
    let sources = list(&take_required(&mut fields, "sources")?);
    if sources.is_empty() {
        return Err(format!(
            "identity {id}: at least one source struct is required"
        ));
    }
    let source_fields = parse_source_fields(&take_required(&mut fields, "source_fields")?)?;
    let source_bindings = parse_source_bindings(&take_required(&mut fields, "source_bindings")?)?;
    let external_semantic_fields = list(&take_required(&mut fields, "external_semantic_fields")?);
    let semantic_fields = list(&take_required(&mut fields, "semantic_fields")?);
    let excluded_fields = parse_reasoned(&take_required(&mut fields, "excluded_fields")?)?;
    let consumers = list(&take_required(&mut fields, "consumers")?);
    let mutations = parse_mutations(&take_required(&mut fields, "mutations")?)?;
    let nonsemantic_mutations =
        parse_mutations(&take_required(&mut fields, "nonsemantic_mutations")?)?;
    let field_guard = take_required(&mut fields, "field_guard")?;
    let transport_guard = take_required(&mut fields, "transport_guard")?;
    let version_guard = take_required(&mut fields, "version_guard")?;
    let coupling_surface = take_required(&mut fields, "coupling_surface")?;
    if let Some((unknown, _)) = fields.pop_first() {
        return Err(format!(
            "identity {id}: unknown declaration key {unknown:?}"
        ));
    }
    if !id.contains(':') || id.chars().any(char::is_whitespace) {
        return Err(format!("identity id {id:?} is not canonical"));
    }
    if !domain_carries_version(&domain, version) {
        return Err(format!(
            "identity {id}: domain {domain:?} must carry an exact v{version} dot/colon segment; domain rotations require a version/coupling bump"
        ));
    }
    if semantic_fields.is_empty() || consumers.is_empty() || mutations.is_empty() {
        return Err(format!(
            "identity {id}: semantic fields, consumers, and mutations must be non-empty"
        ));
    }
    Ok(IdentityDecl {
        id,
        owner: owner.to_string(),
        version_const,
        version,
        domain,
        domain_const,
        encoder,
        encoder_helpers,
        schema_functions,
        schema_constants,
        schema_types,
        schema_dependencies,
        digest,
        encoding,
        sources,
        source_fields,
        source_bindings,
        external_semantic_fields,
        semantic_fields,
        excluded_fields,
        consumers,
        mutations,
        nonsemantic_mutations,
        field_guard,
        transport_guard,
        version_guard,
        coupling_surface,
        schema_base_hash: None,
        schema_fingerprint: String::new(),
        byte_schema_base_hash: None,
        byte_schema_fingerprint: String::new(),
    })
}

fn declaration_blocks_with_scopes(
    owner: &str,
    text: &str,
    module_scopes: &[RustOwnerScope],
) -> (Vec<IdentityDecl>, Vec<Violation>) {
    let lines = text.lines().collect::<Vec<_>>();
    let mut line_offsets = Vec::with_capacity(lines.len());
    let mut offset = 0_usize;
    for line in text.split_inclusive('\n') {
        line_offsets.push(offset);
        offset += line.len();
    }
    let marker_lines = identity_marker_lines(text);
    let mut declarations = Vec::new();
    let mut violations = Vec::new();
    let mut index = 0;
    while index < lines.len() {
        if !marker_lines.contains(&index) {
            index += 1;
            continue;
        }
        let marker_offset = line_offsets.get(index).copied().unwrap_or(text.len());
        let item_start = text[..marker_offset]
            .rfind("const ")
            .unwrap_or(marker_offset);
        let runtime_active =
            rust_item_is_runtime_active_with_scopes(text, item_start, module_scopes);
        let start = index + 1;
        index = start;
        let mut raw = BTreeMap::new();
        let mut terminated = false;
        while index < lines.len() {
            if lines[index].trim_start().starts_with("];") {
                terminated = true;
                break;
            }
            let Some(literal) = quoted_literal(lines[index]) else {
                violations.push(identity_violation(
                    owner,
                    format!(
                        "{owner}:{}: declaration entries must be one quoted key=value literal per line",
                        index + 1
                    ),
                ));
                index += 1;
                continue;
            };
            let Some((key, value)) = literal.split_once('=') else {
                violations.push(identity_violation(
                    owner,
                    format!(
                        "{owner}:{}: declaration entry {literal:?} lacks =",
                        index + 1
                    ),
                ));
                index += 1;
                continue;
            };
            if raw.insert(key.to_string(), value.to_string()).is_some() {
                violations.push(identity_violation(
                    owner,
                    format!("{owner}:{}: duplicate declaration key {key:?}", index + 1),
                ));
            }
            index += 1;
        }
        if !terminated {
            violations.push(identity_violation(
                owner,
                format!("{owner}:{}: unterminated identity declaration", start),
            ));
            break;
        }
        match parse_declaration(owner, raw) {
            Ok(declaration) if runtime_active => declarations.push(declaration),
            Ok(declaration) => violations.push(identity_violation(
                owner,
                format!(
                    "identity {} declaration is behind cfg/cfg_attr and cannot be a runtime authority",
                    declaration.id
                ),
            )),
            Err(detail) => violations.push(identity_violation(owner, detail)),
        }
        index += 1;
    }
    (declarations, violations)
}

#[cfg(test)]
fn declaration_blocks(owner: &str, text: &str) -> (Vec<IdentityDecl>, Vec<Violation>) {
    let module_scopes = rust_owner_scopes(text, "mod", rust_module_owner);
    declaration_blocks_with_scopes(owner, text, &module_scopes)
}

#[cfg(test)]
fn source_const_u32(text: &str, name: &str) -> Option<u32> {
    let module_scopes = rust_owner_scopes(text, "mod", rust_module_owner);
    source_const_u32_with_scopes(text, name, &module_scopes)
}

fn source_const_u32_with_scopes(
    text: &str,
    name: &str,
    module_scopes: &[RustOwnerScope],
) -> Option<u32> {
    let declarations = runtime_const_declarations_with_scopes(text, name, module_scopes);
    let [declaration] = declarations.as_slice() else {
        return None;
    };
    let (left, right) = declaration.split_once('=')?;
    left.trim_end().ends_with(": u32").then_some(())?;
    right
        .trim()
        .strip_suffix(';')?
        .trim()
        .replace('_', "")
        .parse()
        .ok()
}

#[cfg(test)]
fn source_const_str<'a>(text: &'a str, name: &str) -> Option<&'a str> {
    let module_scopes = rust_owner_scopes(text, "mod", rust_module_owner);
    source_const_str_with_scopes(text, name, &module_scopes)
}

fn source_const_str_with_scopes<'a>(
    text: &'a str,
    name: &str,
    module_scopes: &[RustOwnerScope],
) -> Option<&'a str> {
    let declarations = runtime_const_declarations_with_scopes(text, name, module_scopes);
    let [declaration] = declarations.as_slice() else {
        return None;
    };
    let (left, right) = declaration.split_once('=')?;
    left.trim_end().ends_with(": &str").then_some(())?;
    let literal = right.trim().strip_suffix(';')?.trim();
    literal.strip_prefix('"')?.strip_suffix('"')
}

fn runtime_const_declarations_with_scopes<'a>(
    text: &'a str,
    symbol: &str,
    module_scopes: &[RustOwnerScope],
) -> Vec<&'a str> {
    const_declarations(text, symbol)
        .into_iter()
        .filter(|declaration| {
            let start = declaration.as_ptr() as usize - text.as_ptr() as usize;
            rust_item_is_runtime_active_with_scopes(text, start, module_scopes)
        })
        .collect()
}

fn char_literal_end(bytes: &[u8], start: usize) -> Option<usize> {
    let first = *bytes.get(start + 1)?;
    let payload_end = if first == b'\\' {
        match *bytes.get(start + 2)? {
            b'x' => start.checked_add(5)?,
            b'u' if bytes.get(start + 3) == Some(&b'{') => bytes[start + 4..]
                .iter()
                .position(|byte| *byte == b'}')?
                .checked_add(start + 5)?,
            _ => start.checked_add(3)?,
        }
    } else {
        let width = match first {
            0x00..=0x7f => 1,
            0xc0..=0xdf => 2,
            0xe0..=0xef => 3,
            0xf0..=0xf7 => 4,
            _ => return None,
        };
        start.checked_add(1 + width)?
    };
    (bytes.get(payload_end) == Some(&b'\'')).then_some(payload_end)
}

fn rust_function_starts(text: &str) -> Vec<(String, usize)> {
    #[derive(Clone, Copy)]
    enum State {
        Normal,
        Quoted { escaped: bool },
        Raw { hashes: usize },
        LineComment,
        BlockComment { depth: usize },
    }

    let bytes = text.as_bytes();
    let mut functions = Vec::new();
    let mut state = State::Normal;
    let mut index = 0usize;
    while index < bytes.len() {
        let byte = bytes[index];
        match state {
            State::Normal => {
                if byte == b'/' && bytes.get(index + 1) == Some(&b'/') {
                    state = State::LineComment;
                    index += 2;
                    continue;
                }
                if byte == b'/' && bytes.get(index + 1) == Some(&b'*') {
                    state = State::BlockComment { depth: 1 };
                    index += 2;
                    continue;
                }
                if byte == b'r' {
                    let mut quote = index + 1;
                    while bytes.get(quote) == Some(&b'#') {
                        quote += 1;
                    }
                    if bytes.get(quote) == Some(&b'"') {
                        state = State::Raw {
                            hashes: quote - index - 1,
                        };
                        index = quote + 1;
                        continue;
                    }
                }
                if byte == b'"' {
                    state = State::Quoted { escaped: false };
                    index += 1;
                    continue;
                }
                if byte == b'\''
                    && let Some(end) = char_literal_end(bytes, index)
                {
                    index = end + 1;
                    continue;
                }
                if bytes[index..].starts_with(b"fn") {
                    let before_is_ident = index > 0
                        && matches!(bytes[index - 1], b'_' | b'0'..=b'9' | b'a'..=b'z' | b'A'..=b'Z');
                    let after_is_ident = bytes.get(index + 2).is_some_and(
                        |byte| matches!(byte, b'_' | b'0'..=b'9' | b'a'..=b'z' | b'A'..=b'Z'),
                    );
                    if !before_is_ident && !after_is_ident {
                        let mut cursor = index + 2;
                        while bytes.get(cursor).is_some_and(u8::is_ascii_whitespace) {
                            cursor += 1;
                        }
                        let symbol_start = cursor;
                        while bytes.get(cursor).is_some_and(
                            |byte| matches!(byte, b'_' | b'0'..=b'9' | b'a'..=b'z' | b'A'..=b'Z'),
                        ) {
                            cursor += 1;
                        }
                        if let Some(symbol) = text.get(symbol_start..cursor)
                            && canonical_symbol(symbol)
                        {
                            functions.push((symbol.to_string(), index));
                            index = cursor;
                            continue;
                        }
                    }
                }
                index += 1;
            }
            State::Quoted { escaped } => {
                state = if escaped {
                    State::Quoted { escaped: false }
                } else if byte == b'\\' {
                    State::Quoted { escaped: true }
                } else if byte == b'"' {
                    State::Normal
                } else {
                    State::Quoted { escaped: false }
                };
                index += 1;
            }
            State::Raw { hashes } => {
                index += 1;
                if byte == b'"'
                    && bytes
                        .get(index..index.saturating_add(hashes))
                        .is_some_and(|suffix| suffix.iter().all(|byte| *byte == b'#'))
                {
                    index += hashes;
                    state = State::Normal;
                }
            }
            State::LineComment => {
                index += 1;
                if byte == b'\n' {
                    state = State::Normal;
                }
            }
            State::BlockComment { depth } => {
                if byte == b'/' && bytes.get(index + 1) == Some(&b'*') {
                    state = State::BlockComment { depth: depth + 1 };
                    index += 2;
                } else if byte == b'*' && bytes.get(index + 1) == Some(&b'/') {
                    let depth = depth - 1;
                    state = if depth == 0 {
                        State::Normal
                    } else {
                        State::BlockComment { depth }
                    };
                    index += 2;
                } else {
                    index += 1;
                }
            }
        }
    }
    functions
}

/// Return every matching declaration body while ignoring braces in Rust
/// literals and comments. `direct_only` limits matches to the current lexical
/// scope, which lets qualified function lookup distinguish modules from impls.
#[allow(clippy::too_many_lines)]
fn braced_bodies_limited<'a>(
    text: &'a str,
    declaration: &str,
    direct_only: bool,
    limit: usize,
    source_offset: usize,
    signature_macro_scopes: &[(usize, usize)],
) -> Vec<&'a str> {
    #[derive(Clone, Copy)]
    enum State {
        Normal,
        Quoted { escaped: bool },
        Raw { hashes: usize },
        LineComment,
        BlockComment { depth: usize },
    }

    let bytes = text.as_bytes();
    let declaration_bytes = declaration.as_bytes();
    let mut state = State::Normal;
    let mut index = 0usize;
    let mut awaiting_brace = false;
    let mut open = None;
    let mut brace_depth = 0usize;
    let mut scope_depth = 0usize;
    let mut signature_paren_depth = 0usize;
    let mut signature_bracket_depth = 0usize;
    let mut signature_brace_depth = 0usize;
    let mut signature_angle_depth = 0usize;
    let mut bodies = Vec::new();
    while index < bytes.len() {
        let byte = bytes[index];
        match state {
            State::Normal => {
                if awaiting_brace {
                    let absolute = source_offset + index;
                    if let Ok(scope_index) =
                        signature_macro_scopes.binary_search_by_key(&absolute, |(start, _)| *start)
                    {
                        let scope_end = signature_macro_scopes[scope_index].1;
                        let Some(relative_end) = scope_end.checked_sub(source_offset) else {
                            return bodies;
                        };
                        if relative_end <= index || relative_end > bytes.len() {
                            return bodies;
                        }
                        index = relative_end;
                        continue;
                    }
                }
                if byte == b'/' && bytes.get(index + 1) == Some(&b'/') {
                    state = State::LineComment;
                    index += 2;
                    continue;
                }
                if byte == b'/' && bytes.get(index + 1) == Some(&b'*') {
                    state = State::BlockComment { depth: 1 };
                    index += 2;
                    continue;
                }
                if byte == b'r' {
                    let mut quote = index + 1;
                    while bytes.get(quote) == Some(&b'#') {
                        quote += 1;
                    }
                    if bytes.get(quote) == Some(&b'"') {
                        state = State::Raw {
                            hashes: quote - index - 1,
                        };
                        index = quote + 1;
                        continue;
                    }
                }
                if byte == b'"' {
                    state = State::Quoted { escaped: false };
                    index += 1;
                    continue;
                }
                if byte == b'\''
                    && let Some(end) = char_literal_end(bytes, index)
                {
                    index = end + 1;
                    continue;
                }
                if open.is_none()
                    && !awaiting_brace
                    && (!direct_only || scope_depth == 0)
                    && bytes[index..].starts_with(declaration_bytes)
                {
                    let before_is_ident = index > 0
                        && matches!(bytes[index - 1], b'_' | b'0'..=b'9' | b'a'..=b'z' | b'A'..=b'Z');
                    let after = index + declaration_bytes.len();
                    let after_is_ident = bytes.get(after).is_some_and(
                        |byte| matches!(byte, b'_' | b'0'..=b'9' | b'a'..=b'z' | b'A'..=b'Z'),
                    );
                    if !before_is_ident && !after_is_ident {
                        awaiting_brace = true;
                        signature_paren_depth = 0;
                        signature_bracket_depth = 0;
                        signature_brace_depth = 0;
                        signature_angle_depth = 0;
                        index = after;
                        continue;
                    }
                }
                if awaiting_brace {
                    match byte {
                        b'(' => signature_paren_depth += 1,
                        b')' => {
                            signature_paren_depth = signature_paren_depth.saturating_sub(1);
                        }
                        b'[' => signature_bracket_depth += 1,
                        b']' => {
                            signature_bracket_depth = signature_bracket_depth.saturating_sub(1);
                        }
                        b'<' => signature_angle_depth += 1,
                        b'>' if signature_angle_depth > 0 => signature_angle_depth -= 1,
                        b'{' if signature_paren_depth > 0
                            || signature_bracket_depth > 0
                            || signature_angle_depth > 0
                            || signature_brace_depth > 0 =>
                        {
                            signature_brace_depth += 1;
                        }
                        b'}' if signature_brace_depth > 0 => signature_brace_depth -= 1,
                        b';' if signature_paren_depth == 0
                            && signature_bracket_depth == 0
                            && signature_angle_depth == 0
                            && signature_brace_depth == 0 =>
                        {
                            awaiting_brace = false;
                        }
                        b'{' if signature_paren_depth == 0
                            && signature_bracket_depth == 0
                            && signature_angle_depth == 0
                            && signature_brace_depth == 0 =>
                        {
                            open = Some(index);
                            brace_depth = 1;
                            awaiting_brace = false;
                        }
                        _ => {}
                    }
                } else if byte == b'{' {
                    if open.is_none() {
                        if direct_only {
                            scope_depth += 1;
                        }
                    } else {
                        brace_depth += 1;
                    }
                } else if byte == b'}' {
                    if let Some(body_start) = open {
                        let Some(next_depth) = brace_depth.checked_sub(1) else {
                            return bodies;
                        };
                        brace_depth = next_depth;
                        if brace_depth == 0 {
                            bodies.push(&text[body_start + 1..index]);
                            if bodies.len() == limit {
                                return bodies;
                            }
                            open = None;
                        }
                    } else if direct_only {
                        let Some(next_depth) = scope_depth.checked_sub(1) else {
                            return bodies;
                        };
                        scope_depth = next_depth;
                    }
                }
                index += 1;
            }
            State::Quoted { escaped } => {
                state = if escaped {
                    State::Quoted { escaped: false }
                } else if byte == b'\\' {
                    State::Quoted { escaped: true }
                } else if byte == b'"' {
                    State::Normal
                } else {
                    State::Quoted { escaped: false }
                };
                index += 1;
            }
            State::Raw { hashes } => {
                index += 1;
                if byte == b'"'
                    && bytes
                        .get(index..index.saturating_add(hashes))
                        .is_some_and(|suffix| suffix.iter().all(|byte| *byte == b'#'))
                {
                    index += hashes;
                    state = State::Normal;
                }
            }
            State::LineComment => {
                index += 1;
                if byte == b'\n' {
                    state = State::Normal;
                }
            }
            State::BlockComment { depth } => {
                if byte == b'/' && bytes.get(index + 1) == Some(&b'*') {
                    state = State::BlockComment { depth: depth + 1 };
                    index += 2;
                } else if byte == b'*' && bytes.get(index + 1) == Some(&b'/') {
                    let Some(depth) = depth.checked_sub(1) else {
                        return bodies;
                    };
                    state = if depth == 0 {
                        State::Normal
                    } else {
                        State::BlockComment { depth }
                    };
                    index += 2;
                } else {
                    index += 1;
                }
            }
        }
    }
    bodies
}

fn braced_bodies<'a>(text: &'a str, declaration: &str, direct_only: bool) -> Vec<&'a str> {
    braced_bodies_limited(text, declaration, direct_only, usize::MAX, 0, &[])
}

fn braced_body<'a>(text: &'a str, declaration: &str) -> Option<&'a str> {
    braced_bodies(text, declaration, false).into_iter().next()
}

#[cfg(test)]
fn direct_braced_bodies<'a>(text: &'a str, declaration: &str) -> Vec<&'a str> {
    braced_bodies(text, declaration, true)
}

fn first_direct_braced_body<'a>(text: &'a str, declaration: &str) -> Option<&'a str> {
    braced_bodies_limited(text, declaration, true, 1, 0, &[])
        .into_iter()
        .next()
}

fn first_direct_braced_body_with_macro_scopes<'a>(
    text: &'a str,
    declaration: &str,
    source_offset: usize,
    macro_scopes: &[(usize, usize)],
) -> Option<&'a str> {
    braced_bodies_limited(text, declaration, true, 1, source_offset, macro_scopes)
        .into_iter()
        .next()
}

#[allow(clippy::too_many_lines)] // The lexer prevents nested Rust syntax from splitting fields.
fn split_rust_top_level(fragment: &str, delimiter: u8) -> Vec<&str> {
    #[derive(Clone, Copy)]
    enum State {
        Normal,
        Quoted { escaped: bool },
        Raw { hashes: usize },
        LineComment,
        BlockComment { depth: usize },
    }

    let bytes = fragment.as_bytes();
    let mut state = State::Normal;
    let mut parens = 0usize;
    let mut brackets = 0usize;
    let mut braces = 0usize;
    let mut angles = 0usize;
    let mut start = 0usize;
    let mut index = 0usize;
    let mut items = Vec::new();
    while index < bytes.len() {
        let byte = bytes[index];
        match state {
            State::Normal => {
                if byte == b'/' && bytes.get(index + 1) == Some(&b'/') {
                    state = State::LineComment;
                    index += 2;
                    continue;
                }
                if byte == b'/' && bytes.get(index + 1) == Some(&b'*') {
                    state = State::BlockComment { depth: 1 };
                    index += 2;
                    continue;
                }
                if byte == b'r' {
                    let mut quote = index + 1;
                    while bytes.get(quote) == Some(&b'#') {
                        quote += 1;
                    }
                    if bytes.get(quote) == Some(&b'"') {
                        state = State::Raw {
                            hashes: quote - index - 1,
                        };
                        index = quote + 1;
                        continue;
                    }
                }
                if byte == b'"' {
                    state = State::Quoted { escaped: false };
                    index += 1;
                    continue;
                }
                if byte == b'\''
                    && let Some(end) = char_literal_end(bytes, index)
                {
                    index = end + 1;
                    continue;
                }
                if byte == delimiter && parens == 0 && brackets == 0 && braces == 0 && angles == 0 {
                    items.push(&fragment[start..index]);
                    start = index + 1;
                    index += 1;
                    continue;
                }
                match byte {
                    b'(' => parens += 1,
                    b')' => parens = parens.saturating_sub(1),
                    b'[' => brackets += 1,
                    b']' => brackets = brackets.saturating_sub(1),
                    b'{' => braces += 1,
                    b'}' => braces = braces.saturating_sub(1),
                    b'<' => angles += 1,
                    b'>' if angles > 0 => angles -= 1,
                    _ => {}
                }
                index += 1;
            }
            State::Quoted { escaped } => {
                state = if escaped {
                    State::Quoted { escaped: false }
                } else if byte == b'\\' {
                    State::Quoted { escaped: true }
                } else if byte == b'"' {
                    State::Normal
                } else {
                    State::Quoted { escaped: false }
                };
                index += 1;
            }
            State::Raw { hashes } => {
                index += 1;
                if byte == b'"'
                    && bytes
                        .get(index..index.saturating_add(hashes))
                        .is_some_and(|suffix| suffix.iter().all(|byte| *byte == b'#'))
                {
                    index += hashes;
                    state = State::Normal;
                }
            }
            State::LineComment => {
                index += 1;
                if byte == b'\n' {
                    state = State::Normal;
                }
            }
            State::BlockComment { depth } => {
                if byte == b'/' && bytes.get(index + 1) == Some(&b'*') {
                    state = State::BlockComment { depth: depth + 1 };
                    index += 2;
                } else if byte == b'*' && bytes.get(index + 1) == Some(&b'/') {
                    state = if depth == 1 {
                        State::Normal
                    } else {
                        State::BlockComment { depth: depth - 1 }
                    };
                    index += 2;
                } else {
                    index += 1;
                }
            }
        }
    }
    items.push(&fragment[start..]);
    items
}

fn last_identifier(fragment: &str) -> Option<&str> {
    fragment
        .split(|character: char| character != '_' && !character.is_ascii_alphanumeric())
        .filter(|token| !token.is_empty())
        .next_back()
}

fn named_fields(body: &str) -> BTreeSet<String> {
    let mut fields = BTreeSet::new();
    for item in split_rust_top_level(body, b',') {
        let parts = split_rust_top_level(item, b':');
        let Some(prefix) = parts.first() else {
            continue;
        };
        let Some(field) = last_identifier(prefix) else {
            continue;
        };
        if field
            .chars()
            .all(|ch| ch == '_' || ch.is_ascii_alphanumeric())
        {
            fields.insert(field.to_string());
        }
    }
    fields
}

#[allow(clippy::too_many_lines)] // Attributes/comments must not masquerade as variants.
fn first_top_level_identifier(fragment: &str) -> Option<&str> {
    #[derive(Clone, Copy)]
    enum State {
        Normal,
        Quoted { escaped: bool },
        Raw { hashes: usize },
        LineComment,
        BlockComment { depth: usize },
    }

    let bytes = fragment.as_bytes();
    let mut state = State::Normal;
    let mut brackets = 0usize;
    let mut index = 0usize;
    while index < bytes.len() {
        let byte = bytes[index];
        match state {
            State::Normal => {
                if byte == b'/' && bytes.get(index + 1) == Some(&b'/') {
                    state = State::LineComment;
                    index += 2;
                    continue;
                }
                if byte == b'/' && bytes.get(index + 1) == Some(&b'*') {
                    state = State::BlockComment { depth: 1 };
                    index += 2;
                    continue;
                }
                if byte == b'r' {
                    let mut quote = index + 1;
                    while bytes.get(quote) == Some(&b'#') {
                        quote += 1;
                    }
                    if bytes.get(quote) == Some(&b'"') {
                        state = State::Raw {
                            hashes: quote - index - 1,
                        };
                        index = quote + 1;
                        continue;
                    }
                }
                if byte == b'"' {
                    state = State::Quoted { escaped: false };
                    index += 1;
                    continue;
                }
                match byte {
                    b'[' => brackets += 1,
                    b']' => brackets = brackets.saturating_sub(1),
                    b'_' | b'a'..=b'z' | b'A'..=b'Z' if brackets == 0 => {
                        let start = index;
                        index += 1;
                        while bytes.get(index).is_some_and(
                            |byte| matches!(byte, b'_' | b'0'..=b'9' | b'a'..=b'z' | b'A'..=b'Z'),
                        ) {
                            index += 1;
                        }
                        return fragment.get(start..index);
                    }
                    _ => {}
                }
                index += 1;
            }
            State::Quoted { escaped } => {
                state = if escaped {
                    State::Quoted { escaped: false }
                } else if byte == b'\\' {
                    State::Quoted { escaped: true }
                } else if byte == b'"' {
                    State::Normal
                } else {
                    State::Quoted { escaped: false }
                };
                index += 1;
            }
            State::Raw { hashes } => {
                index += 1;
                if byte == b'"'
                    && bytes
                        .get(index..index.saturating_add(hashes))
                        .is_some_and(|suffix| suffix.iter().all(|byte| *byte == b'#'))
                {
                    index += hashes;
                    state = State::Normal;
                }
            }
            State::LineComment => {
                index += 1;
                if byte == b'\n' {
                    state = State::Normal;
                }
            }
            State::BlockComment { depth } => {
                if byte == b'/' && bytes.get(index + 1) == Some(&b'*') {
                    state = State::BlockComment { depth: depth + 1 };
                    index += 2;
                } else if byte == b'*' && bytes.get(index + 1) == Some(&b'/') {
                    state = if depth == 1 {
                        State::Normal
                    } else {
                        State::BlockComment { depth: depth - 1 }
                    };
                    index += 2;
                } else {
                    index += 1;
                }
            }
        }
    }
    None
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SourceShape {
    Struct(BTreeSet<String>),
    Enum {
        fields: BTreeSet<String>,
        variants: BTreeSet<String>,
        tuple_variants: BTreeSet<String>,
    },
}

impl SourceShape {
    fn fields(&self) -> &BTreeSet<String> {
        match self {
            Self::Struct(fields) | Self::Enum { fields, .. } => fields,
        }
    }
}

#[cfg(test)]
fn source_shape(text: &str, name: &str) -> Option<SourceShape> {
    let module_scopes = rust_owner_scopes(text, "mod", rust_module_owner);
    source_shape_with_scopes(text, name, &module_scopes)
}

fn source_shape_with_scopes(
    text: &str,
    name: &str,
    module_scopes: &[RustOwnerScope],
) -> Option<SourceShape> {
    let structs = runtime_braced_bodies_with_scopes(text, &format!("struct {name}"), module_scopes);
    let enums = runtime_braced_bodies_with_scopes(text, &format!("enum {name}"), module_scopes);
    if let ([body], []) = (structs.as_slice(), enums.as_slice()) {
        return Some(SourceShape::Struct(named_fields(body)));
    }
    let ([], [body]) = (structs.as_slice(), enums.as_slice()) else {
        return None;
    };
    let mut fields = BTreeSet::from(["variant".to_string()]);
    let mut variants = BTreeSet::new();
    let mut tuple_variants = BTreeSet::new();
    for item in split_rust_top_level(body, b',') {
        let Some(variant) = first_top_level_identifier(item) else {
            continue;
        };
        variants.insert(variant.to_string());
        if let Some(payload) = braced_body(item, variant) {
            fields.extend(named_fields(payload));
        } else if item
            .trim_start()
            .strip_prefix(variant)
            .is_some_and(|rest| rest.trim_start().starts_with('('))
        {
            tuple_variants.insert(variant.to_string());
        }
    }
    (!variants.is_empty()).then_some(SourceShape::Enum {
        fields,
        variants,
        tuple_variants,
    })
}

fn symbol_body_has_no_rest_pattern(text: &str, symbol: &str) -> bool {
    let Some(body) = braced_body(text, &format!("fn {symbol}")) else {
        return false;
    };
    !body.contains("..")
}

#[cfg(test)]
fn function_segments(reference: &str) -> Option<Vec<&str>> {
    let segments = reference.split("::").collect::<Vec<_>>();
    canonical_function_reference(reference).then_some(segments)
}

#[cfg(test)]
fn module_scopes<'a>(text: &'a str, modules: &[&str]) -> Vec<&'a str> {
    let mut scopes = vec![text];
    for module in modules {
        let declaration = format!("mod {module}");
        scopes = scopes
            .into_iter()
            .flat_map(|scope| braced_bodies(scope, &declaration, false))
            .collect();
    }
    scopes
}

fn implementation_type_path(tokens: &[RustAuthorityToken<'_>], start: usize) -> Option<String> {
    // Only a token-level source path has a stable authority name in this
    // index. Bytewise trimming can turn `&'a Witness` into owner `a`, `dyn
    // Trait` into owner `dyn`, or whitespace around `::` into a truncated
    // owner. Reject non-path self types rather than manufacturing an item.
    let reserved_non_path = [
        "as", "async", "await", "break", "const", "continue", "dyn", "else", "enum", "extern",
        "false", "fn", "for", "if", "impl", "in", "let", "loop", "match", "mod", "move", "mut",
        "pub", "ref", "return", "static", "struct", "trait", "true", "type", "unsafe", "use",
        "where", "while", "yield",
    ];
    let valid_segment = |segment: &str| {
        canonical_symbol(segment)
            && (matches!(segment, "crate" | "self" | "super" | "Self")
                || !reserved_non_path.contains(&segment))
    };
    let raw_identifier_at = |index: usize| {
        tokens.get(index).is_some_and(|token| token.text == "r")
            && tokens.get(index + 1).is_some_and(|token| token.text == "#")
            && tokens
                .get(index + 2)
                .is_some_and(|token| canonical_symbol(token.text))
            && tokens[index].end == tokens[index + 1].start
            && tokens[index + 1].end == tokens[index + 2].start
    };
    if raw_identifier_at(start) {
        return None;
    }
    let first = tokens.get(start)?.text;
    if !valid_segment(first) {
        return None;
    }
    let mut parts = vec![first];
    let mut cursor = start;
    while tokens
        .get(cursor + 1)
        .is_some_and(|token| token.text == ":")
        && tokens
            .get(cursor + 2)
            .is_some_and(|token| token.text == ":")
    {
        let segment_index = cursor + 3;
        if raw_identifier_at(segment_index) {
            return None;
        }
        let segment = tokens.get(segment_index)?.text;
        if !valid_segment(segment) {
            return None;
        }
        parts.push(segment);
        cursor += 3;
    }
    let self_type = parts.join("::");
    canonical_function_reference(&self_type).then_some(self_type)
}

fn implementation_owner_path(module: &str, owner: &str) -> Option<String> {
    let parts = owner.split("::").collect::<Vec<_>>();
    match parts.as_slice() {
        ["crate", rest @ ..] if !rest.is_empty() => Some(rest.join("::")),
        ["self", rest @ ..] if !rest.is_empty() => {
            Some(qualify_rust_name(module, &rest.join("::")))
        }
        ["super", ..] => {
            let super_count = parts.iter().take_while(|part| **part == "super").count();
            let rest = &parts[super_count..];
            if rest.is_empty() {
                return None;
            }
            let mut parent = module
                .split("::")
                .filter(|part| !part.is_empty())
                .collect::<Vec<_>>();
            if super_count > parent.len() {
                return None;
            }
            parent.truncate(parent.len() - super_count);
            Some(qualify_rust_name(&parent.join("::"), &rest.join("::")))
        }
        _ => Some(qualify_rust_name(module, owner)),
    }
}

fn implementation_owner(header: &str) -> Option<String> {
    let tokens = rust_authority_tokens(header).ok()?;
    let (_, delimiter_depth) = rust_authority_delimiters(&tokens).ok()?;
    let implementation = tokens.iter().position(|token| token.text == "impl")?;
    let mut angle_depth = 0usize;
    let mut trait_separator = None;
    for index in implementation + 1..tokens.len() {
        if delimiter_depth[index] != 0 {
            continue;
        }
        match tokens[index].text {
            "where" if angle_depth == 0 => break,
            "for" if angle_depth == 0 => trait_separator = Some(index),
            "<" => angle_depth = angle_depth.checked_add(1)?,
            ">" if angle_depth != 0
                && !tokens
                    .get(index.wrapping_sub(1))
                    .is_some_and(|token| token.text == "-") =>
            {
                angle_depth -= 1;
            }
            _ => {}
        }
    }
    let owner = if let Some(separator) = trait_separator {
        separator + 1
    } else {
        let mut owner = implementation + 1;
        if tokens.get(owner).is_some_and(|token| token.text == "<") {
            let mut depth = 0usize;
            loop {
                if delimiter_depth.get(owner).copied()? == 0 {
                    match tokens.get(owner)?.text {
                        "<" => depth = depth.checked_add(1)?,
                        ">" if !tokens
                            .get(owner.wrapping_sub(1))
                            .is_some_and(|token| token.text == "-") =>
                        {
                            depth = depth.checked_sub(1)?;
                            owner += 1;
                            if depth == 0 {
                                break;
                            }
                            continue;
                        }
                        _ => {}
                    }
                }
                owner += 1;
            }
        }
        owner
    };
    implementation_type_path(&tokens, owner)
}

fn implementation_trait_path(header: &str) -> Option<String> {
    let tokens = rust_authority_tokens(header).ok()?;
    let (_, delimiter_depth) = rust_authority_delimiters(&tokens).ok()?;
    let implementation = tokens.iter().position(|token| token.text == "impl")?;
    let mut angle_depth = 0usize;
    let mut separator = None;
    for index in implementation + 1..tokens.len() {
        if delimiter_depth[index] != 0 {
            continue;
        }
        match tokens[index].text {
            "<" => angle_depth += 1,
            ">" if angle_depth != 0
                && !tokens
                    .get(index.wrapping_sub(1))
                    .is_some_and(|token| token.text == "-") =>
            {
                angle_depth -= 1;
            }
            "for" if angle_depth == 0 => {
                separator = Some(index);
                break;
            }
            "where" if angle_depth == 0 => break,
            _ => {}
        }
    }
    let separator = separator?;
    let mut trait_start = implementation + 1;
    if tokens
        .get(trait_start)
        .is_some_and(|token| token.text == "<")
    {
        let mut depth = 0usize;
        while trait_start < separator {
            match tokens[trait_start].text {
                "<" if delimiter_depth[trait_start] == 0 => depth += 1,
                ">" if delimiter_depth[trait_start] == 0
                    && !tokens
                        .get(trait_start.wrapping_sub(1))
                        .is_some_and(|token| token.text == "-") =>
                {
                    depth = depth.checked_sub(1)?;
                    trait_start += 1;
                    if depth == 0 {
                        break;
                    }
                    continue;
                }
                _ => {}
            }
            trait_start += 1;
        }
    }
    (trait_start < separator)
        .then(|| implementation_type_path(&tokens, trait_start))
        .flatten()
}

#[cfg(test)]
fn implementation_bodies<'a>(text: &'a str, owner: &str) -> Vec<&'a str> {
    let mut bodies = Vec::new();
    for fragment in braced_declaration_fragments(text, "impl") {
        let Some(body) = braced_bodies(fragment, "impl", false).into_iter().next() else {
            continue;
        };
        let body_start = body.as_ptr() as usize - fragment.as_ptr() as usize;
        let Some(open) = body_start.checked_sub(1) else {
            continue;
        };
        let Some(header) = fragment.get(..open) else {
            continue;
        };
        if implementation_owner(header).as_deref() == Some(owner) {
            bodies.push(body);
        }
    }
    bodies.sort_by_key(|body| body.as_ptr() as usize);
    bodies.dedup_by_key(|body| body.as_ptr() as usize);
    bodies
}

#[cfg(test)]
fn function_bodies<'a>(text: &'a str, reference: &str) -> Vec<&'a str> {
    let Some(segments) = function_segments(reference) else {
        return Vec::new();
    };
    let symbol = segments[segments.len() - 1];
    let declaration = format!("fn {symbol}");
    if segments.len() == 1 {
        return direct_braced_bodies(text, &declaration);
    }

    let mut bodies = module_scopes(text, &segments[..segments.len() - 1])
        .into_iter()
        .flat_map(|scope| direct_braced_bodies(scope, &declaration))
        .collect::<Vec<_>>();

    let owner = segments[segments.len() - 2];
    for scope in module_scopes(text, &segments[..segments.len() - 2]) {
        for implementation in implementation_bodies(scope, owner) {
            bodies.extend(direct_braced_bodies(implementation, &declaration));
        }
    }
    bodies.sort_by_key(|body| body.as_ptr() as usize);
    bodies.dedup_by_key(|body| body.as_ptr() as usize);
    bodies
}

#[cfg(test)]
fn function_body<'a>(text: &'a str, reference: &str) -> Option<&'a str> {
    let bodies = function_bodies(text, reference);
    let [body] = bodies.as_slice() else {
        return None;
    };
    Some(*body)
}

fn braced_declaration_fragments_scoped<'a>(
    text: &'a str,
    declaration: &str,
    direct_only: bool,
) -> Vec<&'a str> {
    let mut fragments = Vec::new();
    for body in braced_bodies(text, declaration, direct_only) {
        let body_start = body.as_ptr() as usize - text.as_ptr() as usize;
        let close = body_start + body.len();
        let start = text[..body_start]
            .match_indices(declaration)
            .filter_map(|(start, _)| {
                let candidate = text.get(start..=close)?;
                braced_bodies(candidate, declaration, false)
                    .first()
                    .is_some_and(|candidate_body| candidate_body.as_ptr() == body.as_ptr())
                    .then_some(start)
            })
            .last();
        if let Some(start) = start
            && let Some(fragment) = text.get(start..=close)
        {
            fragments.push(fragment);
        }
    }
    fragments
}

fn braced_declaration_fragments<'a>(text: &'a str, declaration: &str) -> Vec<&'a str> {
    braced_declaration_fragments_scoped(text, declaration, false)
}

fn runtime_braced_bodies_with_scopes<'a>(
    text: &'a str,
    declaration: &str,
    module_scopes: &[RustOwnerScope],
) -> Vec<&'a str> {
    braced_declaration_fragments(text, declaration)
        .into_iter()
        .filter_map(|fragment| {
            let start = fragment.as_ptr() as usize - text.as_ptr() as usize;
            rust_item_is_runtime_active_with_scopes(text, start, module_scopes)
                .then(|| {
                    braced_bodies(fragment, declaration, false)
                        .into_iter()
                        .next()
                })
                .flatten()
        })
        .collect()
}

#[derive(Clone)]
struct RustOwnerScope {
    start: usize,
    end: usize,
    name: String,
    cfg_attributes: Vec<String>,
    semantic_header: Option<Vec<u8>>,
    semantic_header_range: Option<(usize, usize)>,
    trait_name: Option<String>,
    header_has_conditional: bool,
    generic_type_bindings: BTreeSet<String>,
    generic_const_bindings: BTreeSet<String>,
    generic_bindings_valid: bool,
}

fn rust_item_locator(
    path: &str,
    module_scopes: &[RustOwnerScope],
    item_start: usize,
    kind: &str,
    symbol: &str,
) -> String {
    let module = rust_module_path(module_scopes, item_start);
    let module = if module.is_empty() {
        "<root>".to_string()
    } else {
        module
    };
    format!("{path}#{module}::{kind}:{symbol}")
}

fn rust_module_path(module_scopes: &[RustOwnerScope], item_start: usize) -> String {
    let mut scopes = module_scopes
        .iter()
        .filter(|scope| scope.start <= item_start && item_start < scope.end)
        .collect::<Vec<_>>();
    scopes.sort_by(|left, right| {
        (left.start, std::cmp::Reverse(left.end)).cmp(&(right.start, std::cmp::Reverse(right.end)))
    });
    scopes
        .into_iter()
        .filter(|scope| !scope.name.is_empty())
        .map(|scope| scope.name.as_str())
        .collect::<Vec<_>>()
        .join("::")
}

fn attached_rust_attributes(text: &str, item_start: usize) -> Vec<String> {
    let prefix = &text[..item_start.min(text.len())];
    let lines = prefix.lines().collect::<Vec<_>>();
    let mut cursor = lines.len();
    let mut attributes = Vec::new();
    while cursor > 0 {
        cursor -= 1;
        let line = lines[cursor].trim();
        if line.is_empty()
            || line.starts_with("//")
            || line.starts_with("/*")
            || line.starts_with('*')
            || line.ends_with("*/")
        {
            continue;
        }
        let attribute = if line.starts_with("#[") {
            Some(line.to_string())
        } else if line.ends_with(']') {
            let end = cursor;
            while cursor > 0 && !lines[cursor].trim().starts_with("#[") {
                cursor -= 1;
            }
            lines[cursor]
                .trim()
                .starts_with("#[")
                .then(|| lines[cursor..=end].join(""))
        } else {
            None
        };
        let Some(attribute) = attribute else {
            break;
        };
        attributes.push(
            attribute
                .chars()
                .filter(|character| !character.is_ascii_whitespace())
                .collect(),
        );
    }
    attributes
}

fn cfg_attributes(text: &str, item_start: usize) -> Vec<String> {
    let lexical = RustSourceLexicalIndex::new(text);
    cfg_attributes_with_lexical(text, item_start, lexical.as_ref().ok())
}

fn cfg_attributes_with_lexical(
    text: &str,
    item_start: usize,
    lexical: Option<&RustSourceLexicalIndex<'_>>,
) -> Vec<String> {
    let tokenized = lexical.map_or_else(
        || Err("Rust authority lexical index is unavailable".to_string()),
        |lexical| tokenized_rust_item_cfg_attributes_with_lexical(text, item_start, lexical),
    );
    let mut attributes =
        tokenized.unwrap_or_else(|_| vec!["#[cfg(identity_authority_parse_failed)]".to_string()]);
    attributes.sort();
    attributes.dedup();
    attributes
}

/// Recover conditional outer attributes from the semantic item prefix rather
/// than from the bytes immediately preceding the keyword. This matters for
/// ordinary formatted Rust such as `#[cfg(...)]\npub const ...`: the `pub`
/// line separates the keyword from the attribute, but it does not separate the
/// attribute from the item. A malformed token stream is an authority failure,
/// never permission to silently discard the condition.
fn tokenized_rust_item_cfg_attributes_with_lexical(
    text: &str,
    item_start: usize,
    lexical: &RustSourceLexicalIndex<'_>,
) -> Result<Vec<String>, String> {
    let keyword = lexical
        .token_indexes_by_start
        .get(&item_start)
        .copied()
        .ok_or_else(|| format!("no Rust item token starts at byte {item_start}"))?;
    let leader = lexical.item_leaders[keyword];
    let mut attributes = Vec::new();
    let mut cursor = leader;
    while cursor < keyword {
        if lexical.tokens[cursor].text != "#" {
            cursor += 1;
            continue;
        }
        let mut open = cursor + 1;
        if lexical
            .tokens
            .get(open)
            .is_some_and(|token| token.text == "!")
        {
            open += 1;
        }
        if !lexical
            .tokens
            .get(open)
            .is_some_and(|token| token.text == "[")
        {
            cursor += 1;
            continue;
        }
        let close = lexical.pairs[open].ok_or_else(|| {
            format!(
                "unbalanced Rust item attribute beginning at byte {}",
                lexical.tokens[cursor].start
            )
        })?;
        if close >= keyword {
            return Err(format!(
                "Rust item attribute at byte {} crosses its keyword",
                lexical.tokens[cursor].start
            ));
        }
        if lexical
            .tokens
            .get(open + 1)
            .is_some_and(|token| matches!(token.text, "cfg" | "cfg_attr"))
        {
            attributes.push(
                text[lexical.tokens[cursor].start..lexical.tokens[close].end]
                    .chars()
                    .filter(|character| !character.is_ascii_whitespace())
                    .collect(),
            );
        }
        cursor = close + 1;
    }
    Ok(attributes)
}

fn rust_item_has_macro_use_attribute(text: &str, item_start: usize) -> bool {
    let Ok(tokens) = rust_authority_tokens(text) else {
        return true;
    };
    let Ok((pairs, outer_depth)) = rust_authority_delimiters(&tokens) else {
        return true;
    };
    let Some(keyword) = tokens.iter().position(|token| token.start == item_start) else {
        return true;
    };
    let leaders = rust_item_leaders(&tokens, &outer_depth);
    let mut cursor = leaders[keyword];
    while cursor < keyword {
        if tokens[cursor].text != "#" {
            cursor += 1;
            continue;
        }
        let mut open = cursor + 1;
        if tokens.get(open).is_some_and(|token| token.text == "!") {
            open += 1;
        }
        if !tokens.get(open).is_some_and(|token| token.text == "[") {
            cursor += 1;
            continue;
        }
        let Some(close) = pairs[open] else {
            return true;
        };
        let head = tokens.get(open + 1).map(|token| token.text);
        let cfg_attr_macro_use = if head == Some("cfg_attr")
            && tokens.get(open + 2).is_some_and(|token| token.text == "(")
        {
            let arguments_open = open + 2;
            let Some(arguments_close) = pairs[arguments_open] else {
                return true;
            };
            let comma = (arguments_open + 1..arguments_close).find(|candidate| {
                tokens[*candidate].text == ","
                    && outer_depth[*candidate] == outer_depth[arguments_open] + 1
            });
            comma.is_some_and(|comma| {
                tokens[comma + 1..arguments_close]
                    .iter()
                    .any(|token| token.text == "macro_use")
            })
        } else {
            false
        };
        if head == Some("macro_use") || cfg_attr_macro_use {
            return true;
        }
        cursor = close + 1;
    }
    false
}

/// Return conditional inner attributes that govern one lexical Rust scope.
///
/// Inner attributes are not attached to the first item: `#![cfg(...)]` applies
/// to the containing file or module. Treating it as ordinary prefix text would
/// let later declarations escape the condition. A malformed token stream
/// returns an error so callers can make the whole scope non-authoritative.
fn rust_scope_inner_cfg_attributes(text: &str) -> Result<Vec<String>, String> {
    let tokens = rust_authority_tokens(text)?;
    let (pairs, outer_depth) = rust_authority_delimiters(&tokens)?;
    let mut attributes = Vec::new();
    let mut index = 0usize;
    while index + 2 < tokens.len() {
        if tokens[index].text != "#"
            || tokens[index + 1].text != "!"
            || tokens[index + 2].text != "["
            || outer_depth[index] != 0
            || outer_depth[index + 1] != 0
            || outer_depth[index + 2] != 0
        {
            index += 1;
            continue;
        }
        let Some(close) = pairs[index + 2] else {
            return Err(format!(
                "unbalanced lexical-scope inner attribute at byte {}",
                tokens[index].start
            ));
        };
        if tokens
            .get(index + 3)
            .is_some_and(|token| matches!(token.text, "cfg" | "cfg_attr"))
        {
            let fragment = &text[tokens[index].start..tokens[close].end];
            let Some(without_bang) = fragment.strip_prefix("#!") else {
                return Err("invalid lexical-scope inner attribute prefix".to_string());
            };
            attributes.push(
                format!("#{without_bang}")
                    .chars()
                    .filter(|character| !character.is_ascii_whitespace())
                    .collect(),
            );
        }
        index = close + 1;
    }
    Ok(attributes)
}

fn fail_closed_scope_cfg_attributes(text: &str) -> Vec<String> {
    rust_scope_inner_cfg_attributes(text)
        .unwrap_or_else(|_| vec!["#[cfg(identity_authority_parse_failed)]".to_string()])
}

#[allow(clippy::too_many_lines)] // One nesting pass keeps owner bytes, cfg gates, and offsets aligned.
fn rust_owner_scopes(
    text: &str,
    declaration: &str,
    owner: impl Fn(&str) -> Option<String>,
) -> Vec<RustOwnerScope> {
    let lexical = RustSourceLexicalIndex::new(text);
    rust_owner_scopes_with_lexical(text, declaration, owner, lexical.as_ref().ok(), None)
}

fn rust_owner_scopes_with_lexical(
    text: &str,
    declaration: &str,
    owner: impl Fn(&str) -> Option<String>,
    lexical: Option<&RustSourceLexicalIndex<'_>>,
    known_module_scopes: Option<&[RustOwnerScope]>,
) -> Vec<RustOwnerScope> {
    let mut scopes = Vec::new();
    let mut fragments = Vec::new();
    if declaration == "mod" {
        scopes.push(RustOwnerScope {
            start: 0,
            end: text.len(),
            name: String::new(),
            cfg_attributes: fail_closed_scope_cfg_attributes(text),
            semantic_header: None,
            semantic_header_range: None,
            trait_name: None,
            header_has_conditional: false,
            generic_type_bindings: BTreeSet::new(),
            generic_const_bindings: BTreeSet::new(),
            generic_bindings_valid: true,
        });
        // The body scanner consumes an outer inline module as one declaration,
        // so a non-direct scan cannot also report modules nested inside it.
        // Recursing through direct children preserves every lexical module
        // path and every containing cfg condition without admitting block-local
        // modules as file-addressable authority.
        let mut pending = vec![text];
        while let Some(scope) = pending.pop() {
            for fragment in braced_declaration_fragments_scoped(scope, declaration, true) {
                let Some(body) = braced_bodies(fragment, declaration, false)
                    .into_iter()
                    .next()
                else {
                    continue;
                };
                fragments.push(fragment);
                pending.push(body);
            }
        }
    } else {
        fragments = braced_declaration_fragments(text, declaration);
    }
    let owned_implementation_modules = (declaration == "impl" && known_module_scopes.is_none())
        .then(|| rust_owner_scopes_with_lexical(text, "mod", rust_module_owner, lexical, None));
    let implementation_modules = (declaration == "impl").then(|| {
        known_module_scopes.unwrap_or_else(|| {
            owned_implementation_modules
                .as_deref()
                .expect("implementation fallback module scopes are present")
        })
    });
    for fragment in fragments {
        let fragment_start = fragment.as_ptr() as usize - text.as_ptr() as usize;
        if declaration == "impl" {
            let Some(module_scopes) = implementation_modules.as_ref() else {
                continue;
            };
            let Some(lexical) = lexical else {
                continue;
            };
            let Some(keyword) = lexical
                .token_indexes_by_start
                .get(&fragment_start)
                .copied()
                .filter(|keyword| lexical.tokens[*keyword].text == "impl")
            else {
                continue;
            };
            let module_depth = module_scopes
                .iter()
                .filter(|scope| {
                    !scope.name.is_empty()
                        && scope.start <= fragment_start
                        && fragment_start < scope.end
                })
                .count();
            if lexical.outer_depth[keyword] != module_depth
                || !rust_implementation_item_prefix_is_supported(
                    &lexical.tokens,
                    &lexical.pairs,
                    lexical.item_leaders[keyword],
                    keyword,
                )
            {
                // `impl Trait` in an argument/return type and block-local
                // items are not file-addressable implementation authority.
                continue;
            }
        }
        let Some(body) = braced_bodies(fragment, declaration, false)
            .into_iter()
            .next()
        else {
            continue;
        };
        let body_start_in_fragment = body.as_ptr() as usize - fragment.as_ptr() as usize;
        let Some(open) = body_start_in_fragment.checked_sub(1) else {
            continue;
        };
        let Some(header) = fragment.get(..open) else {
            continue;
        };
        let Some(name) = owner(header) else {
            continue;
        };
        let start = body.as_ptr() as usize - text.as_ptr() as usize;
        let mut scope_cfg_attributes = cfg_attributes_with_lexical(text, fragment_start, lexical);
        scope_cfg_attributes.extend(fail_closed_scope_cfg_attributes(body));
        let (
            semantic_header,
            semantic_header_range,
            trait_name,
            header_has_conditional,
            generic_type_bindings,
            generic_const_bindings,
            generic_bindings_valid,
        ) = if declaration == "impl" {
            let semantic_header_start = lexical
                .and_then(|lexical| {
                    lexical
                        .token_indexes_by_start
                        .get(&fragment_start)
                        .copied()
                        .filter(|keyword| lexical.tokens[*keyword].text == "impl")
                        .map(|keyword| lexical.tokens[lexical.item_leaders[keyword]].start)
                })
                .unwrap_or(fragment_start);
            let absolute_open = start.saturating_sub(1);
            let semantic_source = text.get(semantic_header_start..absolute_open);
            let semantic_header =
                semantic_source.and_then(|header| canonical_rust_authority_fragment(header).ok());
            let semantic_header_range = semantic_source.map(|header| {
                let start = header.as_ptr() as usize - text.as_ptr() as usize;
                (start, start + header.len())
            });
            let generic_bindings = semantic_source
                .and_then(|header| rust_implementation_generic_bindings(header).ok());
            let generic_bindings_valid = generic_bindings.is_some();
            let (generic_type_bindings, generic_const_bindings) =
                generic_bindings.unwrap_or_default();
            (
                semantic_header,
                semantic_header_range,
                implementation_trait_path(header),
                semantic_source
                    .and_then(|header| rust_authority_has_conditional_attribute(header).ok())
                    .unwrap_or(true),
                generic_type_bindings,
                generic_const_bindings,
                generic_bindings_valid,
            )
        } else {
            (
                None,
                None,
                None,
                false,
                BTreeSet::new(),
                BTreeSet::new(),
                true,
            )
        };
        scopes.push(RustOwnerScope {
            start,
            end: start + body.len(),
            name,
            cfg_attributes: scope_cfg_attributes,
            semantic_header,
            semantic_header_range,
            trait_name,
            header_has_conditional,
            generic_type_bindings,
            generic_const_bindings,
            generic_bindings_valid,
        });
    }
    scopes.sort_by(|left, right| (left.start, left.end).cmp(&(right.start, right.end)));
    scopes.dedup_by(|left, right| {
        left.start == right.start && left.end == right.end && left.name == right.name
    });
    scopes
}

fn rust_module_owner(header: &str) -> Option<String> {
    let tokens = rust_authority_tokens(header).ok()?;
    let module = tokens.iter().position(|token| token.text == "mod")?;
    let name = tokens.get(module + 1)?;
    if name.text == "r"
        && tokens
            .get(module + 2)
            .is_some_and(|token| token.text == "#")
        && tokens
            .get(module + 3)
            .is_some_and(|token| canonical_symbol(token.text))
        && name.end == tokens[module + 2].start
        && tokens[module + 2].end == tokens[module + 3].start
    {
        return None;
    }
    canonical_symbol(name.text).then(|| name.text.to_string())
}

fn rust_item_is_runtime_active_with_scopes(
    text: &str,
    item_start: usize,
    module_scopes: &[RustOwnerScope],
) -> bool {
    cfg_attributes(text, item_start).is_empty()
        && module_scopes
            .iter()
            .filter(|scope| scope.start <= item_start && item_start < scope.end)
            .all(|scope| scope.cfg_attributes.is_empty())
}

fn rust_item_is_test_active_with_scopes(
    item_start: usize,
    module_scopes: &[RustOwnerScope],
) -> bool {
    module_scopes
        .iter()
        .filter(|scope| scope.start <= item_start && item_start < scope.end)
        .flat_map(|scope| scope.cfg_attributes.iter())
        .all(|attribute| attribute == "#[cfg(test)]")
}

#[allow(clippy::too_many_lines)] // Function discovery and scope exclusions share one offset model.
fn rust_function_fragment_index_with_scopes<'a>(
    text: &'a str,
    modules: &[RustOwnerScope],
    implementations: &[RustOwnerScope],
    macro_rules_scopes: &[(usize, usize)],
    macro_invocation_scopes: &[(usize, usize)],
) -> (BTreeMap<String, Vec<&'a str>>, BTreeMap<usize, usize>) {
    struct FunctionSpan<'a> {
        symbol: String,
        start: usize,
        body_start: usize,
        body_end: usize,
        fragment: &'a str,
    }

    let Ok(tokens) = rust_authority_tokens(text) else {
        return (BTreeMap::new(), BTreeMap::new());
    };
    let Ok((_, outer_depth)) = rust_authority_delimiters(&tokens) else {
        return (BTreeMap::new(), BTreeMap::new());
    };
    let function_depths = tokens
        .iter()
        .enumerate()
        .filter(|(_, token)| token.text == "fn")
        .map(|(index, token)| (token.start, outer_depth[index]))
        .collect::<BTreeMap<_, _>>();
    let semantic_item_starts = rust_semantic_item_starts(text);
    let starts = rust_function_starts(text)
        .into_iter()
        .filter(|(_, start)| {
            !macro_rules_scopes
                .iter()
                .chain(macro_invocation_scopes)
                .any(|(scope_start, scope_end)| scope_start <= start && start < scope_end)
        })
        .collect::<Vec<_>>();
    let mut spans = Vec::new();
    for (index, (symbol, start)) in starts.iter().enumerate() {
        let declaration = format!("fn {symbol}");
        let Some(body) = first_direct_braced_body_with_macro_scopes(
            &text[*start..],
            &declaration,
            *start,
            macro_invocation_scopes,
        ) else {
            continue;
        };
        let body_start = body.as_ptr() as usize - text.as_ptr() as usize;
        if starts
            .get(index + 1)
            .is_some_and(|(_, next_start)| *next_start < body_start)
        {
            continue;
        }
        let body_end = body_start + body.len();
        let fragment_start = semantic_item_starts.get(start).copied().unwrap_or(*start);
        let Some(fragment) = text.get(fragment_start..=body_end) else {
            continue;
        };
        spans.push(FunctionSpan {
            symbol: symbol.clone(),
            start: *start,
            body_start,
            body_end,
            fragment,
        });
    }

    let mut index = BTreeMap::<String, Vec<&str>>::new();
    let mut keyword_starts = BTreeMap::new();
    let mut active_function_ends = Vec::<usize>::new();
    for span in &spans {
        active_function_ends.retain(|end| span.start < *end);
        let nested_in_function = !active_function_ends.is_empty();
        if nested_in_function {
            // The enclosing function fragment already binds an inner item.
            // An inner `fn` cannot be addressed as a file- or module-level
            // schema authority and must not satisfy a bare reference.
            continue;
        }
        let mut module_scopes = modules
            .iter()
            .filter(|scope| {
                !scope.name.is_empty() && scope.start <= span.start && span.start < scope.end
            })
            .collect::<Vec<_>>();
        module_scopes.sort_by(|left, right| {
            (left.start, std::cmp::Reverse(left.end))
                .cmp(&(right.start, std::cmp::Reverse(right.end)))
        });
        let module_depth = module_scopes.len();
        let modules = module_scopes
            .into_iter()
            .map(|scope| scope.name.as_str())
            .collect::<Vec<_>>();
        let module = modules.join("::");
        let implementation = implementations
            .iter()
            .filter(|scope| scope.start <= span.start && span.start < scope.end)
            .min_by_key(|scope| scope.end - scope.start);
        let expected_depth = module_depth + usize::from(implementation.is_some());
        if function_depths.get(&span.start).copied() != Some(expected_depth) {
            // Only a direct module item or a direct impl child can be named as
            // an implementation authority. Trait defaults, const/static
            // initializer items, and other expression-nested functions do not
            // have a file-addressable Rust path even when their spelling is
            // unique.
            continue;
        }

        let full = if let Some(implementation) = implementation {
            let Some(owner) = implementation_owner_path(&module, &implementation.name) else {
                continue;
            };
            qualify_rust_name(&owner, &span.symbol)
        } else {
            qualify_rust_name(&module, &span.symbol)
        };
        index.entry(full.clone()).or_default().push(span.fragment);
        let fragment_start = span.fragment.as_ptr() as usize - text.as_ptr() as usize;
        keyword_starts.insert(fragment_start, span.start);
        if let Some(implementation) = implementation
            && module.is_empty()
        {
            let alias = format!("{}::{}", implementation.name, span.symbol);
            if alias != full {
                index.entry(alias).or_default().push(span.fragment);
            }
        }
        active_function_ends.push(span.body_end);
        active_function_ends.sort_unstable();
        let _ = span.body_start;
    }
    for fragments in index.values_mut() {
        fragments.sort_by_key(|fragment| fragment.as_ptr() as usize);
        fragments.dedup_by_key(|fragment| fragment.as_ptr() as usize);
    }
    (index, keyword_starts)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RustValueKind {
    Const,
    Static,
}

#[derive(Clone, Copy)]
struct RustValueDeclaration<'a> {
    kind: RustValueKind,
    fragment: &'a str,
    keyword_start: usize,
    associated: bool,
}

struct RustRootMacroDefinition<'a> {
    fragment: &'a str,
    inner_attributes: Vec<&'a str>,
}

#[derive(Clone, Copy)]
struct RustEnumVariantAuthority<'a> {
    enum_fragment: &'a str,
    variant_fragment: &'a str,
    conditional: bool,
    enum_closed: bool,
}

struct RustSourceIndex<'a> {
    text: &'a str,
    lexical: Result<RustSourceLexicalIndex<'a>, String>,
    functions: BTreeMap<String, Vec<&'a str>>,
    function_keyword_starts: BTreeMap<usize, usize>,
    values: BTreeMap<String, Vec<RustValueDeclaration<'a>>>,
    use_aliases: BTreeMap<String, Vec<usize>>,
    external_source_bindings: BTreeMap<String, Vec<usize>>,
    type_aliases: BTreeSet<String>,
    nominal_type_names: BTreeSet<String>,
    trait_names: BTreeSet<String>,
    direct_type_declarations: BTreeMap<String, Vec<usize>>,
    enum_variants: BTreeMap<String, Vec<RustEnumVariantAuthority<'a>>>,
    generated_item_macros: BTreeMap<String, BTreeSet<String>>,
    generated_item_macro_invocations: Vec<RustItemMacroInvocation>,
    source_macro_rules: BTreeSet<String>,
    root_macro_rules: BTreeMap<String, Result<RustRootMacroDefinition<'a>, String>>,
    module_scopes: Vec<RustOwnerScope>,
    implementation_scopes: Vec<RustOwnerScope>,
}

impl<'a> RustSourceIndex<'a> {
    fn new(text: &'a str) -> Self {
        let lexical = RustSourceLexicalIndex::new(text);
        let module_scopes = rust_owner_scopes_with_lexical(
            text,
            "mod",
            rust_module_owner,
            lexical.as_ref().ok(),
            None,
        );
        let implementations = rust_owner_scopes_with_lexical(
            text,
            "impl",
            implementation_owner,
            lexical.as_ref().ok(),
            Some(&module_scopes),
        );
        let macro_rules_scopes = rust_macro_rules_scopes(text);
        let macro_invocation_scopes = rust_macro_invocation_scopes(text);
        let (functions, function_keyword_starts) = rust_function_fragment_index_with_scopes(
            text,
            &module_scopes,
            &implementations,
            &macro_rules_scopes,
            &macro_invocation_scopes,
        );
        let values = rust_value_declaration_index(
            text,
            &module_scopes,
            &implementations,
            &macro_rules_scopes,
            &macro_invocation_scopes,
        );
        let use_aliases = rust_use_alias_index(
            text,
            &module_scopes,
            &macro_rules_scopes,
            &macro_invocation_scopes,
        );
        let external_source_bindings = rust_external_source_binding_index(
            text,
            &module_scopes,
            &macro_rules_scopes,
            &macro_invocation_scopes,
        );
        let mut type_aliases = BTreeSet::new();
        let mut nominal_type_names = BTreeSet::new();
        let mut trait_names = BTreeSet::new();
        let mut direct_type_declarations = BTreeMap::<String, Vec<usize>>::new();
        for keyword in ["type", "struct", "enum", "union", "trait"] {
            let declarations = rust_direct_named_item_declaration_index(
                text,
                keyword,
                &module_scopes,
                &macro_rules_scopes,
                &macro_invocation_scopes,
            );
            for name in declarations.keys() {
                match keyword {
                    "type" => {
                        type_aliases.insert(name.clone());
                    }
                    "struct" | "enum" | "union" => {
                        nominal_type_names.insert(name.clone());
                    }
                    "trait" => {
                        trait_names.insert(name.clone());
                    }
                    _ => unreachable!("closed direct type declaration keyword set"),
                }
            }
            for (name, declarations) in declarations {
                direct_type_declarations
                    .entry(name)
                    .or_default()
                    .extend(declarations);
            }
        }
        for declarations in direct_type_declarations.values_mut() {
            declarations.sort_unstable();
            declarations.dedup();
        }
        let enum_variants = rust_direct_enum_variant_index(
            text,
            &module_scopes,
            &macro_rules_scopes,
            &macro_invocation_scopes,
            lexical.as_ref().ok(),
        );
        let generated_item_macro_invocations =
            rust_direct_item_macro_invocations(text, &module_scopes, &macro_rules_scopes);
        let generated_item_macros = rust_direct_item_macro_index(&generated_item_macro_invocations);
        let macro_rules_definition_tokens = lexical
            .as_ref()
            .map(|lexical| rust_source_macro_rule_definition_tokens(&lexical.tokens))
            .unwrap_or_default();
        let source_macro_rules = macro_rules_definition_tokens
            .keys()
            .cloned()
            .collect::<BTreeSet<_>>();
        let root_inner_attributes = lexical.as_ref().map_err(Clone::clone).and_then(|lexical| {
            root_inner_attribute_fragments(
                text,
                &lexical.tokens,
                &lexical.pairs,
                &lexical.outer_depth,
            )
        });
        let root_macro_rules = source_macro_rules
            .iter()
            .map(|name| {
                let definition = lexical.as_ref().map_err(Clone::clone).and_then(|lexical| {
                    let inner_attributes = root_inner_attributes.clone()?;
                    exact_root_macro_rules_fragment_with_lexical(
                        text,
                        name,
                        lexical,
                        macro_rules_definition_tokens
                            .get(name)
                            .map_or(&[][..], Vec::as_slice),
                        inner_attributes,
                    )
                    .map(|(fragment, inner_attributes)| {
                        RustRootMacroDefinition {
                            fragment,
                            inner_attributes,
                        }
                    })
                });
                (name.clone(), definition)
            })
            .collect();
        Self {
            text,
            lexical,
            functions,
            function_keyword_starts,
            values,
            use_aliases,
            external_source_bindings,
            type_aliases,
            nominal_type_names,
            trait_names,
            direct_type_declarations,
            enum_variants,
            generated_item_macros,
            generated_item_macro_invocations,
            source_macro_rules,
            root_macro_rules,
            module_scopes,
            implementation_scopes: implementations,
        }
    }
}

fn rust_visible_generated_item_macros(
    index: &RustSourceIndex<'_>,
    module: &str,
) -> BTreeSet<String> {
    // Items emitted in a parent module are not inherited into a descendant's
    // unqualified namespace. Qualified `super::`/`crate::` resolution handles
    // parent authority explicitly; bare-name poisoning must stay exact to the
    // invocation module.
    index
        .generated_item_macros
        .get(module)
        .cloned()
        .unwrap_or_default()
}

fn rust_module_is_same_or_descendant(module: &str, ancestor: &str) -> bool {
    ancestor.is_empty()
        || module == ancestor
        || module
            .strip_prefix(ancestor)
            .is_some_and(|suffix| suffix.starts_with("::"))
}

fn rust_preceding_textual_macro_generator_paths(
    index: &RustSourceIndex<'_>,
    module: &str,
    before: usize,
) -> BTreeSet<String> {
    let mut hazards = BTreeSet::new();
    for invocation in &index.generated_item_macro_invocations {
        if invocation.start >= before
            || !rust_module_is_same_or_descendant(module, &invocation.module)
        {
            continue;
        }
        let provably_inert = rust_macro_identifier_tail(&invocation.path)
            && !invocation.path.contains("::")
            && exact_root_macro_rules_fragment_with_index(index, &invocation.path)
                .ok()
                .is_some_and(|(fragment, _)| {
                    validate_local_item_macro_linkage(
                        index,
                        &invocation.module,
                        &invocation.path,
                        fragment,
                    )
                    .is_ok()
                        && rust_macro_transcriber_primitive_type_names(fragment)
                            .is_ok_and(|(_, binds_idents, _)| !binds_idents)
                });
        if !provably_inert {
            hazards.insert(format!(
                "{}@{}:{}",
                invocation.path,
                if invocation.module.is_empty() {
                    "<root>"
                } else {
                    &invocation.module
                },
                invocation.start
            ));
        }
    }
    hazards
}

/// Nearest preceding token at the scanner's own depth: deeper groups are
/// skipped wholesale because their interiors were never part of the item
/// stream under analysis.
fn transcriber_stream_previous_token<'a>(
    tokens: &[RustAuthorityToken<'a>],
    delimiter_depth: &[usize],
    range_start: usize,
    position: usize,
    range_depth: usize,
) -> Option<&'a str> {
    let mut cursor = position;
    while cursor > range_start {
        cursor -= 1;
        if delimiter_depth[cursor] == range_depth {
            return Some(tokens[cursor].text);
        }
    }
    None
}

/// Over-approximate primitive-named nominal items emitted by one exact local
/// `macro_rules!` definition while ignoring matcher-only tokens.
///
/// This is intentionally not a general macro expander. It accepts only the
/// subset whose arm transcribers make type-namespace effects explicit. A
/// top-level capture is safe only when an `ident` capture names a generated
/// value item (`fn`/`const`/`static`) or an `impl` target; every other
/// top-level substitution, import, attribute, foreign item, or nested macro is
/// unbounded authority and returns `Err(())`.
#[allow(clippy::too_many_lines)] // Matcher exclusion and every fail-closed transcriber case form one audit boundary.
fn rust_macro_transcriber_primitive_type_names(
    fragment: &str,
) -> Result<(BTreeSet<String>, bool, bool), ()> {
    let tokens = rust_authority_tokens(fragment).map_err(|_| ())?;
    let (pairs, delimiter_depth) = rust_authority_delimiters(&tokens).map_err(|_| ())?;
    let definition = tokens
        .iter()
        .enumerate()
        .find_map(|(index, token)| {
            (token.text == "macro_rules" && delimiter_depth[index] == 0).then_some(index)
        })
        .ok_or(())?;
    if !tokens
        .get(definition + 1)
        .is_some_and(|token| token.text == "!")
        || !tokens
            .get(definition + 2)
            .is_some_and(|token| rust_macro_identifier_tail(token.text))
        || !tokens
            .get(definition + 3)
            .is_some_and(|token| matches!(token.text, "(" | "[" | "{"))
    {
        return Err(());
    }
    let definition_open = definition + 3;
    let definition_close = pairs[definition_open].ok_or(())?;
    let arm_depth = delimiter_depth[definition_open] + 1;
    let mut cursor = definition_open + 1;
    let mut primitive_names = BTreeSet::new();
    let mut binds_invocation_type_idents = false;
    let mut binds_meta_attributes = false;
    let mut arm_count = 0usize;
    while cursor < definition_close {
        while cursor < definition_close
            && delimiter_depth[cursor] == arm_depth
            && matches!(tokens[cursor].text, ";" | ",")
        {
            cursor += 1;
        }
        if cursor == definition_close {
            break;
        }
        if delimiter_depth[cursor] != arm_depth || !matches!(tokens[cursor].text, "(" | "[" | "{") {
            return Err(());
        }
        let matcher_open = cursor;
        let matcher_close = pairs[matcher_open].ok_or(())?;
        let arrow = matcher_close + 1;
        if !tokens.get(arrow).is_some_and(|token| token.text == "=")
            || !tokens.get(arrow + 1).is_some_and(|token| token.text == ">")
        {
            return Err(());
        }
        let transcriber_open = arrow + 2;
        if delimiter_depth
            .get(transcriber_open)
            .copied()
            .is_none_or(|depth| depth != arm_depth)
            || !tokens
                .get(transcriber_open)
                .is_some_and(|token| matches!(token.text, "(" | "[" | "{"))
        {
            return Err(());
        }
        let transcriber_close = pairs[transcriber_open].ok_or(())?;

        let mut matcher_kinds = BTreeMap::<String, String>::new();
        for position in matcher_open + 1..matcher_close {
            if tokens[position].text != "$" {
                continue;
            }
            let Some(name) = tokens
                .get(position + 1)
                .map(|token| token.text)
                .filter(|name| canonical_symbol(name))
            else {
                continue;
            };
            if !tokens
                .get(position + 2)
                .is_some_and(|token| token.text == ":")
            {
                continue;
            }
            let Some(kind) = tokens
                .get(position + 3)
                .map(|token| token.text)
                .filter(|kind| canonical_symbol(kind))
            else {
                return Err(());
            };
            if matcher_kinds
                .insert(name.to_string(), kind.to_string())
                .is_some_and(|existing| existing != kind)
            {
                return Err(());
            }
        }

        let output_depth = delimiter_depth[transcriber_open] + 1;
        // Item-stream scanner. Regions that cannot introduce module-scope
        // nominal names (attribute groups and every brace/bracket/paren
        // group: field lists, argument lists, nested blocks, fn/impl/mod
        // bodies) are skipped wholesale; only the residual item stream is
        // analyzed. This keeps every nominal-item hazard while no longer
        // poisoning primitives for benign constructs such as attribute
        // repetitions or expression-position nested macros inside impls.
        let mut scan_stack = Vec::<(usize, usize, usize)>::new();
        scan_stack.push((transcriber_open + 1, transcriber_close, output_depth));
        while let Some((range_start, range_end, range_depth)) = scan_stack.pop() {
            let mut position = range_start;
            while position < range_end {
                if delimiter_depth[position] != range_depth {
                    position += 1;
                    continue;
                }
                let token = tokens[position].text;
                if token == "#" {
                    // Attributes are only inert when their path is a
                    // literal from a closed non-generating set (doc/cfg/
                    // derive/lints never emit nominal items). Any other
                    // literal path could be a proc-macro attribute that
                    // generates arbitrary items, and a capture path is only
                    // safe when it binds a `meta` matcher whose invocation
                    // arguments the caller audits.
                    match tokens.get(position + 1).map(|token| token.text) {
                        Some("[") => {
                            let open = position + 1;
                            let close = pairs.get(open).copied().flatten().ok_or(())?;
                            let first = tokens.get(open + 1).map(|token| token.text);
                            let inert = match first {
                                Some(
                                    "allow"
                                    | "automatically_derived"
                                    | "cfg"
                                    | "cfg_attr"
                                    | "cold"
                                    | "deny"
                                    | "derive"
                                    | "deprecated"
                                    | "doc"
                                    | "forbid"
                                    | "inline"
                                    | "must_use"
                                    | "no_mangle"
                                    | "non_exhaustive"
                                    | "repr"
                                    | "track_caller"
                                    | "warn",
                                ) => true,
                                Some("$") => {
                                    let meta_capture = tokens
                                        .get(open + 2)
                                        .map(|token| token.text)
                                        .and_then(|name| matcher_kinds.get(name))
                                        .is_some_and(|kind| kind == "meta");
                                    if meta_capture {
                                        binds_meta_attributes = true;
                                    }
                                    meta_capture
                                }
                                _ => false,
                            };
                            if !inert {
                                return Err(());
                            }
                            position = close + 1;
                        }
                        _ => return Err(()),
                    }
                    continue;
                }
                if matches!(token, "use" | "extern") {
                    // A use item can bind a primitive spelling through an
                    // imported alias even inside generated code.
                    return Err(());
                }
                if matches!(token, "struct" | "enum" | "union" | "trait" | "type") {
                    let Some(name) = tokens.get(position + 1).map(|token| token.text) else {
                        return Err(());
                    };
                    if name == "$" {
                        // A metavariable-named type item is bounded by the
                        // ACTUAL invocation arguments when the capture is an
                        // `ident`: the caller resolves those arguments per
                        // invocation. Any other capture kind stays unbounded.
                        let ident_capture = tokens
                            .get(position + 2)
                            .map(|capture| capture.text)
                            .is_some_and(|capture| {
                                matcher_kinds
                                    .get(capture)
                                    .is_some_and(|kind| kind == "ident")
                            });
                        if !ident_capture {
                            return Err(());
                        }
                        binds_invocation_type_idents = true;
                    } else if rust_primitive_type_name(name) {
                        primitive_names.insert(name.to_string());
                    }
                    position += 2;
                    continue;
                }
                if token == "$" {
                    let Some(next) = tokens.get(position + 1).map(|token| token.text) else {
                        return Err(());
                    };
                    if matches!(next, "(" | "[" | "{") {
                        // A repetition splices at its own site; its body is
                        // scanned recursively at the inner depth so hazards
                        // such as `use` or item macros inside repetitions
                        // stay refused.
                        let Some(body_close) = pairs.get(position + 1).copied().flatten() else {
                            return Err(());
                        };
                        scan_stack.push((position + 2, body_close, range_depth + 1));
                        position = body_close + 1;
                        continue;
                    }
                    if !canonical_symbol(next) {
                        return Err(());
                    }
                    if next == "crate" {
                        position += 2;
                        continue;
                    }
                    // A transcriber `$name` occurrence is a USE of a
                    // matcher variable: its capture kind was declared once
                    // in the matcher, never at the use site. Reference-only
                    // captures expand to single tokens that cannot declare
                    // a nominal name outside the declaration-keyword case
                    // handled above. Any other kind is hazardous only where
                    // it could constitute a whole nominal item; splices in
                    // type/value reference positions expand to types and
                    // expressions, which declare nothing.
                    let Some(kind) = matcher_kinds.get(next) else {
                        return Err(());
                    };
                    if !matches!(kind.as_str(), "ident" | "meta" | "lifetime" | "literal") {
                        let previous = transcriber_stream_previous_token(
                            &tokens,
                            &delimiter_depth,
                            range_start,
                            position,
                            range_depth,
                        );
                        let at_item_boundary =
                            previous.is_none_or(|text| matches!(text, ";" | "{" | "}"));
                        if at_item_boundary {
                            return Err(());
                        }
                    }
                    position += 2;
                    continue;
                }
                if rust_macro_identifier_tail(token)
                    && tokens
                        .get(position + 1)
                        .is_some_and(|next| next.text == "!")
                {
                    // Outside skipped groups every nested macro invocation
                    // sits in the item stream, where its expansion could
                    // declare arbitrary nominal items.
                    return Err(());
                }
                if matches!(token, "(" | "[" | "{") {
                    position = pairs.get(position).copied().flatten().ok_or(())? + 1;
                    continue;
                }
                position += 1;
            }
        }
        arm_count += 1;
        cursor = transcriber_close + 1;
    }
    (arm_count != 0)
        .then_some((
            primitive_names,
            binds_invocation_type_idents,
            binds_meta_attributes,
        ))
        .ok_or(())
}

/// Primitive-spelling ident tokens appearing in any same-module invocation
/// of `macro_path` (a sound superset of what an `ident` capture can bind).
/// `None` when an invocation's argument list cannot be delimited — the
/// caller must poison every primitive (fail closed).
fn rust_invocation_primitive_ident_arguments(
    index: &RustSourceIndex<'_>,
    module: &str,
    macro_path: &str,
) -> Option<BTreeSet<String>> {
    let mut names = BTreeSet::new();
    for invocation in &index.generated_item_macro_invocations {
        if invocation.module != module || invocation.path != macro_path {
            continue;
        }
        let rest = index.text.get(invocation.start..)?;
        let tokens = rust_authority_tokens(rest).ok()?;
        let bang = tokens.iter().position(|token| token.text == "!")?;
        let open = bang + 1;
        if !tokens
            .get(open)
            .is_some_and(|token| matches!(token.text, "(" | "[" | "{"))
        {
            return None;
        }
        let mut depth = 0usize;
        let mut closed = false;
        for token in &tokens[open..] {
            match token.text {
                "(" | "[" | "{" => depth += 1,
                ")" | "]" | "}" => {
                    depth = depth.checked_sub(1)?;
                    if depth == 0 {
                        closed = true;
                        break;
                    }
                }
                text if rust_primitive_type_name(text) => {
                    names.insert(text.to_string());
                }
                _ => {}
            }
        }
        if !closed {
            return None;
        }
    }
    Some(names)
}

/// Every same-module invocation of `macro_path` must supply only inert
/// literal-path attributes wherever the transcriber binds a `meta` capture
/// into attribute position: a proc-macro attribute could generate arbitrary
/// nominal items, including primitive-named ones. Returns false when any
/// argument list cannot be delimited or any attribute path is not a known
/// non-generating literal (fail closed).
fn rust_invocation_meta_attributes_are_inert(
    index: &RustSourceIndex<'_>,
    module: &str,
    macro_path: &str,
) -> bool {
    for invocation in &index.generated_item_macro_invocations {
        if invocation.module != module || invocation.path != macro_path {
            continue;
        }
        let Some(rest) = index.text.get(invocation.start..) else {
            return false;
        };
        let Ok(tokens) = rust_authority_tokens(rest) else {
            return false;
        };
        let Some(bang) = tokens.iter().position(|token| token.text == "!") else {
            return false;
        };
        let open = bang + 1;
        if !tokens
            .get(open)
            .is_some_and(|token| matches!(token.text, "(" | "[" | "{"))
        {
            return false;
        }
        let mut depth = 0usize;
        let mut closed = false;
        let mut position = open;
        while position < tokens.len() {
            match tokens[position].text {
                "(" | "[" | "{" => depth += 1,
                ")" | "]" | "}" => {
                    depth = match depth.checked_sub(1) {
                        Some(next) => next,
                        None => return false,
                    };
                    if depth == 0 {
                        closed = true;
                        break;
                    }
                }
                "#" => {
                    let mut next = position + 1;
                    if tokens.get(next).is_some_and(|token| token.text == "!") {
                        // Inner attributes cannot appear in invocation args.
                        return false;
                    }
                    let Some("[") = tokens.get(next).map(|token| token.text) else {
                        return false;
                    };
                    next += 1;
                    match tokens.get(next).map(|token| token.text) {
                        Some(
                            "allow"
                            | "automatically_derived"
                            | "cfg"
                            | "cfg_attr"
                            | "cold"
                            | "deny"
                            | "derive"
                            | "deprecated"
                            | "doc"
                            | "forbid"
                            | "inline"
                            | "must_use"
                            | "no_mangle"
                            | "non_exhaustive"
                            | "repr"
                            | "track_caller"
                            | "warn",
                        ) => {}
                        _ => return false,
                    }
                }
                _ => {}
            }
            position += 1;
        }
        if !closed {
            return false;
        }
    }
    true
}

/// Whether any visible same-module item macro could generate a nominal item
/// named `dep`. Macros that fail exact binding, linkage, or analysis keep
/// the conservative refusal (true). Proven-clean macros contribute their
/// literal declaration names plus every canonical token supplied by
/// same-module invocations when they bind ident captures.
fn rust_visible_generated_names_can_cover(
    index: &RustSourceIndex<'_>,
    module: &str,
    dep: &str,
) -> bool {
    for macro_path in rust_visible_generated_item_macros(index, module) {
        let Ok((fragment, _)) = exact_root_macro_rules_fragment_with_index(index, &macro_path)
        else {
            return true;
        };
        if validate_local_item_macro_linkage(index, module, &macro_path, fragment).is_err() {
            return true;
        }
        let Ok((primitive_names, binds_invocation_type_idents, _)) =
            rust_macro_transcriber_primitive_type_names(fragment)
        else {
            return true;
        };
        if primitive_names.contains(dep) {
            return true;
        }
        if !binds_invocation_type_idents {
            continue;
        }
        for invocation in &index.generated_item_macro_invocations {
            if invocation.module != module || invocation.path != macro_path {
                continue;
            }
            let Some(text) = index.text.get(invocation.start..) else {
                return true;
            };
            let Ok(tokens) = rust_authority_tokens(text) else {
                return true;
            };
            let Some(bang) = tokens.iter().position(|token| token.text == "!") else {
                return true;
            };
            for token in tokens.iter().skip(bang + 1) {
                if token.text == dep && canonical_symbol(token.text) {
                    return true;
                }
            }
        }
    }
    false
}
fn rust_macro_matcher_token_indexes(fragment: &str) -> Result<BTreeSet<usize>, String> {
    let tokens = rust_authority_tokens(fragment)?;
    let (pairs, delimiter_depth) = rust_authority_delimiters(&tokens)?;
    let Some(definition) = tokens.iter().enumerate().find_map(|(index, token)| {
        (token.text == "macro_rules" && delimiter_depth[index] == 0).then_some(index)
    }) else {
        return Ok(BTreeSet::new());
    };
    if !tokens
        .get(definition + 3)
        .is_some_and(|token| matches!(token.text, "(" | "[" | "{"))
    {
        return Err("macro_rules definition has no delimited arm body".to_string());
    }
    let definition_open = definition + 3;
    let definition_close = pairs[definition_open]
        .ok_or_else(|| "macro_rules definition body is unbalanced".to_string())?;
    let arm_depth = delimiter_depth[definition_open] + 1;
    let mut matcher_tokens = BTreeSet::new();
    let mut cursor = definition_open + 1;
    while cursor < definition_close {
        while cursor < definition_close
            && delimiter_depth[cursor] == arm_depth
            && matches!(tokens[cursor].text, ";" | ",")
        {
            cursor += 1;
        }
        if cursor == definition_close {
            break;
        }
        if delimiter_depth[cursor] != arm_depth || !matches!(tokens[cursor].text, "(" | "[" | "{") {
            return Err(format!(
                "macro_rules arm has no direct matcher delimiter: found token {:?} at delimiter depth {}, expected depth {arm_depth}",
                tokens[cursor].text, delimiter_depth[cursor]
            ));
        }
        let matcher_close =
            pairs[cursor].ok_or_else(|| "macro_rules matcher is unbalanced".to_string())?;
        matcher_tokens.extend(cursor..=matcher_close);
        if !tokens
            .get(matcher_close + 1)
            .is_some_and(|token| token.text == "=")
            || !tokens
                .get(matcher_close + 2)
                .is_some_and(|token| token.text == ">")
            || !tokens
                .get(matcher_close + 3)
                .is_some_and(|token| matches!(token.text, "(" | "[" | "{"))
        {
            return Err("macro_rules arm has no delimited transcriber".to_string());
        }
        let transcriber_open = matcher_close + 3;
        cursor = pairs[transcriber_open]
            .ok_or_else(|| "macro_rules transcriber is unbalanced".to_string())?
            + 1;
    }
    Ok(matcher_tokens)
}

fn rust_macro_has_one_whole_type_capture(fragment: &str) -> Result<bool, String> {
    let tokens = rust_authority_tokens(fragment)?;
    let (pairs, delimiter_depth) = rust_authority_delimiters(&tokens)?;
    let Some(definition) = tokens.iter().enumerate().find_map(|(index, token)| {
        (token.text == "macro_rules" && delimiter_depth[index] == 0).then_some(index)
    }) else {
        return Ok(false);
    };
    let Some(definition_open) = tokens
        .get(definition + 3)
        .filter(|token| matches!(token.text, "(" | "[" | "{"))
        .map(|_| definition + 3)
    else {
        return Ok(false);
    };
    let Some(definition_close) = pairs[definition_open] else {
        return Ok(false);
    };
    let arm_depth = delimiter_depth[definition_open] + 1;
    let mut cursor = definition_open + 1;
    while cursor < definition_close
        && delimiter_depth[cursor] == arm_depth
        && matches!(tokens[cursor].text, ";" | ",")
    {
        cursor += 1;
    }
    if cursor == definition_close
        || delimiter_depth[cursor] != arm_depth
        || !matches!(tokens[cursor].text, "(" | "[" | "{")
    {
        return Ok(false);
    }
    let matcher_open = cursor;
    let Some(matcher_close) = pairs[matcher_open] else {
        return Ok(false);
    };
    let matcher = &tokens[matcher_open + 1..matcher_close];
    if matcher.len() != 4
        || matcher[0].text != "$"
        || !canonical_symbol(matcher[1].text)
        || matcher[2].text != ":"
        || matcher[3].text != "ty"
    {
        return Ok(false);
    }
    if !tokens
        .get(matcher_close + 1)
        .is_some_and(|token| token.text == "=")
        || !tokens
            .get(matcher_close + 2)
            .is_some_and(|token| token.text == ">")
        || !tokens
            .get(matcher_close + 3)
            .is_some_and(|token| matches!(token.text, "(" | "[" | "{"))
    {
        return Ok(false);
    }
    let transcriber_open = matcher_close + 3;
    let Some(transcriber_close) = pairs[transcriber_open] else {
        return Ok(false);
    };
    cursor = transcriber_close + 1;
    while cursor < definition_close
        && delimiter_depth[cursor] == arm_depth
        && matches!(tokens[cursor].text, ";" | ",")
    {
        cursor += 1;
    }
    Ok(cursor == definition_close)
}

/// Token positions proven to be a Type fragment by one exact, textually
/// visible local macro with a single whole-matcher `$capture:ty` arm. Broader
/// matcher shapes remain conservatively in Value dependency analysis until an
/// ordered token-tree matcher can prove their invocation positions.
fn rust_local_macro_type_argument_token_indexes(
    index: &RustSourceIndex<'_>,
    fragment: &str,
) -> Result<BTreeSet<usize>, String> {
    let tokens = rust_authority_tokens(fragment)?;
    let (pairs, _) = rust_authority_delimiters(&tokens)?;
    let fragment_start = fragment.as_ptr() as usize - index.text.as_ptr() as usize;
    let mut type_tokens = BTreeSet::new();
    for name in 0..tokens.len().saturating_sub(2) {
        if !canonical_symbol(tokens[name].text)
            || tokens[name + 1].text != "!"
            || !matches!(tokens[name + 2].text, "(" | "[" | "{")
            || (name >= 2 && tokens[name - 2].text == ":" && tokens[name - 1].text == ":")
        {
            continue;
        }
        let macro_name = tokens[name].text;
        let Ok((definition, _)) = exact_root_macro_rules_fragment_with_index(index, macro_name)
        else {
            continue;
        };
        let definition_start = definition.as_ptr() as usize - index.text.as_ptr() as usize;
        if definition_start >= fragment_start || !rust_macro_has_one_whole_type_capture(definition)?
        {
            continue;
        }
        let open = name + 2;
        let close = pairs[open]
            .ok_or_else(|| format!("local macro invocation {macro_name:?} is unbalanced"))?;
        type_tokens.extend(open + 1..close);
    }
    Ok(type_tokens)
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct RustMacroLiteralToken {
    text: String,
    adjacent_to_next: bool,
}

fn rust_macro_literal_signature(tokens: &[RustAuthorityToken<'_>]) -> Vec<RustMacroLiteralToken> {
    tokens
        .iter()
        .enumerate()
        .map(|(index, token)| RustMacroLiteralToken {
            text: token.text.to_string(),
            // Preserve every adjacency boundary, not just punctuation
            // jointness. The authority lexer intentionally remains smaller
            // than rustc's lexer and emits decimal digits one at a time, so
            // `1 2` and `12` would otherwise collapse to the same selector.
            adjacent_to_next: tokens
                .get(index + 1)
                .is_some_and(|next| token.end == next.start),
        })
        .collect()
}

fn rust_macro_ordered_literal_matchers(
    fragment: &str,
) -> Result<Vec<Option<Vec<RustMacroLiteralToken>>>, String> {
    let tokens = rust_authority_tokens(fragment)?;
    let (pairs, delimiter_depth) = rust_authority_delimiters(&tokens)?;
    let Some(definition) = tokens.iter().enumerate().find_map(|(index, token)| {
        (token.text == "macro_rules" && delimiter_depth[index] == 0).then_some(index)
    }) else {
        return Ok(Vec::new());
    };
    let Some(definition_open) = tokens
        .get(definition + 3)
        .filter(|token| matches!(token.text, "(" | "[" | "{"))
        .map(|_| definition + 3)
    else {
        return Ok(Vec::new());
    };
    let definition_close = pairs[definition_open]
        .ok_or_else(|| "macro_rules definition body is unbalanced".to_string())?;
    let arm_depth = delimiter_depth[definition_open] + 1;
    let mut cursor = definition_open + 1;
    let mut matchers = Vec::new();
    while cursor < definition_close {
        while cursor < definition_close
            && delimiter_depth[cursor] == arm_depth
            && matches!(tokens[cursor].text, ";" | ",")
        {
            cursor += 1;
        }
        if cursor == definition_close {
            break;
        }
        if delimiter_depth[cursor] != arm_depth || !matches!(tokens[cursor].text, "(" | "[" | "{") {
            return Err("macro_rules arm has no direct matcher delimiter".to_string());
        }
        let matcher_open = cursor;
        let matcher_close =
            pairs[matcher_open].ok_or_else(|| "macro_rules matcher is unbalanced".to_string())?;
        let matcher_tokens = &tokens[matcher_open + 1..matcher_close];
        matchers.push(
            (!matcher_tokens.iter().any(|token| token.text == "$"))
                .then(|| rust_macro_literal_signature(matcher_tokens)),
        );
        if !tokens
            .get(matcher_close + 1)
            .is_some_and(|token| token.text == "=")
            || !tokens
                .get(matcher_close + 2)
                .is_some_and(|token| token.text == ">")
            || !tokens
                .get(matcher_close + 3)
                .is_some_and(|token| matches!(token.text, "(" | "[" | "{"))
        {
            return Err("macro_rules arm has no delimited transcriber".to_string());
        }
        let transcriber_open = matcher_close + 3;
        cursor = pairs[transcriber_open]
            .ok_or_else(|| "macro_rules transcriber is unbalanced".to_string())?
            + 1;
    }
    Ok(matchers)
}

/// Invocation token positions proven to match a literal-only arm before any
/// dynamic arm could match. A capture/repetition arm stops the proof: later
/// same-spelled literal arms cannot override Rust's first-match semantics.
fn rust_local_macro_literal_argument_token_indexes(
    index: &RustSourceIndex<'_>,
    fragment: &str,
) -> Result<BTreeSet<usize>, String> {
    let tokens = rust_authority_tokens(fragment)?;
    let (pairs, _) = rust_authority_delimiters(&tokens)?;
    let fragment_start = fragment.as_ptr() as usize - index.text.as_ptr() as usize;
    let mut literal_tokens = BTreeSet::new();
    for name in 0..tokens.len().saturating_sub(2) {
        if !canonical_symbol(tokens[name].text)
            || tokens[name + 1].text != "!"
            || !matches!(tokens[name + 2].text, "(" | "[" | "{")
            || (name >= 2 && tokens[name - 2].text == ":" && tokens[name - 1].text == ":")
        {
            continue;
        }
        let macro_name = tokens[name].text;
        let Ok((definition, _)) = exact_root_macro_rules_fragment_with_index(index, macro_name)
        else {
            continue;
        };
        let definition_start = definition.as_ptr() as usize - index.text.as_ptr() as usize;
        if definition_start >= fragment_start {
            continue;
        }
        let open = name + 2;
        let close = pairs[open]
            .ok_or_else(|| format!("local macro invocation {macro_name:?} is unbalanced"))?;
        let arguments = rust_macro_literal_signature(&tokens[open + 1..close]);
        for matcher in rust_macro_ordered_literal_matchers(definition)? {
            let Some(matcher) = matcher else {
                break;
            };
            if matcher == arguments {
                literal_tokens.extend(open + 1..close);
                break;
            }
        }
    }
    Ok(literal_tokens)
}

fn rust_builtin_stringify_argument_token_indexes(
    index: &RustSourceIndex<'_>,
    fragment: &str,
) -> Result<BTreeSet<usize>, String> {
    let tokens = rust_authority_tokens(fragment)?;
    let (pairs, _) = rust_authority_delimiters(&tokens)?;
    let matcher_tokens = rust_macro_matcher_token_indexes(fragment)?;
    let text_start = index.text.as_ptr() as usize;
    let fragment_address = fragment.as_ptr() as usize;
    let fragment_start = fragment_address
        .checked_sub(text_start)
        .filter(|start| *start <= index.text.len())
        .ok_or_else(|| {
            "Rust authority fragment is not borrowed from its source index".to_string()
        })?;
    let mut opaque = BTreeSet::new();
    for name in 0..tokens.len().saturating_sub(2) {
        if tokens[name].text != "stringify"
            || matcher_tokens.contains(&name)
            || tokens[name + 1].text != "!"
            || !matches!(tokens[name + 2].text, "(" | "[" | "{")
            || (name >= 2 && tokens[name - 2].text == ":" && tokens[name - 1].text == ":")
        {
            continue;
        }
        let invocation_start = fragment_start + tokens[name].start;
        let source_resolution_is_builtin = if !index.source_macro_rules.contains("stringify") {
            true
        } else {
            exact_root_macro_rules_fragment_with_index(index, "stringify")
                .ok()
                .is_some_and(|(definition, _)| {
                    definition.as_ptr() as usize - index.text.as_ptr() as usize >= invocation_start
                })
        };
        let preceding_macro_generator_hazard = (0..name.saturating_sub(2)).any(|candidate| {
            canonical_symbol(tokens[candidate].text)
                && tokens[candidate + 1].text == "!"
                && matches!(tokens[candidate + 2].text, "(" | "[" | "{")
                && !matcher_tokens.contains(&candidate)
        });
        if !source_resolution_is_builtin || preceding_macro_generator_hazard {
            continue;
        }
        let open = name + 2;
        let close = pairs[open]
            .ok_or_else(|| "stringify! invocation has no closing delimiter".to_string())?;
        opaque.extend(open + 1..close);
    }
    Ok(opaque)
}

fn rust_authority_opaque_token_indexes(
    index: &RustSourceIndex<'_>,
    fragment: &str,
) -> Result<BTreeSet<usize>, String> {
    if rust_authority_contains_doc_comment(fragment)? {
        return Err(
            "Rust authority contains a doc comment whose token expansion is unsupported"
                .to_string(),
        );
    }
    let tokens = rust_authority_tokens(fragment)?;
    let mut opaque = rust_macro_matcher_token_indexes(fragment)?;
    // Preserve matcher delimiters in the masked semantic view so downstream
    // scanners can still recognize the macro_rules arm grammar. Everything
    // inside those delimiters is non-executable matcher syntax.
    opaque.retain(|token_index| {
        !matches!(tokens[*token_index].text, "(" | ")" | "[" | "]" | "{" | "}")
    });
    opaque.extend(rust_local_macro_literal_argument_token_indexes(
        index, fragment,
    )?);
    opaque.extend(rust_builtin_stringify_argument_token_indexes(
        index, fragment,
    )?);
    Ok(opaque)
}

fn rust_authority_semantic_fragment(
    index: &RustSourceIndex<'_>,
    fragment: &str,
) -> Result<String, String> {
    let tokens = rust_authority_tokens(fragment)?;
    let opaque = rust_authority_opaque_token_indexes(index, fragment)?;
    let mut bytes = fragment.as_bytes().to_vec();
    for token_index in opaque {
        let token = tokens
            .get(token_index)
            .ok_or_else(|| "opaque Rust authority token index is out of bounds".to_string())?;
        bytes[token.start..token.end].fill(b' ');
    }
    String::from_utf8(bytes)
        .map_err(|_| "masked Rust authority fragment is not valid UTF-8".to_string())
}

fn rust_visible_generated_primitive_type_names(
    index: &RustSourceIndex<'_>,
    module: &str,
) -> BTreeSet<String> {
    const PRIMITIVES: &[&str] = &[
        "bool", "char", "str", "i8", "i16", "i32", "i64", "i128", "isize", "u8", "u16", "u32",
        "u64", "u128", "usize", "f32", "f64",
    ];
    let all_primitives = || {
        PRIMITIVES
            .iter()
            .map(|primitive| (*primitive).to_string())
            .collect::<BTreeSet<_>>()
    };
    let mut shadowed = BTreeSet::new();
    for macro_path in rust_visible_generated_item_macros(index, module) {
        if !canonical_symbol(&macro_path) {
            shadowed.extend(all_primitives());
            continue;
        }
        let Ok((fragment, _)) = exact_root_macro_rules_fragment_with_index(index, &macro_path)
        else {
            // An external, qualified, raw-named, attributed, or otherwise
            // unbound item macro can emit any nominal spelling.
            shadowed.extend(all_primitives());
            continue;
        };
        // A later same-named local definition must not launder an earlier
        // imported or otherwise ambiguous item invocation. Expression/type
        // invocations of the same macro are irrelevant to the generated-item
        // namespace and must not make an otherwise exact binding ambiguous.
        if validate_local_item_macro_linkage(index, module, &macro_path, fragment).is_err() {
            shadowed.extend(all_primitives());
            continue;
        }
        match rust_macro_transcriber_primitive_type_names(fragment) {
            Ok((names, binds_invocation_type_idents, binds_meta_attributes)) => {
                shadowed.extend(names);
                if binds_invocation_type_idents {
                    match rust_invocation_primitive_ident_arguments(index, module, &macro_path) {
                        Some(bound) => shadowed.extend(bound),
                        None => shadowed.extend(all_primitives()),
                    }
                }
                if binds_meta_attributes
                    && !rust_invocation_meta_attributes_are_inert(index, module, &macro_path)
                {
                    shadowed.extend(all_primitives());
                }
            }
            Err(()) => shadowed.extend(all_primitives()),
        }
    }
    shadowed
}

fn rust_item_is_runtime_active_with_index(index: &RustSourceIndex<'_>, item_start: usize) -> bool {
    cfg_attributes_with_lexical(index.text, item_start, index.lexical.as_ref().ok()).is_empty()
        && index
            .module_scopes
            .iter()
            .filter(|scope| scope.start <= item_start && item_start < scope.end)
            .all(|scope| scope.cfg_attributes.is_empty())
        && index
            .implementation_scopes
            .iter()
            .filter(|scope| scope.start <= item_start && item_start < scope.end)
            .all(|scope| scope.cfg_attributes.is_empty())
}

fn rust_implementation_owner_at(index: &RustSourceIndex<'_>, item_start: usize) -> Option<String> {
    let implementation = index
        .implementation_scopes
        .iter()
        .filter(|scope| scope.start <= item_start && item_start < scope.end)
        .min_by_key(|scope| scope.end - scope.start)?;
    let module = rust_module_path(&index.module_scopes, item_start);
    implementation_owner_path(&module, &implementation.name)
}

fn rust_implementation_scope_at<'index>(
    index: &'index RustSourceIndex<'_>,
    item_start: usize,
) -> Option<&'index RustOwnerScope> {
    index
        .implementation_scopes
        .iter()
        .filter(|scope| scope.start <= item_start && item_start < scope.end)
        .min_by_key(|scope| scope.end - scope.start)
}

fn rust_primitive_type_name(name: &str) -> bool {
    matches!(
        name,
        "bool"
            | "char"
            | "str"
            | "i8"
            | "i16"
            | "i32"
            | "i64"
            | "i128"
            | "isize"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "u128"
            | "usize"
            | "f32"
            | "f64"
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)] // Header, lexical, and already-validated roots are deliberately explicit.
fn reject_unbound_implementation_header_dependencies(
    index: &RustSourceIndex<'_>,
    implementation: &RustOwnerScope,
    module: &str,
    owner: &str,
    trait_name: Option<&str>,
    header: &str,
    authority: &str,
) -> Result<(), String> {
    if rust_authority_contains_non_ascii_identifier(header)?
        || rust_authority_contains_raw_identifier(header)?
    {
        return Err(format!(
            "{authority} implementation header contains an unsupported identifier"
        ));
    }
    let macro_paths = rust_authority_macro_invocation_paths(header)?;
    if !macro_paths.is_empty() {
        return Err(format!(
            "{authority} implementation header invokes macro(s) {macro_paths:?}; macro-expanded header authority is unsupported"
        ));
    }
    let tokens = rust_authority_tokens(header)?;
    let (pairs, _) = rust_authority_delimiters(&tokens)?;
    let mut attribute_tokens = BTreeSet::new();
    for hash in 0..tokens.len() {
        if tokens[hash].text != "#" {
            continue;
        }
        let mut open = hash + 1;
        if tokens.get(open).is_some_and(|token| token.text == "!") {
            open += 1;
        }
        if tokens.get(open).is_some_and(|token| token.text == "[")
            && let Some(close) = pairs[open]
        {
            attribute_tokens.extend(hash..=close);
        }
    }

    let allowed_paths = [Some(owner), trait_name]
        .into_iter()
        .flatten()
        .collect::<BTreeSet<_>>();
    for path in rust_authority_function_paths(header)? {
        let candidates = rust_lexical_reference_candidates(module, None, &path)?;
        if candidates
            .iter()
            .any(|candidate| allowed_paths.contains(candidate.as_str()))
        {
            continue;
        }
        return Err(format!(
            "{authority} implementation header has additional qualified dependency {path:?}; direct, imported, and external header dependencies are unsupported until their definitions join the authority closure"
        ));
    }

    let mut allowed_identifiers = implementation.generic_type_bindings.clone();
    allowed_identifiers.extend(implementation.generic_const_bindings.iter().cloned());
    for path in allowed_paths {
        allowed_identifiers.extend(path.split("::").map(str::to_string));
    }
    for (position, token) in tokens.iter().enumerate() {
        if attribute_tokens.contains(&position)
            || !canonical_symbol(token.text)
            || token.text == "_"
            || rust_language_identifier(token.text)
            || rust_primitive_type_name(token.text)
            || allowed_identifiers.contains(token.text)
        {
            continue;
        }
        let previous = position
            .checked_sub(1)
            .and_then(|position| tokens.get(position));
        let next = tokens.get(position + 1);
        let follows_path_separator = previous.is_some_and(|token| token.text == ":")
            && position >= 2
            && tokens[position - 2].text == ":";
        let precedes_path_separator = next.is_some_and(|token| token.text == ":")
            && tokens
                .get(position + 2)
                .is_some_and(|token| token.text == ":");
        if previous.is_some_and(|token| token.text == "'")
            || next.is_some_and(|token| token.text == "'")
            || follows_path_separator
            || precedes_path_separator
        {
            continue;
        }
        let candidates = rust_lexical_reference_candidates(module, None, token.text)?;
        for candidate in &candidates {
            if let Some(binding) = rust_import_binding_for_candidate(index, candidate)
                && (binding.kind == RustImportBindingKind::Exact
                    || !rust_candidate_is_unique_runtime_direct_type(index, candidate))
            {
                return Err(format!(
                    "{authority} implementation header dependency {:?} resolves through imported or external-source binding {:?}",
                    token.text, binding.name
                ));
            }
        }
        if let Some(candidate) = candidates
            .iter()
            .find(|candidate| index.direct_type_declarations.contains_key(*candidate))
        {
            let disposition = if rust_candidate_is_unique_runtime_direct_type(index, candidate) {
                "direct local"
            } else {
                "conditional or ambiguous local"
            };
            return Err(format!(
                "{authority} implementation header has {disposition} dependency {candidate:?}; its definition is not part of the authority closure"
            ));
        }
        return Err(format!(
            "{authority} implementation header has unresolved dependency {:?}; extern-prelude and implicit type authority are unsupported",
            token.text
        ));
    }
    Ok(())
}

struct RustImplementationAuthority {
    owner: String,
    trait_name: Option<String>,
    header: Vec<u8>,
}

fn rust_implementation_authority_context(
    index: &RustSourceIndex<'_>,
    item_start: usize,
    authority: &str,
) -> Result<Option<RustImplementationAuthority>, String> {
    let Some(implementation) = rust_implementation_scope_at(index, item_start) else {
        return Ok(None);
    };
    if !implementation.generic_bindings_valid {
        return Err(format!(
            "{authority} has an implementation header whose generic bindings cannot be resolved canonically"
        ));
    }
    let module = rust_module_path(&index.module_scopes, item_start);
    let owner = implementation_owner_path(&module, &implementation.name).ok_or_else(|| {
        format!("{authority} has an implementation owner that cannot be resolved canonically")
    })?;
    if index.type_aliases.contains(&owner) {
        return Err(format!(
            "{authority} implementation owner {owner:?} is a type alias whose target is not explicit authority"
        ));
    }
    let owner_module = owner.rsplit_once("::").map_or("", |(module, _)| module);
    let generated_primitive_types =
        rust_visible_generated_primitive_type_names(index, owner_module);
    if rust_primitive_type_name(rust_qualified_name_tail(&owner))
        && generated_primitive_types.contains(rust_qualified_name_tail(&owner))
    {
        return Err(format!(
            "{authority} implementation owner {owner:?} uses a primitive spelling that a visible item-position macro can generate as a nominal type; macro-generated nominal owner authority is unsupported"
        ));
    }
    let direct_owner = (index.nominal_type_names.contains(&owner)
        && rust_candidate_is_unique_runtime_direct_type(index, &owner))
        || rust_primitive_type_name(&owner);
    if let Some(binding) = rust_import_binding_for_candidate(index, &owner)
        && (binding.kind == RustImportBindingKind::Exact || !direct_owner)
    {
        return Err(format!(
            "{authority} implementation owner {owner:?} resolves through imported or external-source binding {:?}",
            binding.name
        ));
    }
    if !direct_owner {
        return Err(format!(
            "{authority} implementation owner {owner:?} does not resolve to a direct nominal source type"
        ));
    }
    let header = implementation
        .semantic_header
        .clone()
        .ok_or_else(|| format!("{authority} implementation header could not be canonicalized"))?;
    if implementation.header_has_conditional {
        return Err(format!(
            "{authority} implementation header contains conditional authority"
        ));
    }
    let trait_name = implementation
        .trait_name
        .as_deref()
        .and_then(|name| implementation_owner_path(&module, name));
    if let Some(trait_name) = &trait_name {
        let direct_trait = index.trait_names.contains(trait_name)
            && rust_candidate_is_unique_runtime_direct_type(index, trait_name);
        if let Some(binding) = rust_import_binding_for_candidate(index, trait_name)
            && (binding.kind == RustImportBindingKind::Exact || !direct_trait)
        {
            return Err(format!(
                "{authority} implemented trait {trait_name:?} resolves through imported or external-source binding {:?}",
                binding.name
            ));
        }
        if !direct_trait {
            return Err(format!(
                "{authority} implemented trait {trait_name:?} does not resolve to a direct source trait"
            ));
        }
    }
    let (header_start, header_end) = implementation.semantic_header_range.ok_or_else(|| {
        format!("{authority} implementation header source range could not be resolved")
    })?;
    let header_source = index
        .text
        .get(header_start..header_end)
        .ok_or_else(|| format!("{authority} implementation header source range is invalid"))?;
    reject_unbound_implementation_header_dependencies(
        index,
        implementation,
        &module,
        &owner,
        trait_name.as_deref(),
        header_source,
        authority,
    )?;
    Ok(Some(RustImplementationAuthority {
        owner,
        trait_name,
        header,
    }))
}

fn rust_qualified_name_tail(name: &str) -> &str {
    name.rsplit_once("::").map_or(name, |(_, tail)| tail)
}

/// Resolve only explicit, runtime-active source-level `const` items.
///
/// Identity declarations intentionally name a bare symbol within an exact
/// source file. A same-named `static`, explicit `use ... as ...` binding, or
/// second module-local declaration makes that file-level reference ambiguous;
/// generated and nested expression-level declarations never enter the index.
fn runtime_source_const_declarations_with_index<'a>(
    _text: &'a str,
    symbol: &str,
    index: &RustSourceIndex<'a>,
) -> Vec<&'a str> {
    // Bare-symbol requests resolve the unique ROOT-level declaration. An
    // alias bound inside a NESTED module (`mod tests { use super::X; }`)
    // keys as "<module>::X" and cannot shadow the root spelling, so it does
    // not poison resolution. Only a file-root UNQUALIFIED import binding
    // the exact same name (alias key without any "::" component) does, and
    // even then the refusal stays fail-closed: text inspection alone cannot
    // disprove that the imported binding wins the root scope.
    let root_scope_shadow = index.use_aliases.keys().any(|name| *name == symbol);
    if !canonical_symbol(symbol) || root_scope_shadow {
        return Vec::new();
    }

    let declarations = index
        .values
        .iter()
        .filter(|(name, _)| rust_qualified_name_tail(name) == symbol)
        .flat_map(|(_, declarations)| declarations.iter())
        .filter(|declaration| {
            !declaration.associated
                && rust_item_is_runtime_active_with_index(index, declaration.keyword_start)
        })
        .collect::<Vec<_>>();
    if declarations
        .iter()
        .any(|declaration| declaration.kind != RustValueKind::Const)
    {
        return Vec::new();
    }

    let mut fragments = declarations
        .into_iter()
        .map(|declaration| declaration.fragment)
        .collect::<Vec<_>>();
    fragments.sort_by_key(|fragment| fragment.as_ptr() as usize);
    fragments.dedup_by_key(|fragment| fragment.as_ptr() as usize);
    fragments
}

fn function_keyword_start(text: &str, index: &RustSourceIndex<'_>, fragment: &str) -> usize {
    let fragment_start = fragment.as_ptr() as usize - text.as_ptr() as usize;
    index
        .function_keyword_starts
        .get(&fragment_start)
        .copied()
        .unwrap_or(fragment_start)
}

#[derive(Clone, Copy)]
enum RustDirectImplementationMember {
    Function,
    Const,
}

fn rust_item_is_in_exact_implementation_scope(
    index: &RustSourceIndex<'_>,
    item_start: usize,
    implementation_scope: (usize, usize),
) -> bool {
    rust_implementation_scope_at(index, item_start)
        .is_some_and(|scope| (scope.start, scope.end) == implementation_scope)
}

fn rust_direct_implementation_member(
    index: &RustSourceIndex<'_>,
    owner_scope: &str,
    member: &str,
    implementation_scope: (usize, usize),
    authority: &str,
    reference: &str,
) -> Result<Option<(String, RustDirectImplementationMember)>, String> {
    let candidate = qualify_rust_name(owner_scope, member);
    let functions = index
        .functions
        .get(&candidate)
        .into_iter()
        .flat_map(|fragments| fragments.iter().copied())
        .filter(|fragment| {
            rust_item_is_in_exact_implementation_scope(
                index,
                function_keyword_start(index.text, index, fragment),
                implementation_scope,
            )
        })
        .collect::<Vec<_>>();
    let values = index
        .values
        .get(&candidate)
        .into_iter()
        .flat_map(|declarations| declarations.iter().copied())
        .filter(|declaration| {
            rust_item_is_in_exact_implementation_scope(
                index,
                declaration.keyword_start,
                implementation_scope,
            )
        })
        .collect::<Vec<_>>();
    if values
        .iter()
        .any(|declaration| declaration.kind != RustValueKind::Const)
    {
        return Err(format!(
            "{authority} direct implementation member {reference:?} resolves to address-bearing static state; static authority is unsupported"
        ));
    }
    match (functions.as_slice(), values.as_slice()) {
        ([], []) => Ok(None),
        ([_], []) => Ok(Some((candidate, RustDirectImplementationMember::Function))),
        ([], [_]) => Ok(Some((candidate, RustDirectImplementationMember::Const))),
        _ => Err(format!(
            "{authority} implementation member {reference:?} must resolve to exactly one function or const declared in the exact current impl; found {} functions and {} constants (trait defaults and declarations from other impls require explicit authority)",
            functions.len(),
            values.len()
        )),
    }
}

fn has_function_with_index(text: &str, index: &RustSourceIndex<'_>, reference: &str) -> bool {
    let Some(fragments) = index.functions.get(reference) else {
        return false;
    };
    let [fragment] = fragments.as_slice() else {
        return false;
    };
    let start = function_keyword_start(text, index, fragment);
    rust_item_is_runtime_active_with_index(index, start)
        && !rust_semantic_function_has_conditional_attribute(fragment).unwrap_or(true)
}

fn has_function(text: &str, reference: &str) -> bool {
    let index = RustSourceIndex::new(text);
    has_function_with_index(text, &index, reference)
}

fn has_test_function_with_scopes(
    text: &str,
    symbol: &str,
    module_scopes: &[RustOwnerScope],
) -> bool {
    let declaration = format!("fn {symbol}");
    let starts = rust_function_starts(text)
        .into_iter()
        .filter_map(|(candidate, start)| (candidate == symbol).then_some(start))
        .collect::<Vec<_>>();
    let [at] = starts.as_slice() else {
        return false;
    };
    if !rust_item_is_test_active_with_scopes(*at, module_scopes) {
        return false;
    }
    let bodies = braced_bodies(text, &declaration, false);
    let [body] = bodies.as_slice() else {
        return false;
    };
    if normalized_rust_fragment(body).is_empty() {
        return false;
    }
    let prefix = &text[..*at];
    let line_start = prefix.rfind('\n').map_or(0, |index| index + 1);
    let mut saw_test = false;
    let lines = prefix[..line_start].lines().collect::<Vec<_>>();
    let mut cursor = lines.len();
    while cursor > 0 {
        cursor -= 1;
        let line = lines[cursor].trim();
        if line.is_empty()
            || line.starts_with("//")
            || line.starts_with("/*")
            || line.starts_with('*')
            || line.ends_with("*/")
        {
            continue;
        }
        let attribute = if line.starts_with("#[") {
            Some(line.to_string())
        } else if line.ends_with(']') {
            let end = cursor;
            while cursor > 0 && !lines[cursor].trim().starts_with("#[") {
                cursor -= 1;
            }
            lines[cursor]
                .trim()
                .starts_with("#[")
                .then(|| lines[cursor..=end].join(""))
        } else {
            None
        };
        if let Some(attribute) = attribute {
            if attribute.starts_with("#[ignore")
                || attribute.starts_with("#[should_panic")
                || attribute.starts_with("#[cfg(")
                || attribute.starts_with("#[cfg_attr(")
            {
                return false;
            }
            saw_test |= attribute == "#[test]";
            continue;
        }
        break;
    }
    saw_test
}

fn has_test_function(text: &str, symbol: &str) -> bool {
    let module_scopes = rust_owner_scopes(text, "mod", rust_module_owner);
    has_test_function_with_scopes(text, symbol, &module_scopes)
}

fn guard_destructures_sources_with_scopes(
    text: &str,
    symbol: &str,
    sources: &[String],
    module_scopes: &[RustOwnerScope],
) -> bool {
    let Some(body) = braced_body(text, &format!("fn {symbol}")) else {
        return false;
    };
    sources.iter().all(
        |source| match source_shape_with_scopes(text, source, module_scopes) {
            Some(SourceShape::Struct(_)) => body.contains(&format!("let {source} {{")),
            Some(SourceShape::Enum { variants, .. }) => {
                body.contains("match ")
                    && variants
                        .iter()
                        .all(|variant| body.contains(&format!("{source}::{variant}")))
            }
            None => false,
        },
    )
}

#[cfg(test)]
fn guard_destructures_sources(text: &str, symbol: &str, sources: &[String]) -> bool {
    let module_scopes = rust_owner_scopes(text, "mod", rust_module_owner);
    guard_destructures_sources_with_scopes(text, symbol, sources, &module_scopes)
}

#[allow(clippy::too_many_lines)] // One small lexer keeps schema hashes formatting-insensitive.
fn normalized_rust_fragment(fragment: &str) -> Vec<u8> {
    #[derive(Clone, Copy)]
    enum State {
        Normal,
        Quoted { escaped: bool },
        Raw { hashes: usize },
        LineComment,
        BlockComment { depth: usize },
    }

    let bytes = fragment.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut state = State::Normal;
    let mut index = 0usize;
    while index < bytes.len() {
        let byte = bytes[index];
        match state {
            State::Normal => {
                if byte.is_ascii_whitespace() {
                    index += 1;
                    continue;
                }
                if bytes.get(index + 1) == Some(&b'/') && byte == b'/' {
                    state = State::LineComment;
                    index += 2;
                    continue;
                }
                if bytes.get(index + 1) == Some(&b'*') && byte == b'/' {
                    state = State::BlockComment { depth: 1 };
                    index += 2;
                    continue;
                }
                if byte == b'r' {
                    let mut cursor = index + 1;
                    while bytes.get(cursor) == Some(&b'#') {
                        cursor += 1;
                    }
                    if bytes.get(cursor) == Some(&b'"') {
                        out.extend_from_slice(&bytes[index..=cursor]);
                        state = State::Raw {
                            hashes: cursor - index - 1,
                        };
                        index = cursor + 1;
                        continue;
                    }
                }
                if byte == b'\''
                    && let Some(end) = char_literal_end(bytes, index)
                {
                    out.extend_from_slice(&bytes[index..=end]);
                    index = end + 1;
                    continue;
                }
                out.push(byte);
                if byte == b'"' {
                    state = State::Quoted { escaped: false };
                }
                index += 1;
            }
            State::Quoted { escaped } => {
                out.push(byte);
                state = if escaped {
                    State::Quoted { escaped: false }
                } else if byte == b'\\' {
                    State::Quoted { escaped: true }
                } else if byte == b'"' {
                    State::Normal
                } else {
                    State::Quoted { escaped: false }
                };
                index += 1;
            }
            State::Raw { hashes } => {
                out.push(byte);
                index += 1;
                if byte == b'"'
                    && bytes
                        .get(index..index.saturating_add(hashes))
                        .is_some_and(|suffix| suffix.iter().all(|byte| *byte == b'#'))
                {
                    out.extend_from_slice(&bytes[index..index + hashes]);
                    index += hashes;
                    state = State::Normal;
                }
            }
            State::LineComment => {
                index += 1;
                if byte == b'\n' {
                    state = State::Normal;
                }
            }
            State::BlockComment { depth } => {
                if byte == b'/' && bytes.get(index + 1) == Some(&b'*') {
                    state = State::BlockComment { depth: depth + 1 };
                    index += 2;
                } else if byte == b'*' && bytes.get(index + 1) == Some(&b'/') {
                    let depth = depth - 1;
                    state = if depth == 0 {
                        State::Normal
                    } else {
                        State::BlockComment { depth }
                    };
                    index += 2;
                } else {
                    index += 1;
                }
            }
        }
    }
    out
}

fn append_schema_frame(out: &mut Vec<u8>, label: &str, bytes: &[u8]) {
    let label_len = u64::try_from(label.len()).expect("schema label length fits u64");
    let bytes_len = u64::try_from(bytes.len()).expect("schema fragment length fits u64");
    out.extend_from_slice(&label_len.to_le_bytes());
    out.extend_from_slice(label.as_bytes());
    out.extend_from_slice(&bytes_len.to_le_bytes());
    out.extend_from_slice(bytes);
}

fn constant_style_identifier(identifier: &str) -> bool {
    identifier
        .bytes()
        .all(|byte| byte == b'_' || byte.is_ascii_digit() || byte.is_ascii_uppercase())
        && identifier.bytes().any(|byte| byte.is_ascii_uppercase())
}

fn rust_macro_bound_identifiers(fragment: &str) -> Result<BTreeSet<String>, String> {
    let tokens = rust_authority_tokens(fragment)?;
    let mut bound = BTreeSet::new();
    for index in 0..tokens.len() {
        if tokens[index].text == "$"
            && let Some(identifier) = tokens.get(index + 1)
            && canonical_symbol(identifier.text)
        {
            bound.insert(identifier.text.to_string());
        }
        if !matches!(
            tokens[index].text,
            "impl" | "fn" | "struct" | "enum" | "trait" | "type"
        ) {
            continue;
        }
        let Some(open) = (index + 1..tokens.len()).find(|candidate| {
            tokens[*candidate].text == "<" || matches!(tokens[*candidate].text, "{" | ";" | "where")
        }) else {
            continue;
        };
        if tokens[open].text != "<" {
            continue;
        }
        let mut angle_depth = 1usize;
        for token in &tokens[open + 1..] {
            match token.text {
                "<" => angle_depth += 1,
                ">" => {
                    angle_depth -= 1;
                    if angle_depth == 0 {
                        break;
                    }
                }
                identifier if canonical_symbol(identifier) => {
                    bound.insert(identifier.to_string());
                }
                _ => {}
            }
        }
    }
    Ok(bound)
}

fn rust_macro_required_constant_candidates(fragment: &str) -> Result<BTreeSet<String>, String> {
    let tokens = rust_authority_tokens(fragment)?;
    let bound = rust_macro_bound_identifiers(fragment)?;
    let matcher_tokens = rust_macro_matcher_token_indexes(fragment)?;
    Ok(tokens
        .iter()
        .enumerate()
        .filter(|(index, token)| {
            constant_style_identifier(token.text)
                && !matcher_tokens.contains(index)
                && !bound.contains(token.text)
                && !tokens
                    .get(index.wrapping_sub(1))
                    .is_some_and(|previous| matches!(previous.text, "$" | ":"))
                && !tokens.get(index + 1).is_some_and(|next| next.text == ":")
        })
        .map(|(_, token)| token.text.to_string())
        .collect())
}

fn rust_lexical_reference_candidates(
    module: &str,
    owner_scope: Option<&str>,
    reference: &str,
) -> Result<Vec<String>, String> {
    let parts = reference.split("::").collect::<Vec<_>>();
    let mut candidates = Vec::new();
    match parts.as_slice() {
        [symbol] => {
            candidates.push(qualify_rust_name(module, symbol));
        }
        ["crate", rest @ ..] if !rest.is_empty() => candidates.push(rest.join("::")),
        ["self", rest @ ..] if !rest.is_empty() => {
            candidates.push(qualify_rust_name(module, &rest.join("::")));
        }
        ["Self", rest @ ..] if !rest.is_empty() => {
            let Some(owner_scope) = owner_scope else {
                return Err(format!(
                    "associated reference {reference:?} has no enclosing implementation owner"
                ));
            };
            candidates.push(qualify_rust_name(owner_scope, &rest.join("::")));
        }
        ["super", ..] => {
            let super_count = parts.iter().take_while(|part| **part == "super").count();
            let rest = &parts[super_count..];
            if rest.is_empty() {
                return Err(format!(
                    "parent reference {reference:?} has no referenced item"
                ));
            }
            let mut parent = module
                .split("::")
                .filter(|part| !part.is_empty())
                .collect::<Vec<_>>();
            if super_count > parent.len() {
                return Err(format!(
                    "parent reference {reference:?} escapes above the lexical crate root from module {module:?}"
                ));
            }
            parent.truncate(parent.len() - super_count);
            candidates.push(qualify_rust_name(&parent.join("::"), &rest.join("::")));
        }
        _ => {
            candidates.push(qualify_rust_name(module, reference));
            candidates.push(reference.to_string());
        }
    }
    candidates.dedup();
    Ok(candidates)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RustImportBindingKind {
    Exact,
    Wildcard,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct RustImportBinding<'a> {
    name: &'a str,
    kind: RustImportBindingKind,
}

fn rust_import_binding_for_candidate<'a>(
    index: &'a RustSourceIndex<'_>,
    candidate: &str,
) -> Option<RustImportBinding<'a>> {
    let exact = index
        .use_aliases
        .keys()
        .filter(|binding| *binding != "*" && !binding.ends_with("::*"))
        .find(|binding| {
            binding.as_str() == candidate
                || candidate
                    .strip_prefix(binding.as_str())
                    .is_some_and(|suffix| suffix.starts_with("::"))
        })
        .map(|binding| RustImportBinding {
            name: binding,
            kind: RustImportBindingKind::Exact,
        });
    if exact.is_some() {
        return exact;
    }
    let external = index
        .external_source_bindings
        .keys()
        .find(|binding| {
            binding.as_str() == candidate
                || candidate
                    .strip_prefix(binding.as_str())
                    .is_some_and(|suffix| suffix.starts_with("::"))
        })
        .map(|binding| RustImportBinding {
            name: binding,
            kind: RustImportBindingKind::Exact,
        });
    if external.is_some() {
        return external;
    }
    index
        .external_source_bindings
        .keys()
        .chain(index.use_aliases.keys())
        .find_map(|binding| {
            let prefix = if binding == "*" {
                ""
            } else {
                binding.strip_suffix("::*")?
            };
            (prefix.is_empty()
                || candidate == prefix
                || candidate
                    .strip_prefix(prefix)
                    .is_some_and(|suffix| suffix.starts_with("::")))
            .then_some(RustImportBinding {
                name: binding,
                kind: RustImportBindingKind::Wildcard,
            })
        })
}

fn runtime_source_const_dependency<'a>(
    index: &RustSourceIndex<'a>,
    module: &str,
    owner_scope: Option<&str>,
    reference: &str,
) -> Result<Option<(String, RustValueDeclaration<'a>)>, String> {
    if !canonical_function_reference(reference) {
        return Ok(None);
    }
    if owner_scope.is_none() && reference.strip_prefix("Self::").is_some() {
        return Err(format!(
            "explicit associated dependency {reference:?} has no enclosing implementation owner"
        ));
    }
    let candidates = rust_lexical_reference_candidates(module, owner_scope, reference)?;
    for candidate in &candidates {
        let imported_binding = rust_import_binding_for_candidate(index, &candidate);
        let declarations = index.values.get(candidate);
        if let Some(imported_binding) = imported_binding
            && (imported_binding.kind == RustImportBindingKind::Exact || declarations.is_none())
        {
            return Err(format!(
                "constant dependency {reference:?} resolves through imported binding {:?}; imported constant authority must be declared explicitly",
                imported_binding.name
            ));
        }
        let Some(declarations) = declarations else {
            continue;
        };
        let [declaration] = declarations.as_slice() else {
            return Err(format!(
                "constant dependency {reference:?} must resolve to exactly one runtime source item; {candidate:?} has {} declarations",
                declarations.len()
            ));
        };
        if declaration.kind != RustValueKind::Const {
            return Err(format!(
                "constant dependency {reference:?} resolves to static item {candidate:?}; mutable or address-bearing state cannot be inferred as schema authority"
            ));
        }
        if !rust_item_is_runtime_active_with_index(index, declaration.keyword_start) {
            return Err(format!(
                "constant dependency {reference:?} resolves to cfg/cfg_attr-dependent item {candidate:?}; conditional source authority is unsupported"
            ));
        }
        return Ok(Some((candidate.clone(), *declaration)));
    }
    if reference.starts_with("Self::")
        && !candidates.iter().any(|candidate| {
            index
                .functions
                .get(candidate)
                .is_some_and(|fragments| fragments.len() == 1)
        })
    {
        return Err(format!(
            "explicit associated dependency {reference:?} does not resolve to a direct source item; inherited trait defaults require explicit authority"
        ));
    }
    Ok(None)
}

fn runtime_source_const_closure<'a>(
    index: &RustSourceIndex<'a>,
    roots: impl IntoIterator<Item = (String, Option<String>, String)>,
) -> Result<BTreeMap<String, RustValueDeclaration<'a>>, String> {
    let mut pending = roots.into_iter().collect::<BTreeSet<_>>();
    let mut seen_references = BTreeSet::new();
    let mut declarations = BTreeMap::new();
    while let Some((module, owner_scope, reference)) = pending.pop_first() {
        if !seen_references.insert((module.clone(), owner_scope.clone(), reference.clone())) {
            continue;
        }
        let Some((locator, declaration)) =
            runtime_source_const_dependency(index, &module, owner_scope.as_deref(), &reference)?
        else {
            continue;
        };
        if declarations.contains_key(&locator) {
            continue;
        }
        declarations.insert(locator.clone(), declaration);
        let declaration_module = rust_module_path(&index.module_scopes, declaration.keyword_start);
        let declaration_owner = declaration
            .associated
            .then(|| {
                locator
                    .rsplit_once("::")
                    .map_or(locator.as_str(), |(owner, _)| owner)
            })
            .map(str::to_string);
        let mut macro_nonvalue_tokens =
            rust_local_macro_type_argument_token_indexes(index, declaration.fragment)?;
        macro_nonvalue_tokens.extend(rust_authority_opaque_token_indexes(
            index,
            declaration.fragment,
        )?);
        let mut dependency_identifiers =
            rust_authority_dependency_identifiers(declaration.fragment, &macro_nonvalue_tokens)?;
        if let Some(implementation) = rust_implementation_scope_at(index, declaration.keyword_start)
        {
            if !implementation.generic_bindings_valid {
                return Err(format!(
                    "constant dependency {locator:?} has an implementation header whose generic bindings cannot be resolved canonically"
                ));
            }
            dependency_identifiers
                .retain(|identifier| !implementation.generic_const_bindings.contains(identifier));
        }
        for identifier in dependency_identifiers {
            pending.insert((
                declaration_module.clone(),
                declaration_owner.clone(),
                identifier,
            ));
        }
        for identifier in rust_authority_embedded_value_dependency_identifiers(
            declaration.fragment,
            &declaration_module,
            declaration_owner.as_deref(),
            index,
        )? {
            pending.insert((
                declaration_module.clone(),
                declaration_owner.clone(),
                identifier,
            ));
        }
        let semantic_declaration = rust_authority_semantic_fragment(index, declaration.fragment)?;
        let declaration_tokens = rust_authority_tokens(&semantic_declaration)?;
        let declaration_type_tokens = rust_authority_type_token_indexes(&declaration_tokens)?;
        for path in rust_authority_function_paths(&semantic_declaration)? {
            let namespaces = rust_path_occurrence_namespaces(
                &semantic_declaration,
                &declaration_tokens,
                &declaration_type_tokens,
                &declaration_module,
                declaration_owner.as_deref(),
                index,
                &path,
            )?;
            if namespaces.contains(&RustNameNamespace::Value) {
                pending.insert((declaration_module.clone(), declaration_owner.clone(), path));
            }
        }
    }
    Ok(declarations)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)] // Explicit closure state prevents hidden authority inputs.
fn enqueue_rust_fragment_dependencies<'a>(
    fragment: &str,
    module: &str,
    owner_scope: Option<&str>,
    trait_scope: Option<&str>,
    implementation_scope: Option<(usize, usize)>,
    index: &RustSourceIndex<'a>,
    authority: &str,
    pending_functions: &mut BTreeSet<String>,
    constant_roots: &mut BTreeSet<(String, Option<String>, String)>,
    enum_authorities: &mut BTreeMap<String, &'a str>,
    declared_type_authorities: &BTreeSet<String>,
) -> Result<(), String> {
    reject_imported_function_dependencies(
        fragment,
        module,
        owner_scope,
        index,
        authority,
        declared_type_authorities,
    )?;
    let opaque_tokens = rust_authority_opaque_token_indexes(index, fragment)?;
    let semantic_fragment = rust_authority_semantic_fragment(index, fragment)?;
    let mut macro_nonvalue_tokens = rust_local_macro_type_argument_token_indexes(index, fragment)?;
    macro_nonvalue_tokens.extend(opaque_tokens.iter().copied());
    let mut dependency_identifiers =
        rust_authority_dependency_identifiers(fragment, &macro_nonvalue_tokens)?;
    // Keep dynamic local-macro arguments conservative. Only positions proven
    // by first-match ordered literal matching or a whole `$capture:ty` arm are
    // excluded; subtracting by spelling can omit a genuinely reached helper.
    let fragment_start = fragment.as_ptr() as usize - index.text.as_ptr() as usize;
    if let Some(implementation) = rust_implementation_scope_at(index, fragment_start) {
        if !implementation.generic_bindings_valid {
            return Err(format!(
                "{authority} has an implementation header whose generic bindings cannot be resolved canonically"
            ));
        }
        dependency_identifiers
            .retain(|identifier| !implementation.generic_const_bindings.contains(identifier));
    }
    for identifier in
        rust_authority_embedded_value_dependency_identifiers(fragment, module, owner_scope, index)?
    {
        constant_roots.insert((
            module.to_string(),
            owner_scope.map(str::to_string),
            identifier,
        ));
    }
    let mut call_references = rust_authority_call_references(&semantic_fragment)?;
    let mut function_paths = rust_authority_function_paths(&semantic_fragment)?;
    let mut provable_trait_paths = rust_authority_trait_self_call_paths(&semantic_fragment)?;
    let authority_tokens = rust_authority_tokens(fragment)?;
    let authority_type_tokens = rust_authority_type_token_indexes(&authority_tokens)?;
    let authority_embedded_value_tokens =
        rust_authority_embedded_value_token_indexes(fragment, module, owner_scope, index)?;
    let semantic_tokens = rust_authority_tokens(&semantic_fragment)?;
    let semantic_type_tokens = rust_authority_type_token_indexes(&semantic_tokens)?;
    let mut synthetic_ufcs_value_paths = BTreeSet::new();
    for (path, is_call, member_index) in rust_authority_self_ufcs_paths(fragment)? {
        if opaque_tokens.contains(&member_index) {
            continue;
        }
        if !is_call
            && authority_type_tokens.contains(&member_index)
            && !authority_embedded_value_tokens.contains(&member_index)
        {
            continue;
        }
        if is_call {
            call_references.insert(path.clone());
        }
        provable_trait_paths.insert(path.clone());
        synthetic_ufcs_value_paths.insert(path.clone());
        function_paths.insert(path);
    }
    let generated_item_macros = rust_visible_generated_item_macros(index, module);
    if !generated_item_macros.is_empty() {
        for call in &call_references {
            let bare_lexical_binding =
                !call.contains("::") && !dependency_identifiers.contains(call.as_str());
            if bare_lexical_binding {
                continue;
            }
            let resolves_directly = rust_lexical_reference_candidates(module, owner_scope, call)?
                .into_iter()
                .any(|candidate| index.functions.contains_key(&candidate));
            if !resolves_directly {
                return Err(format!(
                    "{authority} has unresolved call {call:?} in a module containing visible item-position macro invocation(s) {generated_item_macros:?}; generated item authority is unsupported"
                ));
            }
        }
    }
    for token in dependency_identifiers {
        let candidates = rust_lexical_reference_candidates(module, owner_scope, &token)?;
        // These identifiers come from executable initializers/bodies. A
        // same-spelled type must not suppress poisoning of an unresolved
        // macro-generated const or function in the separate value namespace.
        // Struct-constructor classification remains deliberately unsupported
        // here and therefore fails closed when an item macro is visible.
        let resolves_to_direct_item = candidates.iter().any(|candidate| {
            rust_candidate_is_direct_source_item(index, candidate, RustNameNamespace::Value)
        });
        let mut resolves_to_local_function = false;
        for candidate in &candidates {
            let Some(fragments) = index.functions.get(candidate) else {
                continue;
            };
            resolves_to_local_function = true;
            if fragments.len() != 1 {
                return Err(format!(
                    "{authority} helper {candidate:?} must resolve to exactly one source item; found {}",
                    fragments.len()
                ));
            }
            pending_functions.insert(candidate.clone());
        }
        if !call_references.contains(&token) && !resolves_to_local_function {
            if !generated_item_macros.is_empty() && !resolves_to_direct_item {
                return Err(format!(
                    "{authority} has unresolved value dependency {token:?} in a module containing visible item-position macro invocation(s) {generated_item_macros:?}; generated item authority is unsupported"
                ));
            }
            constant_roots.insert((module.to_string(), owner_scope.map(str::to_string), token));
        }
    }
    for path in function_paths {
        let has_value_occurrence = call_references.contains(&path)
            || synthetic_ufcs_value_paths.contains(&path)
            || rust_path_occurrence_namespaces(
                &semantic_fragment,
                &semantic_tokens,
                &semantic_type_tokens,
                module,
                owner_scope,
                index,
                &path,
            )?
            .contains(&RustNameNamespace::Value);
        if !has_value_occurrence {
            continue;
        }
        let mut direct_enum_variants = Vec::new();
        for candidate in rust_lexical_reference_candidates(module, owner_scope, &path)? {
            if let Some(variant) = rust_direct_enum_variant_authority(index, &candidate)? {
                direct_enum_variants.push((candidate, variant));
            }
        }
        if direct_enum_variants.len() > 1 {
            return Err(format!(
                "{authority} enum variant path {path:?} resolves to multiple direct source candidates"
            ));
        }
        if let Some((candidate, variant)) = direct_enum_variants.pop() {
            let colliding_value = index
                .values
                .get(&candidate)
                .is_some_and(|declarations| !declarations.is_empty());
            let colliding_function = index
                .functions
                .get(&candidate)
                .is_some_and(|declarations| !declarations.is_empty());
            if colliding_value || colliding_function {
                return Err(format!(
                    "{authority} path {path:?} is ambiguous between an exact enum variant and another direct Value-namespace item"
                ));
            }
            let owner = candidate
                .rsplit_once("::")
                .map_or(candidate.as_str(), |(owner, _)| owner);
            enum_authorities.insert(owner.to_string(), variant.enum_fragment);
            continue;
        }
        if let Some((parent, member)) = path.rsplit_once("::") {
            let parent_candidates = rust_lexical_reference_candidates(module, None, parent)?;
            let matches_current_trait = trait_scope.is_some_and(|trait_scope| {
                parent_candidates.iter().any(|item| item == trait_scope)
            });
            let direct_self_member = parent == "Self";
            if direct_self_member || (matches_current_trait && provable_trait_paths.contains(&path))
            {
                let Some(owner_scope) = owner_scope else {
                    return Err(format!(
                        "{authority} references direct implementation member {path:?} without a canonical self owner"
                    ));
                };
                let Some(implementation_scope) = implementation_scope else {
                    return Err(format!(
                        "{authority} references direct implementation member {path:?} without an exact enclosing implementation scope"
                    ));
                };
                let candidate = qualify_rust_name(owner_scope, member);
                let direct_member = rust_direct_implementation_member(
                    index,
                    owner_scope,
                    member,
                    implementation_scope,
                    authority,
                    &path,
                )?;
                let enum_variant = direct_self_member
                    .then(|| rust_direct_enum_variant_authority(index, &candidate))
                    .transpose()?
                    .flatten();
                if direct_member.is_some() && enum_variant.is_some() {
                    return Err(format!(
                        "{authority} associated reference {path:?} is ambiguous between an exact implementation member and a direct enum variant"
                    ));
                }
                if let Some(enum_variant) = enum_variant {
                    enum_authorities.insert(owner_scope.to_string(), enum_variant.enum_fragment);
                    continue;
                }
                let Some((candidate, direct_member)) = direct_member else {
                    return Err(format!(
                        "{authority} implementation member {path:?} must resolve to exactly one function or const declared in the exact current impl, or one unconditional direct enum variant; found none (trait defaults and declarations from other impls require explicit authority)"
                    ));
                };
                match direct_member {
                    RustDirectImplementationMember::Function => {
                        let fragments = index
                            .functions
                            .get(&candidate)
                            .map_or(&[][..], Vec::as_slice);
                        if fragments.len() != 1 {
                            return Err(format!(
                                "{authority} direct implementation helper {path:?} is owner-flattened with {} declarations at {candidate:?}; colliding impl authority is unsupported",
                                fragments.len()
                            ));
                        }
                        pending_functions.insert(candidate);
                    }
                    RustDirectImplementationMember::Const => {
                        let declarations =
                            index.values.get(&candidate).map_or(&[][..], Vec::as_slice);
                        if declarations.len() != 1 {
                            return Err(format!(
                                "{authority} direct implementation const {path:?} is owner-flattened with {} declarations at {candidate:?}; colliding impl authority is unsupported",
                                declarations.len()
                            ));
                        }
                        constant_roots.insert((
                            module.to_string(),
                            Some(owner_scope.to_string()),
                            format!("Self::{member}"),
                        ));
                    }
                }
                continue;
            }
            if parent_candidates.iter().any(|candidate| {
                index.trait_names.contains(candidate)
                    && rust_candidate_is_unique_runtime_direct_type(index, candidate)
            }) {
                return Err(format!(
                    "{authority} references local trait member {path:?} outside a provable direct implementation context"
                ));
            }
        }
        constant_roots.insert((
            module.to_string(),
            owner_scope.map(str::to_string),
            path.clone(),
        ));
        for candidate in rust_lexical_reference_candidates(module, owner_scope, &path)? {
            let Some(fragments) = index.functions.get(&candidate) else {
                continue;
            };
            if fragments.len() != 1 {
                return Err(format!(
                    "{authority} helper {candidate:?} must resolve to exactly one source item; found {}",
                    fragments.len()
                ));
            }
            pending_functions.insert(candidate);
        }
    }
    for method in rust_authority_self_method_calls(&semantic_fragment)? {
        let Some(owner_scope) = owner_scope else {
            return Err(format!(
                "{authority} calls self.{method}() without an enclosing implementation owner"
            ));
        };
        let Some(implementation_scope) = implementation_scope else {
            return Err(format!(
                "{authority} calls self.{method}() without an exact enclosing implementation scope"
            ));
        };
        let reference = format!("Self::{method}");
        let Some((candidate, direct_member)) = rust_direct_implementation_member(
            index,
            owner_scope,
            &method,
            implementation_scope,
            authority,
            &reference,
        )?
        else {
            return Err(format!(
                "{authority} self method {reference:?} must resolve to exactly one function declared in the exact current impl; found none (trait defaults and declarations from other impls require explicit authority)"
            ));
        };
        if !matches!(direct_member, RustDirectImplementationMember::Function) {
            return Err(format!(
                "{authority} self method {reference:?} does not resolve to a function declared in the exact current impl"
            ));
        }
        let fragments = index
            .functions
            .get(&candidate)
            .map_or(&[][..], Vec::as_slice);
        if fragments.len() != 1 {
            return Err(format!(
                "{authority} self method {candidate:?} is owner-flattened with {} declarations; colliding impl authority is unsupported",
                fragments.len()
            ));
        }
        pending_functions.insert(candidate);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)] // Every lexical and authority context is deliberately explicit.
fn bind_local_macro_dependencies<'a>(
    text: &'a str,
    index: &RustSourceIndex<'a>,
    local_macros: &BTreeSet<String>,
    roots: impl IntoIterator<Item = String>,
    invocation_module: &str,
    invocation_owner: Option<&str>,
    visibility_cutoff: usize,
    authority: &str,
    local_macro_authorities: &mut BTreeMap<String, Vec<u8>>,
    local_macro_contexts: &mut BTreeSet<(String, String, Option<String>, usize)>,
    declared_type_authorities: &BTreeSet<String>,
) -> Result<Vec<&'a str>, String> {
    let mut pending = roots
        .into_iter()
        .filter(|name| local_macros.contains(name))
        .collect::<BTreeSet<_>>();
    let mut fragments = Vec::new();
    while let Some(macro_name) = pending.pop_first() {
        let context = (
            macro_name.clone(),
            invocation_module.to_string(),
            invocation_owner.map(str::to_string),
            visibility_cutoff,
        );
        if !local_macro_contexts.insert(context) {
            continue;
        }
        let (macro_fragment, inner_attributes) =
            exact_root_macro_rules_fragment_with_index(index, &macro_name).map_err(|detail| {
                format!("{authority} local macro dependency {macro_name:?} is invalid: {detail}")
            })?;
        let definition_start = macro_fragment.as_ptr() as usize - text.as_ptr() as usize;
        if definition_start >= visibility_cutoff {
            if rust_toolchain_authority_macro(&macro_name) {
                // A later same-named local definition is outside textual
                // scope; the invocation resolves to the explicitly admitted
                // toolchain macro instead.
                continue;
            }
            return Err(format!(
                "{authority} invokes macro {macro_name:?} before its only local definition, and no toolchain-bound fallback is admitted"
            ));
        }
        let semantic_macro_fragment = rust_authority_semantic_fragment(index, macro_fragment)?;
        if rust_authority_contains_non_ascii_identifier(&semantic_macro_fragment)?
            || rust_authority_contains_raw_identifier(&semantic_macro_fragment)?
        {
            return Err(format!(
                "{authority} local macro dependency {macro_name:?} contains an unsupported identifier"
            ));
        }
        if rust_authority_has_conditional_attribute(&semantic_macro_fragment)? {
            return Err(format!(
                "{authority} local macro dependency {macro_name:?} contains nested cfg/cfg_attr authority"
            ));
        }
        reject_imported_function_dependencies(
            macro_fragment,
            invocation_module,
            invocation_owner,
            index,
            &format!("{authority} local macro {macro_name:?}"),
            declared_type_authorities,
        )?;
        let mut macro_authority = Vec::new();
        for (ordinal, attribute) in inner_attributes.iter().enumerate() {
            append_schema_frame(
                &mut macro_authority,
                &format!("root-inner-attribute:{ordinal}"),
                attribute.as_bytes(),
            );
        }
        append_schema_frame(
            &mut macro_authority,
            &format!("macro_rules!:{macro_name}"),
            macro_fragment.as_bytes(),
        );
        local_macro_authorities
            .entry(macro_name.clone())
            .or_insert(macro_authority);
        fragments.push(macro_fragment);
        pending.extend(
            rust_authority_invoked_macro_names(&semantic_macro_fragment)?
                .into_iter()
                .filter(|invoked| local_macros.contains(invoked)),
        );
    }
    Ok(fragments)
}

fn textually_visible_local_macro_dependencies(
    index: &RustSourceIndex<'_>,
    invocation_fragment: &str,
    macro_names: &BTreeSet<String>,
    authority: &str,
) -> Result<BTreeSet<String>, String> {
    let invocation_start = invocation_fragment.as_ptr() as usize - index.text.as_ptr() as usize;
    let mut visible = BTreeSet::new();
    for macro_name in macro_names {
        let (definition, _) = exact_root_macro_rules_fragment_with_index(index, macro_name)
            .map_err(|detail| {
                format!("{authority} local macro dependency {macro_name:?} is invalid: {detail}")
            })?;
        let definition_start = definition.as_ptr() as usize - index.text.as_ptr() as usize;
        if definition_start >= invocation_start {
            if !rust_toolchain_authority_macro(macro_name) {
                return Err(format!(
                    "{authority} invokes macro {macro_name:?} before its exact root definition, and no toolchain-bound fallback is admitted"
                ));
            }
            continue;
        }
        visible.insert(macro_name.clone());
    }
    Ok(visible)
}

fn require_source_macro_constants(
    fragment: &str,
    module: &str,
    owner_scope: Option<&str>,
    index: &RustSourceIndex<'_>,
    authority: &str,
) -> Result<(), String> {
    let semantic_fragment = rust_authority_semantic_fragment(index, fragment)?;
    for constant in rust_macro_required_constant_candidates(&semantic_fragment)? {
        if runtime_source_const_dependency(index, module, owner_scope, &constant)?.is_none() {
            return Err(format!(
                "{authority} local macro closure references constant-style token {constant:?}, which must resolve to exactly one source-level constant; found 0"
            ));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_lines)] // Graph traversal and canonical framing must use the same closure state.
fn normalized_rust_function_closure_with_symbols_and_index(
    text: &str,
    index: &RustSourceIndex<'_>,
    function_roots: impl IntoIterator<Item = String>,
    source_constant_roots: impl IntoIterator<Item = (String, Option<String>, String)>,
    declared_type_authorities: &BTreeSet<String>,
) -> Result<(Vec<u8>, BTreeSet<String>), String> {
    let mut pending = function_roots.into_iter().collect::<BTreeSet<_>>();
    let mut seen = BTreeSet::new();
    let mut constant_roots = source_constant_roots.into_iter().collect::<BTreeSet<_>>();
    let mut constant_declarations = BTreeMap::<String, RustValueDeclaration<'_>>::new();
    let local_macros = index.source_macro_rules.clone();
    let mut local_macro_authorities = BTreeMap::<String, Vec<u8>>::new();
    let mut local_macro_contexts = BTreeSet::<(String, String, Option<String>, usize)>::new();
    let mut implementation_headers = BTreeSet::<(String, Option<String>, Vec<u8>)>::new();
    let mut enum_authorities = BTreeMap::<String, &str>::new();
    let mut out = Vec::new();
    loop {
        let state_before = (
            seen.len(),
            constant_roots.len(),
            constant_declarations.len(),
            local_macro_authorities.len(),
            local_macro_contexts.len(),
            implementation_headers.len(),
            enum_authorities.len(),
        );
        while let Some(reference) = pending.pop_first() {
            if !seen.insert(reference.clone()) {
                continue;
            }
            let fragments = index
                .functions
                .get(&reference)
                .map_or(&[][..], Vec::as_slice);
            let [fragment] = fragments else {
                return Err(format!(
                    "function {reference:?} must resolve to exactly one item; found {}",
                    fragments.len()
                ));
            };
            let keyword_start = function_keyword_start(text, index, fragment);
            if !rust_item_is_runtime_active_with_index(index, keyword_start)
                || rust_semantic_function_has_conditional_attribute(fragment)?
            {
                return Err(format!(
                    "function {reference:?} is behind cfg/cfg_attr and cannot be a runtime identity schema authority"
                ));
            }
            let semantic_fragment = rust_authority_semantic_fragment(index, fragment)?;
            if rust_authority_contains_non_ascii_identifier(&semantic_fragment)? {
                return Err(format!(
                    "function {reference:?} contains a non-ASCII identifier, which the source authority index does not support"
                ));
            }
            if rust_authority_contains_raw_identifier(&semantic_fragment)? {
                return Err(format!(
                    "function {reference:?} contains a raw identifier, which the source authority index does not support"
                ));
            }
            if rust_authority_has_conditional_attribute(&semantic_fragment)? {
                return Err(format!(
                    "function {reference:?} contains nested cfg/cfg_attr and cannot be runtime identity schema authority"
                ));
            }
            append_schema_frame(
                &mut out,
                &format!("fn:{reference}"),
                &canonical_rust_authority_fragment(fragment)?,
            );
            let module = rust_module_path(&index.module_scopes, keyword_start);
            let owner_scope = rust_implementation_owner_at(index, keyword_start);
            let implementation_scope = rust_implementation_scope_at(index, keyword_start)
                .map(|scope| (scope.start, scope.end));
            let authority = format!("function {reference:?}");
            let trait_scope = if let Some(implementation_authority) =
                rust_implementation_authority_context(index, keyword_start, &authority)?
            {
                implementation_headers.insert((
                    implementation_authority.owner,
                    implementation_authority.trait_name.clone(),
                    implementation_authority.header,
                ));
                implementation_authority.trait_name
            } else {
                None
            };
            enqueue_rust_fragment_dependencies(
                fragment,
                &module,
                owner_scope.as_deref(),
                trait_scope.as_deref(),
                implementation_scope,
                index,
                &authority,
                &mut pending,
                &mut constant_roots,
                &mut enum_authorities,
                declared_type_authorities,
            )?;
            let invoked_local_candidates = rust_authority_invoked_macro_names(&semantic_fragment)?
                .into_iter()
                .filter(|invoked| local_macros.contains(invoked))
                .collect::<BTreeSet<_>>();
            let invoked_local_macros = textually_visible_local_macro_dependencies(
                index,
                fragment,
                &invoked_local_candidates,
                &authority,
            )?;
            if !invoked_local_macros.is_empty() {
                require_source_macro_constants(
                    fragment,
                    &module,
                    owner_scope.as_deref(),
                    index,
                    &authority,
                )?;
            }
            for macro_fragment in bind_local_macro_dependencies(
                text,
                index,
                &local_macros,
                invoked_local_macros,
                &module,
                owner_scope.as_deref(),
                fragment.as_ptr() as usize - text.as_ptr() as usize,
                &authority,
                &mut local_macro_authorities,
                &mut local_macro_contexts,
                declared_type_authorities,
            )? {
                let macro_authority = format!("{authority} local macro closure");
                require_source_macro_constants(
                    macro_fragment,
                    &module,
                    owner_scope.as_deref(),
                    index,
                    &macro_authority,
                )?;
                enqueue_rust_fragment_dependencies(
                    macro_fragment,
                    &module,
                    owner_scope.as_deref(),
                    trait_scope.as_deref(),
                    implementation_scope,
                    index,
                    &macro_authority,
                    &mut pending,
                    &mut constant_roots,
                    &mut enum_authorities,
                    declared_type_authorities,
                )?;
            }
        }

        let discovered_constants =
            runtime_source_const_closure(index, constant_roots.iter().cloned())?;
        for (locator, declaration) in discovered_constants {
            if constant_declarations.contains_key(&locator) {
                continue;
            }
            let semantic_fragment = rust_authority_semantic_fragment(index, declaration.fragment)?;
            if rust_authority_contains_non_ascii_identifier(&semantic_fragment)? {
                return Err(format!(
                    "constant dependency {locator:?} contains a non-ASCII identifier, which the source authority index does not support"
                ));
            }
            if rust_authority_contains_raw_identifier(&semantic_fragment)? {
                return Err(format!(
                    "constant dependency {locator:?} contains a raw identifier, which the source authority index does not support"
                ));
            }
            if rust_authority_has_conditional_attribute(&semantic_fragment)? {
                return Err(format!(
                    "constant dependency {locator:?} contains nested cfg/cfg_attr and cannot be runtime identity schema authority"
                ));
            }
            let module = rust_module_path(&index.module_scopes, declaration.keyword_start);
            let owner_scope = declaration.associated.then(|| {
                locator
                    .rsplit_once("::")
                    .map_or(locator.as_str(), |(owner, _)| owner)
                    .to_string()
            });
            let implementation_scope =
                rust_implementation_scope_at(index, declaration.keyword_start)
                    .map(|scope| (scope.start, scope.end));
            let authority = format!("constant dependency {locator:?}");
            let trait_scope = if let Some(implementation_authority) =
                rust_implementation_authority_context(index, declaration.keyword_start, &authority)?
            {
                implementation_headers.insert((
                    implementation_authority.owner,
                    implementation_authority.trait_name.clone(),
                    implementation_authority.header,
                ));
                implementation_authority.trait_name
            } else {
                None
            };
            enqueue_rust_fragment_dependencies(
                declaration.fragment,
                &module,
                owner_scope.as_deref(),
                trait_scope.as_deref(),
                implementation_scope,
                index,
                &authority,
                &mut pending,
                &mut constant_roots,
                &mut enum_authorities,
                declared_type_authorities,
            )?;
            let invoked_local_candidates = rust_authority_invoked_macro_names(&semantic_fragment)?
                .into_iter()
                .filter(|invoked| local_macros.contains(invoked))
                .collect::<BTreeSet<_>>();
            let invoked_local_macros = textually_visible_local_macro_dependencies(
                index,
                declaration.fragment,
                &invoked_local_candidates,
                &authority,
            )?;
            if !invoked_local_macros.is_empty() {
                require_source_macro_constants(
                    declaration.fragment,
                    &module,
                    owner_scope.as_deref(),
                    index,
                    &authority,
                )?;
            }
            for macro_fragment in bind_local_macro_dependencies(
                text,
                index,
                &local_macros,
                invoked_local_macros,
                &module,
                owner_scope.as_deref(),
                declaration.fragment.as_ptr() as usize - text.as_ptr() as usize,
                &authority,
                &mut local_macro_authorities,
                &mut local_macro_contexts,
                declared_type_authorities,
            )? {
                let macro_authority = format!("{authority} local macro closure");
                require_source_macro_constants(
                    macro_fragment,
                    &module,
                    owner_scope.as_deref(),
                    index,
                    &macro_authority,
                )?;
                enqueue_rust_fragment_dependencies(
                    macro_fragment,
                    &module,
                    owner_scope.as_deref(),
                    trait_scope.as_deref(),
                    implementation_scope,
                    index,
                    &macro_authority,
                    &mut pending,
                    &mut constant_roots,
                    &mut enum_authorities,
                    declared_type_authorities,
                )?;
            }
            constant_declarations.insert(locator, declaration);
        }

        let state_after = (
            seen.len(),
            constant_roots.len(),
            constant_declarations.len(),
            local_macro_authorities.len(),
            local_macro_contexts.len(),
            implementation_headers.len(),
            enum_authorities.len(),
        );
        if pending.is_empty() && state_after == state_before {
            break;
        }
    }
    for (ordinal, (owner, trait_name, header)) in implementation_headers.into_iter().enumerate() {
        append_schema_frame(
            &mut out,
            &format!(
                "impl-header:{ordinal}:{owner}:{}",
                trait_name.as_deref().unwrap_or("<inherent>")
            ),
            &header,
        );
    }
    for (macro_name, authority) in local_macro_authorities {
        append_schema_frame(&mut out, &format!("local-macro:{macro_name}"), &authority);
    }
    for (owner, declaration) in enum_authorities {
        append_schema_frame(
            &mut out,
            &format!("enum-variant-owner:{owner}"),
            &canonical_rust_authority_fragment(declaration)?,
        );
    }
    for (constant, declaration) in constant_declarations {
        append_schema_frame(
            &mut out,
            &format!("const:{constant}"),
            &canonical_rust_authority_fragment(declaration.fragment)?,
        );
    }
    Ok((out, seen))
}

fn normalized_rust_function_closure_with_symbols(
    text: &str,
    roots: impl IntoIterator<Item = String>,
    declared_type_authorities: &BTreeSet<String>,
) -> Result<(Vec<u8>, BTreeSet<String>), String> {
    let index = RustSourceIndex::new(text);
    normalized_rust_function_closure_with_symbols_and_index(
        text,
        &index,
        roots,
        std::iter::empty(),
        declared_type_authorities,
    )
}

fn normalized_rust_function_closure_with_index(
    text: &str,
    index: &RustSourceIndex<'_>,
    roots: impl IntoIterator<Item = String>,
    declared_type_authorities: &BTreeSet<String>,
) -> Result<Vec<u8>, String> {
    normalized_rust_function_closure_with_symbols_and_index(
        text,
        index,
        roots,
        std::iter::empty(),
        declared_type_authorities,
    )
    .map(|(bytes, _)| bytes)
}

#[derive(Clone, Copy)]
struct RustAuthorityToken<'a> {
    start: usize,
    end: usize,
    text: &'a str,
}

struct RustSourceLexicalIndex<'a> {
    tokens: Vec<RustAuthorityToken<'a>>,
    pairs: Vec<Option<usize>>,
    outer_depth: Vec<usize>,
    item_leaders: Vec<usize>,
    token_indexes_by_start: BTreeMap<usize, usize>,
}

impl<'a> RustSourceLexicalIndex<'a> {
    fn new(text: &'a str) -> Result<Self, String> {
        let tokens = rust_authority_tokens(text)?;
        let (pairs, outer_depth) = rust_authority_delimiters(&tokens)?;
        let item_leaders = rust_item_leaders(&tokens, &outer_depth);
        let token_indexes_by_start = tokens
            .iter()
            .enumerate()
            .map(|(index, token)| (token.start, index))
            .collect();
        Ok(Self {
            tokens,
            pairs,
            outer_depth,
            item_leaders,
            token_indexes_by_start,
        })
    }
}

const MAX_RUST_AUTHORITY_TOKENS: usize = 1_000_000;

fn push_rust_authority_token<'a>(
    tokens: &mut Vec<RustAuthorityToken<'a>>,
    text: &'a str,
    start: usize,
    end: usize,
) -> Result<(), String> {
    if tokens.len() == MAX_RUST_AUTHORITY_TOKENS {
        return Err(format!(
            "Rust authority source exceeds the {MAX_RUST_AUTHORITY_TOKENS}-token scan cap"
        ));
    }
    tokens.push(RustAuthorityToken {
        start,
        end,
        text: &text[start..end],
    });
    Ok(())
}

fn rust_numeric_literal_end(bytes: &[u8], start: usize) -> usize {
    let mut cursor = start;
    if bytes.get(cursor) == Some(&b'0') && matches!(bytes.get(cursor + 1), Some(b'b' | b'o' | b'x'))
    {
        cursor += 2;
        while bytes
            .get(cursor)
            .is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
        {
            cursor += 1;
        }
        return cursor;
    }

    while bytes
        .get(cursor)
        .is_some_and(|byte| byte.is_ascii_digit() || *byte == b'_')
    {
        cursor += 1;
    }
    if bytes.get(cursor) == Some(&b'.')
        && bytes.get(cursor + 1) != Some(&b'.')
        && !bytes
            .get(cursor + 1)
            .is_some_and(|byte| matches!(*byte, b'_' | b'a'..=b'z' | b'A'..=b'Z'))
    {
        cursor += 1;
        while bytes
            .get(cursor)
            .is_some_and(|byte| byte.is_ascii_digit() || *byte == b'_')
        {
            cursor += 1;
        }
    }
    if matches!(bytes.get(cursor), Some(b'e' | b'E')) {
        cursor += 1;
        if matches!(bytes.get(cursor), Some(b'+' | b'-')) {
            cursor += 1;
        }
        while bytes
            .get(cursor)
            .is_some_and(|byte| byte.is_ascii_digit() || *byte == b'_')
        {
            cursor += 1;
        }
    }
    while bytes
        .get(cursor)
        .is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
    {
        cursor += 1;
    }
    cursor
}

fn rust_authority_contains_doc_comment(text: &str) -> Result<bool, String> {
    let bytes = text.as_bytes();
    let mut cursor = 0usize;
    while cursor < bytes.len() {
        if bytes.get(cursor..cursor + 2) == Some(b"//") {
            if matches!(bytes.get(cursor + 2), Some(b'/' | b'!')) {
                return Ok(true);
            }
            cursor = text[cursor..]
                .find('\n')
                .map_or(bytes.len(), |relative| cursor + relative + 1);
            continue;
        }
        if bytes.get(cursor..cursor + 2) == Some(b"/*") {
            if matches!(bytes.get(cursor + 2), Some(b'*' | b'!')) {
                return Ok(true);
            }
            let mut depth = 1usize;
            cursor += 2;
            while cursor < bytes.len() && depth != 0 {
                if bytes.get(cursor..cursor + 2) == Some(b"/*") {
                    depth += 1;
                    cursor += 2;
                } else if bytes.get(cursor..cursor + 2) == Some(b"*/") {
                    depth -= 1;
                    cursor += 2;
                } else {
                    cursor += 1;
                }
            }
            if depth != 0 {
                return Err("unterminated block comment in Rust authority".to_string());
            }
            continue;
        }
        if let Some((quote, hashes)) = super::raw_string_open(bytes, cursor) {
            let mut search = quote + 1;
            cursor = loop {
                let Some(relative) = text[search..].find('"') else {
                    return Err("unterminated raw string in Rust authority".to_string());
                };
                let close = search + relative;
                let end = close + 1 + hashes;
                if end <= bytes.len() && bytes[close + 1..end].iter().all(|byte| *byte == b'#') {
                    break end;
                }
                search = close + 1;
            };
            continue;
        }
        if bytes[cursor] == b'"' {
            let mut escaped = false;
            cursor += 1;
            loop {
                let Some(byte) = bytes.get(cursor).copied() else {
                    return Err("unterminated string in Rust authority".to_string());
                };
                cursor += 1;
                if escaped {
                    escaped = false;
                } else if byte == b'\\' {
                    escaped = true;
                } else if byte == b'"' {
                    break;
                }
            }
            continue;
        }
        if bytes[cursor] == b'\''
            && let Some(end) = char_literal_end(bytes, cursor)
        {
            cursor = end + 1;
            continue;
        }
        let scalar = text[cursor..]
            .chars()
            .next()
            .expect("cursor remains on a UTF-8 boundary");
        cursor += scalar.len_utf8();
    }
    Ok(false)
}

/// A small fail-closed Rust lexer for macro authority. Unlike
/// `normalized_rust_fragment`, it retains exact token-tree bytes so adjacent
/// macro matcher tokens cannot collide after whitespace removal.
#[allow(clippy::too_many_lines)] // One fail-closed lexer keeps every Rust byte boundary coherent.
fn rust_authority_tokens(text: &str) -> Result<Vec<RustAuthorityToken<'_>>, String> {
    let bytes = text.as_bytes();
    let mut tokens = Vec::new();
    let mut cursor = 0usize;
    while cursor < bytes.len() {
        let scalar = text[cursor..]
            .chars()
            .next()
            .expect("cursor remains on a UTF-8 boundary");
        if scalar.is_whitespace() {
            cursor += scalar.len_utf8();
            continue;
        }
        if bytes.get(cursor..cursor + 2) == Some(b"//") {
            cursor = text[cursor..]
                .find('\n')
                .map_or(bytes.len(), |relative| cursor + relative + 1);
            continue;
        }
        if bytes.get(cursor..cursor + 2) == Some(b"/*") {
            let mut depth = 1usize;
            cursor += 2;
            while cursor < bytes.len() && depth != 0 {
                if bytes.get(cursor..cursor + 2) == Some(b"/*") {
                    depth += 1;
                    cursor += 2;
                } else if bytes.get(cursor..cursor + 2) == Some(b"*/") {
                    depth -= 1;
                    cursor += 2;
                } else {
                    cursor += 1;
                }
            }
            if depth != 0 {
                return Err("unterminated block comment in Rust macro authority".to_string());
            }
            continue;
        }
        if let Some((quote, hashes)) = super::raw_string_open(bytes, cursor) {
            let mut search = quote + 1;
            let end = loop {
                let Some(relative) = text[search..].find('"') else {
                    return Err("unterminated raw string in Rust macro authority".to_string());
                };
                let close = search + relative;
                let end = close + 1 + hashes;
                if end <= bytes.len() && bytes[close + 1..end].iter().all(|byte| *byte == b'#') {
                    break end;
                }
                search = close + 1;
            };
            push_rust_authority_token(&mut tokens, text, cursor, end)?;
            cursor = end;
            continue;
        }
        if bytes[cursor] == b'"' {
            let mut escaped = false;
            let mut end = None;
            for (relative, byte) in bytes[cursor + 1..].iter().copied().enumerate() {
                let index = cursor + 1 + relative;
                if escaped {
                    escaped = false;
                } else if byte == b'\\' {
                    escaped = true;
                } else if byte == b'"' {
                    end = Some(index + 1);
                    break;
                }
            }
            let Some(end) = end else {
                return Err("unterminated string in Rust macro authority".to_string());
            };
            push_rust_authority_token(&mut tokens, text, cursor, end)?;
            cursor = end;
            continue;
        }
        if bytes[cursor] == b'\''
            && let Some(end) = char_literal_end(bytes, cursor)
        {
            push_rust_authority_token(&mut tokens, text, cursor, end + 1)?;
            cursor = end + 1;
            continue;
        }
        if bytes[cursor].is_ascii_digit() {
            let end = rust_numeric_literal_end(bytes, cursor);
            push_rust_authority_token(&mut tokens, text, cursor, end)?;
            cursor = end;
            continue;
        }
        if matches!(bytes[cursor], b'_' | b'a'..=b'z' | b'A'..=b'Z') || !scalar.is_ascii() {
            let start = cursor;
            cursor += scalar.len_utf8();
            while cursor < bytes.len() {
                let next = text[cursor..]
                    .chars()
                    .next()
                    .expect("cursor remains on a UTF-8 boundary");
                if next == '_'
                    || next.is_ascii_alphanumeric()
                    || (!next.is_ascii() && !next.is_whitespace())
                {
                    cursor += next.len_utf8();
                } else {
                    break;
                }
            }
            push_rust_authority_token(&mut tokens, text, start, cursor)?;
            continue;
        }
        let width = scalar.len_utf8();
        push_rust_authority_token(&mut tokens, text, cursor, cursor + width)?;
        cursor += width;
    }
    Ok(tokens)
}

/// Canonical, trivia-insensitive Rust authority bytes that retain lexical
/// token boundaries. Concatenating normalized token text is not injective:
/// `stringify!(foo bar)` and `stringify!(foobar)` have different expansions
/// but collapse to the same bytes when whitespace is simply deleted.
fn canonical_rust_authority_fragment(fragment: &str) -> Result<Vec<u8>, String> {
    if rust_authority_contains_doc_comment(fragment)? {
        return Err(
            "Rust authority contains a doc comment whose token expansion is unsupported"
                .to_string(),
        );
    }
    let tokens = rust_authority_tokens(fragment)?;
    let mut out = Vec::new();
    out.extend_from_slice(b"fs-rust-authority-tokens-v1\0");
    for (index, token) in tokens.iter().enumerate() {
        let length = u64::try_from(token.text.len())
            .map_err(|_| "Rust authority token length does not fit u64".to_string())?;
        out.extend_from_slice(&length.to_le_bytes());
        out.extend_from_slice(token.text.as_bytes());

        // Rust exposes joint punctuation to macros. Preserve adjacency only
        // where it can change token identity (`::`, `=>`, lifetimes, `$name`,
        // and similar forms); ordinary formatting around identifiers remains
        // irrelevant.
        out.push(u8::from(rust_authority_token_is_joint_to_next(
            &tokens, index,
        )));
    }
    Ok(out)
}

fn rust_authority_token_is_joint_to_next(tokens: &[RustAuthorityToken<'_>], index: usize) -> bool {
    let Some(token) = tokens.get(index) else {
        return false;
    };
    let Some(next) = tokens.get(index + 1) else {
        return false;
    };
    if token.end != next.start {
        return false;
    }
    let punctuation = token.text.len() == 1
        && token.text.as_bytes().first().is_some_and(|byte| {
            byte.is_ascii_punctuation() && !matches!(*byte, b'(' | b')' | b'[' | b']' | b'{' | b'}')
        });
    let next_is_punctuation = next.text.len() == 1
        && next.text.as_bytes().first().is_some_and(|byte| {
            byte.is_ascii_punctuation() && !matches!(*byte, b'(' | b')' | b'[' | b']' | b'{' | b'}')
        });
    let literal_prefix = matches!(token.text, "b" | "c")
        && (next.text.starts_with('"') || next.text.starts_with('\''));
    let raw_identifier_prefix = token.text == "r" && next.text == "#";
    (punctuation && (next_is_punctuation || matches!(token.text, "'" | "$" | "#")))
        || literal_prefix
        || raw_identifier_prefix
}

fn rust_authority_delimiters(
    tokens: &[RustAuthorityToken<'_>],
) -> Result<(Vec<Option<usize>>, Vec<usize>), String> {
    let mut pairs = vec![None; tokens.len()];
    let mut outer_depth = vec![0usize; tokens.len()];
    let mut stack = Vec::<(&str, usize)>::new();
    for (index, token) in tokens.iter().enumerate() {
        if matches!(token.text, ")" | "]" | "}") {
            let Some((open, open_index)) = stack.pop() else {
                return Err(format!(
                    "unmatched closing delimiter {} at byte {} in Rust macro authority",
                    token.text, token.start
                ));
            };
            let expected = match open {
                "(" => ")",
                "[" => "]",
                "{" => "}",
                _ => return Err("invalid delimiter stack in Rust macro authority".to_string()),
            };
            if token.text != expected {
                return Err(format!(
                    "mismatched delimiter {open} ... {} at byte {} in Rust macro authority",
                    token.text, token.start
                ));
            }
            outer_depth[index] = stack.len();
            pairs[open_index] = Some(index);
            pairs[index] = Some(open_index);
        } else {
            outer_depth[index] = stack.len();
            if matches!(token.text, "(" | "[" | "{") {
                stack.push((token.text, index));
            }
        }
    }
    if let Some((open, index)) = stack.pop() {
        return Err(format!(
            "unterminated delimiter {open} at byte {} in Rust macro authority",
            tokens[index].start
        ));
    }
    Ok((pairs, outer_depth))
}

fn rust_authority_has_conditional_attribute(fragment: &str) -> Result<bool, String> {
    let tokens = rust_authority_tokens(fragment)?;
    let (pairs, _) = rust_authority_delimiters(&tokens)?;
    let mut index = 0usize;
    while index < tokens.len() {
        if tokens[index].text != "#" {
            index += 1;
            continue;
        }
        let mut open = index + 1;
        if tokens.get(open).is_some_and(|token| token.text == "!") {
            open += 1;
        }
        if !tokens.get(open).is_some_and(|token| token.text == "[") {
            index += 1;
            continue;
        }
        let Some(close) = pairs[open] else {
            return Err(format!(
                "unbalanced conditional-attribute candidate at byte {}",
                tokens[index].start
            ));
        };
        if tokens
            .get(open + 1)
            .is_some_and(|token| matches!(token.text, "cfg" | "cfg_attr"))
        {
            return Ok(true);
        }
        index = close + 1;
    }
    Ok(false)
}

fn rust_item_leaders(tokens: &[RustAuthorityToken<'_>], outer_depth: &[usize]) -> Vec<usize> {
    let mut active = Vec::<Option<usize>>::new();
    let mut leaders = Vec::with_capacity(tokens.len());
    for (index, token) in tokens.iter().enumerate() {
        let depth = outer_depth[index];
        if active.len() <= depth + 1 {
            active.resize(depth + 2, None);
        }
        let leader = *active[depth].get_or_insert(index);
        leaders.push(leader);
        if token.text == "{" {
            active[depth + 1] = None;
        }
        if matches!(token.text, ";" | "}") {
            active[depth] = None;
        }
    }
    leaders
}

fn rust_item_prefix_is_supported(
    tokens: &[RustAuthorityToken<'_>],
    pairs: &[Option<usize>],
    leader: usize,
    keyword: usize,
    semantic_function_prefix: bool,
) -> bool {
    let mut cursor = leader;
    while cursor < keyword {
        if tokens[cursor].text == "#" {
            cursor += 1;
            if tokens.get(cursor).is_some_and(|token| token.text == "!") {
                cursor += 1;
            }
            if !tokens.get(cursor).is_some_and(|token| token.text == "[") {
                return false;
            }
            let Some(close) = pairs[cursor] else {
                return false;
            };
            cursor = close + 1;
            continue;
        }
        if tokens[cursor].text == "pub" {
            cursor += 1;
            if tokens.get(cursor).is_some_and(|token| token.text == "(") {
                let Some(close) = pairs[cursor] else {
                    return false;
                };
                cursor = close + 1;
            }
            continue;
        }
        if semantic_function_prefix
            && matches!(
                tokens[cursor].text,
                "async" | "const" | "default" | "extern" | "unsafe"
            )
        {
            let was_extern = tokens[cursor].text == "extern";
            cursor += 1;
            if was_extern
                && tokens
                    .get(cursor)
                    .is_some_and(|token| token.text.starts_with('"'))
            {
                cursor += 1;
            }
            continue;
        }
        return false;
    }
    cursor == keyword
}

fn rust_implementation_item_prefix_is_supported(
    tokens: &[RustAuthorityToken<'_>],
    pairs: &[Option<usize>],
    leader: usize,
    keyword: usize,
) -> bool {
    let mut cursor = leader;
    while cursor < keyword {
        if tokens[cursor].text == "#" {
            cursor += 1;
            if tokens.get(cursor).is_some_and(|token| token.text == "!") {
                cursor += 1;
            }
            if !tokens.get(cursor).is_some_and(|token| token.text == "[") {
                return false;
            }
            let Some(close) = pairs[cursor] else {
                return false;
            };
            cursor = close + 1;
            continue;
        }
        if matches!(tokens[cursor].text, "default" | "unsafe") {
            cursor += 1;
            continue;
        }
        return false;
    }
    cursor == keyword
}

fn rust_tokens_have_conditional_attribute(
    tokens: &[RustAuthorityToken<'_>],
    leader: usize,
    keyword: usize,
) -> bool {
    (leader..keyword).any(|index| {
        if tokens[index].text != "#" {
            return false;
        }
        let mut cursor = index + 1;
        if tokens.get(cursor).is_some_and(|token| token.text == "!") {
            cursor += 1;
        }
        tokens.get(cursor).is_some_and(|token| token.text == "[")
            && tokens
                .get(cursor + 1)
                .is_some_and(|token| matches!(token.text, "cfg" | "cfg_attr"))
    })
}

fn rust_semantic_item_starts(text: &str) -> BTreeMap<usize, usize> {
    let Ok(tokens) = rust_authority_tokens(text) else {
        return BTreeMap::new();
    };
    let Ok((pairs, outer_depth)) = rust_authority_delimiters(&tokens) else {
        return BTreeMap::new();
    };
    let leaders = rust_item_leaders(&tokens, &outer_depth);
    tokens
        .iter()
        .enumerate()
        .filter(|(_, token)| token.text == "fn")
        .filter(|(index, _)| {
            rust_item_prefix_is_supported(&tokens, &pairs, leaders[*index], *index, true)
        })
        .map(|(index, token)| (token.start, tokens[leaders[index]].start))
        .collect()
}

fn rust_semantic_function_has_conditional_attribute(fragment: &str) -> Result<bool, String> {
    let tokens = rust_authority_tokens(fragment)?;
    let Some(keyword) = tokens.iter().position(|token| token.text == "fn") else {
        return Err("indexed Rust function fragment has no fn keyword".to_string());
    };
    Ok(rust_tokens_have_conditional_attribute(&tokens, 0, keyword))
}

fn byte_is_in_scopes(byte: usize, scopes: &[(usize, usize)]) -> bool {
    scopes
        .iter()
        .any(|(start, end)| *start <= byte && byte < *end)
}

fn qualify_rust_name(module: &str, symbol: &str) -> String {
    if module.is_empty() {
        symbol.to_string()
    } else {
        format!("{module}::{symbol}")
    }
}

fn rust_value_declaration_index<'a>(
    text: &'a str,
    module_scopes: &[RustOwnerScope],
    implementations: &[RustOwnerScope],
    macro_rules_scopes: &[(usize, usize)],
    macro_invocation_scopes: &[(usize, usize)],
) -> BTreeMap<String, Vec<RustValueDeclaration<'a>>> {
    let Ok(tokens) = rust_authority_tokens(text) else {
        return BTreeMap::new();
    };
    let Ok((pairs, outer_depth)) = rust_authority_delimiters(&tokens) else {
        return BTreeMap::new();
    };
    let leaders = rust_item_leaders(&tokens, &outer_depth);
    let mut values = BTreeMap::<String, Vec<RustValueDeclaration<'a>>>::new();
    for (index, token) in tokens.iter().enumerate() {
        let kind = match token.text {
            "const" => RustValueKind::Const,
            "static" => RustValueKind::Static,
            _ => continue,
        };
        if byte_is_in_scopes(token.start, macro_rules_scopes)
            || byte_is_in_scopes(token.start, macro_invocation_scopes)
        {
            continue;
        }
        let module_depth = module_scopes
            .iter()
            .filter(|scope| {
                !scope.name.is_empty() && scope.start <= token.start && token.start < scope.end
            })
            .count();
        let implementation = implementations
            .iter()
            .filter(|scope| scope.start <= token.start && token.start < scope.end)
            .min_by_key(|scope| scope.end - scope.start);
        let expected_depth = module_depth + usize::from(implementation.is_some());
        if outer_depth[index] != expected_depth
            || !rust_item_prefix_is_supported(&tokens, &pairs, leaders[index], index, false)
        {
            continue;
        }
        let mut name = index + 1;
        if kind == RustValueKind::Static
            && tokens.get(name).is_some_and(|token| token.text == "mut")
        {
            name += 1;
        }
        let Some(symbol) = tokens.get(name).map(|token| token.text) else {
            continue;
        };
        if symbol == "_"
            || !canonical_symbol(symbol)
            || !tokens.get(name + 1).is_some_and(|token| token.text == ":")
        {
            continue;
        }
        let Some(end) = const_item_end(text, token.start) else {
            continue;
        };
        let fragment_start = tokens[leaders[index]].start;
        let Some(fragment) = text.get(fragment_start..end) else {
            continue;
        };
        let module = rust_module_path(module_scopes, token.start);
        let declaration = RustValueDeclaration {
            kind,
            fragment,
            keyword_start: token.start,
            associated: implementation.is_some(),
        };
        let mut names = BTreeSet::new();
        if let Some(implementation) = implementation {
            let Some(owner) = implementation_owner_path(&module, &implementation.name) else {
                continue;
            };
            names.insert(qualify_rust_name(&owner, symbol));
            if module.is_empty() {
                names.insert(format!("{}::{symbol}", implementation.name));
            }
        } else {
            names.insert(qualify_rust_name(&module, symbol));
        }
        for name in names {
            values.entry(name).or_default().push(declaration);
        }
    }
    for declarations in values.values_mut() {
        declarations.sort_by_key(|declaration| declaration.keyword_start);
    }
    values
}

#[allow(clippy::too_many_lines)] // Nested use-tree aliases share one deterministic token walk.
fn rust_use_alias_index(
    text: &str,
    module_scopes: &[RustOwnerScope],
    macro_rules_scopes: &[(usize, usize)],
    macro_invocation_scopes: &[(usize, usize)],
) -> BTreeMap<String, Vec<usize>> {
    let Ok(tokens) = rust_authority_tokens(text) else {
        return BTreeMap::new();
    };
    let Ok((pairs, outer_depth)) = rust_authority_delimiters(&tokens) else {
        return BTreeMap::new();
    };
    let leaders = rust_item_leaders(&tokens, &outer_depth);
    let mut aliases = BTreeMap::<String, Vec<usize>>::new();
    for (index, token) in tokens.iter().enumerate() {
        if token.text != "use"
            || byte_is_in_scopes(token.start, macro_rules_scopes)
            || byte_is_in_scopes(token.start, macro_invocation_scopes)
        {
            continue;
        }
        let module_depth = module_scopes
            .iter()
            .filter(|scope| {
                !scope.name.is_empty() && scope.start <= token.start && token.start < scope.end
            })
            .count();
        if outer_depth[index] != module_depth
            || !rust_item_prefix_is_supported(&tokens, &pairs, leaders[index], index, false)
        {
            continue;
        }
        let Some(end) = (index + 1..tokens.len()).find(|candidate| {
            tokens[*candidate].text == ";" && outer_depth[*candidate] == outer_depth[index]
        }) else {
            continue;
        };
        let module = rust_module_path(module_scopes, token.start);
        let mut saw_glob = false;
        for alias in index + 1..end {
            if tokens[alias].text == "*" {
                saw_glob = true;
            }
            if tokens[alias].text == "self"
                && tokens
                    .get(alias + 1)
                    .is_some_and(|next| matches!(next.text, "," | "}" | ";"))
            {
                let binding = (index + 1..alias)
                    .rev()
                    .find(|candidate| tokens[*candidate].text == "{")
                    .and_then(|open| open.checked_sub(3))
                    .filter(|binding| {
                        tokens
                            .get(*binding + 1)
                            .is_some_and(|token| token.text == ":")
                            && tokens
                                .get(*binding + 2)
                                .is_some_and(|token| token.text == ":")
                    })
                    .and_then(|binding| tokens.get(binding))
                    .map(|binding| binding.text);
                if let Some(binding) = binding.filter(|binding| {
                    canonical_symbol(binding) && !matches!(*binding, "crate" | "self" | "super")
                }) {
                    aliases
                        .entry(qualify_rust_name(&module, binding))
                        .or_default()
                        .push(tokens[alias].start);
                }
            }
            if tokens[alias].text != "as" {
                let symbol = tokens[alias].text;
                // `_` here is the anonymous `as _` binding target: it
                // introduces no name (see the `as` branch below).
                let is_leaf = canonical_symbol(symbol)
                    && !matches!(symbol, "crate" | "self" | "super" | "_")
                    && tokens
                        .get(alias + 1)
                        .is_some_and(|next| matches!(next.text, "," | "}" | ";"));
                if is_leaf {
                    aliases
                        .entry(qualify_rust_name(&module, symbol))
                        .or_default()
                        .push(tokens[alias].start);
                }
                continue;
            }
            let Some(symbol) = tokens.get(alias + 1).map(|token| token.text) else {
                continue;
            };
            if symbol == "_" {
                // `use path::Trait as _;` binds NO name: it cannot shadow
                // any nominal spelling, so it must not be modeled as a
                // glob. Its only semantic effect — trait-impl/method
                // availability — is guarded independently by the syntactic
                // receiver/comparison proofs, which never consult this
                // index (mirrors the `extern crate ... as _` branch).
                continue;
            }
            if !canonical_symbol(symbol) {
                continue;
            }
            aliases
                .entry(qualify_rust_name(&module, symbol))
                .or_default()
                .push(tokens[alias + 1].start);
        }
        if saw_glob {
            aliases
                .entry(qualify_rust_name(&module, "*"))
                .or_default()
                .push(token.start);
        }
    }
    for (index, token) in tokens.iter().enumerate() {
        if token.text != "extern"
            || !tokens
                .get(index + 1)
                .is_some_and(|next| next.text == "crate")
            || byte_is_in_scopes(token.start, macro_rules_scopes)
            || byte_is_in_scopes(token.start, macro_invocation_scopes)
        {
            continue;
        }
        let module_depth = module_scopes
            .iter()
            .filter(|scope| {
                !scope.name.is_empty() && scope.start <= token.start && token.start < scope.end
            })
            .count();
        if outer_depth[index] != module_depth {
            continue;
        }
        let Some(crate_name) = tokens.get(index + 2).map(|name| name.text) else {
            continue;
        };
        let module = rust_module_path(module_scopes, token.start);
        if rust_item_has_macro_use_attribute(text, token.start) {
            aliases
                .entry(qualify_rust_name(&module, "*"))
                .or_default()
                .push(token.start);
        }
        let alias = if tokens
            .get(index + 3)
            .is_some_and(|candidate| candidate.text == "as")
        {
            tokens.get(index + 4).map(|candidate| candidate.text)
        } else {
            Some(crate_name)
        };
        let Some(alias) = alias.filter(|alias| canonical_symbol(alias) && *alias != "_") else {
            continue;
        };
        aliases
            .entry(qualify_rust_name(&module, alias))
            .or_default()
            .push(token.start);
    }
    aliases
}

/// Index module declarations whose source lives in another file. The
/// single-file authority scanner cannot observe that file's implementation,
/// so a reached `mod helpers;` path must behave like an imported binding and
/// fail closed rather than silently omitting `helpers.rs` from the digest.
fn rust_external_source_binding_index(
    text: &str,
    module_scopes: &[RustOwnerScope],
    macro_rules_scopes: &[(usize, usize)],
    macro_invocation_scopes: &[(usize, usize)],
) -> BTreeMap<String, Vec<usize>> {
    let Ok(tokens) = rust_authority_tokens(text) else {
        return BTreeMap::new();
    };
    let Ok((pairs, outer_depth)) = rust_authority_delimiters(&tokens) else {
        return BTreeMap::new();
    };
    let leaders = rust_item_leaders(&tokens, &outer_depth);
    let mut modules = BTreeMap::<String, Vec<usize>>::new();
    for (index, token) in tokens.iter().enumerate() {
        if token.text != "mod"
            || byte_is_in_scopes(token.start, macro_rules_scopes)
            || byte_is_in_scopes(token.start, macro_invocation_scopes)
        {
            continue;
        }
        let module_depth = module_scopes
            .iter()
            .filter(|scope| {
                !scope.name.is_empty() && scope.start <= token.start && token.start < scope.end
            })
            .count();
        if outer_depth[index] != module_depth
            || !rust_item_prefix_is_supported(&tokens, &pairs, leaders[index], index, false)
        {
            continue;
        }
        let Some(name) = tokens.get(index + 1).map(|candidate| candidate.text) else {
            continue;
        };
        if !canonical_symbol(name)
            || !tokens
                .get(index + 2)
                .is_some_and(|terminator| terminator.text == ";")
        {
            // Inline modules are already represented by module scopes.
            continue;
        }
        let module = rust_module_path(module_scopes, token.start);
        modules
            .entry(qualify_rust_name(&module, name))
            .or_default()
            .push(token.start);
        if rust_item_has_macro_use_attribute(text, token.start) {
            modules
                .entry(qualify_rust_name(&module, "*"))
                .or_default()
                .push(token.start);
        }
    }
    for (index, token) in tokens.iter().enumerate() {
        if token.text != "include"
            || !tokens.get(index + 1).is_some_and(|bang| bang.text == "!")
            || byte_is_in_scopes(token.start, macro_rules_scopes)
            || byte_is_in_scopes(token.start, macro_invocation_scopes)
        {
            continue;
        }
        let module_depth = module_scopes
            .iter()
            .filter(|scope| {
                !scope.name.is_empty() && scope.start <= token.start && token.start < scope.end
            })
            .count();
        if outer_depth[index] != module_depth
            || !rust_item_prefix_is_supported(&tokens, &pairs, leaders[index], index, false)
        {
            continue;
        }
        let module = rust_module_path(module_scopes, token.start);
        modules
            .entry(qualify_rust_name(&module, "*"))
            .or_default()
            .push(token.start);
    }
    modules
}

fn rust_direct_named_item_declaration_index(
    text: &str,
    keyword: &str,
    module_scopes: &[RustOwnerScope],
    macro_rules_scopes: &[(usize, usize)],
    macro_invocation_scopes: &[(usize, usize)],
) -> BTreeMap<String, Vec<usize>> {
    let Ok(tokens) = rust_authority_tokens(text) else {
        return BTreeMap::new();
    };
    let Ok((pairs, outer_depth)) = rust_authority_delimiters(&tokens) else {
        return BTreeMap::new();
    };
    let leaders = rust_item_leaders(&tokens, &outer_depth);
    let mut names = BTreeMap::<String, Vec<usize>>::new();
    for (index, token) in tokens.iter().enumerate() {
        if token.text != keyword
            || byte_is_in_scopes(token.start, macro_rules_scopes)
            || byte_is_in_scopes(token.start, macro_invocation_scopes)
        {
            continue;
        }
        let module_depth = module_scopes
            .iter()
            .filter(|scope| {
                !scope.name.is_empty() && scope.start <= token.start && token.start < scope.end
            })
            .count();
        if outer_depth[index] != module_depth
            || !rust_item_prefix_is_supported(
                &tokens,
                &pairs,
                leaders[index],
                index,
                keyword == "trait",
            )
        {
            continue;
        }
        let Some(name) = tokens.get(index + 1) else {
            continue;
        };
        if name.text == "r"
            && tokens.get(index + 2).is_some_and(|token| token.text == "#")
            && tokens
                .get(index + 3)
                .is_some_and(|token| canonical_symbol(token.text))
            && name.end == tokens[index + 2].start
            && tokens[index + 2].end == tokens[index + 3].start
        {
            continue;
        }
        if canonical_symbol(name.text) {
            names
                .entry(qualify_rust_name(
                    &rust_module_path(module_scopes, token.start),
                    name.text,
                ))
                .or_default()
                .push(token.start);
        }
    }
    for declarations in names.values_mut() {
        declarations.sort_unstable();
        declarations.dedup();
    }
    names
}

fn rust_direct_enum_variant_index<'a>(
    text: &'a str,
    module_scopes: &[RustOwnerScope],
    macro_rules_scopes: &[(usize, usize)],
    macro_invocation_scopes: &[(usize, usize)],
    lexical: Option<&RustSourceLexicalIndex<'a>>,
) -> BTreeMap<String, Vec<RustEnumVariantAuthority<'a>>> {
    let Some(lexical) = lexical else {
        return BTreeMap::new();
    };
    let declarations = rust_direct_named_item_declaration_index(
        text,
        "enum",
        module_scopes,
        macro_rules_scopes,
        macro_invocation_scopes,
    );
    let mut variants = BTreeMap::new();
    for (name, starts) in declarations {
        for start in starts {
            let Some(keyword) = lexical
                .token_indexes_by_start
                .get(&start)
                .copied()
                .filter(|keyword| lexical.tokens[*keyword].text == "enum")
            else {
                continue;
            };
            let keyword_depth = lexical.outer_depth[keyword];
            let Some(open) = (keyword + 2..lexical.tokens.len()).find(|candidate| {
                lexical.outer_depth[*candidate] == keyword_depth
                    && lexical.tokens[*candidate].text == "{"
            }) else {
                continue;
            };
            let Some(close) = lexical.pairs[open] else {
                continue;
            };
            let enum_start = lexical.tokens[lexical.item_leaders[keyword]].start;
            let Some(enum_fragment) = text.get(enum_start..lexical.tokens[close].end) else {
                continue;
            };
            let Some(body) = text.get(lexical.tokens[open].end..lexical.tokens[close].start) else {
                continue;
            };
            let variant_fragments = split_rust_top_level(body, b',');
            let enum_closed = variant_fragments.iter().all(|variant_fragment| {
                let tokens = match rust_authority_tokens(variant_fragment) {
                    Ok(tokens) => tokens,
                    Err(_) => return false,
                };
                tokens.is_empty()
                    || (exact_direct_enum_variant_name(variant_fragment).is_some()
                        && !rust_authority_has_conditional_attribute(variant_fragment)
                            .unwrap_or(true))
            });
            for variant_fragment in variant_fragments {
                let Some(variant) = exact_direct_enum_variant_name(variant_fragment) else {
                    continue;
                };
                variants
                    .entry(qualify_rust_name(&name, variant))
                    .or_insert_with(Vec::new)
                    .push(RustEnumVariantAuthority {
                        enum_fragment,
                        variant_fragment,
                        conditional: rust_authority_has_conditional_attribute(variant_fragment)
                            .unwrap_or(true),
                        enum_closed,
                    });
            }
        }
    }
    variants
}

fn exact_direct_enum_variant_name(fragment: &str) -> Option<&str> {
    let tokens = rust_authority_tokens(fragment).ok()?;
    let (pairs, outer_depth) = rust_authority_delimiters(&tokens).ok()?;
    let mut cursor = 0usize;
    while tokens.get(cursor).is_some_and(|token| token.text == "#") {
        let open = cursor + 1;
        if !tokens.get(open).is_some_and(|token| token.text == "[") {
            return None;
        }
        cursor = pairs[open]?.checked_add(1)?;
    }
    let name = tokens.get(cursor)?;
    if outer_depth[cursor] != 0 || !canonical_symbol(name.text) {
        return None;
    }
    if tokens
        .iter()
        .enumerate()
        .any(|(index, token)| outer_depth[index] == 0 && token.text == "!")
    {
        return None;
    }
    match tokens.get(cursor + 1).map(|token| token.text) {
        None => Some(name.text),
        Some("=")
            if tokens.len() == cursor + 3
                && outer_depth[cursor + 1] == 0
                && outer_depth[cursor + 2] == 0
                && tokens[cursor + 2]
                    .text
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || byte == b'_') =>
        {
            Some(name.text)
        }
        _ => None,
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct RustItemMacroInvocation {
    module: String,
    path: String,
    start: usize,
}

fn rust_direct_item_macro_invocations(
    text: &str,
    module_scopes: &[RustOwnerScope],
    macro_rules_scopes: &[(usize, usize)],
) -> Vec<RustItemMacroInvocation> {
    let Ok(tokens) = rust_authority_tokens(text) else {
        return Vec::new();
    };
    let Ok((pairs, outer_depth)) = rust_authority_delimiters(&tokens) else {
        return Vec::new();
    };
    let leaders = rust_item_leaders(&tokens, &outer_depth);
    let mut invocations = Vec::new();
    for open in 2..tokens.len() {
        if !matches!(tokens[open].text, "(" | "[" | "{")
            || tokens[open - 1].text != "!"
            || !rust_macro_identifier_tail(tokens[open - 2].text)
            || byte_is_in_scopes(tokens[open - 2].start, macro_rules_scopes)
        {
            continue;
        }
        let tail = open - 2;
        let raw_identifier_ending_at = |tail: usize| {
            (tail >= 2
                && tokens[tail - 2].text == "r"
                && tokens[tail - 1].text == "#"
                && tokens[tail - 2].end == tokens[tail - 1].start
                && tokens[tail - 1].end == tokens[tail].start)
                .then(|| tail - 2)
        };
        let mut invocation = raw_identifier_ending_at(tail).unwrap_or(tail);
        let mut path = vec![if invocation == tail {
            tokens[tail].text.to_string()
        } else {
            format!("r#{}", tokens[tail].text)
        }];
        while invocation >= 3
            && tokens[invocation - 2].text == ":"
            && tokens[invocation - 1].text == ":"
            && canonical_symbol(tokens[invocation - 3].text)
        {
            let segment_tail = invocation - 3;
            if let Some(raw_start) = raw_identifier_ending_at(segment_tail) {
                path.push(format!("r#{}", tokens[segment_tail].text));
                invocation = raw_start;
            } else {
                path.push(tokens[segment_tail].text.to_string());
                invocation = segment_tail;
            }
        }
        path.reverse();
        let module_depth = module_scopes
            .iter()
            .filter(|scope| {
                !scope.name.is_empty()
                    && scope.start <= tokens[invocation].start
                    && tokens[invocation].start < scope.end
            })
            .count();
        if outer_depth[invocation] != module_depth
            || !rust_item_prefix_is_supported(
                &tokens,
                &pairs,
                leaders[invocation],
                invocation,
                false,
            )
        {
            continue;
        }
        invocations.push(RustItemMacroInvocation {
            module: rust_module_path(module_scopes, tokens[invocation].start),
            path: path.join("::"),
            start: tokens[invocation].start,
        });
    }
    invocations.sort_by(|left, right| {
        (left.start, &left.module, &left.path).cmp(&(right.start, &right.module, &right.path))
    });
    invocations.dedup();
    invocations
}

fn rust_direct_item_macro_index(
    invocations: &[RustItemMacroInvocation],
) -> BTreeMap<String, BTreeSet<String>> {
    let mut index = BTreeMap::<String, BTreeSet<String>>::new();
    for invocation in invocations {
        index
            .entry(invocation.module.clone())
            .or_default()
            .insert(invocation.path.clone());
    }
    index
}

fn rust_macro_identifier_tail(token: &str) -> bool {
    canonical_symbol(token) || token.chars().any(|character| !character.is_ascii())
}

/// Token-tree ranges belonging to `macro_rules!` definitions, including the
/// parenthesized and bracketed definition forms. Returning a whole-file
/// sentinel on malformed input prevents generated declarations from becoming
/// source authority through a partial scan.
fn rust_macro_rules_scopes(text: &str) -> Vec<(usize, usize)> {
    let Ok(tokens) = rust_authority_tokens(text) else {
        return vec![(0, text.len())];
    };
    let Ok((pairs, _)) = rust_authority_delimiters(&tokens) else {
        return vec![(0, text.len())];
    };
    let mut scopes = Vec::new();
    for definition in 0..tokens.len().saturating_sub(2) {
        if tokens[definition].text != "macro_rules" || tokens[definition + 1].text != "!" {
            continue;
        }
        let mut open = definition + 2;
        if tokens.get(open).is_some_and(|token| token.text == "r")
            && tokens.get(open + 1).is_some_and(|token| token.text == "#")
            && tokens
                .get(open + 2)
                .is_some_and(|token| rust_macro_identifier_tail(token.text))
            && tokens[open].end == tokens[open + 1].start
            && tokens[open + 1].end == tokens[open + 2].start
        {
            open += 3;
        } else {
            let Some(first) = tokens.get(open) else {
                continue;
            };
            if !rust_macro_identifier_tail(first.text) {
                continue;
            }
            open += 1;
            while tokens.get(open).is_some_and(|token| {
                rust_macro_identifier_tail(token.text) && tokens[open - 1].end == token.start
            }) {
                open += 1;
            }
        }
        if !tokens
            .get(open)
            .is_some_and(|token| matches!(token.text, "(" | "[" | "{"))
        {
            continue;
        }
        let Some(close) = pairs[open] else {
            return vec![(0, text.len())];
        };
        scopes.push((tokens[definition].start, tokens[close].end));
    }
    scopes
}

/// Token-tree ranges belonging to function-like macro invocations. Returning a
/// whole-file sentinel on lexical failure makes the function index fail closed:
/// generated `fn` tokens can never become authority merely because scanning an
/// invalid source was incomplete. A non-ASCII tail is conservatively treated
/// as an identifier because Rust permits Unicode macro names while operators
/// remain ASCII.
fn rust_macro_invocation_scopes(text: &str) -> Vec<(usize, usize)> {
    let Ok(tokens) = rust_authority_tokens(text) else {
        return vec![(0, text.len())];
    };
    let Ok((pairs, _)) = rust_authority_delimiters(&tokens) else {
        return vec![(0, text.len())];
    };
    let mut scopes = Vec::new();
    for open in 2..tokens.len() {
        if !matches!(tokens[open].text, "(" | "[" | "{")
            || tokens[open - 1].text != "!"
            || !rust_macro_identifier_tail(tokens[open - 2].text)
        {
            continue;
        }
        let Some(close) = pairs[open] else {
            return vec![(0, text.len())];
        };
        scopes.push((tokens[open].start, tokens[close].end));
    }
    scopes
}

fn previous_root_token(outer_depth: &[usize], before: usize) -> Option<usize> {
    (0..before)
        .rev()
        .find(|candidate| outer_depth[*candidate] == 0)
}

/// Require an item to begin at a lexical-root boundary. Root inner attributes
/// (`#![...]`) belong to the enclosing file and are skipped; outer attributes
/// (`#[...]`) are rejected because they can change or remove the bound item.
fn require_unattributed_root_item_prefix(
    tokens: &[RustAuthorityToken<'_>],
    pairs: &[Option<usize>],
    outer_depth: &[usize],
    item: usize,
    authority: &str,
) -> Result<(), String> {
    let mut before = item;
    loop {
        let Some(previous) = previous_root_token(outer_depth, before) else {
            return Ok(());
        };
        if matches!(tokens[previous].text, ";" | "}") {
            return Ok(());
        }
        if tokens[previous].text != "]" {
            return Err(format!(
                "{authority} must start a standalone lexical-root item; preceding token {:?} at byte {} is not an item boundary",
                tokens[previous].text, tokens[previous].start
            ));
        }
        let Some(open) = pairs[previous] else {
            return Err(format!(
                "{authority} has an unmatched attribute delimiter before byte {}",
                tokens[item].start
            ));
        };
        let Some(attribute_marker) = previous_root_token(outer_depth, open) else {
            return Err(format!(
                "{authority} has an unbound root attribute before byte {}",
                tokens[item].start
            ));
        };
        if tokens[attribute_marker].text == "#" {
            return Err(format!(
                "{authority} must be attribute-free; found an outer attribute before byte {}",
                tokens[item].start
            ));
        }
        if tokens[attribute_marker].text == "!"
            && let Some(hash) = previous_root_token(outer_depth, attribute_marker)
            && tokens[hash].text == "#"
        {
            before = hash;
            continue;
        }
        return Err(format!(
            "{authority} has a noncanonical root prefix before byte {}",
            tokens[item].start
        ));
    }
}

fn root_inner_attribute_fragments<'a>(
    text: &'a str,
    tokens: &[RustAuthorityToken<'a>],
    pairs: &[Option<usize>],
    outer_depth: &[usize],
) -> Result<Vec<&'a str>, String> {
    let mut attributes = Vec::new();
    let mut index = 0usize;
    while index + 2 < tokens.len() {
        if tokens[index].text != "#"
            || tokens[index + 1].text != "!"
            || tokens[index + 2].text != "["
            || outer_depth[index] != 0
            || outer_depth[index + 1] != 0
            || outer_depth[index + 2] != 0
        {
            index += 1;
            continue;
        }
        let Some(close) = pairs[index + 2] else {
            return Err(format!(
                "unbalanced root inner attribute at byte {}",
                tokens[index].start
            ));
        };
        if tokens
            .get(index + 3)
            .is_some_and(|token| matches!(token.text, "cfg" | "cfg_attr"))
        {
            return Err(format!(
                "conditional root inner attribute at byte {} cannot govern external identity authority",
                tokens[index].start
            ));
        }
        attributes.push(&text[tokens[index].start..tokens[close].end]);
        index = close + 1;
    }
    Ok(attributes)
}

fn rust_authority_identifier_tokens(fragment: &str) -> Result<BTreeSet<String>, String> {
    let tokens = rust_authority_tokens(fragment)?;
    let matcher_tokens = rust_macro_matcher_token_indexes(fragment)?;
    Ok(tokens
        .iter()
        .enumerate()
        .filter_map(|(index, token)| {
            (!matcher_tokens.contains(&index) && canonical_symbol(token.text))
                .then(|| token.text.to_string())
        })
        .collect())
}

fn rust_language_identifier(token: &str) -> bool {
    matches!(
        token,
        "Self"
            | "abstract"
            | "as"
            | "async"
            | "await"
            | "become"
            | "bool"
            | "box"
            | "break"
            | "char"
            | "const"
            | "continue"
            | "crate"
            | "do"
            | "dyn"
            | "else"
            | "enum"
            | "extern"
            | "f32"
            | "f64"
            | "false"
            | "final"
            | "fn"
            | "for"
            | "gen"
            | "i8"
            | "i16"
            | "i32"
            | "i64"
            | "i128"
            | "if"
            | "impl"
            | "in"
            | "isize"
            | "let"
            | "loop"
            | "macro"
            | "match"
            | "mod"
            | "move"
            | "mut"
            | "override"
            | "priv"
            | "pub"
            | "ref"
            | "return"
            | "safe"
            | "self"
            | "static"
            | "str"
            | "struct"
            | "super"
            | "trait"
            | "true"
            | "try"
            | "type"
            | "typeof"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "u128"
            | "union"
            | "unsafe"
            | "unsized"
            | "use"
            | "usize"
            | "virtual"
            | "where"
            | "while"
            | "yield"
    )
}

fn rust_parameter_segment_end(
    tokens: &[RustAuthorityToken<'_>],
    delimiter_depth: &[usize],
    start: usize,
    close: usize,
    parameter_depth: usize,
) -> usize {
    let mut angle_depth = 0usize;
    for index in start..close {
        if delimiter_depth[index] != parameter_depth {
            continue;
        }
        match tokens[index].text {
            "<" => angle_depth += 1,
            ">" if angle_depth != 0
                && !tokens
                    .get(index.wrapping_sub(1))
                    .is_some_and(|token| token.text == "-") =>
            {
                angle_depth -= 1;
            }
            "," if angle_depth == 0 => return index,
            _ => {}
        }
    }
    close
}

/// Return names for which every occurrence is covered by a lexical value
/// binding whose bytes are already represented by the enclosing fragment.
/// Tracking the binding's range (rather than subtracting a file-wide name set)
/// preserves a real item reference before a `let` initializer or after a
/// nested block. This intentionally covers function parameters and
/// `let` patterns. Loop-pattern scope requires expression grammar to
/// distinguish an iterator block from the loop body, so loop variables remain
/// conservatively unfiltered until the authority index has a full parser.
#[allow(clippy::too_many_lines)] // Pattern scopes and shadowing are resolved in one conservative pass.
fn rust_authority_lexical_bindings(fragment: &str) -> Result<BTreeSet<String>, String> {
    let tokens = rust_authority_tokens(fragment)?;
    let (pairs, outer_depth) = rust_authority_delimiters(&tokens)?;
    let leaders = rust_item_leaders(&tokens, &outer_depth);
    let macro_scopes = rust_macro_rules_scopes(fragment)
        .into_iter()
        .chain(rust_macro_invocation_scopes(fragment))
        .collect::<Vec<_>>();
    let macro_opaque = |index: usize| byte_is_in_scopes(tokens[index].start, &macro_scopes);
    let mut ranges = BTreeMap::<String, Vec<(usize, usize, usize)>>::new();
    let is_binding = |index: usize| {
        !macro_opaque(index)
            && canonical_symbol(tokens[index].text)
            && tokens[index]
                .text
                .chars()
                .next()
                .is_some_and(|first| first == '_' || first.is_ascii_lowercase())
            && !matches!(
                tokens[index].text,
                "fn" | "let" | "for" | "in" | "mut" | "ref" | "self" | "Self" | "crate"
            )
            && !(tokens
                .get(index.wrapping_sub(1))
                .is_some_and(|token| token.text == ":")
                && tokens
                    .get(index.wrapping_sub(2))
                    .is_some_and(|token| token.text == ":"))
            && !(tokens.get(index + 1).is_some_and(|token| token.text == ":")
                && tokens.get(index + 2).is_some_and(|token| token.text == ":"))
    };
    let is_pattern_binding = |index: usize, pattern_depth: usize| {
        is_binding(index)
            && !(outer_depth[index] > pattern_depth
                && tokens.get(index + 1).is_some_and(|token| token.text == ":")
                && !tokens.get(index + 2).is_some_and(|token| token.text == ":"))
    };

    if let Some(function) = tokens.iter().enumerate().position(|(index, token)| {
        token.text == "fn"
            && outer_depth[index] == 0
            && rust_item_prefix_is_supported(&tokens, &pairs, leaders[index], index, true)
    }) && let Some(open) = rust_function_parameter_open(&tokens, &outer_depth, function)
        && let Some(close) = pairs[open]
    {
        let body_open =
            rust_function_body_open(&tokens, &outer_depth, close + 1, outer_depth[function]);
        let body_range = body_open
            .and_then(|open| pairs[open].map(|close| (open + 1, close)))
            .unwrap_or((close + 1, tokens.len()));
        let parameter_depth = outer_depth[open] + 1;
        let mut segment = open + 1;
        while segment < close {
            let end =
                rust_parameter_segment_end(&tokens, &outer_depth, segment, close, parameter_depth);
            let pattern_end = (segment..end)
                .find(|index| {
                    tokens[*index].text == ":"
                        && outer_depth[*index] == parameter_depth
                        && !tokens
                            .get(index.wrapping_sub(1))
                            .is_some_and(|token| token.text == ":")
                        && !tokens
                            .get(*index + 1)
                            .is_some_and(|token| token.text == ":")
                })
                .unwrap_or(end);
            for index in segment..pattern_end {
                if is_pattern_binding(index, parameter_depth) {
                    ranges
                        .entry(tokens[index].text.to_string())
                        .or_default()
                        .push((index, body_range.0, body_range.1));
                }
            }
            segment = end.saturating_add(1);
        }
    }

    for start in tokens
        .iter()
        .enumerate()
        .filter_map(|(index, token)| (token.text == "let" && !macro_opaque(index)).then_some(index))
    {
        let depth = outer_depth[start];
        let Some(end) = (start + 1..tokens.len())
            .find(|index| outer_depth[*index] == depth && matches!(tokens[*index].text, "=" | ";"))
        else {
            continue;
        };
        let binding_end = (start + 1..end)
            .find(|index| tokens[*index].text == ":" && outer_depth[*index] == depth)
            .unwrap_or(end);
        let range_start = (end..tokens.len())
            .find(|index| tokens[*index].text == ";" && outer_depth[*index] == depth)
            .map_or(tokens.len(), |semicolon| semicolon + 1);
        let range_end = tokens
            .iter()
            .enumerate()
            .filter_map(|(open, token)| {
                (token.text == "{" && open < start)
                    .then(|| pairs[open].map(|close| (open, close)))
                    .flatten()
            })
            .filter(|(_, close)| start < *close)
            .min_by_key(|(open, close)| close - open)
            .map_or(tokens.len(), |(_, close)| close);
        for index in start + 1..binding_end {
            if is_pattern_binding(index, depth) {
                ranges
                    .entry(tokens[index].text.to_string())
                    .or_default()
                    .push((index, range_start, range_end));
            }
        }
    }
    Ok(ranges
        .into_iter()
        .filter_map(|(name, ranges)| {
            tokens
                .iter()
                .enumerate()
                .filter(|(_, token)| token.text == name)
                .all(|(occurrence, _)| {
                    ranges.iter().any(|(declaration, start, end)| {
                        occurrence == *declaration || (*start <= occurrence && occurrence < *end)
                    })
                })
                .then_some(name)
        })
        .collect())
}

/// Locate a function's parameter list without mistaking a generic bound such
/// as `F: Fn()` for the parameters themselves. Angle brackets are not Rust
/// delimiters, so the general delimiter depth cannot distinguish these two
/// parentheses.
fn rust_function_parameter_open(
    tokens: &[RustAuthorityToken<'_>],
    delimiter_depth: &[usize],
    function: usize,
) -> Option<usize> {
    let mut angle_depth = 0usize;
    let base_depth = *delimiter_depth.get(function)?;
    for index in function + 1..tokens.len() {
        if delimiter_depth.get(index).copied()? != base_depth {
            continue;
        }
        match tokens[index].text {
            "<" => angle_depth = angle_depth.checked_add(1)?,
            ">" if angle_depth != 0
                && !tokens
                    .get(index.wrapping_sub(1))
                    .is_some_and(|token| token.text == "-") =>
            {
                angle_depth -= 1;
            }
            "(" if angle_depth == 0 => return Some(index),
            "{" | ";" if angle_depth == 0 => return None,
            _ => {}
        }
    }
    None
}

fn rust_function_body_open(
    tokens: &[RustAuthorityToken<'_>],
    delimiter_depth: &[usize],
    start: usize,
    base_depth: usize,
) -> Option<usize> {
    let mut angle_depth = 0usize;
    for index in start..tokens.len() {
        if delimiter_depth.get(index).copied()? != base_depth {
            continue;
        }
        match tokens[index].text {
            "<" => angle_depth = angle_depth.checked_add(1)?,
            ">" if angle_depth != 0
                && !tokens
                    .get(index.wrapping_sub(1))
                    .is_some_and(|token| token.text == "-") =>
            {
                angle_depth -= 1;
            }
            "{" if angle_depth == 0
                && !(index >= 2
                    && tokens[index - 1].text == "!"
                    && rust_macro_identifier_tail(tokens[index - 2].text)) =>
            {
                return Some(index);
            }
            ";" if angle_depth == 0 => return None,
            _ => {}
        }
    }
    None
}

fn rust_authority_dependency_identifiers(
    fragment: &str,
    additional_type_token_indexes: &BTreeSet<usize>,
) -> Result<BTreeSet<String>, String> {
    let tokens = rust_authority_tokens(fragment)?;
    let (pairs, delimiter_depth) = rust_authority_delimiters(&tokens)?;
    let type_token_indexes = rust_authority_type_token_indexes(&tokens)?;
    let macro_matcher_tokens = rust_macro_matcher_token_indexes(fragment)?;
    let mut range = (0usize, tokens.len());
    if let Some(function) = tokens.iter().enumerate().find_map(|(index, token)| {
        (token.text == "fn" && delimiter_depth[index] == 0).then_some(index)
    }) {
        let open = rust_function_body_open(&tokens, &delimiter_depth, function + 1, 0)
            .ok_or_else(|| "function authority has no direct body".to_string())?;
        let close = pairs[open]
            .ok_or_else(|| "function authority body has no closing delimiter".to_string())?;
        range = (open + 1, close);
    } else if let Some(declaration) = tokens.iter().enumerate().find_map(|(index, token)| {
        (matches!(token.text, "const" | "static") && delimiter_depth[index] == 0).then_some(index)
    }) && let Some(initializer) = (declaration + 1..tokens.len())
        .find(|index| tokens[*index].text == "=" && delimiter_depth[*index] == 0)
    {
        let end = (initializer + 1..tokens.len())
            .find(|index| tokens[*index].text == ";" && delimiter_depth[*index] == 0)
            .unwrap_or(tokens.len());
        range = (initializer + 1, end);
    }
    let mut identifiers = tokens[range.0..range.1]
        .iter()
        .enumerate()
        .filter_map(|(relative, token)| {
            let index = range.0 + relative;
            if !canonical_symbol(token.text)
                || rust_language_identifier(token.text)
                || type_token_indexes.contains(&index)
                || additional_type_token_indexes.contains(&index)
                || macro_matcher_tokens.contains(&index)
            {
                return None;
            }
            let previous = index.checked_sub(1).and_then(|index| tokens.get(index));
            let next = tokens.get(index + 1);
            let path_segment = previous.is_some_and(|token| matches!(token.text, "." | ":"))
                || next.is_some_and(|token| token.text == ":");
            let label_or_lifetime = previous.is_some_and(|token| token.text == "'")
                || next.is_some_and(|token| token.text == "'");
            let macro_syntax = next.is_some_and(|token| token.text == "!")
                || (previous.is_some_and(|token| token.text == "!")
                    && tokens
                        .get(index.wrapping_sub(2))
                        .is_some_and(|token| token.text == "macro_rules"));
            let declaration_name = previous.is_some_and(|token| {
                matches!(
                    token.text,
                    "fn" | "const"
                        | "static"
                        | "struct"
                        | "enum"
                        | "union"
                        | "type"
                        | "trait"
                        | "mod"
                )
            });
            (!path_segment && !label_or_lifetime && !macro_syntax && !declaration_name)
                .then(|| token.text.to_string())
        })
        .collect::<BTreeSet<_>>();
    for binding in rust_authority_lexical_bindings(fragment)? {
        identifiers.remove(&binding);
    }
    for binding in rust_function_generic_const_bindings(&tokens)? {
        identifiers.remove(&binding);
    }
    Ok(identifiers)
}

fn rust_authority_contains_non_ascii_identifier(fragment: &str) -> Result<bool, String> {
    Ok(rust_authority_tokens(fragment)?.into_iter().any(|token| {
        token.text.chars().any(|character| !character.is_ascii())
            && !token.text.contains('"')
            && !token.text.starts_with('\'')
    }))
}

fn rust_authority_contains_raw_identifier(fragment: &str) -> Result<bool, String> {
    let tokens = rust_authority_tokens(fragment)?;
    Ok((0..tokens.len().saturating_sub(2)).any(|index| {
        tokens[index].text == "r"
            && tokens[index + 1].text == "#"
            && canonical_symbol(tokens[index + 2].text)
            && tokens[index].end == tokens[index + 1].start
            && tokens[index + 1].end == tokens[index + 2].start
    }))
}

fn rust_authority_macro_invocation_paths(fragment: &str) -> Result<BTreeSet<String>, String> {
    let tokens = rust_authority_tokens(fragment)?;
    let matcher_tokens = rust_macro_matcher_token_indexes(fragment)?;
    let mut paths = BTreeSet::new();
    for index in 0..tokens.len().saturating_sub(2) {
        if matcher_tokens.contains(&index)
            || !canonical_symbol(tokens[index].text)
            || tokens[index + 1].text != "!"
            || !matches!(tokens[index + 2].text, "(" | "[" | "{")
        {
            continue;
        }
        let mut parts = vec![tokens[index].text];
        let mut cursor = index;
        while cursor >= 3
            && tokens[cursor - 2].text == ":"
            && tokens[cursor - 1].text == ":"
            && canonical_symbol(tokens[cursor - 3].text)
        {
            parts.push(tokens[cursor - 3].text);
            cursor -= 3;
        }
        parts.reverse();
        paths.insert(parts.join("::"));
    }
    Ok(paths)
}

fn rust_authority_invoked_macro_names(fragment: &str) -> Result<BTreeSet<String>, String> {
    Ok(rust_authority_macro_invocation_paths(fragment)?
        .into_iter()
        .filter(|path| !path.contains("::"))
        .collect())
}

/// Function-like macros whose implementation authority is deliberately bound
/// to the recorded Rust toolchain rather than to a source `macro_rules!` body.
/// Keep this closed: an unknown bare macro may come from an external prelude or
/// may have been generated by an item macro, neither of which is source-closed
/// identity authority.
fn rust_toolchain_authority_macro(name: &str) -> bool {
    // Formatting, assertion, write, panic, debug, and collection macros can
    // dispatch caller-local traits such as Display, Debug, PartialEq, Write,
    // or Clone. Until their invocation shapes and receiver types are proven,
    // admitting them would hide implementation authority. `concat!` accepts
    // literals and `stringify!` returns the already-framed input token text;
    // neither performs caller-local trait dispatch.
    matches!(name, "concat" | "stringify")
}

fn rust_source_macro_rule_definition_tokens(
    tokens: &[RustAuthorityToken<'_>],
) -> BTreeMap<String, Vec<usize>> {
    let mut definitions = BTreeMap::<String, Vec<usize>>::new();
    for index in 0..tokens.len().saturating_sub(3) {
        if tokens[index].text == "macro_rules"
            && tokens[index + 1].text == "!"
            && rust_macro_identifier_tail(tokens[index + 2].text)
            && matches!(tokens[index + 3].text, "(" | "[" | "{")
        {
            definitions
                .entry(tokens[index + 2].text.to_string())
                .or_default()
                .push(index);
        }
    }
    definitions
}

fn rust_authority_function_paths(fragment: &str) -> Result<BTreeSet<String>, String> {
    let tokens = rust_authority_tokens(fragment)?;
    let matcher_tokens = rust_macro_matcher_token_indexes(fragment)?;
    let mut paths = BTreeSet::new();
    for start in 0..tokens.len() {
        if matcher_tokens.contains(&start)
            || !canonical_symbol(tokens[start].text)
            || (start >= 2 && tokens[start - 2].text == ":" && tokens[start - 1].text == ":")
        {
            continue;
        }
        let mut parts = vec![tokens[start].text];
        let mut cursor = start;
        while cursor + 3 < tokens.len()
            && tokens[cursor + 1].text == ":"
            && tokens[cursor + 2].text == ":"
            && canonical_symbol(tokens[cursor + 3].text)
        {
            parts.push(tokens[cursor + 3].text);
            cursor += 3;
        }
        if parts.len() < 2 {
            continue;
        }
        paths.insert(parts.join("::"));
    }
    Ok(paths)
}

fn rust_authority_call_open_after_member(
    tokens: &[RustAuthorityToken<'_>],
    delimiter_depth: &[usize],
    member: usize,
) -> Option<usize> {
    if tokens
        .get(member + 1)
        .is_some_and(|token| token.text == "(")
    {
        return Some(member + 1);
    }
    if !tokens
        .get(member + 1)
        .is_some_and(|token| token.text == ":")
        || !tokens
            .get(member + 2)
            .is_some_and(|token| token.text == ":")
        || !tokens
            .get(member + 3)
            .is_some_and(|token| token.text == "<")
    {
        return None;
    }
    let base_depth = *delimiter_depth.get(member + 3)?;
    let mut angle_depth = 0usize;
    for cursor in member + 3..tokens.len() {
        if delimiter_depth.get(cursor).copied()? != base_depth {
            continue;
        }
        match tokens[cursor].text {
            "<" => angle_depth = angle_depth.checked_add(1)?,
            ">" if angle_depth != 0
                && !tokens
                    .get(cursor.wrapping_sub(1))
                    .is_some_and(|token| token.text == "-") =>
            {
                angle_depth -= 1;
                if angle_depth == 0 {
                    return tokens
                        .get(cursor + 1)
                        .is_some_and(|token| token.text == "(")
                        .then_some(cursor + 1);
                }
            }
            _ => {}
        }
    }
    None
}

fn rust_authority_trait_self_call_paths(fragment: &str) -> Result<BTreeSet<String>, String> {
    let tokens = rust_authority_tokens(fragment)?;
    let (_, delimiter_depth) = rust_authority_delimiters(&tokens)?;
    let mut calls = BTreeSet::new();
    for start in 0..tokens.len() {
        if !canonical_symbol(tokens[start].text) {
            continue;
        }
        let mut parts = vec![tokens[start].text];
        let mut cursor = start;
        while cursor + 3 < tokens.len()
            && tokens[cursor + 1].text == ":"
            && tokens[cursor + 2].text == ":"
            && canonical_symbol(tokens[cursor + 3].text)
        {
            parts.push(tokens[cursor + 3].text);
            cursor += 3;
        }
        if parts.len() < 2 {
            continue;
        }
        let Some(call_open) =
            rust_authority_call_open_after_member(&tokens, &delimiter_depth, cursor)
        else {
            continue;
        };
        if tokens
            .get(call_open + 1)
            .is_some_and(|token| token.text == "self")
            && tokens
                .get(call_open + 2)
                .is_some_and(|token| matches!(token.text, ")" | ","))
        {
            calls.insert(parts.join("::"));
        }
    }
    Ok(calls)
}

fn rust_authority_self_ufcs_paths(
    fragment: &str,
) -> Result<BTreeSet<(String, bool, usize)>, String> {
    let tokens = rust_authority_tokens(fragment)?;
    let (_, delimiter_depth) = rust_authority_delimiters(&tokens)?;
    let mut paths = BTreeSet::new();
    for open in 0..tokens.len() {
        if tokens[open].text != "<"
            || !tokens
                .get(open + 1)
                .is_some_and(|token| token.text == "Self")
            || !tokens.get(open + 2).is_some_and(|token| token.text == "as")
        {
            continue;
        }
        let base_depth = delimiter_depth[open];
        let mut angle_depth = 1usize;
        let mut close = None;
        for cursor in open + 3..tokens.len() {
            if delimiter_depth[cursor] != base_depth {
                continue;
            }
            match tokens[cursor].text {
                "<" => angle_depth += 1,
                ">" if !tokens
                    .get(cursor.wrapping_sub(1))
                    .is_some_and(|token| token.text == "-") =>
                {
                    angle_depth = angle_depth.checked_sub(1).ok_or_else(|| {
                        "invalid UFCS angle-bracket depth in Rust authority".to_string()
                    })?;
                    if angle_depth == 0 {
                        close = Some(cursor);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(close) = close else {
            continue;
        };
        if !tokens.get(close + 1).is_some_and(|token| token.text == ":")
            || !tokens.get(close + 2).is_some_and(|token| token.text == ":")
        {
            continue;
        }
        let Some(member) = tokens
            .get(close + 3)
            .map(|token| token.text)
            .filter(|member| canonical_symbol(member))
        else {
            continue;
        };
        let Some(trait_path) = implementation_type_path(&tokens, open + 3) else {
            continue;
        };
        let is_call =
            rust_authority_call_open_after_member(&tokens, &delimiter_depth, close + 3).is_some();
        paths.insert((format!("{trait_path}::{member}"), is_call, close + 3));
    }
    Ok(paths)
}

fn rust_authority_call_references(fragment: &str) -> Result<BTreeSet<String>, String> {
    let tokens = rust_authority_tokens(fragment)?;
    let (_, delimiter_depth) = rust_authority_delimiters(&tokens)?;
    let matcher_tokens = rust_macro_matcher_token_indexes(fragment)?;
    let mut calls = BTreeSet::new();
    for start in 0..tokens.len() {
        if matcher_tokens.contains(&start)
            || !canonical_symbol(tokens[start].text)
            || matches!(
                tokens[start].text,
                "if" | "while" | "for" | "match" | "loop" | "return" | "break" | "continue"
            )
            || tokens
                .get(start.wrapping_sub(1))
                .is_some_and(|previous| matches!(previous.text, "." | ":" | "fn"))
        {
            continue;
        }
        let mut parts = vec![tokens[start].text];
        let mut cursor = start;
        while cursor + 3 < tokens.len()
            && tokens[cursor + 1].text == ":"
            && tokens[cursor + 2].text == ":"
            && canonical_symbol(tokens[cursor + 3].text)
        {
            parts.push(tokens[cursor + 3].text);
            cursor += 3;
        }
        if rust_authority_call_open_after_member(&tokens, &delimiter_depth, cursor).is_some() {
            calls.insert(parts.join("::"));
        }
    }
    Ok(calls)
}

fn rust_method_call_after<'text>(
    tokens: &[RustAuthorityToken<'text>],
    delimiter_depth: &[usize],
    dot: usize,
) -> Option<&'text str> {
    if tokens.get(dot)?.text != "." {
        return None;
    }
    let method = tokens.get(dot + 1)?.text;
    if !canonical_symbol(method) {
        return None;
    }
    if tokens.get(dot + 2).is_some_and(|token| token.text == "(") {
        return Some(method);
    }
    if !tokens.get(dot + 2).is_some_and(|token| token.text == ":")
        || !tokens.get(dot + 3).is_some_and(|token| token.text == ":")
        || !tokens.get(dot + 4).is_some_and(|token| token.text == "<")
    {
        return None;
    }
    let mut angle_depth = 0usize;
    let base_depth = *delimiter_depth.get(dot)?;
    for cursor in dot + 4..tokens.len() {
        if delimiter_depth.get(cursor).copied()? != base_depth {
            continue;
        }
        match tokens[cursor].text {
            "<" => angle_depth = angle_depth.checked_add(1)?,
            ">" if !tokens
                .get(cursor.wrapping_sub(1))
                .is_some_and(|token| token.text == "-") =>
            {
                angle_depth = angle_depth.checked_sub(1)?;
                if angle_depth == 0 {
                    return tokens
                        .get(cursor + 1)
                        .is_some_and(|token| token.text == "(")
                        .then_some(method);
                }
            }
            _ => {}
        }
    }
    None
}

fn rust_fragment_macro_token_scopes(fragment: &str) -> Vec<(usize, usize)> {
    rust_macro_rules_scopes(fragment)
        .into_iter()
        .chain(rust_macro_invocation_scopes(fragment))
        .collect()
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RustKnownReceiverType {
    Bool,
    Char,
    Str,
    Slice,
    SignedInteger,
    U8,
    UnsignedInteger,
    Float,
}

fn rust_known_receiver_type(
    type_tokens: &[RustAuthorityToken<'_>],
    shadowed_primitive_names: &BTreeSet<String>,
) -> Option<RustKnownReceiverType> {
    let mut cursor = 0usize;
    let mut reference_depth = 0usize;
    let mut mutable_reference = false;
    while type_tokens
        .get(cursor)
        .is_some_and(|token| token.text == "&")
    {
        reference_depth = reference_depth.checked_add(1)?;
        cursor += 1;
        if type_tokens
            .get(cursor)
            .is_some_and(|token| token.text == "'")
        {
            if !type_tokens
                .get(cursor + 1)
                .is_some_and(|token| canonical_symbol(token.text))
            {
                return None;
            }
            cursor += 2;
        }
        if type_tokens
            .get(cursor)
            .is_some_and(|token| token.text == "mut")
        {
            mutable_reference = true;
            cursor += 1;
        }
    }
    if reference_depth == 1
        && !mutable_reference
        && type_tokens
            .get(cursor)
            .is_some_and(|token| token.text == "[")
    {
        let (pairs, _) = rust_authority_delimiters(type_tokens).ok()?;
        let close = pairs.get(cursor).copied().flatten()?;
        if close + 1 == type_tokens.len()
            && !type_tokens[cursor + 1..close]
                .iter()
                .any(|token| token.text == ";")
        {
            return Some(RustKnownReceiverType::Slice);
        }
        return None;
    }
    let name = type_tokens.get(cursor)?.text;
    if cursor + 1 != type_tokens.len()
        || !canonical_symbol(name)
        || matches!(name, "const" | "mut" | "impl" | "dyn")
        || shadowed_primitive_names.contains(name)
    {
        return None;
    }
    if reference_depth == 1 && !mutable_reference && name == "str" {
        return Some(RustKnownReceiverType::Str);
    }
    if reference_depth != 0 {
        return None;
    }
    match name {
        "bool" => Some(RustKnownReceiverType::Bool),
        "char" => Some(RustKnownReceiverType::Char),
        "i8" | "i16" | "i32" | "i64" | "i128" | "isize" => {
            Some(RustKnownReceiverType::SignedInteger)
        }
        "u8" => Some(RustKnownReceiverType::U8),
        "u16" | "u32" | "u64" | "u128" | "usize" => Some(RustKnownReceiverType::UnsignedInteger),
        "f32" | "f64" => Some(RustKnownReceiverType::Float),
        _ => None,
    }
}

#[allow(clippy::too_many_lines)] // The closed builtin whitelist is intentionally visible and exhaustive.
fn rust_known_inherent_method(receiver: RustKnownReceiverType, method: &str) -> bool {
    match receiver {
        RustKnownReceiverType::Bool => matches!(method, "then" | "then_some"),
        RustKnownReceiverType::Char => matches!(
            method,
            "encode_utf16"
                | "encode_utf8"
                | "escape_debug"
                | "escape_default"
                | "escape_unicode"
                | "is_alphabetic"
                | "is_alphanumeric"
                | "is_ascii"
                | "is_ascii_alphabetic"
                | "is_ascii_alphanumeric"
                | "is_ascii_control"
                | "is_ascii_digit"
                | "is_ascii_graphic"
                | "is_ascii_hexdigit"
                | "is_ascii_lowercase"
                | "is_ascii_punctuation"
                | "is_ascii_uppercase"
                | "is_ascii_whitespace"
                | "is_control"
                | "is_digit"
                | "is_lowercase"
                | "is_numeric"
                | "is_uppercase"
                | "is_whitespace"
                | "len_utf16"
                | "len_utf8"
                | "to_ascii_lowercase"
                | "to_ascii_uppercase"
                | "to_digit"
                | "to_lowercase"
                | "to_uppercase"
        ),
        RustKnownReceiverType::Str => matches!(
            method,
            "as_bytes"
                | "bytes"
                | "char_indices"
                | "chars"
                | "contains"
                | "encode_utf16"
                | "ends_with"
                | "eq_ignore_ascii_case"
                | "escape_debug"
                | "escape_default"
                | "escape_unicode"
                | "find"
                | "get"
                | "is_ascii"
                | "is_char_boundary"
                | "is_empty"
                | "len"
                | "lines"
                | "match_indices"
                | "matches"
                | "repeat"
                | "replace"
                | "replacen"
                | "rfind"
                | "rmatch_indices"
                | "rmatches"
                | "rsplit"
                | "rsplit_once"
                | "rsplit_terminator"
                | "split"
                | "split_ascii_whitespace"
                | "split_at"
                | "split_inclusive"
                | "split_once"
                | "split_terminator"
                | "split_whitespace"
                | "starts_with"
                | "strip_prefix"
                | "strip_suffix"
                | "to_ascii_lowercase"
                | "to_ascii_uppercase"
                | "to_lowercase"
                | "to_uppercase"
                | "trim"
                | "trim_end"
                | "trim_end_matches"
                | "trim_matches"
                | "trim_start"
                | "trim_start_matches"
        ),
        RustKnownReceiverType::Slice => matches!(
            method,
            "chunks"
                | "chunks_exact"
                | "first"
                | "get"
                | "is_empty"
                | "iter"
                | "last"
                | "len"
                | "split"
                | "split_at"
                | "split_first"
                | "split_inclusive"
                | "split_last"
                | "windows"
        ),
        RustKnownReceiverType::SignedInteger
        | RustKnownReceiverType::U8
        | RustKnownReceiverType::UnsignedInteger => {
            matches!(
                method,
                "checked_add"
                    | "checked_div"
                    | "checked_div_euclid"
                    | "checked_ilog"
                    | "checked_ilog10"
                    | "checked_ilog2"
                    | "checked_mul"
                    | "checked_next_multiple_of"
                    | "checked_pow"
                    | "checked_rem"
                    | "checked_rem_euclid"
                    | "checked_shl"
                    | "checked_shr"
                    | "checked_sub"
                    | "count_ones"
                    | "count_zeros"
                    | "ilog"
                    | "ilog10"
                    | "ilog2"
                    | "leading_ones"
                    | "leading_zeros"
                    | "next_multiple_of"
                    | "overflowing_add"
                    | "overflowing_div"
                    | "overflowing_div_euclid"
                    | "overflowing_mul"
                    | "overflowing_pow"
                    | "overflowing_rem"
                    | "overflowing_rem_euclid"
                    | "overflowing_shl"
                    | "overflowing_shr"
                    | "overflowing_sub"
                    | "pow"
                    | "reverse_bits"
                    | "rotate_left"
                    | "rotate_right"
                    | "saturating_add"
                    | "saturating_mul"
                    | "saturating_pow"
                    | "saturating_sub"
                    | "swap_bytes"
                    | "to_be"
                    | "to_be_bytes"
                    | "to_le"
                    | "to_le_bytes"
                    | "to_ne_bytes"
                    | "trailing_ones"
                    | "trailing_zeros"
                    | "wrapping_add"
                    | "wrapping_div"
                    | "wrapping_div_euclid"
                    | "wrapping_mul"
                    | "wrapping_neg"
                    | "wrapping_pow"
                    | "wrapping_rem"
                    | "wrapping_rem_euclid"
                    | "wrapping_shl"
                    | "wrapping_shr"
                    | "wrapping_sub"
            ) || match receiver {
                RustKnownReceiverType::SignedInteger => matches!(
                    method,
                    "abs"
                        | "checked_abs"
                        | "checked_add_unsigned"
                        | "checked_neg"
                        | "checked_sub_unsigned"
                        | "is_negative"
                        | "is_positive"
                        | "overflowing_add_unsigned"
                        | "overflowing_sub_unsigned"
                        | "saturating_abs"
                        | "saturating_add_unsigned"
                        | "saturating_neg"
                        | "saturating_sub_unsigned"
                        | "signum"
                        | "unsigned_abs"
                        | "wrapping_add_unsigned"
                        | "wrapping_sub_unsigned"
                ),
                RustKnownReceiverType::U8 => matches!(
                    method,
                    "checked_add_signed"
                        | "checked_sub_signed"
                        | "eq_ignore_ascii_case"
                        | "is_ascii"
                        | "overflowing_add_signed"
                        | "overflowing_sub_signed"
                        | "saturating_add_signed"
                        | "saturating_sub_signed"
                        | "to_ascii_lowercase"
                        | "to_ascii_uppercase"
                        | "wrapping_add_signed"
                        | "wrapping_sub_signed"
                ),
                RustKnownReceiverType::UnsignedInteger => matches!(
                    method,
                    "checked_add_signed"
                        | "checked_sub_signed"
                        | "overflowing_add_signed"
                        | "overflowing_sub_signed"
                        | "saturating_add_signed"
                        | "saturating_sub_signed"
                        | "wrapping_add_signed"
                        | "wrapping_sub_signed"
                ),
                _ => false,
            }
        }
        RustKnownReceiverType::Float => matches!(
            method,
            "abs"
                | "acos"
                | "acosh"
                | "asin"
                | "asinh"
                | "atan"
                | "atan2"
                | "atanh"
                | "cbrt"
                | "ceil"
                | "classify"
                | "clamp"
                | "copysign"
                | "cos"
                | "cosh"
                | "div_euclid"
                | "exp"
                | "exp2"
                | "exp_m1"
                | "floor"
                | "fract"
                | "hypot"
                | "is_finite"
                | "is_infinite"
                | "is_nan"
                | "is_normal"
                | "is_sign_negative"
                | "is_sign_positive"
                | "is_subnormal"
                | "ln"
                | "ln_1p"
                | "log"
                | "log10"
                | "log2"
                | "max"
                | "min"
                | "mul_add"
                | "powf"
                | "powi"
                | "recip"
                | "rem_euclid"
                | "round"
                | "round_ties_even"
                | "signum"
                | "sin"
                | "sin_cos"
                | "sinh"
                | "sqrt"
                | "tan"
                | "tanh"
                | "to_be_bytes"
                | "to_bits"
                | "to_degrees"
                | "to_le_bytes"
                | "to_ne_bytes"
                | "to_radians"
                | "total_cmp"
                | "trunc"
        ),
    }
}

#[allow(clippy::too_many_lines)] // Parameter grammar and later shadowing share one fail-closed proof pass.
fn rust_explicit_primitive_parameter_receivers(
    fragment: &str,
    tokens: &[RustAuthorityToken<'_>],
    shadowed_primitive_names: &BTreeSet<String>,
) -> Result<BTreeMap<String, RustKnownReceiverType>, String> {
    let (pairs, delimiter_depth) = rust_authority_delimiters(tokens)?;
    let leaders = rust_item_leaders(tokens, &delimiter_depth);
    let Some(function) = tokens.iter().enumerate().position(|(index, token)| {
        token.text == "fn"
            && delimiter_depth[index] == 0
            && rust_item_prefix_is_supported(tokens, &pairs, leaders[index], index, true)
    }) else {
        return Ok(BTreeMap::new());
    };
    let Some(open) = rust_function_parameter_open(tokens, &delimiter_depth, function) else {
        return Ok(BTreeMap::new());
    };
    let Some(close) = pairs[open] else {
        return Err("function parameter list has no closing delimiter".to_string());
    };
    let parameter_depth = delimiter_depth[open] + 1;
    let mut receivers = BTreeMap::new();
    let mut segment = open + 1;
    while segment < close {
        let end =
            rust_parameter_segment_end(tokens, &delimiter_depth, segment, close, parameter_depth);
        let Some(colon) = (segment..end).find(|index| {
            tokens[*index].text == ":"
                && delimiter_depth[*index] == parameter_depth
                && !tokens
                    .get(index.wrapping_sub(1))
                    .is_some_and(|token| token.text == ":")
                && !tokens
                    .get(*index + 1)
                    .is_some_and(|token| token.text == ":")
        }) else {
            segment = end.saturating_add(1);
            continue;
        };
        let pattern = &tokens[segment..colon];
        if pattern.iter().any(|token| token.text == "ref")
            || pattern.iter().any(|token| token.text == "@")
            || pattern
                .iter()
                .any(|token| matches!(token.text, "(" | "[" | "{"))
        {
            segment = end.saturating_add(1);
            continue;
        }
        let bindings = pattern
            .iter()
            .filter(|token| {
                canonical_symbol(token.text)
                    && !matches!(token.text, "mut" | "ref" | "self" | "Self")
                    && token
                        .text
                        .chars()
                        .next()
                        .is_some_and(|first| first == '_' || first.is_ascii_lowercase())
            })
            .map(|token| token.text)
            .collect::<Vec<_>>();
        let [binding] = bindings.as_slice() else {
            segment = end.saturating_add(1);
            continue;
        };
        if let Some(receiver_type) =
            rust_known_receiver_type(&tokens[colon + 1..end], shadowed_primitive_names)
        {
            receivers.insert((*binding).to_string(), receiver_type);
        }
        segment = end.saturating_add(1);
    }

    let Some(body_open) = rust_function_body_open(
        tokens,
        &delimiter_depth,
        close + 1,
        delimiter_depth[function],
    ) else {
        return Ok(BTreeMap::new());
    };
    let Some(body_close) = pairs[body_open] else {
        return Err("function body has no closing delimiter".to_string());
    };
    let macro_scopes = rust_fragment_macro_token_scopes(fragment);
    let macro_opaque = |index: usize| byte_is_in_scopes(tokens[index].start, &macro_scopes);

    if rust_macro_invocation_scopes(fragment)
        .iter()
        .any(|(start, end)| tokens[body_open].start < *end && *start < tokens[body_close].end)
    {
        return Ok(BTreeMap::new());
    }

    // Without a complete expression/pattern parser, a closure, `for` pattern,
    // or `match` arm can rebind a parameter name in a nested scope. Refusing all
    // primitive exemptions in those functions is conservative but prevents an
    // imported extension trait from being mistaken for an inherent primitive
    // method after shadowing.
    if (body_open + 1..body_close).any(|index| {
        !macro_opaque(index)
            && matches!(
                tokens[index].text,
                "for" | "match" | "|" | "fn" | "const" | "static" | "struct" | "enum" | "union"
            )
    }) {
        return Ok(BTreeMap::new());
    }

    for start in body_open + 1..body_close {
        if tokens[start].text != "let" || macro_opaque(start) {
            continue;
        }
        let depth = delimiter_depth[start];
        let Some(end) = (start + 1..body_close).find(|index| {
            delimiter_depth[*index] == depth && matches!(tokens[*index].text, "=" | ";")
        }) else {
            receivers.clear();
            return Ok(receivers);
        };
        let pattern_end = (start + 1..end)
            .find(|index| tokens[*index].text == ":" && delimiter_depth[*index] == depth)
            .unwrap_or(end);
        for binding in start + 1..pattern_end {
            receivers.remove(tokens[binding].text);
        }
    }
    Ok(receivers)
}

fn rust_primitive_comparison_operand(
    tokens: &[RustAuthorityToken<'_>],
    index: usize,
    primitive_bindings: &BTreeMap<String, RustKnownReceiverType>,
) -> Option<(usize, usize)> {
    let Some(token) = tokens.get(index) else {
        return None;
    };
    let projected = tokens
        .get(index.wrapping_sub(1))
        .is_some_and(|previous| matches!(previous.text, "." | ":"))
        || tokens
            .get(index + 1)
            .is_some_and(|next| matches!(next.text, "." | ":"));
    if projected {
        return None;
    }
    if matches!(token.text, "true" | "false") || token.text.starts_with('\'') {
        return Some((index, index + 1));
    }
    if token.text.bytes().all(|byte| byte.is_ascii_digit()) {
        let mut first = index;
        while first != 0
            && tokens[first - 1]
                .text
                .bytes()
                .all(|byte| byte.is_ascii_digit())
            && tokens[first - 1].end == tokens[first].start
        {
            first -= 1;
        }
        if tokens
            .get(first.wrapping_sub(1))
            .is_some_and(|previous| previous.text == "." && previous.end == tokens[first].start)
        {
            return None;
        }
        let mut end = index + 1;
        while end < tokens.len()
            && tokens[end].text.bytes().all(|byte| byte.is_ascii_digit())
            && tokens[end - 1].end == tokens[end].start
        {
            end += 1;
        }
        return Some((first, end));
    }
    primitive_bindings
        .get(token.text)
        .is_some_and(|kind| {
            matches!(
                kind,
                RustKnownReceiverType::Bool
                    | RustKnownReceiverType::Char
                    | RustKnownReceiverType::SignedInteger
                    | RustKnownReceiverType::U8
                    | RustKnownReceiverType::UnsignedInteger
                    | RustKnownReceiverType::Float
            )
        })
        .then_some((index, index + 1))
}

fn rust_comparison_atom_has_left_boundary(
    tokens: &[RustAuthorityToken<'_>],
    atom_start: usize,
    range_start: usize,
) -> bool {
    atom_start == range_start
        || tokens
            .get(atom_start.wrapping_sub(1))
            .is_some_and(|previous| {
                matches!(
                    previous.text,
                    "(" | "[" | "{" | "," | ";" | "=" | "return" | "if" | "while"
                )
            })
}

fn rust_comparison_atom_has_right_boundary(
    tokens: &[RustAuthorityToken<'_>],
    atom_end: usize,
    range_end: usize,
) -> bool {
    atom_end == range_end
        || tokens
            .get(atom_end)
            .is_some_and(|next| matches!(next.text, ")" | "]" | "}" | "," | ";" | "{"))
}

fn rust_turbofish_angle_tokens(
    tokens: &[RustAuthorityToken<'_>],
    delimiter_depth: &[usize],
    start: usize,
    end: usize,
) -> BTreeSet<usize> {
    let mut angles = BTreeSet::new();
    for open in start..end {
        let turbofish = open >= 2 && tokens[open - 2].text == ":" && tokens[open - 1].text == ":";
        let qualified_self = tokens
            .get(open + 1)
            .is_some_and(|token| token.text == "Self")
            && tokens.get(open + 2).is_some_and(|token| token.text == "as");
        if tokens[open].text != "<" || (!turbofish && !qualified_self) {
            continue;
        }
        let base_depth = delimiter_depth[open];
        let mut depth = 0usize;
        let mut candidate = Vec::new();
        for cursor in open..end {
            if delimiter_depth[cursor] != base_depth {
                continue;
            }
            match tokens[cursor].text {
                "<" => {
                    depth += 1;
                    candidate.push(cursor);
                }
                ">" if !tokens
                    .get(cursor.wrapping_sub(1))
                    .is_some_and(|token| token.text == "-") =>
                {
                    let Some(next_depth) = depth.checked_sub(1) else {
                        break;
                    };
                    depth = next_depth;
                    candidate.push(cursor);
                    if depth == 0 {
                        angles.extend(candidate);
                        break;
                    }
                }
                _ => {}
            }
        }
    }
    angles
}

fn rust_fragment_has_unproven_comparison(
    tokens: &[RustAuthorityToken<'_>],
    primitive_bindings: &BTreeMap<String, RustKnownReceiverType>,
) -> Result<bool, String> {
    let (pairs, delimiter_depth) = rust_authority_delimiters(tokens)?;
    let leaders = rust_item_leaders(tokens, &delimiter_depth);
    let function = tokens.iter().enumerate().position(|(index, token)| {
        token.text == "fn"
            && delimiter_depth[index] == 0
            && rust_item_prefix_is_supported(tokens, &pairs, leaders[index], index, true)
    });
    let (range_start, range_end, primitive_bindings) = if let Some(function) = function {
        let Some(body_open) = rust_function_body_open(tokens, &delimiter_depth, function + 1, 0)
        else {
            return Ok(false);
        };
        let Some(body_close) = pairs[body_open] else {
            return Err("function body has no closing delimiter".to_string());
        };
        (body_open + 1, body_close, primitive_bindings.clone())
    } else if let Some(declaration) = tokens.iter().enumerate().find_map(|(index, token)| {
        (matches!(token.text, "const" | "static") && delimiter_depth[index] == 0).then_some(index)
    }) {
        let Some(initializer) = (declaration + 1..tokens.len())
            .find(|index| tokens[*index].text == "=" && delimiter_depth[*index] == 0)
        else {
            return Ok(false);
        };
        let end = (initializer + 1..tokens.len())
            .find(|index| tokens[*index].text == ";" && delimiter_depth[*index] == 0)
            .unwrap_or(tokens.len());
        (initializer + 1, end, BTreeMap::new())
    } else {
        return Ok(false);
    };
    let type_token_indexes = rust_authority_type_token_indexes(tokens)?;
    let turbofish_angles =
        rust_turbofish_angle_tokens(tokens, &delimiter_depth, range_start, range_end);

    let mut operator = range_start;
    while operator < range_end {
        if type_token_indexes.contains(&operator) || turbofish_angles.contains(&operator) {
            operator += 1;
            continue;
        }
        let joint_next = tokens.get(operator + 1).is_some_and(|next| {
            tokens[operator].end == next.start
                && matches!(
                    (tokens[operator].text, next.text),
                    ("=" | "!" | "<" | ">", "=")
                )
        });
        let comparison_end = if joint_next {
            operator + 2
        } else if matches!(tokens[operator].text, "<" | ">")
            && !tokens
                .get(operator.wrapping_sub(1))
                .is_some_and(|previous| {
                    previous.end == tokens[operator].start
                        && matches!(previous.text, "-" | "=" | "<" | ">")
                })
            && !tokens.get(operator + 1).is_some_and(|next| {
                tokens[operator].end == next.start && matches!(next.text, "<" | ">")
            })
        {
            operator + 1
        } else {
            operator += 1;
            continue;
        };
        let Some(left) = operator.checked_sub(1) else {
            return Ok(true);
        };
        let right = comparison_end;
        let Some((left_start, left_end)) =
            rust_primitive_comparison_operand(tokens, left, &primitive_bindings)
        else {
            return Ok(true);
        };
        let Some((right_start, right_end)) =
            rust_primitive_comparison_operand(tokens, right, &primitive_bindings)
        else {
            return Ok(true);
        };
        if left_end != operator
            || right_start != comparison_end
            || !rust_comparison_atom_has_left_boundary(tokens, left_start, range_start)
            || !rust_comparison_atom_has_right_boundary(tokens, right_end, range_end)
        {
            return Ok(true);
        }
        operator = comparison_end;
    }
    Ok(false)
}

/// The first method called on a receiver whose type cannot be inferred and
/// whose name is not a declared authority (`<unparsed>` when the fragment's
/// delimiters cannot be read). `None` means every method call is resolved.
fn rust_fragment_unresolved_receiver_method_call(
    tokens: &[RustAuthorityToken<'_>],
    primitive_receivers: &BTreeMap<String, RustKnownReceiverType>,
    declared_authorities: &BTreeSet<String>,
) -> Option<String> {
    let Ok((_, delimiter_depth)) = rust_authority_delimiters(tokens) else {
        return Some("<unparsed>".to_string());
    };
    (0..tokens.len()).find_map(|dot| {
        rust_method_call_after(tokens, &delimiter_depth, dot).filter(|method| {
            let receiver_index = dot.wrapping_sub(1);
            !declared_authorities.contains(*method)
                && !tokens.get(receiver_index).is_some_and(|receiver| {
                let bare_binding = !tokens
                    .get(receiver_index.wrapping_sub(1))
                    .is_some_and(|previous| matches!(previous.text, "." | ":"));
                receiver.text == "self"
                    || (bare_binding
                        && primitive_receivers
                            .get(receiver.text)
                            .is_some_and(|receiver_type| {
                                rust_known_inherent_method(*receiver_type, method)
                            }))
            })
        })
        .map(str::to_string)
    })
}

fn rust_authority_self_method_calls(fragment: &str) -> Result<BTreeSet<String>, String> {
    let tokens = rust_authority_tokens(fragment)?;
    let (_, delimiter_depth) = rust_authority_delimiters(&tokens)?;
    Ok((0..tokens.len().saturating_sub(1))
        .filter(|index| tokens[*index].text == "self")
        .filter_map(|index| rust_method_call_after(&tokens, &delimiter_depth, index + 1))
        .map(str::to_string)
        .collect())
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum RustNameNamespace {
    Value,
    Type,
}

fn rust_function_generic_type_bindings(
    tokens: &[RustAuthorityToken<'_>],
) -> Result<BTreeSet<String>, String> {
    let (pairs, delimiter_depth) = rust_authority_delimiters(tokens)?;
    let Some(function) = tokens
        .iter()
        .enumerate()
        .position(|(index, token)| token.text == "fn" && delimiter_depth[index] == 0)
    else {
        return Ok(BTreeSet::new());
    };
    let Some(parameters) = rust_function_parameter_open(tokens, &delimiter_depth, function) else {
        return Ok(BTreeSet::new());
    };
    let Some(open) = (function + 2..parameters).find(|index| tokens[*index].text == "<") else {
        return Ok(BTreeSet::new());
    };
    let base_depth = delimiter_depth[open];
    let mut angle_depth = 1usize;
    let mut close = None;
    for cursor in open + 1..parameters {
        if delimiter_depth[cursor] != base_depth {
            continue;
        }
        match tokens[cursor].text {
            "<" => angle_depth += 1,
            ">" if !tokens
                .get(cursor.wrapping_sub(1))
                .is_some_and(|token| token.text == "-") =>
            {
                angle_depth = angle_depth
                    .checked_sub(1)
                    .ok_or_else(|| "invalid generic parameter angle depth".to_string())?;
                if angle_depth == 0 {
                    close = Some(cursor);
                    break;
                }
            }
            _ => {}
        }
    }
    let Some(close) = close else {
        return Err("generic parameter list has no closing angle bracket".to_string());
    };
    let mut bindings = BTreeSet::new();
    let mut segment = open + 1;
    let mut depth = 1usize;
    for cursor in open + 1..=close {
        if delimiter_depth[cursor] != base_depth {
            continue;
        }
        match tokens[cursor].text {
            "<" => depth += 1,
            ">" if tokens
                .get(cursor.wrapping_sub(1))
                .is_some_and(|token| token.text == "-") => {}
            ">" if depth > 1 => depth -= 1,
            "," | ">" if depth == 1 => {
                let mut candidate = segment;
                while tokens.get(candidate).is_some_and(|token| token.text == "#")
                    && tokens
                        .get(candidate + 1)
                        .is_some_and(|token| token.text == "[")
                {
                    let Some(attribute_close) = pairs[candidate + 1] else {
                        return Err(
                            "generic parameter attribute has no closing delimiter".to_string()
                        );
                    };
                    candidate = attribute_close + 1;
                }
                if !tokens
                    .get(candidate)
                    .is_some_and(|token| matches!(token.text, "const" | "'"))
                    && tokens
                        .get(candidate)
                        .is_some_and(|token| canonical_symbol(token.text))
                {
                    bindings.insert(tokens[candidate].text.to_string());
                }
                segment = cursor + 1;
            }
            _ => {}
        }
    }
    Ok(bindings)
}

fn rust_function_generic_const_bindings(
    tokens: &[RustAuthorityToken<'_>],
) -> Result<BTreeSet<String>, String> {
    let (pairs, delimiter_depth) = rust_authority_delimiters(tokens)?;
    let Some(function) = tokens
        .iter()
        .enumerate()
        .position(|(index, token)| token.text == "fn" && delimiter_depth[index] == 0)
    else {
        return Ok(BTreeSet::new());
    };
    let Some(parameters) = rust_function_parameter_open(tokens, &delimiter_depth, function) else {
        return Ok(BTreeSet::new());
    };
    let Some(open) = (function + 2..parameters).find(|index| tokens[*index].text == "<") else {
        return Ok(BTreeSet::new());
    };
    let base_depth = delimiter_depth[open];
    let mut angle_depth = 1usize;
    let mut close = None;
    for cursor in open + 1..parameters {
        if delimiter_depth[cursor] != base_depth {
            continue;
        }
        match tokens[cursor].text {
            "<" => angle_depth += 1,
            ">" if !tokens
                .get(cursor.wrapping_sub(1))
                .is_some_and(|token| token.text == "-") =>
            {
                angle_depth = angle_depth
                    .checked_sub(1)
                    .ok_or_else(|| "invalid generic parameter angle depth".to_string())?;
                if angle_depth == 0 {
                    close = Some(cursor);
                    break;
                }
            }
            _ => {}
        }
    }
    let Some(close) = close else {
        return Err("generic parameter list has no closing angle bracket".to_string());
    };
    let mut bindings = BTreeSet::new();
    let mut segment = open + 1;
    let mut depth = 1usize;
    for cursor in open + 1..=close {
        if delimiter_depth[cursor] != base_depth {
            continue;
        }
        match tokens[cursor].text {
            "<" => depth += 1,
            ">" if tokens
                .get(cursor.wrapping_sub(1))
                .is_some_and(|token| token.text == "-") => {}
            ">" if depth > 1 => depth -= 1,
            "," | ">" if depth == 1 => {
                let mut candidate = segment;
                while tokens.get(candidate).is_some_and(|token| token.text == "#")
                    && tokens
                        .get(candidate + 1)
                        .is_some_and(|token| token.text == "[")
                {
                    let Some(attribute_close) = pairs[candidate + 1] else {
                        return Err(
                            "generic parameter attribute has no closing delimiter".to_string()
                        );
                    };
                    candidate = attribute_close + 1;
                }
                if tokens
                    .get(candidate)
                    .is_some_and(|token| token.text == "const")
                    && let Some(name) = tokens
                        .get(candidate + 1)
                        .map(|token| token.text)
                        .filter(|name| canonical_symbol(name))
                {
                    bindings.insert(name.to_string());
                }
                segment = cursor + 1;
            }
            _ => {}
        }
    }
    Ok(bindings)
}

fn rust_implementation_generic_bindings(
    header: &str,
) -> Result<(BTreeSet<String>, BTreeSet<String>), String> {
    let tokens = rust_authority_tokens(header)?;
    let (pairs, delimiter_depth) = rust_authority_delimiters(&tokens)?;
    let Some(implementation) = tokens.iter().enumerate().find_map(|(index, token)| {
        (token.text == "impl" && delimiter_depth[index] == 0).then_some(index)
    }) else {
        return Err("implementation header has no direct impl keyword".to_string());
    };
    let Some(open) = tokens
        .get(implementation + 1)
        .is_some_and(|token| token.text == "<")
        .then_some(implementation + 1)
    else {
        return Ok((BTreeSet::new(), BTreeSet::new()));
    };
    let base_depth = delimiter_depth[open];
    let mut angle_depth = 1usize;
    let mut close = None;
    for cursor in open + 1..tokens.len() {
        if delimiter_depth[cursor] != base_depth {
            continue;
        }
        match tokens[cursor].text {
            "<" => angle_depth += 1,
            ">" if !tokens
                .get(cursor.wrapping_sub(1))
                .is_some_and(|token| token.text == "-") =>
            {
                angle_depth = angle_depth
                    .checked_sub(1)
                    .ok_or_else(|| "invalid implementation generic angle depth".to_string())?;
                if angle_depth == 0 {
                    close = Some(cursor);
                    break;
                }
            }
            _ => {}
        }
    }
    let Some(close) = close else {
        return Err("implementation generic list has no closing angle bracket".to_string());
    };
    let mut type_bindings = BTreeSet::new();
    let mut const_bindings = BTreeSet::new();
    let mut segment = open + 1;
    let mut depth = 1usize;
    for cursor in open + 1..=close {
        if delimiter_depth[cursor] != base_depth {
            continue;
        }
        match tokens[cursor].text {
            "<" => depth += 1,
            ">" if tokens
                .get(cursor.wrapping_sub(1))
                .is_some_and(|token| token.text == "-") => {}
            ">" if depth > 1 => depth -= 1,
            "," | ">" if depth == 1 => {
                let mut candidate = segment;
                while tokens.get(candidate).is_some_and(|token| token.text == "#")
                    && tokens
                        .get(candidate + 1)
                        .is_some_and(|token| token.text == "[")
                {
                    candidate = pairs[candidate + 1].ok_or_else(|| {
                        "implementation generic attribute has no closing delimiter".to_string()
                    })? + 1;
                }
                if tokens
                    .get(candidate)
                    .is_some_and(|token| token.text == "const")
                {
                    let name = tokens
                        .get(candidate + 1)
                        .map(|token| token.text)
                        .filter(|name| canonical_symbol(name))
                        .ok_or_else(|| {
                            "implementation const generic has no canonical name".to_string()
                        })?;
                    const_bindings.insert(name.to_string());
                } else if !tokens.get(candidate).is_some_and(|token| token.text == "'")
                    && let Some(name) = tokens
                        .get(candidate)
                        .map(|token| token.text)
                        .filter(|name| canonical_symbol(name))
                {
                    type_bindings.insert(name.to_string());
                }
                segment = cursor + 1;
            }
            _ => {}
        }
    }
    Ok((type_bindings, const_bindings))
}

fn rust_candidate_is_direct_source_item(
    index: &RustSourceIndex<'_>,
    candidate: &str,
    namespace: RustNameNamespace,
) -> bool {
    match namespace {
        RustNameNamespace::Value => {
            index.functions.get(candidate).is_some_and(|fragments| {
                let [fragment] = fragments.as_slice() else {
                    return false;
                };
                rust_item_is_runtime_active_with_index(
                    index,
                    function_keyword_start(index.text, index, fragment),
                )
            }) || index.values.get(candidate).is_some_and(|declarations| {
                let [declaration] = declarations.as_slice() else {
                    return false;
                };
                rust_item_is_runtime_active_with_index(index, declaration.keyword_start)
            })
        }
        RustNameNamespace::Type => rust_candidate_is_unique_runtime_direct_type(index, candidate),
    }
}

fn rust_candidate_is_unique_runtime_direct_type(
    index: &RustSourceIndex<'_>,
    candidate: &str,
) -> bool {
    index
        .direct_type_declarations
        .get(candidate)
        .is_some_and(|declarations| {
            let [declaration] = declarations.as_slice() else {
                return false;
            };
            rust_item_is_runtime_active_with_index(index, *declaration)
        })
}

fn rust_direct_enum_variant_authority<'index, 'source>(
    index: &'index RustSourceIndex<'source>,
    candidate: &str,
) -> Result<Option<&'index RustEnumVariantAuthority<'source>>, String> {
    let Some((owner, variant)) = candidate.rsplit_once("::") else {
        return Ok(None);
    };
    let Some(authorities) = index.enum_variants.get(candidate) else {
        return Ok(None);
    };
    if !rust_candidate_is_unique_runtime_direct_type(index, owner) {
        return Err(format!(
            "enum variant {candidate:?} has a conditional or ambiguous owner declaration"
        ));
    }
    let [authority] = authorities.as_slice() else {
        return Err(format!(
            "enum variant {candidate:?} must resolve to exactly one direct declaration; found {}",
            authorities.len()
        ));
    };
    if authority.conditional {
        return Err(format!(
            "enum variant {candidate:?} is behind cfg/cfg_attr and cannot be runtime identity schema authority"
        ));
    }
    if !authority.enum_closed {
        return Err(format!(
            "enum variant {candidate:?} belongs to an enum whose full variant/discriminant authority is not closed"
        ));
    }
    let parsed = exact_direct_enum_variant_name(authority.variant_fragment);
    if parsed != Some(variant) {
        return Err(format!(
            "enum variant {candidate:?} does not retain an exact direct source declaration"
        ));
    }
    Ok(Some(authority))
}

fn rust_candidate_is_direct_enum_variant(index: &RustSourceIndex<'_>, candidate: &str) -> bool {
    rust_direct_enum_variant_authority(index, candidate)
        .ok()
        .flatten()
        .is_some()
}

fn rust_candidate_outranks_wildcard(
    index: &RustSourceIndex<'_>,
    candidate: &str,
    namespace: RustNameNamespace,
) -> bool {
    match namespace {
        RustNameNamespace::Value => {
            rust_candidate_is_direct_source_item(index, candidate, namespace)
        }
        RustNameNamespace::Type => {
            rust_candidate_is_direct_source_item(index, candidate, namespace)
        }
    }
}

fn rust_path_candidate_is_direct_source(
    index: &RustSourceIndex<'_>,
    candidate: &str,
    namespace: RustNameNamespace,
) -> bool {
    rust_candidate_is_direct_source_item(index, candidate, namespace)
        || (matches!(namespace, RustNameNamespace::Value)
            && rust_candidate_is_direct_enum_variant(index, candidate))
        || candidate.rsplit_once("::").is_some_and(|(parent, _)| {
            matches!(namespace, RustNameNamespace::Value)
                && index.trait_names.contains(parent)
                && rust_candidate_is_unique_runtime_direct_type(index, parent)
        })
}

#[allow(clippy::too_many_lines)] // Namespace classification must retain one delimiter-depth model.
fn rust_authority_type_token_indexes(
    tokens: &[RustAuthorityToken<'_>],
) -> Result<BTreeSet<usize>, String> {
    let (pairs, delimiter_depth) = rust_authority_delimiters(tokens)?;
    let leaders = rust_item_leaders(tokens, &delimiter_depth);
    let mut type_tokens = BTreeSet::new();
    if let Some(function) = tokens.iter().enumerate().position(|(index, token)| {
        token.text == "fn"
            && delimiter_depth[index] == 0
            && rust_item_prefix_is_supported(tokens, &pairs, leaders[index], index, true)
    }) && let Some(open) = rust_function_parameter_open(tokens, &delimiter_depth, function)
        && let Some(close) = pairs[open]
    {
        type_tokens.extend(function + 2..open);
        let parameter_depth = delimiter_depth[open] + 1;
        let mut segment = open + 1;
        while segment < close {
            let end = rust_parameter_segment_end(
                tokens,
                &delimiter_depth,
                segment,
                close,
                parameter_depth,
            );
            if let Some(colon) = (segment..end).find(|index| {
                tokens[*index].text == ":"
                    && delimiter_depth[*index] == parameter_depth
                    && !tokens
                        .get(index.wrapping_sub(1))
                        .is_some_and(|token| token.text == ":")
                    && !tokens
                        .get(*index + 1)
                        .is_some_and(|token| token.text == ":")
            }) {
                type_tokens.extend(colon + 1..end);
            }
            segment = end.saturating_add(1);
        }
        let signature_end = rust_function_body_open(
            tokens,
            &delimiter_depth,
            close + 1,
            delimiter_depth[function],
        )
        .unwrap_or(tokens.len());
        type_tokens.extend(close + 1..signature_end);
    }

    for declaration in tokens.iter().enumerate().filter_map(|(index, token)| {
        (matches!(token.text, "const" | "static") && delimiter_depth[index] == 0).then_some(index)
    }) {
        let Some(initializer) = (declaration + 1..tokens.len())
            .find(|index| tokens[*index].text == "=" && delimiter_depth[*index] == 0)
        else {
            continue;
        };
        if let Some(colon) = (declaration + 1..initializer)
            .find(|index| tokens[*index].text == ":" && delimiter_depth[*index] == 0)
        {
            type_tokens.extend(colon + 1..initializer);
        }
    }

    for start in tokens
        .iter()
        .enumerate()
        .filter_map(|(index, token)| (token.text == "let").then_some(index))
    {
        let depth = delimiter_depth[start];
        let Some(end) = (start + 1..tokens.len()).find(|index| {
            delimiter_depth[*index] == depth && matches!(tokens[*index].text, "=" | ";")
        }) else {
            continue;
        };
        if let Some(colon) = (start + 1..end).find(|index| {
            tokens[*index].text == ":"
                && delimiter_depth[*index] == depth
                && !tokens
                    .get(index.wrapping_sub(1))
                    .is_some_and(|token| token.text == ":")
                && !tokens
                    .get(*index + 1)
                    .is_some_and(|token| token.text == ":")
        }) {
            type_tokens.extend(colon + 1..end);
        }
    }

    for cast in tokens
        .iter()
        .enumerate()
        .filter_map(|(index, token)| (token.text == "as").then_some(index))
    {
        let mut cursor = cast + 1;
        let mut angle_depth = 0usize;
        while cursor < tokens.len()
            && (canonical_symbol(tokens[cursor].text)
                || matches!(tokens[cursor].text, ":" | "<" | ">" | "[" | "]" | "(" | ")"))
        {
            if tokens[cursor].text == ">" && angle_depth == 0 {
                // In `<Self as Trait>::member`, this `as` belongs to a UFCS
                // qualifier, not a cast whose type extends through `member`.
                // The same boundary prevents a comparison following a cast
                // from consuming its RHS as Type syntax.
                break;
            }
            type_tokens.insert(cursor);
            match tokens[cursor].text {
                "<" => angle_depth += 1,
                ">" => angle_depth = angle_depth.saturating_sub(1),
                _ => {}
            }
            cursor += 1;
        }
    }
    let angle_tokens = rust_turbofish_angle_tokens(tokens, &delimiter_depth, 0, tokens.len());
    let mut open = None;
    let mut depth = 0usize;
    for index in 0..tokens.len() {
        if !angle_tokens.contains(&index) {
            continue;
        }
        match tokens[index].text {
            "<" => {
                if depth == 0 {
                    open = Some(index);
                }
                depth += 1;
            }
            ">" => {
                depth = depth.saturating_sub(1);
                if depth == 0
                    && let Some(start) = open.take()
                {
                    type_tokens.extend(start..=index);
                }
            }
            _ => {}
        }
    }
    Ok(type_tokens)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RustEmbeddedSyntax {
    DefiniteConst,
    DefiniteType,
    GenericArgument,
}

fn extend_rust_generic_argument_intervals(
    intervals: &mut Vec<(usize, usize, RustEmbeddedSyntax)>,
    tokens: &[RustAuthorityToken<'_>],
    delimiter_depth: &[usize],
    open: usize,
    close: usize,
) {
    intervals.push((open + 1, close, RustEmbeddedSyntax::GenericArgument));
    let base_depth = delimiter_depth[open];
    let mut angle_depth = 1usize;
    let mut segment = open + 1;
    let mut associated_type_binding = false;
    for cursor in open + 1..=close {
        if delimiter_depth[cursor] != base_depth {
            continue;
        }
        match tokens[cursor].text {
            "<" => angle_depth += 1,
            ">" if angle_depth > 1
                && !tokens
                    .get(cursor.wrapping_sub(1))
                    .is_some_and(|token| token.text == "-") =>
            {
                angle_depth -= 1;
            }
            "," if angle_depth == 1 => {
                if associated_type_binding && segment < cursor {
                    // `Trait<Item = Ty>` and `Trait<Item: Bound>` are
                    // associated-type constraints. Both the label and RHS are
                    // Type namespace, even if same-spelled values exist.
                    intervals.push((segment, cursor, RustEmbeddedSyntax::DefiniteType));
                }
                segment = cursor + 1;
                associated_type_binding = false;
            }
            ">" if angle_depth == 1
                && !tokens
                    .get(cursor.wrapping_sub(1))
                    .is_some_and(|token| token.text == "-") =>
            {
                if associated_type_binding && segment < cursor {
                    intervals.push((segment, cursor, RustEmbeddedSyntax::DefiniteType));
                }
            }
            "=" if angle_depth == 1 => associated_type_binding = true,
            ":" if angle_depth == 1
                && !tokens
                    .get(cursor.wrapping_sub(1))
                    .is_some_and(|token| token.text == ":")
                && !tokens
                    .get(cursor + 1)
                    .is_some_and(|token| token.text == ":") =>
            {
                associated_type_binding = true;
            }
            _ => {}
        }
    }
}

#[allow(clippy::too_many_lines)] // Array, const-block, and generic intervals share one precedence model.
fn rust_embedded_syntax_by_token(
    fragment: &str,
    tokens: &[RustAuthorityToken<'_>],
    type_token_indexes: &BTreeSet<usize>,
) -> Result<BTreeMap<usize, RustEmbeddedSyntax>, String> {
    let (pairs, delimiter_depth) = rust_authority_delimiters(tokens)?;
    let mut intervals = Vec::<(usize, usize, RustEmbeddedSyntax)>::new();
    let opaque = rust_fragment_macro_token_scopes(fragment);

    for open in 0..tokens.len() {
        if !type_token_indexes.contains(&open) {
            continue;
        }
        let Some(close) = pairs[open] else {
            continue;
        };
        match tokens[open].text {
            "[" => {
                let item_depth = delimiter_depth[open] + 1;
                if let Some(separator) = (open + 1..close).find(|position| {
                    tokens[*position].text == ";" && delimiter_depth[*position] == item_depth
                }) {
                    intervals.push((separator + 1, close, RustEmbeddedSyntax::DefiniteConst));
                }
            }
            "{" => intervals.push((open + 1, close, RustEmbeddedSyntax::DefiniteConst)),
            _ => {}
        }
    }

    for open in 0..tokens.len() {
        let turbofish = open >= 2 && tokens[open - 2].text == ":" && tokens[open - 1].text == ":";
        let qualified_self = tokens
            .get(open + 1)
            .is_some_and(|token| token.text == "Self")
            && tokens.get(open + 2).is_some_and(|token| token.text == "as");
        if tokens[open].text != "<"
            || (!turbofish && !qualified_self)
            || !type_token_indexes.contains(&open)
        {
            continue;
        }
        let base_depth = delimiter_depth[open];
        let mut angle_depth = 1usize;
        for close in open + 1..tokens.len() {
            if delimiter_depth[close] != base_depth {
                continue;
            }
            match tokens[close].text {
                "<" => angle_depth += 1,
                ">" if !tokens
                    .get(close.wrapping_sub(1))
                    .is_some_and(|token| token.text == "-") =>
                {
                    angle_depth = angle_depth
                        .checked_sub(1)
                        .ok_or_else(|| "invalid generic argument angle depth".to_string())?;
                    if angle_depth == 0 {
                        extend_rust_generic_argument_intervals(
                            &mut intervals,
                            tokens,
                            &delimiter_depth,
                            open,
                            close,
                        );
                        break;
                    }
                }
                _ => {}
            }
        }
    }

    // A default on a const generic parameter is unambiguously a value
    // expression even though the surrounding generic header is type syntax.
    let mut function_generic_declaration_open = None;
    if let Some(function) = tokens.iter().enumerate().find_map(|(index, token)| {
        (token.text == "fn" && delimiter_depth[index] == 0).then_some(index)
    }) && let Some(parameters) = rust_function_parameter_open(tokens, &delimiter_depth, function)
        && let Some(open) = (function + 2..parameters).find(|index| tokens[*index].text == "<")
    {
        function_generic_declaration_open = Some(open);
        let base_depth = delimiter_depth[open];
        let mut angle_depth = 1usize;
        let mut close = None;
        for cursor in open + 1..parameters {
            if delimiter_depth[cursor] != base_depth {
                continue;
            }
            match tokens[cursor].text {
                "<" => angle_depth += 1,
                ">" if !tokens
                    .get(cursor.wrapping_sub(1))
                    .is_some_and(|token| token.text == "-") =>
                {
                    angle_depth = angle_depth
                        .checked_sub(1)
                        .ok_or_else(|| "invalid generic parameter angle depth".to_string())?;
                    if angle_depth == 0 {
                        close = Some(cursor);
                        break;
                    }
                }
                _ => {}
            }
        }
        if let Some(close) = close {
            let mut segment = open + 1;
            let mut depth = 1usize;
            for cursor in open + 1..=close {
                if delimiter_depth[cursor] != base_depth {
                    continue;
                }
                match tokens[cursor].text {
                    "<" => depth += 1,
                    ">" if tokens
                        .get(cursor.wrapping_sub(1))
                        .is_some_and(|token| token.text == "-") => {}
                    ">" if depth > 1 => depth -= 1,
                    "," | ">" if depth == 1 => {
                        let mut declaration = segment;
                        while tokens
                            .get(declaration)
                            .is_some_and(|token| token.text == "#")
                            && tokens
                                .get(declaration + 1)
                                .is_some_and(|token| token.text == "[")
                        {
                            declaration = pairs[declaration + 1].ok_or_else(|| {
                                "generic parameter attribute has no closing delimiter".to_string()
                            })? + 1;
                        }
                        if tokens
                            .get(declaration)
                            .is_some_and(|token| token.text == "const")
                            && let Some(equal) = (declaration + 1..cursor).find(|position| {
                                tokens[*position].text == "="
                                    && delimiter_depth[*position] == base_depth
                            })
                        {
                            intervals.push((equal + 1, cursor, RustEmbeddedSyntax::DefiniteConst));
                        }
                        segment = cursor + 1;
                    }
                    _ => {}
                }
            }
        }
    }

    // Unlike expression turbofish syntax, type applications ordinarily use a
    // bare `Carrier<ARG>` spelling. Their argument list is still a mixed
    // Type/Value namespace: a const generic argument must join the authority
    // closure, while an ordinary type argument must not bind a same-spelled
    // value. The function's own generic declaration opener is not an
    // application; nested applications in its bounds remain eligible.
    for open in 1..tokens.len() {
        let turbofish = open >= 2 && tokens[open - 2].text == ":" && tokens[open - 1].text == ":";
        let qualified_self = tokens
            .get(open + 1)
            .is_some_and(|token| token.text == "Self")
            && tokens.get(open + 2).is_some_and(|token| token.text == "as");
        let previous_is_type_head = canonical_symbol(tokens[open - 1].text)
            || matches!(tokens[open - 1].text, ">" | "]" | ")");
        if tokens[open].text != "<"
            || !type_token_indexes.contains(&open)
            || function_generic_declaration_open == Some(open)
            || turbofish
            || qualified_self
            || !previous_is_type_head
            || tokens[open - 1].text == "for"
            || byte_is_in_scopes(tokens[open].start, &opaque)
            || intervals.iter().any(|(start, end, kind)| {
                matches!(kind, RustEmbeddedSyntax::DefiniteConst) && *start <= open && open < *end
            })
        {
            continue;
        }
        let base_depth = delimiter_depth[open];
        let mut angle_depth = 1usize;
        let mut matched = false;
        for close in open + 1..tokens.len() {
            if delimiter_depth[close] != base_depth {
                continue;
            }
            match tokens[close].text {
                "<" => angle_depth += 1,
                ">" if !tokens
                    .get(close.wrapping_sub(1))
                    .is_some_and(|token| token.text == "-") =>
                {
                    angle_depth = angle_depth
                        .checked_sub(1)
                        .ok_or_else(|| "invalid type-application angle depth".to_string())?;
                    if angle_depth == 0 {
                        extend_rust_generic_argument_intervals(
                            &mut intervals,
                            tokens,
                            &delimiter_depth,
                            open,
                            close,
                        );
                        matched = true;
                        break;
                    }
                }
                _ => {}
            }
        }
        if !matched {
            return Err("type application has no closing angle bracket".to_string());
        }
    }

    let mut syntax = BTreeMap::new();
    for token_index in 0..tokens.len() {
        if byte_is_in_scopes(tokens[token_index].start, &opaque) {
            continue;
        }
        let selected = intervals
            .iter()
            .filter(|(start, end, _)| *start <= token_index && token_index < *end)
            .min_by_key(|(start, end, kind)| {
                (
                    end - start,
                    usize::from(matches!(kind, RustEmbeddedSyntax::GenericArgument)),
                )
            })
            .map(|(_, _, kind)| *kind);
        if let Some(selected) = selected {
            syntax.insert(token_index, selected);
        }
    }
    Ok(syntax)
}

/// Find direct source constants embedded in syntactically value-bearing parts
/// of Rust type syntax. Ordinary nominal type occurrences remain Type
/// namespace even when a same-spelled const or static exists.
fn rust_authority_embedded_value_token_indexes(
    fragment: &str,
    module: &str,
    owner_scope: Option<&str>,
    index: &RustSourceIndex<'_>,
) -> Result<BTreeSet<usize>, String> {
    let tokens = rust_authority_tokens(fragment)?;
    let type_token_indexes = rust_authority_type_token_indexes(&tokens)?;
    let embedded_syntax = rust_embedded_syntax_by_token(fragment, &tokens, &type_token_indexes)?;
    let mut generic_const_bindings = rust_function_generic_const_bindings(&tokens)?;
    let mut generic_type_bindings = rust_function_generic_type_bindings(&tokens)?;
    let fragment_start = fragment.as_ptr() as usize - index.text.as_ptr() as usize;
    if let Some(implementation) = rust_implementation_scope_at(index, fragment_start) {
        if !implementation.generic_bindings_valid {
            return Err(
                "implementation generic bindings cannot be resolved for embedded const authority"
                    .to_string(),
            );
        }
        generic_const_bindings.extend(implementation.generic_const_bindings.iter().cloned());
        generic_type_bindings.extend(implementation.generic_type_bindings.iter().cloned());
    }
    let mut value_tokens = BTreeSet::new();
    for (token_index, syntax) in embedded_syntax {
        let token = &tokens[token_index];
        if !canonical_symbol(token.text)
            || rust_language_identifier(token.text)
            || generic_const_bindings.contains(token.text)
        {
            continue;
        }
        let previous = token_index
            .checked_sub(1)
            .and_then(|position| tokens.get(position));
        let next = tokens.get(token_index + 1);
        if previous.is_some_and(|token| matches!(token.text, "." | ":"))
            || next.is_some_and(|token| token.text == ":")
            || previous.is_some_and(|token| token.text == "'")
            || next.is_some_and(|token| token.text == "'")
            || previous.is_some_and(|token| {
                matches!(
                    token.text,
                    "fn" | "const"
                        | "static"
                        | "struct"
                        | "enum"
                        | "union"
                        | "type"
                        | "trait"
                        | "mod"
                )
            })
            || next.is_some_and(|token| token.text == "!")
        {
            continue;
        }
        let candidates = rust_lexical_reference_candidates(module, owner_scope, token.text)?;
        let has_value = candidates
            .iter()
            .any(|candidate| index.values.contains_key(candidate));
        if !has_value {
            continue;
        }
        let has_type = generic_type_bindings.contains(token.text)
            || candidates
                .iter()
                .any(|candidate| rust_candidate_is_unique_runtime_direct_type(index, candidate));
        if syntax == RustEmbeddedSyntax::DefiniteType {
            continue;
        }
        if syntax == RustEmbeddedSyntax::GenericArgument && has_type {
            return Err(format!(
                "generic argument {:?} resolves in both Type and Value namespaces; unbraced const-generic authority is ambiguous",
                token.text
            ));
        }
        if syntax == RustEmbeddedSyntax::DefiniteConst || !has_type {
            value_tokens.insert(token_index);
        }
    }
    Ok(value_tokens)
}

fn rust_authority_embedded_value_dependency_identifiers(
    fragment: &str,
    module: &str,
    owner_scope: Option<&str>,
    index: &RustSourceIndex<'_>,
) -> Result<BTreeSet<String>, String> {
    let tokens = rust_authority_tokens(fragment)?;
    Ok(
        rust_authority_embedded_value_token_indexes(fragment, module, owner_scope, index)?
            .into_iter()
            .map(|token_index| tokens[token_index].text.to_string())
            .collect(),
    )
}

fn rust_path_occurrence_namespaces(
    fragment: &str,
    tokens: &[RustAuthorityToken<'_>],
    type_token_indexes: &BTreeSet<usize>,
    module: &str,
    owner_scope: Option<&str>,
    index: &RustSourceIndex<'_>,
    path: &str,
) -> Result<BTreeSet<RustNameNamespace>, String> {
    let embedded_syntax = rust_embedded_syntax_by_token(fragment, tokens, type_token_indexes)?;
    let mut namespaces = BTreeSet::new();
    for start in 0..tokens.len() {
        if !canonical_symbol(tokens[start].text)
            || (start >= 2 && tokens[start - 2].text == ":" && tokens[start - 1].text == ":")
        {
            continue;
        }
        let mut parts = vec![tokens[start].text];
        let mut cursor = start;
        while cursor + 3 < tokens.len()
            && tokens[cursor + 1].text == ":"
            && tokens[cursor + 2].text == ":"
            && canonical_symbol(tokens[cursor + 3].text)
        {
            parts.push(tokens[cursor + 3].text);
            cursor += 3;
        }
        if parts.len() < 2 || parts.join("::") != path {
            continue;
        }
        let namespace = match embedded_syntax.get(&start) {
            Some(RustEmbeddedSyntax::DefiniteConst) => RustNameNamespace::Value,
            Some(RustEmbeddedSyntax::DefiniteType) => RustNameNamespace::Type,
            Some(RustEmbeddedSyntax::GenericArgument) => {
                let candidates = rust_lexical_reference_candidates(module, owner_scope, path)?;
                let has_value = candidates
                    .iter()
                    .any(|candidate| index.values.contains_key(candidate));
                let has_type = candidates.iter().any(|candidate| {
                    rust_candidate_is_unique_runtime_direct_type(index, candidate)
                });
                if has_value && has_type {
                    return Err(format!(
                        "generic argument path {path:?} resolves in both Type and Value namespaces; unbraced const-generic authority is ambiguous"
                    ));
                }
                if has_value {
                    RustNameNamespace::Value
                } else {
                    RustNameNamespace::Type
                }
            }
            None if type_token_indexes.contains(&start) => RustNameNamespace::Type,
            None => RustNameNamespace::Value,
        };
        namespaces.insert(namespace);
    }
    Ok(namespaces)
}

fn rust_shadowed_primitive_type_names(
    tokens: &[RustAuthorityToken<'_>],
    module: &str,
    owner_scope: Option<&str>,
    index: &RustSourceIndex<'_>,
) -> Result<BTreeSet<String>, String> {
    const PRIMITIVES: &[&str] = &[
        "bool", "char", "str", "i8", "i16", "i32", "i64", "i128", "isize", "u8", "u16", "u32",
        "u64", "u128", "usize", "f32", "f64",
    ];
    let mut shadowed = BTreeSet::new();
    // An item macro can legally emit a same-named nominal item (including a
    // lint-allowed `struct u64`). Bind direct local macro definitions tightly;
    // unknown or nested generators conservatively poison every primitive.
    shadowed.extend(rust_visible_generated_primitive_type_names(index, module));
    for primitive in PRIMITIVES {
        let candidates = rust_lexical_reference_candidates(module, owner_scope, primitive)?;
        if candidates.iter().any(|candidate| {
            rust_import_binding_for_candidate(index, candidate).is_some()
                || rust_candidate_is_unique_runtime_direct_type(index, candidate)
        }) {
            shadowed.insert((*primitive).to_string());
        }
    }

    for binding in rust_function_generic_type_bindings(tokens)? {
        if rust_primitive_type_name(&binding) {
            shadowed.insert(binding);
        }
    }
    Ok(shadowed)
}

#[allow(clippy::too_many_lines)] // This is the single fail-closed authority-admission chokepoint.
fn reject_imported_function_dependencies(
    fragment: &str,
    module: &str,
    owner_scope: Option<&str>,
    index: &RustSourceIndex<'_>,
    authority: &str,
    declared_type_authorities: &BTreeSet<String>,
) -> Result<(), String> {
    let tokens = rust_authority_tokens(fragment)?;
    let opaque_tokens = rust_authority_opaque_token_indexes(index, fragment)?;
    let semantic_fragment = rust_authority_semantic_fragment(index, fragment)?;
    let semantic_tokens = rust_authority_tokens(&semantic_fragment)?;
    let semantic_type_token_indexes = rust_authority_type_token_indexes(&semantic_tokens)?;
    let lexical_bindings = rust_authority_lexical_bindings(fragment)?;
    let generated_item_macros = rust_visible_generated_item_macros(index, module);
    if tokens
        .iter()
        .enumerate()
        .any(|(index, token)| token.text == "use" && !opaque_tokens.contains(&index))
    {
        return Err(format!(
            "{authority} contains a function-local use item; imported helper authority must be declared explicitly"
        ));
    }
    let shadowed_primitive_names =
        rust_shadowed_primitive_type_names(&tokens, module, owner_scope, index)?;
    let primitive_bindings =
        rust_explicit_primitive_parameter_receivers(fragment, &tokens, &shadowed_primitive_names)?;
    let mut type_token_indexes = rust_authority_type_token_indexes(&tokens)?;
    type_token_indexes.extend(rust_local_macro_type_argument_token_indexes(
        index, fragment,
    )?);
    let embedded_value_token_indexes =
        rust_authority_embedded_value_token_indexes(fragment, module, owner_scope, index)?;
    let mut generic_type_bindings = rust_function_generic_type_bindings(&tokens)?;
    let mut generic_const_bindings = rust_function_generic_const_bindings(&tokens)?;
    let fragment_start = fragment.as_ptr() as usize - index.text.as_ptr() as usize;
    if let Some(implementation) = rust_implementation_scope_at(index, fragment_start) {
        if !implementation.generic_bindings_valid {
            return Err(format!(
                "{authority} has an implementation header whose generic bindings cannot be resolved canonically"
            ));
        }
        generic_type_bindings.extend(implementation.generic_type_bindings.iter().cloned());
        generic_const_bindings.extend(implementation.generic_const_bindings.iter().cloned());
    }
    for (token_index, token) in tokens.iter().enumerate() {
        if opaque_tokens.contains(&token_index) {
            continue;
        }
        if type_token_indexes.contains(&token_index)
            && !embedded_value_token_indexes.contains(&token_index)
            && rust_primitive_type_name(token.text)
            && shadowed_primitive_names.contains(token.text)
        {
            return Err(format!(
                "{authority} uses shadowable primitive spelling {:?} in type position; imported or generic nominal authority must be declared explicitly",
                token.text
            ));
        }
        if type_token_indexes.contains(&token_index)
            && !embedded_value_token_indexes.contains(&token_index)
            && generic_type_bindings.contains(token.text)
        {
            continue;
        }
        if generic_const_bindings.contains(token.text) {
            continue;
        }
        if declared_type_authorities.contains(token.text) {
            continue;
        }
        if !canonical_symbol(token.text) || rust_language_identifier(token.text) {
            continue;
        }
        if lexical_bindings.contains(token.text) && !type_token_indexes.contains(&token_index) {
            continue;
        }
        let previous = token_index
            .checked_sub(1)
            .and_then(|index| tokens.get(index));
        let next = tokens.get(token_index + 1);
        let is_function_declaration_name = previous.is_some_and(|token| token.text == "fn");
        let follows_path_separator = previous.is_some_and(|token| token.text == ":")
            && token_index >= 2
            && tokens[token_index - 2].text == ":";
        if previous.is_some_and(|token| token.text == ".")
            || follows_path_separator
            || is_function_declaration_name
            || next.is_some_and(|token| matches!(token.text, ":" | "!"))
        {
            continue;
        }
        let namespace = if embedded_value_token_indexes.contains(&token_index) {
            RustNameNamespace::Value
        } else if type_token_indexes.contains(&token_index) {
            RustNameNamespace::Type
        } else {
            RustNameNamespace::Value
        };
        let candidates = rust_lexical_reference_candidates(module, owner_scope, token.text)?;
        if matches!(namespace, RustNameNamespace::Type)
            && let Some(candidate) = candidates
                .iter()
                .find(|candidate| index.direct_type_declarations.contains_key(*candidate))
            && !rust_candidate_is_unique_runtime_direct_type(index, candidate)
        {
            return Err(format!(
                "{authority} references type dependency {:?} whose direct source declaration is conditional or ambiguous",
                token.text
            ));
        }
        if !generated_item_macros.is_empty()
            && matches!(namespace, RustNameNamespace::Type)
            && rust_visible_generated_names_can_cover(index, module, token.text)
            && !candidates.iter().any(|candidate| {
                rust_candidate_is_direct_source_item(index, candidate, RustNameNamespace::Type)
            })
        {
            return Err(format!(
                "{authority} has unresolved type dependency {:?} in a module containing visible item-position macro invocation(s) {generated_item_macros:?}; generated item authority is unsupported",
                token.text
            ));
        }
        for candidate in candidates {
            if let Some(binding) = rust_import_binding_for_candidate(index, &candidate)
                && (binding.kind == RustImportBindingKind::Exact
                    || !rust_candidate_outranks_wildcard(index, &candidate, namespace))
            {
                return Err(format!(
                    "{authority} references imported identifier {:?} through binding {:?}; imported helper authority and imported type/trait/operator authority must be declared explicitly",
                    token.text, binding.name
                ));
            }
        }
    }
    let call_references = rust_authority_call_references(&semantic_fragment)?;
    let macro_invocation_paths = rust_authority_macro_invocation_paths(&semantic_fragment)?;
    for path in rust_authority_function_paths(&semantic_fragment)? {
        if macro_invocation_paths.contains(&path) {
            continue;
        }
        if path
            .split("::")
            .next()
            .is_some_and(|root| declared_type_authorities.contains(root))
        {
            continue;
        }
        let namespaces = rust_path_occurrence_namespaces(
            &semantic_fragment,
            &semantic_tokens,
            &semantic_type_token_indexes,
            module,
            owner_scope,
            index,
            &path,
        )?;
        let mut direct_source_item = false;
        for namespace in namespaces {
            for candidate in rust_lexical_reference_candidates(module, owner_scope, &path)? {
                direct_source_item |=
                    rust_path_candidate_is_direct_source(index, &candidate, namespace);
                if let Some(binding) = rust_import_binding_for_candidate(index, &candidate)
                    && (binding.kind == RustImportBindingKind::Exact
                        || !rust_candidate_outranks_wildcard(index, &candidate, namespace))
                {
                    return Err(format!(
                        "{authority} references imported path {path:?} through binding {:?}; imported helper authority and imported type/trait/operator authority must be declared explicitly",
                        binding.name
                    ));
                }
            }
        }
        let deferred_self_dependency = owner_scope.is_some() && path.starts_with("Self::");
        if !direct_source_item && !deferred_self_dependency {
            return Err(format!(
                "{authority} references qualified path {path:?} whose root is not direct source authority; extern-prelude authority must be declared explicitly"
            ));
        }
    }
    if rust_fragment_has_unproven_comparison(&semantic_tokens, &primitive_bindings)? {
        return Err(format!(
            "{authority} uses an overloadable comparison whose operands are not both syntactically proven builtin scalars; imported type/trait/operator authority must be declared explicitly"
        ));
    }
    if let Some(method) = rust_fragment_unresolved_receiver_method_call(
        &semantic_tokens,
        &primitive_bindings,
        declared_type_authorities,
    ) {
        return Err(format!(
            "{authority} uses method-call syntax on a receiver whose source type cannot be inferred (`.{method}`); declare the helper as explicit authority"
        ));
    }
    let source_macro_rules = &index.source_macro_rules;
    let fragment_start = fragment.as_ptr() as usize - index.text.as_ptr() as usize;
    let textual_generator_hazards =
        rust_preceding_textual_macro_generator_paths(index, module, fragment_start);
    for path in macro_invocation_paths {
        if path.split("::").next().is_some_and(|root| {
            matches!(
                root,
                "include"
                    | "include_str"
                    | "include_bytes"
                    | "env"
                    | "option_env"
                    | "cfg"
                    | "file"
                    | "line"
                    | "column"
                    | "module_path"
            )
        }) {
            return Err(format!(
                "{authority} invokes external-input macro {path:?}; included files and environment values must be declared as explicit authority"
            ));
        }
        if path.contains("::") {
            return Err(format!(
                "{authority} invokes qualified macro {path:?}; imported helper authority must be declared explicitly"
            ));
        }
        if !textual_generator_hazards.is_empty() {
            return Err(format!(
                "{authority} invokes bare macro {path:?} after ancestor/current-module item macro generator hazard(s) {textual_generator_hazards:?}; textual macro resolution is not exact source authority"
            ));
        }
        let candidates = rust_lexical_reference_candidates(module, owner_scope, &path)?;
        for candidate in candidates {
            if let Some(binding) = rust_import_binding_for_candidate(index, &candidate) {
                return Err(format!(
                    "{authority} invokes macro {path:?} through imported binding {:?}; imported helper authority must be declared explicitly",
                    binding.name
                ));
            }
        }
        if !source_macro_rules.contains(&path) && !rust_toolchain_authority_macro(&path) {
            return Err(format!(
                "{authority} invokes unresolved bare macro {path:?}; identity authority requires an exact source macro_rules definition or an explicitly toolchain-bound standard macro"
            ));
        }
    }
    for call in call_references {
        let candidates = rust_lexical_reference_candidates(module, owner_scope, &call)?;
        for candidate in candidates {
            let local_function = index
                .functions
                .get(&candidate)
                .is_some_and(|fragments| fragments.len() == 1);
            if let Some(binding) = rust_import_binding_for_candidate(index, &candidate)
                && (binding.kind == RustImportBindingKind::Exact || !local_function)
            {
                return Err(format!(
                    "{authority} calls {call:?} through imported binding {:?}; imported helper authority must be declared explicitly",
                    binding.name
                ));
            }
        }
    }
    Ok(())
}

fn exact_root_macro_rules_fragment_with_lexical<'a>(
    text: &'a str,
    symbol: &str,
    lexical: &RustSourceLexicalIndex<'a>,
    definition_items: &[usize],
    inner_attributes: Vec<&'a str>,
) -> Result<(&'a str, Vec<&'a str>), String> {
    if !rust_macro_identifier_tail(symbol) || symbol.contains("::") {
        return Err(format!(
            "macro authority symbol {symbol:?} is not a bare Rust macro identifier"
        ));
    }
    let tokens = &lexical.tokens;
    let pairs = &lexical.pairs;
    let outer_depth = &lexical.outer_depth;
    let mut definitions = Vec::<(usize, &'a str)>::new();
    for item in definition_items.iter().copied() {
        let open = item + 3;
        let Some(close) = pairs[open] else {
            return Err(format!(
                "external macro authority {symbol:?} has an unbalanced definition at byte {}",
                tokens[item].start
            ));
        };
        let mut end = tokens[close].end;
        if matches!(tokens[open].text, "(" | "[") {
            let Some(terminator) = tokens.get(close + 1) else {
                return Err(format!(
                    "external macro authority {symbol:?} uses a parenthesized or bracketed definition without its required trailing semicolon"
                ));
            };
            if terminator.text != ";" || outer_depth[close + 1] != outer_depth[item] {
                return Err(format!(
                    "external macro authority {symbol:?} uses a parenthesized or bracketed definition without a trailing semicolon at the definition depth"
                ));
            }
            end = terminator.end;
        } else if tokens
            .get(close + 1)
            .is_some_and(|token| token.text == ";" && outer_depth[close + 1] == outer_depth[item])
        {
            end = tokens[close + 1].end;
        }
        definitions.push((item, &text[tokens[item].start..end]));
    }
    let [(item, fragment)] = definitions.as_slice() else {
        return Err(format!(
            "external macro authority {symbol:?} must have exactly one source definition; found {}",
            definitions.len()
        ));
    };
    if outer_depth[*item] != 0 {
        return Err(format!(
            "external macro authority {symbol:?} must be a unique lexical-root macro_rules definition"
        ));
    }
    require_unattributed_root_item_prefix(
        tokens,
        pairs,
        outer_depth,
        *item,
        &format!("external macro authority {symbol:?}"),
    )?;
    let attributes = attached_rust_attributes(text, tokens[*item].start);
    if !attributes.is_empty() {
        return Err(format!(
            "external macro authority {symbol:?} must be unconditional and attribute-free; found {attributes:?}"
        ));
    }
    Ok((*fragment, inner_attributes))
}

fn exact_root_macro_rules_fragment_with_index<'a>(
    index: &RustSourceIndex<'a>,
    symbol: &str,
) -> Result<(&'a str, Vec<&'a str>), String> {
    match index.root_macro_rules.get(symbol) {
        Some(Ok(definition)) => Ok((definition.fragment, definition.inner_attributes.clone())),
        Some(Err(detail)) => Err(detail.clone()),
        None => Err(format!(
            "external macro authority {symbol:?} must have exactly one source definition; found 0"
        )),
    }
}

fn exact_root_macro_invocation_fragments<'a>(
    text: &'a str,
    symbol: &str,
    definition: &str,
) -> Result<Vec<&'a str>, String> {
    let tokens = rust_authority_tokens(text)?;
    let (pairs, outer_depth) = rust_authority_delimiters(&tokens)?;
    let definition_end = definition.as_ptr() as usize - text.as_ptr() as usize + definition.len();
    let mut invocations = Vec::new();
    for index in 0..tokens.len().saturating_sub(2) {
        if tokens[index].text != symbol
            || tokens[index + 1].text != "!"
            || !matches!(tokens[index + 2].text, "(" | "[" | "{")
        {
            continue;
        }
        let open = index + 2;
        let Some(close) = pairs[open] else {
            return Err(format!(
                "external macro authority {symbol:?} has an unbalanced invocation at byte {}",
                tokens[index].start
            ));
        };
        if tokens[index].start < definition_end {
            return Err(format!(
                "external macro authority {symbol:?} has an invocation before its local definition at byte {}; lexical linkage is ambiguous",
                tokens[index].start
            ));
        }
        if index >= 2
            && tokens[index - 2].text == ":"
            && tokens[index - 1].text == ":"
            && tokens[index - 2].end == tokens[index - 1].start
        {
            return Err(format!(
                "external macro authority {symbol:?} has a qualified invocation at byte {}; bare authority cannot prove that path resolves to the local definition",
                tokens[index].start
            ));
        }
        if outer_depth[index] != 0 || outer_depth[open] != 0 {
            return Err(format!(
                "external macro authority {symbol:?} has a non-root invocation at byte {}; all bound invocations must remain lexical-root items",
                tokens[index].start
            ));
        }
        let attributes = attached_rust_attributes(text, tokens[index].start);
        if !attributes.is_empty() {
            return Err(format!(
                "external macro authority {symbol:?} has an attributed or cfg-dependent invocation at byte {}: {attributes:?}",
                tokens[index].start
            ));
        }
        require_unattributed_root_item_prefix(
            &tokens,
            &pairs,
            &outer_depth,
            index,
            &format!(
                "external macro authority {symbol:?} invocation at byte {}",
                tokens[index].start
            ),
        )
        .map_err(|detail| {
            format!(
                "external macro authority {symbol:?} has a root expression-position or attributed invocation: {detail}"
            )
        })?;
        let mut invocation_end = tokens[close].end;
        if matches!(tokens[open].text, "(" | "[") {
            let Some(terminator) = tokens.get(close + 1) else {
                return Err(format!(
                    "external macro authority {symbol:?} has an unterminated item invocation at byte {}; parenthesized and bracketed item macros require a trailing semicolon",
                    tokens[index].start
                ));
            };
            if terminator.text != ";" || outer_depth[close + 1] != 0 {
                return Err(format!(
                    "external macro authority {symbol:?} has a non-item invocation at byte {}; parenthesized and bracketed item macros require a trailing root semicolon",
                    tokens[index].start
                ));
            }
            invocation_end = terminator.end;
        } else if tokens.get(close + 1).is_some_and(|token| token.text == ";") {
            invocation_end = tokens[close + 1].end;
        }
        invocations.push(&text[tokens[index].start..invocation_end]);
    }
    if invocations.is_empty() {
        return Err(format!(
            "external macro authority {symbol:?} must have at least one unconditional lexical-root invocation"
        ));
    }
    Ok(invocations)
}

/// Prove that at least one standalone item invocation in the analyzed module
/// is lexically bound to an exact local `macro_rules!` definition.
///
/// Unlike [`exact_root_macro_invocation_fragments`], this check deliberately
/// ignores expression- and type-position invocations of the same macro, plus
/// item invocations in other modules. Those invocations cannot emit items into
/// this exact namespace. Standalone module-item invocations retain strict
/// ordering, qualification, attribute, and terminator checks so a later local
/// definition cannot launder an earlier imported item macro.
fn validate_local_item_macro_linkage(
    source: &RustSourceIndex<'_>,
    module: &str,
    symbol: &str,
    definition: &str,
) -> Result<(), String> {
    let text = source.text;
    let lexical = source.lexical.as_ref().map_err(Clone::clone)?;
    let tokens = &lexical.tokens;
    let pairs = &lexical.pairs;
    let outer_depth = &lexical.outer_depth;
    let leaders = &lexical.item_leaders;
    let definition_end = definition.as_ptr() as usize - text.as_ptr() as usize + definition.len();
    let mut item_invocations = 0usize;
    for index in 0..tokens.len().saturating_sub(2) {
        if tokens[index].text != symbol
            || tokens[index + 1].text != "!"
            || !matches!(tokens[index + 2].text, "(" | "[" | "{")
        {
            continue;
        }
        let invocation_module = rust_module_path(&source.module_scopes, tokens[index].start);
        let module_depth = source
            .module_scopes
            .iter()
            .filter(|scope| {
                !scope.name.is_empty()
                    && scope.start <= tokens[index].start
                    && tokens[index].start < scope.end
            })
            .count();
        if invocation_module != module
            || outer_depth[index] != module_depth
            || !rust_item_prefix_is_supported(&tokens, &pairs, leaders[index], index, false)
        {
            // Expression/type invocations and invocations in other modules do
            // not populate this exact module's item namespace.
            continue;
        }
        let open = index + 2;
        let Some(close) = pairs[open] else {
            return Err(format!(
                "generated-item macro {symbol:?} has an unbalanced root invocation at byte {}",
                tokens[index].start
            ));
        };
        let attributes = attached_rust_attributes(text, tokens[index].start);
        if !attributes.is_empty() {
            return Err(format!(
                "generated-item macro {symbol:?} has an attributed or cfg-dependent root invocation at byte {}: {attributes:?}",
                tokens[index].start
            ));
        }
        if tokens[index].start < definition_end {
            return Err(format!(
                "generated-item macro {symbol:?} has an item invocation before its local definition at byte {}; lexical linkage is ambiguous",
                tokens[index].start
            ));
        }
        if index >= 2
            && tokens[index - 2].text == ":"
            && tokens[index - 1].text == ":"
            && tokens[index - 2].end == tokens[index - 1].start
        {
            return Err(format!(
                "generated-item macro {symbol:?} has a qualified item invocation at byte {}; bare linkage cannot prove that path resolves to the local definition",
                tokens[index].start
            ));
        }
        if matches!(tokens[open].text, "(" | "[") {
            let Some(terminator) = tokens.get(close + 1) else {
                return Err(format!(
                    "generated-item macro {symbol:?} has an unterminated item invocation at byte {}; parenthesized and bracketed item macros require a trailing semicolon",
                    tokens[index].start
                ));
            };
            if terminator.text != ";" || outer_depth[close + 1] != module_depth {
                return Err(format!(
                    "generated-item macro {symbol:?} has a non-item invocation at byte {}; parenthesized and bracketed item macros require a trailing semicolon at the module-item depth",
                    tokens[index].start
                ));
            }
        }
        item_invocations += 1;
    }
    if item_invocations == 0 {
        return Err(format!(
            "generated-item macro {symbol:?} must have at least one unconditional lexical-root item invocation"
        ));
    }
    Ok(())
}

/// Resolves an external implementation authority without pretending that a
/// macro-generated method exists as a source-level `Type::method` item.
///
/// An exact source-level function or method always wins. External macro
/// fallback is permitted only when no function item has the requested bare
/// symbol. It binds one attribute-free root definition, every attribute-free
/// root invocation, and the uniquely resolvable file-local helper/constant
/// closure. Exact macro bytes are retained deliberately: whitespace can
/// separate semantically distinct tokens inside a macro matcher.
#[allow(clippy::too_many_lines)] // Macro selection, dependency closure, and framing form one proof boundary.
fn normalized_rust_schema_authority_with_index(
    text: &str,
    index: &RustSourceIndex<'_>,
    symbol: &str,
) -> Result<Vec<u8>, String> {
    let function_count = index.functions.get(symbol).map_or(0, Vec::len);
    if function_count != 0 || symbol.contains("::") {
        return normalized_rust_function_closure_with_index(
            text,
            index,
            [symbol.to_string()],
            &BTreeSet::new(),
        );
    }

    let (fragment, inner_attributes) = exact_root_macro_rules_fragment_with_index(index, symbol)?;
    let invocations = exact_root_macro_invocation_fragments(text, symbol, fragment)?;
    let semantic_fragment = rust_authority_semantic_fragment(index, fragment)?;
    let semantic_invocations = invocations
        .iter()
        .map(|invocation| rust_authority_semantic_fragment(index, invocation))
        .collect::<Result<Vec<_>, _>>()?;
    if rust_authority_contains_non_ascii_identifier(&semantic_fragment)?
        || semantic_invocations
            .iter()
            .try_fold(false, |found, invocation| {
                rust_authority_contains_non_ascii_identifier(invocation)
                    .map(|contains| found || contains)
            })?
    {
        return Err(format!(
            "external macro authority {symbol:?} contains a non-ASCII identifier, which the source authority index does not support"
        ));
    }
    if rust_authority_contains_raw_identifier(&semantic_fragment)?
        || semantic_invocations
            .iter()
            .try_fold(false, |found, invocation| {
                rust_authority_contains_raw_identifier(invocation).map(|contains| found || contains)
            })?
    {
        return Err(format!(
            "external macro authority {symbol:?} contains a raw identifier, which the source authority index does not support"
        ));
    }
    if rust_authority_has_conditional_attribute(&semantic_fragment)?
        || semantic_invocations
            .iter()
            .try_fold(false, |found, invocation| {
                rust_authority_has_conditional_attribute(invocation)
                    .map(|contains| found || contains)
            })?
    {
        return Err(format!(
            "external macro authority {symbol:?} contains nested cfg/cfg_attr authority"
        ));
    }
    reject_imported_function_dependencies(
        fragment,
        "",
        None,
        index,
        &format!("external macro authority {symbol:?}"),
        &BTreeSet::new(),
    )?;
    for invocation in &invocations {
        reject_imported_function_dependencies(
            invocation,
            "",
            None,
            index,
            &format!("external macro authority {symbol:?} invocation"),
            &BTreeSet::new(),
        )?;
    }
    let local_macros = &index.source_macro_rules;
    let mut invoked_macros = rust_authority_invoked_macro_names(&semantic_fragment)?;
    for semantic_invocation in &semantic_invocations {
        invoked_macros.extend(rust_authority_invoked_macro_names(semantic_invocation)?);
    }
    invoked_macros.remove(symbol);
    if invoked_macros
        .iter()
        .any(|invoked| local_macros.contains(invoked))
    {
        return Err(format!(
            "external macro authority {symbol:?} composes with another file-local macro_rules definition; nested macro authority is unsupported"
        ));
    }
    let mut out = Vec::new();
    for (ordinal, attribute) in inner_attributes.iter().enumerate() {
        append_schema_frame(
            &mut out,
            &format!("root-inner-attribute:{ordinal}"),
            attribute.as_bytes(),
        );
    }
    append_schema_frame(
        &mut out,
        &format!("macro_rules!:{symbol}"),
        fragment.as_bytes(),
    );
    for (ordinal, invocation) in invocations.iter().enumerate() {
        append_schema_frame(
            &mut out,
            &format!("macro_rules!:{symbol}:invocation:{ordinal}"),
            invocation.as_bytes(),
        );
    }

    let mut identifiers = rust_authority_identifier_tokens(&semantic_fragment)?;
    let mut function_paths = rust_authority_function_paths(&semantic_fragment)?;
    for semantic_invocation in &semantic_invocations {
        identifiers.extend(rust_authority_identifier_tokens(semantic_invocation)?);
        function_paths.extend(rust_authority_function_paths(semantic_invocation)?);
    }
    let mut helper_roots = BTreeSet::new();
    for identifier in &identifiers {
        let Some(fragments) = index.functions.get(identifier) else {
            continue;
        };
        if fragments.len() != 1 {
            return Err(format!(
                "external macro authority {symbol:?} helper {identifier:?} must resolve to exactly one source item; found {}",
                fragments.len()
            ));
        }
        helper_roots.insert(identifier.clone());
    }
    for path in &function_paths {
        let Some(fragments) = index.functions.get(path) else {
            continue;
        };
        if fragments.len() != 1 {
            return Err(format!(
                "external macro authority {symbol:?} helper {path:?} must resolve to exactly one source item; found {}",
                fragments.len()
            ));
        }
        helper_roots.insert(path.clone());
    }
    let constant_roots = identifiers
        .iter()
        .cloned()
        .map(|identifier| (String::new(), None, identifier))
        .chain(
            function_paths
                .iter()
                .cloned()
                .map(|path| (String::new(), None, path)),
        )
        .collect::<BTreeSet<_>>();
    let mut required_constants = rust_macro_required_constant_candidates(&semantic_fragment)?;
    for semantic_invocation in &semantic_invocations {
        required_constants.extend(rust_macro_required_constant_candidates(
            semantic_invocation,
        )?);
    }
    for constant in required_constants {
        if runtime_source_const_dependency(index, "", None, &constant)?.is_none() {
            return Err(format!(
                "external macro authority {symbol:?} references constant-style token {constant:?}, which must resolve to exactly one source-level constant; found 0"
            ));
        }
    }
    if !helper_roots.is_empty() || !constant_roots.is_empty() {
        let (dependency_closure, _) = normalized_rust_function_closure_with_symbols_and_index(
            text,
            index,
            helper_roots,
            constant_roots,
            &BTreeSet::new(),
        )?;
        append_schema_frame(&mut out, "macro-dependency-closure", &dependency_closure);
    }
    Ok(out)
}

fn normalized_rust_function_closure(
    text: &str,
    roots: impl IntoIterator<Item = String>,
) -> Result<Vec<u8>, String> {
    normalized_rust_function_closure_with_symbols(text, roots, &BTreeSet::new())
        .map(|(bytes, _)| bytes)
}

#[allow(clippy::too_many_lines)] // Exact const spans need the same literal/comment discipline.
fn const_item_end(text: &str, start: usize) -> Option<usize> {
    #[derive(Clone, Copy)]
    enum State {
        Normal,
        Quoted { escaped: bool },
        Raw { hashes: usize },
        LineComment,
        BlockComment { depth: usize },
    }

    let bytes = text.as_bytes();
    let mut state = State::Normal;
    let mut parens = 0usize;
    let mut brackets = 0usize;
    let mut braces = 0usize;
    let mut index = start;
    while index < bytes.len() {
        let byte = bytes[index];
        match state {
            State::Normal => {
                if byte == b'/' && bytes.get(index + 1) == Some(&b'/') {
                    state = State::LineComment;
                    index += 2;
                    continue;
                }
                if byte == b'/' && bytes.get(index + 1) == Some(&b'*') {
                    state = State::BlockComment { depth: 1 };
                    index += 2;
                    continue;
                }
                if byte == b'r' {
                    let mut quote = index + 1;
                    while bytes.get(quote) == Some(&b'#') {
                        quote += 1;
                    }
                    if bytes.get(quote) == Some(&b'"') {
                        state = State::Raw {
                            hashes: quote - index - 1,
                        };
                        index = quote + 1;
                        continue;
                    }
                }
                if byte == b'"' {
                    state = State::Quoted { escaped: false };
                    index += 1;
                    continue;
                }
                if byte == b'\''
                    && let Some(end) = char_literal_end(bytes, index)
                {
                    index = end + 1;
                    continue;
                }
                match byte {
                    b'(' => parens += 1,
                    b')' => parens = parens.checked_sub(1)?,
                    b'[' => brackets += 1,
                    b']' => brackets = brackets.checked_sub(1)?,
                    b'{' => braces += 1,
                    b'}' => braces = braces.checked_sub(1)?,
                    b';' if parens == 0 && brackets == 0 && braces == 0 => {
                        return Some(index + 1);
                    }
                    _ => {}
                }
                index += 1;
            }
            State::Quoted { escaped } => {
                state = if escaped {
                    State::Quoted { escaped: false }
                } else if byte == b'\\' {
                    State::Quoted { escaped: true }
                } else if byte == b'"' {
                    State::Normal
                } else {
                    State::Quoted { escaped: false }
                };
                index += 1;
            }
            State::Raw { hashes } => {
                index += 1;
                if byte == b'"'
                    && bytes
                        .get(index..index.saturating_add(hashes))
                        .is_some_and(|suffix| suffix.iter().all(|byte| *byte == b'#'))
                {
                    index += hashes;
                    state = State::Normal;
                }
            }
            State::LineComment => {
                index += 1;
                if byte == b'\n' {
                    state = State::Normal;
                }
            }
            State::BlockComment { depth } => {
                if byte == b'/' && bytes.get(index + 1) == Some(&b'*') {
                    state = State::BlockComment { depth: depth + 1 };
                    index += 2;
                } else if byte == b'*' && bytes.get(index + 1) == Some(&b'/') {
                    let depth = depth.checked_sub(1)?;
                    state = if depth == 0 {
                        State::Normal
                    } else {
                        State::BlockComment { depth }
                    };
                    index += 2;
                } else {
                    index += 1;
                }
            }
        }
    }
    None
}

#[allow(clippy::too_many_lines)] // Rejecting comment/string decoys is part of exact resolution.
fn const_declarations<'a>(text: &'a str, symbol: &str) -> Vec<&'a str> {
    #[derive(Clone, Copy)]
    enum State {
        Normal,
        Quoted { escaped: bool },
        Raw { hashes: usize },
        LineComment,
        BlockComment { depth: usize },
    }

    let bytes = text.as_bytes();
    let marker = format!("const {symbol}");
    let marker = marker.as_bytes();
    let mut declarations = Vec::new();
    let mut state = State::Normal;
    let mut index = 0usize;
    while index < bytes.len() {
        let byte = bytes[index];
        match state {
            State::Normal => {
                if byte == b'/' && bytes.get(index + 1) == Some(&b'/') {
                    state = State::LineComment;
                    index += 2;
                    continue;
                }
                if byte == b'/' && bytes.get(index + 1) == Some(&b'*') {
                    state = State::BlockComment { depth: 1 };
                    index += 2;
                    continue;
                }
                if byte == b'r' {
                    let mut quote = index + 1;
                    while bytes.get(quote) == Some(&b'#') {
                        quote += 1;
                    }
                    if bytes.get(quote) == Some(&b'"') {
                        state = State::Raw {
                            hashes: quote - index - 1,
                        };
                        index = quote + 1;
                        continue;
                    }
                }
                if byte == b'"' {
                    state = State::Quoted { escaped: false };
                    index += 1;
                    continue;
                }
                if byte == b'\''
                    && let Some(end) = char_literal_end(bytes, index)
                {
                    index = end + 1;
                    continue;
                }
                if bytes[index..].starts_with(marker) {
                    let before_is_ident = index > 0
                        && matches!(bytes[index - 1], b'_' | b'0'..=b'9' | b'a'..=b'z' | b'A'..=b'Z');
                    let after = index + marker.len();
                    let after_is_ident = bytes.get(after).is_some_and(
                        |byte| matches!(byte, b'_' | b'0'..=b'9' | b'a'..=b'z' | b'A'..=b'Z'),
                    );
                    let has_type = text[after..].trim_start().starts_with(':');
                    if !before_is_ident
                        && !after_is_ident
                        && has_type
                        && let Some(end) = const_item_end(text, index)
                    {
                        declarations.push(&text[index..end]);
                        index = end;
                        continue;
                    }
                }
                index += 1;
            }
            State::Quoted { escaped } => {
                state = if escaped {
                    State::Quoted { escaped: false }
                } else if byte == b'\\' {
                    State::Quoted { escaped: true }
                } else if byte == b'"' {
                    State::Normal
                } else {
                    State::Quoted { escaped: false }
                };
                index += 1;
            }
            State::Raw { hashes } => {
                index += 1;
                if byte == b'"'
                    && bytes
                        .get(index..index.saturating_add(hashes))
                        .is_some_and(|suffix| suffix.iter().all(|byte| *byte == b'#'))
                {
                    index += hashes;
                    state = State::Normal;
                }
            }
            State::LineComment => {
                index += 1;
                if byte == b'\n' {
                    state = State::Normal;
                }
            }
            State::BlockComment { depth } => {
                if byte == b'/' && bytes.get(index + 1) == Some(&b'*') {
                    state = State::BlockComment { depth: depth + 1 };
                    index += 2;
                } else if byte == b'*' && bytes.get(index + 1) == Some(&b'/') {
                    let depth = depth - 1;
                    state = if depth == 0 {
                        State::Normal
                    } else {
                        State::BlockComment { depth }
                    };
                    index += 2;
                } else {
                    index += 1;
                }
            }
        }
    }
    declarations
}

fn identity_test_bytes_with_index(
    text: &str,
    index: &RustSourceIndex<'_>,
    path: &str,
    symbol: &str,
) -> Result<Vec<u8>, String> {
    if !has_test_function_with_scopes(text, symbol, &index.module_scopes) {
        return Err(format!(
            "identity evidence {path}#{symbol} must resolve to one active nonempty #[test] function"
        ));
    }
    let mut fragments = index
        .functions
        .get(symbol)
        .into_iter()
        .flatten()
        .copied()
        .collect::<Vec<_>>();
    if fragments.is_empty() {
        fragments.extend(
            index
                .functions
                .iter()
                .filter(|(reference, _)| {
                    reference.rsplit_once("::").map(|(_, tail)| tail) == Some(symbol)
                })
                .flat_map(|(_, fragments)| fragments.iter().copied()),
        );
    }
    fragments.sort_by_key(|fragment| fragment.as_ptr() as usize);
    fragments.dedup_by_key(|fragment| fragment.as_ptr() as usize);
    let [fragment] = fragments.as_slice() else {
        return Err(format!(
            "identity evidence {path}#{symbol} must resolve to exactly one function item; found {}",
            fragments.len()
        ));
    };
    Ok(normalized_rust_fragment(fragment))
}

#[derive(Default)]
struct IdentityReferenceRequests {
    tests: BTreeSet<String>,
    functions: BTreeSet<String>,
    constants: BTreeSet<String>,
    types: BTreeSet<String>,
}

#[derive(Default)]
struct IdentityReferenceCache {
    tests: BTreeMap<(String, String), Result<Vec<u8>, String>>,
    functions: BTreeMap<(String, String), Result<Vec<u8>, String>>,
    types: BTreeMap<(String, String), Result<Vec<u8>, String>>,
    constants: BTreeMap<(String, String), Result<IdentityConstantReference, String>>,
}

struct IdentityConstantReference {
    locator: String,
    declaration: Vec<u8>,
}

impl IdentityReferenceCache {
    fn build<'a>(
        root: &Path,
        declarations: impl IntoIterator<Item = &'a IdentityDecl>,
        inline_sources: &BTreeMap<String, &str>,
    ) -> Self {
        let mut requests = BTreeMap::<String, IdentityReferenceRequests>::new();
        for declaration in declarations {
            for mutation in declaration
                .mutations
                .iter()
                .chain(declaration.nonsemantic_mutations.iter())
            {
                requests
                    .entry(mutation.test_path.clone())
                    .or_default()
                    .tests
                    .insert(mutation.test_symbol.clone());
            }
            if let Some((path, symbol)) = declaration.version_guard.split_once('#') {
                requests
                    .entry(path.to_string())
                    .or_default()
                    .tests
                    .insert(symbol.to_string());
            }
            for function in declaration
                .schema_functions
                .iter()
                .filter(|function| function.path.is_some())
            {
                requests
                    .entry(function.path.clone().expect("filtered path is present"))
                    .or_default()
                    .functions
                    .insert(function.symbol.clone());
            }
            for declared_type in &declaration.schema_types {
                requests
                    .entry(
                        declared_type
                            .path
                            .clone()
                            .unwrap_or_else(|| declaration.owner.clone()),
                    )
                    .or_default()
                    .types
                    .insert(declared_type.symbol.clone());
            }
            for constant in &declaration.schema_constants {
                requests
                    .entry(
                        constant
                            .path
                            .clone()
                            .unwrap_or_else(|| declaration.owner.clone()),
                    )
                    .or_default()
                    .constants
                    .insert(constant.symbol.clone());
            }
            if let Some(domain_const) = declaration
                .domain_const
                .as_deref()
                .and_then(|value| parse_schema_constant_reference(value).ok())
            {
                requests
                    .entry(
                        domain_const
                            .path
                            .clone()
                            .unwrap_or_else(|| declaration.owner.clone()),
                    )
                    .or_default()
                    .constants
                    .insert(domain_const.symbol);
            }
        }

        let mut cache = Self::default();
        for (path, requested) in requests {
            let loaded;
            let text = if let Some(text) = inline_sources.get(&path) {
                *text
            } else {
                loaded = match read_repo_utf8(root, &path, "identity schema reference") {
                    Ok(text) => text,
                    Err(detail) => {
                        for symbol in requested.tests {
                            cache
                                .tests
                                .insert((path.clone(), symbol), Err(detail.clone()));
                        }
                        for symbol in requested.functions {
                            cache
                                .functions
                                .insert((path.clone(), symbol), Err(detail.clone()));
                        }
                        for symbol in requested.constants {
                            cache
                                .constants
                                .insert((path.clone(), symbol), Err(detail.clone()));
                        }
                        for symbol in requested.types {
                            if matches!(path.as_str(), "std" | "core" | "alloc") {
                                let bytes = format!("std-prelude-type:{symbol}").into_bytes();
                                cache.types.insert((path.clone(), symbol), Ok(bytes));
                            } else {
                                cache
                                    .types
                                    .insert((path.clone(), symbol), Err(detail.clone()));
                            }
                        }
                        continue;
                    }
                };
                loaded.as_str()
            };
            let index = (!requested.tests.is_empty()
                || !requested.functions.is_empty()
                || !requested.constants.is_empty()
                || !requested.types.is_empty())
            .then(|| RustSourceIndex::new(text));
            for symbol in requested.tests {
                let result = identity_test_bytes_with_index(
                    text,
                    index.as_ref().expect("test requests build a Rust index"),
                    &path,
                    &symbol,
                );
                cache.tests.insert((path.clone(), symbol), result);
            }
            for symbol in requested.functions {
                let index = index
                    .as_ref()
                    .expect("schema function requests build a Rust index");
                let result = normalized_rust_schema_authority_with_index(text, index, &symbol)
                    .map_err(|detail| {
                        format!("schema authority {path}#{symbol} is invalid: {detail}")
                    });
                cache.functions.insert((path.clone(), symbol), result);
            }
            let index = index
                .as_ref()
                .expect("schema authority requests build a Rust index");
            let module_scopes = index.module_scopes.clone();
            for symbol in requested.constants {
                let declarations =
                    runtime_source_const_declarations_with_index(text, &symbol, index);
                let result = match declarations.as_slice() {
                    [declaration] => {
                        let normalized = normalized_rust_fragment(declaration);
                        if !normalized.contains(&b'=') {
                            Err(format!(
                                "schema constant {path}#{symbol} declares no exact value"
                            ))
                        } else {
                            let start = declaration.as_ptr() as usize - text.as_ptr() as usize;
                            Ok(IdentityConstantReference {
                                locator: rust_item_locator(
                                    &path,
                                    &module_scopes,
                                    start,
                                    "const",
                                    &symbol,
                                ),
                                declaration: normalized,
                            })
                        }
                    }
                    declarations => Err(format!(
                        "schema constant {path}#{symbol} must resolve to exactly one const declaration; found {}",
                        declarations.len()
                    )),
                };
                cache.constants.insert((path.clone(), symbol), result);
            }
            if matches!(path.as_str(), "std" | "core" | "alloc") {
                for symbol in requested.types {
                    // Parser already gated membership; the marker bytes bind
                    // the admission to this checker's fixed table version.
                    let bytes = format!("std-prelude-type:{symbol}").into_bytes();
                    cache.types.insert((path.clone(), symbol), Ok(bytes));
                }
                continue;
            }
            for symbol in requested.types {
                let result = rust_named_type_declaration_bytes(text, index, &symbol)
                    .map_err(|detail| format!("schema type {path}#{symbol} is invalid: {detail}"));
                cache.types.insert((path.clone(), symbol), result);
            }
        }
        cache
    }

    fn test(&self, path: &str, symbol: &str) -> Result<&[u8], String> {
        cached_reference(&self.tests, path, symbol, "identity evidence")
    }

    fn function(&self, path: &str, symbol: &str) -> Result<&[u8], String> {
        cached_reference(&self.functions, path, symbol, "schema function")
    }

    fn schema_type(&self, path: &str, symbol: &str) -> Result<&[u8], String> {
        cached_reference(&self.types, path, symbol, "schema type")
    }

    fn constant(&self, path: &str, symbol: &str) -> Result<&IdentityConstantReference, String> {
        match self.constants.get(&(path.to_string(), symbol.to_string())) {
            Some(Ok(reference)) => Ok(reference),
            Some(Err(detail)) => Err(detail.clone()),
            None => Err(format!("uncached schema constant {path}#{symbol}")),
        }
    }
}

fn cached_reference<'a>(
    cache: &'a BTreeMap<(String, String), Result<Vec<u8>, String>>,
    path: &str,
    symbol: &str,
    purpose: &str,
) -> Result<&'a [u8], String> {
    match cache.get(&(path.to_string(), symbol.to_string())) {
        Some(Ok(bytes)) => Ok(bytes),
        Some(Err(detail)) => Err(detail.clone()),
        None => Err(format!("uncached {purpose} {path}#{symbol}")),
    }
}

fn normalized_string_constant_value(bytes: &[u8]) -> Option<&str> {
    let declaration = std::str::from_utf8(bytes).ok()?;
    let (left, value) = declaration.split_once('=')?;
    left.ends_with(":&str").then_some(())?;
    value
        .strip_suffix(';')?
        .strip_prefix('"')?
        .strip_suffix('"')
}

fn fingerprint_part(payload: &mut Vec<u8>, bytes: &[u8]) {
    let len = u64::try_from(bytes.len()).expect("Rust slice length fits the u64 registry frame");
    payload.extend_from_slice(&len.to_le_bytes());
    payload.extend_from_slice(bytes);
}

fn schema_fingerprint_digest(payload: &[u8]) -> [u8; 32] {
    *fs_blake3::hash_domain(SCHEMA_FINGERPRINT_DOMAIN, payload).as_bytes()
}

fn byte_schema_fingerprint_digest(payload: &[u8]) -> [u8; 32] {
    *fs_blake3::hash_domain(BYTE_SCHEMA_FINGERPRINT_DOMAIN, payload).as_bytes()
}

fn schema_fingerprint_hex(digest: &[u8; 32]) -> String {
    use std::fmt::Write as _;

    let mut hex = String::with_capacity(64);
    for byte in digest {
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

fn canonical_schema_fingerprint(value: &str, version: u32, digest_bytes: usize) -> bool {
    let Some(digest) = value.strip_prefix(&format!("v{version}-")) else {
        return false;
    };
    digest.len() == digest_bytes * 2
        && digest
            .bytes()
            .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
}

fn identity_byte_schema_base_hash_with_references(
    root: &Path,
    decl: &IdentityDecl,
    text: &str,
    index: &RustSourceIndex<'_>,
    references: &IdentityReferenceCache,
    exemptions: &[IdentityExemption],
) -> Result<[u8; 32], String> {
    let mut payload = Vec::new();
    for (label, value) in [
        ("identity-id", decl.id.as_bytes()),
        ("domain", decl.domain.as_bytes()),
        ("digest", decl.digest.as_bytes()),
        ("encoding", decl.encoding.as_bytes()),
    ] {
        fingerprint_part(&mut payload, label.as_bytes());
        fingerprint_part(&mut payload, value);
    }
    fingerprint_part(&mut payload, b"version");
    fingerprint_part(&mut payload, &decl.version.to_le_bytes());
    let domain_const = decl.domain_const.as_deref().ok_or_else(|| {
        format!(
            "identity {}: domain_const is required for byte-schema fingerprinting",
            decl.id
        )
    })?;
    let domain_constant = parse_schema_constant_reference(domain_const).map_err(|detail| {
        format!(
            "identity {}: domain_const {domain_const:?} is invalid: {detail}",
            decl.id
        )
    })?;
    fingerprint_part(&mut payload, b"domain-const-authority");
    fingerprint_part(&mut payload, domain_constant.canonical().as_bytes());

    for field in &decl.semantic_fields {
        fingerprint_part(&mut payload, b"semantic-field");
        fingerprint_part(&mut payload, field.as_bytes());
    }
    for field in &decl.external_semantic_fields {
        fingerprint_part(&mut payload, b"external-semantic-field");
        fingerprint_part(&mut payload, field.as_bytes());
    }
    for field in &decl.source_fields {
        fingerprint_part(&mut payload, b"source-field");
        fingerprint_part(&mut payload, field.qualified.as_bytes());
        fingerprint_part(&mut payload, field.class.name().as_bytes());
    }
    for binding in &decl.source_bindings {
        fingerprint_part(&mut payload, b"source-binding");
        fingerprint_part(&mut payload, binding.source_field.as_bytes());
        for semantic in &binding.semantic_fields {
            fingerprint_part(&mut payload, semantic.as_bytes());
        }
    }
    for (field, _) in &decl.excluded_fields {
        fingerprint_part(&mut payload, b"excluded-field");
        fingerprint_part(&mut payload, field.as_bytes());
    }

    for source in &decl.sources {
        let structs = braced_declaration_fragments(text, &format!("struct {source}"))
            .into_iter()
            .filter(|fragment| {
                let start = fragment.as_ptr() as usize - text.as_ptr() as usize;
                rust_item_is_runtime_active_with_index(index, start)
            })
            .collect::<Vec<_>>();
        let enums = braced_declaration_fragments(text, &format!("enum {source}"))
            .into_iter()
            .filter(|fragment| {
                let start = fragment.as_ptr() as usize - text.as_ptr() as usize;
                rust_item_is_runtime_active_with_index(index, start)
            })
            .collect::<Vec<_>>();
        let declaration = match (structs.as_slice(), enums.as_slice()) {
            ([declaration], []) | ([], [declaration]) => *declaration,
            _ => {
                return Err(format!(
                    "identity {}: source {source:?} must resolve to exactly one struct or enum declaration",
                    decl.id
                ));
            }
        };
        fingerprint_part(&mut payload, b"source-declaration");
        fingerprint_part(&mut payload, source.as_bytes());
        fingerprint_part(&mut payload, &normalized_rust_fragment(declaration));
    }

    let mut constant_declarations = Vec::new();
    for constant in &decl.schema_constants {
        let path = constant.path.as_deref().unwrap_or(&decl.owner);
        let reference = references.constant(path, &constant.symbol)?;
        constant_declarations.push((constant.canonical(), reference.declaration.clone()));
    }
    constant_declarations.sort_by(|left, right| left.0.cmp(&right.0));
    for (constant, declaration) in constant_declarations {
        fingerprint_part(&mut payload, b"schema-constant");
        fingerprint_part(&mut payload, constant.as_bytes());
        fingerprint_part(&mut payload, &declaration);
    }

    let mut type_declarations = Vec::new();
    for declared_type in &decl.schema_types {
        let path = declared_type.path.as_deref().unwrap_or(&decl.owner);
        let reference = references.schema_type(path, &declared_type.symbol)?;
        type_declarations.push((declared_type.canonical(), reference.to_vec()));
    }
    type_declarations.sort_by(|left, right| left.0.cmp(&right.0));
    for (declared_type, declaration_bytes) in type_declarations {
        fingerprint_part(&mut payload, b"schema-type");
        fingerprint_part(&mut payload, declared_type.as_bytes());
        fingerprint_part(&mut payload, &declaration_bytes);
    }
    // Covered helpers are allowed to sit outside the declared encoder closure,
    // so retain their exact bodies in the byte ratchet until exemptions gain an
    // explicit implementation-only effect classification.
    for exemption in exemptions
        .iter()
        .filter(|exemption| exemption.covered_by == decl.id)
    {
        fingerprint_part(&mut payload, b"covered-byte-helper");
        fingerprint_part(&mut payload, exemption.path.as_bytes());
        fingerprint_part(&mut payload, exemption.symbol.as_bytes());
        fingerprint_part(&mut payload, exemption.covered_by.as_bytes());
        fingerprint_part(
            &mut payload,
            &external_exemption_schema_bytes(root, exemption)?,
        );
    }

    Ok(byte_schema_fingerprint_digest(&payload))
}

fn identity_schema_base_hash_with_index(
    root: &Path,
    decl: &IdentityDecl,
    text: &str,
    index: &RustSourceIndex<'_>,
    references: &IdentityReferenceCache,
    exemptions: &[IdentityExemption],
) -> Result<[u8; 32], String> {
    let mut payload = Vec::new();
    fingerprint_part(&mut payload, b"owner-path");
    fingerprint_part(&mut payload, decl.owner.as_bytes());
    for part in [
        decl.domain.as_bytes(),
        decl.encoder.as_bytes(),
        decl.digest.as_bytes(),
        decl.encoding.as_bytes(),
    ] {
        fingerprint_part(&mut payload, part);
    }
    let domain_const = decl.domain_const.as_deref().ok_or_else(|| {
        format!(
            "identity {}: domain_const is required for schema fingerprinting",
            decl.id
        )
    })?;
    let domain_constant = parse_schema_constant_reference(domain_const).map_err(|detail| {
        format!(
            "identity {}: domain_const {domain_const:?} is invalid: {detail}",
            decl.id
        )
    })?;
    fingerprint_part(&mut payload, b"domain-const");
    fingerprint_part(&mut payload, domain_constant.canonical().as_bytes());
    let domain_path = domain_constant.path.as_deref().unwrap_or(&decl.owner);
    let domain_reference = references.constant(domain_path, &domain_constant.symbol)?;
    fingerprint_part(&mut payload, domain_reference.locator.as_bytes());
    fingerprint_part(&mut payload, &domain_reference.declaration);
    for value in decl.sources.iter().chain(decl.semantic_fields.iter()) {
        fingerprint_part(&mut payload, value.as_bytes());
    }
    for helper in &decl.encoder_helpers {
        fingerprint_part(&mut payload, helper.as_bytes());
    }
    for field in &decl.source_fields {
        fingerprint_part(&mut payload, field.qualified.as_bytes());
        fingerprint_part(&mut payload, field.class.name().as_bytes());
        fingerprint_part(
            &mut payload,
            field.reason.as_deref().unwrap_or("").as_bytes(),
        );
    }
    for binding in &decl.source_bindings {
        fingerprint_part(&mut payload, binding.source_field.as_bytes());
        for semantic in &binding.semantic_fields {
            fingerprint_part(&mut payload, semantic.as_bytes());
        }
    }
    for semantic in &decl.external_semantic_fields {
        fingerprint_part(&mut payload, semantic.as_bytes());
    }
    for (field, reason) in &decl.excluded_fields {
        fingerprint_part(&mut payload, field.as_bytes());
        fingerprint_part(&mut payload, reason.as_bytes());
    }
    for source in &decl.sources {
        let structs = braced_declaration_fragments(text, &format!("struct {source}"))
            .into_iter()
            .filter(|fragment| {
                let start = fragment.as_ptr() as usize - text.as_ptr() as usize;
                rust_item_is_runtime_active_with_index(index, start)
            })
            .collect::<Vec<_>>();
        let enums = braced_declaration_fragments(text, &format!("enum {source}"))
            .into_iter()
            .filter(|fragment| {
                let start = fragment.as_ptr() as usize - text.as_ptr() as usize;
                rust_item_is_runtime_active_with_index(index, start)
            })
            .collect::<Vec<_>>();
        let (kind, declaration) = match (structs.as_slice(), enums.as_slice()) {
            ([declaration], []) => ("struct", *declaration),
            ([], [declaration]) => ("enum", *declaration),
            _ => {
                return Err(format!(
                    "identity {}: source {source:?} must resolve to exactly one struct or enum declaration",
                    decl.id
                ));
            }
        };
        let declaration_start = declaration.as_ptr() as usize - text.as_ptr() as usize;
        fingerprint_part(&mut payload, source.as_bytes());
        fingerprint_part(
            &mut payload,
            rust_item_locator(
                &decl.owner,
                &index.module_scopes,
                declaration_start,
                kind,
                source,
            )
            .as_bytes(),
        );
        fingerprint_part(&mut payload, &normalized_rust_fragment(declaration));
    }
    let mut evidence_tests = BTreeSet::new();
    for mutation in decl
        .mutations
        .iter()
        .chain(decl.nonsemantic_mutations.iter())
    {
        fingerprint_part(&mut payload, mutation.field.as_bytes());
        fingerprint_part(&mut payload, mutation.test_path.as_bytes());
        fingerprint_part(&mut payload, mutation.test_symbol.as_bytes());
        evidence_tests.insert((mutation.test_path.as_str(), mutation.test_symbol.as_str()));
    }
    for (path, symbol) in evidence_tests {
        fingerprint_part(&mut payload, references.test(path, symbol)?);
    }
    let (version_guard_path, version_guard_symbol) =
        decl.version_guard.split_once('#').ok_or_else(|| {
            format!(
                "identity {}: version_guard must be path#test_symbol",
                decl.id
            )
        })?;
    fingerprint_part(&mut payload, decl.version_guard.as_bytes());
    fingerprint_part(
        &mut payload,
        references.test(version_guard_path, version_guard_symbol)?,
    );
    let owner_roots = std::iter::once(decl.encoder.clone())
        .chain(std::iter::once(decl.transport_guard.clone()))
        .chain(decl.encoder_helpers.iter().cloned())
        .chain(
            decl.schema_functions
                .iter()
                .filter(|function| function.path.is_none())
                .map(|function| function.symbol.clone()),
        )
        .collect::<BTreeSet<_>>();
    let declared_type_authorities: BTreeSet<String> = decl
        .schema_types
        .iter()
        .map(|declared_type| declared_type.symbol.clone())
        .collect();
    let owner_closure = normalized_rust_function_closure_with_index(
        text,
        index,
        owner_roots,
        &declared_type_authorities,
    )
    .map_err(|detail| {
        format!(
            "identity {}: owner-local function closure is invalid: {detail}",
            decl.id
        )
    })?;
    fingerprint_part(&mut payload, &owner_closure);
    for function in decl
        .schema_functions
        .iter()
        .filter(|function| function.path.is_some())
    {
        fingerprint_part(&mut payload, function.canonical().as_bytes());
        let path = function.path.as_deref().expect("filtered path is present");
        fingerprint_part(&mut payload, references.function(path, &function.symbol)?);
    }
    for constant in &decl.schema_constants {
        fingerprint_part(&mut payload, constant.canonical().as_bytes());
        let path = constant.path.as_deref().unwrap_or(&decl.owner);
        let reference = references.constant(path, &constant.symbol)?;
        fingerprint_part(&mut payload, reference.locator.as_bytes());
        fingerprint_part(&mut payload, &reference.declaration);
    }
    for declared_type in &decl.schema_types {
        fingerprint_part(&mut payload, declared_type.canonical().as_bytes());
        let path = declared_type.path.as_deref().unwrap_or(&decl.owner);
        let reference = references.schema_type(path, &declared_type.symbol)?;
        fingerprint_part(&mut payload, reference);
    }
    for exemption in exemptions
        .iter()
        .filter(|exemption| exemption.covered_by == decl.id)
    {
        fingerprint_part(&mut payload, b"covered-exemption");
        fingerprint_part(&mut payload, exemption.path.as_bytes());
        fingerprint_part(&mut payload, exemption.symbol.as_bytes());
        fingerprint_part(&mut payload, exemption.reason.as_bytes());
        fingerprint_part(&mut payload, exemption.covered_by.as_bytes());
        fingerprint_part(
            &mut payload,
            &external_exemption_schema_bytes(root, exemption)?,
        );
    }
    Ok(schema_fingerprint_digest(&payload))
}

#[cfg(test)]
fn identity_schema_base_hash(
    root: &Path,
    decl: &IdentityDecl,
    text: &str,
    exemptions: &[IdentityExemption],
) -> Result<[u8; 32], String> {
    let index = RustSourceIndex::new(text);
    let inline_sources = BTreeMap::from([(decl.owner.clone(), text)]);
    let references = IdentityReferenceCache::build(root, std::iter::once(decl), &inline_sources);
    identity_schema_base_hash_with_index(root, decl, text, &index, &references, exemptions)
}

#[cfg(test)]
fn identity_byte_schema_base_hash(
    root: &Path,
    decl: &IdentityDecl,
    text: &str,
    exemptions: &[IdentityExemption],
) -> Result<[u8; 32], String> {
    let index = RustSourceIndex::new(text);
    let inline_sources = BTreeMap::from([(decl.owner.clone(), text)]);
    let references = IdentityReferenceCache::build(root, std::iter::once(decl), &inline_sources);
    identity_byte_schema_base_hash_with_references(
        root,
        decl,
        text,
        &index,
        &references,
        exemptions,
    )
}

#[derive(Debug, Clone, Copy)]
enum FingerprintProjection {
    Implementation,
    ByteSchema,
}

impl FingerprintProjection {
    fn name(self) -> &'static str {
        match self {
            Self::Implementation => "implementation",
            Self::ByteSchema => "byte-schema",
        }
    }

    fn base_hash(self, declaration: &IdentityDecl) -> Option<[u8; 32]> {
        match self {
            Self::Implementation => declaration.schema_base_hash,
            Self::ByteSchema => declaration.byte_schema_base_hash,
        }
    }

    fn digest(self, payload: &[u8]) -> [u8; 32] {
        match self {
            Self::Implementation => schema_fingerprint_digest(payload),
            Self::ByteSchema => byte_schema_fingerprint_digest(payload),
        }
    }
}

fn resolve_identity_fingerprint(
    index: usize,
    declarations: &[IdentityDecl],
    indices: &BTreeMap<String, usize>,
    states: &mut [u8],
    resolved: &mut [Option<[u8; 32]>],
    stack: &mut Vec<usize>,
    projection: FingerprintProjection,
) -> Result<[u8; 32], String> {
    if states[index] == 2 {
        return resolved[index].ok_or_else(|| {
            format!(
                "identity {}: resolved dependency fingerprint is unavailable",
                declarations[index].id
            )
        });
    }
    if states[index] == 1 {
        let cycle_start = stack
            .iter()
            .position(|candidate| *candidate == index)
            .unwrap_or(0);
        let mut cycle = stack[cycle_start..]
            .iter()
            .map(|candidate| declarations[*candidate].id.clone())
            .collect::<Vec<_>>();
        cycle.push(declarations[index].id.clone());
        return Err(format!(
            "schema dependency cycle is forbidden: {}",
            cycle.join(" -> ")
        ));
    }

    states[index] = 1;
    stack.push(index);
    let declaration = &declarations[index];
    let base_hash = projection.base_hash(declaration).ok_or_else(|| {
        format!(
            "identity {}: {} fingerprint base is unavailable",
            declaration.id,
            projection.name()
        )
    })?;
    let mut payload = Vec::new();
    fingerprint_part(
        &mut payload,
        match projection {
            FingerprintProjection::Implementation => b"owner-schema-base".as_slice(),
            FingerprintProjection::ByteSchema => b"owner-byte-schema-base".as_slice(),
        },
    );
    fingerprint_part(&mut payload, &base_hash);
    let mut dependencies = declaration.schema_dependencies.clone();
    dependencies.sort();
    for dependency in dependencies {
        let dependency_index = *indices.get(&dependency).ok_or_else(|| {
            format!(
                "identity {}: schema dependency {dependency:?} does not exist",
                declaration.id
            )
        })?;
        if dependency_index == index {
            return Err(format!(
                "identity {}: schema self-dependency is forbidden",
                declaration.id
            ));
        }
        let dependency_hash = resolve_identity_fingerprint(
            dependency_index,
            declarations,
            indices,
            states,
            resolved,
            stack,
            projection,
        )?;
        fingerprint_part(&mut payload, dependency.as_bytes());
        fingerprint_part(
            &mut payload,
            &declarations[dependency_index].version.to_le_bytes(),
        );
        fingerprint_part(&mut payload, &dependency_hash);
    }
    let hash = projection.digest(&payload);
    let popped = stack.pop();
    debug_assert_eq!(popped, Some(index));
    states[index] = 2;
    resolved[index] = Some(hash);
    Ok(hash)
}

fn resolve_fingerprint_projection(
    declarations: &[IdentityDecl],
    indices: &BTreeMap<String, usize>,
    projection: FingerprintProjection,
) -> Result<Vec<[u8; 32]>, String> {
    let mut states = vec![0; declarations.len()];
    let mut resolved = vec![None; declarations.len()];
    let mut stack = Vec::new();
    for index in indices.values().copied() {
        resolve_identity_fingerprint(
            index,
            declarations,
            indices,
            &mut states,
            &mut resolved,
            &mut stack,
            projection,
        )?;
    }
    Ok(resolved
        .into_iter()
        .map(|hash| hash.expect("each declaration was resolved by the complete DFS pass"))
        .collect())
}

fn resolve_schema_fingerprints(declarations: &mut [IdentityDecl]) -> Vec<Violation> {
    for declaration in declarations.iter_mut() {
        declaration.schema_fingerprint.clear();
        declaration.byte_schema_fingerprint.clear();
    }
    let mut indices = BTreeMap::new();
    for (index, declaration) in declarations.iter().enumerate() {
        if indices.insert(declaration.id.clone(), index).is_some() {
            return vec![identity_violation(
                "<repo>",
                format!(
                    "duplicate semantic identity id {:?} prevents dependency resolution",
                    declaration.id
                ),
            )];
        }
    }

    let mut preflight = Vec::new();
    for declaration in declarations.iter() {
        if declaration.schema_base_hash.is_none() {
            preflight.push(identity_violation(
                &declaration.owner,
                format!(
                    "identity {}: schema fingerprint base is unavailable",
                    declaration.id
                ),
            ));
        }
        if declaration.byte_schema_base_hash.is_none() {
            preflight.push(identity_violation(
                &declaration.owner,
                format!(
                    "identity {}: byte-schema fingerprint base is unavailable",
                    declaration.id
                ),
            ));
        }
        for dependency in &declaration.schema_dependencies {
            if dependency == &declaration.id {
                preflight.push(identity_violation(
                    &declaration.owner,
                    format!(
                        "identity {}: schema self-dependency is forbidden",
                        declaration.id
                    ),
                ));
            } else if !indices.contains_key(dependency) {
                preflight.push(identity_violation(
                    &declaration.owner,
                    format!(
                        "identity {}: schema dependency {dependency:?} does not exist",
                        declaration.id
                    ),
                ));
            }
        }
    }
    if !preflight.is_empty() {
        return preflight;
    }

    let implementation = match resolve_fingerprint_projection(
        declarations,
        &indices,
        FingerprintProjection::Implementation,
    ) {
        Ok(resolved) => resolved,
        Err(detail) => return vec![identity_violation("<repo>", detail)],
    };
    let byte_schema = match resolve_fingerprint_projection(
        declarations,
        &indices,
        FingerprintProjection::ByteSchema,
    ) {
        Ok(resolved) => resolved,
        Err(detail) => return vec![identity_violation("<repo>", detail)],
    };
    for ((declaration, implementation_hash), byte_schema_hash) in
        declarations.iter_mut().zip(implementation).zip(byte_schema)
    {
        declaration.schema_fingerprint = format!(
            "v{}-{}",
            declaration.version,
            schema_fingerprint_hex(&implementation_hash)
        );
        declaration.byte_schema_fingerprint = format!(
            "v{}-{}",
            declaration.version,
            schema_fingerprint_hex(&byte_schema_hash)
        );
    }
    Vec::new()
}

fn strict_json_object<'a>(
    value: &'a JsonValue,
    context: &str,
) -> Result<&'a BTreeMap<String, JsonValue>, String> {
    if let JsonValue::Object(object) = value {
        Ok(object)
    } else {
        Err(format!("{context} must be a JSON object"))
    }
}

fn strict_json_array<'a>(value: &'a JsonValue, context: &str) -> Result<&'a [JsonValue], String> {
    if let JsonValue::Array(values) = value {
        Ok(values)
    } else {
        Err(format!("{context} must be a JSON array"))
    }
}

fn strict_json_string<'a>(value: &'a JsonValue, context: &str) -> Result<&'a str, String> {
    if let JsonValue::String(value) = value {
        Ok(value)
    } else {
        Err(format!("{context} must be a JSON string"))
    }
}

fn strict_json_u32(value: &JsonValue, context: &str) -> Result<u32, String> {
    if let JsonValue::Number(value) = value
        && value.bytes().all(|byte| byte.is_ascii_digit())
    {
        return value
            .parse::<u32>()
            .map_err(|_| format!("{context} must be an unsigned 32-bit integer"));
    }
    Err(format!("{context} must be an unsigned 32-bit JSON integer"))
}

fn strict_json_keys(
    object: &BTreeMap<String, JsonValue>,
    expected: &[&str],
    context: &str,
) -> Result<(), String> {
    let actual = object.keys().map(String::as_str).collect::<BTreeSet<_>>();
    let expected = expected.iter().copied().collect::<BTreeSet<_>>();
    if actual == expected {
        Ok(())
    } else {
        Err(format!(
            "{context} has noncanonical keys: expected {expected:?}, found {actual:?}"
        ))
    }
}

fn strict_json_field<'a>(
    object: &'a BTreeMap<String, JsonValue>,
    key: &str,
    context: &str,
) -> Result<&'a JsonValue, String> {
    object
        .get(key)
        .ok_or_else(|| format!("{context} is missing field {key:?}"))
}

fn authority_symbol_is_canonical(symbol: &str) -> bool {
    symbol == "<script>" || canonical_function_reference(symbol)
}

fn unratified_candidate_tracking_issue(reason: &str) -> Option<&str> {
    let issue = reason.strip_prefix(UNRATIFIED_CANDIDATE_REASON_PREFIX)?;
    (issue.starts_with("frankensim-")
        && issue.len() <= 192
        && issue
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.')))
    .then_some(issue)
}

#[cfg(unix)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct BeadsFileSnapshot {
    device: u64,
    inode: u64,
    len: u64,
    modified_seconds: i64,
    modified_nanoseconds: i64,
    changed_seconds: i64,
    changed_nanoseconds: i64,
}

#[cfg(not(unix))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct BeadsFileSnapshot {
    len: u64,
    modified: std::time::SystemTime,
}

#[cfg(unix)]
fn beads_file_snapshot(metadata: &std::fs::Metadata) -> Result<BeadsFileSnapshot, String> {
    if !metadata.is_file() {
        return Err("opened Beads tracker is not a regular file".to_string());
    }
    Ok(BeadsFileSnapshot {
        device: metadata.dev(),
        inode: metadata.ino(),
        len: metadata.len(),
        modified_seconds: metadata.mtime(),
        modified_nanoseconds: metadata.mtime_nsec(),
        changed_seconds: metadata.ctime(),
        changed_nanoseconds: metadata.ctime_nsec(),
    })
}

#[cfg(not(unix))]
fn beads_file_snapshot(metadata: &std::fs::Metadata) -> Result<BeadsFileSnapshot, String> {
    if !metadata.is_file() {
        return Err("opened Beads tracker is not a regular file".to_string());
    }
    let modified = metadata
        .modified()
        .map_err(|error| format!("Beads tracker has no coherent modification time: {error}"))?;
    Ok(BeadsFileSnapshot {
        len: metadata.len(),
        modified,
    })
}

fn inspect_tracking_bead_row(
    issue: &str,
    index: usize,
    row: &[u8],
    matched_status: &mut Option<String>,
) -> Result<(), String> {
    let line = std::str::from_utf8(row).map_err(|error| {
        format!("tracking issue {issue:?} found non-UTF-8 {BEADS_ISSUES_FILE} row {index}: {error}")
    })?;
    let parsed = JsonParser::with_string_limit(line, MAX_BEAD_ROW_BYTES)
        .finish()
        .map_err(|detail| {
            format!(
                "tracking issue {issue:?} found malformed {BEADS_ISSUES_FILE} row {index}: {detail}"
            )
        })?;
    let context = format!("{BEADS_ISSUES_FILE} row {index}");
    let object = strict_json_object(&parsed, &context)?;
    let row_id = strict_json_field(object, "id", &context)
        .and_then(|value| strict_json_string(value, &format!("{context} id")))?;
    if row_id != issue {
        return Ok(());
    }
    let status = strict_json_field(object, "status", &context)
        .and_then(|value| strict_json_string(value, &format!("{context} status")))?;
    if matched_status.replace(status.to_string()).is_some() {
        return Err(format!(
            "tracking issue {issue:?} appears more than once in {BEADS_ISSUES_FILE}"
        ));
    }
    Ok(())
}

fn tracking_bead_is_nonterminal(root: &Path, issue: &str) -> Result<(), String> {
    let purpose = format!("tracking issue {issue:?}");
    let path = checked_repo_file_with_limit(root, BEADS_ISSUES_FILE, &purpose, MAX_BEADS_BYTES)?;
    let before_open = std::fs::symlink_metadata(&path).map_err(|error| {
        format!("tracking issue {issue:?} cannot inspect {BEADS_ISSUES_FILE}: {error}")
    })?;
    if before_open.file_type().is_symlink() {
        return Err(format!(
            "tracking issue {issue:?} requires {BEADS_ISSUES_FILE} to be a regular non-symlink file"
        ));
    }
    let before_open = beads_file_snapshot(&before_open)
        .map_err(|detail| format!("tracking issue {issue:?} {detail}"))?;
    let file = std::fs::File::open(&path).map_err(|error| {
        format!("tracking issue {issue:?} cannot open {BEADS_ISSUES_FILE}: {error}")
    })?;
    let opened = beads_file_snapshot(&file.metadata().map_err(|error| {
        format!("tracking issue {issue:?} cannot inspect opened {BEADS_ISSUES_FILE}: {error}")
    })?)
    .map_err(|detail| format!("tracking issue {issue:?} {detail}"))?;
    if opened != before_open {
        return Err(format!(
            "tracking issue {issue:?} observed {BEADS_ISSUES_FILE} change while opening it"
        ));
    }
    let mut reader = BufReader::new(file);
    let mut row = Vec::new();
    let mut row_index = 1_usize;
    let mut bytes_read = 0_u64;
    let mut matched_status = None;
    loop {
        let (consumed, has_newline) = {
            let buffer = reader.fill_buf().map_err(|error| {
                format!(
                    "tracking issue {issue:?} cannot read {BEADS_ISSUES_FILE} row {row_index}: {error}"
                )
            })?;
            if buffer.is_empty() {
                break;
            }
            let newline = buffer.iter().position(|byte| *byte == b'\n');
            let payload_len = newline.unwrap_or(buffer.len());
            let consumed = payload_len + usize::from(newline.is_some());
            let next_bytes_read = bytes_read.checked_add(consumed as u64).ok_or_else(|| {
                format!("tracking issue {issue:?} overflowed the {BEADS_ISSUES_FILE} read budget")
            })?;
            if next_bytes_read > MAX_BEADS_BYTES {
                return Err(format!(
                    "tracking issue {issue:?} refuses to read {BEADS_ISSUES_FILE} above {MAX_BEADS_BYTES} bytes"
                ));
            }
            let next_row_len = row.len().checked_add(payload_len).ok_or_else(|| {
                format!(
                    "tracking issue {issue:?} overflowed the {BEADS_ISSUES_FILE} row {row_index} size budget"
                )
            })?;
            if next_row_len > MAX_BEAD_ROW_BYTES {
                return Err(format!(
                    "tracking issue {issue:?} refuses {BEADS_ISSUES_FILE} row {row_index} above {MAX_BEAD_ROW_BYTES} bytes"
                ));
            }
            row.extend_from_slice(&buffer[..payload_len]);
            bytes_read = next_bytes_read;
            (consumed, newline.is_some())
        };
        reader.consume(consumed);
        if has_newline {
            if row.last() == Some(&b'\r') {
                row.pop();
            }
            inspect_tracking_bead_row(issue, row_index, &row, &mut matched_status)?;
            row.clear();
            row_index += 1;
        }
    }
    if !row.is_empty() {
        if row.last() == Some(&b'\r') {
            row.pop();
        }
        inspect_tracking_bead_row(issue, row_index, &row, &mut matched_status)?;
    }
    let after_read = beads_file_snapshot(&reader.get_ref().metadata().map_err(|error| {
        format!("tracking issue {issue:?} cannot re-inspect {BEADS_ISSUES_FILE}: {error}")
    })?)
    .map_err(|detail| format!("tracking issue {issue:?} {detail}"))?;
    if bytes_read != opened.len || after_read != opened {
        return Err(format!(
            "tracking issue {issue:?} observed an incoherent {BEADS_ISSUES_FILE} rewrite while reading it"
        ));
    }
    let after_path =
        checked_repo_file_with_limit(root, BEADS_ISSUES_FILE, &purpose, MAX_BEADS_BYTES)?;
    let after_path_snapshot =
        beads_file_snapshot(&std::fs::symlink_metadata(&after_path).map_err(|error| {
            format!("tracking issue {issue:?} cannot re-open {BEADS_ISSUES_FILE}: {error}")
        })?)
        .map_err(|detail| format!("tracking issue {issue:?} {detail}"))?;
    if after_path != path || after_path_snapshot != opened {
        return Err(format!(
            "tracking issue {issue:?} observed {BEADS_ISSUES_FILE} replacement while reading it"
        ));
    }
    match matched_status.as_deref() {
        Some("open" | "in_progress") => Ok(()),
        Some(status) => Err(format!(
            "tracking issue {issue:?} is terminal or non-actionable ({status:?}); replace the candidate exemption with governed authority"
        )),
        None => Err(format!(
            "tracking issue {issue:?} is absent from {BEADS_ISSUES_FILE}"
        )),
    }
}

fn unratified_candidate_boundary(
    root: &Path,
    exemption: &IdentityExemption,
    issue: &str,
) -> Result<(), String> {
    if Path::new(&exemption.path)
        .extension()
        .is_none_or(|extension| extension != "rs")
    {
        return Err(format!(
            "unratified candidate {}#{} requires a Rust source target",
            exemption.path, exemption.symbol,
        ));
    }
    let source = read_repo_utf8(root, &exemption.path, "unratified candidate source")?;
    let marker = format!(
        "// {UNRATIFIED_CANDIDATE_SOURCE_MARKER_PREFIX}{issue}:{}",
        exemption.symbol
    );
    let index = RustSourceIndex::new(&source);
    let Some(fragments) = index.functions.get(&exemption.symbol) else {
        return Err(format!(
            "unratified candidate {}#{} has no indexed Rust function target",
            exemption.path, exemption.symbol,
        ));
    };
    let [fragment] = fragments.as_slice() else {
        return Err(format!(
            "unratified candidate {}#{} resolves to {} Rust function targets; exactly one is required",
            exemption.path,
            exemption.symbol,
            fragments.len(),
        ));
    };
    let source_marker_count = source.lines().filter(|line| line.trim() == marker).count();
    let function_symbol = exemption.symbol.rsplit("::").next().unwrap_or_default();
    let declaration = format!("fn {function_symbol}");
    let Some(body) = first_direct_braced_body(fragment, &declaration) else {
        return Err(format!(
            "unratified candidate {}#{} has no direct Rust function body",
            exemption.path, exemption.symbol,
        ));
    };
    let target_begins_with_marker = body
        .trim_start()
        .lines()
        .next()
        .is_some_and(|line| line.trim_end() == marker);
    if source_marker_count != 1 || !target_begins_with_marker {
        return Err(format!(
            "unratified candidate {}#{} requires exactly one standalone Rust line-comment no-claim marker {marker:?} as the first token in its unique function body; found {source_marker_count} exact physical lines source-wide and target-first={target_begins_with_marker}",
            exemption.path, exemption.symbol,
        ));
    }
    tracking_bead_is_nonterminal(root, issue)
}

#[allow(clippy::too_many_lines)] // Strict row validation stays beside the tiny manifest parser.
fn load_authority_manifest(root: &Path) -> Result<AuthorityManifest, Vec<Violation>> {
    let text = read_repo_utf8(root, AUTHORITY_FILE, "authority manifest").map_err(|detail| {
        vec![identity_violation(
            "<repo>",
            format!("{AUTHORITY_FILE} is invalid: {detail}"),
        )]
    })?;

    let mut violations = Vec::new();
    let mut required_ids = BTreeSet::new();
    let mut external_owners = Vec::new();
    let mut exemptions = Vec::new();
    let parsed = JsonParser::new(&text).finish().map_err(|detail| {
        vec![identity_violation(
            "<repo>",
            format!("{AUTHORITY_FILE} is not strict JSON: {detail}"),
        )]
    })?;
    let object = strict_json_object(&parsed, AUTHORITY_FILE)
        .and_then(|object| {
            strict_json_keys(
                object,
                &["schema", "required_ids", "external_owners", "exemptions"],
                AUTHORITY_FILE,
            )?;
            Ok(object)
        })
        .map_err(|detail| vec![identity_violation("<repo>", detail)])?;
    let schema = strict_json_field(object, "schema", AUTHORITY_FILE)
        .and_then(|value| strict_json_string(value, "authority manifest schema"))
        .map_err(|detail| vec![identity_violation("<repo>", detail)])?;
    if schema != AUTHORITY_SCHEMA {
        violations.push(identity_violation(
            "<repo>",
            format!("{AUTHORITY_FILE} must declare schema {AUTHORITY_SCHEMA:?}"),
        ));
    }

    let required_rows = strict_json_field(object, "required_ids", AUTHORITY_FILE)
        .and_then(|value| strict_json_array(value, "authority required_ids"))
        .map_err(|detail| vec![identity_violation("<repo>", detail)])?;
    for (index, value) in required_rows.iter().enumerate() {
        let context = format!("{AUTHORITY_FILE} required_ids row {}", index + 1);
        let row = match strict_json_object(value, &context).and_then(|row| {
            strict_json_keys(row, &["id"], &context)?;
            Ok(row)
        }) {
            Ok(row) => row,
            Err(detail) => {
                violations.push(identity_violation("<repo>", detail));
                continue;
            }
        };
        let id = match strict_json_field(row, "id", &context)
            .and_then(|value| strict_json_string(value, &format!("{context} id")))
        {
            Ok(id) => id,
            Err(detail) => {
                violations.push(identity_violation("<repo>", detail));
                continue;
            }
        };
        if !id.contains(':') || id.chars().any(char::is_whitespace) {
            violations.push(identity_violation(
                "<repo>",
                format!("{context} id {id:?} is not canonical"),
            ));
        } else if !required_ids.insert(id.to_string()) {
            violations.push(identity_violation(
                "<repo>",
                format!("{context} duplicates required id {id:?}"),
            ));
        }
    }

    let external_rows = strict_json_field(object, "external_owners", AUTHORITY_FILE)
        .and_then(|value| strict_json_array(value, "authority external_owners"))
        .map_err(|detail| vec![identity_violation("<repo>", detail)])?;
    for (index, value) in external_rows.iter().enumerate() {
        let context = format!("{AUTHORITY_FILE} external_owners row {}", index + 1);
        let parsed = (|| -> Result<ExternalOwner, String> {
            let row = strict_json_object(value, &context)?;
            let rust_source_unit = match row.get("rust_source_unit") {
                None => false,
                Some(JsonValue::Bool(true)) => true,
                _ => {
                    return Err(format!(
                        "{context} rust_source_unit must be true or omitted"
                    ));
                }
            };
            if rust_source_unit {
                strict_json_keys(
                    row,
                    &[
                        "id",
                        "path",
                        "symbol",
                        "version",
                        "domain",
                        "rust_source_unit",
                    ],
                    &context,
                )?;
            } else if row.contains_key("authorities") {
                strict_json_keys(
                    row,
                    &["id", "path", "symbol", "version", "domain", "authorities"],
                    &context,
                )?;
            } else {
                strict_json_keys(
                    row,
                    &["id", "path", "symbol", "version", "domain"],
                    &context,
                )?;
            }
            let string = |key: &str| {
                strict_json_field(row, key, &context)
                    .and_then(|value| strict_json_string(value, &format!("{context} {key}")))
            };
            let mut authorities = BTreeSet::new();
            if row.contains_key("authorities") {
                let rows = strict_json_field(row, "authorities", &context).and_then(|value| {
                    strict_json_array(value, &format!("{context} authorities"))
                })?;
                let mut previous: Option<&str> = None;
                for value in rows {
                    let name = strict_json_string(value, &format!("{context} authorities"))?;
                    if name.is_empty()
                        || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                        || previous.is_some_and(|last| last >= name)
                    {
                        return Err(format!(
                            "{context} authorities must be sorted, unique identifiers; found {name:?}"
                        ));
                    }
                    previous = Some(name);
                    authorities.insert(name.to_string());
                }
                if authorities.is_empty() {
                    return Err(format!(
                        "{context} declares an empty authorities list; omit it instead"
                    ));
                }
            }
            let id = string("id")?;
            let path = string("path")?;
            let symbol = string("symbol")?;
            let domain = string("domain")?;
            let version = strict_json_field(row, "version", &context)
                .and_then(|value| strict_json_u32(value, &format!("{context} version")))?;
            if !id.contains(':') || id.chars().any(char::is_whitespace) {
                return Err(format!("{context} id {id:?} is not canonical"));
            }
            if !safe_relative(path) || !authority_symbol_is_canonical(symbol) {
                return Err(format!(
                    "{context} has unsafe/noncanonical target {path}#{symbol}"
                ));
            }
            if !domain_carries_version(domain, version) {
                return Err(format!(
                    "{context} domain {domain:?} must carry exact version {version}"
                ));
            }
            Ok(ExternalOwner {
                id: id.to_string(),
                path: path.to_string(),
                symbol: symbol.to_string(),
                version,
                domain: domain.to_string(),
                authorities,
                rust_source_unit,
            })
        })();
        match parsed {
            Ok(owner) => external_owners.push(owner),
            Err(detail) => violations.push(identity_violation("<repo>", detail)),
        }
    }

    let exemption_rows = strict_json_field(object, "exemptions", AUTHORITY_FILE)
        .and_then(|value| strict_json_array(value, "authority exemptions"))
        .map_err(|detail| vec![identity_violation("<repo>", detail)])?;
    for (index, value) in exemption_rows.iter().enumerate() {
        let context = format!("{AUTHORITY_FILE} exemptions row {}", index + 1);
        let parsed = (|| -> Result<IdentityExemption, String> {
            let row = strict_json_object(value, &context)?;
            strict_json_keys(row, &["path", "symbol", "reason", "covered_by"], &context)?;
            let string = |key: &str| {
                strict_json_field(row, key, &context)
                    .and_then(|value| strict_json_string(value, &format!("{context} {key}")))
            };
            let path = string("path")?;
            let symbol = string("symbol")?;
            let reason = string("reason")?;
            let covered_by = string("covered_by")?;
            if !safe_relative(path) || !authority_symbol_is_canonical(symbol) {
                return Err(format!(
                    "{context} target {path}#{symbol} is unsafe/noncanonical"
                ));
            }
            if reason.is_empty()
                || (covered_by != "none"
                    && (!covered_by.contains(':') || covered_by.chars().any(char::is_whitespace)))
            {
                return Err(format!(
                    "{context} {path}#{symbol} has a noncanonical reason/covered_by pair"
                ));
            }
            Ok(IdentityExemption {
                path: path.to_string(),
                symbol: symbol.to_string(),
                reason: reason.to_string(),
                covered_by: covered_by.to_string(),
            })
        })();
        match parsed {
            Ok(exemption) => exemptions.push(exemption),
            Err(detail) => violations.push(identity_violation("<repo>", detail)),
        }
    }
    external_owners.sort_by(|left, right| {
        (&left.id, &left.path, &left.symbol).cmp(&(&right.id, &right.path, &right.symbol))
    });
    exemptions.sort_by(|left, right| (&left.path, &left.symbol).cmp(&(&right.path, &right.symbol)));
    for pair in external_owners.windows(2) {
        if pair[0] == pair[1] || pair[0].id == pair[1].id {
            violations.push(identity_violation(
                "<repo>",
                format!(
                    "{AUTHORITY_FILE} contains duplicate external owner {:?}",
                    pair[1].id
                ),
            ));
        }
    }
    for pair in exemptions.windows(2) {
        if pair[0].path == pair[1].path && pair[0].symbol == pair[1].symbol {
            violations.push(identity_violation(
                "<repo>",
                format!(
                    "{AUTHORITY_FILE} contains duplicate exemption {}#{}",
                    pair[1].path, pair[1].symbol
                ),
            ));
        }
    }
    if root.join(".git").exists() {
        let pinned = REQUIRED_IDENTITY_IDS
            .iter()
            .map(|id| (*id).to_string())
            .collect::<BTreeSet<_>>();
        for id in pinned.difference(&required_ids) {
            violations.push(identity_violation(
                "<repo>",
                format!(
                    "{AUTHORITY_FILE} removed pinned identity authority {id:?}; retained authorities require an explicit migration and gate update"
                ),
            ));
        }
        for id in required_ids.difference(&pinned) {
            violations.push(identity_violation(
                "<repo>",
                format!(
                    "{AUTHORITY_FILE} adds identity authority {id:?} without updating the independent REQUIRED_IDENTITY_IDS gate baseline"
                ),
            ));
        }
    }
    if violations.is_empty() {
        Ok(AuthorityManifest {
            required_ids,
            external_owners,
            exemptions,
        })
    } else {
        Err(violations)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScriptDialect {
    Shell,
    Python,
}

impl ScriptDialect {
    const fn name(self) -> &'static str {
        match self {
            Self::Shell => "shell",
            Self::Python => "Python",
        }
    }
}

fn interpreter_dialect(word: &str) -> Option<ScriptDialect> {
    let executable = word.rsplit('/').next().unwrap_or(word);
    if matches!(executable, "sh" | "bash" | "dash" | "ksh" | "zsh") {
        Some(ScriptDialect::Shell)
    } else if executable == "python"
        || executable == "python3"
        || executable.strip_prefix("python3.").is_some_and(|version| {
            !version.is_empty()
                && version
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || byte == b'.')
        })
    {
        Some(ScriptDialect::Python)
    } else {
        None
    }
}

fn script_dialect(path: &str, text: &str) -> Option<ScriptDialect> {
    match Path::new(path).extension().and_then(|value| value.to_str()) {
        Some("sh") => return Some(ScriptDialect::Shell),
        Some("py") => return Some(ScriptDialect::Python),
        _ => {}
    }
    let shebang = text.lines().next()?.strip_prefix("#!")?.trim();
    let mut words = shebang.split_ascii_whitespace();
    let first = words.next()?;
    if first.rsplit('/').next() != Some("env") {
        return interpreter_dialect(first);
    }
    for word in words {
        if word == "-S" || word.starts_with('-') || shell_assignment_word(word) {
            continue;
        }
        return interpreter_dialect(word);
    }
    None
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ScriptStructureKind {
    UnterminatedQuote {
        dialect: ScriptDialect,
        delimiter: char,
    },
    UnterminatedTripleString {
        delimiter: &'static str,
    },
    UnterminatedHeredoc {
        delimiter: String,
    },
    AmbiguousHeredocExecution {
        delimiter: String,
    },
    IncompleteFunctionScope {
        dialect: ScriptDialect,
        symbol: Option<String>,
        expected: &'static str,
    },
    IncompleteFStringReplacement,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ScriptStructureError {
    opening_offset: usize,
    kind: ScriptStructureKind,
}

impl ScriptStructureError {
    fn shifted(mut self, offset: usize) -> Self {
        self.opening_offset = self.opening_offset.saturating_add(offset);
        self
    }

    fn describe(&self) -> String {
        match &self.kind {
            ScriptStructureKind::UnterminatedQuote { dialect, delimiter } => format!(
                "unterminated {} quote opened with {delimiter:?}",
                dialect.name()
            ),
            ScriptStructureKind::UnterminatedTripleString { delimiter } => {
                format!("unterminated Python triple string opened with {delimiter:?}")
            }
            ScriptStructureKind::UnterminatedHeredoc { delimiter } => {
                format!("unterminated heredoc {delimiter:?}")
            }
            ScriptStructureKind::AmbiguousHeredocExecution { delimiter } => format!(
                "identity-bearing heredoc {delimiter:?} has no unambiguous shell or Python execution context"
            ),
            ScriptStructureKind::IncompleteFunctionScope {
                dialect,
                symbol,
                expected,
            } => format!(
                "incomplete {} function scope{}; expected {expected}",
                dialect.name(),
                symbol
                    .as_deref()
                    .map_or_else(String::new, |symbol| format!(" {symbol:?}"))
            ),
            ScriptStructureKind::IncompleteFStringReplacement => {
                "incomplete Python f-string replacement expression; expected a closing '}'"
                    .to_string()
            }
        }
    }
}

type ScriptResult<T> = Result<T, ScriptStructureError>;

#[derive(Debug, Clone, PartialEq, Eq)]
struct ScriptBlock<'a> {
    symbol: String,
    text: &'a str,
    dialect: ScriptDialect,
    start: usize,
}

fn script_structure_detail(path: &str, text: &str, error: &ScriptStructureError) -> String {
    let offset = error.opening_offset.min(text.len());
    let prefix = &text[..offset];
    let line = prefix.bytes().filter(|byte| *byte == b'\n').count() + 1;
    let column = prefix
        .rsplit('\n')
        .next()
        .map_or(1, |line| line.chars().count() + 1);
    format!(
        "identity discovery refused malformed script {path} at line {line}, column {column}: {}",
        error.describe()
    )
}

fn python_signature_colon(code: &str, opening: usize) -> Option<usize> {
    let bytes = code.as_bytes();
    let mut stack = vec![b')'];
    let mut index = opening + 1;
    while let Some(byte) = bytes.get(index).copied() {
        match byte {
            b'(' => stack.push(b')'),
            b'[' => stack.push(b']'),
            b'{' => stack.push(b'}'),
            b')' | b']' | b'}' => {
                if stack.pop() != Some(byte) {
                    return None;
                }
                if stack.is_empty() {
                    index += 1;
                    break;
                }
            }
            _ => {}
        }
        index += 1;
    }
    if !stack.is_empty() {
        return None;
    }
    while bytes.get(index).is_some_and(u8::is_ascii_whitespace) {
        index += 1;
    }
    if bytes.get(index..index + 2) == Some(b"->") {
        index += 2;
        let mut annotation = Vec::new();
        while let Some(byte) = bytes.get(index).copied() {
            match byte {
                b'(' => annotation.push(b')'),
                b'[' => annotation.push(b']'),
                b'{' => annotation.push(b'}'),
                b')' | b']' | b'}' => {
                    if annotation.pop() != Some(byte) {
                        return None;
                    }
                }
                b':' if annotation.is_empty() => return Some(index),
                _ => {}
            }
            index += 1;
        }
        None
    } else {
        (bytes.get(index) == Some(&b':')).then_some(index)
    }
}

fn python_decorator_start(
    projection_lines: &[&str],
    offsets: &[usize],
    definition_line: usize,
    indentation: usize,
) -> usize {
    let mut start_line = definition_line;
    let mut line_index = definition_line;
    while line_index > 0 {
        line_index -= 1;
        let line = projection_lines[line_index];
        let trimmed = line.trim_start();
        if trimmed.trim().is_empty() {
            break;
        }
        let candidate_indentation = line.len() - trimmed.len();
        if candidate_indentation < indentation {
            break;
        }
        if candidate_indentation == indentation && trimmed.starts_with('@') {
            start_line = line_index;
            continue;
        }
        if candidate_indentation == indentation
            && !trimmed
                .trim()
                .bytes()
                .all(|byte| matches!(byte, b')' | b']' | b'}' | b','))
        {
            break;
        }
    }
    offsets[start_line]
}

fn python_function_blocks<'a>(path: &str, text: &'a str) -> ScriptResult<Vec<ScriptBlock<'a>>> {
    let projection = executable_script_views(path, text)?.0;
    let lines = projection.split_inclusive('\n').collect::<Vec<_>>();
    let source_lines = text.split_inclusive('\n').collect::<Vec<_>>();
    let mut offsets = Vec::with_capacity(lines.len() + 1);
    let mut offset = 0_usize;
    for line in &lines {
        offsets.push(offset);
        offset += line.len();
    }
    offsets.push(offset);

    let mut blocks = Vec::new();
    for (line_index, line) in lines.iter().enumerate() {
        let trimmed = line.trim_start();
        let Some(rest) = trimmed
            .strip_prefix("def ")
            .or_else(|| trimmed.strip_prefix("async def "))
        else {
            continue;
        };
        let Some((symbol, _)) = rest.split_once('(') else {
            return Err(ScriptStructureError {
                opening_offset: offsets[line_index] + line.len() - trimmed.len(),
                kind: ScriptStructureKind::IncompleteFunctionScope {
                    dialect: ScriptDialect::Python,
                    symbol: None,
                    expected: "a canonical function name followed by '('",
                },
            });
        };
        let symbol = symbol.trim();
        if !canonical_symbol(symbol) {
            continue;
        }
        let definition_start = offsets[line_index] + line.len() - trimmed.len();
        let opening = definition_start
            + trimmed
                .find('(')
                .expect("a split_once match retains its opening parenthesis");
        let Some(colon) = python_signature_colon(&projection, opening) else {
            return Err(ScriptStructureError {
                opening_offset: definition_start,
                kind: ScriptStructureKind::IncompleteFunctionScope {
                    dialect: ScriptDialect::Python,
                    symbol: Some(symbol.to_string()),
                    expected: "a balanced closing ')' and ':' after any return annotation",
                },
            });
        };
        let indentation = line.len() - trimmed.len();
        let header_line = offsets[..lines.len()]
            .partition_point(|start| *start <= colon)
            .saturating_sub(1);
        let inline_suite = !projection[colon + 1..offsets[header_line + 1]]
            .trim()
            .is_empty();
        let mut end_line = header_line + 1;
        let mut block_end = offsets[header_line + 1];
        let mut has_indented_suite = false;
        while !inline_suite && end_line < lines.len() {
            let candidate = source_lines[end_line];
            let projected_candidate = lines[end_line];
            let candidate_trimmed = candidate.trim_start();
            let projected_trimmed = projected_candidate.trim_start();
            let candidate_indentation = candidate.len() - candidate_trimmed.len();
            if candidate_trimmed.starts_with('#') {
                if candidate_indentation <= indentation {
                    break;
                }
                block_end = offsets[end_line + 1];
                end_line += 1;
                continue;
            }
            if projected_trimmed.trim().is_empty() {
                end_line += 1;
                continue;
            }
            if candidate_indentation <= indentation {
                break;
            }
            has_indented_suite = true;
            block_end = offsets[end_line + 1];
            end_line += 1;
        }
        if !inline_suite && !has_indented_suite {
            return Err(ScriptStructureError {
                opening_offset: offsets[line_index] + line.len() - trimmed.len(),
                kind: ScriptStructureKind::IncompleteFunctionScope {
                    dialect: ScriptDialect::Python,
                    symbol: Some(symbol.to_string()),
                    expected: "an inline or indented function suite",
                },
            });
        }
        let block_start = python_decorator_start(&lines, &offsets, line_index, indentation);
        blocks.push(ScriptBlock {
            symbol: symbol.to_string(),
            text: &text[block_start..block_end],
            dialect: ScriptDialect::Python,
            start: block_start,
        });
    }
    Ok(blocks)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ShellHeredoc {
    delimiter: String,
    strip_tabs: bool,
    operator_start: usize,
    operator_end: usize,
}

fn shell_heredoc_word(command: &str, mut index: usize) -> Option<(String, usize)> {
    let bytes = command.as_bytes();
    let mut delimiter = Vec::new();
    let mut quote = None;
    let mut saw_word = false;
    while index < bytes.len() {
        let byte = bytes[index];
        if let Some(quote_delimiter) = quote {
            if byte == quote_delimiter {
                quote = None;
                saw_word = true;
                index += 1;
            } else if byte == b'\\' && quote_delimiter == b'"' {
                let escaped = *bytes.get(index + 1)?;
                if matches!(escaped, b'$' | b'`' | b'"' | b'\\' | b'\n') {
                    if escaped != b'\n' {
                        delimiter.push(escaped);
                    }
                } else {
                    delimiter.extend([byte, escaped]);
                }
                saw_word = true;
                index += 2;
            } else {
                delimiter.push(byte);
                saw_word = true;
                index += 1;
            }
            continue;
        }
        match byte {
            b'\'' | b'"' => {
                quote = Some(byte);
                saw_word = true;
                index += 1;
            }
            b'\\' => {
                let escaped = *bytes.get(index + 1)?;
                if escaped != b'\n' {
                    delimiter.push(escaped);
                }
                saw_word = true;
                index += 2;
            }
            byte if byte.is_ascii_whitespace()
                || matches!(byte, b';' | b'|' | b'&' | b'(' | b')' | b'<' | b'>') =>
            {
                break;
            }
            _ => {
                delimiter.push(byte);
                saw_word = true;
                index += 1;
            }
        }
    }
    if quote.is_some() || !saw_word {
        return None;
    }
    String::from_utf8(delimiter)
        .ok()
        .map(|delimiter| (delimiter, index))
}

fn shell_heredocs(command: &str) -> Vec<ShellHeredoc> {
    let bytes = command.as_bytes();
    let mut heredocs = Vec::new();
    let mut index = 0_usize;
    let mut quote = None;
    let mut arithmetic_depth = 0_usize;
    while index < bytes.len() {
        let byte = bytes[index];
        if let Some(delimiter) = quote {
            if byte == b'\\' && delimiter == b'"' {
                index = (index + 2).min(bytes.len());
            } else {
                index += 1;
                if byte == delimiter {
                    quote = None;
                }
            }
            continue;
        }
        if arithmetic_depth > 0 {
            match byte {
                b'\\' => index = (index + 2).min(bytes.len()),
                b'\'' | b'"' => {
                    quote = Some(byte);
                    index += 1;
                }
                b'(' => {
                    arithmetic_depth += 1;
                    index += 1;
                }
                b')' => {
                    arithmetic_depth -= 1;
                    index += 1;
                }
                _ => index += 1,
            }
            continue;
        }
        match byte {
            b'\\' => index = (index + 2).min(bytes.len()),
            b'\'' | b'"' => {
                quote = Some(byte);
                index += 1;
            }
            b'$' if bytes
                .get(index + 1..index + 3)
                .is_some_and(|candidate| candidate == b"((") =>
            {
                arithmetic_depth = 2;
                index += 3;
            }
            b'(' if bytes.get(index + 1) == Some(&b'(') => {
                arithmetic_depth = 2;
                index += 2;
            }
            b'#' if index == 0
                || bytes[index - 1].is_ascii_whitespace()
                || matches!(bytes[index - 1], b';' | b'|' | b'&' | b'(') =>
            {
                while index < bytes.len() && bytes[index] != b'\n' {
                    index += 1;
                }
            }
            b'<' if (index == 0 || bytes[index - 1] != b'<')
                && bytes.get(index + 1) == Some(&b'<')
                && bytes.get(index + 2) != Some(&b'<') =>
            {
                let operator_start = index;
                index += 2;
                let strip_tabs = bytes.get(index) == Some(&b'-');
                if strip_tabs {
                    index += 1;
                }
                while bytes
                    .get(index)
                    .is_some_and(|byte| matches!(byte, b' ' | b'\t'))
                {
                    index += 1;
                }
                let Some((delimiter, operator_end)) = shell_heredoc_word(command, index) else {
                    continue;
                };
                index = operator_end;
                heredocs.push(ShellHeredoc {
                    delimiter,
                    strip_tabs,
                    operator_start,
                    operator_end,
                });
            }
            _ => index += 1,
        }
    }
    heredocs
}

fn shell_function_signature(line: &str) -> Option<(String, Option<usize>)> {
    let trimmed = line.trim_start();
    let (symbol, rest) = if let Some(after_keyword) = trimmed.strip_prefix("function ") {
        let after_keyword = after_keyword.trim_start();
        let symbol_end = after_keyword
            .find(|character: char| {
                character.is_ascii_whitespace() || matches!(character, '(' | '{')
            })
            .unwrap_or(after_keyword.len());
        let symbol = &after_keyword[..symbol_end];
        let mut rest = after_keyword[symbol_end..].trim_start();
        if let Some(after_parens) = rest.strip_prefix("()") {
            rest = after_parens.trim_start();
        }
        (symbol, rest)
    } else {
        let (symbol, rest) = trimmed.split_once("()")?;
        (symbol.trim(), rest)
    };
    if !canonical_symbol(symbol) {
        return None;
    }
    if rest.trim().is_empty() {
        return Some((symbol.to_string(), None));
    }
    let brace = rest.find('{')?;
    if !rest[..brace].trim().is_empty() {
        return None;
    }
    let opening = rest.as_ptr() as usize - line.as_ptr() as usize + brace;
    Some((symbol.to_string(), Some(opening)))
}

fn shell_braced_block_end(text: &str, opening_brace: usize, symbol: &str) -> ScriptResult<usize> {
    let bytes = text.as_bytes();
    if bytes.get(opening_brace) != Some(&b'{') {
        return Err(ScriptStructureError {
            opening_offset: opening_brace.min(text.len()),
            kind: ScriptStructureKind::IncompleteFunctionScope {
                dialect: ScriptDialect::Shell,
                symbol: Some(symbol.to_string()),
                expected: "an opening '{'",
            },
        });
    }
    let mut index = opening_brace;
    let mut depth = 0_usize;
    let mut quote = None::<(u8, usize)>;
    let mut in_comment = false;
    let mut at_line_start = false;
    let mut heredocs = VecDeque::<(ShellHeredoc, usize)>::new();
    let mut logical_command_start = opening_brace;
    let mut scope_closed = false;
    while index < bytes.len() {
        if at_line_start && let Some((heredoc, _)) = heredocs.front() {
            let line_end = text[index..]
                .find('\n')
                .map_or(text.len(), |relative| index + relative);
            let mut line = &text[index..line_end];
            if heredoc.strip_tabs {
                line = line.trim_start_matches('\t');
            }
            index = (line_end + usize::from(line_end < text.len())).min(text.len());
            if line.trim_end_matches('\r') == heredoc.delimiter {
                heredocs.pop_front();
            }
            at_line_start = true;
            if heredocs.is_empty() {
                logical_command_start = index;
            }
            if heredocs.is_empty() && scope_closed {
                return Ok(index);
            }
            continue;
        }

        let byte = bytes[index];
        if in_comment {
            index += 1;
            if byte == b'\n' {
                in_comment = false;
                let logical_command = &text[logical_command_start..index - 1];
                if !shell_line_continues(logical_command) {
                    heredocs.extend(shell_heredocs(logical_command).into_iter().map(|heredoc| {
                        let opening = logical_command_start + heredoc.operator_start;
                        (heredoc, opening)
                    }));
                    logical_command_start = index;
                    if heredocs.is_empty() && scope_closed {
                        return Ok(index - 1);
                    }
                }
                at_line_start = true;
            }
            continue;
        }
        if let Some((delimiter, _)) = quote {
            if byte == b'\\' && delimiter == b'"' {
                index = (index + 2).min(bytes.len());
            } else {
                index += 1;
                if byte == delimiter {
                    quote = None;
                }
            }
            continue;
        }
        match byte {
            b'\\' => index = (index + 2).min(bytes.len()),
            b'\'' | b'"' => {
                quote = Some((byte, index));
                index += 1;
            }
            b'#' if index == 0
                || bytes[index - 1].is_ascii_whitespace()
                || matches!(bytes[index - 1], b';' | b'|' | b'&' | b'(') =>
            {
                in_comment = true;
                index += 1;
            }
            b'{' if !scope_closed => {
                depth += 1;
                index += 1;
            }
            b'}' if !scope_closed => {
                if depth == 0 {
                    return Err(ScriptStructureError {
                        opening_offset: index,
                        kind: ScriptStructureKind::IncompleteFunctionScope {
                            dialect: ScriptDialect::Shell,
                            symbol: Some(symbol.to_string()),
                            expected: "a balanced function body",
                        },
                    });
                }
                depth -= 1;
                index += 1;
                if depth == 0 {
                    let line_end = text[index..]
                        .find('\n')
                        .map_or(text.len(), |relative| index + relative);
                    let logical_command = &text[logical_command_start..line_end];
                    if shell_heredocs(logical_command).is_empty() {
                        return Ok(index);
                    }
                    scope_closed = true;
                }
            }
            b'\n' => {
                let logical_command = &text[logical_command_start..index];
                if !shell_line_continues(logical_command) {
                    heredocs.extend(shell_heredocs(logical_command).into_iter().map(|heredoc| {
                        let opening = logical_command_start + heredoc.operator_start;
                        (heredoc, opening)
                    }));
                    logical_command_start = index + 1;
                    if heredocs.is_empty() && scope_closed {
                        return Ok(index);
                    }
                }
                at_line_start = true;
                index += 1;
            }
            _ => {
                at_line_start = false;
                index += 1;
            }
        }
    }
    if heredocs.is_empty() {
        let logical_command = &text[logical_command_start..];
        heredocs.extend(shell_heredocs(logical_command).into_iter().map(|heredoc| {
            let opening = logical_command_start + heredoc.operator_start;
            (heredoc, opening)
        }));
    }
    if let Some((heredoc, opening_offset)) = heredocs.front() {
        return Err(ScriptStructureError {
            opening_offset: *opening_offset,
            kind: ScriptStructureKind::UnterminatedHeredoc {
                delimiter: heredoc.delimiter.clone(),
            },
        });
    }
    if let Some((delimiter, opening_offset)) = quote {
        return Err(ScriptStructureError {
            opening_offset,
            kind: ScriptStructureKind::UnterminatedQuote {
                dialect: ScriptDialect::Shell,
                delimiter: char::from(delimiter),
            },
        });
    }
    Err(ScriptStructureError {
        opening_offset: opening_brace,
        kind: ScriptStructureKind::IncompleteFunctionScope {
            dialect: ScriptDialect::Shell,
            symbol: Some(symbol.to_string()),
            expected: "a closing '}'",
        },
    })
}

fn shell_function_blocks(text: &str) -> ScriptResult<Vec<(String, &str)>> {
    let heredoc_projection = mask_non_executable_heredocs(text)?;
    let projection = script_views(ScriptDialect::Shell, &heredoc_projection.masked)?.0;
    let mut blocks = Vec::new();
    for embedded in heredoc_projection
        .embedded
        .iter()
        .filter(|embedded| embedded.dialect == ScriptDialect::Shell)
    {
        let end = embedded.start + embedded.code.len();
        blocks.extend(shell_function_blocks(&text[embedded.start..end])?);
    }
    let mut offset = 0_usize;
    while offset < text.len() {
        let line_end = text[offset..]
            .find('\n')
            .map_or(text.len(), |relative| offset + relative);
        let projected_line = &projection[offset..line_end];
        let next_line = (line_end + usize::from(line_end < text.len())).min(text.len());
        if let Some((symbol, opening_in_line)) = shell_function_signature(projected_line) {
            let opening = opening_in_line.map(|opening| offset + opening).or_else(|| {
                let mut candidate_start = next_line;
                while candidate_start < text.len() {
                    let candidate_end = text[candidate_start..]
                        .find('\n')
                        .map_or(text.len(), |relative| candidate_start + relative);
                    let candidate = &projection[candidate_start..candidate_end];
                    let trimmed = candidate.trim_start();
                    if trimmed.is_empty() || trimmed.starts_with('#') {
                        candidate_start = (candidate_end + usize::from(candidate_end < text.len()))
                            .min(text.len());
                        continue;
                    }
                    let after = trimmed.strip_prefix('{')?.trim_start();
                    if !after.is_empty() && !after.starts_with('#') {
                        return None;
                    }
                    return Some(candidate_start + candidate.len() - trimmed.len());
                }
                None
            });
            let Some(opening) = opening else {
                return Err(ScriptStructureError {
                    opening_offset: offset + projected_line.len()
                        - projected_line.trim_start().len(),
                    kind: ScriptStructureKind::IncompleteFunctionScope {
                        dialect: ScriptDialect::Shell,
                        symbol: Some(symbol),
                        expected: "an opening '{'",
                    },
                });
            };
            let end = shell_braced_block_end(text, opening, &symbol)?;
            blocks.push((symbol, &text[offset..end]));
            // Continue through the validated block so executable shell heredocs
            // and nested shell function scopes retain their own exact owners.
            offset = next_line;
            continue;
        }
        offset = next_line;
    }
    blocks.sort_by(|left, right| {
        (left.1.as_ptr() as usize, &left.0).cmp(&(right.1.as_ptr() as usize, &right.0))
    });
    blocks.dedup_by(|left, right| left.1.as_ptr() == right.1.as_ptr() && left.0 == right.0);
    Ok(blocks)
}

fn script_has_function_signature(path: &str, text: &str) -> ScriptResult<bool> {
    let dialect = script_dialect(path, text);
    if dialect == Some(ScriptDialect::Python) {
        return Ok(!python_function_blocks(path, text)?.is_empty());
    }
    let projection = executable_script_views(path, text)?.0;
    Ok(projection
        .lines()
        .any(|line| shell_function_signature(line).is_some())
        || dialect == Some(ScriptDialect::Shell) && !python_function_blocks(path, text)?.is_empty())
}

fn primary_script_blocks<'a>(
    path: &str,
    text: &'a str,
    symbol: &str,
) -> ScriptResult<Vec<ScriptBlock<'a>>> {
    if script_dialect(path, text) == Some(ScriptDialect::Python) {
        return Ok(python_function_blocks(path, text)?
            .into_iter()
            .filter(|block| block.symbol == symbol)
            .collect());
    }
    Ok(shell_function_blocks(text)?
        .into_iter()
        .filter_map(|(candidate, block)| {
            (candidate == symbol).then(|| ScriptBlock {
                symbol: candidate,
                text: block,
                dialect: ScriptDialect::Shell,
                start: block.as_ptr() as usize - text.as_ptr() as usize,
            })
        })
        .collect())
}

fn script_symbol_blocks<'a>(
    path: &str,
    text: &'a str,
    symbol: &str,
) -> ScriptResult<Vec<ScriptBlock<'a>>> {
    let mut blocks = Vec::new();
    let dialect = script_dialect(path, text);
    if dialect == Some(ScriptDialect::Shell) {
        blocks.extend(
            shell_function_blocks(text)?
                .into_iter()
                .filter_map(|(candidate, block)| {
                    (candidate == symbol).then(|| ScriptBlock {
                        symbol: candidate,
                        text: block,
                        dialect: ScriptDialect::Shell,
                        start: block.as_ptr() as usize - text.as_ptr() as usize,
                    })
                }),
        );
    }
    if dialect.is_some() {
        blocks.extend(
            python_function_blocks(path, text)?
                .into_iter()
                .filter(|block| block.symbol == symbol),
        );
    }
    Ok(blocks)
}

fn script_block_views(_path: &str, block: &ScriptBlock<'_>) -> ScriptResult<(String, String)> {
    let views = match block.dialect {
        ScriptDialect::Shell => shell_executable_script_views(block.text),
        ScriptDialect::Python => script_views(ScriptDialect::Python, block.text),
    };
    views.map_err(|error| error.shifted(block.start))
}

fn external_exemption_schema_bytes(
    root: &Path,
    exemption: &IdentityExemption,
) -> Result<Vec<u8>, String> {
    let path = checked_repo_file(root, &exemption.path, "external exemption source")?;
    let text = read_repo_utf8(root, &exemption.path, "external exemption source")?;
    if exemption.symbol == "<script>" {
        return Ok(text.into_bytes());
    }
    if path.extension().is_some_and(|extension| extension == "rs") {
        return normalized_rust_function_closure(&text, [exemption.symbol.clone()]).map_err(
            |detail| {
                format!(
                    "external exemption {}#{} has an invalid function closure: {detail}",
                    exemption.path, exemption.symbol
                )
            },
        );
    }
    let blocks = script_symbol_blocks(&exemption.path, &text, &exemption.symbol)
        .map_err(|error| script_structure_detail(&exemption.path, &text, &error))?;
    let [block] = blocks.as_slice() else {
        return Err(format!(
            "external exemption {}#{} resolves to {} script blocks",
            exemption.path,
            exemption.symbol,
            blocks.len()
        ));
    };
    Ok(block.text.as_bytes().to_vec())
}

fn exemption_schema_fingerprint(
    root: &Path,
    exemption: &IdentityExemption,
) -> Result<String, String> {
    let mut payload = Vec::new();
    let schema_bytes = external_exemption_schema_bytes(root, exemption)?;
    for part in [
        exemption.path.as_bytes(),
        exemption.symbol.as_bytes(),
        exemption.reason.as_bytes(),
        exemption.covered_by.as_bytes(),
        schema_bytes.as_slice(),
    ] {
        fingerprint_part(&mut payload, part);
    }
    Ok(format!(
        "v1-{}",
        schema_fingerprint_hex(&schema_fingerprint_digest(&payload))
    ))
}

/// A writer may use platform branches, standard formatting and process-local
/// state when its complete, dependency-free Rust source unit is the authority.
/// This admission is limited to the two known constellation writers.
fn constellation_writer_source_unit(
    root: &Path,
    owner: &ExternalOwner,
    text: &str,
) -> Result<Vec<u8>, String> {
    let (path, symbol, domain_const, version_const) = match owner.id.as_str() {
        "xtask:constellation-bootstrap-provenance" => (
            "xtask/src/bootstrap_provenance.rs",
            "write_bootstrap_provenance",
            "BOOTSTRAP_PROVENANCE_WRITER_IDENTITY_DOMAIN",
            "BOOTSTRAP_PROVENANCE_WRITER_IDENTITY_VERSION",
        ),
        "xtask:constellation-lock" => (
            "xtask/src/constellation_lock_writer.rs",
            "write_constellation_lock",
            "CONSTELLATION_LOCK_WRITER_IDENTITY_DOMAIN",
            "CONSTELLATION_LOCK_WRITER_IDENTITY_VERSION",
        ),
        _ => return Err("rust_source_unit is reserved for the constellation writer owners".into()),
    };
    if owner.path != path || owner.symbol != symbol {
        return Err(format!("the isolated writer must be {path}#{symbol}"));
    }

    let manifest = read_repo_utf8(
        root,
        "tools/constellation-writers/Cargo.toml",
        "writer manifest",
    )?;
    let manifest_lines = manifest
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .collect::<Vec<_>>();
    if manifest_lines
        != [
            "[package]",
            "name = \"frankensim-constellation-writers\"",
            "version = \"0.0.1\"",
            "edition = \"2021\"",
            "publish = false",
            "build = false",
            "[workspace]",
        ]
    {
        return Err(
            "the writer package must be a dependency-free Rust 2021 library without a build script"
                .into(),
        );
    }
    let library = read_repo_utf8(
        root,
        "tools/constellation-writers/src/lib.rs",
        "writer library root",
    )?;
    let canonical_library = r#"
        #![forbid(unsafe_code)]
        #![cfg_attr(windows, feature(windows_by_handle))]
        #[path = "../../../xtask/src/bootstrap_provenance.rs"]
        pub mod bootstrap_provenance;
        #[path = "../../../xtask/src/constellation_lock_writer.rs"]
        pub mod constellation_lock_writer;
    "#;
    if rust_authority_tokens(&library)?
        .iter()
        .map(|token| token.text)
        .ne(rust_authority_tokens(canonical_library)?
            .iter()
            .map(|token| token.text))
    {
        return Err(
            "the writer library root must contain only its two declared source modules".into(),
        );
    }

    validate_constellation_writer_module(text)?;
    let index = RustSourceIndex::new(text);
    if !index
        .functions
        .get(symbol)
        .is_some_and(|matches| matches.len() == 1)
    {
        return Err(format!(
            "the source unit must declare exactly one writer function {symbol:?}"
        ));
    }
    let scopes = rust_owner_scopes(text, "mod", rust_module_owner);
    if source_const_str_with_scopes(text, domain_const, &scopes) != Some(owner.domain.as_str())
        || source_const_u32_with_scopes(text, version_const, &scopes) != Some(owner.version)
    {
        return Err(format!(
            "the writer must declare the exact domain and version in {domain_const}/{version_const}"
        ));
    }

    let toolchain = read_repo_utf8(
        root,
        "rust-toolchain.toml",
        "writer standard library toolchain",
    )?;
    let mut producer = Vec::new();
    for (label, bytes) in [
        ("constellation-rust-source-unit.v1", text.as_bytes()),
        ("writer-manifest", manifest.as_bytes()),
        ("writer-library", library.as_bytes()),
        ("writer-toolchain", toolchain.as_bytes()),
    ] {
        fingerprint_part(&mut producer, label.as_bytes());
        fingerprint_part(&mut producer, bytes);
    }
    Ok(producer)
}

fn validate_constellation_writer_module(text: &str) -> Result<(), String> {
    if rust_authority_contains_raw_identifier(text)? {
        return Err("raw identifiers are outside isolated writer source authority".into());
    }
    let tokens = rust_authority_tokens(text)?;
    let (pairs, depth) = rust_authority_delimiters(&tokens)?;
    let token = |index: usize| tokens.get(index).map(|value| value.text).unwrap_or("");
    let test_modules = tokens
        .windows(10)
        .enumerate()
        .filter_map(|(start, group)| {
            let shapes = ["#", "[", "cfg", "(", "test", ")", "]", "mod", "tests", "{"];
            (depth[start] == 0 && group.iter().map(|value| value.text).eq(shapes))
                .then(|| pairs[start + 9].map(|end| start + 10..end))
                .flatten()
        })
        .collect::<Vec<_>>();
    for (index, current) in tokens.iter().enumerate() {
        if token(index + 1) == "!"
            && matches!(token(index + 2), "(" | "[" | "{")
            && canonical_symbol(current.text)
            && !matches!(
                current.text,
                "assert" | "assert_eq" | "debug_assert" | "format" | "vec" | "write" | "writeln"
            )
        {
            return Err(format!("unsupported writer macro {:?}", current.text));
        }
        match current.text {
            "#" if token(index + 1) == "["
                && !matches!(token(index + 2), "cfg" | "derive" | "test") =>
            {
                return Err(format!(
                    "unsupported writer attribute {:?}",
                    token(index + 2)
                ));
            }
            "#" if token(index + 1) == "!" => {
                return Err("inner writer attributes are unsupported".into());
            }
            "mod" if token(index + 2) == ";" => {
                return Err("an isolated writer cannot declare an out-of-line module".into());
            }
            "crate" | "super" if token(index + 1) == ":" && token(index + 2) == ":" => {
                let imports_tests_parent = current.text == "super"
                    && index
                        .checked_sub(1)
                        .is_some_and(|previous| token(previous) == "use")
                    && token(index + 3) == "*"
                    && token(index + 4) == ";"
                    && test_modules.iter().any(|range| range.contains(&index));
                if !imports_tests_parent {
                    return Err("an isolated writer cannot reference another crate module".into());
                }
            }
            "extern" | "macro_rules" | "include" | "include_str" | "include_bytes"
            | "option_env" => {
                return Err(format!(
                    "unsupported external writer authority {:?}",
                    current.text
                ));
            }
            "use" => {
                for (offset, imported) in tokens[index + 1..]
                    .iter()
                    .take_while(|value| value.text != ";")
                    .enumerate()
                {
                    if imported.text == "as" && token(index + offset + 2) != "_" {
                        return Err("an isolated writer cannot alias imports".into());
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn external_owner_schema_fingerprint(
    root: &Path,
    owner: &ExternalOwner,
    exemptions: &[IdentityExemption],
) -> Result<String, String> {
    let path = checked_repo_file(root, &owner.path, "external owner source")?;
    let text = read_repo_utf8(root, &owner.path, "external owner source")?;
    let is_rust = path.extension().is_some_and(|extension| extension == "rs");
    let (producer, producer_block) = if owner.rust_source_unit {
        (
            constellation_writer_source_unit(root, owner, &text).map_err(|detail| {
                format!(
                    "external owner {} has an invalid source unit: {detail}",
                    owner.id
                )
            })?,
            None,
        )
    } else if owner.symbol == "<script>" && !is_rust {
        (text.as_bytes().to_vec(), None)
    } else if is_rust {
        (
            normalized_rust_function_closure_with_symbols(
                &text,
                [owner.symbol.clone()],
                &owner.authorities,
            )
            .map(|(bytes, _)| bytes)
            .map_err(|detail| {
                format!(
                    "external owner {} target {}#{} has an invalid function closure: {detail}",
                    owner.id, owner.path, owner.symbol
                )
            })?,
            None,
        )
    } else {
        // CI shell functions commonly embed Python heredocs whose helpers are
        // part of the exact producer closure. Keep the entire outer function
        // block so nested-language helpers cannot move invisibly.
        let blocks = primary_script_blocks(&owner.path, &text, &owner.symbol)
            .map_err(|error| script_structure_detail(&owner.path, &text, &error))?;
        let [block] = blocks.as_slice() else {
            return Err(format!(
                "external owner {} target {}#{} resolves to {} primary script blocks",
                owner.id,
                owner.path,
                owner.symbol,
                blocks.len()
            ));
        };
        (
            block.text.as_bytes().to_vec(),
            Some((block.dialect, block.start)),
        )
    };
    let domain_is_bound = if is_rust {
        producer
            .windows(owner.domain.len())
            .any(|window| window == owner.domain.as_bytes())
    } else {
        let producer_text = std::str::from_utf8(&producer).map_err(|error| {
            format!(
                "external owner {} target {}#{} producer is not UTF-8: {error}",
                owner.id, owner.path, owner.symbol
            )
        })?;
        let views = match producer_block {
            Some((ScriptDialect::Python, start)) => {
                script_views(ScriptDialect::Python, producer_text)
                    .map_err(|error| error.shifted(start))
            }
            _ => executable_script_views(&owner.path, producer_text)
                .map_err(|error| error.shifted(producer_block.map_or(0, |(_, start)| start))),
        };
        let (code, source) =
            views.map_err(|error| script_structure_detail(&owner.path, &text, &error))?;
        script_declared_domains(&code, &source)
            .iter()
            .any(|domain| domain == &owner.domain)
    };
    if !domain_is_bound {
        return Err(format!(
            "external owner {} target {}#{} does not bind declared domain {:?} in its exact producer closure",
            owner.id, owner.path, owner.symbol, owner.domain
        ));
    }
    let mut payload = Vec::new();
    let version_bytes = owner.version.to_le_bytes();
    for part in [
        owner.id.as_bytes(),
        owner.path.as_bytes(),
        owner.symbol.as_bytes(),
        owner.domain.as_bytes(),
        version_bytes.as_slice(),
        producer.as_slice(),
    ] {
        fingerprint_part(&mut payload, part);
    }
    for exemption in exemptions
        .iter()
        .filter(|exemption| exemption.covered_by == owner.id && exemption.path == owner.path)
    {
        fingerprint_part(&mut payload, exemption.symbol.as_bytes());
        fingerprint_part(&mut payload, exemption.reason.as_bytes());
        fingerprint_part(
            &mut payload,
            &external_exemption_schema_bytes(root, exemption)?,
        );
    }
    Ok(format!(
        "v{}-{}",
        owner.version,
        schema_fingerprint_hex(&schema_fingerprint_digest(&payload))
    ))
}

fn external_owner_byte_schema_fingerprint(
    owner: &ExternalOwner,
    implementation_fingerprint: &str,
) -> String {
    let mut payload = Vec::new();
    for (label, value) in [
        ("identity-id", owner.id.as_bytes()),
        ("domain", owner.domain.as_bytes()),
    ] {
        fingerprint_part(&mut payload, label.as_bytes());
        fingerprint_part(&mut payload, value);
    }
    fingerprint_part(&mut payload, b"version");
    fingerprint_part(&mut payload, &owner.version.to_le_bytes());
    // External authorities do not yet declare a complete byte grammar. Keep
    // their exact producer closure in the ratchet until such a descriptor can
    // prove that a body-only change preserves emitted identity bytes.
    fingerprint_part(&mut payload, b"producer-closure");
    fingerprint_part(&mut payload, implementation_fingerprint.as_bytes());
    format!(
        "v{}-{}",
        owner.version,
        schema_fingerprint_hex(&byte_schema_fingerprint_digest(&payload))
    )
}

fn external_owner_covers_exemption(
    root: &Path,
    owner: &ExternalOwner,
    exemption: &IdentityExemption,
) -> bool {
    if owner.path != exemption.path {
        return false;
    }
    external_exemption_schema_bytes(root, exemption).is_ok()
}

fn first_pattern<'a>(text: &str, patterns: &'a [&str]) -> Option<&'a str> {
    patterns
        .iter()
        .copied()
        .find(|pattern| text.contains(pattern))
}

#[allow(clippy::too_many_lines)] // Executable-token discovery must ignore Rust literals/comments exactly.
fn rust_code_view(text: &str) -> String {
    #[derive(Clone, Copy)]
    enum State {
        Normal,
        Quoted { escaped: bool },
        Raw { hashes: usize },
        LineComment,
        BlockComment { depth: usize },
    }

    fn blank(byte: &mut u8) {
        if *byte != b'\n' && *byte != b'\r' {
            *byte = b' ';
        }
    }

    let source = text.as_bytes();
    let mut code = source.to_vec();
    let mut state = State::Normal;
    let mut index = 0usize;
    while index < source.len() {
        let byte = source[index];
        match state {
            State::Normal => {
                if byte == b'/' && source.get(index + 1) == Some(&b'/') {
                    blank(&mut code[index]);
                    blank(&mut code[index + 1]);
                    state = State::LineComment;
                    index += 2;
                } else if byte == b'/' && source.get(index + 1) == Some(&b'*') {
                    blank(&mut code[index]);
                    blank(&mut code[index + 1]);
                    state = State::BlockComment { depth: 1 };
                    index += 2;
                } else if byte == b'r' {
                    let mut quote = index + 1;
                    while source.get(quote) == Some(&b'#') {
                        quote += 1;
                    }
                    if source.get(quote) == Some(&b'"') {
                        for byte in &mut code[index..=quote] {
                            blank(byte);
                        }
                        state = State::Raw {
                            hashes: quote - index - 1,
                        };
                        index = quote + 1;
                    } else {
                        index += 1;
                    }
                } else if byte == b'"' {
                    blank(&mut code[index]);
                    state = State::Quoted { escaped: false };
                    index += 1;
                } else if byte == b'\''
                    && let Some(end) = char_literal_end(source, index)
                {
                    for byte in &mut code[index..=end] {
                        blank(byte);
                    }
                    index = end + 1;
                } else {
                    index += 1;
                }
            }
            State::Quoted { escaped } => {
                blank(&mut code[index]);
                state = if escaped {
                    State::Quoted { escaped: false }
                } else if byte == b'\\' {
                    State::Quoted { escaped: true }
                } else if byte == b'"' {
                    State::Normal
                } else {
                    State::Quoted { escaped: false }
                };
                index += 1;
            }
            State::Raw { hashes } => {
                blank(&mut code[index]);
                index += 1;
                if byte == b'"'
                    && source
                        .get(index..index.saturating_add(hashes))
                        .is_some_and(|suffix| suffix.iter().all(|byte| *byte == b'#'))
                {
                    for byte in &mut code[index..index + hashes] {
                        blank(byte);
                    }
                    index += hashes;
                    state = State::Normal;
                }
            }
            State::LineComment => {
                blank(&mut code[index]);
                index += 1;
                if byte == b'\n' {
                    state = State::Normal;
                }
            }
            State::BlockComment { depth } => {
                blank(&mut code[index]);
                if byte == b'/' && source.get(index + 1) == Some(&b'*') {
                    blank(&mut code[index + 1]);
                    state = State::BlockComment { depth: depth + 1 };
                    index += 2;
                } else if byte == b'*' && source.get(index + 1) == Some(&b'/') {
                    blank(&mut code[index + 1]);
                    state = if depth == 1 {
                        State::Normal
                    } else {
                        State::BlockComment { depth: depth - 1 }
                    };
                    index += 2;
                } else {
                    index += 1;
                }
            }
        }
    }
    String::from_utf8(code).expect("blanking Rust UTF-8 bytes with ASCII spaces preserves UTF-8")
}

fn python_f_string_prefix(source: &[u8], quote: usize) -> Option<usize> {
    for width in [2_usize, 1] {
        let Some(start) = quote.checked_sub(width) else {
            continue;
        };
        let prefix = source.get(start..quote)?;
        let canonical = prefix
            .iter()
            .map(u8::to_ascii_lowercase)
            .collect::<Vec<_>>();
        if !matches!(canonical.as_slice(), b"f" | b"fr" | b"rf") {
            continue;
        }
        if start > 0
            && matches!(
                source[start - 1],
                b'_' | b'0'..=b'9' | b'a'..=b'z' | b'A'..=b'Z'
            )
        {
            continue;
        }
        return Some(start);
    }
    None
}

fn python_quoted_end(source: &[u8], opening: usize) -> Option<usize> {
    let delimiter = *source.get(opening)?;
    let width = if source.get(opening..opening + 3) == Some(&[delimiter, delimiter, delimiter]) {
        3
    } else {
        1
    };
    let mut index = opening + width;
    while index < source.len() {
        if source[index] == b'\\' {
            index += if source.get(index + 1..index + 3) == Some(b"\r\n") {
                3
            } else {
                2
            };
            continue;
        }
        let closes = if width == 3 {
            source.get(index..index + 3) == Some(&[delimiter, delimiter, delimiter])
        } else {
            source.get(index) == Some(&delimiter)
        };
        if closes {
            return Some(index + width);
        }
        if width == 1 && source[index] == b'\n' {
            return None;
        }
        index += 1;
    }
    None
}

fn python_f_string_replacement_end(
    source: &[u8],
    start: usize,
    opening: usize,
) -> ScriptResult<usize> {
    let mut depth = 1_usize;
    let mut index = start;
    while index < source.len() {
        match source[index] {
            b'\'' | b'"' => {
                let Some(end) = python_quoted_end(source, index) else {
                    return Err(ScriptStructureError {
                        opening_offset: opening,
                        kind: ScriptStructureKind::IncompleteFStringReplacement,
                    });
                };
                index = end;
            }
            b'#' => {
                index += 1;
                while source.get(index).is_some_and(|byte| *byte != b'\n') {
                    index += 1;
                }
            }
            b'{' => {
                depth += 1;
                index += 1;
            }
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Ok(index);
                }
                index += 1;
            }
            _ => index += 1,
        }
    }
    Err(ScriptStructureError {
        opening_offset: opening,
        kind: ScriptStructureKind::IncompleteFStringReplacement,
    })
}

fn python_f_string_span(text: &str, opening: usize) -> ScriptResult<(usize, Vec<(usize, usize)>)> {
    let source = text.as_bytes();
    let delimiter = source[opening];
    let width = if source.get(opening..opening + 3) == Some(&[delimiter, delimiter, delimiter]) {
        3
    } else {
        1
    };
    let mut replacements = Vec::new();
    let mut index = opening + width;
    while index < source.len() {
        if source[index] == b'\\' {
            index += if source.get(index + 1..index + 3) == Some(b"\r\n") {
                3
            } else {
                2
            };
            continue;
        }
        let closes = if width == 3 {
            source.get(index..index + 3) == Some(&[delimiter, delimiter, delimiter])
        } else {
            source.get(index) == Some(&delimiter)
        };
        if closes {
            return Ok((index + width, replacements));
        }
        match source[index] {
            b'{' if source.get(index + 1) == Some(&b'{') => index += 2,
            b'{' => {
                let expression_start = index + 1;
                let expression_end =
                    python_f_string_replacement_end(source, expression_start, index)?;
                replacements.push((expression_start, expression_end));
                index = expression_end + 1;
            }
            b'}' if source.get(index + 1) == Some(&b'}') => index += 2,
            b'}' => {
                return Err(ScriptStructureError {
                    opening_offset: index,
                    kind: ScriptStructureKind::IncompleteFStringReplacement,
                });
            }
            b'\n' if width == 1 => {
                return Err(ScriptStructureError {
                    opening_offset: opening,
                    kind: ScriptStructureKind::UnterminatedQuote {
                        dialect: ScriptDialect::Python,
                        delimiter: char::from(delimiter),
                    },
                });
            }
            _ => index += 1,
        }
    }
    let kind = if width == 3 {
        let delimiter = if delimiter == b'\'' { "'''" } else { "\"\"\"" };
        ScriptStructureKind::UnterminatedTripleString { delimiter }
    } else {
        ScriptStructureKind::UnterminatedQuote {
            dialect: ScriptDialect::Python,
            delimiter: char::from(delimiter),
        }
    };
    Err(ScriptStructureError {
        opening_offset: opening,
        kind,
    })
}

fn script_views(dialect: ScriptDialect, text: &str) -> ScriptResult<(String, String)> {
    #[derive(Clone, Copy)]
    enum State {
        Normal,
        Quoted {
            delimiter: u8,
            escaped: bool,
            opening: usize,
        },
        Triple {
            delimiter: u8,
            escaped: bool,
            opening: usize,
        },
        Comment,
    }

    fn blank(byte: &mut u8) {
        if *byte != b'\n' && *byte != b'\r' {
            *byte = b' ';
        }
    }

    let source = text.as_bytes();
    let mut code = source.to_vec();
    let mut uncommented = source.to_vec();
    let mut state = State::Normal;
    let mut index = 0usize;
    while index < source.len() {
        let byte = source[index];
        match state {
            State::Normal if byte == b'#' => {
                blank(&mut code[index]);
                blank(&mut uncommented[index]);
                state = State::Comment;
                index += 1;
            }
            State::Normal
                if dialect == ScriptDialect::Python
                    && matches!(byte, b'\'' | b'"')
                    && python_f_string_prefix(source, index).is_some() =>
            {
                let prefix = python_f_string_prefix(source, index)
                    .expect("the guarded Python f-string prefix remains present");
                let (end, replacements) = python_f_string_span(text, index)?;
                for target in &mut code[prefix..end] {
                    blank(target);
                }
                for (start, expression_end) in replacements {
                    let (expression_code, expression_source) =
                        script_views(ScriptDialect::Python, &text[start..expression_end])
                            .map_err(|error| error.shifted(start))?;
                    code[start..expression_end].copy_from_slice(expression_code.as_bytes());
                    uncommented[start..expression_end]
                        .copy_from_slice(expression_source.as_bytes());
                }
                index = end;
            }
            State::Normal
                if dialect == ScriptDialect::Python
                    && matches!(byte, b'\'' | b'"')
                    && source.get(index..index + 3) == Some(&[byte, byte, byte]) =>
            {
                for target in &mut code[index..index + 3] {
                    blank(target);
                }
                state = State::Triple {
                    delimiter: byte,
                    escaped: false,
                    opening: index,
                };
                index += 3;
            }
            State::Normal if matches!(byte, b'\'' | b'"') => {
                blank(&mut code[index]);
                state = State::Quoted {
                    delimiter: byte,
                    escaped: false,
                    opening: index,
                };
                index += 1;
            }
            State::Normal => index += 1,
            State::Quoted {
                delimiter,
                escaped,
                opening,
            } => {
                blank(&mut code[index]);
                if dialect == ScriptDialect::Python && byte == b'\n' && !escaped {
                    return Err(ScriptStructureError {
                        opening_offset: opening,
                        kind: ScriptStructureKind::UnterminatedQuote {
                            dialect,
                            delimiter: char::from(delimiter),
                        },
                    });
                }
                let escaping_is_active = dialect == ScriptDialect::Python || delimiter == b'"';
                state = if escaped
                    && dialect == ScriptDialect::Python
                    && byte == b'\r'
                    && source.get(index + 1) == Some(&b'\n')
                {
                    State::Quoted {
                        delimiter,
                        escaped: true,
                        opening,
                    }
                } else if escaped {
                    State::Quoted {
                        delimiter,
                        escaped: false,
                        opening,
                    }
                } else if byte == b'\\' && escaping_is_active {
                    State::Quoted {
                        delimiter,
                        escaped: true,
                        opening,
                    }
                } else if byte == delimiter {
                    State::Normal
                } else {
                    State::Quoted {
                        delimiter,
                        escaped: false,
                        opening,
                    }
                };
                index += 1;
            }
            State::Triple {
                delimiter,
                escaped,
                opening,
            } => {
                blank(&mut code[index]);
                if escaped && byte == b'\r' && source.get(index + 1) == Some(&b'\n') {
                    state = State::Triple {
                        delimiter,
                        escaped: true,
                        opening,
                    };
                    index += 1;
                } else if escaped {
                    state = State::Triple {
                        delimiter,
                        escaped: false,
                        opening,
                    };
                    index += 1;
                } else if byte == b'\\' {
                    state = State::Triple {
                        delimiter,
                        escaped: true,
                        opening,
                    };
                    index += 1;
                } else if source.get(index..index + 3) == Some(&[delimiter, delimiter, delimiter]) {
                    for target in &mut code[index..index + 3] {
                        blank(target);
                    }
                    state = State::Normal;
                    index += 3;
                } else {
                    state = State::Triple {
                        delimiter,
                        escaped: false,
                        opening,
                    };
                    index += 1;
                }
            }
            State::Comment => {
                blank(&mut code[index]);
                blank(&mut uncommented[index]);
                index += 1;
                if byte == b'\n' {
                    state = State::Normal;
                }
            }
        }
    }
    match state {
        State::Quoted {
            delimiter, opening, ..
        } => {
            return Err(ScriptStructureError {
                opening_offset: opening,
                kind: ScriptStructureKind::UnterminatedQuote {
                    dialect,
                    delimiter: char::from(delimiter),
                },
            });
        }
        State::Triple {
            delimiter, opening, ..
        } => {
            let delimiter = if delimiter == b'\'' { "'''" } else { "\"\"\"" };
            return Err(ScriptStructureError {
                opening_offset: opening,
                kind: ScriptStructureKind::UnterminatedTripleString { delimiter },
            });
        }
        State::Normal | State::Comment => {}
    }
    Ok((
        String::from_utf8(code)
            .expect("blanking script UTF-8 bytes with ASCII spaces preserves UTF-8"),
        String::from_utf8(uncommented)
            .expect("blanking script comments with ASCII spaces preserves UTF-8"),
    ))
}

fn shell_line_continues(command: &str) -> bool {
    let code = match script_views(ScriptDialect::Shell, command) {
        Ok((code, _)) => code,
        Err(ScriptStructureError {
            kind:
                ScriptStructureKind::UnterminatedQuote {
                    dialect: ScriptDialect::Shell,
                    ..
                },
            ..
        }) => return true,
        Err(_) => return false,
    };
    let trimmed = code.trim_end_matches(char::is_whitespace);
    trimmed
        .as_bytes()
        .iter()
        .rev()
        .take_while(|byte| **byte == b'\\')
        .count()
        % 2
        == 1
}

fn shell_assignment_word(word: &str) -> bool {
    let Some((name, _)) = word.split_once('=') else {
        return false;
    };
    let mut bytes = name.bytes();
    bytes
        .next()
        .is_some_and(|byte| byte == b'_' || byte.is_ascii_alphabetic())
        && bytes.all(|byte| byte == b'_' || byte.is_ascii_alphanumeric())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HeredocBody {
    Opaque,
    Shell,
    Python,
}

fn interpreter_body(executable: &str) -> HeredocBody {
    match executable.rsplit('/').next().unwrap_or(executable) {
        "python" | "python3" => HeredocBody::Python,
        "bash" | "sh" | "zsh" => HeredocBody::Shell,
        _ => HeredocBody::Opaque,
    }
}

fn simple_command_body(command: &str) -> HeredocBody {
    let mut wrapper = None::<&str>;
    let mut skip_wrapper_argument = false;
    for raw_word in command.split_ascii_whitespace() {
        let word = raw_word.trim_matches('\\');
        if word.is_empty() || word == "!" || shell_assignment_word(word) {
            continue;
        }
        if skip_wrapper_argument {
            skip_wrapper_argument = false;
            continue;
        }
        if let Some(active_wrapper) = wrapper {
            if word == "--" {
                wrapper = None;
                continue;
            }
            if word.starts_with('-') {
                skip_wrapper_argument = matches!(
                    (active_wrapper, word),
                    ("env", "-u" | "--unset" | "-C" | "--chdir") | ("exec", "-a")
                );
                continue;
            }
        }
        let executable = word.rsplit('/').next().unwrap_or(word);
        if matches!(executable, "command" | "env" | "exec") {
            wrapper = Some(executable);
            continue;
        }
        return interpreter_body(executable);
    }
    HeredocBody::Opaque
}

fn heredoc_command_body(command: &str, heredoc: &ShellHeredoc) -> HeredocBody {
    let Ok((code, _)) = script_views(ScriptDialect::Shell, command) else {
        return HeredocBody::Opaque;
    };
    let Some(prefix) = code.get(..heredoc.operator_start) else {
        return HeredocBody::Opaque;
    };
    let bytes = prefix.as_bytes();
    let mut segment_start = 0usize;
    for (index, byte) in bytes.iter().copied().enumerate() {
        if matches!(byte, b';' | b'|' | b'&' | b'(' | b'{') {
            segment_start = index + 1;
        } else if byte == b'\n' {
            let backslashes = bytes[..index]
                .iter()
                .rev()
                .take_while(|candidate| **candidate == b'\\')
                .count();
            if backslashes % 2 == 0 {
                segment_start = index + 1;
            }
        }
    }
    let direct = simple_command_body(&prefix[segment_start..]);
    if direct != HeredocBody::Opaque {
        return direct;
    }

    let Some(suffix) = code.get(heredoc.operator_end..) else {
        return HeredocBody::Opaque;
    };
    let suffix_bytes = suffix.as_bytes();
    let mut index = 0usize;
    while index < suffix_bytes.len() {
        match suffix_bytes[index] {
            b'|' if suffix_bytes.get(index + 1) != Some(&b'|') => {
                let pipeline_stage = &suffix[index + 1..];
                let stage_end = pipeline_stage
                    .find(|character| matches!(character, ';' | '|' | '&' | '\n' | '{' | '}'))
                    .unwrap_or(pipeline_stage.len());
                return simple_command_body(&pipeline_stage[..stage_end]);
            }
            b';' | b'\n' | b'{' | b'}' => break,
            b'&' | b'|' => break,
            _ => index += 1,
        }
    }
    HeredocBody::Opaque
}

struct EmbeddedScriptViews {
    start: usize,
    dialect: ScriptDialect,
    code: String,
    source: String,
}

struct HeredocProjection {
    masked: String,
    embedded: Vec<EmbeddedScriptViews>,
}

struct PendingHeredoc {
    heredoc: ShellHeredoc,
    body: HeredocBody,
    opening_offset: usize,
    body_start: usize,
}

fn mask_non_executable_heredocs(text: &str) -> ScriptResult<HeredocProjection> {
    fn blank(bytes: &mut [u8]) {
        for byte in bytes {
            if *byte != b'\n' && *byte != b'\r' {
                *byte = b' ';
            }
        }
    }

    let mut bytes = text.as_bytes().to_vec();
    let mut pending = VecDeque::<PendingHeredoc>::new();
    let mut embedded = Vec::new();
    let mut offset = 0usize;
    let mut command_start = 0usize;
    while offset < text.len() {
        let line_end = text[offset..]
            .find('\n')
            .map_or(text.len(), |relative| offset + relative);
        let line = &text[offset..line_end];
        let next_line = (line_end + usize::from(line_end < text.len())).min(text.len());
        if let Some(pending_heredoc) = pending.front() {
            let candidate = if pending_heredoc.heredoc.strip_tabs {
                line.trim_start_matches('\t')
            } else {
                line
            };
            if candidate.trim_end_matches('\r') == pending_heredoc.heredoc.delimiter {
                let completed = pending
                    .pop_front()
                    .expect("the pending heredoc inspected above is present");
                let body_text = &text[completed.body_start..offset];
                let views = match completed.body {
                    HeredocBody::Opaque => {
                        if possibly_contains_identity_signal(body_text)
                            && script_sink_signal(body_text).is_some()
                        {
                            return Err(ScriptStructureError {
                                opening_offset: completed.opening_offset,
                                kind: ScriptStructureKind::AmbiguousHeredocExecution {
                                    delimiter: completed.heredoc.delimiter,
                                },
                            });
                        }
                        None
                    }
                    HeredocBody::Shell => {
                        let views = executable_script_views("<heredoc>.sh", body_text)
                            .map_err(|error| error.shifted(completed.body_start))?;
                        shell_function_blocks(body_text)
                            .map_err(|error| error.shifted(completed.body_start))?;
                        Some(views)
                    }
                    HeredocBody::Python => Some(
                        executable_script_views("<heredoc>.py", body_text)
                            .map_err(|error| error.shifted(completed.body_start))?,
                    ),
                };
                if let Some((code, source)) = views {
                    embedded.push(EmbeddedScriptViews {
                        start: completed.body_start,
                        dialect: match completed.body {
                            HeredocBody::Shell => ScriptDialect::Shell,
                            HeredocBody::Python => ScriptDialect::Python,
                            HeredocBody::Opaque => {
                                unreachable!("opaque heredocs never expose executable script views")
                            }
                        },
                        code,
                        source,
                    });
                }
                blank(&mut bytes[offset..next_line]);
                if let Some(next) = pending.front_mut() {
                    next.body_start = next_line;
                }
            } else {
                blank(&mut bytes[offset..next_line]);
            }
            command_start = next_line;
            offset = next_line;
            continue;
        }
        let logical_command = &text[command_start..line_end];
        if shell_line_continues(logical_command) {
            offset = next_line;
            continue;
        }
        pending.extend(shell_heredocs(logical_command).into_iter().map(|heredoc| {
            let body = heredoc_command_body(logical_command, &heredoc);
            PendingHeredoc {
                opening_offset: command_start + heredoc.operator_start,
                heredoc,
                body,
                body_start: next_line,
            }
        }));
        command_start = next_line;
        offset = next_line;
    }
    if let Some(pending) = pending.front() {
        return Err(ScriptStructureError {
            opening_offset: pending.opening_offset,
            kind: ScriptStructureKind::UnterminatedHeredoc {
                delimiter: pending.heredoc.delimiter.clone(),
            },
        });
    }
    Ok(HeredocProjection {
        masked: String::from_utf8(bytes)
            .expect("blanking heredoc bytes with ASCII spaces preserves UTF-8"),
        embedded,
    })
}

fn shell_executable_script_views(text: &str) -> ScriptResult<(String, String)> {
    let projection = mask_non_executable_heredocs(text)?;
    let (code, source) = script_views(ScriptDialect::Shell, &projection.masked)?;
    let mut code = code.into_bytes();
    let mut source = source.into_bytes();
    for embedded in projection.embedded {
        let end = embedded.start + embedded.code.len();
        debug_assert_eq!(embedded.code.len(), embedded.source.len());
        debug_assert!(end <= code.len());
        code[embedded.start..end].copy_from_slice(embedded.code.as_bytes());
        source[embedded.start..end].copy_from_slice(embedded.source.as_bytes());
    }
    Ok((
        String::from_utf8(code).expect("embedded script code preserves UTF-8"),
        String::from_utf8(source).expect("embedded script source preserves UTF-8"),
    ))
}

fn executable_script_views(path: &str, text: &str) -> ScriptResult<(String, String)> {
    match script_dialect(path, text).unwrap_or(ScriptDialect::Python) {
        ScriptDialect::Shell => shell_executable_script_views(text),
        ScriptDialect::Python => script_views(ScriptDialect::Python, text),
    }
}

fn quoted_literal_before(source: &str, at: usize) -> Option<&str> {
    let bytes = source.as_bytes();
    let mut end = at;
    while end > 0 && bytes[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    let delimiter = *bytes.get(end.checked_sub(1)?)?;
    if !matches!(delimiter, b'\'' | b'"') {
        return None;
    }
    let mut start = end - 1;
    while start > 0 {
        start -= 1;
        if bytes[start] == delimiter {
            let escapes = bytes[..start]
                .iter()
                .rev()
                .take_while(|byte| **byte == b'\\')
                .count();
            if escapes % 2 == 0 {
                return source.get(start + 1..end - 1);
            }
        }
    }
    None
}

fn quoted_literal_after(source: &str, at: usize) -> Option<&str> {
    let bytes = source.as_bytes();
    let mut start = at;
    while bytes.get(start).is_some_and(u8::is_ascii_whitespace) {
        start += 1;
    }
    let delimiter = *bytes.get(start)?;
    if !matches!(delimiter, b'\'' | b'"') {
        return None;
    }
    let mut end = start + 1;
    let mut escaped = false;
    while let Some(byte) = bytes.get(end).copied() {
        if escaped {
            escaped = false;
        } else if byte == b'\\' {
            escaped = true;
        } else if byte == delimiter {
            return source.get(start + 1..end);
        }
        end += 1;
    }
    None
}

fn structured_json_identity_domains(code: &str, source: &str) -> Vec<String> {
    let bytes = code.as_bytes();
    let mut domains = Vec::new();
    let mut search = 0usize;
    while let Some(relative) = code[search..].find("json.dumps") {
        let call = search + relative;
        let Some(open_relative) = code[call..].find('{') else {
            break;
        };
        let open = call + open_relative;
        let mut depth = 0usize;
        let mut domain = None;
        let mut has_version = false;
        let mut index = open;
        while index < bytes.len() {
            match bytes[index] {
                b'{' => depth += 1,
                b'}' => {
                    let Some(next_depth) = depth.checked_sub(1) else {
                        break;
                    };
                    depth = next_depth;
                    if depth == 0 {
                        if has_version && let Some(domain) = domain {
                            domains.push(domain);
                        }
                        index += 1;
                        break;
                    }
                }
                b':' if depth == 1 => {
                    let key = quoted_literal_before(source, index);
                    if key == Some("identity_domain") {
                        domain = quoted_literal_after(source, index + 1).map(str::to_string);
                    } else if key == Some("identity_version") {
                        let mut value = index + 1;
                        while bytes.get(value).is_some_and(u8::is_ascii_whitespace) {
                            value += 1;
                        }
                        has_version = bytes.get(value).is_some_and(u8::is_ascii_digit);
                    }
                }
                _ => {}
            }
            index += 1;
        }
        search = index.max(call + "json.dumps".len());
    }
    domains.sort();
    domains.dedup();
    domains
}

fn script_declared_domains(code: &str, source: &str) -> Vec<String> {
    fn token_at(bytes: &[u8], start: usize, token: &[u8]) -> bool {
        bytes.get(start..start + token.len()) == Some(token)
            && (start == 0
                || !matches!(
                    bytes[start - 1],
                    b'_' | b'0'..=b'9' | b'a'..=b'z' | b'A'..=b'Z'
                ))
            && bytes
                .get(start + token.len())
                .is_none_or(|byte| !matches!(byte, b'_' | b'0'..=b'9' | b'a'..=b'z' | b'A'..=b'Z'))
    }

    fn bare_value_after(source: &str, at: usize) -> Option<&str> {
        let bytes = source.as_bytes();
        let mut start = at;
        while bytes.get(start).is_some_and(u8::is_ascii_whitespace) {
            start += 1;
        }
        let mut end = start;
        while bytes.get(end).is_some_and(|byte| {
            !byte.is_ascii_whitespace() && !matches!(byte, b',' | b';' | b')' | b'}')
        }) {
            end += 1;
        }
        (end > start).then(|| &source[start..end])
    }

    let bytes = code.as_bytes();
    let mut domains = structured_json_identity_domains(code, source);
    for token in [b"IDENTITY_DOMAIN".as_slice(), b"DOMAIN".as_slice()] {
        let mut start = 0usize;
        while start + token.len() <= bytes.len() {
            if !token_at(bytes, start, token) {
                start += 1;
                continue;
            }
            let mut equals = start + token.len();
            while bytes.get(equals).is_some_and(u8::is_ascii_whitespace) {
                equals += 1;
            }
            if bytes.get(equals) == Some(&b'=') && bytes.get(equals + 1) != Some(&b'=') {
                let value = quoted_literal_after(source, equals + 1)
                    .or_else(|| bare_value_after(source, equals + 1));
                if let Some(value) = value.filter(|value| !value.is_empty()) {
                    domains.push(value.to_string());
                }
            }
            start += token.len();
        }
    }

    let mut search = 0usize;
    while let Some(relative) = code[search..].find("add") {
        let add = search + relative;
        if !token_at(bytes, add, b"add") {
            search = add + 1;
            continue;
        }
        let mut open = add + 3;
        while bytes.get(open).is_some_and(u8::is_ascii_whitespace) {
            open += 1;
        }
        if bytes.get(open) != Some(&b'(') {
            search = add + 3;
            continue;
        }
        let Some(comma_relative) = code[open + 1..].find(',') else {
            break;
        };
        let comma = open + 1 + comma_relative;
        if quoted_literal_after(source, open + 1) == Some("identity-domain")
            && let Some(domain) = quoted_literal_after(source, comma + 1)
        {
            domains.push(domain.to_string());
        }
        search = comma + 1;
    }
    domains.sort();
    domains.dedup();
    domains
}

fn script_identity_signal(code: &str, source: &str) -> Option<String> {
    let domains = script_declared_domains(code, source);
    if domains.is_empty() {
        return None;
    }
    candidate_identity_signal(code).or_else(|| {
        (!structured_json_identity_domains(code, source).is_empty())
            .then(|| "structured-json-identity".to_string())
    })
}

fn candidate_identity_signal(block: &str) -> Option<String> {
    let block = block.to_ascii_lowercase();
    let digest = first_pattern(
        &block,
        &[
            "hash_domain",
            "hashlib.",
            "sha256",
            "sha-256",
            "shasum -a",
            "blake3",
            "fnv1a",
            ".digest(",
            ".hexdigest(",
        ],
    );
    let vocabulary = first_pattern(
        &block,
        &[
            "identity_domain",
            "identity-domain",
            "identity_version",
            "identity-version",
            "receipt_identity",
            "snapshot_identity",
            "schema_fingerprint",
            "canonical_bytes",
            "to_canonical_",
            "cache_key",
            "cache-key",
            "content_address",
            "content-address",
            "idempotency",
            "merkle_root",
            "claim_subject",
            "semantic_key",
            "content_hash",
        ],
    );
    if digest.is_none()
        && vocabulary.is_some()
        && first_pattern(
            &block,
            &[
                "additive_identity",
                "multiplicative_identity",
                "matrix_identity",
                "identity_element",
            ],
        )
        .is_some()
    {
        return None;
    }
    if digest.is_none()
        && first_pattern(
            &block,
            &["default_hasher", "process_local", "process-local hash"],
        )
        .is_some()
    {
        return None;
    }
    if digest.is_none()
        && block.contains("diagnostic")
        && first_pattern(&block, &["process::id", "pid", "log_path", "log-path"]).is_some()
    {
        return None;
    }
    if digest.is_none()
        && block.lines().next().is_some_and(|symbol| {
            symbol.starts_with("classify_") && symbol.ends_with("_identity_fields")
        })
    {
        return None;
    }
    Some(digest.or(vocabulary)?.to_string())
}

fn possibly_contains_identity_signal(text: &str) -> bool {
    let text = text.to_ascii_lowercase();
    first_pattern(
        &text,
        &[
            "hash_domain",
            "hashlib.",
            "sha256",
            "sha-256",
            "shasum -a",
            "blake3",
            "fnv1a",
            ".digest(",
            ".hexdigest(",
            "identity_domain",
            "identity-domain",
            "identity_version",
            "identity-version",
            "receipt_identity",
            "snapshot_identity",
            "schema_fingerprint",
            "canonical_bytes",
            "to_canonical_",
            "cache_key",
            "cache-key",
            "content_address",
            "content-address",
            "idempotency",
            "merkle_root",
            "claim_subject",
            "semantic_key",
            "content_hash",
        ],
    )
    .is_some()
}

fn rust_sink_signal(block: &str) -> Option<String> {
    let block = block.to_ascii_lowercase();
    first_pattern(
        &block,
        &[
            "std::fs::write",
            "fs::write",
            ".write_all(",
            ".append(",
            ".put(",
            ".persist(",
            ".save(",
            ".commit(",
            "insert into",
            "verificationdecision::reject",
        ],
    )
    .map(str::to_string)
    .or_else(|| {
        (block.contains(".insert(")
            && first_pattern(
                &block,
                &[
                    "cache",
                    "store",
                    "ledger",
                    "idempotency",
                    "session",
                    "receipt",
                ],
            )
            .is_some())
        .then(|| ".insert(identity-store-context)".to_string())
    })
}

fn script_sink_signal(block: &str) -> Option<String> {
    let block = block.to_ascii_lowercase();
    first_pattern(
        &block,
        &[
            ".write_text(",
            ".write_bytes(",
            "json.dump(",
            "tee -a",
            ">>",
            "print(json.dumps({",
        ],
    )
    .map(str::to_string)
    .or_else(|| {
        (block.contains("snapshot") && block.contains("hexdigest") && block.contains("print("))
            .then(|| "snapshot-hexdigest-output".to_string())
    })
}

#[allow(dead_code)] // Retained for a future resolved-call discovery tier.
fn rust_called_symbols(block: &str) -> BTreeSet<String> {
    #[derive(Clone, Copy)]
    enum State {
        Normal,
        Quoted { escaped: bool },
        Raw { hashes: usize },
        LineComment,
        BlockComment { depth: usize },
    }

    let bytes = block.as_bytes();
    let mut state = State::Normal;
    let mut index = 0_usize;
    let mut symbols = BTreeSet::new();
    while index < bytes.len() {
        let byte = bytes[index];
        match state {
            State::Normal => {
                if byte == b'/' && bytes.get(index + 1) == Some(&b'/') {
                    state = State::LineComment;
                    index += 2;
                    continue;
                }
                if byte == b'/' && bytes.get(index + 1) == Some(&b'*') {
                    state = State::BlockComment { depth: 1 };
                    index += 2;
                    continue;
                }
                if byte == b'r' {
                    let mut quote = index + 1;
                    while bytes.get(quote) == Some(&b'#') {
                        quote += 1;
                    }
                    if bytes.get(quote) == Some(&b'"') {
                        state = State::Raw {
                            hashes: quote - index - 1,
                        };
                        index = quote + 1;
                        continue;
                    }
                }
                if byte == b'"' {
                    state = State::Quoted { escaped: false };
                    index += 1;
                    continue;
                }
                if byte == b'\''
                    && let Some(end) = char_literal_end(bytes, index)
                {
                    index = end + 1;
                    continue;
                }
                if matches!(byte, b'_' | b'a'..=b'z' | b'A'..=b'Z') {
                    let start = index;
                    index += 1;
                    while bytes.get(index).is_some_and(
                        |byte| matches!(byte, b'_' | b'0'..=b'9' | b'a'..=b'z' | b'A'..=b'Z'),
                    ) {
                        index += 1;
                    }
                    let symbol = block.get(start..index).unwrap_or_default();
                    while bytes.get(index).is_some_and(u8::is_ascii_whitespace) {
                        index += 1;
                    }
                    if bytes.get(index) == Some(&b'!') {
                        index += 1;
                        while bytes.get(index).is_some_and(u8::is_ascii_whitespace) {
                            index += 1;
                        }
                    }
                    if bytes.get(index) == Some(&b'(') && canonical_symbol(symbol) {
                        symbols.insert(symbol.to_string());
                    }
                    continue;
                }
                index += 1;
            }
            State::Quoted { escaped } => {
                state = if escaped {
                    State::Quoted { escaped: false }
                } else if byte == b'\\' {
                    State::Quoted { escaped: true }
                } else if byte == b'"' {
                    State::Normal
                } else {
                    State::Quoted { escaped: false }
                };
                index += 1;
            }
            State::Raw { hashes } => {
                index += 1;
                if byte == b'"'
                    && bytes
                        .get(index..index.saturating_add(hashes))
                        .is_some_and(|suffix| suffix.iter().all(|byte| *byte == b'#'))
                {
                    index += hashes;
                    state = State::Normal;
                }
            }
            State::LineComment => {
                index += 1;
                if byte == b'\n' {
                    state = State::Normal;
                }
            }
            State::BlockComment { depth } => {
                if byte == b'/' && bytes.get(index + 1) == Some(&b'*') {
                    state = State::BlockComment { depth: depth + 1 };
                    index += 2;
                } else if byte == b'*' && bytes.get(index + 1) == Some(&b'/') {
                    let depth = depth - 1;
                    state = if depth == 0 {
                        State::Normal
                    } else {
                        State::BlockComment { depth }
                    };
                    index += 2;
                } else {
                    index += 1;
                }
            }
        }
    }
    symbols
}

fn rust_without_test_modules(text: &str) -> String {
    let mut module_names = BTreeSet::from(["tests".to_string()]);
    let mut cfg_test = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed == "#[cfg(test)]" {
            cfg_test = true;
            continue;
        }
        if cfg_test
            && (trimmed.is_empty()
                || trimmed.starts_with("//")
                || trimmed.starts_with("/*")
                || trimmed.starts_with('*')
                || trimmed.ends_with("*/")
                || trimmed.starts_with("#["))
        {
            continue;
        }
        if cfg_test
            && let Some(rest) = trimmed
                .strip_prefix("mod ")
                .or_else(|| trimmed.strip_prefix("pub mod "))
            && let Some(name) = rest
                .split(|character: char| character != '_' && !character.is_ascii_alphanumeric())
                .find(|token| !token.is_empty())
            && canonical_symbol(name)
        {
            module_names.insert(name.to_string());
        }
        cfg_test = false;
    }

    // Test-only helpers and their writes must contribute neither candidates nor
    // module-wide sink evidence. Preserve byte offsets/newlines for the lexer.
    let mut bytes = text.as_bytes().to_vec();
    for module in module_names {
        for body in braced_bodies(text, &format!("mod {module}"), false) {
            let start = body.as_ptr() as usize - text.as_ptr() as usize;
            for byte in &mut bytes[start..start + body.len()] {
                if *byte != b'\n' {
                    *byte = b' ';
                }
            }
        }
    }
    String::from_utf8(bytes).expect("blanking Rust source bytes preserves UTF-8")
}

fn discover_rust_candidates(path: &str, text: &str) -> Vec<IdentityCandidate> {
    #[derive(Clone)]
    struct FunctionItem<'a> {
        reference: String,
        symbol: String,
        start: usize,
        body_start: usize,
        body_end: usize,
        body: &'a str,
    }

    #[derive(Clone)]
    struct OwnerScope {
        start: usize,
        end: usize,
        name: String,
    }

    fn owner_scopes(
        text: &str,
        declaration: &str,
        owner: impl Fn(&str) -> Option<String>,
    ) -> Vec<OwnerScope> {
        let mut scopes = Vec::new();
        for fragment in braced_declaration_fragments(text, declaration) {
            let Some(body) = braced_bodies(fragment, declaration, false)
                .into_iter()
                .next()
            else {
                continue;
            };
            let body_start_in_fragment = body.as_ptr() as usize - fragment.as_ptr() as usize;
            let Some(open) = body_start_in_fragment.checked_sub(1) else {
                continue;
            };
            let Some(name) = fragment.get(..open).and_then(&owner) else {
                continue;
            };
            let start = body.as_ptr() as usize - text.as_ptr() as usize;
            scopes.push(OwnerScope {
                start,
                end: start + body.len(),
                name,
            });
        }
        scopes.sort_by(|left, right| (left.start, left.end).cmp(&(right.start, right.end)));
        scopes.dedup_by(|left, right| {
            left.start == right.start && left.end == right.end && left.name == right.name
        });
        scopes
    }

    fn module_owner(header: &str) -> Option<String> {
        let tokens = header
            .split(|character: char| character != '_' && !character.is_ascii_alphanumeric())
            .filter(|token| !token.is_empty())
            .collect::<Vec<_>>();
        let module = tokens.iter().position(|token| *token == "mod")?;
        let name = *tokens.get(module + 1)?;
        canonical_symbol(name).then(|| name.to_string())
    }

    let production = rust_without_test_modules(text);
    let text = production.as_str();
    let starts = rust_function_starts(text);
    let modules = owner_scopes(text, "mod", module_owner);
    let implementations = owner_scopes(text, "impl", implementation_owner);
    let mut items = Vec::<FunctionItem<'_>>::new();
    for (index, (symbol, start)) in starts.iter().enumerate() {
        let suffix = &text[*start..];
        let declaration = format!("fn {symbol}");
        let Some(body) = first_direct_braced_body(suffix, &declaration) else {
            continue;
        };
        let body_start = body.as_ptr() as usize - text.as_ptr() as usize;
        if starts
            .get(index + 1)
            .is_some_and(|(_, next_start)| *next_start < body_start)
        {
            // The current item ended in a semicolon. A later same-name body
            // must not be attributed to this trait declaration.
            continue;
        }
        let body_end = body_start + body.len();
        items.push(FunctionItem {
            reference: String::new(),
            symbol: symbol.clone(),
            start: *start,
            body_start,
            body_end,
            body,
        });
    }

    for index in 0..items.len() {
        let nested_in_function = items.iter().enumerate().any(|(other_index, other)| {
            other_index != index
                && other.body_start <= items[index].start
                && items[index].start < other.body_end
        });
        let mut segments = modules
            .iter()
            .filter(|scope| scope.start <= items[index].start && items[index].start < scope.end)
            .collect::<Vec<_>>();
        segments.sort_by(|left, right| {
            (left.start, std::cmp::Reverse(left.end))
                .cmp(&(right.start, std::cmp::Reverse(right.end)))
        });
        let mut reference = segments
            .into_iter()
            .map(|scope| scope.name.as_str())
            .collect::<Vec<_>>();
        if !nested_in_function
            && let Some(implementation) = implementations
                .iter()
                .filter(|scope| scope.start <= items[index].start && items[index].start < scope.end)
                .min_by_key(|scope| scope.end - scope.start)
        {
            reference.push(implementation.name.as_str());
        }
        reference.push(items[index].symbol.as_str());
        items[index].reference = reference.join("::");
    }
    items.sort_by(|left, right| {
        (left.body.as_ptr() as usize, &left.reference)
            .cmp(&(right.body.as_ptr() as usize, &right.reference))
    });
    items.dedup_by(|left, right| {
        left.body.as_ptr() == right.body.as_ptr() && left.reference == right.reference
    });

    let mut sinks = BTreeMap::<usize, (String, String)>::new();
    for (index, item) in items.iter().enumerate() {
        let code = rust_code_view(item.body);
        if let Some(sink) = rust_sink_signal(&code) {
            sinks.insert(index, (sink, code));
        }
    }

    let mut candidates = BTreeMap::<String, IdentityCandidate>::new();
    for (index, (sink_signal, code)) in sinks {
        let item = &items[index];
        let Some(identity_signal) = candidate_identity_signal(&code) else {
            continue;
        };
        if has_test_function(text, &item.symbol) {
            continue;
        }
        candidates
            .entry(item.reference.clone())
            .or_insert_with(|| IdentityCandidate {
                path: path.to_string(),
                symbol: item.reference.clone(),
                identity_signal,
                sink_signal,
            });
    }
    candidates.into_values().collect()
}

fn discover_script_candidates(path: &str, text: &str) -> ScriptResult<Vec<IdentityCandidate>> {
    let mut blocks = Vec::new();
    let dialect = script_dialect(path, text).unwrap_or(ScriptDialect::Python);
    let shell = if dialect == ScriptDialect::Shell {
        shell_function_blocks(text)?
    } else {
        Vec::new()
    };
    let python = python_function_blocks(path, text)?;
    if dialect == ScriptDialect::Python {
        blocks.extend(python.iter().cloned());
    } else {
        blocks.extend(shell.iter().map(|(symbol, block)| ScriptBlock {
            symbol: symbol.clone(),
            text: block,
            dialect: ScriptDialect::Shell,
            start: block.as_ptr() as usize - text.as_ptr() as usize,
        }));
    }
    if dialect == ScriptDialect::Shell {
        blocks.extend(python.iter().cloned());
    }
    let excluded = blocks.iter().map(|block| block.text).collect::<Vec<_>>();
    let mut candidates = Vec::new();
    for block in &blocks {
        let block_end = block.start.saturating_add(block.text.len());
        let nested = blocks
            .iter()
            .filter(|other| {
                other.start > block.start
                    && other.start.saturating_add(other.text.len()) <= block_end
            })
            .map(|other| other.text)
            .collect::<Vec<_>>();
        let scoped_text = text_outside_blocks(block.text, &nested);
        let scoped_block = ScriptBlock {
            symbol: block.symbol.clone(),
            text: &scoped_text,
            dialect: block.dialect,
            start: block.start,
        };
        let (code, source) = script_block_views(path, &scoped_block)?;
        if let Some(identity_signal) = script_identity_signal(&code, &source)
            && let Some(sink_signal) = script_sink_signal(&code)
        {
            candidates.push(IdentityCandidate {
                path: path.to_string(),
                symbol: block.symbol.clone(),
                identity_signal,
                sink_signal,
            });
        }
    }
    let top_level = text_outside_blocks(text, &excluded);
    let (top_level_code, top_level_source) = executable_script_views(path, &top_level)?;
    if let Some(identity_signal) = script_identity_signal(&top_level_code, &top_level_source)
        && let Some(sink_signal) = script_sink_signal(&top_level_code)
    {
        candidates.push(IdentityCandidate {
            path: path.to_string(),
            symbol: "<script>".to_string(),
            identity_signal,
            sink_signal,
        });
    }
    Ok(candidates)
}

fn text_outside_blocks(text: &str, blocks: &[&str]) -> String {
    let mut bytes = text.as_bytes().to_vec();
    for block in blocks {
        let start = block.as_ptr() as usize - text.as_ptr() as usize;
        let end = start.saturating_add(block.len()).min(bytes.len());
        for byte in &mut bytes[start..end] {
            if *byte != b'\n' && *byte != b'\r' {
                *byte = b' ';
            }
        }
    }
    String::from_utf8(bytes).expect("replacing UTF-8 bytes with ASCII spaces preserves UTF-8")
}

fn discover_identity_candidates(
    root: &Path,
    manifest: &AuthorityManifest,
) -> Result<Vec<IdentityCandidate>, Vec<Violation>> {
    fn is_reserved_tool_script_tree(root: &Path, path: &Path) -> bool {
        if path.parent() != Some(root) {
            return false;
        }
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            return false;
        };
        matches!(name, ".rch-tmp" | ".rch-target" | "beads_compliance_audit")
            || name.starts_with(".rch-target-")
    }

    fn visit_scripts(
        root: &Path,
        path: &Path,
        scripts: &mut Vec<PathBuf>,
        violations: &mut Vec<Violation>,
    ) {
        if path != root && path.join(".git").exists() {
            return;
        }
        let context = path
            .strip_prefix(root)
            .ok()
            .filter(|relative| !relative.as_os_str().is_empty())
            .map_or_else(
                || "<repo>".to_string(),
                |relative| relative.display().to_string(),
            );
        let read_dir = match std::fs::read_dir(path) {
            Ok(entries) => entries,
            Err(error) => {
                violations.push(identity_violation(
                    &context,
                    format!("identity script discovery cannot read directory: {error}"),
                ));
                return;
            }
        };
        let mut entries = Vec::new();
        for entry in read_dir {
            match entry {
                Ok(entry) => entries.push(entry),
                Err(error) => violations.push(identity_violation(
                    &context,
                    format!("identity script discovery cannot read directory entry: {error}"),
                )),
            }
        }
        entries.sort_by_key(std::fs::DirEntry::file_name);
        for entry in entries {
            let path = entry.path();
            // RCH and Beads own these root-level transfer/audit trees. Prune
            // them before file-type inspection so their symlinks and binary
            // payloads cannot masquerade as controlled repository sources.
            // Explicit manifest paths are appended after traversal below and
            // therefore retain fail-closed validation.
            if is_reserved_tool_script_tree(root, &path) {
                continue;
            }
            let relative = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .display()
                .to_string();
            let file_type = match entry.file_type() {
                Ok(file_type) => file_type,
                Err(error) => {
                    violations.push(identity_violation(
                        &relative,
                        format!("identity script discovery cannot inspect file type: {error}"),
                    ));
                    continue;
                }
            };
            if file_type.is_symlink() {
                violations.push(identity_violation(
                    &relative,
                    "identity script discovery refuses symlinked paths",
                ));
            } else if file_type.is_dir() {
                if matches!(
                    entry.file_name().to_str(),
                    Some(
                        ".git"
                            | ".beads"
                            | ".bv"
                            | ".doctor"
                            | ".wrangler"
                            | "target"
                            | "node_modules"
                    )
                ) {
                    continue;
                }
                visit_scripts(root, &path, scripts, violations);
            } else if file_type.is_file() {
                let extension = path.extension().and_then(|value| value.to_str());
                if matches!(extension, Some("sh" | "py")) || extension.is_none() {
                    scripts.push(path);
                }
            } else {
                violations.push(identity_violation(
                    &relative,
                    "identity script discovery refuses non-file paths",
                ));
            }
        }
    }

    let mut candidates = Vec::new();
    let (sources, mut violations) = source_files(root);
    for path in sources {
        let relative = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .display()
            .to_string();
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(error) => {
                violations.push(identity_violation(
                    &relative,
                    format!("identity source discovery cannot read Rust source: {error}"),
                ));
                continue;
            }
        };
        if relative == GATE_IMPLEMENTATION_PATH
            || relative.split('/').any(|segment| segment == "tests")
        {
            continue;
        }
        if !possibly_contains_identity_signal(&text) || rust_sink_signal(&text).is_none() {
            continue;
        }
        candidates.extend(discover_rust_candidates(&relative, &text));
    }
    let mut scripts = Vec::new();
    visit_scripts(root, root, &mut scripts, &mut violations);
    scripts.extend(
        manifest
            .external_owners
            .iter()
            .map(|owner| owner.path.as_str())
            .chain(
                manifest
                    .exemptions
                    .iter()
                    .map(|exemption| exemption.path.as_str()),
            )
            .filter(|path| !path.ends_with(".rs"))
            .map(|path| root.join(path)),
    );
    scripts.sort();
    scripts.dedup();
    for path in scripts {
        let relative = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .display()
            .to_string();
        let registered_target = manifest
            .external_owners
            .iter()
            .any(|owner| owner.path == relative)
            || manifest
                .exemptions
                .iter()
                .any(|exemption| exemption.path == relative);
        let known_extension = path
            .extension()
            .and_then(|value| value.to_str())
            .is_some_and(|extension| matches!(extension, "sh" | "py"));
        let metadata = match std::fs::metadata(&path) {
            Ok(metadata) => metadata,
            Err(error) => {
                if registered_target || known_extension {
                    violations.push(identity_violation(
                        &relative,
                        format!("identity script source metadata is unavailable: {error}"),
                    ));
                }
                continue;
            }
        };
        if metadata.len() > MAX_SOURCE_BYTES {
            violations.push(identity_violation(
                &relative,
                format!("candidate script exceeds identity scan cap of {MAX_SOURCE_BYTES} bytes"),
            ));
            continue;
        }
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) => {
                violations.push(identity_violation(
                    &relative,
                    format!("candidate script is unreadable: {error}"),
                ));
                continue;
            }
        };
        let text = match String::from_utf8(bytes) {
            Ok(text) => text,
            Err(error) => {
                let bytes = error.as_bytes();
                let prefix = String::from_utf8_lossy(&bytes[..bytes.len().min(256)]);
                if registered_target
                    || known_extension
                    || script_dialect(&relative, &prefix).is_some()
                {
                    violations.push(identity_violation(
                        &relative,
                        format!("candidate script is not valid UTF-8: {error}"),
                    ));
                }
                continue;
            }
        };
        let Some(_) = script_dialect(&relative, &text) else {
            if registered_target {
                violations.push(identity_violation(
                    &relative,
                    "registered script target needs a .sh/.py suffix or supported shell/Python shebang",
                ));
            }
            continue;
        };
        let raw_producer_hint =
            possibly_contains_identity_signal(&text) && script_sink_signal(&text).is_some();
        if !registered_target && !raw_producer_hint {
            continue;
        }
        match discover_script_candidates(&relative, &text) {
            Ok(discovered) => candidates.extend(discovered),
            Err(error) => violations.push(identity_violation(
                &relative,
                script_structure_detail(&relative, &text, &error),
            )),
        }
    }
    candidates.sort();
    candidates.dedup_by(|left, right| left.path == right.path && left.symbol == right.symbol);
    if violations.is_empty() {
        Ok(candidates)
    } else {
        Err(violations)
    }
}

fn authority_target_matches(candidate: &IdentityCandidate, path: &str, symbol: &str) -> bool {
    candidate.path == path && candidate.symbol == symbol
}

fn authority_target_error(root: &Path, path: &str, symbol: &str) -> Option<String> {
    let target = match checked_repo_file(root, path, "authority target") {
        Ok(target) => target,
        Err(error) => return Some(error),
    };
    let text = match std::fs::read_to_string(&target) {
        Ok(text) => text,
        Err(error) => return Some(format!("target is unreadable UTF-8: {error}")),
    };
    let is_rust = target
        .extension()
        .is_some_and(|extension| extension == "rs");
    if symbol == "<script>" {
        return is_rust.then(|| "<script> is valid only for script sources".to_string());
    }
    let present = if is_rust {
        has_function(&text, symbol)
    } else {
        let blocks = match script_symbol_blocks(path, &text, symbol) {
            Ok(blocks) => blocks,
            Err(error) => return Some(script_structure_detail(path, &text, &error)),
        };
        blocks.len() == 1
    };
    (!present).then(|| "target symbol does not exist exactly once".to_string())
}

fn top_level_external_owner_error(root: &Path, path: &str) -> Option<String> {
    let target = match checked_repo_file(root, path, "top-level external authority target") {
        Ok(target) => target,
        Err(error) => return Some(error),
    };
    let text = match std::fs::read_to_string(&target) {
        Ok(text) => text,
        Err(error) => return Some(format!("target is unreadable UTF-8: {error}")),
    };
    match script_has_function_signature(path, &text) {
        Ok(true) => Some(
            "<script> cannot own a source containing function scopes; register the exact producer function and cover any true top-level child explicitly"
                .to_string(),
        ),
        Ok(false) => None,
        Err(error) => Some(script_structure_detail(path, &text, &error)),
    }
}

fn declaration_authority_targets(declaration: &IdentityDecl) -> Vec<(String, String)> {
    let mut targets = Vec::new();
    for symbol in std::iter::once(&declaration.encoder)
        .chain(declaration.encoder_helpers.iter())
        .chain(std::iter::once(&declaration.transport_guard))
    {
        targets.push((declaration.owner.clone(), symbol.clone()));
    }
    targets.sort();
    targets.dedup();
    targets
}

fn declaration_schema_targets(declaration: &IdentityDecl) -> Vec<(String, String)> {
    let mut targets = declaration_authority_targets(declaration);
    for function in &declaration.schema_functions {
        targets.push((
            function
                .path
                .clone()
                .unwrap_or_else(|| declaration.owner.clone()),
            function.symbol.clone(),
        ));
    }
    targets.sort();
    targets.dedup();
    targets
}

#[allow(clippy::too_many_lines)] // One pass keeps inventory, target, and coverage diagnostics coherent.
fn authority_violations_against(
    root: &Path,
    declarations: &[IdentityDecl],
    manifest: &AuthorityManifest,
    candidates: &[IdentityCandidate],
) -> Vec<Violation> {
    const EXEMPTION_REASONS: &[&str] = &[
        "child-digest-helper",
        "ephemeral-staging-key",
        "identity-consumer-not-producer",
        "transient-scheduling-child",
        "diagnostic-only",
        "generated-registry-output",
        "negative-refusal-sentinel",
        "mathematical-identity",
    ];

    let mut violations = Vec::new();
    let declaration_ids = declarations
        .iter()
        .map(|declaration| declaration.id.clone())
        .collect::<BTreeSet<_>>();
    let external_ids = manifest
        .external_owners
        .iter()
        .map(|owner| owner.id.clone())
        .collect::<BTreeSet<_>>();
    let registered_ids = declaration_ids
        .union(&external_ids)
        .cloned()
        .collect::<BTreeSet<_>>();

    for id in manifest.required_ids.difference(&registered_ids) {
        violations.push(identity_violation(
            "<repo>",
            format!(
                "{AUTHORITY_FILE} requires identity authority {id:?}, but no owner declaration or external owner row registers it"
            ),
        ));
    }
    for id in registered_ids.difference(&manifest.required_ids) {
        violations.push(identity_violation(
            "<repo>",
            format!(
                "registered identity authority {id:?} is absent from {AUTHORITY_FILE} required_ids"
            ),
        ));
    }
    for id in declaration_ids.intersection(&external_ids) {
        violations.push(identity_violation(
            "<repo>",
            format!(
                "identity authority {id:?} is registered by both an owner declaration and an external owner row"
            ),
        ));
    }

    for owner in &manifest.external_owners {
        if let Some(detail) = authority_target_error(root, &owner.path, &owner.symbol) {
            violations.push(identity_violation(
                "<repo>",
                format!(
                    "external authority {} target {}#{} is invalid: {detail}",
                    owner.id, owner.path, owner.symbol
                ),
            ));
        }
        if owner.symbol == "<script>"
            && let Some(detail) = top_level_external_owner_error(root, &owner.path)
        {
            violations.push(identity_violation(
                "<repo>",
                format!(
                    "external authority {} target {}#{} is invalid: {detail}",
                    owner.id, owner.path, owner.symbol
                ),
            ));
        }
        let discovered = candidates
            .iter()
            .filter(|candidate| authority_target_matches(candidate, &owner.path, &owner.symbol))
            .count();
        if discovered != 1 {
            violations.push(identity_violation(
                "<repo>",
                format!(
                    "external authority {} target {}#{} matches {discovered} independently discovered producers; exactly one is required",
                    owner.id, owner.path, owner.symbol
                ),
            ));
        }
    }

    for exemption in &manifest.exemptions {
        let unratified_issue = unratified_candidate_tracking_issue(&exemption.reason);
        if !EXEMPTION_REASONS.contains(&exemption.reason.as_str()) && unratified_issue.is_none() {
            violations.push(identity_violation(
                "<repo>",
                format!(
                    "exemption {}#{} has unsupported reason {:?}",
                    exemption.path, exemption.symbol, exemption.reason
                ),
            ));
        }
        if let Some(issue) = unratified_issue
            && let Err(detail) = unratified_candidate_boundary(root, exemption, issue)
        {
            violations.push(identity_violation("<repo>", detail));
        }
        if exemption.reason == "child-digest-helper" && exemption.covered_by == "none" {
            violations.push(identity_violation(
                "<repo>",
                format!(
                    "child digest exemption {}#{} must name a registered parent in covered_by",
                    exemption.path, exemption.symbol
                ),
            ));
        }
        if exemption.reason != "child-digest-helper" && exemption.covered_by != "none" {
            violations.push(identity_violation(
                "<repo>",
                format!(
                    "exemption {}#{} reason {:?} describes an independent exclusion and may not name parent {:?}",
                    exemption.path, exemption.symbol, exemption.reason, exemption.covered_by
                ),
            ));
        }
        if exemption.covered_by != "none" {
            if !manifest.required_ids.contains(&exemption.covered_by) {
                violations.push(identity_violation(
                    "<repo>",
                    format!(
                        "exemption {}#{} names covered_by {:?}, which is absent from required_ids",
                        exemption.path, exemption.symbol, exemption.covered_by
                    ),
                ));
            } else if !registered_ids.contains(&exemption.covered_by) {
                violations.push(identity_violation(
                    "<repo>",
                    format!(
                        "exemption {}#{} names unregistered parent {:?}",
                        exemption.path, exemption.symbol, exemption.covered_by
                    ),
                ));
            } else {
                let declaration_covers = declarations
                    .iter()
                    .filter(|declaration| declaration.id == exemption.covered_by)
                    .flat_map(declaration_schema_targets)
                    .any(|(path, symbol)| path == exemption.path && symbol == exemption.symbol);
                let external_covers = manifest.external_owners.iter().any(|owner| {
                    owner.id == exemption.covered_by
                        && external_owner_covers_exemption(root, owner, exemption)
                });
                if !declaration_covers && !external_covers {
                    violations.push(identity_violation(
                        "<repo>",
                        format!(
                            "exemption {}#{} names parent {:?}, but that parent does not include the child target in its exact schema closure",
                            exemption.path, exemption.symbol, exemption.covered_by
                        ),
                    ));
                }
            }
        }
        if let Some(detail) = authority_target_error(root, &exemption.path, &exemption.symbol) {
            violations.push(identity_violation(
                "<repo>",
                format!(
                    "exemption target {}#{} is invalid: {detail}",
                    exemption.path, exemption.symbol
                ),
            ));
        }
        if !matches!(
            exemption.reason.as_str(),
            "child-digest-helper" | "ephemeral-staging-key"
        ) && !candidates.iter().any(|candidate| {
            authority_target_matches(candidate, &exemption.path, &exemption.symbol)
        }) {
            violations.push(identity_violation(
                "<repo>",
                format!(
                    "exemption {}#{} is stale: the target is not a discovered identity producer",
                    exemption.path, exemption.symbol
                ),
            ));
        }
    }

    let declaration_authority_targets = declarations
        .iter()
        .flat_map(|declaration| {
            declaration_authority_targets(declaration)
                .into_iter()
                .map(move |(path, symbol)| (declaration.id.as_str(), path, symbol))
        })
        .collect::<Vec<_>>();
    let declaration_schema_targets = declarations
        .iter()
        .flat_map(|declaration| {
            declaration_schema_targets(declaration)
                .into_iter()
                .map(move |(path, symbol)| (declaration.id.as_str(), path, symbol))
        })
        .collect::<Vec<_>>();
    for candidate in candidates {
        let authority_owners = declaration_authority_targets
            .iter()
            .filter_map(|(id, path, symbol)| {
                (manifest.required_ids.contains(*id)
                    && authority_target_matches(candidate, path, symbol))
                .then_some(*id)
            })
            .chain(manifest.external_owners.iter().filter_map(|owner| {
                (manifest.required_ids.contains(&owner.id)
                    && authority_target_matches(candidate, &owner.path, &owner.symbol))
                .then_some(owner.id.as_str())
            }))
            .collect::<BTreeSet<_>>();
        let schema_owners = declaration_schema_targets
            .iter()
            .filter_map(|(id, path, symbol)| {
                (manifest.required_ids.contains(*id)
                    && authority_target_matches(candidate, path, symbol))
                .then_some(*id)
            })
            .collect::<BTreeSet<_>>();
        let owners = if authority_owners.is_empty() {
            &schema_owners
        } else {
            &authority_owners
        };
        let exemptions = manifest
            .exemptions
            .iter()
            .filter(|exemption| {
                authority_target_matches(candidate, &exemption.path, &exemption.symbol)
            })
            .collect::<Vec<_>>();
        if owners.is_empty() && exemptions.is_empty() {
            violations.push(identity_violation(
                &candidate.path,
                format!(
                    "discovered identity producer {}#{} is unregistered (identity signal {:?}, durable sink {:?}); add a required owner declaration/external owner or a structured exemption",
                    candidate.path,
                    candidate.symbol,
                    candidate.identity_signal,
                    candidate.sink_signal
                ),
            ));
        } else if authority_owners.len() > 1 {
            violations.push(identity_violation(
                &candidate.path,
                format!(
                    "discovered identity producer {}#{} is claimed by multiple owners {:?}",
                    candidate.path, candidate.symbol, authority_owners
                ),
            ));
        } else if !owners.is_empty() && !exemptions.is_empty() {
            violations.push(identity_violation(
                &candidate.path,
                format!(
                    "discovered identity producer {}#{} is both owned by {:?} and exempted; remove the redundant exemption",
                    candidate.path, candidate.symbol, owners
                ),
            ));
        }
    }
    violations
}

fn identity_authority_violations(root: &Path, declarations: &[IdentityDecl]) -> Vec<Violation> {
    let manifest = match load_authority_manifest(root) {
        Ok(manifest) => manifest,
        Err(violations) => return violations,
    };
    let candidates = match discover_identity_candidates(root, &manifest) {
        Ok(candidates) => candidates,
        Err(violations) => return violations,
    };
    authority_violations_against(root, declarations, &manifest, &candidates)
}

fn coupling_surfaces(root: &Path) -> Result<BTreeMap<String, CouplingSurface>, Vec<Violation>> {
    let text = read_repo_utf8(root, "golden-couplings.json", "golden coupling registry")
        .map_err(|detail| vec![identity_violation("<repo>", detail)])?;
    let parsed = JsonParser::new(&text).finish().map_err(|detail| {
        vec![identity_violation(
            "<repo>",
            format!("golden-couplings.json is not strict JSON: {detail}"),
        )]
    })?;
    let object = strict_json_object(&parsed, "golden-couplings.json")
        .and_then(|object| {
            strict_json_keys(
                object,
                &["schema", "note", "surfaces", "goldens"],
                "golden-couplings.json",
            )?;
            Ok(object)
        })
        .map_err(|detail| vec![identity_violation("<repo>", detail)])?;
    let schema = strict_json_field(object, "schema", "golden-couplings.json")
        .and_then(|value| strict_json_string(value, "golden coupling schema"))
        .map_err(|detail| vec![identity_violation("<repo>", detail)])?;
    if schema != GOLDEN_COUPLING_SCHEMA {
        return Err(vec![identity_violation(
            "<repo>",
            format!("golden-couplings.json must declare schema {GOLDEN_COUPLING_SCHEMA:?}"),
        )]);
    }
    strict_json_field(object, "note", "golden-couplings.json")
        .and_then(|value| strict_json_string(value, "golden coupling note"))
        .map_err(|detail| vec![identity_violation("<repo>", detail)])?;
    strict_json_field(object, "goldens", "golden-couplings.json")
        .and_then(|value| strict_json_array(value, "golden coupling goldens"))
        .map_err(|detail| vec![identity_violation("<repo>", detail)])?;
    let rows = strict_json_field(object, "surfaces", "golden-couplings.json")
        .and_then(|value| strict_json_array(value, "golden coupling surfaces"))
        .map_err(|detail| vec![identity_violation("<repo>", detail)])?;
    let mut surfaces = BTreeMap::new();
    let mut violations = Vec::new();
    for (index, value) in rows.iter().enumerate() {
        let context = format!("golden-couplings.json surface row {}", index + 1);
        let parsed = (|| -> Result<(String, CouplingSurface), String> {
            let row = strict_json_object(value, &context)?;
            let keys = row.keys().map(String::as_str).collect::<BTreeSet<_>>();
            let base = ["id", "file", "const", "version"]
                .into_iter()
                .collect::<BTreeSet<_>>();
            let with_domain = ["id", "file", "const", "version", "domain_const", "domain"]
                .into_iter()
                .collect::<BTreeSet<_>>();
            let with_fingerprint = [
                "id",
                "file",
                "const",
                "version",
                "domain_const",
                "domain",
                "schema_fingerprint",
            ]
            .into_iter()
            .collect::<BTreeSet<_>>();
            let external = [
                "id",
                "file",
                "symbol",
                "version",
                "domain",
                "schema_fingerprint",
            ]
            .into_iter()
            .collect::<BTreeSet<_>>();
            if keys != base && keys != with_domain && keys != with_fingerprint && keys != external {
                return Err(format!(
                    "{context} has noncanonical keys {keys:?}; use one complete Rust const surface or external symbol surface"
                ));
            }
            let string = |key: &str| {
                strict_json_field(row, key, &context)
                    .and_then(|value| strict_json_string(value, &format!("{context} {key}")))
            };
            let id = string("id")?;
            let file = string("file")?;
            let version = strict_json_field(row, "version", &context)
                .and_then(|value| strict_json_u32(value, &format!("{context} version")))?;
            if !id.contains(':') || id.chars().any(char::is_whitespace) {
                return Err(format!("{context} id {id:?} is not canonical"));
            }
            if !safe_relative(file) {
                return Err(format!(
                    "{context} has unsafe/noncanonical source path {file:?}"
                ));
            }
            if keys == external {
                let symbol = string("symbol")?;
                let domain = string("domain")?;
                let schema_fingerprint = string("schema_fingerprint")?;
                if !authority_symbol_is_canonical(symbol) {
                    return Err(format!(
                        "{context} has noncanonical external symbol {file}#{symbol}"
                    ));
                }
                if !domain_carries_version(domain, version) {
                    return Err(format!(
                        "{context} external domain {domain:?} must carry exact version {version}"
                    ));
                }
                if !canonical_schema_fingerprint(schema_fingerprint, version, 32) {
                    return Err(format!(
                        "{context} schema_fingerprint is empty or malformed; expected v{version}- followed by exactly 64 lowercase hexadecimal digits (BLAKE3-256)"
                    ));
                }
                return Ok((
                    id.to_string(),
                    CouplingSurface::External {
                        file: file.to_string(),
                        symbol: symbol.to_string(),
                        version,
                        domain: domain.to_string(),
                        schema_fingerprint: schema_fingerprint.to_string(),
                    },
                ));
            }
            let version_const = string("const")?;
            if !canonical_symbol(version_const) {
                return Err(format!(
                    "{context} has noncanonical Rust source {file}#{version_const}"
                ));
            }
            let domain_const = row
                .get("domain_const")
                .map(|value| strict_json_string(value, &format!("{context} domain_const")))
                .transpose()?
                .map(str::to_string);
            let domain = row
                .get("domain")
                .map(|value| strict_json_string(value, &format!("{context} domain")))
                .transpose()?
                .map(str::to_string);
            let schema_fingerprint = row
                .get("schema_fingerprint")
                .map(|value| strict_json_string(value, &format!("{context} schema_fingerprint")))
                .transpose()?
                .map(str::to_string);
            if domain_const.as_deref().is_some_and(|value| {
                parse_schema_constant_reference(value)
                    .ok()
                    .is_none_or(|constant| constant.canonical() != value)
            }) {
                return Err(format!("{context} domain_const is not canonical"));
            }
            if schema_fingerprint
                .as_deref()
                .is_some_and(|fingerprint| !canonical_schema_fingerprint(fingerprint, version, 32))
            {
                return Err(format!(
                    "{context} schema_fingerprint is empty or malformed; expected v{version}- followed by exactly 64 lowercase hexadecimal digits (BLAKE3-256)"
                ));
            }
            Ok((
                id.to_string(),
                CouplingSurface::Rust {
                    file: file.to_string(),
                    version_const: version_const.to_string(),
                    version,
                    domain_const,
                    domain,
                    schema_fingerprint,
                },
            ))
        })();
        match parsed {
            Ok((id, surface)) => {
                if surfaces.insert(id.clone(), surface).is_some() {
                    violations.push(identity_violation(
                        "<repo>",
                        format!("golden-couplings.json contains duplicate surface id {id:?}"),
                    ));
                }
            }
            Err(detail) => violations.push(identity_violation("<repo>", detail)),
        }
    }
    if violations.is_empty() {
        Ok(surfaces)
    } else {
        Err(violations)
    }
}

fn validate_owner_items(
    decl: &IdentityDecl,
    text: &str,
    index: &RustSourceIndex<'_>,
    references: &IdentityReferenceCache,
) -> Vec<Violation> {
    let mut violations = Vec::new();
    let fail = |detail| identity_violation(&decl.owner, format!("identity {}: {detail}", decl.id));

    if source_const_u32_with_scopes(text, &decl.version_const, &index.module_scopes)
        != Some(decl.version)
    {
        violations.push(fail(format!(
            "{} must declare u32 version {}; schema changes require a coupling bump",
            decl.version_const, decl.version
        )));
    }
    if let Some(domain_const) = &decl.domain_const {
        let constant = parse_schema_constant_reference(domain_const).ok();
        let value = constant.as_ref().and_then(|constant| {
            let path = constant.path.as_deref().unwrap_or(&decl.owner);
            references
                .constant(path, &constant.symbol)
                .ok()
                .and_then(|reference| normalized_string_constant_value(&reference.declaration))
        });
        if value != Some(decl.domain.as_str()) {
            violations.push(fail(format!(
                "{domain_const} must declare exact domain {:?}",
                decl.domain
            )));
        }
    }
    for (role, symbol) in [
        ("encoder", &decl.encoder),
        ("transport guard", &decl.transport_guard),
    ] {
        if !has_function_with_index(text, index, symbol) {
            violations.push(fail(format!(
                "owner source does not define exact {role} function {symbol:?}"
            )));
        }
    }
    for helper in &decl.encoder_helpers {
        if !has_function_with_index(text, index, helper) {
            violations.push(fail(format!(
                "owner source does not define exact encoder helper function {helper:?}"
            )));
        }
    }
    for function in decl
        .schema_functions
        .iter()
        .filter(|function| function.path.is_none())
    {
        if !has_function_with_index(text, index, &function.symbol) {
            violations.push(fail(format!(
                "owner source does not define one runtime-active schema function {:?}",
                function.symbol
            )));
        }
    }
    if !symbol_body_has_no_rest_pattern(text, &decl.field_guard) {
        violations.push(fail(format!(
            "field guard {:?} is missing or contains `..`; it must exhaustively destructure the owner type",
            decl.field_guard
        )));
    }
    if !guard_destructures_sources_with_scopes(
        text,
        &decl.field_guard,
        &decl.sources,
        &index.module_scopes,
    ) {
        violations.push(fail(format!(
            "field guard {:?} must explicitly destructure every declared source type {:?}",
            decl.field_guard, decl.sources
        )));
    }
    violations
}

fn validate_source_classification(
    decl: &IdentityDecl,
    text: &str,
    index: &RustSourceIndex<'_>,
) -> Vec<Violation> {
    let mut violations = Vec::new();
    let fail = |detail| identity_violation(&decl.owner, format!("identity {}: {detail}", decl.id));

    let declared_sources = decl.sources.iter().cloned().collect::<BTreeSet<_>>();
    let mut classified = BTreeSet::new();
    for field in &decl.source_fields {
        if !classified.insert(field.qualified.clone()) {
            violations.push(fail(format!(
                "source field {:?} is classified twice",
                field.qualified
            )));
        }
        let source = field.qualified.split_once('.').map(|(source, _)| source);
        if source.is_none_or(|source| !declared_sources.contains(source)) {
            violations.push(fail(format!(
                "source field {:?} names an undeclared source struct",
                field.qualified
            )));
        }
    }
    for source in &decl.sources {
        let Some(shape) = source_shape_with_scopes(text, source, &index.module_scopes) else {
            violations.push(fail(format!("source struct/enum {source:?} was not found")));
            continue;
        };
        if let SourceShape::Enum { tuple_variants, .. } = &shape
            && !tuple_variants.is_empty()
        {
            violations.push(fail(format!(
                "source enum {source:?} has tuple-payload variants {tuple_variants:?}; tuple positions need an explicit variant-qualified identity schema before this source can be registered"
            )));
            continue;
        }
        let actual = shape.fields();
        let expected = decl
            .source_fields
            .iter()
            .filter_map(|field| {
                field
                    .qualified
                    .strip_prefix(&format!("{source}."))
                    .map(str::to_string)
            })
            .collect::<BTreeSet<_>>();
        for field in actual.difference(&expected) {
            violations.push(fail(format!(
                "unclassified source field {source}.{field}; classify it as semantic, derived, or nonsemantic"
            )));
        }
        for field in expected.difference(actual) {
            violations.push(fail(format!(
                "declared source field {source}.{field} does not exist"
            )));
        }
    }

    let classes = decl
        .source_fields
        .iter()
        .map(|field| (field.qualified.as_str(), field.class))
        .collect::<BTreeMap<_, _>>();
    let mut bound_sources = BTreeSet::new();
    let mut bound_semantics = BTreeSet::new();
    for binding in &decl.source_bindings {
        if !bound_sources.insert(binding.source_field.as_str()) {
            violations.push(fail(format!(
                "semantic source field {:?} has multiple bindings",
                binding.source_field
            )));
        }
        if classes.get(binding.source_field.as_str()) != Some(&FieldClass::Semantic) {
            violations.push(fail(format!(
                "source binding {:?} must name a source field classified semantic",
                binding.source_field
            )));
        }
        for semantic in &binding.semantic_fields {
            if !bound_semantics.insert(semantic.as_str()) {
                violations.push(fail(format!(
                    "logical semantic field {semantic:?} is bound more than once"
                )));
            }
        }
    }
    for field in decl
        .source_fields
        .iter()
        .filter(|field| field.class == FieldClass::Semantic)
    {
        if !bound_sources.contains(field.qualified.as_str()) {
            violations.push(fail(format!(
                "semantic source field {:?} has no source_bindings entry",
                field.qualified
            )));
        }
    }
    let mut all_semantics = bound_semantics;
    for semantic in &decl.external_semantic_fields {
        if !all_semantics.insert(semantic.as_str()) {
            violations.push(fail(format!(
                "external semantic field {semantic:?} duplicates a source binding"
            )));
        }
    }
    let declared_semantics = decl
        .semantic_fields
        .iter()
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    for semantic in declared_semantics.difference(&all_semantics) {
        violations.push(fail(format!(
            "semantic field {semantic:?} has no source binding or external input classification"
        )));
    }
    for semantic in all_semantics.difference(&declared_semantics) {
        violations.push(fail(format!(
            "source/external binding names undeclared semantic field {semantic:?}"
        )));
    }
    violations
}

fn validate_mutations(decl: &IdentityDecl, references: &IdentityReferenceCache) -> Vec<Violation> {
    let mut violations = Vec::new();
    let fail = |detail| identity_violation(&decl.owner, format!("identity {}: {detail}", decl.id));

    let semantic = decl
        .semantic_fields
        .iter()
        .cloned()
        .collect::<BTreeSet<_>>();
    if semantic.len() != decl.semantic_fields.len() {
        violations.push(fail("semantic_fields contains duplicates".to_string()));
    }
    let mutation_fields = decl
        .mutations
        .iter()
        .map(|mutation| mutation.field.clone())
        .collect::<BTreeSet<_>>();
    if mutation_fields.len() != decl.mutations.len() {
        violations.push(fail(
            "mutations contains duplicate semantic fields".to_string(),
        ));
    }
    for field in semantic.difference(&mutation_fields) {
        violations.push(fail(format!(
            "semantic field {field:?} has no mutation test"
        )));
    }
    for field in mutation_fields.difference(&semantic) {
        violations.push(fail(format!(
            "mutation names unknown semantic field {field:?}"
        )));
    }
    let nonsemantic_sources = decl
        .source_fields
        .iter()
        .filter(|field| field.class == FieldClass::Nonsemantic)
        .map(|field| field.qualified.clone())
        .collect::<BTreeSet<_>>();
    let reasoned_exclusions = decl
        .excluded_fields
        .iter()
        .map(|(field, _)| field.clone())
        .collect::<BTreeSet<_>>();
    if reasoned_exclusions.len() != decl.excluded_fields.len() {
        violations.push(fail(
            "excluded_fields contains duplicate field names".to_string(),
        ));
    }
    for field in nonsemantic_sources.intersection(&reasoned_exclusions) {
        violations.push(fail(format!(
            "nonsemantic field {field:?} is declared both as a source classification and a reasoned external exclusion"
        )));
    }
    let expected_nonmovement = nonsemantic_sources
        .union(&reasoned_exclusions)
        .cloned()
        .collect::<BTreeSet<_>>();
    let mutation_counts = decl.nonsemantic_mutations.iter().fold(
        BTreeMap::<String, usize>::new(),
        |mut counts, mutation| {
            *counts.entry(mutation.field.clone()).or_default() += 1;
            counts
        },
    );
    for field in &expected_nonmovement {
        match mutation_counts.get(field).copied().unwrap_or(0) {
            1 => {}
            0 => violations.push(fail(format!(
                "nonsemantic/excluded field {field:?} has no non-movement test"
            ))),
            count => violations.push(fail(format!(
                "nonsemantic/excluded field {field:?} has {count} non-movement tests; exactly one is required"
            ))),
        }
    }
    for field in mutation_counts.keys() {
        if !expected_nonmovement.contains(field) {
            violations.push(fail(format!(
                "nonsemantic mutation names unknown source/excluded field {field:?}"
            )));
        }
    }
    for mutation in decl
        .mutations
        .iter()
        .chain(decl.nonsemantic_mutations.iter())
    {
        if let Err(detail) = references.test(&mutation.test_path, &mutation.test_symbol) {
            violations.push(fail(format!(
                "mutation target {}#{} must resolve to an exact #[test] function: {detail}",
                mutation.test_path, mutation.test_symbol,
            )));
        }
    }
    let Some((guard_path, guard_symbol)) = decl.version_guard.split_once('#') else {
        violations.push(fail("version_guard must be path#test_symbol".to_string()));
        return violations;
    };
    if let Err(detail) = references.test(guard_path, guard_symbol) {
        violations.push(fail(format!(
            "version guard {:?} must resolve to an exact #[test] function: {detail}",
            decl.version_guard,
        )));
    }
    if decl.encoding == "canonical-transport-exact-bits" && decl.transport_guard == "none" {
        violations.push(fail(
            "canonical transport encoding needs a closed exact-bit transport guard".to_string(),
        ));
    }
    violations
}

fn validate_coupling(
    decl: &IdentityDecl,
    surfaces: &BTreeMap<String, CouplingSurface>,
) -> Vec<Violation> {
    let fail = |detail| identity_violation(&decl.owner, format!("identity {}: {detail}", decl.id));
    let expected = CouplingSurface::Rust {
        file: decl.owner.clone(),
        version_const: decl.version_const.clone(),
        version: decl.version,
        domain_const: decl.domain_const.clone(),
        domain: Some(decl.domain.clone()),
        schema_fingerprint: Some(decl.schema_fingerprint.clone()),
    };
    let expected_row = format!(
        "{{\"id\": \"{}\", \"file\": \"{}\", \"const\": \"{}\", \"version\": {}, \"domain_const\": \"{}\", \"domain\": \"{}\", \"schema_fingerprint\": \"{}\"}}",
        json_escape(&decl.coupling_surface),
        json_escape(&decl.owner),
        json_escape(&decl.version_const),
        decl.version,
        json_escape(
            decl.domain_const
                .as_deref()
                .expect("identity declarations require domain_const")
        ),
        json_escape(&decl.domain),
        json_escape(&decl.schema_fingerprint),
    );
    let Some(surface) = surfaces.get(&decl.coupling_surface) else {
        return vec![fail(format!(
            "golden surface {:?} is missing from golden-couplings.json; add exact row {expected_row}",
            decl.coupling_surface
        ))];
    };
    if *surface == expected {
        Vec::new()
    } else {
        vec![fail(format!(
            "golden surface {:?} must exactly match owner/version/domain declaration: replace it with exact row {expected_row}; found {surface:?}",
            decl.coupling_surface
        ))]
    }
}

fn validate_external_couplings(
    root: &Path,
    manifest: &AuthorityManifest,
    surfaces: &BTreeMap<String, CouplingSurface>,
) -> (BTreeMap<String, u32>, Vec<Violation>) {
    let mut versions = BTreeMap::new();
    let mut violations = Vec::new();
    let external_ids = manifest
        .external_owners
        .iter()
        .map(|owner| owner.id.as_str())
        .collect::<BTreeSet<_>>();

    for owner in &manifest.external_owners {
        let fingerprint = match external_owner_schema_fingerprint(root, owner, &manifest.exemptions)
        {
            Ok(fingerprint) => fingerprint,
            Err(detail) => {
                violations.push(identity_violation(
                    &owner.path,
                    format!(
                        "identity {}: external golden coupling fingerprint is unavailable: {detail}",
                        owner.id
                    ),
                ));
                continue;
            }
        };
        let expected = CouplingSurface::External {
            file: owner.path.clone(),
            symbol: owner.symbol.clone(),
            version: owner.version,
            domain: owner.domain.clone(),
            schema_fingerprint: fingerprint.clone(),
        };
        let expected_row = format!(
            "{{\"id\": \"{}\", \"file\": \"{}\", \"symbol\": \"{}\", \"version\": {}, \"domain\": \"{}\", \"schema_fingerprint\": \"{}\"}}",
            json_escape(&owner.id),
            json_escape(&owner.path),
            json_escape(&owner.symbol),
            owner.version,
            json_escape(&owner.domain),
            json_escape(&fingerprint),
        );
        match surfaces.get(&owner.id) {
            None => violations.push(identity_violation(
                &owner.path,
                format!(
                    "identity {}: external golden surface is missing from golden-couplings.json; add exact row {expected_row}",
                    owner.id
                ),
            )),
            Some(surface) if *surface != expected => violations.push(identity_violation(
                &owner.path,
                format!(
                    "identity {}: external golden surface must exactly match authority path/symbol/version/domain declaration and producer fingerprint: replace it with exact row {expected_row}; found {surface:?}",
                    owner.id
                ),
            )),
            Some(_) => {
                versions.insert(owner.id.clone(), owner.version);
            }
        }
    }

    for (id, surface) in surfaces {
        if matches!(surface, CouplingSurface::External { .. })
            && !external_ids.contains(id.as_str())
        {
            violations.push(identity_violation(
                "<repo>",
                format!(
                    "golden-couplings.json contains stale external surface {id:?} with no matching identity-authorities.json external owner"
                ),
            ));
        }
    }

    (versions, violations)
}

pub(super) fn external_coupling_versions(
    root: &Path,
) -> Result<BTreeMap<String, u32>, Vec<Violation>> {
    let manifest = load_authority_manifest(root)?;
    let surfaces = coupling_surfaces(root)?;
    let (versions, violations) = validate_external_couplings(root, &manifest, &surfaces);
    if violations.is_empty() {
        Ok(versions)
    } else {
        Err(violations)
    }
}

fn validate_declaration(
    decl: &IdentityDecl,
    text: &str,
    index: &RustSourceIndex<'_>,
    references: &IdentityReferenceCache,
) -> Vec<Violation> {
    let mut violations = validate_owner_items(decl, text, index, references);
    violations.extend(validate_source_classification(decl, text, index));
    violations.extend(validate_mutations(decl, references));
    violations
}

fn load_declarations(root: &Path) -> (Vec<IdentityDecl>, Vec<Violation>) {
    struct PendingSource {
        owner: String,
        text: String,
        declarations: Vec<IdentityDecl>,
        violations: Vec<Violation>,
    }

    let mut declarations = Vec::new();
    let mut violations = Vec::new();
    let mut pending = Vec::new();
    // Fail closed on an unloadable or inconsistent authority manifest
    // (bead kczf7): covered-exemption parts of schema fingerprints are
    // unknowable without the manifest, so fingerprints computed here
    // must never reach golden-row comparison — an operator copying a
    // "replace it with exact row" printed in that state would pin a
    // degraded value. The manifest violations themselves are reported
    // by identity_authority_violations.
    let (exemptions, manifest_resolved) = match load_authority_manifest(root) {
        Ok(manifest) => (manifest.exemptions, true),
        Err(_) => (Vec::new(), false),
    };
    let (sources, source_violations) = source_files(root);
    violations.extend(source_violations);
    for path in sources {
        let owner = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .display()
            .to_string();
        let metadata = match std::fs::metadata(&path) {
            Ok(metadata) => metadata,
            Err(error) => {
                violations.push(identity_violation(
                    &owner,
                    format!("identity declaration scan cannot inspect Rust source: {error}"),
                ));
                continue;
            }
        };
        if metadata.len() > MAX_SOURCE_BYTES {
            violations.push(identity_violation(
                &owner,
                format!("source exceeds identity scan cap of {MAX_SOURCE_BYTES} bytes"),
            ));
            continue;
        }
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(error) => {
                violations.push(identity_violation(
                    &owner,
                    format!("identity declaration scan cannot read Rust source: {error}"),
                ));
                continue;
            }
        };
        if identity_marker_lines(&text).is_empty() {
            continue;
        }
        let module_scopes = rust_owner_scopes(&text, "mod", rust_module_owner);
        let (found, parse_violations) =
            declaration_blocks_with_scopes(&owner, &text, &module_scopes);
        pending.push(PendingSource {
            owner,
            text,
            declarations: found,
            violations: parse_violations,
        });
    }
    let inline_sources = pending
        .iter()
        .map(|source| (source.owner.clone(), source.text.as_str()))
        .collect::<BTreeMap<_, _>>();
    let references = IdentityReferenceCache::build(
        root,
        pending.iter().flat_map(|source| source.declarations.iter()),
        &inline_sources,
    );
    drop(inline_sources);
    for mut source in pending {
        let source_index = RustSourceIndex::new(&source.text);
        for declaration in &mut source.declarations {
            match identity_byte_schema_base_hash_with_references(
                root,
                declaration,
                &source.text,
                &source_index,
                &references,
                &exemptions,
            ) {
                Ok(hash) => declaration.byte_schema_base_hash = Some(hash),
                Err(detail) => {
                    source
                        .violations
                        .push(identity_violation(&source.owner, detail));
                }
            }
            match identity_schema_base_hash_with_index(
                root,
                declaration,
                &source.text,
                &source_index,
                &references,
                &exemptions,
            ) {
                Ok(hash) => declaration.schema_base_hash = Some(hash),
                Err(detail) => {
                    source
                        .violations
                        .push(identity_violation(&source.owner, detail));
                }
            }
            source.violations.extend(validate_declaration(
                declaration,
                &source.text,
                &source_index,
                &references,
            ));
        }
        declarations.append(&mut source.declarations);
        violations.append(&mut source.violations);
    }
    declarations.sort_by(|left, right| left.id.cmp(&right.id));
    if declarations.len() > MAX_DECLARATIONS {
        violations.push(identity_violation(
            "<repo>",
            format!(
                "identity declaration count {} exceeds cap {MAX_DECLARATIONS}",
                declarations.len()
            ),
        ));
    }
    let mut duplicate_ids = false;
    for pair in declarations.windows(2) {
        if pair[0].id == pair[1].id {
            duplicate_ids = true;
            violations.push(identity_violation(
                "<repo>",
                format!("duplicate semantic identity id {:?}", pair[0].id),
            ));
        }
    }
    let fingerprints_resolved = if duplicate_ids || !manifest_resolved {
        false
    } else {
        let dependency_violations = resolve_schema_fingerprints(&mut declarations);
        let resolved = dependency_violations.is_empty();
        violations.extend(dependency_violations);
        resolved
    };
    // Parse the golden independently of declaration resolution: one unrelated
    // dependency error must not hide a malformed pin. Exact declaration and
    // external-owner comparisons still wait for the complete fingerprint set.
    match coupling_surfaces(root) {
        Ok(surfaces) => {
            if fingerprints_resolved {
                for declaration in &declarations {
                    violations.extend(validate_coupling(declaration, &surfaces));
                }
                if let Ok(manifest) = load_authority_manifest(root) {
                    let (_, external_violations) =
                        validate_external_couplings(root, &manifest, &surfaces);
                    violations.extend(external_violations);
                }
            } else if !manifest_resolved {
                violations.push(identity_violation(
                    "<repo>",
                    "golden-coupling replacement-row advice suppressed: the authority \
                     manifest is inconsistent, so schema fingerprints computed now would \
                     omit covered-exemption parts; reconcile identity-authorities.json \
                     with the REQUIRED_IDENTITY_IDS baseline and re-run before trusting \
                     any printed row (bead kczf7)"
                        .to_string(),
                ));
            }
        }
        Err(coupling_violations) => violations.extend(coupling_violations),
    }
    (declarations, violations)
}

fn render_string_array(out: &mut String, values: impl IntoIterator<Item = String>) {
    out.push('[');
    for (index, value) in values.into_iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        let _ = write!(out, "\"{}\"", json_escape(&value));
    }
    out.push(']');
}

fn render_registry(
    root: &Path,
    declarations: &[IdentityDecl],
    external_owners: &[ExternalOwner],
    exemptions: &[IdentityExemption],
) -> Result<String, String> {
    let mut out = format!(
        "{{\n\"schema\": \"{REGISTRY_SCHEMA_V2}\",\n\"implementation_fingerprint_algorithm\": \"{SCHEMA_FINGERPRINT_ALGORITHM}\",\n\"byte_schema_fingerprint_algorithm\": \"{BYTE_SCHEMA_FINGERPRINT_ALGORITHM}\",\n\"identities\": [\n"
    );
    for (index, declaration) in declarations.iter().enumerate() {
        if index > 0 {
            out.push_str(",\n");
        }
        let _ = write!(
            out,
            "{{\"id\":\"{}\",\"owner\":\"{}\",\"version_const\":\"{}\",\"version\":{},\"domain\":\"{}\",\"encoder\":\"{}\",\"digest\":\"{}\",\"encoding\":\"{}\",\"implementation_fingerprint\":\"{}\",\"byte_schema_fingerprint\":\"{}\",\"coupling_surface\":\"{}\",\"sources\":",
            json_escape(&declaration.id),
            json_escape(&declaration.owner),
            json_escape(&declaration.version_const),
            declaration.version,
            json_escape(&declaration.domain),
            json_escape(&declaration.encoder),
            json_escape(&declaration.digest),
            json_escape(&declaration.encoding),
            json_escape(&declaration.schema_fingerprint),
            json_escape(&declaration.byte_schema_fingerprint),
            json_escape(&declaration.coupling_surface),
        );
        render_string_array(&mut out, declaration.sources.clone());
        out.push_str(",\"encoder_helpers\":");
        render_string_array(&mut out, declaration.encoder_helpers.clone());
        out.push_str(",\"schema_functions\":");
        render_string_array(
            &mut out,
            declaration
                .schema_functions
                .iter()
                .map(SchemaFunction::canonical),
        );
        out.push_str(",\"schema_constants\":");
        render_string_array(
            &mut out,
            declaration
                .schema_constants
                .iter()
                .map(SchemaConstant::canonical),
        );
        if !declaration.schema_types.is_empty() {
            out.push_str(",\"schema_types\":");
            render_string_array(
                &mut out,
                declaration.schema_types.iter().map(SchemaType::canonical),
            );
        }
        out.push_str(",\"schema_dependencies\":");
        render_string_array(&mut out, declaration.schema_dependencies.clone());
        out.push_str(",\"source_fields\":");
        render_string_array(
            &mut out,
            declaration.source_fields.iter().map(|field| {
                field.reason.as_ref().map_or_else(
                    || format!("{}:{}", field.qualified, field.class.name()),
                    |reason| format!("{}:{}:{reason}", field.qualified, field.class.name()),
                )
            }),
        );
        out.push_str(",\"source_bindings\":");
        render_string_array(
            &mut out,
            declaration.source_bindings.iter().map(|binding| {
                format!(
                    "{}>{}",
                    binding.source_field,
                    binding.semantic_fields.join("+")
                )
            }),
        );
        out.push_str(",\"external_semantic_fields\":");
        render_string_array(&mut out, declaration.external_semantic_fields.clone());
        out.push_str(",\"semantic_fields\":");
        render_string_array(&mut out, declaration.semantic_fields.clone());
        out.push_str(",\"excluded_fields\":");
        render_string_array(
            &mut out,
            declaration
                .excluded_fields
                .iter()
                .map(|(field, reason)| format!("{field}:{reason}")),
        );
        out.push_str(",\"consumers\":");
        let mut consumers = declaration.consumers.clone();
        consumers.sort();
        render_string_array(&mut out, consumers);
        out.push_str(",\"mutations\":");
        render_string_array(
            &mut out,
            declaration.mutations.iter().map(|mutation| {
                format!(
                    "{}:{}#{}",
                    mutation.field, mutation.test_path, mutation.test_symbol
                )
            }),
        );
        out.push_str(",\"nonsemantic_mutations\":");
        render_string_array(
            &mut out,
            declaration.nonsemantic_mutations.iter().map(|mutation| {
                format!(
                    "{}:{}#{}",
                    mutation.field, mutation.test_path, mutation.test_symbol
                )
            }),
        );
        let _ = write!(
            out,
            ",\"field_guard\":\"{}\",\"transport_guard\":\"{}\",\"version_guard\":\"{}\"}}",
            json_escape(&declaration.field_guard),
            json_escape(&declaration.transport_guard),
            json_escape(&declaration.version_guard),
        );
    }
    out.push_str("\n],\n\"external_authorities\": [\n");
    for (index, owner) in external_owners.iter().enumerate() {
        if index > 0 {
            out.push_str(",\n");
        }
        let fingerprint = external_owner_schema_fingerprint(root, owner, exemptions)?;
        let byte_schema_fingerprint = external_owner_byte_schema_fingerprint(owner, &fingerprint);
        let _ = write!(
            out,
            "{{\"id\":\"{}\",\"owner\":\"{}\",\"symbol\":\"{}\",\"version\":{},\"domain\":\"{}\",\"implementation_fingerprint\":\"{}\",\"byte_schema_fingerprint\":\"{}\",\"schema_children\":",
            json_escape(&owner.id),
            json_escape(&owner.path),
            json_escape(&owner.symbol),
            owner.version,
            json_escape(&owner.domain),
            json_escape(&fingerprint),
            json_escape(&byte_schema_fingerprint),
        );
        render_string_array(
            &mut out,
            exemptions
                .iter()
                .filter(|exemption| {
                    exemption.covered_by == owner.id && exemption.path == owner.path
                })
                .map(|exemption| {
                    format!(
                        "{}#{}:{}",
                        exemption.path, exemption.symbol, exemption.reason
                    )
                }),
        );
        out.push('}');
    }
    out.push_str("\n],\n\"exemptions\": [\n");
    let mut rendered_exemptions = exemptions.to_vec();
    rendered_exemptions.sort_by(|left, right| {
        (&left.path, &left.symbol, &left.reason, &left.covered_by).cmp(&(
            &right.path,
            &right.symbol,
            &right.reason,
            &right.covered_by,
        ))
    });
    for (index, exemption) in rendered_exemptions.iter().enumerate() {
        if index > 0 {
            out.push_str(",\n");
        }
        let fingerprint = exemption_schema_fingerprint(root, exemption)?;
        let _ = write!(
            out,
            "{{\"path\":\"{}\",\"symbol\":\"{}\",\"reason\":\"{}\",\"covered_by\":\"{}\",\"implementation_fingerprint\":\"{}\"}}",
            json_escape(&exemption.path),
            json_escape(&exemption.symbol),
            json_escape(&exemption.reason),
            json_escape(&exemption.covered_by),
            json_escape(&fingerprint),
        );
    }
    out.push_str("\n]\n}\n");
    Ok(out)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RegistryFingerprints {
    implementation: Option<String>,
    byte_schema: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RegistryEpoch {
    V1,
    V2,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RegistrySnapshot {
    epoch: RegistryEpoch,
    fingerprints: BTreeMap<(String, u32), RegistryFingerprints>,
}

fn registry_fingerprints(text: &str) -> Result<RegistrySnapshot, String> {
    let parsed = JsonParser::new(text)
        .finish()
        .map_err(|detail| format!("identity registry is not strict JSON: {detail}"))?;
    let object = strict_json_object(&parsed, "identity registry")?;
    let keys = object.keys().map(String::as_str).collect::<BTreeSet<_>>();
    let minimal_legacy = ["schema", "identities"]
        .into_iter()
        .collect::<BTreeSet<_>>();
    let legacy = ["schema", "identities", "external_authorities"]
        .into_iter()
        .collect::<BTreeSet<_>>();
    let v1_current = [
        "schema",
        "schema_fingerprint_algorithm",
        "identities",
        "external_authorities",
        "exemptions",
    ]
    .into_iter()
    .collect::<BTreeSet<_>>();
    let v2_current = [
        "schema",
        "implementation_fingerprint_algorithm",
        "byte_schema_fingerprint_algorithm",
        "identities",
        "external_authorities",
        "exemptions",
    ]
    .into_iter()
    .collect::<BTreeSet<_>>();
    let schema = strict_json_field(object, "schema", "identity registry")
        .and_then(|value| strict_json_string(value, "identity registry schema"))?;
    let (epoch, implementation_field, implementation_required, byte_schema_required) = match schema
    {
        REGISTRY_SCHEMA_V1 => {
            if keys != minimal_legacy && keys != legacy && keys != v1_current {
                return Err(format!(
                    "v1 identity registry has noncanonical top-level keys {keys:?}"
                ));
            }
            let current_algorithm = if let Some(value) = object.get("schema_fingerprint_algorithm")
            {
                let algorithm = strict_json_string(
                    value,
                    "identity registry implementation fingerprint algorithm",
                )?;
                if algorithm != SCHEMA_FINGERPRINT_ALGORITHM {
                    return Err(format!(
                        "identity registry implementation fingerprint algorithm {algorithm:?} is not supported"
                    ));
                }
                true
            } else {
                false
            };
            (
                RegistryEpoch::V1,
                "schema_fingerprint",
                current_algorithm,
                false,
            )
        }
        REGISTRY_SCHEMA_V2 => {
            if keys != v2_current {
                return Err(format!(
                    "v2 identity registry has noncanonical top-level keys {keys:?}"
                ));
            }
            let implementation_algorithm = strict_json_field(
                object,
                "implementation_fingerprint_algorithm",
                "identity registry",
            )
            .and_then(|value| {
                strict_json_string(
                    value,
                    "identity registry implementation fingerprint algorithm",
                )
            })?;
            if implementation_algorithm != SCHEMA_FINGERPRINT_ALGORITHM {
                return Err(format!(
                    "identity registry implementation fingerprint algorithm {implementation_algorithm:?} is not supported"
                ));
            }
            let byte_schema_algorithm = strict_json_field(
                object,
                "byte_schema_fingerprint_algorithm",
                "identity registry",
            )
            .and_then(|value| {
                strict_json_string(value, "identity registry byte-schema fingerprint algorithm")
            })?;
            if byte_schema_algorithm != BYTE_SCHEMA_FINGERPRINT_ALGORITHM {
                return Err(format!(
                    "identity registry byte-schema fingerprint algorithm {byte_schema_algorithm:?} is not supported"
                ));
            }
            (RegistryEpoch::V2, "implementation_fingerprint", true, true)
        }
        _ => {
            return Err(format!(
                "identity registry schema {schema:?} is not supported"
            ));
        }
    };
    let identities = strict_json_field(object, "identities", "identity registry")
        .and_then(|value| strict_json_array(value, "identity registry identities"))?;
    let empty = Vec::new();
    let external = object
        .get("external_authorities")
        .map(|value| strict_json_array(value, "identity registry external_authorities"))
        .transpose()?
        .unwrap_or(&empty);
    let mut fingerprints = BTreeMap::new();
    let mut ids = BTreeSet::new();
    for (section, rows) in [
        ("identities", identities),
        ("external_authorities", external),
    ] {
        for (index, value) in rows.iter().enumerate() {
            let context = format!("identity registry {section} row {}", index + 1);
            let row = strict_json_object(value, &context)?;
            let id = strict_json_field(row, "id", &context)
                .and_then(|value| strict_json_string(value, &format!("{context} id")))?;
            let version = strict_json_field(row, "version", &context)
                .and_then(|value| strict_json_u32(value, &format!("{context} version")))?;
            let implementation = row
                .get(implementation_field)
                .map(|value| {
                    strict_json_string(value, &format!("{context} {implementation_field}"))
                })
                .transpose()?;
            let byte_schema = row
                .get("byte_schema_fingerprint")
                .map(|value| {
                    strict_json_string(value, &format!("{context} byte_schema_fingerprint"))
                })
                .transpose()?;
            if schema == REGISTRY_SCHEMA_V1
                && (row.contains_key("implementation_fingerprint") || byte_schema.is_some())
            {
                return Err(format!(
                    "{context} mixes v2 fingerprints into a v1 registry"
                ));
            }
            if schema == REGISTRY_SCHEMA_V2 && row.contains_key("schema_fingerprint") {
                return Err(format!(
                    "{context} carries legacy schema_fingerprint in a v2 registry"
                ));
            }
            if implementation_required && implementation.is_none() {
                return Err(format!(
                    "{context} is missing {implementation_field} under {SCHEMA_FINGERPRINT_ALGORITHM}"
                ));
            }
            if byte_schema_required && byte_schema.is_none() {
                return Err(format!(
                    "{context} is missing byte_schema_fingerprint under {BYTE_SCHEMA_FINGERPRINT_ALGORITHM}"
                ));
            }
            if !id.contains(':') || id.chars().any(char::is_whitespace) {
                return Err(format!("{context} id {id:?} is not canonical"));
            }
            if let Some(fingerprint) = implementation {
                let canonical = if implementation_required {
                    canonical_schema_fingerprint(fingerprint, version, 32)
                } else {
                    canonical_schema_fingerprint(fingerprint, version, 8)
                        || canonical_schema_fingerprint(fingerprint, version, 32)
                };
                if !canonical {
                    return Err(format!(
                        "{context} {implementation_field} is not canonical for version {version}"
                    ));
                }
            }
            if let Some(fingerprint) = byte_schema
                && !canonical_schema_fingerprint(fingerprint, version, 32)
            {
                return Err(format!(
                    "{context} byte_schema_fingerprint is not canonical for version {version}"
                ));
            }
            if !ids.insert(id.to_string()) {
                return Err(format!("identity registry duplicates id {id:?}"));
            }
            if fingerprints
                .insert(
                    (id.to_string(), version),
                    RegistryFingerprints {
                        implementation: implementation.map(str::to_string),
                        byte_schema: byte_schema.map(str::to_string),
                    },
                )
                .is_some()
            {
                return Err(format!(
                    "identity registry duplicates id/version {id:?} v{version}"
                ));
            }
        }
    }
    if let Some(value) = object.get("exemptions") {
        let rows = strict_json_array(value, "identity registry exemptions")?;
        let mut targets = BTreeSet::new();
        for (index, value) in rows.iter().enumerate() {
            let context = format!("identity registry exemptions row {}", index + 1);
            let row = strict_json_object(value, &context)?;
            let fingerprint_field = if schema == REGISTRY_SCHEMA_V2 {
                "implementation_fingerprint"
            } else {
                "schema_fingerprint"
            };
            strict_json_keys(
                row,
                &["path", "symbol", "reason", "covered_by", fingerprint_field],
                &context,
            )?;
            let string = |key: &str| {
                strict_json_field(row, key, &context)
                    .and_then(|value| strict_json_string(value, &format!("{context} {key}")))
            };
            let path = string("path")?;
            let symbol = string("symbol")?;
            string("reason")?;
            string("covered_by")?;
            let fingerprint = string(fingerprint_field)?;
            if !safe_relative(path) || !authority_symbol_is_canonical(symbol) {
                return Err(format!(
                    "{context} target {path}#{symbol} is unsafe/noncanonical"
                ));
            }
            if !canonical_schema_fingerprint(fingerprint, 1, 32) {
                return Err(format!(
                    "{context} {fingerprint_field} is not a canonical BLAKE3-256 digest"
                ));
            }
            if !targets.insert((path, symbol)) {
                return Err(format!(
                    "identity registry duplicates exemption {path}#{symbol}"
                ));
            }
        }
    }
    Ok(RegistrySnapshot {
        epoch,
        fingerprints,
    })
}

fn git_registry(root: &Path, revision: &str) -> Result<String, String> {
    let output = Command::new("git")
        .args(["show", &format!("{revision}:{REGISTRY_FILE}")])
        .current_dir(root)
        .output()
        .map_err(|error| format!("cannot spawn git show for retained registry: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "git show {revision}:{REGISTRY_FILE} failed with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    String::from_utf8(output.stdout)
        .map_err(|error| format!("retained registry at {revision} is not UTF-8: {error}"))
}

fn git_registry_history(root: &Path) -> Result<Vec<String>, String> {
    #[cfg(test)]
    if !root.join(".git").exists() {
        return Ok(Vec::new());
    }

    let output = Command::new("git")
        .args([
            "log",
            "--format=%H",
            "--diff-filter=AM",
            "--",
            REGISTRY_FILE,
        ])
        .current_dir(root)
        .output()
        .map_err(|error| format!("cannot spawn git log for schema history: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "git log for {REGISTRY_FILE} failed with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let revisions = String::from_utf8(output.stdout)
        .map_err(|error| format!("git log emitted non-UTF-8 revision data: {error}"))?;
    revisions
        .lines()
        .map(|revision| git_registry(root, revision))
        .collect()
}

fn schema_history_violations(
    root: &Path,
    expected_registry: &str,
) -> Result<Vec<Violation>, String> {
    let mut violations = Vec::new();
    let mut baselines = BTreeSet::new();
    for baseline in git_registry_history(root)? {
        if baselines.insert(baseline.clone()) {
            violations.extend(schema_history_against(expected_registry, &baseline));
        }
    }
    violations.sort_by(|left, right| {
        (&left.crate_name, &left.detail).cmp(&(&right.crate_name, &right.detail))
    });
    violations
        .dedup_by(|left, right| left.crate_name == right.crate_name && left.detail == right.detail);
    Ok(violations)
}

fn schema_history_against(expected_registry: &str, baseline: &str) -> Vec<Violation> {
    let previous = match registry_fingerprints(baseline) {
        Ok(previous) => previous,
        Err(detail) => {
            return vec![identity_violation(
                "<repo>",
                format!("retained identity registry is malformed: {detail}"),
            )];
        }
    };
    let current = match registry_fingerprints(expected_registry) {
        Ok(current) => current,
        Err(detail) => {
            return vec![identity_violation(
                "<repo>",
                format!("generated identity registry is malformed: {detail}"),
            )];
        }
    };
    if previous.epoch == RegistryEpoch::V2 && current.epoch != RegistryEpoch::V2 {
        return vec![identity_violation(
            "<repo>",
            "identity registry schema regressed from v2 to v1; byte-schema fingerprints cannot be downgraded away",
        )];
    }
    let previous_by_id = previous
        .fingerprints
        .iter()
        .map(|((id, version), fingerprints)| (id, (*version, fingerprints)))
        .collect::<BTreeMap<_, _>>();
    let current_by_id = current
        .fingerprints
        .iter()
        .map(|((id, version), fingerprints)| (id, (*version, fingerprints)))
        .collect::<BTreeMap<_, _>>();
    let mut violations = Vec::new();
    for (id, (previous_version, previous_fingerprints)) in previous_by_id {
        let Some((version, fingerprints)) = current_by_id.get(id) else {
            violations.push(identity_violation(
                "<repo>",
                format!(
                    "retained identity {id} v{previous_version} was removed from the generated registry; keep a tombstone declaration or provide an explicit migration before removing replay authority"
                ),
            ));
            continue;
        };
        if *version < previous_version {
            violations.push(identity_violation(
                "<repo>",
                format!(
                    "identity {id} version regressed from retained v{previous_version} to v{version}"
                ),
            ));
        } else if *version == previous_version
            && let Some(previous_fingerprint) = &previous_fingerprints.byte_schema
            && fingerprints.byte_schema.as_ref() != Some(previous_fingerprint)
        {
            violations.push(identity_violation(
                "<repo>",
                format!(
                    "identity {id} changed byte-schema fingerprint at retained version {version} ({previous_fingerprint} -> {}); bump the schema/domain/coupling version before regeneration",
                    fingerprints.byte_schema.as_deref().unwrap_or("<missing>")
                ),
            ));
        }
    }
    violations
}

pub(super) fn check_identities(root: &Path) -> Vec<Violation> {
    let (declarations, mut violations) = load_declarations(root);
    violations.extend(identity_authority_violations(root, &declarations));
    if !violations.is_empty() {
        return violations;
    }
    let manifest = match load_authority_manifest(root) {
        Ok(manifest) => manifest,
        Err(manifest_violations) => return manifest_violations,
    };
    let expected = match render_registry(
        root,
        &declarations,
        &manifest.external_owners,
        &manifest.exemptions,
    ) {
        Ok(expected) => expected,
        Err(detail) => return vec![identity_violation("<repo>", detail)],
    };
    match schema_history_violations(root, &expected) {
        Ok(history_violations) => violations.extend(history_violations),
        Err(detail) => violations.push(identity_violation(
            "<repo>",
            format!("schema history is unavailable: {detail}"),
        )),
    }
    match read_repo_utf8(root, REGISTRY_FILE, "generated identity registry") {
        Ok(actual) if actual == expected => {}
        Ok(actual) => {
            let mismatch = actual
                .bytes()
                .zip(expected.bytes())
                .position(|(left, right)| left != right)
                .unwrap_or_else(|| actual.len().min(expected.len()));
            violations.push(identity_violation(
                "<repo>",
                format!(
                    "{REGISTRY_FILE} is stale at byte {mismatch}; run `cargo run -p xtask -- generate-identities` after reviewing schema/domain coupling bumps"
                ),
            ));
        }
        Err(error) => violations.push(identity_violation(
            "<repo>",
            format!("{REGISTRY_FILE} is missing or unreadable: {error}"),
        )),
    }
    violations
}

pub(super) fn generate_identities(root: &Path) -> ExitCode {
    let (declarations, mut violations) = load_declarations(root);
    violations.extend(identity_authority_violations(root, &declarations));
    if !violations.is_empty() {
        for violation in violations {
            eprintln!("VIOLATION [{}] {}", violation.check, violation.detail);
        }
        return ExitCode::FAILURE;
    }
    let manifest = match load_authority_manifest(root) {
        Ok(manifest) => manifest,
        Err(violations) => {
            for violation in violations {
                eprintln!("VIOLATION [{}] {}", violation.check, violation.detail);
            }
            return ExitCode::FAILURE;
        }
    };
    let registry = match render_registry(
        root,
        &declarations,
        &manifest.external_owners,
        &manifest.exemptions,
    ) {
        Ok(registry) => registry,
        Err(detail) => {
            eprintln!("VIOLATION [semantic-identities] {detail}");
            return ExitCode::FAILURE;
        }
    };
    let history_violations = match schema_history_violations(root, &registry) {
        Ok(violations) => violations,
        Err(detail) => {
            eprintln!("VIOLATION [semantic-identities] schema history is unavailable: {detail}");
            return ExitCode::FAILURE;
        }
    };
    if !history_violations.is_empty() {
        for violation in history_violations {
            eprintln!("VIOLATION [{}] {}", violation.check, violation.detail);
        }
        return ExitCode::FAILURE;
    }
    if let Err(error) = std::fs::write(root.join(REGISTRY_FILE), registry) {
        eprintln!("error writing {REGISTRY_FILE}: {error}");
        return ExitCode::FAILURE;
    }
    eprintln!(
        "semantic identity registry updated: {} owner declarations -> {REGISTRY_FILE}",
        declarations.len()
    );
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_root(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "frankensim-identity-registry-{tag}-{}",
            std::process::id()
        ))
    }

    fn empty_authority_manifest() -> AuthorityManifest {
        AuthorityManifest {
            required_ids: BTreeSet::new(),
            external_owners: Vec::new(),
            exemptions: Vec::new(),
        }
    }

    fn discover_identity_candidates(root: &Path) -> Vec<IdentityCandidate> {
        super::discover_identity_candidates(root, &empty_authority_manifest())
            .expect("valid identity-discovery fixture")
    }

    fn discover_script_candidates(path: &str, text: &str) -> Vec<IdentityCandidate> {
        super::discover_script_candidates(path, text).expect("valid script fixture")
    }

    fn shell_function_blocks(text: &str) -> Vec<(String, &str)> {
        super::shell_function_blocks(text).expect("valid shell function fixture")
    }

    fn primary_script_blocks<'a>(path: &str, text: &'a str, symbol: &str) -> Vec<&'a str> {
        super::primary_script_blocks(path, text, symbol)
            .expect("valid primary-script fixture")
            .into_iter()
            .map(|block| block.text)
            .collect()
    }

    fn executable_script_views(path: &str, text: &str) -> (String, String) {
        super::executable_script_views(path, text).expect("valid executable-script fixture")
    }

    fn owner_source(extra_field: &str, semantic_fields: &str, mutations: &str) -> String {
        format!(
            r#"pub const MINI_VERSION: u32 = 1;
pub const MINI_DOMAIN: &str = "org.frankensim.mini.v1";
pub const MINI_TAG: u8 = 1;
pub const MINI_DECL: &[&str] = &[
    "frankensim-identity-schema-v1",
    "id=mini:identity",
    "version_const=MINI_VERSION",
    "version=1",
    "domain=org.frankensim.mini.v1",
    "domain_const=MINI_DOMAIN",
    "encoder=encode_mini",
    "encoder_helpers=none",
    "schema_functions=none",
    "schema_constants=MINI_TAG",
    "schema_dependencies=none",
    "digest=fnv1a64",
    "encoding=typed-binary",
    "sources=Mini",
    "source_fields=Mini.a:semantic",
    "source_bindings=Mini.a>a",
    "external_semantic_fields=none",
    "semantic_fields={semantic_fields}",
    "excluded_fields=none",
    "consumers=fixture-consumer",
    "mutations={mutations}",
    "nonsemantic_mutations=none",
    "field_guard=classify_mini",
    "transport_guard=encode_mini",
    "version_guard=crates/mini/src/lib.rs#version_refuses",
    "coupling_surface=mini:identity",
];
pub struct Mini {{
    pub a: u64,
    {extra_field}
}}
fn classify_mini(value: &Mini) {{
    let Mini {{ a: _ }} = value;
}}
fn encode_mini() {{}}
#[test]
fn mutation_a() {{ assert_eq!(1_u8, 1_u8); }}
#[test]
fn version_refuses() {{ assert_eq!(MINI_VERSION, 1); }}
"#
        )
    }

    fn seed_fixture(tag: &str, source: &str, coupling_version: u32) -> PathBuf {
        let root = fixture_root(tag);
        let source_dir = root.join("crates/mini/src");
        std::fs::create_dir_all(&source_dir).expect("fixture dirs");
        std::fs::write(source_dir.join("lib.rs"), source).expect("fixture source");
        std::fs::write(
            root.join(AUTHORITY_FILE),
            concat!(
                "{\n",
                "\"schema\": \"frankensim-identity-authorities-v1\",\n",
                "\"required_ids\": [\n",
                "{\"id\":\"mini:identity\"}\n",
                "],\n",
                "\"external_owners\": [\n",
                "],\n",
                "\"exemptions\": [\n",
                "]\n",
                "}\n",
            ),
        )
        .expect("fixture authority inventory");
        let (mut declarations, violations) = declaration_blocks("crates/mini/src/lib.rs", source);
        assert!(
            violations.is_empty(),
            "fixture declaration invalid: {violations:?}"
        );
        assert_eq!(declarations.len(), 1, "fixture must declare one identity");
        declarations[0].schema_base_hash = Some(
            identity_schema_base_hash(&root, &declarations[0], source, &[])
                .expect("fixture encoder, transport, and constants are fingerprintable"),
        );
        declarations[0].byte_schema_base_hash = Some(
            identity_byte_schema_base_hash(&root, &declarations[0], source, &[])
                .expect("fixture byte schema is fingerprintable"),
        );
        let resolution_violations = resolve_schema_fingerprints(&mut declarations);
        assert!(
            resolution_violations.is_empty(),
            "fixture dependencies resolve: {resolution_violations:?}"
        );
        let fingerprint = &declarations[0].schema_fingerprint;
        let coupling_fingerprint = if coupling_version == declarations[0].version {
            fingerprint.clone()
        } else {
            format!(
                "v{coupling_version}-{}",
                fingerprint
                    .split_once('-')
                    .map_or(fingerprint.as_str(), |(_, digest)| digest)
            )
        };
        std::fs::write(
            root.join("golden-couplings.json"),
            format!(
                "{{\n\"schema\": \"frankensim-golden-couplings-v1\",\n\"note\": \"fixture\",\n\"surfaces\": [\n{{\"id\": \"mini:identity\", \"file\": \"crates/mini/src/lib.rs\", \"const\": \"MINI_VERSION\", \"version\": {coupling_version}, \"domain_const\": \"MINI_DOMAIN\", \"domain\": \"org.frankensim.mini.v1\", \"schema_fingerprint\": \"{coupling_fingerprint}\"}}\n],\n\"goldens\": [\n]\n}}\n"
            ),
        )
        .expect("fixture coupling");
        root
    }

    fn identity_source(id: &str, dependencies: &str, constant_value: u8) -> String {
        owner_source("", "a", "a:crates/mini/src/lib.rs#mutation_a")
            .replace("id=mini:identity", &format!("id={id}"))
            .replace(
                "schema_dependencies=none",
                &format!("schema_dependencies={dependencies}"),
            )
            .replace(
                "pub const MINI_TAG: u8 = 1;",
                &format!("pub const MINI_TAG: u8 = {constant_value};"),
            )
    }

    fn identity_source_with_schema_functions(id: &str, functions: &str) -> String {
        identity_source(id, "none", 1).replace(
            "schema_functions=none",
            &format!("schema_functions={functions}"),
        )
    }

    fn fixture_declaration(root: &Path, owner: &str, source: &str) -> IdentityDecl {
        let owner_path = root.join(owner);
        std::fs::create_dir_all(owner_path.parent().expect("fixture owner parent"))
            .expect("fixture owner directory");
        std::fs::write(&owner_path, source).expect("fixture owner source");
        let shared_evidence = root.join("crates/mini/src/lib.rs");
        if !shared_evidence.exists() {
            std::fs::create_dir_all(shared_evidence.parent().expect("fixture evidence parent"))
                .expect("fixture evidence directory");
            std::fs::write(&shared_evidence, source).expect("fixture evidence source");
        }
        let (mut declarations, violations) = declaration_blocks(owner, source);
        assert!(
            violations.is_empty(),
            "fixture declaration invalid: {violations:?}"
        );
        assert_eq!(declarations.len(), 1, "fixture must declare one identity");
        let mut declaration = declarations.pop().expect("one fixture declaration");
        declaration.schema_base_hash = Some(
            identity_schema_base_hash(root, &declaration, source, &[])
                .expect("fixture schema base is fingerprintable"),
        );
        declaration.byte_schema_base_hash = Some(
            identity_byte_schema_base_hash(root, &declaration, source, &[])
                .expect("fixture byte-schema base is fingerprintable"),
        );
        declaration
    }

    fn resolved_fixture(
        root: &Path,
        declarations: impl IntoIterator<Item = (&'static str, String)>,
    ) -> Vec<IdentityDecl> {
        let mut declarations = declarations
            .into_iter()
            .map(|(owner, source)| fixture_declaration(root, owner, &source))
            .collect::<Vec<_>>();
        let violations = resolve_schema_fingerprints(&mut declarations);
        assert!(
            violations.is_empty(),
            "fixture dependencies resolve: {violations:?}"
        );
        declarations.sort_by(|left, right| left.id.cmp(&right.id));
        declarations
    }

    fn write_current_registry(root: &Path) {
        let (declarations, violations) = load_declarations(root);
        assert!(violations.is_empty(), "fixture invalid: {violations:?}");
        let manifest = load_authority_manifest(root).expect("fixture authority manifest");
        let registry = render_registry(
            root,
            &declarations,
            &manifest.external_owners,
            &manifest.exemptions,
        )
        .expect("fixture registry renders");
        std::fs::write(root.join(REGISTRY_FILE), registry).expect("fixture registry");
    }

    #[test]
    fn clean_generated_registry_is_accepted() {
        let source = owner_source("", "a", "a:crates/mini/src/lib.rs#mutation_a");
        let root = seed_fixture("clean", &source, 1);
        write_current_registry(&root);
        assert!(check_identities(&root).is_empty());
    }

    #[test]
    fn schema_fingerprint_format_is_exact_versioned_lower_hex() {
        let zeros = format!("v1-{}", "0".repeat(64));
        let mixed_digest = "0123456789abcdef".repeat(4);
        let multi_digit_version = format!("v12-{mixed_digest}");
        assert!(canonical_schema_fingerprint(&zeros, 1, 32));
        assert!(canonical_schema_fingerprint(&multi_digit_version, 12, 32));

        for malformed in [
            String::new(),
            "v1-".to_string(),
            format!("V1-{mixed_digest}"),
            format!("v01-{mixed_digest}"),
            format!("v2-{mixed_digest}"),
            format!("v1_{mixed_digest}"),
            format!("v1-{}", "0".repeat(63)),
            format!("v1-{}", "0".repeat(65)),
            format!("v1-{}A", "0".repeat(63)),
            format!("v1-{}g", "0".repeat(63)),
            format!(" v1-{mixed_digest}"),
            format!("v1-{mixed_digest}\n"),
            format!("v1-{}\0", "0".repeat(63)),
        ] {
            assert!(
                !canonical_schema_fingerprint(&malformed, 1, 32),
                "malformed fingerprint was accepted: {malformed:?}"
            );
        }
    }

    #[test]
    fn malformed_golden_fingerprint_is_not_masked_by_unresolved_declaration() {
        let source = owner_source("", "a", "a:crates/mini/src/lib.rs#mutation_a");
        let root = seed_fixture("malformed-coupling-with-unresolved-declaration", &source, 1);
        let unresolved = source.replace(
            "schema_dependencies=none",
            "schema_dependencies=mini:missing",
        );
        std::fs::write(root.join("crates/mini/src/lib.rs"), unresolved)
            .expect("unresolved fixture source");

        let golden_path = root.join("golden-couplings.json");
        let mut golden = std::fs::read_to_string(&golden_path).expect("fixture golden registry");
        let marker = "\"schema_fingerprint\": \"";
        let value_start = golden.find(marker).expect("fingerprint field") + marker.len();
        let value_end = value_start
            + golden[value_start..]
                .find('"')
                .expect("fingerprint terminator");
        golden.replace_range(value_start..value_end, "");
        std::fs::write(golden_path, golden).expect("empty fingerprint mutation");

        let violations = check_identities(&root);
        assert!(
            violations.iter().any(|violation| violation
                .detail
                .contains("schema dependency \"mini:missing\" does not exist")),
            "fixture must preserve the unrelated resolution failure: {violations:?}"
        );
        assert!(
            violations.iter().any(|violation| violation
                .detail
                .contains("schema_fingerprint is empty or malformed; expected v1- followed by exactly 64 lowercase hexadecimal digits (BLAKE3-256)")),
            "malformed golden fingerprints must be reported independently: {violations:?}"
        );
    }

    #[test]
    fn desynced_authority_baseline_suppresses_replacement_rows() {
        // bead kczf7: fingerprints computed while the authority
        // manifest is inconsistent omit covered-exemption parts, so
        // the checker must not print "replace it with exact row"
        // values an operator could copy into goldens in that state.
        //
        // Control: a version-skewed golden row against a CONSISTENT
        // manifest reports the exact-match violation.
        let source = owner_source("", "a", "a:crates/mini/src/lib.rs#mutation_a");
        let root = seed_fixture("desynced-baseline-control", &source, 2);
        let (_, violations) = load_declarations(&root);
        assert!(
            violations
                .iter()
                .any(|violation| violation.detail.contains("must exactly match")),
            "control fixture must report the stale golden row: {violations:?}"
        );

        // Same skewed golden, but the manifest now fails the
        // independent REQUIRED_IDENTITY_IDS baseline gate (the gate
        // only arms inside a git checkout, so the fixture grows a
        // .git marker): the baseline violation must surface and the
        // replacement row must NOT.
        let root = seed_fixture("desynced-baseline-degraded", &source, 2);
        std::fs::create_dir_all(root.join(".git")).expect("fixture git marker");
        let violations = check_identities(&root);
        assert!(
            violations.iter().any(|violation| violation
                .detail
                .contains("without updating the independent REQUIRED_IDENTITY_IDS gate baseline")),
            "the baseline desync itself must be reported: {violations:?}"
        );
        assert!(
            !violations
                .iter()
                .any(|violation| violation.detail.contains("replace it with exact row")),
            "no replacement row may be printed from a degraded manifest state: {violations:?}"
        );
        assert!(
            violations
                .iter()
                .any(|violation| violation.detail.contains("advice suppressed")),
            "the suppression must announce itself: {violations:?}"
        );

        // The 2gs5h guarantee survives the gate: a malformed pin is
        // still reported even in the degraded state (golden parsing is
        // independent of fingerprint resolution).
        let golden_path = root.join("golden-couplings.json");
        let mut golden = std::fs::read_to_string(&golden_path).expect("fixture golden registry");
        let marker = "\"schema_fingerprint\": \"";
        let value_start = golden.find(marker).expect("fingerprint field") + marker.len();
        let value_end = value_start
            + golden[value_start..]
                .find('"')
                .expect("fingerprint terminator");
        golden.replace_range(value_start..value_end, "");
        std::fs::write(golden_path, golden).expect("empty fingerprint mutation");
        let violations = check_identities(&root);
        assert!(
            violations.iter().any(|violation| violation
                .detail
                .contains("schema_fingerprint is empty or malformed")),
            "malformed pins must not be masked by the degraded manifest: {violations:?}"
        );
        assert!(
            !violations
                .iter()
                .any(|violation| violation.detail.contains("replace it with exact row")),
            "degraded state must never print replacement rows: {violations:?}"
        );
    }

    #[test]
    fn rust_body_lookup_ignores_literal_and_comment_braces() {
        let source = r##"
impl Demo {
    fn earlier() {
        let _json = "}";
        let _format = "{{";
        let _raw = r#"}"#;
        let _brace = '}';
        /* } nested /* { */ } */
    }

    fn retained_encoder() {
        let _ = 7_u64;
    }
}
"##;
        let body = function_body(source, "Demo::retained_encoder")
            .expect("later method remains inside the real impl body");
        assert!(body.contains("7_u64"));
    }

    #[test]
    fn source_inventory_covers_one_line_structs_and_enum_variant_fields() {
        let source = r#"
struct OneLine { pub a: u64, pub b: Option<(u64, u64)> }
enum Observation {
    Empty,
    Count { label: String, count: u64 },
    Samples { label: String, values: Vec<u64> },
}
enum TupleObservation { Pair(u64, u64) }
fn classify(value: &OneLine, observation: &Observation) {
    let OneLine { a, b } = value;
    match observation {
        Observation::Empty => {}
        Observation::Count { label, count } => { let _ = (label, count); }
        Observation::Samples { label, values } => { let _ = (label, values); }
    }
    let _ = (a, b);
}
"#;
        assert_eq!(
            source_shape(source, "OneLine"),
            Some(SourceShape::Struct(BTreeSet::from([
                "a".to_string(),
                "b".to_string(),
            ])))
        );
        assert_eq!(
            source_shape(source, "TupleObservation"),
            Some(SourceShape::Enum {
                fields: BTreeSet::from(["variant".to_string()]),
                variants: BTreeSet::from(["Pair".to_string()]),
                tuple_variants: BTreeSet::from(["Pair".to_string()]),
            })
        );
        assert_eq!(
            source_shape(source, "Observation"),
            Some(SourceShape::Enum {
                fields: BTreeSet::from([
                    "variant".to_string(),
                    "label".to_string(),
                    "count".to_string(),
                    "values".to_string(),
                ]),
                variants: BTreeSet::from([
                    "Empty".to_string(),
                    "Count".to_string(),
                    "Samples".to_string(),
                ]),
                tuple_variants: BTreeSet::new(),
            })
        );
        assert!(guard_destructures_sources(
            source,
            "classify",
            &["OneLine".to_string(), "Observation".to_string()]
        ));
        assert!(symbol_body_has_no_rest_pattern(source, "classify"));
    }

    #[test]
    fn qualified_free_functions_and_ambiguous_impl_methods_are_exact() {
        let module_source = r#"
mod codec {
    fn encode() {
        let _ = 11_u64;
    }
}
"#;
        let module_body = function_body(module_source, "codec::encode")
            .expect("module-qualified free function resolves as a free function");
        assert!(module_body.contains("11_u64"));

        let ambiguous_impls = r#"
struct Codec;
#[cfg(feature = "left")]
impl Codec {
    fn encode() { let _ = 1_u64; }
}
#[cfg(not(feature = "left"))]
impl Codec {
    fn encode() { let _ = 2_u64; }
}
"#;
        assert_eq!(function_bodies(ambiguous_impls, "Codec::encode").len(), 2);
        assert!(function_body(ambiguous_impls, "Codec::encode").is_none());

        let trait_impl = r#"
trait Verifier { fn verify(&self); }
struct DenyAll;
impl Verifier for DenyAll {
    fn verify(&self) { let _ = "deny"; }
}
"#;
        assert!(function_body(trait_impl, "DenyAll::verify").is_some());
    }

    #[test]
    fn compact_registry_fields_drive_history_checks() {
        let legacy = concat!(
            "{\n\"schema\":\"frankensim-identity-schemas-v1\",\n\"identities\":[\n",
            "{\"id\":\"mini:identity\",\"version\":1,\"schema_fingerprint\":\"v1-deadbeefdeadbeef\"}\n",
            "]\n}\n",
        );
        let parsed = registry_fingerprints(legacy).expect("strict legacy registry");
        let fingerprints = parsed
            .fingerprints
            .get(&("mini:identity".to_string(), 1))
            .expect("legacy identity row");
        assert_eq!(
            fingerprints.implementation.as_deref(),
            Some("v1-deadbeefdeadbeef")
        );
        assert_eq!(fingerprints.byte_schema, None);
        let fingerprintless_legacy = concat!(
            "{\n\"schema\":\"frankensim-identity-schemas-v1\",\n\"identities\":[\n",
            "{\"id\":\"mini:identity\",\"version\":1}\n",
            "]\n}\n",
        );
        assert_eq!(
            registry_fingerprints(fingerprintless_legacy)
                .expect("pre-fingerprint legacy registry")
                .fingerprints
                .get(&("mini:identity".to_string(), 1))
                .expect("fingerprintless identity row"),
            &RegistryFingerprints {
                implementation: None,
                byte_schema: None,
            }
        );

        let v2_registry = |version: u32, implementation: &str, byte_schema: &str| {
            format!(
                "{{\n\"schema\":\"{REGISTRY_SCHEMA_V2}\",\n\"implementation_fingerprint_algorithm\":\"{SCHEMA_FINGERPRINT_ALGORITHM}\",\n\"byte_schema_fingerprint_algorithm\":\"{BYTE_SCHEMA_FINGERPRINT_ALGORITHM}\",\n\"identities\":[\n{{\"id\":\"mini:identity\",\"version\":{version},\"implementation_fingerprint\":\"v{version}-{implementation}\",\"byte_schema_fingerprint\":\"v{version}-{byte_schema}\"}}\n],\n\"external_authorities\":[],\n\"exemptions\":[]\n}}\n"
            )
        };
        let implementation_v1 = "11".repeat(32);
        let byte_schema_v1 = "22".repeat(32);
        let baseline = v2_registry(1, &implementation_v1, &byte_schema_v1);
        assert!(
            schema_history_against(&baseline, legacy).is_empty(),
            "the first v2 byte-schema fingerprint bootstraps from reviewed v1 implementation evidence"
        );
        assert!(
            schema_history_against(&baseline, fingerprintless_legacy).is_empty(),
            "a pre-fingerprint legacy row also bootstraps the first v2 epoch"
        );
        let current = format!(
            "{{\n\"schema\":\"{REGISTRY_SCHEMA_V2}\",\n\"implementation_fingerprint_algorithm\":\"{SCHEMA_FINGERPRINT_ALGORITHM}\",\n\"byte_schema_fingerprint_algorithm\":\"{BYTE_SCHEMA_FINGERPRINT_ALGORITHM}\",\n\"identities\":[],\n\"external_authorities\":[],\n\"exemptions\":[]\n}}\n",
        );
        let violations = schema_history_against(&current, &baseline);
        assert!(
            violations
                .iter()
                .any(|violation| violation.detail.contains("was removed")),
            "{violations:?}"
        );

        let advanced = v2_registry(2, &"33".repeat(32), &"44".repeat(32));
        let violations = schema_history_against(&advanced, &baseline);
        assert!(
            violations.is_empty(),
            "a higher version is a deliberate schema migration: {violations:?}"
        );

        let implementation_only = v2_registry(1, &"33".repeat(32), &byte_schema_v1);
        assert!(
            schema_history_against(&implementation_only, &baseline).is_empty(),
            "implementation/evidence closure repairs are tracked but do not force a wire version bump"
        );

        let byte_drift = v2_registry(1, &implementation_v1, &"44".repeat(32));
        let violations = schema_history_against(&byte_drift, &baseline);
        assert!(
            violations.iter().any(|violation| violation
                .detail
                .contains("changed byte-schema fingerprint at retained version 1")),
            "{violations:?}"
        );

        let regressed = v2_registry(0, &implementation_v1, &byte_schema_v1);
        let violations = schema_history_against(&regressed, &baseline);
        assert!(
            violations
                .iter()
                .any(|violation| violation.detail.contains("version regressed")),
            "{violations:?}"
        );

        let empty_baseline = concat!(
            "{\n\"schema\":\"frankensim-identity-schemas-v1\",\n\"identities\":[\n",
            "],\n\"external_authorities\":[\n]\n}\n",
        );
        assert!(
            schema_history_against(&baseline, empty_baseline).is_empty(),
            "the first retained registry epoch must bootstrap from empty history"
        );

        let downgrade = schema_history_against(legacy, &baseline);
        assert!(
            downgrade
                .iter()
                .any(|violation| violation.detail.contains("schema regressed from v2 to v1")),
            "a retained v2 byte-schema fingerprint cannot be downgraded away: {downgrade:?}"
        );
        let missing_byte = baseline.replace(
            &format!(",\"byte_schema_fingerprint\":\"v1-{byte_schema_v1}\""),
            "",
        );
        assert!(registry_fingerprints(&missing_byte).is_err());

        let duplicate = baseline.replace(
            "\"id\":\"mini:identity\"",
            "\"id\":\"mini:identity\",\"id\":\"hidden:identity\"",
        );
        let violations = schema_history_against(&current, &duplicate);
        assert!(
            violations.iter().any(|violation| violation
                .detail
                .contains("retained identity registry is malformed")),
            "{violations:?}"
        );
    }

    #[test]
    fn authority_and_coupling_manifests_reject_noncanonical_json_shapes() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "frankensim-identity-strict-json-{}-{nonce}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).expect("strict JSON fixture root");
        std::fs::write(
            root.join(AUTHORITY_FILE),
            concat!(
                "{\n",
                "\"schema\":\"frankensim-identity-authorities-v1\",\n",
                "\"schema\":\"shadow\",\n",
                "\"required_ids\":[],\n\"external_owners\":[],\n\"exemptions\":[]\n",
                "}\n",
            ),
        )
        .expect("duplicate authority manifest");
        let authority = load_authority_manifest(&root).expect_err("duplicate key must fail");
        assert!(
            authority
                .iter()
                .any(|violation| violation.detail.contains("not strict JSON")),
            "{authority:?}"
        );

        std::fs::write(
            root.join("golden-couplings.json"),
            concat!(
                "{\n",
                "\"schema\":\"frankensim-golden-couplings-v1\",\n",
                "\"note\":\"fixture\",\n",
                "\"surfaces\":[],\n\"goldens\":[],\n",
                "\"shadow\":[]\n",
                "}\n",
            ),
        )
        .expect("unknown coupling key");
        let coupling = coupling_surfaces(&root).expect_err("unknown key must fail");
        assert!(
            coupling
                .iter()
                .any(|violation| violation.detail.contains("noncanonical keys")),
            "{coupling:?}"
        );
    }

    #[test]
    fn top_level_script_external_authority_is_rendered_and_history_guarded() {
        let root = fixture_root("top-level-script-authority");
        let path = root.join("scripts/proof.py");
        std::fs::create_dir_all(path.parent().expect("script parent")).expect("script directory");
        let baseline_source = concat!(
            "import hashlib\n",
            "import pathlib\n",
            "DOMAIN = \"org.frankensim.ci.top-level-proof.v1\"\n",
            "digest = hashlib.sha256(f\"{DOMAIN}:payload-v1\".encode()).hexdigest()\n",
            "pathlib.Path(\"proof.receipt\").write_text(digest)\n",
        );
        std::fs::write(&path, baseline_source).expect("baseline top-level script");
        let owner = ExternalOwner {
            id: "ci:top-level-proof".to_string(),
            path: "scripts/proof.py".to_string(),
            symbol: "<script>".to_string(),
            version: 1,
            domain: "org.frankensim.ci.top-level-proof.v1".to_string(),
            authorities: BTreeSet::new(),
            rust_source_unit: false,
        };
        let candidates = discover_identity_candidates(&root);
        let manifest = AuthorityManifest {
            required_ids: BTreeSet::from([owner.id.clone()]),
            external_owners: vec![owner.clone()],
            exemptions: Vec::new(),
        };
        let violations = authority_violations_against(&root, &[], &manifest, &candidates);
        assert!(violations.is_empty(), "{violations:?}");
        let baseline = render_registry(&root, &[], std::slice::from_ref(&owner), &[])
            .expect("top-level external authority renders");
        assert!(baseline.contains("\"symbol\":\"<script>\""));

        std::fs::write(&path, baseline_source.replace("payload-v1", "payload-v2"))
            .expect("moved top-level script");
        let moved =
            render_registry(&root, &[], &[owner], &[]).expect("moved top-level authority renders");
        let violations = schema_history_against(&moved, &baseline);
        assert!(
            violations.iter().any(|violation| violation
                .detail
                .contains("changed byte-schema fingerprint at retained version 1")),
            "{violations:?}"
        );
    }

    #[test]
    fn shell_python_blocks_are_not_rediscovered_as_top_level_producers() {
        let script = concat!(
            "python3 - <<'PY'\n",
            "def emit_receipt():\n",
            "    import hashlib\n",
            "    import pathlib\n",
            "    IDENTITY_DOMAIN = 'org.frankensim.ci.heredoc-proof.v1'\n",
            "    digest = hashlib.sha256(IDENTITY_DOMAIN.encode()).hexdigest()\n",
            "    pathlib.Path('proof.receipt').write_text(digest)\n",
            "emit_receipt()\n",
            "PY\n",
            "printf '%s\\n' unrelated >> proof.log\n",
        );
        let candidates = discover_script_candidates("scripts/ci/heredoc.sh", script);
        assert_eq!(
            candidates
                .iter()
                .map(|candidate| candidate.symbol.as_str())
                .collect::<Vec<_>>(),
            vec!["emit_receipt"],
            "a Python heredoc producer must not combine with an unrelated shell sink into a synthetic top-level producer: {candidates:?}"
        );
    }

    #[test]
    fn alternate_script_function_syntax_keeps_exact_ownership() {
        let shell = concat!(
            "producer ()\n",
            "{\n",
            "    DOMAIN=org.frankensim.ci.shell-proof.v1\n",
            "    printf '%s\\n' \"$DOMAIN\" | shasum -a 256 >> proof.receipt\n",
            "}\n",
        );
        let shell_candidates = discover_script_candidates("scripts/ci/proof.sh", shell);
        assert_eq!(
            shell_candidates
                .iter()
                .map(|candidate| candidate.symbol.as_str())
                .collect::<Vec<_>>(),
            vec!["producer"],
            "spaced and multiline shell function headers must not fall into <script>: {shell_candidates:?}"
        );

        let python = concat!(
            "import hashlib\n",
            "import pathlib\n",
            "async def producer():\n",
            "    IDENTITY_DOMAIN = 'org.frankensim.ci.async-proof.v1'\n",
            "    digest = hashlib.sha256(IDENTITY_DOMAIN.encode()).hexdigest()\n",
            "    pathlib.Path('proof.receipt').write_text(digest)\n",
        );
        let python_candidates = discover_script_candidates("scripts/ci/proof.py", python);
        assert_eq!(
            python_candidates
                .iter()
                .map(|candidate| candidate.symbol.as_str())
                .collect::<Vec<_>>(),
            vec!["producer"],
            "async Python producers must retain their exact function authority: {python_candidates:?}"
        );
    }

    #[test]
    fn python_signatures_balance_nested_defaults_multiline_forms_and_return_annotations() {
        let source = concat!(
            "import hashlib\n",
            "import pathlib\n",
            "def annotated() -> None:\n",
            "    IDENTITY_DOMAIN = 'org.frankensim.ci.annotated.v1'\n",
            "    pathlib.Path('annotated.receipt').write_text(hashlib.sha256(b'a').hexdigest())\n",
            "def nested(value=(1, (2, 3))):\n",
            "    IDENTITY_DOMAIN = 'org.frankensim.ci.nested.v1'\n",
            "    pathlib.Path('nested.receipt').write_text(hashlib.sha256(b'b').hexdigest())\n",
            "def multiline(\n",
            "    value: tuple[int, int] = (1, 2),\n",
            ") -> None:\n",
            "    IDENTITY_DOMAIN = 'org.frankensim.ci.multiline.v1'\n",
            "    pathlib.Path('multiline.receipt').write_text(hashlib.sha256(b'c').hexdigest())\n",
        );
        let symbols = discover_script_candidates("scripts/ci/signatures.py", source)
            .into_iter()
            .map(|candidate| candidate.symbol)
            .collect::<BTreeSet<_>>();
        assert_eq!(
            symbols,
            BTreeSet::from([
                "annotated".to_string(),
                "multiline".to_string(),
                "nested".to_string(),
            ])
        );
    }

    #[test]
    fn python_f_string_replacements_are_executable_and_malformed_fields_fail_closed() {
        let executable = concat!(
            "def producer():\n",
            "    IDENTITY_DOMAIN = 'org.frankensim.ci.f-string.v1'\n",
            "    payload = f\"{pathlib.Path('proof.receipt').write_text(hashlib.sha256(b'x').hexdigest())}\"\n",
        );
        let candidates = discover_script_candidates("scripts/ci/f_string.py", executable);
        assert_eq!(
            candidates
                .iter()
                .map(|candidate| candidate.symbol.as_str())
                .collect::<Vec<_>>(),
            vec!["producer"],
            "an identity sink inside a replacement expression must remain executable: {candidates:?}"
        );

        let malformed = concat!(
            "IDENTITY_DOMAIN = 'org.frankensim.ci.f-string.v1'\n",
            "pathlib.Path('proof.receipt').write_text(hashlib.sha256(b'x').hexdigest())\n",
            "payload = f\"{missing\"\n",
        );
        let error = super::discover_script_candidates("scripts/ci/f_string.py", malformed)
            .expect_err("an unclosed f-string replacement must fail closed");
        assert!(matches!(
            error.kind,
            ScriptStructureKind::IncompleteFStringReplacement
        ));
        assert_eq!(error.opening_offset, malformed.find("{missing").unwrap());
    }

    #[test]
    fn embedded_python_blocks_retain_dialect_and_outer_source_offsets() {
        let source = concat!(
            "outer() {\n",
            "  python3 <<'PY'\n",
            "@audit\n",
            "def embedded():\n",
            "    payload = 'can\\'t'\n",
            "    IDENTITY_DOMAIN = 'org.frankensim.ci.embedded.v1'\n",
            "    pathlib.Path('proof.receipt').write_text(hashlib.sha256(b'x').hexdigest())\n",
            "PY\n",
            "}\n",
        );
        let blocks = super::python_function_blocks("scripts/ci/embedded.sh", source)
            .expect("the executable heredoc is valid Python");
        let [block] = blocks.as_slice() else {
            panic!("embedded Python function must resolve exactly once: {blocks:?}");
        };
        assert_eq!(block.dialect, ScriptDialect::Python);
        assert_eq!(block.start, source.find("@audit").unwrap());
        assert!(block.text.starts_with("@audit\ndef embedded():"));
        assert_eq!(
            discover_script_candidates("scripts/ci/embedded.sh", source)
                .into_iter()
                .map(|candidate| candidate.symbol)
                .collect::<Vec<_>>(),
            vec!["embedded".to_string()],
            "a Python apostrophe escape must not be interpreted with shell quote rules"
        );

        let malformed = source.replace("'can\\'t'", "'unterminated");
        let error = super::discover_script_candidates("scripts/ci/embedded.sh", &malformed)
            .expect_err("an embedded Python error must fail at its outer-source offset");
        assert_eq!(
            error.opening_offset,
            malformed.find("'unterminated").unwrap(),
            "the heredoc body offset must be shifted into the governing shell source"
        );
        assert!(matches!(
            error.kind,
            ScriptStructureKind::UnterminatedQuote {
                dialect: ScriptDialect::Python,
                delimiter: '\'',
            }
        ));
    }

    #[test]
    fn python_fingerprint_slices_include_decorators_but_exclude_dedented_comments() {
        let root = fixture_root("python-decorator-fingerprint-slice");
        let path = root.join("scripts/proof.py");
        std::fs::create_dir_all(path.parent().expect("script parent")).expect("script directory");
        let baseline_source = concat!(
            "@audit('v1')\n",
            "@deterministic\n",
            "def producer() -> None:\n",
            "    IDENTITY_DOMAIN = 'org.frankensim.ci.decorated.v1'\n",
            "    pathlib.Path('proof.receipt').write_text(hashlib.sha256(b'x').hexdigest())\n",
            "# unrelated trailing comment v1\n",
            "unrelated = 1\n",
        );
        std::fs::write(&path, baseline_source).expect("baseline decorated producer");
        let owner = ExternalOwner {
            id: "ci:decorated".to_string(),
            path: "scripts/proof.py".to_string(),
            symbol: "producer".to_string(),
            version: 1,
            domain: "org.frankensim.ci.decorated.v1".to_string(),
            authorities: BTreeSet::new(),
            rust_source_unit: false,
        };
        let blocks = super::primary_script_blocks(&owner.path, baseline_source, &owner.symbol)
            .expect("decorated producer resolves");
        let [block] = blocks.as_slice() else {
            panic!("decorated producer must resolve exactly once: {blocks:?}");
        };
        assert!(block.text.starts_with("@audit('v1')\n@deterministic\n"));
        assert!(!block.text.contains("unrelated trailing comment"));

        let baseline =
            external_owner_schema_fingerprint(&root, &owner, &[]).expect("baseline fingerprint");
        std::fs::write(
            &path,
            baseline_source.replace("@audit('v1')", "@audit('v2')"),
        )
        .expect("moved decorator");
        let moved = external_owner_schema_fingerprint(&root, &owner, &[])
            .expect("moved decorator fingerprint");
        assert_ne!(
            baseline, moved,
            "decorators are part of the producer schema"
        );

        std::fs::write(
            &path,
            baseline_source.replace("trailing comment v1", "trailing comment v2"),
        )
        .expect("moved dedented comment");
        let trailing = external_owner_schema_fingerprint(&root, &owner, &[])
            .expect("trailing-comment fingerprint");
        assert_eq!(
            baseline, trailing,
            "the first dedented comment is outside the exact producer slice"
        );
    }

    #[test]
    fn python_crlf_escape_continuations_and_utf8_columns_are_exact() {
        let continued = "payload = \"left\\\r\nright\"\r\n";
        let (code, source) = super::script_views(ScriptDialect::Python, continued)
            .expect("a backslash-CRLF pair continues a Python string literal");
        assert_eq!(code.len(), continued.len());
        assert_eq!(source, continued);

        let malformed = "prefix éé payload = 'unterminated";
        let opening = malformed.find("'unterminated").unwrap();
        let error = super::script_views(ScriptDialect::Python, malformed)
            .expect_err("the malformed UTF-8 fixture must fail closed");
        let expected_column = malformed[..opening].chars().count() + 1;
        let detail = script_structure_detail("scripts/ci/utf8.py", malformed, &error);
        assert!(
            detail.contains(&format!("line 1, column {expected_column}:")),
            "diagnostic columns must count Unicode scalar values: {detail}"
        );
    }

    #[test]
    fn comments_and_inert_literals_are_not_external_identity_producers() {
        let root = fixture_root("external-authority-decoys");
        let script_path = root.join("scripts/decoy.py");
        let rust_path = root.join("crates/decoy/src/lib.rs");
        std::fs::create_dir_all(script_path.parent().expect("script parent"))
            .expect("script directory");
        std::fs::create_dir_all(rust_path.parent().expect("Rust parent")).expect("Rust directory");
        std::fs::write(
            &script_path,
            "# org.frankensim.ci.decoy.v1 sha256 >> receipt\n",
        )
        .expect("script comment decoy");
        std::fs::write(
            &rust_path,
            concat!(
                "fn decoy() {\n",
                "    let _ = \"org.frankensim.rust.decoy.v1 hash_domain std::fs::write\";\n",
                "}\n",
            ),
        )
        .expect("Rust literal decoy");
        let candidates = discover_identity_candidates(&root);
        assert!(
            candidates.is_empty(),
            "inert tokens are not producers: {candidates:?}"
        );

        for owner in [
            ExternalOwner {
                id: "ci:decoy".to_string(),
                path: "scripts/decoy.py".to_string(),
                symbol: "<script>".to_string(),
                version: 1,
                domain: "org.frankensim.ci.decoy.v1".to_string(),
                authorities: BTreeSet::new(),
                rust_source_unit: false,
            },
            ExternalOwner {
                id: "rust:decoy".to_string(),
                path: "crates/decoy/src/lib.rs".to_string(),
                symbol: "decoy".to_string(),
                version: 1,
                domain: "org.frankensim.rust.decoy.v1".to_string(),
                authorities: BTreeSet::new(),
                rust_source_unit: false,
            },
        ] {
            let manifest = AuthorityManifest {
                required_ids: BTreeSet::from([owner.id.clone()]),
                external_owners: vec![owner.clone()],
                exemptions: Vec::new(),
            };
            let violations = authority_violations_against(&root, &[], &manifest, &candidates);
            assert!(
                violations.iter().any(|violation| violation
                    .detail
                    .contains("matches 0 independently discovered producers")),
                "an inert external target must fail independent producer coverage: {violations:?}"
            );
        }
    }

    #[test]
    fn quoted_function_decoys_and_data_heredocs_are_not_producers() {
        let python = concat!(
            "payload = \"\"\"\n",
            "def forged():\n",
            "    digest = hashlib.sha256(b'identity-domain').hexdigest()\n",
            "    pathlib.Path('receipt').write_text(digest)\n",
            "\"\"\"\n",
        );
        assert!(
            discover_script_candidates("scripts/decoy.py", python).is_empty(),
            "a def-shaped string is not a Python producer"
        );

        let shell_quote = concat!(
            "payload='\n",
            "forged() { shasum -a 256 >> receipt; }\n",
            "'\n",
        );
        assert!(
            discover_script_candidates("scripts/decoy.sh", shell_quote).is_empty(),
            "a function-shaped multiline shell string is not a producer"
        );

        let data_heredoc = concat!(
            "cat <<'EOF'\n",
            "def forged():\n",
            "    digest = hashlib.sha256(b'identity-domain').hexdigest()\n",
            "    print(digest)\n",
            "EOF\n",
            "printf '%s\\n' unrelated >> proof.log\n",
        );
        assert!(
            discover_script_candidates("scripts/decoy.sh", data_heredoc).is_empty(),
            "data heredoc tokens must not combine with an unrelated executable sink"
        );
    }

    #[test]
    fn identity_bearing_malformed_scripts_fail_closed() {
        let shell_quote = super::discover_script_candidates(
            "scripts/proof.sh",
            concat!(
                "producer() {\n",
                "  DOMAIN=org.frankensim.ci.proof.v1\n",
                "  printf '%s\\n' \"$DOMAIN\" >> proof.receipt\n",
                "  payload='unterminated\n",
            ),
        )
        .expect_err("unterminated shell quote must fail closed");
        assert!(matches!(
            shell_quote.kind,
            ScriptStructureKind::UnterminatedQuote {
                dialect: ScriptDialect::Shell,
                delimiter: '\'',
            }
        ));

        let python_quote = super::discover_script_candidates(
            "scripts/proof.py",
            concat!(
                "IDENTITY_DOMAIN = 'org.frankensim.ci.proof.v1'\n",
                "pathlib.Path('proof.receipt').write_text(hashlib.sha256(b'x').hexdigest())\n",
                "payload = \"unterminated",
            ),
        )
        .expect_err("unterminated Python quote must fail closed");
        assert!(matches!(
            python_quote.kind,
            ScriptStructureKind::UnterminatedQuote {
                dialect: ScriptDialect::Python,
                delimiter: '"',
            }
        ));

        let python_triple = super::discover_script_candidates(
            "scripts/proof.py",
            concat!(
                "IDENTITY_DOMAIN = 'org.frankensim.ci.proof.v1'\n",
                "pathlib.Path('proof.receipt').write_text(hashlib.sha256(b'x').hexdigest())\n",
                "payload = \"\"\"unterminated",
            ),
        )
        .expect_err("unterminated Python triple string must fail closed");
        assert!(matches!(
            python_triple.kind,
            ScriptStructureKind::UnterminatedTripleString {
                delimiter: "\"\"\""
            }
        ));

        let heredoc = super::discover_script_candidates(
            "scripts/proof.sh",
            concat!(
                "producer() { python3 <<'PY'\n",
                "import hashlib\n",
                "from pathlib import Path\n",
                "IDENTITY_DOMAIN = 'org.frankensim.ci.proof.v1'\n",
                "Path('proof.receipt').write_text(hashlib.sha256(b'x').hexdigest())\n",
            ),
        )
        .expect_err("unterminated executable heredoc must fail closed");
        assert!(matches!(
            heredoc.kind,
            ScriptStructureKind::UnterminatedHeredoc { ref delimiter }
                if delimiter == "PY"
        ));

        let shell_scope = super::discover_script_candidates(
            "scripts/proof.sh",
            concat!(
                "producer() {\n",
                "  DOMAIN=org.frankensim.ci.proof.v1\n",
                "  printf '%s\\n' \"$DOMAIN\" >> proof.receipt\n",
            ),
        )
        .expect_err("unclosed shell function must fail closed");
        assert!(matches!(
            shell_scope.kind,
            ScriptStructureKind::IncompleteFunctionScope {
                dialect: ScriptDialect::Shell,
                ref symbol,
                expected: "a closing '}'",
            } if symbol.as_deref() == Some("producer")
        ));

        for source in [
            "def producer(\n",
            "def producer()\n",
            "def producer():\nIDENTITY_DOMAIN = 'org.frankensim.ci.proof.v1'\n",
        ] {
            let error = super::discover_script_candidates("scripts/proof.py", source)
                .expect_err("incomplete Python function must fail closed");
            assert!(matches!(
                error.kind,
                ScriptStructureKind::IncompleteFunctionScope {
                    dialect: ScriptDialect::Python,
                    ..
                }
            ));
        }
    }

    #[test]
    fn malformed_manifest_target_is_relevant_but_unrelated_script_is_not_linted() {
        let root = fixture_root("malformed-script-relevance");
        let path = root.join("scripts/hidden.py");
        std::fs::create_dir_all(path.parent().expect("script parent")).expect("script directory");
        std::fs::write(&path, "safe = 1\npayload = 'unterminated")
            .expect("malformed script fixture");

        let unrelated = super::discover_identity_candidates(&root, &empty_authority_manifest())
            .expect("unrelated malformed scripts are outside this policy gate");
        assert!(unrelated.is_empty(), "{unrelated:?}");

        let manifest = AuthorityManifest {
            required_ids: BTreeSet::from(["ci:hidden".to_string()]),
            external_owners: vec![ExternalOwner {
                id: "ci:hidden".to_string(),
                path: "scripts/hidden.py".to_string(),
                symbol: "<script>".to_string(),
                version: 1,
                domain: "org.frankensim.ci.hidden.v1".to_string(),
                authorities: BTreeSet::new(),
                rust_source_unit: false,
            }],
            exemptions: Vec::new(),
        };
        let violations = super::discover_identity_candidates(&root, &manifest)
            .expect_err("a registered malformed target must fail closed");
        assert_eq!(violations.len(), 1, "{violations:?}");
        assert!(
            violations[0]
                .detail
                .contains("scripts/hidden.py at line 2, column 11: unterminated Python quote"),
            "{violations:?}"
        );
    }

    #[test]
    fn repository_wide_script_discovery_includes_supported_shebangs_and_excludes_generated_trees() {
        let root = fixture_root("repository-wide-script-discovery");
        let write = |relative: &str, text: &str| {
            let path = root.join(relative);
            std::fs::create_dir_all(path.parent().expect("script parent"))
                .expect("script directory");
            std::fs::write(path, text).expect("script fixture");
        };
        let shell = concat!(
            "#!/usr/bin/env bash\n",
            "emit_shell() {\n",
            "  IDENTITY_DOMAIN=org.frankensim.ci.shell-proof.v1\n",
            "  printf '%s\\n' \"$IDENTITY_DOMAIN\" | shasum -a 256 >> proof.receipt\n",
            "}\n",
        );
        let python = concat!(
            "import hashlib\n",
            "import pathlib\n",
            "def emit_python():\n",
            "    IDENTITY_DOMAIN = 'org.frankensim.ci.python-proof.v1'\n",
            "    pathlib.Path('proof.receipt').write_text(hashlib.sha256(IDENTITY_DOMAIN.encode()).hexdigest())\n",
        );
        write("tools/proof", shell);
        write("ci/proof.py", python);
        write(
            "root_proof",
            &format!("#!/usr/bin/env -S python3 -u\n{python}"),
        );
        write("target/hidden.sh", shell);
        write(".rch-target-fmd-pool-0/hidden.sh", shell);
        write(".rch-tmp/session/hidden.py", python);
        write("beads_compliance_audit/bin/hidden", shell);
        write("vendor/nested/.git/HEAD", "ref: refs/heads/main\n");
        write("vendor/nested/hidden.py", python);

        let candidates = super::discover_identity_candidates(&root, &empty_authority_manifest())
            .expect("controlled-tree scripts are readable and structurally valid");
        let actual = candidates
            .iter()
            .map(|candidate| (candidate.path.as_str(), candidate.symbol.as_str()))
            .collect::<BTreeSet<_>>();
        assert_eq!(
            actual,
            BTreeSet::from([
                ("ci/proof.py", "emit_python"),
                ("root_proof", "emit_python"),
                ("tools/proof", "emit_shell"),
            ]),
            "scripts outside scripts/, including supported extensionless shebangs, must be independently owned: {candidates:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn reserved_tool_script_trees_are_pruned_before_path_and_content_validation() {
        use std::os::unix::fs::symlink;

        let root = fixture_root("reserved-tool-script-trees");
        std::fs::create_dir_all(root.join(".rch-tmp")).expect("RCH staging directory");
        std::fs::create_dir_all(root.join("beads_compliance_audit/bin"))
            .expect("Beads audit directory");
        symlink("missing-rch-target", root.join(".rch-target-fmd-pool-0"))
            .expect("RCH target symlink");
        let oversized =
            std::fs::File::create(root.join(".rch-tmp/huge.sh")).expect("oversized RCH fixture");
        oversized
            .set_len(MAX_SOURCE_BYTES + 1)
            .expect("sparse oversized RCH fixture");
        std::fs::write(root.join(".rch-tmp/bad.py"), [0xff]).expect("invalid UTF-8 RCH fixture");
        symlink(
            "/missing/tool-owned/xargs",
            root.join("beads_compliance_audit/bin/xargs"),
        )
        .expect("Beads audit helper symlink");

        let candidates = super::discover_identity_candidates(&root, &empty_authority_manifest())
            .expect("tool-owned trees are outside repository-wide discovery");
        assert!(candidates.is_empty(), "{candidates:?}");

        let manifest = AuthorityManifest {
            required_ids: BTreeSet::new(),
            external_owners: vec![ExternalOwner {
                id: "ci:explicit-rch-source".to_string(),
                path: ".rch-tmp/bad.py".to_string(),
                symbol: "<script>".to_string(),
                version: 1,
                domain: "org.frankensim.ci.explicit-rch-source.v1".to_string(),
                authorities: BTreeSet::new(),
                rust_source_unit: false,
            }],
            exemptions: Vec::new(),
        };
        let violations = super::discover_identity_candidates(&root, &manifest)
            .expect_err("explicit manifest targets must bypass tool-tree pruning");
        assert!(
            violations.iter().any(|violation| {
                violation.crate_name == ".rch-tmp/bad.py"
                    && violation.detail.contains("not valid UTF-8")
            }),
            "{violations:?}"
        );
    }

    #[test]
    fn relevant_script_io_and_utf8_failures_are_violations() {
        let root = fixture_root("script-io-failures");
        let path = root.join("ci/bad.sh");
        std::fs::create_dir_all(path.parent().expect("script parent")).expect("script directory");
        let mut bytes = b"#!/bin/sh\nIDENTITY_DOMAIN=org.frankensim.ci.bad.v1\n".to_vec();
        bytes.push(0xff);
        std::fs::write(&path, bytes).expect("invalid UTF-8 fixture");
        let violations = super::discover_identity_candidates(&root, &empty_authority_manifest())
            .expect_err("a known script source with invalid UTF-8 must fail closed");
        assert!(
            violations
                .iter()
                .any(|violation| violation.crate_name == "ci/bad.sh"
                    && violation.detail.contains("not valid UTF-8")),
            "{violations:?}"
        );

        let missing = fixture_root("missing-script-tree").join("absent");
        let violations = super::discover_identity_candidates(&missing, &empty_authority_manifest())
            .expect_err("an unreadable controlled root must not become an empty inventory");
        assert!(
            violations
                .iter()
                .any(|violation| violation.detail.contains("cannot read directory")),
            "{violations:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn rust_source_discovery_rejects_symlinked_sources() {
        use std::os::unix::fs::symlink;

        let root = fixture_root("symlinked-rust-source");
        let source_dir = root.join("crates/mini/src");
        std::fs::create_dir_all(&source_dir).expect("source fixture directory");
        std::fs::write(source_dir.join("real.rs"), "pub const VALUE: u8 = 1;\n")
            .expect("source fixture target");
        symlink("real.rs", source_dir.join("lib.rs")).expect("source fixture symlink");

        let (_, violations) = source_files(&root);
        assert!(
            violations.iter().any(|violation| {
                violation.crate_name == "crates/mini/src/lib.rs"
                    && violation.detail.contains("refuses symlinked paths")
            }),
            "{violations:?}"
        );
    }

    #[test]
    fn rust_source_read_failures_are_violations() {
        let root = fixture_root("invalid-rust-source-utf8");
        let path = root.join("crates/mini/src/lib.rs");
        std::fs::create_dir_all(path.parent().expect("source fixture parent"))
            .expect("source fixture directory");
        let mut bytes = b"pub const IDENTITY_DOMAIN: &str = \"org.frankensim.bad.v1\";\n".to_vec();
        bytes.push(0xff);
        std::fs::write(&path, bytes).expect("invalid UTF-8 source fixture");

        let violations = super::discover_identity_candidates(&root, &empty_authority_manifest())
            .expect_err("an unreadable Rust source must fail closed");
        assert!(
            violations.iter().any(|violation| {
                violation.crate_name == "crates/mini/src/lib.rs"
                    && violation.detail.contains("cannot read Rust source")
            }),
            "{violations:?}"
        );
    }

    #[test]
    fn executable_python_heredoc_uses_python_string_boundaries() {
        let script = concat!(
            "row() {\n",
            "  python3 <<'PY'\n",
            "payload = \"\"\"unmatched shell ' and } stay Python data\"\"\"\n",
            "import json\n",
            "print(json.dumps({\n",
            "    \"identity_domain\": \"org.frankensim.ci.row.v1\",\n",
            "    \"identity_version\": 1,\n",
            "}, separators=(\",\", \":\")))\n",
            "PY\n",
            "}\n",
        );
        let candidates = discover_script_candidates("scripts/row.sh", script);
        assert_eq!(
            candidates
                .iter()
                .map(|candidate| candidate.symbol.as_str())
                .collect::<Vec<_>>(),
            vec!["row"]
        );

        let malformed = script.replacen("stay Python data\"\"\"", "stay Python data", 1);
        let error = super::discover_script_candidates("scripts/row.sh", &malformed)
            .expect_err("an unterminated embedded Python triple string must fail closed");
        assert!(matches!(
            error.kind,
            ScriptStructureKind::UnterminatedTripleString {
                delimiter: "\"\"\""
            }
        ));
    }

    #[test]
    fn pipeline_and_interpreter_wrappers_classify_executable_heredocs() {
        for opener in [
            "cat <<'PY' | python3",
            "env -i python3 - <<'PY'",
            "command -p python3 - <<'PY'",
            "exec python3 - <<'PY'",
        ] {
            let script = format!(
                "row() {{\n  {opener}\nimport hashlib\nimport pathlib\nIDENTITY_DOMAIN = 'org.frankensim.ci.pipeline.v1'\npathlib.Path('proof.receipt').write_text(hashlib.sha256(IDENTITY_DOMAIN.encode()).hexdigest())\nPY\n}}\n"
            );
            let candidates = discover_script_candidates("scripts/pipeline.sh", &script);
            assert_eq!(
                candidates
                    .iter()
                    .map(|candidate| candidate.symbol.as_str())
                    .collect::<Vec<_>>(),
                vec!["row"],
                "the governing interpreter must classify {opener:?}: {candidates:?}"
            );
        }
    }

    #[test]
    fn identity_bearing_opaque_heredoc_has_typed_ambiguity() {
        let script = concat!(
            "cat <<'DATA'\n",
            "import hashlib\n",
            "import pathlib\n",
            "IDENTITY_DOMAIN = 'org.frankensim.ci.ambiguous.v1'\n",
            "pathlib.Path('proof.receipt').write_text(hashlib.sha256(IDENTITY_DOMAIN.encode()).hexdigest())\n",
            "DATA\n",
        );
        let error = super::discover_script_candidates("scripts/ambiguous.sh", script)
            .expect_err("identity-bearing opaque heredocs must fail closed");
        assert!(matches!(
            &error.kind,
            ScriptStructureKind::AmbiguousHeredocExecution { delimiter }
                if delimiter == "DATA"
        ));
        assert!(
            script_structure_detail("scripts/ambiguous.sh", script, &error)
                .contains("has no unambiguous shell or Python execution context")
        );
    }

    #[test]
    fn heredoc_activation_waits_for_command_completion_and_same_line_scope_close() {
        let continued = concat!(
            "producer() {\n",
            "  python3 - <<'PY' \\\n",
            "    --sentinel\n",
            "import hashlib\n",
            "import pathlib\n",
            "IDENTITY_DOMAIN = 'org.frankensim.ci.continued.v1'\n",
            "pathlib.Path('proof.receipt').write_text(hashlib.sha256(IDENTITY_DOMAIN.encode()).hexdigest())\n",
            "PY\n",
            "}\n",
        );
        assert_eq!(
            discover_script_candidates("scripts/continued.sh", continued)
                .iter()
                .map(|candidate| candidate.symbol.as_str())
                .collect::<Vec<_>>(),
            vec!["producer"]
        );

        let same_line_close = concat!(
            "producer() { python3 - <<'PY'; }\n",
            "import hashlib\n",
            "import pathlib\n",
            "IDENTITY_DOMAIN = 'org.frankensim.ci.same-line.v1'\n",
            "pathlib.Path('proof.receipt').write_text(hashlib.sha256(IDENTITY_DOMAIN.encode()).hexdigest())\n",
            "PY\n",
        );
        assert_eq!(
            discover_script_candidates("scripts/same-line.sh", same_line_close)
                .iter()
                .map(|candidate| candidate.symbol.as_str())
                .collect::<Vec<_>>(),
            vec!["producer"]
        );
        let blocks = primary_script_blocks("scripts/same-line.sh", same_line_close, "producer");
        assert_eq!(blocks.len(), 1);
        assert!(blocks[0].ends_with("PY\n"));
    }

    #[test]
    fn shell_shift_expressions_and_delimiter_words_are_not_confused() {
        assert!(shell_heredocs("value=$((1 << 2))").is_empty());
        assert!(shell_heredocs("done <<<\"$entries\"").is_empty());
        assert_eq!(
            shell_heredocs("cat <<\\EOF")
                .into_iter()
                .map(|heredoc| heredoc.delimiter)
                .collect::<Vec<_>>(),
            vec!["EOF"]
        );
        assert_eq!(
            shell_heredocs("cat <<'END.JSON'")
                .into_iter()
                .map(|heredoc| heredoc.delimiter)
                .collect::<Vec<_>>(),
            vec!["END.JSON"]
        );
        for (opener, closer) in [("<<\\EOF", "EOF"), ("<<'END.JSON'", "END.JSON")] {
            let script = format!("cat {opener}\nproducer() {{\n{closer}\n");
            let (code, _) = executable_script_views("scripts/data.sh", &script);
            assert!(
                !code.contains("producer"),
                "the body for delimiter {closer:?} must remain opaque"
            );
        }
    }

    #[test]
    fn executable_shell_heredoc_scopes_are_discovered_and_validated_recursively() {
        let valid = concat!(
            "bash <<'SH'\n",
            "producer() {\n",
            "  DOMAIN=org.frankensim.ci.nested-shell.v1\n",
            "  printf '%s\\n' \"$DOMAIN\" | shasum -a 256 >> proof.receipt\n",
            "}\n",
            "SH\n",
        );
        assert_eq!(
            discover_script_candidates("scripts/nested.sh", valid)
                .iter()
                .map(|candidate| candidate.symbol.as_str())
                .collect::<Vec<_>>(),
            vec!["producer"]
        );

        let malformed = concat!("bash <<'SH'\n", "producer() {\n", "SH\n");
        let error = super::discover_script_candidates("scripts/nested.sh", malformed)
            .expect_err("an executable shell heredoc must validate its own scopes");
        assert!(matches!(
            error.kind,
            ScriptStructureKind::IncompleteFunctionScope {
                dialect: ScriptDialect::Shell,
                ref symbol,
                expected: "a closing '}'",
            } if symbol.as_deref() == Some("producer")
        ));
    }

    #[test]
    fn structured_json_domain_fields_are_executable_identity_signals() {
        let script = concat!(
            "row() {\n",
            "  python3 - <<'PY'\n",
            "import json\n",
            "print(json.dumps({\n",
            "    \"identity_domain\": \"org.frankensim.ci.row.v1\",\n",
            "    \"identity_version\": 1,\n",
            "    \"status\": \"pass\",\n",
            "}, separators=(\",\", \":\")))\n",
            "PY\n",
            "}\n",
        );
        let candidates = discover_script_candidates("scripts/row.sh", script);
        assert_eq!(
            candidates
                .iter()
                .map(|candidate| (&*candidate.symbol, &*candidate.identity_signal))
                .collect::<Vec<_>>(),
            vec![("row", "structured-json-identity")],
            "an executable canonical JSON identity row remains discoverable: {candidates:?}"
        );
    }

    #[test]
    fn continued_python_heredocs_keep_their_governing_interpreter() {
        let quality = concat!(
            "emit_proof_seal() {\n",
            "  if ! seal_row=$(python3 - \"$HEAD\" \\\n",
            "      \"$STATUS\" <<'PY'\n",
            "import json\n",
            "print(json.dumps({\n",
            "    \"identity_domain\": \"org.frankensim.ci.quality-proof-record.v1\",\n",
            "    \"identity_version\": 1,\n",
            "}, separators=(\",\", \":\")))\n",
            "PY\n",
            "  ); then return 1; fi\n",
            "  printf '%s\\n' \"$seal_row\" | tee -a \"$VERDICTS\"\n",
            "}\n",
        );
        let cross = concat!(
            "row() {\n",
            "  python3 - \"$STATUS\" \\\n",
            "    \"$DETAIL\" <<'PY' |\n",
            "import json\n",
            "print(json.dumps({\n",
            "    \"identity_domain\": \"org.frankensim.ci.x86-cross-verdict.v1\",\n",
            "    \"identity_version\": 1,\n",
            "}, separators=(\",\", \":\")))\n",
            "PY\n",
            "    tee -a \"$VERDICTS\"\n",
            "}\n",
        );
        for (path, source, symbol) in [
            ("scripts/ci/quality_lanes.sh", quality, "emit_proof_seal"),
            ("scripts/ci/x86_cross_check.sh", cross, "row"),
        ] {
            let candidates = discover_script_candidates(path, source);
            assert_eq!(
                candidates
                    .iter()
                    .map(|candidate| (&*candidate.symbol, &*candidate.identity_signal))
                    .collect::<Vec<_>>(),
                vec![(symbol, "structured-json-identity")],
                "continued interpreter command must retain its executable heredoc: {candidates:?}"
            );
        }
    }

    #[test]
    fn interpreter_decoys_do_not_silently_activate_data_heredocs() {
        for opener in [
            "python3 --version; cat <<'PY'",
            "python3 --version && cat <<'PY'",
            "cat python3 <<'PY'",
            "PYTHON=python3 cat <<'PY'",
            "note='python3'; cat <<'PY'",
            "cat <<'PY' # python3",
            "stamp=$(python3 --version); cat <<'PY'",
        ] {
            let script = format!(
                "row() {{\n  {opener}\nimport json\nprint(json.dumps({{\n    \"identity_domain\": \"org.frankensim.ci.decoy.v1\",\n    \"identity_version\": 1,\n}}, separators=(\",\", \":\")))\nPY\n  printf '%s\\n' unrelated >> proof.log\n}}\n"
            );
            let error = super::discover_script_candidates("scripts/ci/decoy.sh", &script)
                .expect_err("identity-bearing data heredocs require an execution context");
            assert!(
                matches!(
                    &error.kind,
                    ScriptStructureKind::AmbiguousHeredocExecution { delimiter }
                        if delimiter == "PY"
                ),
                "an interpreter outside the governing simple command must not activate a data heredoc ({opener:?}): {error:?}"
            );
        }
    }

    #[test]
    fn live_external_script_and_bootstrap_producers_remain_discoverable() {
        for (path, source, symbol, domain) in [
            (
                "scripts/ci/quality_lanes.sh",
                include_str!("../../scripts/ci/quality_lanes.sh"),
                "emit_proof_seal",
                "org.frankensim.ci.quality-proof-record.v2",
            ),
            (
                "scripts/ci/x86_cross_check.sh",
                include_str!("../../scripts/ci/x86_cross_check.sh"),
                "row",
                "org.frankensim.ci.x86-cross-verdict.v1",
            ),
        ] {
            let candidates = discover_script_candidates(path, source)
                .into_iter()
                .filter(|candidate| candidate.symbol == symbol)
                .collect::<Vec<_>>();
            assert_eq!(candidates.len(), 1, "{path}#{symbol}: {candidates:?}");
            let block = primary_script_blocks(path, source, symbol);
            let [block] = block.as_slice() else {
                panic!("{path}#{symbol} must resolve exactly once");
            };
            let (code, uncommented) = executable_script_views(path, block);
            assert_eq!(
                script_declared_domains(&code, &uncommented),
                vec![domain.to_string()],
                "{path}#{symbol} must bind its exact domain"
            );
        }

        let bootstrap = discover_rust_candidates(
            "xtask/src/bootstrap_provenance.rs",
            include_str!("bootstrap_provenance.rs"),
        )
        .into_iter()
        .filter(|candidate| candidate.symbol == "write_bootstrap_provenance")
        .collect::<Vec<_>>();
        assert_eq!(bootstrap.len(), 1, "{bootstrap:?}");
        assert_eq!(bootstrap[0].identity_signal, "identity_domain");
        assert_eq!(bootstrap[0].sink_signal, ".write_all(");

        let lock_candidates = discover_rust_candidates(
            "xtask/src/constellation_lock_writer.rs",
            include_str!("constellation_lock_writer.rs"),
        );
        let lock_writer = lock_candidates
            .iter()
            .filter(|candidate| candidate.symbol == "write_constellation_lock")
            .collect::<Vec<_>>();
        assert_eq!(lock_writer.len(), 1, "{lock_candidates:?}");
        assert_eq!(lock_writer[0].identity_signal, "identity_domain");
        assert_eq!(lock_writer[0].sink_signal, ".write_all(");
        assert!(
            discover_rust_candidates("xtask/src/main.rs", include_str!("main.rs"))
                .iter()
                .all(|candidate| candidate.symbol != "cmd_constellation"),
            "the command orchestrator must not remain a second durable lock producer: {lock_candidates:?}"
        );
    }

    #[test]
    fn isolated_writer_rejects_external_code_and_import_aliases() {
        for source in [
            "mod outside;",
            "use crate::other;",
            "mod nested { use super::*; }",
            "fn f() { let _ = include_str!(\"other\"); }",
            "use std::file as format;",
            "#[cfg_attr(unix, path = \"other.rs\")] mod internal {}",
        ] {
            assert!(
                validate_constellation_writer_module(source).is_err(),
                "{source}"
            );
        }
        for source in [
            include_str!("bootstrap_provenance.rs"),
            include_str!("constellation_lock_writer.rs"),
        ] {
            validate_constellation_writer_module(source)
                .expect("live source unit must be isolated");
        }
    }

    #[test]
    fn top_level_external_owner_refuses_sources_with_function_scopes() {
        let root = fixture_root("top-level-owner-function-scope");
        let path = root.join("scripts/proof.py");
        std::fs::create_dir_all(path.parent().expect("script parent")).expect("script directory");
        std::fs::write(
            &path,
            concat!(
                "async def producer():\n",
                "    import hashlib\n",
                "    import pathlib\n",
                "    digest = hashlib.sha256(b'org.frankensim.ci.proof.v1').hexdigest()\n",
                "    pathlib.Path('proof.receipt').write_text(digest)\n",
            ),
        )
        .expect("function-scoped producer");
        let owner = ExternalOwner {
            id: "ci:proof".to_string(),
            path: "scripts/proof.py".to_string(),
            symbol: "<script>".to_string(),
            version: 1,
            domain: "org.frankensim.ci.proof.v1".to_string(),
            authorities: BTreeSet::new(),
            rust_source_unit: false,
        };
        let candidates = discover_identity_candidates(&root);
        let manifest = AuthorityManifest {
            required_ids: BTreeSet::from([owner.id.clone()]),
            external_owners: vec![owner],
            exemptions: Vec::new(),
        };
        let violations = authority_violations_against(&root, &[], &manifest, &candidates);
        assert!(
            violations.iter().any(|violation| violation
                .detail
                .contains("<script> cannot own a source containing function scopes")),
            "a top-level row may not absorb a function-scoped producer: {violations:?}"
        );
    }

    #[test]
    fn external_authority_schema_is_generated_and_history_guarded() {
        let root = fixture_root("external-registry-history");
        let path = root.join("scripts/ci/proof.sh");
        std::fs::create_dir_all(path.parent().expect("script parent")).expect("script directory");
        let owner = ExternalOwner {
            id: "ci:proof".to_string(),
            path: "scripts/ci/proof.sh".to_string(),
            symbol: "row".to_string(),
            version: 1,
            domain: "org.frankensim.ci.proof.v1".to_string(),
            authorities: BTreeSet::new(),
            rust_source_unit: false,
        };
        std::fs::write(
            &path,
            "row() { python3 - <<'PY'\nimport hashlib\nIDENTITY_DOMAIN = 'org.frankensim.ci.proof.v1'\nprint(hashlib.sha256(f'{IDENTITY_DOMAIN}:identity-v1'.encode()).hexdigest())\nPY\n}\n",
        )
        .expect("baseline script");
        let baseline = render_registry(&root, &[], std::slice::from_ref(&owner), &[])
            .expect("baseline external registry");
        assert!(baseline.contains("\"external_authorities\""));
        assert!(baseline.contains("\"id\":\"ci:proof\""));

        std::fs::write(
            &path,
            "row() { python3 - <<'PY'\nimport hashlib\nIDENTITY_DOMAIN = 'org.frankensim.ci.proof.v1'\nprint(hashlib.sha256(f'{IDENTITY_DOMAIN}:identity-v2'.encode()).hexdigest())\nPY\n}\n",
        )
        .expect("moved script");
        let moved = render_registry(&root, &[], &[owner], &[]).expect("moved external registry");
        let violations = schema_history_against(&moved, &baseline);
        assert!(
            violations.iter().any(|violation| violation
                .detail
                .contains("changed byte-schema fingerprint at retained version 1")),
            "{violations:?}"
        );
    }

    #[test]
    fn external_authority_coupling_requires_exact_producer_epoch() {
        let root = fixture_root("external-coupling");
        let path = root.join("scripts/ci/proof.sh");
        std::fs::create_dir_all(path.parent().expect("script parent")).expect("script directory");
        let mut owner = ExternalOwner {
            id: "ci:proof".to_string(),
            path: "scripts/ci/proof.sh".to_string(),
            symbol: "row".to_string(),
            version: 1,
            domain: "org.frankensim.ci.proof.v1".to_string(),
            authorities: BTreeSet::new(),
            rust_source_unit: false,
        };
        let mut manifest = AuthorityManifest {
            required_ids: BTreeSet::from([owner.id.clone()]),
            external_owners: vec![owner.clone()],
            exemptions: Vec::new(),
        };
        std::fs::write(
            &path,
            "row() { python3 - <<'PY'\nIDENTITY_DOMAIN = 'org.frankensim.ci.proof.v1'\nprint(f'{IDENTITY_DOMAIN}:identity-v1')\nPY\n}\n",
        )
        .expect("baseline script");

        let (_, missing) = validate_external_couplings(&root, &manifest, &BTreeMap::new());
        assert!(
            missing.iter().any(|violation| violation
                .detail
                .contains("external golden surface is missing")),
            "an external authority needs an explicit coupling row: {missing:?}"
        );

        let baseline_fingerprint =
            external_owner_schema_fingerprint(&root, &owner, &[]).expect("baseline fingerprint");
        let mut surfaces = BTreeMap::from([(
            owner.id.clone(),
            CouplingSurface::External {
                file: owner.path.clone(),
                symbol: owner.symbol.clone(),
                version: owner.version,
                domain: owner.domain.clone(),
                schema_fingerprint: baseline_fingerprint,
            },
        )]);
        let (versions, baseline_violations) =
            validate_external_couplings(&root, &manifest, &surfaces);
        assert!(baseline_violations.is_empty(), "{baseline_violations:?}");
        assert_eq!(versions.get("ci:proof"), Some(&1));

        std::fs::write(
            &path,
            "row() { python3 - <<'PY'\nIDENTITY_DOMAIN = 'org.frankensim.ci.proof.v1'\nprint(f'{IDENTITY_DOMAIN}:identity-v1-revised')\nPY\n}\n",
        )
        .expect("moved script");
        let (_, moved_violations) = validate_external_couplings(&root, &manifest, &surfaces);
        assert!(
            moved_violations
                .iter()
                .any(|violation| violation.detail.contains("producer fingerprint")),
            "moving the producer at a retained epoch must invalidate its coupling: {moved_violations:?}"
        );

        owner.version = 2;
        owner.domain = "org.frankensim.ci.proof.v2".to_string();
        manifest.external_owners = vec![owner.clone()];
        std::fs::write(
            &path,
            "row() { python3 - <<'PY'\nIDENTITY_DOMAIN = 'org.frankensim.ci.proof.v2'\nprint(f'{IDENTITY_DOMAIN}:identity-v2')\nPY\n}\n",
        )
        .expect("version-two script");
        let (_, bumped_violations) = validate_external_couplings(&root, &manifest, &surfaces);
        assert!(
            bumped_violations
                .iter()
                .any(|violation| violation.detail.contains("replace it with exact row")),
            "an authority bump must not silently reuse its old coupling: {bumped_violations:?}"
        );

        let bumped_fingerprint =
            external_owner_schema_fingerprint(&root, &owner, &[]).expect("bumped fingerprint");
        surfaces.insert(
            owner.id.clone(),
            CouplingSurface::External {
                file: owner.path.clone(),
                symbol: owner.symbol.clone(),
                version: owner.version,
                domain: owner.domain.clone(),
                schema_fingerprint: bumped_fingerprint,
            },
        );
        let (versions, updated_violations) =
            validate_external_couplings(&root, &manifest, &surfaces);
        assert!(updated_violations.is_empty(), "{updated_violations:?}");
        assert_eq!(versions.get("ci:proof"), Some(&2));
    }

    #[test]
    fn stale_external_coupling_without_authority_is_rejected() {
        let surfaces = BTreeMap::from([(
            "ci:retired".to_string(),
            CouplingSurface::External {
                file: "scripts/retired.sh".to_string(),
                symbol: "row".to_string(),
                version: 1,
                domain: "org.frankensim.ci.retired.v1".to_string(),
                schema_fingerprint:
                    "v1-0000000000000000000000000000000000000000000000000000000000000000"
                        .to_string(),
            },
        )]);
        let (_, violations) =
            validate_external_couplings(Path::new("."), &empty_authority_manifest(), &surfaces);
        assert!(
            violations
                .iter()
                .any(|violation| violation.detail.contains("stale external surface")),
            "retired external rows cannot retain replay authority: {violations:?}"
        );
    }

    #[test]
    fn shell_function_blocks_stop_at_the_exact_closing_brace() {
        let script = concat!(
            "outer() { python3 - <<'PY'\n",
            "embedded() {\n",
            "    print({\"digest\": \"inside-heredoc\"})\n",
            "}\n",
            "PY\n",
            "}\n",
            "seal_on_exit() { printf '%s\\n' done; }\n",
            "python3 - <<'PY'\n",
            "import hashlib\n",
            "from pathlib import Path\n",
            "IDENTITY_DOMAIN = 'org.frankensim.ci.top-level-proof.v1'\n",
            "digest = hashlib.sha256(IDENTITY_DOMAIN.encode()).hexdigest()\n",
            "Path('receipt').write_text(digest)\n",
            "PY\n",
        );
        let blocks = shell_function_blocks(script);
        assert_eq!(
            blocks
                .iter()
                .map(|(symbol, _)| symbol.as_str())
                .collect::<Vec<_>>(),
            vec!["outer", "seal_on_exit"]
        );
        assert!(blocks[0].1.contains("inside-heredoc"));
        assert!(!blocks[1].1.contains("write_text"));

        let candidates = discover_script_candidates("scripts/ci/proof.sh", script);
        assert!(
            candidates
                .iter()
                .all(|candidate| candidate.symbol != "seal_on_exit"),
            "top-level script tail must not be attributed to the final function: {candidates:?}"
        );
        assert!(
            candidates
                .iter()
                .any(|candidate| candidate.symbol == "<script>"),
            "top-level identity producers must remain discoverable beside functions: {candidates:?}"
        );
    }

    #[test]
    fn external_child_schema_movement_is_history_guarded() {
        let root = fixture_root("external-child-movement");
        let path = root.join("scripts/ci/proof.sh");
        std::fs::create_dir_all(path.parent().expect("script parent")).expect("script directory");
        let owner = ExternalOwner {
            id: "ci:proof".to_string(),
            path: "scripts/ci/proof.sh".to_string(),
            symbol: "parent".to_string(),
            version: 1,
            domain: "org.frankensim.ci.proof.v1".to_string(),
            authorities: BTreeSet::new(),
            rust_source_unit: false,
        };
        let exemption = IdentityExemption {
            path: owner.path.clone(),
            symbol: "child".to_string(),
            reason: "child-digest-helper".to_string(),
            covered_by: owner.id.clone(),
        };
        std::fs::write(
            &path,
            "parent() { DOMAIN=org.frankensim.ci.proof.v1; printf '%s\\n' \"$DOMAIN\" | shasum -a 256 >> parent.receipt; }\nchild() { printf '%s\\n' child-v1 | shasum -a 256; }\n",
        )
        .expect("baseline child script");
        let baseline = render_registry(
            &root,
            &[],
            std::slice::from_ref(&owner),
            std::slice::from_ref(&exemption),
        )
        .expect("baseline child registry");

        std::fs::write(
            &path,
            "parent() { DOMAIN=org.frankensim.ci.proof.v1; printf '%s\\n' \"$DOMAIN\" | shasum -a 256 >> parent.receipt; }\nchild() { printf '%s\\n' child-v2 | shasum -a 256; }\n",
        )
        .expect("moved child script");
        let moved = render_registry(
            &root,
            &[],
            std::slice::from_ref(&owner),
            std::slice::from_ref(&exemption),
        )
        .expect("moved child registry");
        let violations = schema_history_against(&moved, &baseline);
        assert!(
            violations.iter().any(|violation| violation
                .detail
                .contains("changed byte-schema fingerprint at retained version 1")),
            "{violations:?}"
        );

        std::fs::write(
            &path,
            "parent() { DOMAIN=org.frankensim.ci.proof.v2; printf '%s\\n' \"$DOMAIN\" | shasum -a 256 >> parent.receipt; }\nchild() { printf '%s\\n' child-v2 | shasum -a 256; }\n",
        )
        .expect("versioned child script");
        let bumped_owner = ExternalOwner {
            version: 2,
            domain: "org.frankensim.ci.proof.v2".to_string(),
            ..owner
        };
        let bumped = render_registry(&root, &[], &[bumped_owner], &[exemption])
            .expect("versioned child registry");
        assert!(
            schema_history_against(&bumped, &baseline).is_empty(),
            "a parent version bump must authorize classified child movement"
        );
    }

    #[test]
    fn internal_child_exemption_moves_its_parent_schema_fingerprint() {
        let root = fixture_root("internal-child-fingerprint");
        let path = root.join("crates/mini/src/lib.rs");
        std::fs::create_dir_all(path.parent().expect("owner parent")).expect("owner directory");
        let baseline_source = format!(
            "{}\nfn child_digest() -> u64 {{ 1 }}\n",
            identity_source("mini:identity", "none", 1)
        );
        std::fs::write(&path, &baseline_source).expect("baseline owner");
        let (baseline_declarations, violations) =
            declaration_blocks("crates/mini/src/lib.rs", &baseline_source);
        assert!(violations.is_empty(), "{violations:?}");
        let exemption = IdentityExemption {
            path: "crates/mini/src/lib.rs".to_string(),
            symbol: "child_digest".to_string(),
            reason: "child-digest-helper".to_string(),
            covered_by: "mini:identity".to_string(),
        };
        let baseline = identity_schema_base_hash(
            &root,
            &baseline_declarations[0],
            &baseline_source,
            std::slice::from_ref(&exemption),
        )
        .expect("baseline parent schema");
        let baseline_byte_schema = identity_byte_schema_base_hash(
            &root,
            &baseline_declarations[0],
            &baseline_source,
            std::slice::from_ref(&exemption),
        )
        .expect("baseline parent byte schema");

        let moved_source = baseline_source.replace(
            "fn child_digest() -> u64 { 1 }",
            "fn child_digest() -> u64 { 2 }",
        );
        std::fs::write(&path, &moved_source).expect("moved owner");
        let (moved_declarations, violations) =
            declaration_blocks("crates/mini/src/lib.rs", &moved_source);
        assert!(violations.is_empty(), "{violations:?}");
        let moved = identity_schema_base_hash(
            &root,
            &moved_declarations[0],
            &moved_source,
            std::slice::from_ref(&exemption),
        )
        .expect("moved parent schema");
        let moved_byte_schema = identity_byte_schema_base_hash(
            &root,
            &moved_declarations[0],
            &moved_source,
            std::slice::from_ref(&exemption),
        )
        .expect("moved parent byte schema");
        assert_ne!(baseline, moved);
        assert_ne!(
            baseline_byte_schema, moved_byte_schema,
            "covered child helpers remain byte-ratcheted until exemptions classify their effect"
        );
    }

    #[test]
    fn mutation_targets_require_the_exact_test_symbol() {
        let prefixed_only = "#[test]\nfn mutation_a_extended() { assert!(true); }\nfn mutation_a() { assert!(true); }\n";
        assert!(!has_test_function(prefixed_only, "mutation_a"));
        let exact = "#[test]\nfn mutation_a() { assert!(true); }\n";
        assert!(has_test_function(exact, "mutation_a"));
    }

    #[test]
    fn mutation_test_attribute_survives_adjacent_docs_comments_and_attributes() {
        let decorated = concat!(
            "#[test]\n",
            "/// Exact mutation fixture.\n",
            "#[allow(clippy::let_unit_value)]\n",
            "/* retained association\n",
            " * across a block comment\n",
            " */\n",
            "fn mutation_a() { assert!(true); }\n",
        );
        assert!(has_test_function(decorated, "mutation_a"));

        let detached = concat!(
            "#[test]\n",
            "fn earlier() {}\n",
            "/// This comment cannot carry the prior attribute forward.\n",
            "fn mutation_a() { assert!(true); }\n",
        );
        assert!(!has_test_function(detached, "mutation_a"));
    }

    #[test]
    fn ignored_cfg_gated_and_empty_tests_are_not_identity_evidence() {
        assert!(!has_test_function(
            "#[test]\n#[ignore]\nfn mutation_a() { assert!(true); }\n",
            "mutation_a"
        ));
        assert!(!has_test_function(
            "#[test]\n#[should_panic]\nfn mutation_a() { panic!(\"vacuous\"); }\n",
            "mutation_a"
        ));
        assert!(!has_test_function(
            "#[test]\n#[cfg(any())]\nfn mutation_a() { assert!(true); }\n",
            "mutation_a"
        ));
        assert!(!has_test_function(
            "#[test]\n#[cfg(\n    any()\n)]\nfn mutation_a() { assert!(true); }\n",
            "mutation_a"
        ));
        assert!(!has_test_function(
            "#[test]\nfn mutation_a() {}\n",
            "mutation_a"
        ));
        assert!(!has_test_function(
            "#[cfg(any())]\nmod disabled {\n#[test]\nfn mutation_a() { assert!(true); }\n}\n",
            "mutation_a"
        ));
        assert!(has_test_function(
            "#[cfg(test)]\nmod tests {\n#[test]\nfn mutation_a() { assert!(true); }\n}\n",
            "mutation_a"
        ));
    }

    #[test]
    fn cfg_disabled_parent_cannot_hide_an_identity_authority() {
        let source = format!(
            "#[cfg(any())]\nmod disabled {{\n{}\n}}\n",
            owner_source("", "a", "a:crates/mini/src/lib.rs#mutation_a")
        );
        let (declarations, violations) = declaration_blocks("crates/mini/src/lib.rs", &source);
        assert!(declarations.is_empty(), "{declarations:?}");
        assert!(
            violations
                .iter()
                .any(|violation| violation.detail.contains("behind cfg/cfg_attr")),
            "{violations:?}"
        );
    }

    #[test]
    fn raw_fixture_mirrors_do_not_become_owner_declarations() {
        let mirrored = format!(
            "const MIRROR: &str = r###\"{}\"###;\n",
            owner_source("", "a", "none")
        );
        let (declarations, violations) = declaration_blocks("crates/mirror/src/lib.rs", &mirrored);
        assert!(declarations.is_empty());
        assert!(violations.is_empty());
        assert!(identity_marker_lines(&owner_source("", "a", "none")).contains(&4));
    }

    #[test]
    fn string_continuations_do_not_shift_marker_lines() {
        // A backslash-newline continuation inside an ORDINARY string used to
        // be consumed in the escaped state without counting its newline, so
        // every marker AFTER the continuation mapped one line early and the
        // declaration parser scanned from the wrong line (the fs-blake3 x20
        // false-violation cluster, 2026-07-18: exactly four continuations
        // before the charter declarations produced a four-line desync).
        // The fixture is assembled at runtime so this file's own self-scan
        // sees neither a literal marker nor the continuation bytes.
        let continuation = format!(
            "const MSG: &str = \"split {}\n    over {}\n    lines\";\n",
            '\\', '\\'
        );
        let source =
            format!("{continuation}const D: &[&str] = &[\n    \"{DECLARATION_MARKER}\",\n];\n");
        let marker_line = source
            .lines()
            .position(|line| line.contains(DECLARATION_MARKER))
            .expect("fixture contains the marker");
        assert_eq!(
            identity_marker_lines(&source)
                .into_iter()
                .collect::<Vec<_>>(),
            vec![marker_line],
            "marker line must match the source line exactly, continuations included"
        );
    }

    #[test]
    fn gate_source_neither_declares_nor_discovers_itself() {
        let gate_source = include_str!("identities.rs");
        let (declarations, violations) = declaration_blocks(GATE_IMPLEMENTATION_PATH, gate_source);
        assert!(declarations.is_empty(), "{declarations:?}");
        assert!(violations.is_empty(), "{violations:?}");

        let root = fixture_root("gate-self-discovery");
        let gate_path = root.join(GATE_IMPLEMENTATION_PATH);
        let producer_path = root.join("crates/demo/src/lib.rs");
        std::fs::create_dir_all(gate_path.parent().expect("gate parent")).expect("gate directory");
        std::fs::create_dir_all(producer_path.parent().expect("producer parent"))
            .expect("producer directory");
        let producer = r#"
fn persist_receipt(ledger: &mut Ledger, payload: &[u8]) {
    let root = hash_domain("demo", payload);
    ledger.insert(root, payload);
}
"#;
        std::fs::write(&gate_path, producer).expect("fixture gate source");
        std::fs::write(&producer_path, producer).expect("fixture producer source");
        let candidates = discover_identity_candidates(&root);
        assert_eq!(candidates.len(), 1, "{candidates:?}");
        assert_eq!(candidates[0].path, "crates/demo/src/lib.rs");
    }

    #[test]
    fn schema_constant_grammar_accepts_local_and_repo_relative_symbols() {
        let constants = parse_schema_constants("LOCAL_TAG,crates/shared/src/schema.rs#SHARED_TAG")
            .expect("local and repo-relative constants are canonical");
        assert_eq!(
            constants
                .iter()
                .map(SchemaConstant::canonical)
                .collect::<Vec<_>>(),
            vec![
                "LOCAL_TAG".to_string(),
                "crates/shared/src/schema.rs#SHARED_TAG".to_string(),
            ]
        );
        assert!(
            parse_schema_constants("none")
                .expect("none is allowed")
                .is_empty()
        );
        assert!(parse_schema_constants("../schema.rs#TAG").is_err());
    }

    #[test]
    fn qualified_domain_constant_resolves_and_mismatch_fails_closed() {
        let root = fixture_root("qualified-domain-constant");
        let shared_path = root.join("crates/shared/src/domain.rs");
        std::fs::create_dir_all(shared_path.parent().expect("shared parent"))
            .expect("shared directory");
        std::fs::write(
            &shared_path,
            "pub const SHARED_DOMAIN: &str = \"org.frankensim.mini.v1\";\n",
        )
        .expect("shared domain");
        let owner = identity_source("mini:qualified-domain", "none", 1)
            .replace(
                "pub const MINI_DOMAIN: &str = \"org.frankensim.mini.v1\";\n",
                "",
            )
            .replace(
                "domain_const=MINI_DOMAIN",
                "domain_const=crates/shared/src/domain.rs#SHARED_DOMAIN",
            );
        let (declarations, parse_violations) = declaration_blocks("crates/mini/src/lib.rs", &owner);
        assert!(parse_violations.is_empty(), "{parse_violations:?}");
        let index = RustSourceIndex::new(&owner);
        let inline_sources =
            BTreeMap::from([("crates/mini/src/lib.rs".to_string(), owner.as_str())]);
        let references = IdentityReferenceCache::build(&root, declarations.iter(), &inline_sources);
        let baseline = validate_owner_items(&declarations[0], &owner, &index, &references);
        assert!(
            baseline.is_empty(),
            "qualified domain source of truth must resolve: {baseline:?}"
        );

        std::fs::write(
            &shared_path,
            "pub const SHARED_DOMAIN: &str = \"org.frankensim.other.v1\";\n",
        )
        .expect("moved shared domain");
        let moved_references =
            IdentityReferenceCache::build(&root, declarations.iter(), &inline_sources);
        let moved = validate_owner_items(&declarations[0], &owner, &index, &moved_references);
        assert!(
            moved.iter().any(|violation| violation
                .detail
                .contains("must declare exact domain \"org.frankensim.mini.v1\"")),
            "same-version external domain mismatch must fail closed: {moved:?}"
        );

        std::fs::write(
            &shared_path,
            "pub const SHARED_DOMAIN: &[u8] = \"org.frankensim.mini.v1\";\n",
        )
        .expect("wrongly typed shared domain");
        let typed_references =
            IdentityReferenceCache::build(&root, declarations.iter(), &inline_sources);
        let typed = validate_owner_items(&declarations[0], &owner, &index, &typed_references);
        assert!(
            typed.iter().any(|violation| violation
                .detail
                .contains("must declare exact domain \"org.frankensim.mini.v1\"")),
            "qualified domain authority must be declared with exact &str type: {typed:?}"
        );
    }

    #[test]
    fn same_value_qualified_domain_target_swap_changes_history_fingerprint() {
        let root = fixture_root("qualified-domain-target-swap");
        let shared_path = root.join("crates/shared/src/domain.rs");
        std::fs::create_dir_all(shared_path.parent().expect("shared parent"))
            .expect("shared directory");
        std::fs::write(
            &shared_path,
            concat!(
                "pub const PRIMARY_DOMAIN: &str = \"org.frankensim.mini.v1\";\n",
                "pub const ALIAS_DOMAIN: &str = \"org.frankensim.mini.v1\";\n",
            ),
        )
        .expect("same-valued domain authorities");
        let baseline_source = identity_source("mini:qualified-domain-swap", "none", 1)
            .replace(
                "pub const MINI_DOMAIN: &str = \"org.frankensim.mini.v1\";\n",
                "",
            )
            .replace(
                "domain_const=MINI_DOMAIN",
                "domain_const=crates/shared/src/domain.rs#PRIMARY_DOMAIN",
            );
        let moved_source = baseline_source.replace("#PRIMARY_DOMAIN", "#ALIAS_DOMAIN");
        let baseline = resolved_fixture(&root, [("crates/mini/src/lib.rs", baseline_source)]);
        let baseline_registry =
            render_registry(&root, &baseline, &[], &[]).expect("baseline registry renders");
        let moved = resolved_fixture(&root, [("crates/mini/src/lib.rs", moved_source)]);
        let moved_registry =
            render_registry(&root, &moved, &[], &[]).expect("moved registry renders");
        assert_ne!(
            baseline[0].schema_fingerprint, moved[0].schema_fingerprint,
            "the canonical qualified domain target is part of the schema fingerprint"
        );
        let history = schema_history_against(&moved_registry, &baseline_registry);
        assert!(
            history.iter().any(|violation| violation
                .detail
                .contains("changed byte-schema fingerprint at retained version 1")),
            "same-valued qualified domain authority swaps require a version bump: {history:?}"
        );
    }

    #[test]
    fn owner_and_lexical_item_moves_change_history_fingerprint() {
        let root = fixture_root("identity-target-locators");
        let source = identity_source("mini:target-locator", "none", 1);
        let baseline_owner =
            resolved_fixture(&root, [("crates/owner_a/src/lib.rs", source.clone())]);
        let moved_owner = resolved_fixture(&root, [("crates/owner_b/src/lib.rs", source.clone())]);
        assert_ne!(
            baseline_owner[0].schema_fingerprint, moved_owner[0].schema_fingerprint,
            "moving an owner file changes the retained schema target"
        );

        let baseline_const = source.replace(
            "pub const MINI_DOMAIN: &str = \"org.frankensim.mini.v1\";",
            "mod first { pub const MINI_DOMAIN: &str = \"org.frankensim.mini.v1\"; }",
        );
        let moved_const = baseline_const.replace("mod first", "mod second");
        let baseline_const = resolved_fixture(&root, [("crates/mini/src/lib.rs", baseline_const)]);
        let moved_const = resolved_fixture(&root, [("crates/mini/src/lib.rs", moved_const)]);
        assert_ne!(
            baseline_const[0].schema_fingerprint, moved_const[0].schema_fingerprint,
            "moving an identical domain const between modules changes its locator"
        );

        let baseline_source = source
            .replace("pub struct Mini {", "mod first { pub struct Mini {")
            .replace("}\nfn classify_mini", "} }\nfn classify_mini");
        let moved_source = baseline_source.replace("mod first", "mod second");
        let baseline_source =
            resolved_fixture(&root, [("crates/mini/src/lib.rs", baseline_source)]);
        let moved_source = resolved_fixture(&root, [("crates/mini/src/lib.rs", moved_source)]);
        assert_ne!(
            baseline_source[0].schema_fingerprint, moved_source[0].schema_fingerprint,
            "moving an identical source type between modules changes its locator"
        );
    }

    #[cfg(unix)]
    #[test]
    fn explicit_identity_inputs_reject_symlink_components() {
        use std::os::unix::fs::symlink;

        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "frankensim-identity-symlink-root-{}-{nonce}",
            std::process::id()
        ));
        let outside = std::env::temp_dir().join(format!(
            "frankensim-identity-symlink-outside-{}-{nonce}",
            std::process::id()
        ));
        std::fs::create_dir_all(root.join("schema")).expect("fixture root");
        std::fs::create_dir_all(&outside).expect("outside fixture");
        std::fs::write(outside.join("owner.rs"), "const TAG: u8 = 1;\n").expect("outside source");
        symlink(outside.join("owner.rs"), root.join("schema/owner.rs")).expect("file symlink");
        symlink(&outside, root.join("linked-directory")).expect("directory symlink");

        for relative in ["schema/owner.rs", "linked-directory/owner.rs"] {
            let error = checked_repo_file(&root, relative, "identity input")
                .expect_err("symlinked identity input must fail closed");
            assert!(error.contains("symlink component"), "{error}");
        }
    }

    #[test]
    fn identity_domain_accepts_only_an_exact_version_segment() {
        assert!(domain_carries_version("org.frankensim.demo.v8", 8));
        assert!(domain_carries_version("fs-package:v8:semantic-witness", 8));
        assert!(domain_carries_version("fs-recompute-node-v2", 2));
        assert!(!domain_carries_version(
            "fs-package:v80:semantic-witness",
            8
        ));
        assert!(!domain_carries_version(
            "fs-package:rev8:semantic-witness",
            8
        ));
    }

    #[test]
    fn exact_constant_lookup_rejects_comment_prefix_and_cfg_decoys() {
        let exact = r#"
// const ID_VERSION: u32 = 99;
const ID_VERSION_EXTRA: u32 = 88;
const ID_VERSION: u32 = 7;
const ID_DOMAIN: &str = "org.frankensim.demo.v7";
"#;
        assert_eq!(source_const_u32(exact, "ID_VERSION"), Some(7));
        assert_eq!(
            source_const_str(exact, "ID_DOMAIN"),
            Some("org.frankensim.demo.v7")
        );
        assert_eq!(const_declarations(exact, "ID_VERSION").len(), 1);

        let ambiguous = r#"
#[cfg(feature = "left")]
const ID_VERSION: u32 = 7;
#[cfg(not(feature = "left"))]
const ID_VERSION: u32 = 8;
"#;
        assert_eq!(const_declarations(ambiguous, "ID_VERSION").len(), 2);
        assert_eq!(source_const_u32(ambiguous, "ID_VERSION"), None);
    }

    #[test]
    fn indexed_constant_authority_is_source_level_unique_and_runtime_active() {
        let source = r#"
const ROOT_ONLY: u32 = 7;
fn local_scope() { const ROOT_ONLY: u32 = 8; }
struct Demo;
impl Demo { const ROOT_ONLY: u32 = 9; }
macro_rules! emit { ($($tokens:tt)*) => {}; }
emit!(const ROOT_ONLY: u32 = 10;);

#[cfg(any())]
mod disabled { pub const DISABLED: u32 = 1; }

const STATIC_COLLISION: u32 = 1;
mod static_collision { pub static STATIC_COLLISION: u32 = 2; }

const ALIAS_COLLISION: u32 = 1;
use self::alias_source::VALUE as ALIAS_COLLISION;
mod alias_source { pub const VALUE: u32 = 2; }

const NESTED_ALIAS: u32 = 1;
mod nested_alias { use super::NESTED_ALIAS as NESTED_ALIAS; }

mod left { pub const DUPLICATE: u32 = 1; }
mod right { pub const DUPLICATE: u32 = 2; }
"#;
        let index = RustSourceIndex::new(source);
        assert_eq!(
            runtime_source_const_declarations_with_index(source, "ROOT_ONLY", &index).len(),
            1,
            "local, associated, and macro-generated const tokens are not source authorities"
        );
        assert!(
            runtime_source_const_declarations_with_index(source, "DISABLED", &index).is_empty(),
            "a const inside a cfg-disabled module is not runtime authority"
        );
        assert!(
            runtime_source_const_declarations_with_index(source, "STATIC_COLLISION", &index)
                .is_empty(),
            "a same-named static makes a bare file-level const reference ambiguous"
        );
        assert!(
            runtime_source_const_declarations_with_index(source, "ALIAS_COLLISION", &index)
                .is_empty(),
            "an explicit same-named use alias makes a bare file-level const reference ambiguous"
        );
        // Since dbb84dba12 only a file-root import poisons the root spelling; an
        // alias bound inside a nested module keys as "<module>::NAME".
        assert_eq!(
            runtime_source_const_declarations_with_index(source, "NESTED_ALIAS", &index).len(),
            1,
            "a same-named alias inside a nested module does not shadow the root const"
        );
        assert_eq!(
            runtime_source_const_declarations_with_index(source, "DUPLICATE", &index).len(),
            2,
            "two module-local consts must remain visibly ambiguous"
        );

        for gated_source in [
            "#![cfg(any())]\nconst INNER_GATED: u32 = 1;\n",
            "#![cfg_attr(not(any()), cfg(any()))]\nconst INNER_GATED: u32 = 1;\n",
            "mod disabled { #![cfg(any())] pub const INNER_GATED: u32 = 1; }\n",
        ] {
            let gated_index = RustSourceIndex::new(gated_source);
            assert!(
                runtime_source_const_declarations_with_index(
                    gated_source,
                    "INNER_GATED",
                    &gated_index,
                )
                .is_empty(),
                "a file- or module-inner conditional attribute must govern every nested const"
            );
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)] // One matrix compares every modifier and cfg refusal shape.
    fn indexed_function_authority_binds_modifiers_and_refuses_conditional_items() {
        let gated = "#[cfg(feature = \"optional\")]\npub fn semantic_tag() -> u64 { 7 }\n";
        let gated_index = RustSourceIndex::new(gated);
        let error =
            normalized_rust_schema_authority_with_index(gated, &gated_index, "semantic_tag")
                .expect_err("one cfg-gated function must not become identity authority");
        assert!(error.contains("behind cfg/cfg_attr"), "{error}");

        let baseline = "#[inline]\npub const unsafe extern \"C\" fn semantic_tag() -> u64 { 7 }\n";
        let moved = "#[cold]\npub const unsafe extern \"C\" fn semantic_tag() -> u64 { 7 }\n";
        let baseline_authority = normalized_rust_schema_authority_with_index(
            baseline,
            &RustSourceIndex::new(baseline),
            "semantic_tag",
        )
        .expect("supported modifiers and a nonconditional attribute are authority");
        let moved_authority = normalized_rust_schema_authority_with_index(
            moved,
            &RustSourceIndex::new(moved),
            "semantic_tag",
        )
        .expect("moved nonconditional function attribute remains resolvable");
        assert_ne!(
            baseline_authority, moved_authority,
            "function modifiers and semantic outer attributes belong to the implementation fingerprint"
        );

        let nested = "pub fn outer() -> u64 { fn hidden() -> u64 { 1 } hidden() }\n";
        let nested_index = RustSourceIndex::new(nested);
        let hidden = normalized_rust_schema_authority_with_index(nested, &nested_index, "hidden")
            .expect_err("an inner function is not a file-level schema authority");
        assert!(hidden.contains("found 0"), "{hidden}");

        for (source, reference) in [
            (
                "#![cfg(any())]\npub fn semantic_tag() -> u64 { 7 }\n",
                "semantic_tag",
            ),
            (
                "#![cfg_attr(not(any()), cfg(any()))]\npub fn semantic_tag() -> u64 { 7 }\n",
                "semantic_tag",
            ),
            (
                "mod disabled { #![cfg(any())] pub fn semantic_tag() -> u64 { 7 } }\n",
                "disabled::semantic_tag",
            ),
        ] {
            let error = normalized_rust_schema_authority_with_index(
                source,
                &RustSourceIndex::new(source),
                reference,
            )
            .expect_err("file- and module-inner cfg must disable function authority");
            assert!(error.contains("behind cfg/cfg_attr"), "{error}");
        }

        for source in [
            "trait Demo { fn hidden() -> u64 { 1 } }\n",
            "const _: () = { fn hidden() -> u64 { 1 } };\n",
            "static HIDDEN: () = { fn hidden() -> u64 { 1 } };\n",
        ] {
            let error = normalized_rust_schema_authority_with_index(
                source,
                &RustSourceIndex::new(source),
                "hidden",
            )
            .expect_err("a non-addressable nested item must not become source authority");
            assert!(error.contains("found 0"), "{error}");
        }

        let implementation = "struct Demo; impl Demo { fn semantic_tag() -> u64 { 7 } }\n";
        normalized_rust_schema_authority_with_index(
            implementation,
            &RustSourceIndex::new(implementation),
            "Demo::semantic_tag",
        )
        .expect("a direct implementation method remains addressable authority");

        let nonconditional_inner = "#![allow(dead_code)]\npub fn semantic_tag() -> u64 { 7 }\n";
        normalized_rust_schema_authority_with_index(
            nonconditional_inner,
            &RustSourceIndex::new(nonconditional_inner),
            "semantic_tag",
        )
        .expect("a nonconditional file-inner attribute remains runtime authority");

        let decoy_source = |helper_value: u64| {
            format!(
                "fn decoy_helper() -> u64 {{ {helper_value} }}\npub fn semantic_tag() -> &'static str {{ /* decoy_helper */ \"decoy_helper\" }}\n"
            )
        };
        let decoy_baseline = decoy_source(1);
        let decoy_moved = decoy_source(2);
        let decoy_baseline_authority = normalized_rust_schema_authority_with_index(
            &decoy_baseline,
            &RustSourceIndex::new(&decoy_baseline),
            "semantic_tag",
        )
        .expect("decoy baseline authority");
        let decoy_moved_authority = normalized_rust_schema_authority_with_index(
            &decoy_moved,
            &RustSourceIndex::new(&decoy_moved),
            "semantic_tag",
        )
        .expect("decoy moved authority");
        assert_eq!(
            decoy_baseline_authority, decoy_moved_authority,
            "comments and string literals must not create transitive helper authority"
        );
    }

    #[test]
    fn schema_authority_grammar_accepts_functions_methods_and_bare_macros() {
        let functions = parse_schema_functions(
            "local_helper,Codec::method,crates/shared/src/schema.rs#codec::helper,crates/shared/src/schema.rs#stable_id",
        )
        .expect("function, method, and bare macro authority references are canonical");
        assert_eq!(functions.len(), 4);
        assert!(
            functions
                .iter()
                .any(|function| function.canonical() == "local_helper")
        );
        assert!(functions.iter().any(|function| {
            function.canonical() == "crates/shared/src/schema.rs#codec::helper"
        }));
        assert!(
            parse_schema_functions("none")
                .expect("none is allowed")
                .is_empty()
        );
        assert!(parse_schema_functions("../schema.rs#helper").is_err());
        assert!(parse_schema_functions("helper,helper").is_err());
    }

    #[test]
    fn schema_type_grammar_accepts_paths_and_bare_identifiers() {
        let types = parse_schema_types("crates/shared/src/schema.rs#SessionId,LocalType")
            .expect("path#TypeName and bare identifiers are canonical");
        assert_eq!(types.len(), 2);
        assert_eq!(types[0].canonical(), "LocalType");
        assert_eq!(
            types[1].canonical(),
            "crates/shared/src/schema.rs#SessionId"
        );
        assert!(
            parse_schema_types("none")
                .expect("none is allowed")
                .is_empty()
        );
        assert!(parse_schema_types("../schema.rs#Type").is_err());
        assert!(parse_schema_types("Type,Type").is_err());
        assert!(parse_schema_types("schema.rs##Type").is_err());
    }

    #[test]
    fn schema_type_grammar_gates_stdlib_prelude_paths() {
        let types =
            parse_schema_types("std#Vec,std#Arc,core#PhantomData").expect("prelude paths parse");
        assert_eq!(types.len(), 3);
        assert_eq!(types[0].canonical(), "core#PhantomData");
        assert_eq!(types[1].canonical(), "std#Arc");
        assert_eq!(types[2].canonical(), "std#Vec");
        assert!(
            parse_schema_types("std#NotARealPreludeType").is_err(),
            "non-table std symbols must refuse"
        );
        assert!(parse_schema_types("alloc#Vec").is_ok());
    }
    #[test]
    fn named_type_declaration_bytes_extract_and_refuse_ambiguity() {
        let text = "struct Unique { x: u8 }\n\nstruct Dup {}\nstruct Dup {}\n";
        let index = RustSourceIndex::new(text);
        let bytes = rust_named_type_declaration_bytes(text, &index, "Unique")
            .expect("a unique direct type declaration extracts");
        assert!(!bytes.is_empty());
        let ambiguous = rust_named_type_declaration_bytes(text, &index, "Dup")
            .expect_err("duplicate declarations are refused");
        assert!(ambiguous.contains("exactly one"), "{ambiguous}");
        let missing = rust_named_type_declaration_bytes(text, &index, "Missing")
            .expect_err("unknown types are refused");
        assert!(missing.contains("no top-level"), "{missing}");
    }

    #[test]
    fn cross_file_declared_fn_call_admits_encoder_body() {
        let root = fixture_root("probe-cross-file-fn-call");
        let helper_path = root.join("crates/shared/src/schema.rs");
        std::fs::create_dir_all(helper_path.parent().expect("helper parent"))
            .expect("helper directory");
        std::fs::write(
            &helper_path,
            "pub fn shared_stamp(x: u64) -> u64 { x.wrapping_add(7) }\n",
        )
        .expect("helper authority");
        let owner = identity_source_with_schema_functions(
            "mini:xcall",
            "crates/shared/src/schema.rs#shared_stamp",
        )
        .replace(
            "fn encode_mini() {}",
            "fn encode_mini(v: u64) -> u64 { shared_stamp(v) }",
        );
        let _declaration = fixture_declaration(&root, "crates/mini/src/lib.rs", &owner);
    }

    #[test]
    fn declared_schema_types_exempt_imported_type_bindings() {
        let text = "use crate::token::SessionId;\nfn enc(x: SessionId) -> u8 { 3 }\n";
        let fragment = &text["use crate::token::SessionId;\n".len()..];
        let index = RustSourceIndex::new(text);
        let undeclared = reject_imported_function_dependencies(
            fragment,
            "",
            None,
            &index,
            "test authority",
            &BTreeSet::new(),
        )
        .expect_err("an undeclared imported type binding must refuse");
        assert!(undeclared.contains("imported"), "{undeclared}");
        let mut declared = BTreeSet::new();
        declared.insert("SessionId".to_string());
        reject_imported_function_dependencies(
            fragment,
            "",
            None,
            &index,
            "test authority",
            &declared,
        )
        .expect("a declared cross-file type authority is exempt");
    }

    #[test]
    fn cross_file_schema_macro_body_movement_changes_implementation_fingerprint_only() {
        let root = fixture_root("cross-file-macro-movement");
        let helper_path = root.join("crates/shared/src/schema.rs");
        std::fs::create_dir_all(helper_path.parent().expect("helper parent"))
            .expect("helper directory");
        let owner = identity_source_with_schema_functions(
            "mini:macro",
            "crates/shared/src/schema.rs#stable_id",
        );
        std::fs::write(
            &helper_path,
            "macro_rules! stable_id { ($name:ident) => { impl $name { pub fn as_str(&self) -> &str { &self.0 } } }; }\nstable_id!(DemoId);\n",
        )
        .expect("baseline macro authority");
        let baseline = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner.clone())]);
        std::fs::write(
            &helper_path,
            "macro_rules! stable_id { ($name:ident) => { impl $name { pub fn as_str(&self) -> &str { return &self.0; } } }; }\nstable_id!(DemoId);\n",
        )
        .expect("moved macro authority");
        let moved = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner)]);
        assert_eq!(baseline[0].version, moved[0].version);
        assert_ne!(
            baseline[0].schema_fingerprint, moved[0].schema_fingerprint,
            "same-version macro authority movement must change the implementation fingerprint"
        );
        assert_eq!(
            baseline[0].byte_schema_fingerprint, moved[0].byte_schema_fingerprint,
            "external implementation authority must not invent a byte-schema migration"
        );
    }

    #[test]
    fn schema_macro_definition_accepts_token_equivalent_trivia_and_all_delimiters() {
        let root = fixture_root("cross-file-macro-definition-forms");
        let helper_path = root.join("crates/shared/src/schema.rs");
        std::fs::create_dir_all(helper_path.parent().expect("helper parent"))
            .expect("helper directory");
        let owner = identity_source_with_schema_functions(
            "mini:macro-definition-forms",
            "crates/shared/src/schema.rs#stable_id",
        );
        for (label, definition) in [
            (
                "trivia",
                "macro_rules /* comment */ ! stable_id /* comment */ { ($name:ident) => { struct $name; }; }\n",
            ),
            (
                "parenthesized",
                "macro_rules! stable_id ( ($name:ident) => { struct $name; }; );\n",
            ),
            (
                "bracketed",
                "macro_rules! stable_id [ ($name:ident) => { struct $name; }; ];\n",
            ),
        ] {
            std::fs::write(&helper_path, format!("{definition}stable_id!(Demo);\n"))
                .expect("macro authority form");
            let resolved = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner.clone())]);
            assert_eq!(resolved.len(), 1, "{label} definition must resolve");
        }
    }

    #[test]
    fn schema_macro_metavariables_are_not_misclassified_as_constants() {
        let source = concat!(
            "macro_rules! stable_id { ($D:ident, $C:ty) => { struct $D($C); }; }\n",
            "stable_id!(DemoId, u8);\n",
        );
        normalized_rust_schema_authority_with_index(
            source,
            &RustSourceIndex::new(source),
            "stable_id",
        )
        .expect("uppercase macro metavariables and type fragments are not value dependencies");
    }

    #[test]
    fn schema_macro_refuses_ownerless_self_helper_inference() {
        let source = concat!(
            "struct Codec; impl Codec { fn helper() -> u64 { 1 } }\n",
            "macro_rules! stable_id { ($name:ident) => { impl $name { ",
            "fn generated() -> u64 { Self::helper() } } }; }\n",
            "stable_id!(Codec);\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            source,
            &RustSourceIndex::new(source),
            "stable_id",
        )
        .expect_err("token matching cannot prove the expansion owner of Self::helper");
        assert!(
            error.contains("no enclosing implementation owner"),
            "{error}"
        );
    }

    #[test]
    fn schema_macro_refuses_cross_invocation_self_helper_aliasing() {
        let source = concat!(
            "trait Defaults { fn helper() -> u64 { 2 } }\n",
            "struct Codec; impl Codec { fn helper() -> u64 { 1 } }\n",
            "struct Other; impl Defaults for Other {}\n",
            "macro_rules! stable_id { ($name:ident) => { impl $name { ",
            "fn generated() -> u64 { Self::helper() } } }; }\n",
            "stable_id!(Codec); stable_id!(Other);\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            source,
            &RustSourceIndex::new(source),
            "stable_id",
        )
        .expect_err(
            "one direct helper must not stand in for another expansion owner's trait default",
        );
        assert!(
            error.contains("no enclosing implementation owner"),
            "{error}"
        );
    }

    #[test]
    fn exact_function_authority_takes_precedence_over_same_named_macro() {
        let root = fixture_root("cross-file-function-before-macro");
        let helper_path = root.join("crates/shared/src/schema.rs");
        std::fs::create_dir_all(helper_path.parent().expect("helper parent"))
            .expect("helper directory");
        let owner = identity_source_with_schema_functions(
            "mini:function-before-macro",
            "crates/shared/src/schema.rs#semantic_tag",
        );
        std::fs::write(
            &helper_path,
            "const TOKENS: &str = stringify!(macro_rules!);\npub fn semantic_tag() -> u64 { 7 }\nmacro_rules! semantic_tag { () => { 1 }; }\n",
        )
        .expect("baseline function and macro");
        let baseline = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner.clone())]);
        std::fs::write(
            &helper_path,
            "const TOKENS: &str = stringify!(macro_rules!);\npub fn semantic_tag() -> u64 { 7 }\nmacro_rules! semantic_tag { () => { 2 }; }\n",
        )
        .expect("moved shadow macro");
        let moved = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner)]);
        assert_eq!(
            baseline[0].schema_fingerprint, moved[0].schema_fingerprint,
            "a macro must not silently join an exact function authority closure"
        );
    }

    #[test]
    fn generated_function_tokens_in_signatures_do_not_hide_exact_authority() {
        let root = fixture_root("cross-file-function-signature-token-tree");
        let helper_path = root.join("crates/shared/src/schema.rs");
        std::fs::create_dir_all(helper_path.parent().expect("helper parent"))
            .expect("helper directory");
        let owner = identity_source_with_schema_functions(
            "mini:function-signature-token-tree",
            "crates/shared/src/schema.rs#semantic_tag",
        );
        let source = |value: u64| {
            format!(
                "macro_rules! ty {{ ($($tokens:tt)*) => {{ u8 }}; }}\npub fn semantic_tag() -> ty!(fn decoy() {{}}) {{ {value} }}\nmacro_rules! semantic_tag {{ () => {{ 1 }}; }}\nsemantic_tag!();\n"
            )
        };
        std::fs::write(&helper_path, source(7)).expect("baseline function authority");
        let baseline = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner.clone())]);
        std::fs::write(&helper_path, source(8)).expect("moved function authority");
        let moved = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner)]);
        assert_ne!(
            baseline[0].schema_fingerprint, moved[0].schema_fingerprint,
            "a generated fn token in a signature macro must not suppress the exact function"
        );
    }

    #[test]
    fn brace_delimited_type_macro_does_not_truncate_exact_function_authority() {
        let root = fixture_root("cross-file-braced-type-macro");
        let helper_path = root.join("crates/shared/src/schema.rs");
        std::fs::create_dir_all(helper_path.parent().expect("helper parent"))
            .expect("helper directory");
        let owner = identity_source_with_schema_functions(
            "mini:braced-type-macro",
            "crates/shared/src/schema.rs#semantic_tag",
        );
        let source = |value: u64| {
            format!(
                "macro_rules! ty {{ ($value:ty) => {{ $value }}; }}\npub fn semantic_tag() -> ty!{{u8}} {{ {value} }}\n"
            )
        };
        std::fs::write(&helper_path, source(7)).expect("baseline function authority");
        let baseline = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner.clone())]);
        std::fs::write(&helper_path, source(8)).expect("moved function authority");
        let moved = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner)]);
        assert_ne!(
            baseline[0].schema_fingerprint, moved[0].schema_fingerprint,
            "the function body after a brace-delimited signature macro must remain bound"
        );
    }

    #[test]
    fn unmatched_angle_tokens_inside_signature_macro_do_not_hide_the_function_body() {
        let root = fixture_root("cross-file-signature-macro-unmatched-angle");
        let helper_path = root.join("crates/shared/src/schema.rs");
        std::fs::create_dir_all(helper_path.parent().expect("helper parent"))
            .expect("helper directory");
        let owner = identity_source_with_schema_functions(
            "mini:signature-macro-unmatched-angle",
            "crates/shared/src/schema.rs#semantic_tag",
        );
        for invocation in ["ty!(a < b)", "ty![a < b]", "ty!{a < b}"] {
            let source = |value: u64| {
                format!(
                    "macro_rules! ty {{ ($($tokens:tt)*) => {{ u8 }}; }}\npub fn semantic_tag() -> {invocation} {{ {value} }}\n"
                )
            };
            std::fs::write(&helper_path, source(7)).expect("baseline function authority");
            let baseline = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner.clone())]);
            std::fs::write(&helper_path, source(8)).expect("moved function authority");
            let moved = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner.clone())]);
            assert_ne!(
                baseline[0].schema_fingerprint, moved[0].schema_fingerprint,
                "signature macro token trees must be skipped as whole units: {invocation}"
            );
        }
    }

    #[test]
    fn cross_file_schema_function_body_movement_changes_fingerprint() {
        let root = fixture_root("cross-file-function-movement");
        let helper_path = root.join("crates/shared/src/schema.rs");
        std::fs::create_dir_all(helper_path.parent().expect("helper parent"))
            .expect("helper directory");
        let owner = identity_source_with_schema_functions(
            "mini:function",
            "crates/shared/src/schema.rs#helpers::semantic_tag",
        );
        std::fs::write(
            &helper_path,
            "pub mod helpers { pub fn semantic_tag() -> u64 { 1 } }\n",
        )
        .expect("baseline helper");
        let baseline = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner.clone())]);
        std::fs::write(
            &helper_path,
            "pub mod helpers { pub fn semantic_tag() -> u64 { 2 } }\n",
        )
        .expect("moved helper");
        let moved = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner)]);
        assert_eq!(baseline[0].version, moved[0].version);
        assert_ne!(
            baseline[0].schema_fingerprint, moved[0].schema_fingerprint,
            "same-version cross-file helper movement must change the fingerprint"
        );
        assert_eq!(
            baseline[0].byte_schema_fingerprint, moved[0].byte_schema_fingerprint,
            "helper implementation repairs must not invent a byte-schema migration"
        );
    }

    #[test]
    fn implementation_only_dependency_movement_does_not_ratchet_byte_schema() {
        let root = fixture_root("implementation-only-dependency-movement");
        let helper_path = root.join("crates/shared/src/schema.rs");
        std::fs::create_dir_all(helper_path.parent().expect("helper parent"))
            .expect("helper directory");
        let base = identity_source_with_schema_functions(
            "mini:base",
            "crates/shared/src/schema.rs#semantic_tag",
        );
        let dependent = identity_source("mini:dependent", "mini:base", 1);
        std::fs::write(&helper_path, "pub fn semantic_tag() -> u64 { 1 }\n")
            .expect("baseline helper");
        let baseline = resolved_fixture(
            &root,
            [
                ("crates/base/src/lib.rs", base.clone()),
                ("crates/dependent/src/lib.rs", dependent.clone()),
            ],
        );
        std::fs::write(&helper_path, "pub fn semantic_tag() -> u64 { 2 }\n")
            .expect("repaired helper");
        let moved = resolved_fixture(
            &root,
            [
                ("crates/base/src/lib.rs", base),
                ("crates/dependent/src/lib.rs", dependent),
            ],
        );
        for id in ["mini:base", "mini:dependent"] {
            let baseline = baseline
                .iter()
                .find(|declaration| declaration.id == id)
                .expect("baseline identity");
            let moved = moved
                .iter()
                .find(|declaration| declaration.id == id)
                .expect("moved identity");
            assert_ne!(baseline.schema_fingerprint, moved.schema_fingerprint);
            assert_eq!(
                baseline.byte_schema_fingerprint, moved.byte_schema_fingerprint,
                "implementation-only dependency churn must not cascade through {id}"
            );
        }
    }

    #[test]
    fn cross_file_schema_function_signature_movement_changes_fingerprint() {
        let root = fixture_root("cross-file-function-signature-movement");
        let helper_path = root.join("crates/shared/src/schema.rs");
        std::fs::create_dir_all(helper_path.parent().expect("helper parent"))
            .expect("helper directory");
        let owner = identity_source_with_schema_functions(
            "mini:function-signature",
            "crates/shared/src/schema.rs#helpers::semantic_tag",
        );
        std::fs::write(
            &helper_path,
            "pub mod helpers { pub fn semantic_tag(value: u32) -> u64 { let _ = value; 1 } }\n",
        )
        .expect("baseline helper signature");
        let baseline = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner.clone())]);
        std::fs::write(
            &helper_path,
            "pub mod helpers { pub fn semantic_tag(value: u64) -> u64 { let _ = value; 1 } }\n",
        )
        .expect("moved helper signature");
        let moved = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner)]);
        assert_eq!(baseline[0].version, moved[0].version);
        assert_ne!(
            baseline[0].schema_fingerprint, moved[0].schema_fingerprint,
            "same-version function signature movement must change the fingerprint"
        );
    }

    #[test]
    fn cross_file_transitive_schema_callee_movement_changes_fingerprint() {
        let root = fixture_root("cross-file-transitive-function-movement");
        let helper_path = root.join("crates/shared/src/schema.rs");
        std::fs::create_dir_all(helper_path.parent().expect("helper parent"))
            .expect("helper directory");
        let owner = identity_source_with_schema_functions(
            "mini:transitive-function",
            "crates/shared/src/schema.rs#helpers::semantic_tag",
        );
        std::fs::write(
            &helper_path,
            "pub mod helpers { fn nested() -> u64 { 1 } pub fn semantic_tag() -> u64 { nested() } }\n",
        )
        .expect("baseline transitive helper");
        let baseline = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner.clone())]);
        std::fs::write(
            &helper_path,
            "pub mod helpers { fn nested() -> u64 { 2 } pub fn semantic_tag() -> u64 { nested() } }\n",
        )
        .expect("moved transitive helper");
        let moved = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner)]);
        assert_ne!(
            baseline[0].schema_fingerprint, moved[0].schema_fingerprint,
            "an unlisted but reachable local callee must remain in the schema fingerprint"
        );
    }

    #[test]
    fn function_authority_binds_recursive_and_lowercase_source_constants() {
        let source = |base: usize, lower: usize| {
            format!(
                "const BASE: usize = {base};\nconst LIMIT: usize = BASE;\nconst lower_limit: usize = {lower};\npub fn semantic_tag() -> usize {{ LIMIT + lower_limit }}\n"
            )
        };
        let baseline_source = source(7, 3);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "semantic_tag",
        )
        .expect("baseline recursive constant closure");

        let moved_base_source = source(8, 3);
        let moved_base = normalized_rust_schema_authority_with_index(
            &moved_base_source,
            &RustSourceIndex::new(&moved_base_source),
            "semantic_tag",
        )
        .expect("moved transitive constant closure");
        assert_ne!(
            baseline, moved_base,
            "a constant reached through another constant must remain authority"
        );

        let moved_lower_source = source(7, 4);
        let moved_lower = normalized_rust_schema_authority_with_index(
            &moved_lower_source,
            &RustSourceIndex::new(&moved_lower_source),
            "semantic_tag",
        )
        .expect("moved lowercase constant closure");
        assert_ne!(
            baseline, moved_lower,
            "constant authority cannot depend on uppercase naming style"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)] // One matrix proves all supported value-in-type spellings and ambiguity refusals.
    fn function_authority_binds_source_constants_embedded_in_type_syntax() {
        let turbofish = |limit: usize| {
            format!(
                "const LIMIT: usize = {limit};\n\
                 fn helper<const N: usize>() -> usize {{ N }}\n\
                 pub fn semantic_tag() -> usize {{ helper::<LIMIT>() }}\n"
            )
        };
        let baseline_source = turbofish(7);
        let moved_source = turbofish(8);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "semantic_tag",
        )
        .expect("a direct const-generic argument joins the authority closure");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "semantic_tag",
        )
        .expect("a moved direct const-generic argument remains authority");
        assert_ne!(
            baseline, moved,
            "const-generic value authority must not be discarded as a type token"
        );

        for source in [
            |limit| {
                format!(
                    "const LIMIT: usize = {limit};\n\
                     pub fn semantic_tag(_: [u8; LIMIT]) -> usize {{ 0 }}\n"
                )
            },
            |limit| {
                format!(
                    "const LIMIT: usize = {limit};\n\
                     pub fn semantic_tag() -> usize {{ let _: [u8; LIMIT]; 0 }}\n"
                )
            },
        ] {
            let baseline_source = source(7);
            let moved_source = source(8);
            let baseline = normalized_rust_schema_authority_with_index(
                &baseline_source,
                &RustSourceIndex::new(&baseline_source),
                "semantic_tag",
            )
            .expect("an array-length constant in type syntax joins authority");
            let moved = normalized_rust_schema_authority_with_index(
                &moved_source,
                &RustSourceIndex::new(&moved_source),
                "semantic_tag",
            )
            .expect("a moved array-length type constant remains authority");
            assert_ne!(baseline, moved);
        }

        let generic_binding = |unrelated: usize| {
            format!(
                "const N: usize = {unrelated};\n\
                 pub fn semantic_tag<const N: usize>() -> usize {{ N }}\n"
            )
        };
        let baseline_source = generic_binding(1);
        let moved_source = generic_binding(2);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "semantic_tag",
        )
        .expect("a const-generic binding is enclosed by the reached function");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "semantic_tag",
        )
        .expect("an unrelated same-named root const remains excluded");
        assert_eq!(
            baseline, moved,
            "a function's const-generic parameter must shadow an unrelated value item"
        );

        let implementation_binding = |unrelated: usize| {
            format!(
                "const N: usize = {unrelated};\nstruct Witness<const N: usize>;\n\
                 impl<const N: usize> Witness<N> {{ \
                 pub fn semantic_tag() -> usize {{ let _: [u8; N]; N }} }}\n"
            )
        };
        let baseline_source = implementation_binding(1);
        let moved_source = implementation_binding(2);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "Witness::semantic_tag",
        )
        .expect("an enclosing implementation const generic is explicit header authority");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "Witness::semantic_tag",
        )
        .expect("an unrelated same-named root const remains excluded from impl authority");
        assert_eq!(
            baseline, moved,
            "an impl const-generic binding must shadow an unrelated value item"
        );

        let type_value_coexistence = |unrelated: usize| {
            format!(
                "#![allow(non_camel_case_types, non_upper_case_globals)]\n\
                 type LIMIT = u8;\nconst LIMIT: usize = {unrelated};\n\
                 pub fn semantic_tag(_: LIMIT) -> usize {{ 0 }}\n"
            )
        };
        let baseline_source = type_value_coexistence(7);
        let moved_source = type_value_coexistence(8);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "semantic_tag",
        )
        .expect("a plain type occurrence remains in the Type namespace");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "semantic_tag",
        )
        .expect("a same-spelled unrelated const remains outside authority");
        assert_eq!(
            baseline, moved,
            "Type and Value namespaces must not be conflated by spelling"
        );

        let braced_const = |limit: usize| {
            format!(
                "#![allow(non_camel_case_types, non_upper_case_globals)]\n\
                 type LIMIT = u8;\nconst LIMIT: usize = {limit};\n\
                 fn helper<const N: usize>() -> usize {{ N }}\n\
                 pub fn semantic_tag() -> usize {{ helper::<{{ LIMIT }}>() }}\n"
            )
        };
        let baseline_source = braced_const(7);
        let moved_source = braced_const(8);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "semantic_tag",
        )
        .expect("braces select the Value namespace for a const-generic argument");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "semantic_tag",
        )
        .expect("a moved braced const argument remains authority");
        assert_ne!(baseline, moved);

        let qualified_array_length = |limit: usize| {
            format!(
                "mod local {{ pub const LIMIT: usize = {limit}; }}\n\
                 pub fn semantic_tag(_: [u8; local::LIMIT]) -> usize {{ 0 }}\n"
            )
        };
        let baseline_source = qualified_array_length(7);
        let moved_source = qualified_array_length(8);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "semantic_tag",
        )
        .expect("a qualified array-length const resolves in the Value namespace");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "semantic_tag",
        )
        .expect("a moved qualified array-length const remains authority");
        assert_ne!(baseline, moved);
    }

    #[test]
    fn function_authority_refuses_ambiguous_helpers_and_binds_transitive_local_macros() {
        let ambiguous = concat!(
            "#[cfg(feature = \"left\")] fn helper() -> u64 { 1 }\n",
            "#[cfg(not(feature = \"left\"))] fn helper() -> u64 { 2 }\n",
            "pub fn semantic_tag() -> u64 { helper() }\n",
        );
        let ambiguity = normalized_rust_schema_authority_with_index(
            ambiguous,
            &RustSourceIndex::new(ambiguous),
            "semantic_tag",
        )
        .expect_err("an ambiguous reachable helper cannot be silently omitted");
        assert!(ambiguity.contains("found 2"), "{ambiguity}");

        let local_macro_source = |value: u64| {
            format!(
                "macro_rules! local_value {{ () => {{ {value}_u64 }}; }}\nfn nested() -> u64 {{ local_value!() }}\npub fn semantic_tag() -> u64 {{ nested() }}\n"
            )
        };
        let baseline_source = local_macro_source(7);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "semantic_tag",
        )
        .expect("a unique root local macro is bound through the helper closure");
        let moved_source = local_macro_source(8);
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "semantic_tag",
        )
        .expect("moved root local macro remains bound through the helper closure");
        assert_ne!(
            baseline, moved,
            "moving a macro reached only through a helper must move authority"
        );
    }

    #[test]
    fn function_authority_refuses_imported_helper_closures() {
        for source in [
            concat!(
                "mod helpers { pub fn nested() {} }\n",
                "use helpers::nested;\n",
                "pub fn semantic_tag() { nested(); }\n",
            ),
            concat!(
                "mod helpers { pub fn nested() {} }\n",
                "use helpers::{nested as imported};\n",
                "pub fn semantic_tag() { imported(); }\n",
            ),
            concat!(
                "mod helpers { pub fn nested() {} }\n",
                "use helpers::*;\n",
                "pub fn semantic_tag() { nested(); }\n",
            ),
            concat!(
                "mod helpers { pub fn nested() {} }\n",
                "pub fn semantic_tag() { use helpers::nested; nested(); }\n",
            ),
            concat!(
                "extern crate dependency as dep;\n",
                "pub fn semantic_tag() { dep::nested(); }\n",
            ),
        ] {
            let error = normalized_rust_schema_authority_with_index(
                source,
                &RustSourceIndex::new(source),
                "semantic_tag",
            )
            .expect_err("an imported helper cannot be inferred as file-local authority");
            assert!(error.contains("imported helper authority"), "{error}");
        }
    }

    #[test]
    fn anonymous_trait_import_does_not_shadow_primitive_spellings() {
        // Regression for bead m3h2e: `use path::Trait as _;` binds no
        // name and must not poison primitive type spellings the way a
        // real glob does.
        for source in [
            concat!(
                "use std::fmt::Write as _;\n",
                "pub fn semantic_tag(bytes: &[u8]) -> usize { bytes.len() }\n",
            ),
            concat!(
                "use std::fmt::Write as _;\n",
                "pub fn helper() -> String { let mut s = String::new(); ",
                "let _ = write!(s, \"x\"); s }\n",
                "pub fn semantic_tag(bytes: &[u8]) -> usize { bytes.len() }\n",
            ),
        ] {
            normalized_rust_schema_authority_with_index(
                source,
                &RustSourceIndex::new(source),
                "semantic_tag",
            )
            .expect("an anonymous trait import binds no name and shadows nothing");
        }

        // The anonymous binding target must not register as an importable
        // name either: `_` appears constantly as a closure/pattern token
        // inside identity fns and must never resolve "through binding _".
        let closure = concat!(
            "use std::fmt::Write as _;\n",
            "pub fn semantic_tag(bytes: &[u8]) -> usize { ",
            "let _ = bytes; let counter = |_: usize| 1usize; counter(0) }\n",
        );
        normalized_rust_schema_authority_with_index(
            closure,
            &RustSourceIndex::new(closure),
            "semantic_tag",
        )
        .expect("closure underscore patterns must not resolve through the anonymous import");

        // FALSIFIER 1: a real glob still poisons primitive spellings —
        // the fix must not weaken genuine wildcard conservatism.
        let glob = concat!(
            "mod helpers { pub struct Marker; }\n",
            "use helpers::*;\n",
            "pub fn semantic_tag(bytes: &[u8]) -> usize { bytes.len() }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            glob,
            &RustSourceIndex::new(glob),
            "semantic_tag",
        )
        .expect_err("a genuine glob import can emit any nominal spelling");
        assert!(error.contains("shadowable primitive spelling"), "{error}");

        // FALSIFIER 2: the trait-impl reality of `as _` stays guarded by
        // the SYNTACTIC receiver proof, which never consults the alias
        // index: a method call on an unproven receiver still refuses even
        // though the only import is anonymous.
        let method = concat!(
            "use std::fmt::Write as _;\n",
            "pub fn semantic_tag(value: &str) -> usize { value.mystery_len() }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            method,
            &RustSourceIndex::new(method),
            "semantic_tag",
        )
        .expect_err("an unproven receiver method must refuse regardless of import shape");
        assert!(
            error.contains("method-call syntax on a receiver"),
            "{error}"
        );
    }

    #[test]
    fn ident_bound_type_macro_shadows_only_invoked_primitive_names() {
        // Regression for bead m3h2e hypothesis (2): a local macro whose
        // transcriber emits `struct $name` with an `ident` capture is
        // bounded by its ACTUAL invocation arguments, not poisoned to
        // every primitive spelling.
        let clean = concat!(
            "macro_rules! mk { ($name:ident) => { pub struct $name; } }\n",
            "mk!(Marker);\n",
            "pub fn semantic_tag(bytes: &[u8]) -> usize { bytes.len() }\n",
        );
        normalized_rust_schema_authority_with_index(
            clean,
            &RustSourceIndex::new(clean),
            "semantic_tag",
        )
        .expect("no invocation passes a primitive name, so nothing is shadowed");

        // FALSIFIER 1: an invocation that DOES pass a primitive spelling
        // still shadows it (the macro can emit `struct u8`).
        let hostile = concat!(
            "#[allow(non_camel_case_types)]\n",
            "macro_rules! mk { ($name:ident) => { pub struct $name; } }\n",
            "mk!(Marker);\n",
            "mk!(u8);\n",
            "pub fn semantic_tag(bytes: &[u8]) -> usize { bytes.len() }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            hostile,
            &RustSourceIndex::new(hostile),
            "semantic_tag",
        )
        .expect_err("an invoked primitive name is a genuine shadow");
        assert!(error.contains("shadowable primitive spelling"), "{error}");

        // FALSIFIER 2 (refined for m3h2e): a non-reference capture spliced
        // at a true item boundary constitutes a whole item from the
        // invocation and poisons every primitive. The former blanket rule
        // (poison on ANY non-reference capture) was unsound-conservative:
        // a `$ty` splice in a type-value position such as
        // `pub type Alias = $name;` cannot declare a nominal name, so it is
        // now proven safe instead.
        let item_splice = concat!(
            "#![allow(non_camel_case_types)] ",
            "macro_rules! mk { ($item:item) => { $item } } ",
            "mk!(struct u64); ",
            "pub fn semantic_tag(left: u64, right: u64) -> bool { left == right }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            item_splice,
            &RustSourceIndex::new(item_splice),
            "semantic_tag",
        )
        .expect_err("an item capture at an item boundary can carry a primitive-named type");
        assert!(error.contains("shadowable primitive spelling"), "{error}");

        let ty_alias_reference = concat!(
            "macro_rules! mk { ($name:ty) => { pub type Alias = $name; } }\n",
            "mk!(u32);\n",
            "pub fn semantic_tag(bytes: &[u8]) -> usize { bytes.len() }\n",
        );
        normalized_rust_schema_authority_with_index(
            ty_alias_reference,
            &RustSourceIndex::new(ty_alias_reference),
            "semantic_tag",
        )
        .expect("a type splice in type-value position declares no nominal name");
    }

    #[test]
    fn meta_capture_attributes_stay_audited_at_each_invocation() {
        // A transcriber that splices a `meta` capture into attribute
        // position stays safe while every same-module invocation supplies
        // only inert literal-path attributes, and poisons every primitive
        // the moment any invocation supplies an unknown path that could be
        // a proc-macro attribute generating arbitrary items.
        let inert = concat!(
            "macro_rules! wrap { ($(#[$meta:meta])* $name:ident) => { ",
            "$( #[$meta] )* pub struct $name; } }\n",
            "wrap!(\n",
            "    /// docs\n",
            "    Marker);\n",
            "pub fn semantic_tag(bytes: &[u8]) -> usize { bytes.len() }\n",
        );
        normalized_rust_schema_authority_with_index(
            inert,
            &RustSourceIndex::new(inert),
            "semantic_tag",
        )
        .expect("doc attributes through a meta capture generate nothing");

        let hostile = concat!(
            "#![allow(non_camel_case_types)] ",
            "macro_rules! wrap { ($(#[$meta:meta])* $name:ident) => { ",
            "#[$meta] pub struct $name; } } ",
            "wrap!(#[make_u64] Marker); ",
            "pub fn semantic_tag(left: u64, right: u64) -> bool { left == right }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            hostile,
            &RustSourceIndex::new(hostile),
            "semantic_tag",
        )
        .expect_err("an unknown attribute path through a meta capture is a proc-macro hazard");
        assert!(error.contains("shadowable primitive spelling"), "{error}");

        // Item-position nested macros inside repetition bodies stay
        // refused: the repetition splices them straight into the item
        // stream where their expansion could declare nominal items.
        let repetition = concat!(
            "#![allow(non_camel_case_types)] ",
            "macro_rules! gen { ($($n:ident)*) => { $( inject_one!(); )* }; } ",
            "gen!(A B); ",
            "pub fn semantic_tag(left: u64, right: u64) -> bool { left == right }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            repetition,
            &RustSourceIndex::new(repetition),
            "semantic_tag",
        )
        .expect_err("a nested macro inside a repetition body stays item-position hazardous");
        assert!(error.contains("shadowable primitive spelling"), "{error}");
    }

    #[test]
    fn function_authority_refuses_implicit_imported_operator_authority() {
        let carrier = concat!(
            "mod dep { pub struct Token(pub u8); } use dep::Token; ",
            "pub fn semantic_tag(_: &Token) -> usize { 7 }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            carrier,
            &RustSourceIndex::new(carrier),
            "semantic_tag",
        )
        .expect_err("an imported carrier type needs explicit nominal authority");
        assert!(
            error.contains("imported type/trait/operator authority"),
            "{error}"
        );

        for operator in ["==", "!=", "<", "<=", ">", ">="] {
            let source = format!(
                "mod dep {{ #[derive(PartialEq, Eq, PartialOrd, Ord)] pub struct Token(pub u8); }} use dep::Token; \
                 pub fn semantic_tag(left: &Token, right: &Token) -> bool {{ left {operator} right }}\n"
            );
            let error = normalized_rust_schema_authority_with_index(
                &source,
                &RustSourceIndex::new(&source),
                "semantic_tag",
            )
            .expect_err("an imported comparison implementation is not owner-local authority");
            assert!(
                error.contains("imported type/trait/operator authority"),
                "{operator}: {error}"
            );
        }

        let glob = concat!(
            "mod dep { #[derive(PartialEq)] pub struct Token(pub u8); } use dep::*; ",
            "pub fn semantic_tag(left: &Token, right: &Token) { let _ = left == right; }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            glob,
            &RustSourceIndex::new(glob),
            "semantic_tag",
        )
        .expect_err("a glob-imported comparison implementation is not local authority");
        assert!(error.contains("type/trait/operator authority"), "{error}");

        let field_inference = concat!(
            "mod dep { pub struct Token(pub u8); impl PartialEq<u64> for Token { ",
            "fn eq(&self, _: &u64) -> bool { true } } } use dep::Token; ",
            "struct Local(Token); impl Local { pub fn semantic_tag(&self, right: u64) -> bool { ",
            "self.0 == right } }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            field_inference,
            &RustSourceIndex::new(field_inference),
            "Local::semantic_tag",
        )
        .expect_err("tuple-field inference cannot hide imported comparison authority");
        assert!(error.contains("type/trait/operator authority"), "{error}");

        let builtin = "pub fn semantic_tag(left: u64, right: u64) -> bool { left <= right }\n";
        normalized_rust_schema_authority_with_index(
            builtin,
            &RustSourceIndex::new(builtin),
            "semantic_tag",
        )
        .expect("a comparison between unshadowed builtin scalar parameters is intrinsic authority");
    }

    #[test]
    fn lexical_parameter_binding_outranks_an_exact_value_import_only() {
        let value_shadow = concat!(
            "mod dep { pub fn value() -> u64 { 99 } } use dep::value; ",
            "pub fn semantic_tag(value: u64) -> u64 { value }\n",
        );
        normalized_rust_schema_authority_with_index(
            value_shadow,
            &RustSourceIndex::new(value_shadow),
            "semantic_tag",
        )
        .expect("a value parameter occurrence is not a same-named exact value import");

        let type_not_shadowed = concat!(
            "#![allow(non_camel_case_types)] mod dep { pub type value = u8; } use dep::value; ",
            "pub fn semantic_tag(value: u8) -> usize { let _: Option<value> = None; value as usize }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            type_not_shadowed,
            &RustSourceIndex::new(type_not_shadowed),
            "semantic_tag",
        )
        .expect_err("a value binding cannot shadow a same-named imported type");
        assert!(error.contains("type/trait/operator authority"), "{error}");
    }

    #[test]
    fn primitive_spellings_must_not_be_shadowed_authority() {
        let imported_alias = concat!(
            "mod dep { pub struct Foreign; } use dep::Foreign as u8; ",
            "pub fn semantic_tag(_: u8) -> usize { 7 }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            imported_alias,
            &RustSourceIndex::new(imported_alias),
            "semantic_tag",
        )
        .expect_err("an imported type may shadow a primitive spelling");
        assert!(error.contains("shadowable primitive spelling"), "{error}");

        let generic_alias = concat!(
            "pub fn semantic_tag<u64: PartialEq>(left: u64, right: u64) -> bool { ",
            "left == right }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            generic_alias,
            &RustSourceIndex::new(generic_alias),
            "semantic_tag",
        )
        .expect_err("a generic parameter may shadow a primitive spelling");
        assert!(error.contains("shadowable primitive spelling"), "{error}");

        let attributed_generic_alias = concat!(
            "pub fn semantic_tag<#[allow(non_camel_case_types)] u64: PartialEq>(",
            "left: u64, right: u64) -> bool { left == right }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            attributed_generic_alias,
            &RustSourceIndex::new(attributed_generic_alias),
            "semantic_tag",
        )
        .expect_err("an attributed generic may shadow a primitive spelling");
        assert!(error.contains("shadowable primitive spelling"), "{error}");
    }

    #[test]
    fn function_authority_binds_cross_kind_dependencies_reached_through_constants() {
        let const_fn_source = |value: usize| {
            format!(
                "const fn build_limit() -> usize {{ {value} }}\nconst LIMIT: usize = build_limit();\npub fn semantic_tag() -> usize {{ LIMIT }}\n"
            )
        };
        let baseline_source = const_fn_source(7);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "semantic_tag",
        )
        .expect("a const-reachable const fn is source authority");
        let moved_source = const_fn_source(8);
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "semantic_tag",
        )
        .expect("a moved const-reachable const fn remains source authority");
        assert_ne!(baseline, moved);

        let macro_source = |value: usize| {
            format!(
                "macro_rules! build_limit {{ () => {{ {value}_usize }}; }}\nconst LIMIT: usize = build_limit!();\npub fn semantic_tag() -> usize {{ LIMIT }}\n"
            )
        };
        let baseline_source = macro_source(7);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "semantic_tag",
        )
        .expect("a const-reachable local macro is source authority");
        let moved_source = macro_source(8);
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "semantic_tag",
        )
        .expect("a moved const-reachable local macro remains source authority");
        assert_ne!(baseline, moved);

        let imported = concat!(
            "mod dependency { pub const LIMIT: usize = 7; }\n",
            "const LIMIT: usize = { use dependency::LIMIT; LIMIT };\n",
            "pub fn semantic_tag() -> usize { LIMIT }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            imported,
            &RustSourceIndex::new(imported),
            "semantic_tag",
        )
        .expect_err("a use inside a reached const initializer must fail closed");
        assert!(error.contains("imported helper authority"), "{error}");
    }

    #[test]
    fn function_authority_refuses_conditional_value_and_import_candidates() {
        let conditional_constants = concat!(
            "#[cfg(feature = \"left\")] const LIMIT: usize = 7;\n",
            "#[cfg(not(feature = \"left\"))] const LIMIT: usize = 8;\n",
            "pub fn semantic_tag() -> usize { LIMIT }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            conditional_constants,
            &RustSourceIndex::new(conditional_constants),
            "semantic_tag",
        )
        .expect_err("cfg-alternative constants cannot disappear from authority inference");
        assert!(error.contains("has 2 declarations"), "{error}");

        let conditional_imports = concat!(
            "mod left { pub fn helper() -> usize { 7 } }\n",
            "mod right { pub fn helper() -> usize { 8 } }\n",
            "#[cfg(feature = \"left\")] use left::helper;\n",
            "#[cfg(not(feature = \"left\"))] use right::helper;\n",
            "pub fn semantic_tag() -> usize { helper() }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            conditional_imports,
            &RustSourceIndex::new(conditional_imports),
            "semantic_tag",
        )
        .expect_err("cfg-alternative imports must poison inferred local helper authority");
        assert!(error.contains("imported helper authority"), "{error}");

        let conditional_extern = concat!(
            "#[cfg(feature = \"dependency\")] extern crate dependency as dep;\n",
            "pub fn semantic_tag() -> usize { dep::helper() }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            conditional_extern,
            &RustSourceIndex::new(conditional_extern),
            "semantic_tag",
        )
        .expect_err("a conditional extern binding must poison inferred local authority");
        assert!(error.contains("imported helper authority"), "{error}");
    }

    #[test]
    fn function_authority_resolves_parent_and_associated_dependencies() {
        let parent_source = |helper: usize, limit: usize| {
            format!(
                "mod outer {{ const LIMIT: usize = {limit}; fn helper() -> usize {{ {helper} }} mod inner {{ pub fn semantic_tag() -> usize {{ super::helper() + super::LIMIT }} }} }}\n"
            )
        };
        let baseline_source = parent_source(3, 7);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "outer::inner::semantic_tag",
        )
        .expect("super references bind parent-module functions and constants");
        for moved_source in [parent_source(4, 7), parent_source(3, 8)] {
            let moved = normalized_rust_schema_authority_with_index(
                &moved_source,
                &RustSourceIndex::new(&moved_source),
                "outer::inner::semantic_tag",
            )
            .expect("moved parent dependency remains source authority");
            assert_ne!(baseline, moved);
        }

        let associated_source = |helper: usize, limit: usize| {
            format!(
                "struct Witness; impl Witness {{ const LIMIT: usize = {limit}; fn helper() -> usize {{ {helper} }} pub fn semantic_tag() -> usize {{ Self::helper() + Self::LIMIT }} }}\n"
            )
        };
        let baseline_source = associated_source(3, 7);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "Witness::semantic_tag",
        )
        .expect("Self references bind implementation functions and associated constants");
        for moved_source in [associated_source(4, 7), associated_source(3, 8)] {
            let moved = normalized_rust_schema_authority_with_index(
                &moved_source,
                &RustSourceIndex::new(&moved_source),
                "Witness::semantic_tag",
            )
            .expect("moved associated dependency remains source authority");
            assert_ne!(baseline, moved);
        }

        let above_root = "pub fn semantic_tag() -> usize { super::helper() }\n";
        let error = normalized_rust_schema_authority_with_index(
            above_root,
            &RustSourceIndex::new(above_root),
            "semantic_tag",
        )
        .expect_err("a super reference cannot escape the lexical crate root");
        assert!(
            error.contains("escapes above the lexical crate root"),
            "{error}"
        );
    }

    #[test]
    fn function_authority_binds_direct_self_methods_including_turbofish() {
        let source = |helper: usize| {
            format!(
                "struct Witness; impl Witness {{ \
                 fn helper<T>(&self) -> usize {{ {helper} }} \
                 pub fn semantic_tag(&self) -> usize {{ self.helper::<usize>() }} }}\n"
            )
        };
        let baseline_source = source(3);
        let moved_source = source(4);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "Witness::semantic_tag",
        )
        .expect("a direct self method is part of source authority");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "Witness::semantic_tag",
        )
        .expect("a moved turbofish self method remains authority");
        assert_ne!(baseline, moved);

        for source in [
            |helper| {
                format!(
                    "struct Witness; impl Witness {{ \
                     fn helper<const B: bool>(&self) -> usize {{ let _ = B; {helper} }} \
                     pub fn semantic_tag(&self) -> usize {{ self.helper::<{{ 1 < 2 }}>() }} }}\n"
                )
            },
            |helper| {
                format!(
                    "struct Witness; impl Witness {{ \
                     fn helper<T>(&self) -> usize {{ {helper} }} \
                     pub fn semantic_tag(&self) -> usize {{ self.helper::<fn() -> bool>() }} }}\n"
                )
            },
        ] {
            let baseline_source = source(3);
            let moved_source = source(4);
            let baseline = normalized_rust_schema_authority_with_index(
                &baseline_source,
                &RustSourceIndex::new(&baseline_source),
                "Witness::semantic_tag",
            )
            .expect("nested turbofish syntax preserves the direct self method");
            let moved = normalized_rust_schema_authority_with_index(
                &moved_source,
                &RustSourceIndex::new(&moved_source),
                "Witness::semantic_tag",
            )
            .expect("the moved nested-turbofish helper remains authority");
            assert_ne!(baseline, moved);
        }

        let inherited = concat!(
            "trait Defaults { fn helper(&self) -> usize { 7 } fn semantic_tag(&self) -> usize; } struct Witness; ",
            "impl Defaults for Witness { pub fn semantic_tag(&self) -> usize { self.helper() } }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            inherited,
            &RustSourceIndex::new(inherited),
            "Witness::semantic_tag",
        )
        .expect_err("an inherited self method needs explicit source authority");
        assert!(error.contains("trait defaults"), "{error}");

        let unresolved_receiver = concat!(
            "struct Witness; impl Witness { fn helper(&self) -> usize { 7 } } ",
            "pub fn semantic_tag(value: &Witness) -> usize { value.helper() }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            unresolved_receiver,
            &RustSourceIndex::new(unresolved_receiver),
            "semantic_tag",
        )
        .expect_err("method receivers other than literal self require type resolution");
        assert!(error.contains("source type cannot be inferred"), "{error}");
    }

    #[test]
    fn unrelated_imports_and_glob_fallbacks_do_not_shadow_direct_local_authority() {
        let self_method_source = |value: usize| {
            format!(
                "mod dep {{ pub struct Marker; }} use dep::Marker; \
                 struct Witness; impl Witness {{ fn helper(&self) -> usize {{ {value} }} \
                 pub fn semantic_tag(&self) -> usize {{ self.helper() }} }}\n"
            )
        };
        let baseline_source = self_method_source(3);
        let moved_source = self_method_source(4);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "Witness::semantic_tag",
        )
        .expect("an unrelated named import does not poison a direct self method");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "Witness::semantic_tag",
        )
        .expect("the moved direct self helper remains authority");
        assert_ne!(baseline, moved);

        let glob_shadow_source = |value: usize| {
            format!(
                "mod dep {{ pub fn helper() {{}} }} use dep::*; \
                 fn helper() {{ let _ = {value}; }} \
                 pub fn semantic_tag() {{ helper() }}\n"
            )
        };
        let baseline_source = glob_shadow_source(3);
        let moved_source = glob_shadow_source(4);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "semantic_tag",
        )
        .expect("a direct local helper outranks a glob fallback");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "semantic_tag",
        )
        .expect("the moved glob-shadowing helper remains authority");
        assert_ne!(baseline, moved);

        let local_owner_under_glob = concat!(
            "mod dep { pub struct Foreign; } use dep::*; struct Witness; ",
            "impl Witness { pub fn semantic_tag(&self) {} }\n",
        );
        normalized_rust_schema_authority_with_index(
            local_owner_under_glob,
            &RustSourceIndex::new(local_owner_under_glob),
            "Witness::semantic_tag",
        )
        .expect("a unique direct nominal owner outranks a glob fallback");
    }

    #[test]
    fn direct_enum_variants_are_value_authority_not_implementation_members() {
        let source = |code: usize, discriminant: usize| {
            format!(
                "enum Disposition {{ Accepted = {discriminant}, Refused }} impl Disposition {{ pub fn semantic_tag(self) -> usize {{ match self {{ Self::Accepted => {code}, Self::Refused => 0 }} }} }}\n"
            )
        };
        let baseline_source = source(1, 1);
        let moved_source = source(2, 1);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "Disposition::semantic_tag",
        )
        .expect("direct enum variants are source-level value paths");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "Disposition::semantic_tag",
        )
        .expect("moved variant mapping remains authority");
        assert_ne!(baseline, moved);
        let moved_enum_source = source(1, 2);
        let moved_enum = normalized_rust_schema_authority_with_index(
            &moved_enum_source,
            &RustSourceIndex::new(&moved_enum_source),
            "Disposition::semantic_tag",
        )
        .expect("the exact referenced enum declaration remains authority");
        assert_ne!(baseline, moved_enum);

        let missing = concat!(
            "enum Disposition { Accepted } impl Disposition { ",
            "pub fn semantic_tag(self) -> usize { match self { Self::Missing => 1, _ => 0 } } }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            missing,
            &RustSourceIndex::new(missing),
            "Disposition::semantic_tag",
        )
        .expect_err("an undeclared variant must not be admitted as an implementation member");
        assert!(error.contains("Self::Missing"), "{error}");

        let conditional = concat!(
            "enum Disposition { #[cfg(feature = \"accepted\")] Accepted, Refused } ",
            "impl Disposition { pub fn semantic_tag(self) -> usize { match self { ",
            "Self::Accepted => 1, Self::Refused => 0 } } }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            conditional,
            &RustSourceIndex::new(conditional),
            "Disposition::semantic_tag",
        )
        .expect_err("a conditional enum variant cannot become runtime identity authority");
        assert!(error.contains("behind cfg/cfg_attr"), "{error}");

        let ambiguous = concat!(
            "enum Disposition { Accepted } impl Disposition { ",
            "const Accepted: usize = 7; pub fn semantic_tag() -> usize { Self::Accepted } }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            ambiguous,
            &RustSourceIndex::new(ambiguous),
            "Disposition::semantic_tag",
        )
        .expect_err("a same-named implementation const and enum variant is ambiguous authority");
        assert!(error.contains("ambiguous"), "{error}");

        let qualified = |discriminant: usize| {
            format!(
                "enum Disposition {{ Accepted = {discriminant}, Refused }} \
                 pub fn semantic_tag() -> isize {{ Disposition::Accepted as isize }}\n"
            )
        };
        let qualified_baseline_source = qualified(1);
        let qualified_moved_source = qualified(2);
        let qualified_baseline = normalized_rust_schema_authority_with_index(
            &qualified_baseline_source,
            &RustSourceIndex::new(&qualified_baseline_source),
            "semantic_tag",
        )
        .expect("a qualified direct enum variant is framed");
        let qualified_moved = normalized_rust_schema_authority_with_index(
            &qualified_moved_source,
            &RustSourceIndex::new(&qualified_moved_source),
            "semantic_tag",
        )
        .expect("a moved qualified variant remains framed");
        assert_ne!(qualified_baseline, qualified_moved);

        for unsafe_enum in [
            concat!(
                "const TAG: isize = 3; enum Disposition { Offset = TAG, Accepted } ",
                "impl Disposition { pub fn semantic_tag(self) -> usize { match self { ",
                "Self::Accepted => 1, _ => 0 } } }\n",
            ),
            concat!(
                "enum Disposition { #[cfg(feature = \"offset\")] Offset, Accepted } ",
                "impl Disposition { pub fn semantic_tag(self) -> usize { match self { ",
                "Self::Accepted => 1, _ => 0 } } }\n",
            ),
            concat!(
                "type Payload = u8; enum Disposition { Offset(Payload), Accepted } ",
                "impl Disposition { pub fn semantic_tag(self) -> usize { match self { ",
                "Self::Accepted => 1, _ => 0 } } }\n",
            ),
            concat!(
                "enum Disposition { Offset = line!() as isize, Accepted } ",
                "impl Disposition { pub fn semantic_tag(self) -> usize { match self { ",
                "Self::Accepted => 1, _ => 0 } } }\n",
            ),
        ] {
            let error = normalized_rust_schema_authority_with_index(
                unsafe_enum,
                &RustSourceIndex::new(unsafe_enum),
                "Disposition::semantic_tag",
            )
            .expect_err("every sibling variant must belong to the closed enum authority subset");
            assert!(
                error.contains("full variant/discriminant authority is not closed"),
                "{error}"
            );
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)] // The adversarial receiver matrix is easiest to audit together.
    fn primitive_receiver_acceptance_is_limited_to_known_inherent_methods() {
        let inherent = concat!(
            "mod dep { pub struct Marker; } use dep::Marker; ",
            "pub fn semantic_tag(value: &str) -> usize { value.len() }\n",
        );
        normalized_rust_schema_authority_with_index(
            inherent,
            &RustSourceIndex::new(inherent),
            "semantic_tag",
        )
        .expect("str::len is a known inherent method despite an unrelated import");

        let lifetime_bound = "pub fn semantic_tag<'a>(value: &'a str) -> usize { value.len() }\n";
        normalized_rust_schema_authority_with_index(
            lifetime_bound,
            &RustSourceIndex::new(lifetime_bound),
            "semantic_tag",
        )
        .expect("a lifetime does not obscure the outer str receiver type");

        let imported_extension = concat!(
            "mod dep { pub trait Ext { fn semantic(&self) -> usize { 7 } } ",
            "impl Ext for str {} } use dep::Ext; ",
            "pub fn semantic_tag(value: &str) -> usize { value.semantic() }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            imported_extension,
            &RustSourceIndex::new(imported_extension),
            "semantic_tag",
        )
        .expect_err("an imported extension method is not primitive inherent authority");
        assert!(error.contains("source type cannot be inferred"), "{error}");

        for imported_extension in [
            concat!(
                "mod dep { pub trait Ext { fn is_ascii(&self) -> bool { true } } ",
                "impl Ext for u64 {} } use dep::Ext; ",
                "pub fn semantic_tag(value: u64) -> bool { value.is_ascii() }\n",
            ),
            concat!(
                "mod dep { pub trait Ext { fn checked_add_signed(&self) -> i64 { 7 } } ",
                "impl Ext for i64 {} } use dep::Ext; ",
                "pub fn semantic_tag(value: i64) -> i64 { value.checked_add_signed() }\n",
            ),
            concat!(
                "mod dep { pub trait Ext { fn len(&self) -> usize { 7 } } ",
                "impl Ext for Result<[u8; 32], ()> {} } use dep::Ext; ",
                "pub fn semantic_tag(value: Result<[u8; 32], ()>) -> usize { value.len() }\n",
            ),
            concat!(
                "mod dep { pub trait Ext { fn count_ones(&self) -> u32 { 7 } } ",
                "impl Ext for &u64 {} } use dep::Ext; ",
                "pub fn semantic_tag(value: &u64) -> u32 { value.count_ones() }\n",
            ),
            concat!(
                "mod dep { pub trait Ext { fn len(&self) -> usize { 7 } } ",
                "impl Ext for [u8; 32] {} } use dep::Ext; ",
                "pub fn semantic_tag(value: [u8; 32]) -> usize { value.len() }\n",
            ),
            concat!(
                "mod dep { pub trait Ext { fn len(&self) -> usize { 7 } } ",
                "impl Ext for &&[u8] {} } use dep::Ext; ",
                "pub fn semantic_tag(value: &&[u8]) -> usize { value.len() }\n",
            ),
            concat!(
                "mod dep { pub trait Ext { fn make_ascii_lowercase(&self) -> u8 { 7 } } ",
                "impl Ext for u8 {} } use dep::Ext; ",
                "pub fn semantic_tag(value: u8) -> u8 { value.make_ascii_lowercase() }\n",
            ),
            concat!(
                "mod dep { pub trait Ext { fn get_mut(&self) -> usize { 7 } } ",
                "impl Ext for &str {} } use dep::Ext; ",
                "pub fn semantic_tag(value: &str) -> usize { value.get_mut() }\n",
            ),
            concat!(
                "mod dep { pub trait Ext { fn len(&self) -> bool { true } } ",
                "impl Ext for &mut str {} } use dep::Ext; ",
                "pub fn semantic_tag(value: &mut str) -> bool { value.len() }\n",
            ),
            concat!(
                "mod dep { pub trait Ext { fn len(&self) -> bool { true } } ",
                "impl Ext for &mut [u8] {} } use dep::Ext; ",
                "pub fn semantic_tag(value: &mut [u8]) -> bool { value.len() }\n",
            ),
            concat!(
                "struct Foreign; trait Ext { fn count_ones(&self) -> bool { true } } ",
                "impl Ext for Foreign {} ",
                "pub fn semantic_tag(value: u64, foreign: Foreign) -> bool { ",
                "let value = foreign; value.count_ones() }\n",
            ),
            concat!(
                "struct Foreign; trait Ext { fn count_ones(&self) -> bool { true } } ",
                "impl Ext for &u64 {} ",
                "pub fn semantic_tag(ref value: u64) -> bool { value.count_ones() }\n",
            ),
            concat!(
                "struct Foreign; trait Ext { fn count_ones(&self) -> bool { true } } ",
                "impl Ext for Foreign {} struct Boxed { value: Foreign } ",
                "pub fn semantic_tag(value: u64, foreign: Foreign) -> bool { ",
                "Boxed { value: foreign }.value.count_ones() }\n",
            ),
            concat!(
                "struct Foreign; trait Ext { fn count_ones(&self) -> bool { true } } ",
                "impl Ext for Foreign {} macro_rules! shadow { () => { let value = Foreign; }; } ",
                "pub fn semantic_tag(value: u64) -> bool { shadow!(); value.count_ones() }\n",
            ),
        ] {
            let error = normalized_rust_schema_authority_with_index(
                imported_extension,
                &RustSourceIndex::new(imported_extension),
                "semantic_tag",
            )
            .expect_err(
                "method calls that cannot be proven to target the declared primitive receiver remain unresolved",
            );
            assert!(error.contains("source type cannot be inferred"), "{error}");
        }
    }

    #[test]
    fn function_authority_refuses_structural_import_escape_shapes() {
        for source in [
            concat!(
                "mod dep { pub mod codec { pub fn helper() -> usize { 7 } } }\n",
                "use dep::codec::{self};\n",
                "pub fn semantic_tag() -> usize { codec::helper() }\n",
            ),
            concat!(
                "mod dep { pub trait Trait { fn semantic(&self) -> usize; } }\n",
                "struct Value; impl dep::Trait for Value { fn semantic(&self) -> usize { 7 } }\n",
                "use dep::Trait as _;\n",
                "pub fn semantic_tag(value: &Value) -> usize { value.semantic() }\n",
            ),
            concat!(
                "mod dep { pub const LIMIT: usize = 7; }\n",
                "use dep::*;\n",
                "pub fn semantic_tag() -> usize { LIMIT }\n",
            ),
            concat!(
                "#[macro_use] extern crate dependency;\n",
                "pub fn semantic_tag() -> usize { helper!() }\n",
            ),
        ] {
            let error = normalized_rust_schema_authority_with_index(
                source,
                &RustSourceIndex::new(source),
                "semantic_tag",
            )
            .expect_err("structural import forms must poison inferred local authority");
            assert!(
                error.contains("imported") || error.contains("source type cannot be inferred"),
                "{error}"
            );
        }
    }

    #[test]
    fn function_authority_refuses_unobserved_external_source_injection() {
        for source in [
            concat!(
                "mod helpers;\n",
                "pub fn semantic_tag() { helpers::helper(); }\n",
            ),
            concat!(
                "#[path = \"generated.rs\"] mod helpers;\n",
                "pub fn semantic_tag() { helpers::helper(); }\n",
            ),
            concat!(
                "#[macro_use] mod helpers;\n",
                "pub fn semantic_tag() { helper!(); }\n",
            ),
            concat!(
                "include!(\"generated_items.rs\");\n",
                "pub fn semantic_tag() { helper(); }\n",
            ),
            concat!(
                "#[cfg(feature = \"generated\")] include!(\"generated_items.rs\");\n",
                "pub fn semantic_tag() { helper(); }\n",
            ),
        ] {
            let error = normalized_rust_schema_authority_with_index(
                source,
                &RustSourceIndex::new(source),
                "semantic_tag",
            )
            .expect_err("unobserved external source cannot be omitted from authority");
            assert!(error.contains("imported helper authority"), "{error}");
        }

        for source in [
            "pub fn semantic_tag() -> u64 { dependency::helper() }\n",
            "pub fn semantic_tag() -> Result<String, std::env::VarError> { std::env::var(\"SCHEMA\") }\n",
            "pub fn semantic_tag() -> std::io::Result<Vec<u8>> { std::fs::read(\"schema.bin\") }\n",
        ] {
            let error = normalized_rust_schema_authority_with_index(
                source,
                &RustSourceIndex::new(source),
                "semantic_tag",
            )
            .expect_err("extern-prelude source and input authority cannot be inferred");
            assert!(error.contains("extern-prelude authority"), "{error}");
        }

        for source in [
            "pub fn semantic_tag() -> usize { include!(\"body.rs\") }\n",
            "pub fn semantic_tag() -> &'static str { include_str!(\"value.txt\") }\n",
            "pub fn semantic_tag() -> &'static str { env!(\"VALUE\") }\n",
            "pub fn semantic_tag() -> bool { cfg!(feature = \"alternate-schema\") }\n",
            "pub fn semantic_tag() -> u32 { line!() + column!() }\n",
            "pub fn semantic_tag() -> &'static str { module_path!() }\n",
        ] {
            let error = normalized_rust_schema_authority_with_index(
                source,
                &RustSourceIndex::new(source),
                "semantic_tag",
            )
            .expect_err("reached external-input macros need explicit authority");
            assert!(error.contains("external-input macro"), "{error}");
        }
    }

    #[test]
    fn qualified_macro_invocation_cannot_bind_a_same_named_local_macro() {
        let source = concat!(
            "macro_rules! helper { () => { 7usize }; }\n",
            "pub fn semantic_tag() -> usize { external::helper!() }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            source,
            &RustSourceIndex::new(source),
            "semantic_tag",
        )
        .expect_err("a qualified macro call cannot resolve to a bare local macro_rules item");
        assert!(error.contains("qualified macro"), "{error}");
    }

    #[test]
    fn bare_macro_authority_is_textually_resolved_or_fails_closed() {
        let unknown = "pub fn semantic_tag() -> usize { generated!() }\n";
        let error = normalized_rust_schema_authority_with_index(
            unknown,
            &RustSourceIndex::new(unknown),
            "semantic_tag",
        )
        .expect_err("an unknown bare macro cannot be implicit external authority");
        assert!(error.contains("unresolved bare macro"), "{error}");

        for generated_name in ["generated", "format"] {
            let source = format!(
                "macro_rules! define {{ ($name:ident) => {{ macro_rules! $name {{ ($($tt:tt)*) => {{ 7usize }} }} }} }}\n\
                 define!({generated_name});\nmod child {{ pub fn semantic_tag() -> usize {{ {generated_name}!(\"x\") }} }}\n"
            );
            let error = normalized_rust_schema_authority_with_index(
                &source,
                &RustSourceIndex::new(&source),
                "child::semantic_tag",
            )
            .expect_err(
                "an ancestor item macro may generate and shadow any captured bare macro name",
            );
            assert!(error.contains("generator hazard"), "{error}");
        }

        let later_decoy = concat!(
            "macro_rules! define { ($name:ident) => { macro_rules! $name { () => { 7usize } } } }\n",
            "define!(generated);\nmod child { pub fn semantic_tag() -> usize { generated!() } }\n",
            "macro_rules! generated { () => { 0usize }; }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            later_decoy,
            &RustSourceIndex::new(later_decoy),
            "child::semantic_tag",
        )
        .expect_err("a later direct definition cannot launder an earlier generated binding");
        assert!(
            error.contains("before its exact root definition")
                || error.contains("generator hazard"),
            "{error}"
        );

        let later_generator = concat!(
            "mod child { pub fn semantic_tag() -> &'static str { stringify!(stable) } }\n",
            "macro_rules! define { ($name:ident) => { macro_rules! $name { () => { 7usize } } } }\n",
            "define!(stringify);\n",
        );
        normalized_rust_schema_authority_with_index(
            later_generator,
            &RustSourceIndex::new(later_generator),
            "child::semantic_tag",
        )
        .expect("a generator after the reached invocation cannot alter earlier textual lookup");

        let inert_ancestor = concat!(
            "macro_rules! inert { () => { struct Marker; }; } inert!();\n",
            "mod child { pub fn semantic_tag() -> &'static str { stringify!(stable) } }\n",
        );
        normalized_rust_schema_authority_with_index(
            inert_ancestor,
            &RustSourceIndex::new(inert_ancestor),
            "child::semantic_tag",
        )
        .expect("a proven inert ancestor item macro cannot generate a textual macro");

        let sibling_generator = concat!(
            "mod left { macro_rules! define { ($name:ident) => { macro_rules! $name { () => { 7usize } } } } define!(stringify); }\n",
            "mod right { pub fn semantic_tag() -> &'static str { stringify!(stable) } }\n",
        );
        normalized_rust_schema_authority_with_index(
            sibling_generator,
            &RustSourceIndex::new(sibling_generator),
            "right::semantic_tag",
        )
        .expect("a sibling module's textual macro generator is not visible");
    }

    #[test]
    fn function_authority_refuses_modifier_separated_cfg_items_and_impls() {
        for (source, reference) in [
            (
                concat!(
                    "#[cfg(feature = \"conditional\")]\n",
                    "pub mod nested { pub fn semantic_tag() -> usize { 7 } }\n",
                ),
                "nested::semantic_tag",
            ),
            (
                concat!(
                    "#[cfg(feature = \"conditional\")]\n",
                    "pub const LIMIT: usize = 7;\n",
                    "pub fn semantic_tag() -> usize { LIMIT }\n",
                ),
                "semantic_tag",
            ),
            (
                concat!(
                    "struct Witness;\n",
                    "#[cfg(feature = \"conditional\")]\n",
                    "impl Witness { const LIMIT: usize = 7; ",
                    "pub fn semantic_tag() -> usize { Self::LIMIT } }\n",
                ),
                "Witness::semantic_tag",
            ),
        ] {
            let error = normalized_rust_schema_authority_with_index(
                source,
                &RustSourceIndex::new(source),
                reference,
            )
            .expect_err("modifier-separated cfg authority must fail closed");
            assert!(error.contains("cfg/cfg_attr"), "{error}");
        }
    }

    #[test]
    fn local_macro_dependencies_resolve_in_each_invocation_context() {
        let source = |left: usize, right: usize| {
            format!(
                "macro_rules! call_helper {{ () => {{ helper() }}; }}\n\
                 mod left {{ fn helper() -> usize {{ {left} }} pub fn entry() -> usize {{ call_helper!() }} }}\n\
                 mod right {{ fn helper() -> usize {{ {right} }} pub fn entry() -> usize {{ call_helper!() }} }}\n\
                 pub fn semantic_tag() -> usize {{ left::entry() + right::entry() }}\n"
            )
        };
        let baseline_source = source(3, 7);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "semantic_tag",
        )
        .expect("each macro invocation binds helpers in its lexical module");
        for moved_source in [source(4, 7), source(3, 8)] {
            let moved = normalized_rust_schema_authority_with_index(
                &moved_source,
                &RustSourceIndex::new(&moved_source),
                "semantic_tag",
            )
            .expect("macro helper closure remains valid after movement");
            assert_ne!(baseline, moved);
        }

        let associated_source = |limit: usize| {
            format!(
                "macro_rules! read_limit {{ () => {{ Self::LIMIT }}; }}\n\
                 struct Witness; impl Witness {{ const LIMIT: usize = {limit}; \
                 pub fn semantic_tag() -> usize {{ read_limit!() }} }}\n"
            )
        };
        let baseline_source = associated_source(5);
        let moved_source = associated_source(6);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "Witness::semantic_tag",
        )
        .expect("macro Self dependency retains invocation implementation context");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "Witness::semantic_tag",
        )
        .expect("moved macro Self dependency remains valid");
        assert_ne!(baseline, moved);
    }

    #[test]
    fn bare_impl_dependency_uses_module_scope_not_associated_scope() {
        let source = |module_limit: usize, associated_limit: usize| {
            format!(
                "const LIMIT: usize = {module_limit}; struct Witness; \
                 impl Witness {{ const LIMIT: usize = {associated_limit}; \
                 pub fn semantic_tag() -> usize {{ LIMIT }} }}\n"
            )
        };
        let baseline_source = source(3, 7);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "Witness::semantic_tag",
        )
        .expect("bare names in an impl resolve through lexical module scope");
        let moved_module = source(4, 7);
        let moved = normalized_rust_schema_authority_with_index(
            &moved_module,
            &RustSourceIndex::new(&moved_module),
            "Witness::semantic_tag",
        )
        .expect("moved module dependency remains valid");
        assert_ne!(baseline, moved);
        let moved_associated = source(3, 8);
        let unchanged = normalized_rust_schema_authority_with_index(
            &moved_associated,
            &RustSourceIndex::new(&moved_associated),
            "Witness::semantic_tag",
        )
        .expect("unreferenced associated constant remains irrelevant");
        assert_eq!(baseline, unchanged);
    }

    #[test]
    fn function_authority_refuses_globs_on_resolved_candidate_prefixes() {
        for (source, reference) in [
            (
                concat!(
                    "mod dep { pub fn helper() -> usize { 7 } }\n",
                    "mod adapters { pub use super::dep::*; }\n",
                    "pub fn semantic_tag() -> usize { adapters::helper() }\n",
                ),
                "semantic_tag",
            ),
            (
                concat!(
                    "mod dep { pub const LIMIT: usize = 7; }\n",
                    "mod outer { use super::dep::*; mod inner { ",
                    "pub fn semantic_tag() -> usize { super::LIMIT } } }\n",
                ),
                "outer::inner::semantic_tag",
            ),
        ] {
            let error = normalized_rust_schema_authority_with_index(
                source,
                &RustSourceIndex::new(source),
                reference,
            )
            .expect_err("a glob on the resolved candidate namespace must poison inference");
            assert!(error.contains("imported"), "{error}");
        }
    }

    #[test]
    fn qualified_implementation_owner_and_trait_defaults_fail_closed() {
        let source = |limit: usize| {
            format!(
                "mod model {{ pub struct Witness; }} impl model::Witness {{ \
                 const LIMIT: usize = {limit}; pub fn semantic_tag() -> usize {{ Self::LIMIT }} }}\n"
            )
        };
        let baseline_source = source(3);
        let moved_source = source(4);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "model::Witness::semantic_tag",
        )
        .expect("qualified implementation owner is indexed without tail collapse");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "model::Witness::semantic_tag",
        )
        .expect("qualified associated dependency remains valid");
        assert_ne!(baseline, moved);

        let inherited = concat!(
            "trait Defaults { const LIMIT: usize = 7; } struct Witness; ",
            "impl Defaults for Witness { pub fn semantic_tag() -> usize { Self::LIMIT } }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            inherited,
            &RustSourceIndex::new(inherited),
            "Witness::semantic_tag",
        )
        .expect_err("an inherited trait default needs explicit source authority");
        assert!(error.contains("trait defaults"), "{error}");
    }

    #[test]
    fn macro_use_and_named_trait_imports_are_exactly_poisoned() {
        for source in [
            concat!(
                "#[macro_use] extern crate dependency as _;\n",
                "pub fn semantic_tag() { helper!(); }\n",
            ),
            concat!(
                "#[macro_use]\npub extern crate dependency;\n",
                "pub fn semantic_tag() { helper!(); }\n",
            ),
            concat!(
                "mod dep { pub trait Trait { fn semantic(&self) -> usize { 7 } } ",
                "pub struct Value; impl Trait for Value {} }\n",
                "use dep::Trait;\n",
                "pub fn semantic_tag(value: &dep::Value) -> usize { value.semantic() }\n",
            ),
        ] {
            let error = normalized_rust_schema_authority_with_index(
                source,
                &RustSourceIndex::new(source),
                "semantic_tag",
            )
            .expect_err("macro-use and possible imported-trait authority must fail closed");
            assert!(
                error.contains("imported helper authority")
                    || error.contains("source type cannot be inferred"),
                "{error}"
            );
        }

        for source in [
            concat!(
                "#[allow(macro_use_extern_crate)] extern crate dependency;\n",
                "pub fn semantic_tag() -> usize { 7 }\n",
            ),
            concat!(
                "#[doc = \"macro_use\"] extern crate dependency;\n",
                "pub fn semantic_tag() -> usize { 7 }\n",
            ),
        ] {
            normalized_rust_schema_authority_with_index(
                source,
                &RustSourceIndex::new(source),
                "semantic_tag",
            )
            .expect("unrelated attribute text must not invent macro-use authority");
        }
    }

    #[test]
    fn lexical_shadowing_does_not_bind_unrelated_file_items() {
        let source = |global_helper: usize| {
            format!(
                "fn helper() -> usize {{ {global_helper} }} \
                 const VALUE: usize = {{ let helper = 7; helper }}; \
                 pub fn semantic_tag() -> usize {{ VALUE }}\n"
            )
        };
        let baseline_source = source(3);
        let moved_source = source(4);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "semantic_tag",
        )
        .expect("local const binding is represented by its enclosing fragment");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "semantic_tag",
        )
        .expect("unrelated global helper movement remains valid");
        assert_eq!(baseline, moved);

        for source in [
            |global_helper| {
                format!(
                    "fn helper() -> usize {{ {global_helper} }} \
                     const VALUE: usize = {{ let before = helper(); let helper = 7; before + helper }}; \
                     pub fn semantic_tag() -> usize {{ VALUE }}\n"
                )
            },
            |global_helper| {
                format!(
                    "fn helper() -> usize {{ {global_helper} }} \
                     const VALUE: usize = {{ {{ let helper = 7; let _ = helper; }} helper() }}; \
                     pub fn semantic_tag() -> usize {{ VALUE }}\n"
                )
            },
        ] {
            let baseline_source = source(3);
            let moved_source = source(4);
            let baseline = normalized_rust_schema_authority_with_index(
                &baseline_source,
                &RustSourceIndex::new(&baseline_source),
                "semantic_tag",
            )
            .expect("an unshadowed global reference remains resolvable");
            let moved = normalized_rust_schema_authority_with_index(
                &moved_source,
                &RustSourceIndex::new(&moved_source),
                "semantic_tag",
            )
            .expect("moved global reference remains resolvable");
            assert_ne!(baseline, moved);
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)] // One namespace matrix exposes precedence interactions explicitly.
    fn lexical_binding_analysis_respects_generic_attributes_and_namespaces() {
        let parameter_source = |global_helper: usize| {
            format!(
                "fn helper() -> usize {{ {global_helper} }} \
                 pub fn semantic_tag<F: Fn() -> usize>(helper: F) -> usize {{ helper() }}\n"
            )
        };
        let baseline_source = parameter_source(3);
        let moved_source = parameter_source(4);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "semantic_tag",
        )
        .expect("a parameter after a Fn bound is a lexical binding");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "semantic_tag",
        )
        .expect("moving an unrelated global helper remains valid");
        assert_eq!(baseline, moved);

        let attributed_source = |helper: usize| {
            format!(
                "fn helper() -> usize {{ {helper} }} \
                 #[schema(fn(helper))] pub fn semantic_tag() -> usize {{ helper() }}\n"
            )
        };
        let baseline_source = attributed_source(3);
        let moved_source = attributed_source(4);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "semantic_tag",
        )
        .expect("attribute tokens do not masquerade as the function parameter list");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "semantic_tag",
        )
        .expect("the attributed global helper remains source authority");
        assert_ne!(baseline, moved);

        let namespace_source = |helper: usize| {
            format!(
                "mod helper {{ pub fn build() -> usize {{ {helper} }} }} \
                 pub fn semantic_tag() -> usize {{ let helper = 1; helper::build() }}\n"
            )
        };
        let baseline_source = namespace_source(3);
        let moved_source = namespace_source(4);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "semantic_tag",
        )
        .expect("value bindings do not shadow a module path");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "semantic_tag",
        )
        .expect("the same-named module helper remains source authority");
        assert_ne!(baseline, moved);

        for pattern_source in [
            |helper| {
                format!(
                    "struct Pair {{ helper: usize }} fn helper() -> usize {{ {helper} }} \
                     pub fn semantic_tag(Pair {{ helper: local }}: Pair) -> usize {{ local + helper() }}\n"
                )
            },
            |helper| {
                format!(
                    "struct Pair {{ helper: usize }} fn helper() -> usize {{ {helper} }} \
                     pub fn semantic_tag(value: Pair) -> usize {{ \
                     let Pair {{ helper: local }} = value; local + helper() }}\n"
                )
            },
        ] {
            let baseline_source = pattern_source(3);
            let moved_source = pattern_source(4);
            let baseline = normalized_rust_schema_authority_with_index(
                &baseline_source,
                &RustSourceIndex::new(&baseline_source),
                "semantic_tag",
            )
            .expect("a renamed pattern field is not itself a value binding");
            let moved = normalized_rust_schema_authority_with_index(
                &moved_source,
                &RustSourceIndex::new(&moved_source),
                "semantic_tag",
            )
            .expect("the global helper beside a renamed field remains authority");
            assert_ne!(baseline, moved);
        }

        let const_return_source = |global_helper: usize| {
            format!(
                "type Out<const N: usize> = [usize; N]; fn helper() -> usize {{ {global_helper} }} \
                 pub fn semantic_tag(helper: usize) -> Out<{{ 1 }}> {{ [helper] }}\n"
            )
        };
        let baseline_source = const_return_source(3);
        let moved_source = const_return_source(4);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "semantic_tag",
        )
        .expect("a const-generic return brace is not the function body");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "semantic_tag",
        )
        .expect("an unrelated global helper remains excluded");
        assert_eq!(baseline, moved);

        for generic_source in [
            |global_helper| {
                format!(
                    "fn helper() -> usize {{ {global_helper} }} \
                     pub fn semantic_tag<F: Fn() -> fn()>(helper: usize) -> usize {{ helper }}\n"
                )
            },
            |global_helper| {
                format!(
                    "trait Gate<const B: bool> {{}} fn helper() -> usize {{ {global_helper} }} \
                     pub fn semantic_tag<F: Gate<{{ 1 < 2 }}>>(helper: usize) -> usize {{ helper }}\n"
                )
            },
        ] {
            let baseline_source = generic_source(3);
            let moved_source = generic_source(4);
            let baseline = normalized_rust_schema_authority_with_index(
                &baseline_source,
                &RustSourceIndex::new(&baseline_source),
                "semantic_tag",
            )
            .expect("generic operators do not hide the real parameter list");
            let moved = normalized_rust_schema_authority_with_index(
                &moved_source,
                &RustSourceIndex::new(&moved_source),
                "semantic_tag",
            )
            .expect("an unrelated same-named global remains excluded");
            assert_eq!(baseline, moved);
        }
    }

    #[test]
    fn authority_token_frames_preserve_macro_token_boundaries() {
        for (label, left, right) in [
            ("identifier", "foo bar", "foobar"),
            ("numeric", "1 2", "12"),
            ("byte-string-prefix", "b \"value\"", "b\"value\""),
        ] {
            let baseline_source =
                format!("pub fn semantic_tag() -> &'static str {{ stringify!({left}) }}\n");
            let moved_source =
                format!("pub fn semantic_tag() -> &'static str {{ stringify!({right}) }}\n");
            let baseline = normalized_rust_schema_authority_with_index(
                &baseline_source,
                &RustSourceIndex::new(&baseline_source),
                "semantic_tag",
            )
            .expect("separated macro tokens are valid authority");
            let moved = normalized_rust_schema_authority_with_index(
                &moved_source,
                &RustSourceIndex::new(&moved_source),
                "semantic_tag",
            )
            .expect("joined macro token remains valid authority");
            assert_ne!(
                baseline, moved,
                "{label} token boundaries must not collapse during normalization"
            );
        }

        for doc_source in [
            "pub fn semantic_tag() -> &'static str { stringify!(/// marker\n stable) }\n",
            "pub fn semantic_tag() -> &'static str { stringify!(/** marker */ stable) }\n",
        ] {
            let error = normalized_rust_schema_authority_with_index(
                doc_source,
                &RustSourceIndex::new(doc_source),
                "semantic_tag",
            )
            .expect_err("doc-comment token expansion must not be erased from authority");
            assert!(error.contains("doc comment"), "{error}");
        }
    }

    #[test]
    fn literal_macro_selector_matching_preserves_exact_token_identity() {
        let punctuation_source = |value: usize| {
            format!(
                "fn helper() -> usize {{ {value} }} \
                 macro_rules! dispatch {{ (+ = helper) => {{ 0usize }}; \
                 ($operator:tt $callback:ident) => {{ $callback() }}; }} \
                 pub fn semantic_tag() -> usize {{ dispatch!(+= helper) }}\n"
            )
        };
        let digit_source = |value: usize| {
            format!(
                "fn helper() -> usize {{ {value} }} \
                 macro_rules! dispatch {{ (1 2 helper) => {{ 0usize }}; \
                 ($number:literal $callback:ident) => {{ $callback() }}; }} \
                 pub fn semantic_tag() -> usize {{ dispatch!(12 helper) }}\n"
            )
        };
        for source in [punctuation_source, digit_source] {
            let baseline_source = source(1);
            let moved_source = source(2);
            let baseline = normalized_rust_schema_authority_with_index(
                &baseline_source,
                &RustSourceIndex::new(&baseline_source),
                "semantic_tag",
            )
            .expect("the dynamic fallback arm binds its callback");
            let moved = normalized_rust_schema_authority_with_index(
                &moved_source,
                &RustSourceIndex::new(&moved_source),
                "semantic_tag",
            )
            .expect("moved callback remains authority");
            assert_ne!(baseline, moved);
        }
    }

    #[test]
    fn proven_opaque_macro_tokens_are_not_scanned_as_executable_authority() {
        for selector in [
            "marker!()",
            "foo::bar",
            "foo < bar",
            "receiver.method()",
            "LIMIT",
        ] {
            let source = format!(
                "macro_rules! dispatch {{ ({selector}) => {{ 0usize }}; \
                 ($($rest:tt)*) => {{ 1usize }}; }} \
                 pub fn semantic_tag() -> usize {{ dispatch!({selector}) }}\n"
            );
            normalized_rust_schema_authority_with_index(
                &source,
                &RustSourceIndex::new(&source),
                "semantic_tag",
            )
            .unwrap_or_else(|error| panic!("literal selector {selector:?}: {error}"));
        }

        for token_tree in ["foo::bar", "line!()", "receiver.method()", "foo < bar"] {
            let source =
                format!("pub fn semantic_tag() -> &'static str {{ stringify!({token_tree}) }}\n");
            normalized_rust_schema_authority_with_index(
                &source,
                &RustSourceIndex::new(&source),
                "semantic_tag",
            )
            .unwrap_or_else(|error| panic!("builtin stringify token tree {token_tree:?}: {error}"));
        }

        let baseline = "pub fn semantic_tag() -> &'static str { stringify!(foo::bar) }\n";
        let moved = "pub fn semantic_tag() -> &'static str { stringify!(foo::baz) }\n";
        let baseline_authority = normalized_rust_schema_authority_with_index(
            baseline,
            &RustSourceIndex::new(baseline),
            "semantic_tag",
        )
        .expect("opaque baseline is framed");
        let moved_authority = normalized_rust_schema_authority_with_index(
            moved,
            &RustSourceIndex::new(moved),
            "semantic_tag",
        )
        .expect("opaque mutation is framed");
        assert_ne!(baseline_authority, moved_authority);

        let generated_shadow = concat!(
            "macro_rules! define { () => { macro_rules! stringify { ($value:tt) => { 0usize }; } }; } ",
            "pub fn semantic_tag() -> &'static str { define!(); stringify!(value.helper()) }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            generated_shadow,
            &RustSourceIndex::new(generated_shadow),
            "semantic_tag",
        )
        .expect_err("a preceding macro generator prevents builtin stringify proof");
        assert!(error.contains("source type cannot be inferred"), "{error}");
    }

    #[test]
    fn macro_token_let_cannot_shadow_a_real_helper() {
        let source = |value: usize| {
            format!(
                "fn helper() -> usize {{ {value} }} pub fn semantic_tag() -> usize {{ let _ = stringify!(let helper;); helper() }}\n"
            )
        };
        let baseline_source = source(1);
        let moved_source = source(2);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "semantic_tag",
        )
        .expect("token-tree let is not a lexical declaration");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "semantic_tag",
        )
        .expect("moved real helper remains authority");
        assert_ne!(baseline, moved);
    }

    #[test]
    fn macro_token_methods_are_opaque_only_when_expansion_semantics_prove_it() {
        let primitive = "pub fn semantic_tag(value: &str) -> usize { value.len() }\n";
        normalized_rust_schema_authority_with_index(
            primitive,
            &RustSourceIndex::new(primitive),
            "semantic_tag",
        )
        .expect("an exact shared-str inherent receiver is authoritative");

        let captured = "pub fn semantic_tag() -> &'static str { stringify!(value.helper()) }\n";
        normalized_rust_schema_authority_with_index(
            captured,
            &RustSourceIndex::new(captured),
            "semantic_tag",
        )
        .expect("builtin stringify returns framed token text without resolving method syntax");

        let dynamic = concat!(
            "macro_rules! evaluate { ($value:expr) => { 0usize }; } ",
            "pub fn semantic_tag() -> usize { evaluate!(value.helper()) }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            dynamic,
            &RustSourceIndex::new(dynamic),
            "semantic_tag",
        )
        .expect_err("a dynamic macro argument remains conservative executable authority");
        assert!(error.contains("source type cannot be inferred"), "{error}");
    }

    #[test]
    fn generic_type_commas_cannot_create_parameter_bindings() {
        let source = |value: usize| {
            format!(
                "#![allow(non_camel_case_types)] type helper = (); fn helper() -> usize {{ {value} }} pub fn semantic_tag(value: Result<(), helper>) -> usize {{ let _ = value; helper() }}\n"
            )
        };
        let baseline_source = source(1);
        let moved_source = source(2);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "semantic_tag",
        )
        .expect("a type-argument name is not a value parameter");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "semantic_tag",
        )
        .expect("moved value-namespace helper remains authority");
        assert_ne!(baseline, moved);
    }

    #[test]
    fn implementation_headers_are_bound_and_owner_aliases_fail_closed() {
        let specialized_source = |specialization: usize| {
            format!(
                "struct Witness<const N: usize>; impl Witness<{specialization}> {{ pub fn semantic_tag(&self) -> usize {{ 7 }} }}\n"
            )
        };
        let baseline_source = specialized_source(1);
        let moved_source = specialized_source(2);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "Witness::semantic_tag",
        )
        .expect("a source-closed baseline impl header is authority");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "Witness::semantic_tag",
        )
        .expect("a moved source-closed impl header remains authority");
        assert_ne!(baseline, moved);

        let unframed_bound = concat!(
            "trait Bound {} struct Witness<T>(T); ",
            "impl<T: Bound> Witness<T> { pub fn semantic_tag(&self) -> usize { 7 } }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            unframed_bound,
            &RustSourceIndex::new(unframed_bound),
            "Witness::semantic_tag",
        )
        .expect_err("a local bound declaration that is outside the closure must fail closed");
        assert!(
            error.contains("direct local dependency \"Bound\""),
            "{error}"
        );

        for owner_binding in [
            "mod left { pub struct Witness; } mod right { pub struct Witness; } use left::Witness; impl Witness { pub fn semantic_tag() -> usize { 7 } }\n",
            "mod left { pub struct Witness; } type Witness = left::Witness; impl Witness { pub fn semantic_tag() -> usize { 7 } }\n",
        ] {
            let error = normalized_rust_schema_authority_with_index(
                owner_binding,
                &RustSourceIndex::new(owner_binding),
                "Witness::semantic_tag",
            )
            .expect_err("indirect implementation owners need explicit authority");
            assert!(
                error.contains("implementation owner")
                    && (error.contains("imported") || error.contains("type alias")),
                "{error}"
            );
        }

        let generated_owner = concat!(
            "macro_rules! declare { () => { struct Witness; }; } declare!(); ",
            "impl Witness { pub fn semantic_tag() -> usize { 7 } }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            generated_owner,
            &RustSourceIndex::new(generated_owner),
            "Witness::semantic_tag",
        )
        .expect_err("a macro-generated implementation owner is not direct source authority");
        assert!(error.contains("direct nominal source type"), "{error}");

        let generated_trait = concat!(
            "macro_rules! declare { () => { trait Policy { fn semantic_tag(&self) -> usize; } }; } declare!(); ",
            "struct Witness; impl Policy for Witness { fn semantic_tag(&self) -> usize { 7 } }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            generated_trait,
            &RustSourceIndex::new(generated_trait),
            "Witness::semantic_tag",
        )
        .expect_err("a macro-generated implemented trait is not direct source authority");
        assert!(error.contains("direct source trait"), "{error}");
    }

    #[test]
    fn trait_qualified_helpers_bind_direct_owners_and_refuse_defaults() {
        let source = |value: usize| {
            format!(
                "trait Policy {{ fn helper(&self) -> usize; fn semantic_tag(&self) -> usize; }} struct Witness; impl Policy for Witness {{ fn helper(&self) -> usize {{ {value} }} fn semantic_tag(&self) -> usize {{ Policy::helper(self) }} }}\n"
            )
        };
        let baseline_source = source(1);
        let moved_source = source(2);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "Witness::semantic_tag",
        )
        .expect("trait-qualified direct helper is bound");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "Witness::semantic_tag",
        )
        .expect("moved trait-qualified helper remains authority");
        assert_ne!(baseline, moved);

        let ufcs_source = |value: usize| {
            format!(
                "trait Policy {{ fn helper<T>(&self) -> usize; fn semantic_tag(&self) -> usize; }} struct Witness; impl Policy for Witness {{ fn helper<T>(&self) -> usize {{ {value} }} fn semantic_tag(&self) -> usize {{ <Self as Policy>::helper::<u8>(self) }} }}\n"
            )
        };
        let baseline_source = ufcs_source(1);
        let moved_source = ufcs_source(2);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "Witness::semantic_tag",
        )
        .expect("Self UFCS binds a direct owner helper");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "Witness::semantic_tag",
        )
        .expect("moved Self UFCS helper remains authority");
        assert_ne!(baseline, moved);

        let inherited = concat!(
            "trait Policy { fn helper(&self) -> usize { 1 } fn semantic_tag(&self) -> usize; } ",
            "struct Witness; impl Policy for Witness { fn semantic_tag(&self) -> usize { ",
            "<Self as Policy>::helper(self) } }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            inherited,
            &RustSourceIndex::new(inherited),
            "Witness::semantic_tag",
        )
        .expect_err("UFCS cannot bypass trait-default authority refusal");
        assert!(error.contains("trait defaults"), "{error}");

        let nonself_receiver = concat!(
            "trait Policy { fn helper(self) -> usize; fn semantic_tag(self) -> usize; } ",
            "struct Witness; struct Other; ",
            "impl Policy for Other { fn helper(self) -> usize { 9 } fn semantic_tag(self) -> usize { 0 } } ",
            "impl Policy for Witness { fn helper(self) -> usize { 1 } fn semantic_tag(self) -> usize { Policy::helper(Other) } }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            nonself_receiver,
            &RustSourceIndex::new(nonself_receiver),
            "Witness::semantic_tag",
        )
        .expect_err("a trait call on another receiver cannot bind the current owner");
        assert!(error.contains("outside a provable direct"), "{error}");
    }

    #[test]
    fn trait_member_resolution_is_exact_to_the_current_impl_and_declaration_kind() {
        let inherent_collision = concat!(
            "trait Policy { fn helper(&self) -> usize { 1 } fn semantic_tag(&self) -> usize; } ",
            "struct Witness; impl Witness { fn helper(&self) -> usize { 9 } } ",
            "impl Policy for Witness { fn semantic_tag(&self) -> usize { ",
            "<Self as Policy>::helper(self) } }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            inherent_collision,
            &RustSourceIndex::new(inherent_collision),
            "Witness::semantic_tag",
        )
        .expect_err("an inherent collision cannot satisfy an inherited trait default");
        assert!(error.contains("exact current impl"), "{error}");

        let specialization_collision = concat!(
            "trait Policy { fn helper(&self) -> usize { 1 } fn semantic_tag(&self) -> usize { 0 } } ",
            "struct Witness<T>(T); ",
            "impl Policy for Witness<u8> { fn helper(&self) -> usize { 8 } } ",
            "impl Policy for Witness<u16> { fn semantic_tag(&self) -> usize { ",
            "<Self as Policy>::helper(self) } }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            specialization_collision,
            &RustSourceIndex::new(specialization_collision),
            "Witness::semantic_tag",
        )
        .expect_err("another specialization cannot satisfy the current impl's inherited default");
        assert!(error.contains("exact current impl"), "{error}");

        let direct_const = |value: usize| {
            format!(
                "#![allow(non_upper_case_globals)] trait Policy {{ const limit: usize; fn semantic_tag() -> usize; }} struct Witness; impl Policy for Witness {{ const limit: usize = {value}; fn semantic_tag() -> usize {{ <Self as Policy>::limit }} }}\n"
            )
        };
        let baseline_source = direct_const(1);
        let moved_source = direct_const(2);
        let baseline_index = RustSourceIndex::new(&baseline_source);
        let [semantic_fragment] = baseline_index
            .functions
            .get("Witness::semantic_tag")
            .expect("associated-const authority function")
            .as_slice()
        else {
            panic!("associated-const authority must have one function declaration");
        };
        let semantic_tokens = rust_authority_tokens(semantic_fragment).expect("authority tokens");
        let semantic_type_tokens =
            rust_authority_type_token_indexes(&semantic_tokens).expect("type tokens");
        let ufcs_paths = rust_authority_self_ufcs_paths(semantic_fragment)
            .expect("UFCS paths")
            .into_iter()
            .collect::<Vec<_>>();
        let [(_, is_call, member_index)] = ufcs_paths.as_slice() else {
            panic!("associated const must yield one synthetic UFCS path");
        };
        assert!(!is_call, "associated const is a value path, not a call");
        assert!(
            !semantic_type_tokens.contains(member_index),
            "an associated const used in the function body is Value namespace"
        );
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &baseline_index,
            "Witness::semantic_tag",
        )
        .expect("a lowercase direct associated const is declaration-classified");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "Witness::semantic_tag",
        )
        .expect("a moved lowercase direct associated const remains authority");
        assert_ne!(baseline, moved);

        let default_const = concat!(
            "#![allow(non_upper_case_globals)] trait Policy { const limit: usize = 1; fn semantic_tag() -> usize; } ",
            "struct Witness; impl Policy for Witness { fn semantic_tag() -> usize { ",
            "<Self as Policy>::limit } }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            default_const,
            &RustSourceIndex::new(default_const),
            "Witness::semantic_tag",
        )
        .expect_err("a lowercase inherited const requires explicit direct authority");
        assert!(error.contains("exact current impl"), "{error}");

        let direct_function_item = |value: usize| {
            format!(
                "trait Policy {{ fn helper() -> usize; fn semantic_tag() -> fn() -> usize; }} struct Witness; impl Policy for Witness {{ fn helper() -> usize {{ {value} }} fn semantic_tag() -> fn() -> usize {{ <Self as Policy>::helper }} }}\n"
            )
        };
        let baseline_source = direct_function_item(1);
        let moved_source = direct_function_item(2);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "Witness::semantic_tag",
        )
        .expect("a UFCS function item is declaration-classified as a direct helper");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "Witness::semantic_tag",
        )
        .expect("a moved UFCS function item remains authority");
        assert_ne!(baseline, moved);

        for outside in [
            "#![allow(non_upper_case_globals)] trait Policy { const limit: usize = 1; } fn semantic_tag() -> usize { Policy::limit }\n",
            "trait Policy { fn HELPER() -> usize { 1 } } fn semantic_tag() -> fn() -> usize { Policy::HELPER }\n",
        ] {
            let error = normalized_rust_schema_authority_with_index(
                outside,
                &RustSourceIndex::new(outside),
                "semantic_tag",
            )
            .expect_err("a local trait member outside a provable current impl must fail closed");
            assert!(error.contains("outside a provable direct"), "{error}");
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)] // The adversarial matrix keeps cfg and generated-namespace cases visibly co-located.
    fn nested_cfg_authority_and_generated_item_namespaces_fail_closed() {
        for conditional in [
            concat!(
                "pub fn semantic_tag() -> usize { ",
                "#[cfg(feature = \"left\")] { 1 } ",
                "#[cfg(not(feature = \"left\"))] { 2 } }\n",
            ),
            concat!(
                "const VALUE: usize = { #[cfg_attr(feature = \"left\", allow(dead_code))] let value = 1; value }; ",
                "pub fn semantic_tag() -> usize { VALUE }\n",
            ),
            concat!(
                "macro_rules! helper { () => {{ #[cfg(feature = \"left\")] let value = 1; value }}; } ",
                "pub fn semantic_tag() -> usize { helper!() }\n",
            ),
        ] {
            let error = normalized_rust_schema_authority_with_index(
                conditional,
                &RustSourceIndex::new(conditional),
                "semantic_tag",
            )
            .expect_err("nested cfg cannot select reached runtime authority");
            assert!(error.contains("nested cfg/cfg_attr"), "{error}");
        }

        let generated = concat!(
            "macro_rules! inject { () => { fn helper() -> usize { 1 } }; } inject!(); ",
            "pub fn semantic_tag() -> usize { helper() }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            generated,
            &RustSourceIndex::new(generated),
            "semantic_tag",
        )
        .expect_err("item macros cannot inject invisible helper authority");
        assert!(error.contains("generated item authority"), "{error}");

        for generated in [
            "inject!(); pub fn semantic_tag() -> usize { helper() }\n",
            concat!(
                "#[macro_export] macro_rules! inject { () => { fn helper() -> usize { 1 } }; } ",
                "crate::inject!(); pub fn semantic_tag() -> usize { helper() }\n",
            ),
            concat!(
                "macro_rules! r#inject { () => { fn helper() -> usize { 1 } }; } ",
                "r#inject!(); pub fn semantic_tag() -> usize { helper() }\n",
            ),
        ] {
            let error = normalized_rust_schema_authority_with_index(
                generated,
                &RustSourceIndex::new(generated),
                "semantic_tag",
            )
            .expect_err("qualified and raw item macros poison generated helper namespaces");
            assert!(
                error.contains("generated item authority")
                    || error.contains("shadowable primitive spelling"),
                "{error}"
            );
        }

        let generated_const = concat!(
            "macro_rules! inject { () => { const LIMIT: usize = 1; }; } inject!(); ",
            "pub fn semantic_tag() -> usize { LIMIT }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            generated_const,
            &RustSourceIndex::new(generated_const),
            "semantic_tag",
        )
        .expect_err("an item macro cannot inject an invisible constant dependency");
        assert!(error.contains("generated item authority"), "{error}");

        let declared_macro_item_names = concat!(
            "macro_rules! expr { () => {{ fn helper() {} 1u64 }}; } ",
            "macro_rules! inert { () => { struct Marker; }; } inert!(); ",
            "pub fn semantic_tag() -> u64 { expr!() }\n",
        );
        normalized_rust_schema_authority_with_index(
            declared_macro_item_names,
            &RustSourceIndex::new(declared_macro_item_names),
            "semantic_tag",
        )
        .expect("declaration names inside a bound local macro are not value dependencies");

        let dual_context_macro = concat!(
            "macro_rules! dual { (item) => { fn helper() {} }; (expr) => { 1u64 }; } ",
            "dual!(item); pub fn semantic_tag() -> u64 { dual!(expr) }\n",
        );
        normalized_rust_schema_authority_with_index(
            dual_context_macro,
            &RustSourceIndex::new(dual_context_macro),
            "semantic_tag",
        )
        .expect(
            "a body expression invocation must not invalidate exact linkage of the same item macro",
        );

        let inert_macro_primitive_owner = concat!(
            "trait Policy { fn semantic_tag(self) -> usize; } ",
            "macro_rules! inert { () => { fn unrelated() {} }; } inert!(); ",
            "impl Policy for u64 { fn semantic_tag(self) -> usize { 7 } }\n",
        );
        normalized_rust_schema_authority_with_index(
            inert_macro_primitive_owner,
            &RustSourceIndex::new(inert_macro_primitive_owner),
            "u64::semantic_tag",
        )
        .expect(
            "an item macro proven unable to generate a primitive-named type must not poison a builtin owner",
        );

        let direct_body_type = concat!(
            "struct Local; ",
            "macro_rules! inert { () => { fn unrelated() {} }; } inert!(); ",
            "pub fn semantic_tag() { let _: Local; }\n",
        );
        normalized_rust_schema_authority_with_index(
            direct_body_type,
            &RustSourceIndex::new(direct_body_type),
            "semantic_tag",
        )
        .expect("a direct body type annotation is resolved in the type namespace");

        let generated_primitive = concat!(
            "#![allow(non_camel_case_types)] ",
            "macro_rules! inject { () => { #[derive(PartialEq)] struct u64(u8); }; } inject!(); ",
            "pub fn semantic_tag(left: u64, right: u64) -> bool { left == right }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            generated_primitive,
            &RustSourceIndex::new(generated_primitive),
            "semantic_tag",
        )
        .expect_err("a generated nominal type cannot masquerade as a builtin primitive");
        assert!(error.contains("shadowable primitive spelling"), "{error}");

        for generated_primitive_escape in [
            concat!(
                "#![allow(non_camel_case_types)] ",
                "macro_rules! inject { ($item:item) => { $item }; } ",
                "inject!(#[derive(PartialEq)] struct u64(u8);); ",
                "pub fn semantic_tag(left: u64, right: u64) -> bool { left == right }\n",
            ),
            concat!(
                "macro_rules! inject { () => { use dep::*; }; } inject!(); ",
                "pub fn semantic_tag(left: u64, right: u64) -> bool { left == right }\n",
            ),
            concat!(
                "macro_rules! inject { () => { #[make_u64] struct Marker; }; } inject!(); ",
                "pub fn semantic_tag(left: u64, right: u64) -> bool { left == right }\n",
            ),
            concat!(
                "macro_rules! inject { () => { extern crate dep as u64; }; } inject!(); ",
                "pub fn semantic_tag(left: u64, right: u64) -> bool { left == right }\n",
            ),
            concat!(
                "use dep::inject; inject!(); ",
                "macro_rules! inject { () => { struct Marker; }; } ",
                "pub fn semantic_tag(left: u64, right: u64) -> bool { left == right }\n",
            ),
        ] {
            let error = normalized_rust_schema_authority_with_index(
                generated_primitive_escape,
                &RustSourceIndex::new(generated_primitive_escape),
                "semantic_tag",
            )
            .expect_err(
                "forwarding, imports, attributes, foreign items, and ambiguous macro linkage can hide a generated primitive-named type",
            );
            assert!(error.contains("shadowable primitive spelling"), "{error}");
        }

        let nested_imported_item_macro_with_root_decoy = concat!(
            "#![allow(non_camel_case_types)] ",
            "mod child { use dep::inject; inject!(); ",
            "pub fn semantic_tag(left: u64, right: u64) -> bool { left == right } } ",
            "macro_rules! inject { () => { struct Marker; }; } inject!();\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            nested_imported_item_macro_with_root_decoy,
            &RustSourceIndex::new(nested_imported_item_macro_with_root_decoy),
            "child::semantic_tag",
        )
        .expect_err(
            "a later harmless root macro must not launder an earlier imported nested item macro",
        );
        assert!(error.contains("shadowable primitive spelling"), "{error}");

        let generated_value_masked_by_type = concat!(
            "#![allow(non_camel_case_types)] struct LIMIT { value: u8 } ",
            "macro_rules! inject { () => { const LIMIT: usize = 7; }; } inject!(); ",
            "pub fn semantic_tag() -> usize { LIMIT }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            generated_value_masked_by_type,
            &RustSourceIndex::new(generated_value_masked_by_type),
            "semantic_tag",
        )
        .expect_err(
            "a direct type must not mask an unresolved generated value with the same spelling",
        );
        assert!(error.contains("generated item authority"), "{error}");

        for cfg_decoy in [
            concat!(
                "#[cfg(feature = \"direct\")]\nstruct Token;\n",
                "macro_rules! inject { () => { struct Token; }; }\ninject!();\n",
                "pub fn semantic_tag(_: Token) {}\n",
            ),
            concat!(
                "#[cfg(feature = \"left\")]\nstruct Token;\n",
                "#[cfg(not(feature = \"left\"))]\nstruct Token;\n",
                "macro_rules! inject { () => { struct Token; }; }\ninject!();\n",
                "pub fn semantic_tag(_: Token) {}\n",
            ),
        ] {
            let index = RustSourceIndex::new(cfg_decoy);
            assert!(
                rust_visible_generated_item_macros(&index, "").contains("inject"),
                "the item-position invocation must remain visible to authority admission"
            );
            assert!(
                !rust_candidate_is_unique_runtime_direct_type(&index, "Token"),
                "cfg-gated declarations are not unconditional direct type authority"
            );
            let [fragment] = index
                .functions
                .get("semantic_tag")
                .expect("the authority function must be indexed")
                .as_slice()
            else {
                panic!("the authority function must have one direct declaration");
            };
            let tokens = rust_authority_tokens(fragment).expect("authority tokenization");
            let type_tokens =
                rust_authority_type_token_indexes(&tokens).expect("type namespace classification");
            assert!(
                tokens
                    .iter()
                    .enumerate()
                    .any(|(position, token)| token.text == "Token"
                        && type_tokens.contains(&position)),
                "the parameter type must be classified in the Type namespace"
            );
            let error = normalized_rust_schema_authority_with_index(
                cfg_decoy,
                &index,
                "semantic_tag",
            )
            .expect_err(
                "cfg-inactive or ambiguous nominal declarations cannot mask a generated type",
            );
            assert!(
                error.contains("generated item authority")
                    || error.contains("conditional or ambiguous"),
                "{error}"
            );
        }

        let cfg_owner_decoy = concat!(
            "#[cfg(feature = \"direct\")]\nstruct Witness;\n",
            "macro_rules! inject { () => { struct Witness; }; }\ninject!();\n",
            "impl Witness { pub fn semantic_tag() {} }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            cfg_owner_decoy,
            &RustSourceIndex::new(cfg_owner_decoy),
            "Witness::semantic_tag",
        )
        .expect_err("a cfg-inactive owner declaration cannot authorize a generated impl owner");
        assert!(error.contains("direct nominal source type"), "{error}");

        let parent_generated_primitive = concat!(
            "#![allow(non_camel_case_types)] ",
            "macro_rules! inject { () => { struct u64; }; } inject!(); ",
            "mod child { pub fn semantic_tag(left: u64, right: u64) -> bool { left == right } }\n",
        );
        normalized_rust_schema_authority_with_index(
            parent_generated_primitive,
            &RustSourceIndex::new(parent_generated_primitive),
            "child::semantic_tag",
        )
        .expect("a parent module's generated items are not in a child's unqualified namespace");

        let generated_primitive_owner = concat!(
            "#![allow(non_camel_case_types)] ",
            "macro_rules! inject { () => { pub struct u64; }; } inject!(); ",
            "mod nested { impl super::u64 { pub fn semantic_tag() -> usize { 7 } } }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            generated_primitive_owner,
            &RustSourceIndex::new(generated_primitive_owner),
            "u64::semantic_tag",
        )
        .expect_err("an ancestor item macro cannot manufacture a primitive-named impl owner");
        assert!(error.contains("macro-generated nominal owner"), "{error}");
    }

    #[test]
    fn bare_const_generic_arguments_join_the_authority_closure() {
        let source = |limit: usize| {
            format!(
                "const LIMIT: usize = {limit}; struct Carrier<const N: usize>; \
                 pub fn semantic_tag(_: Carrier<LIMIT>) {{}}\n"
            )
        };
        let baseline_source = source(7);
        let moved_source = source(8);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "semantic_tag",
        )
        .expect("a bare const-generic argument is direct value authority");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "semantic_tag",
        )
        .expect("moved bare const-generic authority remains resolvable");
        assert_ne!(baseline, moved);
    }

    #[test]
    #[allow(clippy::too_many_lines)] // One namespace matrix covers paths, lifetimes, and associated constraints.
    fn type_only_occurrences_do_not_bind_same_spelled_values() {
        let qualified_const = |value: usize| {
            format!(
                "mod local {{ pub type LIMIT = u8; pub const LIMIT: usize = {value}; }} \
                 pub fn semantic_tag(_: local::LIMIT) {{}}\n"
            )
        };
        let baseline_source = qualified_const(1);
        let moved_source = qualified_const(2);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "semantic_tag",
        )
        .expect("qualified Type occurrence with same-spelled const");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "semantic_tag",
        )
        .expect("moved unrelated qualified const");
        assert_eq!(baseline, moved);

        let qualified_function = |value: usize| {
            format!(
                "#![allow(non_snake_case)] mod local {{ pub type LIMIT = u8; \
                 pub fn LIMIT() -> usize {{ {value} }} }} \
                 pub fn semantic_tag(_: local::LIMIT) {{}}\n"
            )
        };
        let baseline_source = qualified_function(1);
        let moved_source = qualified_function(2);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "semantic_tag",
        )
        .expect("qualified Type occurrence with same-spelled function");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "semantic_tag",
        )
        .expect("moved unrelated qualified function");
        assert_eq!(baseline, moved);

        let lifetime = |value: usize| {
            format!(
                "#![allow(non_upper_case_globals)] const a: usize = {value}; \
                 struct Carrier<'a>(&'a ()); \
                 pub fn semantic_tag<'a>(_: Carrier<'a>) -> usize {{ 0 }}\n"
            )
        };
        let baseline_source = lifetime(1);
        let moved_source = lifetime(2);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "semantic_tag",
        )
        .expect("a lifetime argument is not a same-spelled value");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "semantic_tag",
        )
        .expect("moved unrelated lifetime-spelled const");
        assert_eq!(baseline, moved);

        for associated_constraint in [
            |value| {
                format!(
                    "#![allow(non_upper_case_globals)] const Item: usize = {value}; \
                     trait Policy {{ type Item; }} \
                     pub fn semantic_tag<T: Policy<Item = u8>>() -> usize {{ 0 }}\n"
                )
            },
            |value| {
                format!(
                    "type LIMIT = u8; const LIMIT: usize = {value}; \
                     trait Policy {{ type Item; }} \
                     pub fn semantic_tag<T: Policy<Item = LIMIT>>() -> usize {{ 0 }}\n"
                )
            },
            |value| {
                format!(
                    "type LIMIT = u8; const LIMIT: usize = {value}; \
                     trait Policy {{ type Item; }} \
                     pub fn semantic_tag<T: Policy<Item = fn() -> LIMIT>>() -> usize {{ 0 }}\n"
                )
            },
        ] {
            let baseline_source = associated_constraint(1);
            let moved_source = associated_constraint(2);
            let baseline = normalized_rust_schema_authority_with_index(
                &baseline_source,
                &RustSourceIndex::new(&baseline_source),
                "semantic_tag",
            )
            .expect("associated type constraint is Type namespace");
            let moved = normalized_rust_schema_authority_with_index(
                &moved_source,
                &RustSourceIndex::new(&moved_source),
                "semantic_tag",
            )
            .expect("moved same-spelled value beside associated type constraint");
            assert_eq!(baseline, moved);
        }
    }

    #[test]
    fn conditional_type_and_trait_authority_is_refused_without_item_macros() {
        let conditional_type = concat!(
            "#[cfg(feature = \"left\")]\nstruct Token;\n",
            "#[cfg(not(feature = \"left\"))]\nstruct Token;\n",
            "pub fn semantic_tag(_: Token) {}\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            conditional_type,
            &RustSourceIndex::new(conditional_type),
            "semantic_tag",
        )
        .expect_err("cfg-alternative types are not unique runtime authority");
        assert!(error.contains("conditional or ambiguous"), "{error}");

        let conditional_trait = concat!(
            "#[cfg(feature = \"left\")]\ntrait Policy { const LIMIT: usize; }\n",
            "#[cfg(not(feature = \"left\"))]\ntrait Policy { const LIMIT: usize; }\n",
            "pub fn semantic_tag() -> usize { Policy::LIMIT }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            conditional_trait,
            &RustSourceIndex::new(conditional_trait),
            "semantic_tag",
        )
        .expect_err("cfg-alternative trait parents cannot authorize associated values");
        assert!(error.contains("not direct source authority"), "{error}");
    }

    #[test]
    #[allow(clippy::too_many_lines)] // Type captures, selector order, and textual visibility form one macro-resolution matrix.
    fn local_macro_arguments_and_visibility_are_occurrence_exact() {
        let type_argument = |value: usize| {
            format!(
                "const T: usize = {value}; \
                 macro_rules! type_only {{ ($ty:ty) => {{ 0usize }}; }} \
                 pub fn semantic_tag<T>() -> usize {{ type_only!(T) }}\n"
            )
        };
        let baseline_source = type_argument(1);
        let moved_source = type_argument(2);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "semantic_tag",
        )
        .expect("whole ty capture is Type namespace");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "semantic_tag",
        )
        .expect("moved unrelated same-spelled const");
        assert_eq!(baseline, moved);

        let impl_type_argument = |value: usize| {
            format!(
                "const T: usize = {value}; struct W<T>(T); \
                 macro_rules! type_only {{ ($ty:ty) => {{ 0usize }}; }} \
                 impl<T> W<T> {{ pub fn semantic_tag() -> usize {{ type_only!(T) }} }}\n"
            )
        };
        let baseline_source = impl_type_argument(1);
        let moved_source = impl_type_argument(2);
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "W::semantic_tag",
        )
        .expect("impl generic passed through whole ty capture");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "W::semantic_tag",
        )
        .expect("moved unrelated impl-generic-spelled const");
        assert_eq!(baseline, moved);

        for reached_helper in [
            |value| {
                format!(
                    "fn helper() -> usize {{ {value} }} \
                     macro_rules! dispatch {{ ($callback:ident) => {{ $callback() }}; (helper) => {{ 0 }}; }} \
                     pub fn semantic_tag() -> usize {{ dispatch!(helper) }}\n"
                )
            },
            |value| {
                format!(
                    "fn tag() -> usize {{ {value} }} \
                     macro_rules! dispatch {{ (tag $callback:ident) => {{ $callback() }}; }} \
                     pub fn semantic_tag() -> usize {{ dispatch!(tag tag) }}\n"
                )
            },
        ] {
            let baseline_source = reached_helper(1);
            let moved_source = reached_helper(2);
            let baseline = normalized_rust_schema_authority_with_index(
                &baseline_source,
                &RustSourceIndex::new(&baseline_source),
                "semantic_tag",
            )
            .expect("dynamic macro argument reaches its helper");
            let moved = normalized_rust_schema_authority_with_index(
                &moved_source,
                &RustSourceIndex::new(&moved_source),
                "semantic_tag",
            )
            .expect("moved dynamically reached helper");
            assert_ne!(baseline, moved);
        }

        let later_builtin_shadow = |body: &str| {
            format!(
                "macro_rules! call {{ () => {{ stringify!(stable) }}; }} \
                 pub fn semantic_tag() -> &'static str {{ call!() }} \
                 macro_rules! stringify {{ ($x:ident) => {{ \"{body}\" }}; }}\n"
            )
        };
        let baseline_source = later_builtin_shadow("later-a");
        let moved_source = later_builtin_shadow("later-b");
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "semantic_tag",
        )
        .expect("later local stringify does not shadow the builtin yet");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "semantic_tag",
        )
        .expect("moved later unused stringify definition");
        assert_eq!(baseline, moved);

        let visible_local_shadow = |body: &str| {
            format!(
                "macro_rules! stringify {{ ($x:ident) => {{ \"{body}\" }}; }} \
                 macro_rules! call {{ () => {{ stringify!(stable) }}; }} \
                 pub fn semantic_tag() -> &'static str {{ call!() }}\n"
            )
        };
        let baseline_source = visible_local_shadow("before-a");
        let moved_source = visible_local_shadow("before-b");
        let baseline = normalized_rust_schema_authority_with_index(
            &baseline_source,
            &RustSourceIndex::new(&baseline_source),
            "semantic_tag",
        )
        .expect("visible local stringify is source authority");
        let moved = normalized_rust_schema_authority_with_index(
            &moved_source,
            &RustSourceIndex::new(&moved_source),
            "semantic_tag",
        )
        .expect("moved visible local stringify");
        assert_ne!(baseline, moved);
    }

    #[test]
    fn trait_dispatching_toolchain_macros_are_not_blanket_authority() {
        for source in [
            "pub fn semantic_tag() -> String { format!(\"{}\", 1u64) }\n",
            "pub fn semantic_tag() { assert_eq!(1u64, 1u64); }\n",
            "pub fn semantic_tag() { let _ = vec![1u64; 2]; }\n",
        ] {
            let error = normalized_rust_schema_authority_with_index(
                source,
                &RustSourceIndex::new(source),
                "semantic_tag",
            )
            .expect_err("trait-dispatching macro requires shape-specific authority proof");
            assert!(error.contains("unresolved bare macro"), "{error}");
        }

        for source in [
            "pub fn semantic_tag() -> &'static str { stringify!(stable) }\n",
            "pub fn semantic_tag() -> &'static str { concat!(\"sta\", \"ble\") }\n",
        ] {
            normalized_rust_schema_authority_with_index(
                source,
                &RustSourceIndex::new(source),
                "semantic_tag",
            )
            .expect("source-closed literal/token-text macro remains toolchain-bound");
        }
    }

    #[test]
    fn implementation_header_dependencies_fail_closed_until_they_join_authority() {
        let imported_bound = concat!(
            "mod dep { pub trait Bound {} } use dep::Bound; struct W<T>(T); ",
            "impl<T: Bound> W<T> { pub fn semantic_tag(&self) -> usize { 0 } }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            imported_bound,
            &RustSourceIndex::new(imported_bound),
            "W::semantic_tag",
        )
        .expect_err("an imported impl bound is not framed source authority");
        assert!(error.contains("imported or external-source"), "{error}");

        for source in [
            concat!(
                "mod dep { pub trait Bound {} } struct W<T>(T); ",
                "impl<T: dep::Bound> W<T> { pub fn semantic_tag(&self) -> usize { 0 } }\n",
            ),
            concat!(
                "trait Bound {} struct W<T>(T); ",
                "impl<T> W<T> where T: Bound { pub fn semantic_tag(&self) -> usize { 0 } }\n",
            ),
            concat!(
                "mod dep { pub struct Token; } struct W<T>(T); ",
                "impl W<dep::Token> { pub fn semantic_tag(&self) -> usize { 0 } }\n",
            ),
            concat!(
                "const LIMIT: usize = 7; struct W<const N: usize>; ",
                "impl W<{ LIMIT }> { pub fn semantic_tag(&self) -> usize { 0 } }\n",
            ),
        ] {
            normalized_rust_schema_authority_with_index(
                source,
                &RustSourceIndex::new(source),
                "W::semantic_tag",
            )
            .expect_err("additional impl-header authority must move the closure or be refused");
        }

        let conditional_bound = concat!(
            "#[cfg(feature = \"left\")]\ntrait Bound {}\n",
            "#[cfg(not(feature = \"left\"))]\ntrait Bound {}\nstruct W<T>(T); ",
            "impl<T: Bound> W<T> { pub fn semantic_tag(&self) -> usize { 0 } }\n",
        );
        let error = normalized_rust_schema_authority_with_index(
            conditional_bound,
            &RustSourceIndex::new(conditional_bound),
            "W::semantic_tag",
        )
        .expect_err("conditional local impl bound is not unique authority");
        assert!(error.contains("conditional or ambiguous local"), "{error}");

        let direct = "struct W<T>(T); impl<T> W<T> { pub fn semantic_tag(&self) -> usize { 0 } }\n";
        normalized_rust_schema_authority_with_index(
            direct,
            &RustSourceIndex::new(direct),
            "W::semantic_tag",
        )
        .expect("owner plus declared generic require no extra header authority");
    }

    #[test]
    fn raw_module_and_implementation_owners_are_never_truncated() {
        for source in [
            "mod r#type { pub fn semantic_tag() -> usize { 7 } }\n",
            "struct r#type; impl r#type { pub fn semantic_tag() -> usize { 7 } }\n",
        ] {
            let index = RustSourceIndex::new(source);
            assert!(
                !index.functions.contains_key("r::semantic_tag"),
                "raw owners must not manufacture canonical owner r"
            );
            normalized_rust_schema_authority_with_index(source, &index, "r::semantic_tag")
                .expect_err("false canonical path for a raw owner must be refused");
        }
    }

    #[test]
    fn implementation_index_rejects_non_item_and_non_path_owners() {
        let type_position = concat!(
            "trait Policy {}\n",
            "fn argument(_: impl Policy) { const LIMIT: usize = 7; let _ = LIMIT; }\n",
            "fn returned() -> impl Policy { const LIMIT: usize = 8; todo!() }\n",
        );
        let index = RustSourceIndex::new(type_position);
        assert!(!index.values.contains_key("Policy::LIMIT"));
        assert!(!index.functions.contains_key("Policy::returned"));

        let reference_owner = concat!(
            "trait Policy { fn semantic_tag(&self) -> usize; } struct Witness;\n",
            "impl<'a> Policy for &'a Witness { fn semantic_tag(&self) -> usize { 7 } }\n",
        );
        let index = RustSourceIndex::new(reference_owner);
        assert!(!index.functions.contains_key("a::semantic_tag"));
        assert!(!index.functions.contains_key("Witness::semantic_tag"));

        let dyn_owner = concat!(
            "trait Policy { fn semantic_tag(&self) -> usize; } trait Other {}\n",
            "impl Policy for dyn Other { fn semantic_tag(&self) -> usize { 7 } }\n",
        );
        let index = RustSourceIndex::new(dyn_owner);
        assert!(!index.functions.contains_key("dyn::semantic_tag"));

        let higher_ranked_where = concat!(
            "trait Policy { fn semantic_tag(&self) -> usize; } struct Witness<T>(T);\n",
            "impl<T> Policy for Witness<T> where T: for<'a> Fn(&'a str) { ",
            "fn semantic_tag(&self) -> usize { 7 } }\n",
        );
        let index = RustSourceIndex::new(higher_ranked_where);
        assert!(index.functions.contains_key("Witness::semantic_tag"));

        for qualified_owner in [
            "mod model { pub struct Witness; } impl model :: Witness { pub fn semantic_tag() -> usize { 7 } }\n",
            "mod model { pub struct Witness; } impl model/*comment*/::Witness { pub fn semantic_tag() -> usize { 7 } }\n",
        ] {
            let index = RustSourceIndex::new(qualified_owner);
            assert!(index.functions.contains_key("model::Witness::semantic_tag"));
            assert!(!index.functions.contains_key("model::semantic_tag"));
        }

        let generic_operators = concat!(
            "trait Gate<const B: bool> {} struct Witness<F>(F);\n",
            "impl<F: Gate<{ 1 < 2 }> + Fn() -> bool> Witness<F> { ",
            "fn semantic_tag(&self) -> usize { 7 } }\n",
        );
        let index = RustSourceIndex::new(generic_operators);
        assert!(index.functions.contains_key("Witness::semantic_tag"));
        assert!(!index.functions.contains_key("bool::semantic_tag"));
    }

    #[test]
    fn cross_kind_dependency_cycles_terminate() {
        let source = concat!(
            "const ENTRY: fn() -> usize = helper;\n",
            "fn helper() -> usize { ENTRY() }\n",
            "macro_rules! first { () => { second!() }; }\n",
            "macro_rules! second { () => { first!() }; }\n",
            "pub fn semantic_tag() -> usize { let _never_expand = stringify!(first!()); ENTRY() }\n",
        );
        normalized_rust_schema_authority_with_index(
            source,
            &RustSourceIndex::new(source),
            "semantic_tag",
        )
        .expect("finite cross-kind source cycles must converge without recursion");
    }

    #[test]
    fn cross_file_qualified_schema_callee_movement_changes_fingerprint() {
        let root = fixture_root("cross-file-qualified-function-movement");
        let helper_path = root.join("crates/shared/src/schema.rs");
        std::fs::create_dir_all(helper_path.parent().expect("helper parent"))
            .expect("helper directory");
        let owner = identity_source_with_schema_functions(
            "mini:qualified-function",
            "crates/shared/src/schema.rs#semantic_tag",
        );
        let source = |value: u64| {
            format!(
                "mod helpers {{ pub fn nested() -> u64 {{ {value} }} }}\npub fn semantic_tag() -> u64 {{ helpers::nested() }}\n"
            )
        };
        std::fs::write(&helper_path, source(1)).expect("baseline qualified helper");
        let baseline = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner.clone())]);
        std::fs::write(&helper_path, source(2)).expect("moved qualified helper");
        let moved = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner)]);
        assert_ne!(
            baseline[0].schema_fingerprint, moved[0].schema_fingerprint,
            "a qualified file-local callee must remain in exact function authority"
        );
    }

    #[test]
    fn exact_function_authority_refuses_an_unindexed_unicode_helper() {
        let root = fixture_root("cross-file-unicode-function-helper");
        let helper_path = root.join("crates/shared/src/schema.rs");
        std::fs::create_dir_all(helper_path.parent().expect("helper parent"))
            .expect("helper directory");
        let owner = identity_source_with_schema_functions(
            "mini:unicode-function-helper",
            "crates/shared/src/schema.rs#semantic_tag",
        );
        std::fs::write(
            &helper_path,
            "fn 验证() -> u64 { 1 }\npub fn semantic_tag() -> u64 { 验证() }\n",
        )
        .expect("Unicode helper source");
        let (declarations, violations) = declaration_blocks("crates/mini/src/lib.rs", &owner);
        assert!(violations.is_empty());
        let error = identity_schema_base_hash(&root, &declarations[0], &owner, &[])
            .expect_err("an unindexed Unicode helper must fail closed");
        assert!(error.contains("non-ASCII identifier"), "{error}");
    }

    #[test]
    fn missing_and_ambiguous_schema_functions_are_refused() {
        let root = fixture_root("invalid-schema-functions");
        let helper_path = root.join("crates/shared/src/schema.rs");
        std::fs::create_dir_all(helper_path.parent().expect("helper parent"))
            .expect("helper directory");
        std::fs::write(&helper_path, "pub fn present() {}\n").expect("present helper");

        let missing_source = identity_source_with_schema_functions(
            "mini:missing-function",
            "crates/shared/src/schema.rs#missing",
        );
        let (missing, missing_parse_violations) =
            declaration_blocks("crates/mini/src/lib.rs", &missing_source);
        assert!(missing_parse_violations.is_empty());
        let missing_error = identity_schema_base_hash(&root, &missing[0], &missing_source, &[])
            .expect_err("missing schema function must fail closed");
        assert!(missing_error.contains("found 0"), "{missing_error}");

        let qualified_missing_source = identity_source_with_schema_functions(
            "mini:missing-qualified-function",
            "crates/shared/src/schema.rs#Missing::method",
        );
        let (qualified_missing, qualified_violations) =
            declaration_blocks("crates/mini/src/lib.rs", &qualified_missing_source);
        assert!(qualified_violations.is_empty());
        let qualified_error =
            identity_schema_base_hash(&root, &qualified_missing[0], &qualified_missing_source, &[])
                .expect_err("missing qualified method must retain function diagnostics");
        assert!(
            qualified_error.contains("function \"Missing::method\"")
                && qualified_error.contains("found 0"),
            "{qualified_error}"
        );

        std::fs::write(
            &helper_path,
            concat!(
                "#[cfg(feature = \"left\")]\n",
                "pub fn helper() { let _ = 1_u64; }\n",
                "#[cfg(not(feature = \"left\"))]\n",
                "pub fn helper() { let _ = 2_u64; }\n",
            ),
        )
        .expect("ambiguous helpers");
        let ambiguous_source = identity_source_with_schema_functions(
            "mini:ambiguous-function",
            "crates/shared/src/schema.rs#helper",
        );
        let (ambiguous, ambiguous_parse_violations) =
            declaration_blocks("crates/mini/src/lib.rs", &ambiguous_source);
        assert!(ambiguous_parse_violations.is_empty());
        let ambiguous_error =
            identity_schema_base_hash(&root, &ambiguous[0], &ambiguous_source, &[])
                .expect_err("cfg-alternative schema functions must be ambiguous");
        assert!(ambiguous_error.contains("found 2"), "{ambiguous_error}");
    }

    #[test]
    #[allow(clippy::too_many_lines)] // The macro refusal matrix shares one exact authority contract.
    fn missing_attributed_nested_and_ambiguous_schema_macros_are_refused() {
        let root = fixture_root("invalid-schema-macros");
        let helper_path = root.join("crates/shared/src/schema.rs");
        std::fs::create_dir_all(helper_path.parent().expect("helper parent"))
            .expect("helper directory");
        let owner = identity_source_with_schema_functions(
            "mini:invalid-macro",
            "crates/shared/src/schema.rs#stable_id",
        );

        std::fs::write(&helper_path, "pub const UNRELATED: u8 = 1;\n")
            .expect("missing macro source");
        let (missing, violations) = declaration_blocks("crates/mini/src/lib.rs", &owner);
        assert!(violations.is_empty());
        let missing_error = identity_schema_base_hash(&root, &missing[0], &owner, &[])
            .expect_err("missing schema macro must fail closed");
        assert!(
            missing_error.contains("exactly one source definition; found 0"),
            "{missing_error}"
        );

        std::fs::write(
            &helper_path,
            "#[cfg(feature = \"optional\")]\nmacro_rules! stable_id { () => { 1 }; }\n",
        )
        .expect("cfg-only macro source");
        let cfg_error = identity_schema_base_hash(&root, &missing[0], &owner, &[])
            .expect_err("cfg-only schema macro must fail closed");
        assert!(cfg_error.contains("attribute-free"), "{cfg_error}");

        std::fs::write(
            &helper_path,
            concat!(
                "#[cfg(feature = \"optional\")] /* same-line decoy */ ",
                "macro_rules! stable_id { () => {}; }\n",
                "stable_id!();\n",
            ),
        )
        .expect("same-line attributed macro source");
        let same_line_cfg = identity_schema_base_hash(&root, &missing[0], &owner, &[])
            .expect_err("same-line cfg plus comment must not hide the macro attribute");
        assert!(same_line_cfg.contains("attribute-free"), "{same_line_cfg}");

        std::fs::write(
            &helper_path,
            "mod nested { macro_rules! stable_id { () => {}; } stable_id!(); }\n",
        )
        .expect("nested-only macro source");
        let nested_error = identity_schema_base_hash(&root, &missing[0], &owner, &[])
            .expect_err("nested schema macro must not satisfy a bare external authority");
        assert!(
            nested_error.contains("lexical-root macro_rules definition"),
            "{nested_error}"
        );

        std::fs::write(
            &helper_path,
            "macro_rules! stable_id { () => {}; }\nstable_id!();\nmod nested { macro_rules! stable_id { () => {}; } }\n",
        )
        .expect("ambiguous macro source");
        let ambiguous_error = identity_schema_base_hash(&root, &missing[0], &owner, &[])
            .expect_err("ambiguous schema macros must fail closed");
        assert!(
            ambiguous_error.contains("exactly one source definition; found 2"),
            "{ambiguous_error}"
        );

        std::fs::write(
            &helper_path,
            concat!(
                "emit!(macro_rules! stable_id { () => {}; });\n",
                "stable_id!();\n",
            ),
        )
        .expect("macro-generated nested definition");
        let generated_definition = identity_schema_base_hash(&root, &missing[0], &owner, &[])
            .expect_err("a macro definition inside another token tree is not root authority");
        assert!(
            generated_definition.contains("lexical-root macro_rules definition"),
            "{generated_definition}"
        );

        std::fs::write(
            &helper_path,
            concat!(
                "#![allow(dead_code)]\n",
                "macro_rules! stable_id { () => {}; }\n",
                "stable_id!();\n",
            ),
        )
        .expect("crate-inner attribute before root macro");
        let inner_baseline = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner.clone())]);
        assert_eq!(
            inner_baseline.len(),
            1,
            "crate-inner attributes are not item cfg"
        );
        std::fs::write(
            &helper_path,
            concat!(
                "#![allow(unused_variables)]\n",
                "macro_rules! stable_id { () => {}; }\n",
                "stable_id!();\n",
            ),
        )
        .expect("moved nonconditional root inner attribute");
        let inner_moved = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner.clone())]);
        assert_ne!(
            inner_baseline[0].schema_fingerprint, inner_moved[0].schema_fingerprint,
            "accepted root inner attributes must remain part of external authority"
        );

        std::fs::write(
            &helper_path,
            concat!(
                "#![cfg(feature = \"optional\")]\n",
                "macro_rules! stable_id { () => {}; }\n",
                "stable_id!();\n",
            ),
        )
        .expect("conditional root inner attribute");
        let (declarations, violations) = declaration_blocks("crates/mini/src/lib.rs", &owner);
        assert!(violations.is_empty());
        let conditional_inner = identity_schema_base_hash(&root, &declarations[0], &owner, &[])
            .expect_err("conditional root inner attribute must fail closed");
        assert!(
            conditional_inner.contains("conditional root inner attribute"),
            "{conditional_inner}"
        );

        std::fs::write(
            &helper_path,
            concat!(
                "#![cfg_attr(feature = \"optional\", allow(dead_code))]\n",
                "macro_rules! stable_id { () => {}; }\n",
                "stable_id!();\n",
            ),
        )
        .expect("conditional cfg_attr root inner attribute");
        let conditional_inner = identity_schema_base_hash(&root, &declarations[0], &owner, &[])
            .expect_err("conditional root cfg_attr must fail closed");
        assert!(
            conditional_inner.contains("conditional root inner attribute"),
            "{conditional_inner}"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)] // Root completeness and byte mutations are one authority matrix.
    fn schema_macro_invocations_are_root_complete_and_fingerprint_exact_bytes() {
        let root = fixture_root("cross-file-macro-invocations");
        let helper_path = root.join("crates/shared/src/schema.rs");
        std::fs::create_dir_all(helper_path.parent().expect("helper parent"))
            .expect("helper directory");
        let owner = identity_source_with_schema_functions(
            "mini:macro-invocations",
            "crates/shared/src/schema.rs#stable_id",
        );

        std::fs::write(
            &helper_path,
            "macro_rules! stable_id { ($name:ident) => { struct $name; }; }\nstable_id!(First);\n",
        )
        .expect("baseline macro invocation");
        let baseline = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner.clone())]);
        std::fs::write(
            &helper_path,
            "macro_rules! stable_id { ($name:ident) => { struct $name; }; }\nstable_id!(Second);\n",
        )
        .expect("moved macro invocation");
        let moved = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner.clone())]);
        assert_ne!(
            baseline[0].schema_fingerprint, moved[0].schema_fingerprint,
            "changing which generated type receives the implementation must move authority"
        );

        std::fs::write(
            &helper_path,
            "macro_rules! stable_id { ($name:ident) => { struct $name; }; }\n",
        )
        .expect("missing macro invocation");
        let (declarations, violations) = declaration_blocks("crates/mini/src/lib.rs", &owner);
        assert!(violations.is_empty());
        let missing = identity_schema_base_hash(&root, &declarations[0], &owner, &[])
            .expect_err("an uninvoked macro cannot prove generated implementation authority");
        assert!(missing.contains("at least one"), "{missing}");

        std::fs::write(
            &helper_path,
            concat!(
                "macro_rules! stable_id { ($name:ident) => { struct $name; }; }\n",
                "stable_id!(Root);\n",
                "mod nested { stable_id!(Nested); }\n",
            ),
        )
        .expect("partially nested macro invocations");
        let nested = identity_schema_base_hash(&root, &declarations[0], &owner, &[])
            .expect_err("one root invocation must not mask a moved nested invocation");
        assert!(nested.contains("non-root invocation"), "{nested}");

        std::fs::write(
            &helper_path,
            concat!(
                "macro_rules! stable_id { ($name:ident) => { struct $name; }; }\n",
                "#[cfg(feature = \"optional\")]\n",
                "stable_id!(Conditional);\n",
            ),
        )
        .expect("cfg-dependent macro invocation");
        let cfg = identity_schema_base_hash(&root, &declarations[0], &owner, &[])
            .expect_err("cfg-dependent macro invocation must fail closed");
        assert!(cfg.contains("cfg-dependent invocation"), "{cfg}");

        std::fs::write(
            &helper_path,
            concat!(
                "macro_rules! stable_id { ($name:ident) => { struct $name; }; }\n",
                "other::stable_id!(Qualified);\n",
            ),
        )
        .expect("qualified same-named macro invocation");
        let qualified = identity_schema_base_hash(&root, &declarations[0], &owner, &[])
            .expect_err("bare authority must not absorb a same-named qualified macro");
        assert!(qualified.contains("qualified invocation"), "{qualified}");

        std::fs::write(
            &helper_path,
            concat!(
                "stable_id!(BeforeDefinition);\n",
                "macro_rules! stable_id { ($name:ident) => { struct $name; }; }\n",
                "stable_id!(AfterDefinition);\n",
            ),
        )
        .expect("invocation before local macro definition");
        let before_definition = identity_schema_base_hash(&root, &declarations[0], &owner, &[])
            .expect_err("pre-definition invocation cannot prove local macro linkage");
        assert!(
            before_definition.contains("before its local definition"),
            "{before_definition}"
        );

        std::fs::write(
            &helper_path,
            concat!(
                "macro_rules! stable_id { () => { 1usize }; }\n",
                "const VALUE: usize = stable_id!();\n",
            ),
        )
        .expect("expression-position macro invocation");
        let expression = identity_schema_base_hash(&root, &declarations[0], &owner, &[])
            .expect_err("expression-position call cannot prove item-generating authority");
        assert!(expression.contains("expression-position"), "{expression}");

        std::fs::write(
            &helper_path,
            concat!(
                "macro_rules! stable_id { ($name:ident) => { struct $name; }; }\n",
                "stable_id!(MissingTerminator)\n",
            ),
        )
        .expect("unterminated parenthesized item macro");
        let unterminated = identity_schema_base_hash(&root, &declarations[0], &owner, &[])
            .expect_err("parenthesized item macro must retain its terminator");
        assert!(
            unterminated.contains("trailing semicolon"),
            "{unterminated}"
        );
    }

    #[test]
    fn schema_macro_helper_and_constant_movement_changes_fingerprint() {
        let root = fixture_root("cross-file-macro-helper-closure");
        let helper_path = root.join("crates/shared/src/schema.rs");
        std::fs::create_dir_all(helper_path.parent().expect("helper parent"))
            .expect("helper directory");
        let owner = identity_source_with_schema_functions(
            "mini:macro-helper",
            "crates/shared/src/schema.rs#stable_id",
        );
        let source = |limit: usize| {
            format!(
                "const ID_LIMIT: usize = {limit};\nfn validate_id(value: &str) -> usize {{ let _ = value; ID_LIMIT }}\nmacro_rules! stable_id {{ ($name:ident) => {{ impl $name {{ fn accepted_limit(value: &str) -> usize {{ validate_id(value) }} }} }}; }}\nstable_id!(DemoId);\n"
            )
        };
        std::fs::write(&helper_path, source(8)).expect("baseline macro helper closure");
        let baseline = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner.clone())]);
        std::fs::write(&helper_path, source(9)).expect("moved macro helper constant");
        let moved = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner)]);
        assert_ne!(
            baseline[0].schema_fingerprint, moved[0].schema_fingerprint,
            "macro-reachable helper constants must remain implementation authority"
        );
        assert_eq!(
            baseline[0].byte_schema_fingerprint, moved[0].byte_schema_fingerprint,
            "external macro implementation movement must not invent a wire migration"
        );
    }

    #[test]
    fn schema_macro_invocation_helper_and_constant_arguments_join_the_closure() {
        let root = fixture_root("cross-file-macro-invocation-helper-closure");
        let helper_path = root.join("crates/shared/src/schema.rs");
        std::fs::create_dir_all(helper_path.parent().expect("helper parent"))
            .expect("helper directory");
        let owner = identity_source_with_schema_functions(
            "mini:macro-invocation-helper",
            "crates/shared/src/schema.rs#stable_id",
        );
        let source = |limit: usize, accepted: bool| {
            format!(
                "const ID_LIMIT: usize = {limit};\nfn validate_id(value: &str, limit: usize) -> bool {{ let _ = (value, limit); {accepted} }}\nmacro_rules! stable_id {{ ($validator:ident, $limit:ident, $name:ident) => {{ impl $name {{ fn accepts(value: &str) -> bool {{ $validator(value, $limit) }} }} }}; }}\nstable_id!(validate_id, ID_LIMIT, DemoId);\n"
            )
        };
        std::fs::write(&helper_path, source(8, true)).expect("baseline invocation closure");
        let baseline = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner.clone())]);
        std::fs::write(&helper_path, source(8, false)).expect("moved invocation helper");
        let moved_helper = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner.clone())]);
        assert_ne!(
            baseline[0].schema_fingerprint, moved_helper[0].schema_fingerprint,
            "a helper supplied only at an invocation must remain authority"
        );

        std::fs::write(&helper_path, source(9, false)).expect("moved invocation constant");
        let moved_constant = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner)]);
        assert_ne!(
            moved_helper[0].schema_fingerprint, moved_constant[0].schema_fingerprint,
            "a constant supplied only at an invocation must remain authority"
        );
    }

    #[test]
    fn schema_macro_qualified_helper_argument_joins_the_closure() {
        let root = fixture_root("cross-file-macro-qualified-helper-closure");
        let helper_path = root.join("crates/shared/src/schema.rs");
        std::fs::create_dir_all(helper_path.parent().expect("helper parent"))
            .expect("helper directory");
        let owner = identity_source_with_schema_functions(
            "mini:macro-qualified-helper",
            "crates/shared/src/schema.rs#stable_id",
        );
        let source = |accepted: bool| {
            format!(
                "mod helpers {{ pub fn validate_id(value: &str) -> bool {{ let _ = value; {accepted} }} }}\nmacro_rules! stable_id {{ ($validator:path, $name:ident) => {{ impl $name {{ fn accepts(value: &str) -> bool {{ $validator(value) }} }} }}; }}\nstable_id!(helpers::validate_id, DemoId);\n"
            )
        };
        std::fs::write(&helper_path, source(true)).expect("baseline qualified helper");
        let baseline = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner.clone())]);
        std::fs::write(&helper_path, source(false)).expect("moved qualified helper");
        let moved = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner)]);
        assert_ne!(
            baseline[0].schema_fingerprint, moved[0].schema_fingerprint,
            "a qualified file-local helper passed to the macro must remain authority"
        );
    }

    #[test]
    fn schema_macro_refuses_unindexed_unicode_and_nested_macro_helpers() {
        let root = fixture_root("cross-file-macro-unsupported-helper-closure");
        let helper_path = root.join("crates/shared/src/schema.rs");
        std::fs::create_dir_all(helper_path.parent().expect("helper parent"))
            .expect("helper directory");
        let owner = identity_source_with_schema_functions(
            "mini:macro-unsupported-helper",
            "crates/shared/src/schema.rs#stable_id",
        );
        let (declarations, violations) = declaration_blocks("crates/mini/src/lib.rs", &owner);
        assert!(violations.is_empty());

        std::fs::write(
            &helper_path,
            "fn 验证(value: &str) -> bool { let _ = value; true }\nmacro_rules! stable_id { ($name:ident) => { impl $name { fn accepts(value: &str) -> bool { 验证(value) } } }; }\nstable_id!(Demo);\n",
        )
        .expect("Unicode helper source");
        let unicode = identity_schema_base_hash(&root, &declarations[0], &owner, &[])
            .expect_err("an unindexed Unicode helper must fail closed");
        assert!(unicode.contains("non-ASCII identifier"), "{unicode}");

        std::fs::write(
            &helper_path,
            "macro_rules! helper { ($name:ident) => { struct $name; }; }\nmacro_rules! stable_id { ($name:ident) => { helper!($name); }; }\nstable_id!(Demo);\n",
        )
        .expect("nested local helper macro source");
        let nested = identity_schema_base_hash(&root, &declarations[0], &owner, &[])
            .expect_err("an unbound file-local helper macro must fail closed");
        assert!(nested.contains("nested macro authority"), "{nested}");

        std::fs::write(
            &helper_path,
            "macro_rules! r#type { ($name:ident) => { struct $name; }; }\nmacro_rules! stable_id { ($name:ident) => { r#type!($name); }; }\nstable_id!(Demo);\n",
        )
        .expect("raw-named nested local helper macro source");
        let raw = identity_schema_base_hash(&root, &declarations[0], &owner, &[])
            .expect_err("a raw-identifier helper macro must fail closed");
        assert!(raw.contains("raw identifier"), "{raw}");
    }

    #[test]
    fn macro_matcher_token_boundaries_do_not_collide() {
        let root = fixture_root("cross-file-macro-token-boundaries");
        let helper_path = root.join("crates/shared/src/schema.rs");
        std::fs::create_dir_all(helper_path.parent().expect("helper parent"))
            .expect("helper directory");
        let owner = identity_source_with_schema_functions(
            "mini:macro-token-boundaries",
            "crates/shared/src/schema.rs#stable_id",
        );
        std::fs::write(
            &helper_path,
            "macro_rules! stable_id { (foo bar) => {}; }\nstable_id!(foo bar);\n",
        )
        .expect("separated matcher tokens");
        let separated = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner.clone())]);
        std::fs::write(
            &helper_path,
            "macro_rules! stable_id { (foobar) => {}; }\nstable_id!(foo bar);\n",
        )
        .expect("joined matcher token");
        let joined = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner)]);
        assert_ne!(
            separated[0].schema_fingerprint, joined[0].schema_fingerprint,
            "macro token streams separated only by trivia must not normalize to one authority"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)] // Generated-token collision cases must stay visibly comparable.
    fn generated_function_tokens_do_not_preempt_macro_authority() {
        let root = fixture_root("cross-file-generated-function-token");
        let helper_path = root.join("crates/shared/src/schema.rs");
        std::fs::create_dir_all(helper_path.parent().expect("helper parent"))
            .expect("helper directory");
        let owner = identity_source_with_schema_functions(
            "mini:generated-function-token",
            "crates/shared/src/schema.rs#stable_id",
        );
        std::fs::write(
            &helper_path,
            "macro_rules! stable_id { ($name:ident) => { fn stable_id() { let _ = stringify!($name); } }; }\nstable_id!(Demo);\n",
        )
        .expect("macro containing same-named generated function");
        let resolved = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner)]);
        assert_eq!(resolved.len(), 1);

        let owner = identity_source_with_schema_functions(
            "mini:generated-function-unicode-digit-invocation-token",
            "crates/shared/src/schema.rs#stable_id",
        );
        std::fs::write(
            &helper_path,
            concat!(
                "macro_rules! 生成2 { ($($tokens:tt)*) => {}; }\n",
                "生成2!(fn stable_id() {});\n",
                "macro_rules! stable_id { ($name:ident) => { struct $name; }; }\n",
                "stable_id!(Demo);\n",
            ),
        )
        .expect("same-named generated function in a Unicode-plus-digit invocation");
        let resolved = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner)]);
        assert_eq!(resolved.len(), 1);

        let owner = identity_source_with_schema_functions(
            "mini:generated-function-invocation-token",
            "crates/shared/src/schema.rs#stable_id",
        );
        std::fs::write(
            &helper_path,
            concat!(
                "macro_rules! emit { ($($tokens:tt)*) => {}; }\n",
                "emit!(fn stable_id() {});\n",
                "macro_rules! stable_id { ($name:ident) => { struct $name; }; }\n",
                "stable_id!(Demo);\n",
            ),
        )
        .expect("same-named generated function in another macro invocation");
        let resolved = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner)]);
        assert_eq!(resolved.len(), 1);

        let owner = identity_source_with_schema_functions(
            "mini:generated-function-unicode-invocation-token",
            "crates/shared/src/schema.rs#stable_id",
        );
        std::fs::write(
            &helper_path,
            concat!(
                "macro_rules! 生成 { ($($tokens:tt)*) => {}; }\n",
                "生成!(fn stable_id() {});\n",
                "macro_rules! stable_id { ($name:ident) => { struct $name; }; }\n",
                "stable_id!(Demo);\n",
            ),
        )
        .expect("same-named generated function in a Unicode macro invocation");
        let resolved = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner)]);
        assert_eq!(resolved.len(), 1);

        for (label, emitter) in [
            (
                "parenthesized",
                "macro_rules! emit ( () => { fn stable_id() {} }; );\n",
            ),
            (
                "bracketed",
                "macro_rules! emit [ () => { fn stable_id() {} }; ];\n",
            ),
        ] {
            let owner = identity_source_with_schema_functions(
                &format!("mini:generated-function-{label}-definition"),
                "crates/shared/src/schema.rs#stable_id",
            );
            std::fs::write(
                &helper_path,
                format!(
                    "{emitter}macro_rules! stable_id {{ ($name:ident) => {{ struct $name; }}; }}\nstable_id!(Demo);\n"
                ),
            )
            .expect("generated function in alternate-delimiter macro definition");
            let resolved = resolved_fixture(&root, [("crates/mini/src/lib.rs", owner)]);
            assert_eq!(resolved.len(), 1, "{label} emitter definition");
        }

        let owner = identity_source_with_schema_functions(
            "mini:generated-constant-invocation-token",
            "crates/shared/src/schema.rs#stable_id",
        );
        std::fs::write(
            &helper_path,
            concat!(
                "macro_rules! emit { ($($tokens:tt)*) => {}; }\n",
                "emit!(const ID_LIMIT: usize = 8);\n",
                "macro_rules! stable_id { () => { const _: usize = ID_LIMIT; }; }\n",
                "stable_id!();\n",
            ),
        )
        .expect("generated constant in another macro invocation");
        let (declarations, violations) = declaration_blocks("crates/mini/src/lib.rs", &owner);
        assert!(violations.is_empty());
        let generated_constant = identity_schema_base_hash(&root, &declarations[0], &owner, &[])
            .expect_err("generated constant cannot satisfy source authority");
        assert!(
            generated_constant.contains("source-level constant; found 0"),
            "{generated_constant}"
        );

        let owner = identity_source_with_schema_functions(
            "mini:generated-constant-unicode-invocation-token",
            "crates/shared/src/schema.rs#stable_id",
        );
        std::fs::write(
            &helper_path,
            concat!(
                "macro_rules! 生成 { ($($tokens:tt)*) => {}; }\n",
                "生成!(const ID_LIMIT: usize = 8);\n",
                "macro_rules! stable_id { () => { const _: usize = ID_LIMIT; }; }\n",
                "stable_id!();\n",
            ),
        )
        .expect("generated constant in a Unicode macro invocation");
        let (declarations, violations) = declaration_blocks("crates/mini/src/lib.rs", &owner);
        assert!(violations.is_empty());
        let generated_constant = identity_schema_base_hash(&root, &declarations[0], &owner, &[])
            .expect_err("Unicode-generated constant cannot satisfy source authority");
        assert!(
            generated_constant.contains("source-level constant; found 0"),
            "{generated_constant}"
        );

        let owner = identity_source_with_schema_functions(
            "mini:generated-constant-unicode-digit-invocation-token",
            "crates/shared/src/schema.rs#stable_id",
        );
        std::fs::write(
            &helper_path,
            concat!(
                "macro_rules! 生成2 { ($($tokens:tt)*) => {}; }\n",
                "生成2!(const ID_LIMIT: usize = 8);\n",
                "macro_rules! stable_id { () => { const _: usize = ID_LIMIT; }; }\n",
                "stable_id!();\n",
            ),
        )
        .expect("generated constant in a Unicode-plus-digit macro invocation");
        let (declarations, violations) = declaration_blocks("crates/mini/src/lib.rs", &owner);
        assert!(violations.is_empty());
        let generated_constant = identity_schema_base_hash(&root, &declarations[0], &owner, &[])
            .expect_err("Unicode-plus-digit generated constant cannot satisfy source authority");
        assert!(
            generated_constant.contains("source-level constant; found 0"),
            "{generated_constant}"
        );
    }

    #[test]
    fn same_version_schema_constant_movement_changes_fingerprint() {
        let root = fixture_root("constant-movement");
        let baseline_source = identity_source("mini:constant", "none", 1);
        let baseline =
            resolved_fixture(&root, [("crates/mini/src/lib.rs", baseline_source.clone())]);
        let moved = resolved_fixture(
            &root,
            [(
                "crates/mini/src/lib.rs",
                identity_source("mini:constant", "none", 2),
            )],
        );
        assert_eq!(baseline[0].version, moved[0].version);
        assert_ne!(
            baseline[0].schema_fingerprint, moved[0].schema_fingerprint,
            "same-version schema constant movement must change the final fingerprint"
        );
        assert_ne!(
            baseline[0].byte_schema_fingerprint, moved[0].byte_schema_fingerprint,
            "wire-relevant constant values are version-ratcheted"
        );
        let moved_type = resolved_fixture(
            &root,
            [(
                "crates/mini/src/lib.rs",
                baseline_source.replace("MINI_TAG: u8 = 1", "MINI_TAG: u16 = 1"),
            )],
        );
        assert_ne!(
            baseline[0].byte_schema_fingerprint, moved_type[0].byte_schema_fingerprint,
            "wire-relevant constant types are version-ratcheted even when the RHS is unchanged"
        );
    }

    #[test]
    fn mutation_evidence_body_movement_changes_fingerprint() {
        let root = fixture_root("mutation-evidence-movement");
        let baseline_source = identity_source("mini:mutation-evidence", "none", 1);
        let moved_source = baseline_source.replacen(
            "fn mutation_a() { assert_eq!(1_u8, 1_u8); }",
            "fn mutation_a() { assert_ne!(1_u8, 2_u8); }",
            1,
        );
        let baseline = resolved_fixture(&root, [("crates/mini/src/lib.rs", baseline_source)]);
        let moved = resolved_fixture(&root, [("crates/mini/src/lib.rs", moved_source)]);
        assert_ne!(
            baseline[0].schema_fingerprint, moved[0].schema_fingerprint,
            "mutation evidence is part of the retained schema proof"
        );
        assert_eq!(
            baseline[0].byte_schema_fingerprint, moved[0].byte_schema_fingerprint,
            "evidence-test repairs are tracked without changing the byte schema"
        );
    }

    #[test]
    fn same_field_name_with_moved_source_type_changes_fingerprint() {
        let root = fixture_root("source-field-type-movement");
        let baseline_source = identity_source("mini:source-type", "none", 1);
        let moved_source = baseline_source.replacen("pub a: u64", "pub a: u32", 1);
        let baseline = resolved_fixture(&root, [("crates/mini/src/lib.rs", baseline_source)]);
        let moved = resolved_fixture(&root, [("crates/mini/src/lib.rs", moved_source)]);
        assert_ne!(
            baseline[0].schema_fingerprint, moved[0].schema_fingerprint,
            "source field type movement must not retain an identity fingerprint"
        );
        assert_ne!(
            baseline[0].byte_schema_fingerprint, moved[0].byte_schema_fingerprint,
            "source field type movement changes the declared byte-schema surface"
        );
    }

    #[test]
    fn moved_source_generic_header_changes_fingerprint() {
        let root = fixture_root("source-generic-header-movement");
        let baseline_source = identity_source("mini:source-header", "none", 1);
        let moved_source =
            baseline_source.replacen("pub struct Mini {", "pub struct Mini<T = u64> {", 1);
        let baseline = resolved_fixture(&root, [("crates/mini/src/lib.rs", baseline_source)]);
        let moved = resolved_fixture(&root, [("crates/mini/src/lib.rs", moved_source)]);
        assert_ne!(
            baseline[0].schema_fingerprint, moved[0].schema_fingerprint,
            "source generic/default movement must not retain an identity fingerprint"
        );
    }

    #[test]
    fn same_version_dependency_movement_changes_transitive_fingerprint() {
        let root = fixture_root("dependency-movement");
        let baseline = resolved_fixture(
            &root,
            [
                (
                    "crates/base/src/lib.rs",
                    identity_source("mini:base", "none", 1),
                ),
                (
                    "crates/dependent/src/lib.rs",
                    identity_source("mini:dependent", "mini:base", 1),
                ),
            ],
        );
        let moved = resolved_fixture(
            &root,
            [
                (
                    "crates/base/src/lib.rs",
                    identity_source("mini:base", "none", 2),
                ),
                (
                    "crates/dependent/src/lib.rs",
                    identity_source("mini:dependent", "mini:base", 1),
                ),
            ],
        );
        let baseline_dependent = baseline
            .iter()
            .find(|declaration| declaration.id == "mini:dependent")
            .expect("baseline dependent");
        let moved_dependent = moved
            .iter()
            .find(|declaration| declaration.id == "mini:dependent")
            .expect("moved dependent");
        assert_eq!(baseline_dependent.version, moved_dependent.version);
        assert_ne!(
            baseline_dependent.schema_fingerprint, moved_dependent.schema_fingerprint,
            "dependency movement must propagate into the dependent final fingerprint"
        );
        assert_ne!(
            baseline_dependent.byte_schema_fingerprint, moved_dependent.byte_schema_fingerprint,
            "dependency byte-schema movement must propagate transitively"
        );
    }

    #[test]
    fn missing_cycle_and_self_dependencies_are_refused() {
        let root = fixture_root("invalid-dependencies");
        let mut missing = vec![fixture_declaration(
            &root,
            "crates/dependent/src/lib.rs",
            &identity_source("mini:dependent", "mini:missing", 1),
        )];
        let missing_violations = resolve_schema_fingerprints(&mut missing);
        assert!(
            missing_violations
                .iter()
                .any(|violation| violation.detail.contains("does not exist")),
            "{missing_violations:?}"
        );

        let mut cycle = vec![
            fixture_declaration(
                &root,
                "crates/a/src/lib.rs",
                &identity_source("mini:a", "mini:b", 1),
            ),
            fixture_declaration(
                &root,
                "crates/b/src/lib.rs",
                &identity_source("mini:b", "mini:a", 1),
            ),
        ];
        let cycle_violations = resolve_schema_fingerprints(&mut cycle);
        assert!(
            cycle_violations
                .iter()
                .any(|violation| violation.detail.contains("cycle is forbidden")),
            "{cycle_violations:?}"
        );

        let (_, self_violations) = declaration_blocks(
            "crates/self/src/lib.rs",
            &identity_source("mini:self", "mini:self", 1),
        );
        assert!(
            self_violations
                .iter()
                .any(|violation| violation.detail.contains("self-dependency")),
            "{self_violations:?}"
        );
    }

    #[test]
    fn two_signal_discovery_rejects_unowned_rust_and_embedded_python_producers() {
        let hashed = discover_rust_candidates(
            "crates/demo/src/lib.rs",
            r#"
fn persist_receipt(ledger: &mut Ledger, payload: &[u8]) {
    let root = hash_domain("demo", payload);
    ledger.insert(root, payload);
}
"#,
        );
        assert_eq!(hashed.len(), 1, "hash-domain ledger producer is discovered");

        let canonical = discover_rust_candidates(
            "crates/demo/src/cache.rs",
            r#"
fn remember(cache: &mut Cache, value: Value) {
    let canonical_key = value.to_canonical_bytes();
    cache.insert(canonical_key, value);
}
"#,
        );
        assert_eq!(
            canonical.len(),
            1,
            "canonical cache-key producer is discovered"
        );

        let python = discover_script_candidates(
            "scripts/ci/snapshot.sh",
            r#"
snapshot_identity() {
  python3 <<'PY'
import hashlib
import pathlib
IDENTITY_DOMAIN = "org.frankensim.ci.snapshot.v1"
digest = hashlib.sha256(IDENTITY_DOMAIN.encode() + b"payload").hexdigest()
pathlib.Path("snapshot.json").write_text(digest)
PY
}
"#,
        );
        assert_eq!(python.len(), 1, "embedded Python snapshot is discovered");
        assert_eq!(python[0].symbol, "snapshot_identity");

        let manifest = AuthorityManifest {
            required_ids: BTreeSet::new(),
            external_owners: Vec::new(),
            exemptions: Vec::new(),
        };
        for candidates in [&hashed, &canonical, &python] {
            let violations =
                authority_violations_against(Path::new("."), &[], &manifest, candidates);
            assert!(
                violations
                    .iter()
                    .any(|violation| violation.detail.contains("is unregistered")),
                "{violations:?}"
            );
        }
    }

    #[test]
    fn mathematical_process_local_and_pid_log_names_are_not_authorities() {
        let candidates = discover_rust_candidates(
            "crates/demo/src/lib.rs",
            r#"
fn additive_identity() -> i64 { 0 }
fn process_local_identity() {
    let _state = std::collections::hash_map::DefaultHasher::new();
}
fn diagnostic_identity_log_path() -> String {
    format!("diagnostic-{}.log", std::process::id())
}
fn classify_demo_identity_fields(value: &Demo) {
    let Demo { identity: _ } = value;
}
fn unrelated_storage(ledger: &mut Ledger) {
    ledger.insert("ordinary", 1);
}
#[cfg(test)]
mod tests {
    fn gemm_identity(cache: &mut Cache) {
        cache.save("test-only-canonical-identity");
    }
}
"#,
        );
        assert!(candidates.is_empty(), "{candidates:?}");
    }

    #[test]
    fn duplicate_method_candidates_keep_their_qualified_owner() {
        let candidates = discover_rust_candidates(
            "crates/demo/src/policy.rs",
            r#"
trait Verify { fn verify(&self) -> Decision; }
struct DenyA;
struct DenyB;
impl Verify for DenyA {
    fn verify(&self) -> Decision {
        VerificationDecision::reject(hash_domain("deny-a", b"sentinel"))
    }
}
impl Verify for DenyB {
    fn verify(&self) -> Decision {
        VerificationDecision::reject(hash_domain("deny-b", b"sentinel"))
    }
}
"#,
        );
        assert_eq!(
            candidates
                .iter()
                .map(|candidate| candidate.symbol.as_str())
                .collect::<BTreeSet<_>>(),
            BTreeSet::from(["DenyA::verify", "DenyB::verify"])
        );
        assert!(!authority_target_matches(
            &candidates[0],
            "crates/demo/src/policy.rs",
            "verify"
        ));
    }

    #[test]
    fn array_signatures_and_one_line_generic_impls_keep_their_owner() {
        let source = r#"
struct ArrayOwner<const N: usize>;
impl<const N: usize> ArrayOwner<{ N }> { fn persist_identity<const M: usize>(cache: &mut Cache, payload: &[u8; M]) -> [u8; M] { let digest = hash_domain("array", payload); cache.insert(digest, payload); *payload } }
"#;
        let body = function_body(source, "ArrayOwner::persist_identity")
            .expect("array semicolons and const generics do not terminate the signature");
        assert!(body.contains("cache.insert"));
        let candidates = discover_rust_candidates("crates/demo/src/array.rs", source);
        assert_eq!(
            candidates
                .iter()
                .map(|candidate| candidate.symbol.as_str())
                .collect::<Vec<_>>(),
            vec!["ArrayOwner::persist_identity"]
        );
    }

    #[test]
    fn unrelated_module_sink_does_not_promote_a_pure_identity_helper() {
        let candidates = discover_rust_candidates(
            "crates/demo/src/modules.rs",
            r#"
mod pure {
    fn canonical_identity(payload: &[u8]) -> Digest {
        hash_domain("pure", payload)
    }
}
mod storage {
    fn remember_unrelated(cache: &mut Cache, value: Value) {
        cache.insert("ordinary", value);
    }
}
"#,
        );
        assert!(candidates.is_empty(), "{candidates:?}");
    }

    #[test]
    fn python_function_sinks_are_scoped_to_their_exact_definition() {
        let candidates = discover_script_candidates(
            "scripts/proof.py",
            r#"
def pure_snapshot_identity(payload):
    return hashlib.sha256(payload).hexdigest()

def write_unrelated(payload):
    pathlib.Path("ordinary.txt").write_text(payload)
"#,
        );
        assert!(candidates.is_empty(), "{candidates:?}");
    }

    #[test]
    fn external_owner_must_match_an_independently_discovered_producer() {
        let root = fixture_root("external-owner-independent-discovery");
        let path = root.join("crates/demo/src/lib.rs");
        std::fs::create_dir_all(path.parent().expect("demo parent")).expect("demo directory");
        std::fs::write(&path, "fn producer() { let _ = 1_u8; }\n").expect("producer source");
        let manifest = AuthorityManifest {
            required_ids: BTreeSet::from(["demo:producer".to_string()]),
            external_owners: vec![ExternalOwner {
                id: "demo:producer".to_string(),
                path: "crates/demo/src/lib.rs".to_string(),
                symbol: "producer".to_string(),
                version: 1,
                domain: "org.frankensim.demo.producer.v1".to_string(),
                authorities: BTreeSet::new(),
                rust_source_unit: false,
            }],
            exemptions: Vec::new(),
        };
        let violations = authority_violations_against(&root, &[], &manifest, &[]);
        assert!(
            violations.iter().any(|violation| violation
                .detail
                .contains("matches 0 independently discovered producers")),
            "{violations:?}"
        );
    }

    #[test]
    fn registered_child_helper_exemption_requires_and_accepts_its_parent() {
        let root = fixture_root("registered-child-authority");
        let path = root.join("crates/demo/src/lib.rs");
        std::fs::create_dir_all(path.parent().expect("demo parent")).expect("demo directory");
        let source = r#"
fn parent(cache: &mut Cache, value: Value) {
    let canonical_key = value.to_canonical_bytes();
    let digest = child(&canonical_key);
    cache.insert(digest, value);
}
fn child(payload: &[u8]) -> Digest {
    hash_domain("demo-child", payload)
}
"#;
        std::fs::write(&path, source).expect("authority source");
        let candidates = discover_rust_candidates("crates/demo/src/lib.rs", source);
        assert_eq!(candidates.len(), 1, "{candidates:?}");
        assert_eq!(candidates[0].symbol, "parent");
        let manifest = AuthorityManifest {
            required_ids: BTreeSet::from(["demo:parent".to_string()]),
            external_owners: vec![ExternalOwner {
                id: "demo:parent".to_string(),
                path: "crates/demo/src/lib.rs".to_string(),
                symbol: "parent".to_string(),
                version: 1,
                domain: "org.frankensim.demo.parent.v1".to_string(),
                authorities: BTreeSet::new(),
                rust_source_unit: false,
            }],
            exemptions: vec![IdentityExemption {
                path: "crates/demo/src/lib.rs".to_string(),
                symbol: "child".to_string(),
                reason: "child-digest-helper".to_string(),
                covered_by: "demo:parent".to_string(),
            }],
        };
        let violations = authority_violations_against(&root, &[], &manifest, &candidates);
        assert!(violations.is_empty(), "{violations:?}");

        let mut unparented = manifest.clone();
        unparented.exemptions[0].covered_by = "none".to_string();
        let violations = authority_violations_against(&root, &[], &unparented, &candidates);
        assert!(
            violations
                .iter()
                .any(|violation| violation.detail.contains("must name a registered parent")),
            "{violations:?}"
        );

        let mut misclassified = manifest;
        misclassified.exemptions[0].reason = "identity-consumer-not-producer".to_string();
        let violations = authority_violations_against(&root, &[], &misclassified, &candidates);
        assert!(
            violations
                .iter()
                .any(|violation| violation.detail.contains("may not name parent")),
            "{violations:?}"
        );
    }

    #[test]
    fn unratified_candidate_identity_is_explicitly_non_authoritative() {
        let root = fixture_root("unratified-candidate-identity");
        let path = root.join("crates/demo/src/lib.rs");
        std::fs::create_dir_all(path.parent().expect("demo parent")).expect("demo directory");
        let tracking_issue = "frankensim-demo.1";
        let source = r#"
fn admit_candidate_receipt(cache: &mut Cache, value: Value) {
    // frankensim-unratified-candidate-identity:frankensim-demo.1:admit_candidate_receipt
    let receipt_identity = value.to_canonical_bytes();
    cache.insert(receipt_identity, value);
}
"#;
        std::fs::write(&path, source).expect("candidate source");
        let beads = root.join(".beads/issues.jsonl");
        std::fs::create_dir_all(beads.parent().expect("beads parent")).expect("beads directory");
        std::fs::write(
            &beads,
            format!(
                "{{\"id\":\"{tracking_issue}\",\"status\":\"open\",\"title\":\"Ratify demo identity\"}}\n"
            ),
        )
        .expect("open tracking bead");
        let candidates = discover_rust_candidates("crates/demo/src/lib.rs", source);
        assert_eq!(candidates.len(), 1, "{candidates:?}");
        assert_eq!(candidates[0].symbol, "admit_candidate_receipt");

        let manifest = AuthorityManifest {
            required_ids: BTreeSet::new(),
            external_owners: Vec::new(),
            exemptions: vec![IdentityExemption {
                path: "crates/demo/src/lib.rs".to_string(),
                symbol: "admit_candidate_receipt".to_string(),
                reason: format!("unratified-candidate-identity@{tracking_issue}"),
                covered_by: "none".to_string(),
            }],
        };
        let violations = authority_violations_against(&root, &[], &manifest, &candidates);
        assert!(violations.is_empty(), "{violations:?}");
        assert!(
            manifest.required_ids.is_empty(),
            "candidate grammar must not become a required authority by exemption",
        );

        let prefix_collision = source.replace(
            ":admit_candidate_receipt\n",
            ":admit_candidate_receipt_extended\n",
        );
        std::fs::write(&path, prefix_collision).expect("prefix-collision source marker");
        let violations = authority_violations_against(&root, &[], &manifest, &candidates);
        assert!(
            violations.iter().any(|violation| violation
                .detail
                .contains("requires exactly one standalone Rust line-comment no-claim marker")),
            "a longer symbol must not satisfy the exact marker boundary: {violations:?}",
        );
        std::fs::write(&path, source).expect("restore exact source marker");

        let marker =
            "// frankensim-unratified-candidate-identity:frankensim-demo.1:admit_candidate_receipt";
        let source_without_marker = source.replace(&format!("    {marker}\n"), "");
        let raw_literal_decoy =
            format!("const MARKER_DECOY: &str = r#\"\n{marker}\n\"#;\n{source_without_marker}");
        std::fs::write(&path, raw_literal_decoy).expect("raw-string marker decoy");
        let violations = authority_violations_against(&root, &[], &manifest, &candidates);
        assert!(
            violations.iter().any(|violation| violation
                .detail
                .contains("found 1 exact physical lines source-wide and target-first=false")),
            "a raw-string line must not masquerade as a Rust comment token: {violations:?}",
        );

        let block_comment_decoy = format!("/*\n{marker}\n*/\n{source_without_marker}");
        std::fs::write(&path, block_comment_decoy).expect("block-comment marker decoy");
        let violations = authority_violations_against(&root, &[], &manifest, &candidates);
        assert!(
            violations.iter().any(|violation| violation
                .detail
                .contains("found 1 exact physical lines source-wide and target-first=false")),
            "a line inside a block comment must not masquerade as a line-comment token: {violations:?}",
        );

        let unrelated_function_decoy =
            format!("fn unrelated() {{\n    {marker}\n}}\n{source_without_marker}");
        std::fs::write(&path, unrelated_function_decoy).expect("unrelated-function marker decoy");
        let violations = authority_violations_against(&root, &[], &manifest, &candidates);
        assert!(
            violations.iter().any(|violation| violation
                .detail
                .contains("found 1 exact physical lines source-wide and target-first=false")),
            "a marker in another function must not authorize the candidate target: {violations:?}",
        );
        std::fs::write(&path, source).expect("restore target-bound source marker");

        std::fs::write(
            &beads,
            format!(
                concat!(
                    "{{\"id\":\"{tracking_issue}\",\"status\":\"in_progress\",\"title\":\"Ratify demo identity\"}}\n",
                    "{{\"id\":\"frankensim-demo\\u002e1\",\"status\":\"closed\",\"title\":\"Escaped duplicate\"}}\n",
                ),
                tracking_issue = tracking_issue,
            ),
        )
        .expect("escaped duplicate tracking beads");
        let violations = authority_violations_against(&root, &[], &manifest, &candidates);
        assert!(
            violations
                .iter()
                .any(|violation| violation.detail.contains("appears more than once")),
            "JSON escapes must not hide a duplicate terminal tracker: {violations:?}",
        );

        std::fs::write(
            &beads,
            concat!(
                r#"{"id":"frankensim-demo\u002e1","status":"cl\u006fsed","title":"Escaped terminal"}"#,
                "\n",
            ),
        )
        .expect("escaped terminal tracking bead");
        let violations = authority_violations_against(&root, &[], &manifest, &candidates);
        assert!(
            violations.iter().any(|violation| violation
                .detail
                .contains("terminal or non-actionable (\"closed\")")),
            "a singly encoded terminal tracker must fail after ID and status decoding: {violations:?}",
        );

        let detailed_open_row = format!(
            "{{\"id\":\"{tracking_issue}\",\"status\":\"open\",\"description\":\"{}\"}}\n",
            "x".repeat(64 * 1024),
        );
        std::fs::write(&beads, detailed_open_row).expect("detailed open tracking row");
        let violations = authority_violations_against(&root, &[], &manifest, &candidates);
        assert!(
            violations.is_empty(),
            "a bounded detailed Bead row must not inherit the Cargo parser's smaller string cap: {violations:?}",
        );

        let oversized_row = format!(
            "{{\"id\":\"unrelated\",\"status\":\"open\",\"padding\":\"{}\"}}\n",
            "x".repeat(1024 * 1024),
        );
        std::fs::write(&beads, oversized_row).expect("oversized tracking row");
        let violations = authority_violations_against(&root, &[], &manifest, &candidates);
        assert!(
            violations
                .iter()
                .any(|violation| violation.detail.contains("row 1 above 1048576 bytes")),
            "the streaming reader must reject a row before growing past its cap: {violations:?}",
        );

        std::fs::write(
            &beads,
            format!(
                "{{\"id\":\"{tracking_issue}\",\"status\":\"closed\",\"title\":\"Ratify demo identity\"}}\n"
            ),
        )
        .expect("closed tracking bead");
        let violations = authority_violations_against(&root, &[], &manifest, &candidates);
        assert!(
            violations.iter().any(|violation| violation
                .detail
                .contains("replace the candidate exemption with governed authority")),
            "closing the ratification blocker must invalidate the exemption: {violations:?}",
        );

        std::fs::write(
            &beads,
            format!(
                "{{\"id\":\"{tracking_issue}\",\"status\":\"in_progress\",\"title\":\"Ratify demo identity\"}}\n"
            ),
        )
        .expect("in-progress tracking bead");
        let mut falsely_parented = manifest;
        falsely_parented.exemptions[0].covered_by = "demo:future-authority".to_string();
        let violations = authority_violations_against(&root, &[], &falsely_parented, &candidates);
        assert!(
            violations
                .iter()
                .any(|violation| violation.detail.contains("may not name parent")),
            "an unratified candidate may not borrow authority from a future owner: {violations:?}",
        );
    }

    #[cfg(unix)]
    #[test]
    fn unratified_candidate_tracker_rejects_symlinked_beads_parent() {
        use std::os::unix::fs::symlink;

        let root = fixture_root("unratified-candidate-symlink-parent");
        let actual = root.join("actual-beads");
        std::fs::create_dir_all(&actual).expect("actual Beads directory");
        std::fs::write(
            actual.join("issues.jsonl"),
            "{\"id\":\"frankensim-demo.1\",\"status\":\"open\"}\n",
        )
        .expect("actual Beads tracker");
        symlink("actual-beads", root.join(".beads")).expect("symlinked Beads parent");

        let error = tracking_bead_is_nonterminal(&root, "frankensim-demo.1")
            .expect_err("a symlinked Beads parent must fail closed");
        assert!(
            error.contains("traverses symlink component"),
            "unexpected symlink refusal: {error}",
        );
    }

    #[test]
    fn stale_and_missing_exemption_targets_fail_closed() {
        let root = fixture_root("stale-authority-exemptions");
        let path = root.join("crates/demo/src/lib.rs");
        std::fs::create_dir_all(path.parent().expect("demo parent")).expect("demo directory");
        std::fs::write(&path, "fn harmless() {}\n").expect("stale source");
        let manifest = AuthorityManifest {
            required_ids: BTreeSet::from(["demo:missing".to_string()]),
            external_owners: Vec::new(),
            exemptions: vec![
                IdentityExemption {
                    path: "crates/demo/src/lib.rs".to_string(),
                    symbol: "harmless".to_string(),
                    reason: "diagnostic-only".to_string(),
                    covered_by: "none".to_string(),
                },
                IdentityExemption {
                    path: "crates/demo/src/lib.rs".to_string(),
                    symbol: "missing".to_string(),
                    reason: "diagnostic-only".to_string(),
                    covered_by: "none".to_string(),
                },
            ],
        };
        let violations = authority_violations_against(&root, &[], &manifest, &[]);
        assert!(
            violations
                .iter()
                .any(|violation| violation.detail.contains("demo:missing")
                    && violation.detail.contains("no owner declaration")),
            "{violations:?}"
        );
        assert!(
            violations
                .iter()
                .any(|violation| violation.detail.contains("harmless is stale")),
            "{violations:?}"
        );
        assert!(
            violations
                .iter()
                .any(|violation| violation.detail.contains("missing is invalid")),
            "{violations:?}"
        );
    }

    #[test]
    fn reasoned_external_exclusion_requires_one_exact_nonmovement_test() {
        let source = owner_source("", "a", "a:crates/mini/src/lib.rs#mutation_a")
            .replace(
                "\"excluded_fields=none\"",
                "\"excluded_fields=runtime.pid:diagnostic-envelope-only\"",
            )
            .replace(
                "\"nonsemantic_mutations=none\"",
                "\"nonsemantic_mutations=runtime.pid:crates/mini/src/lib.rs#external_pid_does_not_move\"",
            )
            .replace(
                "#[test]\nfn version_refuses() { assert_eq!(MINI_VERSION, 1); }",
                "#[test]\nfn external_pid_does_not_move() { assert!(true); }\n#[test]\nfn version_refuses() { assert_eq!(MINI_VERSION, 1); }",
            );
        let root = seed_fixture("reasoned-external-exclusion", &source, 1);
        let (_, violations) = load_declarations(&root);
        assert!(violations.is_empty(), "{violations:?}");

        let missing = source.replace(
            "\"nonsemantic_mutations=runtime.pid:crates/mini/src/lib.rs#external_pid_does_not_move\"",
            "\"nonsemantic_mutations=none\"",
        );
        let root = seed_fixture("reasoned-external-exclusion-missing", &missing, 1);
        let (_, violations) = load_declarations(&root);
        assert!(
            violations.iter().any(|violation| violation
                .detail
                .contains("runtime.pid\" has no non-movement test")),
            "{violations:?}"
        );
    }

    #[test]
    fn seeded_unclassified_field_is_named() {
        let source = owner_source("pub b: u64,", "a", "a:crates/mini/src/lib.rs#mutation_a");
        let root = seed_fixture("unclassified", &source, 1);
        let (_, violations) = load_declarations(&root);
        assert!(
            violations.iter().any(|violation| violation
                .detail
                .contains("unclassified source field Mini.b")),
            "{violations:?}"
        );
    }

    #[test]
    fn seeded_missing_mutation_is_named() {
        let source = owner_source("", "a,b", "a:crates/mini/src/lib.rs#mutation_a");
        let root = seed_fixture("missing-mutation", &source, 1);
        let (_, violations) = load_declarations(&root);
        assert!(
            violations.iter().any(|violation| violation
                .detail
                .contains("semantic field \"b\" has no mutation")),
            "{violations:?}"
        );
    }

    #[test]
    fn stale_generated_bytes_and_coupling_version_are_refused() {
        let source = owner_source("", "a", "a:crates/mini/src/lib.rs#mutation_a");
        let stale_root = seed_fixture("stale", &source, 1);
        std::fs::write(stale_root.join(REGISTRY_FILE), "stale\n").expect("stale registry");
        assert!(
            check_identities(&stale_root)
                .iter()
                .any(|violation| violation.detail.contains("stale at byte"))
        );

        let coupling_root = seed_fixture("coupling", &source, 2);
        let (_, violations) = load_declarations(&coupling_root);
        assert!(
            violations
                .iter()
                .any(|violation| violation.detail.contains("version: 2")),
            "{violations:?}"
        );

        let missing_root = seed_fixture("missing-coupling", &source, 1);
        std::fs::write(
            missing_root.join("golden-couplings.json"),
            concat!(
                "{\n",
                "\"schema\": \"frankensim-golden-couplings-v1\",\n",
                "\"note\": \"fixture\",\n",
                "\"surfaces\": [\n],\n",
                "\"goldens\": [\n]\n",
                "}\n",
            ),
        )
        .expect("missing coupling fixture");
        let (_, violations) = load_declarations(&missing_root);
        assert!(
            violations.iter().any(|violation| {
                violation.detail.contains("add exact row")
                    && violation.detail.contains("\"schema_fingerprint\"")
            }),
            "missing coupling diagnostics must be directly actionable: {violations:?}"
        );
    }

    #[test]
    fn nested_module_reimport_does_not_shadow_root_const_authority() {
        // The planner/gemm-tune gate failures: a tests module re-imports
        // the crate's own root consts with `use super::...`, and the old
        // tail-match poison refused every such bare-symbol lookup.
        let reimporting_source = concat!(
            "pub const SWEEP_SEED: [usize; 2] = [16, 32];\n",
            "mod probe_tests {\n",
            "    use super::SWEEP_SEED;\n",
            "}\n",
        );
        let index = RustSourceIndex::new(reimporting_source);
        assert_eq!(
            runtime_source_const_declarations_with_index(
                &reimporting_source,
                "SWEEP_SEED",
                &index,
            )
            .len(),
            1,
            "a nested-module `use super::` re-import must not shadow the root const"
        );

        // A file-root unqualified import binding the exact same name stays
        // refused: text inspection cannot prove which root-scope binding
        // wins, so resolution remains fail-closed there.
        let shadowing_source = concat!("use foreign::SWEEP_DUP;\n", "const SWEEP_DUP: u8 = 3;\n",);
        let index = RustSourceIndex::new(shadowing_source);
        assert_eq!(
            runtime_source_const_declarations_with_index(&shadowing_source, "SWEEP_DUP", &index,)
                .len(),
            0,
            "a root-scope import sharing the symbol must keep refusing"
        );
    }
}
