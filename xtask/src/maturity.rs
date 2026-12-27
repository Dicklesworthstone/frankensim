//! Capability maturity registry check (bead
//! `frankensim-extreal-program-f85xj.16.1`).
//!
//! "Is this capability experimental, verified, integrated, validated, or
//! supported?" had no queryable answer: status lived in README prose, CONTRACT
//! no-claim sections, and folklore. `capability-maturity.json` records the
//! answer and this check keeps the record honest:
//!
//! 1. the registry parses, matches its schema, and every entry is well formed;
//! 2. every evidence ref RESOLVES — the registry may not cite a test, contract,
//!    lane, or document that does not exist;
//! 3. each level's own evidence bar is met (see `docs/MATURITY_LEVELS.md`);
//! 4. PROMOTIONS since the last committed registry are surfaced as policy
//!    notes, because bead `.2.3`'s claim-integrity gate consumes exactly that
//!    signal;
//! 5. DEMOTIONS are always allowed and merely logged.
//!
//! The asymmetry in (4)/(5) is deliberate. Lowering a claim is how the registry
//! stays truthful, so it must never be procedurally harder than raising one; a
//! system that resists demotion accumulates false claims by construction.
//!
//! What this check does NOT do: judge whether a cited test actually exercises
//! the capability, or whether a level is deserved. It proves the paperwork is
//! present and internally consistent. Claiming more would make this check
//! itself a claim-integrity defect.

use crate::depgraph::{JsonParser, JsonValue};
use crate::{PolicyNote, Violation};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

pub const REGISTRY_FILE: &str = "capability-maturity.json";
const REGISTRY_SCHEMA: &str = "frankensim-capability-maturity-v1";
const SPINE_E2E_RECEIPT_SCHEMA: &str = "frankensim-spine-e2e-receipt-v1";
const LEVEL_C_RECEIPTS_FILE: &str = "data/vv-corpus/level-c/receipts-v1.jsonl";
const LEVEL_C_RECEIPT_SCHEMA: &str = "frankensim.level-c-validation-receipt.v1";
const PIRES_FONSECA_DATASET_ID: &str = "pires-fonseca-2024-flat-strip-fins";
const PIRES_FONSECA_DIGITIZED_TSV: &str = "data/vv-corpus/level-c/pires-fonseca-2024/digitized.tsv";
const PIRES_FONSECA_REQUIRED_RE: [u32; 4] = [820, 1200, 1600, 2000];
const PIRES_FONSECA_MAX_GRID_DRIFT: f64 = 0.005;
const PIRES_FONSECA_MAX_ENERGY_RESIDUAL: f64 = 1.0e-10;
const KNOWN_RED_FILE: &str = "data/vv-corpus/level-c/known-red-comparisons.json";
const KNOWN_RED_SCHEMA: &str = "frankensim.known-red-comparisons.v1";
const CHECK: &str = "capability-maturity";
const LEVELS: [&str; 5] = ["L1", "L2", "L3", "L4", "L5"];
const README_MATRIX_BEGIN: &str = "<!-- BEGIN GENERATED FRANKENSIM CAPABILITY MATRIX -->";
const README_MATRIX_END: &str = "<!-- END GENERATED FRANKENSIM CAPABILITY MATRIX -->";

/// Evidence kinds and how the check resolves them against the tree.
/// File-backed refs (`test`, `contract`, `lane`, `doc`, `receipt`) resolve to
/// paths in `resolve_refs`; dataset-id `corpus` refs resolve mechanically
/// against `data/vv-corpus/level-c/receipts-v1.jsonl` at L4+ in
/// `check_level_bars` (bead `frankensim-rc-1109-root-3gc12.14.3`).
const RESOLVABLE_KINDS: [&str; 5] = ["test", "contract", "lane", "doc", "receipt"];
const RECORDED_ONLY_KINDS: [&str; 1] = ["corpus"];

pub struct MaturityReport {
    pub violations: Vec<Violation>,
    pub decisions: Vec<PolicyNote>,
}

fn violation(entity: &str, detail: String) -> Violation {
    Violation {
        check: CHECK,
        crate_name: entity.to_string(),
        detail,
    }
}

fn note(entity: &str, verdict: &'static str, detail: String) -> PolicyNote {
    PolicyNote {
        check: CHECK,
        crate_name: entity.to_string(),
        verdict,
        detail,
    }
}

fn obj(value: &JsonValue) -> Option<&BTreeMap<String, JsonValue>> {
    match value {
        JsonValue::Object(map) => Some(map),
        _ => None,
    }
}

fn arr(value: &JsonValue) -> Option<&[JsonValue]> {
    match value {
        JsonValue::Array(items) => Some(items),
        _ => None,
    }
}

fn text(value: &JsonValue) -> Option<&str> {
    match value {
        JsonValue::String(s) => Some(s.as_str()),
        _ => None,
    }
}

fn flag(value: &JsonValue) -> Option<bool> {
    match value {
        JsonValue::Bool(b) => Some(*b),
        _ => None,
    }
}

fn number(value: &JsonValue) -> Option<f64> {
    match value {
        JsonValue::Number(raw) => raw.parse::<f64>().ok().filter(|v| v.is_finite()),
        _ => None,
    }
}

fn is_hex64(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn field<'a>(map: &'a BTreeMap<String, JsonValue>, key: &str) -> Option<&'a JsonValue> {
    map.get(key)
}

/// `YYYY-MM-DD`, validated structurally (no calendar arithmetic: the check
/// stays deterministic and wall-clock-free so `check-all` output does not
/// change with the date).
fn is_iso_date(value: &str) -> bool {
    let bytes = value.as_bytes();
    bytes.len() == 10
        && bytes[4] == b'-'
        && bytes[7] == b'-'
        && bytes
            .iter()
            .enumerate()
            .all(|(index, byte)| matches!(index, 4 | 7) || byte.is_ascii_digit())
}

fn level_index(level: &str) -> Option<usize> {
    LEVELS.iter().position(|candidate| *candidate == level)
}

/// Ordinal of a level name, for callers comparing two levels. `None` for an
/// unrecognized name — the caller must treat that as "cannot compare", never
/// as "equal".
pub fn level_rank(level: &str) -> Option<usize> {
    level_index(level)
}

/// The registry's levels now and as last committed, plus each capability's
/// crate scope. The claim-integrity promotion gate (bead `.2.3`) consumes this
/// to decide which capabilities are being promoted and what a defect must
/// overlap to block one.
pub struct CapabilityLevels {
    pub current: BTreeMap<String, String>,
    pub committed: BTreeMap<String, String>,
    pub crates: BTreeMap<String, BTreeSet<String>>,
}

/// Pull `(id -> level)` and `(id -> crate scopes)` out of a registry document.
/// Structural defects are the business of `check_maturity`; this extraction
/// simply skips what it cannot read, because the gate must not double-report
/// the registry's own validity problems.
fn levels_and_scopes(
    source: &str,
) -> (BTreeMap<String, String>, BTreeMap<String, BTreeSet<String>>) {
    let mut levels = BTreeMap::new();
    let mut scopes = BTreeMap::new();
    let Ok(parsed) = JsonParser::new(source).finish() else {
        return (levels, scopes);
    };
    let Some(items) = obj(&parsed)
        .and_then(|map| field(map, "capabilities"))
        .and_then(arr)
    else {
        return (levels, scopes);
    };
    for item in items {
        let Some(map) = obj(item) else { continue };
        let (Some(id), Some(level)) = (
            field(map, "id").and_then(text),
            field(map, "level").and_then(text),
        ) else {
            continue;
        };
        levels.insert(id.to_string(), level.to_string());
        let crates = field(map, "crates")
            .and_then(arr)
            .map(|items| items.iter().filter_map(text).map(str::to_string).collect())
            .unwrap_or_default();
        scopes.insert(id.to_string(), crates);
    }
    (levels, scopes)
}

/// Read the working registry and its last committed state.
///
/// A missing committed predecessor is not an error: the registry is new, so
/// nothing in it is a promotion. An unreadable working registry IS an error,
/// because a gate that cannot see the levels must refuse rather than conclude
/// that nothing is being promoted.
pub fn capability_levels(root: &Path) -> Result<CapabilityLevels, String> {
    let source = std::fs::read_to_string(root.join(REGISTRY_FILE)).map_err(|error| {
        format!(
            "{REGISTRY_FILE} is unreadable ({error}); the promotion gate cannot conclude that \
             nothing is being promoted from a registry it could not read"
        )
    })?;
    let (current, crates) = levels_and_scopes(&source);

    let output = std::process::Command::new("git")
        .args(["show", &format!("HEAD:{REGISTRY_FILE}")])
        .current_dir(root)
        .output();
    let committed = match output {
        Ok(output) if output.status.success() => String::from_utf8(output.stdout)
            .map(|text| levels_and_scopes(&text).0)
            .unwrap_or_default(),
        _ => BTreeMap::new(),
    };

    Ok(CapabilityLevels {
        current,
        committed,
        crates,
    })
}

/// One registry entry, reduced to what the check reasons about.
struct Entry {
    id: String,
    title: String,
    level: String,
    crates: Vec<String>,
    notes: String,
    kinds: BTreeSet<String>,
    lanes: Vec<String>,
    receipts: Vec<ReceiptEvidence>,
    corpora: Vec<String>,
    producer_closure: Vec<String>,
}

/// The receipt evidence an L3+ entry must carry. `stage` is deliberate: a
/// successful adjacent stage cannot silently stand in for this capability.
/// `stale` records an explicitly flagged historical receipt that predates the
/// cited lane's latest commit (admitted only on L1/L2 entries, refused on L3+).
#[derive(Debug, Clone, PartialEq, Eq)]
struct ReceiptEvidence {
    path: String,
    stage: String,
    stale: bool,
}

/// Parse the registry into entries, pushing a violation for every structural
/// defect. Returns entries for whatever parsed cleanly so one bad row does not
/// hide the rest.
fn parse_registry(source: &str, entity: &str, violations: &mut Vec<Violation>) -> Vec<Entry> {
    let parsed = match JsonParser::new(source).finish() {
        Ok(value) => value,
        Err(error) => {
            violations.push(violation(
                entity,
                format!("{REGISTRY_FILE} is not valid JSON: {error}"),
            ));
            return Vec::new();
        }
    };
    let Some(root) = obj(&parsed) else {
        violations.push(violation(
            entity,
            format!("{REGISTRY_FILE} is not a JSON object"),
        ));
        return Vec::new();
    };
    match field(root, "schema").and_then(text) {
        Some(REGISTRY_SCHEMA) => {}
        Some(other) => violations.push(violation(
            entity,
            format!("{REGISTRY_FILE} declares schema {other:?}, expected {REGISTRY_SCHEMA:?}"),
        )),
        None => violations.push(violation(
            entity,
            format!("{REGISTRY_FILE} has no string \"schema\" field"),
        )),
    }
    let Some(items) = field(root, "capabilities").and_then(arr) else {
        violations.push(violation(
            entity,
            format!("{REGISTRY_FILE} has no \"capabilities\" array"),
        ));
        return Vec::new();
    };

    let mut entries = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for (index, item) in items.iter().enumerate() {
        let Some(map) = obj(item) else {
            violations.push(violation(
                entity,
                format!("capability #{index} is not a JSON object"),
            ));
            continue;
        };
        let Some(id) = field(map, "id").and_then(text).filter(|id| !id.is_empty()) else {
            violations.push(violation(
                entity,
                format!("capability #{index} has no non-empty string \"id\""),
            ));
            continue;
        };
        if !seen.insert(id.to_string()) {
            violations.push(violation(
                id,
                format!("capability id {id:?} appears more than once; ids are the registry's key"),
            ));
            continue;
        }
        for required in ["title", "owner", "level", "last_review"] {
            if field(map, required)
                .and_then(text)
                .is_none_or(str::is_empty)
            {
                violations.push(violation(
                    id,
                    format!("capability {id:?} has no non-empty string {required:?}"),
                ));
            }
        }
        let level = field(map, "level").and_then(text).unwrap_or_default();
        if !level.is_empty() && level_index(level).is_none() {
            violations.push(violation(
                id,
                format!("capability {id:?} declares level {level:?}; expected one of {LEVELS:?}"),
            ));
        }
        if let Some(review) = field(map, "last_review").and_then(text)
            && !is_iso_date(review)
        {
            violations.push(violation(
                id,
                format!("capability {id:?} last_review {review:?} is not YYYY-MM-DD"),
            ));
        }
        let mut crates = Vec::new();
        match field(map, "crates").and_then(arr) {
            Some(items) if !items.is_empty() => {
                for (crate_index, item) in items.iter().enumerate() {
                    match text(item).filter(|name| !name.is_empty()) {
                        Some(name) => crates.push(name.to_string()),
                        None => violations.push(violation(
                            id,
                            format!(
                                "capability {id:?} crate scope #{crate_index} is not a non-empty string"
                            ),
                        )),
                    }
                }
            }
            _ => violations.push(violation(
                id,
                format!(
                    "capability {id:?} has no non-empty \"crates\" scope array; scope is what the \
                     claim-integrity promotion gate matches on, and an unscoped capability would \
                     have to be treated as global"
                ),
            )),
        }
        let mut producer_closure = Vec::new();
        if let Some(items) = field(map, "producer_closure").and_then(arr) {
            for (ci, item) in items.iter().enumerate() {
                match text(item).filter(|s| !s.trim().is_empty()) {
                    Some(p) => producer_closure.push(p.to_string()),
                    None => violations.push(violation(
                        id,
                        format!(
                            "capability {id:?} producer_closure #{ci} is not a non-empty string"
                        ),
                    )),
                }
            }
        }
        let (kinds, lanes, receipts, corpora) = collect_evidence(map, id, violations);
        entries.push(Entry {
            id: id.to_string(),
            title: field(map, "title")
                .and_then(text)
                .unwrap_or_default()
                .to_string(),
            level: level.to_string(),
            crates,
            notes: field(map, "notes")
                .and_then(text)
                .unwrap_or_default()
                .to_string(),
            kinds,
            lanes,
            receipts,
            corpora,
            producer_closure,
        });
    }
    entries
}

fn markdown_cell(value: &str) -> String {
    value
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .replace('|', "\\|")
}

fn render_readme_matrix(entries: &[Entry]) -> String {
    let mut ordered: Vec<&Entry> = entries.iter().collect();
    ordered.sort_by(|left, right| left.id.cmp(&right.id));
    let mut output = format!(
        "{README_MATRIX_BEGIN}\n\
| Capability | Registry level | Crate scope | Registry boundary |\n\
|------------|----------------|-------------|-------------------|\n"
    );
    for entry in ordered {
        let crates = entry
            .crates
            .iter()
            .map(|name| format!("`{}`", markdown_cell(name)))
            .collect::<Vec<_>>()
            .join(", ");
        writeln!(
            output,
            "| `{}` — {} | {} | {crates} | {} |",
            markdown_cell(&entry.id),
            markdown_cell(&entry.title),
            entry.level,
            markdown_cell(&entry.notes),
        )
        .ok();
    }
    output.push_str(README_MATRIX_END);
    output
}

fn readme_matrix_block(source: &str) -> Result<&str, String> {
    let starts: Vec<usize> = source
        .match_indices(README_MATRIX_BEGIN)
        .map(|(index, _)| index)
        .collect();
    let ends: Vec<usize> = source
        .match_indices(README_MATRIX_END)
        .map(|(index, _)| index)
        .collect();
    if starts.len() != 1 || ends.len() != 1 {
        return Err(format!(
            "expected exactly one generated capability-matrix marker pair, found {} starts and {} ends",
            starts.len(),
            ends.len()
        ));
    }
    let start = starts[0];
    let finish = ends[0]
        .checked_add(README_MATRIX_END.len())
        .ok_or_else(|| "capability-matrix end offset overflow".to_string())?;
    if ends[0] <= start {
        return Err("capability-matrix end marker precedes its start marker".to_string());
    }
    Ok(&source[start..finish])
}

fn check_readme_matrix_text(readme: &str, entries: &[Entry]) -> Vec<Violation> {
    let expected = render_readme_matrix(entries);
    match readme_matrix_block(readme) {
        Ok(actual) if actual == expected => Vec::new(),
        Ok(_) => vec![violation(
            "README.md",
            format!(
                "README generated capability matrix is stale; replace it with the exact registry projection:\n{expected}"
            ),
        )],
        Err(error) => vec![violation(
            "README.md",
            format!("README generated capability matrix is malformed: {error}"),
        )],
    }
}

fn check_readme_summary_counts(readme: &str, entries: &[Entry]) -> Vec<Violation> {
    let mut violations = Vec::new();
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for entry in entries {
        *counts.entry(entry.level.as_str()).or_default() += 1;
    }
    for level in LEVELS {
        let rows: Vec<&str> = readme
            .lines()
            .filter(|line| line.starts_with(&format!("| {level} |")))
            .collect();
        if rows.len() != 1 {
            violations.push(violation(
                "README.md",
                format!(
                    "README maturity summary must contain exactly one {level} row, found {}",
                    rows.len()
                ),
            ));
            continue;
        }
        let cells: Vec<&str> = rows[0].split('|').map(str::trim).collect();
        let claimed = cells.get(3).and_then(|cell| cell.parse::<usize>().ok());
        let actual = counts.get(level).copied().unwrap_or(0);
        if claimed != Some(actual) {
            violations.push(violation(
                "README.md",
                format!(
                    "README maturity summary claims {level}={claimed:?}, but {REGISTRY_FILE} has {actual}"
                ),
            ));
        }
    }
    let total_lines: Vec<&str> = readme
        .lines()
        .filter(|line| line.contains(" product-meaningful capabilities"))
        .collect();
    if total_lines.len() != 1 {
        violations.push(violation(
            "README.md",
            format!(
                "README capability summary must contain exactly one product-meaningful-capabilities total, found {}",
                total_lines.len()
            ),
        ));
    } else {
        let line = total_lines[0];
        let marker = " product-meaningful capabilities";
        let Some(position) = line.find(marker) else {
            return violations;
        };
        let digits: String = line[..position]
            .chars()
            .rev()
            .take_while(char::is_ascii_digit)
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        if digits.parse::<usize>().ok() != Some(entries.len()) {
            violations.push(violation(
                "README.md",
                format!(
                    "README capability total {digits:?} does not match the {} registry entries",
                    entries.len()
                ),
            ));
        }
    }
    violations
}

fn check_readme_projection_entries(root: &Path, entries: &[Entry]) -> MaturityReport {
    let readme = match std::fs::read_to_string(root.join("README.md")) {
        Ok(readme) => readme,
        Err(error) => {
            return MaturityReport {
                violations: vec![violation(
                    "README.md",
                    format!("cannot read README.md for capability-matrix drift check: {error}"),
                )],
                decisions: Vec::new(),
            };
        }
    };
    let mut violations = check_readme_matrix_text(&readme, entries);
    violations.extend(check_readme_summary_counts(&readme, entries));
    let decisions = if violations.is_empty() {
        entries
            .iter()
            .map(|entry| {
                note(
                    &entry.id,
                    "verified",
                    format!(
                        "README capability projection matches {REGISTRY_FILE}: level={} crates={}",
                        entry.level,
                        entry.crates.join(",")
                    ),
                )
            })
            .collect()
    } else {
        Vec::new()
    };
    MaturityReport {
        violations,
        decisions,
    }
}

pub fn check_readme_projection(root: &Path) -> MaturityReport {
    let mut violations = Vec::new();
    let path = root.join(REGISTRY_FILE);
    let source = match std::fs::read_to_string(&path) {
        Ok(source) => source,
        Err(error) => {
            return MaturityReport {
                violations: vec![violation(
                    REGISTRY_FILE,
                    format!("cannot read {REGISTRY_FILE}: {error}"),
                )],
                decisions: Vec::new(),
            };
        }
    };
    let entries = parse_registry(&source, REGISTRY_FILE, &mut violations);
    if !violations.is_empty() {
        return MaturityReport {
            violations,
            decisions: Vec::new(),
        };
    }
    check_readme_projection_entries(root, &entries)
}

/// Validate the evidence array and return the set of kinds present. Refs are
/// resolved against the tree by `resolve_refs`, which needs the repo root.
fn collect_evidence(
    map: &BTreeMap<String, JsonValue>,
    id: &str,
    violations: &mut Vec<Violation>,
) -> (
    BTreeSet<String>,
    Vec<String>,
    Vec<ReceiptEvidence>,
    Vec<String>,
) {
    let mut kinds = BTreeSet::new();
    let mut lanes = Vec::new();
    let mut receipts = Vec::new();
    let mut corpora = Vec::new();
    let Some(items) = field(map, "evidence").and_then(arr) else {
        violations.push(violation(
            id,
            format!("capability {id:?} has no \"evidence\" array"),
        ));
        return (kinds, lanes, receipts, corpora);
    };
    for (index, item) in items.iter().enumerate() {
        let Some(entry) = obj(item) else {
            violations.push(violation(
                id,
                format!("capability {id:?} evidence #{index} is not an object"),
            ));
            continue;
        };
        let kind = field(entry, "kind").and_then(text).unwrap_or_default();
        let reference = field(entry, "ref").and_then(text).unwrap_or_default();
        if kind.is_empty() || reference.is_empty() {
            violations.push(violation(
                id,
                format!("capability {id:?} evidence #{index} needs non-empty \"kind\" and \"ref\""),
            ));
            continue;
        }
        if !RESOLVABLE_KINDS.contains(&kind) && !RECORDED_ONLY_KINDS.contains(&kind) {
            violations.push(violation(
                id,
                format!(
                    "capability {id:?} evidence #{index} has unknown kind {kind:?}; expected one \
                     of {RESOLVABLE_KINDS:?} or {RECORDED_ONLY_KINDS:?}"
                ),
            ));
            continue;
        }
        kinds.insert(kind.to_string());
        if kind == "lane" {
            lanes.push(reference.to_string());
        }
        if kind == "corpus" {
            corpora.push(reference.to_string());
        }
        if kind == "receipt" {
            let Some(stage) = field(entry, "stage")
                .and_then(text)
                .filter(|stage| !stage.is_empty())
            else {
                violations.push(violation(
                    id,
                    format!(
                        "capability {id:?} receipt evidence {reference:?} needs a non-empty \"stage\"; \
                         L3 proof is capability-stage-specific"
                    ),
                ));
                continue;
            };
            let stale = match field(entry, "stale") {
                None => false,
                Some(value) => match flag(value) {
                    Some(b) => b,
                    None => {
                        violations.push(violation(
                            id,
                            format!(
                                "capability {id:?} receipt evidence {reference:?} has non-boolean \"stale\" field"
                            ),
                        ));
                        continue;
                    }
                },
            };
            receipts.push(ReceiptEvidence {
                path: reference.to_string(),
                stage: stage.to_string(),
                stale,
            });
        }
    }
    (kinds, lanes, receipts, corpora)
}

/// Resolve every evidence ref against the tree. A registry that cites evidence
/// which is not there is exactly the defect class this program exists to stop.
fn resolve_refs(root: &Path, source: &str, violations: &mut Vec<Violation>) {
    let Ok(parsed) = JsonParser::new(source).finish() else {
        return;
    };
    let Some(items) = obj(&parsed)
        .and_then(|map| field(map, "capabilities"))
        .and_then(arr)
    else {
        return;
    };
    for item in items {
        let Some(map) = obj(item) else { continue };
        let id = field(map, "id").and_then(text).unwrap_or("<no-id>");
        let Some(evidence) = field(map, "evidence").and_then(arr) else {
            continue;
        };
        for entry in evidence {
            let Some(entry) = obj(entry) else { continue };
            let (Some(kind), Some(reference)) = (
                field(entry, "kind").and_then(text),
                field(entry, "ref").and_then(text),
            ) else {
                continue;
            };
            if !RESOLVABLE_KINDS.contains(&kind) {
                continue;
            }
            let (path, symbol) = match reference.split_once("::") {
                Some((path, symbol)) => (path, Some(symbol)),
                None => (reference, None),
            };
            let full = root.join(path);
            if !full.is_file() {
                violations.push(violation(
                    id,
                    format!(
                        "capability {id:?} cites {kind} evidence {reference:?} but {path} does not \
                         exist — the registry may not cite evidence that is not there"
                    ),
                ));
                continue;
            }
            let Some(symbol) = symbol else { continue };
            let Ok(body) = std::fs::read_to_string(&full) else {
                violations.push(violation(
                    id,
                    format!(
                        "capability {id:?} cites {reference:?} but {path} is not readable UTF-8"
                    ),
                ));
                continue;
            };
            if !body.contains(&format!("fn {symbol}")) {
                violations.push(violation(
                    id,
                    format!(
                        "capability {id:?} cites {kind} evidence {reference:?} but {path} contains \
                         no `fn {symbol}` — a renamed or deleted test silently voids the level it \
                         justifies"
                    ),
                ));
            }
        }
    }
}

/// Level bars that are mechanically checkable from the evidence kinds present.
/// The qualitative bars in `docs/MATURITY_LEVELS.md` (independent oracle,
/// stated coverage, written support policy) are reviewer obligations; this
/// check only enforces the parts a machine can see.
struct ReceiptRun {
    head: String,
    script: String,
    binary_sha256: Option<String>,
    dataset_id: Option<String>,
    plan_or_run_hash: Option<String>,
    pires_runs: Option<PiresRuns>,
    producer_merkle_root: Option<String>,
}

// The spine carries the small public part of each Level-C link. Compare by
// Reynolds number so reordering the array cannot change the association.
type PiresRuns = BTreeMap<u32, (String, String, String)>;

fn pires_runs(row: &BTreeMap<String, JsonValue>) -> Result<Option<PiresRuns>, String> {
    if !row.contains_key("ledger_runs") && !row.contains_key("package_root") {
        return Ok(None); // Historical measurement only.
    }
    let runs = field(row, "ledger_runs")
        .and_then(arr)
        .filter(|runs| runs.len() == PIRES_FONSECA_REQUIRED_RE.len())
        .ok_or_else(|| "expected four Pires-Fonseca ledger runs".to_string())?;
    let mut links = BTreeMap::new();
    for re in PIRES_FONSECA_REQUIRED_RE {
        let run = runs
            .iter()
            .filter_map(obj)
            .find(|r| field(r, "re").and_then(number) == Some(f64::from(re)))
            .ok_or_else(|| format!("missing Pires-Fonseca ledger run for Re={re}"))?;
        let get = |name| {
            field(run, name)
                .and_then(text)
                .map(str::to_owned)
                .ok_or_else(|| format!("Re={re} missing {name}"))
        };
        let root = get("package_root")?;
        if re == 2000 && field(row, "package_root").and_then(text) != Some(root.as_str()) {
            return Err("Pires-Fonseca summary root differs from Re=2000".into());
        }
        links.insert(re, (get("run_id")?, get("result_artifact")?, root));
    }
    Ok(Some(links))
}

fn validate_optional_binary_provenance(
    obj_map: &BTreeMap<String, JsonValue>,
    context: &str,
) -> Result<(), String> {
    let Some(val) = field(obj_map, "binary_provenance") else {
        return Ok(());
    };
    let status = match val {
        JsonValue::String(s) => s.as_str(),
        JsonValue::Object(inner) => field(inner, "source")
            .and_then(text)
            .unwrap_or("unknown"),
        _ => {
            return Err(format!(
                "{context} binary_provenance must be a non-empty string or object with \"source\""
            ));
        }
    };
    let lowered = status.trim().to_ascii_lowercase();
    if lowered.is_empty()
        || lowered.contains("unknown")
        || lowered.contains("unverified")
        || lowered == "arbitrary"
    {
        return Err(format!(
            "{context} binary_provenance {status:?} is unknown or unverified"
        ));
    }
    Ok(())
}

fn receipt_stage_run(source: &str, capability: &str, stage: &str) -> Result<ReceiptRun, String> {
    let parsed = JsonParser::new(source)
        .finish()
        .map_err(|error| format!("receipt is not valid JSON: {error}"))?;
    let root = obj(&parsed).ok_or_else(|| "receipt is not a JSON object".to_string())?;
    match field(root, "schema").and_then(text) {
        Some(SPINE_E2E_RECEIPT_SCHEMA) => {}
        Some(schema) => {
            return Err(format!(
                "receipt schema {schema:?} is not the admitted {SPINE_E2E_RECEIPT_SCHEMA:?}"
            ));
        }
        None => return Err("receipt has no schema string".to_string()),
    }
    let run = field(root, "run")
        .and_then(obj)
        .ok_or_else(|| "receipt has no run object".to_string())?;
    let head = field(run, "head_sha")
        .and_then(text)
        .filter(|head| !head.is_empty())
        .ok_or_else(|| "receipt has no non-empty run.head_sha".to_string())?;
    let script = field(run, "script")
        .and_then(text)
        .filter(|script| !script.is_empty())
        .ok_or_else(|| "receipt has no non-empty run.script".to_string())?;
    validate_optional_binary_provenance(run, "spine receipt run")?;
    let binary_sha256 = match field(run, "binary_sha256") {
        None => None,
        Some(v) => {
            let s = text(v)
                .ok_or_else(|| "receipt run.binary_sha256 must be a string".to_string())?;
            if !is_hex64(s) {
                return Err(format!(
                    "receipt run.binary_sha256 {s:?} is not 64 lowercase hex chars"
                ));
            }
            Some(s.to_string())
        }
    };
    let producer_merkle_root = match field(run, "producer_merkle_root")
        .or_else(|| field(root, "producer_merkle_root"))
    {
        None => None,
        Some(v) => {
            let s = text(v)
                .ok_or_else(|| "receipt producer_merkle_root must be a string".to_string())?;
            if !is_hex64(s) {
                return Err(format!(
                    "receipt producer_merkle_root {s:?} is not 64 lowercase hex chars"
                ));
            }
            Some(s.to_string())
        }
    };
    let stages = field(root, "stages")
        .and_then(arr)
        .ok_or_else(|| "receipt has no stages array".to_string())?;
    let matching: Vec<&BTreeMap<String, JsonValue>> = stages
        .iter()
        .filter_map(obj)
        .filter(|stage_entry| {
            matches!(
                (
                    field(stage_entry, "capability").and_then(text),
                    field(stage_entry, "stage").and_then(text),
                ),
                (Some(receipt_capability), Some(receipt_stage))
                    if receipt_capability == capability && receipt_stage == stage
            )
        })
        .collect();
    match matching.as_slice() {
        [stage_entry] if field(*stage_entry, "status").and_then(text) == Some("executed") => {
            let dataset_id = match field(*stage_entry, "dataset_id") {
                None => None,
                Some(v) => {
                    let s = text(v).filter(|s| !s.trim().is_empty()).ok_or_else(|| {
                        "receipt stage dataset_id must be a non-empty string".to_string()
                    })?;
                    Some(s.to_string())
                }
            };
            let plan_or_run_hash = match field(*stage_entry, "plan_or_run_hash") {
                None => None,
                Some(v) => {
                    let s = text(v).ok_or_else(|| {
                        "receipt stage plan_or_run_hash must be a string".to_string()
                    })?;
                    if !is_hex64(s) {
                        return Err(format!(
                            "receipt stage plan_or_run_hash {s:?} is not 64 lowercase hex chars"
                        ));
                    }
                    Some(s.to_string())
                }
            };
            Ok(ReceiptRun {
                head: head.to_string(),
                script: script.to_string(),
                binary_sha256,
                pires_runs: if dataset_id.as_deref() == Some(PIRES_FONSECA_DATASET_ID) {
                    pires_runs(stage_entry)?
                } else {
                    None
                },
                dataset_id,
                plan_or_run_hash,
                producer_merkle_root,
            })
        }
        [] => Err(format!(
            "receipt does not list capability {capability:?} stage {stage:?} as executed"
        )),
        [_] => Err(format!(
            "receipt does not mark capability {capability:?} stage {stage:?} as executed"
        )),
        _ => Err(format!(
            "receipt lists capability {capability:?} stage {stage:?} more than once"
        )),
    }
}

fn receipt_head_covers_lanes(
    root: &Path,
    receipt_head: &str,
    receipt_script: &str,
    lanes: &[String],
    verified_merkle_files: Option<&BTreeMap<String, String>>,
) -> Result<(), String> {
    let scripts_to_check: Vec<&str> = if lanes.is_empty() {
        vec![receipt_script]
    } else {
        if !lanes.iter().any(|lane| lane == receipt_script) {
            return Err(format!(
                "receipt run.script {receipt_script:?} does not match any cited lane {lanes:?}"
            ));
        }
        lanes.iter().map(String::as_str).collect()
    };
    // Git-less DSR release archive invariance: when `.git` is absent and every
    // cited lane script is cryptographically hashed inside a verified live
    // `producer_merkle_root`, the Merkle digest directly attests lane freshness.
    let has_git = root.join(".git").exists();
    if !has_git {
        if let Some(files) = verified_merkle_files
            && scripts_to_check.iter().all(|lane| files.contains_key(*lane))
        {
            return Ok(());
        }
        return Err(
            "git metadata absent and producer_merkle_root does not cover every cited lane script"
                .to_string(),
        );
    }
    for lane in scripts_to_check {
        let output = std::process::Command::new("git")
            .args(["log", "-1", "--format=%H", "--", lane])
            .current_dir(root)
            .output()
            .map_err(|error| format!("cannot read last commit for cited lane {lane:?}: {error}"))?;
        let lane_head = String::from_utf8(output.stdout)
            .map_err(|_| format!("git returned non-UTF-8 for cited lane {lane:?}"))?;
        let lane_head = lane_head.trim();
        if lane_head.is_empty() {
            // A newly authored lane file not yet committed is admitted ONLY when
            // its exact content is cryptographically pinned inside a verified
            // live `producer_merkle_root`.
            if verified_merkle_files.is_some_and(|files| files.contains_key(lane)) {
                continue;
            }
            return Err(format!("cited lane {lane:?} has no committed history"));
        }
        let covered = std::process::Command::new("git")
            .args(["merge-base", "--is-ancestor", lane_head, receipt_head])
            .current_dir(root)
            .status()
            .map_err(|error| {
                format!("cannot compare receipt HEAD to cited lane {lane:?}: {error}")
            })?;
        if !covered.success() {
            return Err(format!(
                "receipt HEAD {receipt_head} is not at or after cited lane {lane:?} commit {lane_head}"
            ));
        }
    }
    let current_head = std::process::Command::new("git")
        .args(["rev-parse", "--verify", "HEAD^{commit}"])
        .current_dir(root)
        .output()
        .map_err(|error| format!("cannot read current HEAD for receipt admission: {error}"))?;
    let current_head = String::from_utf8(current_head.stdout)
        .map_err(|_| "git returned non-UTF-8 for current HEAD".to_string())?;
    let current_head = current_head.trim();
    if current_head.is_empty() {
        return Err("current HEAD has no commit for receipt admission".to_string());
    }
    let reachable = std::process::Command::new("git")
        .args(["merge-base", "--is-ancestor", receipt_head, current_head])
        .current_dir(root)
        .status()
        .map_err(|error| format!("cannot compare receipt HEAD to current HEAD: {error}"))?;
    if !reachable.success() {
        return Err(format!(
            "receipt HEAD {receipt_head} is not reachable from current HEAD {current_head}"
        ));
    }
    Ok(())
}

struct CorpusReceiptSummary {
    observed_max_rel: f64,
    max_allowed_rel: f64,
    rungs: usize,
    binary_sha256: String,
    plan_or_run_hash: String,
    pires_runs: Option<PiresRuns>,
    lane_script: Option<String>,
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

fn sha256_hex(bytes: &[u8]) -> Result<String, String> {
    let digest = crate::constellation_cleanliness::sha256_digest(bytes)?;
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(out, "{b:02x}");
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy)]
struct MeasuredFinPoint {
    nu_measured: f64,
    re_hw: f64,
    nu_hw: f64,
    envelope_rel: f64,
}

fn load_pires_fonseca_measured_points(root: &Path) -> Result<BTreeMap<u32, MeasuredFinPoint>, String> {
    let tsv_path = root.join(PIRES_FONSECA_DIGITIZED_TSV);
    let raw = std::fs::read_to_string(&tsv_path)
        .map_err(|e| format!("cannot read {PIRES_FONSECA_DIGITIZED_TSV}: {e}"))?;
    let mut rows = BTreeMap::new();
    for (idx, line) in raw.lines().enumerate().skip(1) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        if cols.len() < 5 {
            return Err(format!(
                "{PIRES_FONSECA_DIGITIZED_TSV} line {} has fewer than 5 columns",
                idx + 1
            ));
        }
        if cols[0] != "flat-plate-fins" {
            continue;
        }
        let re_f: f64 = cols[1]
            .parse()
            .map_err(|_| format!("{PIRES_FONSECA_DIGITIZED_TSV} line {} bad Re", idx + 1))?;
        if re_f > 2000.0 + 1e-9 {
            continue;
        }
        let nu_measured: f64 = cols[2]
            .parse()
            .map_err(|_| format!("{PIRES_FONSECA_DIGITIZED_TSV} line {} bad Nu", idx + 1))?;
        let re_hw: f64 = cols[3]
            .parse()
            .map_err(|_| format!("{PIRES_FONSECA_DIGITIZED_TSV} line {} bad re_hw", idx + 1))?;
        let nu_hw: f64 = cols[4]
            .parse()
            .map_err(|_| format!("{PIRES_FONSECA_DIGITIZED_TSV} line {} bad nu_hw", idx + 1))?;
        if !(re_f > 0.0 && nu_measured > 0.0 && re_hw >= 0.0 && nu_hw >= 0.0) {
            return Err(format!(
                "{PIRES_FONSECA_DIGITIZED_TSV} line {} has non-physical Re/Nu/half-widths",
                idx + 1
            ));
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let re_u32 = re_f.round() as u32;
        if (re_f - f64::from(re_u32)).abs() > 1e-9 {
            return Err(format!(
                "{PIRES_FONSECA_DIGITIZED_TSV} line {} has non-integer Re {re_f}",
                idx + 1
            ));
        }
        // Pires-Fonseca Table 4 (3.0% Nu + 0.52 * 5.2% Re) + digitized.tsv half-widths
        let envelope_rel =
            0.030 + 0.52 * 0.052 + (nu_hw / nu_measured) + 0.52 * (re_hw / re_f);
        if rows
            .insert(
                re_u32,
                MeasuredFinPoint {
                    nu_measured,
                    re_hw,
                    nu_hw,
                    envelope_rel,
                },
            )
            .is_some()
        {
            return Err(format!(
                "{PIRES_FONSECA_DIGITIZED_TSV} has duplicate laminar flat-plate-fins Re={re_u32}"
            ));
        }
    }
    let expected: BTreeSet<u32> = PIRES_FONSECA_REQUIRED_RE.into_iter().collect();
    let actual: BTreeSet<u32> = rows.keys().copied().collect();
    if actual != expected {
        return Err(format!(
            "{PIRES_FONSECA_DIGITIZED_TSV} laminar Re set {actual:?} does not match required {expected:?}"
        ));
    }
    Ok(rows)
}

#[allow(clippy::too_many_lines)]
fn validate_pires_fonseca_fin_row(
    root: &Path,
    row: &BTreeMap<String, JsonValue>,
    ladder: &[JsonValue],
    envelope: &BTreeMap<String, JsonValue>,
    observed_max_rel: f64,
    max_allowed_rel: f64,
    run_hash: &str,
) -> Result<(), String> {
    // Scope lock: historical claim applies ONLY to mean Nu on the original laminar flat-strip fin geometry.
    let metric = field(row, "metric")
        .and_then(text)
        .ok_or_else(|| "pires-fonseca row missing string \"metric\"".to_string())?;
    if metric != "average-nusselt-number" {
        return Err(format!(
            "pires-fonseca metric {metric:?} must stay scoped to \"average-nusselt-number\""
        ));
    }
    let regime = field(row, "regime")
        .and_then(text)
        .ok_or_else(|| "pires-fonseca row missing string \"regime\"".to_string())?;
    let regime_lc = regime.to_ascii_lowercase();
    if !regime_lc.contains("laminar")
        || !regime_lc.contains("flat-plate-fins")
        || !regime_lc.contains("820")
        || !regime_lc.contains("2000")
    {
        return Err(format!(
            "pires-fonseca regime {regime:?} must stay scoped to laminar flat-plate-fins Re in [820, 2000]"
        ));
    }
    for forbidden in ["turbulent", "pressure", "peak-temp", "peak temp", "optimized"] {
        if regime_lc.contains(forbidden) {
            return Err(format!(
                "pires-fonseca regime {regime:?} over-claims unsupported scope token {forbidden:?}"
            ));
        }
    }

    let measured = load_pires_fonseca_measured_points(root)?;

    // 1. Validate all 4 finest-rung points against actual digitized.tsv values and per-point derived limits.
    let points = field(row, "points")
        .and_then(arr)
        .ok_or_else(|| "pires-fonseca receipt missing required \"points\" array".to_string())?;
    if points.len() != PIRES_FONSECA_REQUIRED_RE.len() {
        return Err(format!(
            "pires-fonseca receipt has {} point(s); expected exactly 4 points for Re {:?}",
            points.len(),
            PIRES_FONSECA_REQUIRED_RE
        ));
    }

    let mut seen_re = BTreeSet::new();
    let mut computed_max_rel = 0.0_f64;
    let mut computed_min_env = f64::INFINITY;
    let mut computed_max_env = 0.0_f64;
    let mut nu_computed_sum = 0.0_f64;
    let mut canonical_points = String::from("[");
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

    for (idx, pt_val) in points.iter().enumerate() {
        let pt = obj(pt_val)
            .ok_or_else(|| format!("pires-fonseca points[{idx}] is not a JSON object"))?;
        let actual_keys: BTreeSet<&str> = pt.keys().map(String::as_str).collect();
        if actual_keys != expected_keys {
            return Err(format!(
                "pires-fonseca points[{idx}] keys {actual_keys:?} do not match canonical schema {expected_keys:?}"
            ));
        }
        let re_f = field(pt, "re")
            .and_then(number)
            .ok_or_else(|| format!("pires-fonseca points[{idx}] missing finite \"re\""))?;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let re_u32 = re_f.round() as u32;
        if (re_f - f64::from(re_u32)).abs() > 1e-9 || !measured.contains_key(&re_u32) {
            return Err(format!(
                "pires-fonseca points[{idx}] has unexpected Re={re_f}; expected one of {:?}",
                PIRES_FONSECA_REQUIRED_RE
            ));
        }
        if !seen_re.insert(re_u32) {
            return Err(format!(
                "pires-fonseca receipt contains duplicate point for Re={re_u32}"
            ));
        }
        let exp = measured[&re_u32];
        let nu_meas = field(pt, "nu_measured")
            .and_then(number)
            .ok_or_else(|| format!("pires-fonseca Re={re_u32} missing finite \"nu_measured\""))?;
        if (nu_meas - exp.nu_measured).abs() > 1e-9 {
            return Err(format!(
                "pires-fonseca Re={re_u32} nu_measured {nu_meas} disagrees with digitized.tsv {}",
                exp.nu_measured
            ));
        }
        let nu_comp = field(pt, "nu_computed")
            .and_then(number)
            .filter(|v| *v > 0.0)
            .ok_or_else(|| format!("pires-fonseca Re={re_u32} needs positive finite \"nu_computed\""))?;
        let fin_eff = field(pt, "fin_efficiency")
            .and_then(number)
            .filter(|v| *v > 0.0 && *v <= 1.0)
            .ok_or_else(|| format!("pires-fonseca Re={re_u32} needs \"fin_efficiency\" in (0, 1]"))?;
        let rel_err = field(pt, "rel_err")
            .and_then(number)
            .filter(|v| *v >= 0.0)
            .ok_or_else(|| format!("pires-fonseca Re={re_u32} needs non-negative \"rel_err\""))?;
        let env_rel = field(pt, "envelope_rel")
            .and_then(number)
            .filter(|v| *v > 0.0)
            .ok_or_else(|| format!("pires-fonseca Re={re_u32} needs positive \"envelope_rel\""))?;

        let exact_rel = (nu_comp - exp.nu_measured).abs() / exp.nu_measured;
        let expected_rel_6 = round6(exact_rel);
        if (rel_err - expected_rel_6).abs() > 2e-6 {
            return Err(format!(
                "pires-fonseca Re={re_u32} rel_err {rel_err} disagrees with |{nu_comp} - {}|/{} = {expected_rel_6}",
                exp.nu_measured, exp.nu_measured
            ));
        }
        let expected_env_6 = round6(exp.envelope_rel);
        if (env_rel - expected_env_6).abs() > 1e-6 {
            return Err(format!(
                "pires-fonseca Re={re_u32} envelope_rel {env_rel} disagrees with derived limit {expected_env_6} (re_hw={}, nu_hw={})",
                exp.re_hw, exp.nu_hw
            ));
        }
        if rel_err > expected_env_6 || exact_rel > exp.envelope_rel + 1e-6 {
            return Err(format!(
                "pires-fonseca Re={re_u32} rel_err {rel_err} exceeds individual derived point allowance {expected_env_6}"
            ));
        }

        // Documented 6-decimal rounding precision check for canonical digest recomputation.
        for (k, v) in [
            ("envelope_rel", env_rel),
            ("fin_efficiency", fin_eff),
            ("nu_computed", nu_comp),
            ("nu_measured", nu_meas),
            ("re", re_f),
            ("rel_err", rel_err),
        ] {
            if (v - round6(v)).abs() > 1e-12 {
                return Err(format!(
                    "pires-fonseca Re={re_u32} field {k}={v} exceeds documented 6-decimal digest precision"
                ));
            }
        }

        if idx > 0 {
            canonical_points.push_str(", ");
        }
        let _ = write!(
            canonical_points,
            "{{\"envelope_rel\": {}, \"fin_efficiency\": {}, \"nu_computed\": {}, \"nu_measured\": {}, \"re\": {}, \"rel_err\": {}}}",
            format_py_decimal_6(env_rel),
            format_py_decimal_6(fin_eff),
            format_py_decimal_6(nu_comp),
            format_py_decimal_6(nu_meas),
            format_py_decimal_6(re_f),
            format_py_decimal_6(rel_err),
        );

        computed_max_rel = computed_max_rel.max(rel_err);
        computed_min_env = computed_min_env.min(env_rel);
        computed_max_env = computed_max_env.max(env_rel);
        nu_computed_sum += nu_comp;
    }
    canonical_points.push(']');

    let expected_re: BTreeSet<u32> = PIRES_FONSECA_REQUIRED_RE.into_iter().collect();
    if seen_re != expected_re {
        return Err(format!(
            "pires-fonseca receipt missing required Re points: got {seen_re:?}, expected {expected_re:?}"
        ));
    }

    // 2. Recompute SHA-256 point digest and verify exact agreement with plan_or_run_hash.
    let computed_digest = sha256_hex(canonical_points.as_bytes())?;
    if computed_digest != run_hash {
        return Err(format!(
            "pires-fonseca plan_or_run_hash {run_hash} does not match recomputed point digest {computed_digest}"
        ));
    }

    // 3. Cross-check aggregate envelope against recomputed per-point extrema.
    if (observed_max_rel - computed_max_rel).abs() > 1e-6 {
        return Err(format!(
            "pires-fonseca observed_max_rel {observed_max_rel} disagrees with max point rel_err {computed_max_rel}"
        ));
    }
    if (max_allowed_rel - computed_max_env).abs() > 1e-6 {
        return Err(format!(
            "pires-fonseca max_allowed_rel {max_allowed_rel} disagrees with max point envelope_rel {computed_max_env}"
        ));
    }
    let min_allowed_rel = field(envelope, "min_allowed_rel")
        .and_then(number)
        .ok_or_else(|| "pires-fonseca acceptance_envelope missing \"min_allowed_rel\"".to_string())?;
    if (min_allowed_rel - computed_min_env).abs() > 1e-6 {
        return Err(format!(
            "pires-fonseca min_allowed_rel {min_allowed_rel} disagrees with min point envelope_rel {computed_min_env}"
        ));
    }

    // 4. Require all three refinement rungs, energy balance <= 1e-10, and mean-Nu drift <= 0.005.
    if ladder.len() != 3 {
        return Err(format!(
            "pires-fonseca ladder has {} rung(s); exactly 3 refinement rungs are required",
            ladder.len()
        ));
    }
    let mut prev_cells = 0.0_f64;
    let mut mean_nus = Vec::with_capacity(3);
    for (idx, rung_val) in ladder.iter().enumerate() {
        let rung_obj = obj(rung_val)
            .ok_or_else(|| format!("pires-fonseca ladder[{idx}] is not a JSON object"))?;
        let rung_idx = field(rung_obj, "rung")
            .and_then(number)
            .ok_or_else(|| format!("pires-fonseca ladder[{idx}] missing \"rung\""))?;
        if (rung_idx - idx as f64).abs() > 1e-12 {
            return Err(format!(
                "pires-fonseca ladder[{idx}].rung is {rung_idx}, expected {idx}"
            ));
        }
        let cells = field(rung_obj, "cells")
            .and_then(number)
            .filter(|v| *v > prev_cells)
            .ok_or_else(|| {
                format!(
                    "pires-fonseca ladder[{idx}] requires strictly increasing positive \"cells\" (> {prev_cells})"
                )
            })?;
        prev_cells = cells;
        let ebal = field(rung_obj, "energy_balance_residual")
            .and_then(number)
            .filter(|v| *v >= 0.0)
            .ok_or_else(|| {
                format!("pires-fonseca ladder[{idx}] missing non-negative \"energy_balance_residual\"")
            })?;
        if ebal > PIRES_FONSECA_MAX_ENERGY_RESIDUAL {
            return Err(format!(
                "pires-fonseca ladder[{idx}] energy_balance_residual {ebal:.3e} exceeds {:.1e}",
                PIRES_FONSECA_MAX_ENERGY_RESIDUAL
            ));
        }
        let max_env_frac = field(rung_obj, "max_envelope_fraction")
            .and_then(number)
            .filter(|v| *v >= 0.0)
            .ok_or_else(|| {
                format!("pires-fonseca ladder[{idx}] missing non-negative \"max_envelope_fraction\"")
            })?;
        if max_env_frac > 1.0 + 1e-9 {
            return Err(format!(
                "pires-fonseca ladder[{idx}] max_envelope_fraction {max_env_frac} exceeds 1.0"
            ));
        }
        let mean_nu = field(rung_obj, "mean_nu_computed")
            .and_then(number)
            .filter(|v| *v > 0.0)
            .ok_or_else(|| {
                format!("pires-fonseca ladder[{idx}] missing positive \"mean_nu_computed\"")
            })?;
        mean_nus.push(mean_nu);
    }

    let finest_mean_from_points = round6(nu_computed_sum / PIRES_FONSECA_REQUIRED_RE.len() as f64);
    if (mean_nus[2] - finest_mean_from_points).abs() > 2e-6 {
        return Err(format!(
            "pires-fonseca finest rung mean_nu_computed {} disagrees with point mean {finest_mean_from_points}",
            mean_nus[2]
        ));
    }
    let recomputed_drift = (mean_nus[2] - mean_nus[1]).abs() / mean_nus[2];
    if recomputed_drift > PIRES_FONSECA_MAX_GRID_DRIFT {
        return Err(format!(
            "pires-fonseca mean Nu grid drift {recomputed_drift:.6} exceeds {:.4}",
            PIRES_FONSECA_MAX_GRID_DRIFT
        ));
    }
    let recorded_drift = field(row, "grid_convergence_rel")
        .and_then(number)
        .filter(|v| *v >= 0.0)
        .ok_or_else(|| {
            "pires-fonseca receipt missing non-negative \"grid_convergence_rel\"".to_string()
        })?;
    if recorded_drift > PIRES_FONSECA_MAX_GRID_DRIFT
        || (recorded_drift - round6(recomputed_drift)).abs() > 2e-6
    {
        return Err(format!(
            "pires-fonseca grid_convergence_rel {recorded_drift} disagrees with recomputed drift {:.6} or exceeds {:.4}",
            recomputed_drift, PIRES_FONSECA_MAX_GRID_DRIFT
        ));
    }
    Ok(())
}

fn validate_corpus_receipt_row(
    root: &Path,
    row: &BTreeMap<String, JsonValue>,
    source_line: &str,
    capability_id: &str,
    dataset_id: &str,
) -> Result<CorpusReceiptSummary, String> {
    match field(row, "schema").and_then(text) {
        Some(LEVEL_C_RECEIPT_SCHEMA) => {}
        Some(other) => {
            return Err(format!(
                "corpus receipt schema {other:?} is not {LEVEL_C_RECEIPT_SCHEMA:?}"
            ));
        }
        None => return Err("corpus receipt has no string \"schema\"".to_string()),
    }
    let row_ds = field(row, "dataset_id")
        .and_then(text)
        .ok_or_else(|| "corpus receipt has no string \"dataset_id\"".to_string())?;
    if row_ds != dataset_id {
        return Err(format!(
            "corpus receipt dataset_id {row_ds:?} does not match {dataset_id:?}"
        ));
    }
    let row_cap = field(row, "capability_id")
        .and_then(text)
        .ok_or_else(|| "corpus receipt has no string \"capability_id\"".to_string())?;
    if row_cap != capability_id {
        return Err(format!(
            "corpus receipt capability_id {row_cap:?} does not match {capability_id:?}"
        ));
    }
    let verdict = field(row, "verdict")
        .and_then(text)
        .ok_or_else(|| "corpus receipt has no string \"verdict\"".to_string())?;
    if verdict != "pass" {
        return Err(format!(
            "corpus receipt verdict is {verdict:?}, expected \"pass\""
        ));
    }
    let run_hash = field(row, "plan_or_run_hash")
        .and_then(text)
        .ok_or_else(|| "corpus receipt has no string \"plan_or_run_hash\"".to_string())?;
    if !is_hex64(run_hash) {
        return Err(format!(
            "corpus receipt plan_or_run_hash {run_hash:?} is not 64 lowercase hex chars"
        ));
    }
    let fp = field(row, "machine_fingerprint")
        .and_then(obj)
        .ok_or_else(|| "corpus receipt has no \"machine_fingerprint\" object".to_string())?;
    validate_optional_binary_provenance(fp, "corpus receipt machine_fingerprint")?;
    validate_optional_binary_provenance(row, "corpus receipt")?;
    let binary_sha = field(fp, "binary_sha256")
        .and_then(text)
        .ok_or_else(|| {
            "corpus receipt has no string \"machine_fingerprint.binary_sha256\"".to_string()
        })?;
    if !is_hex64(binary_sha) {
        return Err(format!(
            "corpus receipt machine_fingerprint.binary_sha256 {binary_sha:?} is not 64 lowercase hex chars"
        ));
    }
    let ladder = field(row, "ladder")
        .and_then(arr)
        .ok_or_else(|| "corpus receipt has no \"ladder\" array".to_string())?;
    if ladder.len() < 2 {
        return Err(format!(
            "corpus receipt ladder has {} rung(s); L4 requires at least 2 refinement rungs",
            ladder.len()
        ));
    }
    let mut finest_rel_err = 0.0_f64;
    for (idx, rung) in ladder.iter().enumerate() {
        let Some(rung_obj) = obj(rung) else {
            return Err(format!("corpus receipt ladder[{idx}] is not a JSON object"));
        };
        let Some(rung_err) = field(rung_obj, "max_rel_err")
            .and_then(number)
            .filter(|v| *v >= 0.0)
        else {
            return Err(format!(
                "corpus receipt ladder[{idx}] needs non-negative finite \"max_rel_err\""
            ));
        };
        if let Some(ebal_val) = field(rung_obj, "energy_balance_residual") {
            let Some(ebal) = number(ebal_val).filter(|v| *v >= 0.0) else {
                return Err(format!(
                    "corpus receipt ladder[{idx}] has invalid \"energy_balance_residual\""
                ));
            };
            let _ = ebal;
        }
        finest_rel_err = rung_err;
    }
    let envelope = field(row, "acceptance_envelope")
        .and_then(obj)
        .ok_or_else(|| "corpus receipt has no \"acceptance_envelope\" object".to_string())?;
    let observed_max_rel = field(envelope, "observed_max_rel")
        .and_then(number)
        .filter(|v| *v >= 0.0)
        .ok_or_else(|| {
            "corpus receipt has no non-negative \"acceptance_envelope.observed_max_rel\""
                .to_string()
        })?;
    if (finest_rel_err - observed_max_rel).abs() > 1e-6 {
        return Err(format!(
            "corpus receipt finest ladder max_rel_err {finest_rel_err} disagrees with acceptance_envelope.observed_max_rel {observed_max_rel}"
        ));
    }
    let max_allowed_rel = field(envelope, "max_allowed_rel")
        .and_then(number)
        .filter(|v| *v >= 0.0)
        .ok_or_else(|| {
            "corpus receipt has no non-negative \"acceptance_envelope.max_allowed_rel\"".to_string()
        })?;
    if observed_max_rel > max_allowed_rel {
        return Err(format!(
            "corpus receipt observed_max_rel {observed_max_rel} exceeds max_allowed_rel {max_allowed_rel}"
        ));
    }
    if let Some(points) = field(row, "points").and_then(arr) {
        for (pi, pt_val) in points.iter().enumerate() {
            let pt = obj(pt_val)
                .ok_or_else(|| format!("corpus receipt points[{pi}] is not a JSON object"))?;
            if let (Some(rel), Some(allowed)) = (
                field(pt, "rel_err").and_then(number),
                field(pt, "envelope_rel").and_then(number),
            ) && rel > allowed
            {
                return Err(format!(
                    "corpus receipt points[{pi}] rel_err {rel} exceeds individual envelope_rel {allowed}"
                ));
            }
        }
    }

    // Domain-specific Pires-Fonseca validation applies ONLY to the flat-strip-fins dataset row.
    let links = if dataset_id == PIRES_FONSECA_DATASET_ID {
        validate_pires_fonseca_fin_row(
            root,
            row,
            ladder,
            envelope,
            observed_max_rel,
            max_allowed_rel,
            run_hash,
        )?;
        // In addition to the on-disk TSV checks, verify the run identities
        // and solve the heat balance directly against the retained results.
        fs_vvreg::level_c_receipts::parse_level_c_receipts(source_line)
            .map_err(|e| e.to_string())?;
        pires_runs(row)?
    } else {
        None
    };

    let lane_script = field(row, "lane_script").and_then(text).map(str::to_string);
    Ok(CorpusReceiptSummary {
        observed_max_rel,
        max_allowed_rel,
        rungs: ladder.len(),
        binary_sha256: binary_sha.to_string(),
        plan_or_run_hash: run_hash.to_string(),
        pires_runs: links,
        lane_script,
    })
}

fn check_corpus_receipt(
    root: &Path,
    capability_id: &str,
    dataset_id: &str,
) -> Result<CorpusReceiptSummary, String> {
    let source = std::fs::read_to_string(root.join(LEVEL_C_RECEIPTS_FILE))
        .map_err(|error| format!("cannot read {LEVEL_C_RECEIPTS_FILE}: {error}"))?;
    let mut matched = Vec::new();
    for (idx, line) in source.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed = JsonParser::new(trimmed).finish().map_err(|error| {
            format!(
                "{LEVEL_C_RECEIPTS_FILE} line {} is not valid JSON: {error}",
                idx + 1
            )
        })?;
        let JsonValue::Object(row) = parsed else {
            return Err(format!(
                "{LEVEL_C_RECEIPTS_FILE} line {} is not a JSON object",
                idx + 1
            ));
        };
        if field(&row, "dataset_id").and_then(text) == Some(dataset_id) {
            matched.push((row, trimmed));
        }
    }
    match matched.as_slice() {
        [(only, line)] => validate_corpus_receipt_row(root, only, line, capability_id, dataset_id),
        [] => Err(format!(
            "{LEVEL_C_RECEIPTS_FILE} has no validation receipt for dataset {dataset_id:?}"
        )),
        _ => Err(format!(
            "{LEVEL_C_RECEIPTS_FILE} lists dataset {dataset_id:?} more than once"
        )),
    }
}

fn check_known_red_comparisons(
    root: &Path,
    violations: &mut Vec<Violation>,
    decisions: &mut Vec<PolicyNote>,
) {
    let path = root.join(KNOWN_RED_FILE);
    if !path.is_file() {
        return;
    }
    let source = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) => {
            violations.push(violation(
                KNOWN_RED_FILE,
                format!("cannot read {KNOWN_RED_FILE}: {error}"),
            ));
            return;
        }
    };
    let parsed = match JsonParser::new(&source).finish() {
        Ok(value) => value,
        Err(error) => {
            violations.push(violation(
                KNOWN_RED_FILE,
                format!("{KNOWN_RED_FILE} is not valid JSON: {error}"),
            ));
            return;
        }
    };
    let Some(doc) = obj(&parsed) else {
        violations.push(violation(
            KNOWN_RED_FILE,
            format!("{KNOWN_RED_FILE} must be a JSON object"),
        ));
        return;
    };
    if field(doc, "schema").and_then(text) != Some(KNOWN_RED_SCHEMA) {
        violations.push(violation(
            KNOWN_RED_FILE,
            format!("{KNOWN_RED_FILE} must declare schema {KNOWN_RED_SCHEMA:?}"),
        ));
        return;
    }
    let Some(entries) = field(doc, "entries").and_then(arr) else {
        violations.push(violation(
            KNOWN_RED_FILE,
            format!("{KNOWN_RED_FILE} has no \"entries\" array"),
        ));
        return;
    };
    let mut seen = BTreeSet::new();
    for (idx, item) in entries.iter().enumerate() {
        let Some(row) = obj(item) else {
            violations.push(violation(
                KNOWN_RED_FILE,
                format!("{KNOWN_RED_FILE} entries[{idx}] is not a JSON object"),
            ));
            continue;
        };
        let id = field(row, "id").and_then(text).unwrap_or_default();
        if id.is_empty() || !seen.insert(id.to_string()) {
            violations.push(violation(
                KNOWN_RED_FILE,
                format!("{KNOWN_RED_FILE} entries[{idx}] has missing or duplicate \"id\""),
            ));
            continue;
        }
        for required in ["file", "owner", "bead", "reason", "status"] {
            if field(row, required)
                .and_then(text)
                .is_none_or(str::is_empty)
            {
                violations.push(violation(
                    id,
                    format!("{KNOWN_RED_FILE} entry {id:?} needs non-empty string {required:?}"),
                ));
            }
        }
        if let Some(file_rel) = field(row, "file").and_then(text)
            && !file_rel.is_empty()
            && !root.join(file_rel).is_file()
        {
            violations.push(violation(
                id,
                format!("{KNOWN_RED_FILE} entry {id:?} cites missing file {file_rel:?}"),
            ));
        }
    }
    decisions.push(note(
        "<repo>",
        "known-red-registry",
        format!(
            "{} known-red or diagnostic comparisons tracked in {KNOWN_RED_FILE}",
            entries.len()
        ),
    ));
}

fn check_l4_corpus_bars(
    root: &Path,
    entry: &Entry,
    admitted_runs: &[ReceiptRun],
    violations: &mut Vec<Violation>,
    decisions: &mut Vec<PolicyNote>,
) {
    if entry.corpora.is_empty() {
        violations.push(violation(
            &entry.id,
            format!(
                "capability {:?} claims {} but cites no `corpus` evidence; L4 is validation \
                 against an external corpus over a stated domain",
                entry.id, entry.level
            ),
        ));
    }
    for dataset_id in &entry.corpora {
        match check_corpus_receipt(root, &entry.id, dataset_id) {
            Ok(summary) => {
                let bound = admitted_runs.iter().any(|run| {
                    let bin_ok = run.binary_sha256.as_deref() == Some(summary.binary_sha256.as_str());
                    let ds_ok = run.dataset_id.as_deref() == Some(dataset_id.as_str());
                    let hash_ok =
                        run.plan_or_run_hash.as_deref() == Some(summary.plan_or_run_hash.as_str());
                    let script_ok = summary
                        .lane_script
                        .as_deref()
                        .is_none_or(|ls| !entry.lanes.iter().any(|l| l == ls) || ls == run.script);
                    bin_ok && ds_ok && hash_ok && script_ok && run.pires_runs == summary.pires_runs
                });
                if !bound {
                    violations.push(violation(
                        &entry.id,
                        format!(
                            "capability {:?} L4 corpus receipt {:?} (binary_sha256={}, plan_or_run_hash={}) \
                             is not matched by any admitted non-stale spine receipt binding the same stage, \
                             dataset_id, binary_sha256, lane script, plan_or_run_hash and ledger runs",
                            entry.id, dataset_id, summary.binary_sha256, summary.plan_or_run_hash
                        ),
                    ));
                } else {
                    decisions.push(note(
                        &entry.id,
                        "corpus-receipt",
                        format!(
                            "L4 dataset={dataset_id} observed_max_rel={:.6} max_allowed_rel={:.6} rungs={} verdict=pass",
                            summary.observed_max_rel, summary.max_allowed_rel, summary.rungs
                        ),
                    ));
                }
            }
            Err(error) => violations.push(violation(
                &entry.id,
                format!(
                    "capability {:?} L4 corpus receipt {:?} is not admitted: {error}",
                    entry.id, dataset_id
                ),
            )),
        }
    }
}

fn check_level_bars(
    root: &Path,
    entries: &[Entry],
    violations: &mut Vec<Violation>,
    decisions: &mut Vec<PolicyNote>,
) {
    for entry in entries {
        let Some(index) = level_index(&entry.level) else {
            continue;
        };
        // L2+ : must cite at least one resolvable test.
        if index >= 1 && !entry.kinds.contains("test") {
            violations.push(violation(
                &entry.id,
                format!(
                    "capability {:?} claims {} but cites no `test` evidence; L2 and above require \
                     a named, resolvable test (docs/MATURITY_LEVELS.md)",
                    entry.id, entry.level
                ),
            ));
        }
        // L3+ : must cite an e2e lane and a retained receipt for this exact
        // capability stage. A script exists only as an intention until its
        // recorded run proves the stage executed at a current-enough HEAD.
        if index >= 2 && !entry.kinds.contains("lane") {
            violations.push(violation(
                &entry.id,
                format!(
                    "capability {:?} claims {} but cites no `lane` evidence; L3 and above require \
                     an end-to-end lane, not only unit tests",
                    entry.id, entry.level
                ),
            ));
        }
        if index >= 2 && entry.receipts.is_empty() {
            violations.push(violation(
                &entry.id,
                format!(
                    "capability {:?} claims {} but cites no `receipt` evidence; L3 and above \
                     require a retained executed-stage receipt",
                    entry.id, entry.level
                ),
            ));
        }
        // M5 transitive non-test producer-AST Merkle freshness closure (L3+).
        let live_merkle = if index >= 2 {
            if entry.producer_closure.is_empty() {
                violations.push(violation(
                    &entry.id,
                    format!(
                        "capability {:?} claims {} without a non-empty \"producer_closure\" \
                         declaration (M5 transitive producer-AST freshness gate)",
                        entry.id, entry.level
                    ),
                ));
                None
            } else {
                match crate::producer_merkle::compute_producer_merkle_root(
                    root,
                    &entry.producer_closure,
                ) {
                    Ok(report) => Some(report),
                    Err(err) => {
                        violations.push(violation(
                            &entry.id,
                            format!(
                                "capability {:?} {} producer_closure failed to hash: {err}",
                                entry.id, entry.level
                            ),
                        ));
                        None
                    }
                }
            }
        } else if !entry.producer_closure.is_empty() {
            crate::producer_merkle::compute_producer_merkle_root(root, &entry.producer_closure)
                .ok()
        } else {
            None
        };

        // Check EVERY cited receipt at EVERY level: no capability may cite a
        // receipt older than its lane's last change without an explicit
        // `"stale": true` flag, and a stale receipt cannot uphold L3+.
        let mut admitted_runs: Vec<ReceiptRun> = Vec::new();
        for receipt in &entry.receipts {
            if receipt.stale {
                if index >= 2 {
                    violations.push(violation(
                        &entry.id,
                        format!(
                            "capability {:?} claims {} but receipt {:?} stage {:?} is flagged stale; \
                             re-run the cited lane or demote the capability below L3",
                            entry.id, entry.level, receipt.path, receipt.stage
                        ),
                    ));
                } else {
                    match std::fs::read_to_string(root.join(&receipt.path))
                        .map_err(|error| {
                            format!("cannot read receipt {:?}: {error}", receipt.path)
                        })
                        .and_then(|source| {
                            receipt_stage_run(&source, &entry.id, &receipt.stage)
                        }) {
                        Ok(run) => decisions.push(note(
                            &entry.id,
                            "stale-receipt",
                            format!(
                                "{} historical receipt={} HEAD={} stage={} flagged stale",
                                entry.level, receipt.path, run.head, receipt.stage
                            ),
                        )),
                        Err(error) => violations.push(violation(
                            &entry.id,
                            format!(
                                "capability {:?} stale receipt {:?} stage {:?} is malformed: {error}",
                                entry.id, receipt.path, receipt.stage
                            ),
                        )),
                    }
                }
                continue;
            }
            let verdict = std::fs::read_to_string(root.join(&receipt.path))
                .map_err(|error| format!("cannot read receipt {:?}: {error}", receipt.path))
                .and_then(|source| receipt_stage_run(&source, &entry.id, &receipt.stage))
                .and_then(|run| {
                    let mut verified_files: Option<&BTreeMap<String, String>> = None;
                    let mut commit_merkle_hex: Option<String> = None;
                    if index >= 2 {
                        let Some(expected) = live_merkle.as_ref() else {
                            return Err("producer_closure could not be hashed for M5 freshness verification".to_string());
                        };
                        let Some(recorded) = run.producer_merkle_root.as_deref() else {
                            return Err(format!(
                                "receipt lacks required 64-hex \"producer_merkle_root\" \
                                 (capability={} commit={} live={} files={}); \
                                 re-run the lane so it stamps producer_merkle_root from the tree it built",
                                entry.id, run.head, expected.root_hex, expected.file_count
                            ));
                        };
                        // When git history is present, recompute the producer Merkle root at
                        // the exact commit named by the receipt (`run.head`) and refuse any
                        // mismatch — catching receipts whose hash was re-stamped to match the
                        // live tree without re-running the lane on a new commit (bead .29.5).
                        if root.join(".git").exists() {
                            let at_commit =
                                crate::producer_merkle::compute_producer_merkle_root_at_commit(
                                    root,
                                    &run.head,
                                    &entry.producer_closure,
                                )
                                .map_err(|err| {
                                    format!(
                                        "cannot recompute producer_merkle_root at receipt commit \
                                         (capability={} commit={} recorded={recorded} live={}): {err}",
                                        entry.id, run.head, expected.root_hex
                                    )
                                })?;
                            if recorded != at_commit.root_hex {
                                return Err(format!(
                                    "re-stamped or commit-mismatched producer_merkle_root: \
                                     capability={} commit={} recorded={recorded} recomputed={} live={} \
                                     ({} files in {:?}); receipt hash does not match the source at its \
                                     named commit — re-run cited lane {:?} and retain its receipt",
                                    entry.id,
                                    run.head,
                                    at_commit.root_hex,
                                    expected.root_hex,
                                    at_commit.file_count,
                                    entry.producer_closure,
                                    run.script
                                ));
                            }
                            commit_merkle_hex = Some(at_commit.root_hex);
                        }
                        if recorded != expected.root_hex {
                            let recomputed = commit_merkle_hex
                                .as_deref()
                                .unwrap_or("unavailable-gitless");
                            return Err(format!(
                                "stale producer_merkle_root: capability={} commit={} \
                                 recorded={recorded} recomputed={recomputed} live={} \
                                 ({} files in {:?}); re-run cited lane {:?} and refresh receipt",
                                entry.id,
                                run.head,
                                expected.root_hex,
                                expected.file_count,
                                entry.producer_closure,
                                run.script
                            ));
                        }
                        verified_files = Some(&expected.file_hashes);
                    }
                    receipt_head_covers_lanes(
                        root,
                        &run.head,
                        &run.script,
                        &entry.lanes,
                        verified_files,
                    )?;
                    Ok((run, commit_merkle_hex))
                });
            match verdict {
                Ok((run, commit_merkle_hex)) => {
                    if let Some(m) = live_merkle.as_ref()
                        && run.producer_merkle_root.as_deref() == Some(m.root_hex.as_str())
                    {
                        let recomputed = commit_merkle_hex
                            .as_deref()
                            .unwrap_or("gitless");
                        decisions.push(note(
                            &entry.id,
                            "producer-merkle-fresh",
                            format!(
                                "{} capability={} receipt={} commit={} recorded={} recomputed={} live={} producer_merkle_root={} files={}",
                                entry.level,
                                entry.id,
                                receipt.path,
                                run.head,
                                m.root_hex,
                                recomputed,
                                m.root_hex,
                                &m.root_hex[..16],
                                m.file_count
                            ),
                        ));
                    }
                    decisions.push(note(
                        &entry.id,
                        "executed-receipt",
                        format!(
                            "{} receipt={} HEAD={} stage={} verdict=executed",
                            entry.level, receipt.path, run.head, receipt.stage
                        ),
                    ));
                    admitted_runs.push(run);
                }
                Err(error) => violations.push(violation(
                    &entry.id,
                    format!(
                        "capability {:?} {} receipt {:?} stage {:?} is not admitted: {error} \
                         (re-run the lane, or flag \"stale\": true and keep level <= L2)",
                        entry.id, entry.level, receipt.path, receipt.stage
                    ),
                )),
            }
        }
        // L4+ : must cite corpus validation backed by a retained passing
        // Level-C validation receipt in data/vv-corpus/level-c/receipts-v1.jsonl
        // cross-bound to an admitted non-stale executed-stage spine receipt.
        if index >= 3 {
            check_l4_corpus_bars(root, entry, &admitted_runs, violations, decisions);
        }
        // L5 : must cite a written support policy document.
        if index >= 4 && !entry.kinds.contains("doc") {
            violations.push(violation(
                &entry.id,
                format!(
                    "capability {:?} claims L5 but cites no `doc` evidence; L5 requires a written \
                     support policy, not an intention",
                    entry.id
                ),
            ));
        }
    }
}

/// Compare against the last committed registry and classify each level change.
/// Promotions are the signal bead `.2.3` gates on; demotions always pass.
fn check_transitions(root: &Path, current: &[Entry], decisions: &mut Vec<PolicyNote>) {
    let output = std::process::Command::new("git")
        .args(["show", &format!("HEAD:{REGISTRY_FILE}")])
        .current_dir(root)
        .output();
    let Ok(output) = output else { return };
    if !output.status.success() {
        // No committed registry yet: the whole file is new, which is not a
        // promotion of anything.
        decisions.push(note(
            "<repo>",
            "baseline",
            format!("{REGISTRY_FILE} has no committed predecessor; recording the initial baseline"),
        ));
        return;
    }
    let Ok(previous_text) = String::from_utf8(output.stdout) else {
        return;
    };
    let mut ignored = Vec::new();
    let previous = parse_registry(&previous_text, "<committed>", &mut ignored);
    let baseline: BTreeMap<&str, &str> = previous
        .iter()
        .map(|entry| (entry.id.as_str(), entry.level.as_str()))
        .collect();

    for entry in current {
        let Some(index) = level_index(&entry.level) else {
            continue;
        };
        match baseline.get(entry.id.as_str()) {
            None => decisions.push(note(
                &entry.id,
                "introduced",
                format!(
                    "capability {:?} is new to the registry at {}",
                    entry.id, entry.level
                ),
            )),
            Some(before) => {
                let Some(before_index) = level_index(before) else {
                    continue;
                };
                if index > before_index {
                    decisions.push(note(
                        &entry.id,
                        "promotion",
                        format!(
                            "capability {:?} is being PROMOTED {before} -> {}; the claim-integrity \
                             gate (bead f85xj.2.3) must clear this before it lands",
                            entry.id, entry.level
                        ),
                    ));
                } else if index < before_index {
                    decisions.push(note(
                        &entry.id,
                        "demotion",
                        format!(
                            "capability {:?} is being DEMOTED {before} -> {}; demotions are always \
                             allowed and are logged, never blocked",
                            entry.id, entry.level
                        ),
                    ));
                }
            }
        }
    }
    for (id, before) in &baseline {
        if !current.iter().any(|entry| entry.id == *id) {
            decisions.push(note(
                id,
                "withdrawn",
                format!("capability {id:?} was removed from the registry (was {before})"),
            ));
        }
    }
}

/// Compute and print canonical non-test producer-AST Merkle roots for
/// capability entries declaring `producer_closure` (used by `xtask producer-merkle`).
/// When `commit` is `Some(sha)`, hashes the exact git tree at `sha` instead of
/// the live working tree.
pub fn print_producer_merkle(
    root: &Path,
    target_id: Option<&str>,
    commit: Option<&str>,
) -> Result<String, String> {
    let source = std::fs::read_to_string(root.join(REGISTRY_FILE))
        .map_err(|e| format!("cannot read {REGISTRY_FILE}: {e}"))?;
    let mut violations = Vec::new();
    let entries = parse_registry(&source, REGISTRY_FILE, &mut violations);
    if !violations.is_empty() {
        return Err(format!("registry has {} structural violation(s)", violations.len()));
    }
    let mut out = String::new();
    let mut matched = 0usize;
    for entry in &entries {
        if let Some(t) = target_id
            && entry.id != t
        {
            continue;
        }
        if entry.producer_closure.is_empty() {
            if target_id.is_some() {
                return Err(format!(
                    "capability {:?} has no producer_closure declaration",
                    entry.id
                ));
            }
            continue;
        }
        let report = match commit {
            Some(sha) => crate::producer_merkle::compute_producer_merkle_root_at_commit(
                root,
                sha,
                &entry.producer_closure,
            )?,
            None => crate::producer_merkle::compute_producer_merkle_root(
                root,
                &entry.producer_closure,
            )?,
        };
        if let Some(sha) = commit {
            let _ = writeln!(
                out,
                "{{\"capability\":\"{}\",\"level\":\"{}\",\"commit\":\"{}\",\"producer_merkle_root\":\"{}\",\"file_count\":{}}}",
                entry.id, entry.level, sha, report.root_hex, report.file_count
            );
        } else {
            let _ = writeln!(
                out,
                "{{\"capability\":\"{}\",\"level\":\"{}\",\"producer_merkle_root\":\"{}\",\"file_count\":{}}}",
                entry.id, entry.level, report.root_hex, report.file_count
            );
        }
        matched += 1;
    }
    if matched == 0 {
        return Err(match target_id {
            Some(t) => format!("capability {t:?} not found in {REGISTRY_FILE}"),
            None => "no capabilities declare producer_closure".to_string(),
        });
    }
    Ok(out)
}

/// Registry check: see the module docs for the five rules.
pub fn check_maturity(root: &Path) -> MaturityReport {
    let mut violations = Vec::new();
    let mut decisions = Vec::new();

    let path = root.join(REGISTRY_FILE);
    let Ok(source) = std::fs::read_to_string(&path) else {
        violations.push(violation(
            "<repo>",
            format!(
                "{REGISTRY_FILE} is missing — capability maturity is the spine of program \
                 governance and the claim-integrity promotion gate reads it (bead f85xj.16.1)"
            ),
        ));
        return MaturityReport {
            violations,
            decisions,
        };
    };

    let entries = parse_registry(&source, REGISTRY_FILE, &mut violations);
    if violations.is_empty() {
        let projection = check_readme_projection_entries(root, &entries);
        violations.extend(projection.violations);
        decisions.extend(projection.decisions);
    }
    resolve_refs(root, &source, &mut violations);
    check_level_bars(root, &entries, &mut violations, &mut decisions);
    check_known_red_comparisons(root, &mut violations, &mut decisions);
    check_transitions(root, &entries, &mut decisions);

    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for entry in &entries {
        *counts.entry(entry.level.as_str()).or_default() += 1;
    }
    decisions.push(note(
        "<repo>",
        "inventory",
        format!(
            "{} capabilities recorded: {}",
            entries.len(),
            LEVELS
                .iter()
                .map(|level| format!("{level}={}", counts.get(level).copied().unwrap_or(0)))
                .collect::<Vec<_>>()
                .join(" ")
        ),
    ));

    MaturityReport {
        violations,
        decisions,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn registry(level: &str, evidence: &str) -> String {
        format!(
            r#"{{"schema":"{REGISTRY_SCHEMA}","capabilities":[
                {{"id":"a.b","title":"T","owner":"o","level":"{level}",
                  "last_review":"2026-07-22","crates":["fs-x"],
                  "evidence":[{evidence}]}}]}}"#
        )
    }

    #[test]
    fn a_well_formed_entry_passes_structural_checks() {
        let mut v = Vec::new();
        let entries = parse_registry(
            &registry(
                "L1",
                r#"{"kind":"contract","ref":"crates/fs-x/CONTRACT.md"}"#,
            ),
            "t",
            &mut v,
        );
        assert!(v.is_empty(), "{v:?}");
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].level, "L1");
    }

    #[test]
    fn structural_defects_are_each_caught() {
        // Bad schema.
        let mut v = Vec::new();
        parse_registry(r#"{"schema":"wrong","capabilities":[]}"#, "t", &mut v);
        assert!(
            v.iter().any(|x| x.detail.contains("declares schema")),
            "{v:?}"
        );

        // Not JSON.
        let mut v = Vec::new();
        parse_registry("{not json", "t", &mut v);
        assert!(
            v.iter().any(|x| x.detail.contains("not valid JSON")),
            "{v:?}"
        );

        // Unknown level.
        let mut v = Vec::new();
        parse_registry(
            &registry("L9", r#"{"kind":"doc","ref":"README.md"}"#),
            "t",
            &mut v,
        );
        assert!(
            v.iter().any(|x| x.detail.contains("expected one of")),
            "{v:?}"
        );

        // Bad date.
        let mut v = Vec::new();
        let bad =
            registry("L1", r#"{"kind":"doc","ref":"README.md"}"#).replace("2026-07-22", "22/07/26");
        parse_registry(&bad, "t", &mut v);
        assert!(v.iter().any(|x| x.detail.contains("YYYY-MM-DD")), "{v:?}");

        // Missing crate scope.
        let mut v = Vec::new();
        let unscoped =
            registry("L1", r#"{"kind":"doc","ref":"README.md"}"#).replace(r#"["fs-x"]"#, "[]");
        parse_registry(&unscoped, "t", &mut v);
        assert!(v.iter().any(|x| x.detail.contains("crates")), "{v:?}");

        // Unknown evidence kind.
        let mut v = Vec::new();
        parse_registry(
            &registry("L1", r#"{"kind":"vibes","ref":"x"}"#),
            "t",
            &mut v,
        );
        assert!(v.iter().any(|x| x.detail.contains("unknown kind")), "{v:?}");

        // Duplicate ids.
        let mut v = Vec::new();
        let dup = format!(
            r#"{{"schema":"{REGISTRY_SCHEMA}","capabilities":[
              {{"id":"d","title":"T","owner":"o","level":"L1","last_review":"2026-07-22",
                "crates":["c"],"evidence":[]}},
              {{"id":"d","title":"T","owner":"o","level":"L1","last_review":"2026-07-22",
                "crates":["c"],"evidence":[]}}]}}"#
        );
        parse_registry(&dup, "t", &mut v);
        assert!(
            v.iter().any(|x| x.detail.contains("more than once")),
            "{v:?}"
        );
    }

    #[test]
    fn level_bars_require_their_evidence_kinds() {
        let bar = |level: &str, kinds: &[&str]| {
            let entries = vec![Entry {
                id: "cap".to_string(),
                title: "Capability".to_string(),
                level: level.to_string(),
                crates: vec!["fs-cap".to_string()],
                notes: "Boundary".to_string(),
                kinds: kinds.iter().map(|k| (*k).to_string()).collect(),
                lanes: Vec::new(),
                receipts: Vec::new(),
                corpora: Vec::new(),
                producer_closure: Vec::new(),
            }];
            let mut v = Vec::new();
            let mut decisions = Vec::new();
            check_level_bars(Path::new("."), &entries, &mut v, &mut decisions);
            v
        };
        assert!(bar("L1", &[]).is_empty(), "L1 needs no test evidence");
        assert!(bar("L2", &[]).iter().any(|x| x.detail.contains("`test`")));
        assert!(bar("L2", &["test"]).is_empty());
        assert!(
            bar("L3", &["test"])
                .iter()
                .any(|x| x.detail.contains("`lane`"))
        );
        assert!(
            bar("L4", &["test", "lane"])
                .iter()
                .any(|x| x.detail.contains("`corpus`"))
        );
        assert!(
            bar("L5", &["test", "lane", "corpus"])
                .iter()
                .any(|x| x.detail.contains("support policy"))
        );
    }

    #[test]
    fn l3_receipt_requires_its_capability_stage_to_be_executed() {
        let root =
            std::env::temp_dir().join(format!("fsim-maturity-receipt-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("scripts/e2e")).unwrap();
        std::fs::write(root.join("scripts/e2e/cooling_01.sh"), "#!/bin/sh\n").unwrap();
        let git = |args: &[&str]| {
            let output = std::process::Command::new("git")
                .args(args)
                .current_dir(&root)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "git {args:?}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            String::from_utf8(output.stdout).unwrap().trim().to_string()
        };
        git(&["init", "-q", "-b", "main"]);
        git(&["config", "user.email", "maturity-test@example.invalid"]);
        git(&["config", "user.name", "maturity-test"]);
        git(&["add", "scripts/e2e/cooling_01.sh"]);
        git(&["commit", "-qm", "lane"]);
        let lane_head = git(&["rev-parse", "HEAD"]);

        let mut parse_violations = Vec::new();
        let entries = parse_registry(
            &registry(
                "L3",
                r#"{"kind":"test","ref":"xtask/src/maturity.rs::l3_receipt_requires_its_capability_stage_to_be_executed"},{"kind":"lane","ref":"scripts/e2e/cooling_01.sh"},{"kind":"receipt","ref":"spine-e2e-summary.json","stage":"conduction"}"#,
            ),
            "synthetic",
            &mut parse_violations,
        );
        assert!(
            parse_violations.is_empty(),
            "synthetic registry: {parse_violations:?}"
        );
        let mut entries = entries;
        entries[0].receipts[0].path = "receipt.json".to_string();
        entries[0].producer_closure = vec!["scripts/e2e/cooling_01.sh".to_string()];
        let merkle = crate::producer_merkle::compute_producer_merkle_root(
            &root,
            &entries[0].producer_closure,
        )
        .unwrap()
        .root_hex;

        let missing_stage = format!(
            r#"{{
            "schema":"frankensim-spine-e2e-receipt-v1",
            "run":{{"head_sha":"{lane_head}","script":"scripts/e2e/cooling_01.sh","producer_merkle_root":"{merkle}"}},
            "stages":[{{"capability":"a.b","stage":"flow","status":"executed"}}]
        }}"#
        );
        std::fs::write(root.join("receipt.json"), missing_stage).unwrap();
        let mut violations = Vec::new();
        let mut decisions = Vec::new();
        check_level_bars(&root, &entries, &mut violations, &mut decisions);
        assert!(
            violations.iter().any(|violation| violation
                .detail
                .contains("does not list capability \"a.b\" stage \"conduction\" as executed")),
            "missing stage must be a gate violation: {violations:?}"
        );

        let executed = format!(
            r#"{{
            "schema":"frankensim-spine-e2e-receipt-v1",
            "run":{{"head_sha":"{lane_head}","script":"scripts/e2e/cooling_01.sh","producer_merkle_root":"{merkle}"}},
            "stages":[{{"capability":"a.b","stage":"conduction","status":"executed"}}]
        }}"#
        );
        std::fs::write(root.join("receipt.json"), &executed).unwrap();
        let mut violations = Vec::new();
        let mut decisions = Vec::new();
        check_level_bars(&root, &entries, &mut violations, &mut decisions);
        assert!(
            violations.is_empty(),
            "executed stage must pass the maturity gate: {violations:?}"
        );
        assert_eq!(
            decisions
                .iter()
                .filter(|decision| decision.verdict == "executed-receipt")
                .count(),
            1,
            "executed stage must emit one receipt decision: {decisions:?}"
        );

        let wrong_script =
            executed.replace("scripts/e2e/cooling_01.sh", "scripts/e2e/unrelated.sh");
        std::fs::write(root.join("receipt.json"), wrong_script).unwrap();
        let mut violations = Vec::new();
        let mut decisions = Vec::new();
        check_level_bars(&root, &entries, &mut violations, &mut decisions);
        assert!(
            violations
                .iter()
                .any(|violation| violation.detail.contains("run.script")),
            "a receipt from another script must be a gate violation: {violations:?}"
        );

        git(&["checkout", "-qb", "foreign"]);
        std::fs::write(root.join("foreign"), "divergent receipt\n").unwrap();
        git(&["add", "foreign"]);
        git(&["commit", "-qm", "foreign receipt"]);
        let foreign_head = git(&["rev-parse", "HEAD"]);
        git(&["checkout", "-q", "main"]);
        std::fs::write(
            root.join("receipt.json"),
            executed.replace(&lane_head, &foreign_head),
        )
        .unwrap();
        let mut violations = Vec::new();
        let mut decisions = Vec::new();
        check_level_bars(&root, &entries, &mut violations, &mut decisions);
        assert!(
            violations
                .iter()
                .any(|violation| violation.detail.contains("not reachable from current HEAD")),
            "a divergent receipt HEAD must be a gate violation: {violations:?}"
        );

        let foreign_schema =
            executed.replace("frankensim-spine-e2e-receipt-v1", "unadmitted-receipt-v1");
        std::fs::write(root.join("receipt.json"), foreign_schema).unwrap();
        let mut violations = Vec::new();
        let mut decisions = Vec::new();
        check_level_bars(&root, &entries, &mut violations, &mut decisions);
        assert!(
            violations
                .iter()
                .any(|violation| violation.detail.contains("is not the admitted")),
            "foreign receipt schema must be a gate violation: {violations:?}"
        );

        let duplicate_stage = r#"{
            "schema":"frankensim-spine-e2e-receipt-v1",
            "run":{"head_sha":"0123456789abcdef0123456789abcdef01234567","script":"scripts/e2e/cooling_01.sh"},
            "stages":[
                {"capability":"a.b","stage":"conduction","status":"executed"},
                {"capability":"a.b","stage":"conduction","status":"failed"}
            ]
        }"#;
        std::fs::write(root.join("receipt.json"), duplicate_stage).unwrap();
        let mut violations = Vec::new();
        let mut decisions = Vec::new();
        check_level_bars(&root, &entries, &mut violations, &mut decisions);
        assert!(
            violations
                .iter()
                .any(|violation| violation.detail.contains("more than once")),
            "duplicate stage rows must be a gate violation: {violations:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn unresolvable_evidence_refs_are_violations() {
        let base = std::env::temp_dir().join(format!("fsim-maturity-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("crates/fs-x/tests")).unwrap();
        std::fs::write(base.join("crates/fs-x/tests/t.rs"), "fn real_case() {}\n").unwrap();

        // Present file + present symbol resolves.
        let mut v = Vec::new();
        resolve_refs(
            &base,
            &registry(
                "L2",
                r#"{"kind":"test","ref":"crates/fs-x/tests/t.rs::real_case"}"#,
            ),
            &mut v,
        );
        assert!(v.is_empty(), "{v:?}");

        // Missing symbol is caught — a renamed test voids the level.
        let mut v = Vec::new();
        resolve_refs(
            &base,
            &registry(
                "L2",
                r#"{"kind":"test","ref":"crates/fs-x/tests/t.rs::ghost_case"}"#,
            ),
            &mut v,
        );
        assert!(
            v.iter().any(|x| x.detail.contains("no `fn ghost_case`")),
            "{v:?}"
        );

        // Missing file is caught.
        let mut v = Vec::new();
        resolve_refs(
            &base,
            &registry(
                "L2",
                r#"{"kind":"test","ref":"crates/fs-x/tests/gone.rs::real_case"}"#,
            ),
            &mut v,
        );
        assert!(
            v.iter().any(|x| x.detail.contains("does not exist")),
            "{v:?}"
        );

        // corpus refs are dataset IDs checked by check_level_bars, not file paths.
        let mut v = Vec::new();
        resolve_refs(
            &base,
            &registry("L4", r#"{"kind":"corpus","ref":"no-such-dataset"}"#),
            &mut v,
        );
        assert!(
            v.is_empty(),
            "file-path resolve_refs leaves corpus dataset IDs to check_level_bars: {v:?}"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn l4_corpus_receipt_admits_l4_and_removing_it_forces_demotion() {
        let root = std::env::temp_dir().join(format!("fsim-maturity-l4-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("scripts/e2e")).unwrap();
        std::fs::create_dir_all(root.join("data/vv-corpus/level-c")).unwrap();
        std::fs::write(root.join("scripts/e2e/level_c.sh"), "#!/bin/sh\n").unwrap();
        let git = |args: &[&str]| {
            let output = std::process::Command::new("git")
                .args(args)
                .current_dir(&root)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "git {args:?}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            String::from_utf8(output.stdout).unwrap().trim().to_string()
        };
        git(&["init", "-q", "-b", "main"]);
        git(&["config", "user.email", "maturity-l4@example.invalid"]);
        git(&["config", "user.name", "maturity-l4"]);
        git(&["add", "scripts/e2e/level_c.sh"]);
        git(&["commit", "-qm", "lane"]);
        let lane_head = git(&["rev-parse", "HEAD"]);

        let h = "a".repeat(64);
        let merkle = crate::producer_merkle::compute_producer_merkle_root(
            &root,
            &["scripts/e2e/level_c.sh".to_string()],
        )
        .unwrap()
        .root_hex;
        let spine = format!(
            r#"{{"schema":"{SPINE_E2E_RECEIPT_SCHEMA}","run":{{"head_sha":"{lane_head}","script":"scripts/e2e/level_c.sh","binary_sha256":"{h}","producer_merkle_root":"{merkle}"}},"stages":[{{"capability":"a.b","stage":"val","status":"executed","dataset_id":"ds-exp-1","plan_or_run_hash":"{h}"}}]}}"#
        );
        std::fs::write(root.join("spine.json"), spine).unwrap();

        let good_row = format!(
            r#"{{"schema":"{LEVEL_C_RECEIPT_SCHEMA}","dataset_id":"ds-exp-1","capability_id":"a.b","verdict":"pass","plan_or_run_hash":"{h}","lane_script":"scripts/e2e/level_c.sh","machine_fingerprint":{{"binary_sha256":"{h}"}},"ladder":[{{"rung":0,"max_rel_err":0.06}},{{"rung":1,"max_rel_err":0.04}}],"acceptance_envelope":{{"observed_max_rel":0.04,"max_allowed_rel":0.08}}}}"#,
        );
        std::fs::write(root.join(LEVEL_C_RECEIPTS_FILE), format!("{good_row}\n")).unwrap();

        let mut parse_v = Vec::new();
        let mut entries = parse_registry(
            &registry(
                "L4",
                r#"{"kind":"test","ref":"t.rs::f"},{"kind":"lane","ref":"scripts/e2e/level_c.sh"},{"kind":"receipt","ref":"spine.json","stage":"val"},{"kind":"corpus","ref":"ds-exp-1"}"#,
            ),
            "synthetic",
            &mut parse_v,
        );
        assert!(parse_v.is_empty(), "{parse_v:?}");
        entries[0].producer_closure = vec!["scripts/e2e/level_c.sh".to_string()];

        // 1. Valid passing Level-C receipt admits L4.
        let mut v = Vec::new();
        let mut d = Vec::new();
        check_level_bars(&root, &entries, &mut v, &mut d);
        assert!(v.is_empty(), "valid L4 receipt must pass: {v:?}");
        assert!(
            d.iter()
                .any(|n| n.verdict == "corpus-receipt" && n.detail.contains("dataset=ds-exp-1")),
            "expected corpus-receipt decision: {d:?}"
        );

        // 2. Failing verdict blocks L4.
        std::fs::write(
            root.join(LEVEL_C_RECEIPTS_FILE),
            format!("{}\n", good_row.replace("\"pass\"", "\"fail\"")),
        )
        .unwrap();
        let mut v = Vec::new();
        let mut d = Vec::new();
        check_level_bars(&root, &entries, &mut v, &mut d);
        assert!(
            v.iter().any(|x| x.detail.contains("verdict is \"fail\"")),
            "failing corpus verdict must block L4: {v:?}"
        );

        // 3. Exceeded envelope blocks L4 even with verdict=pass.
        std::fs::write(
            root.join(LEVEL_C_RECEIPTS_FILE),
            format!("{}\n", good_row.replace("0.04", "0.12")),
        )
        .unwrap();
        let mut v = Vec::new();
        let mut d = Vec::new();
        check_level_bars(&root, &entries, &mut v, &mut d);
        assert!(
            v.iter()
                .any(|x| x.detail.contains("exceeds max_allowed_rel")),
            "exceeded acceptance envelope must block L4: {v:?}"
        );

        // 4. Empty/malformed ladder rungs block L4.
        std::fs::write(
            root.join(LEVEL_C_RECEIPTS_FILE),
            format!(
                "{}\n",
                good_row.replace(
                    r#"[{"rung":0,"max_rel_err":0.06},{"rung":1,"max_rel_err":0.04}]"#,
                    r#"[{},{}]"#
                )
            ),
        )
        .unwrap();
        let mut v = Vec::new();
        let mut d = Vec::new();
        check_level_bars(&root, &entries, &mut v, &mut d);
        assert!(
            v.iter()
                .any(|x| x.detail.contains("non-negative finite \"max_rel_err\"")),
            "empty ladder rungs must block L4: {v:?}"
        );

        // 4b. Finest ladder rung error exceeding reported observed_max_rel blocks L4.
        std::fs::write(
            root.join(LEVEL_C_RECEIPTS_FILE),
            format!(
                "{}\n",
                good_row.replace(r#""rung":1,"max_rel_err":0.04"#, r#""rung":1,"max_rel_err":0.25"#)
            ),
        )
        .unwrap();
        let mut v = Vec::new();
        let mut d = Vec::new();
        check_level_bars(&root, &entries, &mut v, &mut d);
        assert!(
            v.iter()
                .any(|x| x.detail.contains("finest ladder max_rel_err")),
            "inconsistent finest rung error must block L4: {v:?}"
        );

        // 5. Removing the receipt blocks L4.
        std::fs::write(root.join(LEVEL_C_RECEIPTS_FILE), "").unwrap();
        let mut v = Vec::new();
        let mut d = Vec::new();
        check_level_bars(&root, &entries, &mut v, &mut d);
        assert!(
            v.iter()
                .any(|x| x.detail.contains("has no validation receipt")),
            "removed corpus receipt must block L4: {v:?}"
        );

        // 6. Demoting from L4 to L3 clears the gate when the L3 spine receipt still holds.
        entries[0].level = "L3".to_string();
        let mut v = Vec::new();
        let mut d = Vec::new();
        check_level_bars(&root, &entries, &mut v, &mut d);
        assert!(
            v.is_empty(),
            "demotion from L4 to L3 must clear the gate: {v:?}"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Run against the actual --pires-only solver output. This is separate
    /// from the pinned corpus so it can never grant a producer promotion.
    #[test]
    #[ignore = "requires FRANKENSIM_PIRES_RECEIPT from level_c_validation.py --pires-only"]
    fn pires_solver_receipt_reopens_and_rejects_crossed_runs() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let path = std::env::var_os("FRANKENSIM_PIRES_RECEIPT").expect("fresh solver receipt");
        let source = std::fs::read_to_string(path).unwrap();
        let read = |s: &str| {
            let parsed = JsonParser::new(s).finish().unwrap();
            validate_corpus_receipt_row(
                root,
                obj(&parsed).unwrap(),
                s,
                "cli.cooling-cht",
                PIRES_FONSECA_DATASET_ID,
            )
        };
        let check = |s: &str| fs_vvreg::level_c_receipts::parse_level_c_receipts(s);
        assert!(
            check(&source)
                .unwrap()
                .passing_for_dataset(PIRES_FONSECA_DATASET_ID)
                .is_some()
        );
        let accepted = read(&source).unwrap();
        let links = accepted.pires_runs.unwrap();
        assert_eq!(links.len(), 4);
        let reject = |case: &str, text: String, reason: &str| {
            let a = check(&text)
                .err()
                .expect("fs-vvreg accepted altered evidence")
                .to_string();
            let b = read(&text)
                .err()
                .expect("maturity accepted altered evidence");
            println!("{case}  fs-vvreg {a}  maturity {b}");
            assert!(
                a.contains(reason) && b.contains(reason),
                "{case}: {a} / {b}"
            );
        };
        let (run, artifact, root) = &links[&820];
        let (other, other_artifact, other_root) = &links[&1200];
        reject(
            "swapped runs",
            source
                .replace(run, "swap")
                .replace(other, run)
                .replace("swap", other),
            "run_id",
        );
        reject(
            "unrelated result",
            source.replacen(artifact, other_artifact, 1),
            "result artifact",
        );
        reject(
            "unrelated package",
            source.replacen(root, other_root, 1),
            "package root",
        );
        reject(
            "duplicate link",
            source.replacen(r#""re": 1200,"#, r#""re": 820,"#, 1),
            "duplicate ledger",
        );

        // Recompute the ordinary six-field digest after each change.
        let points = source
            .split_once(r#""points": "#)
            .unwrap()
            .1
            .split_once(']')
            .unwrap()
            .0;
        let points = format!("{points}]");
        let alter = |changed: String| {
            let digest = sha256_hex(changed.as_bytes()).unwrap();
            source
                .replace(&points, &changed)
                .replace(&accepted.plan_or_run_hash, &digest)
        };
        let (_, rest) = points.split_once("}, ").unwrap();
        reject("missing point", alter(format!("[{rest}")), "point");
        reject(
            "duplicate point",
            alter(points.replacen(r#""re": 1200.0,"#, r#""re": 820.0,"#, 1)),
            "duplicate",
        );
        let value = points
            .split_once(r#""nu_computed": "#)
            .unwrap()
            .1
            .split_once(',')
            .unwrap()
            .0;
        let shifted = format_py_decimal_6(value.parse::<f64>().unwrap() + 0.000001);
        reject(
            "changed Nu",
            alter(points.replacen(value, &shifted, 1)),
            "retained outflow",
        );
    }

    #[test]
    fn live_corpus_receipts_and_known_red_registry_are_clean() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        let source = std::fs::read_to_string(root.join(REGISTRY_FILE)).expect("read registry");
        let mut violations = Vec::new();
        let entries = parse_registry(&source, REGISTRY_FILE, &mut violations);
        assert!(violations.is_empty(), "parse_registry: {violations:?}");
        resolve_refs(root, &source, &mut violations);
        assert!(violations.is_empty(), "resolve_refs: {violations:?}");
        let projection = check_readme_projection_entries(root, &entries);
        assert!(
            projection.violations.is_empty(),
            "README projection: {:?}",
            projection.violations
        );
        let summary = check_corpus_receipt(
            root,
            "cli.cooling-cht",
            "pires-fonseca-2024-flat-strip-fins",
        )
        .expect("live L4 corpus receipt for cli.cooling-cht must pass");
        assert!(summary.observed_max_rel <= summary.max_allowed_rel);
        assert!(summary.rungs >= 3);
        let mut decisions = Vec::new();
        check_known_red_comparisons(root, &mut violations, &mut decisions);
        assert!(
            violations.is_empty(),
            "known-red comparisons: {violations:?}"
        );
        assert!(
            decisions.iter().any(|n| n.verdict == "known-red-registry"),
            "expected known-red-registry note: {decisions:?}"
        );
    }

    #[test]
    fn generated_capability_matrix_is_sorted_and_fails_on_one_stale_level() {
        let entries = vec![
            Entry {
                id: "z.last".to_string(),
                title: "Last".to_string(),
                level: "L1".to_string(),
                crates: vec!["fs-z".to_string()],
                notes: "Experimental boundary".to_string(),
                kinds: BTreeSet::new(),
                lanes: Vec::new(),
                receipts: Vec::new(),
                corpora: Vec::new(),
                producer_closure: Vec::new(),
            },
            Entry {
                id: "a.first".to_string(),
                title: "First".to_string(),
                level: "L2".to_string(),
                crates: vec!["fs-a".to_string(), "fs-b".to_string()],
                notes: "Verified against A | B".to_string(),
                kinds: BTreeSet::from(["test".to_string()]),
                lanes: Vec::new(),
                receipts: Vec::new(),
                corpora: Vec::new(),
                producer_closure: Vec::new(),
            },
        ];
        let generated = render_readme_matrix(&entries);
        assert!(
            generated.find("`a.first`").unwrap() < generated.find("`z.last`").unwrap(),
            "the projection is canonical by capability id"
        );
        assert!(generated.contains("A \\| B"), "Markdown pipes are escaped");
        assert!(check_readme_matrix_text(&generated, &entries).is_empty());

        let stale = generated.replacen("| L2 |", "| L3 |", 1);
        let violations = check_readme_matrix_text(&stale, &entries);
        assert_eq!(
            violations.len(),
            1,
            "one seeded maturity drift: {violations:?}"
        );
        assert!(violations[0].detail.contains("matrix is stale"));
    }

    #[test]
    fn readme_maturity_summary_is_exact_checked_against_registry_counts() {
        let entries = vec![
            Entry {
                id: "a".to_string(),
                title: "A".to_string(),
                level: "L1".to_string(),
                crates: vec!["fs-a".to_string()],
                notes: String::new(),
                kinds: BTreeSet::new(),
                lanes: Vec::new(),
                receipts: Vec::new(),
                corpora: Vec::new(),
                producer_closure: Vec::new(),
            },
            Entry {
                id: "b".to_string(),
                title: "B".to_string(),
                level: "L2".to_string(),
                crates: vec!["fs-b".to_string()],
                notes: String::new(),
                kinds: BTreeSet::new(),
                lanes: Vec::new(),
                receipts: Vec::new(),
                corpora: Vec::new(),
                producer_closure: Vec::new(),
            },
        ];
        let summary = concat!(
            "it registers 2 product-meaningful capabilities:\n",
            "| L1 | Experimental | 1 | boundary |\n",
            "| L2 | Verified | 1 | boundary |\n",
            "| L3 | Integrated | 0 | boundary |\n",
            "| L4 | Validated | 0 | boundary |\n",
            "| L5 | Supported | 0 | boundary |\n",
        );
        assert!(check_readme_summary_counts(summary, &entries).is_empty());
        let stale = summary.replacen("| L2 | Verified | 1 |", "| L2 | Verified | 9 |", 1);
        let violations = check_readme_summary_counts(&stale, &entries);
        assert_eq!(
            violations.len(),
            1,
            "one stale summary count: {violations:?}"
        );
        assert!(violations[0].detail.contains("L2"));

        let duplicated_total =
            format!("{summary}it also registers 2 product-meaningful capabilities:\n");
        let violations = check_readme_summary_counts(&duplicated_total, &entries);
        assert_eq!(
            violations.len(),
            1,
            "one duplicate-total defect: {violations:?}"
        );
        assert!(violations[0].detail.contains("exactly one"));
    }

    #[test]
    fn stale_receipt_rules_enforce_demotion_and_explicit_flag() {
        let base =
            std::env::temp_dir().join(format!("fsim-maturity-stale-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("scripts/e2e")).unwrap();
        let git = |args: &[&str]| {
            let status = std::process::Command::new("git")
                .args(args)
                .current_dir(&base)
                .status()
                .expect("git invocation");
            assert!(status.success(), "git {args:?} failed");
        };
        git(&["init", "-q"]);
        git(&["config", "user.email", "maturity-test@example.invalid"]);
        git(&["config", "user.name", "maturity-test"]);
        std::fs::write(base.join("scripts/e2e/lane.sh"), "#!/bin/sh\necho v1\n").unwrap();
        git(&["add", "."]);
        git(&["commit", "-q", "-m", "v1"]);
        let old_sha = String::from_utf8(
            std::process::Command::new("git")
                .args(["rev-parse", "HEAD"])
                .current_dir(&base)
                .output()
                .unwrap()
                .stdout,
        )
        .unwrap()
        .trim()
        .to_string();

        // Advance the cited lane past old_sha so the receipt is now older than the lane.
        std::fs::write(base.join("scripts/e2e/lane.sh"), "#!/bin/sh\necho v2\n").unwrap();
        git(&["add", "scripts/e2e/lane.sh"]);
        git(&["commit", "-q", "-m", "v2"]);

        std::fs::write(
            base.join("receipt.json"),
            format!(
                r#"{{"schema":"frankensim-spine-e2e-receipt-v1","run":{{"head_sha":"{old_sha}","script":"scripts/e2e/lane.sh"}},"stages":[{{"capability":"demo.cap","stage":"solve","status":"executed"}}]}}"#
            ),
        )
        .unwrap();

        let make_registry = |level: &str, stale_attr: &str| {
            format!(
                r#"{{"schema":"frankensim-capability-maturity-v1","capabilities":[{{"id":"demo.cap","title":"Demo","level":"{level}","owner":"t","last_review":"2026-11-24","crates":["xtask"],"evidence":[{{"kind":"test","ref":"xtask/src/maturity.rs::stale_receipt_rules_enforce_demotion_and_explicit_flag"}},{{"kind":"lane","ref":"scripts/e2e/lane.sh"}},{{"kind":"receipt","ref":"receipt.json","stage":"solve"{stale_attr}}}]}}]}}"#
            )
        };

        // 1. L3 with stale: true MUST fail.
        let mut violations = Vec::new();
        let mut decisions = Vec::new();
        let entries = parse_registry(&make_registry("L3", r#","stale":true"#), "test", &mut violations);
        check_level_bars(&base, &entries, &mut violations, &mut decisions);
        assert!(
            violations.iter().any(|v| v.detail.contains("flagged stale")),
            "L3 with stale receipt must fail: {violations:?}"
        );

        // 2. L2 with unflagged old receipt MUST fail.
        let mut violations = Vec::new();
        let mut decisions = Vec::new();
        let entries = parse_registry(&make_registry("L2", ""), "test", &mut violations);
        check_level_bars(&base, &entries, &mut violations, &mut decisions);
        assert!(
            violations.iter().any(|v| v.detail.contains("not at or after")),
            "L2 with unflagged stale receipt must fail: {violations:?}"
        );

        // 3. L2 with unflagged old receipt and NO lane entry MUST still fail
        // against receipt run.script so omitting `lane` cannot hide staleness.
        let mut violations = Vec::new();
        let mut decisions = Vec::new();
        let no_lane_registry = format!(
            r#"{{"schema":"frankensim-capability-maturity-v1","capabilities":[{{"id":"demo.cap","title":"Demo","level":"L2","owner":"t","last_review":"2026-11-24","crates":["xtask"],"evidence":[{{"kind":"test","ref":"xtask/src/maturity.rs::stale_receipt_rules_enforce_demotion_and_explicit_flag"}},{{"kind":"receipt","ref":"receipt.json","stage":"solve"}}]}}]}}"#
        );
        let entries = parse_registry(&no_lane_registry, "test", &mut violations);
        check_level_bars(&base, &entries, &mut violations, &mut decisions);
        assert!(
            violations.iter().any(|v| v.detail.contains("not at or after")),
            "L2 with unflagged stale receipt and no lane entry must fail: {violations:?}"
        );

        // 4. L2 with stale: true MUST pass and emit stale-receipt note.
        let mut violations = Vec::new();
        let mut decisions = Vec::new();
        let entries = parse_registry(&make_registry("L2", r#","stale":true"#), "test", &mut violations);
        check_level_bars(&base, &entries, &mut violations, &mut decisions);
        assert!(violations.is_empty(), "L2 with stale:true should pass: {violations:?}");
        assert!(
            decisions.iter().any(|d| d.verdict == "stale-receipt"),
            "expected stale-receipt note: {decisions:?}"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn m5_producer_merkle_gate_enforces_nontest_ast_freshness_and_gitless_dsr_invariance() {
        let base = std::env::temp_dir().join(format!("fsim-m5-gitless-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("crates/fs-demo/src")).unwrap();
        std::fs::create_dir_all(base.join("scripts/e2e")).unwrap();
        std::fs::write(
            base.join("crates/fs-demo/src/lib.rs"),
            "pub fn solve(x: f64) -> f64 { x * 3.0 }\n#[cfg(test)]\nmod tests { fn t1() { assert_eq!(solve(2.0), 6.0); } }\n",
        )
        .unwrap();
        std::fs::write(base.join("scripts/e2e/demo.sh"), "#!/bin/sh\necho ok\n").unwrap();

        let closure = vec![
            "crates/fs-demo/src".to_string(),
            "scripts/e2e/demo.sh".to_string(),
        ];
        let merkle = crate::producer_merkle::compute_producer_merkle_root(&base, &closure)
            .unwrap()
            .root_hex;

        let mut parse_v = Vec::new();
        let mut entries = parse_registry(
            &registry(
                "L3",
                r#"{"kind":"test","ref":"crates/fs-demo/src/lib.rs::t1"},{"kind":"lane","ref":"scripts/e2e/demo.sh"},{"kind":"receipt","ref":"receipt.json","stage":"solve"}"#,
            ),
            "synthetic",
            &mut parse_v,
        );
        assert!(parse_v.is_empty());
        entries[0].producer_closure = closure;

        // 1. Receipt WITHOUT producer_merkle_root MUST fail closed!
        std::fs::write(
            base.join("receipt.json"),
            r#"{"schema":"frankensim-spine-e2e-receipt-v1","run":{"head_sha":"0123456789abcdef0123456789abcdef01234567","script":"scripts/e2e/demo.sh"},"stages":[{"capability":"a.b","stage":"solve","status":"executed"}]}"#,
        )
        .unwrap();
        let mut v = Vec::new();
        let mut d = Vec::new();
        check_level_bars(&base, &entries, &mut v, &mut d);
        assert!(
            v.iter().any(|x| x.detail.contains("lacks required 64-hex \"producer_merkle_root\"")),
            "missing producer_merkle_root must fail closed: {v:?}"
        );

        // 2. Receipt WITH exact producer_merkle_root PASSES even in a git-less DSR tarball (NO .git)!
        assert!(!base.join(".git").exists());
        std::fs::write(
            base.join("receipt.json"),
            format!(
                r#"{{"schema":"frankensim-spine-e2e-receipt-v1","run":{{"head_sha":"0123456789abcdef0123456789abcdef01234567","script":"scripts/e2e/demo.sh","producer_merkle_root":"{merkle}"}},"stages":[{{"capability":"a.b","stage":"solve","status":"executed"}}]}}"#
            ),
        )
        .unwrap();
        let mut v = Vec::new();
        let mut d = Vec::new();
        check_level_bars(&base, &entries, &mut v, &mut d);
        assert!(v.is_empty(), "git-less DSR archive with valid producer_merkle_root must pass: {v:?}");
        assert!(d.iter().any(|n| n.verdict == "producer-merkle-fresh"));

        // 3. Editing ONLY comments & #[cfg(test)] MUST NOT cause false staleness!
        std::fs::write(
            base.join("crates/fs-demo/src/lib.rs"),
            "// new doc comment\npub fn solve(x: f64) -> f64 { x * 3.0 }\n#[cfg(test)]\nmod tests { fn t1() { assert_eq!(solve(3.0), 9.0); } fn t2() {} }\n",
        )
        .unwrap();
        let mut v = Vec::new();
        let mut d = Vec::new();
        check_level_bars(&base, &entries, &mut v, &mut d);
        assert!(v.is_empty(), "comment + #[cfg(test)] edit must NOT trigger false staleness: {v:?}");

        // 4. Mutating a SINGLE non-test arithmetic statement MUST fail closed immediately!
        std::fs::write(
            base.join("crates/fs-demo/src/lib.rs"),
            "pub fn solve(x: f64) -> f64 { x * 3.0001 }\n#[cfg(test)]\nmod tests { fn t1() {} }\n",
        )
        .unwrap();
        let mut v = Vec::new();
        let mut d = Vec::new();
        check_level_bars(&base, &entries, &mut v, &mut d);
        assert!(
            v.iter().any(|x| x.detail.contains("stale producer_merkle_root")),
            "non-test arithmetic edit MUST fail check-maturity immediately: {v:?}"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn restamped_receipt_whose_named_commit_hashes_differently_is_refused() {
        let repo = std::env::temp_dir().join(format!("fsim-restamp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&repo);
        std::fs::create_dir_all(repo.join("crates/fs-demo/src")).unwrap();
        std::fs::create_dir_all(repo.join("scripts/e2e")).unwrap();
        std::fs::write(
            repo.join("crates/fs-demo/src/lib.rs"),
            "pub fn solve(x: f64) -> f64 { x * 2.0 }\n",
        )
        .unwrap();
        std::fs::write(repo.join("scripts/e2e/demo.sh"), "#!/bin/sh\necho ok\n").unwrap();

        let git = |args: &[&str]| {
            let output = std::process::Command::new("git")
                .args(args)
                .current_dir(&repo)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "git {args:?}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            String::from_utf8(output.stdout).unwrap().trim().to_string()
        };
        git(&["init", "-q", "-b", "main"]);
        git(&["config", "user.email", "restamp@example.invalid"]);
        git(&["config", "user.name", "restamp"]);
        git(&["add", "."]);
        git(&["commit", "-qm", "v1"]);
        let c1 = git(&["rev-parse", "HEAD"]);

        let closure = vec![
            "crates/fs-demo/src".to_string(),
            "scripts/e2e/demo.sh".to_string(),
        ];
        let hash_c1 = crate::producer_merkle::compute_producer_merkle_root(&repo, &closure)
            .unwrap()
            .root_hex;

        let mut parse_v = Vec::new();
        let mut entries = parse_registry(
            &registry(
                "L3",
                r#"{"kind":"test","ref":"crates/fs-demo/src/lib.rs::solve"},{"kind":"lane","ref":"scripts/e2e/demo.sh"},{"kind":"receipt","ref":"receipt.json","stage":"solve"}"#,
            ),
            "synthetic",
            &mut parse_v,
        );
        assert!(parse_v.is_empty(), "{parse_v:?}");
        entries[0].producer_closure = closure.clone();

        // 1. Fresh receipt earned at c1 passes and logs capability, commit, recorded, recomputed, live.
        let write_receipt = |head: &str, hash: &str| {
            std::fs::write(
                repo.join("receipt.json"),
                format!(
                    r#"{{"schema":"{SPINE_E2E_RECEIPT_SCHEMA}","run":{{"head_sha":"{head}","script":"scripts/e2e/demo.sh","producer_merkle_root":"{hash}"}},"stages":[{{"capability":"a.b","stage":"solve","status":"executed"}}]}}"#
                ),
            )
            .unwrap();
        };
        write_receipt(&c1, &hash_c1);
        let (mut v, mut d) = (Vec::new(), Vec::new());
        check_level_bars(&repo, &entries, &mut v, &mut d);
        assert!(v.is_empty(), "earned receipt at c1 must pass: {v:?}");
        assert!(
            d.iter().any(|n| n.verdict == "producer-merkle-fresh"
                && n.detail.contains(&format!("commit={c1}"))
                && n.detail.contains(&format!("recorded={hash_c1}"))
                && n.detail.contains(&format!("recomputed={hash_c1}"))
                && n.detail.contains(&format!("live={hash_c1}"))),
            "fresh note must log capability, commit, recorded, recomputed, live: {d:?}"
        );

        // 2. Receipt with an edited hash (not matching c1 or live) is refused.
        let forged_hash = "0".repeat(64);
        write_receipt(&c1, &forged_hash);
        let (mut v, mut d) = (Vec::new(), Vec::new());
        check_level_bars(&repo, &entries, &mut v, &mut d);
        assert!(
            v.iter().any(|x| x.detail.contains("re-stamped or commit-mismatched")
                && x.detail.contains(&format!("recorded={forged_hash}"))
                && x.detail.contains(&format!("recomputed={hash_c1}"))),
            "edited hash must be refused with recorded/recomputed hashes: {v:?}"
        );

        // 3. Comment-only commit c2 leaves receipt from c1 fresh (hash(c1) == hash(c2) == live).
        std::fs::write(
            repo.join("crates/fs-demo/src/lib.rs"),
            "// doc-only edit\npub fn solve(x: f64) -> f64 { x * 2.0 }\n",
        )
        .unwrap();
        git(&["add", "crates/fs-demo/src/lib.rs"]);
        git(&["commit", "-qm", "v2 comment only"]);
        write_receipt(&c1, &hash_c1);
        let (mut v, mut d) = (Vec::new(), Vec::new());
        check_level_bars(&repo, &entries, &mut v, &mut d);
        assert!(v.is_empty(), "comment-only source edit must stay fresh: {v:?}");

        // 4. Real non-test source edit in c3 makes c1 receipt stale.
        std::fs::write(
            repo.join("crates/fs-demo/src/lib.rs"),
            "pub fn solve(x: f64) -> f64 { x * 2.5 }\n",
        )
        .unwrap();
        git(&["add", "crates/fs-demo/src/lib.rs"]);
        git(&["commit", "-qm", "v3 physics change"]);
        let hash_c3 = crate::producer_merkle::compute_producer_merkle_root(&repo, &closure)
            .unwrap()
            .root_hex;
        assert_ne!(hash_c3, hash_c1);
        write_receipt(&c1, &hash_c1);
        let (mut v, mut d) = (Vec::new(), Vec::new());
        check_level_bars(&repo, &entries, &mut v, &mut d);
        assert!(
            v.iter().any(|x| x.detail.contains("stale producer_merkle_root")
                && x.detail.contains(&format!("commit={c1}"))
                && x.detail.contains(&format!("recorded={hash_c1}"))
                && x.detail.contains(&format!("recomputed={hash_c1}"))
                && x.detail.contains(&format!("live={hash_c3}"))),
            "real source edit must make receipt stale: {v:?}"
        );

        // 5. Re-stamping the c1 receipt with hash_c3 (matching live, but NOT c1 — the exact
        //    commit 2ffa2755c7 defect!) MUST STILL BE REFUSED!
        write_receipt(&c1, &hash_c3);
        let (mut v, mut d) = (Vec::new(), Vec::new());
        check_level_bars(&repo, &entries, &mut v, &mut d);
        assert!(
            v.iter().any(|x| x.detail.contains("re-stamped or commit-mismatched")
                && x.detail.contains("capability=a.b")
                && x.detail.contains(&format!("commit={c1}"))
                && x.detail.contains(&format!("recorded={hash_c3}"))
                && x.detail.contains(&format!("recomputed={hash_c1}"))
                && x.detail.contains(&format!("live={hash_c3}"))),
            "re-stamped receipt (recorded==live but recorded!=hash(commit)) MUST be refused: {v:?}"
        );

        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn the_live_registry_is_clean() {
        // The repo's own registry must satisfy every rule; this is the check
        // that keeps the shipped file honest as capabilities move.
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        let report = check_maturity(root);
        assert!(
            report.violations.is_empty(),
            "live capability-maturity.json must be clean: {:?}",
            report.violations
        );
        // Live inventory reflects the committed capability-maturity.json registry
        // (35 capabilities: L1=15 L2=16 L3=3 L4=1 L5=0); thermal.conduction-solve,
        // ledger.design-ledger, and coupled.declarative-assembly sit at L3 and
        // cli.cooling-cht holds L4, each pinned by an M5 producer_merkle_root.
        assert!(
            report.decisions.iter().any(|note| {
                note.verdict == "inventory" && note.detail.contains("L1=15 L2=16 L3=3 L4=1")
            }),
            "the live registry must report the L1=15 L2=16 L3=3 L4=1 inventory: {:?}",
            report.decisions
        );
        for cap in [
            "thermal.conduction-solve",
            "ledger.design-ledger",
            "coupled.declarative-assembly",
            "cli.cooling-cht",
        ] {
            assert!(
                report
                    .decisions
                    .iter()
                    .any(|note| note.verdict == "producer-merkle-fresh" && note.crate_name == cap),
                "{cap} must report producer-merkle-fresh: {:?}",
                report.decisions
            );
        }
        assert!(
            report.decisions.iter().any(|note| {
                note.verdict == "executed-receipt"
                    && note.crate_name == "cli.cooling-cht"
                    && note
                        .detail
                        .contains("stage=cooling-cht-level-c verdict=executed")
            }),
            "the L4 must be admitted from an executed-stage lane receipt: {:?}",
            report.decisions
        );
        assert!(
            report.decisions.iter().any(|note| {
                note.verdict == "corpus-receipt"
                    && note.crate_name == "cli.cooling-cht"
                    && note
                        .detail
                        .contains("dataset=pires-fonseca-2024-flat-strip-fins")
                    && note.detail.contains("verdict=pass")
            }),
            "the L4 must be admitted from a passing Level-C corpus receipt: {:?}",
            report.decisions
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn pires_fonseca_level_c_gate_refuses_point_digest_provenance_and_binding_defects() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        let base = std::env::temp_dir().join(format!(
            "fsim-maturity-pf-neg-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("scripts/e2e")).unwrap();
        std::fs::create_dir_all(base.join("data/vv-corpus/level-c/pires-fonseca-2024")).unwrap();
        std::fs::write(base.join("scripts/e2e/level_c_validation.sh"), "#!/bin/sh\n").unwrap();
        std::fs::copy(
            repo_root.join(PIRES_FONSECA_DIGITIZED_TSV),
            base.join(PIRES_FONSECA_DIGITIZED_TSV),
        )
        .unwrap();

        let git = |args: &[&str]| {
            let output = std::process::Command::new("git")
                .args(args)
                .current_dir(&base)
                .output()
                .unwrap();
            assert!(output.status.success(), "git {args:?}");
            String::from_utf8(output.stdout).unwrap().trim().to_string()
        };
        git(&["init", "-q", "-b", "main"]);
        git(&["config", "user.email", "pf-neg@example.invalid"]);
        git(&["config", "user.name", "pf-neg"]);
        git(&["add", "."]);
        git(&["commit", "-qm", "seed"]);
        let head = git(&["rev-parse", "HEAD"]);

        let live_receipts =
            std::fs::read_to_string(repo_root.join(LEVEL_C_RECEIPTS_FILE)).unwrap();
        let pf_row = live_receipts
            .lines()
            .find(|l| l.contains(PIRES_FONSECA_DATASET_ID))
            .expect("live pires-fonseca row")
            .to_string();
        let pf_parsed = JsonParser::new(&pf_row).finish().unwrap();
        let pf_obj = obj(&pf_parsed).unwrap();
        let bin_sha = field(pf_obj, "machine_fingerprint")
            .and_then(obj)
            .and_then(|fp| field(fp, "binary_sha256"))
            .and_then(text)
            .expect("binary_sha256")
            .to_string();
        let pf_hash = field(pf_obj, "plan_or_run_hash")
            .and_then(text)
            .expect("plan_or_run_hash")
            .to_string();
        let pf_merkle = crate::producer_merkle::compute_producer_merkle_root(
            &base,
            &[
                "scripts/e2e/level_c_validation.sh".to_string(),
                PIRES_FONSECA_DIGITIZED_TSV.to_string(),
            ],
        )
        .unwrap()
        .root_hex;
        let good_spine = format!(
            r#"{{"schema":"{SPINE_E2E_RECEIPT_SCHEMA}","run":{{"binary_sha256":"{bin_sha}","head_sha":"{head}","producer_merkle_root":"{pf_merkle}","script":"scripts/e2e/level_c_validation.sh"}},"stages":[{{"capability":"cli.cooling-cht","dataset_id":"{PIRES_FONSECA_DATASET_ID}","plan_or_run_hash":"{pf_hash}","stage":"cooling-cht-level-c","status":"executed"}}]}}"#
        );

        let reg_src = format!(
            r#"{{"schema":"{REGISTRY_SCHEMA}","capabilities":[{{"id":"cli.cooling-cht","title":"CHT","level":"L4","owner":"t","last_review":"2026-12-03","crates":["fs-cli"],"producer_closure":["scripts/e2e/level_c_validation.sh","{PIRES_FONSECA_DIGITIZED_TSV}"],"evidence":[{{"kind":"test","ref":"xtask/src/maturity.rs::the_live_registry_is_clean"}},{{"kind":"lane","ref":"scripts/e2e/level_c_validation.sh"}},{{"kind":"receipt","ref":"data/vv-corpus/level-c/cooling-cht-e2e-receipt.json","stage":"cooling-cht-level-c"}},{{"kind":"corpus","ref":"{PIRES_FONSECA_DATASET_ID}"}}]}}]}}"#
        );
        let mut parse_v = Vec::new();
        let entries = parse_registry(&reg_src, "pf-neg", &mut parse_v);
        assert!(parse_v.is_empty(), "{parse_v:?}");

        let run_check = |spine_txt: &str, row_txt: &str| -> Vec<Violation> {
            std::fs::write(
                base.join("data/vv-corpus/level-c/cooling-cht-e2e-receipt.json"),
                spine_txt,
            )
            .unwrap();
            std::fs::write(base.join(LEVEL_C_RECEIPTS_FILE), format!("{row_txt}\n")).unwrap();
            let mut v = Vec::new();
            let mut d = Vec::new();
            check_level_bars(&base, &entries, &mut v, &mut d);
            v
        };

        // Baseline live 2026-12-03 row + bound spine passes.
        assert!(run_check(&good_spine, &pf_row).is_empty());

        // 1. Re=2000 error 0.12 (above point limit 0.101964, below global max 0.144601)
        //    with recomputed matching digest and consistent aggregate fields MUST FAIL!
        let bad_re2000_pts = r#"[{"envelope_rel": 0.144601, "fin_efficiency": 0.984575, "nu_computed": 4.034698, "nu_measured": 3.75, "re": 820.0, "rel_err": 0.075919}, {"envelope_rel": 0.122873, "fin_efficiency": 0.981186, "nu_computed": 4.941601, "nu_measured": 4.5, "re": 1200.0, "rel_err": 0.098133}, {"envelope_rel": 0.109986, "fin_efficiency": 0.978468, "nu_computed": 5.674237, "nu_measured": 5.25, "re": 1600.0, "rel_err": 0.080807}, {"envelope_rel": 0.101964, "fin_efficiency": 0.976225, "nu_computed": 6.608, "nu_measured": 5.9, "re": 2000.0, "rel_err": 0.12}]"#;
        let bad_re2000_hash = sha256_hex(bad_re2000_pts.as_bytes()).unwrap();
        let bad_re2000_row = pf_row
            .replace("6.282864", "6.608")
            .replace("0.064892", "0.12")
            .replace("\"observed_max_rel\": 0.098133", "\"observed_max_rel\": 0.12")
            .replace("\"max_rel_err\": 0.098133", "\"max_rel_err\": 0.12")
            .replace(&pf_hash, &bad_re2000_hash);
        let bad_re2000_spine = good_spine.replace(&pf_hash, &bad_re2000_hash);
        let v = run_check(&bad_re2000_spine, &bad_re2000_row);
        assert!(
            v.iter().any(|x| x.detail.contains("exceeds individual")),
            "Re=2000 0.12 > 0.101964 must fail even with matching digest: {v:?}"
        );

        // 2. Mismatched binary_sha256 between spine and corpus refuses.
        let diff_bin = "f".repeat(64);
        let v = run_check(&good_spine.replace(&bin_sha, &diff_bin), &pf_row);
        assert!(
            v.iter().any(|x| x.detail.contains("not matched by any admitted")),
            "mismatched binary_sha256 must refuse: {v:?}"
        );

        // 3. Mismatched dataset_id on spine refuses.
        let v = run_check(
            &good_spine.replace(PIRES_FONSECA_DATASET_ID, "atkins-1964-al6061t6-vacuum-contact"),
            &pf_row,
        );
        assert!(
            v.iter().any(|x| x.detail.contains("not matched by any admitted")),
            "wrong dataset_id association must refuse: {v:?}"
        );

        // 4. Mismatched plan_or_run_hash digest refuses.
        let wrong_hash = "0".repeat(64);
        let v = run_check(
            &good_spine.replace(&pf_hash, &wrong_hash),
            &pf_row.replace(&pf_hash, &wrong_hash),
        );
        assert!(
            v.iter().any(|x| x.detail.contains("does not match recomputed point digest")),
            "tampered point digest must refuse: {v:?}"
        );

        // 5. Missing point or duplicate point refuses.
        let missing_re = pf_row.replace(
            r#", {"envelope_rel": 0.101964, "fin_efficiency": 0.976225, "nu_computed": 6.282864, "nu_measured": 5.9, "re": 2000.0, "rel_err": 0.064892}"#,
            "",
        );
        let v = run_check(&good_spine, &missing_re);
        assert!(
            v.iter().any(|x| x.detail.contains("has 3 point(s); expected exactly 4")),
            "missing Re point must refuse: {v:?}"
        );
        let dup_re = pf_row.replace("\"re\": 2000.0", "\"re\": 1600.0");
        let v = run_check(&good_spine, &dup_re);
        assert!(
            v.iter().any(|x| x.detail.contains("duplicate point for Re=1600")),
            "duplicate Re point must refuse: {v:?}"
        );

        // 6. Unknown binary_provenance refuses.
        let unknown_prov = good_spine.replace(
            "\"script\":",
            "\"binary_provenance\":\"prebuilt-unverified\",\"script\":",
        );
        let v = run_check(&unknown_prov, &pf_row);
        assert!(
            v.iter().any(|x| x.detail.contains("unknown or unverified")),
            "unknown binary_provenance must refuse: {v:?}"
        );

        // 7. Over-claimed scope (turbulent / pressure) refuses.
        let bad_scope = pf_row.replace("Re in [820, 2000]", "Re in [820, 2000] turbulent pressure");
        let v = run_check(&good_spine, &bad_scope);
        assert!(
            v.iter().any(|x| x.detail.contains("over-claims unsupported scope")),
            "over-claimed scope must refuse: {v:?}"
        );

        // 8. Mean-Nu grid drift > 0.005 refuses.
        let bad_drift = pf_row
            .replace("\"mean_nu_computed\": 5.234651", "\"mean_nu_computed\": 5.10")
            .replace("\"grid_convergence_rel\": 0.000249", "\"grid_convergence_rel\": 0.025481");
        let v = run_check(&good_spine, &bad_drift);
        assert!(
            v.iter().any(|x| x.detail.contains("grid drift")),
            "grid drift > 0.005 must refuse: {v:?}"
        );

        // 9. Energy balance residual > 1e-10 refuses.
        let bad_ebal = pf_row.replace("8.198479447008919e-13", "1.0e-8");
        let v = run_check(&good_spine, &bad_ebal);
        assert!(
            v.iter().any(|x| x.detail.contains("energy_balance_residual")),
            "energy residual > 1e-10 must refuse: {v:?}"
        );

        let _ = std::fs::remove_dir_all(&base);
    }
}
