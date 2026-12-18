//! Commercial Kitchen Digital Twin claims registry gate (bead `frankensim-kdt-root-pgmp3.9.1`, KM8.1).
//!
//! Enforces the kitchen verification spine mechanically as code:
//! - Schema & key uniqueness: every claim is a unique `(subsystem, numerical_image, qoi)` row in
//!   `kitchen-claims.json` (`schema: "frankensim-kitchen-claims-v1"`).
//! - Verification-Tooling Honesty: every row declares `implementation_status`
//!   (`unimplemented | partial | implemented`); unimplemented or partial rows may NEVER be marked
//!   `gate: "green"`, and every `green` row must cite resolvable in-tree evidence and cannot be
//!   data-blocked on an `absent-hunt` or `refused-retention` corpus reference.
//! - D21 Monotonic Non-Deletion: rows may transition gate status (`ungated | green | refused`)
//!   relative to git `HEAD`, never vanish.
//! - D25 Live-Default Gate + RULE 1.1 Resource Budget Gate: `live_default: "yes"` is refused
//!   unless `gate == "green"`, `implementation_status == "implemented"`, and `budget_row` is
//!   present and strictly within RULE 1.1 (`ram_gib <= 16.0`, `cores <= 8`, `wall_time_s <= 3600.0`).
//!   Any non-null `budget_row` is validated against RULE 1.1 even when `live_default == "no"`.
//! - Determinism Ceiling Composition: a composed kitchen row may never claim stronger replay
//!   determinism (`one-host < same-isa < cross-isa`) than the weakest crate in its `owner_crates`.
//! - Tracked V&V Corpus Manifest Parity (`data/vv-corpus/kitchen/kitchen-v1.tsv`): validates TSV
//!   header, column integrity, unique `kitchen-*` case IDs, explicit `>= 25%` `holdout-locked`
//!   partition across value-bearing rows, and resolves every `vvreg:kitchen-*` citation fail-closed.

use crate::depgraph::{JsonParser, JsonValue};
use crate::{PolicyNote, Violation};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const REGISTRY_FILE: &str = "kitchen-claims.json";
pub const KITCHEN_MANIFEST_FILE: &str = "data/vv-corpus/kitchen/kitchen-v1.tsv";
pub const CHECK: &str = "kitchen-claims";
const REGISTRY_SCHEMA: &str = "frankensim-kitchen-claims-v1";

const GATE_VALUES: [&str; 3] = ["ungated", "green", "refused"];
const IMPLEMENTATION_STATUS_VALUES: [&str; 3] = ["unimplemented", "partial", "implemented"];
const EXACTNESS_VALUES: [&str; 4] = ["X-Exact", "X-Consist", "X-Struct", "X-Est"];
const DETERMINISM_VALUES: [&str; 5] = [
    "one-host",
    "same-isa",
    "cross-isa",
    "statistical",
    "fast-mode",
];
const LIVE_DEFAULT_VALUES: [&str; 2] = ["yes", "no"];
const EVIDENCE_KINDS: [&str; 6] = [
    "test",
    "contract",
    "doc",
    "benchmark",
    "field-trial",
    "receipt",
];

const CORPUS_REF_PREFIX: &str = "vvreg:";
const KITCHEN_CASE_PREFIX: &str = "kitchen-";
const MANIFEST_EXPECTED_HEADER: &str = "schema_version\tcase_id\tfamily\tlevel\tmetric\treference_value_si\tacceptance\tformula\tsource\tlicense\tretention\tstatus\tpartition";
const MANIFEST_STATUS_VALUES: [&str; 4] = [
    "reference-only",
    "active",
    "absent-hunt",
    "refused-retention",
];
const MANIFEST_PARTITION_VALUES: [&str; 3] = ["oracle-public", "holdout-locked", "not-applicable"];

/// RULE 1.1 hard resource ceilings (AGENTS.md): <= 16 GiB RAM, <= 8 cores, <= 1 hour wall time.
pub const RULE_1_1_MAX_RAM_GIB: f64 = 16.0;
pub const RULE_1_1_MAX_CORES: u64 = 8;
pub const RULE_1_1_MAX_WALL_TIME_S: f64 = 3600.0;

/// Default determinism ceiling until a crate lands recorded cross-ISA golden receipts.
const DETERMINISM_DEFAULT_CEILING: &str = "one-host";

/// Explicit per-crate determinism ceilings for kitchen-stack owners.
/// Listed crates remain capped at `one-host` until audited onto `fs_math::det` with two-ISA
/// matching golden digests (golden-bump protocol).
const DETERMINISM_CEILINGS: [(&str, &str); 5] = [
    ("fs-tribo", "one-host"),
    ("fs-lbm", "one-host"),
    ("fs-em", "one-host"),
    ("fs-airflow", "one-host"),
    ("fs-thermochem", "one-host"),
];

pub struct KitchenClaimsReport {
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

fn number_f64(value: &JsonValue) -> Option<f64> {
    match value {
        JsonValue::Number(raw) => raw.parse::<f64>().ok().filter(|v| v.is_finite()),
        _ => None,
    }
}

fn number_u64(value: &JsonValue) -> Option<u64> {
    match value {
        JsonValue::Number(raw) => raw.parse::<u64>().ok(),
        _ => None,
    }
}

fn determinism_strength(class: &str) -> Option<u8> {
    match class {
        "one-host" => Some(0),
        "same-isa" => Some(1),
        "cross-isa" => Some(2),
        _ => None,
    }
}

fn default_determinism_ceiling(owner: &str) -> &'static str {
    DETERMINISM_CEILINGS
        .iter()
        .find(|(name, _)| *name == owner)
        .map_or(DETERMINISM_DEFAULT_CEILING, |(_, ceiling)| ceiling)
}

fn is_safe_relative_path(path: &str) -> bool {
    if path.is_empty() || path.starts_with('/') || path.starts_with('\\') || path.contains('\0') {
        return false;
    }
    for segment in path.split(['/', '\\']) {
        if segment == ".." || segment.is_empty() {
            return false;
        }
    }
    true
}

#[derive(Debug, Clone)]
struct BudgetRow {
    receipt_ref: String,
    host: String,
    ram_gib: f64,
    cores: u64,
    wall_time_s: f64,
}

const KITCHEN_GRADES_DIR: &str = "data/kitchens/grades";

fn impl_status_rank(status: &str) -> Option<u8> {
    match status {
        "unimplemented" => Some(0),
        "partial" => Some(1),
        "implemented" => Some(2),
        _ => None,
    }
}

/// Quality rank for `kitchengrade-1` verdicts (higher is strictly better).
/// Enforces the non-regression monotonicity gate (bead `frankensim-rc-1109-root-3gc12.28.5`):
/// `verified-inside (4) > verified-loose-only (3) > outside (2) > failed-null-baseline (1) > refused (0)`.
fn receipt_verdict_rank(verdict: &str) -> Option<u8> {
    match verdict {
        "refused" => Some(0),
        "failed-null-baseline" => Some(1),
        "outside" => Some(2),
        "verified-loose-only" => Some(3),
        "verified-inside" => Some(4),
        _ => None,
    }
}

fn parse_receipt_verdicts(
    path: &str,
    content: &str,
    violations: &mut Vec<Violation>,
) -> BTreeMap<String, String> {
    let mut verdicts = BTreeMap::new();
    let mut parsed_rows = 0usize;
    for (idx, raw_line) in content.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let line_entity = format!("{path}:L{}", idx + 1);
        let parsed = match JsonParser::new(line).finish() {
            Ok(v) => v,
            Err(err) => {
                violations.push(violation(
                    &line_entity,
                    format!("malformed JSONL in measured receipt {path:?}: {err}"),
                ));
                continue;
            }
        };
        let Some(map) = obj(&parsed) else {
            violations.push(violation(
                &line_entity,
                format!("measured receipt line in {path:?} is not a JSON object"),
            ));
            continue;
        };
        let Some(scenario_id) = map
            .get("scenario_id")
            .and_then(text)
            .filter(|s| !s.trim().is_empty())
        else {
            violations.push(violation(
                &line_entity,
                format!("measured receipt line in {path:?} lacks non-empty \"scenario_id\""),
            ));
            continue;
        };
        let Some(verdict) = map
            .get("verdict")
            .and_then(text)
            .filter(|s| !s.trim().is_empty())
        else {
            violations.push(violation(
                &line_entity,
                format!("measured receipt scenario {scenario_id:?} lacks non-empty \"verdict\""),
            ));
            continue;
        };
        if receipt_verdict_rank(verdict).is_none() {
            violations.push(violation(
                &line_entity,
                format!(
                    "measured receipt scenario {scenario_id:?} has unrecognized verdict {verdict:?}"
                ),
            ));
            continue;
        }
        parsed_rows += 1;
        if verdicts
            .insert(scenario_id.to_string(), verdict.to_string())
            .is_some()
        {
            violations.push(violation(
                &line_entity,
                format!("duplicate scenario_id {scenario_id:?} in measured receipt {path:?}"),
            ));
        }
    }
    if parsed_rows == 0 {
        violations.push(violation(
            path,
            format!("measured receipt {path:?} contains zero valid JSONL verdict rows"),
        ));
    }
    verdicts
}

#[derive(Debug, Clone)]
struct Row {
    subsystem: String,
    key: String,
    owner_crates: Vec<String>,
    implementation_status: String,
    gate: String,
    live_default: String,
    determinism: String,
    evidence: Vec<(String, String)>,
    budget_row: Option<BudgetRow>,
    budget_row_malformed: bool,
    corpus_refs: Vec<String>,
    notes: String,
}

#[derive(Debug, Clone)]
struct ManifestEntry {
    status: String,
}

#[derive(Debug, Clone)]
struct ManifestIndex {
    cases: BTreeMap<String, ManifestEntry>,
    value_bearing_count: usize,
    holdout_count: usize,
    absence_count: usize,
}

#[allow(clippy::too_many_lines)]
fn parse_kitchen_manifest(manifest: &str, violations: &mut Vec<Violation>) -> ManifestIndex {
    let mut index = ManifestIndex {
        cases: BTreeMap::new(),
        value_bearing_count: 0,
        holdout_count: 0,
        absence_count: 0,
    };

    let mut lines = manifest.lines();
    let Some(header) = lines.next() else {
        violations.push(violation(
            KITCHEN_MANIFEST_FILE,
            format!("{KITCHEN_MANIFEST_FILE} is empty; expected tracked TSV manifest header"),
        ));
        return index;
    };
    let header_clean = header.trim_end_matches('\r');
    if header_clean != MANIFEST_EXPECTED_HEADER {
        violations.push(violation(
            KITCHEN_MANIFEST_FILE,
            format!(
                "{KITCHEN_MANIFEST_FILE} header mismatch; expected {MANIFEST_EXPECTED_HEADER:?}, \
                 found {header_clean:?}"
            ),
        ));
    }

    for (offset, raw_line) in lines.enumerate() {
        let line_no = offset + 2;
        let line = raw_line.trim_end_matches('\r');
        if line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        let row_entity = format!("{KITCHEN_MANIFEST_FILE}:L{line_no}");
        if cols.len() != 13 {
            violations.push(violation(
                &row_entity,
                format!("expected 13 tab-separated columns, found {}", cols.len()),
            ));
            continue;
        }
        let schema_version = cols[0].trim();
        let case_id = cols[1].trim();
        let family = cols[2].trim();
        let level = cols[3].trim();
        let metric = cols[4].trim();
        let ref_val = cols[5].trim();
        let source = cols[8].trim();
        let license = cols[9].trim();
        let status = cols[11].trim();
        let partition = cols[12].trim();

        if schema_version != "1" {
            violations.push(violation(
                &row_entity,
                format!("unsupported manifest schema_version {schema_version:?}; expected \"1\""),
            ));
        }
        if !case_id.starts_with(KITCHEN_CASE_PREFIX)
            || case_id.len() <= KITCHEN_CASE_PREFIX.len()
            || !case_id
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        {
            violations.push(violation(
                &row_entity,
                format!(
                    "case_id {case_id:?} must start with {KITCHEN_CASE_PREFIX:?} and contain only \
                     lowercase ASCII letters, digits, and hyphens"
                ),
            ));
            continue;
        }
        if family.is_empty() {
            violations.push(violation(
                case_id,
                "manifest family column is empty".to_string(),
            ));
        }
        if !MANIFEST_STATUS_VALUES.contains(&status) {
            violations.push(violation(
                case_id,
                format!("manifest status {status:?} is not one of {MANIFEST_STATUS_VALUES:?}"),
            ));
        }
        if !MANIFEST_PARTITION_VALUES.contains(&partition) {
            violations.push(violation(
                case_id,
                format!(
                    "manifest partition {partition:?} is not one of {MANIFEST_PARTITION_VALUES:?}"
                ),
            ));
        }

        let is_absence =
            level == "absence" || status == "absent-hunt" || status == "refused-retention";
        if is_absence {
            index.absence_count += 1;
            if partition != "not-applicable" {
                violations.push(violation(
                    case_id,
                    format!(
                        "absence/refused row has partition {partition:?}; expected \"not-applicable\""
                    ),
                ));
            }
        } else {
            index.value_bearing_count += 1;
            if partition == "holdout-locked" {
                index.holdout_count += 1;
            } else if partition != "oracle-public" {
                violations.push(violation(
                    case_id,
                    format!(
                        "value-bearing row must declare partition \"oracle-public\" or \
                         \"holdout-locked\", found {partition:?}"
                    ),
                ));
            }
            if metric.is_empty() || metric == "none" {
                violations.push(violation(
                    case_id,
                    "value-bearing manifest row must declare a non-empty metric".to_string(),
                ));
            }
            match ref_val.parse::<f64>() {
                Ok(v) if v.is_finite() => {}
                _ => violations.push(violation(
                    case_id,
                    format!(
                        "value-bearing manifest row has non-finite reference_value_si {ref_val:?}"
                    ),
                )),
            }
            if source.is_empty() || license.is_empty() {
                violations.push(violation(
                    case_id,
                    "value-bearing manifest row must declare non-empty source and license"
                        .to_string(),
                ));
            }
        }

        if index
            .cases
            .insert(
                case_id.to_string(),
                ManifestEntry {
                    status: status.to_string(),
                },
            )
            .is_some()
        {
            violations.push(violation(
                case_id,
                format!("duplicate case_id {case_id:?} in {KITCHEN_MANIFEST_FILE}"),
            ));
        }
    }

    if index.value_bearing_count == 0 {
        violations.push(violation(
            KITCHEN_MANIFEST_FILE,
            format!("{KITCHEN_MANIFEST_FILE} contains zero value-bearing reference rows"),
        ));
    } else if index.holdout_count.saturating_mul(4) < index.value_bearing_count {
        violations.push(violation(
            KITCHEN_MANIFEST_FILE,
            format!(
                "{KITCHEN_MANIFEST_FILE} holdout partition is {}/{} (< 25%); anti-overfitting \
                 doctrine requires >= 25% holdout-locked value-bearing rows",
                index.holdout_count, index.value_bearing_count
            ),
        ));
    }

    index
}

fn parse_budget_row(
    entity: &str,
    value: &JsonValue,
    violations: &mut Vec<Violation>,
) -> Option<BudgetRow> {
    let Some(map) = obj(value) else {
        violations.push(violation(
            entity,
            "budget_row must be null or an object with {receipt_ref, host, ram_gib, cores, \
             wall_time_s} (RULE 1.1)"
                .to_string(),
        ));
        return None;
    };

    let mut valid = true;
    let receipt_ref = match map.get("receipt_ref").and_then(text) {
        Some(s) if !s.trim().is_empty() => s.to_string(),
        _ => {
            violations.push(violation(
                entity,
                "budget_row.receipt_ref must be a non-empty string".to_string(),
            ));
            valid = false;
            String::new()
        }
    };
    let host = match map.get("host").and_then(text) {
        Some(s) if !s.trim().is_empty() => s.to_string(),
        _ => {
            violations.push(violation(
                entity,
                "budget_row.host must be a non-empty string naming the measured host".to_string(),
            ));
            valid = false;
            String::new()
        }
    };
    let ram_gib = match map.get("ram_gib").and_then(number_f64) {
        Some(v) => v,
        None => {
            violations.push(violation(
                entity,
                "budget_row.ram_gib must be a finite JSON number".to_string(),
            ));
            valid = false;
            0.0
        }
    };
    let cores = match map.get("cores").and_then(number_u64) {
        Some(v) => v,
        None => {
            violations.push(violation(
                entity,
                "budget_row.cores must be a non-negative integer JSON number".to_string(),
            ));
            valid = false;
            0
        }
    };
    let wall_time_s = match map.get("wall_time_s").and_then(number_f64) {
        Some(v) => v,
        None => {
            violations.push(violation(
                entity,
                "budget_row.wall_time_s must be a finite JSON number".to_string(),
            ));
            valid = false;
            0.0
        }
    };

    if !valid {
        return None;
    }

    Some(BudgetRow {
        receipt_ref,
        host,
        ram_gib,
        cores,
        wall_time_s,
    })
}

#[allow(clippy::too_many_lines)]
fn parse_registry(source: &str, violations: &mut Vec<Violation>) -> Vec<Row> {
    let parsed = match JsonParser::new(source).finish() {
        Ok(value) => value,
        Err(error) => {
            violations.push(violation(
                REGISTRY_FILE,
                format!("{REGISTRY_FILE} is not valid JSON: {error}"),
            ));
            return Vec::new();
        }
    };
    let Some(top) = obj(&parsed) else {
        violations.push(violation(
            REGISTRY_FILE,
            format!("{REGISTRY_FILE} is not a JSON object"),
        ));
        return Vec::new();
    };
    match top.get("schema").and_then(text) {
        Some(REGISTRY_SCHEMA) => {}
        Some(other) => violations.push(violation(
            REGISTRY_FILE,
            format!("{REGISTRY_FILE} declares schema {other:?}, expected {REGISTRY_SCHEMA:?}"),
        )),
        None => violations.push(violation(
            REGISTRY_FILE,
            format!("{REGISTRY_FILE} has no string \"schema\" field"),
        )),
    }
    match top.get("doctrine").and_then(text) {
        Some(d) if !d.trim().is_empty() => {}
        _ => violations.push(violation(
            REGISTRY_FILE,
            format!("{REGISTRY_FILE} must declare a non-empty \"doctrine\" string"),
        )),
    }
    let Some(rows) = top.get("rows").and_then(arr) else {
        violations.push(violation(
            REGISTRY_FILE,
            format!("{REGISTRY_FILE} has no \"rows\" array"),
        ));
        return Vec::new();
    };
    if rows.is_empty() {
        violations.push(violation(
            REGISTRY_FILE,
            format!(
                "{REGISTRY_FILE} \"rows\" array is empty; a claims registry must not be vacuous"
            ),
        ));
    }

    let mut out = Vec::new();
    for (index, value) in rows.iter().enumerate() {
        let fallback_entity = format!("{REGISTRY_FILE}#rows[{index}]");
        let Some(map) = obj(value) else {
            violations.push(violation(
                &fallback_entity,
                "row is not a JSON object".to_string(),
            ));
            continue;
        };
        let mut broken = false;
        let mut required = |field: &str| -> String {
            match map.get(field).and_then(text) {
                Some(s) if !s.trim().is_empty() => s.to_string(),
                Some(_) => {
                    violations.push(violation(
                        &fallback_entity,
                        format!("field \"{field}\" is empty; every row field is load-bearing"),
                    ));
                    broken = true;
                    String::new()
                }
                None => {
                    violations.push(violation(
                        &fallback_entity,
                        format!("field \"{field}\" is missing or not a string"),
                    ));
                    broken = true;
                    String::new()
                }
            }
        };
        let subsystem = required("subsystem");
        let numerical_image = required("numerical_image");
        let qoi = required("qoi");
        let implementation_status = required("implementation_status");
        let gate = required("gate");
        let live_default = required("live_default");
        let determinism = required("determinism");
        let key = format!("{subsystem}/{numerical_image}/{qoi}");
        let entity = if broken { fallback_entity } else { key.clone() };

        if !IMPLEMENTATION_STATUS_VALUES.contains(&implementation_status.as_str())
            && !implementation_status.is_empty()
        {
            violations.push(violation(
                &entity,
                format!(
                    "implementation_status {implementation_status:?} is not one of \
                     {IMPLEMENTATION_STATUS_VALUES:?}"
                ),
            ));
        }
        if !GATE_VALUES.contains(&gate.as_str()) && !gate.is_empty() {
            violations.push(violation(
                &entity,
                format!("gate {gate:?} is not one of {GATE_VALUES:?}"),
            ));
        }
        if !LIVE_DEFAULT_VALUES.contains(&live_default.as_str()) && !live_default.is_empty() {
            violations.push(violation(
                &entity,
                format!(
                    "live_default {live_default:?} is not one of {LIVE_DEFAULT_VALUES:?} \
                     (string enum)"
                ),
            ));
        }
        if !DETERMINISM_VALUES.contains(&determinism.as_str()) && !determinism.is_empty() {
            violations.push(violation(
                &entity,
                format!("determinism {determinism:?} is not one of {DETERMINISM_VALUES:?}"),
            ));
        }

        let mut owner_crates = Vec::new();
        let mut seen_owners = BTreeSet::new();
        match map.get("owner_crates").and_then(arr) {
            Some(items) if !items.is_empty() => {
                for item in items {
                    match text(item) {
                        Some(name) if !name.trim().is_empty() => {
                            if seen_owners.insert(name.to_string()) {
                                owner_crates.push(name.to_string());
                            } else {
                                violations.push(violation(
                                    &entity,
                                    format!("owner_crates lists {name:?} more than once"),
                                ));
                            }
                        }
                        _ => violations.push(violation(
                            &entity,
                            "owner_crates entries must be non-empty strings".to_string(),
                        )),
                    }
                }
            }
            _ => violations.push(violation(
                &entity,
                "owner_crates must be a non-empty array of workspace crate names".to_string(),
            )),
        }

        match map.get("exactness").and_then(arr) {
            Some(items) if (1..=2).contains(&items.len()) => {
                let mut seen_exact = BTreeSet::new();
                for item in items {
                    match text(item) {
                        Some(class) if EXACTNESS_VALUES.contains(&class) => {
                            if !seen_exact.insert(class.to_string()) {
                                violations.push(violation(
                                    &entity,
                                    format!("exactness class {class:?} listed twice"),
                                ));
                            }
                        }
                        other => violations.push(violation(
                            &entity,
                            format!("exactness entry {other:?} is not one of {EXACTNESS_VALUES:?}"),
                        )),
                    }
                }
            }
            Some(items) => violations.push(violation(
                &entity,
                format!(
                    "exactness has {} entries; a row must state 1 or 2 classes",
                    items.len()
                ),
            )),
            None => violations.push(violation(
                &entity,
                "exactness must be an array of 1..=2 classes".to_string(),
            )),
        }

        let mut evidence = Vec::new();
        match map.get("evidence").and_then(arr) {
            Some(items) => {
                for item in items {
                    let Some(entry) = obj(item) else {
                        violations.push(violation(
                            &entity,
                            "evidence entries must be {kind, ref} objects".to_string(),
                        ));
                        continue;
                    };
                    let kind = entry.get("kind").and_then(text).unwrap_or_default();
                    let reference = entry.get("ref").and_then(text).unwrap_or_default();
                    if !EVIDENCE_KINDS.contains(&kind) {
                        violations.push(violation(
                            &entity,
                            format!("evidence kind {kind:?} is not one of {EVIDENCE_KINDS:?}"),
                        ));
                    }
                    if reference.trim().is_empty() {
                        violations.push(violation(
                            &entity,
                            "evidence \"ref\" is missing or empty".to_string(),
                        ));
                    }
                    evidence.push((kind.to_string(), reference.to_string()));
                }
            }
            None => violations.push(violation(
                &entity,
                "evidence must be an array (empty only for ungated/refused rows)".to_string(),
            )),
        }

        let mut budget_row_malformed = false;
        let budget_row = match map.get("budget_row") {
            Some(JsonValue::Null) | None => None,
            Some(other) => {
                let parsed_budget = parse_budget_row(&entity, other, violations);
                if parsed_budget.is_none() {
                    budget_row_malformed = true;
                }
                parsed_budget
            }
        };

        let mut corpus_refs = Vec::new();
        let mut seen_corpus = BTreeSet::new();
        match map.get("corpus_refs").and_then(arr) {
            Some(items) => {
                for item in items {
                    match text(item) {
                        Some(reference) if !reference.trim().is_empty() => {
                            if seen_corpus.insert(reference.to_string()) {
                                corpus_refs.push(reference.to_string());
                            } else {
                                violations.push(violation(
                                    &entity,
                                    format!("corpus_refs lists {reference:?} more than once"),
                                ));
                            }
                        }
                        _ => violations.push(violation(
                            &entity,
                            "corpus_refs entries must be non-empty strings".to_string(),
                        )),
                    }
                }
            }
            None => violations.push(violation(
                &entity,
                "corpus_refs must be an array".to_string(),
            )),
        }

        let notes = map
            .get("notes")
            .and_then(text)
            .unwrap_or_default()
            .to_string();

        if broken {
            continue;
        }
        out.push(Row {
            subsystem,
            key,
            owner_crates,
            implementation_status,
            gate,
            live_default,
            determinism,
            evidence,
            budget_row,
            budget_row_malformed,
            corpus_refs,
            notes,
        });
    }
    out
}

#[derive(Debug, Clone)]
struct PreviousRowState {
    gate: String,
    live_default: String,
    implementation_status: String,
    receipt_refs: BTreeSet<String>,
}

fn keyed_states(source: &str) -> BTreeMap<String, PreviousRowState> {
    let mut ignored = Vec::new();
    parse_registry(source, &mut ignored)
        .into_iter()
        .map(|row| {
            let receipt_refs = row
                .evidence
                .into_iter()
                .filter(|(kind, _)| kind == "receipt")
                .map(|(_, reference)| reference)
                .collect();
            (
                row.key,
                PreviousRowState {
                    gate: row.gate,
                    live_default: row.live_default,
                    implementation_status: row.implementation_status,
                    receipt_refs,
                },
            )
        })
        .collect()
}

fn validate_budget_rule_1_1(
    entity: &str,
    budget: &BudgetRow,
    path_exists: &dyn Fn(&str) -> bool,
    violations: &mut Vec<Violation>,
) {
    if !(budget.ram_gib > 0.0 && budget.ram_gib <= RULE_1_1_MAX_RAM_GIB) {
        violations.push(violation(
            entity,
            format!(
                "budget_row.ram_gib={} violates RULE 1.1 (must satisfy 0 < ram_gib <= {RULE_1_1_MAX_RAM_GIB} GiB; host={:?})",
                budget.ram_gib, budget.host
            ),
        ));
    }
    if budget.cores == 0 || budget.cores > RULE_1_1_MAX_CORES {
        violations.push(violation(
            entity,
            format!(
                "budget_row.cores={} violates RULE 1.1 (must satisfy 1 <= cores <= {RULE_1_1_MAX_CORES}; host={:?})",
                budget.cores, budget.host
            ),
        ));
    }
    if !(budget.wall_time_s > 0.0 && budget.wall_time_s <= RULE_1_1_MAX_WALL_TIME_S) {
        violations.push(violation(
            entity,
            format!(
                "budget_row.wall_time_s={} violates RULE 1.1 (must satisfy 0 < wall_time_s <= {RULE_1_1_MAX_WALL_TIME_S} s; host={:?})",
                budget.wall_time_s, budget.host
            ),
        ));
    }
    let is_digest =
        budget.receipt_ref.starts_with("blake3:") || budget.receipt_ref.starts_with("sha256:");
    if !is_digest
        && (!is_safe_relative_path(&budget.receipt_ref) || !path_exists(&budget.receipt_ref))
    {
        violations.push(violation(
            entity,
            format!(
                "budget_row.receipt_ref {:?} does not resolve in tree (phantom budget receipt refused)",
                budget.receipt_ref
            ),
        ));
    }
}

/// Pure core validation entry point (no grade receipts): kept for existing unit tests.
#[cfg(test)]
fn check_registry_sources(
    current: &str,
    committed: Option<&str>,
    manifest_source: Option<&str>,
    path_exists: &dyn Fn(&str) -> bool,
    owner_exists: &dyn Fn(&str) -> bool,
    ceiling_for: &dyn Fn(&str) -> &'static str,
) -> KitchenClaimsReport {
    check_registry_sources_with_receipts(
        current,
        committed,
        manifest_source,
        path_exists,
        owner_exists,
        ceiling_for,
        &[],
        &|_| None,
        &|_| None,
    )
}

/// Full pure validation entry point including measured-receipt lockstep and
/// non-regression monotonicity checks (bead `frankensim-rc-1109-root-3gc12.28.5`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn check_registry_sources_with_receipts(
    current: &str,
    committed: Option<&str>,
    manifest_source: Option<&str>,
    path_exists: &dyn Fn(&str) -> bool,
    owner_exists: &dyn Fn(&str) -> bool,
    ceiling_for: &dyn Fn(&str) -> &'static str,
    discovered_grade_receipts: &[(String, String)],
    read_current_receipt: &dyn Fn(&str) -> Option<String>,
    read_head_receipt: &dyn Fn(&str) -> Option<String>,
) -> KitchenClaimsReport {
    let mut violations = Vec::new();
    let mut decisions = Vec::new();

    let manifest_index = match manifest_source {
        Some(text) => Some(parse_kitchen_manifest(text, &mut violations)),
        None => {
            violations.push(violation(
                KITCHEN_MANIFEST_FILE,
                format!(
                    "{KITCHEN_MANIFEST_FILE} is missing or unreadable; fail-closed gate refuses \
                     without the tracked kitchen V&V corpus manifest"
                ),
            ));
            None
        }
    };

    let rows = parse_registry(current, &mut violations);

    // Unique (subsystem, numerical_image, qoi) keys.
    let mut seen_keys = BTreeSet::new();
    for row in &rows {
        if !seen_keys.insert(row.key.clone()) {
            violations.push(violation(
                &row.key,
                "duplicate (subsystem, numerical_image, qoi) key; claim status must be unambiguous"
                    .to_string(),
            ));
        }
    }

    let mut gate_counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut impl_counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut live_defaults = 0usize;

    for row in &rows {
        *gate_counts.entry(row.gate.as_str()).or_insert(0) += 1;
        *impl_counts
            .entry(row.implementation_status.as_str())
            .or_insert(0) += 1;
        if row.live_default == "yes" {
            live_defaults += 1;
        }

        // Verification-Tooling Honesty: unimplemented/partial claims may NEVER be green.
        if row.gate == "green" {
            if row.implementation_status != "implemented" {
                violations.push(violation(
                    &row.key,
                    format!(
                        "gate=green refused while implementation_status={:?}; an unimplemented or \
                         partial family may never be marked green",
                        row.implementation_status
                    ),
                ));
            }
            if row.evidence.is_empty() {
                violations.push(violation(
                    &row.key,
                    "gate=green with empty evidence; a green gate must cite executable tests or \
                     verified receipts in tree"
                        .to_string(),
                ));
            }
        }

        if row.gate == "refused" && row.notes.trim().is_empty() {
            violations.push(violation(
                &row.key,
                "gate=refused without a reason in notes; refusals must document why".to_string(),
            ));
        }

        // Validate RULE 1.1 on every non-null budget_row.
        if let Some(budget) = &row.budget_row {
            validate_budget_rule_1_1(&row.key, budget, path_exists, &mut violations);
        }

        // D25: live_default=yes requires green + implemented + valid RULE 1.1 budget_row.
        if row.live_default == "yes" {
            if row.gate != "green" {
                violations.push(violation(
                    &row.key,
                    format!(
                        "live_default row has gate {:?}; D25 requires gate=green before a \
                         kitchen image may be a live default",
                        row.gate
                    ),
                ));
            }
            if row.implementation_status != "implemented" {
                violations.push(violation(
                    &row.key,
                    format!(
                        "live_default row has implementation_status {:?}; D25 requires \
                         implementation_status=\"implemented\"",
                        row.implementation_status
                    ),
                ));
            }
            if row.budget_row.is_none() && !row.budget_row_malformed {
                violations.push(violation(
                    &row.key,
                    "live_default row has no budget_row; D25 + RULE 1.1 require a measured \
                     budget_row (<= 16 GiB RAM, <= 8 cores, <= 3600 s wall time)"
                        .to_string(),
                ));
            }
        }

        // Every owner crate must exist under crates/.
        for owner in &row.owner_crates {
            if !owner_exists(owner) {
                violations.push(violation(
                    &row.key,
                    format!("owner crate {owner:?} does not exist under crates/"),
                ));
            }
        }

        // Every cited evidence pointer must resolve in tree (zero phantom/orphaned evidence).
        for (kind, reference) in &row.evidence {
            let path_part = reference.split("::").next().unwrap_or_default().trim();
            if !is_safe_relative_path(path_part) || !path_exists(path_part) {
                violations.push(violation(
                    &row.key,
                    format!(
                        "evidence {kind}:{reference:?} does not resolve in tree (path \
                         {path_part:?} missing or invalid); phantom evidence is refused"
                    ),
                ));
            }
        }

        // Corpus reference resolution against data/vv-corpus/kitchen/kitchen-v1.tsv.
        for reference in &row.corpus_refs {
            let Some(case_id) = reference.strip_prefix(CORPUS_REF_PREFIX) else {
                violations.push(violation(
                    &row.key,
                    format!(
                        "corpus ref {reference:?} lacks the {CORPUS_REF_PREFIX:?} prefix; all \
                         kitchen references must resolve through {KITCHEN_MANIFEST_FILE}"
                    ),
                ));
                continue;
            };
            if !case_id.starts_with(KITCHEN_CASE_PREFIX) {
                violations.push(violation(
                    &row.key,
                    format!(
                        "corpus ref {reference:?} must target the {KITCHEN_CASE_PREFIX}* namespace \
                         in {KITCHEN_MANIFEST_FILE}"
                    ),
                ));
                continue;
            }
            match &manifest_index {
                Some(index) => match index.cases.get(case_id) {
                    Some(entry) => {
                        if row.gate == "green"
                            && (entry.status == "absent-hunt"
                                || entry.status == "refused-retention")
                        {
                            violations.push(violation(
                                &row.key,
                                format!(
                                    "gate=green cannot cite data-blocked corpus ref {reference:?} \
                                     (status={:?}); resolve the corpus or keep row ungated",
                                    entry.status
                                ),
                            ));
                        }
                    }
                    None => violations.push(violation(
                        &row.key,
                        format!(
                            "corpus ref {reference:?} names no registered case_id in \
                             {KITCHEN_MANIFEST_FILE}"
                        ),
                    )),
                },
                None => violations.push(violation(
                    &row.key,
                    format!(
                        "corpus ref {reference:?} cannot be verified because \
                         {KITCHEN_MANIFEST_FILE} is unreadable"
                    ),
                )),
            }
        }

        // Determinism ceiling composition (weakest owner crate wins).
        match determinism_strength(&row.determinism) {
            Some(claimed) => {
                for owner in &row.owner_crates {
                    let ceiling = ceiling_for(owner);
                    let allowed = determinism_strength(ceiling).unwrap_or(0);
                    if claimed > allowed {
                        violations.push(violation(
                            &row.key,
                            format!(
                                "determinism {:?} exceeds owner crate {owner:?}'s ceiling \
                                 {ceiling:?}; determinism composes by weakest owner operand",
                                row.determinism
                            ),
                        ));
                    }
                }
            }
            None => {
                if DETERMINISM_VALUES.contains(&row.determinism.as_str()) {
                    decisions.push(note(
                        &row.key,
                        "review",
                        format!(
                            "row declares off-ladder determinism {:?}; verify owning contract",
                            row.determinism
                        ),
                    ));
                }
            }
        }
    }

    // Measured-receipt lockstep & non-regression monotonicity gate (3gc12.28.5).
    // 1. Every committed `data/kitchens/grades/<subsystem>/receipt.jsonl` must be cited by its
    //    matching subsystem row in `kitchen-claims.json` (measured lab grades may never be hidden).
    for (subsystem, receipt_path) in discovered_grade_receipts {
        let matching: Vec<&Row> = rows.iter().filter(|r| &r.subsystem == subsystem).collect();
        if matching.is_empty() {
            violations.push(violation(
                receipt_path,
                format!(
                    "measured grade receipt {receipt_path:?} has no matching subsystem {subsystem:?} \
                     row in {REGISTRY_FILE}"
                ),
            ));
            continue;
        }
        let cited = matching.iter().any(|row| {
            row.evidence
                .iter()
                .any(|(kind, reference)| kind == "receipt" && reference == receipt_path)
        });
        if !cited {
            violations.push(violation(
                subsystem,
                format!(
                    "measured grade receipt {receipt_path:?} exists in tree but is not cited in \
                     evidence; measured ASTM/FPT grades may not be omitted or stripped"
                ),
            ));
        }
    }

    // 2. Parse every cited receipt JSONL, enforce honest gate vs failing verdicts, and reject
    //    any scenario verdict regression relative to committed HEAD receipts.
    let mut receipt_scenarios = 0usize;
    let mut receipt_verdict_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut audited_receipt_paths: BTreeSet<String> = BTreeSet::new();
    for row in &rows {
        for (kind, reference) in &row.evidence {
            if kind != "receipt" {
                continue;
            }
            let path_part = reference.split("::").next().unwrap_or_default().trim();
            if !is_safe_relative_path(path_part) || !path_exists(path_part) {
                continue;
            }
            let Some(receipt_body) = read_current_receipt(path_part) else {
                violations.push(violation(
                    &row.key,
                    format!(
                        "evidence receipt:{reference:?} exists in tree but could not be read for \
                         monotonicity verification"
                    ),
                ));
                continue;
            };
            let current_verdicts = parse_receipt_verdicts(path_part, &receipt_body, &mut violations);
            let mut failing_scenarios = Vec::new();
            let first_visit = audited_receipt_paths.insert(path_part.to_string());
            for (scenario_id, verdict) in &current_verdicts {
                if first_visit {
                    receipt_scenarios += 1;
                    *receipt_verdict_counts.entry(verdict.clone()).or_insert(0) += 1;
                }
                if receipt_verdict_rank(verdict).unwrap_or(0) <= 2 {
                    failing_scenarios.push(format!("{scenario_id}={verdict}"));
                }
            }
            if !failing_scenarios.is_empty() {
                if row.gate == "green" {
                    violations.push(violation(
                        &row.key,
                        format!(
                            "gate=green refused while measured receipt {path_part:?} records \
                             failing verdicts ({})",
                            failing_scenarios.join(", ")
                        ),
                    ));
                } else if row.gate == "ungated" {
                    violations.push(violation(
                        &row.key,
                        format!(
                            "gate=ungated refused while measured receipt {path_part:?} records \
                             failing verdicts ({}); families with failing measured grades must \
                             carry gate=\"refused\"",
                            failing_scenarios.join(", ")
                        ),
                    ));
                }
            }
            if first_visit && let Some(head_body) = read_head_receipt(path_part) {
                let mut head_ignored = Vec::new();
                let head_verdicts = parse_receipt_verdicts(path_part, &head_body, &mut head_ignored);
                for (scenario_id, old_verdict) in &head_verdicts {
                    match current_verdicts.get(scenario_id) {
                        None => violations.push(violation(
                            &row.key,
                            format!(
                                "non-regression monotonicity gate: graded scenario {scenario_id:?} \
                                 (was {old_verdict:?}) removed from {path_part:?}"
                            ),
                        )),
                        Some(new_verdict) => {
                            let old_rank = receipt_verdict_rank(old_verdict).unwrap_or(0);
                            let new_rank = receipt_verdict_rank(new_verdict).unwrap_or(0);
                            if new_rank < old_rank {
                                violations.push(violation(
                                    &row.key,
                                    format!(
                                        "non-regression monotonicity gate: scenario {scenario_id:?} \
                                         in {path_part:?} regressed from {old_verdict:?} to \
                                         {new_verdict:?}"
                                    ),
                                ));
                            } else if new_rank > old_rank {
                                decisions.push(note(
                                    &row.key,
                                    "transition",
                                    format!(
                                        "receipt {scenario_id}: {old_verdict} -> {new_verdict}"
                                    ),
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    // D21 Monotonic Non-Deletion & Non-Regression relative to committed predecessor.
    if let Some(committed_src) = committed {
        let previous = keyed_states(committed_src);
        let current_keys: BTreeSet<&str> = rows.iter().map(|row| row.key.as_str()).collect();
        for (key, prev) in &previous {
            if !current_keys.contains(key.as_str()) {
                violations.push(violation(
                    key,
                    format!(
                        "row deleted (was gate={:?}); D21 monotonic non-deletion: a row \
                         may transition to gate=refused, never vanish",
                        prev.gate
                    ),
                ));
                continue;
            }
            if let Some(row) = rows.iter().find(|row| &row.key == key) {
                if row.gate != prev.gate {
                    decisions.push(note(
                        key,
                        "transition",
                        format!("gate {} -> {}", prev.gate, row.gate),
                    ));
                }
                if row.live_default != prev.live_default {
                    decisions.push(note(
                        key,
                        "transition",
                        format!("live_default {} -> {}", prev.live_default, row.live_default),
                    ));
                }
                if row.implementation_status != prev.implementation_status {
                    let old_rank = impl_status_rank(&prev.implementation_status).unwrap_or(0);
                    let new_rank = impl_status_rank(&row.implementation_status).unwrap_or(0);
                    if new_rank < old_rank {
                        violations.push(violation(
                            key,
                            format!(
                                "non-regression monotonicity gate: implementation_status regressed \
                                 from {:?} to {:?}",
                                prev.implementation_status, row.implementation_status
                            ),
                        ));
                    } else {
                        decisions.push(note(
                            key,
                            "transition",
                            format!(
                                "implementation_status {} -> {}",
                                prev.implementation_status, row.implementation_status
                            ),
                        ));
                    }
                }
                for old_receipt in &prev.receipt_refs {
                    let still_cited = row
                        .evidence
                        .iter()
                        .any(|(kind, reference)| kind == "receipt" && reference == old_receipt);
                    if !still_cited {
                        violations.push(violation(
                            key,
                            format!(
                                "non-regression monotonicity gate: measured receipt link \
                                 {old_receipt:?} was stripped from evidence"
                            ),
                        ));
                    }
                }
            }
        }
    }

    let (m_cases, m_holdout, m_absences) = manifest_index.as_ref().map_or((0, 0, 0), |idx| {
        (
            idx.value_bearing_count,
            idx.holdout_count,
            idx.absence_count,
        )
    });
    decisions.push(note(
        REGISTRY_FILE,
        "summary",
        format!(
            "rows={} ungated={} green={} refused={} live_defaults={} unimplemented={} \
             partial={} implemented={} manifest_value_rows={} manifest_holdout={} \
             manifest_absences={} receipt_scenarios={} verified_inside={} \
             verified_loose_only={} outside={} failed_null_baseline={}",
            rows.len(),
            gate_counts.get("ungated").copied().unwrap_or(0),
            gate_counts.get("green").copied().unwrap_or(0),
            gate_counts.get("refused").copied().unwrap_or(0),
            live_defaults,
            impl_counts.get("unimplemented").copied().unwrap_or(0),
            impl_counts.get("partial").copied().unwrap_or(0),
            impl_counts.get("implemented").copied().unwrap_or(0),
            m_cases,
            m_holdout,
            m_absences,
            receipt_scenarios,
            receipt_verdict_counts
                .get("verified-inside")
                .copied()
                .unwrap_or(0),
            receipt_verdict_counts
                .get("verified-loose-only")
                .copied()
                .unwrap_or(0),
            receipt_verdict_counts.get("outside").copied().unwrap_or(0),
            receipt_verdict_counts
                .get("failed-null-baseline")
                .copied()
                .unwrap_or(0),
        ),
    ));

    KitchenClaimsReport {
        violations,
        decisions,
    }
}

fn discover_grade_receipts(root: &Path) -> Vec<(String, String)> {
    let grades_dir = root.join(KITCHEN_GRADES_DIR);
    let Ok(entries) = std::fs::read_dir(&grades_dir) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(subsystem) = entry.file_name().to_str().map(ToOwned::to_owned) else {
            continue;
        };
        if path.join("receipt.jsonl").is_file() {
            found.push((
                subsystem.clone(),
                format!("{KITCHEN_GRADES_DIR}/{subsystem}/receipt.jsonl"),
            ));
        }
    }
    found.sort();
    found
}

/// Filesystem and git entry point invoked by `xtask check-kitchen-claims` and `xtask check-all`.
pub fn check(root: &Path) -> KitchenClaimsReport {
    let current = match std::fs::read_to_string(root.join(REGISTRY_FILE)) {
        Ok(source) => source,
        Err(error) => {
            return KitchenClaimsReport {
                violations: vec![violation(
                    REGISTRY_FILE,
                    format!(
                        "{REGISTRY_FILE} is unreadable ({error}); fail-closed gate refuses rather \
                         than passing by omission"
                    ),
                )],
                decisions: Vec::new(),
            };
        }
    };
    let manifest_source = std::fs::read_to_string(root.join(KITCHEN_MANIFEST_FILE)).ok();
    let committed = std::process::Command::new("git")
        .args(["show", &format!("HEAD:{REGISTRY_FILE}")])
        .current_dir(root)
        .output()
        .ok()
        .filter(|output| output.status.success())
        .and_then(|output| String::from_utf8(output.stdout).ok());

    let path_exists = |path: &str| {
        let joined = root.join(path);
        joined.is_file() || joined.is_dir()
    };
    let owner_exists = |name: &str| root.join("crates").join(name).is_dir();
    let discovered_grade_receipts = discover_grade_receipts(root);
    let read_current_receipt = |path: &str| std::fs::read_to_string(root.join(path)).ok();
    let read_head_receipt = |path: &str| {
        std::process::Command::new("git")
            .args(["show", &format!("HEAD:{path}")])
            .current_dir(root)
            .output()
            .ok()
            .filter(|output| output.status.success())
            .and_then(|output| String::from_utf8(output.stdout).ok())
    };

    check_registry_sources_with_receipts(
        &current,
        committed.as_deref(),
        manifest_source.as_deref(),
        &path_exists,
        &owner_exists,
        &default_determinism_ceiling,
        &discovered_grade_receipts,
        &read_current_receipt,
        &read_head_receipt,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_PATHS: fn(&str) -> bool = |_| true;
    const NO_PATHS: fn(&str) -> bool = |_| false;
    const ALL_OWNERS: fn(&str) -> bool = |_| true;

    const VALID_MANIFEST: &str = "\
schema_version\tcase_id\tfamily\tlevel\tmetric\treference_value_si\tacceptance\tformula\tsource\tlicense\tretention\tstatus\tpartition\n\
1\tkitchen-astm-f1521-gas-open-top-eff\tgas-ranges\tpublished-standard\teff\t3.85e-1\tinterval=0.35-0.42\tband\tASTM F1521\tfactual\tone scalar\treference-only\toracle-public\n\
1\tkitchen-astm-f2144-elec-fryer-eff\tdeep-fryers\tpublished-standard\teff\t8.0e-1\tmin=0.80\tmin\tASTM F2144\tpublic domain\tone scalar\treference-only\tholdout-locked\n\
1\tkitchen-absent-raw-lab\tabsence\tabsence\tnone\t\t\traw lab traces\tnot yet acquired\tunblocks KQ2\t\tabsent-hunt\tnot-applicable\n";

    fn row_with(overrides: &[(&str, &str)]) -> String {
        let mut fields: Vec<(&str, String)> = vec![
            ("subsystem", r#""gas-ranges""#.to_string()),
            ("numerical_image", r#""s-w1-burner""#.to_string()),
            ("qoi", r#""boil-efficiency""#.to_string()),
            ("owner_crates", r#"["fs-gas","fs-system"]"#.to_string()),
            ("exactness", r#"["X-Consist"]"#.to_string()),
            ("implementation_status", r#""unimplemented""#.to_string()),
            ("gate", r#""ungated""#.to_string()),
            ("live_default", r#""no""#.to_string()),
            ("determinism", r#""one-host""#.to_string()),
            ("evidence", "[]".to_string()),
            ("budget_row", "null".to_string()),
            (
                "corpus_refs",
                r#"["vvreg:kitchen-astm-f1521-gas-open-top-eff"]"#.to_string(),
            ),
            ("notes", r#""Wave-0 seed""#.to_string()),
        ];
        for (key, value) in overrides {
            if let Some(slot) = fields.iter_mut().find(|(name, _)| name == key) {
                slot.1 = (*value).to_string();
            } else {
                fields.push((key, (*value).to_string()));
            }
        }
        let body = fields
            .iter()
            .map(|(k, v)| format!("\"{k}\":{v}"))
            .collect::<Vec<_>>()
            .join(",");
        format!("{{{body}}}")
    }

    fn registry(rows: &[String]) -> String {
        format!(
            "{{\"schema\":\"{REGISTRY_SCHEMA}\",\"doctrine\":\"KM8.1 test doctrine\",\"rows\":[{}]}}",
            rows.join(",")
        )
    }

    fn details(report: &KitchenClaimsReport) -> String {
        report
            .violations
            .iter()
            .map(|v| v.detail.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn valid_wave0_seed_passes_and_reports_honest_counts() {
        let report = check_registry_sources(
            &registry(&[row_with(&[])]),
            None,
            Some(VALID_MANIFEST),
            &ALL_PATHS,
            &ALL_OWNERS,
            &default_determinism_ceiling,
        );
        assert!(report.violations.is_empty(), "{}", details(&report));
        let summary = report
            .decisions
            .iter()
            .find(|n| n.verdict == "summary")
            .expect("summary note");
        assert!(
            summary
                .detail
                .contains("rows=1 ungated=1 green=0 refused=0")
        );
        assert!(
            summary
                .detail
                .contains("unimplemented=1 partial=0 implemented=0")
        );
    }

    #[test]
    fn green_claim_on_unimplemented_or_partial_family_is_rejected() {
        for status in ["unimplemented", "partial"] {
            let report = check_registry_sources(
                &registry(&[row_with(&[
                    ("implementation_status", &format!("\"{status}\"")),
                    ("gate", r#""green""#),
                    (
                        "evidence",
                        r#"[{"kind":"test","ref":"crates/fs-gas/tests/burner.rs::boil"}]"#,
                    ),
                ])]),
                None,
                Some(VALID_MANIFEST),
                &ALL_PATHS,
                &ALL_OWNERS,
                &default_determinism_ceiling,
            );
            assert!(
                details(&report).contains("gate=green refused while implementation_status"),
                "{}",
                details(&report)
            );
        }
    }

    #[test]
    fn green_claim_citing_absent_hunt_corpus_is_rejected() {
        let report = check_registry_sources(
            &registry(&[row_with(&[
                ("implementation_status", r#""implemented""#),
                ("gate", r#""green""#),
                (
                    "evidence",
                    r#"[{"kind":"test","ref":"crates/fs-gas/tests/burner.rs::boil"}]"#,
                ),
                ("corpus_refs", r#"["vvreg:kitchen-absent-raw-lab"]"#),
            ])]),
            None,
            Some(VALID_MANIFEST),
            &ALL_PATHS,
            &ALL_OWNERS,
            &default_determinism_ceiling,
        );
        assert!(
            details(&report).contains("data-blocked corpus ref"),
            "{}",
            details(&report)
        );
    }

    #[test]
    fn forged_missing_evidence_file_is_rejected() {
        let report = check_registry_sources(
            &registry(&[row_with(&[
                ("implementation_status", r#""implemented""#),
                ("gate", r#""green""#),
                (
                    "evidence",
                    r#"[{"kind":"test","ref":"crates/fs-gas/tests/forged_oracle.rs::fake_pass"}]"#,
                ),
            ])]),
            None,
            Some(VALID_MANIFEST),
            &NO_PATHS,
            &ALL_OWNERS,
            &default_determinism_ceiling,
        );
        assert!(
            details(&report).contains("does not resolve in tree"),
            "{}",
            details(&report)
        );
    }

    #[test]
    fn d25_and_rule_1_1_budget_bounds_enforced() {
        let ok_budget = r#"{"receipt_ref":"blake3:abc123","host":"ts2","ram_gib":4.5,"cores":4,"wall_time_s":180.0}"#;
        let ok_report = check_registry_sources(
            &registry(&[row_with(&[
                ("implementation_status", r#""implemented""#),
                ("gate", r#""green""#),
                ("live_default", r#""yes""#),
                (
                    "evidence",
                    r#"[{"kind":"test","ref":"crates/fs-gas/src/lib.rs"}]"#,
                ),
                ("budget_row", ok_budget),
            ])]),
            None,
            Some(VALID_MANIFEST),
            &ALL_PATHS,
            &ALL_OWNERS,
            &default_determinism_ceiling,
        );
        assert!(ok_report.violations.is_empty(), "{}", details(&ok_report));

        // Breach all three RULE 1.1 ceilings: >16 GiB RAM, >8 cores, >3600 s wall time.
        let bad_budget = r#"{"receipt_ref":"blake3:bad","host":"ts2","ram_gib":16.1,"cores":12,"wall_time_s":3601.0}"#;
        let bad_report = check_registry_sources(
            &registry(&[row_with(&[
                ("implementation_status", r#""implemented""#),
                ("gate", r#""green""#),
                ("live_default", r#""yes""#),
                (
                    "evidence",
                    r#"[{"kind":"test","ref":"crates/fs-gas/src/lib.rs"}]"#,
                ),
                ("budget_row", bad_budget),
            ])]),
            None,
            Some(VALID_MANIFEST),
            &ALL_PATHS,
            &ALL_OWNERS,
            &default_determinism_ceiling,
        );
        let msg = details(&bad_report);
        assert!(msg.contains("ram_gib=16.1 violates RULE 1.1"), "{msg}");
        assert!(msg.contains("cores=12 violates RULE 1.1"), "{msg}");
        assert!(msg.contains("wall_time_s=3601 violates RULE 1.1"), "{msg}");
    }

    #[test]
    fn weakest_operand_determinism_ceiling_composes_conservatively() {
        let custom_ceilings = |owner: &str| match owner {
            "fs-ports" => "cross-isa",
            "fs-gas" => "same-isa",
            _ => "one-host",
        };
        // Claiming cross-isa when fs-gas caps at same-isa MUST fail naming fs-gas.
        let overclaimed = check_registry_sources(
            &registry(&[row_with(&[
                ("owner_crates", r#"["fs-ports","fs-gas"]"#),
                ("determinism", r#""cross-isa""#),
            ])]),
            None,
            Some(VALID_MANIFEST),
            &ALL_PATHS,
            &ALL_OWNERS,
            &custom_ceilings,
        );
        let msg = details(&overclaimed);
        assert!(
            msg.contains("exceeds owner crate \"fs-gas\"'s ceiling \"same-isa\""),
            "{msg}"
        );

        // Claiming same-isa passes when weakest owner is same-isa.
        let matched = check_registry_sources(
            &registry(&[row_with(&[
                ("owner_crates", r#"["fs-ports","fs-gas"]"#),
                ("determinism", r#""same-isa""#),
            ])]),
            None,
            Some(VALID_MANIFEST),
            &ALL_PATHS,
            &ALL_OWNERS,
            &custom_ceilings,
        );
        assert!(matched.violations.is_empty(), "{}", details(&matched));
    }

    #[test]
    fn d21_deletion_refuses_while_transition_to_refused_passes() {
        let before = registry(&[
            row_with(&[]),
            row_with(&[("subsystem", r#""deep-fryers""#)]),
        ]);
        let after_deleted = registry(&[row_with(&[])]);
        let del_report = check_registry_sources(
            &after_deleted,
            Some(&before),
            Some(VALID_MANIFEST),
            &ALL_PATHS,
            &ALL_OWNERS,
            &default_determinism_ceiling,
        );
        assert!(
            details(&del_report).contains("D21 monotonic non-deletion"),
            "{}",
            details(&del_report)
        );

        let after_refused = registry(&[
            row_with(&[]),
            row_with(&[
                ("subsystem", r#""deep-fryers""#),
                ("gate", r#""refused""#),
                ("notes", r#""superseded; kept per D21""#),
            ]),
        ]);
        let refused_report = check_registry_sources(
            &after_refused,
            Some(&before),
            Some(VALID_MANIFEST),
            &ALL_PATHS,
            &ALL_OWNERS,
            &default_determinism_ceiling,
        );
        assert!(
            refused_report.violations.is_empty(),
            "{}",
            details(&refused_report)
        );
        assert!(
            refused_report
                .decisions
                .iter()
                .any(|n| n.verdict == "transition" && n.detail.contains("ungated -> refused"))
        );
    }

    #[test]
    fn manifest_below_25_percent_holdout_is_rejected() {
        let no_holdout = "\
schema_version\tcase_id\tfamily\tlevel\tmetric\treference_value_si\tacceptance\tformula\tsource\tlicense\tretention\tstatus\tpartition\n\
1\tkitchen-astm-f1521-gas-open-top-eff\tgas-ranges\tpublished-standard\teff\t3.85e-1\tinterval=0.35-0.42\tband\tASTM F1521\tfactual\tone scalar\treference-only\toracle-public\n";
        let report = check_registry_sources(
            &registry(&[row_with(&[])]),
            None,
            Some(no_holdout),
            &ALL_PATHS,
            &ALL_OWNERS,
            &default_determinism_ceiling,
        );
        assert!(details(&report).contains("< 25%"), "{}", details(&report));
    }

    #[test]
    fn monotonicity_gate_refuses_receipt_verdict_regression_and_stripped_receipt_links() {
        let receipt_path = "data/kitchens/grades/gas-ranges/receipt.jsonl";
        let head_receipt = "{\"scenario_id\":\"s-inside\",\"verdict\":\"verified-inside\"}\n\
                            {\"scenario_id\":\"s-outside\",\"verdict\":\"outside\"}\n";
        let regressed_receipt = "{\"scenario_id\":\"s-inside\",\"verdict\":\"outside\"}\n\
                                 {\"scenario_id\":\"s-outside\",\"verdict\":\"failed-null-baseline\"}\n";
        let improved_receipt = "{\"scenario_id\":\"s-inside\",\"verdict\":\"verified-inside\"}\n\
                                {\"scenario_id\":\"s-outside\",\"verdict\":\"verified-inside\"}\n";
        let head_claims = registry(&[row_with(&[
            ("implementation_status", r#""implemented""#),
            ("gate", r#""refused""#),
            (
                "evidence",
                &format!(r#"[{{"kind":"receipt","ref":"{receipt_path}"}}]"#),
            ),
            ("notes", r#""s-outside=outside""#),
        ])]);

        // 1. Regression verified-inside -> outside and outside -> failed-null-baseline refused.
        let regressed = check_registry_sources_with_receipts(
            &head_claims,
            Some(&head_claims),
            Some(VALID_MANIFEST),
            &ALL_PATHS,
            &ALL_OWNERS,
            &default_determinism_ceiling,
            &[("gas-ranges".to_string(), receipt_path.to_string())],
            &|_| Some(regressed_receipt.to_string()),
            &|_| Some(head_receipt.to_string()),
        );
        let msg = details(&regressed);
        assert!(
            msg.contains("s-inside") && msg.contains("regressed from \"verified-inside\" to \"outside\""),
            "{msg}"
        );
        assert!(
            msg.contains("s-outside")
                && msg.contains("regressed from \"outside\" to \"failed-null-baseline\""),
            "{msg}"
        );

        // 2. Stripping the receipt link from evidence refused (both discovered & HEAD checks).
        let stripped_claims = registry(&[row_with(&[
            ("implementation_status", r#""implemented""#),
            ("gate", r#""ungated""#),
            ("evidence", r#"[{"kind":"test","ref":"crates/fs-gas/src/lib.rs"}]"#),
            ("notes", r#""stripped receipt""#),
        ])]);
        let stripped = check_registry_sources_with_receipts(
            &stripped_claims,
            Some(&head_claims),
            Some(VALID_MANIFEST),
            &ALL_PATHS,
            &ALL_OWNERS,
            &default_determinism_ceiling,
            &[("gas-ranges".to_string(), receipt_path.to_string())],
            &|_| Some(head_receipt.to_string()),
            &|_| Some(head_receipt.to_string()),
        );
        let stripped_msg = details(&stripped);
        assert!(
            stripped_msg.contains("was stripped from evidence"),
            "{stripped_msg}"
        );
        assert!(
            stripped_msg.contains("exists in tree but is not cited in evidence"),
            "{stripped_msg}"
        );

        // 3. Marking gate=green while receipt still has an outside verdict refused.
        let fake_green = registry(&[row_with(&[
            ("implementation_status", r#""implemented""#),
            ("gate", r#""green""#),
            (
                "evidence",
                &format!(r#"[{{"kind":"receipt","ref":"{receipt_path}"}}]"#),
            ),
        ])]);
        let fake_green_report = check_registry_sources_with_receipts(
            &fake_green,
            Some(&head_claims),
            Some(VALID_MANIFEST),
            &ALL_PATHS,
            &ALL_OWNERS,
            &default_determinism_ceiling,
            &[("gas-ranges".to_string(), receipt_path.to_string())],
            &|_| Some(head_receipt.to_string()),
            &|_| Some(head_receipt.to_string()),
        );
        assert!(
            details(&fake_green_report).contains("gate=green refused while measured receipt"),
            "{}",
            details(&fake_green_report)
        );

        // 4. Genuine improvement outside -> verified-inside passes with transition note.
        let improved_claims = registry(&[row_with(&[
            ("implementation_status", r#""implemented""#),
            ("gate", r#""green""#),
            (
                "evidence",
                &format!(r#"[{{"kind":"receipt","ref":"{receipt_path}"}}]"#),
            ),
            ("notes", r#""all scenarios verified-inside""#),
        ])]);
        let improved = check_registry_sources_with_receipts(
            &improved_claims,
            Some(&head_claims),
            Some(VALID_MANIFEST),
            &ALL_PATHS,
            &ALL_OWNERS,
            &default_determinism_ceiling,
            &[("gas-ranges".to_string(), receipt_path.to_string())],
            &|_| Some(improved_receipt.to_string()),
            &|_| Some(head_receipt.to_string()),
        );
        assert!(improved.violations.is_empty(), "{}", details(&improved));
        assert!(
            improved
                .decisions
                .iter()
                .any(|n| n.verdict == "transition" && n.detail.contains("outside -> verified-inside"))
        );
    }
}
