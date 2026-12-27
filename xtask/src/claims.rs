//! Claim-state lint (bead 06yc): README prose must not drift from code.
//!
//! Public capability prose already has machine counterparts in the tree
//! (golden-hash constants, test function names, crate directories). This
//! check verifies the three cheapest, highest-yield couplings:
//!
//! 1. Every 16-hex-digit hash cited in README.md exists verbatim
//!    (underscore-insensitive, case-insensitive) somewhere under
//!    `crates/*/src` or `crates/*/tests` — a hash quoted in prose that no
//!    longer matches any recorded golden is stale evidence language.
//! 2. Every backticked `fs-<name>` crate reference in README.md exists as
//!    `crates/fs-<name>/` (wildcards like `fs-rep-*` and paths containing
//!    `::` or `_` are skipped — they are module prose, not crate names).
//! 3. Every backticked `*_hash` symbol in README.md exists as a
//!    `fn <name>` in some crate source or test — sentinel names in prose
//!    must be real tests.
//!
//! Rule 4 (huq.18) derives README inventory counts from the tree, and rule 5
//! (f85xj.2.1) keeps the claim-integrity defect class defined and its label
//! taxonomy documented — see the section further down for why that definition
//! is load-bearing rather than decorative.
//!
//! The deeper claim-state machinery (landed flags, no-claim rows, site
//! generation from evidence packages) belongs to huq.15.1; this lint is
//! the repo-level drift stop until that exists.

use crate::depgraph::{JsonParser, JsonValue};
use crate::{PolicyNote, Violation};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

const DOC_FACTS_BEGIN: &str = "<!-- BEGIN GENERATED FRANKENSIM DOC FACTS -->";
const DOC_FACTS_END: &str = "<!-- END GENERATED FRANKENSIM DOC FACTS -->";
const DOC_FACTS_CHECK: &str = "doc-facts";
const DOC_INVENTORY_FILE: &str = "doc-facts-inventory.json";
const DOC_INVENTORY_SCHEMA: &str = "frankensim-doc-facts-inventory-v1";

/// Normalize a hash token: strip `0x`, underscores, lowercase.
fn norm_hash(tok: &str) -> String {
    tok.trim_start_matches("0x")
        .chars()
        .filter(|c| *c != '_')
        .collect::<String>()
        .to_ascii_lowercase()
}

/// Extract candidate 64-bit hash literals (16 hex digits after
/// normalization) from a text.
fn hashes_in(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for (idx, _) in text.match_indices("0x") {
        let tail: String = text[idx + 2..]
            .chars()
            .take_while(|c| c.is_ascii_hexdigit() || *c == '_')
            .collect();
        let norm = norm_hash(&tail);
        if norm.len() == 16 {
            out.insert(norm);
        }
    }
    out
}

/// Backticked tokens in a markdown text.
fn backticked(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(open) = rest.find('`') {
        let after = &rest[open + 1..];
        let Some(close) = after.find('`') else { break };
        out.push(&after[..close]);
        rest = &after[close + 1..];
    }
    out
}

/// Walk all `.rs` files under `crates/*/{src,tests}`.
fn rust_files(root: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let Ok(entries) = std::fs::read_dir(root.join("crates")) else {
        return files;
    };
    let mut stack: Vec<PathBuf> = entries
        .flatten()
        .flat_map(|e| [e.path().join("src"), e.path().join("tests")])
        .filter(|p| p.is_dir())
        .collect();
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|e| e == "rs") {
                files.push(p);
            }
        }
    }
    files
}

/// The number immediately preceding `pat` on `line` (digits touching the
/// pattern), if any.
fn count_before(line: &str, pat: &str) -> Option<usize> {
    let pos = line.find(pat)?;
    let digits: String = line[..pos]
        .chars()
        .rev()
        .take_while(char::is_ascii_digit)
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    digits.parse::<usize>().ok()
}

#[cfg(test)]
fn workspace_fs_member_count(manifest: &str) -> Option<usize> {
    workspace_fs_members(manifest).map(|members| members.len())
}

fn workspace_fs_members(manifest: &str) -> Option<BTreeSet<String>> {
    let mut lines = manifest.lines();
    lines.find(|line| line.trim() == "members = [")?;
    let mut members = BTreeSet::new();
    for line in lines {
        let entry = line.trim();
        if entry == "]" {
            return Some(members);
        }
        let entry = entry.strip_suffix(',').unwrap_or(entry).trim();
        let entry = entry.strip_prefix('"')?.strip_suffix('"')?;
        if entry.starts_with("crates/fs-") {
            members.insert(entry.to_string());
        }
    }
    None
}

/// The containment rule for a hand-maintained tracked-path inventory:
/// `HEAD ⊆ recorded ⊆ index`.
///
/// Deliberately NOT `recorded == index`. Equality made this check hostage to
/// the shared tree — one other lane's staged test file rendered the inventory
/// "stale" and, because the caller fails CLOSED, blocked `check-docs` for every
/// agent until that lane committed. The two obligations that actually matter
/// survive other agents staging anything:
///
/// - every COMMITTED path is inventoried (else the artifact under-describes the
///   tree it claims to describe);
/// - the inventory never names a path that exists neither in `HEAD` nor in the
///   index (no phantom rows).
///
/// A path staged by someone else sits between the two bounds and is ignored,
/// which is correct: it is not in this commit, and inventorying it would be a
/// claim about a file that may never land.
fn inventory_containment_violation(
    group: &str,
    recorded: &[String],
    head: &[String],
    index: &[String],
) -> Option<String> {
    let recorded_set: BTreeSet<&str> = recorded.iter().map(String::as_str).collect();
    if let Some(missing) = head.iter().find(|p| !recorded_set.contains(p.as_str())) {
        return Some(format!(
            "{DOC_INVENTORY_FILE} {group} is missing committed path {missing:?}; every tracked \
             file must be inventoried (recorded={}, HEAD={})",
            recorded.len(),
            head.len()
        ));
    }
    let head_set: BTreeSet<&str> = head.iter().map(String::as_str).collect();
    let index_set: BTreeSet<&str> = index.iter().map(String::as_str).collect();
    if let Some(phantom) = recorded
        .iter()
        .find(|p| !head_set.contains(p.as_str()) && !index_set.contains(p.as_str()))
    {
        return Some(format!(
            "{DOC_INVENTORY_FILE} {group} records {phantom:?}, which is neither committed nor \
             staged; remove the phantom row (recorded={}, HEAD={}, index={})",
            recorded.len(),
            head.len(),
            index.len()
        ));
    }
    None
}

/// Paths matching `pathspec` in the `HEAD` commit, sorted.
///
/// `None` mirrors `git_tracked_files`: not a worktree, or no commit yet.
///
/// `git ls-tree` cannot do this filtering itself: it applies no wildmatch to
/// plain pathspecs (a bare `crates/fs-*/tests/*.rs` matches nothing, which
/// made the committed-file containment direction vacuously green), and it
/// rejects `:(glob)` pathspec magic outright. `:(glob)` is no fix on the
/// `ls-files` side either — glob `*` stops at `/`, while the plain-pathspec
/// wildmatch that defined the recorded registry lets `*` cross `/`. So HEAD
/// is enumerated unfiltered and matched here with [`wildmatch_star`], which
/// reproduces exactly that plain-pathspec semantics and refuses pattern
/// shapes it was not proven against.
fn git_head_files(root: &Path, pathspec: &str) -> Result<Option<Vec<String>>, String> {
    let output = std::process::Command::new("git")
        .args(["-C"])
        .arg(root)
        .args(["ls-tree", "-r", "--name-only", "-z", "HEAD"])
        .output()
        .map_err(|error| format!("cannot execute git ls-tree for HEAD: {error}"))?;
    if !output.status.success() {
        return Ok(None);
    }
    let text = String::from_utf8(output.stdout)
        .map_err(|error| format!("git ls-tree output is not UTF-8: {error}"))?;
    let mut paths = Vec::new();
    for path in text.split('\0').filter(|path| !path.is_empty()) {
        if wildmatch_star(pathspec, path)? {
            paths.push(path.to_string());
        }
    }
    paths.sort();
    Ok(Some(paths))
}

/// Match `path` against a `*`-only pattern with Git's plain-pathspec
/// semantics: `*` matches any run of characters INCLUDING `/`, and the
/// pattern must consume the whole path.
///
/// Fails closed on `?`, `[`, `\` or `:(` in the pattern: those metacharacters
/// have Git meanings this helper does not reproduce, and a silent semantic
/// mismatch here is precisely the vacuity class this function exists to end.
fn wildmatch_star(pattern: &str, path: &str) -> Result<bool, String> {
    if pattern.contains(['?', '[', '\\']) || pattern.starts_with(":(") {
        return Err(format!(
            "pathspec {pattern:?} uses metacharacters beyond `*`; extend wildmatch_star (and \
             its equivalence test against git ls-files) before relying on it"
        ));
    }
    let mut pieces = pattern.split('*');
    let first = pieces.next().unwrap_or_default();
    let Some(mut rest) = path.strip_prefix(first) else {
        return Ok(false);
    };
    // Consecutive stars collapse to one, so empty pieces carry no obligation.
    let literals: Vec<&str> = pieces.filter(|piece| !piece.is_empty()).collect();
    let Some((last, middle)) = literals.split_last() else {
        // All-literal pattern needs the whole path consumed; a pattern ending
        // in bare stars accepts any remainder.
        return Ok(pattern.contains('*') || rest.is_empty());
    };
    // Greedy first-fit is exact here: every candidate remainder ends at the
    // path's end, so taking the earliest occurrence of each middle literal
    // leaves the maximal remainder and never forfeits a match.
    for segment in middle {
        let Some(found) = rest.find(segment) else {
            return Ok(false);
        };
        rest = &rest[found + segment.len()..];
    }
    if pattern.ends_with('*') {
        Ok(rest.contains(last))
    } else {
        Ok(rest.strip_suffix(last).is_some())
    }
}

fn git_tracked_files(root: &Path, pathspec: &str) -> Result<Option<Vec<String>>, String> {
    let repository = std::process::Command::new("git")
        .args(["-C"])
        .arg(root)
        .args(["rev-parse", "--is-inside-work-tree"])
        .output()
        .map_err(|error| format!("cannot inspect Git worktree authority: {error}"))?;
    if !repository.status.success() {
        let stderr = String::from_utf8_lossy(&repository.stderr);
        if stderr.contains("not a git repository") {
            return Ok(None);
        }
        return Err(format!(
            "git rev-parse failed while inspecting documentation inventory authority: {}",
            stderr.trim()
        ));
    }
    if String::from_utf8_lossy(&repository.stdout).trim() != "true" {
        return Ok(None);
    }

    let output = std::process::Command::new("git")
        .args(["-C"])
        .arg(root)
        .args(["ls-files", "-z", "--", pathspec])
        .output()
        .map_err(|error| format!("cannot execute git ls-files for {pathspec:?}: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "git ls-files failed for {pathspec:?}: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let mut seen = BTreeSet::new();
    let mut files = Vec::new();
    for raw in output.stdout.split(|byte| *byte == 0) {
        if raw.is_empty() {
            continue;
        }
        let relative = std::str::from_utf8(raw).map_err(|error| {
            format!("git inventory for {pathspec:?} contains a non-UTF-8 path: {error}")
        })?;
        if relative.starts_with('/')
            || Path::new(relative)
                .components()
                .any(|component| matches!(component, std::path::Component::ParentDir))
        {
            return Err(format!(
                "git inventory for {pathspec:?} contains non-portable path {relative:?}"
            ));
        }
        if !seen.insert(relative.to_string()) {
            return Err(format!(
                "git inventory for {pathspec:?} repeats path {relative:?}"
            ));
        }
        files.push(relative.to_string());
    }
    Ok(Some(files))
}

fn json_object(value: &JsonValue) -> Option<&BTreeMap<String, JsonValue>> {
    match value {
        JsonValue::Object(map) => Some(map),
        _ => None,
    }
}

fn json_array(value: &JsonValue) -> Option<&[JsonValue]> {
    match value {
        JsonValue::Array(items) => Some(items),
        _ => None,
    }
}

fn json_text(value: &JsonValue) -> Option<&str> {
    match value {
        JsonValue::String(text) => Some(text),
        _ => None,
    }
}

fn valid_inventory_path(group: &str, relative: &str) -> bool {
    if relative.contains('\\') {
        return false;
    }
    let parts = relative.split('/').collect::<Vec<_>>();
    let crate_path = parts.first() == Some(&"crates")
        && parts
            .get(1)
            .is_some_and(|name| name.starts_with("fs-") && name.len() > 3);
    match group {
        "manifests" => crate_path && parts.len() == 3 && parts[2] == "Cargo.toml",
        "contracts" => crate_path && parts.len() == 3 && parts[2] == "CONTRACT.md",
        "integration_tests" => {
            crate_path
                && parts.len() >= 4
                && parts[2] == "tests"
                && parts.last().is_some_and(|name| name.ends_with(".rs"))
                && parts.last().is_some_and(|name| name.len() > 3)
        }
        _ => false,
    }
}

/// Index and HEAD paths of one inventory group, or `None` outside a worktree.
///
/// The wildmatch lets `*` cross `/`, so `crates/fs-*/tests/*.rs` also matches
/// `crates/fs-x/src/m/tests/y.rs`, a path [`valid_inventory_path`] forbids the
/// recorded list to name. Both git sides are held to the same group shape, or
/// HEAD-subset-of-recorded is unsatisfiable.
fn git_group_paths(
    root: &Path,
    group: &str,
    pathspec: &str,
) -> Result<Option<(Vec<String>, Vec<String>)>, String> {
    let (Some(index), Some(head)) = (
        git_tracked_files(root, pathspec)?,
        git_head_files(root, pathspec)?,
    ) else {
        return Ok(None);
    };
    let shaped = |paths: Vec<String>| -> Vec<String> {
        paths
            .into_iter()
            .filter(|path| valid_inventory_path(group, path))
            .collect()
    };
    Ok(Some((shaped(index), shaped(head))))
}

fn inventory_paths(
    root: &Path,
    object: &BTreeMap<String, JsonValue>,
    group: &str,
) -> Result<Vec<String>, String> {
    let values = object
        .get(group)
        .and_then(json_array)
        .ok_or_else(|| format!("{DOC_INVENTORY_FILE} has no array field {group:?}"))?;
    let mut paths = Vec::with_capacity(values.len());
    for (index, value) in values.iter().enumerate() {
        let relative = json_text(value)
            .ok_or_else(|| format!("{DOC_INVENTORY_FILE} {group}[{index}] is not a string"))?;
        if !valid_inventory_path(group, relative) {
            return Err(format!(
                "{DOC_INVENTORY_FILE} {group}[{index}] has invalid path {relative:?}"
            ));
        }
        let path = Path::new(relative);
        if path
            .components()
            .any(|component| !matches!(component, std::path::Component::Normal(_)))
        {
            return Err(format!(
                "{DOC_INVENTORY_FILE} {group}[{index}] has non-portable path {relative:?}"
            ));
        }
        if !root.join(path).is_file() {
            return Err(format!(
                "{DOC_INVENTORY_FILE} {group}[{index}] names missing or non-file path {relative:?}"
            ));
        }
        if paths
            .last()
            .is_some_and(|previous| previous >= &relative.to_string())
        {
            return Err(format!(
                "{DOC_INVENTORY_FILE} {group} must be strictly sorted with no duplicates; {relative:?} is out of order"
            ));
        }
        paths.push(relative.to_string());
    }
    Ok(paths)
}

struct TrackedInventory {
    manifests: Vec<String>,
    contracts: Vec<String>,
    integration_tests: Vec<String>,
    git_index_verified: bool,
}

impl TrackedInventory {
    fn read(root: &Path) -> Result<Self, String> {
        let source = std::fs::read_to_string(root.join(DOC_INVENTORY_FILE))
            .map_err(|error| format!("cannot read {DOC_INVENTORY_FILE}: {error}"))?;
        let parsed = JsonParser::new(&source)
            .finish()
            .map_err(|error| format!("cannot parse {DOC_INVENTORY_FILE}: {error}"))?;
        let object = json_object(&parsed)
            .ok_or_else(|| format!("{DOC_INVENTORY_FILE} is not a JSON object"))?;
        let expected_fields =
            BTreeSet::from(["schema", "manifests", "contracts", "integration_tests"]);
        let actual_fields = object.keys().map(String::as_str).collect::<BTreeSet<_>>();
        if actual_fields != expected_fields {
            return Err(format!(
                "{DOC_INVENTORY_FILE} fields are {actual_fields:?}, expected {expected_fields:?}"
            ));
        }
        match object.get("schema").and_then(json_text) {
            Some(DOC_INVENTORY_SCHEMA) => {}
            Some(schema) => {
                return Err(format!(
                    "{DOC_INVENTORY_FILE} schema is {schema:?}, expected {DOC_INVENTORY_SCHEMA:?}"
                ));
            }
            None => {
                return Err(format!("{DOC_INVENTORY_FILE} has no string schema field"));
            }
        }

        let manifests = inventory_paths(root, object, "manifests")?;
        let contracts = inventory_paths(root, object, "contracts")?;
        let integration_tests = inventory_paths(root, object, "integration_tests")?;
        let groups = [
            ("manifests", "crates/fs-*/Cargo.toml", &manifests),
            ("contracts", "crates/fs-*/CONTRACT.md", &contracts),
            (
                "integration_tests",
                "crates/fs-*/tests/*.rs",
                &integration_tests,
            ),
        ];
        let mut git_index_verified = true;
        // The inventory is checked as HEAD subset-of recorded subset-of index,
        // not recorded equals index.
        //
        // Equality against the raw index made this check hostage to the shared
        // tree: one other lane's staged `crates/fs-*/tests/*.rs` made the
        // inventory "stale" and, because this path fails CLOSED with a hard
        // error, blocked `check-docs` for every agent until that lane happened
        // to commit. The obligation that actually matters is that everything
        // COMMITTED is inventoried, and that the inventory never names a file
        // which exists nowhere. Both survive other agents staging whatever they
        // like.
        for (group, pathspec, recorded) in groups {
            let Some((index_paths, head_paths)) = git_group_paths(root, group, pathspec)? else {
                git_index_verified = false;
                continue;
            };
            if let Some(problem) =
                inventory_containment_violation(group, recorded, &head_paths, &index_paths)
            {
                return Err(problem);
            }
        }
        Ok(Self {
            manifests,
            contracts,
            integration_tests,
            git_index_verified,
        })
    }
}

#[derive(Debug, PartialEq, Eq)]
struct DocFacts {
    native_workspace_crates: usize,
    standalone_crates: Vec<String>,
    crate_directories: usize,
    contracts: usize,
    tracked_integration_tests: usize,
    layers: BTreeMap<&'static str, usize>,
}

impl DocFacts {
    fn derive(root: &Path) -> Result<(Self, bool), String> {
        let workspace_source = std::fs::read_to_string(root.join("Cargo.toml"))
            .map_err(|error| format!("cannot read Cargo.toml: {error}"))?;
        let native_members = workspace_fs_members(&workspace_source).ok_or_else(|| {
            "cannot derive native fs-* workspace members from [workspace].members".to_string()
        })?;

        let inventory = TrackedInventory::read(root)?;
        let manifest_paths = inventory
            .manifests
            .iter()
            .map(|relative| root.join(relative))
            .collect::<Vec<_>>();
        if manifest_paths.is_empty() {
            return Err("no fs-* crate manifests were found".to_string());
        }

        let mut standalone_crates = Vec::new();
        // TOOL is a declared layer like any other ("TOOL may depend on
        // anything but nothing may depend on TOOL"), and fs-evidence-runner
        // is the first `fs-*` crate to use it. The row inventories
        // DECLARATIONS, and a tracked `fs-*` crate that declares TOOL is
        // still a tracked `fs-*` crate, so excluding it would make the
        // directory count stop meaning what it says.
        let mut layers = BTreeMap::from([
            ("UTIL", 0usize),
            ("L0", 0),
            ("L1", 0),
            ("L2", 0),
            ("L3", 0),
            ("L4", 0),
            ("L5", 0),
            ("L6", 0),
            ("TOOL", 0),
        ]);
        for path in &manifest_paths {
            let source = std::fs::read_to_string(path)
                .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
            let manifest = crate::parse_manifest(path, &source)?;
            let layer = manifest.layer.name();
            let Some(count) = layers.get_mut(layer) else {
                return Err(format!(
                    "{} declares non-product layer {layer}; fs-* documentation inventory covers UTIL and L0-L6",
                    path.display()
                ));
            };
            *count = count
                .checked_add(1)
                .ok_or_else(|| "layer inventory count overflow".to_string())?;

            let relative = path
                .strip_prefix(root)
                .map_err(|_| format!("{} is outside workspace root", path.display()))?
                .to_string_lossy()
                .replace('\\', "/");
            let member = relative
                .strip_suffix("/Cargo.toml")
                .ok_or_else(|| format!("unexpected manifest path {relative}"))?;
            if !native_members.contains(member) {
                standalone_crates.push(manifest.name);
            }
        }
        standalone_crates.sort();

        let crate_directories = manifest_paths.len();
        if native_members.len() + standalone_crates.len() != crate_directories {
            return Err(format!(
                "native ({}) plus standalone ({}) fs-* crates do not cover all {crate_directories} tracked manifests",
                native_members.len(),
                standalone_crates.len()
            ));
        }

        let contracts = inventory.contracts.len();
        let tracked_integration_tests = inventory.integration_tests.len();

        Ok((
            Self {
                native_workspace_crates: native_members.len(),
                standalone_crates,
                crate_directories,
                contracts,
                tracked_integration_tests,
                layers,
            },
            inventory.git_index_verified,
        ))
    }

    fn render(&self) -> String {
        let standalone = if self.standalone_crates.is_empty() {
            "0".to_string()
        } else {
            format!(
                "{} ({})",
                self.standalone_crates.len(),
                self.standalone_crates
                    .iter()
                    .map(|name| format!("`{name}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        let layer_inventory = self
            .layers_ordered()
            .map(|(layer, count)| format!("`{layer}={count}`"))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "{DOC_FACTS_BEGIN}\n\
| Derived repository fact | Value |\n\
|-------------------------|-------|\n\
| Native workspace `fs-*` crates | {} |\n\
| Standalone `fs-*` workspaces | {standalone} |\n\
| Tracked `fs-*` crate directories | {} |\n\
| Tracked `CONTRACT.md` files | {} of {} |\n\
| Tracked crate integration-test files | {} |\n\
| `fs-*` layer inventory | {layer_inventory} |\n\
{DOC_FACTS_END}",
            self.native_workspace_crates,
            self.crate_directories,
            self.contracts,
            self.crate_directories,
            self.tracked_integration_tests,
        )
    }

    /// Render order for the layer row.
    ///
    /// TOOL is last because it is not a product layer, but it MUST be
    /// rendered: the row has to sum to the tracked crate-directory count
    /// above it, and a layer row that quietly sums to one less than the
    /// total it sits beside is worse than no row at all.
    fn layers_ordered(&self) -> impl Iterator<Item = (&'static str, usize)> + '_ {
        ["UTIL", "L0", "L1", "L2", "L3", "L4", "L5", "L6", "TOOL"]
            .into_iter()
            .map(|layer| (layer, self.layers.get(layer).copied().unwrap_or(0)))
    }
}

pub(crate) fn marked_block<'a>(source: &'a str, begin: &str, end: &str) -> Result<&'a str, String> {
    let starts: Vec<usize> = source
        .match_indices(begin)
        .map(|(index, _)| index)
        .collect();
    let ends: Vec<usize> = source.match_indices(end).map(|(index, _)| index).collect();
    if starts.len() != 1 || ends.len() != 1 {
        return Err(format!(
            "expected exactly one {begin:?} and one {end:?} marker, found {} and {}",
            starts.len(),
            ends.len()
        ));
    }
    let start = starts[0];
    let finish = ends[0]
        .checked_add(end.len())
        .ok_or_else(|| "generated-block end offset overflow".to_string())?;
    if ends[0] <= start {
        return Err(format!("{end:?} appears before {begin:?}"));
    }
    Ok(&source[start..finish])
}

fn check_doc_facts(readme: &str, facts: &DocFacts) -> Vec<Violation> {
    let expected = facts.render();
    match marked_block(readme, DOC_FACTS_BEGIN, DOC_FACTS_END) {
        Ok(actual) if actual == expected => Vec::new(),
        Ok(_) => vec![Violation {
            check: DOC_FACTS_CHECK,
            crate_name: "README.md".to_string(),
            detail: format!(
                "README generated repository-facts block is stale; replace it with the exact tree-derived block:\n{expected}"
            ),
        }],
        Err(error) => vec![Violation {
            check: DOC_FACTS_CHECK,
            crate_name: "README.md".to_string(),
            detail: format!("README generated repository-facts block is malformed: {error}"),
        }],
    }
}

pub struct DocsReport {
    pub violations: Vec<Violation>,
    pub decisions: Vec<PolicyNote>,
}

fn doc_note(source: &str, detail: String) -> PolicyNote {
    PolicyNote {
        check: DOC_FACTS_CHECK,
        crate_name: source.to_string(),
        verdict: "verified",
        detail,
    }
}

fn check_docs_with_facts(readme: &str, facts: &DocFacts) -> DocsReport {
    let mut violations = check_inventory_counts(readme, facts);
    let block_violations = check_doc_facts(readme, facts);
    let block_clean = block_violations.is_empty();
    violations.extend(block_violations);

    let mut decisions = vec![
        doc_note(
            "Cargo.toml",
            format!(
                "native_workspace_fs_members={} source=[workspace].members",
                facts.native_workspace_crates
            ),
        ),
        doc_note(
            "doc-facts-inventory.json:manifests",
            format!(
                "tracked_fs_crate_manifests={} standalone={} source=portable-checked-git-index",
                facts.crate_directories,
                facts.standalone_crates.join(",")
            ),
        ),
        doc_note(
            "doc-facts-inventory.json:contracts",
            format!(
                "tracked_contracts={} crate_manifests={}",
                facts.contracts, facts.crate_directories
            ),
        ),
        doc_note(
            "doc-facts-inventory.json:integration_tests",
            format!(
                "tracked_integration_test_files={}",
                facts.tracked_integration_tests
            ),
        ),
        doc_note(
            "crates/*/Cargo.toml:[package.metadata.frankensim].layer",
            format!(
                "declared_layer_inventory={} (metadata inventory, not dependency-validity proof)",
                facts
                    .layers_ordered()
                    .map(|(layer, count)| format!("{layer}={count}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            ),
        ),
    ];
    if block_clean {
        decisions.push(doc_note(
            "README.md",
            "generated repository-facts block exactly matches its tracked sources".to_string(),
        ));
    }
    DocsReport {
        violations,
        decisions,
    }
}

pub fn check_docs(root: &Path) -> DocsReport {
    let readme = match std::fs::read_to_string(root.join("README.md")) {
        Ok(readme) => readme,
        Err(error) => {
            return DocsReport {
                violations: vec![Violation {
                    check: DOC_FACTS_CHECK,
                    crate_name: "README.md".to_string(),
                    detail: format!("cannot read README.md: {error}"),
                }],
                decisions: Vec::new(),
            };
        }
    };
    match DocFacts::derive(root) {
        Ok((facts, git_index_verified)) => {
            let mut report = check_docs_with_facts(&readme, &facts);
            let (guide_violations, guide_decisions) = check_authoring_guides(root, &readme);
            report.violations.extend(guide_violations);
            report.decisions.extend(guide_decisions);
            report.decisions.insert(
                0,
                doc_note(
                    DOC_INVENTORY_FILE,
                    if git_index_verified {
                        "portable tracked-file registry satisfies committed-file containment (HEAD subset-of recorded subset-of index) for all documentation fact inputs"
                            .to_string()
                    } else {
                        "source-snapshot mode: .git is unavailable; portable tracked-file registry is schema-valid, strictly sorted, duplicate-free, and every recorded input exists (a Git worktree additionally verifies HEAD/index containment)"
                            .to_string()
                    },
                ),
            );
            report
        }
        Err(error) => DocsReport {
            violations: vec![Violation {
                check: DOC_FACTS_CHECK,
                crate_name: "README.md".to_string(),
                detail: format!("cannot derive generated documentation facts: {error}"),
            }],
            decisions: Vec::new(),
        },
    }
}

/// huq.18: README inventory counts (crate/contract/test-file numbers in
/// the badges and the What-Exists table) must equal the tree's actual
/// counts — counts are DERIVED, never hand-promoted, so drift turns the
/// gate red instead of aging silently.
fn check_inventory_counts(readme: &str, facts: &DocFacts) -> Vec<Violation> {
    let mut violations = Vec::new();
    let crate_count = facts.crate_directories;
    let contract_count = facts.contracts;
    let test_file_count = facts.tracked_integration_tests;
    let workspace_crate_count = facts.native_workspace_crates;
    let checks = [
        (
            "%20native%20fs--%2A%20crates",
            workspace_crate_count,
            "native fs-* workspace crates (badge)",
        ),
        (
            "%20fs--%2A%20crates",
            workspace_crate_count,
            "fs-* crates (badge)",
        ),
        (
            " native `fs-*` workspace crates",
            workspace_crate_count,
            "native fs-* workspace crates",
        ),
        (
            " `fs-*` crate directories",
            crate_count,
            "fs-* crate directories",
        ),
        (" fs-* crates", crate_count, "fs-* crates (layout)"),
        (" `CONTRACT.md` files", contract_count, "CONTRACT.md files"),
        (" crate test files", test_file_count, "crate test files"),
        (
            " crate-level conformance",
            test_file_count,
            "crate test files (What Exists table)",
        ),
        (
            "%20crate%20test%20files",
            test_file_count,
            "crate test files (badge)",
        ),
        (
            "%20tracked%20integration%20test%20files",
            test_file_count,
            "tracked integration-test files (badge)",
        ),
        (
            " tracked Rust files under crate `tests/` directories",
            test_file_count,
            "tracked integration-test files",
        ),
    ];
    for line in readme.lines() {
        for (pat, actual, what) in checks {
            if let Some(claimed) = count_before(line, pat)
                && claimed != actual
            {
                violations.push(Violation {
                    check: DOC_FACTS_CHECK,
                    crate_name: "README.md".to_string(),
                    detail: format!(
                        "README claims {claimed} {what} but the tree has {actual} — counts \
                         are derived, never hand-promoted (bead huq.18)"
                    ),
                });
            }
        }
        // Contracts badge: `contracts-<n>%20of%20<m>%20crates`.
        if let Some(at) = line.find("badge/contracts-") {
            let tail = &line[at + "badge/contracts-".len()..];
            let n: String = tail.chars().take_while(char::is_ascii_digit).collect();
            let m = tail
                .find("%20of%20")
                .map(|p| &tail[p + "%20of%20".len()..])
                .map(|t| {
                    t.chars()
                        .take_while(char::is_ascii_digit)
                        .collect::<String>()
                });
            if let (Ok(n), Some(Ok(m))) = (n.parse::<usize>(), m.map(|s| s.parse::<usize>()))
                && (n != contract_count || m != crate_count)
            {
                violations.push(Violation {
                    check: DOC_FACTS_CHECK,
                    crate_name: "README.md".to_string(),
                    detail: format!(
                        "README contracts badge says {n} of {m} but the tree has \
                         {contract_count} CONTRACT.md files across {crate_count} crates \
                         (bead huq.18)"
                    ),
                });
            }
        }
        if line.contains("| Contracts |") || line.contains("`CONTRACT.md` files for") {
            let numbers: Vec<usize> = line
                .split(|ch: char| !ch.is_ascii_digit())
                .filter(|token| !token.is_empty())
                .filter_map(|token| token.parse().ok())
                .collect();
            if numbers.len() >= 2 && numbers[numbers.len() - 2..] != [contract_count, crate_count] {
                violations.push(Violation {
                    check: DOC_FACTS_CHECK,
                    crate_name: "README.md".to_string(),
                    detail: format!(
                        "README contract inventory says {} of {} but the tree has \
                         {contract_count} CONTRACT.md files across {crate_count} crates \
                         (bead huq.18)",
                        numbers[numbers.len() - 2],
                        numbers[numbers.len() - 1]
                    ),
                });
            }
        }
    }
    violations
}

// ---------------------------------------------------------------------------
// Claim-integrity defect class (bead frankensim-extreal-program-f85xj.2.1).
//
// The class definition is the input the E02 sweep and promotion gate consume
// verbatim, so it must not silently disappear, lose a decision-rule section,
// or drift out of agreement with the label taxonomy the gate queries. Code is
// the single source of truth for the canonical severity labels; the definition
// doc and the CONVENTIONS taxonomy must both name exactly these.
//
// This lint proves the definition is present and structurally intact. It does
// not, and cannot, judge whether an audit was performed honestly — that is
// what the sweep's recorded verdicts and the gate drills are for. Claiming
// otherwise here would itself be a claim-integrity defect.
// ---------------------------------------------------------------------------

/// Canonical severity labels. The gate and the inventory script accept exactly
/// these; adding a severity means changing this array and both documents.
pub const CLAIM_INTEGRITY_SEVERITY_LABELS: [&str; 3] = [
    "severity:default-path",
    "severity:gated",
    "severity:doc-only",
];

/// The mandatory class-membership label; `br list -l <label>` is the inventory.
pub const CLAIM_INTEGRITY_LABEL: &str = "claim-integrity";

const CLAIM_INTEGRITY_DOC: &str = "docs/CLAIM_INTEGRITY.md";
const CLAIM_INTEGRITY_CONVENTIONS: &str = "docs/CONVENTIONS.md";
const CLAIM_INTEGRITY_INVENTORY_SCRIPT: &str = "scripts/ci/claim_integrity_inventory.sh";

/// Sections the definition must keep. Each one is consumed by a downstream
/// bead: decision rules and audit method by the `.2.2` sweep, severity rules
/// and label taxonomy by the `.2.3` gate, known instances by both as the
/// known-answer set.
const CLAIM_INTEGRITY_REQUIRED_SECTIONS: [&str; 6] = [
    "## Definition",
    "## Decision rules",
    "## Severity rules",
    "## Label taxonomy",
    "## Audit method",
    "## Known instances",
];

/// The CONVENTIONS taxonomy section heading that must point agents at the
/// definition.
const CLAIM_INTEGRITY_CONVENTIONS_SECTION: &str = "## Claim-integrity defect class";

fn claim_integrity_violation(file: &str, detail: String) -> Violation {
    Violation {
        check: "claim-state",
        crate_name: file.to_string(),
        detail,
    }
}

/// Lint the claim-integrity definition and its taxonomy (bead f85xj.2.1).
fn check_claim_integrity_docs(root: &Path) -> Vec<Violation> {
    let mut violations = Vec::new();

    let Ok(definition) = std::fs::read_to_string(root.join(CLAIM_INTEGRITY_DOC)) else {
        violations.push(claim_integrity_violation(
            CLAIM_INTEGRITY_DOC,
            format!(
                "{CLAIM_INTEGRITY_DOC} is missing — the claim-integrity defect class is the \
                 definition the E02 sweep and promotion gate consume verbatim; without it the \
                 gate counts an inventory it cannot define (bead f85xj.2.1)"
            ),
        ));
        return violations;
    };

    for section in CLAIM_INTEGRITY_REQUIRED_SECTIONS {
        if !definition.contains(section) {
            violations.push(claim_integrity_violation(
                CLAIM_INTEGRITY_DOC,
                format!(
                    "{CLAIM_INTEGRITY_DOC} lost required section {section:?} — downstream beads \
                     (.2.2 sweep, .2.3 gate) consume these sections verbatim (bead f85xj.2.1)"
                ),
            ));
        }
    }

    for label in CLAIM_INTEGRITY_SEVERITY_LABELS {
        if !definition.contains(label) {
            violations.push(claim_integrity_violation(
                CLAIM_INTEGRITY_DOC,
                format!(
                    "{CLAIM_INTEGRITY_DOC} does not name canonical severity label {label:?} — the \
                     doc and xtask must agree on the label set the gate queries (bead f85xj.2.1)"
                ),
            ));
        }
    }

    // The inventory script is named by the definition as its enforcement arm;
    // a definition citing a script that does not exist overstates enforcement.
    if definition.contains(CLAIM_INTEGRITY_INVENTORY_SCRIPT)
        && !root.join(CLAIM_INTEGRITY_INVENTORY_SCRIPT).is_file()
    {
        violations.push(claim_integrity_violation(
            CLAIM_INTEGRITY_DOC,
            format!(
                "{CLAIM_INTEGRITY_DOC} cites {CLAIM_INTEGRITY_INVENTORY_SCRIPT} as its enforcement \
                 arm but that script does not exist — documented enforcement that cannot run is \
                 itself an overstated claim (bead f85xj.2.1)"
            ),
        ));
    }

    let Ok(conventions) = std::fs::read_to_string(root.join(CLAIM_INTEGRITY_CONVENTIONS)) else {
        violations.push(claim_integrity_violation(
            CLAIM_INTEGRITY_CONVENTIONS,
            format!("{CLAIM_INTEGRITY_CONVENTIONS} is missing (bead f85xj.2.1)"),
        ));
        return violations;
    };

    if !conventions.contains(CLAIM_INTEGRITY_CONVENTIONS_SECTION) {
        violations.push(claim_integrity_violation(
            CLAIM_INTEGRITY_CONVENTIONS,
            format!(
                "{CLAIM_INTEGRITY_CONVENTIONS} lost section \
                 {CLAIM_INTEGRITY_CONVENTIONS_SECTION:?} — the label taxonomy must be discoverable \
                 where agents read conventions, not only in the definition (bead f85xj.2.1)"
            ),
        ));
    }
    if !conventions.contains(CLAIM_INTEGRITY_LABEL) {
        violations.push(claim_integrity_violation(
            CLAIM_INTEGRITY_CONVENTIONS,
            format!(
                "{CLAIM_INTEGRITY_CONVENTIONS} does not name the {CLAIM_INTEGRITY_LABEL:?} label \
                 (bead f85xj.2.1)"
            ),
        ));
    }
    for label in CLAIM_INTEGRITY_SEVERITY_LABELS {
        if !conventions.contains(label) {
            violations.push(claim_integrity_violation(
                CLAIM_INTEGRITY_CONVENTIONS,
                format!(
                    "{CLAIM_INTEGRITY_CONVENTIONS} taxonomy omits canonical severity label \
                     {label:?} — an undocumented severity is one the sweep will not apply \
                     (bead f85xj.2.1)"
                ),
            ));
        }
    }

    violations
}

/// README claim-state lint: see module docs for the three rules.
fn check_claims_from_readme(
    root: &Path,
    readme: &str,
    mut violations: Vec<Violation>,
) -> Vec<Violation> {
    // Corpus: all code text (sources + tests) for hash and fn lookups.
    let mut code_hashes: BTreeSet<String> = BTreeSet::new();
    let mut code_text = String::new();
    for f in rust_files(root) {
        if let Ok(t) = std::fs::read_to_string(&f) {
            code_hashes.extend(hashes_in(&t));
            code_text.push_str(&t);
            code_text.push('\n');
        }
    }

    // Rule 5 (f85xj.2.1): the claim-integrity defect class stays defined and
    // its taxonomy stays documented where agents read conventions.
    violations.extend(check_claim_integrity_docs(root));

    // Rule 1: cited hashes exist in code.
    for h in hashes_in(&readme) {
        if !code_hashes.contains(&h) {
            violations.push(Violation {
                check: "claim-state",
                crate_name: "README.md".to_string(),
                detail: format!(
                    "README cites hash 0x{h} but no crate source/test contains it — the prose \
                     is stale relative to the recorded goldens (re-check the sentinel it \
                     describes; golden bumps must update citing prose, bead 06yc)"
                ),
            });
        }
    }

    // Rules 2 and 3 over backticked tokens.
    for tok in backticked(&readme) {
        // Rule 2: crate references.
        if let Some(name) = tok.strip_prefix("fs-") {
            let clean = name
                .chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-');
            if clean && !name.is_empty() && !root.join("crates").join(tok).is_dir() {
                violations.push(Violation {
                    check: "claim-state",
                    crate_name: "README.md".to_string(),
                    detail: format!(
                        "README references crate `{tok}` but crates/{tok}/ does not exist \
                         (renamed or removed crate leaves stale capability prose, bead 06yc)"
                    ),
                });
            }
        }
        // Rule 3: sentinel test symbols.
        if tok.ends_with("_hash")
            && tok
                .chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
            && !code_text.contains(&format!("fn {tok}"))
        {
            violations.push(Violation {
                check: "claim-state",
                crate_name: "README.md".to_string(),
                detail: format!(
                    "README names sentinel `{tok}` but no `fn {tok}` exists in any crate \
                     source/test (bead 06yc)"
                ),
            });
        }
    }
    violations
}

pub fn check_claim_language(root: &Path) -> Vec<Violation> {
    let Ok(readme) = std::fs::read_to_string(root.join("README.md")) else {
        return vec![Violation {
            check: "claim-state",
            crate_name: "<repo>".to_string(),
            detail: "README.md missing at workspace root".to_string(),
        }];
    };
    check_claims_from_readme(root, &readme, Vec::new())
}

pub fn check_claims(root: &Path) -> Vec<Violation> {
    let mut violations = check_docs(root).violations;
    violations.extend(check_claim_language(root));
    violations
}

#[cfg(test)]
mod containment_tests {
    use super::*;

    fn v(paths: &[&str]) -> Vec<String> {
        paths.iter().map(|p| (*p).to_string()).collect()
    }

    /// The failure that blocked `check-docs` for every agent all session: one
    /// other lane's staged test file, present in the index but in neither HEAD
    /// nor the inventory. It must be ignored, not treated as staleness.
    #[test]
    fn a_foreign_staged_path_does_not_block_the_inventory() {
        let problem = inventory_containment_violation(
            "integration_tests",
            &v(["crates/fs-a/tests/a.rs"].as_slice()),
            &v(["crates/fs-a/tests/a.rs"].as_slice()),
            &v(["crates/fs-a/tests/a.rs", "crates/fs-other/tests/theirs.rs"].as_slice()),
        );
        assert!(
            problem.is_none(),
            "another lane's staged file must not make my inventory stale: {problem:?}"
        );
    }

    /// The obligation that must survive: a COMMITTED file missing from the
    /// inventory is a real defect and still fails.
    #[test]
    fn a_committed_path_missing_from_the_inventory_is_caught() {
        let problem = inventory_containment_violation(
            "integration_tests",
            &v(["crates/fs-a/tests/a.rs"].as_slice()),
            &v(["crates/fs-a/tests/a.rs", "crates/fs-b/tests/b.rs"].as_slice()),
            &v(["crates/fs-a/tests/a.rs", "crates/fs-b/tests/b.rs"].as_slice()),
        );
        assert!(
            problem
                .as_deref()
                .is_some_and(|p| p.contains("missing committed path")),
            "expected a missing-committed-path violation, got {problem:?}"
        );
    }

    /// A phantom row — inventoried but neither committed nor staged — is still
    /// caught, so the relaxed rule cannot be used to invent coverage.
    #[test]
    fn a_phantom_inventory_row_is_caught() {
        let problem = inventory_containment_violation(
            "integration_tests",
            &v(["crates/fs-a/tests/a.rs", "crates/fs-ghost/tests/gone.rs"].as_slice()),
            &v(["crates/fs-a/tests/a.rs"].as_slice()),
            &v(["crates/fs-a/tests/a.rs"].as_slice()),
        );
        assert!(
            problem
                .as_deref()
                .is_some_and(|p| p.contains("phantom row")),
            "expected a phantom-row violation, got {problem:?}"
        );
    }

    /// My own new file, staged and inventoried but not yet committed, is the
    /// normal pre-commit state and must pass.
    #[test]
    fn my_own_staged_and_inventoried_addition_passes_before_commit() {
        let problem = inventory_containment_violation(
            "integration_tests",
            &v(["crates/fs-a/tests/a.rs", "crates/fs-a/tests/new.rs"].as_slice()),
            &v(["crates/fs-a/tests/a.rs"].as_slice()),
            &v(["crates/fs-a/tests/a.rs", "crates/fs-a/tests/new.rs"].as_slice()),
        );
        assert!(problem.is_none(), "{problem:?}");
    }

    #[test]
    fn wildmatch_star_reproduces_plain_pathspec_semantics() {
        let hit = |pattern, path| wildmatch_star(pattern, path).unwrap();
        // The three registry pathspecs, including the slash-crossing `*` that
        // distinguishes plain-pathspec wildmatch from `:(glob)`.
        assert!(hit("crates/fs-*/tests/*.rs", "crates/fs-a/tests/x.rs"));
        assert!(hit("crates/fs-*/tests/*.rs", "crates/fs-a/tests/sub/x.rs"));
        assert!(hit(
            "crates/fs-*/tests/*.rs",
            "crates/fs-wasm/inner/tests/x.rs"
        ));
        assert!(hit(
            "crates/fs-*/Cargo.toml",
            "crates/fs-a/nested/Cargo.toml"
        ));
        assert!(hit("crates/fs-*/CONTRACT.md", "crates/fs-a/CONTRACT.md"));
        assert!(!hit(
            "crates/fs-*/tests/*.rs",
            "crates/fs-a/tests/x.rs.orig"
        ));
        assert!(!hit("crates/fs-*/tests/*.rs", "xtask/tests/x.rs"));
        assert!(!hit("crates/fs-*/Cargo.toml", "crates/other/Cargo.toml"));
        // Whole-path consumption: consecutive stars collapse, a non-star tail
        // still anchors at the end (the bug class a naive splitter invites).
        assert!(hit("a**b", "aXb"));
        assert!(!hit("a**b", "abX"));
        assert!(hit("a*", "a/deep/path"));
        assert!(!hit("Cargo.toml", "crates/Cargo.toml"));
        assert!(hit("Cargo.toml", "Cargo.toml"));
        assert!(hit("*b", "a/b"));
        assert!(!hit("*ab*b", "ab"));
        // Unsupported metacharacters refuse instead of silently mismatching.
        assert!(wildmatch_star("crates/fs-?/x", "y").is_err());
        assert!(wildmatch_star(":(glob)crates/*", "y").is_err());
        assert!(wildmatch_star("a[bc]d", "y").is_err());
    }

    /// The strongest divergence guard: [`git_head_files`] must return exactly
    /// what `git ls-files` (whose plain-pathspec wildmatch defined the
    /// recorded registry) reports against HEAD, obtained here through a
    /// throwaway index so no worktree or staging state can leak in.
    #[test]
    fn head_enumeration_matches_ls_files_semantics_at_head() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        let scratch_index = std::env::temp_dir().join(format!(
            "fs-claims-head-index-{}-{}",
            std::process::id(),
            line!()
        ));
        for pathspec in [
            "crates/fs-*/Cargo.toml",
            "crates/fs-*/CONTRACT.md",
            "crates/fs-*/tests/*.rs",
        ] {
            let Ok(Some(head)) = git_head_files(root, pathspec) else {
                // Not a worktree (archive/snapshot builds): nothing to compare.
                return;
            };
            let read_tree = std::process::Command::new("git")
                .args(["-C"])
                .arg(root)
                .args(["read-tree", "HEAD"])
                .env("GIT_INDEX_FILE", &scratch_index)
                .output()
                .expect("git read-tree must execute");
            assert!(
                read_tree.status.success(),
                "git read-tree HEAD failed: {}",
                String::from_utf8_lossy(&read_tree.stderr)
            );
            let truth = std::process::Command::new("git")
                .args(["-C"])
                .arg(root)
                .args(["ls-files", "-z", "--", pathspec])
                .env("GIT_INDEX_FILE", &scratch_index)
                .output()
                .expect("git ls-files must execute");
            assert!(truth.status.success());
            let mut expected: Vec<String> = String::from_utf8(truth.stdout)
                .expect("git ls-files output is UTF-8")
                .split('\0')
                .filter(|path| !path.is_empty())
                .map(str::to_string)
                .collect();
            expected.sort();
            assert!(
                !expected.is_empty(),
                "ground truth for {pathspec:?} is empty; the equivalence check would be vacuous"
            );
            assert_eq!(
                head, expected,
                "git_head_files diverges from ls-files semantics for {pathspec:?}"
            );
        }
        let _ = std::fs::remove_file(&scratch_index);
    }

    #[test]
    fn the_live_inventory_satisfies_containment() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        for (group, pathspec) in [
            ("manifests", "crates/fs-*/Cargo.toml"),
            ("contracts", "crates/fs-*/CONTRACT.md"),
            ("integration_tests", "crates/fs-*/tests/*.rs"),
        ] {
            let Ok(Some((index, head))) = git_group_paths(root, group, pathspec) else {
                continue;
            };
            let recorded = match TrackedInventory::read(root) {
                Ok(inventory) => match group {
                    "manifests" => inventory.manifests,
                    "contracts" => inventory.contracts,
                    _ => inventory.integration_tests,
                },
                Err(error) => panic!("live inventory must read: {error}"),
            };
            assert!(
                inventory_containment_violation(group, &recorded, &head, &index).is_none(),
                "live {group} inventory violates containment"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_and_backtick_extraction() {
        let hs = hashes_in("golden `0xeef1_0550_7daf_c0d5` and 0xDEAD (too short)");
        assert!(hs.contains("eef105507dafc0d5"));
        assert_eq!(hs.len(), 1);
        assert_eq!(backticked("a `b` c `d-e`"), vec!["b", "d-e"]);
    }

    #[test]
    fn workspace_member_count_excludes_tools_and_nested_workspaces() {
        let manifest = r#"
[workspace]
members = [
    "crates/fs-a",
    "crates/fs-b",
    "xtask",
]
"#;
        assert_eq!(workspace_fs_member_count(manifest), Some(2));
        assert_eq!(workspace_fs_member_count("[workspace]\n"), None);
    }

    #[test]
    fn generated_doc_facts_fail_on_one_seeded_stale_count() {
        let facts = DocFacts {
            native_workspace_crates: 2,
            standalone_crates: vec!["fs-wasm".to_string()],
            crate_directories: 3,
            contracts: 3,
            tracked_integration_tests: 2,
            layers: BTreeMap::from([
                ("UTIL", 0),
                ("L0", 1),
                ("L1", 1),
                ("L2", 0),
                ("L3", 0),
                ("L4", 0),
                ("L5", 0),
                ("L6", 1),
            ]),
        };
        let generated = facts.render();
        assert!(
            check_docs_with_facts(&generated, &facts)
                .violations
                .is_empty(),
            "the exact generated block must pass"
        );

        let stale = generated.replacen(
            "| Native workspace `fs-*` crates | 2 |",
            "| Native workspace `fs-*` crates | 9 |",
            1,
        );
        let violations = check_docs_with_facts(&stale, &facts).violations;
        assert_eq!(
            violations.len(),
            1,
            "one seeded stale count: {violations:?}"
        );
        assert!(violations[0].detail.contains("block is stale"));
    }

    #[test]
    fn tracked_doc_inventory_is_portable_to_source_snapshots_without_dot_git() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("xtask must live directly below the workspace root");
        let inventory = TrackedInventory::read(root).expect("live inventory must validate");
        assert!(!inventory.manifests.is_empty());
        assert_eq!(inventory.manifests.len(), inventory.contracts.len());
        assert!(!inventory.integration_tests.is_empty());

        let (facts, git_index_verified) =
            DocFacts::derive(root).expect("documentation facts must derive from the registry");
        assert_eq!(facts.crate_directories, inventory.manifests.len());
        assert_eq!(facts.contracts, inventory.contracts.len());
        assert_eq!(
            facts.tracked_integration_tests,
            inventory.integration_tests.len()
        );
        if root.join(".git").is_dir() {
            assert!(
                git_index_verified,
                "a real worktree must verify the portable registry against Git"
            );
        }
    }

    /// Build a minimal docs pair that satisfies the claim-integrity lint, so
    /// each negative case below differs from green by exactly one mutation.
    fn claim_integrity_fixture(base: &Path) {
        let mut definition = String::new();
        for section in CLAIM_INTEGRITY_REQUIRED_SECTIONS {
            definition.push_str(section);
            definition.push_str("\n\nbody\n\n");
        }
        for label in CLAIM_INTEGRITY_SEVERITY_LABELS {
            writeln!(definition, "- `{label}`").ok();
        }
        let mut conventions = format!("{CLAIM_INTEGRITY_CONVENTIONS_SECTION}\n\n");
        writeln!(conventions, "label `{CLAIM_INTEGRITY_LABEL}`").ok();
        for label in CLAIM_INTEGRITY_SEVERITY_LABELS {
            writeln!(conventions, "- `{label}`").ok();
        }
        let write = |rel: &str, text: &str| {
            let path = base.join(rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        };
        write(CLAIM_INTEGRITY_DOC, &definition);
        write(CLAIM_INTEGRITY_CONVENTIONS, &conventions);
    }

    #[test]
    fn claim_integrity_lint_accepts_a_complete_definition_and_taxonomy() {
        let base = std::env::temp_dir().join(format!("fsim-ci-ok-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        claim_integrity_fixture(&base);
        let violations = check_claim_integrity_docs(&base);
        assert!(violations.is_empty(), "expected clean: {violations:?}");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn claim_integrity_lint_fails_closed_on_each_single_mutation() {
        let base = std::env::temp_dir().join(format!("fsim-ci-mut-{}", std::process::id()));

        // A missing definition is one violation, not a silent pass: the gate
        // must never count an inventory whose class it cannot define.
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("docs")).unwrap();
        std::fs::write(base.join(CLAIM_INTEGRITY_CONVENTIONS), "irrelevant").unwrap();
        let missing = check_claim_integrity_docs(&base);
        assert_eq!(missing.len(), 1, "{missing:?}");
        assert!(missing[0].detail.contains("is missing"));

        // Dropping any one required section is caught by name.
        for dropped in CLAIM_INTEGRITY_REQUIRED_SECTIONS {
            let _ = std::fs::remove_dir_all(&base);
            claim_integrity_fixture(&base);
            let text = std::fs::read_to_string(base.join(CLAIM_INTEGRITY_DOC)).unwrap();
            std::fs::write(
                base.join(CLAIM_INTEGRITY_DOC),
                text.replace(dropped, "## Removed"),
            )
            .unwrap();
            let violations = check_claim_integrity_docs(&base);
            assert!(
                violations.iter().any(|v| v.detail.contains(dropped)),
                "dropping {dropped:?} must be caught: {violations:?}"
            );
        }

        // Dropping any one canonical severity label is caught in both files,
        // because doc and taxonomy must agree on the set the gate queries.
        for label in CLAIM_INTEGRITY_SEVERITY_LABELS {
            let _ = std::fs::remove_dir_all(&base);
            claim_integrity_fixture(&base);
            for file in [CLAIM_INTEGRITY_DOC, CLAIM_INTEGRITY_CONVENTIONS] {
                let text = std::fs::read_to_string(base.join(file)).unwrap();
                std::fs::write(base.join(file), text.replace(label, "severity:unknown")).unwrap();
            }
            let violations = check_claim_integrity_docs(&base);
            assert!(
                violations
                    .iter()
                    .filter(|v| v.detail.contains(label))
                    .count()
                    >= 2,
                "dropping {label:?} must be caught in both files: {violations:?}"
            );
        }

        // The CONVENTIONS taxonomy section must stay discoverable.
        let _ = std::fs::remove_dir_all(&base);
        claim_integrity_fixture(&base);
        let text = std::fs::read_to_string(base.join(CLAIM_INTEGRITY_CONVENTIONS)).unwrap();
        std::fs::write(
            base.join(CLAIM_INTEGRITY_CONVENTIONS),
            text.replace(CLAIM_INTEGRITY_CONVENTIONS_SECTION, "## Something else"),
        )
        .unwrap();
        let violations = check_claim_integrity_docs(&base);
        assert!(
            violations
                .iter()
                .any(|v| v.detail.contains(CLAIM_INTEGRITY_CONVENTIONS_SECTION)),
            "{violations:?}"
        );

        // Citing an enforcement script that does not exist is itself an
        // overstated claim.
        let _ = std::fs::remove_dir_all(&base);
        claim_integrity_fixture(&base);
        let text = std::fs::read_to_string(base.join(CLAIM_INTEGRITY_DOC)).unwrap();
        std::fs::write(
            base.join(CLAIM_INTEGRITY_DOC),
            format!("{text}\nrun {CLAIM_INTEGRITY_INVENTORY_SCRIPT} for the report\n"),
        )
        .unwrap();
        let violations = check_claim_integrity_docs(&base);
        assert!(
            violations
                .iter()
                .any(|v| v.detail.contains(CLAIM_INTEGRITY_INVENTORY_SCRIPT)),
            "{violations:?}"
        );
        std::fs::create_dir_all(base.join("scripts/ci")).unwrap();
        std::fs::write(base.join(CLAIM_INTEGRITY_INVENTORY_SCRIPT), "#!/bin/sh\n").unwrap();
        assert!(
            check_claim_integrity_docs(&base).is_empty(),
            "materializing the cited script must clear the violation"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn claims_check_end_to_end_on_fixture_tree() {
        let base = std::env::temp_dir().join(format!("fsim-claims-test-{}", std::process::id()));
        let mk = |rel: &str, content: &str| {
            let p = base.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, content).unwrap();
        };
        mk(
            "Cargo.toml",
            "[workspace]\nmembers = [\n    \"crates/fs-real\",\n]\n",
        );
        mk(
            "crates/fs-real/src/lib.rs",
            "pub const G: u64 = 0x1111_2222_3333_4444;\n",
        );
        mk(
            "crates/fs-real/Cargo.toml",
            "[package]\nname = \"fs-real\"\n[package.metadata.frankensim]\nlayer = \"L0\"\n",
        );
        mk(
            "crates/fs-real/tests/battery.rs",
            "fn real_golden_hash() {}\n",
        );
        let facts = DocFacts {
            native_workspace_crates: 1,
            standalone_crates: Vec::new(),
            crate_directories: 1,
            contracts: 0,
            tracked_integration_tests: 1,
            layers: BTreeMap::from([
                ("UTIL", 0),
                ("L0", 1),
                ("L1", 0),
                ("L2", 0),
                ("L3", 0),
                ("L4", 0),
                ("L5", 0),
                ("L6", 0),
            ]),
        };
        let doc_facts = facts.render();
        // Seeded drift: stale hash, missing crate, missing sentinel fn.
        mk(
            "README.md",
            &format!(
                "{doc_facts}\n\nGood: `fs-real` golden `0x1111_2222_3333_4444` via `real_golden_hash`.\n\
                 Stale hash 0xaaaa_bbbb_cccc_dddd.\n\
                 Gone crate `fs-vanished`.\n\
                 Gone sentinel `ghost_golden_hash`.\n"
            ),
        );
        // Rule 5's docs are present and complete so this case still isolates
        // the three seeded README drifts; the claim-integrity lint has its own
        // mutation tests above.
        claim_integrity_fixture(&base);
        let readme = std::fs::read_to_string(base.join("README.md")).unwrap();
        let docs = check_docs_with_facts(&readme, &facts);
        let v = check_claims_from_readme(&base, &readme, docs.violations);
        assert_eq!(v.len(), 3, "exactly the three seeded drifts: {v:?}");
        assert!(v.iter().any(|x| x.detail.contains("aaaabbbbccccdddd")));
        assert!(v.iter().any(|x| x.detail.contains("fs-vanished")));
        assert!(v.iter().any(|x| x.detail.contains("ghost_golden_hash")));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn authoring_guides_detect_registry_drift_and_pass_on_repo() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("xtask sits directly under repo root");
        let readme = std::fs::read_to_string(root.join("README.md")).unwrap();
        let (violations, decisions) = check_authoring_guides(root, &readme);
        assert!(
            violations.is_empty(),
            "repo authoring guides must pass check_authoring_guides: {violations:?}"
        );
        assert!(
            decisions.iter().any(|d| d.crate_name == "docs/ASSEMBLY_REFERENCE.md"),
            "expected verified decision for docs/ASSEMBLY_REFERENCE.md"
        );

        // Mutating the generated block (removing a registered row) must fail check_authoring_guides.
        let base = std::env::temp_dir().join(format!(
            "fs-xtask-authoring-guides-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let copy_rel = |rel: &str| {
            let dst = base.join(rel);
            if let Some(p) = dst.parent() {
                std::fs::create_dir_all(p).unwrap();
            }
            std::fs::copy(root.join(rel), &dst).unwrap();
        };
        for rel in [
            "README.md",
            "AGENTS.md",
            "docs/ASSEMBLY_REFERENCE.md",
            "docs/WRITING_A_COMPONENT.md",
            "docs/EMERGENCE_CHECKLIST.md",
            "scripts/e2e/assemblies.sh",
            "crates/fs-system/src/lowering/builtins.rs",
            "crates/fs-system/src/lowering/owners.rs",
        ] {
            copy_rel(rel);
        }
        for entry in std::fs::read_dir(root.join("crates/fs-system/src/lowering/owners")).unwrap() {
            let entry = entry.unwrap();
            if entry.path().extension().is_some_and(|e| e == "rs") {
                let rel = format!(
                    "crates/fs-system/src/lowering/owners/{}",
                    entry.file_name().to_string_lossy()
                );
                copy_rel(&rel);
            }
        }
        for entry in std::fs::read_dir(root.join("examples/assemblies")).unwrap() {
            let entry = entry.unwrap();
            if entry.path().extension().is_some_and(|e| e == "fsim") {
                let rel = format!(
                    "examples/assemblies/{}",
                    entry.file_name().to_string_lossy()
                );
                copy_rel(&rel);
            }
        }
        let ref_path = base.join("docs/ASSEMBLY_REFERENCE.md");
        let original = std::fs::read_to_string(&ref_path).unwrap();
        let drifted: String = original
            .lines()
            .filter(|line| !line.starts_with("| `gear_mesh:involute-gear-mesh`"))
            .map(|line| format!("{line}\n"))
            .collect();
        assert_ne!(original, drifted);
        std::fs::write(&ref_path, drifted).unwrap();
        let (drifted_violations, _) = check_authoring_guides(&base, &readme);
        assert!(
            drifted_violations
                .iter()
                .any(|v| v.crate_name == "docs/ASSEMBLY_REFERENCE.md" && v.detail.contains("gear_mesh")),
            "removing a registry table row must fail check_authoring_guides: {drifted_violations:?}"
        );
        let _ = std::fs::remove_dir_all(&base);
    }
}

/// Bead `frankensim-rc-1109-root-3gc12.11.13`: verify that the three authoring
/// guides exist, are linked from both `README.md` and `AGENTS.md`, cite valid
/// gallery examples, and that the generated `LoweringRegistry` tables in
/// `docs/ASSEMBLY_REFERENCE.md` stay in lockstep with `crates/fs-system/src/lowering*`.
fn check_authoring_guides(root: &Path, readme: &str) -> (Vec<Violation>, Vec<PolicyNote>) {
    const GUIDES: [&str; 3] = [
        "docs/ASSEMBLY_REFERENCE.md",
        "docs/WRITING_A_COMPONENT.md",
        "docs/EMERGENCE_CHECKLIST.md",
    ];
    const BEGIN: &str = "<!-- BEGIN GENERATED: lowering-registry -->";
    const END: &str = "<!-- END GENERATED: lowering-registry -->";
    const REGEN_HINT: &str = "regenerate with `FRANKENSIM_UPDATE_ASSEMBLY_REFERENCE=1 cargo ltest --offline -p fs-system --lib --features slices,plate-slices,conduction-slices,cht-slices,nuclear-slices,aero-slices,machine-slices,solid-slices assembly_reference_generated_tables_match_live_registry`";

    let mut violations = Vec::new();
    let mut decisions = Vec::new();

    for guide in GUIDES {
        let path = root.join(guide);
        match std::fs::read_to_string(&path) {
            Ok(text) if !text.trim().is_empty() => {}
            Ok(_) => violations.push(Violation {
                check: DOC_FACTS_CHECK,
                crate_name: guide.to_string(),
                detail: format!("{guide} is empty"),
            }),
            Err(err) => violations.push(Violation {
                check: DOC_FACTS_CHECK,
                crate_name: guide.to_string(),
                detail: format!("missing required authoring guide {guide}: {err}"),
            }),
        }
        if !readme.contains(guide) {
            violations.push(Violation {
                check: DOC_FACTS_CHECK,
                crate_name: "README.md".to_string(),
                detail: format!("README.md must link to {guide}"),
            });
        }
    }

    match std::fs::read_to_string(root.join("AGENTS.md")) {
        Ok(agents) => {
            for guide in GUIDES {
                if !agents.contains(guide) {
                    violations.push(Violation {
                        check: DOC_FACTS_CHECK,
                        crate_name: "AGENTS.md".to_string(),
                        detail: format!("AGENTS.md must link to {guide}"),
                    });
                }
            }
        }
        Err(err) => violations.push(Violation {
            check: DOC_FACTS_CHECK,
            crate_name: "AGENTS.md".to_string(),
            detail: format!("cannot read AGENTS.md: {err}"),
        }),
    }

    let ref_rel = "docs/ASSEMBLY_REFERENCE.md";
    let Ok(ref_doc) = std::fs::read_to_string(root.join(ref_rel)) else {
        return (violations, decisions);
    };
    let Some(begin_idx) = ref_doc.find(BEGIN) else {
        violations.push(Violation {
            check: DOC_FACTS_CHECK,
            crate_name: ref_rel.to_string(),
            detail: format!("missing `{BEGIN}` marker in {ref_rel}; {REGEN_HINT}"),
        });
        return (violations, decisions);
    };
    let after_begin = begin_idx + BEGIN.len();
    let Some(end_rel) = ref_doc[after_begin..].find(END) else {
        violations.push(Violation {
            check: DOC_FACTS_CHECK,
            crate_name: ref_rel.to_string(),
            detail: format!("missing `{END}` marker in {ref_rel}; {REGEN_HINT}"),
        });
        return (violations, decisions);
    };
    let generated_block = &ref_doc[after_begin..after_begin + end_rel];

    // Parse slot counts and Component paths from the generated tables.
    let mut doc_counts: BTreeMap<&'static str, usize> = BTreeMap::from([
        ("part", 0),
        ("interface", 0),
        ("joint", 0),
        ("gear_mesh", 0),
        ("group", 0),
        ("acoustic_family", 0),
        ("builtins", 0),
    ]);
    let mut doc_components: BTreeSet<String> = BTreeSet::new();
    for line in generated_block.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with("| `") {
            continue;
        }
        for (prefix, bucket) in [
            ("| `part:", "part"),
            ("| `interface:", "interface"),
            ("| `joint:", "joint"),
            ("| `gear_mesh:", "gear_mesh"),
            ("| `group:", "group"),
            ("| `acoustic_family:", "acoustic_family"),
            ("| `builtins:kernel`", "builtins"),
        ] {
            if trimmed.starts_with(prefix) {
                *doc_counts.entry(bucket).or_insert(0) += 1;
                break;
            }
        }
        // Extract every backticked `fs_*::...` Component type path on this row.
        let mut rest = trimmed;
        while let Some(open) = rest.find('`') {
            rest = &rest[open + 1..];
            let Some(close) = rest.find('`') else { break };
            let token = &rest[..close];
            if token.starts_with("fs_") && token.contains("::") {
                doc_components.insert(token.to_string());
            }
            rest = &rest[close + 1..];
        }
    }

    // Scan live LoweringRegistry registrations in crates/fs-system/src/lowering.rs and owners/*.rs.
    let mut src_counts: BTreeMap<&'static str, usize> = BTreeMap::from([
        ("part", 0),
        ("interface", 0),
        ("joint", 0),
        ("gear_mesh", 0),
        ("group", 0),
        ("acoustic_family", 0),
        ("builtins", 1),
    ]);
    let mut src_components: BTreeSet<String> = BTreeSet::new();
    let mut registry_files = vec![
        root.join("crates/fs-system/src/lowering/builtins.rs"),
        root.join("crates/fs-system/src/lowering/owners.rs"),
    ];
    if let Ok(entries) = std::fs::read_dir(root.join("crates/fs-system/src/lowering/owners")) {
        let mut owner_files: Vec<_> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "rs"))
            .collect();
        owner_files.sort();
        registry_files.extend(owner_files);
    }

    for path in &registry_files {
        let Ok(src) = std::fs::read_to_string(path) else {
            violations.push(Violation {
                check: DOC_FACTS_CHECK,
                crate_name: ref_rel.to_string(),
                detail: format!("cannot read registry source {}", path.display()),
            });
            continue;
        };
        let is_builtins_rs = path.ends_with("lowering/builtins.rs");
        // For lowering/builtins.rs restrict scanning to `try_register_kernel_defaults` so helper
        // methods and unit tests do not pollute the registration inventory.
        let slice = if is_builtins_rs {
            let Some(start) = src.find("pub fn try_register_kernel_defaults") else {
                violations.push(Violation {
                    check: DOC_FACTS_CHECK,
                    crate_name: ref_rel.to_string(),
                    detail: "cannot locate `try_register_kernel_defaults` in lowering/builtins.rs".to_string(),
                });
                continue;
            };
            let after = &src[start..];
            let end = after
                .find("pub fn register_kernel_defaults")
                .unwrap_or(after.len());
            &after[..end]
        } else {
            src.as_str()
        };

        for (needle, bucket) in [
            ("registry.register_part_verified(", "part"),
            ("registry.register_interface_verified(", "interface"),
            ("registry.register_joint_verified(", "joint"),
            ("registry.register_gear_mesh_verified(", "gear_mesh"),
            ("registry.register_group_verified(", "group"),
            ("registry.register_acoustic_family_verified(", "acoustic_family"),
        ] {
            let matches = slice.matches(needle).count();
            *src_counts.entry(bucket).or_insert(0) += matches;
        }
        // `owners/gas.rs` registers two part keys (`{Fluid}` and `{Fluid, Thermal}`) inside one
        // two-element `for` loop calling `registry.register_part_verified(`.
        if path.ends_with("owners/gas.rs")
            && slice.contains("[(vec![f], true), (vec![f, PhysicsDomain::Thermal], false)]")
        {
            *src_counts.entry("part").or_insert(0) += 1;
        }

        // Collect every quoted `"fs_...::..."` Component type path in registration code.
        let mut cursor = slice;
        while let Some(pos) = cursor.find("\"fs_") {
            let after_quote = &cursor[pos + 1..];
            let Some(end_q) = after_quote.find('"') else {
                break;
            };
            let candidate = &after_quote[..end_q];
            if candidate.contains("::")
                && candidate
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':')
            {
                src_components.insert(candidate.to_string());
            }
            cursor = &after_quote[end_q + 1..];
        }
    }

    for (bucket, expected) in &src_counts {
        let actual = doc_counts.get(bucket).copied().unwrap_or(0);
        if actual != *expected {
            violations.push(Violation {
                check: DOC_FACTS_CHECK,
                crate_name: ref_rel.to_string(),
                detail: format!(
                    "generated `{bucket}` registry table has {actual} row(s) but LoweringRegistry registers {expected}; {REGEN_HINT}"
                ),
            });
        }
    }
    for comp in &src_components {
        if !doc_components.contains(comp) {
            violations.push(Violation {
                check: DOC_FACTS_CHECK,
                crate_name: ref_rel.to_string(),
                detail: format!(
                    "registered Component `{comp}` is missing from {ref_rel}; {REGEN_HINT}"
                ),
            });
        }
    }
    for comp in &doc_components {
        if !src_components.contains(comp) {
            violations.push(Violation {
                check: DOC_FACTS_CHECK,
                crate_name: ref_rel.to_string(),
                detail: format!(
                    "stale Component `{comp}` in {ref_rel} is no longer registered in LoweringRegistry; {REGEN_HINT}"
                ),
            });
        }
    }

    // Verify every `examples/assemblies/*.fsim` example linked in docs/ASSEMBLY_REFERENCE.md
    // exists on disk and is exercised by scripts/e2e/assemblies.sh.
    let gallery_script = std::fs::read_to_string(root.join("scripts/e2e/assemblies.sh"))
        .unwrap_or_default();
    let mut scan = ref_doc.as_str();
    let mut checked_examples = BTreeSet::new();
    while let Some(pos) = scan.find("examples/assemblies/") {
        let tail = &scan[pos..];
        let end = tail
            .find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '/' | '_' | '-' | '.')))
            .unwrap_or(tail.len());
        let rel = &tail[..end];
        if rel.ends_with(".fsim") && checked_examples.insert(rel.to_string()) {
            if !root.join(rel).is_file() {
                violations.push(Violation {
                    check: DOC_FACTS_CHECK,
                    crate_name: ref_rel.to_string(),
                    detail: format!("referenced gallery example `{rel}` does not exist"),
                });
            }
            let file_name = rel.rsplit('/').next().unwrap_or(rel);
            if !gallery_script.contains(file_name) {
                violations.push(Violation {
                    check: DOC_FACTS_CHECK,
                    crate_name: ref_rel.to_string(),
                    detail: format!(
                        "referenced gallery example `{rel}` is not exercised by scripts/e2e/assemblies.sh"
                    ),
                });
            }
        }
        scan = &tail[end..];
    }

    if violations.is_empty() {
        decisions.push(doc_note(
            ref_rel,
            format!(
                "generated LoweringRegistry tables match live sources (parts={}, interfaces={}, joints={}, gear_meshes={}, groups={}, acoustic_families={}, components={}, gallery_examples={})",
                doc_counts["part"],
                doc_counts["interface"],
                doc_counts["joint"],
                doc_counts["gear_mesh"],
                doc_counts["group"],
                doc_counts["acoustic_family"],
                doc_components.len(),
                checked_examples.len(),
            ),
        ));
    }

    (violations, decisions)
}
