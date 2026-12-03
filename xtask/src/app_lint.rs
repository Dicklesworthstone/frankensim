//! App crate dependency, state-update arithmetic, and README origin-table lint
//! (bead `frankensim-rc-1109-root-3gc12.13.5`).
//!
//! Enforces Operating Rule 2 mechanically without building an AST analyzer:
//! 1. Crates under `apps/*/engine-*` and `crates/fs-*-wasm` may depend only on
//!    the generic runtime binding (`fs-runtime`), description types (`fs-fsim`,
//!    `fs-scenario`, `fs-qty`, `fs-matdb`, `fs-blake3`), and browser/WASM host
//!    plumbing (`wasm-bindgen`, `js-sys`, `web-sys`, `asupersync`, `serde`,
//!    `serde_json`), and must actually depend on `fs-runtime`.
//! 2. Non-test Rust source in those crates may not embed time-stepping
//!    state-update arithmetic (a hidden integrator).
//! 3. Any legacy exception must be listed in `app-lint-allowlist.json` with a
//!    real bead id present in `.beads/issues.jsonl` and an explicit origin class
//!    (`core solve`, `in-app model`, or `scripted`). Stale allowlist entries are
//!    refused once a crate is clean or removed.
//! 4. Each `apps/*/README.md` (and every `apps/*` directory containing an
//!    `engine-*` crate) must carry a Markdown subsystem origin table using the
//!    three origin classes; [`render_origin_table`] generates one from the
//!    allowlist and an optional lowering receipt JSON.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use crate::Violation;

pub(crate) const CHECK: &str = "app-lint";
const ALLOWLIST_PATH: &str = "app-lint-allowlist.json";
const BEADS_PATH: &str = ".beads/issues.jsonl";
const RUNTIME_BINDING: &str = "fs-runtime";
const ALLOWED_DEPS: &[&str] = &[
    RUNTIME_BINDING,
    "fs-fsim",
    "fs-scenario",
    "fs-qty",
    "fs-matdb",
    "fs-blake3",
    "wasm-bindgen",
    "js-sys",
    "web-sys",
    "asupersync",
    "serde",
    "serde_json",
];
const VALID_ORIGINS: &[&str] = &["core solve", "in-app model", "scripted"];
const INTEGRATOR_FNS: &[&str] = &[
    "euler_step",
    "semi_implicit_euler",
    "rk4_step",
    "verlet_step",
    "leapfrog_step",
    "midpoint_step",
    "integrate_step",
];
const DT_TOKENS: &[&str] = &["dt", "dt_s", "step_dt", "h_step"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AllowlistEntry {
    pub(crate) crate_path: String,
    pub(crate) app: String,
    pub(crate) bead: String,
    pub(crate) origin: String,
    pub(crate) reason: String,
}

fn json_str_field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\":");
    let rest = line[line.find(&needle)? + needle.len()..].trim_start();
    let rest = rest.strip_prefix('"')?;
    let end = rest.find('"')?;
    Some(&rest[..end])
}

fn parse_allowlist(text: &str) -> Result<Vec<AllowlistEntry>, String> {
    if !text.contains("\"schema\": \"frankensim-app-lint-allowlist-v1\"") {
        return Err("missing schema frankensim-app-lint-allowlist-v1".to_string());
    }
    let mut entries = Vec::new();
    let mut in_entries = false;
    for (idx, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.starts_with("\"entries\"") {
            in_entries = true;
            continue;
        }
        if in_entries && line.starts_with(']') {
            in_entries = false;
            continue;
        }
        if !in_entries || !line.starts_with('{') {
            continue;
        }
        let (Some(crate_path), Some(app), Some(bead), Some(origin), Some(reason)) = (
            json_str_field(line, "crate_path"),
            json_str_field(line, "app"),
            json_str_field(line, "bead"),
            json_str_field(line, "origin"),
            json_str_field(line, "reason"),
        ) else {
            return Err(format!("malformed allowlist row at line {}", idx + 1));
        };
        entries.push(AllowlistEntry {
            crate_path: crate_path.to_string(),
            app: app.to_string(),
            bead: bead.to_string(),
            origin: origin.to_string(),
            reason: reason.to_string(),
        });
    }
    Ok(entries)
}

fn load_known_beads(root: &Path) -> Result<BTreeSet<String>, String> {
    let path = root.join(BEADS_PATH);
    let text = std::fs::read_to_string(&path)
        .map_err(|error| format!("cannot read {BEADS_PATH}: {error}"))?;
    let mut ids = BTreeSet::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with('{') {
            continue;
        }
        if let Some(id) = json_str_field(trimmed, "id") {
            ids.insert(id.to_string());
        }
    }
    Ok(ids)
}

/// Extract dependency keys from `[dependencies]` and `[target.*.dependencies]`.
fn parse_crate_deps(toml_text: &str) -> Vec<String> {
    let mut deps = Vec::new();
    let mut in_deps = false;
    for raw in toml_text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') {
            if let Some(sub) = line
                .strip_prefix("[dependencies.")
                .and_then(|s| s.strip_suffix(']'))
            {
                let dep = sub.trim().trim_matches('"');
                if !dep.is_empty() {
                    deps.push(dep.to_string());
                }
                in_deps = false;
                continue;
            }
            if let Some(after) = line.strip_prefix("[target.")
                && let Some((_, dep_part)) = after.split_once(".dependencies.")
                && let Some(sub) = dep_part.strip_suffix(']')
            {
                let dep = sub.trim().trim_matches('"');
                if !dep.is_empty() {
                    deps.push(dep.to_string());
                }
                in_deps = false;
                continue;
            }
            in_deps = line == "[dependencies]"
                || (line.starts_with("[target.") && line.ends_with(".dependencies]"));
            continue;
        }
        if in_deps && let Some((lhs, _)) = line.split_once('=') {
            let dep = lhs.trim().trim_matches('"');
            if !dep.is_empty() {
                deps.push(dep.to_string());
            }
        }
    }
    deps
}

fn has_ident(text: &str, ident: &str) -> bool {
    let bytes = text.as_bytes();
    let mut start = 0;
    while let Some(pos) = text[start..].find(ident) {
        let abs = start + pos;
        let end = abs + ident.len();
        let left_ok =
            abs == 0 || !(bytes[abs - 1].is_ascii_alphanumeric() || bytes[abs - 1] == b'_');
        let right_ok =
            end == bytes.len() || !(bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_');
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

/// Line-based scan of non-test Rust source for explicit state-update arithmetic
/// or named time-integration functions.
pub(crate) fn scan_state_update_lines(source: &str) -> Vec<(usize, String)> {
    let mut hits = Vec::new();
    let mut lines = source.lines().enumerate().peekable();
    let mut awaiting_test_mod_body = false;
    let mut test_brace_depth: usize = 0;
    while let Some((idx, raw)) = lines.next() {
        let trimmed = raw.trim();
        let code = trimmed.split("//").next().unwrap_or("").trim();
        if awaiting_test_mod_body {
            if code.ends_with(';') && !code.contains('{') {
                // Out-of-line `#[cfg(test)] mod tests;` — skip declaration only.
                awaiting_test_mod_body = false;
                continue;
            }
            let opens = code.chars().filter(|&c| c == '{').count();
            let closes = code.chars().filter(|&c| c == '}').count();
            if opens > 0 {
                awaiting_test_mod_body = false;
                test_brace_depth = opens.saturating_sub(closes);
                continue;
            }
            if code.is_empty()
                || code.starts_with('#')
                || code.starts_with("mod ")
                || code.starts_with("pub mod ")
                || code.starts_with("pub(")
            {
                continue;
            }
            // Attribute was not followed by a `mod` block; resume scanning this line.
            awaiting_test_mod_body = false;
        }
        if test_brace_depth > 0 {
            let opens = code.chars().filter(|&c| c == '{').count();
            let closes = code.chars().filter(|&c| c == '}').count();
            test_brace_depth = test_brace_depth.saturating_add(opens).saturating_sub(closes);
            continue;
        }
        if code == "#[cfg(test)]"
            && lines.peek().is_some_and(|(_, next)| {
                let n = next.trim_start();
                n.starts_with("mod ")
                    || n.starts_with("pub mod ")
                    || n.starts_with("pub(")
                    || n.starts_with('#')
            })
        {
            awaiting_test_mod_body = true;
            continue;
        }
        if code.is_empty() {
            continue;
        }
        if INTEGRATOR_FNS
            .iter()
            .any(|name| code.contains(&format!("fn {name}")))
        {
            hits.push((idx + 1, code.to_string()));
            continue;
        }
        let has_dt = DT_TOKENS.iter().any(|tok| has_ident(code, tok));
        if !has_dt {
            continue;
        }
        let compound_update = (code.contains("+=") || code.contains("-=")) && code.contains('*');
        let explicit_update = (code.contains(" + ") || code.contains(" - "))
            && DT_TOKENS.iter().any(|tok| {
                code.contains(&format!("{tok} *")) || code.contains(&format!("* {tok}"))
            });
        if compound_update || explicit_update {
            hits.push((idx + 1, code.to_string()));
        }
    }
    hits
}

fn scan_crate_src_for_integrators(crate_dir: &Path) -> Result<Vec<(String, usize)>, String> {
    let src_dir = crate_dir.join("src");
    if !src_dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut found = Vec::new();
    let mut stack = vec![src_dir];
    while let Some(dir) = stack.pop() {
        let entries = std::fs::read_dir(&dir)
            .map_err(|error| format!("cannot read {}: {error}", dir.display()))?;
        let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        paths.sort();
        for path in paths {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if path.is_dir() {
                if name != "tests" {
                    stack.push(path);
                }
            } else if path.extension().is_some_and(|ext| ext == "rs")
                && name != "tests.rs"
                && !name.ends_with("_tests.rs")
            {
                let text = std::fs::read_to_string(&path)
                    .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
                for (line_no, _) in scan_state_update_lines(&text) {
                    let rel = path
                        .strip_prefix(crate_dir)
                        .unwrap_or(&path)
                        .to_string_lossy()
                        .replace('\\', "/");
                    found.push((rel, line_no));
                }
            }
        }
    }
    Ok(found)
}

fn discover_app_crates(root: &Path) -> Vec<String> {
    let mut crates = Vec::new();
    if let Ok(apps) = std::fs::read_dir(root.join("apps")) {
        for app_entry in apps.flatten() {
            let app_path = app_entry.path();
            if !app_path.is_dir() {
                continue;
            }
            let Ok(subs) = std::fs::read_dir(&app_path) else {
                continue;
            };
            for sub in subs.flatten() {
                let sub_path = sub.path();
                let name = sub.file_name().to_string_lossy().to_string();
                if sub_path.is_dir()
                    && name.starts_with("engine-")
                    && sub_path.join("Cargo.toml").is_file()
                    && let Ok(rel) = sub_path.strip_prefix(root)
                {
                    crates.push(rel.to_string_lossy().replace('\\', "/"));
                }
            }
        }
    }
    if let Ok(entries) = std::fs::read_dir(root.join("crates")) {
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            if path.is_dir()
                && name.starts_with("fs-")
                && name.ends_with("-wasm")
                && path.join("Cargo.toml").is_file()
                && let Ok(rel) = path.strip_prefix(root)
            {
                crates.push(rel.to_string_lossy().replace('\\', "/"));
            }
        }
    }
    crates.sort();
    crates
}

fn has_origin_table(readme_text: &str) -> bool {
    let mut saw_header = false;
    for line in readme_text.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with('|') {
            saw_header = false;
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        if lower.contains("| origin |") {
            saw_header = true;
            continue;
        }
        if saw_header && VALID_ORIGINS.iter().any(|origin| lower.contains(origin)) {
            return true;
        }
    }
    false
}

/// Generate a Markdown subsystem origin table for `app_rel_path` from the
/// allowlist entries and an optional `frankensim explain --json` receipt.
pub(crate) fn render_origin_table(
    entries: &[AllowlistEntry],
    app_rel_path: &str,
    lowering_receipt_json: Option<&str>,
) -> String {
    let mut out = String::from(
        "| Subsystem | Origin | Source | Bead / Receipt |\n| --- | --- | --- | --- |\n",
    );
    if let Some(json) = lowering_receipt_json {
        let mut seen = BTreeSet::new();
        for key in ["part_name", "interface_name"] {
            let needle = format!("\"{key}\":");
            let mut cursor = 0;
            while let Some(pos) = json[cursor..].find(&needle) {
                let start = cursor + pos + needle.len();
                let rest = json[start..].trim_start();
                if let Some(quoted) = rest.strip_prefix('"')
                    && let Some(end) = quoted.find('"')
                {
                    let name = &quoted[..end];
                    if seen.insert((key, name.to_string())) {
                        let kind = if key == "part_name" {
                            "part"
                        } else {
                            "interface"
                        };
                        let _ = writeln!(
                            out,
                            "| {name} ({kind}) | core solve | lowering receipt | fs-system |"
                        );
                    }
                    let quoted_start = json.len() - quoted.len();
                    cursor = quoted_start + end + 1;
                } else {
                    cursor = start;
                }
            }
        }
    }
    for entry in entries.iter().filter(|e| e.app == app_rel_path) {
        let _ = writeln!(
            out,
            "| {} | {} | {} | `{}` |",
            entry.crate_path, entry.origin, entry.reason, entry.bead
        );
    }
    out
}

/// CLI helper for `cargo run -p xtask -- render-app-origins <app-dir> [--receipt <file>]`.
pub(crate) fn render_command(root: &Path, args: &[String]) -> Result<String, String> {
    let app = args.first().ok_or_else(|| {
        "usage: render-app-origins <apps/name> [--receipt <explain.json>]".to_string()
    })?;
    let receipt_path = args
        .windows(2)
        .find(|w| w[0] == "--receipt")
        .map(|w| PathBuf::from(&w[1]));
    let receipt_text = match receipt_path {
        Some(p) => Some(
            std::fs::read_to_string(&p)
                .map_err(|e| format!("cannot read receipt {}: {e}", p.display()))?,
        ),
        None => None,
    };
    let text = std::fs::read_to_string(root.join(ALLOWLIST_PATH))
        .map_err(|e| format!("cannot read {ALLOWLIST_PATH}: {e}"))?;
    let entries = parse_allowlist(&text)?;
    Ok(render_origin_table(&entries, app, receipt_text.as_deref()))
}

fn bail(who: &str, detail: String) -> Violation {
    Violation {
        check: CHECK,
        crate_name: who.to_string(),
        detail,
    }
}

fn check_one_crate(root: &Path, rel: &str, allowlisted: bool, violations: &mut Vec<Violation>) {
    let dir = root.join(rel);
    let toml_text = match std::fs::read_to_string(dir.join("Cargo.toml")) {
        Ok(text) => text,
        Err(error) => {
            violations.push(bail(rel, format!("cannot read Cargo.toml: {error}")));
            return;
        }
    };
    let deps = parse_crate_deps(&toml_text);
    let bad_deps: Vec<String> = deps
        .iter()
        .filter(|dep| !ALLOWED_DEPS.contains(&dep.as_str()))
        .cloned()
        .collect();
    let has_runtime = deps.iter().any(|dep| dep == RUNTIME_BINDING);
    let integrator_hits = match scan_crate_src_for_integrators(&dir) {
        Ok(hits) => hits,
        Err(error) => {
            violations.push(bail(rel, error));
            return;
        }
    };
    let needs_allowlist = !bad_deps.is_empty() || !has_runtime || !integrator_hits.is_empty();
    match (needs_allowlist, allowlisted) {
        (true, true) | (false, false) => {}
        (false, true) => violations.push(bail(
            rel,
            format!(
                "crate is clean (depends only on runtime binding/description types with no \
                 hidden state-update arithmetic); remove its stale entry from {ALLOWLIST_PATH}"
            ),
        )),
        (true, false) => {
            if !bad_deps.is_empty() {
                violations.push(bail(
                    rel,
                    format!(
                        "disallowed dependencies [{}]; app/wasm crates may depend only on \
                         fs-runtime and description types unless allowlisted with a bead in \
                         {ALLOWLIST_PATH}",
                        bad_deps.join(", ")
                    ),
                ));
            }
            if !has_runtime {
                violations.push(bail(
                    rel,
                    format!(
                        "missing `{RUNTIME_BINDING}` dependency; app/wasm crates must bind \
                         the generic runtime or carry a tracked migration bead in {ALLOWLIST_PATH}"
                    ),
                ));
            }
            if !integrator_hits.is_empty() {
                let sample: Vec<String> = integrator_hits
                    .iter()
                    .take(3)
                    .map(|(file, line)| format!("{file}:{line}"))
                    .collect();
                violations.push(bail(
                    rel,
                    format!(
                        "hidden state-update / integrator arithmetic at [{}]; move stepping \
                         into fs-system or list a migration bead in {ALLOWLIST_PATH}",
                        sample.join(", ")
                    ),
                ));
            }
        }
    }
}

fn check_app_readmes(root: &Path, discovered: &[String], violations: &mut Vec<Violation>) {
    let Ok(apps) = std::fs::read_dir(root.join("apps")) else {
        return;
    };
    let mut app_dirs: Vec<PathBuf> = apps
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    app_dirs.sort();
    for app_dir in app_dirs {
        let rel = app_dir
            .strip_prefix(root)
            .unwrap_or(&app_dir)
            .to_string_lossy()
            .replace('\\', "/");
        let has_engine = discovered
            .iter()
            .any(|c| c.starts_with(&format!("{rel}/engine-")));
        let readme = app_dir.join("README.md");
        if readme.is_file() {
            match std::fs::read_to_string(&readme) {
                Ok(text) if !has_origin_table(&text) => violations.push(bail(
                    &format!("{rel}/README.md"),
                    "missing subsystem origin table (core solve / in-app model / scripted); \
                     generate with `cargo run -p xtask -- render-app-origins`"
                        .to_string(),
                )),
                Ok(_) => {}
                Err(error) => violations.push(bail(
                    &format!("{rel}/README.md"),
                    format!("cannot read README.md: {error}"),
                )),
            }
        } else if has_engine {
            violations.push(bail(
                &rel,
                "app with an engine-* crate must ship a README.md carrying its origin table"
                    .to_string(),
            ));
        }
    }
}

pub(crate) fn check(root: &Path) -> Vec<Violation> {
    let mut violations = Vec::new();
    let allowlist_text = match std::fs::read_to_string(root.join(ALLOWLIST_PATH)) {
        Ok(text) => text,
        Err(error) => {
            return vec![bail(
                ALLOWLIST_PATH,
                format!("cannot read {ALLOWLIST_PATH}: {error}"),
            )];
        }
    };
    let entries = match parse_allowlist(&allowlist_text) {
        Ok(entries) => entries,
        Err(error) => return vec![bail(ALLOWLIST_PATH, error)],
    };
    let known_beads = match load_known_beads(root) {
        Ok(ids) => ids,
        Err(error) => return vec![bail(BEADS_PATH, error)],
    };
    let mut allow_map: BTreeMap<String, AllowlistEntry> = BTreeMap::new();
    for entry in entries {
        if entry.bead.is_empty() || !known_beads.contains(&entry.bead) {
            violations.push(bail(
                &entry.crate_path,
                format!(
                    "allowlist entry cites unknown or empty bead {:?} (not in {BEADS_PATH})",
                    entry.bead
                ),
            ));
        }
        if !VALID_ORIGINS.contains(&entry.origin.as_str()) {
            violations.push(bail(
                &entry.crate_path,
                format!(
                    "allowlist entry has invalid origin {:?}; expected one of {:?}",
                    entry.origin, VALID_ORIGINS
                ),
            ));
        }
        if !root.join(&entry.crate_path).join("Cargo.toml").is_file() {
            violations.push(bail(
                &entry.crate_path,
                "stale allowlist entry: crate Cargo.toml does not exist".to_string(),
            ));
        }
        if allow_map.insert(entry.crate_path.clone(), entry).is_some() {
            violations.push(bail(
                ALLOWLIST_PATH,
                "duplicate crate_path in app-lint allowlist".to_string(),
            ));
        }
    }
    let discovered = discover_app_crates(root);
    for rel in &discovered {
        check_one_crate(root, rel, allow_map.contains_key(rel), &mut violations);
    }
    check_app_readmes(root, &discovered, &mut violations);
    violations
}

#[cfg(test)]
mod tests {
    use super::{
        AllowlistEntry, check, has_origin_table, render_origin_table, scan_state_update_lines,
    };
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static FIXTURE_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_fixture(tag: &str) -> PathBuf {
        let id = FIXTURE_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "frankensim-app-lint-{tag}-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".beads")).unwrap();
        std::fs::create_dir_all(dir.join("apps")).unwrap();
        std::fs::create_dir_all(dir.join("crates")).unwrap();
        std::fs::write(
            dir.join(".beads/issues.jsonl"),
            "{\"id\":\"bead-1\",\"status\":\"open\"}\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("app-lint-allowlist.json"),
            "{\n  \"schema\": \"frankensim-app-lint-allowlist-v1\",\n  \"entries\": []\n}\n",
        )
        .unwrap();
        dir
    }

    fn write_clean_readme(app_dir: &std::path::Path) {
        std::fs::write(
            app_dir.join("README.md"),
            "# Demo\n\n| Subsystem | Origin | Where |\n| --- | --- | --- |\n| Plant | core solve | fs-runtime |\n",
        )
        .unwrap();
    }

    #[test]
    fn fixture_app_with_hidden_integrator_fails() {
        let root = temp_fixture("hidden-integrator");
        let app = root.join("apps/demo");
        let eng = app.join("engine-demo");
        std::fs::create_dir_all(eng.join("src")).unwrap();
        write_clean_readme(&app);
        std::fs::write(
            eng.join("Cargo.toml"),
            "[package]\nname = \"engine-demo\"\n\n[dependencies]\nfs-runtime = { path = \"../../../crates/fs-runtime\" }\n",
        )
        .unwrap();
        std::fs::write(
            eng.join("src/lib.rs"),
            "pub fn step(x: &mut f64, v: f64, dt: f64) {\n    *x += v * dt;\n}\n",
        )
        .unwrap();
        let v = check(&root);
        assert!(
            v.iter()
                .any(|item| item.detail.contains("hidden state-update")),
            "expected hidden integrator failure, got: {v:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn fixture_clean_runtime_binding_app_passes() {
        let root = temp_fixture("clean-runtime");
        let app = root.join("apps/clean");
        let eng = app.join("engine-clean");
        std::fs::create_dir_all(eng.join("src")).unwrap();
        write_clean_readme(&app);
        std::fs::write(
            eng.join("Cargo.toml"),
            "[package]\nname = \"engine-clean\"\n\n[dependencies]\nfs-runtime = { path = \"../../../crates/fs-runtime\" }\n",
        )
        .unwrap();
        std::fs::write(
            eng.join("src/lib.rs"),
            "pub fn step_binding(n: usize) -> usize { n }\n",
        )
        .unwrap();
        let v = check(&root);
        assert!(v.is_empty(), "expected 0 violations, got: {v:?}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn disallowed_dep_fails_until_allowlisted_with_real_bead() {
        let root = temp_fixture("allowlist-bead");
        let wasm = root.join("crates/fs-toy-wasm");
        std::fs::create_dir_all(wasm.join("src")).unwrap();
        std::fs::write(
            wasm.join("Cargo.toml"),
            "[package]\nname = \"fs-toy-wasm\"\n\n[dependencies.fs-mbd]\npath = \"../fs-mbd\"\n",
        )
        .unwrap();
        std::fs::write(wasm.join("src/lib.rs"), "pub fn init() {}\n").unwrap();
        assert!(
            check(&root)
                .iter()
                .any(|item| item.detail.contains("disallowed dependencies [fs-mbd]"))
        );

        // Unknown bead id fails closed.
        std::fs::write(
            root.join("app-lint-allowlist.json"),
            "{\n  \"schema\": \"frankensim-app-lint-allowlist-v1\",\n  \"entries\": [\n    {\"crate_path\": \"crates/fs-toy-wasm\", \"app\": \"\", \"bead\": \"missing-bead\", \"origin\": \"in-app model\", \"reason\": \"legacy\"}\n  ]\n}\n",
        )
        .unwrap();
        assert!(
            check(&root)
                .iter()
                .any(|item| item.detail.contains("unknown or empty bead"))
        );

        // Real bead id passes.
        std::fs::write(
            root.join("app-lint-allowlist.json"),
            "{\n  \"schema\": \"frankensim-app-lint-allowlist-v1\",\n  \"entries\": [\n    {\"crate_path\": \"crates/fs-toy-wasm\", \"app\": \"\", \"bead\": \"bead-1\", \"origin\": \"in-app model\", \"reason\": \"legacy\"}\n  ]\n}\n",
        )
        .unwrap();
        assert!(check(&root).is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn render_origin_table_combines_allowlist_and_lowering_receipt() {
        let entries = vec![AllowlistEntry {
            crate_path: "apps/demo/engine-demo".to_string(),
            app: "apps/demo".to_string(),
            bead: "bead-1".to_string(),
            origin: "in-app model".to_string(),
            reason: "legacy wrapper".to_string(),
        }];
        let receipt = "{\n  \"components\": [{\"part_name\": \"slab_hot\"}],\n  \"interfaces\": [{\"interface_name\": \"atkins_joint\"}]\n}";
        let table = render_origin_table(&entries, "apps/demo", Some(receipt));
        assert!(table.contains("| slab_hot (part) | core solve | lowering receipt | fs-system |"));
        assert!(
            table.contains(
                "| atkins_joint (interface) | core solve | lowering receipt | fs-system |"
            )
        );
        assert!(
            table.contains("| apps/demo/engine-demo | in-app model | legacy wrapper | `bead-1` |")
        );
    }

    #[test]
    fn readme_without_origin_table_fails() {
        let root = temp_fixture("no-origin-table");
        let app = root.join("apps/plain");
        std::fs::create_dir_all(&app).unwrap();
        std::fs::write(app.join("README.md"), "# Plain App\n\nNo table here.\n").unwrap();
        let v = check(&root);
        assert!(
            v.iter()
                .any(|item| item.detail.contains("missing subsystem origin table")),
            "expected missing origin table violation, got: {v:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn cfg_test_mod_does_not_mask_subsequent_production_integrators() {
        let out_of_line = r#"
#[cfg(test)]
mod tests;

pub fn step(x: &mut f64, v: f64, dt: f64) {
    *x += v * dt;
}
"#;
        let hits = scan_state_update_lines(out_of_line);
        assert_eq!(hits.len(), 1, "out-of-line mod tests; must not mask rest of file: {hits:?}");

        let inline_then_prod = r#"
#[cfg(test)]
mod tests {
    fn test_helper(x: &mut f64, v: f64, dt: f64) {
        *x += v * dt;
    }
}

pub fn euler_step(x: &mut f64, v: f64, dt: f64) {
    *x += v * dt;
}
"#;
        let hits = scan_state_update_lines(inline_then_prod);
        assert_eq!(
            hits.len(),
            2,
            "inline #[cfg(test)] block must skip its own body but resume after closing brace: {hits:?}"
        );
    }

    #[test]
    fn origin_table_must_contain_origin_class_in_same_table() {
        let split_tables = "# App\n\n| Name | Origin |\n| --- | --- |\n| Foo | unknown |\n\nSome prose.\n\n| Other | Notes |\n| --- | --- |\n| Bar | scripted |\n";
        assert!(!has_origin_table(split_tables));
    }
}
