//! FrankenSim repository policy checks (`cargo run -p xtask -- <command>`).
//!
//! Commands:
//! - `check-layers`   — enforce the L0..L6 layer dependency direction (plan §4, AGENTS.md).
//! - `check-deps`     — enforce the Franken-only runtime dependency policy (Decalogue P1).
//!                      Official out-of-process quarantined adapter binaries live OUTSIDE this
//!                      graph per ruling ADPT-2026-07 (fs-govern::adapter_policy); the ruling
//!                      legalizes a distribution channel, never a dependency edge.
//! - `check-contracts`— every workspace `fs-*` crate ships a CONTRACT.md with required sections;
//!   its index links exactly the `contracts/part-NN.md` files present, and no contract file is
//!   cut below 80% of its size at `--contract-base <rev>` (default `HEAD~1`) unless the text
//!   moved to another of the crate's contract files (bead rc-1109 .2.1, `contract_layout.rs`).
//! - `check-unsafe`   — unsafe code only in registered capsules (<300 lines, SAFETY.md).
//! - `check-powi`     — no build-mode-dependent `f64::powi` in deterministic paths (bead 4xnt).
//! - `check-libm`     — cross-ISA-claiming crates route transcendentals via fs_math::det (bead lyms).
//! - `check-color-admission` — no new positive Color literals outside admission authorities (bead 6pf9).
//! - `check-no-promotion` — numerical-only public APIs cannot mint validation authority (f85xj.8.2).
//! - `check-obs-events` — committed *.events.jsonl fixtures are schema-valid fs-obs lines (bead huq.16).
//! - `check-casual-print` — core libraries cannot create untyped stdout/stderr truth paths (bead i94v.7.3.3).
//! - `check-terminology` — enforce the repository's sole-branch vocabulary policy.
//! - `check-standalone-locks` — resolve every tracked nested Cargo.lock with locked metadata.
//! - `check-goldens`  — golden hashes declare upstream couplings; drift re-freezes deliberately (bead y4pt).
//! - `check-identities` — identity schemas classify fields and link mutation coverage (bead iu5l).
//! - `check-state-charters` — workspace solver-state charter collision check (bead sj31i.52.5.2.1).
//! - `check-manifest-fixture` — admit only declared new-domain Cargo edges and an acyclic same-layer order.
//! - `check-constellation-assessment` — keep the measured seven-sibling trust cone current.
//! - `check-constellation-drift` — classify each sibling against its pin; red only on wandered checkouts (bead es6pt).
//! - `check-oracle-determinism` — bit-level cross-environment bore-oracle matrix; flips and same-ISA texture drift are red (bead uf7cw).
//! - `check-source-manifest` — keep the structural trust-cone source inventory and SPDX rendering current.
//! - `check-critical-path` — bind maturity capabilities and integration seams to the live Beads graph.
//! - `check-moonshots` — enforce the `[M]` WIP cap, displacement rule, and path disjointness.
//! - `check-schemas`  — frozen public schema versions, migration obligations, and accretion control.
//! - `check-consolidation` — crates no supported workflow exercises must carry a recorded disposition.
//! - `check-program-metrics` — the program outcome-metrics dashboard is a checked deterministic artifact.
//! - `compatibility-report [--candidate <lock>]` — names which sibling is off-pin (or would move) and which compatibility surface must go green.
//! - `check-docs`     — README facts and capability matrix exactly match tracked authorities.
//! - `check-claims`   — README hashes/crates/sentinels must exist in code (bead 06yc).
//! - `check-closures` — closed bug beads must cite regression evidence or a disposition (bead hx4p).
//! - `check-citable-producers` — exhaustively inventory authority-gated `citation_eligible` sinks.
//! - `check-kitchen-claims` — validate `kitchen-claims.json` and `data/vv-corpus/kitchen/kitchen-v1.tsv` (D21, D25, RULE 1.1, determinism ceilings, evidence/corpus resolution; bead `frankensim-kdt-root-pgmp3.9.1`).
//! - `check-apps`     — enforce app/wasm dependency, hidden-integrator, allowlist-bead, and README origin-table policy (bead `frankensim-rc-1109-root-3gc12.13.5`).
//! - `render-app-origins` — generate a Markdown subsystem origin table for an app from `app-lint-allowlist.json` and an optional lowering receipt.
//! - `check-all`      — all of the above; non-zero exit on any violation.
//!                      `--only <a,b>` restricts the verdict/exit code to named checks.
//! - `lock-constellation` / `check-constellation` — pin/verify the Franken library states.
//! - `matdb-pack`     — compile licensed material TSV or NASA-9 sources into normalized packs.
//! - `matdb-catalog`  — search shipped material sources and inspect compiled properties/conditions.
//!
//! Output is JSON-lines (one verdict object per check per crate) so agents parse
//! outcomes without scraping; a human-readable summary goes to stderr.
//!
//! Parsing note: this tool intentionally hand-parses the *subset* of TOML that this
//! repository's own generated manifests use (see docs/CONVENTIONS.md "Manifest
//! conventions": one dependency per line, `[section]` headers on their own line).
//! It fails loudly on shapes it does not understand rather than guessing — these are
//! our files, and the conventions are enforced, not inferred.

mod app_lint;
mod claim_integrity_gate;
mod claims;
mod cli_provenance;
mod closures;
mod compatibility;
mod consolidation;
pub mod constellation_admission;
mod constellation_assessment;
mod constellation_bundle;
mod constellation_cleanliness;
mod constellation_drift;
mod contract_layout;
mod critical_path;
mod depgraph;
mod doctrine_guards;
mod enumeration;
mod identities;
mod instrument_claims;
mod kitchen_claims;
mod manifest_cycle_gate;
mod manifest_fixture;
mod matdb_pack;
mod maturity;
mod moonshot_policy;
mod oracle_determinism;
mod portfolio_candidate;
mod producer_merkle;
mod program_metrics;
mod schemas;
mod sheaf_coherence;
mod source_manifest;
mod spine_metrics;
mod spine_ratchet;
mod state_charters;
mod suite_receipt;
mod tropical_path;
mod vv_scorecard;
mod wasm_matrix;

use constellation_cleanliness::{
    is_redirecting_entry, pinned_repository_worktree_status, repository_worktree_status,
    sanitized_git_command, verify_two_complete_passes,
};
#[cfg(test)]
use frankensim_constellation_writers::bootstrap_provenance;
use frankensim_constellation_writers::bootstrap_provenance::{
    BootstrapProvenanceRow, bootstrap_provenance_support_preflight, provenance_path_text,
    write_bootstrap_provenance,
};
use frankensim_constellation_writers::constellation_lock_writer::{
    CONSTELLATION_LOCK_IDENTITY_DOMAIN, CONSTELLATION_LOCK_IDENTITY_VERSION,
    CONSTELLATION_LOCK_NOTE, CONSTELLATION_LOCK_SCHEMA, ConstellationEntry, LockRow,
    render_lock_rows, write_constellation_lock,
};
#[cfg(test)]
use frankensim_constellation_writers::constellation_lock_writer::{
    CONSTELLATION_LOCK_WRITER_IDENTITY_DOMAIN, CONSTELLATION_LOCK_WRITER_IDENTITY_VERSION,
    render_lockfile,
};

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::{Read as _, Write as _};
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;

/// Layers, in the plan's order. `Util` crates (fs-qty, fs-obs) are usable by every
/// layer; `Tool` crates (xtask) are outside the shipped dependency graph entirely.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Layer {
    Util,
    L0,
    L1,
    L2,
    L3,
    L4,
    L5,
    L6,
    Tool,
}

impl Layer {
    fn parse(s: &str) -> Option<Layer> {
        Some(match s {
            "UTIL" => Layer::Util,
            "L0" => Layer::L0,
            "L1" => Layer::L1,
            "L2" => Layer::L2,
            "L3" => Layer::L3,
            "L4" => Layer::L4,
            "L5" => Layer::L5,
            "L6" => Layer::L6,
            "TOOL" => Layer::Tool,
            _ => return None,
        })
    }

    fn name(self) -> &'static str {
        match self {
            Layer::Util => "UTIL",
            Layer::L0 => "L0",
            Layer::L1 => "L1",
            Layer::L2 => "L2",
            Layer::L3 => "L3",
            Layer::L4 => "L4",
            Layer::L5 => "L5",
            Layer::L6 => "L6",
            Layer::Tool => "TOOL",
        }
    }

    /// May a crate in layer `self` depend on a crate in layer `dep`?
    ///
    /// This is NOT a linear order: ASCENT (L4) and LUMEN (L5) are siblings —
    /// LUMEN may not depend on ASCENT and vice versa (AGENTS.md dependency
    /// direction). HELM (L6) may depend on everything; everything may depend
    /// on UTIL; TOOL may depend on anything but nothing may depend on TOOL.
    fn may_depend_on(self, dep: Layer) -> bool {
        use Layer::{L0, L1, L2, L3, L4, L5, L6, Tool, Util};
        if dep == Tool {
            return false;
        }
        match self {
            Util => matches!(dep, Util),
            L0 => matches!(dep, Util | L0),
            L1 => matches!(dep, Util | L0 | L1),
            L2 => matches!(dep, Util | L0 | L1 | L2),
            L3 => matches!(dep, Util | L0 | L1 | L2 | L3),
            L4 => matches!(dep, Util | L0 | L1 | L2 | L3 | L4),
            // LUMEN: MORPH, FLUX field abstractions, BEDROCK, SUBSTRATE — not ASCENT.
            L5 => matches!(dep, Util | L0 | L1 | L2 | L3 | L5),
            L6 | Tool => true,
        }
    }
}

/// The Franken constellation: the ONLY permitted external runtime dependencies
/// besides `std` (Decalogue P1). The libraries are workspaces whose member
/// crates use these prefixes (probed from the actual sibling repos):
/// asupersync (single crate), fsqlite* (FrankenSQLite), fnx-* (FrankenNetworkx),
/// fnp-* (FrankenNumpy), ft-* / frankentorch-* (FrankenTorch), fsci-* (FrankenScipy),
/// fp-* (FrankenPandas).
const CONSTELLATION_PREFIXES: &[&str] = &[
    "asupersync",
    "fsqlite",
    "fnx-",
    "fnp-",
    "ft-",
    "frankentorch-",
    "fsci-",
    "fp-",
];

/// Is this dependency name part of the Franken constellation?
fn is_constellation_dep(name: &str) -> bool {
    CONSTELLATION_PREFIXES
        .iter()
        .any(|p| name == p.trim_end_matches('-') || name.starts_with(p))
}

/// The constellation repositories (sibling directories of this workspace):
/// (canonical library name, directory name under `~/projects`).
const CONSTELLATION_REPOS: &[(&str, &str)] = &[
    ("asupersync", "asupersync"),
    ("frankensqlite", "frankensqlite"),
    ("franken_numpy", "franken_numpy"),
    ("frankentorch", "frankentorch"),
    ("frankenscipy", "frankenscipy"),
    ("frankenpandas", "frankenpandas"),
    ("franken_networkx", "franken_networkx"),
];

/// Required CONTRACT.md sections (contract-conformance discipline, plan §13.3).
const CONTRACT_SECTIONS: &[&str] = &[
    "## Purpose and layer",
    "## Public types and semantics",
    "## Invariants",
    "## Error model",
    "## Determinism class",
    "## Cancellation behavior",
    "## Unsafe boundary",
    "## Feature flags",
    "## Conformance tests",
    "## No-claim boundaries",
];

#[derive(Debug)]
struct Manifest {
    name: String,
    layer: Layer,
    /// `[dependencies]` keys only — dev-dependencies are exempt from the layer
    /// rule and the constellation policy (dev-only oracles are permitted when
    /// isolated; they are still REPORTED so the exemption stays visible).
    runtime_deps: Vec<String>,
    dev_deps: Vec<String>,
    dir: PathBuf,
}

#[derive(Debug)]
struct Violation {
    check: &'static str,
    crate_name: String,
    detail: String,
}

#[derive(Debug)]
struct PolicyNote {
    check: &'static str,
    crate_name: String,
    verdict: &'static str,
    detail: String,
}

fn parse_manifest(path: &Path, text: &str) -> Result<Manifest, String> {
    fn value_delimiter_delta(value: &str) -> i32 {
        let mut quote = None;
        let mut escaped = false;
        let mut delta = 0i32;
        for byte in value.bytes() {
            if let Some(delimiter) = quote {
                if escaped {
                    escaped = false;
                } else if byte == b'\\' && delimiter == b'"' {
                    escaped = true;
                } else if byte == delimiter {
                    quote = None;
                }
                continue;
            }
            match byte {
                b'\'' | b'"' => quote = Some(byte),
                b'[' | b'{' => delta += 1,
                b']' | b'}' => delta -= 1,
                b'#' => break,
                _ => {}
            }
        }
        delta
    }

    /// Extract the real package name of a dependency entry, resolving Cargo's
    /// inline-table `package = "..."` rename syntax so renamed workspace deps
    /// (e.g. `random = { package = "fs-rand", path = "../fs-rand" }`) resolve
    /// to their real package identity AND spoofed renames (e.g. `fs-math = { package = "evil" }`)
    /// are caught by the dependency policy.
    fn resolve_dep_package_name(key: String, value: &str) -> String {
        let trimmed = value.trim();
        if let Some(inner) = trimmed.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
            for part in inner.split(',') {
                if let Some((k, v)) = part.split_once('=')
                    && k.trim() == "package"
                {
                    let pkg = v.trim().trim_matches('"').trim_matches('\'');
                    if !pkg.is_empty() {
                        return pkg.to_string();
                    }
                }
            }
        }
        key
    }

    let mut section = String::new();
    let mut name = None;
    let mut layer = None;
    let mut runtime_deps = Vec::new();
    let mut dev_deps = Vec::new();
    let mut multiline_value_depth = 0i32;

    for (lineno, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if multiline_value_depth > 0 {
            multiline_value_depth += value_delimiter_delta(line);
            if multiline_value_depth < 0 {
                return Err(format!(
                    "{}:{}: multiline value closes more delimiters than it opens",
                    path.display(),
                    lineno + 1
                ));
            }
            continue;
        }
        if line.starts_with('[') {
            section = line.to_string();
            continue;
        }
        let Some(eq) = line.find('=') else {
            return Err(format!(
                "{}:{}: unparseable line {line:?}",
                path.display(),
                lineno + 1
            ));
        };
        let key = line[..eq].trim().trim_matches('"').to_string();
        let value = line[eq + 1..].trim();
        multiline_value_depth = value_delimiter_delta(value);
        if multiline_value_depth < 0 {
            return Err(format!(
                "{}:{}: value closes more delimiters than it opens",
                path.display(),
                lineno + 1
            ));
        }
        match section.as_str() {
            "[package]" if key == "name" => name = Some(value.trim_matches('"').to_string()),
            "[package.metadata.frankensim]" if key == "layer" => {
                let v = value.trim_matches('"');
                layer = Some(
                    Layer::parse(v)
                        .ok_or_else(|| format!("{}: unknown layer {v:?}", path.display()))?,
                );
            }
            "[dependencies]" => runtime_deps.push(resolve_dep_package_name(key, value)),
            "[dev-dependencies]" => dev_deps.push(resolve_dep_package_name(key, value)),
            _ => {}
        }
    }
    if multiline_value_depth != 0 {
        return Err(format!(
            "{}: unterminated multiline manifest value",
            path.display()
        ));
    }

    Ok(Manifest {
        name: name.ok_or_else(|| format!("{}: missing package.name", path.display()))?,
        layer: layer.ok_or_else(|| {
            format!(
                "{}: missing [package.metadata.frankensim] layer — every workspace crate must \
                 declare its layer",
                path.display()
            )
        })?,
        runtime_deps,
        dev_deps,
        dir: path.parent().unwrap_or(Path::new(".")).to_path_buf(),
    })
}

fn load_workspace(root: &Path) -> Result<Vec<Manifest>, String> {
    let crates_dir = root.join("crates");
    let mut out = Vec::new();
    let entries = std::fs::read_dir(&crates_dir)
        .map_err(|e| format!("cannot read {}: {e}", crates_dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        let manifest_path = entry.path().join("Cargo.toml");
        if manifest_path.is_file() {
            let text = std::fs::read_to_string(&manifest_path).map_err(|e| e.to_string())?;
            out.push(parse_manifest(&manifest_path, &text)?);
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    if out.is_empty() {
        return Err(format!(
            "no crate manifests found under {}",
            crates_dir.display()
        ));
    }
    Ok(out)
}

fn check_layers(manifests: &[Manifest]) -> Vec<Violation> {
    let layer_of: BTreeMap<&str, Layer> = manifests
        .iter()
        .map(|m| (m.name.as_str(), m.layer))
        .collect();
    let mut violations = Vec::new();
    for m in manifests {
        for dep in &m.runtime_deps {
            if let Some(&dep_layer) = layer_of.get(dep.as_str())
                && !m.layer.may_depend_on(dep_layer)
            {
                violations.push(Violation {
                    check: "layers",
                    crate_name: m.name.clone(),
                    detail: format!(
                        "{} ({}) must not depend on {} ({}); lower layers never know \
                         about higher ones, and L4/L5 are siblings (plan §4)",
                        m.name,
                        m.layer.name(),
                        dep,
                        dep_layer.name()
                    ),
                });
            }
        }
    }
    violations
}

fn check_deps(manifests: &[Manifest]) -> Vec<Violation> {
    let workspace: BTreeMap<&str, Layer> = manifests
        .iter()
        .map(|m| (m.name.as_str(), m.layer))
        .collect();
    let mut violations = Vec::new();
    for m in manifests {
        if m.layer == Layer::Tool {
            continue; // xtask itself is outside the shipped graph.
        }
        for dep in &m.runtime_deps {
            let is_workspace = workspace.contains_key(dep.as_str());
            let is_constellation = is_constellation_dep(dep);
            if !is_workspace && !is_constellation {
                violations.push(Violation {
                    check: "dependency-policy",
                    crate_name: m.name.clone(),
                    detail: format!(
                        "{} depends on {dep:?}, which is neither a workspace fs-* crate nor a \
                         Franken-constellation library (Decalogue P1: std + constellation only; \
                         foreign tooling ships only as out-of-process quarantined adapters per \
                         ruling ADPT-2026-07, never as a dependency edge)",
                        m.name
                    ),
                });
            }
        }
    }
    violations
}

fn check_contracts(manifests: &[Manifest]) -> Vec<Violation> {
    let mut violations = Vec::new();
    for m in manifests {
        if m.layer == Layer::Tool {
            continue;
        }
        let contract = m.dir.join("CONTRACT.md");
        match std::fs::read_to_string(&contract) {
            Err(_) => violations.push(Violation {
                check: "contracts",
                crate_name: m.name.clone(),
                detail: format!("{} is missing CONTRACT.md", m.name),
            }),
            Ok(text) => {
                for section in CONTRACT_SECTIONS {
                    if !text.contains(section) {
                        violations.push(Violation {
                            check: "contracts",
                            crate_name: m.name.clone(),
                            detail: format!("{} CONTRACT.md missing section {section:?}", m.name),
                        });
                    }
                }
            }
        }
    }
    violations
}

/// Dev-dependencies are exempt from the constellation policy (dev-only oracles
/// are permitted when isolated) but the exemption must stay VISIBLE: emit a
/// JSON note per external dev-dependency so review sees every use of the escape
/// hatch (docs/CONVENTIONS.md "Dependency policy").
fn dev_dep_notes(manifests: &[Manifest]) -> Vec<(String, String)> {
    let workspace: Vec<&str> = manifests.iter().map(|m| m.name.as_str()).collect();
    let mut notes = Vec::new();
    for m in manifests {
        for dep in &m.dev_deps {
            if !workspace.contains(&dep.as_str()) && !is_constellation_dep(dep) {
                notes.push((m.name.clone(), dep.clone()));
            }
        }
    }
    notes
}

// ---------------------------------------------------------------------------
// Constellation lockfile: pins the exact library states (version + git head)
// this workspace builds against. The lock HASH covers only the portable
// identity (name, version, head) — never local paths — and becomes part of
// every ledger op's Five Explicits once fs-ledger lands (plan §12).
// ---------------------------------------------------------------------------

/// FNV-1a 64 (mirrors fs-obs::fnv1a64; duplicated here because TOOL crates
/// keep zero workspace deps so policy tooling never blocks on library builds).
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn first_version_in(manifest_text: &str) -> Option<String> {
    for line in manifest_text.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("version") {
            let rest = rest.trim_start();
            if let Some(v) = rest.strip_prefix('=') {
                return Some(v.trim().trim_matches('"').to_string());
            }
        }
    }
    None
}

fn constellation_entries(workspace_root: &Path) -> Result<Vec<ConstellationEntry>, String> {
    let projects = workspace_root
        .parent()
        .ok_or_else(|| "workspace root has no parent".to_string())?;
    let mut out = Vec::new();
    for (lib, dirname) in CONSTELLATION_REPOS {
        let dir = projects.join(dirname);
        let manifest = dir.join("Cargo.toml");
        let text = std::fs::read_to_string(&manifest)
            .map_err(|e| format!("constellation repo {lib} missing at {}: {e}", dir.display()))?;
        let version = first_version_in(&text).unwrap_or_else(|| "unversioned-workspace".into());
        let head = git_out(&dir, &["rev-parse", "HEAD"]).unwrap_or_else(|_| "no-git".to_string());
        let remote = git_out(&dir, &["remote", "get-url", "origin"])
            .unwrap_or_else(|_| "no-remote".to_string());
        out.push(ConstellationEntry {
            lib: (*lib).to_string(),
            dir,
            version,
            git_head: head,
            remote,
        });
    }
    out.sort_by(|a, b| a.lib.cmp(&b.lib));
    Ok(out)
}

/// Canonical portable content the lock hash covers (no local paths).
fn lock_identity(entries: &[ConstellationEntry]) -> String {
    let mut s = String::new();
    for e in entries {
        let _ = writeln!(s, "{}={}@{}", e.lib, e.version, e.git_head);
    }
    s
}

/// `lock-constellation` writes the lockfile; `check-constellation` verifies
/// the recorded hash still matches the live repos (CI drift gate).
fn cmd_constellation(root: &Path, check: bool) -> ExitCode {
    let entries = match constellation_entries(root) {
        Ok(e) => e,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::FAILURE;
        }
    };
    let hash = fnv1a64(lock_identity(&entries).as_bytes());
    let lock_path = root.join("constellation.lock");
    if check {
        let existing = match read_constellation_lock(&lock_path) {
            Ok(existing) => existing,
            Err(error) => {
                eprintln!(
                    "error: {error}; run `cargo run -p xtask -- lock-constellation` if the lock is missing"
                );
                return ExitCode::FAILURE;
            }
        };
        let (recorded, rows) = match parse_lock_rows(&existing) {
            Ok(parsed) => parsed,
            Err(detail) => {
                println!(
                    "{{\"check\":\"constellation-lock\",\"verdict\":\"invalid\",\"detail\":\"{}\"}}",
                    json_escape(&detail)
                );
                eprintln!("constellation lock INVALID: {detail}");
                return ExitCode::FAILURE;
            }
        };
        let declared_identity = match lock_rows_identity(&rows) {
            Ok(identity) => identity,
            Err(detail) => {
                println!(
                    "{{\"check\":\"constellation-lock\",\"verdict\":\"invalid\",\"detail\":\"{}\"}}",
                    json_escape(&detail)
                );
                eprintln!("constellation lock INVALID: {detail}");
                return ExitCode::FAILURE;
            }
        };
        let declared_hash = fnv1a64(declared_identity.as_bytes());
        if recorded != format!("{declared_hash:016x}") {
            println!(
                "{{\"check\":\"constellation-lock\",\"verdict\":\"invalid\",\"recorded\":\"{}\",\"declared\":\"{declared_hash:016x}\"}}",
                json_escape(&recorded)
            );
            eprintln!(
                "constellation lock SELF-DRIFT: recorded {recorded}, declared rows hash to \
                 {declared_hash:016x}"
            );
            return ExitCode::FAILURE;
        }
        if recorded != format!("{hash:016x}") {
            println!(
                "{{\"check\":\"constellation-lock\",\"verdict\":\"drift\",\"recorded\":\"{recorded}\",\"live\":\"{hash:016x}\"}}"
            );
            eprintln!(
                "constellation DRIFT: recorded {recorded}, live {hash:016x}; a constellation \
                 repo moved — re-lock deliberately with lock-constellation and note why"
            );
            return ExitCode::FAILURE;
        }
        if let Err(detail) = verify_constellation_rows(root, &rows) {
            println!(
                "{{\"check\":\"constellation-lock\",\"verdict\":\"refused\",\"hash\":\"{hash:016x}\",\"detail\":\"{}\"}}",
                json_escape(&detail)
            );
            eprintln!("constellation lock REFUSED: {detail}");
            return ExitCode::FAILURE;
        }
        println!(
            "{{\"check\":\"constellation-lock\",\"verdict\":\"ok\",\"hash\":\"{hash:016x}\",\"clean\":true}}"
        );
        eprintln!("constellation lock OK and all sibling trees clean ({hash:016x})");
        ExitCode::SUCCESS
    } else {
        if let Err(detail) = verify_live_entries_clean(&entries) {
            eprintln!("refusing to lock a dirty or unreadable constellation: {detail}");
            return ExitCode::FAILURE;
        }
        match write_constellation_lock(&lock_path, &entries, hash) {
            Ok(()) => {
                println!(
                    "{{\"check\":\"constellation-lock\",\"verdict\":\"written\",\"hash\":\"{hash:016x}\"}}"
                );
                eprintln!("wrote {} (hash {hash:016x})", lock_path.display());
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("error writing lockfile: {e}");
                ExitCode::FAILURE
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Unsafe-capsule enforcement (patch Rev P): every module containing `unsafe`
// must be registered in unsafe-capsules.json, stay under 300 lines, and ship
// a SAFETY.md (docs/SAFETY_TEMPLATE.md). Decalogue P1 made mechanical.
// ---------------------------------------------------------------------------

/// Strip `//` line comments (incl. doc comments) so prose ABOUT unsafe does
/// not trip the scanner. String literals are NOT stripped: a string containing
/// the token forces a visible rename or registration — loud beats silent.
fn strip_line_comments(line: &str) -> &str {
    line.find("//").map_or(line, |i| &line[..i])
}

/// Blank out ordinary and single-line raw string literals so their content
/// cannot impersonate code tokens ("unsafe-artifact-placement" is data, not
/// an unsafe block). Unterminated quotes leave the rest of the line intact,
/// which errs toward a false POSITIVE, never a missed real `unsafe`.
fn strip_string_literals(line: &str) -> String {
    let bytes = line.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        // Raw string opener r" / r#" / br" etc. — find the matching closer
        // on this line; hashes must match.
        if bytes[i] == b'r' && (i + 1 < bytes.len()) {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j] == b'#' {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'"' {
                let hashes = j - (i + 1);
                let closer: Vec<u8> = std::iter::once(b'"')
                    .chain(std::iter::repeat_n(b'#', hashes))
                    .collect();
                if let Some(rel) = line.as_bytes()[j + 1..]
                    .windows(closer.len())
                    .position(|window| window == closer.as_slice())
                {
                    out.push(b' ');
                    i = j + 1 + rel + closer.len();
                    continue;
                }
            }
        }
        if bytes[i] == b'"' {
            let mut j = i + 1;
            while j < bytes.len() {
                if bytes[j] == b'\\' {
                    j += 2;
                    continue;
                }
                if bytes[j] == b'"' {
                    break;
                }
                j += 1;
            }
            if j < bytes.len() {
                out.push(b' ');
                i = j + 1;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn contains_unsafe_token(text: &str) -> bool {
    for raw in text.lines() {
        let line = strip_string_literals(strip_line_comments(raw));
        for (i, _) in line.match_indices("unsafe") {
            let before_ok = i == 0
                || !line.as_bytes()[i - 1].is_ascii_alphanumeric()
                    && line.as_bytes()[i - 1] != b'_';
            let after = line.as_bytes().get(i + 6);
            let after_ok = after.is_none_or(|&b| !b.is_ascii_alphanumeric() && b != b'_');
            if before_ok && after_ok {
                return true;
            }
        }
    }
    false
}

/// Registered capsule file paths (repo-relative), parsed from the registry's
/// one-capsule-per-line convention: {"crate": "...", "module": "...", ...}.
fn registry_modules(registry_text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in registry_text.lines() {
        let t = line.trim();
        if t.starts_with("{\"crate\"")
            && let Some(pos) = t.find("\"module\":")
        {
            let rest = &t[pos + 9..];
            if let Some(start) = rest.find('"') {
                let rest = &rest[start + 1..];
                if let Some(end) = rest.find('"') {
                    out.push(rest[..end].to_string());
                }
            }
        }
    }
    out
}

fn check_unsafe(root: &Path) -> Vec<Violation> {
    let registry_text =
        std::fs::read_to_string(root.join("unsafe-capsules.json")).unwrap_or_default();
    let mut violations = Vec::new();
    if registry_text.is_empty() {
        violations.push(Violation {
            check: "unsafe-capsules",
            crate_name: "<repo>".to_string(),
            detail: "unsafe-capsules.json missing at workspace root".to_string(),
        });
        return violations;
    }
    let registered = registry_modules(&registry_text);
    let crates_dir = root.join("crates");
    let Ok(entries) = std::fs::read_dir(&crates_dir) else {
        return violations;
    };
    let mut stack: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path().join("src"))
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
                continue;
            }
            if p.extension().is_none_or(|e| e != "rs") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&p) else {
                continue;
            };
            let has_unsafe = contains_unsafe_token(&text);
            let has_allow =
                text.contains("#[allow(unsafe_code)]") || text.contains("#![allow(unsafe_code)]");
            if !(has_unsafe || has_allow) {
                continue;
            }
            let rel = p.strip_prefix(root).unwrap_or(&p).display().to_string();
            let is_registered = registered.iter().any(|m| rel.ends_with(m) || m == &rel);
            if !is_registered {
                violations.push(Violation {
                    check: "unsafe-capsules",
                    crate_name: rel.clone(),
                    detail: format!(
                        "{rel} contains `unsafe`/allow(unsafe_code) but is not a registered \
                         capsule; register it in unsafe-capsules.json with a SAFETY.md \
                         (docs/SAFETY_TEMPLATE.md) or remove the unsafe"
                    ),
                });
                continue;
            }
            let loc = text.lines().count();
            if loc >= 300 {
                violations.push(Violation {
                    check: "unsafe-capsules",
                    crate_name: rel.clone(),
                    detail: format!(
                        "capsule {rel} is {loc} lines; capsules must stay under 300 (split the \
                         safe parts out from behind the facade)"
                    ),
                });
            }
            let safety = p.parent().map(|d| d.join("SAFETY.md"));
            if safety.as_deref().is_none_or(|s| !s.is_file()) {
                violations.push(Violation {
                    check: "unsafe-capsules",
                    crate_name: rel.clone(),
                    detail: format!("capsule {rel} has no SAFETY.md beside it"),
                });
            }
        }
    }
    violations
}

/// `f64::powi`/`f32::powi` take exactly ONE argument, so a `.powi(` call
/// whose argument list contains a top-level comma is some other method
/// (e.g. the fs-opt expression builders) and is skipped. Returns the
/// single argument text when the call could be the float intrinsic; on
/// an unbalanced (multi-line) call it conservatively returns the rest of
/// the line so hidden float powi cannot slip through.
fn powi_single_arg(after_open: &str) -> Option<&str> {
    let mut depth = 0usize;
    for (i, c) in after_open.char_indices() {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => {
                if depth == 0 {
                    return if c == ')' {
                        Some(&after_open[..i])
                    } else {
                        None
                    };
                }
                depth -= 1;
            }
            ',' if depth == 0 => return None,
            _ => {}
        }
    }
    Some(after_open)
}

/// No optimization-level-dependent integer powers in deterministic paths
/// (bead 4xnt): `f64::powi`'s rounding differs between debug and release
/// from exponent 4 upward (llvm.powi has no pinned operation order), so
/// any `.powi(arg)` in crate sources, tests, examples, or benches must
/// either use a literal exponent
/// in -3..=3 (where all lowerings agree), be migrated to
/// `fs_math::det::powi` (or fs-qty's `powi_pinned`), or carry a
/// `// det-ok: <reason>` annotation on the same or preceding line.
/// Explicit primitive UFCS calls are always flagged because their receiver
/// and exponent need separate parsing; migrate or annotate them locally.
fn check_powi(root: &Path) -> Vec<Violation> {
    let mut violations = Vec::new();
    let crates_dir = root.join("crates");
    let Ok(entries) = std::fs::read_dir(&crates_dir) else {
        return violations;
    };
    let mut stack: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                if p.file_name().is_none_or(|name| name != "target") {
                    stack.push(p);
                }
                continue;
            }
            if p.extension().is_none_or(|e| e != "rs") {
                continue;
            }
            let rel = p.strip_prefix(root).unwrap_or(&p).display().to_string();
            let Ok(text) = std::fs::read_to_string(&p) else {
                continue;
            };
            let mut prev_raw = "";
            for (idx, raw) in text.lines().enumerate() {
                let code = strip_line_comments(raw);
                let annotated = raw.contains("det-ok:") || prev_raw.contains("det-ok:");
                let mut flagged = false;

                let mut rest = code;
                while let Some(pos) = rest.find(".powi") {
                    let after_name = &rest[pos + ".powi".len()..];
                    if let Some(after) = after_name.trim_start().strip_prefix('(')
                        && let Some(arg) = powi_single_arg(after)
                    {
                        let literal_ok = arg
                            .trim()
                            .parse::<i64>()
                            .is_ok_and(|v| (-3..=3).contains(&v));
                        if !literal_ok && !annotated && !flagged {
                            violations.push(Violation {
                                check: "powi-determinism",
                                crate_name: rel.clone(),
                                detail: format!(
                                    "{rel}:{}: `.powi({})` — f64::powi rounding is \
                                     optimization-level-dependent (1-ULP debug/release \
                                     divergence from exponent 4; bead 4xnt); use \
                                     fs_math::det::powi, or a literal exponent in -3..=3, \
                                     or annotate `// det-ok: <reason>` on this or the \
                                     preceding line",
                                    idx + 1,
                                    arg.trim()
                                ),
                            });
                            flagged = true;
                        }
                    }
                    rest = after_name;
                }

                if !annotated
                    && !flagged
                    && ["f32::powi", "f64::powi", "<f32>::powi", "<f64>::powi"]
                        .iter()
                        .any(|needle| code.contains(needle))
                {
                    violations.push(Violation {
                        check: "powi-determinism",
                        crate_name: rel.clone(),
                        detail: format!(
                            "{rel}:{}: explicit primitive `powi` call bypasses the pinned deterministic primitive; use fs_math::det::powi or annotate `// det-ok: <reason>` on this or the preceding line",
                            idx + 1
                        ),
                    });
                }
                prev_raw = raw;
            }
        }
    }
    violations
}

/// Crates whose CONTRACT claims CROSS-ISA bitwise determinism and have been
/// audited onto the det:: routing doctrine (bead frankensim-lyms). Tiered
/// policy from that bead: a crate claiming cross-ISA/bitwise determinism
/// must route transcendentals through `fs_math::det` (platform libm differs
/// by ≥1 ULP across ISAs/libm versions); crates claiming only same-ISA
/// determinism are exempt and are NOT listed here. Grow this list as crates
/// are audited — adding a name turns the doctrine on for it.
const LIBM_DOCTRINE_CRATES: &[&str] = &[
    "fs-geocon",
    "fs-multiphase",
    "fs-porous",
    "fs-toleralloc",
    "fs-tribo",
    "fs-uq",
];

/// Method-call transcendentals that platform libm implements without a
/// correct-rounding guarantee. `sqrt` is deliberately absent (IEEE-754
/// requires correct rounding, so it is bit-stable everywhere), as are
/// exact ops (`abs`, `rem_euclid`, `floor`, ...).
const LIBM_METHODS: &[&str] = &[
    "cbrt", "ln", "ln_1p", "log2", "log10", "exp", "exp2", "exp_m1", "expm1", "sin", "cos",
    "sin_cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "asinh", "acosh",
    "atanh", "hypot", "powf",
];

/// check-libm (bead frankensim-lyms): inside [`LIBM_DOCTRINE_CRATES`],
/// every raw libm transcendental method call must be migrated to its
/// `fs_math::det` equivalent or carry a `// det-ok: <reason>` annotation
/// on the same or preceding line (the escape hatch for dev-only oracle
/// comparisons). Same annotation discipline as `check-powi`.
fn check_libm(root: &Path) -> Vec<Violation> {
    let mut violations = Vec::new();
    for crate_name in LIBM_DOCTRINE_CRATES {
        let crate_dir = root.join("crates").join(crate_name);
        let mut stack = vec![crate_dir];
        while let Some(dir) = stack.pop() {
            let Ok(rd) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in rd.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    if p.file_name().is_none_or(|name| name != "target") {
                        stack.push(p);
                    }
                    continue;
                }
                if p.extension().is_none_or(|e| e != "rs") {
                    continue;
                }
                let rel = p.strip_prefix(root).unwrap_or(&p).display().to_string();
                let Ok(text) = std::fs::read_to_string(&p) else {
                    continue;
                };
                let mut prev_raw = "";
                for (idx, raw) in text.lines().enumerate() {
                    let code = strip_line_comments(raw);
                    let annotated = raw.contains("det-ok:") || prev_raw.contains("det-ok:");
                    prev_raw = raw;
                    if annotated {
                        continue;
                    }
                    // `det::sin(x)` is a path call and never matches the
                    // `.sin(` method needle, so routed code cannot false-flag.
                    for method in LIBM_METHODS {
                        let needle = format!(".{method}(");
                        if code.contains(&needle) {
                            violations.push(Violation {
                                check: "libm-determinism",
                                crate_name: rel.clone(),
                                detail: format!(
                                    "{rel}:{}: raw `.{method}(` — platform libm is not \
                                     correctly rounded and differs across ISAs; this crate's \
                                     CONTRACT claims cross-ISA bitwise determinism (bead \
                                     lyms), so use fs_math::det::{method} (or det::pow for \
                                     cbrt/powf), or annotate `// det-ok: <reason>`",
                                    idx + 1
                                ),
                            });
                        }
                    }
                }
            }
        }
    }
    violations
}

/// The two color-admission AUTHORITY crates (bead 6pf9): fs-evidence owns
/// the Color/AdmittedColor types themselves and fs-ledger's ColorGraph is
/// the replay-audited admission oracle. Positive literals inside them are
/// the mechanism, not a bypass.
const COLOR_AUTHORITY_CRATES: &[&str] = &["fs-evidence", "fs-ledger"];

/// Grandfathered direct positive-Color constructors (bead 6pf9 stage S3
/// worklist, surveyed 2026-07-16 at d5a2da0). This list is a RATCHET: it
/// only shrinks. Remove a crate here once its owner group migrates its
/// positive-evidence surfaces to `fs_evidence::AdmittedColor` (or renames
/// remaining construction sites under explicit declared/unverified
/// discipline); never add a crate — new code routes through an admission
/// authority (`ColorGraph::admission_receipt`,
/// `VerifiedPackage::claim_admission_receipt`,
/// `LoopReport::admitted_headline`) or carries a
/// `// declared-color-ok: <reason>` annotation.
const COLOR_DECLARED_CRATES: &[&str] = &[];

/// check-color-admission (bead 6pf9, stage S4 lint, check-powi/check-libm
/// precedent): a direct positive `Color::Verified`/`Color::Validated`
/// literal outside the admission authorities is capability fabrication —
/// structural validation cannot tell an admitted certificate from a
/// fabricated literal. Inside `crates/*/src`, every such literal must live
/// in an authority crate, a grandfathered [`COLOR_DECLARED_CRATES`] entry,
/// test code (a `tests/` path or below a `#[cfg(test)]` marker), or carry a
/// `// declared-color-ok: <reason>` annotation on the same or preceding
/// line.
fn check_color_admission(root: &Path) -> Vec<Violation> {
    let mut violations = Vec::new();
    let crates_dir = root.join("crates");
    let Ok(crates) = std::fs::read_dir(&crates_dir) else {
        return violations;
    };
    for krate in crates.flatten() {
        let crate_path = krate.path();
        let Some(crate_name) = crate_path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if COLOR_AUTHORITY_CRATES.contains(&crate_name)
            || COLOR_DECLARED_CRATES.contains(&crate_name)
        {
            continue;
        }
        let mut stack = vec![crate_path.join("src")];
        while let Some(dir) = stack.pop() {
            let Ok(rd) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in rd.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    stack.push(p);
                    continue;
                }
                if p.extension().is_none_or(|e| e != "rs") {
                    continue;
                }
                let rel = p.strip_prefix(root).unwrap_or(&p).display().to_string();
                let Ok(text) = std::fs::read_to_string(&p) else {
                    continue;
                };
                let mut prev_raw = "";
                let mut in_test_code = false;
                for (idx, raw) in text.lines().enumerate() {
                    // Test fixtures legitimately declare colors; skip the
                    // conventional trailing test module once its cfg marker
                    // appears.
                    if raw.contains("#[cfg(test)]") {
                        in_test_code = true;
                    }
                    if in_test_code {
                        continue;
                    }
                    let code = strip_line_comments(raw);
                    let annotated = raw.contains("declared-color-ok:")
                        || prev_raw.contains("declared-color-ok:");
                    prev_raw = raw;
                    if annotated {
                        continue;
                    }
                    // Pattern READS are not fabrication: destructuring a
                    // positive color in a match arm, `matches!`, or `if let`
                    // only branches on rank. Skip the three lexical read
                    // shapes; a construction hidden on the same line as an
                    // arm body is a tolerated false negative — this check is
                    // a shrink-only ratchet, not a proof.
                    if code.contains("=>") || code.contains("matches!") || code.contains("if let ")
                    {
                        continue;
                    }
                    for variant in ["Color::Verified", "Color::Validated"] {
                        if code.contains(variant) {
                            violations.push(Violation {
                                check: "color-admission",
                                crate_name: rel.clone(),
                                detail: format!(
                                    "{rel}:{}: direct positive `{variant}` literal — a \
                                     fabricated literal is indistinguishable from admitted \
                                     evidence (bead 6pf9); mint through an admission authority \
                                     (ColorGraph::admission_receipt, \
                                     VerifiedPackage::claim_admission_receipt) and consume \
                                     fs_evidence::AdmittedColor, or annotate \
                                     `// declared-color-ok: <reason>`",
                                    idx + 1
                                ),
                            });
                        }
                    }
                }
            }
        }
    }
    violations
}

// ---------------------------------------------------------------------------
// No-promotion API heuristic (bead f85xj.8.2). This is intentionally a
// reviewed tripwire rather than a proof: it catches the high-risk source shape
// where a public claim-producing API consumes only numerical evidence and
// constructs `Color::Validated` without an empirical/model-form authority
// input. The type-level and package admission walls remain authoritative.
// ---------------------------------------------------------------------------

const NO_PROMOTION_CHECK: &str = "no-promotion";
const NO_PROMOTION_NUMERICAL_MARKERS: &[&str] = &[
    "NumericalCertificate",
    "NumericalUncertaintyUpdate",
    "residual",
    "roundoff",
    "solver_error",
    "algebraic_error",
    "discretization",
];
const NO_PROMOTION_AUTHORITY_MARKERS: &[&str] = &[
    "AdmittedColor",
    "AdmissionReceipt",
    "AnchoredSource",
    "Color",
    "Dataset",
    "Experiment",
    "FidelityPair",
    "ModelEvidence",
    "Observation",
    "Validated",
];
const NO_PROMOTION_CONCLUSION_MARKERS: &[&str] = &[
    "AdmittedColor",
    "Claim",
    "Color",
    "Evidence",
    "ModelEvidence",
];

fn no_promotion_source_path(path: &str) -> bool {
    path.starts_with("crates/") && path.contains("/src/") && path.ends_with(".rs")
}

fn source_line_number(source: &str, offset: usize) -> usize {
    source[..offset.min(source.len())]
        .bytes()
        .filter(|byte| *byte == b'\n')
        .count()
        + 1
}

fn rust_scope_end(source: &str, open: usize) -> Result<usize, String> {
    for (relative, _) in source[open + 1..].match_indices('}') {
        let close = open + 1 + relative;
        if rust_scope_contains(source, open, close + 1)? {
            continue;
        }
        return Ok(close + 1);
    }
    Err("unterminated public function while checking no-promotion policy".to_string())
}

fn code_contains_marker(
    source: &str,
    range: core::ops::Range<usize>,
    marker: &str,
    literals: &[RustStringLiteral<'_>],
) -> bool {
    source[range.clone()]
        .match_indices(marker)
        .any(|(relative, _)| rust_offset_is_code(source, range.start + relative, literals))
}

fn audit_no_promotion_sources(sources: &BTreeMap<String, String>) -> Vec<Violation> {
    let mut violations = Vec::new();
    for (path, source) in sources {
        if !no_promotion_source_path(path) {
            continue;
        }
        let Ok(literals) = rust_string_literals(source) else {
            violations.push(Violation {
                check: NO_PROMOTION_CHECK,
                crate_name: path.clone(),
                detail: format!("{path}: cannot lex Rust literals for no-promotion audit"),
            });
            continue;
        };
        let mut offset = 0usize;
        let mut in_test_code = false;
        for raw in source.split_inclusive('\n') {
            if raw
                .match_indices("#[cfg(test)]")
                .any(|(relative, _)| rust_offset_is_code(source, offset + relative, &literals))
            {
                in_test_code = true;
            }
            if in_test_code {
                offset += raw.len();
                continue;
            }
            let trimmed = raw.trim_start();
            let public = trimmed.starts_with("pub ") || trimmed.starts_with("pub(");
            if !public || declared_function_name(raw).is_none() {
                offset += raw.len();
                continue;
            }

            // Public signatures in this workspace are compact. Bound the
            // heuristic to 32 lines so a malformed/generated declaration
            // cannot make the lint consume an unrelated module.
            let mut signature_end = offset;
            let mut terminator = None;
            for signature_line in source[offset..].split_inclusive('\n').take(32) {
                let code = strip_line_comments(signature_line);
                if let Some(index) = code.find(['{', ';']) {
                    signature_end += index;
                    terminator = code.as_bytes().get(index).copied();
                    break;
                }
                signature_end += signature_line.len();
            }
            if terminator != Some(b'{') {
                offset += raw.len();
                continue;
            }
            let signature = &source[offset..signature_end];
            let Some(params_start) = signature.find('(') else {
                offset += raw.len();
                continue;
            };
            let Some(params_end) = signature.rfind(')') else {
                offset += raw.len();
                continue;
            };
            if params_end < params_start {
                offset += raw.len();
                continue;
            }
            let params = &signature[params_start + 1..params_end];
            let result = &signature[params_end + 1..];
            let numerical_only = NO_PROMOTION_NUMERICAL_MARKERS
                .iter()
                .any(|marker| params.contains(marker))
                && !NO_PROMOTION_AUTHORITY_MARKERS
                    .iter()
                    .any(|marker| params.contains(marker));
            let claim_producing = NO_PROMOTION_CONCLUSION_MARKERS
                .iter()
                .any(|marker| result.contains(marker));
            if !numerical_only || !claim_producing {
                offset += raw.len();
                continue;
            }

            let open = signature_end;
            let Ok(end) = rust_scope_end(source, open) else {
                violations.push(Violation {
                    check: NO_PROMOTION_CHECK,
                    crate_name: path.clone(),
                    detail: format!(
                        "{path}:{}: cannot delimit numerical claim-producing API",
                        source_line_number(source, offset)
                    ),
                });
                offset += raw.len();
                continue;
            };
            let reviewed = signature.contains("no-promotion-reviewed:")
                || source[..offset]
                    .lines()
                    .next_back()
                    .is_some_and(|line| line.contains("no-promotion-reviewed:"));
            if !reviewed && code_contains_marker(source, open..end, "Color::Validated", &literals) {
                violations.push(Violation {
                    check: NO_PROMOTION_CHECK,
                    crate_name: path.clone(),
                    detail: format!(
                        "{path}:{}: public claim-producing API constructs `Color::Validated` from purely numerical inputs; require an admitted model/experimental authority input or add `// no-promotion-reviewed: <reason>` after reviewing the full body",
                        source_line_number(source, offset)
                    ),
                });
            }
            offset += raw.len();
        }
    }
    violations
}

fn check_no_promotion(root: &Path) -> Vec<Violation> {
    match workspace_rust_sources(root) {
        Ok(sources) => audit_no_promotion_sources(&sources),
        Err(detail) => vec![Violation {
            check: NO_PROMOTION_CHECK,
            crate_name: "<repo>".to_string(),
            detail,
        }],
    }
}

/// check-obs-events (bead huq.16): every committed `*.events.jsonl` file must
/// contain only schema-valid fs-obs event lines. The schema authority is
/// `fs_obs::validate_line` itself — this check deliberately depends on the
/// crate instead of re-implementing the wire format, so xtask can never
/// drift into a second dialect. No fixtures exist yet: the check arms the
/// test-log convention and enforces from the first committed fixture
/// (citable-scanner precedent).
fn check_obs_events(root: &Path) -> Vec<Violation> {
    let mut violations = Vec::new();
    let mut stack = vec![root.join("crates"), root.join("data")];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                if p.file_name().is_none_or(|name| name != "target") {
                    stack.push(p);
                }
                continue;
            }
            let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !name.ends_with(".events.jsonl") {
                continue;
            }
            let rel = p.strip_prefix(root).unwrap_or(&p).display().to_string();
            let Ok(text) = std::fs::read_to_string(&p) else {
                violations.push(Violation {
                    check: "obs-events",
                    crate_name: rel.clone(),
                    detail: format!("{rel}: unreadable event fixture"),
                });
                continue;
            };
            for (idx, line) in text.lines().enumerate() {
                if line.is_empty() {
                    continue;
                }
                if let Err(error) = fs_obs::validate_line(line) {
                    violations.push(Violation {
                        check: "obs-events",
                        crate_name: rel.clone(),
                        detail: format!(
                            "{rel}:{}: invalid fs-obs event line at byte {}: {}",
                            idx + 1,
                            error.at,
                            error.message
                        ),
                    });
                }
            }
        }
    }
    violations
}

// ---------------------------------------------------------------------------
// Sole-branch terminology policy (bead sj31i.54). The prohibited token is
// assembled from fragments so this guard and its mutation fixtures do not
// exempt themselves from the same tracked-source scan they enforce.
// ---------------------------------------------------------------------------

const TERMINOLOGY_CHECK: &str = "branch-terminology";
const TERMINOLOGY_ALLOWLIST_VERSION: u32 = 2;

fn legacy_branch_word() -> String {
    ["mas", "ter"].concat()
}

/// Compound technical terms in which the legacy branch word is NOT a
/// branch reference and cannot be renamed: SQLite's system-catalog
/// table (external API), the Maurer-Cartan/BV "<word> equation" of
/// mathematics (spaced or hyphenated), and DMA/bus device-arbitration
/// roles (hardware architecture). Allowlist v2; each compound is
/// stripped before the branch-term scan so any residual bare
/// occurrence on the same line still trips.
fn terminology_allowed_compounds(word: &str) -> [String; 5] {
    [
        format!("sqlite_{word}"),
        format!("{word} equation"),
        format!("{word}-equation"),
        format!("dma {word}"),
        format!("bus {word}"),
    ]
}

fn terminology_policy_line_is_allowlisted(path: &str, line: &str, word: &str) -> bool {
    if path != "AGENTS.md" {
        return false;
    }
    [
        format!("## Git Branch: ONLY Use `main`, NEVER `{word}`"),
        format!("- Never reference `{word}` in code or docs. If you see it, treat it as a bug."),
        format!("- If the remote also needs a legacy `{word}` ref, synchronize it from `main`"),
    ]
    .iter()
    .any(|allowed| line == allowed)
}

fn scan_terminology_sources(sources: &BTreeMap<String, String>) -> Vec<Violation> {
    let word = legacy_branch_word();
    let needle = word.to_ascii_lowercase();
    let compounds = terminology_allowed_compounds(&needle);
    let mut violations = Vec::new();
    for (path, source) in sources {
        for (line_index, line) in source.lines().enumerate() {
            let mut scrubbed = line.to_ascii_lowercase();
            for compound in &compounds {
                scrubbed = scrubbed.replace(compound.as_str(), "");
            }
            if scrubbed.contains(&needle)
                && !terminology_policy_line_is_allowlisted(path, line, &word)
            {
                violations.push(Violation {
                    check: TERMINOLOGY_CHECK,
                    crate_name: path.clone(),
                    detail: format!(
                        "{path}:{}: prohibited legacy branch term {word:?}; use main for the branch, root/study for seeds, or representative/constrained for domain reductions (allowlist v{TERMINOLOGY_ALLOWLIST_VERSION})",
                        line_index + 1
                    ),
                });
            }
        }
    }
    violations
}

fn terminology_scans_path(path: &str) -> bool {
    if path.starts_with(".beads/") {
        return false;
    }
    Path::new(path)
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            matches!(
                extension,
                "c" | "cc"
                    | "cpp"
                    | "h"
                    | "hpp"
                    | "js"
                    | "json"
                    | "jsonl"
                    | "lean"
                    | "md"
                    | "py"
                    | "rs"
                    | "sh"
                    | "toml"
                    | "ts"
                    | "txt"
                    | "yaml"
                    | "yml"
            )
        })
}

const STANDALONE_LOCKS: &str = "standalone-locks";

fn standalone_locks(root: &Path) -> Result<Vec<PathBuf>, String> {
    if root.join(".git").try_exists().map_err(|e| e.to_string())? {
        let paths = git_out(root, &["ls-files", "-z", "--", "*/Cargo.lock"])?;
        return Ok(paths.split_terminator('\0').map(PathBuf::from).collect());
    }

    // A clean source export has no index. Walk the exported directories,
    // excluding local build products, without following sibling symlinks.
    let mut dirs = vec![PathBuf::new()];
    let mut locks = Vec::new();
    while let Some(dir) = dirs.pop() {
        let entries = std::fs::read_dir(root.join(&dir))
            .map_err(|e| format!("cannot inventory {}: {e}", dir.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| e.to_string())?;
            let kind = entry.file_type().map_err(|e| e.to_string())?;
            let name = entry.file_name();
            if kind.is_dir() && name != "target" && name != "node_modules" && name != ".git" {
                dirs.push(dir.join(name));
            } else if kind.is_file() && name == "Cargo.lock" && !dir.as_os_str().is_empty() {
                locks.push(dir.join(name));
            }
        }
    }
    locks.sort();
    Ok(locks)
}

fn check_standalone_locks(root: &Path, notes: &mut Vec<PolicyNote>) -> Vec<Violation> {
    let violation = |path: &Path, detail| Violation {
        check: STANDALONE_LOCKS,
        crate_name: path.display().to_string(),
        detail,
    };
    let locks = match standalone_locks(root) {
        Ok(locks) if locks.is_empty() => {
            return vec![violation(root, "no standalone locks found".to_string())];
        }
        Ok(locks) => locks,
        Err(error) => return vec![violation(root, error)],
    };
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let mut violations = Vec::new();
    for lock in &locks {
        // --no-deps skips lock resolution and misses changed transitive path edges.
        let result = std::process::Command::new(&cargo)
            .current_dir(root)
            .args([
                "metadata",
                "--format-version",
                "1",
                "--locked",
                "--manifest-path",
            ])
            .arg(lock.with_file_name("Cargo.toml"))
            .stdout(std::process::Stdio::null())
            .output();
        let detail = match result {
            Ok(output) if output.status.success() => continue,
            Ok(output) => format!(
                "cargo metadata --locked exited with {}: {}",
                output.status,
                String::from_utf8_lossy(&output.stderr).trim()
            ),
            Err(error) => format!("cannot run cargo metadata --locked: {error}"),
        };
        violations.push(violation(lock, detail));
    }
    notes.push(PolicyNote {
        check: STANDALONE_LOCKS,
        crate_name: "<repo>".to_string(),
        verdict: "note",
        detail: format!(
            "{} of {} locks resolved",
            locks.len() - violations.len(),
            locks.len()
        ),
    });
    violations
}

fn tracked_terminology_sources(root: &Path) -> Result<BTreeMap<String, String>, String> {
    let output = std::process::Command::new("git")
        .args(["ls-files", "-z"])
        .current_dir(root)
        .output()
        .map_err(|error| format!("cannot inventory tracked files: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "git ls-files failed with status {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    if !output.stdout.is_empty() && !output.stdout.ends_with(&[0]) {
        return Err("git ls-files inventory is not NUL-terminated".to_string());
    }

    let mut sources = BTreeMap::new();
    for raw_path in output.stdout.split(|byte| *byte == 0) {
        if raw_path.is_empty() {
            continue;
        }
        let path = std::str::from_utf8(raw_path)
            .map_err(|_| "git ls-files emitted a non-UTF-8 path".to_string())?;
        if !terminology_scans_path(path) {
            continue;
        }
        let bytes = std::fs::read(root.join(path))
            .map_err(|error| format!("cannot read tracked source {path:?}: {error}"))?;
        let source = String::from_utf8(bytes)
            .map_err(|_| format!("tracked source {path:?} is not valid UTF-8"))?;
        sources.insert(path.to_string(), source);
    }
    Ok(sources)
}

fn check_terminology(root: &Path) -> Vec<Violation> {
    match tracked_terminology_sources(root) {
        Ok(sources) => scan_terminology_sources(&sources),
        Err(detail) => vec![Violation {
            check: TERMINOLOGY_CHECK,
            crate_name: "<repo>".to_string(),
            detail,
        }],
    }
}

// ---------------------------------------------------------------------------
// Citable-producer inventory (bead pd16): a positive citation bit is a
// security boundary. Every Rust string/debug field that can emit that bit is
// discovered mechanically and must remain at one audited, authority-gated
// sink. A fixed-false report-only serializer is classified separately: it
// cannot make a positive claim, but it still needs an explicit allowlist row
// so a later edit cannot silently turn it into a positive-capable sink.
// ---------------------------------------------------------------------------

const CITABLE_PRODUCER_CHECK: &str = "citable-producer-inventory";
const CITATION_FIELD_NAME: &str = concat!("citation_", "eligible");
const CITATION_FIELD_SEAM: usize = 9;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CitationFieldMode {
    PositiveCapable,
    ReportOnlyFalse,
}

impl CitationFieldMode {
    fn name(self) -> &'static str {
        match self {
            Self::PositiveCapable => "positive-capable",
            Self::ReportOnlyFalse => "report-only-fixed-false",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CitationFieldOccurrence {
    path: String,
    owner: String,
    anchor_text: String,
    mode: CitationFieldMode,
    line: usize,
}

#[derive(Debug, Clone, Copy)]
struct CitableProducerSpec {
    path: &'static str,
    owner: &'static str,
    /// A stable schema/metric marker in the same string literal. The Debug
    /// field has no schema marker, so path + owner + exact multiplicity is its
    /// stable identity.
    anchor: &'static str,
    mode: CitationFieldMode,
    /// File-local source-shape guards that tie a positive-capable serializer
    /// to the typed authority path. These are deliberately semantic markers,
    /// not line numbers.
    authority_markers: &'static [&'static str],
    /// Markers proving the same entry point has an explicit fixed-false
    /// report-only branch (or a separate candidate namespace).
    report_only_markers: &'static [&'static str],
}

const CITABLE_PRODUCER_ALLOWLIST: &[CitableProducerSpec] = &[
    CitableProducerSpec {
        path: "crates/fs-roofline/src/production.rs",
        owner: "fmt",
        anchor: "",
        mode: CitationFieldMode::PositiveCapable,
        authority_markers: &[
            concat!("&self.citation_", "eligible()"),
            "self.admission_error().is_none()",
            "CitationAuthority::Receipt(binding)",
        ],
        report_only_markers: &[
            "pub struct ReportOnlyProductionRun",
            "crate::EvidenceNamespace::Custom",
        ],
    },
    CitableProducerSpec {
        path: "crates/fs-roofline/src/bin/roofline.rs",
        owner: "evidence_admission_json",
        anchor: "fs-roofline-evidence-admission-v2",
        mode: CitationFieldMode::PositiveCapable,
        authority_markers: &[
            concat!(
                "let (citation_",
                "eligible, admission_error) = run.evidence_admission();"
            ),
            "Self::Attested(run) => {",
            "(refusal.is_none(), refusal)",
        ],
        report_only_markers: &["Self::ReportOnly(run) => (false, run.admission_error())"],
    },
    CitableProducerSpec {
        path: "crates/fs-roofline/src/bin/roofline.rs",
        owner: "main",
        anchor: "fs-roofline-recorded-evidence-v2",
        mode: CitationFieldMode::PositiveCapable,
        authority_markers: &[
            concat!(
                "let (citation_",
                "eligible, admission_error) = run.evidence_admission();"
            ),
            "let recorded = match run.record(&ledger)",
            "let dependency_authority = load_dependency_authority(&args);",
            ".revalidate(&ledger, &current)",
            "dependency_authority_policy_receipt",
            concat!("let citable = citation_", "eligible && revalidated_fresh;"),
        ],
        report_only_markers: &["Self::ReportOnly(run) => (false, run.admission_error())"],
    },
    CitableProducerSpec {
        path: "crates/fs-feec/tests/perf_lane.rs",
        owner: "sum_factorized_attainment",
        anchor: "feec-gate",
        mode: CitationFieldMode::PositiveCapable,
        authority_markers: &[
            "configured_citable_ledger(",
            "classify_gate_admission(&snapshot, configuration_refusal)",
            "GateAdmission::Citable => (true, None)",
            "Ok(path) if !path.is_empty() && path != \":memory:\"",
            "record_external_perf_gate_at_path(",
            concat!("\\\"recorded\\\":{citation_", "eligible}"),
        ],
        report_only_markers: &["GateAdmission::ReportOnly(reason) => (false, Some(reason))"],
    },
    CitableProducerSpec {
        path: "crates/fs-fft/tests/perf_lane.rs",
        owner: "fft_attainment",
        anchor: "fft-gate",
        mode: CitationFieldMode::PositiveCapable,
        authority_markers: &[
            "configured_citable_ledger(",
            "classify_gate_admission(&snapshot, configuration_refusal)",
            "GateAdmission::Citable => (true, None)",
            "Ok(path) if !path.is_empty() && path != \":memory:\"",
            "record_external_perf_gate_at_path(",
            concat!("\\\"recorded\\\":{citation_", "eligible}"),
        ],
        report_only_markers: &["GateAdmission::ReportOnly(reason) => (false, Some(reason))"],
    },
];

#[derive(Debug, Clone, Copy)]
struct RustStringLiteral<'a> {
    start: usize,
    end: usize,
    content: &'a str,
}

fn char_literal_end(bytes: &[u8], start: usize) -> Option<usize> {
    let tail = core::str::from_utf8(bytes.get(start + 1..)?).ok()?;
    let first = tail.chars().next()?;
    if first != '\\' {
        let close = start + 1 + first.len_utf8();
        // A non-escaped Rust char contains exactly one Unicode scalar. If the
        // next byte is not the closing quote, this apostrophe begins a lifetime
        // or label (including Unicode XID spellings), not an opaque literal.
        return (bytes.get(close) == Some(&b'\'')).then_some(close + 1);
    }

    // Escaped chars have variable-width spellings (`\\xNN`, `\\u{...}`, and
    // escaped quotes). Retain the existing fail-closed newline boundary while
    // finding the first unescaped closing quote.
    let mut escaped = false;
    for (offset, byte) in bytes[start + 1..].iter().copied().enumerate() {
        let index = start + 1 + offset;
        if escaped {
            escaped = false;
        } else if byte == b'\\' {
            escaped = true;
        } else if byte == b'\'' {
            return Some(index + 1);
        } else if byte == b'\n' {
            return None;
        }
    }
    None
}

fn raw_string_open(bytes: &[u8], start: usize) -> Option<(usize, usize)> {
    if start > 0
        && bytes
            .get(start - 1)
            .is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
    {
        return None;
    }
    let mut cursor = start;
    if matches!(bytes.get(cursor), Some(b'b' | b'c')) {
        cursor += 1;
    }
    if bytes.get(cursor) != Some(&b'r') {
        return None;
    }
    cursor += 1;
    let hash_start = cursor;
    while bytes.get(cursor) == Some(&b'#') {
        cursor += 1;
    }
    (bytes.get(cursor) == Some(&b'"')).then_some((cursor, cursor - hash_start))
}

/// Extract Rust string literals while ignoring line/block comments and char
/// literals. Both cooked and raw strings are supported because a raw JSON
/// literal is just as capable of creating a new evidence producer.
fn rust_string_literals(source: &str) -> Result<Vec<RustStringLiteral<'_>>, String> {
    let bytes = source.as_bytes();
    let mut literals = Vec::new();
    let mut cursor = 0usize;
    while cursor < bytes.len() {
        if bytes.get(cursor..cursor + 2) == Some(b"//") {
            cursor = source[cursor..]
                .find('\n')
                .map_or(bytes.len(), |offset| cursor + offset + 1);
            continue;
        }
        if bytes.get(cursor..cursor + 2) == Some(b"/*") {
            let mut depth = 1usize;
            cursor += 2;
            while cursor < bytes.len() && depth > 0 {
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
                return Err("unterminated block comment while scanning Rust strings".to_string());
            }
            continue;
        }
        if bytes[cursor] == b'\''
            && let Some(end) = char_literal_end(bytes, cursor)
        {
            cursor = end;
            continue;
        }
        if let Some((quote, hashes)) = raw_string_open(bytes, cursor) {
            let content_start = quote + 1;
            let mut close = content_start;
            let end = loop {
                let Some(relative) = source[close..].find('"') else {
                    return Err("unterminated raw string while scanning producers".to_string());
                };
                let quote_end = close + relative;
                let suffix_end = quote_end + 1 + hashes;
                if suffix_end <= bytes.len()
                    && bytes[quote_end + 1..suffix_end]
                        .iter()
                        .all(|byte| *byte == b'#')
                {
                    break suffix_end;
                }
                close = quote_end + 1;
            };
            literals.push(RustStringLiteral {
                start: cursor,
                end,
                content: &source[content_start..end - 1 - hashes],
            });
            cursor = end;
            continue;
        }
        if bytes[cursor] == b'"' {
            let content_start = cursor + 1;
            let mut escaped = false;
            let mut end = None;
            for (offset, byte) in bytes[content_start..].iter().copied().enumerate() {
                let index = content_start + offset;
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
                return Err("unterminated cooked string while scanning producers".to_string());
            };
            literals.push(RustStringLiteral {
                start: cursor,
                end,
                content: &source[content_start..end - 1],
            });
            cursor = end;
            continue;
        }
        cursor += 1;
    }
    Ok(literals)
}

fn rust_offset_is_code(source: &str, offset: usize, literals: &[RustStringLiteral<'_>]) -> bool {
    let bytes = source.as_bytes();
    let mut cursor = 0usize;
    let mut literal_index = 0usize;
    while cursor <= offset && cursor < bytes.len() {
        while literals
            .get(literal_index)
            .is_some_and(|literal| literal.end <= cursor)
        {
            literal_index += 1;
        }
        if let Some(literal) = literals.get(literal_index)
            && literal.start == cursor
        {
            if offset < literal.end {
                return false;
            }
            cursor = literal.end;
            literal_index += 1;
            continue;
        }
        if bytes.get(cursor..cursor + 2) == Some(b"//") {
            let end = source[cursor..]
                .find('\n')
                .map_or(bytes.len(), |relative| cursor + relative + 1);
            if offset < end {
                return false;
            }
            cursor = end;
            continue;
        }
        if bytes.get(cursor..cursor + 2) == Some(b"/*") {
            let mut depth = 1usize;
            cursor += 2;
            while cursor < bytes.len() && depth > 0 {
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
            if offset < cursor || depth != 0 {
                return false;
            }
            continue;
        }
        if bytes[cursor] == b'\''
            && let Some(end) = char_literal_end(bytes, cursor)
        {
            if offset < end {
                return false;
            }
            cursor = end;
            continue;
        }
        cursor += 1;
    }
    cursor > offset
}

fn rust_declaration_start(
    source: &str,
    literals: &[RustStringLiteral<'_>],
    declaration: &str,
) -> Option<usize> {
    let mut line_start = 0usize;
    for line in source.split_inclusive('\n') {
        let leading = line
            .bytes()
            .take_while(|byte| matches!(*byte, b' ' | b'\t'))
            .count();
        let candidate = line_start + leading;
        let trimmed = &line[leading..];
        if let Some(after) = trimmed.strip_prefix(declaration)
            && after.as_bytes().first().is_some_and(|byte| {
                matches!(
                    *byte,
                    b':' | b'<' | b';' | b'{' | b' ' | b'\t' | b'\r' | b'\n'
                )
            })
            && rust_offset_is_code(source, candidate, literals)
        {
            return Some(candidate);
        }
        line_start += line.len();
    }
    None
}

fn declared_function_name(raw: &str) -> Option<String> {
    let mut line = raw.trim_start();
    if line.starts_with("//") || line.starts_with("/*") || line.starts_with('*') {
        return None;
    }
    if line.starts_with("pub(")
        && let Some(close) = line.find(')')
    {
        line = line[close + 1..].trim_start();
    } else if let Some(rest) = line.strip_prefix("pub ") {
        line = rest.trim_start();
    }
    for qualifier in ["async ", "const ", "unsafe "] {
        if let Some(rest) = line.strip_prefix(qualifier) {
            line = rest.trim_start();
        }
    }
    let rest = line.strip_prefix("fn ")?;
    let name: String = rest
        .chars()
        .take_while(|ch| ch.is_ascii_alphanumeric() || *ch == '_')
        .collect();
    (!name.is_empty()).then_some(name)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum RustOwnerScope {
    Module,
    Function(usize),
}

fn enclosing_function(source: &str, offset: usize) -> (String, RustOwnerScope) {
    let mut line_end = offset;
    loop {
        let line_start = source[..line_end].rfind('\n').map_or(0, |index| index + 1);
        if let Some(name) = declared_function_name(&source[line_start..line_end])
            && let Some(relative_open) = source[line_start..offset].find('{')
        {
            let open = line_start + relative_open;
            if matches!(rust_scope_contains(source, open, offset), Ok(true)) {
                return (name, RustOwnerScope::Function(line_start));
            }
        }
        if line_start == 0 {
            break;
        }
        line_end = line_start - 1;
    }
    ("<module>".to_string(), RustOwnerScope::Module)
}

fn matcher_only_literal(source: &str, offset: usize) -> bool {
    let line_start = source[..offset].rfind('\n').map_or(0, |index| index + 1);
    let prefix = source[line_start..offset].trim_end();
    [".contains(", ".starts_with(", ".ends_with("]
        .iter()
        .any(|matcher| prefix.ends_with(matcher))
}

fn parser_key_literal(source: &str, literal: RustStringLiteral<'_>) -> bool {
    literal.content == CITATION_FIELD_NAME && source[literal.end..].trim_start().starts_with("=>")
}

fn literal_is_citation_field(literal: RustStringLiteral<'_>) -> bool {
    if literal.content == CITATION_FIELD_NAME {
        return true;
    }
    let compact: String = literal
        .content
        .chars()
        .filter(|ch| !ch.is_whitespace())
        .collect();
    let escaped_key = format!("\\\"{CITATION_FIELD_NAME}\\\":");
    let raw_key = format!("\"{CITATION_FIELD_NAME}\":");
    compact.contains(&escaped_key) || compact.contains(&raw_key)
}

/// The scanner's own protected-name lexicon and allowlist deliberately split
/// the field name so the guard does not inventory its policy data as an output
/// sink. Only this declaration region is exempt; executable xtask functions
/// remain subject to the same producer scan as every other Rust source.
#[derive(Debug, Clone, Copy)]
struct CitableGuardMetadataRanges {
    field: (usize, usize),
    allowlist: (usize, usize),
}

fn citable_guard_metadata_ranges(
    path: &str,
    source: &str,
    literals: &[RustStringLiteral<'_>],
) -> Option<CitableGuardMetadataRanges> {
    if path != "xtask/src/main.rs" {
        return None;
    }
    let field_start = rust_declaration_start(source, literals, "const CITATION_FIELD_NAME")?;
    let allowlist_start =
        rust_declaration_start(source, literals, "const CITABLE_PRODUCER_ALLOWLIST")?;
    let struct_start = rust_declaration_start(source, literals, "struct RustStringLiteral")?;
    if !(field_start < allowlist_start && allowlist_start < struct_start) {
        return None;
    }
    let field_end = source[field_start..allowlist_start]
        .find(';')
        .map(|relative| field_start + relative + 1)?;
    let allowlist_end = source[allowlist_start..struct_start]
        .find("];")
        .map(|relative| allowlist_start + relative + 2)?;
    Some(CitableGuardMetadataRanges {
        field: (field_start, field_end),
        allowlist: (allowlist_start, allowlist_end),
    })
}

fn citable_guard_metadata_literal(
    source: &str,
    literal: RustStringLiteral<'_>,
    ranges: Option<CitableGuardMetadataRanges>,
) -> bool {
    let Some(ranges) = ranges else {
        return false;
    };
    ((ranges.field.0..ranges.field.1).contains(&literal.start)
        || (ranges.allowlist.0..ranges.allowlist.1).contains(&literal.start))
        && matches!(
            enclosing_function(source, literal.start).1,
            RustOwnerScope::Module
        )
}

/// Conservative per-function state for the field's fixed semantic seam:
/// `citation_` + `eligible`. Seeing both halves in distinct non-consumer
/// literals is enough to inventory a positive-capable dynamic construction;
/// declaration order does not matter.
#[derive(Debug, Clone, Copy, Default)]
struct CitationFragmentState<'a> {
    prefix: Option<RustStringLiteral<'a>>,
    suffix: Option<RustStringLiteral<'a>>,
}

fn literal_has_dynamic_citation_fragments(
    content: &str,
    citation_prefix: &str,
    citation_suffix: &str,
) -> bool {
    if !content.contains(citation_prefix) || !content.contains(citation_suffix) {
        return false;
    }
    if content.contains(CITATION_FIELD_NAME) {
        // Remove every complete spelling first. This keeps ordinary diagnostic
        // repetitions and format captures such as `{citation_eligible}` from
        // masquerading as split producers, while an unmatched extra half
        // remains visible and fail-closed.
        let residual = content.replace(CITATION_FIELD_NAME, "");
        residual.contains(citation_prefix) || residual.contains(citation_suffix)
    } else {
        true
    }
}

/// Whether `offset` is still inside the braced scope beginning at `open`.
/// The small lexer mirrors `rust_string_literals`: braces in comments,
/// strings, raw strings, and char literals do not affect the scope depth.
fn rust_scope_contains(source: &str, open: usize, offset: usize) -> Result<bool, String> {
    let bytes = source.as_bytes();
    let mut cursor = open;
    let mut depth = 0usize;
    while cursor < offset {
        if bytes.get(cursor..cursor + 2) == Some(b"//") {
            cursor = source[cursor..]
                .find('\n')
                .map_or(offset, |relative| (cursor + relative + 1).min(offset));
            continue;
        }
        if bytes.get(cursor..cursor + 2) == Some(b"/*") {
            let mut comment_depth = 1usize;
            cursor += 2;
            while cursor < offset && comment_depth > 0 {
                if bytes.get(cursor..cursor + 2) == Some(b"/*") {
                    comment_depth += 1;
                    cursor += 2;
                } else if bytes.get(cursor..cursor + 2) == Some(b"*/") {
                    comment_depth -= 1;
                    cursor += 2;
                } else {
                    cursor += 1;
                }
            }
            if comment_depth != 0 {
                return Err("unterminated block comment while finding test scope".to_string());
            }
            continue;
        }
        if bytes[cursor] == b'\''
            && let Some(end) = char_literal_end(bytes, cursor)
        {
            cursor = end.min(offset);
            continue;
        }
        if let Some((quote, hashes)) = raw_string_open(bytes, cursor) {
            let mut close = quote + 1;
            let end = loop {
                let Some(relative) = source[close..].find('"') else {
                    return Err("unterminated raw string while finding test scope".to_string());
                };
                let quote_end = close + relative;
                let suffix_end = quote_end + 1 + hashes;
                if suffix_end <= bytes.len()
                    && bytes[quote_end + 1..suffix_end]
                        .iter()
                        .all(|byte| *byte == b'#')
                {
                    break suffix_end;
                }
                close = quote_end + 1;
            };
            cursor = end.min(offset);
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
                return Err("unterminated cooked string while finding test scope".to_string());
            };
            cursor = end.min(offset);
            continue;
        }
        match bytes[cursor] {
            b'{' => depth += 1,
            b'}' => {
                let Some(next) = depth.checked_sub(1) else {
                    return Ok(false);
                };
                depth = next;
                if depth == 0 {
                    return Ok(false);
                }
            }
            _ => {}
        }
        cursor += 1;
    }
    Ok(depth > 0)
}

fn cfg_test_only_literal(source: &str, offset: usize) -> Result<bool, String> {
    let mut search_end = offset;
    while let Some(attribute) = source[..search_end].rfind("#[cfg(test)]") {
        let after_attribute = &source[attribute + "#[cfg(test)]".len()..offset];
        let Some(module) = after_attribute.find("mod tests") else {
            search_end = attribute;
            continue;
        };
        let after_module = attribute + "#[cfg(test)]".len() + module + "mod tests".len();
        let Some(relative_open) = source[after_module..offset].find('{') else {
            search_end = attribute;
            continue;
        };
        let open = after_module + relative_open;
        if rust_scope_contains(source, open, offset)? {
            return Ok(true);
        }
        search_end = attribute;
    }
    Ok(false)
}

fn citation_field_mode(source: &str, literal: RustStringLiteral<'_>) -> CitationFieldMode {
    let compact: String = literal
        .content
        .chars()
        .filter(|ch| !ch.is_whitespace())
        .collect();
    let escaped_false = format!("\\\"{CITATION_FIELD_NAME}\\\":false");
    let raw_false = format!("\"{CITATION_FIELD_NAME}\":false");
    let field_call_is_false = literal.content == CITATION_FIELD_NAME
        && source[literal.end..].trim_start().starts_with(", &false");
    if compact.contains(&escaped_false) || compact.contains(&raw_false) || field_call_is_false {
        CitationFieldMode::ReportOnlyFalse
    } else {
        CitationFieldMode::PositiveCapable
    }
}

fn scan_citable_producer_source(
    path: &str,
    source: &str,
) -> Result<Vec<CitationFieldOccurrence>, String> {
    let mut occurrences = Vec::new();
    let mut fragment_states = BTreeMap::<RustOwnerScope, CitationFragmentState<'_>>::new();
    let (citation_prefix, citation_suffix) = CITATION_FIELD_NAME.split_at(CITATION_FIELD_SEAM);
    let literals = rust_string_literals(source)?;
    let guard_metadata = citable_guard_metadata_ranges(path, source, &literals);
    for literal in literals {
        if matcher_only_literal(source, literal.start)
            || parser_key_literal(source, literal)
            || cfg_test_only_literal(source, literal.start)?
            || citable_guard_metadata_literal(source, literal, guard_metadata)
        {
            continue;
        }
        let (owner, owner_scope) = enclosing_function(source, literal.start);
        let dynamic_fragments = literal_has_dynamic_citation_fragments(
            literal.content,
            citation_prefix,
            citation_suffix,
        );
        if literal_is_citation_field(literal) {
            occurrences.push(CitationFieldOccurrence {
                path: path.to_string(),
                owner: owner.clone(),
                anchor_text: literal.content.to_string(),
                mode: citation_field_mode(source, literal),
                line: source[..literal.start]
                    .bytes()
                    .filter(|byte| *byte == b'\n')
                    .count()
                    + 1,
            });
            if dynamic_fragments {
                occurrences.push(CitationFieldOccurrence {
                    path: path.to_string(),
                    owner,
                    anchor_text: CITATION_FIELD_NAME.to_string(),
                    mode: CitationFieldMode::PositiveCapable,
                    line: source[..literal.start]
                        .bytes()
                        .filter(|byte| *byte == b'\n')
                        .count()
                        + 1,
                });
            }
            continue;
        }

        let state = fragment_states.entry(owner_scope).or_default();
        // A diagnostic or parser message may spell the whole vocabulary in
        // one CONTIGUOUS literal without emitting it as a field. Noncontiguous
        // halves inside one literal can be split and rejoined dynamically, so
        // they are themselves a positive-capable occurrence.
        if dynamic_fragments {
            occurrences.push(CitationFieldOccurrence {
                path: path.to_string(),
                owner,
                anchor_text: CITATION_FIELD_NAME.to_string(),
                mode: CitationFieldMode::PositiveCapable,
                line: source[..literal.start]
                    .bytes()
                    .filter(|byte| *byte == b'\n')
                    .count()
                    + 1,
            });
            continue;
        }
        let has_prefix = literal.content.contains(citation_prefix);
        let has_suffix = literal.content.contains(citation_suffix);
        if has_prefix && has_suffix {
            continue;
        }
        if state.prefix.is_none() && has_prefix {
            state.prefix = Some(literal);
        }
        if state.suffix.is_none() && has_suffix {
            state.suffix = Some(literal);
        }
        if let (Some(prefix), Some(suffix)) = (state.prefix, state.suffix) {
            state.prefix = None;
            state.suffix = None;
            let start = if prefix.start <= suffix.start {
                prefix
            } else {
                suffix
            };
            occurrences.push(CitationFieldOccurrence {
                path: path.to_string(),
                owner,
                anchor_text: CITATION_FIELD_NAME.to_string(),
                // A fragmented construction cannot earn the direct
                // literal's fixed-false classification: dynamic use is
                // conservatively positive-capable.
                mode: CitationFieldMode::PositiveCapable,
                line: source[..start.start]
                    .bytes()
                    .filter(|byte| *byte == b'\n')
                    .count()
                    + 1,
            });
        }
    }
    Ok(occurrences)
}

#[allow(clippy::too_many_lines)] // exact five-sink inventory + authority/report-only proofs
fn audit_citable_producer_sources(sources: &BTreeMap<String, String>) -> Vec<Violation> {
    let mut violations = Vec::new();
    let mut occurrences = Vec::new();
    for (path, source) in sources {
        match scan_citable_producer_source(path, source) {
            Ok(found) => occurrences.extend(found),
            Err(error) => violations.push(Violation {
                check: CITABLE_PRODUCER_CHECK,
                crate_name: path.clone(),
                detail: format!("cannot exhaustively scan {path}: {error}"),
            }),
        }
    }

    let mut matched = vec![0usize; occurrences.len()];
    for spec in CITABLE_PRODUCER_ALLOWLIST {
        let matching: Vec<usize> = occurrences
            .iter()
            .enumerate()
            .filter(|(_, occurrence)| {
                occurrence.path == spec.path
                    && occurrence.owner == spec.owner
                    && occurrence.mode == spec.mode
                    && occurrence.anchor_text.contains(spec.anchor)
            })
            .map(|(index, _)| index)
            .collect();
        match matching.as_slice() {
            [_] => {}
            [] => violations.push(Violation {
                check: CITABLE_PRODUCER_CHECK,
                crate_name: spec.path.to_string(),
                detail: format!(
                    "audited {} sink {}#{} (anchor {:?}) is missing, moved, or changed mode; update the authority proof and allowlist together",
                    spec.mode.name(),
                    spec.path,
                    spec.owner,
                    spec.anchor,
                ),
            }),
            _ => violations.push(Violation {
                check: CITABLE_PRODUCER_CHECK,
                crate_name: spec.path.to_string(),
                detail: format!(
                    "audited sink {}#{} (anchor {:?}) occurs {} times; every producer needs a distinct reviewed allowlist row",
                    spec.path,
                    spec.owner,
                    spec.anchor,
                    matching.len(),
                ),
            }),
        }
        for index in matching {
            matched[index] += 1;
        }

        let Some(source) = sources.get(spec.path) else {
            continue;
        };
        for marker in spec.authority_markers {
            if !source.contains(marker) {
                violations.push(Violation {
                    check: CITABLE_PRODUCER_CHECK,
                    crate_name: spec.path.to_string(),
                    detail: format!(
                        "audited sink {}#{} lost authority marker {:?}; positive citation output must remain downstream of admitted authority and durable recording",
                        spec.path, spec.owner, marker,
                    ),
                });
            }
        }
        for marker in spec.report_only_markers {
            if !source.contains(marker) {
                violations.push(Violation {
                    check: CITABLE_PRODUCER_CHECK,
                    crate_name: spec.path.to_string(),
                    detail: format!(
                        "audited sink {}#{} lost report-only marker {:?}; candidate/refused paths must serialize a fixed false citation state",
                        spec.path, spec.owner, marker,
                    ),
                });
            }
        }
    }

    for (occurrence, match_count) in occurrences.iter().zip(matched) {
        if match_count == 1 {
            continue;
        }
        let classification = if occurrence.mode == CitationFieldMode::ReportOnlyFalse {
            "this fixed-false serializer cannot make a positive claim, but must still be explicitly audited"
        } else {
            "a positive-capable producer must be downstream of admitted authority and durable recording"
        };
        violations.push(Violation {
            check: CITABLE_PRODUCER_CHECK,
            crate_name: occurrence.path.clone(),
            detail: format!(
                "unexpected {} citation field at {}:{} in fn {}: {classification}; add a precise path/function/schema allowlist row only after reviewing both positive and report-only branches",
                occurrence.mode.name(),
                occurrence.path,
                occurrence.line,
                occurrence.owner,
            ),
        });
    }
    violations
}

/// Scan every repository-owned Rust source root directly. This deliberately
/// does not ask Git for a file list: a newly-created source file enters the
/// inventory immediately, before it can be staged or committed.
fn workspace_rust_sources(root: &Path) -> Result<BTreeMap<String, String>, String> {
    workspace_inventory_sources(root, &["rs"])
}

fn workspace_inventory_sources(
    root: &Path,
    extensions: &[&str],
) -> Result<BTreeMap<String, String>, String> {
    let roots = ["crates", "tools", "xtask"].map(|directory| root.join(directory));
    let mut stack = Vec::from(roots);
    let mut paths = Vec::new();
    let mut directory_count = stack.len();
    let mut entry_count = 0usize;
    while let Some(directory) = stack.pop() {
        let metadata = std::fs::symlink_metadata(&directory)
            .map_err(|error| format!("cannot inspect {}: {error}", directory.display()))?;
        if metadata.file_type().is_symlink() {
            return Err(format!(
                "refusing symlinked Rust-source inventory root {}",
                directory.display()
            ));
        }
        let entries = std::fs::read_dir(&directory)
            .map_err(|error| format!("cannot read {}: {error}", directory.display()))?;
        let mut entries = entries
            .map(|entry| {
                casual_increment_bounded_count(
                    &mut entry_count,
                    CASUAL_MAX_INVENTORY_ENTRIES,
                    "Rust-source inventory entry",
                )?;
                entry.map_err(|error| format!("cannot enumerate {}: {error}", directory.display()))
            })
            .collect::<Result<Vec<_>, String>>()?;
        entries.sort_by_key(std::fs::DirEntry::file_name);
        for entry in entries {
            let path = entry.path();
            let file_type = entry
                .file_type()
                .map_err(|error| format!("cannot inspect {}: {error}", path.display()))?;
            if file_type.is_symlink() {
                return Err(format!(
                    "refusing symlink under Rust-source inventory roots: {}",
                    path.display()
                ));
            }
            if file_type.is_dir() {
                // The only excluded build root is the repository-level
                // `target/`, which is outside these three explicitly-owned
                // source roots. A directory merely named `target` below a
                // source root is ordinary source and must be inventoried.
                casual_increment_bounded_count(
                    &mut directory_count,
                    CASUAL_MAX_INVENTORY_DIRECTORIES,
                    "Rust-source inventory directory",
                )?;
                stack.push(path);
            } else if file_type.is_file()
                && path
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| extensions.contains(&ext))
            {
                if paths.len() == CASUAL_MAX_SOURCE_FILES {
                    return Err(format!(
                        "Rust-source inventory exceeds the {CASUAL_MAX_SOURCE_FILES}-file audit cap"
                    ));
                }
                paths.push(path);
            }
        }
    }
    paths.sort();

    let mut sources = BTreeMap::new();
    let mut total_bytes = 0usize;
    for path in paths {
        let relative = casual_inventory_relative(root, &path)?;
        let remaining = CASUAL_MAX_SOURCE_BYTES
            .checked_sub(total_bytes)
            .ok_or_else(|| "Rust-source inventory byte count overflowed".to_string())?;
        let source = casual_read_bounded_utf8(&path, remaining, "Rust source")
            .map_err(|error| format!("cannot read Rust source {relative}: {error}"))?;
        total_bytes = total_bytes
            .checked_add(source.len())
            .ok_or_else(|| "Rust-source inventory byte count overflowed".to_string())?;
        if total_bytes > CASUAL_MAX_SOURCE_BYTES {
            return Err(format!(
                "Rust-source inventory exceeds the {CASUAL_MAX_SOURCE_BYTES}-byte audit cap"
            ));
        }
        if sources.insert(relative.clone(), source).is_some() {
            return Err(format!(
                "multiple filesystem paths collapse to Rust-source inventory key {relative}"
            ));
        }
    }
    Ok(sources)
}

fn casual_inventory_relative(root: &Path, path: &Path) -> Result<String, String> {
    let relative = path
        .strip_prefix(root)
        .map_err(|error| format!("{} escaped workspace root: {error}", path.display()))?;
    let mut components = Vec::new();
    for component in relative.components() {
        match component {
            Component::CurDir => {}
            Component::Normal(component) => {
                let component = component.to_str().ok_or_else(|| {
                    format!(
                        "refusing non-UTF-8 inventory path component in {}",
                        path.display()
                    )
                })?;
                if component.contains('\\') {
                    return Err(format!(
                        "refusing backslash-bearing inventory path component {component:?} in {}; portable graph identity would be ambiguous",
                        path.display()
                    ));
                }
                components.push(component);
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!(
                    "{} is not a normalized workspace-relative inventory path",
                    path.display()
                ));
            }
        }
    }
    if components.is_empty() {
        return Err(format!(
            "{} does not name an entry below the workspace root",
            path.display()
        ));
    }
    Ok(components.join("/"))
}

fn casual_read_bounded_utf8(path: &Path, limit: usize, kind: &str) -> Result<String, String> {
    let file = std::fs::File::open(path)
        .map_err(|error| format!("cannot open {}: {error}", path.display()))?;
    let metadata = file
        .metadata()
        .map_err(|error| format!("cannot inspect {}: {error}", path.display()))?;
    if !metadata.is_file() {
        return Err(format!("{} is not a regular file", path.display()));
    }
    let advertised = usize::try_from(metadata.len()).map_err(|_| {
        format!(
            "{kind} {} length does not fit the host address space",
            path.display()
        )
    })?;
    if advertised > limit {
        return Err(format!(
            "{kind} {} exceeds the remaining {limit}-byte audit budget",
            path.display()
        ));
    }

    // Metadata is only a preflight: the file may grow between stat and read.
    // Limit the reader itself to one byte beyond the remaining budget so that
    // a concurrent replacement/growth race still refuses before unbounded
    // allocation or I/O.
    let read_limit = u64::try_from(limit).unwrap_or(u64::MAX).saturating_add(1);
    let mut source = String::with_capacity(advertised);
    file.take(read_limit)
        .read_to_string(&mut source)
        .map_err(|error| format!("cannot read {} as UTF-8: {error}", path.display()))?;
    if source.len() > limit {
        return Err(format!(
            "{kind} {} grew beyond the remaining {limit}-byte audit budget while being read",
            path.display()
        ));
    }
    Ok(source)
}

fn check_citable_producers(root: &Path) -> Vec<Violation> {
    match workspace_rust_sources(root) {
        Ok(sources) => audit_citable_producer_sources(&sources),
        Err(detail) => vec![Violation {
            check: CITABLE_PRODUCER_CHECK,
            crate_name: "<repo>".to_string(),
            detail,
        }],
    }
}

// ---------------------------------------------------------------------------
// No-casual-print policy (bead i94v.7.3.3). Process output is data: core
// libraries return typed values/events while CLI binaries own presentation.
// ---------------------------------------------------------------------------

const CASUAL_PRINT_CHECK: &str = "casual-print";
const CASUAL_MAX_SOURCE_FILES: usize = 65_536;
const CASUAL_MAX_SOURCE_BYTES: usize = 1024 * 1024 * 1024;
const CASUAL_MAX_MANIFEST_BYTES: usize = 1024 * 1024;
const CASUAL_MAX_INVENTORY_DIRECTORIES: usize = 65_536;
const CASUAL_MAX_INVENTORY_ENTRIES: usize = 524_288;
const CASUAL_MAX_PACKAGE_ENTRIES: usize = 16_384;
const CASUAL_MAX_TOKENS_PER_SOURCE: usize = 2_000_000;
const CASUAL_MAX_TOTAL_TOKENS: usize = 128_000_000;
const CASUAL_MAX_REACHABLE_SOURCES: usize = 65_536;
const CASUAL_MAX_MODULE_EDGES: usize = 65_536;
const CASUAL_MAX_MODULE_DEPTH: usize = 1_024;
const CASUAL_MAX_PORTABLE_PATH_BYTES: usize = 16 * 1_024;
const CASUAL_MAX_DIAGNOSTICS: usize = 256;
const CASUAL_MAX_TOML_DEPTH: usize = 128;
const CASUAL_MAX_TOML_STATEMENTS: usize = 65_536;
const CASUAL_MAX_USE_NESTING: usize = 256;
const CASUAL_MAX_USE_DECLARATIONS: usize = 65_536;
const CASUAL_MAX_USE_LEAVES: usize = 65_536;
const CASUAL_MAX_USE_SEGMENTS: usize = 262_144;
const CASUAL_MAX_USE_BYTES: usize = 8 * 1024 * 1024;
const CASUAL_MAX_USE_EDGES: usize = 524_288;
const CASUAL_MAX_USE_WORK: usize = 2_000_000;
const CASUAL_MAX_EXPANSION_POINTS: usize = 65_536;

fn casual_increment_bounded_count(
    count: &mut usize,
    limit: usize,
    kind: &str,
) -> Result<(), String> {
    if *count >= limit {
        return Err(format!("{kind} count exceeds the {limit}-entry audit cap"));
    }
    *count = count
        .checked_add(1)
        .ok_or_else(|| format!("{kind} count overflowed"))?;
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct CasualPrintAllowance {
    path: &'static str,
    owner: &'static str,
    invocation_anchors: &'static [&'static str],
    reason: &'static str,
}

/// Pre-policy structured emitters. Each allowance names one unique function
/// body and its exact normalized macro invocations. A duplicate same-named
/// owner, added invocation, changed macro, or changed argument token stream
/// invalidates the whole allowance instead of inheriting it.
const CASUAL_PRINT_ALLOWLIST: &[CasualPrintAllowance] = &[
    CasualPrintAllowance {
        path: "crates/fs-casebook/src/lib.rs",
        owner: "run",
        invocation_anchors: &[
            r#"::std::println!("{}",record.json_line())"#,
            r#"::std::println!("{}",replay_record.json_line())"#,
            r#"::std::println!("{}",disagreement.json_line())"#,
        ],
        reason: "legacy casebook JSONL harness emitter",
    },
    CasualPrintAllowance {
        path: "crates/fs-propcheck/src/lib.rs",
        owner: "check_structured",
        invocation_anchors: &[r#"::std::println!("{failure_row}")"#],
        reason: "legacy failing-counterexample JSONL harness emitter",
    },
    CasualPrintAllowance {
        path: "crates/fs-vskeleton/src/lib.rs",
        owner: "emit",
        invocation_anchors: &[r#"::std::eprintln!("{}",e.to_jsonl())"#],
        reason: "legacy fs-obs JSONL application adapter",
    },
];

#[derive(Debug, Clone, PartialEq, Eq)]
struct CasualPrintOccurrence {
    path: String,
    owner: String,
    owner_start: Option<usize>,
    macro_name: String,
    invocation_anchor: String,
    alias_of: Option<String>,
    in_macro_tokens: bool,
    line: usize,
}

#[derive(Debug, Clone, Default)]
struct CasualPrintScan {
    occurrences: Vec<CasualPrintOccurrence>,
    function_starts: BTreeMap<String, Vec<usize>>,
    authority_hazards: Vec<(usize, String)>,
}

#[derive(Debug, Clone, Copy)]
struct CasualRustToken<'a> {
    start: usize,
    text: &'a str,
}

#[derive(Debug, Clone)]
struct CasualFunctionScope {
    name: String,
    declaration_start: usize,
    open: usize,
    close: usize,
}

fn casual_path_literal(token: &str) -> Result<String, String> {
    let bytes = token.as_bytes();
    if token.starts_with('r')
        && let Some((quote, hashes)) = raw_string_open(bytes, 0)
    {
        let close = bytes
            .len()
            .checked_sub(hashes + 1)
            .ok_or_else(|| "truncated raw #[path] literal".to_string())?;
        if bytes.get(close) != Some(&b'"') || !bytes[close + 1..].iter().all(|byte| *byte == b'#') {
            return Err("malformed raw #[path] literal".to_string());
        }
        if close.saturating_sub(quote + 1) > CASUAL_MAX_PORTABLE_PATH_BYTES {
            return Err(format!(
                "#[path] literal exceeds the {CASUAL_MAX_PORTABLE_PATH_BYTES}-byte portable-path cap"
            ));
        }
        return Ok(token[quote + 1..close].to_string());
    }
    if bytes.first() != Some(&b'"') || bytes.last() != Some(&b'"') {
        return Err("#[path] requires a cooked or raw UTF-8 string literal".to_string());
    }

    let mut output = String::new();
    let mut characters = token[1..token.len() - 1].chars();
    while let Some(character) = characters.next() {
        if character != '\\' {
            output.push(character);
            if output.len() > CASUAL_MAX_PORTABLE_PATH_BYTES {
                return Err(format!(
                    "#[path] literal exceeds the {CASUAL_MAX_PORTABLE_PATH_BYTES}-byte portable-path cap"
                ));
            }
            continue;
        }
        let escaped = characters
            .next()
            .ok_or_else(|| "truncated escape in #[path] literal".to_string())?;
        match escaped {
            '\\' => output.push('\\'),
            '"' => output.push('"'),
            '\'' => output.push('\''),
            'n' => output.push('\n'),
            'r' => output.push('\r'),
            't' => output.push('\t'),
            '0' => output.push('\0'),
            'x' => {
                let high = characters
                    .next()
                    .and_then(|digit| digit.to_digit(16))
                    .ok_or_else(|| "invalid \\x escape in #[path] literal".to_string())?;
                let low = characters
                    .next()
                    .and_then(|digit| digit.to_digit(16))
                    .ok_or_else(|| "invalid \\x escape in #[path] literal".to_string())?;
                let value = high * 16 + low;
                if value > 0x7f {
                    return Err("non-ASCII \\x escape in #[path] literal".to_string());
                }
                output.push(char::from_u32(value).expect("ASCII escape is a scalar"));
            }
            'u' => {
                if characters.next() != Some('{') {
                    return Err("invalid \\u escape in #[path] literal".to_string());
                }
                let mut value = 0_u32;
                let mut digits = 0_u8;
                loop {
                    let digit = characters
                        .next()
                        .ok_or_else(|| "unterminated \\u escape in #[path] literal".to_string())?;
                    if digit == '}' {
                        break;
                    }
                    let digit = digit
                        .to_digit(16)
                        .ok_or_else(|| "invalid \\u escape in #[path] literal".to_string())?;
                    value = value
                        .checked_mul(16)
                        .and_then(|value| value.checked_add(digit))
                        .ok_or_else(|| "overflowing \\u escape in #[path] literal".to_string())?;
                    digits = digits.saturating_add(1);
                    if digits > 6 {
                        return Err("overlong \\u escape in #[path] literal".to_string());
                    }
                }
                if digits == 0 {
                    return Err("empty \\u escape in #[path] literal".to_string());
                }
                output.push(
                    char::from_u32(value)
                        .ok_or_else(|| "non-scalar \\u escape in #[path] literal".to_string())?,
                );
            }
            _ => {
                return Err(format!("unsupported escape \\{escaped} in #[path] literal"));
            }
        }
        if output.len() > CASUAL_MAX_PORTABLE_PATH_BYTES {
            return Err(format!(
                "#[path] literal exceeds the {CASUAL_MAX_PORTABLE_PATH_BYTES}-byte portable-path cap"
            ));
        }
    }
    Ok(output)
}

fn casual_normalized_inclusion(source_path: &str, literal: &str) -> Result<String, String> {
    if literal.contains('\\') {
        return Err(format!(
            "#[path] `{literal}` contains a backslash; portable source identity requires `/` separators"
        ));
    }
    if literal.starts_with('/') {
        return Err(format!("#[path] `{literal}` must be workspace-relative"));
    }

    let mut normalized = source_path
        .rsplit_once('/')
        .map_or_else(Vec::new, |(parent, _)| {
            parent.split('/').map(str::to_string).collect()
        });
    for component in literal.split('/') {
        match component {
            "" | "." => {}
            ".." => {
                if normalized.pop().is_none() {
                    return Err(format!("#[path] `{literal}` escapes the workspace root"));
                }
            }
            component => normalized.push(component.to_string()),
        }
    }
    let normalized = normalized.join("/");
    if normalized.len() > CASUAL_MAX_PORTABLE_PATH_BYTES {
        return Err(format!(
            "#[path] `{literal}` resolves beyond the {CASUAL_MAX_PORTABLE_PATH_BYTES}-byte portable-path cap"
        ));
    }
    Ok(normalized)
}

fn casual_identifier_start(character: char) -> bool {
    character == '_'
        || character.is_alphabetic()
        // Unicode's Other_ID_Start set is part of XID_Start but is not
        // uniformly covered by `char::is_alphabetic`. Keep the complete
        // stable set explicit so valid Rust identifiers are not split.
        || matches!(character, '\u{1885}' | '\u{1886}' | '\u{2118}' | '\u{212e}' | '\u{309b}' | '\u{309c}')
}

fn casual_identifier_continue(character: char) -> bool {
    character == '_'
        || character.is_alphanumeric()
        // Rust uses Unicode XID_Continue. `std` does not expose that table, so
        // conservatively retain non-ASCII continuation scalars (combining
        // marks and join controls included) inside one token. ASCII Rust
        // punctuation remains a hard token boundary.
        || (!character.is_ascii() && !character.is_whitespace() && !character.is_control())
}

fn casual_token_is_identifier(token: &str) -> bool {
    let mut characters = token.chars();
    characters.next().is_some_and(casual_identifier_start)
        && characters.all(casual_identifier_continue)
}

fn casual_identifier_at<'source>(
    tokens: &[CasualRustToken<'source>],
    index: usize,
) -> Option<(&'source str, usize)> {
    if tokens.get(index)?.text == "r"
        && tokens.get(index + 1).is_some_and(|token| token.text == "#")
        && tokens
            .get(index + 2)
            .is_some_and(|token| casual_token_is_identifier(token.text))
    {
        Some((tokens[index + 2].text, index + 3))
    } else {
        casual_token_is_identifier(tokens[index].text).then_some((tokens[index].text, index + 1))
    }
}

fn casual_authority_identifier(identifier: &str, kind: &str, path: &str) -> Result<(), String> {
    if identifier.is_ascii() {
        Ok(())
    } else {
        Err(format!(
            "{path} uses non-ASCII {kind} identifier {identifier:?}; Rust applies compiler-pinned NFC/XID normalization, and this zero-dependency scanner refuses authority-bearing Unicode names until it ships the same pinned normalizer"
        ))
    }
}

#[allow(clippy::too_many_lines)] // one fail-closed lexer keeps every trivia/string boundary aligned
fn casual_rust_tokens(source: &str) -> Result<Vec<CasualRustToken<'_>>, String> {
    let bytes = source.as_bytes();
    let mut tokens = Vec::new();
    macro_rules! push_token {
        ($token:expr) => {{
            if tokens.len() == CASUAL_MAX_TOKENS_PER_SOURCE {
                return Err(format!(
                    "source exceeds the {CASUAL_MAX_TOKENS_PER_SOURCE}-token audit cap"
                ));
            }
            tokens.push($token);
        }};
    }
    let mut cursor = 0usize;
    while cursor < bytes.len() {
        if bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
            continue;
        }
        if bytes.get(cursor..cursor + 2) == Some(b"//") {
            cursor = source[cursor..]
                .find('\n')
                .map_or(bytes.len(), |relative| cursor + relative + 1);
            continue;
        }
        if bytes.get(cursor..cursor + 2) == Some(b"/*") {
            let mut depth = 1usize;
            cursor += 2;
            while cursor < bytes.len() && depth > 0 {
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
                return Err("unterminated block comment while scanning casual output".to_string());
            }
            continue;
        }
        if let Some((quote, hashes)) = raw_string_open(bytes, cursor) {
            let mut close = quote + 1;
            let end = loop {
                let Some(relative) = source[close..].find('"') else {
                    return Err("unterminated raw string while scanning casual output".to_string());
                };
                let quote_end = close + relative;
                let suffix_end = quote_end + 1 + hashes;
                if suffix_end <= bytes.len()
                    && bytes[quote_end + 1..suffix_end]
                        .iter()
                        .all(|byte| *byte == b'#')
                {
                    break suffix_end;
                }
                close = quote_end + 1;
            };
            push_token!(CasualRustToken {
                start: cursor,
                text: &source[cursor..end],
            });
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
                return Err("unterminated cooked string while scanning casual output".to_string());
            };
            push_token!(CasualRustToken {
                start: cursor,
                text: &source[cursor..end],
            });
            cursor = end;
            continue;
        }
        if bytes[cursor] == b'\''
            && let Some(end) = char_literal_end(bytes, cursor)
        {
            push_token!(CasualRustToken {
                start: cursor,
                text: &source[cursor..end],
            });
            cursor = end;
            continue;
        }
        let first = source[cursor..]
            .chars()
            .next()
            .expect("cursor remains inside source");
        if casual_identifier_start(first) {
            let start = cursor;
            cursor += first.len_utf8();
            while cursor < bytes.len() {
                let character = source[cursor..]
                    .chars()
                    .next()
                    .expect("cursor remains inside source");
                if !casual_identifier_continue(character) {
                    break;
                }
                cursor += character.len_utf8();
            }
            push_token!(CasualRustToken {
                start,
                text: &source[start..cursor],
            });
            continue;
        }
        let width = source[cursor..]
            .chars()
            .next()
            .expect("cursor remains inside source")
            .len_utf8();
        push_token!(CasualRustToken {
            start: cursor,
            text: &source[cursor..cursor + width],
        });
        cursor += width;
    }
    Ok(tokens)
}

fn casual_delimiter_pairs(tokens: &[CasualRustToken<'_>]) -> Result<Vec<Option<usize>>, String> {
    let mut pairs = vec![None; tokens.len()];
    let mut stack = Vec::<(&str, usize)>::new();
    for (index, token) in tokens.iter().enumerate() {
        match token.text {
            "(" | "[" | "{" => stack.push((token.text, index)),
            ")" | "]" | "}" => {
                let Some((open, open_index)) = stack.pop() else {
                    return Err(format!(
                        "unmatched closing delimiter {} at byte {}",
                        token.text, token.start
                    ));
                };
                let expected = match open {
                    "(" => ")",
                    "[" => "]",
                    "{" => "}",
                    _ => unreachable!("only opening delimiters enter the stack"),
                };
                if token.text != expected {
                    return Err(format!(
                        "mismatched delimiter {open} ... {} at byte {}",
                        token.text, token.start
                    ));
                }
                pairs[open_index] = Some(index);
                pairs[index] = Some(open_index);
            }
            _ => {}
        }
    }
    if let Some((open, index)) = stack.pop() {
        return Err(format!(
            "unterminated delimiter {open} at byte {}",
            tokens[index].start
        ));
    }
    Ok(pairs)
}

fn casual_macro_token_spans(
    tokens: &[CasualRustToken<'_>],
    pairs: &[Option<usize>],
) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    for (open, token) in tokens.iter().enumerate() {
        if !matches!(token.text, "(" | "[" | "{") {
            continue;
        }
        let invocation = open >= 2
            && tokens[open - 1].text == "!"
            && casual_token_is_identifier(tokens[open - 2].text);
        let macro_rules_body = (open >= 3
            && tokens[open - 3].text == "macro_rules"
            && tokens[open - 2].text == "!"
            && casual_token_is_identifier(tokens[open - 1].text))
            || (open >= 5
                && tokens[open - 5].text == "macro_rules"
                && tokens[open - 4].text == "!"
                && tokens[open - 3].text == "r"
                && tokens[open - 2].text == "#"
                && casual_token_is_identifier(tokens[open - 1].text));
        if (invocation || macro_rules_body)
            && let Some(close) = pairs[open]
        {
            spans.push((open, close));
        }
    }
    spans
}

#[derive(Debug, Clone, Copy)]
struct CasualAttribute {
    hash: usize,
    bracket: usize,
    close: usize,
    inner: bool,
}

fn casual_attributes(
    tokens: &[CasualRustToken<'_>],
    pairs: &[Option<usize>],
) -> Vec<CasualAttribute> {
    let mut attributes = Vec::new();
    for hash in 0..tokens.len() {
        if tokens[hash].text != "#" {
            continue;
        }
        let inner = tokens.get(hash + 1).is_some_and(|token| token.text == "!");
        let bracket = hash + if inner { 2 } else { 1 };
        if tokens.get(bracket).is_some_and(|token| token.text == "[")
            && let Some(close) = pairs[bracket]
        {
            attributes.push(CasualAttribute {
                hash,
                bracket,
                close,
                inner,
            });
        }
    }
    attributes
}

fn casual_span_mask(token_count: usize, spans: &[(usize, usize)]) -> Vec<bool> {
    let mut deltas = vec![0_i32; token_count.saturating_add(1)];
    for &(start, end) in spans {
        if start >= token_count || end < start {
            continue;
        }
        deltas[start] += 1;
        if end + 1 < deltas.len() {
            deltas[end + 1] -= 1;
        }
    }
    let mut depth = 0_i32;
    deltas
        .into_iter()
        .take(token_count)
        .map(|delta| {
            depth += delta;
            depth > 0
        })
        .collect()
}

fn casual_span_end_map(token_count: usize, spans: &[(usize, usize)]) -> Vec<Option<usize>> {
    let mut ends: Vec<Option<usize>> = vec![None; token_count];
    for &(start, end) in spans {
        if start < token_count {
            ends[start] = Some(ends[start].map_or(end, |existing| existing.max(end)));
        }
    }
    ends
}

fn casual_structural_token_mask(
    token_count: usize,
    macro_spans: &[(usize, usize)],
    attributes: &[CasualAttribute],
) -> (Vec<bool>, Vec<bool>) {
    let macro_mask = casual_span_mask(token_count, macro_spans);
    let attribute_interiors = attributes
        .iter()
        .filter_map(|attribute| {
            (attribute.bracket + 1 < attribute.close)
                .then_some((attribute.bracket + 1, attribute.close - 1))
        })
        .collect::<Vec<_>>();
    let attribute_mask = casual_span_mask(token_count, &attribute_interiors);
    let structural_mask = macro_mask
        .iter()
        .zip(&attribute_mask)
        .map(|(macro_data, attribute_data)| *macro_data || *attribute_data)
        .collect();
    (macro_mask, structural_mask)
}

fn casual_delimiter_containers(tokens: &[CasualRustToken<'_>]) -> Vec<Option<usize>> {
    let mut containers = vec![None; tokens.len()];
    let mut stack = Vec::new();
    for (index, token) in tokens.iter().enumerate() {
        containers[index] = stack.last().copied();
        match token.text {
            "(" | "[" | "{" => stack.push(index),
            ")" | "]" | "}" => {
                stack.pop();
            }
            _ => {}
        }
    }
    containers
}

fn casual_cfg_test_attribute(
    tokens: &[CasualRustToken<'_>],
    pairs: &[Option<usize>],
    index: usize,
) -> Option<(usize, bool)> {
    if tokens.get(index)?.text != "#" {
        return None;
    }
    let inner = tokens.get(index + 1).is_some_and(|token| token.text == "!");
    let bracket = index + if inner { 2 } else { 1 };
    if tokens.get(bracket)?.text != "[" {
        return None;
    }
    let close = pairs.get(bracket).copied().flatten()?;
    let (name, cursor) = casual_identifier_at(tokens, bracket + 1)?;
    let (predicate, predicate_end) = casual_identifier_at(tokens, cursor + 1)?;
    (name == "cfg"
        && tokens.get(cursor)?.text == "("
        && predicate == "test"
        && tokens.get(predicate_end)?.text == ")"
        && close == predicate_end + 1)
        .then_some((close, inner))
}

fn casual_following_item_start(
    tokens: &[CasualRustToken<'_>],
    pairs: &[Option<usize>],
    mut cursor: usize,
) -> Result<usize, String> {
    while tokens.get(cursor).is_some_and(|token| token.text == "#") {
        if tokens
            .get(cursor + 1)
            .is_some_and(|token| token.text == "!")
        {
            return Err(format!(
                "inner attribute at byte {} cannot be an outer item attribute",
                tokens[cursor].start
            ));
        }
        let bracket = cursor + 1;
        if tokens.get(bracket).is_none_or(|token| token.text != "[") {
            break;
        }
        cursor = pairs[bracket].ok_or_else(|| "unpaired following item attribute".to_string())? + 1;
    }
    Ok(cursor)
}

fn casual_braced_macro_item_end(
    tokens: &[CasualRustToken<'_>],
    pairs: &[Option<usize>],
    start: usize,
) -> Option<usize> {
    let open = if tokens.get(start)?.text == "macro_rules" {
        if tokens.get(start + 1)?.text != "!" {
            return None;
        }
        let (_, cursor) = casual_identifier_at(tokens, start + 2)?;
        cursor
    } else {
        let mut cursor = start;
        if tokens.get(cursor)?.text == ":" && tokens.get(cursor + 1)?.text == ":" {
            cursor += 2;
        }
        loop {
            let (_, after_identifier) = casual_identifier_at(tokens, cursor)?;
            cursor = after_identifier;
            if tokens.get(cursor)?.text == "!" {
                break cursor + 1;
            }
            if tokens.get(cursor)?.text != ":" || tokens.get(cursor + 1)?.text != ":" {
                return None;
            }
            cursor += 2;
        }
    };
    (tokens.get(open)?.text == "{")
        .then(|| pairs[open])
        .flatten()
}

fn casual_cfg_test_spans(
    tokens: &[CasualRustToken<'_>],
    pairs: &[Option<usize>],
    structural_mask: &[bool],
    macro_span_ends: &[Option<usize>],
    containers: &[Option<usize>],
) -> Result<(bool, Vec<(usize, usize)>), String> {
    let mut file_test_only = false;
    let mut spans = Vec::new();
    let mut covered_until = 0usize;
    for index in 0..tokens.len() {
        if index < covered_until {
            continue;
        }
        // Macro inputs/bodies and every arbitrary attribute interior are token
        // data, not structural Rust syntax. Only the outer shell of this exact
        // recognized cfg attribute is permitted to confer authority.
        if structural_mask[index] {
            continue;
        }
        let Some((attribute_close, inner)) = casual_cfg_test_attribute(tokens, pairs, index) else {
            continue;
        };
        if inner {
            match containers[index] {
                Some(open) if tokens[open].text == "{" => {
                    let close = pairs[open].expect("validated containing brace has a close");
                    spans.push((open, close));
                    covered_until = close.saturating_add(1);
                }
                None => {
                    file_test_only = true;
                    break;
                }
                Some(_) => {
                    // A `#![cfg(test)]` token inside a parenthesized or bracketed
                    // macro input is not an inner attribute on the surrounding
                    // function/module. Treating the nearest outer brace as its
                    // owner would let inert macro input hide later production
                    // output in that brace.
                }
            }
            continue;
        }

        let item_start = casual_following_item_start(tokens, pairs, attribute_close + 1)?;
        let span_end = if let Some(close) = casual_braced_macro_item_end(tokens, pairs, item_start)
        {
            // A braced item macro or macro_rules definition is complete at its
            // closing brace; Rust does not require a semicolon. Continuing to
            // the next brace would incorrectly confer cfg(test) authority on
            // the following production item.
            close
        } else {
            let mut cursor = item_start;
            loop {
                let Some(token) = tokens.get(cursor) else {
                    return Err(format!(
                        "#[cfg(test)] at byte {} has no following item",
                        tokens[index].start
                    ));
                };
                if let Some(close) = macro_span_ends[cursor] {
                    cursor = close + 1;
                    continue;
                }
                match token.text {
                    "(" | "[" => {
                        cursor = pairs[cursor]
                            .ok_or_else(|| "unpaired item-header delimiter".to_string())?
                            + 1;
                    }
                    "," if containers[cursor] == containers[index]
                        && containers[index].is_some() =>
                    {
                        // Outer cfg attributes can govern comma-terminated
                        // nodes inside a delimited list, including enum variants,
                        // struct fields, parameters, and match arms. Stop only
                        // at the governing node's own delimiter depth so a
                        // test-only node cannot absorb a production sibling.
                        break cursor;
                    }
                    "{" => {
                        break pairs[cursor]
                            .ok_or_else(|| "unpaired cfg(test) item body".to_string())?;
                    }
                    ";" => break cursor,
                    ")" | "]" | "}"
                        if cursor > item_start
                            && containers[index]
                                .is_some_and(|open| pairs[open] == Some(cursor)) =>
                    {
                        // The last node of a delimited list (a final struct or
                        // struct-expression field, enum variant, parameter, or
                        // match arm) needs no trailing comma: it ends at its own
                        // container's closing delimiter. Stopping there keeps the
                        // span inside the container, so a test-only last node
                        // neither aborts the scan nor absorbs whatever follows the
                        // container, such as the body of a function whose final
                        // parameter is cfg(test).
                        break cursor - 1;
                    }
                    "}" => {
                        return Err(format!(
                            "#[cfg(test)] at byte {} is not attached to a complete item",
                            tokens[index].start
                        ));
                    }
                    _ => cursor += 1,
                }
            }
        };
        // `cfg(test)` applies to the item, not merely to attributes which
        // happen to follow it. Include every contiguous preceding outer
        // attribute so `#[path = "main.rs"] #[cfg(test)] mod diagnostics;`
        // cannot make the path attribute look production-reachable merely by
        // reversing otherwise-equivalent attribute order.
        let mut span_start = index;
        while span_start >= 2 && tokens[span_start - 1].text == "]" {
            let previous_close = span_start - 1;
            let Some(previous_open) = pairs[previous_close] else {
                break;
            };
            let Some(previous_hash) = previous_open.checked_sub(1) else {
                break;
            };
            if tokens[previous_open].text != "["
                || tokens[previous_hash].text != "#"
                || structural_mask[previous_hash]
            {
                break;
            }
            span_start = previous_hash;
        }
        spans.push((span_start, span_end));
        // Multiple contiguous cfg(test) attributes all govern the same item.
        // The first recognized shell covers the complete item, so revisiting
        // later shells would only rescan the same suffix quadratically.
        covered_until = span_end.saturating_add(1);
    }
    Ok((file_test_only, spans))
}

fn casual_function_scopes(
    tokens: &[CasualRustToken<'_>],
    pairs: &[Option<usize>],
    structural_mask: &[bool],
    test_mask: &[bool],
    macro_span_ends: &[Option<usize>],
) -> Vec<CasualFunctionScope> {
    let mut functions = Vec::new();
    for index in 0..tokens.len() {
        if structural_mask[index] || test_mask[index] || tokens[index].text != "fn" {
            continue;
        }
        let Some((name, mut cursor)) = tokens.get(index + 1).and_then(|token| {
            if token.text == "r"
                && tokens.get(index + 2).is_some_and(|token| token.text == "#")
                && tokens
                    .get(index + 3)
                    .is_some_and(|token| casual_token_is_identifier(token.text))
            {
                Some((tokens[index + 3].text, index + 4))
            } else {
                casual_token_is_identifier(token.text).then_some((token.text, index + 2))
            }
        }) else {
            continue;
        };
        while let Some(token) = tokens.get(cursor) {
            if let Some(close) = macro_span_ends[cursor] {
                // A braced macro invocation in a return type or where-clause
                // is token data, not the function body. Parenthesized and
                // bracketed invocations were already skipped by delimiter
                // pairing; handle the braced form explicitly as well.
                cursor = close + 1;
                continue;
            }
            match token.text {
                "(" | "[" => {
                    let Some(close) = pairs[cursor] else {
                        break;
                    };
                    cursor = close + 1;
                }
                "{" => {
                    let Some(close) = pairs[cursor] else {
                        break;
                    };
                    functions.push(CasualFunctionScope {
                        name: name.to_string(),
                        declaration_start: tokens[index].start,
                        open: cursor,
                        close,
                    });
                    break;
                }
                ";" | "}" => break,
                _ => cursor += 1,
            }
        }
    }
    functions
}

fn casual_test_mask(
    token_count: usize,
    file_test_only: bool,
    test_spans: &[(usize, usize)],
) -> Vec<bool> {
    if file_test_only {
        vec![true; token_count]
    } else {
        casual_span_mask(token_count, test_spans)
    }
}

fn casual_function_owner_map(
    token_count: usize,
    functions: &[CasualFunctionScope],
) -> Vec<Option<usize>> {
    let mut order = (0..functions.len()).collect::<Vec<_>>();
    order.sort_unstable_by_key(|index| functions[*index].open);
    let mut owners = vec![None; token_count];
    let mut stack: Vec<usize> = Vec::new();
    let mut next = 0usize;
    for (token, slot) in owners.iter_mut().enumerate() {
        while stack
            .last()
            .is_some_and(|index| functions[*index].close <= token)
        {
            stack.pop();
        }
        while next < order.len() && functions[order[next]].open < token {
            stack.push(order[next]);
            next += 1;
        }
        *slot = stack.last().copied();
    }
    owners
}

fn casual_line_starts(source: &str) -> Vec<usize> {
    let mut starts = vec![0];
    starts.extend(
        source
            .bytes()
            .enumerate()
            .filter_map(|(index, byte)| (byte == b'\n').then_some(index + 1)),
    );
    starts
}

fn casual_line_for_byte(line_starts: &[usize], byte: usize) -> usize {
    line_starts.partition_point(|start| *start <= byte)
}

#[derive(Debug, Clone)]
struct CasualModuleEdge {
    target: String,
    module_dir: String,
    declaration: String,
    authority: CasualAuthorityState,
}

#[derive(Debug, Clone)]
struct CasualModuleContext {
    path: String,
    package: CasualPackageContext,
    module_dir: String,
    depth: usize,
    authority: CasualAuthorityState,
}

struct CasualModuleFrame {
    context: CasualModuleContext,
    edges: Vec<CasualModuleEdge>,
}

#[derive(Debug)]
struct CasualCoreGraph {
    paths: BTreeSet<String>,
    authority: BTreeMap<String, CasualAuthorityState>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct CasualAuthorityState {
    unknown_expansion: bool,
    legacy_macro_import: bool,
    rebound_extern_roots: BTreeSet<String>,
}

#[derive(Debug, Default)]
struct CasualExpansionTimeline {
    points: Vec<(usize, Option<usize>)>,
}

fn casual_enclosing_brace(
    tokens: &[CasualRustToken<'_>],
    containers: &[Option<usize>],
    index: usize,
) -> Option<usize> {
    let mut container = containers.get(index).copied().flatten();
    while let Some(open) = container {
        if tokens[open].text == "{" {
            return Some(open);
        }
        container = containers.get(open).copied().flatten();
    }
    None
}

fn casual_scope_contains(
    tokens: &[CasualRustToken<'_>],
    containers: &[Option<usize>],
    ancestor: Option<usize>,
    index: usize,
) -> bool {
    if ancestor.is_none() {
        return true;
    }
    let mut scope = casual_enclosing_brace(tokens, containers, index);
    while let Some(open) = scope {
        if Some(open) == ancestor {
            return true;
        }
        scope = casual_enclosing_brace(tokens, containers, open);
    }
    false
}

impl CasualExpansionTimeline {
    fn tainted_before(
        &self,
        tokens: &[CasualRustToken<'_>],
        containers: &[Option<usize>],
        index: usize,
    ) -> bool {
        self.points.iter().any(|(point, scope)| {
            *point < index && casual_scope_contains(tokens, containers, *scope, index)
        })
    }
}

fn casual_expansion_timeline(
    path: &str,
    tokens: &[CasualRustToken<'_>],
    attributes: &[CasualAttribute],
    structural_mask: &[bool],
    test_mask: &[bool],
    containers: &[Option<usize>],
    include_aliases: &BTreeSet<String>,
) -> Result<CasualExpansionTimeline, String> {
    let mut timeline = CasualExpansionTimeline::default();
    for attribute in attributes {
        if structural_mask[attribute.hash] || test_mask[attribute.hash] {
            continue;
        }
        let interior = &tokens[attribute.bracket + 1..attribute.close];
        let Some((name, _)) = casual_identifier_at(interior, 0) else {
            continue;
        };
        for token in interior {
            if matches!(token.text, "(" | "=" | "[") {
                break;
            }
            if casual_token_is_identifier(token.text) {
                casual_authority_identifier(token.text, "attribute-path", path)?;
            }
        }
        // These built-in shells only select/lint/document the attached item;
        // every derive or unknown attribute may be a procedural expansion
        // which emits a macro binding visible to a later textual include.
        if !matches!(
            name,
            "allow"
                | "cfg"
                | "cfg_attr"
                | "cold"
                | "deny"
                | "doc"
                | "forbid"
                | "inline"
                | "must_use"
                | "non_exhaustive"
                | "path"
                | "repr"
                | "test"
                | "warn"
        ) {
            timeline.points.push((
                attribute.hash,
                casual_enclosing_brace(tokens, containers, attribute.hash),
            ));
        }
    }
    for index in 0..tokens.len() {
        if structural_mask[index] || test_mask[index] {
            continue;
        }
        if tokens.get(index + 1).is_none_or(|token| token.text != "!") {
            continue;
        }
        let Some((_, path_segments)) = casual_macro_path_identifiers(tokens, index) else {
            continue;
        };
        for segment in &path_segments {
            casual_authority_identifier(segment, "macro-path", path)?;
        }
        let name = path_segments.last().copied().unwrap_or_default();
        if tokens[index].text == "macro_rules" {
            let declaration = casual_identifier_at(tokens, index + 2).map(|(name, _)| name);
            if let Some(declaration) = declaration {
                casual_authority_identifier(declaration, "macro declaration", path)?;
                if declaration == "include" || include_aliases.contains(declaration) {
                    timeline
                        .points
                        .push((index, casual_enclosing_brace(tokens, containers, index)));
                }
            }
            continue;
        }
        if name == "include" || include_aliases.contains(name) {
            continue;
        }
        timeline
            .points
            .push((index, casual_enclosing_brace(tokens, containers, index)));
        if timeline.points.len() > CASUAL_MAX_EXPANSION_POINTS {
            return Err(format!(
                "{path} exceeds the {CASUAL_MAX_EXPANSION_POINTS}-point unknown-expansion timeline cap"
            ));
        }
    }
    for index in 0..tokens.len() {
        if structural_mask[index] || test_mask[index] || tokens[index].text != "macro" {
            continue;
        }
        let Some((declaration, _)) = casual_identifier_at(tokens, index + 1) else {
            continue;
        };
        casual_authority_identifier(declaration, "macro declaration", path)?;
        if declaration == "include" || include_aliases.contains(declaration) {
            timeline
                .points
                .push((index, casual_enclosing_brace(tokens, containers, index)));
        }
    }
    if timeline.points.len() > CASUAL_MAX_EXPANSION_POINTS {
        return Err(format!(
            "{path} exceeds the {CASUAL_MAX_EXPANSION_POINTS}-point unknown-expansion timeline cap"
        ));
    }
    timeline.points.sort_unstable_by_key(|(index, _)| *index);
    Ok(timeline)
}

fn casual_join_portable(base: &str, child: &str) -> String {
    if base.is_empty() {
        child.to_string()
    } else {
        format!("{base}/{child}")
    }
}

fn casual_path_is_inside(path: &str, directory: &str) -> bool {
    path == directory
        || path
            .strip_prefix(directory)
            .is_some_and(|tail| tail.starts_with('/'))
}

fn casual_module_name(tokens: &[CasualRustToken<'_>], index: usize) -> Option<(String, usize)> {
    let token = tokens.get(index)?;
    if token.text == "r"
        && tokens.get(index + 1).is_some_and(|token| token.text == "#")
        && tokens
            .get(index + 2)
            .is_some_and(|token| casual_token_is_identifier(token.text))
    {
        Some((tokens[index + 2].text.to_string(), index + 3))
    } else {
        casual_token_is_identifier(token.text).then(|| (token.text.to_string(), index + 1))
    }
}

fn casual_module_header_start(
    tokens: &[CasualRustToken<'_>],
    pairs: &[Option<usize>],
    module: usize,
) -> usize {
    if module > 0 && tokens[module - 1].text == "pub" {
        return module - 1;
    }
    if module > 0
        && tokens[module - 1].text == ")"
        && let Some(open) = pairs[module - 1]
        && open > 0
        && tokens[open - 1].text == "pub"
    {
        return open - 1;
    }
    module
}

fn casual_attached_attributes(
    tokens: &[CasualRustToken<'_>],
    pairs: &[Option<usize>],
    item_start: usize,
) -> Vec<usize> {
    let mut hashes = Vec::new();
    let mut cursor = item_start;
    while cursor > 0 && tokens[cursor - 1].text == "]" {
        let close = cursor - 1;
        let Some(bracket) = pairs[close] else {
            break;
        };
        let Some(hash) = bracket.checked_sub(1) else {
            break;
        };
        if tokens[bracket].text != "[" || tokens[hash].text != "#" {
            break;
        }
        hashes.push(hash);
        cursor = hash;
    }
    hashes.reverse();
    hashes
}

fn casual_module_path_attribute(
    path: &str,
    tokens: &[CasualRustToken<'_>],
    pairs: &[Option<usize>],
    hash: usize,
) -> Result<Option<String>, String> {
    let bracket = hash + 1;
    let close = pairs[bracket].ok_or_else(|| format!("unpaired attribute in {path}"))?;
    let Some((name, cursor)) = casual_identifier_at(tokens, bracket + 1) else {
        return Ok(None);
    };
    if name == "cfg_attr"
        && tokens[bracket + 2..close]
            .iter()
            .any(|token| token.text == "path")
    {
        return Err(format!(
            "{path} uses cfg_attr to select a module path; conditional path resolution is unsupported and therefore refused"
        ));
    }
    if name != "path" {
        return Ok(None);
    }
    if close != cursor + 2 || tokens.get(cursor).is_none_or(|token| token.text != "=") {
        return Err(format!("malformed #[path] module attribute in {path}"));
    }
    casual_path_literal(tokens[cursor + 1].text)
        .map(Some)
        .map_err(|error| format!("cannot decode #[path] in {path}: {error}"))
}

fn casual_module_edges(
    context: &CasualModuleContext,
    source: &str,
    sources: &BTreeMap<String, String>,
) -> Result<(Vec<CasualModuleEdge>, usize), String> {
    let path = context.path.as_str();
    let package_root = context.package.package_root.as_str();
    let module_dir = context.module_dir.as_str();
    let tokens = casual_rust_tokens(source)?;
    let pairs = casual_delimiter_pairs(&tokens)?;
    let macro_spans = casual_macro_token_spans(&tokens, &pairs);
    let attributes = casual_attributes(&tokens, &pairs);
    let (_, structural_mask) =
        casual_structural_token_mask(tokens.len(), &macro_spans, &attributes);
    let macro_span_ends = casual_span_end_map(tokens.len(), &macro_spans);
    let containers = casual_delimiter_containers(&tokens);
    let (file_test_only, test_spans) = casual_cfg_test_spans(
        &tokens,
        &pairs,
        &structural_mask,
        &macro_span_ends,
        &containers,
    )?;
    let test_mask = casual_test_mask(tokens.len(), file_test_only, &test_spans);
    if file_test_only {
        return Ok((Vec::new(), tokens.len()));
    }
    let local_authority = casual_source_ambient_authority(path, source)?;
    if local_authority.legacy_macro_import {
        return Err(format!(
            "reachable source {path} has crate-wide or module-wide legacy #[macro_use] authority; generated protected/include bindings are UnknownExpansion and unsupported"
        ));
    }
    if !local_authority.rebound_extern_roots.is_empty() {
        return Err(format!(
            "reachable source {path} removes or rebinds compiler-provided std/core extern authority {:?}; trusted roots must remain manifest- and source-exact",
            local_authority.rebound_extern_roots
        ));
    }
    let mut include_authority = casual_include_macro_authority(
        path,
        &tokens,
        &pairs,
        &attributes,
        &structural_mask,
        &test_mask,
        &containers,
        &context.package,
    )?;
    include_authority.legacy_or_glob_ambiguity |= context.authority.legacy_macro_import;
    include_authority
        .extern_root_conflicts
        .extend(context.authority.rebound_extern_roots.iter().cloned());
    let expansion_timeline = casual_expansion_timeline(
        path,
        &tokens,
        &attributes,
        &structural_mask,
        &test_mask,
        &containers,
        &include_authority.aliases,
    )?;

    let mut edges = Vec::new();
    let mut inline_modules = Vec::<(usize, String)>::new();
    for index in 0..tokens.len() {
        while inline_modules
            .last()
            .is_some_and(|(close, _)| *close < index)
        {
            inline_modules.pop();
        }
        if structural_mask[index] || test_mask[index] {
            continue;
        }
        let current_dir = inline_modules
            .last()
            .map_or(module_dir, |(_, directory)| directory.as_str());

        if let Some(include_alias) =
            casual_include_invocation_alias(&tokens, index, &include_authority)?
        {
            let expansion_tainted = context.authority.unknown_expansion
                || expansion_timeline.tainted_before(&tokens, &containers, index);
            if expansion_tainted {
                return Err(format!(
                    "production {include_alias}! in {path} follows an UnknownExpansion in its lexical authority scope; generated macro/attribute/item expansion may have rebound even an apparently absolute extern or include name, so remove or independently prove the expansion before deriving source reachability"
                ));
            }
            let open = index + 2;
            if tokens
                .get(open)
                .is_none_or(|token| !matches!(token.text, "(" | "[" | "{"))
            {
                return Err(format!(
                    "production {include_alias}! in {path} lacks a balanced token tree"
                ));
            }
            let close = pairs[open]
                .ok_or_else(|| format!("production {include_alias}! in {path} is unpaired"))?;
            let literal_only = close == open + 2;
            let literal_with_trailing_comma =
                close == open + 3 && tokens.get(open + 2).is_some_and(|token| token.text == ",");
            if !literal_only && !literal_with_trailing_comma {
                return Err(format!(
                    "production {include_alias}! in {path} is not one bounded literal; generated or compound include paths are unsupported and refused"
                ));
            }
            let literal = casual_path_literal(tokens[open + 1].text).map_err(|error| {
                format!("cannot decode production {include_alias}! in {path}: {error}")
            })?;
            let target = casual_normalized_inclusion(path, &literal).map_err(|error| {
                format!("cannot resolve production {include_alias}! in {path}: {error}")
            })?;
            let supported_include = target.ends_with(".rs") || target.ends_with(".in");
            if !supported_include || !casual_path_is_inside(&target, package_root) {
                return Err(format!(
                    "production {include_alias}! in {path} resolves outside package root {package_root} or to unsupported non-.rs/.in input: {target}"
                ));
            }
            if !sources.contains_key(&target) {
                return Err(format!(
                    "production {include_alias}! in {path} resolves to absent Rust source {target}"
                ));
            }
            // `include!` preserves the included source file's physical origin
            // for subsequent out-of-line `mod` resolution. Carry that file's
            // own directory into the recursive frame; inheriting the including
            // module's directory lets a benign sibling decoy hide the module
            // Rust actually compiles beside the included file.
            let included_file_dir = target
                .rsplit_once('/')
                .map_or_else(String::new, |(parent, _)| parent.to_string());
            edges.push(CasualModuleEdge {
                target,
                module_dir: included_file_dir,
                declaration: format!("{path}:{include_alias}! at byte {}", tokens[index].start),
                authority: CasualAuthorityState {
                    unknown_expansion: expansion_tainted,
                    ..context.authority.clone()
                },
            });
            if edges.len() > CASUAL_MAX_MODULE_EDGES {
                return Err(format!(
                    "{path} exceeds the {CASUAL_MAX_MODULE_EDGES}-edge module/include audit cap"
                ));
            }
            continue;
        }

        if tokens[index].text != "mod" {
            continue;
        }
        let Some((name, cursor)) = casual_module_name(&tokens, index + 1) else {
            continue;
        };
        casual_authority_identifier(&name, "module", path)?;
        let Some(body) = tokens.get(cursor).map(|token| token.text) else {
            return Err(format!("truncated module declaration in {path}"));
        };
        if !matches!(body, ";" | "{") {
            continue;
        }
        let header_start = casual_module_header_start(&tokens, &pairs, index);
        let attached = casual_attached_attributes(&tokens, &pairs, header_start);
        let mut direct_path = None;
        for hash in attached {
            if let Some(literal) = casual_module_path_attribute(path, &tokens, &pairs, hash)?
                && direct_path.replace(literal).is_some()
            {
                return Err(format!(
                    "multiple #[path] attributes on module {name} in {path}"
                ));
            }
        }
        let child_identity_bytes = current_dir
            .len()
            .checked_add(usize::from(!current_dir.is_empty()))
            .and_then(|length| length.checked_add(name.len()))
            .ok_or_else(|| format!("module identity length overflowed in {path}"))?;
        if child_identity_bytes > CASUAL_MAX_PORTABLE_PATH_BYTES {
            return Err(format!(
                "module {name} in {path} exceeds the {CASUAL_MAX_PORTABLE_PATH_BYTES}-byte portable-path cap"
            ));
        }
        let child_module_dir = casual_join_portable(current_dir, &name);
        if direct_path.is_some() && !inline_modules.is_empty() {
            return Err(format!(
                "module {name} in inline-module context in {path} carries #[path]; this path base is unsupported and refused"
            ));
        }
        if body == "{" {
            if direct_path.is_some() {
                return Err(format!(
                    "inline module {name} in {path} carries #[path]; this path-context combination is unsupported and refused"
                ));
            }
            let close =
                pairs[cursor].ok_or_else(|| format!("unpaired inline module {name} in {path}"))?;
            inline_modules.push((close, child_module_dir));
            continue;
        }

        let (target, target_module_dir) = if let Some(literal) = direct_path {
            let target = casual_normalized_inclusion(path, &literal)
                .map_err(|error| format!("cannot resolve #[path] in {path}: {error}"))?;
            // A direct `#[path]` target establishes a mod.rs-like physical
            // ownership base: its out-of-line children are resolved beside
            // that target, not below the lexical module name used by the
            // declaring source. Keeping `child_module_dir` here lets a clean
            // `bridge/child.rs` decoy hide the compiled
            // `generated/child.rs` authority.
            let target_module_dir = target
                .rsplit_once('/')
                .map_or_else(String::new, |(parent, _)| parent.to_string());
            (target, target_module_dir)
        } else {
            let flat = format!("{child_module_dir}.rs");
            let directory = casual_join_portable(&child_module_dir, "mod.rs");
            let target = match (
                sources.contains_key(&flat),
                sources.contains_key(&directory),
            ) {
                (true, false) => flat,
                (false, true) => directory,
                (true, true) => {
                    return Err(format!(
                        "ambiguous module {name} in {path}: both {flat} and {directory} exist"
                    ));
                }
                (false, false) => {
                    return Err(format!(
                        "missing module {name} in {path}: neither {flat} nor {directory} exists"
                    ));
                }
            };
            (target, child_module_dir)
        };
        if !target.ends_with(".rs") || !casual_path_is_inside(&target, package_root) {
            return Err(format!(
                "module {name} in {path} resolves outside package root {package_root}: {target}"
            ));
        }
        if !sources.contains_key(&target) {
            return Err(format!(
                "module {name} in {path} resolves to absent Rust source {target}"
            ));
        }
        edges.push(CasualModuleEdge {
            target,
            module_dir: target_module_dir,
            declaration: format!("{path}:mod {name}"),
            authority: CasualAuthorityState {
                unknown_expansion: context.authority.unknown_expansion
                    || expansion_timeline.tainted_before(&tokens, &containers, index),
                ..context.authority.clone()
            },
        });
        if edges.len() > CASUAL_MAX_MODULE_EDGES {
            return Err(format!(
                "{path} exceeds the {CASUAL_MAX_MODULE_EDGES}-edge module audit cap"
            ));
        }
    }
    Ok((edges, tokens.len()))
}

fn casual_source_ambient_authority(
    path: &str,
    source: &str,
) -> Result<CasualAuthorityState, String> {
    let tokens = casual_rust_tokens(source)?;
    let pairs = casual_delimiter_pairs(&tokens)?;
    let macro_spans = casual_macro_token_spans(&tokens, &pairs);
    let attributes = casual_attributes(&tokens, &pairs);
    let (_, structural_mask) =
        casual_structural_token_mask(tokens.len(), &macro_spans, &attributes);
    let macro_span_ends = casual_span_end_map(tokens.len(), &macro_spans);
    let containers = casual_delimiter_containers(&tokens);
    let (file_test_only, test_spans) = casual_cfg_test_spans(
        &tokens,
        &pairs,
        &structural_mask,
        &macro_span_ends,
        &containers,
    )?;
    let test_mask = casual_test_mask(tokens.len(), file_test_only, &test_spans);
    let mut state = CasualAuthorityState::default();
    for attribute in attributes {
        if structural_mask[attribute.hash] || test_mask[attribute.hash] {
            continue;
        }
        let interior = &tokens[attribute.bracket + 1..attribute.close];
        let name = casual_identifier_at(interior, 0).map(|(name, _)| name);
        if let Some(name) = name {
            casual_authority_identifier(name, "attribute", path)?;
        }
        if name == Some("macro_use")
            || (name == Some("cfg_attr") && interior.iter().any(|token| token.text == "macro_use"))
        {
            state.legacy_macro_import = true;
        }
        if name == Some("no_std")
            || (name == Some("cfg_attr") && interior.iter().any(|token| token.text == "no_std"))
        {
            state.rebound_extern_roots.insert("std".to_string());
        }
        if name.is_some_and(|name| matches!(name, "no_core" | "no_implicit_prelude"))
            || (name == Some("cfg_attr")
                && interior
                    .iter()
                    .any(|token| matches!(token.text, "no_core" | "no_implicit_prelude")))
        {
            state.rebound_extern_roots.insert("std".to_string());
            state.rebound_extern_roots.insert("core".to_string());
        }
    }
    for index in 0..tokens.len() {
        if structural_mask[index]
            || test_mask[index]
            || !casual_unraw_keyword_at(&tokens, index, "extern")
            || !casual_unraw_keyword_at(&tokens, index + 1, "crate")
        {
            continue;
        }
        let Some((source, after_source)) = casual_identifier_at(&tokens, index + 2) else {
            continue;
        };
        casual_authority_identifier(source, "extern-crate", path)?;
        let alias = if tokens
            .get(after_source)
            .is_some_and(|token| token.text == "as")
        {
            let Some((alias, _)) = casual_identifier_at(&tokens, after_source + 1) else {
                return Err(format!("extern crate rename in {path} lacks an alias"));
            };
            casual_authority_identifier(alias, "extern-crate alias", path)?;
            alias
        } else {
            source
        };
        if matches!(alias, "std" | "core") && alias != source {
            state.rebound_extern_roots.insert(alias.to_string());
        }
    }
    Ok(state)
}

fn casual_core_graph(
    sources: &BTreeMap<String, String>,
    packages: &[CasualPackageContext],
) -> Result<CasualCoreGraph, String> {
    let mut paths = BTreeSet::new();
    let mut authority_by_path = BTreeMap::new();
    let mut owners = BTreeMap::<String, String>::new();
    let mut root_contexts = Vec::new();
    for package in packages {
        let path = &package.library_root;
        if !sources.contains_key(path) {
            return Err(format!(
                "library root {path} is absent from the Rust-source inventory"
            ));
        }
        if owners
            .insert(
                path.clone(),
                format!("manifest library root {}", package.package_root),
            )
            .is_some()
        {
            return Err(format!("library root {path} is declared more than once"));
        }
        root_contexts.push(CasualModuleContext {
            path: path.clone(),
            package: package.clone(),
            module_dir: path
                .rsplit_once('/')
                .map_or_else(String::new, |(parent, _)| parent.to_string()),
            depth: 0,
            authority: CasualAuthorityState::default(),
        });
    }

    let mut total_tokens = 0usize;
    let mut edge_count = 0usize;
    let mut active = BTreeMap::<String, bool>::new();
    let mut frames = Vec::<CasualModuleFrame>::new();
    for root in root_contexts {
        active.insert(root.path.clone(), true);
        authority_by_path.insert(root.path.clone(), root.authority.clone());
        frames.push(casual_module_frame(
            root,
            sources,
            &mut paths,
            &mut total_tokens,
            &mut edge_count,
        )?);

        while !frames.is_empty() {
            let edge = frames
                .last_mut()
                .expect("non-empty graph stack has a current frame")
                .edges
                .pop();
            let Some(edge) = edge else {
                let completed = frames
                    .pop()
                    .expect("the observed graph frame remains present");
                active.insert(completed.context.path, false);
                continue;
            };
            match active.get(&edge.target).copied() {
                Some(true) => {
                    return Err(format!(
                        "cyclic module inclusion through {} reaches active ancestor {}",
                        edge.declaration, edge.target
                    ));
                }
                Some(false) => {
                    let previous = owners
                        .get(&edge.target)
                        .expect("completed module targets retain their owner");
                    return Err(format!(
                        "aliased module target {} is owned by both {previous} and {}",
                        edge.target, edge.declaration
                    ));
                }
                None => {}
            }
            if let Some(previous) = owners.insert(edge.target.clone(), edge.declaration.clone()) {
                return Err(format!(
                    "aliased module target {} is owned by both {previous} and {}",
                    edge.target, edge.declaration
                ));
            }
            let parent = frames
                .last()
                .expect("an outgoing edge retains its parent graph frame");
            let child = CasualModuleContext {
                path: edge.target,
                package: parent.context.package.clone(),
                module_dir: edge.module_dir,
                depth: parent.context.depth.saturating_add(1),
                authority: edge.authority,
            };
            active.insert(child.path.clone(), true);
            authority_by_path.insert(child.path.clone(), child.authority.clone());
            frames.push(casual_module_frame(
                child,
                sources,
                &mut paths,
                &mut total_tokens,
                &mut edge_count,
            )?);
        }
    }
    Ok(CasualCoreGraph {
        paths,
        authority: authority_by_path,
    })
}

fn casual_module_frame(
    context: CasualModuleContext,
    sources: &BTreeMap<String, String>,
    paths: &mut BTreeSet<String>,
    total_tokens: &mut usize,
    edge_count: &mut usize,
) -> Result<CasualModuleFrame, String> {
    if context.depth > CASUAL_MAX_MODULE_DEPTH {
        return Err(format!(
            "library graph exceeds the {CASUAL_MAX_MODULE_DEPTH}-level module-depth cap at {}",
            context.path
        ));
    }
    if context.path.len() > CASUAL_MAX_PORTABLE_PATH_BYTES
        || context.module_dir.len() > CASUAL_MAX_PORTABLE_PATH_BYTES
    {
        return Err(format!(
            "module identity for {} exceeds the {CASUAL_MAX_PORTABLE_PATH_BYTES}-byte portable-path cap",
            context.path
        ));
    }
    if !paths.insert(context.path.clone()) {
        return Err(format!(
            "module target {} entered the reachability walk more than once",
            context.path
        ));
    }
    if paths.len() > CASUAL_MAX_REACHABLE_SOURCES {
        return Err(format!(
            "library graph exceeds the {CASUAL_MAX_REACHABLE_SOURCES}-source reachability cap"
        ));
    }
    let source = sources
        .get(&context.path)
        .expect("module targets were inventory-checked before graph entry");
    let (edges, token_count) = casual_module_edges(&context, source, sources)
        .map_err(|error| format!("{}: {error}", context.path))?;
    *total_tokens = total_tokens
        .checked_add(token_count)
        .ok_or_else(|| "library token count overflowed".to_string())?;
    if *total_tokens > CASUAL_MAX_TOTAL_TOKENS {
        return Err(format!(
            "library graph exceeds the {CASUAL_MAX_TOTAL_TOKENS}-token audit cap"
        ));
    }
    *edge_count = edge_count
        .checked_add(edges.len())
        .ok_or_else(|| "module edge count overflowed".to_string())?;
    if *edge_count > CASUAL_MAX_MODULE_EDGES {
        return Err(format!(
            "library graph exceeds the {CASUAL_MAX_MODULE_EDGES}-edge audit cap"
        ));
    }
    Ok(CasualModuleFrame { context, edges })
}

fn casual_toml_basic_string(token: &str) -> Result<String, String> {
    if !token.starts_with('"') || !token.ends_with('"') || token.len() < 2 {
        return Err("expected a single-line TOML basic string".to_string());
    }
    let mut characters = token[1..token.len() - 1].chars();
    let mut output = String::new();
    while let Some(character) = characters.next() {
        let decoded = if character == '\\' {
            let escaped = characters
                .next()
                .ok_or_else(|| "truncated TOML basic-string escape".to_string())?;
            match escaped {
                'b' => '\u{0008}',
                't' => '\t',
                'n' => '\n',
                'f' => '\u{000c}',
                'r' => '\r',
                '"' => '"',
                '\\' => '\\',
                'u' | 'U' => {
                    let digits = if escaped == 'u' { 4 } else { 8 };
                    let mut scalar = 0u32;
                    for _ in 0..digits {
                        let digit = characters
                            .next()
                            .and_then(|digit| digit.to_digit(16))
                            .ok_or_else(|| {
                                format!("invalid \\{escaped} escape in TOML basic string")
                            })?;
                        scalar = scalar
                            .checked_mul(16)
                            .and_then(|value| value.checked_add(digit))
                            .ok_or_else(|| "overflowing TOML Unicode escape".to_string())?;
                    }
                    char::from_u32(scalar)
                        .ok_or_else(|| "non-scalar TOML Unicode escape".to_string())?
                }
                _ => {
                    return Err(format!(
                        "unsupported \\{escaped} escape in TOML basic string"
                    ));
                }
            }
        } else {
            if (character <= '\u{001f}' && character != '\t') || character == '\u{007f}' {
                return Err("unescaped control character in TOML basic string".to_string());
            }
            character
        };
        output.push(decoded);
        if output.len() > CASUAL_MAX_PORTABLE_PATH_BYTES {
            return Err(format!(
                "TOML string exceeds the {CASUAL_MAX_PORTABLE_PATH_BYTES}-byte portable-path cap"
            ));
        }
    }
    Ok(output)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CasualTomlQuote {
    Basic,
    Literal,
    MultilineBasic,
    MultilineLiteral,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CasualManifestStatement {
    Table {
        path: Vec<String>,
        array: bool,
        line: usize,
    },
    Assignment {
        key: Vec<String>,
        value: String,
        line: usize,
    },
}

fn casual_manifest_finish_statement(
    statements: &mut Vec<CasualManifestStatement>,
    bytes: &mut Vec<u8>,
    line: usize,
) -> Result<(), String> {
    let text = String::from_utf8(std::mem::take(bytes))
        .map_err(|_| format!("TOML statement at line {line} lost UTF-8 identity"))?;
    let text = text.trim();
    if text.is_empty() {
        return Ok(());
    }
    if statements.len() == CASUAL_MAX_TOML_STATEMENTS {
        return Err(format!(
            "manifest exceeds the {CASUAL_MAX_TOML_STATEMENTS}-statement TOML audit cap"
        ));
    }
    if let Some(path) = casual_manifest_table_path(text)? {
        statements.push(CasualManifestStatement::Table {
            path,
            array: text.starts_with("[["),
            line,
        });
        return Ok(());
    }
    let Some((key, value)) = casual_manifest_assignment(text)? else {
        return Err(format!(
            "TOML statement at line {line} is neither a table header nor an assignment"
        ));
    };
    statements.push(CasualManifestStatement::Assignment {
        key,
        value: value.trim().to_string(),
        line,
    });
    Ok(())
}

/// One bounded lexical pass identifies only *top-level* TOML statements.
/// Newlines inside arrays and multiline strings remain part of the current
/// assignment, so a nested `["lib"]` value can never forge a `[lib]` header.
/// Inline tables, comments, and every string family are tracked explicitly;
/// malformed delimiter state and every resource cap refuse before semantic
/// package authority is derived.
fn toml_statements(manifest: &str) -> Result<Vec<CasualManifestStatement>, String> {
    if manifest.len() > CASUAL_MAX_MANIFEST_BYTES {
        return Err(format!(
            "manifest exceeds the {CASUAL_MAX_MANIFEST_BYTES}-byte TOML audit cap"
        ));
    }
    let source = manifest.as_bytes();
    let mut statements = Vec::new();
    let mut current = Vec::<u8>::new();
    let mut delimiters = Vec::<u8>::new();
    let mut quote = None::<CasualTomlQuote>;
    let mut escaped = false;
    let mut comment = false;
    let mut table_header = false;
    let mut assignment = false;
    let mut statement_started = false;
    let mut line = 1usize;
    let mut statement_line = 1usize;
    let mut cursor = 0usize;

    while cursor < source.len() {
        let byte = source[cursor];
        if comment {
            if byte != b'\n' {
                cursor += 1;
                continue;
            }
            comment = false;
        }

        if let Some(active) = quote {
            current.push(byte);
            if byte == b'\n' && delimiters.contains(&b'{') {
                return Err(format!(
                    "inline TOML table crosses line {line}; Cargo's admitted inline-table grammar is single-line"
                ));
            }
            match active {
                CasualTomlQuote::Basic => {
                    if byte == b'\n' {
                        return Err(format!("single-line TOML basic string crosses line {line}"));
                    }
                    if escaped {
                        escaped = false;
                    } else if byte == b'\\' {
                        escaped = true;
                    } else if byte == b'"' {
                        quote = None;
                    }
                }
                CasualTomlQuote::Literal => {
                    if byte == b'\n' {
                        return Err(format!(
                            "single-line TOML literal string crosses line {line}"
                        ));
                    }
                    if byte == b'\'' {
                        quote = None;
                    }
                }
                CasualTomlQuote::MultilineBasic => {
                    if escaped {
                        escaped = false;
                    } else if byte == b'\\' {
                        escaped = true;
                    } else if source.get(cursor..cursor.saturating_add(3)) == Some(b"\"\"\"") {
                        current.extend_from_slice(b"\"\"");
                        cursor += 2;
                        quote = None;
                    }
                }
                CasualTomlQuote::MultilineLiteral => {
                    if source.get(cursor..cursor.saturating_add(3)) == Some(b"'''") {
                        current.extend_from_slice(b"''");
                        cursor += 2;
                        quote = None;
                    }
                }
            }
            if byte == b'\n' {
                line = line.saturating_add(1);
            }
            cursor += 1;
            continue;
        }

        if byte == b'#' {
            comment = true;
            cursor += 1;
            continue;
        }
        if matches!(byte, b'"' | b'\'') {
            let triple = source.get(cursor..cursor.saturating_add(3))
                == Some(if byte == b'"' { b"\"\"\"" } else { b"'''" });
            quote = Some(match (byte, triple) {
                (b'"', false) => CasualTomlQuote::Basic,
                (b'\'', false) => CasualTomlQuote::Literal,
                (b'"', true) => CasualTomlQuote::MultilineBasic,
                (b'\'', true) => CasualTomlQuote::MultilineLiteral,
                _ => unreachable!("quote delimiter is basic or literal"),
            });
            current.push(byte);
            if triple {
                current.extend_from_slice(&[byte, byte]);
                cursor += 2;
            }
            cursor += 1;
            continue;
        }

        if byte == b'\n' {
            if delimiters.contains(&b'{') {
                return Err(format!(
                    "inline TOML table crosses line {line}; Cargo's admitted inline-table grammar is single-line"
                ));
            }
            if delimiters.is_empty() {
                casual_manifest_finish_statement(&mut statements, &mut current, statement_line)?;
                table_header = false;
                assignment = false;
                statement_started = false;
                statement_line = line.saturating_add(1);
            } else {
                current.push(b' ');
            }
            line = line.saturating_add(1);
            cursor += 1;
            continue;
        }

        if !statement_started && !byte.is_ascii_whitespace() {
            statement_started = true;
            statement_line = line;
            table_header = byte == b'[';
        }
        if !table_header {
            if byte == b'=' && delimiters.is_empty() {
                assignment = true;
            } else if assignment && matches!(byte, b'[' | b'{') {
                if delimiters.len() == CASUAL_MAX_TOML_DEPTH {
                    return Err(format!(
                        "TOML value at line {statement_line} exceeds the {CASUAL_MAX_TOML_DEPTH}-level delimiter-depth cap"
                    ));
                }
                delimiters.push(byte);
            } else if assignment && matches!(byte, b']' | b'}') {
                let expected = if byte == b']' { b'[' } else { b'{' };
                let Some(open) = delimiters.pop() else {
                    return Err(format!(
                        "TOML value at line {statement_line} closes {byte:?} without an opener"
                    ));
                };
                if open != expected {
                    return Err(format!(
                        "TOML value at line {statement_line} mismatches delimiter {open:?} with {byte:?}"
                    ));
                }
            }
        }
        current.push(byte);
        cursor += 1;
    }

    if quote.is_some() {
        return Err(format!(
            "unterminated TOML string beginning at or before line {statement_line}"
        ));
    }
    if !delimiters.is_empty() {
        return Err(format!(
            "unterminated TOML value delimiter beginning at line {statement_line}"
        ));
    }
    casual_manifest_finish_statement(&mut statements, &mut current, statement_line)?;
    Ok(statements)
}

fn casual_manifest_statements(manifest: &str) -> Result<Vec<CasualManifestStatement>, String> {
    let statements = toml_statements(manifest)?;
    for statement in &statements {
        if let CasualManifestStatement::Table {
            path, array: true, ..
        } = statement
            && path
                .first()
                .is_some_and(|key| matches!(key.as_str(), "package" | "lib"))
        {
            return Err("package/lib must be TOML tables, not arrays of tables".to_string());
        }
    }
    Ok(statements)
}

fn casual_manifest_string(value: &str) -> Result<String, String> {
    let value = value.trim();
    let Some(delimiter) = value.as_bytes().first().copied() else {
        return Err("missing TOML string value".to_string());
    };
    if delimiter == b'\'' {
        let close = value[1..]
            .find('\'')
            .map(|relative| relative + 1)
            .ok_or_else(|| "unterminated literal TOML string".to_string())?;
        let tail = value[close + 1..].trim();
        if !tail.is_empty() && !tail.starts_with('#') {
            return Err("unexpected tokens after TOML string".to_string());
        }
        let literal = &value[1..close];
        if literal.len() > CASUAL_MAX_PORTABLE_PATH_BYTES {
            return Err(format!(
                "TOML string exceeds the {CASUAL_MAX_PORTABLE_PATH_BYTES}-byte portable-path cap"
            ));
        }
        return Ok(literal.to_string());
    }
    if delimiter != b'"' {
        return Err("expected a quoted TOML string".to_string());
    }
    let mut escaped = false;
    let mut close = None;
    for (relative, byte) in value.as_bytes()[1..].iter().copied().enumerate() {
        if escaped {
            escaped = false;
        } else if byte == b'\\' {
            escaped = true;
        } else if byte == b'"' {
            close = Some(relative + 1);
            break;
        }
    }
    let close = close.ok_or_else(|| "unterminated basic TOML string".to_string())?;
    let tail = value[close + 1..].trim();
    if !tail.is_empty() && !tail.starts_with('#') {
        return Err("unexpected tokens after TOML string".to_string());
    }
    casual_toml_basic_string(&value[..=close])
}

fn casual_manifest_key_path(input: &str) -> Result<Vec<String>, String> {
    let mut cursor = 0usize;
    let bytes = input.as_bytes();
    let mut keys = Vec::new();
    let mut key_path_bytes = 0usize;
    loop {
        while bytes.get(cursor).is_some_and(u8::is_ascii_whitespace) {
            cursor += 1;
        }
        let Some(first) = bytes.get(cursor).copied() else {
            return Err("empty TOML key path".to_string());
        };
        let key = if matches!(first, b'\'' | b'"') {
            let delimiter = first;
            let start = cursor;
            cursor += 1;
            let mut escaped = false;
            let close = loop {
                let Some(byte) = bytes.get(cursor).copied() else {
                    return Err("unterminated quoted TOML key".to_string());
                };
                if delimiter == b'"' && escaped {
                    escaped = false;
                } else if delimiter == b'"' && byte == b'\\' {
                    escaped = true;
                } else if byte == delimiter {
                    break cursor;
                }
                cursor += 1;
            };
            cursor += 1;
            if delimiter == b'\'' {
                input[start + 1..close].to_string()
            } else {
                casual_toml_basic_string(&input[start..cursor])
                    .map_err(|error| format!("invalid quoted TOML key: {error}"))?
            }
        } else {
            let start = cursor;
            while bytes
                .get(cursor)
                .is_some_and(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
            {
                cursor += 1;
            }
            if cursor == start {
                return Err(format!(
                    "unsupported TOML key token starting at {:?}",
                    &input[start..]
                ));
            }
            input[start..cursor].to_string()
        };
        if key.len() > CASUAL_MAX_PORTABLE_PATH_BYTES {
            return Err(format!(
                "TOML key exceeds the {CASUAL_MAX_PORTABLE_PATH_BYTES}-byte portable-path cap"
            ));
        }
        key_path_bytes = key_path_bytes
            .checked_add(usize::from(!keys.is_empty()))
            .and_then(|bytes| bytes.checked_add(key.len()))
            .ok_or_else(|| "TOML key-path byte count overflowed".to_string())?;
        if key_path_bytes > CASUAL_MAX_PORTABLE_PATH_BYTES {
            return Err(format!(
                "TOML key path exceeds the {CASUAL_MAX_PORTABLE_PATH_BYTES}-byte portable-path cap"
            ));
        }
        keys.push(key);

        while bytes.get(cursor).is_some_and(u8::is_ascii_whitespace) {
            cursor += 1;
        }
        match bytes.get(cursor) {
            None => return Ok(keys),
            Some(b'.') => cursor += 1,
            Some(_) => {
                return Err(format!(
                    "unexpected TOML key-path suffix {:?}",
                    &input[cursor..]
                ));
            }
        }
    }
}

fn casual_manifest_key_is(actual: &[String], expected: &[&str]) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(actual, expected)| actual.as_str() == *expected)
}

fn casual_manifest_comment_free(input: &str) -> Result<&str, String> {
    let bytes = input.as_bytes();
    let mut quote = None;
    let mut escaped = false;
    for (index, byte) in bytes.iter().copied().enumerate() {
        match quote {
            Some(b'"') if escaped => escaped = false,
            Some(b'"') if byte == b'\\' => escaped = true,
            Some(delimiter) if byte == delimiter => quote = None,
            None if matches!(byte, b'\'' | b'"') => quote = Some(byte),
            None if byte == b'#' => return Ok(&input[..index]),
            Some(_) | None => {}
        }
    }
    if quote.is_some() {
        return Err("unterminated quote in TOML key/table syntax".to_string());
    }
    Ok(input)
}

fn casual_manifest_table_path(line: &str) -> Result<Option<Vec<String>>, String> {
    let header = casual_manifest_comment_free(line)?.trim();
    if !header.starts_with('[') {
        return Ok(None);
    }
    let inner = if header.starts_with("[[") {
        if !header.ends_with("]]") {
            return Err("unterminated TOML array-table header".to_string());
        }
        &header[2..header.len() - 2]
    } else {
        if !header.ends_with(']') {
            return Err("unterminated TOML table header".to_string());
        }
        &header[1..header.len() - 1]
    };
    casual_manifest_key_path(inner).map(Some)
}

fn casual_manifest_assignment(line: &str) -> Result<Option<(Vec<String>, &str)>, String> {
    let bytes = line.as_bytes();
    let mut quote = None;
    let mut escaped = false;
    for (index, byte) in bytes.iter().copied().enumerate() {
        match quote {
            Some(b'"') if escaped => escaped = false,
            Some(b'"') if byte == b'\\' => escaped = true,
            Some(delimiter) if byte == delimiter => quote = None,
            None if matches!(byte, b'\'' | b'"') => quote = Some(byte),
            None if byte == b'#' => return Ok(None),
            None if byte == b'=' => {
                let keys = casual_manifest_key_path(line[..index].trim())?;
                return Ok(Some((keys, &line[index + 1..])));
            }
            Some(_) | None => {}
        }
    }
    if quote.is_some() {
        return Err("unterminated quote in TOML assignment key".to_string());
    }
    Ok(None)
}

fn casual_manifest_library_root_from_statements(
    package_root: &str,
    statements: &[CasualManifestStatement],
    sources: &BTreeMap<String, String>,
) -> Result<Option<String>, String> {
    let mut section = Vec::<String>::new();
    let mut package_seen = false;
    let mut autolib = true;
    let mut lib_seen = false;
    let mut lib_path = None;
    for statement in statements {
        let (key, value, line_number) = match statement {
            CasualManifestStatement::Table { path, array, line } => {
                section.clone_from(path);
                if *array
                    && section
                        .first()
                        .is_some_and(|key| matches!(key.as_str(), "package" | "lib"))
                {
                    return Err(format!(
                        "{package_root}/Cargo.toml:{line}: package/lib must be TOML tables, not arrays of tables"
                    ));
                }
                if casual_manifest_key_is(&section, &["package"]) {
                    package_seen = true;
                } else if casual_manifest_key_is(&section, &["lib"]) {
                    if lib_seen {
                        return Err(format!(
                            "{package_root}/Cargo.toml declares [lib] more than once"
                        ));
                    }
                    lib_seen = true;
                }
                continue;
            }
            CasualManifestStatement::Assignment { key, value, line } => {
                (key.as_slice(), value.as_str(), *line)
            }
        };
        let mut full_key = section.clone();
        full_key.extend(key.iter().cloned());
        if full_key.first().is_some_and(|key| key == "package") {
            package_seen = true;
        }
        if full_key.first().is_some_and(|key| key == "lib") {
            lib_seen = true;
        }
        if casual_manifest_key_is(&full_key, &["package"])
            || casual_manifest_key_is(&full_key, &["lib"])
        {
            return Err(format!(
                "{package_root}/Cargo.toml:{line_number} uses an inline package/lib table; this audit requires an explicit or dotted table so target authority stays reviewable",
            ));
        }
        if casual_manifest_key_is(&full_key, &["package", "autolib"]) {
            autolib = match value.trim() {
                "true" => true,
                "false" => false,
                _ => {
                    return Err(format!(
                        "{package_root}/Cargo.toml:{line_number} has non-boolean package.autolib",
                    ));
                }
            };
        } else if casual_manifest_key_is(&full_key, &["lib", "path"]) {
            if lib_path.is_some() {
                return Err(format!(
                    "{package_root}/Cargo.toml declares lib.path more than once"
                ));
            }
            lib_path = Some(casual_manifest_string(value).map_err(|error| {
                format!("cannot parse {package_root}/Cargo.toml:{line_number} lib.path: {error}")
            })?);
        }
    }
    if !package_seen {
        return Ok(None);
    }
    let default = casual_join_portable(package_root, "src/lib.rs");
    let target = if lib_seen {
        if let Some(literal) = lib_path {
            casual_normalized_inclusion(&format!("{package_root}/Cargo.toml"), &literal)
                .map_err(|error| format!("cannot resolve {package_root} lib.path: {error}"))?
        } else {
            default
        }
    } else if autolib && sources.contains_key(&default) {
        default
    } else {
        return Ok(None);
    };
    if !target.ends_with(".rs") || !casual_path_is_inside(&target, package_root) {
        return Err(format!(
            "{package_root} library target escapes its package or is not Rust source: {target}"
        ));
    }
    if !sources.contains_key(&target) {
        return Err(format!(
            "{package_root} library target {target} is absent from the Rust-source inventory"
        ));
    }
    Ok(Some(target))
}

#[cfg(test)]
fn casual_manifest_library_root(
    package_root: &str,
    manifest: &str,
    sources: &BTreeMap<String, String>,
) -> Result<Option<String>, String> {
    let statements = casual_manifest_statements(manifest)
        .map_err(|error| format!("cannot parse {package_root}/Cargo.toml: {error}"))?;
    casual_manifest_library_root_from_statements(package_root, &statements, sources)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CasualRustEdition {
    Rust2018,
    Rust2021,
    Rust2024,
}

impl CasualRustEdition {
    fn parse(value: &str) -> Result<Self, String> {
        match value {
            "2018" => Ok(Self::Rust2018),
            "2021" => Ok(Self::Rust2021),
            "2024" => Ok(Self::Rust2024),
            "2015" => Err(
                "Rust 2015 has different extern/macro path authority and is unsupported by this scanner"
                    .to_string(),
            ),
            other => Err(format!(
                "unsupported Rust edition {other:?}; scanner authority is pinned to 2018, 2021, or 2024"
            )),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CasualPackageContext {
    library_root: String,
    package_root: String,
    edition: CasualRustEdition,
    trusted_extern_roots: BTreeSet<String>,
}

fn casual_trusted_extern_roots() -> BTreeSet<String> {
    ["core".to_string(), "std".to_string()]
        .into_iter()
        .collect()
}

fn casual_manifest_dependency_root(path: &[String]) -> Option<&str> {
    if path.len() >= 2
        && matches!(
            path[0].as_str(),
            "dependencies" | "dev-dependencies" | "build-dependencies"
        )
    {
        return Some(path[1].as_str());
    }
    // `then_some` evaluates its argument eagerly, so it indexed path[3] even
    // when the length guard was false and panicked on any shorter path.
    (path.len() >= 4
        && path[0] == "target"
        && matches!(
            path[2].as_str(),
            "dependencies" | "dev-dependencies" | "build-dependencies"
        ))
    .then(|| path[3].as_str())
}

fn casual_manifest_string_array(value: &str) -> Result<Vec<String>, String> {
    let value = value.trim();
    if !value.starts_with('[') || !value.ends_with(']') {
        return Err("expected a TOML array of strings".to_string());
    }
    let bytes = value.as_bytes();
    let mut cursor = 1usize;
    let end = value.len() - 1;
    let mut strings = Vec::new();
    while cursor < end {
        while cursor < end && bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        if cursor == end {
            break;
        }
        if bytes[cursor] == b',' {
            return Err(format!(
                "workspace path array has an empty element at byte {cursor}"
            ));
        }
        let delimiter = bytes[cursor];
        if !matches!(delimiter, b'\'' | b'"') {
            return Err(format!(
                "workspace path array has a non-string element at byte {cursor}"
            ));
        }
        let start = cursor;
        cursor += 1;
        let mut escaped = false;
        while cursor < end {
            let byte = bytes[cursor];
            if delimiter == b'"' && escaped {
                escaped = false;
            } else if delimiter == b'"' && byte == b'\\' {
                escaped = true;
            } else if byte == delimiter {
                break;
            }
            cursor += 1;
        }
        if cursor == end {
            return Err("unterminated string in workspace path array".to_string());
        }
        let token = &value[start..=cursor];
        let decoded = if delimiter == b'\'' {
            token[1..token.len() - 1].to_string()
        } else {
            casual_toml_basic_string(token)?
        };
        if strings.len() == CASUAL_MAX_PACKAGE_ENTRIES {
            return Err(format!(
                "workspace path array exceeds the {CASUAL_MAX_PACKAGE_ENTRIES}-entry cap"
            ));
        }
        strings.push(decoded);
        cursor += 1;
        while cursor < end && bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        if cursor < end && bytes[cursor] != b',' {
            return Err(format!(
                "workspace path array lacks a comma at byte {cursor}"
            ));
        }
        if cursor < end {
            cursor += 1;
        }
    }
    Ok(strings)
}

#[derive(Debug, Clone)]
struct CasualWorkspaceContext {
    edition: Option<CasualRustEdition>,
    members: BTreeSet<String>,
    excluded: BTreeSet<String>,
}

fn casual_workspace_path_identity(path: &str, kind: &str) -> Result<String, String> {
    if path.is_empty() {
        return Err(format!("workspace {kind} path must not be empty"));
    }
    if path
        .chars()
        .any(|character| matches!(character, '*' | '?' | '[' | ']'))
    {
        return Err(format!(
            "workspace {kind} path {path:?} uses a glob; exact scanner membership requires explicit normalized paths"
        ));
    }
    let normalized = casual_normalized_inclusion("Cargo.toml", path)
        .map_err(|error| format!("invalid workspace {kind} path {path:?}: {error}"))?;
    if normalized != path.trim_end_matches('/') {
        return Err(format!(
            "workspace {kind} path {path:?} is not normalized as {normalized:?}"
        ));
    }
    Ok(normalized)
}

fn casual_manifest_workspace_context(manifest: &str) -> Result<CasualWorkspaceContext, String> {
    let statements = casual_manifest_statements(manifest)
        .map_err(|error| format!("cannot parse workspace Cargo.toml: {error}"))?;
    let mut section = Vec::<String>::new();
    let mut edition = None;
    let mut members = BTreeSet::new();
    let mut excluded = BTreeSet::new();
    for statement in statements {
        match statement {
            CasualManifestStatement::Table { path, .. } => section = path,
            CasualManifestStatement::Assignment { key, value, line } => {
                let mut full_key = section.clone();
                full_key.extend(key);
                if casual_manifest_key_is(&full_key, &["workspace", "package", "edition"]) {
                    if edition.is_some() {
                        return Err(format!(
                            "workspace Cargo.toml:{line} declares workspace.package.edition more than once"
                        ));
                    }
                    let value = casual_manifest_string(&value).map_err(|error| {
                        format!(
                            "workspace Cargo.toml:{line} has invalid workspace.package.edition: {error}"
                        )
                    })?;
                    edition = Some(CasualRustEdition::parse(&value)?);
                } else if casual_manifest_key_is(&full_key, &["workspace", "members"])
                    || casual_manifest_key_is(&full_key, &["workspace", "exclude"])
                {
                    let kind = if full_key.last().is_some_and(|key| key == "members") {
                        "member"
                    } else {
                        "exclude"
                    };
                    let target = if kind == "member" {
                        &mut members
                    } else {
                        &mut excluded
                    };
                    for path in casual_manifest_string_array(&value).map_err(|error| {
                        format!("workspace Cargo.toml:{line} has invalid {kind} array: {error}")
                    })? {
                        let path = casual_workspace_path_identity(&path, kind)?;
                        if !target.insert(path.clone()) {
                            return Err(format!(
                                "workspace Cargo.toml:{line} declares duplicate {kind} path {path}"
                            ));
                        }
                    }
                }
            }
        }
    }
    if let Some(path) = members.intersection(&excluded).next() {
        return Err(format!(
            "workspace path {path} is declared as both a member and an exclusion"
        ));
    }
    Ok(CasualWorkspaceContext {
        edition,
        members,
        excluded,
    })
}

#[cfg(test)]
fn casual_manifest_workspace_edition(manifest: &str) -> Result<Option<CasualRustEdition>, String> {
    casual_manifest_workspace_context(manifest).map(|context| context.edition)
}

fn casual_manifest_library_context(
    package_root: &str,
    manifest: &str,
    sources: &BTreeMap<String, String>,
    workspace_edition: Option<CasualRustEdition>,
) -> Result<Option<CasualPackageContext>, String> {
    let statements = casual_manifest_statements(manifest)
        .map_err(|error| format!("cannot parse {package_root}/Cargo.toml: {error}"))?;
    let Some(library_root) =
        casual_manifest_library_root_from_statements(package_root, &statements, sources)?
    else {
        return Ok(None);
    };

    let mut section = Vec::<String>::new();
    let mut direct_edition = None;
    let mut inherits_workspace_edition = false;
    for statement in &statements {
        match statement {
            CasualManifestStatement::Table { path, line, .. } => {
                section.clone_from(path);
                if casual_manifest_dependency_root(path)
                    .is_some_and(|root| matches!(root, "std" | "core"))
                {
                    return Err(format!(
                        "{package_root}/Cargo.toml:{line} rebinds trusted std/core extern authority through a dependency table"
                    ));
                }
            }
            CasualManifestStatement::Assignment { key, value, line } => {
                let mut full_key = section.clone();
                full_key.extend(key.iter().cloned());
                if casual_manifest_dependency_root(&full_key)
                    .is_some_and(|root| matches!(root, "std" | "core"))
                {
                    return Err(format!(
                        "{package_root}/Cargo.toml:{line} rebinds trusted std/core extern authority through a dependency key"
                    ));
                }
                if casual_manifest_key_is(&full_key, &["package", "edition"]) {
                    if direct_edition.is_some() || inherits_workspace_edition {
                        return Err(format!(
                            "{package_root}/Cargo.toml:{line} declares package.edition more than once or ambiguously"
                        ));
                    }
                    let edition = casual_manifest_string(value).map_err(|error| {
                        format!(
                            "{package_root}/Cargo.toml:{line} has invalid package.edition: {error}"
                        )
                    })?;
                    direct_edition = Some(CasualRustEdition::parse(&edition)?);
                } else if casual_manifest_key_is(&full_key, &["package", "edition", "workspace"]) {
                    if direct_edition.is_some() || inherits_workspace_edition {
                        return Err(format!(
                            "{package_root}/Cargo.toml:{line} declares package.edition inheritance more than once or ambiguously"
                        ));
                    }
                    if value.trim() != "true" {
                        return Err(format!(
                            "{package_root}/Cargo.toml:{line} package.edition.workspace must be exactly true"
                        ));
                    }
                    inherits_workspace_edition = true;
                }
            }
        }
    }
    let edition = if let Some(edition) = direct_edition {
        edition
    } else if inherits_workspace_edition {
        workspace_edition.ok_or_else(|| {
            format!(
                "{package_root}/Cargo.toml inherits package.edition but workspace.package.edition is absent or unsupported"
            )
        })?
    } else {
        return Err(format!(
            "{package_root}/Cargo.toml omits package.edition; implicit Rust 2015 authority is unsupported"
        ));
    };

    Ok(Some(CasualPackageContext {
        library_root,
        package_root: package_root.to_string(),
        edition,
        trusted_extern_roots: casual_trusted_extern_roots(),
    }))
}

#[derive(Debug, Clone, Copy)]
struct CasualPackageDiscoveryLimits {
    directories: usize,
    entries: usize,
    manifests: usize,
}

const CASUAL_PACKAGE_DISCOVERY_LIMITS: CasualPackageDiscoveryLimits =
    CasualPackageDiscoveryLimits {
        directories: CASUAL_MAX_INVENTORY_DIRECTORIES,
        entries: CASUAL_MAX_INVENTORY_ENTRIES,
        manifests: CASUAL_MAX_PACKAGE_ENTRIES,
    };

fn casual_workspace_package_manifests(
    root: &Path,
    limits: CasualPackageDiscoveryLimits,
) -> Result<Vec<PathBuf>, String> {
    let root_metadata = std::fs::symlink_metadata(root)
        .map_err(|error| format!("cannot inspect workspace root {}: {error}", root.display()))?;
    if root_metadata.file_type().is_symlink() || !root_metadata.is_dir() {
        return Err(format!(
            "workspace root {} must be a non-symlink directory",
            root.display()
        ));
    }
    let canonical_workspace = std::fs::canonicalize(root).map_err(|error| {
        format!(
            "cannot canonicalize workspace root {}: {error}",
            root.display()
        )
    })?;

    let mut stack = Vec::<(PathBuf, PathBuf)>::new();
    let mut directory_count = 0usize;
    for owned in ["crates", "tools", "xtask"] {
        let path = root.join(owned);
        let metadata = std::fs::symlink_metadata(&path)
            .map_err(|error| format!("cannot inspect package root {}: {error}", path.display()))?;
        if metadata.file_type().is_symlink() || !metadata.is_dir() {
            return Err(format!(
                "package-discovery root {} must be a non-symlink directory",
                path.display()
            ));
        }
        let canonical = std::fs::canonicalize(&path).map_err(|error| {
            format!(
                "cannot canonicalize package-discovery root {}: {error}",
                path.display()
            )
        })?;
        if !canonical.starts_with(&canonical_workspace) {
            return Err(format!(
                "package-discovery root {} escapes canonical workspace {}",
                canonical.display(),
                canonical_workspace.display()
            ));
        }
        casual_increment_bounded_count(
            &mut directory_count,
            limits.directories,
            "Cargo package-discovery directory",
        )?;
        stack.push((path, canonical));
    }

    let mut entry_count = 0usize;
    let mut manifest_count = 0usize;
    let mut manifests = Vec::new();
    while let Some((directory, canonical_owned_root)) = stack.pop() {
        let entries = std::fs::read_dir(&directory)
            .map_err(|error| format!("cannot read {}: {error}", directory.display()))?;
        let mut entries = entries
            .map(|entry| {
                casual_increment_bounded_count(
                    &mut entry_count,
                    limits.entries,
                    "Cargo package-discovery entry",
                )?;
                entry.map_err(|error| {
                    format!(
                        "cannot enumerate package directory {}: {error}",
                        directory.display()
                    )
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        entries.sort_by_key(std::fs::DirEntry::file_name);
        for entry in entries {
            let path = entry.path();
            let file_type = entry
                .file_type()
                .map_err(|error| format!("cannot inspect {}: {error}", path.display()))?;
            if file_type.is_symlink() {
                return Err(format!(
                    "refusing symlink during Cargo package discovery: {}",
                    path.display()
                ));
            }
            if file_type.is_dir() {
                let canonical = std::fs::canonicalize(&path).map_err(|error| {
                    format!(
                        "cannot canonicalize package directory {}: {error}",
                        path.display()
                    )
                })?;
                if !canonical.starts_with(&canonical_owned_root) {
                    return Err(format!(
                        "package directory {} escapes owned canonical root {}",
                        canonical.display(),
                        canonical_owned_root.display()
                    ));
                }
                casual_increment_bounded_count(
                    &mut directory_count,
                    limits.directories,
                    "Cargo package-discovery directory",
                )?;
                stack.push((path, canonical_owned_root.clone()));
                continue;
            }
            if !file_type.is_file() || entry.file_name() != "Cargo.toml" {
                continue;
            }
            let canonical = std::fs::canonicalize(&path).map_err(|error| {
                format!(
                    "cannot canonicalize Cargo manifest {}: {error}",
                    path.display()
                )
            })?;
            if !canonical.starts_with(&canonical_owned_root) {
                return Err(format!(
                    "Cargo manifest {} escapes owned canonical root {}",
                    canonical.display(),
                    canonical_owned_root.display()
                ));
            }
            casual_increment_bounded_count(
                &mut manifest_count,
                limits.manifests,
                "Cargo package manifest",
            )?;
            manifests.push(path);
        }
    }
    manifests.sort();
    manifests.dedup();
    Ok(manifests)
}

fn casual_workspace_library_contexts(
    root: &Path,
    sources: &BTreeMap<String, String>,
) -> Result<Vec<CasualPackageContext>, String> {
    let workspace_manifest_path = root.join("Cargo.toml");
    let workspace_manifest = casual_read_bounded_utf8(
        &workspace_manifest_path,
        CASUAL_MAX_MANIFEST_BYTES,
        "workspace Cargo manifest",
    )?;
    let workspace = casual_manifest_workspace_context(&workspace_manifest)?;
    let manifests = casual_workspace_package_manifests(root, CASUAL_PACKAGE_DISCOVERY_LIMITS)?;
    let mut contexts = Vec::new();
    let mut seen_packages = BTreeSet::new();
    for manifest_path in manifests {
        let package = manifest_path.parent().ok_or_else(|| {
            format!(
                "Cargo manifest {} has no package directory",
                manifest_path.display()
            )
        })?;
        let package_root = casual_inventory_relative(root, package)?;
        if !seen_packages.insert(package_root.clone()) {
            return Err(format!(
                "Cargo package {package_root} was discovered through more than one manifest identity"
            ));
        }
        let manifest =
            casual_read_bounded_utf8(&manifest_path, CASUAL_MAX_MANIFEST_BYTES, "Cargo manifest")
                .map_err(|error| format!("cannot read {package_root}/Cargo.toml: {error}"))?;
        let inherited_edition = (workspace.members.contains(&package_root)
            && !workspace.excluded.contains(&package_root))
        .then_some(workspace.edition)
        .flatten();
        if let Some(context) =
            casual_manifest_library_context(&package_root, &manifest, sources, inherited_edition)?
        {
            contexts.push(context);
        }
    }
    Ok(contexts)
}

#[cfg(test)]
fn casual_workspace_library_roots(
    root: &Path,
    sources: &BTreeMap<String, String>,
) -> Result<Vec<(String, String)>, String> {
    casual_workspace_library_contexts(root, sources).map(|contexts| {
        contexts
            .into_iter()
            .map(|context| (context.library_root, context.package_root))
            .collect()
    })
}

fn casual_fixture_library_roots(sources: &BTreeMap<String, String>) -> Vec<(String, String)> {
    sources
        .keys()
        .filter(|path| path.starts_with("crates/") && path.ends_with("/src/lib.rs"))
        .filter_map(|path| {
            path.strip_suffix("/src/lib.rs")
                .map(|package| (path.clone(), package.to_string()))
        })
        .collect()
}

fn protected_print_macro(name: &str) -> bool {
    matches!(name, "print" | "println" | "eprint" | "eprintln" | "dbg")
}

fn casual_raw_identifier_start(tokens: &[CasualRustToken<'_>], identifier: usize) -> usize {
    if identifier >= 2 && tokens[identifier - 2].text == "r" && tokens[identifier - 1].text == "#" {
        identifier - 2
    } else {
        identifier
    }
}

fn casual_unraw_keyword_at(tokens: &[CasualRustToken<'_>], index: usize, keyword: &str) -> bool {
    tokens.get(index).is_some_and(|token| token.text == keyword)
        && !(index >= 2 && tokens[index - 2].text == "r" && tokens[index - 1].text == "#")
}

fn casual_macro_path_start(tokens: &[CasualRustToken<'_>], identifier: usize) -> usize {
    let mut start = casual_raw_identifier_start(tokens, identifier);
    loop {
        if start < 2 || tokens[start - 2].text != ":" || tokens[start - 1].text != ":" {
            break;
        }
        let separator = start - 2;
        if separator == 0 {
            start = 0;
            break;
        }
        let previous = separator - 1;
        if !casual_token_is_identifier(tokens[previous].text) {
            start = separator;
            break;
        }
        start = casual_raw_identifier_start(tokens, previous);
    }
    start
}

fn casual_protected_name_binding(
    tokens: &[CasualRustToken<'_>],
    use_statement_mask: &[bool],
    index: usize,
) -> Option<&'static str> {
    let name_start = casual_raw_identifier_start(tokens, index);
    if name_start > 0 && tokens[name_start - 1].text == "as" {
        return Some("import bound to protected name");
    }
    if tokens
        .get(index + 1)
        .is_some_and(|token| token.text == "as")
    {
        return Some("protected name renamed by import");
    }
    if name_start >= 2
        && tokens[name_start - 2].text == "macro_rules"
        && tokens[name_start - 1].text == "!"
    {
        return Some("local macro declaration uses protected name");
    }
    if name_start >= 1 && tokens[name_start - 1].text == "macro" {
        return Some("local macro declaration uses protected name");
    }
    if name_start >= 2
        && tokens[name_start - 2].text == "extern"
        && tokens[name_start - 1].text == "crate"
    {
        return Some("extern crate binds a protected macro-capable name");
    }

    if use_statement_mask[index] {
        return Some("import binds or resolves through protected name");
    }
    None
}

fn casual_use_declaration_at(tokens: &[CasualRustToken<'_>], index: usize) -> bool {
    casual_unraw_keyword_at(tokens, index, "use")
        // Rust 2024 precise capturing uses `impl Trait + use<...>`. A use
        // declaration cannot begin with `<`, so distinguish that syntax before
        // any import-authority analysis treats it as a statement.
        && tokens
            .get(index + 1)
            .is_none_or(|token| token.text != "<")
}

fn casual_use_statement_mask(
    tokens: &[CasualRustToken<'_>],
    structural_mask: &[bool],
) -> Vec<bool> {
    let mut mask = vec![false; tokens.len()];
    let mut in_use = false;
    for index in 0..tokens.len() {
        if !structural_mask[index] && casual_use_declaration_at(tokens, index) {
            in_use = true;
        }
        mask[index] = in_use;
        if in_use && tokens[index].text == ";" {
            in_use = false;
        }
    }
    mask
}

#[derive(Debug, Clone, Copy)]
struct CasualUseGroupAuthority {
    inherited_local: bool,
    branch_local: bool,
    at_branch_start: bool,
}

#[derive(Debug, Clone)]
struct CasualUseLeaf {
    source: Vec<String>,
    alias: String,
    absolute: bool,
    at: usize,
    scope: Option<usize>,
}

#[derive(Debug, Default)]
struct CasualIncludeMacroAuthority {
    aliases: BTreeSet<String>,
    local_root_conflicts: BTreeSet<String>,
    extern_root_conflicts: BTreeSet<String>,
    legacy_or_glob_ambiguity: bool,
}

#[derive(Debug, Clone, Copy)]
struct CasualUseLimits {
    nesting: usize,
    declarations: usize,
    leaves: usize,
    segments: usize,
    bytes: usize,
    edges: usize,
    work: usize,
}

const CASUAL_USE_LIMITS: CasualUseLimits = CasualUseLimits {
    nesting: CASUAL_MAX_USE_NESTING,
    declarations: CASUAL_MAX_USE_DECLARATIONS,
    leaves: CASUAL_MAX_USE_LEAVES,
    segments: CASUAL_MAX_USE_SEGMENTS,
    bytes: CASUAL_MAX_USE_BYTES,
    edges: CASUAL_MAX_USE_EDGES,
    work: CASUAL_MAX_USE_WORK,
};

#[derive(Debug, Default)]
struct CasualUseBudget {
    declarations: usize,
    leaves: usize,
    segments: usize,
    bytes: usize,
    edges: usize,
    work: usize,
}

#[derive(Debug)]
struct CasualUseTask {
    start: usize,
    end: usize,
    prefix: Vec<String>,
    absolute: bool,
    depth: usize,
    scope: Option<usize>,
}

fn casual_use_charge(
    value: &mut usize,
    amount: usize,
    cap: usize,
    kind: &str,
) -> Result<(), String> {
    let next = value
        .checked_add(amount)
        .ok_or_else(|| format!("{kind} accounting overflowed"))?;
    if next > cap {
        return Err(format!("{kind} exceeds the {cap}-unit use-tree audit cap"));
    }
    *value = next;
    Ok(())
}

fn casual_push_use_group_tasks(
    tokens: &[CasualRustToken<'_>],
    pairs: &[Option<usize>],
    task: &CasualUseTask,
    open: usize,
    prefix: &[String],
    absolute: bool,
    limits: CasualUseLimits,
    budget: &mut CasualUseBudget,
    tasks: &mut Vec<CasualUseTask>,
) -> Result<(), String> {
    let close = pairs
        .get(open)
        .copied()
        .flatten()
        .ok_or_else(|| "unpaired group in use declaration".to_string())?;
    if close >= task.end {
        return Err("use group crosses its declaration terminator".to_string());
    }
    let depth = task.depth.saturating_add(1);
    if depth > limits.nesting {
        return Err(format!(
            "use-tree nesting exceeds the {}-level audit cap",
            limits.nesting
        ));
    }
    let mut branches = Vec::<(usize, usize)>::new();
    let mut branch_start = open + 1;
    let mut cursor = branch_start;
    while cursor < close {
        casual_use_charge(&mut budget.work, 1, limits.work, "use-tree work")?;
        if matches!(tokens[cursor].text, "(" | "[" | "{") {
            cursor =
                pairs[cursor].ok_or_else(|| "unpaired delimiter in use group".to_string())? + 1;
            continue;
        }
        if tokens[cursor].text == "," {
            if branch_start < cursor {
                branches.push((branch_start, cursor));
            }
            branch_start = cursor + 1;
        }
        cursor += 1;
    }
    if branch_start < close {
        branches.push((branch_start, close));
    }
    casual_use_charge(
        &mut budget.edges,
        branches.len(),
        limits.edges,
        "use-tree edge count",
    )?;
    for (start, end) in branches.into_iter().rev() {
        tasks.push(CasualUseTask {
            start,
            end,
            prefix: prefix.to_vec(),
            absolute,
            depth,
            scope: task.scope,
        });
    }
    Ok(())
}

fn casual_parse_use_declaration(
    path: &str,
    tokens: &[CasualRustToken<'_>],
    pairs: &[Option<usize>],
    start: usize,
    end: usize,
    scope: Option<usize>,
    limits: CasualUseLimits,
    budget: &mut CasualUseBudget,
    leaves: &mut Vec<CasualUseLeaf>,
) -> Result<bool, String> {
    let mut tasks = vec![CasualUseTask {
        start,
        end,
        prefix: Vec::new(),
        absolute: false,
        depth: 0,
        scope,
    }];
    let mut has_glob = false;
    while let Some(task) = tasks.pop() {
        casual_use_charge(&mut budget.work, 1, limits.work, "use-tree work")?;
        let mut cursor = task.start;
        let mut absolute = task.absolute;
        if tokens.get(cursor).is_some_and(|token| token.text == ":")
            && tokens
                .get(cursor.saturating_add(1))
                .is_some_and(|token| token.text == ":")
        {
            if !task.prefix.is_empty() {
                return Err("absolute path inside a prefixed use group is unsupported".to_string());
            }
            absolute = true;
            cursor += 2;
        }
        if tokens.get(cursor).is_some_and(|token| token.text == "{") {
            casual_push_use_group_tasks(
                tokens,
                pairs,
                &task,
                cursor,
                &task.prefix,
                absolute,
                limits,
                budget,
                &mut tasks,
            )?;
            continue;
        }
        if tokens.get(cursor).is_some_and(|token| token.text == "*") {
            if task.prefix.is_empty() {
                return Err("unrooted glob use leaf is unsupported".to_string());
            }
            if cursor + 1 != task.end {
                return Err("glob use leaf has an unsupported suffix".to_string());
            }
            has_glob = true;
            continue;
        }

        let at = cursor;
        let mut source = task.prefix.clone();
        loop {
            let Some((segment, after_segment)) = casual_identifier_at(tokens, cursor) else {
                return Err(format!(
                    "expected authority path segment in use declaration at token {cursor}"
                ));
            };
            casual_authority_identifier(segment, "use-path", path)?;
            casual_use_charge(
                &mut budget.segments,
                1,
                limits.segments,
                "use-tree segment count",
            )?;
            casual_use_charge(
                &mut budget.bytes,
                segment.len(),
                limits.bytes,
                "use-tree identifier bytes",
            )?;
            source.push(segment.to_string());
            cursor = after_segment;
            if cursor >= task.end {
                break;
            }
            if tokens.get(cursor).is_some_and(|token| token.text == "as") {
                break;
            }
            if tokens.get(cursor).is_none_or(|token| token.text != ":")
                || tokens
                    .get(cursor.saturating_add(1))
                    .is_none_or(|token| token.text != ":")
            {
                return Err(format!(
                    "unsupported suffix in use declaration at byte {}",
                    tokens[cursor].start
                ));
            }
            cursor += 2;
            if tokens.get(cursor).is_some_and(|token| token.text == "*") {
                cursor += 1;
                if cursor != task.end {
                    return Err("glob use leaf has an unsupported suffix".to_string());
                }
                has_glob = true;
                break;
            }
            if tokens.get(cursor).is_some_and(|token| token.text == "{") {
                casual_push_use_group_tasks(
                    tokens, pairs, &task, cursor, &source, absolute, limits, budget, &mut tasks,
                )?;
                cursor = task.end;
                break;
            }
        }
        if has_glob
            && cursor == task.end
            && tokens
                .get(cursor.saturating_sub(1))
                .is_some_and(|token| token.text == "*")
        {
            continue;
        }
        if cursor == task.end
            && tokens
                .get(cursor.saturating_sub(1))
                .is_some_and(|token| token.text == "}")
        {
            continue;
        }
        let alias = if tokens.get(cursor).is_some_and(|token| token.text == "as") {
            let Some((alias, after_alias)) = casual_identifier_at(tokens, cursor + 1) else {
                return Err("use rename lacks an identifier alias".to_string());
            };
            casual_authority_identifier(alias, "use-alias", path)?;
            if after_alias != task.end {
                return Err(format!(
                    "unsupported suffix after use alias at byte {}",
                    tokens[after_alias].start
                ));
            }
            casual_use_charge(
                &mut budget.bytes,
                alias.len(),
                limits.bytes,
                "use-tree identifier bytes",
            )?;
            alias.to_string()
        } else if source.last().is_some_and(|segment| segment == "self") && source.len() > 1 {
            source[source.len() - 2].clone()
        } else {
            source
                .last()
                .ok_or_else(|| "empty use leaf".to_string())?
                .clone()
        };
        casual_use_charge(&mut budget.leaves, 1, limits.leaves, "use-tree leaf count")?;
        leaves.push(CasualUseLeaf {
            source,
            alias,
            absolute,
            at,
            scope,
        });
    }
    Ok(has_glob)
}

fn casual_production_use_leaves_with_limits(
    path: &str,
    tokens: &[CasualRustToken<'_>],
    pairs: &[Option<usize>],
    structural_mask: &[bool],
    test_mask: &[bool],
    containers: &[Option<usize>],
    limits: CasualUseLimits,
) -> Result<(Vec<CasualUseLeaf>, bool), String> {
    let mut leaves = Vec::new();
    let mut has_glob = false;
    let mut budget = CasualUseBudget::default();
    let mut index = 0usize;
    while index < tokens.len() {
        if structural_mask[index] || test_mask[index] || !casual_use_declaration_at(tokens, index) {
            index += 1;
            continue;
        }
        let mut end = index + 1;
        while tokens.get(end).is_some_and(|token| token.text != ";") {
            end += 1;
        }
        if tokens.get(end).is_none_or(|token| token.text != ";") {
            return Err(format!(
                "unterminated use declaration at byte {}",
                tokens[index].start
            ));
        }
        casual_use_charge(
            &mut budget.declarations,
            1,
            limits.declarations,
            "use declaration count",
        )?;
        has_glob |= casual_parse_use_declaration(
            path,
            tokens,
            pairs,
            index + 1,
            end,
            containers[index],
            limits,
            &mut budget,
            &mut leaves,
        )?;
        index = end + 1;
    }
    Ok((leaves, has_glob))
}

fn casual_production_use_leaves(
    path: &str,
    tokens: &[CasualRustToken<'_>],
    pairs: &[Option<usize>],
    structural_mask: &[bool],
    test_mask: &[bool],
    containers: &[Option<usize>],
) -> Result<(Vec<CasualUseLeaf>, bool), String> {
    casual_production_use_leaves_with_limits(
        path,
        tokens,
        pairs,
        structural_mask,
        test_mask,
        containers,
        CASUAL_USE_LIMITS,
    )
}

fn casual_use_leaf_is_builtin_include(leaf: &CasualUseLeaf) -> bool {
    matches!(
        leaf.source.as_slice(),
        [root, macro_name]
            if matches!(root.as_str(), "std" | "core") && macro_name == "include"
    )
}

fn casual_include_macro_authority_with_limits(
    path: &str,
    tokens: &[CasualRustToken<'_>],
    pairs: &[Option<usize>],
    attributes: &[CasualAttribute],
    structural_mask: &[bool],
    test_mask: &[bool],
    containers: &[Option<usize>],
    package: &CasualPackageContext,
    propagation_edge_cap: usize,
    propagation_work_cap: usize,
) -> Result<CasualIncludeMacroAuthority, String> {
    let (leaves, has_glob) =
        casual_production_use_leaves(path, tokens, pairs, structural_mask, test_mask, containers)?;
    let mut authority = CasualIncludeMacroAuthority {
        legacy_or_glob_ambiguity: has_glob,
        ..CasualIncludeMacroAuthority::default()
    };

    for attribute in attributes {
        if structural_mask[attribute.hash] || test_mask[attribute.hash] {
            continue;
        }
        let interior = &tokens[attribute.bracket + 1..attribute.close];
        let name = casual_identifier_at(interior, 0).map(|(name, _)| name);
        if name == Some("macro_use")
            || (name == Some("cfg_attr") && interior.iter().any(|token| token.text == "macro_use"))
        {
            authority.legacy_or_glob_ambiguity = true;
        }
    }

    for leaf in &leaves {
        if (casual_use_leaf_is_builtin_include(leaf)
            || leaf.alias == "include"
            || leaf.source.last().is_some_and(|name| name == "include"))
            && leaf.scope.is_some()
        {
            return Err(format!(
                "scoped include import at token {} is unsupported; include authority must be a package-module binding",
                leaf.at
            ));
        }
        if matches!(leaf.alias.as_str(), "std" | "core")
            && !(leaf.source.len() == 1 && leaf.source[0] == leaf.alias)
        {
            authority.local_root_conflicts.insert(leaf.alias.clone());
        }
    }
    for index in 0..tokens.len() {
        if structural_mask[index] || test_mask[index] {
            continue;
        }
        if tokens[index].text == "mod"
            && let Some((name, _)) = casual_module_name(tokens, index + 1)
            && matches!(name.as_str(), "std" | "core")
        {
            authority.local_root_conflicts.insert(name);
        }
        if casual_unraw_keyword_at(tokens, index, "extern")
            && casual_unraw_keyword_at(tokens, index + 1, "crate")
            && let Some((source, after_source)) = casual_identifier_at(tokens, index + 2)
            && tokens
                .get(after_source)
                .is_some_and(|token| token.text == "as")
            && let Some((alias, _)) = casual_identifier_at(tokens, after_source + 1)
            && matches!(alias, "std" | "core")
            && source != alias
        {
            authority.extern_root_conflicts.insert(alias.to_string());
        }
    }

    let mut resolved = vec![false; leaves.len()];
    let mut consumers = BTreeMap::<String, Vec<usize>>::new();
    let mut ready = Vec::<String>::new();
    let mut propagation_edges = 0usize;
    for (index, leaf) in leaves.iter().enumerate() {
        if casual_use_leaf_is_builtin_include(leaf) {
            let root = &leaf.source[0];
            if !package.trusted_extern_roots.contains(root) {
                return Err(format!(
                    "built-in include import at token {} uses untrusted extern root {root} under {:?}",
                    leaf.at, package.edition
                ));
            }
            let root_conflicted = authority.extern_root_conflicts.contains(root)
                || (!leaf.absolute && authority.local_root_conflicts.contains(root));
            if root_conflicted {
                return Err(format!(
                    "built-in include import at token {} uses ambiguously rebound {root} authority",
                    leaf.at
                ));
            }
            resolved[index] = true;
            if leaf.alias != "_" && authority.aliases.insert(leaf.alias.clone()) {
                ready.push(leaf.alias.clone());
            }
        } else if leaf.alias == "include"
            || leaf.source.last().is_some_and(|name| name == "include")
        {
            return Err(format!(
                "use declaration at token {} imports or binds a non-std/core macro as include; built-in include authority is ambiguous",
                leaf.at
            ));
        } else {
            let dependency = match leaf.source.as_slice() {
                [name] => Some(name),
                [self_keyword, name] if self_keyword == "self" => Some(name),
                _ => None,
            };
            if let Some(dependency) = dependency {
                propagation_edges = propagation_edges
                    .checked_add(1)
                    .ok_or_else(|| "include-alias propagation edge count overflowed".to_string())?;
                if propagation_edges > propagation_edge_cap {
                    return Err(format!(
                        "include-alias propagation exceeds the {propagation_edge_cap}-edge audit cap"
                    ));
                }
                consumers.entry(dependency.clone()).or_default().push(index);
            }
        }
    }

    let mut work = 0usize;
    while let Some(alias) = ready.pop() {
        casual_use_charge(
            &mut work,
            1,
            propagation_work_cap,
            "include-alias propagation work",
        )?;
        let Some(indices) = consumers.get(&alias) else {
            continue;
        };
        for &index in indices {
            casual_use_charge(
                &mut work,
                1,
                propagation_work_cap,
                "include-alias propagation work",
            )?;
            if resolved[index] {
                continue;
            }
            resolved[index] = true;
            let leaf = &leaves[index];
            if leaf.alias != "_" && authority.aliases.insert(leaf.alias.clone()) {
                ready.push(leaf.alias.clone());
            }
        }
    }

    for (index, leaf) in leaves.iter().enumerate() {
        if !resolved[index]
            && leaf
                .source
                .last()
                .is_some_and(|name| authority.aliases.contains(name))
        {
            return Err(format!(
                "include alias source at token {} is qualified through an unproven module path",
                leaf.at
            ));
        }
    }

    for alias in &authority.aliases {
        let bindings = leaves
            .iter()
            .enumerate()
            .filter(|(_, leaf)| &leaf.alias == alias)
            .collect::<Vec<_>>();
        if bindings.len() != 1 || !resolved[bindings[0].0] {
            return Err(format!(
                "include alias {alias} has {} conflicting or unresolved use bindings",
                bindings.len()
            ));
        }
    }

    for index in 0..tokens.len() {
        if structural_mask[index] || test_mask[index] {
            continue;
        }
        let declaration = if tokens[index].text == "macro_rules"
            && tokens.get(index + 1).is_some_and(|token| token.text == "!")
        {
            casual_identifier_at(tokens, index + 2).map(|(name, _)| name)
        } else if tokens[index].text == "macro" {
            casual_identifier_at(tokens, index + 1).map(|(name, _)| name)
        } else {
            None
        };
        if let Some(name) = declaration {
            casual_authority_identifier(name, "macro declaration", path)?;
        }
    }
    Ok(authority)
}

fn casual_include_macro_authority(
    path: &str,
    tokens: &[CasualRustToken<'_>],
    pairs: &[Option<usize>],
    attributes: &[CasualAttribute],
    structural_mask: &[bool],
    test_mask: &[bool],
    containers: &[Option<usize>],
    package: &CasualPackageContext,
) -> Result<CasualIncludeMacroAuthority, String> {
    casual_include_macro_authority_with_limits(
        path,
        tokens,
        pairs,
        attributes,
        structural_mask,
        test_mask,
        containers,
        package,
        CASUAL_MAX_USE_EDGES,
        CASUAL_MAX_USE_WORK,
    )
}

fn casual_macro_path_identifiers<'source>(
    tokens: &[CasualRustToken<'source>],
    identifier: usize,
) -> Option<(bool, Vec<&'source str>)> {
    let mut cursor = casual_macro_path_start(tokens, identifier);
    let absolute = tokens.get(cursor)?.text == ":"
        && tokens
            .get(cursor + 1)
            .is_some_and(|token| token.text == ":");
    if absolute {
        cursor += 2;
    }
    let mut path = Vec::new();
    loop {
        let (name, after_name) = casual_identifier_at(tokens, cursor)?;
        path.push(name);
        cursor = after_name;
        if cursor == identifier + 1 {
            return Some((absolute, path));
        }
        if tokens.get(cursor)?.text != ":" || tokens.get(cursor + 1)?.text != ":" {
            return None;
        }
        cursor += 2;
    }
}

fn casual_include_invocation_alias(
    tokens: &[CasualRustToken<'_>],
    index: usize,
    authority: &CasualIncludeMacroAuthority,
) -> Result<Option<String>, String> {
    if tokens.get(index + 1).is_none_or(|token| token.text != "!") {
        return Ok(None);
    }
    let Some((absolute, path)) = casual_macro_path_identifiers(tokens, index) else {
        return Ok(None);
    };
    let Some(name) = path.last().copied() else {
        return Ok(None);
    };
    if name == "include" {
        let root = match path.as_slice() {
            ["include"] => None,
            [root, "include"] if matches!(*root, "std" | "core") => Some(*root),
            _ => {
                return Err(format!(
                    "macro path ending in include at byte {} is not lexically the built-in std/core include macro",
                    tokens[index].start
                ));
            }
        };
        if let Some(root) = root {
            if authority.extern_root_conflicts.contains(root)
                || (!absolute && authority.local_root_conflicts.contains(root))
            {
                return Err(format!(
                    "{root}::include! at byte {} has ambiguously rebound root authority",
                    tokens[index].start
                ));
            }
        } else if authority.legacy_or_glob_ambiguity {
            return Err(format!(
                "unqualified include! at byte {} has legacy/glob macro authority ambiguity",
                tokens[index].start
            ));
        }
        return Ok(Some("include".to_string()));
    }
    if !authority.aliases.contains(name) {
        return Ok(None);
    }
    if absolute || path.len() != 1 || authority.legacy_or_glob_ambiguity {
        return Err(format!(
            "include alias {name}! at byte {} has qualified, legacy, or glob authority ambiguity",
            tokens[index].start
        ));
    }
    Ok(Some(name.to_string()))
}

fn casual_use_glob_authority(
    tokens: &[CasualRustToken<'_>],
    start: usize,
    end: usize,
) -> (bool, bool) {
    let mut groups = vec![CasualUseGroupAuthority {
        inherited_local: false,
        branch_local: false,
        at_branch_start: true,
    }];
    let mut has_glob = false;
    let mut every_glob_local = true;
    for index in start..end {
        let text = tokens[index].text;
        match text {
            "{" => {
                let inherited_local = groups
                    .last()
                    .expect("the synthetic root use group remains present")
                    .branch_local;
                groups
                    .last_mut()
                    .expect("the synthetic root use group remains present")
                    .at_branch_start = false;
                groups.push(CasualUseGroupAuthority {
                    inherited_local,
                    branch_local: inherited_local,
                    at_branch_start: true,
                });
            }
            "}" => {
                if groups.len() > 1 {
                    groups.pop();
                }
            }
            "," => {
                let current = groups
                    .last_mut()
                    .expect("the synthetic root use group remains present");
                current.branch_local = current.inherited_local;
                current.at_branch_start = true;
            }
            "*" => {
                let current = groups
                    .last_mut()
                    .expect("the synthetic root use group remains present");
                has_glob = true;
                every_glob_local &= current.branch_local;
                current.at_branch_start = false;
            }
            ":" if groups
                .last()
                .expect("the synthetic root use group remains present")
                .at_branch_start =>
            {
                // A leading `::` explicitly selects the extern prelude and
                // overrides any inherited local prefix conservatively.
                let current = groups
                    .last_mut()
                    .expect("the synthetic root use group remains present");
                current.branch_local = false;
                current.at_branch_start = false;
            }
            _ if groups
                .last()
                .expect("the synthetic root use group remains present")
                .at_branch_start
                && casual_token_is_identifier(text) =>
            {
                let current = groups
                    .last_mut()
                    .expect("the synthetic root use group remains present");
                current.branch_local =
                    current.inherited_local || matches!(text, "crate" | "self" | "super");
                current.at_branch_start = false;
            }
            _ => {}
        }
    }
    (has_glob, every_glob_local)
}

fn casual_macro_authority_hazards(
    tokens: &[CasualRustToken<'_>],
    attributes: &[CasualAttribute],
    structural_mask: &[bool],
    test_mask: &[bool],
    line_starts: &[usize],
) -> Result<Vec<(usize, String)>, String> {
    let mut hazards = Vec::new();
    for attribute in attributes {
        if structural_mask[attribute.hash] || test_mask[attribute.hash] {
            continue;
        }
        let interior = &tokens[attribute.bracket + 1..attribute.close];
        let attribute_name = casual_identifier_at(interior, 0).map(|(name, _)| name);
        let can_remove_std = attribute_name
            .is_some_and(|name| matches!(name, "no_std" | "no_core" | "no_implicit_prelude"))
            || (attribute_name == Some("cfg_attr")
                && interior.iter().any(|token| {
                    matches!(token.text, "no_std" | "no_core" | "no_implicit_prelude")
                }));
        if can_remove_std {
            casual_push_authority_hazard(
                &mut hazards,
                casual_line_for_byte(line_starts, tokens[attribute.hash].start),
                "an allowlisted absolute ::std macro requires the compiler-provided std extern-prelude binding; no_std/no_core/no_implicit_prelude can remove or rebind that authority".to_string(),
            )?;
        }
        if attribute.inner {
            continue;
        }
        let imports_macros = attribute_name == Some("macro_use")
            || (attribute_name == Some("cfg_attr")
                && interior.iter().any(|token| token.text == "macro_use"));
        if imports_macros {
            casual_push_authority_hazard(
                &mut hazards,
                casual_line_for_byte(line_starts, tokens[attribute.hash].start),
                "legacy or conditional #[macro_use] can inject a protected macro name".to_string(),
            )?;
        }
    }

    for index in 0..tokens.len() {
        if structural_mask[index]
            || test_mask[index]
            || !casual_unraw_keyword_at(tokens, index, "extern")
            || !casual_unraw_keyword_at(tokens, index + 1, "crate")
        {
            continue;
        }
        let Some((source_name, after_source)) = casual_identifier_at(tokens, index + 2) else {
            continue;
        };
        if tokens
            .get(after_source)
            .is_none_or(|token| token.text != "as")
        {
            continue;
        }
        let Some((alias, _)) = casual_identifier_at(tokens, after_source + 1) else {
            continue;
        };
        if alias == "std" && source_name != "std" {
            casual_push_authority_hazard(
                &mut hazards,
                casual_line_for_byte(line_starts, tokens[index].start),
                format!(
                    "explicit extern crate {source_name} as std rebinds the absolute ::std authority"
                ),
            )?;
        }
    }

    let mut index = 0usize;
    while index < tokens.len() {
        if structural_mask[index] || test_mask[index] || !casual_use_declaration_at(tokens, index) {
            index += 1;
            continue;
        }
        let mut cursor = index + 1;
        while let Some(token) = tokens.get(cursor) {
            if token.text == ";" {
                break;
            }
            cursor += 1;
        }
        if tokens.get(cursor).is_none_or(|token| token.text != ";") {
            return Err(format!(
                "unterminated use declaration at byte {}",
                tokens[index].start
            ));
        }
        let (has_glob, every_glob_local) = casual_use_glob_authority(tokens, index + 1, cursor);
        if !has_glob {
            index = cursor + 1;
            continue;
        }
        if !every_glob_local {
            casual_push_authority_hazard(
                &mut hazards,
                casual_line_for_byte(line_starts, tokens[index].start),
                "potentially external glob import can inject a protected macro name".to_string(),
            )?;
        }
        index = cursor + 1;
    }
    Ok(hazards)
}

fn casual_push_authority_hazard(
    hazards: &mut Vec<(usize, String)>,
    line: usize,
    detail: String,
) -> Result<(), String> {
    if hazards.len() == CASUAL_MAX_DIAGNOSTICS {
        return Err(format!(
            "macro authority analysis exceeds the {CASUAL_MAX_DIAGNOSTICS}-hazard cap"
        ));
    }
    hazards.push((line, detail));
    Ok(())
}

fn scan_casual_print_source(
    path: &str,
    source: &str,
    explicitly_core: bool,
) -> Result<CasualPrintScan, String> {
    if !explicitly_core {
        return Ok(CasualPrintScan::default());
    }

    let tokens = casual_rust_tokens(source)?;
    let pairs = casual_delimiter_pairs(&tokens)?;
    let macro_token_spans = casual_macro_token_spans(&tokens, &pairs);
    let attributes = casual_attributes(&tokens, &pairs);
    let (macro_mask, structural_mask) =
        casual_structural_token_mask(tokens.len(), &macro_token_spans, &attributes);
    let macro_span_ends = casual_span_end_map(tokens.len(), &macro_token_spans);
    let containers = casual_delimiter_containers(&tokens);
    let (file_test_only, test_spans) = casual_cfg_test_spans(
        &tokens,
        &pairs,
        &structural_mask,
        &macro_span_ends,
        &containers,
    )?;
    let test_mask = casual_test_mask(tokens.len(), file_test_only, &test_spans);
    let functions = casual_function_scopes(
        &tokens,
        &pairs,
        &structural_mask,
        &test_mask,
        &macro_span_ends,
    );
    let function_owners = casual_function_owner_map(tokens.len(), &functions);
    let use_statement_mask = casual_use_statement_mask(&tokens, &structural_mask);
    let line_starts = casual_line_starts(source);
    let authority_hazards = casual_macro_authority_hazards(
        &tokens,
        &attributes,
        &structural_mask,
        &test_mask,
        &line_starts,
    )?;
    let mut occurrences = Vec::new();
    for (index, token) in tokens.iter().enumerate() {
        if test_mask[index] {
            continue;
        }

        let owner = function_owners[index].map(|owner| &functions[owner]);
        let owner_name = owner.map_or("<module>", |function| function.name.as_str());
        let owner_start = owner.map(|function| function.declaration_start);
        let line = casual_line_for_byte(&line_starts, token.start);

        if protected_print_macro(token.text)
            && let Some(binding) =
                casual_protected_name_binding(&tokens, &use_statement_mask, index)
        {
            if occurrences.len() == CASUAL_MAX_DIAGNOSTICS {
                return Err(format!(
                    "protected-output occurrence count exceeds the {CASUAL_MAX_DIAGNOSTICS}-occurrence cap"
                ));
            }
            occurrences.push(CasualPrintOccurrence {
                path: path.to_string(),
                owner: owner_name.to_string(),
                owner_start,
                macro_name: token.text.to_string(),
                invocation_anchor: format!("protected-binding:{binding}:{}", token.text),
                alias_of: Some(binding.to_string()),
                in_macro_tokens: structural_mask[index],
                line,
            });
        }

        if !protected_print_macro(token.text)
            || !tokens.get(index + 1).is_some_and(|next| next.text == "!")
        {
            continue;
        }
        let open = index + 2;
        if !tokens
            .get(open)
            .is_some_and(|candidate| matches!(candidate.text, "(" | "[" | "{"))
        {
            return Err(format!(
                "protected macro {}! at byte {} lacks a balanced token tree",
                token.text, token.start
            ));
        }
        let close = pairs[open]
            .ok_or_else(|| format!("protected macro {}! has an unpaired body", token.text))?;
        let invocation_start = casual_macro_path_start(&tokens, index);
        let invocation_anchor = tokens[invocation_start..=close]
            .iter()
            .map(|candidate| candidate.text)
            .collect::<String>();
        if occurrences.len() == CASUAL_MAX_DIAGNOSTICS {
            return Err(format!(
                "protected-output occurrence count exceeds the {CASUAL_MAX_DIAGNOSTICS}-occurrence cap"
            ));
        }
        occurrences.push(CasualPrintOccurrence {
            path: path.to_string(),
            owner: owner_name.to_string(),
            owner_start,
            macro_name: token.text.to_string(),
            invocation_anchor,
            alias_of: None,
            in_macro_tokens: macro_mask[index] || structural_mask[index],
            line,
        });
    }
    let mut function_starts = BTreeMap::<String, Vec<usize>>::new();
    for function in functions {
        function_starts
            .entry(function.name)
            .or_default()
            .push(function.declaration_start);
    }
    Ok(CasualPrintScan {
        occurrences,
        function_starts,
        authority_hazards,
    })
}

fn casual_push_violation(violations: &mut Vec<Violation>, violation: Violation) -> bool {
    if violations.len() >= CASUAL_MAX_DIAGNOSTICS - 1 {
        if violations.len() == CASUAL_MAX_DIAGNOSTICS - 1 {
            violations.push(Violation {
                check: CASUAL_PRINT_CHECK,
                crate_name: "<repo>".to_string(),
                detail: format!(
                    "casual-print diagnostics reached the {CASUAL_MAX_DIAGNOSTICS}-record cap; fix the reported prefix and rerun"
                ),
            });
        }
        false
    } else {
        violations.push(violation);
        true
    }
}

fn audit_casual_print_sources_with_roots(
    sources: &BTreeMap<String, String>,
    roots: &[(String, String)],
) -> Vec<Violation> {
    let packages = roots
        .iter()
        .map(|(library_root, package_root)| CasualPackageContext {
            library_root: library_root.clone(),
            package_root: package_root.clone(),
            edition: CasualRustEdition::Rust2024,
            trusted_extern_roots: casual_trusted_extern_roots(),
        })
        .collect::<Vec<_>>();
    audit_casual_print_sources_with_contexts(sources, &packages)
}

fn audit_casual_print_sources_with_contexts(
    sources: &BTreeMap<String, String>,
    packages: &[CasualPackageContext],
) -> Vec<Violation> {
    let mut violations = Vec::new();
    let core_graph = match casual_core_graph(sources, packages) {
        Ok(graph) => graph,
        Err(error) => {
            violations.push(Violation {
                check: CASUAL_PRINT_CHECK,
                crate_name: "<repo>".to_string(),
                detail: format!("cannot exhaustively resolve library module graph: {error}"),
            });
            return violations;
        }
    };
    for path in &core_graph.paths {
        let source = sources
            .get(path)
            .expect("core graph contains inventory-owned sources");
        let scan = match scan_casual_print_source(path, source, true) {
            Ok(scan) => scan,
            Err(error) => {
                if !casual_push_violation(
                    &mut violations,
                    Violation {
                        check: CASUAL_PRINT_CHECK,
                        crate_name: path.clone(),
                        detail: format!("cannot exhaustively scan {path}: {error}"),
                    },
                ) {
                    return violations;
                }
                continue;
            }
        };
        let CasualPrintScan {
            occurrences,
            function_starts,
            mut authority_hazards,
        } = scan;
        if let Some(inherited) = core_graph.authority.get(path) {
            if inherited.unknown_expansion {
                authority_hazards.push((
                    1,
                    "an inherited UnknownExpansion can generate or rebind protected macro authority before this module is compiled".to_string(),
                ));
            }
            if inherited.legacy_macro_import {
                authority_hazards.push((
                    1,
                    "crate-wide legacy macro import state can inject protected macro authority into this module".to_string(),
                ));
            }
            for root in &inherited.rebound_extern_roots {
                authority_hazards.push((
                    1,
                    format!(
                        "crate-wide extern authority for trusted root {root} is removed or rebound"
                    ),
                ));
            }
        }
        let mut allowed = vec![false; occurrences.len()];
        for allowance in CASUAL_PRINT_ALLOWLIST
            .iter()
            .filter(|allowance| allowance.path == path)
        {
            let candidates = occurrences
                .iter()
                .enumerate()
                .filter(|(_, occurrence)| {
                    occurrence.owner == allowance.owner
                        && occurrence.alias_of.is_none()
                        && !occurrence.in_macro_tokens
                })
                .collect::<Vec<_>>();
            let mut owner_starts = function_starts
                .get(allowance.owner)
                .cloned()
                .unwrap_or_default();
            owner_starts.sort_unstable();
            owner_starts.dedup();
            let actual = candidates
                .iter()
                .map(|(_, occurrence)| occurrence.invocation_anchor.as_str())
                .collect::<Vec<_>>();
            let expected = allowance.invocation_anchors.to_vec();
            let candidates_belong_to_unique_owner = owner_starts.len() == 1
                && candidates
                    .iter()
                    .all(|(_, occurrence)| occurrence.owner_start == owner_starts.first().copied());
            let authority_is_unambiguous = authority_hazards.is_empty();
            if candidates_belong_to_unique_owner && authority_is_unambiguous && actual == expected {
                for (index, _) in candidates {
                    allowed[index] = true;
                }
            } else {
                if !casual_push_violation(
                    &mut violations,
                    Violation {
                        check: CASUAL_PRINT_CHECK,
                        crate_name: path.clone(),
                        detail: format!(
                            "{}: allowance for unique fn {} ({}) expected exact invocations {expected:?}, observed {} owner body/bodies, {actual:?}, and {} macro-authority hazard(s); update code and ratchet together",
                            allowance.path,
                            allowance.owner,
                            allowance.reason,
                            owner_starts.len(),
                            authority_hazards.len(),
                        ),
                    },
                ) {
                    return violations;
                }
            }
        }
        if CASUAL_PRINT_ALLOWLIST
            .iter()
            .any(|allowance| allowance.path == path)
        {
            for (line, hazard) in authority_hazards {
                if !casual_push_violation(
                    &mut violations,
                    Violation {
                        check: CASUAL_PRINT_CHECK,
                        crate_name: path.clone(),
                        detail: format!(
                            "{path}:{line}: {hazard}; an allowlisted emitter may not inherit ambiguous macro authority"
                        ),
                    },
                ) {
                    return violations;
                }
            }
        }
        for (index, occurrence) in occurrences.into_iter().enumerate() {
            if allowed[index] {
                continue;
            }
            let detail = if let Some(binding) = occurrence.alias_of {
                format!(
                    "{}:{}: {binding} `{}` can change protected macro identity and bypass the typed-output ratchet; core libraries may not import, rename, or declare protected output names",
                    occurrence.path, occurrence.line, occurrence.macro_name,
                )
            } else if occurrence.in_macro_tokens {
                format!(
                    "{}:{}: {}! is spelled inside macro token input/body or an attribute interior, where nested attributes and apparent function owners are non-authoritative; return a typed fs-obs event/record outside token generation",
                    occurrence.path, occurrence.line, occurrence.macro_name,
                )
            } else {
                format!(
                    "{}:{}: {}! in fn {} creates an untyped process-output path; return a typed fs-obs event/record and let a CLI or process runner render it",
                    occurrence.path, occurrence.line, occurrence.macro_name, occurrence.owner,
                )
            };
            if !casual_push_violation(
                &mut violations,
                Violation {
                    check: CASUAL_PRINT_CHECK,
                    crate_name: occurrence.path.clone(),
                    detail,
                },
            ) {
                return violations;
            }
        }
    }
    violations
}

fn audit_casual_print_sources(sources: &BTreeMap<String, String>) -> Vec<Violation> {
    let roots = casual_fixture_library_roots(sources);
    audit_casual_print_sources_with_roots(sources, &roots)
}

fn check_casual_print(root: &Path) -> Vec<Violation> {
    let sources = match workspace_inventory_sources(root, &["rs", "in"]) {
        Ok(sources) => sources,
        Err(detail) => {
            return vec![Violation {
                check: CASUAL_PRINT_CHECK,
                crate_name: "<repo>".to_string(),
                detail,
            }];
        }
    };
    let packages = match casual_workspace_library_contexts(root, &sources) {
        Ok(packages) => packages,
        Err(detail) => {
            return vec![Violation {
                check: CASUAL_PRINT_CHECK,
                crate_name: "<repo>".to_string(),
                detail: format!("cannot determine package library targets: {detail}"),
            }];
        }
    };
    if packages.len() > CASUAL_MAX_REACHABLE_SOURCES {
        return vec![Violation {
            check: CASUAL_PRINT_CHECK,
            crate_name: "<repo>".to_string(),
            detail: format!(
                "library-root count exceeds the {CASUAL_MAX_REACHABLE_SOURCES}-root audit cap"
            ),
        }];
    }
    audit_casual_print_sources_with_contexts(&sources, &packages)
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn emit(
    violations: &[Violation],
    dev_notes: &[(String, String)],
    policy_notes: &[PolicyNote],
    checks_run: &[&str],
    crates_checked: usize,
) -> ExitCode {
    // JSON-lines verdicts on stdout (agent-facing).
    for (krate, dep) in dev_notes {
        println!(
            "{{\"check\":\"dev-dependency-note\",\"crate\":\"{}\",\"verdict\":\"note\",\"detail\":\"external dev-dependency {} (exempt; must be an isolated, documented oracle)\"}}",
            json_escape(krate),
            json_escape(dep)
        );
    }
    for note in policy_notes {
        println!(
            "{{\"check\":\"{}\",\"crate\":\"{}\",\"verdict\":\"{}\",\"detail\":\"{}\"}}",
            json_escape(note.check),
            json_escape(&note.crate_name),
            json_escape(note.verdict),
            json_escape(&note.detail)
        );
    }
    for v in violations {
        println!(
            "{{\"check\":\"{}\",\"crate\":\"{}\",\"verdict\":\"violation\",\"detail\":\"{}\"}}",
            json_escape(v.check),
            json_escape(&v.crate_name),
            json_escape(&v.detail)
        );
    }
    // Per-check tally before the summary. A run reporting a single total across
    // thirty checks cannot tell a lane whether the damage is theirs; this makes
    // ownership readable at a glance and greppable by name.
    let mut tally: BTreeMap<&str, usize> = BTreeMap::new();
    for violation in violations {
        *tally.entry(violation.check).or_insert(0) += 1;
    }
    for (check, count) in &tally {
        println!(
            "{{\"check\":\"{}\",\"verdict\":\"tally\",\"violations\":{}}}",
            json_escape(check),
            count
        );
    }
    println!(
        "{{\"check\":\"summary\",\"checks\":\"{}\",\"crates\":{},\"violations\":{}}}",
        json_escape(&checks_run.join("+")),
        crates_checked,
        violations.len()
    );
    // Human-facing summary on stderr.
    if violations.is_empty() {
        eprintln!(
            "policy OK: {} crates, checks: {}",
            crates_checked,
            checks_run.join(", ")
        );
        ExitCode::SUCCESS
    } else {
        for v in violations {
            eprintln!("VIOLATION [{}] {}: {}", v.check, v.crate_name, v.detail);
        }
        eprintln!("{} violation(s)", violations.len());
        ExitCode::FAILURE
    }
}

/// Golden-coupling discipline (bead y4pt): every golden hash declares
/// the upstream semantic surfaces it was frozen against in
/// golden-couplings.json; a surface whose source version const drifts
/// from the registry — or a golden pinned against a stale surface
/// version — fails with a pointer to every row that must be
/// deliberately re-frozen (per docs/GOLDEN_POLICY.md).
#[allow(clippy::too_many_lines)] // registry parse + two rule passes: the check IS the semantics
fn check_goldens(root: &Path) -> Vec<Violation> {
    // One-line-per-entry registry; extract string/number fields by key.
    fn field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
        let tag = format!("\"{key}\"");
        let start = line.find(&tag)? + tag.len();
        let rest = line[start..].trim_start().strip_prefix(':')?.trim_start();
        if let Some(stripped) = rest.strip_prefix('"') {
            stripped.split('"').next()
        } else {
            rest.split([',', '}']).next().map(str::trim)
        }
    }
    let mut violations = Vec::new();
    let bail = |detail: String| Violation {
        check: "golden-couplings",
        crate_name: "<repo>".to_string(),
        detail,
    };
    let Ok(registry) = std::fs::read_to_string(root.join("golden-couplings.json")) else {
        violations.push(bail(
            "golden-couplings.json missing at workspace root".to_string(),
        ));
        return violations;
    };
    // AUTHORITATIVE ROW COUNTS, parsed as real JSON (bead 6519u).
    //
    // The reader below is line-oriented and requires exactly one compact
    // object per line. That format is deliberate — it keeps registry diffs
    // reviewable — but it must not be the ONLY thing that decides how many
    // rows exist. Reformatting this file with an ordinary pretty-printer is
    // semantically identical JSON and used to make every row invisible to the
    // reader, which then reported zero findings and looked like a clean run.
    // A gate that cannot tell you it failed to read its own input is not a
    // gate, so the declared counts are established independently and the
    // reader is required to match them.
    let declared_rows = match depgraph::JsonParser::new(&registry).finish() {
        Ok(depgraph::JsonValue::Object(root_object)) => {
            let count = |key: &str| match root_object.get(key) {
                Some(depgraph::JsonValue::Array(items)) => Some(items.len()),
                _ => None,
            };
            match (count("surfaces"), count("goldens")) {
                (Some(surfaces), Some(goldens)) => Some((surfaces, goldens)),
                _ => {
                    violations.push(bail(
                        "golden-couplings.json must declare `surfaces` and `goldens` as JSON \
                         arrays at the document root"
                            .to_string(),
                    ));
                    None
                }
            }
        }
        Ok(_) => {
            violations.push(bail(
                "golden-couplings.json root must be a JSON object".to_string(),
            ));
            None
        }
        Err(error) => {
            violations.push(bail(format!(
                "golden-couplings.json is not valid JSON: {error}"
            )));
            None
        }
    };
    let mut seen_surface_rows = 0usize;
    let mut seen_golden_rows = 0usize;
    let external_versions = if root.join("identity-authorities.json").is_file() {
        match identities::external_coupling_versions(root) {
            Ok(versions) => Some(versions),
            Err(errors) => {
                violations.extend(errors.into_iter().map(|error| {
                    bail(format!(
                        "external identity coupling {}: {}",
                        error.crate_name, error.detail
                    ))
                }));
                None
            }
        }
    } else {
        None
    };
    // Surfaces: id -> (registry version, dependents filled later).
    let mut surface_versions: Vec<(String, u32)> = Vec::new();
    let mut in_surfaces = false;
    let mut in_goldens = false;
    enum GoldenLocation<'a> {
        RustConst(&'a str),
        JsonKey(&'a str),
    }
    let mut goldens = Vec::new();
    for line in registry.lines() {
        if line.starts_with("\"surfaces\"") {
            in_surfaces = true;
            in_goldens = false;
            continue;
        }
        if line.starts_with("\"goldens\"") {
            in_goldens = true;
            in_surfaces = false;
            continue;
        }
        if in_surfaces && line.trim_start().starts_with('{') {
            seen_surface_rows += 1;
            let (Some(id), Some(file), Some(ver)) = (
                field(line, "id"),
                field(line, "file"),
                field(line, "version"),
            ) else {
                violations.push(bail(format!("malformed surface row: {line}")));
                continue;
            };
            let Ok(reg_ver) = ver.parse::<u32>() else {
                violations.push(bail(format!("surface {id}: bad version {ver:?}")));
                continue;
            };
            if let Some(symbol) = field(line, "symbol") {
                if let Some(versions) = &external_versions
                    && versions.get(id) != Some(&reg_ver)
                {
                    violations.push(bail(format!(
                        "external surface {id}: {file}#{symbol} v{reg_ver} is not an exact validated identity authority coupling"
                    )));
                }
                surface_versions.push((id.to_string(), reg_ver));
                continue;
            }
            let Some(name) = field(line, "const") else {
                violations.push(bail(format!("malformed surface row: {line}")));
                continue;
            };
            let needle = format!("pub const {name}: u32 = ");
            let src = std::fs::read_to_string(root.join(file)).unwrap_or_default();
            let Some(actual) = src
                .find(&needle)
                .and_then(|at| src[at + needle.len()..].split(';').next())
                .and_then(|v| v.trim().parse::<u32>().ok())
            else {
                violations.push(bail(format!(
                    "surface {id}: {file} does not declare `{needle}<version>;`"
                )));
                continue;
            };
            if actual != reg_ver {
                let dependents: Vec<&str> = registry
                    .lines()
                    .filter(|l| l.contains("\"golden\"") && l.contains(id))
                    .filter_map(|l| field(l, "golden"))
                    .collect();
                violations.push(bail(format!(
                    "surface {id} version drifted: source declares {actual}, registry pins \
                    {reg_ver} — an upstream semantic change must deliberately re-freeze its \
                     dependents {dependents:?} (docs/GOLDEN_POLICY.md), then update both pins"
                )));
            }
            if let Some(domain_const) = field(line, "domain_const") {
                let Some(expected_domain) = field(line, "domain") else {
                    violations.push(bail(format!(
                        "surface {id}: domain_const {domain_const} requires a domain literal"
                    )));
                    continue;
                };
                let (domain_file, domain_symbol) =
                    if let Some((path, symbol)) = domain_const.split_once('#') {
                        let path = Path::new(path);
                        if symbol.is_empty()
                            || path.is_absolute()
                            || path.components().any(|component| {
                                !matches!(component, std::path::Component::Normal(_))
                            })
                        {
                            violations.push(bail(format!(
                                "surface {id}: domain_const {domain_const:?} is not a safe \
                                 repo-relative path#symbol reference"
                            )));
                            continue;
                        }
                        (path.to_path_buf(), symbol)
                    } else {
                        (PathBuf::from(file), domain_const)
                    };
                let domain_src =
                    std::fs::read_to_string(root.join(&domain_file)).unwrap_or_default();
                let domain_needle = format!("const {domain_symbol}: &str =");
                let actual_domain = domain_src
                    .find(&domain_needle)
                    .and_then(|at| {
                        domain_src[at + domain_needle.len()..]
                            .trim_start()
                            .strip_prefix('"')
                    })
                    .and_then(|rest| rest.split('"').next());
                if actual_domain != Some(expected_domain) {
                    violations.push(bail(format!(
                        "surface {id} domain drifted: {} must declare \
                         `{domain_needle} \"{expected_domain}\";` — domain rotations require a \
                         semantic version bump and deliberate golden-coupling annotation",
                        domain_file.display(),
                    )));
                }
                let explicit_version = expected_domain == "fsid"
                    || expected_domain
                        .split(['.', ':', '-'])
                        .any(|segment| segment == format!("v{reg_ver}"));
                if !explicit_version {
                    violations.push(bail(format!(
                        "surface {id}: domain {expected_domain:?} must carry an exact \
                         v{reg_ver} dot/colon segment; schema/domain \
                         versions may not drift independently"
                    )));
                }
            }
            surface_versions.push((id.to_string(), reg_ver));
        }
        if in_goldens && line.trim_start().starts_with('{') {
            seen_golden_rows += 1;
            let (Some(g), Some(file), Some(deps)) = (
                field(line, "golden"),
                field(line, "file"),
                field(line, "depends_on"),
            ) else {
                violations.push(bail(format!("malformed golden row: {line}")));
                continue;
            };
            let location = match (field(line, "const"), field(line, "json_key")) {
                (Some(name), None) if !name.is_empty() => GoldenLocation::RustConst(name),
                (None, Some(key)) if !key.is_empty() => GoldenLocation::JsonKey(key),
                _ => {
                    violations.push(bail(format!(
                        "golden {g}: declare exactly one of const or json_key"
                    )));
                    continue;
                }
            };
            if field(line, "justification").is_none_or(|j| j.len() < 20) {
                violations.push(bail(format!(
                    "golden {g}: missing/thin justification (the protocol requires the \
                     committed-tree, two-mode evidence trail)"
                )));
            }
            goldens.push((g, file, location, deps));
        }
    }
    // The reader must have SEEN every row the file declares. A shortfall means
    // the compact one-object-per-line format was broken and rows were skipped
    // in silence; a surplus means the section markers matched something they
    // should not have. Either way the rule passes below would be evaluating a
    // subset of the registry while reporting like they had evaluated all of it.
    if let Some((declared_surfaces, declared_goldens)) = declared_rows {
        for (section, seen, declared) in [
            ("surfaces", seen_surface_rows, declared_surfaces),
            ("goldens", seen_golden_rows, declared_goldens),
        ] {
            if seen != declared {
                violations.push(bail(format!(
                    "golden-couplings.json declares {declared} `{section}` entries but the \
                     registry reader recognised {seen}: the file must keep exactly one COMPACT \
                     JSON object per line, with the `\"{section}\"` key unindented at the start \
                     of its own line (docs/GOLDEN_POLICY.md). Re-indenting the registry is \
                     semantically identical JSON and would otherwise silence this check \
                     entirely rather than fail it"
                )));
            }
        }
    }
    for (g, file, location, deps) in goldens {
        let src = std::fs::read_to_string(root.join(file)).unwrap_or_default();
        match location {
            GoldenLocation::RustConst(name) if !src.contains(&format!("const {name}")) => {
                violations.push(bail(format!(
                    "golden {g}: {file} no longer declares `const {name}` — update or retire \
                     the registry row"
                )));
            }
            GoldenLocation::JsonKey(key) => {
                let valid_hash = match depgraph::JsonParser::new(&src).finish() {
                    Ok(depgraph::JsonValue::Object(fields)) => matches!(
                        fields.get(key),
                        Some(depgraph::JsonValue::String(hash))
                            if hash.len() == 64
                                && hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
                    ),
                    _ => false,
                };
                if !valid_hash {
                    violations.push(bail(format!(
                        "golden {g}: {file} must declare a 64-digit lowercase hexadecimal hash at {key:?}"
                    )));
                }
            }
            GoldenLocation::RustConst(_) => {}
        }
        for pair in deps.split(',') {
            let Some((sid, pinned)) = pair.split_once('=') else {
                violations.push(bail(format!("golden {g}: malformed dependency {pair:?}")));
                continue;
            };
            let Ok(pinned) = pinned.trim().parse::<u32>() else {
                violations.push(bail(format!("golden {g}: bad pinned version {pair:?}")));
                continue;
            };
            match surface_versions.iter().find(|(id, _)| id == sid.trim()) {
                None => violations.push(bail(format!(
                    "golden {g} depends on unknown surface {sid:?} — declare the surface row"
                ))),
                Some((_, current)) if *current != pinned => violations.push(bail(format!(
                    "golden {g} was frozen against {sid}={pinned} but the surface is now \
                     {current} — re-freeze deliberately per docs/GOLDEN_POLICY.md, then \
                     update the pin"
                ))),
                Some(_) => {}
            }
        }
    }
    violations
}

// ---------------------------------------------------------------------------
// Constellation verification/fetch (beads huq.17, 1t8i): once this binary can
// run, obtain pinned sources FROM THE LOCK, verify content identity (the commit
// hash), and never silently substitute a nearby working tree that does not
// match. Cargo cannot build this in-workspace binary while a required sibling
// path is absent; the pre-Cargo clean-host entry point remains tracked by 1t8i.
// Drift, dirt, missing revisions, and identity mismatches fail with structured
// diagnostics.
// ---------------------------------------------------------------------------

const MAX_CONSTELLATION_LOCK_BYTES: usize = 1_048_576;

fn decode_constellation_lock(bytes: Vec<u8>) -> Result<String, String> {
    if bytes.len() > MAX_CONSTELLATION_LOCK_BYTES {
        return Err(format!(
            "constellation.lock exceeds the {MAX_CONSTELLATION_LOCK_BYTES}-byte parser bound"
        ));
    }
    String::from_utf8(bytes).map_err(|error| format!("constellation.lock is not UTF-8: {error}"))
}

fn read_constellation_lock(path: &Path) -> Result<String, String> {
    let file = std::fs::File::open(path)
        .map_err(|error| format!("{} unreadable: {error}", path.display()))?;
    let limit = u64::try_from(MAX_CONSTELLATION_LOCK_BYTES + 1)
        .map_err(|_| "constellation lock read bound does not fit u64".to_string())?;
    let mut bytes = Vec::new();
    file.take(limit)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("{} unreadable: {error}", path.display()))?;
    decode_constellation_lock(bytes)
}

struct CanonicalJsonParser<'a> {
    input: &'a str,
    cursor: usize,
}

impl<'a> CanonicalJsonParser<'a> {
    const fn new(input: &'a str) -> Self {
        Self { input, cursor: 0 }
    }

    fn rest(&self) -> &'a str {
        &self.input[self.cursor..]
    }

    fn expect(&mut self, literal: &str) -> Result<(), String> {
        if self.rest().starts_with(literal) {
            self.cursor += literal.len();
            Ok(())
        } else {
            Err(format!(
                "expected canonical token {literal:?} at byte {}",
                self.cursor
            ))
        }
    }

    fn consume(&mut self, literal: &str) -> bool {
        if self.rest().starts_with(literal) {
            self.cursor += literal.len();
            true
        } else {
            false
        }
    }

    fn hex_quad(&mut self) -> Result<u16, String> {
        let bytes = self
            .input
            .as_bytes()
            .get(self.cursor..self.cursor + 4)
            .ok_or_else(|| "truncated JSON Unicode escape".to_string())?;
        let mut value = 0_u16;
        for byte in bytes {
            let digit = match byte {
                b'0'..=b'9' => u16::from(byte - b'0'),
                b'a'..=b'f' => u16::from(byte - b'a' + 10),
                b'A'..=b'F' => u16::from(byte - b'A' + 10),
                _ => return Err("invalid JSON Unicode escape".to_string()),
            };
            value = (value << 4) | digit;
        }
        self.cursor += 4;
        Ok(value)
    }

    fn unicode_escape(&mut self) -> Result<char, String> {
        let high = self.hex_quad()?;
        let scalar = if (0xd800..=0xdbff).contains(&high) {
            self.expect("\\u")?;
            let low = self.hex_quad()?;
            if !(0xdc00..=0xdfff).contains(&low) {
                return Err("high surrogate is not followed by a low surrogate".to_string());
            }
            0x1_0000 + ((u32::from(high) - 0xd800) << 10) + (u32::from(low) - 0xdc00)
        } else if (0xdc00..=0xdfff).contains(&high) {
            return Err("unpaired low surrogate in JSON string".to_string());
        } else {
            u32::from(high)
        };
        char::from_u32(scalar).ok_or_else(|| "invalid JSON Unicode scalar".to_string())
    }

    fn string(&mut self) -> Result<String, String> {
        self.expect("\"")?;
        let mut value = String::new();
        loop {
            let Some(character) = self.rest().chars().next() else {
                return Err("unterminated JSON string".to_string());
            };
            self.cursor += character.len_utf8();
            match character {
                '"' => return Ok(value),
                '\\' => {
                    let Some(escaped) = self.rest().chars().next() else {
                        return Err("truncated JSON escape".to_string());
                    };
                    self.cursor += escaped.len_utf8();
                    match escaped {
                        '"' => value.push('"'),
                        '\\' => value.push('\\'),
                        '/' => value.push('/'),
                        'b' => value.push('\u{0008}'),
                        'f' => value.push('\u{000c}'),
                        'n' => value.push('\n'),
                        'r' => value.push('\r'),
                        't' => value.push('\t'),
                        'u' => value.push(self.unicode_escape()?),
                        _ => return Err(format!("invalid JSON escape \\{escaped}")),
                    }
                }
                control if control.is_control() => {
                    return Err("unescaped control character in JSON string".to_string());
                }
                other => value.push(other),
            }
        }
    }

    fn finish(self) -> Result<(), String> {
        if self.cursor == self.input.len() {
            Ok(())
        } else {
            Err(format!("trailing JSON data at byte {}", self.cursor))
        }
    }
}

fn validate_lock_field(label: &str, value: &str) -> Result<(), String> {
    if value.is_empty() || value.chars().any(char::is_control) {
        return Err(format!(
            "constellation lock {label} must be non-empty and control-free"
        ));
    }
    Ok(())
}

fn parse_lock_rows(text: &str) -> Result<(String, Vec<LockRow>), String> {
    if text.is_empty() || text.len() > MAX_CONSTELLATION_LOCK_BYTES {
        return Err(format!(
            "constellation.lock must contain 1..={MAX_CONSTELLATION_LOCK_BYTES} UTF-8 bytes"
        ));
    }
    let mut parser = CanonicalJsonParser::new(text);
    parser.expect("{\n  \"schema\": ")?;
    let schema = parser.string()?;
    parser.expect(",\n  \"identity_domain\": ")?;
    let identity_domain = parser.string()?;
    parser.expect(&format!(
        ",\n  \"identity_version\": {CONSTELLATION_LOCK_IDENTITY_VERSION}"
    ))?;
    parser.expect(",\n  \"lock_hash\": ")?;
    let lock_hash = parser.string()?;
    parser.expect(",\n  \"note\": ")?;
    let note = parser.string()?;
    parser.expect(",\n  \"libraries\": [\n")?;

    let mut rows = Vec::new();
    loop {
        parser.expect("    {\"lib\": ")?;
        let lib = parser.string()?;
        parser.expect(", \"version\": ")?;
        let version = parser.string()?;
        parser.expect(", \"git_head\": ")?;
        let git_head = parser.string()?;
        parser.expect(", \"remote\": ")?;
        let remote = parser.string()?;
        parser.expect(", \"path\": ")?;
        let path = parser.string()?;
        parser.expect("}")?;

        for (label, value) in [
            ("library", lib.as_str()),
            ("version", version.as_str()),
            ("remote", remote.as_str()),
            ("path", path.as_str()),
        ] {
            validate_lock_field(label, value)?;
        }
        if !matches!(git_head.len(), 40 | 64)
            || !git_head
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        {
            return Err(format!("non-canonical git head for {lib}"));
        }
        rows.push(LockRow {
            lib,
            version,
            git_head,
            remote,
            path,
        });
        if parser.consume(",\n") {
            continue;
        }
        parser.expect("\n  ]\n}\n")?;
        break;
    }
    parser.finish()?;

    if schema != CONSTELLATION_LOCK_SCHEMA {
        return Err(format!("unsupported constellation lock schema {schema:?}"));
    }
    if identity_domain != CONSTELLATION_LOCK_IDENTITY_DOMAIN {
        return Err(format!(
            "unsupported constellation lock identity domain {identity_domain:?}"
        ));
    }
    if note != CONSTELLATION_LOCK_NOTE {
        return Err("constellation.lock carries a non-canonical identity note".to_string());
    }
    if lock_hash.len() != 16
        || !lock_hash
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        || rows.is_empty()
    {
        return Err("constellation.lock has no canonical hash or no libraries".to_string());
    }
    let mut expected: Vec<&str> = CONSTELLATION_REPOS.iter().map(|(lib, _)| *lib).collect();
    expected.sort_unstable();
    let mut declared: Vec<&str> = rows.iter().map(|row| row.lib.as_str()).collect();
    declared.sort_unstable();
    if declared != expected {
        return Err(format!(
            "constellation library set mismatch: declared={declared:?}, expected={expected:?}"
        ));
    }
    if render_lock_rows(&rows, &lock_hash) != text {
        return Err("constellation.lock is valid JSON but not canonical".to_string());
    }
    let identity = lock_rows_identity(&rows)?;
    let expected_hash = format!("{:016x}", fnv1a64(identity.as_bytes()));
    if lock_hash != expected_hash {
        return Err(format!(
            "constellation.lock hash {lock_hash} disagrees with declared rows {expected_hash}"
        ));
    }
    Ok((lock_hash, rows))
}

fn lock_rows_identity(rows: &[LockRow]) -> Result<String, String> {
    let mut ordered = BTreeMap::new();
    for row in rows {
        if ordered.insert(row.lib.as_str(), row).is_some() {
            return Err(format!("duplicate constellation library {:?}", row.lib));
        }
    }
    let mut identity = String::new();
    for row in ordered.values() {
        let _ = writeln!(identity, "{}={}@{}", row.lib, row.version, row.git_head);
    }
    Ok(identity)
}

fn git_out(dir: &Path, args: &[&str]) -> Result<String, String> {
    let output = sanitized_git_command(dir, args)
        .output()
        .map_err(|e| format!("git {args:?} failed to spawn: {e}"))?;
    if output.status.success() {
        let stdout = std::str::from_utf8(&output.stdout).map_err(|error| {
            format!(
                "git {args:?} in {} returned non-UTF-8 stdout: {error}",
                dir.display()
            )
        })?;
        Ok(stdout.trim().to_string())
    } else {
        let stderr = std::str::from_utf8(&output.stderr).map_err(|error| {
            format!(
                "git {args:?} in {} returned non-UTF-8 stderr: {error}",
                dir.display()
            )
        })?;
        Err(format!(
            "git {args:?} in {} failed: {}",
            dir.display(),
            stderr.trim()
        ))
    }
}

fn git_run(dir: &Path, args: &[&str]) -> Result<(), String> {
    let output = sanitized_git_command(dir, args)
        .output()
        .map_err(|error| format!("git {args:?} failed to spawn: {error}"))?;
    if output.status.success() {
        std::str::from_utf8(&output.stdout).map_err(|error| {
            format!(
                "git {args:?} in {} returned non-UTF-8 stdout: {error}",
                dir.display()
            )
        })?;
        Ok(())
    } else {
        let stderr = std::str::from_utf8(&output.stderr).map_err(|error| {
            format!(
                "git {args:?} in {} returned non-UTF-8 stderr: {error}",
                dir.display()
            )
        })?;
        Err(format!(
            "git {args:?} in {} failed: {}",
            dir.display(),
            stderr.trim()
        ))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RepositoryObservation {
    head: String,
    status: String,
}

fn repository_observation(
    target: &Path,
    expected_head: &str,
) -> Result<RepositoryObservation, String> {
    let head_before = git_out(target, &["rev-parse", "HEAD"])
        .map_err(|error| format!("{}: {error}", target.display()))?;
    let status = pinned_repository_worktree_status(target, expected_head)?;
    let head_after = git_out(target, &["rev-parse", "HEAD"])
        .map_err(|error| format!("{}: {error}", target.display()))?;
    coherent_repository_observation(target, &head_before, status, head_after)
}

fn coherent_repository_observation(
    target: &Path,
    head_before: &str,
    status: String,
    head_after: String,
) -> Result<RepositoryObservation, String> {
    if head_before != head_after {
        return Err(format!(
            "{} moved while its worktree state was being observed: before={head_before}, after={head_after}",
            target.display()
        ));
    }
    Ok(RepositoryObservation {
        head: head_after,
        status,
    })
}

const BOOTSTRAP_INCOMPLETE_KEY: &str = "frankensim.bootstrapIncomplete";

fn clear_bootstrap_marker(target: &Path) -> Result<(), String> {
    git_run(
        target,
        &["config", "--local", "--unset-all", BOOTSTRAP_INCOMPLETE_KEY],
    )
}

fn directory_is_empty(path: &Path) -> Result<bool, String> {
    let mut entries = std::fs::read_dir(path)
        .map_err(|error| format!("cannot inspect {}: {error}", path.display()))?;
    Ok(entries.next().is_none())
}

fn is_repository_root(target: &Path) -> Result<bool, String> {
    match std::fs::symlink_metadata(target.join(".git")) {
        Ok(_) => repository_worktree_status(target).map(|_| true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(format!(
            "cannot inspect repository marker in {}: {error}",
            target.display()
        )),
    }
}

/// Admit a destination without deleting or repurposing existing content.
/// Returns true only when this invocation initialized the repository.
fn ensure_bootstrap_repository(target: &Path, offline: bool) -> Result<bool, String> {
    let existed = target.exists();
    if existed {
        let metadata = target
            .symlink_metadata()
            .map_err(|error| format!("cannot inspect {}: {error}", target.display()))?;
        if is_redirecting_entry(&metadata) || !metadata.is_dir() {
            return Err(format!(
                "{} exists but is not an ordinary directory",
                target.display()
            ));
        }
    }
    if !existed {
        if offline {
            return Err(format!(
                "{} missing from the source cache in --offline mode",
                target.display()
            ));
        }
        std::fs::create_dir_all(target)
            .map_err(|error| format!("cannot create {}: {error}", target.display()))?;
    }

    if is_repository_root(target)? {
        return Ok(false);
    }
    if existed && !directory_is_empty(target)? {
        return Err(format!(
            "{} is a non-empty non-git directory; refusing to repurpose it",
            target.display()
        ));
    }
    if offline {
        return Err(format!(
            "{} is not a usable cached git checkout in --offline mode",
            target.display()
        ));
    }
    git_run(target, &["init", "--quiet", "--template="])?;
    git_run(
        target,
        &["config", "--local", BOOTSTRAP_INCOMPLETE_KEY, "true"],
    )?;
    git_run(target, &["config", "--local", "core.autocrlf", "false"])?;
    Ok(true)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BootstrapOutcome {
    state: &'static str,
    transport_used: bool,
}

impl BootstrapOutcome {
    const fn pinned(marker_present: bool) -> Self {
        Self {
            state: if marker_present {
                "resumed"
            } else {
                "verified"
            },
            transport_used: false,
        }
    }

    const fn materialized(initialized: bool, offline: bool) -> Self {
        Self {
            state: if initialized { "cloned" } else { "resumed" },
            transport_used: !offline,
        }
    }
}

/// Materialize or resume one exact-pin checkout without deleting or silently
/// repurposing an ordinary existing repository. New checkouts carry a local
/// incomplete marker before fetch; an existing wrong-head checkout is resumable
/// only when that marker is present. An older unborn checkout is also safe to
/// resume when it has no worktree content and its origin matches exactly.
fn bootstrap_checkout(
    row: &LockRow,
    target: &Path,
    url: &str,
    offline: bool,
) -> Result<BootstrapOutcome, String> {
    let initialized = ensure_bootstrap_repository(target, offline)?;

    let marker_present = git_out(
        target,
        &["config", "--local", "--get", BOOTSTRAP_INCOMPLETE_KEY],
    )
    .is_ok_and(|value| value == "true");
    let current_head = git_out(target, &["rev-parse", "HEAD"]);
    if let Ok(head) = &current_head {
        if head.as_str() == row.git_head {
            verify_pinned_clean(row, target)?;
            if marker_present {
                clear_bootstrap_marker(target)?;
                return Ok(BootstrapOutcome::pinned(true));
            }
            return Ok(BootstrapOutcome::pinned(false));
        }
        if !marker_present {
            return check_pinned_clean_observation(row, target, head, "")
                .map(|()| BootstrapOutcome::pinned(false));
        }
    }

    if current_head.is_err() {
        let existing_origin = git_out(target, &["remote", "get-url", "origin"]).ok();
        if !may_resume_unborn_checkout(marker_present, existing_origin.as_deref(), url) {
            return Err(format!(
                "{} is an unmarked unborn checkout without the exact locked origin {url:?}; \
                 refusing to adopt it",
                target.display()
            ));
        }
    }

    let status = repository_worktree_status(target)?;
    if !status.is_empty() {
        return Err(format!(
            "{} is an incomplete bootstrap with worktree changes; refusing to overwrite it:\n{status}",
            target.display(),
        ));
    }
    if !offline && url == "no-remote" {
        return Err(format!(
            "lock declares no remote for {} — re-lock on a host that has one",
            row.lib
        ));
    }
    git_run(
        target,
        &["config", "--local", BOOTSTRAP_INCOMPLETE_KEY, "true"],
    )?;
    match git_out(target, &["remote", "get-url", "origin"]) {
        Ok(existing) if existing != url => {
            return Err(format!(
                "{} incomplete bootstrap origin is {existing:?}, expected {url:?}",
                target.display()
            ));
        }
        Ok(_) => {}
        Err(_) if offline => {}
        Err(_) => git_run(target, &["remote", "add", "origin", url])?,
    }
    if !offline {
        git_run(
            target,
            &[
                "fetch",
                "--no-auto-maintenance",
                "--no-recurse-submodules",
                "--quiet",
                "--depth",
                "1",
                "origin",
                &row.git_head,
            ],
        )?;
    }
    git_run(
        target,
        &[
            "checkout",
            "--no-recurse-submodules",
            "--quiet",
            "--no-overwrite-ignore",
            "--detach",
            &row.git_head,
        ],
    )?;
    verify_pinned_clean(row, target)?;
    clear_bootstrap_marker(target)?;
    Ok(BootstrapOutcome::materialized(initialized, offline))
}

fn may_resume_unborn_checkout(
    marker_present: bool,
    existing_origin: Option<&str>,
    expected_origin: &str,
) -> bool {
    marker_present || existing_origin == Some(expected_origin)
}

fn check_pinned_clean_observation(
    row: &LockRow,
    target: &Path,
    head: &str,
    status: &str,
) -> Result<(), String> {
    if head != row.git_head {
        return Err(format!(
            "{} is at {head}, lock pins {} — refusing to silently substitute a nearby \
             working tree; align or replace that sibling deliberately",
            target.display(),
            row.git_head
        ));
    }
    if !status.is_empty() {
        return Err(format!(
            "{} is DIRTY at the locked head — a modified working tree is not the pinned \
             source (a case-folding checkout collision also surfaces here); restore or \
             replace that sibling deliberately:\n{status}",
            target.display(),
        ));
    }
    Ok(())
}

fn verify_pinned_clean_with<F>(row: &LockRow, target: &Path, mut observe: F) -> Result<(), String>
where
    F: FnMut() -> Result<RepositoryObservation, String>,
{
    let first = observe()?;
    check_pinned_clean_observation(row, target, &first.head, &first.status)?;
    let confirmed = observe()?;
    check_pinned_clean_observation(row, target, &confirmed.head, &confirmed.status)?;
    if confirmed != first {
        return Err(format!(
            "{} changed between two complete pinned-state observations; refusing incoherent provenance",
            target.display()
        ));
    }
    Ok(())
}

fn verify_pinned_clean(row: &LockRow, target: &Path) -> Result<(), String> {
    verify_pinned_clean_with(row, target, || {
        repository_observation(target, &row.git_head)
    })
}

/// Count package tables, including same-version packages from different sources.
/// Dependency references and unused patches do not represent resolved packages.
fn verify_runtime_identity(cargo_lock: &str, pinned: &str) -> Result<(), String> {
    let statements =
        toml_statements(cargo_lock).map_err(|error| format!("cannot parse Cargo.lock: {error}"))?;
    let mut versions = Vec::new();
    for table in
        statements.chunk_by(|_, next| matches!(next, CasualManifestStatement::Assignment { .. }))
    {
        let Some((
            CasualManifestStatement::Table {
                path, array: true, ..
            },
            fields,
        )) = table.split_first()
        else {
            continue;
        };
        if !casual_manifest_key_is(path, &["package"]) {
            continue;
        }
        let field = |name| {
            fields
                .iter()
                .find_map(|field| match field {
                    CasualManifestStatement::Assignment { key, value, .. }
                        if casual_manifest_key_is(key, &[name]) =>
                    {
                        Some(casual_manifest_string(value))
                    }
                    _ => None,
                })
                .ok_or_else(|| format!("Cargo.lock package missing {name}"))?
        };
        if field("name")? == "asupersync" {
            versions.push(field("version")?);
        }
    }
    match versions.as_slice() {
        [version] if version == pinned => Ok(()),
        [version] => Err(format!(
            "Cargo.lock resolves asupersync {version}, constellation.lock pins {pinned}"
        )),
        _ => Err(format!(
            "Cargo.lock must resolve exactly one asupersync package; found {}: {versions:?}",
            versions.len()
        )),
    }
}

fn verify_constellation_rows(root: &Path, rows: &[LockRow]) -> Result<(), String> {
    let runtime = rows
        .iter()
        .find(|row| row.lib == "asupersync")
        .ok_or("constellation.lock is missing the asupersync pin")?;
    let lock = std::fs::read_to_string(root.join("Cargo.lock"))
        .map_err(|error| format!("Cargo.lock unreadable: {error}"))?;
    verify_runtime_identity(&lock, &runtime.version)?;
    if rows.len() != CONSTELLATION_REPOS.len() {
        return Err(format!(
            "lock declares {} libraries, expected {}",
            rows.len(),
            CONSTELLATION_REPOS.len()
        ));
    }
    let projects = root
        .parent()
        .ok_or_else(|| "workspace root has no parent".to_string())?;
    for &(expected_lib, dirname) in CONSTELLATION_REPOS {
        let row = rows
            .iter()
            .find(|row| row.lib == expected_lib)
            .ok_or_else(|| format!("lock is missing constellation library {expected_lib}"))?;
        verify_pinned_clean(row, &projects.join(dirname))?;
    }
    Ok(())
}

fn verify_live_entries_clean(entries: &[ConstellationEntry]) -> Result<(), String> {
    for entry in entries {
        let row = LockRow {
            lib: entry.lib.clone(),
            version: entry.version.clone(),
            git_head: entry.git_head.clone(),
            remote: entry.remote.clone(),
            path: entry.dir.display().to_string(),
        };
        verify_pinned_clean(&row, &entry.dir)?;
    }
    Ok(())
}

fn dirname_of(lib: &str) -> &str {
    CONSTELLATION_REPOS
        .iter()
        .find(|(l, _)| *l == lib)
        .map_or(lib, |(_, d)| d)
}

#[derive(Debug, PartialEq, Eq)]
struct BootstrapOptions {
    dest: Option<PathBuf>,
    offline: bool,
    from: Option<String>,
}

fn required_bootstrap_value<'a>(flag: &str, value: Option<&'a str>) -> Result<&'a str, String> {
    match value {
        Some(value) if !value.is_empty() && !value.starts_with('-') => Ok(value),
        _ => Err(format!("{flag} requires a non-empty value")),
    }
}

fn parse_bootstrap_options(
    default_dest: Option<PathBuf>,
    args: &[String],
) -> Result<BootstrapOptions, String> {
    let mut options = BootstrapOptions {
        dest: default_dest,
        offline: false,
        from: None,
    };
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--dest" => {
                options.dest = Some(PathBuf::from(required_bootstrap_value(
                    "--dest",
                    it.next().map(String::as_str),
                )?));
            }
            "--offline" => options.offline = true,
            "--from" => {
                options.from = Some(
                    required_bootstrap_value("--from", it.next().map(String::as_str))?.to_string(),
                );
            }
            other => return Err(format!("unknown flag {other:?}")),
        }
    }
    Ok(options)
}

fn bootstrap_provenance_row(
    row: &LockRow,
    selected_transport: &str,
    transport_used: bool,
    state: &str,
) -> BootstrapProvenanceRow {
    BootstrapProvenanceRow::new(
        &row.lib,
        &row.git_head,
        &row.remote,
        selected_transport,
        transport_used,
        state,
    )
}

fn require_unchanged_bootstrap_lock(
    lock_path: &Path,
    original_lock_text: &str,
) -> Result<(), String> {
    let observed = read_constellation_lock(lock_path)?;
    if observed == original_lock_text {
        Ok(())
    } else {
        Err(format!(
            "{} changed after bootstrap admission; refusing to publish provenance for a mixed lock epoch",
            lock_path.display()
        ))
    }
}

fn verify_provenance_publication_barrier(
    lock_path: &Path,
    original_lock_text: &str,
    dest: &Path,
    rows: &[LockRow],
) -> Result<(), String> {
    require_unchanged_bootstrap_lock(lock_path, original_lock_text)?;
    verify_two_complete_passes(rows, |row| {
        require_unchanged_bootstrap_lock(lock_path, original_lock_text)?;
        verify_pinned_clean(row, &dest.join(dirname_of(&row.lib)))?;
        require_unchanged_bootstrap_lock(lock_path, original_lock_text)
    })?;
    require_unchanged_bootstrap_lock(lock_path, original_lock_text)
}

/// `bootstrap-constellation [--offline] [--from <base>]`.
/// dest defaults to the workspace parent (where the manifests' relative
/// paths point). `--from <base>` overrides every remote with
/// `<base>/<dirname>` — the air-gapped-mirror / local-test transport.
// One protocol: fetch/verify/refuse per library + provenance; splitting
// would scatter the fail-closed invariants the acceptance audits as one.
#[allow(clippy::too_many_lines)]
fn cmd_bootstrap(root: &Path) -> ExitCode {
    let args: Vec<String> = std::env::args().skip(2).collect();
    let options = match parse_bootstrap_options(root.parent().map(Path::to_path_buf), &args) {
        Ok(options) => options,
        Err(error) => {
            eprintln!("bootstrap-constellation: {error}");
            return ExitCode::FAILURE;
        }
    };
    let Some(dest) = options.dest else {
        eprintln!("bootstrap-constellation: no destination directory");
        return ExitCode::FAILURE;
    };
    let Some(workspace_parent) = root.parent() else {
        eprintln!("bootstrap-constellation: workspace has no parent directory");
        return ExitCode::FAILURE;
    };
    if dest != workspace_parent {
        eprintln!(
            "bootstrap-constellation: --dest {} cannot satisfy this workspace's fixed sibling \
             path dependencies; use {}",
            dest.display(),
            workspace_parent.display()
        );
        return ExitCode::FAILURE;
    }
    if let Err(error) = bootstrap_provenance_support_preflight() {
        eprintln!("bootstrap-constellation: {error}");
        return ExitCode::FAILURE;
    }
    let dest_text = match provenance_path_text(&dest) {
        Ok(dest_text) => dest_text,
        Err(error) => {
            eprintln!("bootstrap-constellation: {error}");
            return ExitCode::FAILURE;
        }
    };
    let lock_path = root.join("constellation.lock");
    let lock_text = match read_constellation_lock(&lock_path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error: constellation.lock unreadable: {e} — the lock IS the input");
            return ExitCode::FAILURE;
        }
    };
    let (lock_hash, rows) = match parse_lock_rows(&lock_text) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut provenance = Vec::new();
    let mut failures = 0usize;
    for row in &rows {
        let dirname = dirname_of(&row.lib);
        let target = dest.join(dirname);
        let url = options
            .from
            .as_ref()
            .map_or_else(|| row.remote.clone(), |base| format!("{base}/{dirname}"));
        let outcome = bootstrap_checkout(row, &target, &url, options.offline);
        match outcome {
            Ok(outcome) => {
                let state = outcome.state;
                println!(
                    "{{\"check\":\"constellation-bootstrap\",\"lib\":\"{}\",\"state\":\"{state}\",\"head\":\"{}\"}}",
                    json_escape(&row.lib),
                    json_escape(&row.git_head),
                );
                provenance.push(bootstrap_provenance_row(
                    row,
                    &url,
                    outcome.transport_used,
                    state,
                ));
            }
            Err(why) => {
                println!(
                    "{{\"check\":\"constellation-bootstrap\",\"lib\":\"{}\",\"state\":\"failed\",\"why\":\"{}\"}}",
                    json_escape(&row.lib),
                    json_escape(&why),
                );
                eprintln!("bootstrap FAILED for {}: {why}", row.lib);
                failures += 1;
            }
        }
    }
    if failures > 0 {
        eprintln!(
            "constellation bootstrap failed for {failures}/{} libraries (fail closed)",
            rows.len()
        );
        return ExitCode::FAILURE;
    }
    let prov_path = dest.join("constellation-bootstrap.json");
    if let Err(e) =
        write_bootstrap_provenance(&prov_path, &lock_hash, dest_text, &provenance, || {
            verify_provenance_publication_barrier(&lock_path, &lock_text, &dest, &rows)
        })
    {
        eprintln!("error writing bootstrap provenance: {e}");
        return ExitCode::FAILURE;
    }
    eprintln!(
        "constellation bootstrap OK: {} libraries at their locked heads under {} \
         (provenance: {})",
        rows.len(),
        dest.display(),
        prov_path.display()
    );
    ExitCode::SUCCESS
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut children: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .collect();
    children.sort();
    for path in children {
        if path.is_dir() {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if matches!(name, "target" | ".git" | "node_modules" | "dist") {
                continue;
            }
            collect_rs_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

fn resolve_rustfmt() -> PathBuf {
    if let Ok(output) = std::process::Command::new("rustup")
        .args(["which", "rustfmt"])
        .output()
        && output.status.success()
    {
        let resolved = String::from_utf8_lossy(&output.stdout).trim().to_string();
        if !resolved.is_empty() {
            return PathBuf::from(resolved);
        }
    }
    PathBuf::from("rustfmt")
}

/// Batched rustfmt checker (`xtask check-fmt [crate-or-path ...]`) that avoids
/// macOS `ARG_MAX` (`os error 7`) encountered by `cargo fmt --all --check` on
/// 22,000+ tracked `.rs` files while using the pinned `rust-toolchain.toml`
/// `rustfmt` binary.
fn cmd_check_fmt(root: &Path, filters: &[String]) -> ExitCode {
    let rustfmt = resolve_rustfmt();
    let version = std::process::Command::new(&rustfmt)
        .arg("--version")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
    let Some(version) = version else {
        eprintln!(
            "error: pinned rustfmt unavailable at {}; install the rustfmt component for rust-toolchain.toml",
            rustfmt.display()
        );
        return ExitCode::FAILURE;
    };

    let mut targets: Vec<(String, Vec<PathBuf>)> = Vec::new();
    if filters.is_empty() {
        let manifests = match load_workspace(root) {
            Ok(m) => m,
            Err(error) => {
                eprintln!("error: {error}");
                return ExitCode::FAILURE;
            }
        };
        for m in manifests {
            let mut files = Vec::new();
            collect_rs_files(&m.dir, &mut files);
            if !files.is_empty() {
                targets.push((m.name, files));
            }
        }
        let xtask_dir = root.join("xtask");
        let mut xtask_files = Vec::new();
        collect_rs_files(&xtask_dir, &mut xtask_files);
        if !xtask_files.is_empty() {
            targets.push(("xtask".to_string(), xtask_files));
        }
    } else {
        for filter in filters {
            let candidate_path = root.join(filter);
            let crate_dir = root.join("crates").join(filter);
            let resolved = if candidate_path.exists() {
                candidate_path
            } else if crate_dir.is_dir() {
                crate_dir
            } else {
                eprintln!("error: unknown crate or path for check-fmt: {filter}");
                return ExitCode::FAILURE;
            };
            let mut files = Vec::new();
            if resolved.is_file() {
                files.push(resolved);
            } else {
                collect_rs_files(&resolved, &mut files);
            }
            targets.push((filter.clone(), files));
        }
    }
    targets.sort_by(|a, b| a.0.cmp(&b.0));

    const BATCH_SIZE: usize = 128;
    let mut files_checked = 0usize;
    let mut unformatted_files = 0usize;
    let mut unformatted_crates = 0usize;
    let mut tool_errors = 0usize;

    for (label, files) in &targets {
        let mut crate_diffs = Vec::new();
        for batch in files.chunks(BATCH_SIZE) {
            files_checked += batch.len();
            let output = match std::process::Command::new(&rustfmt)
                .arg("--edition")
                .arg("2024")
                .arg("--check")
                .arg("--files-with-diff")
                .args(batch)
                .current_dir(root)
                .output()
            {
                Ok(output) => output,
                Err(error) => {
                    eprintln!("error: failed to spawn {}: {error}", rustfmt.display());
                    tool_errors += 1;
                    continue;
                }
            };
            if !output.status.success() {
                let stdout = String::from_utf8_lossy(&output.stdout);
                let mut found_paths = 0usize;
                for line in stdout.lines() {
                    let trimmed = line.trim();
                    if !trimmed.is_empty() {
                        crate_diffs.push(trimmed.to_string());
                        found_paths += 1;
                    }
                }
                if found_paths == 0 {
                    let stderr = String::from_utf8_lossy(&output.stderr);
                    eprintln!("rustfmt error on {label}: {}", stderr.trim());
                    tool_errors += 1;
                }
            }
        }
        if !crate_diffs.is_empty() {
            unformatted_crates += 1;
            unformatted_files += crate_diffs.len();
            println!(
                "{{\"check\":\"rustfmt\",\"crate\":\"{}\",\"verdict\":\"violation\",\"unformatted_files\":{}}}",
                json_escape(label),
                crate_diffs.len()
            );
        }
    }

    println!(
        "{{\"check\":\"rustfmt\",\"verdict\":\"summary\",\"rustfmt\":\"{}\",\"crates_checked\":{},\"files_checked\":{},\"unformatted_crates\":{},\"unformatted_files\":{},\"tool_errors\":{}}}",
        json_escape(&version),
        targets.len(),
        files_checked,
        unformatted_crates,
        unformatted_files,
        tool_errors
    );
    if unformatted_files == 0 && tool_errors == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn main() -> ExitCode {
    let cmd = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "check-all".to_string());
    let root = std::env::var("CARGO_WORKSPACE_DIR").map_or_else(
        |_| {
            // xtask runs from the workspace root or from xtask/; find the root by Cargo.toml.
            let cwd = std::env::current_dir().expect("cwd");
            if cwd.join("crates").is_dir() {
                cwd
            } else {
                cwd.parent().map(Path::to_path_buf).unwrap_or(cwd)
            }
        },
        PathBuf::from,
    );
    // Lockfile commands don't need the workspace manifests.
    match cmd.as_str() {
        "lock-constellation" => return cmd_constellation(&root, false),
        "check-constellation" => return cmd_constellation(&root, true),
        "bootstrap-constellation" => return cmd_bootstrap(&root),
        "generate-constellation-assessment" => {
            return match constellation_assessment::generate(&root) {
                Ok(()) => {
                    eprintln!("constellation trust assessment regenerated");
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("error: {error}");
                    ExitCode::FAILURE
                }
            };
        }
        "generate-spine-ratchet" => {
            return match spine_ratchet::generate(&root) {
                Ok(()) => {
                    println!("spine ratchet regenerated");
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("error: {error}");
                    ExitCode::FAILURE
                }
            };
        }
        "generate-enumeration-ratchet" => {
            return match enumeration::generate(&root) {
                Ok(()) => {
                    println!("enumeration ratchet regenerated");
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("error: {error}");
                    ExitCode::FAILURE
                }
            };
        }
        "generate-source-manifest" => {
            let scope: std::collections::BTreeSet<String> = std::env::args().skip(2).collect();
            return match source_manifest::generate(&root, &scope) {
                Ok(()) => {
                    eprintln!("structural source manifest and SPDX 2.3 rendering regenerated");
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("error: {error}");
                    ExitCode::FAILURE
                }
            };
        }
        "bundle-constellation" => {
            let args: Vec<String> = std::env::args().skip(2).collect();
            return match constellation_bundle::run_bundle_cli(&root, &args) {
                Ok(json) => {
                    println!("{json}");
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("error: {error}");
                    ExitCode::FAILURE
                }
            };
        }
        "verify-constellation-bundle" => {
            let args: Vec<String> = std::env::args().skip(2).collect();
            return match constellation_bundle::run_verify_cli(&args) {
                Ok(json) => {
                    println!("{json}");
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("error: {error}");
                    ExitCode::FAILURE
                }
            };
        }
        "generate-vv-scorecard" => {
            return match vv_scorecard::generate(&root) {
                Ok(()) => {
                    eprintln!("public V&V scorecard artifacts regenerated");
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("error: {error}");
                    ExitCode::FAILURE
                }
            };
        }
        "generate-program-metrics" => {
            return match program_metrics::generate(&root) {
                Ok(()) => {
                    eprintln!("program metrics dashboard artifacts regenerated");
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("error: {error}");
                    ExitCode::FAILURE
                }
            };
        }
        "record-program-metrics" => {
            let Some(label) = std::env::args().nth(2) else {
                eprintln!(
                    "error: record-program-metrics needs a label, e.g. \
                     `record-program-metrics \"2026-07-24 release train\"`; the label is how a \
                     reader tells two recorded generations apart"
                );
                return ExitCode::FAILURE;
            };
            return match program_metrics::record(&root, &label) {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => {
                    eprintln!("error: {error}");
                    ExitCode::FAILURE
                }
            };
        }
        "generate-spine-metrics" => {
            return match spine_metrics::generate(&root) {
                Ok(()) => {
                    eprintln!("spine metrics snapshot regenerated");
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("error: {error}");
                    ExitCode::FAILURE
                }
            };
        }
        "generate-tropical-path" => {
            return match tropical_path::generate(&root) {
                Ok(()) => {
                    eprintln!("tropical critical path artifact regenerated");
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("error: {error}");
                    ExitCode::FAILURE
                }
            };
        }
        "generate-suite-receipt" => {
            return match suite_receipt::generate(&root) {
                Ok(()) => {
                    eprintln!("workspace suite receipt regenerated");
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("error: {error}");
                    ExitCode::FAILURE
                }
            };
        }
        "compatibility-report" => {
            // `--candidate <lock>` adjudicates a PROPOSED pin set; without it the
            // comparison is against the live checkouts.
            let args: Vec<String> = std::env::args().skip(2).collect();
            let candidate = match args.split_first() {
                None => None,
                Some((flag, rest)) if flag == "--candidate" => match rest.first() {
                    Some(path) => Some(std::path::PathBuf::from(path)),
                    None => {
                        eprintln!(
                            "error: --candidate needs a path to a candidate constellation.lock"
                        );
                        return ExitCode::FAILURE;
                    }
                },
                Some((other, _)) => {
                    eprintln!(
                        "error: unknown compatibility-report argument `{other}`; expected \
                         `--candidate <lock>`"
                    );
                    return ExitCode::FAILURE;
                }
            };
            return match compatibility::report(&root, candidate.as_deref()) {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => {
                    eprintln!("error: {error}");
                    ExitCode::FAILURE
                }
            };
        }
        "generate-identities" => return identities::generate_identities(&root),
        "depgraph-receipt" => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            return match depgraph::cmd_depgraph_receipt(&root, &rest) {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => {
                    eprintln!("error: {error}");
                    ExitCode::FAILURE
                }
            };
        }
        "matdb-pack" => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            return match matdb_pack::cmd_matdb_pack(&root, &rest) {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => {
                    eprintln!("error: {error}");
                    ExitCode::FAILURE
                }
            };
        }
        "matdb-catalog" => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            return match matdb_pack::cmd_matdb_catalog(&root, &rest) {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => {
                    eprintln!("error: {error}");
                    ExitCode::FAILURE
                }
            };
        }
        "render-app-origins" => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            return match app_lint::render_command(&root, &rest) {
                Ok(table) => {
                    print!("{table}");
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("error: {error}");
                    ExitCode::FAILURE
                }
            };
        }
        "check-sheaf-coherence" => {
            let (violations, policy_notes) = sheaf_coherence::check(&root);
            let lane = LaneFilter::from_args();
            let (violations, policy_notes, checks) =
                lane.apply(violations, policy_notes, vec![sheaf_coherence::CHECK]);
            return emit(&violations, &[], &policy_notes, &checks, 0);
        }
        "producer-merkle" => {
            let mut target: Option<String> = None;
            let mut commit: Option<String> = None;
            let mut args = std::env::args().skip(2);
            while let Some(arg) = args.next() {
                if arg == "--commit" {
                    let Some(sha) = args.next() else {
                        eprintln!("error: --commit requires a git commit SHA");
                        return ExitCode::FAILURE;
                    };
                    commit = Some(sha);
                } else if let Some(sha) = arg.strip_prefix("--commit=") {
                    commit = Some(sha.to_string());
                } else if target.is_none() {
                    target = Some(arg);
                } else {
                    eprintln!("error: unexpected argument {arg:?} to producer-merkle");
                    return ExitCode::FAILURE;
                }
            }
            return match maturity::print_producer_merkle(
                &root,
                target.as_deref(),
                commit.as_deref(),
            ) {
                Ok(out) => {
                    print!("{out}");
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("error: {error}");
                    ExitCode::FAILURE
                }
            };
        }
        "check-fmt" => {
            let filters: Vec<String> = std::env::args().skip(2).collect();
            return cmd_check_fmt(&root, &filters);
        }
        "check-known-red" => {
            let (violations, policy_notes) = suite_receipt::check_known_red(&root);
            let lane = LaneFilter::from_args();
            let (violations, policy_notes, checks) =
                lane.apply(violations, policy_notes, vec!["known-red"]);
            return emit(&violations, &[], &policy_notes, &checks, 0);
        }
        _ => {}
    }
    let manifests = match load_workspace(&root) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut policy_notes = Vec::new();
    fn state_charter_violations(root: &Path) -> Vec<Violation> {
        state_charters::run(root)
            .unwrap_or_else(|error| vec![error])
            .into_iter()
            .map(|detail| Violation {
                check: "state-charter-collisions",
                crate_name: "xtask::state_charters".to_string(),
                detail,
            })
            .collect()
    }
    let (violations, checks): (Vec<Violation>, Vec<&str>) = match cmd.as_str() {
        "check-layers" => (check_layers(&manifests), vec!["layers"]),
        "check-deps" => (check_deps(&manifests), vec!["dependency-policy"]),
        "check-standalone-locks" => (
            check_standalone_locks(&root, &mut policy_notes),
            vec![STANDALONE_LOCKS],
        ),
        "check-contracts" => {
            let mut v = check_contracts(&manifests);
            let (layout, notes) =
                contract_layout::check(&root, &manifests, &contract_layout::base_from_args());
            v.extend(layout);
            policy_notes = notes;
            (
                v,
                vec![
                    "contracts",
                    contract_layout::PARTS_CHECK,
                    contract_layout::SHRINK_CHECK,
                ],
            )
        }
        "check-unsafe" => (check_unsafe(&root), vec!["unsafe-capsules"]),
        "check-powi" => (check_powi(&root), vec!["powi-determinism"]),
        "check-libm" => (check_libm(&root), vec!["libm-determinism"]),
        "check-color-admission" => (check_color_admission(&root), vec!["color-admission"]),
        "check-no-promotion" => (check_no_promotion(&root), vec![NO_PROMOTION_CHECK]),
        "check-obs-events" => (check_obs_events(&root), vec!["obs-events"]),
        "check-casual-print" => (check_casual_print(&root), vec![CASUAL_PRINT_CHECK]),
        "check-terminology" => (check_terminology(&root), vec![TERMINOLOGY_CHECK]),
        "check-goldens" => (check_goldens(&root), vec!["golden-couplings"]),
        "check-state-charters" => (
            state_charter_violations(&root),
            vec!["state-charter-collisions"],
        ),
        "check-identities" => (
            identities::check_identities(&root),
            vec!["semantic-identities"],
        ),
        "check-manifest-fixture" => {
            let report = manifest_fixture::check_manifest_fixture(&root);
            policy_notes = report.decisions;
            (report.violations, vec!["manifest-fixture"])
        }
        "check-manifest-cycle-gate" => {
            let pos_path = root.join("tests/fixtures/manifest_cycle_gate/positive_dag.v2.json");
            let neg_path = root.join("tests/fixtures/manifest_cycle_gate/hostile_cycle.v2.json");
            let v1_path = root.join("tests/fixtures/manifest_cycle_gate/legacy_positive.v1.json");
            let mut violations = Vec::new();
            let pos_opts = manifest_cycle_gate::GateOptions {
                stage_id: "positive_dag".to_string(),
                ..manifest_cycle_gate::GateOptions::default()
            };
            let neg_opts = manifest_cycle_gate::GateOptions {
                stage_id: "hostile_cycle".to_string(),
                ..manifest_cycle_gate::GateOptions::default()
            };
            let mut pos_hash = None;
            match std::fs::read(&pos_path)
                .map_err(|e| e.to_string())
                .and_then(|b| {
                    let g = manifest_cycle_gate::parse_manifest_graph_v2(&b)
                        .map_err(|e| e.to_string())?;
                    let rcpt = manifest_cycle_gate::evaluate_manifest_graph(
                        &g,
                        &pos_opts,
                        &mut || false,
                    )
                    .map_err(|e| e.to_string())?;
                    manifest_cycle_gate::verify_retained_receipt(&b, &rcpt, &pos_opts)
                        .map_err(|e| e.to_string())?;
                    Ok(rcpt)
                }) {
                Ok(rcpt) => {
                    pos_hash = Some(rcpt.graph_content_id.clone());
                    policy_notes.push(PolicyNote {
                        check: "manifest-cycle-gate",
                        crate_name: "<positive_dag>".to_string(),
                        verdict: "admit",
                        detail: format!(
                            "nodes={} edges={} blake3={}",
                            rcpt.node_count,
                            rcpt.edge_count,
                            &rcpt.graph_content_id[..16]
                        ),
                    });
                }
                Err(detail) => violations.push(Violation {
                    check: "manifest-cycle-gate",
                    crate_name: "<positive_dag>".to_string(),
                    detail,
                }),
            }
            match std::fs::read(&v1_path)
                .map_err(|e| e.to_string())
                .and_then(|b| {
                    let g = manifest_cycle_gate::migrate_v1_to_v2(&b)
                        .map_err(|e| e.to_string())?;
                    manifest_cycle_gate::evaluate_manifest_graph(&g, &pos_opts, &mut || false)
                        .map_err(|e| e.to_string())
                }) {
                Ok(rcpt) if pos_hash.as_deref() == Some(rcpt.graph_content_id.as_str()) => {
                    policy_notes.push(PolicyNote {
                        check: "manifest-cycle-gate",
                        crate_name: "<legacy_v1_migration>".to_string(),
                        verdict: "admit",
                        detail: format!("migrated_v1_to_v2 blake3={}", &rcpt.graph_content_id[..16]),
                    });
                }
                Ok(rcpt) => violations.push(Violation {
                    check: "manifest-cycle-gate",
                    crate_name: "<legacy_v1_migration>".to_string(),
                    detail: format!(
                        "v1->v2 migration digest {} diverged from positive_dag",
                        rcpt.graph_content_id
                    ),
                }),
                Err(detail) => violations.push(Violation {
                    check: "manifest-cycle-gate",
                    crate_name: "<legacy_v1_migration>".to_string(),
                    detail,
                }),
            }
            match std::fs::read(&neg_path)
                .map_err(|e| e.to_string())
                .and_then(|b| {
                    let g = manifest_cycle_gate::parse_manifest_graph_v2(&b)
                        .map_err(|e| e.to_string())?;
                    let (rcpt, err) = manifest_cycle_gate::evaluate_manifest_graph_with_refusal_receipt(
                        &g,
                        &neg_opts,
                        &mut || false,
                    )
                    .map_err(|e| e.to_string())?;
                    manifest_cycle_gate::verify_retained_receipt(&b, &rcpt, &neg_opts)
                        .map_err(|e| e.to_string())?;
                    Ok((rcpt, err))
                }) {
                Ok((rcpt, Some(manifest_cycle_gate::ManifestGateError::DirectedCycle { .. }))) => {
                    policy_notes.push(PolicyNote {
                        check: "manifest-cycle-gate",
                        crate_name: "<hostile_cycle>".to_string(),
                        verdict: "admit",
                        detail: format!(
                            "hostile_refused={} witness={}",
                            rcpt.reason_code,
                            rcpt.cycle_witness
                                .as_deref()
                                .map(|w| w.join("->"))
                                .unwrap_or_default()
                        ),
                    });
                }
                Ok((rcpt, _)) => violations.push(Violation {
                    check: "manifest-cycle-gate",
                    crate_name: "<hostile_cycle>".to_string(),
                    detail: format!(
                        "hostile fixture failed to refuse with DirectedCycle (got {})",
                        rcpt.reason_code
                    ),
                }),
                Err(detail) => violations.push(Violation {
                    check: "manifest-cycle-gate",
                    crate_name: "<hostile_cycle>".to_string(),
                    detail,
                }),
            }
            (violations, vec!["manifest-cycle-gate"])
        }
        "check-constellation-assessment" => (
            constellation_assessment::check(&root),
            vec![constellation_assessment::CHECK],
        ),
        "check-source-manifest" => (
            source_manifest::check(&root),
            vec![source_manifest::CHECK, source_manifest::SPDX_CHECK],
        ),
        "check-vv-scorecard" => (vv_scorecard::check(&root), vec![vv_scorecard::CHECK]),
        "check-portfolio-candidate" => (
            portfolio_candidate::check(&root),
            vec![portfolio_candidate::CHECK],
        ),
        "check-constellation-drift" => {
            let report = constellation_drift::check(&root);
            policy_notes = report.notes;
            (report.violations, vec![constellation_drift::CHECK])
        }
        "check-oracle-determinism" => {
            let report = oracle_determinism::check(&root);
            policy_notes = report.notes;
            (report.violations, vec![oracle_determinism::CHECK])
        }
        "check-claim-integrity" => {
            let report = claim_integrity_gate::check_claim_integrity_gate(&root);
            policy_notes = report.decisions;
            (report.violations, vec!["claim-integrity-gate"])
        }
        "check-maturity" => {
            let report = maturity::check_maturity(&root);
            policy_notes = report.decisions;
            (report.violations, vec!["capability-maturity"])
        }
        "check-instrument-claims" => {
            let report = instrument_claims::check(&root);
            policy_notes = report.decisions;
            (report.violations, vec![instrument_claims::CHECK])
        }
        "check-kitchen-claims" => {
            let report = kitchen_claims::check(&root);
            policy_notes = report.decisions;
            (report.violations, vec![kitchen_claims::CHECK])
        }
        "check-critical-path" => {
            let report = critical_path::check_critical_path(&root);
            policy_notes = report.decisions;
            (report.violations, vec![critical_path::CHECK])
        }
        "check-moonshots" => {
            let report = moonshot_policy::check_moonshot_policy(&root);
            policy_notes = report.decisions;
            (report.violations, vec![moonshot_policy::CHECK])
        }
        "check-docs" => {
            let docs = claims::check_docs(&root);
            let projection = maturity::check_readme_projection(&root);
            policy_notes = docs.decisions;
            policy_notes.extend(projection.decisions);
            let mut violations = docs.violations;
            violations.extend(projection.violations);
            (violations, vec!["doc-facts", "capability-matrix"])
        }
        "check-schemas" => {
            let report = schemas::check_schema_policy(&root);
            policy_notes = report.decisions;
            (report.violations, vec![schemas::CHECK])
        }
        "check-consolidation" => {
            let report = consolidation::check_consolidation(&root);
            policy_notes = report.decisions;
            (report.violations, vec![consolidation::CHECK])
        }
        "check-program-metrics" => (program_metrics::check(&root), vec![program_metrics::CHECK]),
        "check-claims" => (claims::check_claims(&root), vec!["claim-state"]),
        "check-closures" => (closures::check_closures(&root), vec!["closure-evidence"]),
        "check-spine-metrics" => {
            let (violations, notes) = spine_metrics::check(&root);
            policy_notes = notes;
            (violations, vec![spine_metrics::CHECK])
        }
        "check-tropical-path" => {
            let (violations, notes) = tropical_path::check(&root);
            policy_notes = notes;
            (violations, vec![tropical_path::CHECK])
        }
        "check-suite-receipt" => {
            let (violations, notes) = suite_receipt::check(&root);
            policy_notes = notes;
            (violations, vec![suite_receipt::CHECK])
        }
        "check-spine-ratchet" => (spine_ratchet::check(&root), vec![spine_ratchet::CHECK]),
        "check-enumeration" => (enumeration::check(&root), vec![enumeration::CHECK]),
        "check-apps" => (app_lint::check(&root), vec![app_lint::CHECK]),
        "check-wasm-freshness" => (wasm_matrix::check(&root), vec![wasm_matrix::CHECK]),
        "check-cli-provenance" => (cli_provenance::check(&root), vec![cli_provenance::CHECK]),
        "check-doctrine-guards" => (
            doctrine_guards::check(&root),
            vec![
                doctrine_guards::CHECK_DEFAULTS,
                doctrine_guards::CHECK_NAKED_SCALARS,
            ],
        ),
        "check-sheaf-coherence" => {
            let (violations, notes) = sheaf_coherence::check(&root);
            policy_notes = notes;
            (violations, vec![sheaf_coherence::CHECK])
        }
        "check-citable-producers" => (check_citable_producers(&root), vec![CITABLE_PRODUCER_CHECK]),
        "check-all" => {
            let mut v = check_layers(&manifests);
            v.extend(check_deps(&manifests));
            v.extend(check_contracts(&manifests));
            v.extend(check_unsafe(&root));
            v.extend(check_powi(&root));
            v.extend(check_libm(&root));
            v.extend(check_color_admission(&root));
            v.extend(check_no_promotion(&root));
            v.extend(check_obs_events(&root));
            v.extend(check_casual_print(&root));
            v.extend(check_terminology(&root));
            v.extend(check_goldens(&root));
            v.extend(identities::check_identities(&root));
            v.extend(constellation_assessment::check(&root));
            let drift_report = constellation_drift::check(&root);
            v.extend(drift_report.violations);
            policy_notes.extend(drift_report.notes);
            v.extend(source_manifest::check(&root));
            v.extend(vv_scorecard::check(&root));
            v.extend(portfolio_candidate::check(&root));
            let manifest_report = manifest_fixture::check_manifest_fixture(&root);
            v.extend(manifest_report.violations);
            policy_notes = manifest_report.decisions;
            v.extend(check_standalone_locks(&root, &mut policy_notes));
            let docs_report = claims::check_docs(&root);
            v.extend(docs_report.violations);
            policy_notes.extend(docs_report.decisions);
            let maturity_report = maturity::check_maturity(&root);
            v.extend(maturity_report.violations);
            policy_notes.extend(maturity_report.decisions);
            let instrument_claims_report = instrument_claims::check(&root);
            v.extend(instrument_claims_report.violations);
            policy_notes.extend(instrument_claims_report.decisions);
            let kitchen_claims_report = kitchen_claims::check(&root);
            v.extend(kitchen_claims_report.violations);
            policy_notes.extend(kitchen_claims_report.decisions);
            let critical_path_report = critical_path::check_critical_path(&root);
            v.extend(critical_path_report.violations);
            policy_notes.extend(critical_path_report.decisions);
            let moonshot_report = moonshot_policy::check_moonshot_policy(&root);
            v.extend(moonshot_report.violations);
            policy_notes.extend(moonshot_report.decisions);
            let gate_report = claim_integrity_gate::check_claim_integrity_gate(&root);
            v.extend(gate_report.violations);
            policy_notes.extend(gate_report.decisions);
            let schema_report = schemas::check_schema_policy(&root);
            v.extend(schema_report.violations);
            policy_notes.extend(schema_report.decisions);
            let consolidation_report = consolidation::check_consolidation(&root);
            v.extend(consolidation_report.violations);
            policy_notes.extend(consolidation_report.decisions);
            v.extend(program_metrics::check(&root));
            v.extend(claims::check_claim_language(&root));
            v.extend(closures::check_closures(&root));
            v.extend(spine_ratchet::check(&root));
            v.extend(enumeration::check(&root));
            v.extend(app_lint::check(&root));
            v.extend(cli_provenance::check(&root));
            v.extend(doctrine_guards::check(&root));
            let sheaf_report = sheaf_coherence::check(&root);
            v.extend(sheaf_report.0);
            policy_notes.extend(sheaf_report.1);
            let spine_metrics_report = spine_metrics::check(&root);
            v.extend(spine_metrics_report.0);
            policy_notes.extend(spine_metrics_report.1);
            v.extend(check_citable_producers(&root));
            v.extend(state_charter_violations(&root));
            let tropical_report = tropical_path::check(&root);
            v.extend(tropical_report.0);
            policy_notes.extend(tropical_report.1);
            let suite_report = suite_receipt::check(&root);
            v.extend(suite_report.0);
            policy_notes.extend(suite_report.1);
            let contract_report =
                contract_layout::check(&root, &manifests, &contract_layout::base_from_args());
            v.extend(contract_report.0);
            policy_notes.extend(contract_report.1);
            (
                v,
                vec![
                    "layers",
                    "dependency-policy",
                    STANDALONE_LOCKS,
                    "contracts",
                    contract_layout::PARTS_CHECK,
                    contract_layout::SHRINK_CHECK,
                    "unsafe-capsules",
                    "powi-determinism",
                    "semantic-identities",
                    "state-charter-collisions",
                    NO_PROMOTION_CHECK,
                    "obs-events",
                    CASUAL_PRINT_CHECK,
                    TERMINOLOGY_CHECK,
                    "golden-couplings",
                    "semantic-identities",
                    constellation_assessment::CHECK,
                    constellation_drift::CHECK,
                    source_manifest::CHECK,
                    source_manifest::SPDX_CHECK,
                    vv_scorecard::CHECK,
                    portfolio_candidate::CHECK,
                    "manifest-fixture",
                    "doc-facts",
                    "capability-matrix",
                    "capability-maturity",
                    instrument_claims::CHECK,
                    kitchen_claims::CHECK,
                    critical_path::CHECK,
                    moonshot_policy::CHECK,
                    "claim-integrity-gate",
                    schemas::CHECK,
                    consolidation::CHECK,
                    program_metrics::CHECK,
                    "claim-state",
                    "closure-evidence",
                    spine_ratchet::CHECK,
                    enumeration::CHECK,
                    app_lint::CHECK,
                    cli_provenance::CHECK,
                    doctrine_guards::CHECK_DEFAULTS,
                    doctrine_guards::CHECK_NAKED_SCALARS,
                    sheaf_coherence::CHECK,
                    spine_metrics::CHECK,
                    tropical_path::CHECK,
                    suite_receipt::CHECK,
                    CITABLE_PRODUCER_CHECK,
                ],
            )
        }
        other => {
            eprintln!(
                "unknown command {other:?}; use check-layers|check-deps|check-standalone-locks|check-contracts|\
                 check-unsafe|check-powi|check-obs-events|check-casual-print|check-terminology|\
                 check-goldens|check-docs|check-claims|check-closures|check-maturity|check-instrument-claims|check-kitchen-claims|check-critical-path|check-moonshots|check-claim-integrity|check-schemas|check-consolidation|check-program-metrics|\
                 check-identities|check-state-charters|check-manifest-fixture|check-constellation-assessment|check-constellation-drift|check-oracle-determinism|check-source-manifest|check-vv-scorecard|check-color-admission|check-no-promotion|check-citable-producers|check-apps|check-wasm-freshness|check-cli-provenance|check-doctrine-guards|check-sheaf-coherence|\
                 check-all|generate-identities|generate-constellation-assessment|generate-source-manifest|generate-vv-scorecard|generate-program-metrics|generate-spine-metrics|generate-tropical-path|generate-suite-receipt|record-program-metrics|compatibility-report|lock-constellation|\
                 check-constellation|bundle-constellation|verify-constellation-bundle|check-spine-metrics|check-tropical-path|check-suite-receipt|check-fmt|producer-merkle|depgraph-receipt|matdb-pack|matdb-catalog|render-app-origins"
            );
            return ExitCode::FAILURE;
        }
    };
    let lane = LaneFilter::from_args();
    let (violations, policy_notes, checks) = lane.apply(violations, policy_notes, checks);
    emit(
        &violations,
        &dev_dep_notes(&manifests),
        &policy_notes,
        &checks,
        manifests.len(),
    )
}

/// `--only <check>[,<check>...]` restricts reporting — and therefore the exit
/// code — to the named checks.
///
/// In a shared repository one lane's accumulated debt drowns every other lane's
/// signal: a run reporting 60 violations across ten checks cannot answer "is MY
/// slice clean?" without hand-filtering the JSON, which is exactly what the
/// author of this flag ended up doing with `jq`. Restricting the verdict makes
/// that question answerable directly.
///
/// This filters the VERDICT, not the work: every check still runs, so a
/// violation outside the selection is still found, just not charged to this
/// lane. An unknown name is refused rather than silently matching nothing,
/// because a typo that quietly reports success is worse than no flag at all.
struct LaneFilter {
    only: Option<BTreeSet<String>>,
}

impl LaneFilter {
    fn from_args() -> Self {
        let args: Vec<String> = std::env::args().collect();
        let mut only: Option<BTreeSet<String>> = None;
        for (index, arg) in args.iter().enumerate() {
            let selection = if let Some(rest) = arg.strip_prefix("--only=") {
                Some(rest.to_string())
            } else if arg == "--only" {
                args.get(index + 1).cloned()
            } else {
                None
            };
            if let Some(selection) = selection {
                only = Some(
                    selection
                        .split(',')
                        .map(str::trim)
                        .filter(|name| !name.is_empty())
                        .map(str::to_string)
                        .collect(),
                );
            }
        }
        Self { only }
    }

    fn apply<'a>(
        &self,
        violations: Vec<Violation>,
        policy_notes: Vec<PolicyNote>,
        checks: Vec<&'a str>,
    ) -> (Vec<Violation>, Vec<PolicyNote>, Vec<&'a str>) {
        let Some(only) = self.only.as_ref() else {
            return (violations, policy_notes, checks);
        };
        let known: BTreeSet<&str> = checks.iter().copied().collect();
        let unknown: Vec<&str> = only
            .iter()
            .map(String::as_str)
            .filter(|name| !known.contains(name))
            .collect();
        if !unknown.is_empty() {
            eprintln!(
                "error: --only names check(s) that did not run: {}; available: {}",
                unknown.join(", "),
                checks.join(", ")
            );
            std::process::exit(2);
        }
        (
            violations
                .into_iter()
                .filter(|violation| only.contains(violation.check))
                .collect(),
            policy_notes
                .into_iter()
                .filter(|note| only.contains(note.check))
                .collect(),
            checks
                .into_iter()
                .filter(|check| only.contains(*check))
                .collect(),
        )
    }
}

#[cfg(test)]
mod lane_filter_tests {
    use super::*;

    fn filter(names: &[&str]) -> LaneFilter {
        LaneFilter {
            only: Some(names.iter().map(|n| (*n).to_string()).collect()),
        }
    }

    fn violation(check: &'static str) -> Violation {
        Violation {
            check,
            crate_name: "x".to_string(),
            detail: "d".to_string(),
        }
    }

    #[test]
    fn no_selection_passes_everything_through() {
        let lane = LaneFilter { only: None };
        let (violations, _, checks) = lane.apply(
            vec![violation("a"), violation("b")],
            Vec::new(),
            vec!["a", "b"],
        );
        assert_eq!(violations.len(), 2);
        assert_eq!(checks, vec!["a", "b"]);
    }

    /// The question the flag exists to answer: my lane is clean even though the
    /// repository is not.
    #[test]
    fn a_selection_reports_only_the_named_checks() {
        let (violations, _, checks) = filter(&["mine"]).apply(
            vec![violation("theirs"), violation("theirs")],
            Vec::new(),
            vec!["mine", "theirs"],
        );
        assert!(
            violations.is_empty(),
            "another lane's violations must not be charged to mine"
        );
        assert_eq!(checks, vec!["mine"]);
    }

    #[test]
    fn a_selection_still_reports_its_own_violations() {
        let (violations, _, _) = filter(&["mine"]).apply(
            vec![violation("mine"), violation("theirs")],
            Vec::new(),
            vec!["mine", "theirs"],
        );
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].check, "mine");
    }

    #[test]
    fn policy_notes_are_filtered_alongside_violations() {
        let notes = vec![
            PolicyNote {
                check: "mine",
                crate_name: "x".to_string(),
                verdict: "note",
                detail: "d".to_string(),
            },
            PolicyNote {
                check: "theirs",
                crate_name: "x".to_string(),
                verdict: "note",
                detail: "d".to_string(),
            },
        ];
        let (_, kept, _) = filter(&["mine"]).apply(Vec::new(), notes, vec!["mine", "theirs"]);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].check, "mine");
    }

    #[test]
    fn parsing_accepts_both_spellings_and_trims() {
        // `--only=a,b` and `--only a, b` must produce the same selection.
        let joined: BTreeSet<String> = "a,b".split(',').map(str::to_string).collect();
        let spaced: BTreeSet<String> = "a, b"
            .split(',')
            .map(str::trim)
            .map(str::to_string)
            .collect();
        assert_eq!(joined, spaced);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn no_promotion_scanner_refuses_numerical_only_validation_apis() {
        let sources = [(
            "crates/fs-new/src/lib.rs".to_string(),
            concat!(
                "const POLICY_TEXT: &str = \"#[cfg(test)] is not an executable attribute\";\n",
                "pub fn promote(residual: f64, cert: &NumericalCertificate) -> Color {\n",
                "    let _ = residual; let _ = cert;\n",
                "    Color::Validated { regime: regime(), dataset: dataset() }\n",
                "}\n",
            )
            .to_string(),
        )]
        .into_iter()
        .collect();
        let violations = audit_no_promotion_sources(&sources);
        assert_eq!(violations.len(), 1, "{violations:?}");
        assert_eq!(violations[0].check, NO_PROMOTION_CHECK);
        assert!(violations[0].detail.contains("purely numerical inputs"));
        assert!(violations[0].detail.contains("fs-new/src/lib.rs:2"));
    }

    #[test]
    fn no_promotion_scanner_accepts_authority_inputs_and_ignores_trivia() {
        let sources = [(
            "crates/fs-new/src/lib.rs".to_string(),
            concat!(
                "pub fn anchored(cert: &NumericalCertificate, model: &ModelEvidence) -> Color {\n",
                "    Color::Validated { regime: model.regime(), dataset: model.dataset() }\n",
                "}\n",
                "pub fn verified(cert: &NumericalCertificate) -> Color {\n",
                "    let _ = \"Color::Validated\"; // Color::Validated is policy prose\n",
                "    Color::Verified { lo: cert.lo, hi: cert.hi }\n",
                "}\n",
                "// no-promotion-reviewed: legacy bridge consumes an authenticated handle\n",
                "pub fn reviewed(residual: f64) -> Claim {\n",
                "    Claim::new(Color::Validated { regime: regime(), dataset: dataset() })\n",
                "}\n",
                "#[cfg(test)]\n",
                "mod tests {\n",
                "    pub fn fixture(residual: f64) -> Color { Color::Validated { regime: r(), dataset: d() } }\n",
                "}\n",
            )
            .to_string(),
        )]
        .into_iter()
        .collect();
        assert!(
            audit_no_promotion_sources(&sources).is_empty(),
            "authority-bearing, reviewed, trivia, and test-only shapes must remain legal"
        );
    }

    #[test]
    fn casual_print_scanner_rejects_each_untyped_macro_in_core_libraries() {
        let mut sources = BTreeMap::new();
        sources.insert(
            "crates/fs-new/src/lib.rs".to_string(),
            concat!(
                "pub fn leak() {\n",
                "    print!(\"a\"); println!(\"b\");\n",
                "    eprint!(\"c\"); eprintln!(\"d\"); dbg!(5);\n",
                "}\n",
            )
            .to_string(),
        );
        let violations = audit_casual_print_sources(&sources);
        assert_eq!(violations.len(), 5, "every casual output macro must fail");
        for name in ["print!", "println!", "eprint!", "eprintln!", "dbg!"] {
            assert!(
                violations
                    .iter()
                    .any(|violation| violation.detail.contains(name)),
                "missing mutation witness for {name}: {violations:?}"
            );
        }
    }

    #[test]
    fn casual_print_scanner_ignores_tests_strings_and_cli_boundaries() {
        let fixture = concat!(
            "pub fn typed() { let _ = \"println!(not code)\"; }\n",
            "#[cfg(test)] fn direct_test_helper() { eprintln!(\"test-only fn\"); }\n",
            "#[cfg(test)] mod diagnostics {\n",
            "    #[test] fn diagnostic() { println!(\"test-only\"); }\n",
            "}\n",
            "#[cfg(test)] impl Probe {\n",
            "    fn diagnostic(&self) { dbg!(self); }\n",
            "}\n",
        );
        let sources = [
            ("crates/fs-new/src/lib.rs", fixture),
            (
                "crates/fs-new/src/main.rs",
                "fn main() { println!(\"cli\"); }",
            ),
            (
                "crates/fs-new/src/bin/tool.rs",
                "fn main() { eprintln!(\"cli diagnostic\"); }",
            ),
        ]
        .into_iter()
        .map(|(path, source)| (path.to_string(), source.to_string()))
        .collect();
        assert!(
            audit_casual_print_sources(&sources).is_empty(),
            "test diagnostics, literal text, and CLI rendering are outside the core-library ban"
        );
    }

    #[test]
    fn casual_print_allowlist_is_exact_and_owner_scoped() {
        assert_eq!(CASUAL_PRINT_ALLOWLIST.len(), 3);
        let allowed = [
            (
                "crates/fs-casebook/src/lib.rs",
                concat!(
                    "pub fn run() {\n",
                    "::std::println!(\"{}\", record.json_line());\n",
                    "::std::println!(\"{}\", replay_record.json_line());\n",
                    "::std::println!(\"{}\", disagreement.json_line());\n",
                    "}",
                ),
            ),
            (
                "crates/fs-propcheck/src/lib.rs",
                "pub fn check_structured() { ::std::println!(\"{failure_row}\"); }",
            ),
            (
                "crates/fs-vskeleton/src/lib.rs",
                "fn emit() { ::std::eprintln!(\"{}\", e.to_jsonl()); }",
            ),
        ]
        .into_iter()
        .map(|(path, source)| (path.to_string(), source.to_string()))
        .collect();
        assert!(audit_casual_print_sources(&allowed).is_empty());

        let escaped = [(
            "crates/fs-casebook/src/lib.rs".to_string(),
            "pub fn unrelated() { println!(\"new path\"); }".to_string(),
        )]
        .into_iter()
        .collect();
        let violations = audit_casual_print_sources(&escaped);
        assert!(
            violations
                .iter()
                .any(|violation| violation.detail.contains("unrelated")),
            "an unrelated function cannot inherit the allowance: {violations:?}"
        );
    }

    #[test]
    fn casual_print_scanner_treats_comments_as_trivia_but_not_as_cfg_code() {
        let sources = [(
            "crates/fs-new/src/lib.rs".to_string(),
            concat!(
                "const FAKE: &str = \"#[cfg(test)] mod diagnostics {\";\n",
                "// #[cfg(test)] mod diagnostics {\n",
                "pub fn leak() { println /* nested /* trivia */ remains */ ! (\"x\"); }\n",
            )
            .to_string(),
        )]
        .into_iter()
        .collect();
        let violations = audit_casual_print_sources(&sources);
        assert_eq!(violations.len(), 1, "comment trivia cannot hide the bang");
        assert!(violations[0].detail.contains("println!"));
    }

    #[test]
    fn casual_print_scanner_does_not_promote_macro_tokens_to_enclosing_cfg() {
        let sources = [(
            "crates/fs-new/src/lib.rs".to_string(),
            concat!(
                "macro_rules! swallow { ($($tokens:tt)*) => {}; }\n",
                "pub fn leak() {\n",
                "    swallow!(#![cfg(test)]);\n",
                "    println!(\"production output remains visible\");\n",
                "}\n",
            )
            .to_string(),
        )]
        .into_iter()
        .collect();
        let violations = audit_casual_print_sources(&sources);
        assert_eq!(
            violations.len(),
            1,
            "macro token input cannot make the enclosing production function test-only"
        );
        assert!(violations[0].detail.contains("println!"));
    }

    #[test]
    fn casual_print_scanner_denies_cfg_and_owner_authority_to_macro_tokens() {
        let cfg_spoofs = [(
            "crates/fs-new/src/lib.rs".to_string(),
            concat!(
                "macro_rules! strip_outer { (#[$meta:meta] $($body:tt)*) => { $($body)* }; }\n",
                "macro_rules! strip_inner { ({ #![$meta:meta] $($body:tt)* }) => {{ $($body)* }}; }\n",
                "pub fn first() { strip_outer!(#[cfg(test)] println!(\"outer production\")); }\n",
                "pub fn second() { strip_inner!({ #![cfg(test)] eprintln!(\"inner production\"); }); }\n",
            )
            .to_string(),
        )]
        .into_iter()
        .collect();
        let cfg_violations = audit_casual_print_sources(&cfg_spoofs);
        assert_eq!(cfg_violations.len(), 2, "{cfg_violations:?}");
        assert!(
            cfg_violations
                .iter()
                .all(|violation| violation.detail.contains("inside macro token input/body"))
        );

        let fake_owner = [(
            "crates/fs-casebook/src/lib.rs".to_string(),
            concat!(
                "struct Row; impl Row { fn json_line(&self) -> &'static str { \"{}\" } }\n",
                "macro_rules! relocate {\n",
                "(fn $claimed:ident() { $($body:tt)* }) => {\n",
                "pub fn leak() {\n",
                "let record = Row; let replay_record = Row; let disagreement = Row;\n",
                "$($body)*\n",
                "}\n",
                "};\n",
                "}\n",
                "relocate!(fn run() {\n",
                "println!(\"{}\", record.json_line());\n",
                "println!(\"{}\", replay_record.json_line());\n",
                "println!(\"{}\", disagreement.json_line());\n",
                "});\n",
            )
            .to_string(),
        )]
        .into_iter()
        .collect();
        let owner_violations = audit_casual_print_sources(&fake_owner);
        assert!(
            owner_violations
                .iter()
                .any(|violation| violation.detail.contains("expected exact invocations"))
        );
        assert_eq!(
            owner_violations
                .iter()
                .filter(|violation| violation.detail.contains("inside macro token input/body"))
                .count(),
            3,
            "macro-input `fn run` tokens cannot mint a real allowance owner: {owner_violations:?}"
        );

        let braced_header_macro = [(
            "crates/fs-new/src/lib.rs".to_string(),
            concat!(
                "macro_rules! output_ty { () => { Result<(), ()> }; }\n",
                "pub fn genuine() -> output_ty!{} { println!(\"real body\"); Ok(()) }\n",
            )
            .to_string(),
        )]
        .into_iter()
        .collect();
        let braced_header_violations = audit_casual_print_sources(&braced_header_macro);
        assert_eq!(
            braced_header_violations.len(),
            1,
            "a braced type macro is not the apparent function body: {braced_header_violations:?}"
        );
        assert!(
            braced_header_violations[0]
                .detail
                .contains("println! in fn genuine")
        );
    }

    #[test]
    fn casual_print_scanner_denies_structural_authority_to_attribute_interiors() {
        let sources = [(
            "crates/fs-new/src/lib.rs".to_string(),
            concat!(
                "#[derive(fake::Wrap { nested: #[cfg(test)] fn forged() { println!(\"attribute output\"); } })]\n",
                "#[tool(parenthesized(#![cfg(test)] fn also_forged() {}))]\n",
                "pub fn genuine() { eprintln!(\"production output\"); }\n",
            )
            .to_string(),
        )]
        .into_iter()
        .collect();
        let violations = audit_casual_print_sources(&sources);
        assert_eq!(violations.len(), 2, "{violations:?}");
        assert!(violations.iter().any(|violation| {
            violation.detail.contains("attribute interior") && violation.detail.contains("println!")
        }));
        assert!(
            violations
                .iter()
                .any(|violation| violation.detail.contains("eprintln! in fn genuine"))
        );
        assert!(
            violations
                .iter()
                .all(|violation| !violation.detail.contains("fn forged"))
        );
    }

    #[test]
    fn casual_print_scanner_keeps_unicode_lifetimes_and_identifiers_as_code() {
        let sources = [(
            "crates/fs-new/src/lib.rs".to_string(),
            "pub fn ℘<'α>() { println!(\"hidden before repair\"); } const C: char = 'x';"
                .to_string(),
        )]
        .into_iter()
        .collect();
        let violations = audit_casual_print_sources(&sources);
        assert_eq!(violations.len(), 1, "{violations:?}");
        assert!(violations[0].detail.contains("println! in fn ℘"));

        let literals = [(
            "crates/fs-new/src/lib.rs".to_string(),
            concat!(
                "const A: &str = r#\"println!(raw)\"#;\n",
                "const B: &[u8] = b\"eprintln!(bytes)\";\n",
                "const C: &[u8] = br#\"dbg!(raw bytes)\"#;\n",
                "const D: &core::ffi::CStr = c\"print!(c string)\";\n",
                "const E: &core::ffi::CStr = cr#\"eprint!(raw c string)\"#;\n",
                "const F: char = 'λ';\n",
            )
            .to_string(),
        )]
        .into_iter()
        .collect();
        assert!(
            audit_casual_print_sources(&literals).is_empty(),
            "protected spellings inside every Rust string/char family remain opaque"
        );
    }

    #[test]
    fn casual_print_allowlist_rejects_duplicate_owners_and_count_expansion() {
        let duplicate_owner = [(
            "crates/fs-casebook/src/lib.rs".to_string(),
            concat!(
                "fn run() {\n",
                "::std::println!(\"{}\", record.json_line());\n",
                "::std::println!(\"{}\", replay_record.json_line());\n",
                "::std::println!(\"{}\", disagreement.json_line());\n",
                "}\n",
                "mod second { fn run() {} }\n",
            )
            .to_string(),
        )]
        .into_iter()
        .collect();
        let duplicate_violations = audit_casual_print_sources(&duplicate_owner);
        assert!(
            duplicate_violations
                .iter()
                .any(|violation| violation.detail.contains("2 owner body/bodies")),
            "same-name owners cannot pool their allowed count: {duplicate_violations:?}"
        );

        let expanded = [(
            "crates/fs-vskeleton/src/lib.rs".to_string(),
            concat!(
                "fn emit() {\n",
                "::std::eprintln!(\"{}\", e.to_jsonl());\n",
                "::std::eprintln!(\"{}\", extra.to_jsonl());\n",
                "}\n",
            )
            .to_string(),
        )]
        .into_iter()
        .collect();
        let expanded_violations = audit_casual_print_sources(&expanded);
        assert!(
            expanded_violations
                .iter()
                .any(|violation| violation.detail.contains("expected exact invocations")),
            "new output inside an allowed body must invalidate the ratchet: {expanded_violations:?}"
        );
    }

    #[test]
    fn casual_print_allowlist_pins_order_qualification_and_protected_bindings() {
        let reordered = [(
            "crates/fs-casebook/src/lib.rs".to_string(),
            concat!(
                "fn run() {\n",
                "::std::println!(\"{}\", replay_record.json_line());\n",
                "::std::println!(\"{}\", record.json_line());\n",
                "::std::println!(\"{}\", disagreement.json_line());\n",
                "}\n",
            )
            .to_string(),
        )]
        .into_iter()
        .collect();
        let reordered_violations = audit_casual_print_sources(&reordered);
        assert!(
            reordered_violations
                .iter()
                .any(|violation| violation.detail.contains("expected exact invocations"))
        );

        let qualified = [(
            "crates/fs-propcheck/src/lib.rs".to_string(),
            "fn check_structured() { evil::println!(\"{failure_row}\"); }".to_string(),
        )]
        .into_iter()
        .collect();
        let qualified_violations = audit_casual_print_sources(&qualified);
        assert!(
            qualified_violations
                .iter()
                .any(|violation| violation.detail.contains("evil::println"))
        );

        let rebound = [(
            "crates/fs-propcheck/src/lib.rs".to_string(),
            concat!(
                "use evil::emit as println;\n",
                "fn check_structured() { println!(\"{failure_row}\"); }\n",
            )
            .to_string(),
        )]
        .into_iter()
        .collect();
        let rebound_violations = audit_casual_print_sources(&rebound);
        assert!(
            rebound_violations
                .iter()
                .any(|violation| violation.detail.contains("import bound to protected name"))
        );

        let raw_declaration = [(
            "crates/fs-new/src/lib.rs".to_string(),
            "macro_rules! r#println { () => {}; }".to_string(),
        )]
        .into_iter()
        .collect();
        let raw_declaration_violations = audit_casual_print_sources(&raw_declaration);
        assert!(raw_declaration_violations.iter().any(|violation| {
            violation
                .detail
                .contains("local macro declaration uses protected name")
        }));
    }

    #[test]
    fn casual_print_allowlist_rejects_ambient_macro_import_authority() {
        let selective_macro_use = [(
            "crates/fs-propcheck/src/lib.rs".to_string(),
            concat!(
                "#[macro_use(println)] extern crate evil;\n",
                "fn check_structured() { ::std::println!(\"{failure_row}\"); }\n",
            )
            .to_string(),
        )]
        .into_iter()
        .collect();
        let selective_violations = audit_casual_print_sources(&selective_macro_use);
        assert!(selective_violations.iter().any(|violation| {
            violation.detail.contains("#[macro_use]")
                || violation.detail.contains("macro-authority hazard")
        }));

        let mixed_external_glob = [(
            "crates/fs-propcheck/src/lib.rs".to_string(),
            concat!(
                "mod local {}\n",
                "use {crate::local::*, evil::*};\n",
                "fn check_structured() { ::std::println!(\"{failure_row}\"); }\n",
            )
            .to_string(),
        )]
        .into_iter()
        .collect();
        let glob_violations = audit_casual_print_sources(&mixed_external_glob);
        assert!(
            glob_violations
                .iter()
                .any(|violation| violation.detail.contains("external glob import"))
        );

        let exhaustively_local_glob = [(
            "crates/fs-propcheck/src/lib.rs".to_string(),
            concat!(
                "mod local { pub mod nested {} }\n",
                "use {crate::local::*, self::local::{nested::*, nested::{*}}};\n",
                "fn check_structured() { let r#use = 2 * 3; let _ = r#use; ::std::println!(\"{failure_row}\"); }\n",
            )
            .to_string(),
        )]
        .into_iter()
        .collect();
        assert!(
            audit_casual_print_sources(&exhaustively_local_glob).is_empty(),
            "a crate-rooted glob cannot change the explicitly pinned ::std macro path"
        );

        for crate_attribute in [
            "#![no_std]",
            "#![cfg_attr(all(), no_std)]",
            "#![no_implicit_prelude]",
            "#![cfg_attr(all(), cfg_attr(all(), no_implicit_prelude))]",
        ] {
            let authority_removed = [(
                "crates/fs-propcheck/src/lib.rs".to_string(),
                format!(
                    "{crate_attribute}\nfn check_structured() {{ ::std::println!(\"{{failure_row}}\"); }}\n"
                ),
            )]
            .into_iter()
            .collect();
            let authority_violations = audit_casual_print_sources(&authority_removed);
            assert!(
                authority_violations.iter().any(|violation| {
                    violation.detail.contains("compiler-provided std")
                        || violation.detail.contains("macro-authority hazard")
                }),
                "{crate_attribute}: {authority_violations:?}"
            );
        }

        let rebound_std = [(
            "crates/fs-propcheck/src/lib.rs".to_string(),
            concat!(
                "extern crate evil as std;\n",
                "fn check_structured() { ::std::println!(\"{failure_row}\"); }\n",
            )
            .to_string(),
        )]
        .into_iter()
        .collect();
        let rebound_std_violations = audit_casual_print_sources(&rebound_std);
        assert!(
            rebound_std_violations.iter().any(|violation| {
                violation
                    .detail
                    .contains("cannot exhaustively resolve library module graph")
                    && violation
                        .detail
                        .contains("rebinds compiler-provided std/core extern authority")
            }),
            "the graph resolver must own the fail-closed extern-authority refusal: {rebound_std_violations:?}"
        );
    }

    #[test]
    fn casual_print_macro_authority_hazards_are_strictly_capped() {
        let mut source = String::new();
        for index in 0..=CASUAL_MAX_DIAGNOSTICS {
            let _ = writeln!(source, "#[macro_use] mod imported_{index} {{}}");
        }
        source.push_str("fn check_structured() { ::std::println!(\"{failure_row}\"); }");
        let error = scan_casual_print_source("crates/fs-propcheck/src/lib.rs", &source, true)
            .expect_err("macro-authority analysis must fail closed at its hazard cap");
        assert!(error.contains("hazard cap"), "{error}");
    }

    #[test]
    fn casual_print_scanner_rejects_import_aliases_and_malformed_input() {
        let aliased = [(
            "crates/fs-new/src/lib.rs".to_string(),
            "pub fn leak() { use std::println as alias; alias!(\"hidden\"); }".to_string(),
        )]
        .into_iter()
        .collect();
        let alias_violations = audit_casual_print_sources(&aliased);
        assert!(
            alias_violations.iter().any(|violation| violation
                .detail
                .contains("protected name renamed by import")),
            "protected macro aliases must fail closed: {alias_violations:?}"
        );

        let malformed = [(
            "crates/fs-new/src/lib.rs".to_string(),
            "pub fn leak() { println /* never closed".to_string(),
        )]
        .into_iter()
        .collect();
        let malformed_violations = audit_casual_print_sources(&malformed);
        assert_eq!(malformed_violations.len(), 1);
        assert!(
            malformed_violations[0]
                .detail
                .contains("cannot exhaustively resolve library module graph"),
            "malformed library syntax must fail at the owning graph-resolution stage: {malformed_violations:?}"
        );
        assert!(
            malformed_violations[0]
                .detail
                .contains("unterminated block comment"),
            "the graph-resolution refusal must preserve the lexical cause: {malformed_violations:?}"
        );

        let unsupported_use = [(
            "crates/fs-new/src/lib.rs".to_string(),
            "use crate::{#[cfg(test)] hidden};".to_string(),
        )]
        .into_iter()
        .collect();
        let unsupported_use_violations = audit_casual_print_sources(&unsupported_use);
        assert_eq!(unsupported_use_violations.len(), 1);
        assert!(
            unsupported_use_violations[0]
                .detail
                .contains("crates/fs-new/src/lib.rs"),
            "use-tree refusals must retain their owning source path: {unsupported_use_violations:?}"
        );

        let precise_capture = [(
            "crates/fs-new/src/lib.rs".to_string(),
            "pub fn captured() -> impl Copy + use<> { 1_u8 }".to_string(),
        )]
        .into_iter()
        .collect();
        assert!(
            audit_casual_print_sources(&precise_capture).is_empty(),
            "Rust 2024 precise captures are type syntax, not use declarations"
        );

        let cfg_variant = [(
            "crates/fs-new/src/lib.rs".to_string(),
            concat!(
                "enum Mode { Production, #[cfg(test)] TestOnly, }\n",
                "pub fn leak() { println!(\"production\"); }\n",
            )
            .to_string(),
        )]
        .into_iter()
        .collect();
        let cfg_variant_violations = audit_casual_print_sources(&cfg_variant);
        assert_eq!(cfg_variant_violations.len(), 1);
        assert!(
            cfg_variant_violations
                .iter()
                .any(|violation| violation.detail.contains("println! in fn leak")),
            "a test-only enum variant must not hide a following production item: {cfg_variant_violations:?}"
        );
    }

    #[test]
    fn casual_print_inventory_scans_nested_target_dirs_and_graph_ignores_decoys() {
        let root = std::env::temp_dir().join(format!(
            "xtask-casual-print-inventory-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(root.join("crates/mini/src/target")).expect("source target dir");
        std::fs::create_dir_all(root.join("crates/mini/target")).expect("nested target dir");
        std::fs::create_dir_all(root.join("target")).expect("workspace build root");
        std::fs::create_dir_all(root.join("tools")).expect("tools root");
        std::fs::create_dir_all(root.join("xtask")).expect("xtask root");
        std::fs::write(
            root.join("crates/mini/Cargo.toml"),
            "[package]\nname='mini'\n",
        )
        .expect("mini manifest");
        std::fs::write(
            root.join("crates/mini/src/target/mod.rs"),
            "pub fn leak() { println!(\"must be inventoried\"); }\n",
        )
        .expect("source target module");
        std::fs::write(root.join("crates/mini/src/lib.rs"), "mod target;\n").expect("library root");
        std::fs::write(
            root.join("crates/mini/target/generated.rs"),
            "pub fn decoy() { println!(\"unreachable nested target decoy\"); }\n",
        )
        .expect("nested target fixture");
        std::fs::write(
            root.join("target/generated.rs"),
            "compile_error!(\"workspace build output is outside owned roots\");\n",
        )
        .expect("workspace build-root fixture");

        let sources = workspace_rust_sources(&root).expect("workspace inventory");
        assert!(sources.contains_key("crates/mini/src/target/mod.rs"));
        assert!(sources.contains_key("crates/mini/target/generated.rs"));
        assert!(!sources.contains_key("target/generated.rs"));
        assert_eq!(audit_casual_print_sources(&sources).len(), 1);
    }

    #[test]
    fn casual_print_inventory_enforces_bytes_before_unbounded_reading() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "xtask-casual-print-byte-cap-{}-{nonce}.rs",
            std::process::id()
        ));
        std::fs::write(&path, "123456789").expect("bounded-read fixture");
        let error = casual_read_bounded_utf8(&path, 8, "fixture source")
            .expect_err("metadata must refuse the oversized file before reading it");
        assert!(error.contains("exceeds the remaining 8-byte"), "{error}");
    }

    #[test]
    fn casual_print_inventory_caps_directory_and_package_growth_before_push() {
        let mut count = 0usize;
        casual_increment_bounded_count(&mut count, 2, "fixture entry")
            .expect("first bounded entry");
        casual_increment_bounded_count(&mut count, 2, "fixture entry")
            .expect("second bounded entry");
        let error = casual_increment_bounded_count(&mut count, 2, "fixture entry")
            .expect_err("the third entry must refuse before collection growth");
        assert_eq!(count, 2, "a refused entry cannot mutate the bounded count");
        assert!(error.contains("2-entry audit cap"), "{error}");
    }

    #[test]
    fn casual_print_discovers_bounded_nested_packages_under_every_owned_root() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "xtask-casual-print-package-discovery-{}-{nonce}",
            std::process::id()
        ));
        let write = |relative: &str, source: &str| {
            let path = root.join(relative);
            std::fs::create_dir_all(path.parent().expect("fixture path has parent"))
                .expect("package-discovery fixture directory");
            std::fs::write(path, source).expect("package-discovery fixture write");
        };
        write(
            "Cargo.toml",
            concat!(
                "[workspace]\n",
                "members=['crates/group/nested','tools/helper','tools/target/owned','xtask']\n",
                "[workspace.package]\n",
                "edition = '2024'\n",
            ),
        );
        for (package, name, message) in [
            ("crates/group/nested", "nested", "nested crates package"),
            ("tools/helper", "helper", "tools library package"),
            ("xtask", "fixture-xtask", "xtask library package"),
        ] {
            write(
                &format!("{package}/Cargo.toml"),
                &format!("[package]\nname = '{name}'\nedition.workspace = true\n"),
            );
            write(
                &format!("{package}/src/lib.rs"),
                &format!("fn leak() {{ println!(\"{message}\"); }}\n"),
            );
        }
        write(
            "tools/target/owned/Cargo.toml",
            "[package]\nname='target-named-owned-package'\nedition.workspace=true\n",
        );
        write(
            "tools/target/owned/src/lib.rs",
            "fn leak() { println!(\"target-named owned package\"); }\n",
        );
        write(
            "outside/ignored/Cargo.toml",
            "[package]\nname='outside-owned-roots'\nedition='2024'\n",
        );
        write(
            "outside/ignored/src/lib.rs",
            "fn outside() { println!(\"outside owned roots\"); }\n",
        );

        let sources = workspace_rust_sources(&root).expect("owned source inventory");
        let roots = casual_workspace_library_roots(&root, &sources)
            .expect("recursive package discovery must succeed");
        let targets = roots
            .iter()
            .map(|(target, _)| target.as_str())
            .collect::<BTreeSet<_>>();
        assert_eq!(
            targets,
            BTreeSet::from([
                "crates/group/nested/src/lib.rs",
                "tools/helper/src/lib.rs",
                "tools/target/owned/src/lib.rs",
                "xtask/src/lib.rs",
            ])
        );
        assert_eq!(
            audit_casual_print_sources_with_roots(&sources, &roots).len(),
            4,
            "every package under an owned root is policy authority, regardless of directory spelling"
        );

        let cap_error = casual_workspace_package_manifests(
            &root,
            CasualPackageDiscoveryLimits {
                manifests: 2,
                ..CASUAL_PACKAGE_DISCOVERY_LIMITS
            },
        )
        .expect_err("a package manifest beyond the cap must refuse before collection growth");
        assert!(cap_error.contains("2-entry audit cap"), "{cap_error}");
    }

    #[test]
    fn casual_print_package_discovery_refuses_escaping_library_targets() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "xtask-casual-print-package-escape-{}-{nonce}",
            std::process::id()
        ));
        for directory in ["crates", "tools/bad/src", "xtask"] {
            std::fs::create_dir_all(root.join(directory)).expect("escape fixture directory");
        }
        std::fs::write(
            root.join("Cargo.toml"),
            "[workspace]\nmembers=['tools/bad']\n[workspace.package]\nedition='2024'\n",
        )
        .expect("escape workspace manifest");
        std::fs::write(
            root.join("tools/bad/Cargo.toml"),
            "[package]\nname='bad'\nedition.workspace=true\n[lib]\npath='../shared.rs'\n",
        )
        .expect("escaping manifest");
        std::fs::write(root.join("tools/bad/src/lib.rs"), "").expect("default decoy source");
        std::fs::write(root.join("tools/shared.rs"), "").expect("escaped source target");

        let sources = workspace_rust_sources(&root).expect("escape fixture inventory");
        let error = casual_workspace_library_roots(&root, &sources)
            .expect_err("a library path outside its package must refuse discovery");
        assert!(
            error.contains("library target escapes its package"),
            "{error}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn casual_print_inventory_refuses_lossy_backslash_path_identity() {
        let root = Path::new("/repo");
        let error =
            casual_inventory_relative(root, Path::new("/repo/crates/fs-new/src/decoy\\name.rs"))
                .expect_err("a Unix filename backslash must not collapse into a separator");
        assert!(error.contains("backslash-bearing"), "{error}");
        assert!(
            casual_normalized_inclusion("crates/fs-new/src/lib.rs", "decoy\\name.rs").is_err(),
            "module literals use slash-only portable identity"
        );
    }

    #[cfg(unix)]
    #[test]
    fn casual_print_inventory_refuses_symlinks_under_owned_roots() {
        use std::os::unix::fs::symlink;

        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "xtask-casual-print-symlink-{}-{nonce}",
            std::process::id()
        ));
        std::fs::create_dir_all(root.join("crates/mini/src")).expect("crate source root");
        std::fs::create_dir_all(root.join("tools")).expect("tools root");
        std::fs::create_dir_all(root.join("xtask")).expect("xtask root");
        std::fs::write(root.join("crates/mini/src/lib.rs"), "").expect("real source");
        symlink("lib.rs", root.join("crates/mini/src/indirect.rs")).expect("source symlink");
        let error = workspace_rust_sources(&root).expect_err("symlink must refuse inventory");
        assert!(error.contains("refusing symlink"), "{error}");
    }

    #[test]
    fn casual_print_scanner_reclassifies_path_included_cli_sources() {
        let included = [
            (
                "crates/fs-new/src/lib.rs",
                concat!(
                    "#[path = \"main.rs\"] mod embedded_main;\n",
                    "#[path = r#\"bin/tool.rs\"#] mod embedded_bin;\n",
                ),
            ),
            (
                "crates/fs-new/src/main.rs",
                "pub fn leak() { println!(\"library-reachable main\"); }",
            ),
            (
                "crates/fs-new/src/bin/tool.rs",
                "pub fn leak() { eprintln!(\"library-reachable bin\"); }",
            ),
        ]
        .into_iter()
        .map(|(path, source)| (path.to_string(), source.to_string()))
        .collect();
        let included_violations = audit_casual_print_sources(&included);
        assert_eq!(included_violations.len(), 2, "{included_violations:?}");

        let test_only = [
            (
                "crates/fs-new/src/lib.rs",
                concat!(
                    "#[cfg(test)] #[path = \"main.rs\"] mod diagnostics_a;\n",
                    "#[path = \"main.rs\"] #[cfg(test)] mod diagnostics_b;\n",
                ),
            ),
            (
                "crates/fs-new/src/main.rs",
                "fn main() { println!(\"conventional CLI remains exempt\"); }",
            ),
        ]
        .into_iter()
        .map(|(path, source)| (path.to_string(), source.to_string()))
        .collect();
        assert!(audit_casual_print_sources(&test_only).is_empty());
    }

    #[test]
    fn casual_print_scanner_follows_the_complete_library_module_graph() {
        let ordinary = [
            ("crates/fs-new/src/lib.rs", "mod first;\n"),
            ("crates/fs-new/src/first.rs", "mod second;\n"),
            (
                "crates/fs-new/src/first/second.rs",
                "pub fn leak() { println!(\"transitively reachable\"); }\n",
            ),
            (
                "crates/fs-new/src/decoy.rs",
                "pub fn decoy() { eprintln!(\"unreachable decoy\"); }\n",
            ),
        ]
        .into_iter()
        .map(|(path, source)| (path.to_string(), source.to_string()))
        .collect();
        let ordinary_violations = audit_casual_print_sources(&ordinary);
        assert_eq!(ordinary_violations.len(), 1, "{ordinary_violations:?}");
        assert!(ordinary_violations[0].detail.contains("first/second.rs"));

        let direct_and_transitive = [
            (
                "crates/fs-new/src/lib.rs",
                "#[path = \"alternate/first.rs\"] mod first;\n",
            ),
            (
                "crates/fs-new/src/alternate/first.rs",
                "#[path = \"../real/second.rs\"] mod second;\n",
            ),
            (
                "crates/fs-new/src/real/second.rs",
                "pub fn leak() { dbg!(\"direct transitive path\"); }\n",
            ),
        ]
        .into_iter()
        .map(|(path, source)| (path.to_string(), source.to_string()))
        .collect();
        let path_violations = audit_casual_print_sources(&direct_and_transitive);
        assert_eq!(path_violations.len(), 1, "{path_violations:?}");
        assert!(path_violations[0].detail.contains("real/second.rs"));
    }

    #[test]
    fn casual_print_direct_path_children_use_the_physical_target_directory() {
        let sources = [
            (
                "crates/fs-new/src/lib.rs",
                "#[path = \"generated/renamed.rs\"] mod bridge;\n",
            ),
            ("crates/fs-new/src/generated/renamed.rs", "mod hidden;\n"),
            (
                "crates/fs-new/src/generated/hidden.rs",
                "fn leak() { println!(\"physical #[path] child\"); }\n",
            ),
            (
                "crates/fs-new/src/bridge/hidden.rs",
                "fn benign_lexical_decoy() {}\n",
            ),
        ]
        .into_iter()
        .map(|(path, source)| (path.to_string(), source.to_string()))
        .collect();
        let violations = audit_casual_print_sources(&sources);
        assert_eq!(violations.len(), 1, "{violations:?}");
        assert!(violations[0].detail.contains("src/generated/hidden.rs"));
        assert!(!violations[0].detail.contains("src/bridge/hidden.rs"));
    }

    #[test]
    fn casual_print_scanner_walks_deep_graphs_without_ancestry_cloning() {
        const DEPTH: usize = 512;
        let mut sources = BTreeMap::new();
        sources.insert(
            "crates/fs-new/src/lib.rs".to_string(),
            "#[path = \"node-0.rs\"] mod node_0;".to_string(),
        );
        for index in 0..DEPTH {
            let source = if index + 1 == DEPTH {
                String::new()
            } else {
                format!(
                    "#[path = \"node-{}.rs\"] mod node_{};",
                    index + 1,
                    index + 1
                )
            };
            sources.insert(format!("crates/fs-new/src/node-{index}.rs"), source);
        }
        assert!(
            audit_casual_print_sources(&sources).is_empty(),
            "the iterative active/done walk must admit a deep acyclic graph"
        );
    }

    #[test]
    fn casual_print_cfg_span_sweep_coalesces_repeated_test_attributes() {
        let mut source = "#[cfg(test)]\n".repeat(512);
        source.push_str("fn diagnostics() { println!(\"test only\"); }");
        let sources = [("crates/fs-new/src/lib.rs".to_string(), source)]
            .into_iter()
            .collect();
        assert!(audit_casual_print_sources(&sources).is_empty());
    }

    #[test]
    fn casual_print_cfg_test_last_list_node_ends_at_its_container_close() {
        // A cfg(test) final node without a trailing comma: struct field,
        // struct-expression field (fs-render polarization.rs on 2026-12-18),
        // enum variant, and match arm. Each must resolve, and the production
        // function after it must stay visible.
        let last_nodes = [(
            "crates/fs-new/src/lib.rs".to_string(),
            concat!(
                "pub struct S { a: u8, #[cfg(test)] b: u8 }\n",
                "pub fn build() -> S { S { a: 1, #[cfg(test)] b: 2 } }\n",
                "pub enum Mode { Production, #[cfg(test)] TestOnly }\n",
                "pub fn pick(x: u8) -> u8 { match x { #[cfg(not(test))] _ => 1, #[cfg(test)] _ => 2 } }\n",
                "pub fn leak() { println!(\"production\"); }\n",
            )
            .to_string(),
        )]
        .into_iter()
        .collect();
        let last_node_violations = audit_casual_print_sources(&last_nodes);
        assert_eq!(last_node_violations.len(), 1, "{last_node_violations:?}");
        assert!(
            last_node_violations[0]
                .detail
                .contains("println! in fn leak"),
            "{last_node_violations:?}"
        );

        // A cfg(test) final parameter must not mark its function's body test-only.
        let last_parameter = [(
            "crates/fs-new/src/lib.rs".to_string(),
            "pub fn leak(a: u8, #[cfg(test)] b: u8) { println!(\"production {a}\"); }\n"
                .to_string(),
        )]
        .into_iter()
        .collect();
        let parameter_violations = audit_casual_print_sources(&last_parameter);
        assert_eq!(parameter_violations.len(), 1, "{parameter_violations:?}");
        assert!(
            parameter_violations[0]
                .detail
                .contains("println! in fn leak"),
            "{parameter_violations:?}"
        );

        // An attribute with no node before the close still refuses.
        let dangling = [(
            "crates/fs-new/src/lib.rs".to_string(),
            "pub struct S { a: u8, #[cfg(test)] }\n".to_string(),
        )]
        .into_iter()
        .collect();
        let dangling_violations = audit_casual_print_sources(&dangling);
        assert!(
            dangling_violations.iter().any(|violation| violation
                .detail
                .contains("is not attached to a complete item")),
            "{dangling_violations:?}"
        );
    }

    #[test]
    fn casual_print_cfg_braced_macro_items_do_not_hide_following_production_items() {
        let following_function = [(
            "crates/fs-new/src/lib.rs".to_string(),
            concat!(
                "#[cfg(test)] #[allow(unused)] macro_rules! diagnostics { () => {}; }\n",
                "fn leak() { println!(\"production after macro_rules\"); }\n",
            )
            .to_string(),
        )]
        .into_iter()
        .collect();
        let function_violations = audit_casual_print_sources(&following_function);
        assert_eq!(function_violations.len(), 1, "{function_violations:?}");
        assert!(
            function_violations[0]
                .detail
                .contains("println! in fn leak")
        );

        let following_module = [
            (
                "crates/fs-new/src/lib.rs",
                "#[cfg(test)] diagnostics! {}\nmod live;\n",
            ),
            (
                "crates/fs-new/src/live.rs",
                "fn leak() { eprintln!(\"production module after item macro\"); }\n",
            ),
        ]
        .into_iter()
        .map(|(path, source)| (path.to_string(), source.to_string()))
        .collect();
        let module_violations = audit_casual_print_sources(&following_module);
        assert_eq!(module_violations.len(), 1, "{module_violations:?}");
        assert!(module_violations[0].detail.contains("src/live.rs"));
    }

    #[test]
    fn casual_print_scanner_follows_literal_includes_and_refuses_ambiguous_include_authority() {
        let transitive = [
            ("crates/fs-new/src/lib.rs", "include!(\"included.rs\");\n"),
            (
                "crates/fs-new/src/included.rs",
                "include!(\"nested.rs\");\n",
            ),
            (
                "crates/fs-new/src/nested.rs",
                "fn leak() { println!(\"transitively included production\"); }\n",
            ),
        ]
        .into_iter()
        .map(|(path, source)| (path.to_string(), source.to_string()))
        .collect();
        let transitive_violations = audit_casual_print_sources(&transitive);
        assert_eq!(transitive_violations.len(), 1, "{transitive_violations:?}");
        assert!(transitive_violations[0].detail.contains("src/nested.rs"));

        let cases: [(&str, Vec<(&str, &str)>); 4] = [
            (
                "cyclic module inclusion",
                vec![
                    ("crates/fs-new/src/lib.rs", "include!(\"a.rs\");"),
                    ("crates/fs-new/src/a.rs", "include!(\"lib.rs\");"),
                ],
            ),
            (
                "outside package root",
                vec![
                    (
                        "crates/fs-new/src/lib.rs",
                        "include!(\"../../../outside.rs\");",
                    ),
                    ("outside.rs", ""),
                ],
            ),
            (
                "not one bounded literal",
                vec![(
                    "crates/fs-new/src/lib.rs",
                    "include!(concat!(\"included\", \".rs\"));",
                )],
            ),
            (
                "aliased module target",
                vec![
                    (
                        "crates/fs-new/src/lib.rs",
                        "include!(\"shared.rs\"); include!(\"shared.rs\");",
                    ),
                    ("crates/fs-new/src/shared.rs", ""),
                ],
            ),
        ];
        for (expected, rows) in cases {
            let sources = rows
                .into_iter()
                .map(|(path, source)| (path.to_string(), source.to_string()))
                .collect();
            let violations = audit_casual_print_sources(&sources);
            assert_eq!(violations.len(), 1, "{expected}: {violations:?}");
            assert!(
                violations[0].detail.contains(expected),
                "expected {expected:?}: {violations:?}"
            );
        }

        let test_only = [
            (
                "crates/fs-new/src/lib.rs",
                "#[cfg(test)] include!(\"diagnostics.rs\");\n",
            ),
            (
                "crates/fs-new/src/diagnostics.rs",
                "fn diagnostic() { println!(\"test-only include\"); }\n",
            ),
        ]
        .into_iter()
        .map(|(path, source)| (path.to_string(), source.to_string()))
        .collect();
        assert!(audit_casual_print_sources(&test_only).is_empty());
    }

    #[test]
    fn casual_print_include_scans_in_package_dot_in_tables_fail_closed() {
        let clean = [
            (
                "crates/fs-new/src/lib.rs",
                "const TABLE: [[f64; 2]; 2] = include!(\"../data/table.in\");\n",
            ),
            (
                "crates/fs-new/data/table.in",
                "// SPDX-License-Identifier: CC-BY-SA-4.0\n[[1.0, 2.0], [3.0, 4.0]]\n",
            ),
        ]
        .into_iter()
        .map(|(path, source)| (path.to_string(), source.to_string()))
        .collect();
        assert!(audit_casual_print_sources(&clean).is_empty());

        let leaky = [
            (
                "crates/fs-new/src/lib.rs",
                "fn run() { let _ = include!(\"../data/table.in\"); }\n",
            ),
            (
                "crates/fs-new/data/table.in",
                "{ println!(\"hidden inside .in\"); 1.0 }\n",
            ),
        ]
        .into_iter()
        .map(|(path, source)| (path.to_string(), source.to_string()))
        .collect();
        let leaky_violations = audit_casual_print_sources(&leaky);
        assert_eq!(leaky_violations.len(), 1, "{leaky_violations:?}");
        assert!(leaky_violations[0].detail.contains("data/table.in"));

        let outside = [
            (
                "crates/fs-new/src/lib.rs",
                "const TABLE: [f64; 1] = include!(\"../../../outside.in\");\n",
            ),
            ("outside.in", "[1.0]\n"),
        ]
        .into_iter()
        .map(|(path, source)| (path.to_string(), source.to_string()))
        .collect();
        let outside_violations = audit_casual_print_sources(&outside);
        assert_eq!(outside_violations.len(), 1, "{outside_violations:?}");
        assert!(
            outside_violations[0]
                .detail
                .contains("outside package root")
        );

        let unsupported_ext = [
            (
                "crates/fs-new/src/lib.rs",
                "const TABLE: [f64; 1] = include!(\"../data/table.txt\");\n",
            ),
            ("crates/fs-new/data/table.txt", "[1.0]\n"),
        ]
        .into_iter()
        .map(|(path, source)| (path.to_string(), source.to_string()))
        .collect();
        let unsupported_violations = audit_casual_print_sources(&unsupported_ext);
        assert_eq!(
            unsupported_violations.len(),
            1,
            "{unsupported_violations:?}"
        );
        assert!(
            unsupported_violations[0]
                .detail
                .contains("unsupported non-.rs/.in input")
        );
    }

    #[test]
    fn casual_print_include_recursion_uses_each_included_files_physical_directory() {
        let sources = [
            (
                "crates/fs-new/src/lib.rs",
                "include!(\"generated/included.rs\");\n",
            ),
            (
                "crates/fs-new/src/generated/included.rs",
                concat!(
                    "mod hidden;\n",
                    "#[path = \"path-target.rs\"] mod explicit;\n",
                    "include!(\"nested/more.rs\");\n",
                ),
            ),
            ("crates/fs-new/src/hidden.rs", "fn benign_decoy() {}\n"),
            (
                "crates/fs-new/src/generated/hidden.rs",
                "fn leak() { println!(\"physical included-file sibling\"); }\n",
            ),
            (
                "crates/fs-new/src/generated/path-target.rs",
                "fn leak() { eprintln!(\"path is relative to included file\"); }\n",
            ),
            (
                "crates/fs-new/src/generated/nested/more.rs",
                "include!(\"../deep/final.rs\");\n",
            ),
            (
                "crates/fs-new/src/generated/deep/final.rs",
                "fn leak() { dbg!(\"nested include changes directory again\"); }\n",
            ),
        ]
        .into_iter()
        .map(|(path, source)| (path.to_string(), source.to_string()))
        .collect();
        let violations = audit_casual_print_sources(&sources);
        assert_eq!(violations.len(), 3, "{violations:?}");
        for reached in [
            "src/generated/hidden.rs",
            "src/generated/path-target.rs",
            "src/generated/deep/final.rs",
        ] {
            assert!(
                violations
                    .iter()
                    .any(|violation| violation.detail.contains(reached)),
                "included-file-relative target {reached} was missed: {violations:?}"
            );
        }
        assert!(
            violations
                .iter()
                .all(|violation| !violation.detail.contains("src/hidden.rs")),
            "the including-directory decoy must remain unreachable: {violations:?}"
        );
    }

    #[test]
    fn casual_print_follows_lexically_proven_include_import_aliases() {
        let sources = [
            (
                "crates/fs-new/src/lib.rs",
                concat!(
                    "use ::std::include as direct;\n",
                    "use { core::{include as grouped} };\n",
                    "use std::r#include as r#raw_alias;\n",
                    "direct!(\"generated/direct.rs\");\n",
                    "grouped!(\"generated/grouped.rs\");\n",
                    "r#raw_alias!(\"generated/raw.rs\");\n",
                ),
            ),
            (
                "crates/fs-new/src/generated/direct.rs",
                "fn leak() { println!(\"direct include alias\"); }",
            ),
            (
                "crates/fs-new/src/generated/grouped.rs",
                "fn leak() { eprintln!(\"grouped include alias\"); }",
            ),
            (
                "crates/fs-new/src/generated/raw.rs",
                "fn leak() { dbg!(\"raw include alias\"); }",
            ),
        ]
        .into_iter()
        .map(|(path, source)| (path.to_string(), source.to_string()))
        .collect();
        let violations = audit_casual_print_sources(&sources);
        assert_eq!(violations.len(), 3, "{violations:?}");

        let ambiguous = [(
            "crates/fs-new/src/lib.rs".to_string(),
            "use custom::include as inc; inc!(\"generated.rs\");".to_string(),
        )]
        .into_iter()
        .collect();
        let ambiguous_violations = audit_casual_print_sources(&ambiguous);
        assert_eq!(ambiguous_violations.len(), 1, "{ambiguous_violations:?}");
        assert!(
            ambiguous_violations[0]
                .detail
                .contains("built-in include authority"),
            "{ambiguous_violations:?}"
        );

        let renamed_to_include = [(
            "crates/fs-new/src/lib.rs".to_string(),
            "use custom::generator as include; include!(\"generated.rs\");".to_string(),
        )]
        .into_iter()
        .collect();
        let renamed_violations = audit_casual_print_sources(&renamed_to_include);
        assert_eq!(renamed_violations.len(), 1, "{renamed_violations:?}");
        assert!(
            renamed_violations[0]
                .detail
                .contains("built-in include authority"),
            "{renamed_violations:?}"
        );

        let generated_no_claim = [(
            "crates/fs-new/src/lib.rs".to_string(),
            "custom_generator!(\"output is not lexically knowable\");".to_string(),
        )]
        .into_iter()
        .collect();
        assert!(audit_casual_print_sources(&generated_no_claim).is_empty());
    }

    #[test]
    fn casual_print_include_accepts_trailing_comma_and_refuses_unknown_expansion_authority() {
        let trailing_comma = [
            (
                "crates/fs-new/src/lib.rs",
                "::core::include!(\"generated.rs\",);\n",
            ),
            (
                "crates/fs-new/src/generated.rs",
                "fn leak() { println!(\"trailing comma target\"); }\n",
            ),
        ]
        .into_iter()
        .map(|(path, source)| (path.to_string(), source.to_string()))
        .collect();
        let trailing_violations = audit_casual_print_sources(&trailing_comma);
        assert_eq!(trailing_violations.len(), 1, "{trailing_violations:?}");
        assert!(trailing_violations[0].detail.contains("generated.rs"));

        let generated_shadow = [
            (
                "crates/fs-new/src/lib.rs",
                concat!(
                    "macro_rules! install_shadow { () => {\n",
                    "macro_rules! include { (\"decoy.rs\") => { ::core::include!(\"real.rs\"); }; }\n",
                    "}; }\n",
                    "install_shadow!();\n",
                    "include!(\"decoy.rs\");\n",
                ),
            ),
            ("crates/fs-new/src/decoy.rs", "fn benign_decoy() {}\n"),
            (
                "crates/fs-new/src/real.rs",
                "fn leak() { println!(\"generated include authority\"); }\n",
            ),
        ]
        .into_iter()
        .map(|(path, source)| (path.to_string(), source.to_string()))
        .collect();
        let generated_violations = audit_casual_print_sources(&generated_shadow);
        assert_eq!(generated_violations.len(), 1, "{generated_violations:?}");
        assert!(generated_violations[0].detail.contains("UnknownExpansion"));

        for source in [
            "item_generator!(); include!(\"decoy.rs\");",
            "#[external_attribute] struct Generated; include!(\"decoy.rs\");",
        ] {
            let sources = [
                ("crates/fs-new/src/lib.rs".to_string(), source.to_string()),
                (
                    "crates/fs-new/src/decoy.rs".to_string(),
                    "fn benign_decoy() {}".to_string(),
                ),
            ]
            .into_iter()
            .collect();
            let violations = audit_casual_print_sources(&sources);
            assert_eq!(violations.len(), 1, "{source}: {violations:?}");
            assert!(
                violations[0].detail.contains("UnknownExpansion"),
                "{source}: {violations:?}"
            );
        }
    }

    #[test]
    fn casual_print_use_tree_caps_refuse_exactly_one_over_every_resource_axis() {
        let parse = |source: &str, limits: CasualUseLimits| {
            let tokens = casual_rust_tokens(source)?;
            let pairs = casual_delimiter_pairs(&tokens)?;
            let macro_spans = casual_macro_token_spans(&tokens, &pairs);
            let attributes = casual_attributes(&tokens, &pairs);
            let (_, structural_mask) =
                casual_structural_token_mask(tokens.len(), &macro_spans, &attributes);
            let test_mask = vec![false; tokens.len()];
            let containers = casual_delimiter_containers(&tokens);
            casual_production_use_leaves_with_limits(
                "crates/fs-new/src/lib.rs",
                &tokens,
                &pairs,
                &structural_mask,
                &test_mask,
                &containers,
                limits,
            )
            .map(|_| ())
        };
        let cases = [
            (
                "declaration",
                "use core::include as a; use core::include as b;",
                CasualUseLimits {
                    declarations: 1,
                    ..CASUAL_USE_LIMITS
                },
            ),
            (
                "nesting",
                "use {{{core::include}}};",
                CasualUseLimits {
                    nesting: 1,
                    ..CASUAL_USE_LIMITS
                },
            ),
            (
                "leaf",
                "use {core::include as a, std::include as b};",
                CasualUseLimits {
                    leaves: 1,
                    ..CASUAL_USE_LIMITS
                },
            ),
            (
                "segment",
                "use core::include;",
                CasualUseLimits {
                    segments: 1,
                    ..CASUAL_USE_LIMITS
                },
            ),
            (
                "identifier bytes",
                "use core::include;",
                CasualUseLimits {
                    bytes: "coreinclude".len() - 1,
                    ..CASUAL_USE_LIMITS
                },
            ),
            (
                "edge",
                "use {core::include as a, std::include as b};",
                CasualUseLimits {
                    edges: 1,
                    ..CASUAL_USE_LIMITS
                },
            ),
            (
                "work",
                "use {core::include};",
                CasualUseLimits {
                    work: 1,
                    ..CASUAL_USE_LIMITS
                },
            ),
        ];
        for (axis, source, limits) in cases {
            let error = parse(source, limits).expect_err("one-over cap fixture must refuse");
            assert!(error.contains(axis), "{axis}: {error}");
        }
    }

    #[test]
    fn casual_print_alias_queue_caps_edges_and_work_at_one_over() {
        let source = concat!(
            "use ::core::include as a;\n",
            "use a as b;\n",
            "use b as c;\n",
        );
        let tokens = casual_rust_tokens(source).expect("alias fixture tokens");
        let pairs = casual_delimiter_pairs(&tokens).expect("alias fixture delimiters");
        let macro_spans = casual_macro_token_spans(&tokens, &pairs);
        let attributes = casual_attributes(&tokens, &pairs);
        let (_, structural_mask) =
            casual_structural_token_mask(tokens.len(), &macro_spans, &attributes);
        let test_mask = vec![false; tokens.len()];
        let containers = casual_delimiter_containers(&tokens);
        let package = CasualPackageContext {
            library_root: "crates/fs-new/src/lib.rs".to_string(),
            package_root: "crates/fs-new".to_string(),
            edition: CasualRustEdition::Rust2024,
            trusted_extern_roots: casual_trusted_extern_roots(),
        };
        let edge_error = casual_include_macro_authority_with_limits(
            "crates/fs-new/src/lib.rs",
            &tokens,
            &pairs,
            &attributes,
            &structural_mask,
            &test_mask,
            &containers,
            &package,
            1,
            CASUAL_MAX_USE_WORK,
        )
        .expect_err("the second propagation edge must refuse a one-edge cap");
        assert!(edge_error.contains("1-edge audit cap"), "{edge_error}");

        let work_error = casual_include_macro_authority_with_limits(
            "crates/fs-new/src/lib.rs",
            &tokens,
            &pairs,
            &attributes,
            &structural_mask,
            &test_mask,
            &containers,
            &package,
            CASUAL_MAX_USE_EDGES,
            4,
        )
        .expect_err("the fifth queue operation must refuse a four-work cap");
        assert!(work_error.contains("4-unit"), "{work_error}");
    }

    #[test]
    fn casual_print_refuses_unicode_authority_without_compiler_pinned_nfc() {
        let sources = [(
            "crates/fs-new/src/lib.rs".to_string(),
            concat!(
                "use ::core::include as café;\n",
                "macro_rules! cafe\u{301} { ($path:literal) => {}; }\n",
                "café!(\"generated.rs\");\n",
            )
            .to_string(),
        )]
        .into_iter()
        .collect();
        let violations = audit_casual_print_sources(&sources);
        assert_eq!(violations.len(), 1, "{violations:?}");
        assert!(
            violations[0].detail.contains("NFC/XID") && violations[0].detail.contains("non-ASCII"),
            "{violations:?}"
        );
    }

    #[test]
    fn casual_print_carries_crate_wide_macro_and_extern_authority_across_modules() {
        for root_source in [
            "#[macro_use] extern crate evil; mod child;",
            "extern crate evil as core; mod child;",
            "extern crate evil as std; mod child;",
        ] {
            let sources = [
                (
                    "crates/fs-new/src/lib.rs".to_string(),
                    root_source.to_string(),
                ),
                (
                    "crates/fs-new/src/child.rs".to_string(),
                    "include!(\"decoy.rs\");".to_string(),
                ),
                (
                    "crates/fs-new/src/child/decoy.rs".to_string(),
                    String::new(),
                ),
            ]
            .into_iter()
            .collect();
            let violations = audit_casual_print_sources(&sources);
            assert_eq!(violations.len(), 1, "{root_source}: {violations:?}");
            assert!(
                violations[0].detail.contains("crate-wide")
                    || violations[0].detail.contains("compiler-provided std/core"),
                "{root_source}: {violations:?}"
            );
        }
    }

    #[test]
    fn casual_print_scanner_refuses_ambiguous_missing_cyclic_escaped_or_aliased_modules() {
        let cases: [(&str, Vec<(&str, &str)>); 4] = [
            (
                "ambiguous module",
                vec![
                    ("crates/fs-new/src/lib.rs", "mod a;"),
                    ("crates/fs-new/src/a.rs", ""),
                    ("crates/fs-new/src/a/mod.rs", ""),
                ],
            ),
            (
                "missing module",
                vec![("crates/fs-new/src/lib.rs", "mod absent;")],
            ),
            (
                "cyclic module inclusion",
                vec![
                    ("crates/fs-new/src/lib.rs", "#[path = \"a.rs\"] mod a;"),
                    ("crates/fs-new/src/a.rs", "#[path = \"lib.rs\"] mod root;"),
                ],
            ),
            (
                "outside package root",
                vec![
                    (
                        "crates/fs-new/src/lib.rs",
                        "#[path = \"../../../outside.rs\"] mod escaped;",
                    ),
                    ("outside.rs", ""),
                ],
            ),
        ];
        for (expected, rows) in cases {
            let sources = rows
                .into_iter()
                .map(|(path, source)| (path.to_string(), source.to_string()))
                .collect();
            let violations = audit_casual_print_sources(&sources);
            assert_eq!(violations.len(), 1, "{expected}: {violations:?}");
            assert!(
                violations[0].detail.contains(expected),
                "expected {expected:?}: {violations:?}"
            );
        }

        let aliased = [
            (
                "crates/fs-new/src/lib.rs",
                "#[path = \"shared.rs\"] mod a; #[path = \"shared.rs\"] mod b;",
            ),
            ("crates/fs-new/src/shared.rs", ""),
        ]
        .into_iter()
        .map(|(path, source)| (path.to_string(), source.to_string()))
        .collect();
        let alias_violations = audit_casual_print_sources(&aliased);
        assert!(alias_violations[0].detail.contains("aliased module target"));
    }

    #[test]
    fn casual_print_scanner_refuses_unsupported_conditional_or_inline_path_contexts() {
        let conditional = [
            (
                "crates/fs-new/src/lib.rs",
                "#[cfg_attr(unix, path = \"unix.rs\")] mod platform;",
            ),
            ("crates/fs-new/src/unix.rs", ""),
        ]
        .into_iter()
        .map(|(path, source)| (path.to_string(), source.to_string()))
        .collect();
        let conditional_violations = audit_casual_print_sources(&conditional);
        assert!(
            conditional_violations[0]
                .detail
                .contains("cfg_attr to select a module path")
        );

        let inline = [
            (
                "crates/fs-new/src/lib.rs",
                "mod inline { #[path = \"nested.rs\"] mod nested; }",
            ),
            ("crates/fs-new/src/nested.rs", ""),
        ]
        .into_iter()
        .map(|(path, source)| (path.to_string(), source.to_string()))
        .collect();
        let inline_violations = audit_casual_print_sources(&inline);
        assert!(
            inline_violations[0]
                .detail
                .contains("inline-module context")
        );
    }

    #[test]
    fn casual_print_scanner_seeds_explicit_manifest_library_paths() {
        let sources = [(
            "crates/fs-new/src/main.rs".to_string(),
            "fn library_entry() { println!(\"not a CLI target\"); }".to_string(),
        )]
        .into_iter()
        .collect();
        let root = casual_manifest_library_root(
            "crates/fs-new",
            "[package]\nname = \"fs-new\"\nautolib = false\n[lib]\npath = \"src/main.rs\"\n",
            &sources,
        )
        .expect("manifest must parse")
        .expect("explicit [lib] target");
        let violations =
            audit_casual_print_sources_with_roots(&sources, &[(root, "crates/fs-new".to_string())]);
        assert_eq!(violations.len(), 1, "{violations:?}");
        assert!(violations[0].detail.contains("src/main.rs"));
    }

    #[test]
    fn casual_print_manifest_normalizes_quoted_and_dotted_target_keys() {
        let sources = [(
            "crates/fs-new/src/hidden.rs".to_string(),
            "fn library_entry() { println!(\"not a CLI target\"); }".to_string(),
        )]
        .into_iter()
        .collect();
        for manifest in [
            "['package']\nname = 'fs-new'\n['lib']\n'path' = 'src/hidden.rs'\n",
            "package.name = 'fs-new'\nlib.path = 'src/hidden.rs'\n",
            r#""\u0070ackage"."n\u0061me" = "fs-new"
"l\u0069b"."p\U00000061th" = "src/h\u0069dden.rs"
"#,
        ] {
            let root = casual_manifest_library_root("crates/fs-new", manifest, &sources)
                .expect("Cargo-equivalent key spelling must parse")
                .expect("explicit library root");
            assert_eq!(root, "crates/fs-new/src/hidden.rs");
            let violations = audit_casual_print_sources_with_roots(
                &sources,
                &[(root, "crates/fs-new".to_string())],
            );
            assert_eq!(violations.len(), 1, "{manifest:?}: {violations:?}");
        }

        for invalid in [r#""\x70ackage""#, r#""\uD800""#, "\"line\nfeed\""] {
            assert!(
                casual_toml_basic_string(invalid).is_err(),
                "invalid single-line TOML basic string must refuse: {invalid:?}"
            );
        }

        let inline = casual_manifest_library_root(
            "crates/fs-new",
            "package = { name = 'fs-new' }\nlib = { path = 'src/hidden.rs' }\n",
            &sources,
        )
        .expect_err("unsupported inline authority tables must refuse, not disappear");
        assert!(inline.contains("inline package/lib table"), "{inline}");
    }

    #[test]
    fn casual_print_manifest_top_level_lexer_prevents_nested_state_desynchronization() {
        let sources = [
            ("crates/fs-new/src/lib.rs", "fn benign_decoy() {}"),
            (
                "crates/fs-new/src/hidden.rs",
                "fn leak() { println!(\"actual Cargo library\"); }",
            ),
        ]
        .into_iter()
        .map(|(path, source)| (path.to_string(), source.to_string()))
        .collect();
        for (name, delimiter) in [("basic", "\"\"\""), ("literal", "'''")] {
            let manifest = format!(
                "[package]\nname='fs-new'\n[lib]\nunused = {delimiter}\n[dependencies]\n{delimiter}\npath='src/hidden.rs'\n"
            );
            let target = casual_manifest_library_root("crates/fs-new", &manifest, &sources)
                .expect("bounded multiline content must retain lexical state")
                .expect("explicit [lib] remains authoritative");
            assert_eq!(target, "crates/fs-new/src/hidden.rs", "{name}");
        }

        let nested_array = concat!(
            "[package]\n",
            "name='fs-new'\n",
            "[package.metadata]\n",
            "matrix = [\n",
            "  [\"lib\"] # nested value, never a table header\n",
            "]\n",
            "path='src/hidden.rs' # still package metadata\n",
        );
        let target = casual_manifest_library_root("crates/fs-new", nested_array, &sources)
            .expect("nested array lexical state")
            .expect("default library root");
        assert_eq!(target, "crates/fs-new/src/lib.rs");

        let nested_inline = concat!(
            "[package]\nname='fs-new'\n",
            "metadata = { fake = { lib = { path = 'src/hidden.rs' } } } # inert\n",
        );
        let target = casual_manifest_library_root("crates/fs-new", nested_inline, &sources)
            .expect("nested inline tables remain one assignment")
            .expect("default library root");
        assert_eq!(target, "crates/fs-new/src/lib.rs");

        let malformed = "[package]\nname='fs-new'\nmetadata = [[1, 2]\n";
        let error = casual_manifest_library_root("crates/fs-new", malformed, &sources)
            .expect_err("unclosed nested array must refuse");
        assert!(
            error.contains("unterminated TOML value delimiter"),
            "{error}"
        );

        let over_depth = format!(
            "[package]\nname='fs-new'\nmetadata={}0{}\n",
            "[".repeat(CASUAL_MAX_TOML_DEPTH + 1),
            "]".repeat(CASUAL_MAX_TOML_DEPTH + 1),
        );
        let error = casual_manifest_library_root("crates/fs-new", &over_depth, &sources)
            .expect_err("one delimiter beyond the TOML cap must refuse");
        assert!(error.contains("delimiter-depth cap"), "{error}");

        let mut over_statements = "[package]\nname='fs-new'\n".to_string();
        over_statements.push_str(&"metadata=0\n".repeat(CASUAL_MAX_TOML_STATEMENTS - 1));
        let error = casual_manifest_library_root("crates/fs-new", &over_statements, &sources)
            .expect_err("one statement beyond the TOML cap must refuse");
        assert!(error.contains("statement TOML audit cap"), "{error}");

        let escaped_single_line = r#"[package]
name = "fs-new"
description = "\"\"\" remains one escaped ordinary basic string"
literal_description = '""" is inert inside a literal string'
[lib]
path = "src/h\u0069dden.rs"
"#;
        let target = casual_manifest_library_root("crates/fs-new", escaped_single_line, &sources)
            .expect("escaped single-line strings remain supported")
            .expect("explicit library target");
        assert_eq!(target, "crates/fs-new/src/hidden.rs");
    }

    #[test]
    fn casual_print_package_context_pins_edition_inheritance_and_extern_roots() {
        let sources = [(
            "crates/fs-new/src/lib.rs".to_string(),
            "fn typed() {}".to_string(),
        )]
        .into_iter()
        .collect();
        let inherited = casual_manifest_library_context(
            "crates/fs-new",
            "[package]\nname='fs-new'\nedition.workspace=true\n",
            &sources,
            Some(CasualRustEdition::Rust2024),
        )
        .expect("workspace edition inheritance must parse")
        .expect("library context");
        assert_eq!(inherited.edition, CasualRustEdition::Rust2024);
        assert_eq!(
            inherited.trusted_extern_roots,
            BTreeSet::from(["core".to_string(), "std".to_string()])
        );

        for (manifest, expected) in [
            ("[package]\nname='fs-new'\nedition='2015'\n", "Rust 2015"),
            ("[package]\nname='fs-new'\n", "implicit Rust 2015"),
            (
                "[package]\nname='fs-new'\nedition.workspace=true\n",
                "workspace.package.edition",
            ),
            (
                "[package]\nname='fs-new'\nedition='2024'\n[dependencies]\nstd={package='evil',version='1'}\n",
                "rebinds trusted std/core",
            ),
            (
                "[package]\nname='fs-new'\nedition='2024'\n[target.'cfg(all())'.dependencies.core]\npackage='evil'\n",
                "rebinds trusted std/core",
            ),
        ] {
            let workspace = (!manifest.contains("edition.workspace=true"))
                .then_some(CasualRustEdition::Rust2024);
            let error =
                casual_manifest_library_context("crates/fs-new", manifest, &sources, workspace)
                    .expect_err("ambiguous package authority must refuse");
            assert!(error.contains(expected), "{manifest:?}: {error}");
        }

        assert_eq!(
            casual_manifest_workspace_edition("[workspace.package]\nedition = \"2021\"\n")
                .expect("workspace manifest")
                .expect("workspace edition"),
            CasualRustEdition::Rust2021
        );
    }

    #[test]
    fn goldens_seeded_upstream_drift_points_at_the_coupling_row() {
        let root = std::env::temp_dir().join(format!("xtask-goldens-{}", std::process::id()));
        let src_dir = root.join("crates/mini/src");
        std::fs::create_dir_all(&src_dir).expect("fixture dirs");
        let write = |rel: &str, text: &str| {
            std::fs::write(root.join(rel), text).expect("fixture write");
        };
        write(
            "crates/mini/src/lib.rs",
            "pub const MINI_SEMANTICS_VERSION: u32 = 1;\nconst GOLDEN_HASH: u64 = 7;\n",
        );
        write(
            "golden-couplings.json",
            "{\n\"surfaces\": [\n{\"id\":\"mini:semantics\",\"file\":\"crates/mini/src/lib.rs\",\"const\":\"MINI_SEMANTICS_VERSION\",\"version\":1}\n],\n\"goldens\": [\n{\"golden\":\"mini:golden\",\"file\":\"crates/mini/src/lib.rs\",\"const\":\"GOLDEN_HASH\",\"depends_on\":\"mini:semantics=1\",\"justification\":\"recorded at fixture landing, both modes, committed tree\"}\n]\n}\n",
        );
        assert!(
            check_goldens(&root).is_empty(),
            "clean fixture must pass: {:?}",
            check_goldens(&root)
        );
        // The SEEDED UPSTREAM CHANGE: bump the source semantics const
        // without re-freezing — the checker must fail and point at the
        // dependent golden row.
        write(
            "crates/mini/src/lib.rs",
            "pub const MINI_SEMANTICS_VERSION: u32 = 2;\nconst GOLDEN_HASH: u64 = 7;\n",
        );
        let v = check_goldens(&root);
        assert_eq!(v.len(), 1, "{v:?}");
        assert!(
            v[0].detail.contains("mini:semantics")
                && v[0].detail.contains("mini:golden")
                && v[0].detail.contains("re-freeze"),
            "drift names the surface AND the dependent golden: {}",
            v[0].detail
        );
        // A stale golden pin (registry surface moved on without the
        // golden) also refuses with the protocol pointer.
        write(
            "crates/mini/src/lib.rs",
            "pub const MINI_SEMANTICS_VERSION: u32 = 1;\nconst GOLDEN_HASH: u64 = 7;\n",
        );
        write(
            "golden-couplings.json",
            "{\n\"surfaces\": [\n{\"id\": \"mini:semantics\", \"file\": \"crates/mini/src/lib.rs\", \"const\": \"MINI_SEMANTICS_VERSION\", \"version\": 1}\n],\n\"goldens\": [\n{\"golden\": \"mini:golden\", \"file\": \"crates/mini/src/lib.rs\", \"const\": \"GOLDEN_HASH\", \"depends_on\": \"mini:semantics=0\", \"justification\": \"recorded at fixture landing, both modes, committed tree\"}\n]\n}\n",
        );
        let v = check_goldens(&root);
        assert_eq!(v.len(), 1, "{v:?}");
        assert!(v[0].detail.contains("GOLDEN_POLICY"), "{}", v[0].detail);
    }

    /// Bead 6519u: re-indenting the registry must be a LOUD refusal, not a
    /// quiet pass.
    ///
    /// `golden-couplings.json` is read by a line-oriented parser that needs
    /// one compact object per line. Running the file through an ordinary
    /// pretty-printer produces semantically identical JSON — same surfaces,
    /// same goldens, still valid — and used to make every row invisible: the
    /// section markers no longer started their lines, so the loop body never
    /// ran, nothing was counted, and the check reported only the violations
    /// sourced from the OTHER registry. It looked like a large improvement.
    /// It was the check not running.
    ///
    /// A green result that means "not evaluated" is indistinguishable from
    /// "evaluated and clean", which is the defect class this repo tracks.
    #[test]
    fn goldens_refuse_a_reformatted_registry_instead_of_silently_reading_nothing() {
        let root =
            std::env::temp_dir().join(format!("xtask-goldens-reformatted-{}", std::process::id()));
        let src_dir = root.join("crates/mini/src");
        std::fs::create_dir_all(&src_dir).expect("fixture dirs");
        std::fs::write(
            root.join("crates/mini/src/lib.rs"),
            "pub const MINI_SEMANTICS_VERSION: u32 = 1;\nconst GOLDEN_HASH: u64 = 7;\n",
        )
        .expect("fixture write");

        let compact = "{\n\"surfaces\": [\n{\"id\":\"mini:semantics\",\"file\":\"crates/mini/src/lib.rs\",\"const\":\"MINI_SEMANTICS_VERSION\",\"version\":1}\n],\n\"goldens\": [\n{\"golden\":\"mini:golden\",\"file\":\"crates/mini/src/lib.rs\",\"const\":\"GOLDEN_HASH\",\"depends_on\":\"mini:semantics=1\",\"justification\":\"recorded at fixture landing, both modes, committed tree\"}\n]\n}\n";
        std::fs::write(root.join("golden-couplings.json"), compact).expect("fixture write");
        assert!(
            check_goldens(&root).is_empty(),
            "the compact fixture is the positive control and must pass: {:?}",
            check_goldens(&root)
        );

        // Byte-for-byte the same registry, pretty-printed the way any JSON
        // tool would write it.
        let reformatted = concat!(
            "{\n",
            "  \"surfaces\": [\n",
            "    {\n",
            "      \"id\": \"mini:semantics\",\n",
            "      \"file\": \"crates/mini/src/lib.rs\",\n",
            "      \"const\": \"MINI_SEMANTICS_VERSION\",\n",
            "      \"version\": 1\n",
            "    }\n",
            "  ],\n",
            "  \"goldens\": [\n",
            "    {\n",
            "      \"golden\": \"mini:golden\",\n",
            "      \"file\": \"crates/mini/src/lib.rs\",\n",
            "      \"const\": \"GOLDEN_HASH\",\n",
            "      \"depends_on\": \"mini:semantics=1\",\n",
            "      \"justification\": \"recorded at fixture landing, both modes, committed tree\"\n",
            "    }\n",
            "  ]\n",
            "}\n",
        );
        std::fs::write(root.join("golden-couplings.json"), reformatted).expect("fixture write");

        let violations = check_goldens(&root);
        assert!(
            !violations.is_empty(),
            "a registry the reader cannot read must REFUSE, not report zero findings"
        );
        for section in ["surfaces", "goldens"] {
            assert!(
                violations.iter().any(|v| {
                    v.detail.contains(&format!("`{section}`"))
                        && v.detail.contains("declares 1")
                        && v.detail.contains("recognised 0")
                }),
                "the refusal must name the {section} section and BOTH counts, so the reader can \
                 see it evaluated nothing rather than evaluating cleanly: {violations:?}"
            );
        }

        // And a registry that is not JSON at all must refuse too, rather than
        // falling through to a zero-row pass.
        std::fs::write(root.join("golden-couplings.json"), "{ not json ").expect("fixture write");
        let broken = check_goldens(&root);
        assert!(
            broken.iter().any(|v| v.detail.contains("not valid JSON")),
            "unparseable JSON must be named as such: {broken:?}"
        );
    }

    #[test]
    fn goldens_resolve_qualified_domain_constants_fail_closed() {
        let root = std::env::temp_dir().join(format!(
            "xtask-goldens-qualified-domain-{}",
            std::process::id()
        ));
        let write = |rel: &str, text: &str| {
            let path = root.join(rel);
            std::fs::create_dir_all(path.parent().expect("fixture parent")).expect("fixture dirs");
            std::fs::write(path, text).expect("fixture write");
        };
        write(
            "crates/owner/src/lib.rs",
            "pub const OWNER_VERSION: u32 = 2;\nconst GOLDEN_HASH: u64 = 7;\n",
        );
        write(
            "crates/shared/src/lib.rs",
            "pub const SHARED_DOMAIN: &str = \"fs-recompute-node-v2\";\n",
        );
        let registry = "{\n\"surfaces\": [\n{\"id\": \"owner:identity\", \"file\": \"crates/owner/src/lib.rs\", \"const\": \"OWNER_VERSION\", \"version\": 2, \"domain_const\": \"crates/shared/src/lib.rs#SHARED_DOMAIN\", \"domain\": \"fs-recompute-node-v2\"}\n],\n\"goldens\": [\n{\"golden\": \"owner:golden\", \"file\": \"crates/owner/src/lib.rs\", \"const\": \"GOLDEN_HASH\", \"depends_on\": \"owner:identity=2\", \"justification\": \"recorded at fixture landing, both modes, committed tree\"}\n]\n}\n";
        write("golden-couplings.json", registry);
        assert!(
            check_goldens(&root).is_empty(),
            "qualified domain fixture must pass: {:?}",
            check_goldens(&root)
        );

        write(
            "crates/shared/src/lib.rs",
            "pub const SHARED_DOMAIN: &str = \"fs-recompute-node-v3\";\n",
        );
        let violations = check_goldens(&root);
        assert!(
            violations
                .iter()
                .any(|violation| violation.detail.contains("domain drifted")
                    && violation.detail.contains("crates/shared/src/lib.rs")),
            "qualified domain drift must name the external source: {violations:?}"
        );

        write(
            "golden-couplings.json",
            &registry.replace(
                "crates/shared/src/lib.rs#SHARED_DOMAIN",
                "../outside.rs#SHARED_DOMAIN",
            ),
        );
        let violations = check_goldens(&root);
        assert!(
            violations
                .iter()
                .any(|violation| violation.detail.contains("not a safe repo-relative")),
            "unsafe qualified domain reference must fail closed: {violations:?}"
        );
    }

    use super::*;

    fn audited_citable_source_fixture() -> BTreeMap<String, String> {
        [
            (
                "crates/fs-roofline/src/production.rs",
                include_str!("../../crates/fs-roofline/src/production.rs"),
            ),
            (
                "crates/fs-roofline/src/lib.rs",
                include_str!("../../crates/fs-roofline/src/lib.rs"),
            ),
            (
                "crates/fs-roofline/src/bin/roofline.rs",
                include_str!("../../crates/fs-roofline/src/bin/roofline.rs"),
            ),
            (
                "crates/fs-feec/tests/perf_lane.rs",
                include_str!("../../crates/fs-feec/tests/perf_lane.rs"),
            ),
            (
                "crates/fs-fft/tests/perf_lane.rs",
                include_str!("../../crates/fs-fft/tests/perf_lane.rs"),
            ),
        ]
        .into_iter()
        .map(|(path, source)| (path.to_string(), source.to_string()))
        .collect()
    }

    #[test]
    fn citable_producer_inventory_accepts_exact_five_audited_sinks() {
        assert_eq!(CITABLE_PRODUCER_ALLOWLIST.len(), 5);
        let violations = audit_citable_producer_sources(&audited_citable_source_fixture());
        assert!(
            violations.is_empty(),
            "the five audited authority-gated sinks must be exact: {violations:?}"
        );
    }

    #[test]
    fn citable_producer_inventory_is_clean_on_the_real_workspace_tree() {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .parent()
            .expect("xtask lives under workspace root");
        let violations = check_citable_producers(root);
        assert!(
            violations.is_empty(),
            "the command must accept the actual workspace inventory: {violations:?}"
        );
    }

    #[test]
    fn external_gate_recorder_parser_diagnostics_and_test_fixtures_are_not_producers() {
        let source = include_str!("../../crates/fs-roofline/src/lib.rs");
        let occurrences = scan_citable_producer_source("crates/fs-roofline/src/lib.rs", source)
            .expect("recorder source is valid Rust");
        assert!(
            occurrences.is_empty(),
            "parser keys, diagnostics, and cfg(test) gate fixtures are consumers/oracles: {occurrences:?}"
        );
    }

    #[test]
    fn citable_producer_inventory_rejects_an_unknown_sixth_producer() {
        let mut sources = audited_citable_source_fixture();
        sources.insert(
            "crates/fs-new/src/lib.rs".to_string(),
            concat!(
                "\nfn serialize_sixth(citation_",
                "eligible: bool) -> String {\n    format!(\"{{\\\"schema\\\":\\\"new-producer-v1\\\",\\\"citation_",
                "eligible\\\":{citation_",
                "eligible}}}\")\n}\n",
            )
            .to_string(),
        );
        let violations = audit_citable_producer_sources(&sources);
        let sixth: Vec<_> = violations
            .iter()
            .filter(|violation| violation.crate_name == "crates/fs-new/src/lib.rs")
            .collect();
        assert_eq!(
            sixth.len(),
            1,
            "unknown sixth sink must fail once: {violations:?}"
        );
        assert!(
            sixth[0].detail.contains("positive-capable")
                && sixth[0].detail.contains("serialize_sixth"),
            "failure must name the positive producer and its owner: {}",
            sixth[0].detail
        );
    }

    #[test]
    fn citable_producer_scanner_separates_fixed_false_output_from_matchers() {
        let source = concat!(
            "\nfn report_only() {\n    println!(\"{{\\\"citation_",
            "eligible\\\":false,\\\"reason\\\":\\\"candidate\\\"}}\")\n}\n\n",
            "fn matcher_only(payload: &str) {\n    assert!(payload.contains(\"\\\"citation_",
            "eligible\\\":true\"));\n}\n",
        );
        let occurrences = scan_citable_producer_source("crates/fs-new/src/lib.rs", source)
            .expect("valid Rust-shaped fixture");
        assert_eq!(occurrences.len(), 1, "matcher strings are not producers");
        assert_eq!(occurrences[0].owner, "report_only");
        assert_eq!(occurrences[0].mode, CitationFieldMode::ReportOnlyFalse);
    }

    #[test]
    fn citable_producer_scanner_rejects_split_and_variable_backed_fields() {
        let source = concat!(
            "fn split_concat(value: bool) -> String {\n",
            "    let key = concat!(\"citation_\", \"eligible\");\n",
            "    format!(\"{{\\\"{key}\\\":{value}}}\")\n",
            "}\n\n",
            "fn variable_backed(value: bool) -> String {\n",
            "    let suffix = \"eligible\";\n",
            "    let prefix = \"citation_\";\n",
            "    let key = format!(\"{prefix}{suffix}\");\n",
            "    format!(\"{{\\\"{key}\\\":{value}}}\")\n",
            "}\n",
        );
        let occurrences = scan_citable_producer_source("crates/fs-new/src/lib.rs", source)
            .expect("valid Rust-shaped fixture");
        assert_eq!(
            occurrences.len(),
            2,
            "both dynamic protected-key constructions must enter the inventory"
        );
        assert_eq!(occurrences[0].owner, "split_concat");
        assert_eq!(occurrences[1].owner, "variable_backed");
        assert!(
            occurrences
                .iter()
                .all(|occurrence| occurrence.mode == CitationFieldMode::PositiveCapable),
            "dynamic assembly can never claim the fixed-false exemption"
        );
    }

    #[test]
    fn citable_producer_fragments_survive_an_intervening_direct_sink() {
        let source = concat!(
            "fn mixed(value: bool) -> String {\n",
            "    let prefix = \"citation_\";\n",
            "    let report = \"{\\\"citation_eligible\\\":false}\";\n",
            "    let suffix = \"eligible\";\n",
            "    let key = format!(\"{prefix}{suffix}\");\n",
            "    format!(\"{report} {{\\\"{key}\\\":{value}}}\")\n",
            "}\n",
        );
        let occurrences = scan_citable_producer_source("crates/fs-new/src/lib.rs", source)
            .expect("valid Rust-shaped fixture");
        assert_eq!(
            occurrences.len(),
            2,
            "the audited-looking direct field must not erase a hidden split producer"
        );
        assert_eq!(occurrences[0].mode, CitationFieldMode::ReportOnlyFalse);
        assert_eq!(occurrences[1].mode, CitationFieldMode::PositiveCapable);
    }

    #[test]
    fn citable_producer_scanner_rejects_one_literal_runtime_reassembly() {
        let source = concat!(
            "fn reassembled(value: bool) -> String {\n",
            "    let (prefix, suffix) = \"citation_|eligible\".split_once('|').unwrap();\n",
            "    let key = format!(\"{prefix}{suffix}\");\n",
            "    format!(\"{{\\\"{key}\\\":{value}}}\")\n",
            "}\n",
            "fn compound(value: bool) -> String {\n",
            "    let (field, suffix) = \"citation_eligible|eligible\".split_once('|').unwrap();\n",
            "    let key = format!(\"{}{suffix}\", &field[..9]);\n",
            "    format!(\"{{\\\"{key}\\\":{value}}}\")\n",
            "}\n",
            "fn direct_compound(value: bool) -> String {\n",
            "    let (field, suffix) = \"{\\\"citation_eligible\\\":false}|eligible\".split_once('|').unwrap();\n",
            "    let key = format!(\"{}{suffix}\", &field[2..11]);\n",
            "    format!(\"{field} {{\\\"{key}\\\":{value}}}\")\n",
            "}\n",
        );
        let occurrences = scan_citable_producer_source("crates/fs-new/src/lib.rs", source)
            .expect("valid Rust-shaped fixture");
        assert_eq!(occurrences.len(), 4, "one-literal split producers");
        assert_eq!(occurrences[0].owner, "reassembled");
        assert_eq!(occurrences[1].owner, "compound");
        assert_eq!(occurrences[2].owner, "direct_compound");
        assert_eq!(occurrences[3].owner, "direct_compound");
        assert_eq!(occurrences[2].mode, CitationFieldMode::ReportOnlyFalse);
        assert!(
            occurrences[0..2]
                .iter()
                .chain(&occurrences[3..4])
                .all(|occurrence| occurrence.mode == CitationFieldMode::PositiveCapable)
        );
    }

    #[test]
    fn citable_producer_complete_format_capture_remains_one_direct_sink() {
        let source = concat!(
            "fn admitted(citation_eligible: bool) -> String {\n",
            "    format!(\"{{\\\"citation_eligible\\\":{citation_eligible}}}\")\n",
            "}\n",
        );
        let occurrences = scan_citable_producer_source("crates/fs-new/src/lib.rs", source)
            .expect("valid Rust-shaped fixture");
        assert_eq!(
            occurrences.len(),
            1,
            "the value capture repeats vocabulary but emits no second key"
        );
        assert_eq!(occurrences[0].owner, "admitted");
        assert_eq!(occurrences[0].mode, CitationFieldMode::PositiveCapable);
    }

    #[test]
    fn citable_producer_fragments_do_not_join_across_functions() {
        let source = concat!(
            "fn prefix_only() { let _ = \"citation_\"; }\n",
            "const MODULE_SUFFIX: &str = \"eligible\";\n",
            "fn suffix_only() { let _ = \"eligible\"; }\n",
        );
        let occurrences = scan_citable_producer_source("crates/fs-new/src/lib.rs", source)
            .expect("valid Rust-shaped fixture");
        assert!(
            occurrences.is_empty(),
            "closed functions and module constants cannot assemble one runtime field: {occurrences:?}"
        );
    }

    #[test]
    fn citable_producer_guard_does_not_inventory_its_own_literals() {
        let source = include_str!("main.rs");
        let occurrences = scan_citable_producer_source("xtask/src/main.rs", source)
            .expect("the guard source is valid Rust");
        assert!(occurrences.is_empty(), "guard self-match: {occurrences:?}");
    }

    #[test]
    fn citable_producer_guard_metadata_exemption_never_hides_executable_code() {
        let source = concat!(
            "// const CITATION_FIELD_NAME: &str = \"spoof\";\n",
            "static COMMENT_HIDDEN: &str = \"{\\\"citation_eligible\\\":true}\";\n",
            "const CITATION_FIELD_NAME: &str = concat!(\"citation_\", \"eligible\");\n",
            "static HIDDEN: &str = \"{\\\"citation_eligible\\\":true}\";\n",
            "const CITABLE_PRODUCER_ALLOWLIST: &[()] = &[];\n",
            "static AFTER: [&str; 1] = [\"{\\\"citation_eligible\\\":true}\"];\n",
            "fn hidden(value: bool) -> String {\n",
            "    let prefix = \"citation_\";\n",
            "    let suffix = \"eligible\";\n",
            "    let key = format!(\"{prefix}{suffix}\");\n",
            "    format!(\"{{\\\"{key}\\\":{value}}}\")\n",
            "}\n",
            "struct RustStringLiteral;\n",
        );
        let occurrences = scan_citable_producer_source("xtask/src/main.rs", source)
            .expect("valid Rust-shaped guard fixture");
        assert_eq!(
            occurrences.len(),
            4,
            "module and executable guard-region producers"
        );
        assert_eq!(occurrences[0].owner, "<module>");
        assert_eq!(occurrences[1].owner, "<module>");
        assert_eq!(occurrences[2].owner, "<module>");
        assert_eq!(occurrences[3].owner, "hidden");
        assert!(
            occurrences
                .iter()
                .all(|occurrence| occurrence.mode == CitationFieldMode::PositiveCapable)
        );
    }

    fn manifest(name: &str, layer: &str, deps: &[&str]) -> Manifest {
        let mut toml = format!(
            "[package]\nname = \"{name}\"\n[package.metadata.frankensim]\nlayer = \"{layer}\"\n[dependencies]\n"
        );
        for d in deps {
            let _ = writeln!(toml, "{d} = {{ path = \"../{d}\" }}");
        }
        parse_manifest(Path::new(&format!("crates/{name}/Cargo.toml")), &toml)
            .expect("fixture parses")
    }

    #[test]
    fn parses_generated_manifest_shape() {
        let m = manifest("fs-exec", "L0", &["fs-qty", "asupersync"]);
        assert_eq!(m.name, "fs-exec");
        assert_eq!(m.layer, Layer::L0);
        assert_eq!(
            m.runtime_deps,
            vec!["fs-qty".to_string(), "asupersync".to_string()]
        );
    }

    #[test]
    fn manifest_parser_skips_multiline_feature_arrays() {
        let toml = concat!(
            "[package]\n",
            "name = \"fs-x\"\n",
            "[package.metadata.frankensim]\n",
            "layer = \"L1\"\n",
            "[dependencies]\n",
            "fs-qty = { path = \"../fs-qty\", optional = true }\n",
            "[features]\n",
            "frontier = [\n",
            "  \"dep:fs-qty\",\n",
            "]\n",
        );
        let parsed = parse_manifest(Path::new("crates/fs-x/Cargo.toml"), toml)
            .expect("multiline feature arrays are valid TOML");
        assert_eq!(parsed.runtime_deps, vec!["fs-qty"]);
    }

    #[test]
    fn missing_layer_declaration_is_an_error() {
        let toml = "[package]\nname = \"fs-x\"\n[dependencies]\n";
        let err = parse_manifest(Path::new("crates/fs-x/Cargo.toml"), toml).unwrap_err();
        assert!(
            err.contains("missing [package.metadata.frankensim] layer"),
            "got: {err}"
        );
    }

    #[test]
    fn layer_direction_allows_downward_and_util() {
        let ms = vec![
            manifest("fs-qty", "UTIL", &[]),
            manifest("fs-la", "L1", &["fs-qty", "fs-substrate"]),
            manifest("fs-substrate", "L0", &["fs-qty"]),
        ];
        assert!(check_layers(&ms).is_empty());
    }

    #[test]
    fn seeded_layer_violation_is_caught() {
        // L1 depending on L2 must fail: lower layers never know about higher ones.
        let ms = vec![
            manifest("fs-geom", "L2", &[]),
            manifest("fs-la", "L1", &["fs-geom"]),
        ];
        let v = check_layers(&ms);
        assert_eq!(v.len(), 1, "expected exactly one violation, got {v:?}");
        assert_eq!(v[0].crate_name, "fs-la");
        assert!(v[0].detail.contains("must not depend on fs-geom"));
    }

    #[test]
    fn ci_gate_self_test_injected_failure_trips() {
        // The CI property-gate meta-test (ci-self-test.yml, foundations
        // CI/CD bead): red ONLY when the workflow injects the failure, so a
        // deliberately failing test demonstrably blocks the gate. Inert in
        // every normal run.
        assert!(
            std::env::var("FS_CI_INJECT_FAILURE").is_err(),
            "FS_CI_INJECT_FAILURE is set: this red run is the proof that a \
             failing test blocks the CI gate"
        );
    }

    #[test]
    fn ascent_and_lumen_are_siblings() {
        // LUMEN (L5) must not depend on ASCENT (L4) even though 4 < 5.
        let ms = vec![
            manifest("fs-opt", "L4", &[]),
            manifest("fs-render", "L5", &["fs-opt"]),
        ];
        let v = check_layers(&ms);
        assert_eq!(v.len(), 1, "L5 -> L4 must be rejected: {v:?}");
        // And HELM (L6) may depend on both.
        let ms = vec![
            manifest("fs-opt", "L4", &[]),
            manifest("fs-render", "L5", &[]),
            manifest("fs-ir", "L6", &["fs-opt", "fs-render"]),
        ];
        assert!(check_layers(&ms).is_empty());
    }

    #[test]
    fn seeded_forbidden_external_dependency_is_caught() {
        let ms = vec![manifest("fs-la", "L1", &["ndarray"])];
        let v = check_deps(&ms);
        assert_eq!(v.len(), 1, "expected policy violation for ndarray: {v:?}");
        assert!(v[0].detail.contains("Franken-constellation"));
    }

    #[test]
    fn constellation_dependencies_are_permitted() {
        // Real member-crate names from the probed sibling workspaces.
        let ms = vec![manifest(
            "fs-exec",
            "L0",
            &[
                "asupersync",
                "fsqlite-core",
                "fnx-algorithms",
                "fnp-dtype",
                "ft-autograd",
                "fsci-cluster",
                "fp-columnar",
            ],
        )];
        assert!(check_deps(&ms).is_empty(), "{:?}", check_deps(&ms));
    }

    #[test]
    fn renamed_workspace_dependency_resolves_package_name_and_catches_spoof() {
        let valid_toml = "\
[package]\n\
name = \"fs-jet-column-live\"\n\
[package.metadata.frankensim]\n\
layer = \"L3\"\n\
[dependencies]\n\
random = { package = \"fs-rand\", path = \"../fs-rand\" }\n";
        let valid = parse_manifest(Path::new("crates/fs-jet-column-live/Cargo.toml"), valid_toml)
            .expect("parse valid renamed dep");
        assert_eq!(valid.runtime_deps, vec!["fs-rand".to_string()]);
        assert!(check_deps(&[valid, manifest("fs-rand", "L1", &[])]).is_empty());

        let torch_toml = "\
[package]\n\
name = \"fs-ad\"\n\
[package.metadata.frankensim]\n\
layer = \"L1\"\n\
[dependencies]\n\
ft-autograd = { path = \"../../../frankentorch/crates/ft-autograd\", package = \"frankentorch-autograd\", optional = true }\n";
        let torch = parse_manifest(Path::new("crates/fs-ad/Cargo.toml"), torch_toml)
            .expect("parse renamed frankentorch dep");
        assert_eq!(torch.runtime_deps, vec!["frankentorch-autograd".to_string()]);
        assert!(check_deps(&[torch]).is_empty());

        let spoof_toml = "\
[package]\n\
name = \"fs-spoof\"\n\
[package.metadata.frankensim]\n\
layer = \"L3\"\n\
[dependencies]\n\
fs-math = { package = \"ndarray\", version = \"0.16\" }\n";
        let spoof = parse_manifest(Path::new("crates/fs-spoof/Cargo.toml"), spoof_toml)
            .expect("parse spoof renamed dep");
        assert_eq!(spoof.runtime_deps, vec!["ndarray".to_string()]);
        assert_eq!(check_deps(&[spoof]).len(), 1);
    }

    #[test]
    fn prefix_matching_does_not_over_accept() {
        // Names merely RESEMBLING constellation prefixes must still be caught.
        for bad in ["ftui", "fparse", "fnxlib", "fsq", "asupersync2-evil"] {
            let ms = vec![manifest("fs-la", "L1", &[bad])];
            // ft-/fp-/fnx- require the hyphen; fsqlite requires the full stem;
            // asupersync2-evil starts_with("asupersync") — document that the
            // gate is prefix-trusting WITHIN our own manifests (review catches
            // deliberate evasion; the gate catches accidents).
            if bad == "asupersync2-evil" {
                continue; // known prefix-trust boundary, documented above
            }
            assert_eq!(check_deps(&ms).len(), 1, "should reject {bad}");
        }
    }

    #[test]
    fn unsafe_scanner_finds_tokens_and_respects_comments() {
        assert!(contains_unsafe_token(
            "fn f() { unsafe { core::hint::unreachable_unchecked() } }"
        ));
        assert!(contains_unsafe_token("unsafe fn g() {}"));
        // Prose about unsafe in comments must NOT trip the scanner.
        assert!(!contains_unsafe_token("// this crate denies unsafe code"));
        assert!(!contains_unsafe_token("/// `unsafe` is forbidden here"));
        // Identifiers merely containing the substring must not trip it.
        assert!(!contains_unsafe_token(
            "let unsafety = 1; let not_unsafe_thing = 2;"
        ));
        // String-literal DATA must not impersonate code tokens (the huq.25
        // smoke replay caught fs-evidence-runner tripping on all three).
        assert!(!contains_unsafe_token(
            "UnsafeArtifactPlacement = 6 => \"unsafe-artifact-placement\","
        ));
        assert!(!contains_unsafe_token(
            "Some(format!(\"unsafe{control}hint\"))"
        ));
        assert!(!contains_unsafe_token("let tag = r#\"unsafe { fake }\"#;"));
        // A real unsafe block NEXT TO a string stays caught.
        assert!(contains_unsafe_token(
            "let s = \"unsafe-tag\"; unsafe { ptr.read() }"
        ));
        // An unterminated quote errs toward matching, never missing.
        assert!(contains_unsafe_token("let broken = \"; unsafe { x() }"));
    }

    #[test]
    fn terminology_scanner_has_an_exact_policy_allowlist_and_mutation_coverage() {
        let word = legacy_branch_word();
        let title_case = format!("{}{}", word[..1].to_ascii_uppercase(), &word[1..]);
        let upper_case = word.to_ascii_uppercase();
        let mut clean = BTreeMap::from([
            (
                "AGENTS.md".to_string(),
                format!(
                    "## Git Branch: ONLY Use `main`, NEVER `{word}`\n- Never reference `{word}` in code or docs. If you see it, treat it as a bug.\n- If the remote also needs a legacy `{word}` ref, synchronize it from `main`\n"
                ),
            ),
            (
                "docs/domain.md".to_string(),
                "The main manifold uses one primary representative and a root seed.\n".to_string(),
            ),
        ]);
        assert!(
            scan_terminology_sources(&clean).is_empty(),
            "the exact controlling policy lines and unrelated domain vocabulary are allowed"
        );

        clean.insert(
            "crates/a/src/lib.rs".to_string(),
            format!("let {word} = representative;\n"),
        );
        clean.insert("docs/b.md".to_string(), format!("{title_case} seed.\n"));
        clean.insert("scripts/c.sh".to_string(), format!("role={upper_case}\n"));
        let violations = scan_terminology_sources(&clean);
        assert_eq!(violations.len(), 3, "each spelling class must trip once");
        assert_eq!(
            violations
                .iter()
                .map(|violation| violation.crate_name.as_str())
                .collect::<Vec<_>>(),
            vec!["crates/a/src/lib.rs", "docs/b.md", "scripts/c.sh"]
        );
        assert!(violations.iter().all(|violation| {
            violation.detail.contains("allowlist v2") && violation.detail.contains(":1:")
        }));

        let near_miss = BTreeMap::from([(
            "AGENTS.md".to_string(),
            format!("- Never reference `{word}` in generated docs.\n"),
        )]);
        assert_eq!(
            scan_terminology_sources(&near_miss).len(),
            1,
            "the AGENTS path does not broadly exempt non-policy occurrences"
        );

        let compounds = BTreeMap::from([(
            "crates/d/src/lib.rs".to_string(),
            format!(
                "/// sqlite_{word} rows, the {word} equation, DMA {word}s, and bus {word} roles.\n"
            ),
        )]);
        assert!(
            scan_terminology_sources(&compounds).is_empty(),
            "established compound technical terms are not branch references"
        );

        let compound_plus_bare = BTreeMap::from([(
            "crates/e/src/lib.rs".to_string(),
            format!("/// sqlite_{word} on the {word} branch.\n"),
        )]);
        assert_eq!(
            scan_terminology_sources(&compound_plus_bare).len(),
            1,
            "a bare branch reference still trips beside an allowed compound"
        );
    }

    #[test]
    fn terminology_path_scope_excludes_issue_storage_but_includes_source_and_docs() {
        assert!(!terminology_scans_path(".beads/issues.jsonl"));
        assert!(terminology_scans_path("AGENTS.md"));
        assert!(terminology_scans_path("crates/demo/src/lib.rs"));
        assert!(terminology_scans_path("scripts/ci/check.sh"));
        assert!(!terminology_scans_path("assets/plot.png"));
    }

    #[test]
    fn terminology_check_is_clean_on_the_real_workspace_tree() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("xtask lives below the workspace root");
        let violations = check_terminology(root);
        assert!(
            violations.is_empty(),
            "tracked source/docs must satisfy the sole-branch vocabulary policy: {violations:?}"
        );
    }

    #[test]
    fn unsafe_check_end_to_end_on_fixture_tree() {
        // Build a throwaway crate tree with a seeded violation and a
        // properly registered capsule; run the real filesystem check.
        let base = std::env::temp_dir().join(format!("fsim-unsafe-test-{}", std::process::id()));
        let mk = |rel: &str, content: &str| {
            let p = base.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, content).unwrap();
        };
        // Unregistered unsafe -> violation.
        mk(
            "crates/fs-bad/src/lib.rs",
            "pub fn f() { unsafe { std::hint::spin_loop() } }\n",
        );
        // Registered capsule under 300 lines with SAFETY.md -> clean.
        mk(
            "crates/fs-good/src/capsule.rs",
            "#[allow(unsafe_code)]\nmod inner { }\n",
        );
        mk(
            "crates/fs-good/src/SAFETY.md",
            "# SAFETY: fs-good/capsule\n",
        );
        mk(
            "unsafe-capsules.json",
            "{\n\"capsules\": [\n{\"crate\": \"fs-good\", \"module\": \"crates/fs-good/src/capsule.rs\", \"safety_md\": \"crates/fs-good/src/SAFETY.md\"}\n]\n}\n",
        );
        let v = check_unsafe(&base);
        assert_eq!(v.len(), 1, "exactly the seeded violation expected: {v:?}");
        assert!(v[0].detail.contains("fs-bad"), "{v:?}");
        // Oversized registered capsule -> violation.
        let big = format!("#[allow(unsafe_code)]\n{}", "// pad\n".repeat(300));
        mk("crates/fs-good/src/capsule.rs", &big);
        let v = check_unsafe(&base);
        assert!(
            v.iter().any(|x| x.detail.contains("lines")),
            "LOC cap must trip: {v:?}"
        );
    }

    #[test]
    fn powi_single_arg_distinguishes_float_from_builder_calls() {
        // Single-argument calls (candidate float powi) return the arg.
        assert_eq!(powi_single_arg("n)"), Some("n"));
        assert_eq!(
            powi_single_arg("i32::from(*k) - 1)"),
            Some("i32::from(*k) - 1")
        );
        assert_eq!(powi_single_arg("-3)"), Some("-3"));
        // Two-argument calls (typed builders) are skipped.
        assert_eq!(powi_single_arg("a, n)"), None);
        assert_eq!(powi_single_arg("base, exp)"), None);
        // Nested commas inside the single argument do not split it.
        assert_eq!(
            powi_single_arg("i32::try_from(k).unwrap_or(0))"),
            Some("i32::try_from(k).unwrap_or(0)")
        );
        // Unbalanced (multi-line) stays suspect — conservative Some.
        assert_eq!(
            powi_single_arg("2 * i32::try_from("),
            Some("2 * i32::try_from(")
        );
    }

    #[test]
    fn powi_check_end_to_end_on_fixture_tree() {
        let base = std::env::temp_dir().join(format!("fsim-powi-test-{}", std::process::id()));
        let mk = |rel: &str, content: &str| {
            let p = base.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, content).unwrap();
        };
        // Seeded violations: variable method exponent, whitespace before
        // the call delimiter, a test-only call, and explicit primitive UFCS.
        mk(
            "crates/fs-bad/src/lib.rs",
            "pub fn f(x: f64, n: i32) -> f64 { x.powi(n) + x.powi (n) }\n",
        );
        mk(
            "crates/fs-bad/tests/golden.rs",
            "pub fn oracle(x: f64, n: i32) -> f64 { f64::powi(x, n) }\n",
        );
        // Clean: small literals, det-ok (same and preceding line), builder
        // two-arg calls, and prose in comments.
        mk(
            "crates/fs-good/src/lib.rs",
            concat!(
                "pub fn a(x: f64) -> f64 { x.powi(2) + x.powi(-3) }\n",
                "pub fn b(x: f64, n: i32) -> f64 { x.powi(n) } // det-ok: test fixture\n",
                "// det-ok: annotated on preceding line\n",
                "pub fn c(x: f64, n: i32) -> f64 { x.powi(n) }\n",
                "// prose mentioning .powi( in a comment is not a call\n",
                "pub fn d(p: &mut B, a: u32, n: i8) { p.powi(a, n); }\n",
            ),
        );
        // The standalone WASM workspace is part of the deterministic claim.
        mk(
            "crates/fs-wasm/src/lib.rs",
            "pub fn w(x: f64, n: i32) -> f64 { x.powi(n) }\n",
        );
        let v = check_powi(&base);
        assert_eq!(v.len(), 3, "one violation per seeded file expected: {v:?}");
        assert!(v.iter().any(|x| x.detail.contains("tests/golden")), "{v:?}");
        assert!(v.iter().any(|x| x.detail.contains("fs-wasm")), "{v:?}");
        assert!(
            v.iter().all(|x| x.detail.contains("det-ok")),
            "fix hint expected: {v:?}"
        );
    }

    #[test]
    fn lock_identity_is_canonical_and_version_extraction_works() {
        let entries = vec![
            ConstellationEntry {
                remote: "https://example.invalid/x.git".to_string(),
                lib: "a".into(),
                dir: PathBuf::from("/x/a"),
                version: "1.0.0".into(),
                git_head: "abc".into(),
            },
            ConstellationEntry {
                remote: "https://example.invalid/x.git".to_string(),
                lib: "b".into(),
                dir: PathBuf::from("/elsewhere/b"),
                version: "2.0.0".into(),
                git_head: "def".into(),
            },
        ];
        // Identity excludes paths: same libs at different paths hash equal.
        let id = lock_identity(&entries);
        assert_eq!(id, "a=1.0.0@abc\nb=2.0.0@def\n");
        assert!(
            !id.contains("/x/"),
            "paths must not enter the lock identity"
        );
        assert_eq!(
            first_version_in("[workspace.package]\nversion = \"0.2.0\"\n"),
            Some("0.2.0".to_string())
        );
        assert_eq!(first_version_in("[package]\nname = \"x\"\n"), None);
    }

    #[test]
    fn bootstrap_value_flags_refuse_missing_empty_and_option_operands() {
        for flag in ["--dest", "--from"] {
            for operand in [
                None,
                Some(""),
                Some("--offline"),
                Some("--dest"),
                Some("--from"),
            ] {
                let mut args = vec![flag];
                args.extend(operand);
                let args: Vec<String> = args.into_iter().map(str::to_string).collect();
                let error = parse_bootstrap_options(Some(PathBuf::from("/default")), &args)
                    .expect_err("malformed value-taking flag must refuse");
                assert_eq!(error, format!("{flag} requires a non-empty value"));
            }
        }

        let valid: Vec<String> = ["--dest", "/constellation", "--from", "/mirror", "--offline"]
            .into_iter()
            .map(str::to_string)
            .collect();
        assert_eq!(
            parse_bootstrap_options(Some(PathBuf::from("/default")), &valid),
            Ok(BootstrapOptions {
                dest: Some(PathBuf::from("/constellation")),
                offline: true,
                from: Some("/mirror".to_string()),
            })
        );
    }

    #[test]
    fn unborn_bootstrap_requires_marker_or_exact_locked_origin() {
        let expected = "https://example.invalid/repo";
        assert!(may_resume_unborn_checkout(true, None, expected));
        assert!(may_resume_unborn_checkout(false, Some(expected), expected));
        assert!(!may_resume_unborn_checkout(false, None, expected));
        assert!(!may_resume_unborn_checkout(
            false,
            Some("https://example.invalid/other"),
            expected
        ));
    }

    #[test]
    fn constellation_lock_decode_is_bounded_and_utf8_only() {
        assert_eq!(
            decode_constellation_lock(b"canonical".to_vec()).expect("bounded UTF-8"),
            "canonical"
        );
        assert!(decode_constellation_lock(vec![b'x'; MAX_CONSTELLATION_LOCK_BYTES + 1]).is_err());
        assert!(decode_constellation_lock(vec![0xff]).is_err());
    }

    #[test]
    fn nested_directory_does_not_inherit_ancestor_repository_identity() {
        let base = std::env::temp_dir().join(format!(
            "xtask-bootstrap-root-identity-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let ancestor = base.join("ancestor");
        let target = ancestor.join("target");
        std::fs::create_dir_all(&target).expect("fixture directories");
        let init_ancestor = std::process::Command::new("git")
            .arg("-C")
            .arg(&ancestor)
            .args(["init", "--quiet"])
            .output()
            .expect("git init ancestor");
        assert!(init_ancestor.status.success());
        assert!(
            !is_repository_root(&target).expect("inspect empty child"),
            "an empty child must not inherit its ancestor's repository identity"
        );

        let init_target = std::process::Command::new("git")
            .arg("-C")
            .arg(&target)
            .args(["init", "--quiet"])
            .output()
            .expect("git init target");
        assert!(init_target.status.success());
        assert!(is_repository_root(&target).expect("inspect initialized target"));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    #[allow(clippy::too_many_lines)] // retained matrix covers every nested concealment mode
    fn pinned_cleanliness_forces_nested_submodule_visibility() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("wall clock is after the Unix epoch")
            .as_nanos();
        let base = std::env::temp_dir().join(format!(
            "xtask-submodule-cleanliness-{}-{unique}",
            std::process::id(),
        ));
        let nested_upstream = base.join("sqlite-upstream");
        let outer = base.join("frankensqlite");
        std::fs::create_dir_all(&nested_upstream).expect("create nested upstream");
        std::fs::create_dir_all(&outer).expect("create outer repository");
        for repository in [&nested_upstream, &outer] {
            git_run(repository, &["init", "--quiet", "-b", "main"])
                .expect("initialize fixture repository");
            git_run(
                repository,
                &[
                    "config",
                    "--local",
                    "user.email",
                    "submodule@frankensim.test",
                ],
            )
            .expect("configure fixture email");
            git_run(
                repository,
                &["config", "--local", "user.name", "submodule fixture"],
            )
            .expect("configure fixture name");
            git_run(
                repository,
                &["config", "--local", "commit.gpgsign", "false"],
            )
            .expect("disable fixture signing");
        }

        std::fs::write(
            nested_upstream.join("sqlite3.c"),
            "/* pinned sqlite fixture */\n",
        )
        .expect("write nested pin");
        git_run(&nested_upstream, &["add", "sqlite3.c"]).expect("stage nested pin");
        git_run(&nested_upstream, &["commit", "--quiet", "-m", "nested pin"])
            .expect("commit nested pin");

        std::fs::write(outer.join("lib.rs"), "pub fn outer() {}\n").expect("write outer fixture");
        git_run(&outer, &["add", "lib.rs"]).expect("stage outer fixture");
        git_run(&outer, &["commit", "--quiet", "-m", "outer base"]).expect("commit outer base");
        let nested_url = nested_upstream.to_str().expect("UTF-8 fixture path");
        git_run(
            &outer,
            &[
                "-c",
                "protocol.file.allow=always",
                "submodule",
                "add",
                "--quiet",
                nested_url,
                "legacy_sqlite_code/sqlite",
            ],
        )
        .expect("add nested submodule");
        git_run(
            &outer,
            &[
                "config",
                "-f",
                ".gitmodules",
                "submodule.legacy_sqlite_code/sqlite.ignore",
                "dirty",
            ],
        )
        .expect("install committed ignore=dirty policy");
        git_run(&outer, &["add", ".gitmodules", "legacy_sqlite_code/sqlite"])
            .expect("stage gitlink");
        git_run(&outer, &["commit", "--quiet", "-m", "pin nested sqlite"]).expect("commit gitlink");

        let row = LockRow {
            lib: "frankensqlite".to_string(),
            version: "fixture".to_string(),
            git_head: git_out(&outer, &["rev-parse", "HEAD"]).expect("outer head"),
            remote: nested_url.to_string(),
            path: outer.display().to_string(),
        };
        assert_eq!(repository_worktree_status(&outer), Ok(String::new()));
        verify_pinned_clean(&row, &outer).expect("clean initialized submodule verifies");
        assert_eq!(
            bootstrap_checkout(&row, &outer, "/unused", true),
            Ok(BootstrapOutcome::pinned(false)),
            "already-pinned offline bootstrap must verify the same clean nested state"
        );

        let nested_checkout = outer.join("legacy_sqlite_code/sqlite");
        std::fs::write(
            nested_checkout.join("sqlite3.c"),
            "/* concealed tracked nested dirt */\n",
        )
        .expect("write concealed nested dirt");
        assert_eq!(
            git_out(&outer, &["status", "--porcelain"]),
            Ok(String::new()),
            "ordinary status must demonstrate committed ignore=dirty concealment"
        );
        assert!(
            !repository_worktree_status(&outer)
                .expect("forced nested status")
                .is_empty()
        );
        let dirty = verify_pinned_clean(&row, &outer)
            .expect_err("tracked nested dirt must refuse despite ignore=dirty");
        assert!(dirty.contains("DIRTY"), "{dirty}");
        assert!(dirty.contains("legacy_sqlite_code/sqlite"), "{dirty}");
        std::fs::write(
            nested_checkout.join("sqlite3.c"),
            "/* pinned sqlite fixture */\n",
        )
        .expect("restore fixture bytes");
        assert_eq!(repository_worktree_status(&outer), Ok(String::new()));

        git_run(
            &nested_checkout,
            &["update-index", "--assume-unchanged", "sqlite3.c"],
        )
        .expect("install nested assume-unchanged flag");
        std::fs::write(
            nested_checkout.join("sqlite3.c"),
            "/* concealed assume-unchanged dirt */\n",
        )
        .expect("write concealed assume-unchanged dirt");
        assert_eq!(
            git_out(&nested_checkout, &["status", "--porcelain"]),
            Ok(String::new()),
            "ordinary nested status must demonstrate index-flag concealment"
        );
        let hidden_index =
            repository_worktree_status(&outer).expect("recursive hidden-index inspection");
        assert!(hidden_index.contains("legacy_sqlite_code/sqlite"));
        assert!(hidden_index.contains("index flag hides worktree state"));
        verify_pinned_clean(&row, &outer).expect_err("nested assume-unchanged dirt must refuse");
        git_run(
            &nested_checkout,
            &["update-index", "--no-assume-unchanged", "sqlite3.c"],
        )
        .expect("clear nested assume-unchanged flag");
        std::fs::write(
            nested_checkout.join("sqlite3.c"),
            "/* pinned sqlite fixture */\n",
        )
        .expect("restore fixture after hidden-index case");
        assert_eq!(repository_worktree_status(&outer), Ok(String::new()));

        std::fs::write(
            nested_upstream.join("sqlite3.c"),
            "/* drifted sqlite fixture */\n",
        )
        .expect("write nested drift");
        git_run(&nested_upstream, &["add", "sqlite3.c"]).expect("stage nested drift");
        git_run(
            &nested_upstream,
            &["commit", "--quiet", "-m", "nested drift"],
        )
        .expect("commit nested drift");
        let drift_head =
            git_out(&nested_upstream, &["rev-parse", "HEAD"]).expect("nested drift head");
        git_run(
            &outer,
            &[
                "config",
                "--local",
                "submodule.legacy_sqlite_code/sqlite.ignore",
                "all",
            ],
        )
        .expect("install repository-local ignore=all policy");
        git_run(
            &nested_checkout,
            &["fetch", "--quiet", "origin", drift_head.as_str()],
        )
        .expect("fetch nested drift");
        git_run(
            &nested_checkout,
            &["checkout", "--quiet", "--detach", drift_head.as_str()],
        )
        .expect("checkout nested drift");
        assert_eq!(
            git_out(&outer, &["status", "--porcelain"]),
            Ok(String::new()),
            "ordinary status must demonstrate repository-local ignore=all concealment"
        );
        assert!(
            !repository_worktree_status(&outer)
                .expect("forced nested HEAD status")
                .is_empty()
        );
        let drift = bootstrap_checkout(&row, &outer, "/unused", true)
            .expect_err("nested HEAD drift must refuse despite ignore=all");
        assert!(drift.contains("DIRTY"), "{drift}");

        let local_exclude = PathBuf::from(
            git_out(
                &nested_checkout,
                &["rev-parse", "--git-path", "info/exclude"],
            )
            .expect("resolve nested local exclude"),
        );
        let local_exclude = if local_exclude.is_absolute() {
            local_exclude
        } else {
            nested_checkout.join(local_exclude)
        };
        std::fs::write(&local_exclude, "hidden-local.c\n").expect("install nested local exclusion");
        std::fs::write(
            nested_checkout.join("hidden-local.c"),
            "/* locally excluded nested source */\n",
        )
        .expect("write locally excluded nested source");
        assert_eq!(
            git_out(&nested_checkout, &["status", "--porcelain"]),
            Ok(String::new()),
            "ordinary nested status must demonstrate local-exclude concealment"
        );
        let hidden_untracked =
            repository_worktree_status(&outer).expect("recursive hidden-untracked inspection");
        assert!(hidden_untracked.contains("legacy_sqlite_code/sqlite"));
        assert!(hidden_untracked.contains("hidden-local.c"));
    }

    #[test]
    fn bootstrap_provenance_distinguishes_canonical_remote_from_selected_mirror() {
        let row = LockRow {
            lib: "fixture".to_string(),
            version: "1.0.0".to_string(),
            git_head: "a".repeat(40),
            remote: "https://canonical.invalid/fixture.git".to_string(),
            path: "/constellation/fixture".to_string(),
        };
        let receipt = bootstrap_provenance::render_bootstrap_provenance_row(
            &bootstrap_provenance_row(&row, "/airgap/mirror/fixture", true, "cloned"),
        );
        assert!(receipt.contains("\"remote\": \"https://canonical.invalid/fixture.git\""));
        assert!(receipt.contains("\"selected_transport\": \"/airgap/mirror/fixture\""));
        assert!(receipt.contains("\"transport_used\": true"));
        assert_ne!(row.remote, "/airgap/mirror/fixture");
    }

    #[test]
    fn bootstrap_outcomes_match_standalone_state_and_transport_semantics() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("wall clock is after the Unix epoch")
            .as_nanos();
        let base = std::env::temp_dir().join(format!(
            "xtask-bootstrap-outcome-{}-{unique}",
            std::process::id(),
        ));
        let upstream = base.join("upstream");
        std::fs::create_dir_all(&upstream).expect("create isolated upstream");
        git_run(&upstream, &["init", "--quiet"]).expect("initialize upstream");
        git_run(
            &upstream,
            &[
                "config",
                "--local",
                "user.email",
                "bootstrap@frankensim.test",
            ],
        )
        .expect("configure upstream email");
        git_run(
            &upstream,
            &["config", "--local", "user.name", "bootstrap parity"],
        )
        .expect("configure upstream name");
        git_run(&upstream, &["config", "--local", "commit.gpgsign", "false"])
            .expect("disable fixture signing");
        std::fs::write(upstream.join("fixture.rs"), "pub fn pinned() {}\n")
            .expect("write pinned fixture");
        git_run(&upstream, &["add", "fixture.rs"]).expect("stage pinned fixture");
        git_run(&upstream, &["commit", "--quiet", "-m", "pinned"]).expect("commit pinned fixture");
        let pinned_head = git_out(&upstream, &["rev-parse", "HEAD"]).expect("read fixture head");
        let selected = format!("file://{}", upstream.display());
        let row = LockRow {
            lib: "fixture".to_string(),
            version: "1.0.0".to_string(),
            git_head: pinned_head,
            remote: selected.clone(),
            path: "/constellation/fixture".to_string(),
        };

        let marked_target = base.join("marked-at-pin");
        std::fs::create_dir_all(&marked_target).expect("create marked destination");
        git_run(&marked_target, &["init", "--quiet"]).expect("initialize marked destination");
        git_run(
            &marked_target,
            &["remote", "add", "origin", selected.as_str()],
        )
        .expect("configure marked origin");
        git_run(
            &marked_target,
            &[
                "fetch",
                "--quiet",
                "--depth",
                "1",
                "origin",
                row.git_head.as_str(),
            ],
        )
        .expect("fetch marked pin");
        git_run(
            &marked_target,
            &["checkout", "--quiet", "--detach", row.git_head.as_str()],
        )
        .expect("checkout marked pin");
        git_run(
            &marked_target,
            &["config", "--local", BOOTSTRAP_INCOMPLETE_KEY, "true"],
        )
        .expect("mark interrupted checkout");
        let marked_at_pin = bootstrap_checkout(
            &row,
            &marked_target,
            "/unreachable-transport-must-not-be-used",
            false,
        )
        .expect("already-pinned marked checkout resumes without transport");
        assert_eq!(marked_at_pin.state, "resumed");
        assert!(!marked_at_pin.transport_used);
        assert!(
            git_out(
                &marked_target,
                &["config", "--local", "--get", BOOTSTRAP_INCOMPLETE_KEY],
            )
            .is_err(),
            "successful pinned replay clears the incomplete marker",
        );
        assert_eq!(
            bootstrap_provenance::render_bootstrap_provenance_row(&bootstrap_provenance_row(
                &row,
                "/unreachable-transport-must-not-be-used",
                marked_at_pin.transport_used,
                marked_at_pin.state,
            )),
            format!(
                "{{\"lib\": \"fixture\", \"git_head\": \"{}\", \"remote\": \"{}\", \"selected_transport\": \"/unreachable-transport-must-not-be-used\", \"transport_used\": false, \"state\": \"resumed\"}}",
                row.git_head, row.remote,
            ),
            "clearing an already-pinned marker must not claim network or mirror use",
        );

        let empty_target = base.join("pre-existing-empty");
        std::fs::create_dir_all(&empty_target).expect("create empty destination");
        let initialized_empty = bootstrap_checkout(&row, &empty_target, &selected, false)
            .expect("pre-existing empty destination materializes at the pin");
        assert_eq!(initialized_empty.state, "cloned");
        assert!(initialized_empty.transport_used);
        assert_eq!(
            git_out(
                &empty_target,
                &["config", "--local", "--get", "core.autocrlf"],
            )
            .expect("initialized repository pins checkout byte policy"),
            "false",
        );
        assert_eq!(
            bootstrap_provenance::render_bootstrap_provenance_row(&bootstrap_provenance_row(
                &row,
                &selected,
                initialized_empty.transport_used,
                initialized_empty.state,
            )),
            format!(
                "{{\"lib\": \"fixture\", \"git_head\": \"{}\", \"remote\": \"{}\", \"selected_transport\": \"{}\", \"transport_used\": true, \"state\": \"cloned\"}}",
                row.git_head, row.remote, selected,
            ),
            "a pre-existing empty directory initialized by this invocation is a clone, not a resume",
        );
    }

    #[test]
    fn bootstrap_pinned_tree_observation_requires_exact_head_and_clean_status() {
        let row = LockRow {
            lib: "fixture".to_string(),
            version: "1.0.0".to_string(),
            git_head: "locked-head".to_string(),
            remote: "unused".to_string(),
            path: "/constellation/fixture".to_string(),
        };
        let target = Path::new("/constellation/fixture");

        assert!(check_pinned_clean_observation(&row, target, "locked-head", "").is_ok());

        let drift = check_pinned_clean_observation(&row, target, "other-head", "")
            .expect_err("head drift must refuse");
        assert!(drift.contains("lock pins locked-head"), "{drift}");

        let dirty = check_pinned_clean_observation(&row, target, "locked-head", " M lib.rs")
            .expect_err("checkout-time dirt must refuse");
        assert!(dirty.contains("DIRTY"), "{dirty}");
    }

    #[test]
    fn pinned_tree_acceptance_rechecks_status_after_the_first_clean_observation() {
        let row = LockRow {
            lib: "fixture".to_string(),
            version: "1.0.0".to_string(),
            git_head: "locked-head".to_string(),
            remote: "unused".to_string(),
            path: "/constellation/fixture".to_string(),
        };
        let target = Path::new("/constellation/fixture");
        let clean = RepositoryObservation {
            head: row.git_head.clone(),
            status: String::new(),
        };
        let dirty = RepositoryObservation {
            head: row.git_head.clone(),
            status: " M src/lib.rs".to_string(),
        };
        let mut stable_observations = [clean.clone(), clean.clone()].into_iter();
        verify_pinned_clean_with(&row, target, || {
            Ok(stable_observations
                .next()
                .expect("verifier must take exactly two observations"))
        })
        .expect("two identical clean pinned observations must pass");
        assert!(stable_observations.next().is_none());

        let mut observations = [clean, dirty].into_iter();
        let error = verify_pinned_clean_with(&row, target, || {
            Ok(observations
                .next()
                .expect("verifier must take exactly two observations"))
        })
        .expect_err("dirt appearing after the first observation must refuse provenance");
        assert!(error.contains("DIRTY"), "{error}");
        assert!(
            observations.next().is_none(),
            "confirmation observation must be consumed before acceptance"
        );

        let moved = coherent_repository_observation(
            target,
            "locked-head",
            String::new(),
            "other-head".to_string(),
        )
        .expect_err("HEAD movement inside one status observation must refuse");
        assert!(
            moved.contains("worktree state was being observed"),
            "{moved}"
        );
    }

    #[test]
    fn constellation_lock_identity_is_ordered_complete_and_duplicate_safe() {
        let first = LockRow {
            lib: "zeta".to_string(),
            version: "2.0.0".to_string(),
            git_head: "2222".to_string(),
            remote: "unused-zeta".to_string(),
            path: "/constellation/zeta".to_string(),
        };
        let second = LockRow {
            lib: "alpha".to_string(),
            version: "1.0.0".to_string(),
            git_head: "1111".to_string(),
            remote: "unused-alpha".to_string(),
            path: "/constellation/alpha".to_string(),
        };
        let identity = lock_rows_identity(&[first, second]).expect("unique rows are canonical");
        assert_eq!(identity, "alpha=1.0.0@1111\nzeta=2.0.0@2222\n");

        let duplicate = [
            LockRow {
                lib: "same".to_string(),
                version: "1".to_string(),
                git_head: "a".to_string(),
                remote: "one".to_string(),
                path: "/constellation/same-a".to_string(),
            },
            LockRow {
                lib: "same".to_string(),
                version: "2".to_string(),
                git_head: "b".to_string(),
                remote: "two".to_string(),
                path: "/constellation/same-b".to_string(),
            },
        ];
        assert!(lock_rows_identity(&duplicate).is_err());
    }

    #[test]
    fn cargo_lock_requires_one_asupersync_package_matching_the_pin() {
        let path = "[[package]]\nname = \"asupersync\"\nversion = \"0.6.2\"\n";
        let registry =
            format!("{path}source = \"registry+https://github.com/rust-lang/crates.io-index\"\n");
        let other = "[[package]]\nname = \"fs-exec\"\nversion = \"0.0.1\"\ndependencies = [\n \"asupersync\",\n]\n";
        let unused = "[[patch.unused]]\nname = \"asupersync\"\nversion = \"0.5.0\"\n";
        assert!(verify_runtime_identity(&format!("{other}{path}{unused}"), "0.6.2").is_ok());
        assert!(
            verify_runtime_identity(&format!("{other}{unused}"), "0.6.2")
                .unwrap_err()
                .contains("found 0")
        );
        for second in [registry.clone(), registry.replace("0.6.2", "0.4.11")] {
            assert!(
                verify_runtime_identity(&format!("{path}{second}"), "0.6.2")
                    .unwrap_err()
                    .contains("found 2")
            );
        }
        assert!(
            verify_runtime_identity(path, "0.7.0")
                .unwrap_err()
                .contains("constellation.lock pins 0.7.0")
        );
    }

    /// Verify that the tracked `constellation.lock` `asupersync` entry matches
    /// the single `asupersync` package resolved in `Cargo.lock` in both version
    /// and revision (NFp4-01 / FD-ASUP-01).
    ///
    /// Revision resolution policy:
    /// - When `Cargo.lock` carries a `git+...#<sha>` source for `asupersync`,
    ///   compare `<sha>` directly against `constellation.lock`'s `git_head`.
    /// - When `Cargo.lock` resolves `asupersync` by path (`../asupersync`, no
    ///   `source` field in `Cargo.lock`), verify that `../asupersync/Cargo.toml`
    ///   declares the same version and, whenever `../asupersync/.git` is
    ///   present, that the release tag `v<version>` peels to `git_head` and
    ///   `git show <git_head>:Cargo.toml` declares `<version>`. (Comparing the
    ///   tagged release commit rather than live `HEAD` keeps the test valid as
    ///   sibling development advances on `../asupersync` `main`.)
    #[test]
    fn constellation_asupersync_matches_cargo_lock() {
        let tracked_constellation = include_str!("../../constellation.lock");
        let tracked_cargo_lock = include_str!("../../Cargo.lock");

        let (recorded_hash, rows) =
            parse_lock_rows(tracked_constellation).expect("tracked constellation.lock is valid");
        let computed_hash = format!(
            "{:016x}",
            fnv1a64(
                lock_rows_identity(&rows)
                    .expect("tracked constellation.lock rows are unique")
                    .as_bytes()
            )
        );
        assert_eq!(recorded_hash, computed_hash);

        let asup_row = rows
            .iter()
            .find(|row| row.lib == "asupersync")
            .expect("constellation.lock must contain an asupersync row");
        assert_eq!(
            asup_row.git_head.len(),
            40,
            "asupersync git_head must be a 40-hex commit SHA, got {}",
            asup_row.git_head
        );
        assert!(
            asup_row
                .git_head
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
            "asupersync git_head must be lowercase hex, got {}",
            asup_row.git_head
        );

        // 1. Version match: Cargo.lock resolves exactly one asupersync matching constellation.lock.
        assert_eq!(
            verify_runtime_identity(tracked_cargo_lock, &asup_row.version),
            Ok(()),
            "Cargo.lock asupersync must match constellation.lock"
        );

        // 2. Revision match: inspect optional Cargo.lock `source` and sibling `../asupersync`.
        let statements = toml_statements(tracked_cargo_lock).expect("parse tracked Cargo.lock");
        let mut asup_sources: Vec<Option<String>> = Vec::new();
        for table in statements
            .chunk_by(|_, next| matches!(next, CasualManifestStatement::Assignment { .. }))
        {
            let Some((
                CasualManifestStatement::Table {
                    path, array: true, ..
                },
                fields,
            )) = table.split_first()
            else {
                continue;
            };
            if !casual_manifest_key_is(path, &["package"]) {
                continue;
            }
            let get_str = |key_name: &str| {
                fields.iter().find_map(|field| match field {
                    CasualManifestStatement::Assignment { key, value, .. }
                        if casual_manifest_key_is(key, &[key_name]) =>
                    {
                        casual_manifest_string(value).ok()
                    }
                    _ => None,
                })
            };
            if get_str("name").as_deref() == Some("asupersync") {
                asup_sources.push(get_str("source"));
            }
        }
        assert_eq!(
            asup_sources.len(),
            1,
            "expected exactly one asupersync package in Cargo.lock"
        );
        if let Some(src) = &asup_sources[0] {
            if let Some(rev) = src
                .strip_prefix("git+")
                .and_then(|rest| rest.rsplit_once('#'))
                .map(|(_, r)| r)
            {
                assert_eq!(
                    rev, asup_row.git_head,
                    "Cargo.lock git revision must match constellation.lock git_head"
                );
            }
        } else {
            let ws_root = Path::new(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .expect("xtask sits directly under workspace root");
            let asup_dir = ws_root
                .parent()
                .expect("workspace sits beside sibling directories")
                .join("asupersync");
            let sibling_manifest = std::fs::read_to_string(asup_dir.join("Cargo.toml"))
                .expect("sibling ../asupersync/Cargo.toml must be readable");
            assert_eq!(
                first_version_in(&sibling_manifest).as_deref(),
                Some(asup_row.version.as_str()),
                "sibling ../asupersync/Cargo.toml version must match constellation.lock"
            );
            if asup_dir.join(".git").exists() {
                let tag_spec = format!("v{}^{{commit}}", asup_row.version);
                let tag_commit = git_out(&asup_dir, &["rev-parse", &tag_spec])
                    .expect("release tag v<version> must resolve in ../asupersync");
                assert_eq!(
                    tag_commit, asup_row.git_head,
                    "tag {tag_spec} in ../asupersync must point to constellation.lock git_head"
                );
                let pinned_spec = format!("{}:Cargo.toml", asup_row.git_head);
                let pinned_manifest = git_out(&asup_dir, &["show", &pinned_spec])
                    .expect("Cargo.toml at constellation.lock git_head must be readable");
                assert_eq!(
                    first_version_in(&pinned_manifest).as_deref(),
                    Some(asup_row.version.as_str()),
                    "Cargo.toml at constellation.lock git_head must declare {}",
                    asup_row.version
                );
            }
        }

        // 3. Negative control: historical pre-change mismatch (0.5.0 pin vs 0.6.2 lock) fails.
        let pre_change_lock = "[[package]]\nname = \"asupersync\"\nversion = \"0.6.2\"\n";
        let err = verify_runtime_identity(pre_change_lock, "0.5.0")
            .expect_err("0.5.0 constellation pin against 0.6.2 Cargo.lock must disagree");
        assert!(
            err.contains("0.6.2") && err.contains("0.5.0"),
            "disagreement error must name both versions, got: {err}"
        );
    }

    #[test]
    fn tracked_constellation_lock_is_self_consistent_and_schema_bound() {
        let tracked = include_str!("../../constellation.lock");
        assert_eq!(CONSTELLATION_LOCK_IDENTITY_VERSION, 1);
        assert_eq!(CONSTELLATION_LOCK_WRITER_IDENTITY_VERSION, 3);
        assert_ne!(
            CONSTELLATION_LOCK_IDENTITY_DOMAIN,
            CONSTELLATION_LOCK_WRITER_IDENTITY_DOMAIN
        );
        assert!(!tracked.contains(CONSTELLATION_LOCK_WRITER_IDENTITY_DOMAIN));
        let (recorded, mut rows) = parse_lock_rows(tracked).expect("tracked lock is canonical");
        let identity = lock_rows_identity(&rows).expect("tracked rows are unique");
        assert_eq!(recorded, format!("{:016x}", fnv1a64(identity.as_bytes())));

        rows[0].git_head = "0".repeat(rows[0].git_head.len());
        let changed = lock_rows_identity(&rows).expect("mutated rows remain structurally valid");
        assert_ne!(recorded, format!("{:016x}", fnv1a64(changed.as_bytes())));

        let wrong_schema = tracked.replacen(
            "frankensim-constellation-lock-v2",
            "frankensim-constellation-lock-v3",
            1,
        );
        assert!(parse_lock_rows(&wrong_schema).is_err());
        let wrong_identity_domain = tracked.replacen(
            CONSTELLATION_LOCK_IDENTITY_DOMAIN,
            "org.frankensim.xtask.constellation-lock.v0",
            1,
        );
        assert!(parse_lock_rows(&wrong_identity_domain).is_err());
        let wrong_identity_version = tracked.replacen(
            &format!("\"identity_version\": {CONSTELLATION_LOCK_IDENTITY_VERSION}"),
            "\"identity_version\": 0",
            1,
        );
        assert!(parse_lock_rows(&wrong_identity_version).is_err());
        assert!(parse_lock_rows(&format!("{tracked}trailing-junk\n")).is_err());

        let escaped = render_lockfile(
            &[ConstellationEntry {
                lib: "fixture".to_string(),
                dir: PathBuf::from("/tmp/quoted\"path"),
                version: "1.0".to_string(),
                git_head: "a".repeat(40),
                remote: "https://example.invalid/quoted\"remote".to_string(),
            }],
            0,
        );
        assert!(escaped.contains("quoted\\\"path"));
        assert!(escaped.contains("quoted\\\"remote"));
    }

    #[test]
    fn constellation_lock_identity_metadata_matrix_refuses_before_pin_access() {
        let tracked = include_str!("../../constellation.lock");
        let domain_line =
            format!("  \"identity_domain\": \"{CONSTELLATION_LOCK_IDENTITY_DOMAIN}\",\n");
        let version_line =
            format!("  \"identity_version\": {CONSTELLATION_LOCK_IDENTITY_VERSION},\n");
        let malformed = [
            tracked.replacen(&domain_line, "", 1),
            tracked.replacen(&domain_line, &format!("{domain_line}{domain_line}"), 1),
            tracked.replacen(
                &format!("\"identity_domain\": \"{CONSTELLATION_LOCK_IDENTITY_DOMAIN}\""),
                "\"identity_domain\": 1",
                1,
            ),
            tracked.replacen(&version_line, "", 1),
            tracked.replacen(&version_line, &format!("{version_line}{version_line}"), 1),
            tracked.replacen(
                &format!("\"identity_version\": {CONSTELLATION_LOCK_IDENTITY_VERSION}"),
                "\"identity_version\": true",
                1,
            ),
            tracked.replacen(
                &version_line,
                &format!("{version_line}  \"identity_epoch\": 1,\n"),
                1,
            ),
        ];
        for document in malformed {
            assert!(
                parse_lock_rows(&document).is_err(),
                "identity metadata defect reached a lock row: {document}"
            );
        }
    }

    #[test]
    fn constellation_lock_json_round_trips_escaped_fields_and_refuses_malformed_documents() {
        let tracked = include_str!("../../constellation.lock");
        let (recorded, mut rows) = parse_lock_rows(tracked).expect("tracked lock is canonical");
        rows[0].remote = "https://example.invalid/quoted\"\\remote/é".to_string();
        rows[0].path = "/constellation/quoted\"\\path/é".to_string();
        let rendered = render_lock_rows(&rows, &recorded);
        assert!(rendered.contains("quoted\\\"\\\\remote/é"));
        let (reparsed_hash, reparsed_rows) =
            parse_lock_rows(&rendered).expect("escaped canonical lock must parse");
        assert_eq!(reparsed_hash, recorded);
        assert_eq!(reparsed_rows, rows);

        let malformed = [
            format!("{tracked}trailing-junk\n"),
            tracked.trim_end().to_string(),
            tracked.replacen("\"schema\":", "\"extra\": 0, \"schema\":", 1),
            tracked.replacen(
                "  \"libraries\": [\n",
                "  \"libraries\": [\n    \"junk\",\n",
                1,
            ),
            tracked.replacen(
                "\"lib\": \"asupersync\",",
                "\"lib\": \"asupersync\", \"lib\": \"asupersync\",",
                1,
            ),
            tracked.replacen("\"remote\": \"https", "\"remote\": \"bad\\qhttps", 1),
            tracked.replacen("\"remote\": \"https", "\"remote\": \"\\ud800https", 1),
            tracked.replacen("\n  ]", ",\n  ]", 1),
            tracked.replacen(
                "\"lib\": \"asupersync\", \"version\":",
                "\"version\": \"0.3.5\", \"lib\": \"asupersync\", \"version\":",
                1,
            ),
            tracked.replacen("https://", "https\\u003a//", 1),
        ];
        for document in malformed {
            assert!(
                parse_lock_rows(&document).is_err(),
                "malformed or non-canonical lock unexpectedly parsed: {document}"
            );
        }
    }

    #[test]
    fn tool_crates_are_never_dependable() {
        let ms = vec![
            manifest("xtask", "TOOL", &[]),
            manifest("fs-la", "L1", &["xtask"]),
        ];
        assert_eq!(check_layers(&ms).len(), 1);
    }

    /// A manifest whose crate dir is a real temp directory holding the
    /// given CONTRACT.md text (or none), for exercising the contract lint
    /// against complete/incomplete fixtures (bead huq.5 acceptance).
    fn contract_fixture(name: &str, layer: &str, contract: Option<&str>) -> Manifest {
        let dir = std::env::temp_dir().join(format!(
            "fs-xtask-contract-fixture-{}-{name}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("fixture dir");
        match contract {
            Some(text) => std::fs::write(dir.join("CONTRACT.md"), text).expect("fixture write"),
            None => {
                let _ = std::fs::remove_file(dir.join("CONTRACT.md"));
            }
        }
        let mut m = manifest(name, layer, &[]);
        m.dir = dir;
        m
    }

    #[test]
    fn contracts_lint_accepts_complete_and_names_every_gap() {
        let complete: String = CONTRACT_SECTIONS
            .iter()
            .map(|s| format!("{s}\n\nbody\n\n"))
            .collect();
        let ok = contract_fixture("fs-ctest-ok", "L0", Some(&complete));
        assert!(
            check_contracts(&[ok]).is_empty(),
            "a complete CONTRACT.md must lint clean"
        );

        let missing_file = contract_fixture("fs-ctest-none", "L0", None);
        let v = check_contracts(&[missing_file]);
        assert_eq!(v.len(), 1);
        assert!(v[0].detail.contains("missing CONTRACT.md"));

        for dropped in CONTRACT_SECTIONS {
            let partial: String = CONTRACT_SECTIONS
                .iter()
                .filter(|s| *s != dropped)
                .map(|s| format!("{s}\n\nbody\n\n"))
                .collect();
            let m = contract_fixture("fs-ctest-partial", "L0", Some(&partial));
            let v = check_contracts(&[m]);
            assert_eq!(
                v.len(),
                1,
                "dropping exactly {dropped:?} must produce exactly one violation"
            );
            assert!(
                v[0].detail.contains(dropped),
                "the violation must name the missing section {dropped:?}"
            );
        }
    }

    #[test]
    fn contracts_lint_exempts_tool_crates_only() {
        let tool = contract_fixture("fs-ctest-tool", "TOOL", None);
        assert!(
            check_contracts(&[tool]).is_empty(),
            "TOOL crates are exempt from the contract lint"
        );
        let util = contract_fixture("fs-ctest-util", "UTIL", None);
        assert_eq!(
            check_contracts(&[util]).len(),
            1,
            "UTIL crates are NOT exempt"
        );
    }
}
