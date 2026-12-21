//! Vendored reproducible constellation release source bundle builder and
//! offline verifier (bead `frankensim-extreal-program-f85xj.13.3`).
//!
//! Produces a self-contained, relocation-invariant, bit-deterministic source
//! bundle (directory and optional POSIX ustar `.tar` archive) spanning
//! FrankenSim at an explicitly bound Git commit OID plus all pinned sibling
//! repositories from that commit's `constellation.lock`:
//! - Reads every file strictly from committed Git tree objects
//!   (`git ls-tree -r -z --full-tree <oid>` + `git cat-file --batch`),
//!   NEVER from ambient working-tree dirt and NEVER from ambient sibling
//!   `HEAD` when a pin is bound in `constellation.lock`.
//! - Refuses absolute paths, `..`, backslashes, control characters, NUL
//!   bytes, submodules (`160000`), symlinks escaping their repository root,
//!   missing commit objects (no network fallback), and file/byte/count cap
//!   overflows.
//! - Emits canonical `bundle-manifest.json` with zero timestamps, zero host
//!   paths, zero UIDs/GIDs, per-file BLAKE3 hashes, per-repo `source_root`
//!   digests, combined `bundle_source_root`, toolchain pin, and an explicit
//!   `no_claim` disclosure.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufRead as _, BufReader, Read as _, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};

use super::constellation_cleanliness::sanitized_git_command;
use super::depgraph::{JsonParser, JsonValue};

pub(crate) const BUNDLE_MANIFEST_FILE: &str = "bundle-manifest.json";
const BUNDLE_SCHEMA: &str = "frankensim-constellation-bundle-v1";
const BUNDLE_ROOT_DOMAIN: &str = "org.frankensim.xtask.constellation-bundle.v1";
const REPO_ROOT_DOMAIN: &str = "org.frankensim.xtask.constellation-bundle-repo.v1";
const DEFAULT_MAX_FILE_BYTES: u64 = 64 * 1024 * 1024;
const DEFAULT_MAX_TOTAL_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const DEFAULT_MAX_FILES: usize = 200_000;
const DEFAULT_MAX_LOG_BYTES: usize = 256 * 1024;
const EXCLUDED_PREFIXES: &[&str] = &[".beads/"];
const NO_CLAIM: &str = "Source bundle binds exact committed source bytes for FrankenSim and its pinned constellation siblings with zero working-tree dirt and zero network fallback; archive creation alone does not prove sibling build or test compatibility beyond explicitly executed offline verification receipts.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BundleProfile {
    /// All tracked FrankenSim files (excluding `.beads/`) plus every
    /// Cargo-buildable workspace source file of each pinned sibling
    /// (`Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`, `build.rs`,
    /// `LICENSE*`, `README*`, `src/`, `crates/`, and every directory declared
    /// in the sibling's pinned `[workspace] members`).
    BuildCone,
    /// Every tracked file (excluding `.beads/`) in FrankenSim and all pinned
    /// siblings, bounded by the declared file/byte caps.
    FullTrees,
}

impl BundleProfile {
    fn as_str(self) -> &'static str {
        match self {
            Self::BuildCone => "build-cone",
            Self::FullTrees => "full-trees",
        }
    }

    fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "build-cone" => Ok(Self::BuildCone),
            "full-trees" => Ok(Self::FullTrees),
            other => Err(format!(
                "unknown --profile {other:?}; expected `build-cone` or `full-trees`"
            )),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct BundleOptions {
    pub(crate) out_dir: PathBuf,
    pub(crate) archive_path: Option<PathBuf>,
    pub(crate) rev: String,
    pub(crate) profile: BundleProfile,
    pub(crate) siblings_root: Option<PathBuf>,
    pub(crate) max_file_bytes: u64,
    pub(crate) max_total_bytes: u64,
    pub(crate) max_files: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct VerifyOptions {
    pub(crate) input: PathBuf,
    pub(crate) extract_to: Option<PathBuf>,
    pub(crate) expected_root: Option<String>,
    pub(crate) check_toolchain: bool,
    pub(crate) offline_check_crate: Option<String>,
    pub(crate) max_file_bytes: u64,
    pub(crate) max_total_bytes: u64,
    pub(crate) max_files: usize,
    pub(crate) max_log_bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct TreeEntry {
    path: String,
    git_mode: String,
    oid: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct BundleFileRecord {
    path: String,
    git_mode: String,
    bytes: u64,
    content_blake3: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RepoBundleRecord {
    name: String,
    version: Option<String>,
    git_commit: String,
    tree_oid: String,
    source_root: String,
    file_count: usize,
    total_bytes: u64,
    files: Vec<BundleFileRecord>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct BundleManifest {
    schema: String,
    profile: String,
    bundle_source_root: String,
    constellation_lock_hash: String,
    constellation_lock_blake3: String,
    toolchain_channel: String,
    toolchain_blake3: String,
    frankensim: RepoBundleRecord,
    siblings: Vec<RepoBundleRecord>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BundleReceipt {
    pub(crate) bundle_source_root: String,
    pub(crate) frankensim_commit: String,
    pub(crate) frankensim_source_root: String,
    pub(crate) repo_count: usize,
    pub(crate) total_files: usize,
    pub(crate) total_bytes: u64,
    pub(crate) out_dir: PathBuf,
    pub(crate) archive_path: Option<PathBuf>,
    pub(crate) archive_blake3: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct VerifyReceipt {
    pub(crate) bundle_source_root: String,
    pub(crate) verified_dir: PathBuf,
    pub(crate) repo_count: usize,
    pub(crate) verified_files: usize,
    pub(crate) verified_bytes: u64,
    pub(crate) toolchain_checked: bool,
    pub(crate) offline_crate_checked: Option<String>,
}

fn blake3_hex(bytes: &[u8]) -> String {
    let mut hasher = fs_blake3::Blake3::new();
    hasher.update(bytes);
    hasher.finalize().to_string()
}

fn domain_blake3_hex(domain: &str, payload: &[u8]) -> String {
    fs_blake3::hash_domain(domain, payload).to_hex()
}

fn append_field(buf: &mut Vec<u8>, label: &str, value: &[u8]) {
    buf.extend_from_slice(&(label.len() as u64).to_le_bytes());
    buf.extend_from_slice(label.as_bytes());
    buf.extend_from_slice(&(value.len() as u64).to_le_bytes());
    buf.extend_from_slice(value);
}

fn json_str(out: &mut String, s: &str) {
    out.push('"');
    out.push_str(&super::json_escape(s));
    out.push('"');
}

fn validate_canonical_rel_path(path: &str) -> Result<(), String> {
    if path.is_empty()
        || path.contains('\\')
        || path.contains('\0')
        || path.chars().any(char::is_control)
        || Path::new(path).is_absolute()
        || Path::new(path)
            .components()
            .any(|c| !matches!(c, Component::Normal(_)))
    {
        return Err(format!("path-escape or non-canonical relative path: {path:?}"));
    }
    Ok(())
}

fn validate_in_tree_symlink(link_rel_path: &str, target: &str) -> Result<(), String> {
    if target.is_empty()
        || target.contains('\\')
        || target.contains('\0')
        || target.chars().any(char::is_control)
        || Path::new(target).is_absolute()
    {
        return Err(format!(
            "symlink-escape: `{link_rel_path}` -> {target:?} is absolute or malformed"
        ));
    }
    let parent = Path::new(link_rel_path)
        .parent()
        .unwrap_or_else(|| Path::new(""));
    let mut depth: isize = 0;
    for comp in parent.components() {
        if matches!(comp, Component::Normal(_)) {
            depth += 1;
        }
    }
    for comp in Path::new(target).components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(_) => depth += 1,
            Component::ParentDir => {
                depth -= 1;
                if depth < 0 {
                    return Err(format!(
                        "symlink-escape: `{link_rel_path}` -> {target:?} escapes repository root"
                    ));
                }
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(format!(
                    "symlink-escape: `{link_rel_path}` -> {target:?} has root/prefix component"
                ));
            }
        }
    }
    Ok(())
}

fn is_hex_oid(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn git_resolve_commit_and_tree(repo: &Path, rev: &str) -> Result<(String, String), String> {
    let commit_out = sanitized_git_command(repo, &["rev-parse", "--verify", &format!("{rev}^{{commit}}")])
        .output()
        .map_err(|e| format!("failed to run git rev-parse in {}: {e}", repo.display()))?;
    if !commit_out.status.success() {
        return Err(format!(
            "missing bound commit `{rev}` in {} (network fallback forbidden): {}",
            repo.display(),
            String::from_utf8_lossy(&commit_out.stderr).trim()
        ));
    }
    let commit_oid = String::from_utf8_lossy(&commit_out.stdout)
        .trim()
        .to_string();
    if !is_hex_oid(&commit_oid) {
        return Err(format!(
            "unexpected non-40-hex commit OID `{commit_oid}` in {}",
            repo.display()
        ));
    }
    let tree_out = sanitized_git_command(repo, &["rev-parse", "--verify", &format!("{commit_oid}^{{tree}}")])
        .output()
        .map_err(|e| format!("failed to run git rev-parse tree in {}: {e}", repo.display()))?;
    if !tree_out.status.success() {
        return Err(format!(
            "cannot resolve tree for `{commit_oid}` in {}: {}",
            repo.display(),
            String::from_utf8_lossy(&tree_out.stderr).trim()
        ));
    }
    let tree_oid = String::from_utf8_lossy(&tree_out.stdout).trim().to_string();
    if !is_hex_oid(&tree_oid) {
        return Err(format!(
            "unexpected non-40-hex tree OID `{tree_oid}` in {}",
            repo.display()
        ));
    }
    Ok((commit_oid, tree_oid))
}

fn git_show_file(repo: &Path, commit_oid: &str, rel_path: &str) -> Result<Vec<u8>, String> {
    validate_canonical_rel_path(rel_path)?;
    let spec = format!("{commit_oid}:{rel_path}");
    let out = sanitized_git_command(repo, &["cat-file", "blob", &spec])
        .output()
        .map_err(|e| format!("failed to read `{spec}` in {}: {e}", repo.display()))?;
    if !out.status.success() {
        return Err(format!(
            "missing bound file `{spec}` in {}: {}",
            repo.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(out.stdout)
}

fn git_ls_tree_entries(
    repo: &Path,
    commit_oid: &str,
    mut include_path: impl FnMut(&str) -> bool,
) -> Result<Vec<TreeEntry>, String> {
    let out = sanitized_git_command(repo, &["ls-tree", "-r", "-z", "--full-tree", commit_oid])
        .output()
        .map_err(|e| format!("failed to run git ls-tree in {}: {e}", repo.display()))?;
    if !out.status.success() {
        return Err(format!(
            "git ls-tree failed for `{commit_oid}` in {}: {}",
            repo.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let mut entries = Vec::new();
    for raw in out.stdout.split(|&b| b == 0).filter(|s| !s.is_empty()) {
        let row = std::str::from_utf8(raw)
            .map_err(|e| format!("non-UTF-8 path in git tree `{commit_oid}`: {e}"))?;
        let (meta, path) = row
            .split_once('\t')
            .ok_or_else(|| format!("malformed git ls-tree row: {row:?}"))?;
        let mut parts = meta.split_whitespace();
        let mode = parts
            .next()
            .ok_or_else(|| format!("missing mode in git ls-tree row: {row:?}"))?;
        let kind = parts
            .next()
            .ok_or_else(|| format!("missing kind in git ls-tree row: {row:?}"))?;
        let oid = parts
            .next()
            .ok_or_else(|| format!("missing oid in git ls-tree row: {row:?}"))?;
        if parts.next().is_some() {
            return Err(format!("unexpected extra tokens in git ls-tree row: {row:?}"));
        }
        validate_canonical_rel_path(path)?;
        if EXCLUDED_PREFIXES.iter().any(|p| path.starts_with(p)) || !include_path(path) {
            continue;
        }
        if mode == "160000" || kind == "commit" {
            return Err(format!(
                "refusing git submodule `{path}` in {} (all sources must be directly vendored)",
                repo.display()
            ));
        }
        if !matches!(mode, "100644" | "100755" | "120000") || kind != "blob" {
            return Err(format!(
                "unsupported git tree entry mode={mode:?} kind={kind:?} path={path:?}"
            ));
        }
        entries.push(TreeEntry {
            path: path.to_string(),
            git_mode: mode.to_string(),
            oid: oid.to_string(),
        });
    }
    entries.sort_by(|a, b| a.path.cmp(&b.path));
    if entries.windows(2).any(|w| w[0].path == w[1].path) {
        return Err(format!("duplicate path in git tree `{commit_oid}`"));
    }
    Ok(entries)
}

/// Extract `[workspace] members = [...]` directory prefixes from a Cargo.toml
/// so `--profile build-cone` includes every sibling workspace member cleanly.
fn parse_workspace_member_prefixes(cargo_toml: &str) -> Vec<String> {
    let mut in_workspace = false;
    let mut in_members = false;
    let mut prefixes = Vec::new();
    for raw_line in cargo_toml.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.starts_with('[') && line.ends_with(']') {
            in_workspace = line == "[workspace]";
            in_members = false;
            continue;
        }
        if !in_workspace {
            continue;
        }
        if !in_members {
            if let Some(rest) = line.strip_prefix("members") {
                let rest = rest.trim_start();
                if let Some(after_eq) = rest.strip_prefix('=') {
                    in_members = true;
                    extract_quoted_member_prefixes(after_eq, &mut prefixes);
                    if after_eq.contains(']') {
                        in_members = false;
                    }
                }
            }
        } else {
            extract_quoted_member_prefixes(line, &mut prefixes);
            if line.contains(']') {
                in_members = false;
            }
        }
    }
    prefixes
}

fn extract_quoted_member_prefixes(text: &str, out: &mut Vec<String>) {
    let mut rest = text;
    while let Some(start) = rest.find('"') {
        let after = &rest[start + 1..];
        let Some(end) = after.find('"') else {
            break;
        };
        let member = after[..end].trim();
        if !member.is_empty()
            && member != "."
            && !member.contains('*')
            && !member.starts_with("tests/")
            && member != "fuzz"
            && !member.ends_with("/fuzz")
        {
            out.push(format!("{member}/"));
        }
        rest = &after[end + 1..];
    }
}

fn include_sibling_path_in_build_cone(path: &str, member_prefixes: &[String]) -> bool {
    if matches!(
        path,
        "Cargo.toml" | "Cargo.lock" | "rust-toolchain.toml" | "build.rs"
    ) || path.starts_with("LICENSE")
        || path.starts_with("README")
        || path.starts_with("src/")
        || path.starts_with("crates/")
    {
        return !path.contains("/fuzz/");
    }
    member_prefixes.iter().any(|prefix| path.starts_with(prefix))
}

fn parse_toolchain_channel(toolchain_toml: &str) -> Result<String, String> {
    for raw_line in toolchain_toml.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if let Some(rest) = line.strip_prefix("channel") {
            let rest = rest.trim_start();
            if let Some(after_eq) = rest.strip_prefix('=') {
                let val = after_eq.trim().trim_matches('"');
                if !val.is_empty() {
                    return Ok(val.to_string());
                }
            }
        }
    }
    Err("rust-toolchain.toml is missing `channel = \"...\"`".to_string())
}

fn compute_repo_source_root(
    name: &str,
    git_commit: &str,
    tree_oid: &str,
    files: &[BundleFileRecord],
) -> String {
    let mut buf = Vec::with_capacity(256 + files.len() * 128);
    append_field(&mut buf, "name", name.as_bytes());
    append_field(&mut buf, "git_commit", git_commit.as_bytes());
    append_field(&mut buf, "tree_oid", tree_oid.as_bytes());
    append_field(&mut buf, "file_count", &(files.len() as u64).to_le_bytes());
    for f in files {
        append_field(&mut buf, "path", f.path.as_bytes());
        append_field(&mut buf, "mode", f.git_mode.as_bytes());
        append_field(&mut buf, "bytes", &f.bytes.to_le_bytes());
        append_field(&mut buf, "blake3", f.content_blake3.as_bytes());
    }
    domain_blake3_hex(REPO_ROOT_DOMAIN, &buf)
}

fn compute_bundle_source_root(
    profile: &str,
    lock_hash: &str,
    lock_blake3: &str,
    toolchain_blake3: &str,
    frankensim: &RepoBundleRecord,
    siblings: &[RepoBundleRecord],
) -> String {
    let mut buf = Vec::with_capacity(1024);
    append_field(&mut buf, "schema", BUNDLE_SCHEMA.as_bytes());
    append_field(&mut buf, "profile", profile.as_bytes());
    append_field(&mut buf, "constellation_lock_hash", lock_hash.as_bytes());
    append_field(&mut buf, "constellation_lock_blake3", lock_blake3.as_bytes());
    append_field(&mut buf, "toolchain_blake3", toolchain_blake3.as_bytes());
    append_field(
        &mut buf,
        "frankensim.source_root",
        frankensim.source_root.as_bytes(),
    );
    for sib in siblings {
        append_field(&mut buf, "sibling.name", sib.name.as_bytes());
        append_field(&mut buf, "sibling.source_root", sib.source_root.as_bytes());
    }
    domain_blake3_hex(BUNDLE_ROOT_DOMAIN, &buf)
}

fn materialize_git_tree_into_dir(
    repo: &Path,
    repo_name: &str,
    version: Option<String>,
    commit_oid: &str,
    tree_oid: &str,
    entries: &[TreeEntry],
    dest_repo_dir: &Path,
    opts: &BundleOptions,
    running_files: &mut usize,
    running_bytes: &mut u64,
) -> Result<RepoBundleRecord, String> {
    fs::create_dir_all(dest_repo_dir)
        .map_err(|e| format!("cannot create {}: {e}", dest_repo_dir.display()))?;

    let mut child = sanitized_git_command(repo, &["cat-file", "--batch"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to spawn git cat-file --batch in {}: {e}", repo.display()))?;

    let mut child_stdin = child
        .stdin
        .take()
        .ok_or_else(|| "git cat-file stdin unavailable".to_string())?;
    let mut child_stdout = BufReader::new(
        child
            .stdout
            .take()
            .ok_or_else(|| "git cat-file stdout unavailable".to_string())?,
    );

    let oids_to_write: Vec<String> = entries.iter().map(|e| e.oid.clone()).collect();
    let writer_handle = std::thread::spawn(move || -> Result<(), String> {
        for oid in &oids_to_write {
            child_stdin
                .write_all(oid.as_bytes())
                .and_then(|()| child_stdin.write_all(b"\n"))
                .map_err(|e| format!("failed writing oid `{oid}` to git cat-file: {e}"))?;
        }
        child_stdin
            .flush()
            .map_err(|e| format!("failed flushing git cat-file stdin: {e}"))?;
        Ok(())
    });

    let mut records = Vec::with_capacity(entries.len());
    let mut repo_bytes: u64 = 0;
    let mut header_line = String::new();
    let mut body = Vec::new();
    let mut read_err: Option<String> = None;

    for entry in entries {
        *running_files += 1;
        if *running_files > opts.max_files {
            read_err = Some(format!(
                "resource-cap-exceeded: bundle file count exceeded --max-files={}",
                opts.max_files
            ));
            break;
        }
        header_line.clear();
        match child_stdout.read_line(&mut header_line) {
            Ok(0) => {
                read_err = Some(format!(
                    "unexpected EOF from git cat-file for `{repo_name}/{}`",
                    entry.path
                ));
                break;
            }
            Err(e) => {
                read_err = Some(format!("read error from git cat-file: {e}"));
                break;
            }
            Ok(_) => {}
        }
        let trimmed = header_line.trim_end_matches(['\r', '\n']);
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.len() != 3 || parts[1] != "blob" {
            read_err = Some(format!(
                "corrupt or missing git blob `{}` for `{repo_name}/{}`: header={trimmed:?}",
                entry.oid, entry.path
            ));
            break;
        }
        let size: u64 = match parts[2].parse() {
            Ok(s) => s,
            Err(_) => {
                read_err = Some(format!("invalid git blob size in header {trimmed:?}"));
                break;
            }
        };
        if size > opts.max_file_bytes {
            read_err = Some(format!(
                "resource-cap-exceeded: `{repo_name}/{}` is {size} bytes > --max-file-bytes={}",
                entry.path, opts.max_file_bytes
            ));
            break;
        }
        *running_bytes = running_bytes.saturating_add(size);
        if *running_bytes > opts.max_total_bytes {
            read_err = Some(format!(
                "resource-cap-exceeded: total bundle bytes {} > --max-total-bytes={}",
                *running_bytes, opts.max_total_bytes
            ));
            break;
        }
        body.resize(size as usize, 0);
        if let Err(e) = child_stdout.read_exact(&mut body) {
            read_err = Some(format!(
                "failed reading blob payload for `{repo_name}/{}`: {e}",
                entry.path
            ));
            break;
        }
        let mut lf = [0u8; 1];
        if let Err(e) = child_stdout.read_exact(&mut lf) {
            read_err = Some(format!("failed reading git cat-file newline delimiter: {e}"));
            break;
        }
        if lf[0] != b'\n' {
            read_err = Some(format!(
                "malformed git cat-file delimiter byte {} after `{repo_name}/{}`",
                lf[0], entry.path
            ));
            break;
        }

        let target_path = dest_repo_dir.join(&entry.path);
        if let Some(parent) = target_path.parent() {
            if let Err(e) = fs::create_dir_all(parent) {
                read_err = Some(format!("cannot create {}: {e}", parent.display()));
                break;
            }
        }
        if entry.git_mode == "120000" {
            let link_target = match std::str::from_utf8(&body) {
                Ok(s) => s,
                Err(e) => {
                    read_err = Some(format!(
                        "non-UTF-8 symlink target for `{repo_name}/{}`: {e}",
                        entry.path
                    ));
                    break;
                }
            };
            if let Err(e) = validate_in_tree_symlink(&entry.path, link_target) {
                read_err = Some(e);
                break;
            }
            #[cfg(unix)]
            {
                if let Err(e) = std::os::unix::fs::symlink(link_target, &target_path) {
                    read_err = Some(format!(
                        "failed creating symlink `{}`: {e}",
                        target_path.display()
                    ));
                    break;
                }
            }
            #[cfg(not(unix))]
            {
                if let Err(e) = fs::write(&target_path, &body) {
                    read_err = Some(format!("failed writing `{}`: {e}", target_path.display()));
                    break;
                }
            }
        } else {
            if let Err(e) = fs::write(&target_path, &body) {
                read_err = Some(format!("failed writing `{}`: {e}", target_path.display()));
                break;
            }
            #[cfg(unix)]
            if entry.git_mode == "100755" {
                use std::os::unix::fs::PermissionsExt as _;
                if let Err(e) = fs::set_permissions(&target_path, fs::Permissions::from_mode(0o755))
                {
                    read_err = Some(format!(
                        "failed setting executable bit on `{}`: {e}",
                        target_path.display()
                    ));
                    break;
                }
            }
        }

        let digest = blake3_hex(&body);
        repo_bytes = repo_bytes.saturating_add(size);
        records.push(BundleFileRecord {
            path: entry.path.clone(),
            git_mode: entry.git_mode.clone(),
            bytes: size,
            content_blake3: digest,
        });
    }

    if let Some(err) = read_err {
        let _ = child.kill();
        let _ = child.wait();
        let _ = writer_handle.join();
        return Err(err);
    }

    let writer_res = writer_handle
        .join()
        .map_err(|_| "git cat-file writer thread panicked".to_string())?;
    writer_res?;
    let status = child
        .wait()
        .map_err(|e| format!("failed waiting on git cat-file: {e}"))?;
    if !status.success() {
        return Err(format!(
            "git cat-file exited with status {status} in {}",
            repo.display()
        ));
    }

    let source_root = compute_repo_source_root(repo_name, commit_oid, tree_oid, &records);
    Ok(RepoBundleRecord {
        name: repo_name.to_string(),
        version,
        git_commit: commit_oid.to_string(),
        tree_oid: tree_oid.to_string(),
        source_root,
        file_count: records.len(),
        total_bytes: repo_bytes,
        files: records,
    })
}

fn render_repo_json(out: &mut String, repo: &RepoBundleRecord, indent: &str) {
    out.push_str("{\n");
    let _ = write!(out, "{indent}  \"name\": ");
    json_str(out, &repo.name);
    if let Some(ver) = &repo.version {
        let _ = write!(out, ",\n{indent}  \"version\": ");
        json_str(out, ver);
    }
    let _ = write!(out, ",\n{indent}  \"git_commit\": ");
    json_str(out, &repo.git_commit);
    let _ = write!(out, ",\n{indent}  \"tree_oid\": ");
    json_str(out, &repo.tree_oid);
    let _ = write!(out, ",\n{indent}  \"source_root\": ");
    json_str(out, &repo.source_root);
    let _ = writeln!(
        out,
        ",\n{indent}  \"file_count\": {},\n{indent}  \"total_bytes\": {},\n{indent}  \"files\": [",
        repo.file_count, repo.total_bytes
    );
    for (idx, f) in repo.files.iter().enumerate() {
        let comma = if idx + 1 < repo.files.len() { "," } else { "" };
        let _ = write!(out, "{indent}    {{\"path\": ");
        json_str(out, &f.path);
        let _ = write!(out, ", \"git_mode\": ");
        json_str(out, &f.git_mode);
        let _ = write!(out, ", \"bytes\": {}, \"content_blake3\": ", f.bytes);
        json_str(out, &f.content_blake3);
        let _ = writeln!(out, "}}{comma}");
    }
    let _ = write!(out, "{indent}  ]\n{indent}}}");
}

fn render_manifest_json(m: &BundleManifest) -> String {
    let mut out = String::with_capacity(64 * 1024);
    out.push_str("{\n  \"schema\": ");
    json_str(&mut out, &m.schema);
    out.push_str(",\n  \"profile\": ");
    json_str(&mut out, &m.profile);
    out.push_str(",\n  \"bundle_source_root\": ");
    json_str(&mut out, &m.bundle_source_root);
    out.push_str(",\n  \"constellation_lock_hash\": ");
    json_str(&mut out, &m.constellation_lock_hash);
    out.push_str(",\n  \"constellation_lock_blake3\": ");
    json_str(&mut out, &m.constellation_lock_blake3);
    out.push_str(",\n  \"toolchain\": {\n    \"channel\": ");
    json_str(&mut out, &m.toolchain_channel);
    out.push_str(",\n    \"config_blake3\": ");
    json_str(&mut out, &m.toolchain_blake3);
    out.push_str("\n  },\n  \"no_claim\": ");
    json_str(&mut out, NO_CLAIM);
    out.push_str(",\n  \"frankensim\": ");
    render_repo_json(&mut out, &m.frankensim, "  ");
    out.push_str(",\n  \"siblings\": [\n");
    for (idx, sib) in m.siblings.iter().enumerate() {
        out.push_str("    ");
        render_repo_json(&mut out, sib, "    ");
        if idx + 1 < m.siblings.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("  ]\n}\n");
    out
}

// ---------------------------------------------------------------------------
// Deterministic pure-Rust POSIX ustar `.tar` writer & strict verified reader
// ---------------------------------------------------------------------------

fn write_octal(field: &mut [u8], val: u64) -> Result<(), String> {
    let width = field.len().saturating_sub(1);
    let formatted = format!("{val:0width$o}");
    if formatted.len() > width {
        return Err(format!("tar octal overflow for value {val}"));
    }
    field[..width].copy_from_slice(formatted.as_bytes());
    field[width] = 0;
    Ok(())
}

fn build_ustar_header(
    name: &str,
    mode: u64,
    size: u64,
    typeflag: u8,
    linkname: &str,
) -> Result<[u8; 512], String> {
    let mut hdr = [0u8; 512];
    let name_bytes = name.as_bytes();
    if name_bytes.len() <= 100 {
        hdr[..name_bytes.len()].copy_from_slice(name_bytes);
    } else {
        // Split at last '/' such that prefix <= 155 and suffix <= 100.
        let split_pos = name
            .rfind('/')
            .filter(|&pos| pos > 0 && pos <= 155 && name.len() - pos - 1 <= 100);
        if let Some(pos) = split_pos {
            let prefix = &name.as_bytes()[..pos];
            let suffix = &name.as_bytes()[pos + 1..];
            hdr[..suffix.len()].copy_from_slice(suffix);
            hdr[345..345 + prefix.len()].copy_from_slice(prefix);
        } else {
            return Err(format!("path too long for single ustar header: {name:?}"));
        }
    }
    write_octal(&mut hdr[100..108], mode)?;
    write_octal(&mut hdr[108..116], 0)?; // uid = 0
    write_octal(&mut hdr[116..124], 0)?; // gid = 0
    write_octal(&mut hdr[124..136], size)?;
    write_octal(&mut hdr[136..148], 0)?; // mtime = 0 (deterministic)
    hdr[148..156].fill(b' ');
    hdr[156] = typeflag;
    let link_bytes = linkname.as_bytes();
    if link_bytes.len() > 100 {
        return Err(format!("linkname too long for single ustar header: {linkname:?}"));
    }
    hdr[157..157 + link_bytes.len()].copy_from_slice(link_bytes);
    hdr[257..263].copy_from_slice(b"ustar\0");
    hdr[263..265].copy_from_slice(b"00");
    // uname & gname left all-zero for host invariance.
    write_octal(&mut hdr[329..337], 0)?; // devmajor
    write_octal(&mut hdr[337..345], 0)?; // devminor

    let checksum: u64 = hdr.iter().map(|&b| u64::from(b)).sum();
    let cksum_str = format!("{checksum:06o}\0 ");
    hdr[148..156].copy_from_slice(cksum_str.as_bytes());
    Ok(hdr)
}

fn tar_write_padded(w: &mut impl Write, data: &[u8]) -> Result<(), String> {
    w.write_all(data)
        .map_err(|e| format!("tar write error: {e}"))?;
    let rem = data.len() % 512;
    if rem != 0 {
        let pad = [0u8; 512];
        w.write_all(&pad[..512 - rem])
            .map_err(|e| format!("tar pad write error: {e}"))?;
    }
    Ok(())
}

fn tar_write_entry(
    w: &mut impl Write,
    archive_path: &str,
    git_mode: &str,
    payload: &[u8],
) -> Result<(), String> {
    validate_canonical_rel_path(archive_path)?;
    let (typeflag, mode, linkname, data_to_write): (u8, u64, String, &[u8]) =
        if git_mode == "120000" {
            let link = std::str::from_utf8(payload)
                .map_err(|e| format!("non-UTF-8 symlink in tar `{archive_path}`: {e}"))?
                .to_string();
            (b'2', 0o777, link, &[])
        } else {
            let m = if git_mode == "100755" { 0o755 } else { 0o644 };
            (b'0', m, String::new(), payload)
        };

    // Emit GNU LongLink ('K') if linkname > 100 bytes.
    let short_link = if linkname.len() > 100 {
        let mut lbytes = linkname.as_bytes().to_vec();
        lbytes.push(0);
        let lh = build_ustar_header("././@LongLink", 0o644, lbytes.len() as u64, b'K', "")?;
        w.write_all(&lh).map_err(|e| format!("tar write error: {e}"))?;
        tar_write_padded(w, &lbytes)?;
        &linkname[..100]
    } else {
        linkname.as_str()
    };

    // Emit GNU LongName ('L') if path does not fit directly in ustar name+prefix.
    let fits_ustar = archive_path.len() <= 100
        || archive_path
            .rfind('/')
            .is_some_and(|pos| pos > 0 && pos <= 155 && archive_path.len() - pos - 1 <= 100);
    let hdr_name = if fits_ustar {
        archive_path
    } else {
        let mut nbytes = archive_path.as_bytes().to_vec();
        nbytes.push(0);
        let nh = build_ustar_header("././@LongLink", 0o644, nbytes.len() as u64, b'L', "")?;
        w.write_all(&nh).map_err(|e| format!("tar write error: {e}"))?;
        tar_write_padded(w, &nbytes)?;
        &archive_path[..archive_path.len().min(100)]
    };

    let hdr = build_ustar_header(
        hdr_name,
        mode,
        data_to_write.len() as u64,
        typeflag,
        short_link,
    )?;
    w.write_all(&hdr)
        .map_err(|e| format!("tar write error: {e}"))?;
    if !data_to_write.is_empty() {
        tar_write_padded(w, data_to_write)?;
    }
    Ok(())
}

fn write_deterministic_tar(
    bundle_dir: &Path,
    manifest: &BundleManifest,
    manifest_bytes: &[u8],
    archive_path: &Path,
) -> Result<String, String> {
    if let Some(parent) = archive_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    let tmp_path = archive_path.with_extension("tar.part");
    let mut file = File::create(&tmp_path)
        .map_err(|e| format!("cannot create {}: {e}", tmp_path.display()))?;

    struct HashingWriter<W> {
        inner: W,
        hasher: fs_blake3::Blake3,
    }
    impl<W: Write> Write for HashingWriter<W> {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let n = self.inner.write(buf)?;
            self.hasher.update(&buf[..n]);
            Ok(n)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.inner.flush()
        }
    }

    let mut hw = HashingWriter {
        inner: std::io::BufWriter::new(&mut file),
        hasher: fs_blake3::Blake3::new(),
    };

    tar_write_entry(&mut hw, BUNDLE_MANIFEST_FILE, "100644", manifest_bytes)?;

    let write_repo = |hw: &mut HashingWriter<std::io::BufWriter<&mut File>>,
                      repo: &RepoBundleRecord|
     -> Result<(), String> {
        for f in &repo.files {
            let disk_path = bundle_dir.join(&repo.name).join(&f.path);
            let archive_rel = format!("{}/{}", repo.name, f.path);
            let bytes = if f.git_mode == "120000" {
                #[cfg(unix)]
                {
                    let target = fs::read_link(&disk_path).map_err(|e| {
                        format!("cannot read symlink {}: {e}", disk_path.display())
                    })?;
                    target
                        .to_str()
                        .ok_or_else(|| format!("non-UTF-8 symlink {}", disk_path.display()))?
                        .as_bytes()
                        .to_vec()
                }
                #[cfg(not(unix))]
                {
                    fs::read(&disk_path)
                        .map_err(|e| format!("cannot read {}: {e}", disk_path.display()))?
                }
            } else {
                fs::read(&disk_path)
                    .map_err(|e| format!("cannot read {}: {e}", disk_path.display()))?
            };
            tar_write_entry(hw, &archive_rel, &f.git_mode, &bytes)?;
        }
        Ok(())
    };

    write_repo(&mut hw, &manifest.frankensim)?;
    for sib in &manifest.siblings {
        write_repo(&mut hw, sib)?;
    }

    // Two 512-byte zero blocks terminate a POSIX tar archive.
    let end_blocks = [0u8; 1024];
    hw.write_all(&end_blocks)
        .map_err(|e| format!("tar EOF write error: {e}"))?;
    hw.flush().map_err(|e| format!("tar flush error: {e}"))?;
    let archive_blake3 = hw.hasher.finalize().to_string();
    drop(hw);
    file.sync_all()
        .map_err(|e| format!("tar sync error: {e}"))?;
    drop(file);
    fs::rename(&tmp_path, archive_path).map_err(|e| {
        format!(
            "cannot finalize archive {} -> {}: {e}",
            tmp_path.display(),
            archive_path.display()
        )
    })?;
    Ok(archive_blake3)
}

fn parse_octal_field(field: &[u8]) -> Result<u64, String> {
    let s = std::str::from_utf8(field)
        .map_err(|_| "corrupt-archive: non-UTF-8 octal field in tar header".to_string())?
        .trim_matches(|c: char| c == '\0' || c == ' ');
    if s.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(s, 8)
        .map_err(|_| format!("corrupt-archive: invalid octal field {s:?} in tar header"))
}

fn cstr_field(field: &[u8]) -> Result<&str, String> {
    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    std::str::from_utf8(&field[..end])
        .map_err(|_| "corrupt-archive: non-UTF-8 string field in tar header".to_string())
}

fn extract_verified_tar(
    archive_path: &Path,
    dest_dir: &Path,
    max_file_bytes: u64,
    max_total_bytes: u64,
    max_files: usize,
) -> Result<(), String> {
    if dest_dir.exists() {
        let mut entries = fs::read_dir(dest_dir)
            .map_err(|e| format!("cannot inspect extract dir {}: {e}", dest_dir.display()))?;
        if entries.next().is_some() {
            return Err(format!(
                "refusing to extract into non-empty directory {}",
                dest_dir.display()
            ));
        }
    } else {
        fs::create_dir_all(dest_dir)
            .map_err(|e| format!("cannot create extract dir {}: {e}", dest_dir.display()))?;
    }

    let mut reader = BufReader::new(
        File::open(archive_path)
            .map_err(|e| format!("cannot open archive {}: {e}", archive_path.display()))?,
    );
    let mut hdr = [0u8; 512];
    let mut seen_paths = BTreeSet::new();
    let mut pending_long_name: Option<String> = None;
    let mut pending_long_link: Option<String> = None;
    let mut file_count = 0usize;
    let mut total_bytes = 0u64;

    loop {
        let mut got = 0usize;
        while got < 512 {
            let n = reader
                .read(&mut hdr[got..])
                .map_err(|e| format!("corrupt-archive: read error: {e}"))?;
            if n == 0 {
                break;
            }
            got += n;
        }
        if got == 0 {
            return Err("corrupt-archive: truncated tar missing EOF zero blocks".to_string());
        }
        if got < 512 {
            return Err("corrupt-archive: truncated 512-byte tar header block".to_string());
        }
        if hdr.iter().all(|&b| b == 0) {
            // Read second 512-byte zero block terminating POSIX tar.
            let mut second = [0u8; 512];
            let mut got2 = 0usize;
            while got2 < 512 {
                let n = reader
                    .read(&mut second[got2..])
                    .map_err(|e| format!("corrupt-archive: read error at EOF: {e}"))?;
                if n == 0 {
                    break;
                }
                got2 += n;
            }
            if got2 != 512 || !second.iter().all(|&b| b == 0) {
                return Err("corrupt-archive: invalid trailing EOF block".to_string());
            }
            break;
        }

        // Verify POSIX ustar header checksum.
        let stored_cksum = parse_octal_field(&hdr[148..156])?;
        let mut computed_cksum: u64 = 0;
        for (idx, &b) in hdr.iter().enumerate() {
            if (148..156).contains(&idx) {
                computed_cksum += u64::from(b' ');
            } else {
                computed_cksum += u64::from(b);
            }
        }
        if stored_cksum != computed_cksum {
            return Err(format!(
                "corrupt-archive: tar header checksum mismatch (stored={stored_cksum}, computed={computed_cksum})"
            ));
        }

        let size = parse_octal_field(&hdr[124..136])?;
        let mode = parse_octal_field(&hdr[100..108])?;
        let typeflag = hdr[156];

        if size > max_file_bytes {
            return Err(format!(
                "resource-cap-exceeded: tar entry size {size} > max_file_bytes={max_file_bytes}"
            ));
        }
        let padded_len = size.div_ceil(512) * 512;
        let mut payload = vec![0u8; size as usize];
        reader
            .read_exact(&mut payload)
            .map_err(|_| "corrupt-archive: truncated tar entry payload".to_string())?;
        let pad_len = (padded_len - size) as usize;
        if pad_len > 0 {
            let mut pad = [0u8; 512];
            reader
                .read_exact(&mut pad[..pad_len])
                .map_err(|_| "corrupt-archive: truncated tar entry padding".to_string())?;
        }

        if typeflag == b'L' {
            let raw = std::str::from_utf8(&payload)
                .map_err(|_| "corrupt-archive: non-UTF-8 GNU LongName".to_string())?
                .trim_end_matches('\0')
                .to_string();
            pending_long_name = Some(raw);
            continue;
        }
        if typeflag == b'K' {
            let raw = std::str::from_utf8(&payload)
                .map_err(|_| "corrupt-archive: non-UTF-8 GNU LongLink".to_string())?
                .trim_end_matches('\0')
                .to_string();
            pending_long_link = Some(raw);
            continue;
        }

        let name = if let Some(long) = pending_long_name.take() {
            long
        } else {
            let base = cstr_field(&hdr[..100])?;
            let prefix = cstr_field(&hdr[345..500])?;
            if prefix.is_empty() {
                base.to_string()
            } else {
                format!("{prefix}/{base}")
            }
        };
        let linkname = if let Some(long) = pending_long_link.take() {
            long
        } else {
            cstr_field(&hdr[157..257])?.to_string()
        };

        validate_canonical_rel_path(&name)?;
        if !seen_paths.insert(name.clone()) {
            return Err(format!("corrupt-archive: duplicate tar entry `{name}`"));
        }

        file_count += 1;
        if file_count > max_files {
            return Err(format!(
                "resource-cap-exceeded: tar entry count exceeded max_files={max_files}"
            ));
        }
        total_bytes = total_bytes.saturating_add(size);
        if total_bytes > max_total_bytes {
            return Err(format!(
                "resource-cap-exceeded: tar total extracted bytes {total_bytes} > max_total_bytes={max_total_bytes}"
            ));
        }

        let out_path = dest_dir.join(&name);
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        }
        match typeflag {
            b'0' | 0 => {
                fs::write(&out_path, &payload)
                    .map_err(|e| format!("cannot extract {}: {e}", out_path.display()))?;
                #[cfg(unix)]
                if mode & 0o111 != 0 {
                    use std::os::unix::fs::PermissionsExt as _;
                    fs::set_permissions(&out_path, fs::Permissions::from_mode(0o755))
                        .map_err(|e| format!("cannot chmod {}: {e}", out_path.display()))?;
                }
            }
            b'2' => {
                // Validate symlink stays strictly inside the archive's repo root.
                let (_, inside_repo) = name.split_once('/').ok_or_else(|| {
                    format!("symlink-escape: top-level symlink `{name}` not allowed")
                })?;
                validate_in_tree_symlink(inside_repo, &linkname)?;
                #[cfg(unix)]
                {
                    std::os::unix::fs::symlink(&linkname, &out_path)
                        .map_err(|e| format!("cannot extract symlink {}: {e}", out_path.display()))?;
                }
                #[cfg(not(unix))]
                {
                    fs::write(&out_path, linkname.as_bytes())
                        .map_err(|e| format!("cannot extract {}: {e}", out_path.display()))?;
                }
            }
            other => {
                return Err(format!(
                    "corrupt-archive: unsupported tar typeflag {} for `{name}`",
                    other
                ));
            }
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Manifest JSON parser for verification
// ---------------------------------------------------------------------------

fn j_obj<'a>(v: &'a JsonValue, ctx: &str) -> Result<&'a BTreeMap<String, JsonValue>, String> {
    if let JsonValue::Object(m) = v {
        Ok(m)
    } else {
        Err(format!("{ctx}: expected JSON object"))
    }
}

fn j_arr<'a>(v: &'a JsonValue, ctx: &str) -> Result<&'a [JsonValue], String> {
    if let JsonValue::Array(a) = v {
        Ok(a)
    } else {
        Err(format!("{ctx}: expected JSON array"))
    }
}

fn j_str<'a>(v: &'a JsonValue, ctx: &str) -> Result<&'a str, String> {
    if let JsonValue::String(s) = v {
        Ok(s)
    } else {
        Err(format!("{ctx}: expected JSON string"))
    }
}

fn j_u64(v: &JsonValue, ctx: &str) -> Result<u64, String> {
    if let JsonValue::Number(n) = v {
        n.parse::<u64>()
            .map_err(|e| format!("{ctx}: invalid u64: {e}"))
    } else {
        Err(format!("{ctx}: expected JSON number"))
    }
}

fn j_req<'a>(
    obj: &'a BTreeMap<String, JsonValue>,
    key: &str,
    ctx: &str,
) -> Result<&'a JsonValue, String> {
    obj.get(key)
        .ok_or_else(|| format!("{ctx}: missing required field {key:?}"))
}

fn parse_repo_record(v: &JsonValue, ctx: &str) -> Result<RepoBundleRecord, String> {
    let obj = j_obj(v, ctx)?;
    let name = j_str(j_req(obj, "name", ctx)?, ctx)?.to_string();
    validate_canonical_rel_path(&name)?;
    let version = obj
        .get("version")
        .map(|vv| j_str(vv, ctx).map(ToOwned::to_owned))
        .transpose()?;
    let git_commit = j_str(j_req(obj, "git_commit", ctx)?, ctx)?.to_string();
    let tree_oid = j_str(j_req(obj, "tree_oid", ctx)?, ctx)?.to_string();
    let source_root = j_str(j_req(obj, "source_root", ctx)?, ctx)?.to_string();
    let file_count = j_u64(j_req(obj, "file_count", ctx)?, ctx)? as usize;
    let total_bytes = j_u64(j_req(obj, "total_bytes", ctx)?, ctx)?;
    let files_arr = j_arr(j_req(obj, "files", ctx)?, ctx)?;
    if files_arr.len() != file_count {
        return Err(format!(
            "{ctx}: file_count={file_count} does not match files.len()={}",
            files_arr.len()
        ));
    }
    let mut files = Vec::with_capacity(file_count);
    for (idx, fv) in files_arr.iter().enumerate() {
        let fctx = format!("{ctx}.files[{idx}]");
        let fobj = j_obj(fv, &fctx)?;
        let path = j_str(j_req(fobj, "path", &fctx)?, &fctx)?.to_string();
        validate_canonical_rel_path(&path)?;
        let git_mode = j_str(j_req(fobj, "git_mode", &fctx)?, &fctx)?.to_string();
        let bytes = j_u64(j_req(fobj, "bytes", &fctx)?, &fctx)?;
        let content_blake3 = j_str(j_req(fobj, "content_blake3", &fctx)?, &fctx)?.to_string();
        files.push(BundleFileRecord {
            path,
            git_mode,
            bytes,
            content_blake3,
        });
    }
    Ok(RepoBundleRecord {
        name,
        version,
        git_commit,
        tree_oid,
        source_root,
        file_count,
        total_bytes,
        files,
    })
}

fn parse_manifest_json(text: &str) -> Result<BundleManifest, String> {
    let val = JsonParser::new(text)
        .finish()
        .map_err(|e| format!("invalid {BUNDLE_MANIFEST_FILE}: {e}"))?;
    let root = j_obj(&val, BUNDLE_MANIFEST_FILE)?;
    let schema = j_str(j_req(root, "schema", BUNDLE_MANIFEST_FILE)?, "schema")?.to_string();
    if schema != BUNDLE_SCHEMA {
        return Err(format!(
            "unsupported bundle schema {schema:?}; expected {BUNDLE_SCHEMA:?}"
        ));
    }
    let profile = j_str(j_req(root, "profile", BUNDLE_MANIFEST_FILE)?, "profile")?.to_string();
    let bundle_source_root = j_str(
        j_req(root, "bundle_source_root", BUNDLE_MANIFEST_FILE)?,
        "bundle_source_root",
    )?
    .to_string();
    let constellation_lock_hash = j_str(
        j_req(root, "constellation_lock_hash", BUNDLE_MANIFEST_FILE)?,
        "constellation_lock_hash",
    )?
    .to_string();
    let constellation_lock_blake3 = j_str(
        j_req(root, "constellation_lock_blake3", BUNDLE_MANIFEST_FILE)?,
        "constellation_lock_blake3",
    )?
    .to_string();
    let tc = j_obj(
        j_req(root, "toolchain", BUNDLE_MANIFEST_FILE)?,
        "toolchain",
    )?;
    let toolchain_channel = j_str(j_req(tc, "channel", "toolchain")?, "toolchain.channel")?.to_string();
    let toolchain_blake3 = j_str(
        j_req(tc, "config_blake3", "toolchain")?,
        "toolchain.config_blake3",
    )?
    .to_string();
    let frankensim = parse_repo_record(
        j_req(root, "frankensim", BUNDLE_MANIFEST_FILE)?,
        "frankensim",
    )?;
    let sibs_arr = j_arr(j_req(root, "siblings", BUNDLE_MANIFEST_FILE)?, "siblings")?;
    let mut siblings = Vec::with_capacity(sibs_arr.len());
    for (idx, sv) in sibs_arr.iter().enumerate() {
        siblings.push(parse_repo_record(sv, &format!("siblings[{idx}]"))?);
    }
    Ok(BundleManifest {
        schema,
        profile,
        bundle_source_root,
        constellation_lock_hash,
        constellation_lock_blake3,
        toolchain_channel,
        toolchain_blake3,
        frankensim,
        siblings,
    })
}

fn collect_actual_rel_files(base: &Path, cur: &Path, out: &mut BTreeSet<String>) -> Result<(), String> {
    for entry in fs::read_dir(cur).map_err(|e| format!("cannot read dir {}: {e}", cur.display()))? {
        let entry = entry.map_err(|e| format!("dir entry error in {}: {e}", cur.display()))?;
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)
            .map_err(|e| format!("metadata error on {}: {e}", path.display()))?;
        if meta.file_type().is_dir() {
            collect_actual_rel_files(base, &path, out)?;
        } else {
            let rel = path
                .strip_prefix(base)
                .map_err(|e| format!("strip_prefix failed: {e}"))?;
            let rel_str = rel
                .to_str()
                .ok_or_else(|| format!("non-UTF-8 path {}", path.display()))?
                .replace('\\', "/");
            out.insert(rel_str);
        }
    }
    Ok(())
}

fn verify_repo_on_disk(bundle_dir: &Path, repo: &RepoBundleRecord) -> Result<(), String> {
    let repo_dir = bundle_dir.join(&repo.name);
    if !repo_dir.is_dir() {
        return Err(format!(
            "missing repository directory `{}` inside bundle",
            repo.name
        ));
    }
    let mut actual_files = BTreeSet::new();
    collect_actual_rel_files(&repo_dir, &repo_dir, &mut actual_files)?;

    let mut expected_files = BTreeSet::new();
    let mut total_bytes: u64 = 0;
    for f in &repo.files {
        if !expected_files.insert(f.path.clone()) {
            return Err(format!("duplicate path `{}` in manifest for `{}`", f.path, repo.name));
        }
        let disk_path = repo_dir.join(&f.path);
        let meta = fs::symlink_metadata(&disk_path)
            .map_err(|_| format!("omitted-source: missing `{}/{}`", repo.name, f.path))?;
        let bytes = if f.git_mode == "120000" {
            #[cfg(unix)]
            {
                if !meta.file_type().is_symlink() {
                    return Err(format!(
                        "tampered-mode: `{}/{}` expected symlink",
                        repo.name, f.path
                    ));
                }
                let target = fs::read_link(&disk_path)
                    .map_err(|e| format!("cannot read symlink `{}/{}`: {e}", repo.name, f.path))?;
                let target_str = target
                    .to_str()
                    .ok_or_else(|| format!("non-UTF-8 symlink target in `{}/{}`", repo.name, f.path))?;
                validate_in_tree_symlink(&f.path, target_str)?;
                target_str.as_bytes().to_vec()
            }
            #[cfg(not(unix))]
            {
                fs::read(&disk_path)
                    .map_err(|e| format!("cannot read `{}/{}`: {e}", repo.name, f.path))?
            }
        } else {
            if !meta.file_type().is_file() {
                return Err(format!(
                    "tampered-mode: `{}/{}` is not a regular file",
                    repo.name, f.path
                ));
            }
            fs::read(&disk_path)
                .map_err(|e| format!("cannot read `{}/{}`: {e}", repo.name, f.path))?
        };

        if bytes.len() as u64 != f.bytes {
            return Err(format!(
                "tampered-source: `{}/{}` byte length {} != expected {}",
                repo.name,
                f.path,
                bytes.len(),
                f.bytes
            ));
        }
        let actual_hash = blake3_hex(&bytes);
        if actual_hash != f.content_blake3 {
            return Err(format!(
                "tampered-source: `{}/{}` BLAKE3 mismatch ({actual_hash} != {})",
                repo.name, f.path, f.content_blake3
            ));
        }
        total_bytes = total_bytes.saturating_add(f.bytes);
    }

    for extra in actual_files.difference(&expected_files) {
        return Err(format!(
            "untracked-dirt: unexpected extra file `{}/{extra}` not in bundle manifest",
            repo.name
        ));
    }

    if total_bytes != repo.total_bytes {
        return Err(format!(
            "manifest-mismatch: `{}` total_bytes={total_bytes} != declared {}",
            repo.name, repo.total_bytes
        ));
    }
    let recomputed = compute_repo_source_root(
        &repo.name,
        &repo.git_commit,
        &repo.tree_oid,
        &repo.files,
    );
    if recomputed != repo.source_root {
        return Err(format!(
            "source-root-mismatch: `{}` recomputed={recomputed} != declared {}",
            repo.name, repo.source_root
        ));
    }
    Ok(())
}

fn check_host_toolchain(expected_channel: &str) -> Result<(), String> {
    let out = Command::new("rustc")
        .arg("--version")
        .output()
        .map_err(|e| format!("toolchain-mismatch: cannot execute rustc --version: {e}"))?;
    if !out.status.success() {
        return Err("toolchain-mismatch: rustc --version exited non-zero".to_string());
    }
    let ver = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let expected = expected_channel.trim();
    if expected.starts_with("nightly") {
        if !ver.contains("nightly") {
            return Err(format!(
                "toolchain-mismatch: bundle requires `{expected}` but host rustc is `{ver}`"
            ));
        }
        if let Some(date) = expected.strip_prefix("nightly-") {
            if !ver.contains(date) {
                return Err(format!(
                    "toolchain-mismatch: bundle requires nightly date `{date}` (`{expected}`) but host rustc is `{ver}`"
                ));
            }
        }
    } else if !ver.contains(expected) {
        return Err(format!(
            "toolchain-mismatch: bundle requires `{expected}` but host rustc is `{ver}`"
        ));
    }
    Ok(())
}

fn run_bounded_offline_cargo_check(
    bundle_dir: &Path,
    crate_name: &str,
    max_log_bytes: usize,
) -> Result<(), String> {
    let manifest_path = bundle_dir.join("frankensim").join("Cargo.toml");
    let target_dir = bundle_dir.join(".verify-target");
    let cargo_bin = std::env::var_os("CARGO").unwrap_or_else(|| std::ffi::OsString::from("cargo"));
    let mut child = Command::new(cargo_bin)
        .args([
            "check",
            "--offline",
            "--locked",
            "-j",
            "4",
            "--manifest-path",
            manifest_path
                .to_str()
                .ok_or_else(|| "non-UTF-8 manifest path".to_string())?,
            "-p",
            crate_name,
        ])
        .env("CARGO_NET_OFFLINE", "true")
        .env("CARGO_INCREMENTAL", "0")
        .env("CARGO_BUILD_JOBS", "4")
        .env("CARGO_TARGET_DIR", &target_dir)
        .env("RCH_SHIM_LOCAL_IDE", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("offline-build-failed: cannot launch cargo check: {e}"))?;

    let mut stdout_r = child.stdout.take();
    let mut stderr_r = child.stderr.take();
    let read_bounded = |mut stream: Option<std::process::ChildStdout>,
                        limit: usize|
     -> (Vec<u8>, bool) {
        let mut buf = Vec::new();
        let mut overflowed = false;
        if let Some(ref mut s) = stream {
            let mut chunk = [0u8; 4096];
            while let Ok(n) = s.read(&mut chunk) {
                if n == 0 {
                    break;
                }
                if buf.len() + n > limit {
                    overflowed = true;
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
            }
        }
        (buf, overflowed)
    };
    let t_out = std::thread::spawn(move || read_bounded(stdout_r.take(), max_log_bytes));
    let t_err = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let mut overflowed = false;
        if let Some(ref mut s) = stderr_r {
            let mut chunk = [0u8; 4096];
            while let Ok(n) = s.read(&mut chunk) {
                if n == 0 {
                    break;
                }
                if buf.len() + n > max_log_bytes {
                    overflowed = true;
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
            }
        }
        (buf, overflowed)
    });

    let status = child
        .wait()
        .map_err(|e| format!("offline-build-failed: cargo wait error: {e}"))?;
    let (out_bytes, out_ov) = t_out.join().unwrap_or_else(|_| (Vec::new(), true));
    let (err_bytes, err_ov) = t_err.join().unwrap_or_else(|_| (Vec::new(), true));
    if out_ov || err_ov || out_bytes.len() + err_bytes.len() > max_log_bytes {
        return Err(format!(
            "build-log-overflow: offline cargo check output exceeded --max-log-bytes={max_log_bytes}"
        ));
    }
    if !status.success() {
        let tail = String::from_utf8_lossy(&err_bytes);
        let snippet: String = tail.chars().take(600).collect();
        return Err(format!(
            "offline-build-failed: `cargo check --offline -p {crate_name}` exited {status}: {snippet}"
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Public xtask API
// ---------------------------------------------------------------------------

pub(crate) fn build_bundle(root: &Path, opts: &BundleOptions) -> Result<BundleReceipt, String> {
    if opts.out_dir.exists() {
        let mut entries = fs::read_dir(&opts.out_dir)
            .map_err(|e| format!("cannot inspect --out {}: {e}", opts.out_dir.display()))?;
        if entries.next().is_some() {
            return Err(format!(
                "refusing to write bundle into non-empty directory {}",
                opts.out_dir.display()
            ));
        }
    } else {
        fs::create_dir_all(&opts.out_dir)
            .map_err(|e| format!("cannot create --out {}: {e}", opts.out_dir.display()))?;
    }

    let (fs_commit, fs_tree) = git_resolve_commit_and_tree(root, &opts.rev)?;
    let lock_bytes = git_show_file(root, &fs_commit, "constellation.lock")?;
    let lock_text = std::str::from_utf8(&lock_bytes)
        .map_err(|e| format!("constellation.lock at `{fs_commit}` is not UTF-8: {e}"))?;
    let lock_blake3 = blake3_hex(&lock_bytes);
    let (lock_hash, mut lock_rows) = super::parse_lock_rows(lock_text)?;
    lock_rows.sort_by(|a, b| a.lib.cmp(&b.lib));

    let toolchain_bytes = git_show_file(root, &fs_commit, "rust-toolchain.toml")?;
    let toolchain_text = std::str::from_utf8(&toolchain_bytes)
        .map_err(|e| format!("rust-toolchain.toml at `{fs_commit}` is not UTF-8: {e}"))?;
    let toolchain_channel = parse_toolchain_channel(toolchain_text)?;
    let toolchain_blake3 = blake3_hex(&toolchain_bytes);

    let siblings_root = match &opts.siblings_root {
        Some(p) => p.clone(),
        None => root
            .parent()
            .ok_or_else(|| "cannot determine parent directory for sibling repos".to_string())?
            .to_path_buf(),
    };

    let mut running_files = 0usize;
    let mut running_bytes = 0u64;

    let fs_entries = git_ls_tree_entries(root, &fs_commit, |_| true)?;
    let frankensim_rec = materialize_git_tree_into_dir(
        root,
        "frankensim",
        None,
        &fs_commit,
        &fs_tree,
        &fs_entries,
        &opts.out_dir.join("frankensim"),
        opts,
        &mut running_files,
        &mut running_bytes,
    )?;

    let mut siblings = Vec::with_capacity(lock_rows.len());
    for row in &lock_rows {
        validate_canonical_rel_path(&row.lib)?;
        let sib_dir = siblings_root.join(&row.lib);
        if !sib_dir.is_dir() {
            return Err(format!(
                "missing sibling checkout `{}` at {} (network fallback forbidden)",
                row.lib,
                sib_dir.display()
            ));
        }
        let (sib_commit, sib_tree) = git_resolve_commit_and_tree(&sib_dir, &row.git_head)?;
        if sib_commit != row.git_head {
            return Err(format!(
                "pinned revision mismatch for `{}`: resolved `{sib_commit}` != lock `{}`",
                row.lib, row.git_head
            ));
        }
        let selected_entries = match opts.profile {
            BundleProfile::FullTrees => git_ls_tree_entries(&sib_dir, &sib_commit, |_| true)?,
            BundleProfile::BuildCone => {
                let cargo_toml_bytes = git_show_file(&sib_dir, &sib_commit, "Cargo.toml")
                    .unwrap_or_default();
                let cargo_toml_text = String::from_utf8_lossy(&cargo_toml_bytes);
                let member_prefixes = parse_workspace_member_prefixes(&cargo_toml_text);
                git_ls_tree_entries(&sib_dir, &sib_commit, |p| {
                    include_sibling_path_in_build_cone(p, &member_prefixes)
                })?
            }
        };
        let rec = materialize_git_tree_into_dir(
            &sib_dir,
            &row.lib,
            Some(row.version.clone()),
            &sib_commit,
            &sib_tree,
            &selected_entries,
            &opts.out_dir.join(&row.lib),
            opts,
            &mut running_files,
            &mut running_bytes,
        )?;
        siblings.push(rec);
    }

    let bundle_source_root = compute_bundle_source_root(
        opts.profile.as_str(),
        &lock_hash,
        &lock_blake3,
        &toolchain_blake3,
        &frankensim_rec,
        &siblings,
    );
    let manifest = BundleManifest {
        schema: BUNDLE_SCHEMA.to_string(),
        profile: opts.profile.as_str().to_string(),
        bundle_source_root: bundle_source_root.clone(),
        constellation_lock_hash: lock_hash,
        constellation_lock_blake3: lock_blake3,
        toolchain_channel,
        toolchain_blake3,
        frankensim: frankensim_rec,
        siblings,
    };
    let manifest_json = render_manifest_json(&manifest);
    fs::write(opts.out_dir.join(BUNDLE_MANIFEST_FILE), manifest_json.as_bytes()).map_err(|e| {
        format!(
            "cannot write {}: {e}",
            opts.out_dir.join(BUNDLE_MANIFEST_FILE).display()
        )
    })?;

    let archive_blake3 = if let Some(archive_path) = &opts.archive_path {
        let digest = write_deterministic_tar(
            &opts.out_dir,
            &manifest,
            manifest_json.as_bytes(),
            archive_path,
        )?;
        let sidecar = PathBuf::from(format!("{}.blake3", archive_path.display()));
        let fname = archive_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("bundle.tar");
        fs::write(&sidecar, format!("{digest}  {fname}\n"))
            .map_err(|e| format!("cannot write {}: {e}", sidecar.display()))?;
        Some(digest)
    } else {
        None
    };

    Ok(BundleReceipt {
        bundle_source_root,
        frankensim_commit: manifest.frankensim.git_commit,
        frankensim_source_root: manifest.frankensim.source_root,
        repo_count: 1 + manifest.siblings.len(),
        total_files: running_files,
        total_bytes: running_bytes,
        out_dir: opts.out_dir.clone(),
        archive_path: opts.archive_path.clone(),
        archive_blake3,
    })
}

pub(crate) fn verify_bundle(opts: &VerifyOptions) -> Result<VerifyReceipt, String> {
    let bundle_dir = if opts.input.is_file() {
        let target = opts.extract_to.clone().ok_or_else(|| {
            "verifying a .tar archive requires `--extract-to <empty-dir>`".to_string()
        })?;
        extract_verified_tar(
            &opts.input,
            &target,
            opts.max_file_bytes,
            opts.max_total_bytes,
            opts.max_files,
        )?;
        target
    } else if opts.input.is_dir() {
        opts.input.clone()
    } else {
        return Err(format!(
            "bundle input `{}` is neither a directory nor a .tar archive",
            opts.input.display()
        ));
    };

    let manifest_path = bundle_dir.join(BUNDLE_MANIFEST_FILE);
    let manifest_text = fs::read_to_string(&manifest_path)
        .map_err(|e| format!("cannot read {}: {e}", manifest_path.display()))?;
    let manifest = parse_manifest_json(&manifest_text)?;

    // Ensure no rogue top-level entries exist outside {bundle-manifest.json, frankensim, siblings...}.
    let mut allowed_top = BTreeSet::new();
    allowed_top.insert(BUNDLE_MANIFEST_FILE.to_string());
    allowed_top.insert(manifest.frankensim.name.clone());
    for sib in &manifest.siblings {
        allowed_top.insert(sib.name.clone());
    }
    for entry in fs::read_dir(&bundle_dir)
        .map_err(|e| format!("cannot inspect bundle root {}: {e}", bundle_dir.display()))?
    {
        let entry = entry.map_err(|e| format!("dir read error: {e}"))?;
        let fname = entry.file_name().to_string_lossy().to_string();
        if !allowed_top.contains(&fname) && fname != ".verify-target" {
            return Err(format!(
                "untracked-dirt: unexpected top-level bundle entry `{fname}`"
            ));
        }
    }

    verify_repo_on_disk(&bundle_dir, &manifest.frankensim)?;
    let mut verified_files = manifest.frankensim.file_count;
    let mut verified_bytes = manifest.frankensim.total_bytes;
    for sib in &manifest.siblings {
        verify_repo_on_disk(&bundle_dir, sib)?;
        verified_files += sib.file_count;
        verified_bytes = verified_bytes.saturating_add(sib.total_bytes);
    }

    // Cross-check frankensim/constellation.lock against sibling pins in manifest.
    let bundled_lock_bytes = fs::read(bundle_dir.join("frankensim").join("constellation.lock"))
        .map_err(|e| format!("missing frankensim/constellation.lock in bundle: {e}"))?;
    let actual_lock_blake3 = blake3_hex(&bundled_lock_bytes);
    if actual_lock_blake3 != manifest.constellation_lock_blake3 {
        return Err(format!(
            "constellation-lock-mismatch: bundled lock BLAKE3 {actual_lock_blake3} != {}",
            manifest.constellation_lock_blake3
        ));
    }
    let bundled_lock_text = std::str::from_utf8(&bundled_lock_bytes)
        .map_err(|e| format!("bundled constellation.lock is not UTF-8: {e}"))?;
    let (parsed_lock_hash, mut parsed_rows) = super::parse_lock_rows(bundled_lock_text)?;
    parsed_rows.sort_by(|a, b| a.lib.cmp(&b.lib));
    if parsed_lock_hash != manifest.constellation_lock_hash {
        return Err(format!(
            "constellation-lock-mismatch: lock_hash {parsed_lock_hash} != {}",
            manifest.constellation_lock_hash
        ));
    }
    if parsed_rows.len() != manifest.siblings.len() {
        return Err(format!(
            "constellation-lock-mismatch: {} lock siblings != {} bundled siblings",
            parsed_rows.len(),
            manifest.siblings.len()
        ));
    }
    for (row, sib) in parsed_rows.iter().zip(&manifest.siblings) {
        if row.lib != sib.name || row.git_head != sib.git_commit {
            return Err(format!(
                "pin-mismatch: sibling `{}` bundled commit `{}` != lock pin `{}`",
                row.lib, sib.git_commit, row.git_head
            ));
        }
    }

    // Cross-check rust-toolchain.toml digest.
    let bundled_tc = fs::read(bundle_dir.join("frankensim").join("rust-toolchain.toml"))
        .map_err(|e| format!("missing frankensim/rust-toolchain.toml in bundle: {e}"))?;
    if blake3_hex(&bundled_tc) != manifest.toolchain_blake3 {
        return Err("toolchain-mismatch: bundled rust-toolchain.toml BLAKE3 mismatch".to_string());
    }

    // Recompute combined bundle_source_root.
    let recomputed_bundle_root = compute_bundle_source_root(
        &manifest.profile,
        &manifest.constellation_lock_hash,
        &manifest.constellation_lock_blake3,
        &manifest.toolchain_blake3,
        &manifest.frankensim,
        &manifest.siblings,
    );
    if recomputed_bundle_root != manifest.bundle_source_root {
        return Err(format!(
            "bundle-root-mismatch: recomputed {recomputed_bundle_root} != declared {}",
            manifest.bundle_source_root
        ));
    }
    if let Some(expected) = &opts.expected_root {
        if expected != &recomputed_bundle_root {
            return Err(format!(
                "expected-root-mismatch: expected {expected} != verified {recomputed_bundle_root}"
            ));
        }
    }

    if opts.check_toolchain {
        check_host_toolchain(&manifest.toolchain_channel)?;
    }

    if let Some(crate_name) = &opts.offline_check_crate {
        run_bounded_offline_cargo_check(&bundle_dir, crate_name, opts.max_log_bytes)?;
    }

    Ok(VerifyReceipt {
        bundle_source_root: recomputed_bundle_root,
        verified_dir: bundle_dir,
        repo_count: 1 + manifest.siblings.len(),
        verified_files,
        verified_bytes,
        toolchain_checked: opts.check_toolchain,
        offline_crate_checked: opts.offline_check_crate.clone(),
    })
}

pub(crate) fn run_bundle_cli(root: &Path, args: &[String]) -> Result<String, String> {
    let mut out_dir: Option<PathBuf> = None;
    let mut archive_path: Option<PathBuf> = None;
    let mut rev = "HEAD".to_string();
    let mut profile = BundleProfile::BuildCone;
    let mut siblings_root: Option<PathBuf> = None;
    let mut max_file_bytes = DEFAULT_MAX_FILE_BYTES;
    let mut max_total_bytes = DEFAULT_MAX_TOTAL_BYTES;
    let mut max_files = DEFAULT_MAX_FILES;

    let mut idx = 0usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--out" => {
                idx += 1;
                out_dir = Some(PathBuf::from(
                    args.get(idx).ok_or("--out requires a directory path")?,
                ));
            }
            "--archive" => {
                idx += 1;
                archive_path = Some(PathBuf::from(
                    args.get(idx).ok_or("--archive requires a .tar file path")?,
                ));
            }
            "--rev" => {
                idx += 1;
                rev = args
                    .get(idx)
                    .ok_or("--rev requires a git commit or ref")?
                    .clone();
            }
            "--profile" => {
                idx += 1;
                profile = BundleProfile::parse(
                    args.get(idx).ok_or("--profile requires build-cone|full-trees")?,
                )?;
            }
            "--siblings-root" => {
                idx += 1;
                siblings_root = Some(PathBuf::from(
                    args.get(idx)
                        .ok_or("--siblings-root requires a directory path")?,
                ));
            }
            "--max-file-bytes" => {
                idx += 1;
                max_file_bytes = args
                    .get(idx)
                    .ok_or("--max-file-bytes requires an integer")?
                    .parse()
                    .map_err(|_| "--max-file-bytes must be a positive integer")?;
            }
            "--max-total-bytes" => {
                idx += 1;
                max_total_bytes = args
                    .get(idx)
                    .ok_or("--max-total-bytes requires an integer")?
                    .parse()
                    .map_err(|_| "--max-total-bytes must be a positive integer")?;
            }
            "--max-files" => {
                idx += 1;
                max_files = args
                    .get(idx)
                    .ok_or("--max-files requires an integer")?
                    .parse()
                    .map_err(|_| "--max-files must be a positive integer")?;
            }
            other => {
                return Err(format!(
                    "unknown bundle-constellation flag {other:?}; use --out <dir> [--archive <out.tar>] [--rev <rev>] [--profile build-cone|full-trees]"
                ));
            }
        }
        idx += 1;
    }

    let out_dir = out_dir.ok_or("bundle-constellation requires `--out <dir>`")?;
    let receipt = build_bundle(
        root,
        &BundleOptions {
            out_dir,
            archive_path,
            rev,
            profile,
            siblings_root,
            max_file_bytes,
            max_total_bytes,
            max_files,
        },
    )?;

    let mut json = String::new();
    json.push_str("{\"status\":\"ok\",\"command\":\"bundle-constellation\",\"bundle_source_root\":");
    json_str(&mut json, &receipt.bundle_source_root);
    json.push_str(",\"frankensim_commit\":");
    json_str(&mut json, &receipt.frankensim_commit);
    json.push_str(",\"frankensim_source_root\":");
    json_str(&mut json, &receipt.frankensim_source_root);
    let _ = write!(
        json,
        ",\"repo_count\":{},\"total_files\":{},\"total_bytes\":{},\"out_dir\":",
        receipt.repo_count, receipt.total_files, receipt.total_bytes
    );
    json_str(&mut json, &receipt.out_dir.to_string_lossy());
    if let (Some(ap), Some(ab)) = (&receipt.archive_path, &receipt.archive_blake3) {
        json.push_str(",\"archive_path\":");
        json_str(&mut json, &ap.to_string_lossy());
        json.push_str(",\"archive_blake3\":");
        json_str(&mut json, ab);
    }
    json.push('}');
    Ok(json)
}

pub(crate) fn run_verify_cli(args: &[String]) -> Result<String, String> {
    let input = PathBuf::from(
        args.first()
            .ok_or("verify-constellation-bundle requires `<bundle-dir-or-tar>`")?,
    );
    let mut extract_to: Option<PathBuf> = None;
    let mut expected_root: Option<String> = None;
    let mut check_toolchain = false;
    let mut offline_check_crate: Option<String> = None;
    let mut max_file_bytes = DEFAULT_MAX_FILE_BYTES;
    let mut max_total_bytes = DEFAULT_MAX_TOTAL_BYTES;
    let mut max_files = DEFAULT_MAX_FILES;
    let mut max_log_bytes = DEFAULT_MAX_LOG_BYTES;

    let mut idx = 1usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--extract-to" => {
                idx += 1;
                extract_to = Some(PathBuf::from(
                    args.get(idx).ok_or("--extract-to requires a directory path")?,
                ));
            }
            "--expected-root" => {
                idx += 1;
                expected_root = Some(
                    args.get(idx)
                        .ok_or("--expected-root requires a 64-hex BLAKE3 digest")?
                        .clone(),
                );
            }
            "--check-toolchain" => {
                check_toolchain = true;
            }
            "--offline-check-crate" => {
                idx += 1;
                offline_check_crate = Some(
                    args.get(idx)
                        .ok_or("--offline-check-crate requires a crate name")?
                        .clone(),
                );
            }
            "--max-file-bytes" => {
                idx += 1;
                max_file_bytes = args
                    .get(idx)
                    .ok_or("--max-file-bytes requires an integer")?
                    .parse()
                    .map_err(|_| "--max-file-bytes must be a positive integer")?;
            }
            "--max-total-bytes" => {
                idx += 1;
                max_total_bytes = args
                    .get(idx)
                    .ok_or("--max-total-bytes requires an integer")?
                    .parse()
                    .map_err(|_| "--max-total-bytes must be a positive integer")?;
            }
            "--max-files" => {
                idx += 1;
                max_files = args
                    .get(idx)
                    .ok_or("--max-files requires an integer")?
                    .parse()
                    .map_err(|_| "--max-files must be a positive integer")?;
            }
            "--max-log-bytes" => {
                idx += 1;
                max_log_bytes = args
                    .get(idx)
                    .ok_or("--max-log-bytes requires an integer")?
                    .parse()
                    .map_err(|_| "--max-log-bytes must be a positive integer")?;
            }
            other => {
                return Err(format!("unknown verify-constellation-bundle flag {other:?}"));
            }
        }
        idx += 1;
    }

    let receipt = verify_bundle(&VerifyOptions {
        input,
        extract_to,
        expected_root,
        check_toolchain,
        offline_check_crate,
        max_file_bytes,
        max_total_bytes,
        max_files,
        max_log_bytes,
    })?;

    let mut json = String::new();
    json.push_str(
        "{\"status\":\"ok\",\"command\":\"verify-constellation-bundle\",\"bundle_source_root\":",
    );
    json_str(&mut json, &receipt.bundle_source_root);
    json.push_str(",\"verified_dir\":");
    json_str(&mut json, &receipt.verified_dir.to_string_lossy());
    let _ = write!(
        json,
        ",\"repo_count\":{},\"verified_files\":{},\"verified_bytes\":{},\"toolchain_checked\":{}",
        receipt.repo_count,
        receipt.verified_files,
        receipt.verified_bytes,
        receipt.toolchain_checked
    );
    if let Some(c) = &receipt.offline_crate_checked {
        json.push_str(",\"offline_crate_checked\":");
        json_str(&mut json, c);
    }
    json.push('}');
    Ok(json)
}

#[cfg(test)]
mod tests {
    use super::*;
    use frankensim_constellation_writers::constellation_lock_writer::{
        ConstellationEntry, render_lockfile,
    };

    fn run_git(repo: &Path, args: &[&str]) -> String {
        let out = sanitized_git_command(repo, args)
            .env("GIT_AUTHOR_NAME", "FrankenSim Test")
            .env("GIT_AUTHOR_EMAIL", "test@frankensim.invalid")
            .env("GIT_COMMITTER_NAME", "FrankenSim Test")
            .env("GIT_COMMITTER_EMAIL", "test@frankensim.invalid")
            .env("GIT_AUTHOR_DATE", "2026-07-23T00:00:00Z")
            .env("GIT_COMMITTER_DATE", "2026-07-23T00:00:00Z")
            .output()
            .expect("git runs");
        assert!(
            out.status.success(),
            "git {:?} in {} failed: {}",
            args,
            repo.display(),
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    }

    fn init_mini_constellation(base: &Path) -> (PathBuf, String) {
        let sib_names = [
            "asupersync",
            "franken_networkx",
            "franken_numpy",
            "frankenpandas",
            "frankenscipy",
            "frankensqlite",
            "frankentorch",
        ];
        let mut entries = Vec::with_capacity(sib_names.len());
        let mut pinned_asupersync_head = String::new();

        for &name in &sib_names {
            let sib_dir = base.join(name);
            fs::create_dir_all(sib_dir.join("src")).expect("sib dir");
            fs::write(
                sib_dir.join("Cargo.toml"),
                format!(
                    "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n"
                ),
            )
            .expect("sib cargo");
            fs::write(sib_dir.join("src/lib.rs"), "pub fn val() -> u32 { 42 }\n")
                .expect("sib lib");
            fs::create_dir_all(sib_dir.join("tests")).expect("sib tests");
            fs::write(sib_dir.join("tests/big.dat"), "excluded-from-build-cone\n")
                .expect("sib test");
            run_git(&sib_dir, &["init", "-b", "main"]);
            run_git(&sib_dir, &["add", "."]);
            run_git(&sib_dir, &["commit", "-m", "initial pinned sibling"]);
            let pinned_head = run_git(&sib_dir, &["rev-parse", "HEAD"]);
            if name == "asupersync" {
                pinned_asupersync_head = pinned_head.clone();
            }

            // Advance ambient HEAD AND add dirty untracked files so we prove
            // the bundler NEVER reads ambient HEAD or working-tree dirt!
            fs::write(sib_dir.join("src/lib.rs"), "pub fn val() -> u32 { 999 }\n")
                .expect("head move");
            run_git(&sib_dir, &["add", "src/lib.rs"]);
            run_git(&sib_dir, &["commit", "-m", "unpinned ambient HEAD advance"]);
            fs::write(sib_dir.join("DIRTY_UNTRACKED.txt"), "dirt").expect("dirt");

            entries.push(ConstellationEntry {
                lib: name.to_string(),
                dir: PathBuf::from("/author-machine/projects").join(name),
                version: "0.1.0".to_string(),
                git_head: pinned_head,
                remote: format!("https://example.invalid/{name}.git"),
            });
        }

        let fs_dir = base.join("frankensim");
        fs::create_dir_all(fs_dir.join("crates/mini-leaf/src")).expect("fs dir");
        fs::write(
            fs_dir.join("Cargo.toml"),
            "[workspace]\nresolver = \"3\"\nmembers = [\"crates/mini-leaf\"]\n",
        )
        .expect("fs cargo");
        fs::write(
            fs_dir.join("crates/mini-leaf/Cargo.toml"),
            "[package]\nname = \"mini-leaf\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[dependencies]\nasupersync = { path = \"../../../asupersync\" }\n",
        )
        .expect("leaf cargo");
        fs::write(
            fs_dir.join("crates/mini-leaf/src/lib.rs"),
            "pub fn answer() -> u32 { asupersync::val() }\n",
        )
        .expect("leaf lib");
        fs::write(
            fs_dir.join("rust-toolchain.toml"),
            "[toolchain]\nchannel = \"nightly-2026-01-01\"\n",
        )
        .expect("toolchain");
        fs::write(
            fs_dir.join("Cargo.lock"),
            "# This file is automatically @generated by Cargo.\n# It is not intended for manual editing.\nversion = 4\n\n[[package]]\nname = \"asupersync\"\nversion = \"0.1.0\"\n\n[[package]]\nname = \"mini-leaf\"\nversion = \"0.1.0\"\ndependencies = [\n \"asupersync\",\n]\n",
        )
        .expect("cargo lock");

        let lock_hash = super::super::fnv1a64(super::super::lock_identity(&entries).as_bytes());
        let lock_json = render_lockfile(&entries, lock_hash);
        fs::write(fs_dir.join("constellation.lock"), lock_json).expect("lock");
        run_git(&fs_dir, &["init", "-b", "main"]);
        run_git(&fs_dir, &["add", "."]);
        run_git(&fs_dir, &["commit", "-m", "initial frankensim"]);

        // Add uncommitted working-tree dirt in frankensim too!
        fs::write(fs_dir.join("crates/mini-leaf/src/lib.rs"), "DIRTY WORKING TREE").expect("dirty");
        fs::write(fs_dir.join("UNTRACKED_JUNK.tmp"), "junk").expect("junk");

        (fs_dir, pinned_asupersync_head)
    }

    #[test]
    fn constellation_bundle_is_relocation_invariant_dirt_free_pin_bound_and_tamper_evident() {
        let base = std::env::temp_dir().join(format!(
            "frankensim-bundle-unit-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let loc_a = base.join("checkout_alpha");
        let loc_b = base.join("checkout_beta_relocated");
        let (fs_a, pinned_sib_head) = init_mini_constellation(&loc_a);
        let (fs_b, _) = init_mini_constellation(&loc_b);

        let out_a = base.join("bundle_a");
        let tar_a = base.join("bundle_a.tar");
        let rec_a = build_bundle(
            &fs_a,
            &BundleOptions {
                out_dir: out_a.clone(),
                archive_path: Some(tar_a.clone()),
                rev: "HEAD".to_string(),
                profile: BundleProfile::BuildCone,
                siblings_root: None,
                max_file_bytes: DEFAULT_MAX_FILE_BYTES,
                max_total_bytes: DEFAULT_MAX_TOTAL_BYTES,
                max_files: DEFAULT_MAX_FILES,
            },
        )
        .expect("bundle A builds");

        let out_b = base.join("bundle_b");
        let tar_b = base.join("bundle_b.tar");
        let rec_b = build_bundle(
            &fs_b,
            &BundleOptions {
                out_dir: out_b.clone(),
                archive_path: Some(tar_b.clone()),
                rev: "HEAD".to_string(),
                profile: BundleProfile::BuildCone,
                siblings_root: None,
                max_file_bytes: DEFAULT_MAX_FILE_BYTES,
                max_total_bytes: DEFAULT_MAX_TOTAL_BYTES,
                max_files: DEFAULT_MAX_FILES,
            },
        )
        .expect("bundle B builds");

        // 1. Relocation invariance: identical source root AND bit-identical tar BLAKE3!
        assert_eq!(rec_a.bundle_source_root, rec_b.bundle_source_root);
        assert_eq!(rec_a.archive_blake3, rec_b.archive_blake3);
        assert_eq!(rec_a.repo_count, 8);

        // 2. Pinned revision bound (NOT ambient HEAD), working-tree dirt absent!
        let bundled_sib_lib = fs::read_to_string(out_a.join("asupersync/src/lib.rs")).expect("sib");
        assert!(
            bundled_sib_lib.contains("42"),
            "bundle must hold pinned sibling commit (42), NOT ambient HEAD (999): {bundled_sib_lib}"
        );
        assert!(!out_a.join("asupersync/DIRTY_UNTRACKED.txt").exists());
        assert!(!out_a.join("asupersync/tests/big.dat").exists());
        assert!(!out_a.join("frankensim/UNTRACKED_JUNK.tmp").exists());
        let bundled_fs_lib =
            fs::read_to_string(out_a.join("frankensim/crates/mini-leaf/src/lib.rs")).expect("fs");
        assert!(bundled_fs_lib.contains("asupersync::val()"));
        assert!(
            fs::read_to_string(out_a.join(BUNDLE_MANIFEST_FILE))
                .expect("manifest")
                .contains(&pinned_sib_head)
        );

        // 3. Clean-room tar extraction + verification passes and matches expected root!
        let extracted = base.join("clean_room_extract");
        let v_ok = verify_bundle(&VerifyOptions {
            input: tar_a.clone(),
            extract_to: Some(extracted.clone()),
            expected_root: Some(rec_a.bundle_source_root.clone()),
            check_toolchain: false,
            offline_check_crate: Some("mini-leaf".to_string()),
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
            max_total_bytes: DEFAULT_MAX_TOTAL_BYTES,
            max_files: DEFAULT_MAX_FILES,
            max_log_bytes: DEFAULT_MAX_LOG_BYTES,
        })
        .expect("clean-room tar verify + offline cargo check passes");
        assert_eq!(v_ok.bundle_source_root, rec_a.bundle_source_root);

        // 4. Negative control: mutated source byte fails closed.
        fs::write(
            extracted.join("asupersync/src/lib.rs"),
            "pub fn val() -> u32 { 43 }\n",
        )
        .expect("mutate");
        let err_mut = verify_bundle(&VerifyOptions {
            input: extracted.clone(),
            extract_to: None,
            expected_root: None,
            check_toolchain: false,
            offline_check_crate: None,
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
            max_total_bytes: DEFAULT_MAX_TOTAL_BYTES,
            max_files: DEFAULT_MAX_FILES,
            max_log_bytes: DEFAULT_MAX_LOG_BYTES,
        })
        .expect_err("mutated file must fail");
        assert!(err_mut.contains("tampered-source"), "{err_mut}");

        // Restore and test injected untracked dirt fails closed.
        fs::write(
            extracted.join("asupersync/src/lib.rs"),
            "pub fn val() -> u32 { 42 }\n",
        )
        .expect("restore");
        fs::write(extracted.join("asupersync/rogue.rs"), "evil").expect("inject");
        let err_dirt = verify_bundle(&VerifyOptions {
            input: extracted.clone(),
            extract_to: None,
            expected_root: None,
            check_toolchain: false,
            offline_check_crate: None,
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
            max_total_bytes: DEFAULT_MAX_TOTAL_BYTES,
            max_files: DEFAULT_MAX_FILES,
            max_log_bytes: DEFAULT_MAX_LOG_BYTES,
        })
        .expect_err("injected file must fail");
        assert!(err_dirt.contains("untracked-dirt"), "{err_dirt}");

        // 5. Negative control: corrupt tar byte fails checksum check.
        let mut corrupt_tar = fs::read(&tar_a).expect("read tar");
        corrupt_tar[10] ^= 0xff;
        let corrupt_tar_path = base.join("corrupt.tar");
        fs::write(&corrupt_tar_path, &corrupt_tar).expect("write corrupt tar");
        let err_corrupt = verify_bundle(&VerifyOptions {
            input: corrupt_tar_path,
            extract_to: Some(base.join("extract_corrupt")),
            expected_root: None,
            check_toolchain: false,
            offline_check_crate: None,
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
            max_total_bytes: DEFAULT_MAX_TOTAL_BYTES,
            max_files: DEFAULT_MAX_FILES,
            max_log_bytes: DEFAULT_MAX_LOG_BYTES,
        })
        .expect_err("corrupt tar must fail");
        assert!(err_corrupt.contains("corrupt-archive"), "{err_corrupt}");

        // 6. Negative control: path-escape tar entry (`../evil.txt`) fails closed.
        let escape_tar_path = base.join("escape.tar");
        let mut esc_hdr = build_ustar_header("../evil.txt", 0o644, 4, b'0', "").expect("hdr");
        let cksum: u64 = esc_hdr
            .iter()
            .enumerate()
            .map(|(i, &b)| {
                if (148..156).contains(&i) {
                    u64::from(b' ')
                } else {
                    u64::from(b)
                }
            })
            .sum();
        esc_hdr[148..156].copy_from_slice(format!("{cksum:06o}\0 ").as_bytes());
        let mut esc_bytes = Vec::new();
        esc_bytes.extend_from_slice(&esc_hdr);
        let mut payload_blk = [0u8; 512];
        payload_blk[..4].copy_from_slice(b"evil");
        esc_bytes.extend_from_slice(&payload_blk);
        esc_bytes.extend_from_slice(&[0u8; 1024]);
        fs::write(&escape_tar_path, &esc_bytes).expect("write escape tar");
        let err_esc = verify_bundle(&VerifyOptions {
            input: escape_tar_path,
            extract_to: Some(base.join("extract_escape")),
            expected_root: None,
            check_toolchain: false,
            offline_check_crate: None,
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
            max_total_bytes: DEFAULT_MAX_TOTAL_BYTES,
            max_files: DEFAULT_MAX_FILES,
            max_log_bytes: DEFAULT_MAX_LOG_BYTES,
        })
        .expect_err("path-escape tar must fail");
        assert!(err_esc.contains("path-escape"), "{err_esc}");

        // 7. Negative control: resource cap overflow produces bounded refusal.
        let err_cap = build_bundle(
            &fs_a,
            &BundleOptions {
                out_dir: base.join("cap_out"),
                archive_path: None,
                rev: "HEAD".to_string(),
                profile: BundleProfile::BuildCone,
                siblings_root: None,
                max_file_bytes: 10,
                max_total_bytes: DEFAULT_MAX_TOTAL_BYTES,
                max_files: DEFAULT_MAX_FILES,
            },
        )
        .expect_err("small file cap must fail");
        assert!(err_cap.contains("resource-cap-exceeded"), "{err_cap}");

        // 8. Negative control: toolchain channel mismatch refuses cleanly.
        let err_tc = check_host_toolchain("nightly-1999-01-01").expect_err("wrong nightly");
        assert!(err_tc.contains("toolchain-mismatch"), "{err_tc}");
    }
}
