//! Compile-time pinning metadata capture for `frankensim --version --json` (WI-FS-086).
//!
//! Resolution order for git source identity (`commit`, `dirty`, `source_provenance`):
//! 1. Explicit controller-provided environment variables `FRANKENSIM_BUILD_COMMIT`
//!    and `FRANKENSIM_BUILD_DIRTY` (used when building remotely through RCH where
//!    `.git/` is excluded from transfer, or from a pinned export manifest). Both
//!    must be supplied together and strictly validated; partial or malformed
//!    values fail the build rather than baking invalid pinning data.
//! 2. Local `.git` inspection (`git rev-parse --verify --quiet HEAD` and
//!    `git status --porcelain`) at the workspace root.
//! 3. Honest fallback when neither is available: `commit = "unknown"`,
//!    `dirty = "unknown"` (rendered as JSON `null`), `source_provenance = "unavailable"`.
//!    No commit hash or dirty flag is ever fabricated.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[allow(dead_code)]
#[path = "src/json_read.rs"]
mod json_read;

mod kitchen_tables_build;

fn main() {
    println!("cargo:rerun-if-env-changed=FRANKENSIM_BUILD_COMMIT");
    println!("cargo:rerun-if-env-changed=FRANKENSIM_BUILD_DIRTY");
    println!("cargo:rerun-if-changed=Cargo.toml");

    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf);

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    kitchen_tables_build::generate_kitchen_tables(
        workspace_root
            .as_deref()
            .expect("fs-cli sits two directories below repo root"),
        &out_dir,
    );

    let (commit, dirty, source_provenance) = resolve_source_identity(workspace_root.as_deref());
    let toolchain = resolve_rustc_version();
    let toolchain_channel = workspace_root
        .as_deref()
        .and_then(resolve_toolchain_channel)
        .unwrap_or_default();
    let target = env::var("TARGET").expect("TARGET set by Cargo");
    let profile = env::var("PROFILE").expect("PROFILE set by Cargo");
    let opt_level = env::var("OPT_LEVEL").expect("OPT_LEVEL set by Cargo");
    let features = resolve_enabled_features(&manifest_dir);

    println!("cargo:rustc-env=FRANKENSIM_VERSION_COMMIT={commit}");
    println!("cargo:rustc-env=FRANKENSIM_VERSION_DIRTY={dirty}");
    println!("cargo:rustc-env=FRANKENSIM_VERSION_SOURCE_PROVENANCE={source_provenance}");
    println!("cargo:rustc-env=FRANKENSIM_VERSION_TOOLCHAIN={toolchain}");
    println!("cargo:rustc-env=FRANKENSIM_VERSION_TOOLCHAIN_CHANNEL={toolchain_channel}");
    println!("cargo:rustc-env=FRANKENSIM_VERSION_TARGET={target}");
    println!("cargo:rustc-env=FRANKENSIM_VERSION_PROFILE={profile}");
    println!("cargo:rustc-env=FRANKENSIM_VERSION_OPT_LEVEL={opt_level}");
    println!("cargo:rustc-env=FRANKENSIM_VERSION_FEATURES={features}");
}

fn is_valid_git_oid(value: &str) -> bool {
    (value.len() == 40 || value.len() == 64)
        && value
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

fn non_empty_env(name: &str) -> Option<String> {
    env::var(name).ok().and_then(|raw| {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_owned())
        }
    })
}

fn resolve_source_identity(workspace_root: Option<&Path>) -> (String, String, &'static str) {
    let env_commit = non_empty_env("FRANKENSIM_BUILD_COMMIT");
    let env_dirty = non_empty_env("FRANKENSIM_BUILD_DIRTY");

    match (env_commit, env_dirty) {
        (Some(commit), Some(dirty)) => {
            assert!(
                is_valid_git_oid(&commit),
                "FRANKENSIM_BUILD_COMMIT must be a 40- or 64-char lowercase hex git OID, got `{commit}`"
            );
            assert!(
                dirty == "true" || dirty == "false",
                "FRANKENSIM_BUILD_DIRTY must be `true` or `false`, got `{dirty}`"
            );
            return (commit, dirty, "env");
        }
        (Some(_), None) | (None, Some(_)) => {
            panic!(
                "FRANKENSIM_BUILD_COMMIT and FRANKENSIM_BUILD_DIRTY must either both be set or both be unset"
            );
        }
        (None, None) => {}
    }

    if let Some(root) = workspace_root
        && let Some((commit, dirty)) = probe_git(root)
    {
        return (commit, dirty, "git");
    }

    ("unknown".to_owned(), "unknown".to_owned(), "unavailable")
}

fn git_command(workspace_root: &Path) -> Command {
    let mut cmd = Command::new("git");
    cmd.env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .arg("-C")
        .arg(workspace_root);
    cmd
}

fn probe_git(workspace_root: &Path) -> Option<(String, String)> {
    let git_entry = workspace_root.join(".git");
    if !git_entry.exists() {
        return None;
    }

    let git_dir = resolve_git_dir(&git_entry);
    let common_dir = resolve_git_common_dir(workspace_root).or_else(|| git_dir.clone());
    if let Some(dir) = git_dir.as_deref() {
        emit_git_rerun_hints(dir, common_dir.as_deref().unwrap_or(dir));
    }

    let head = git_command(workspace_root)
        .args(["rev-parse", "--verify", "--quiet", "HEAD"])
        .output()
        .ok()?;
    if !head.status.success() {
        return None;
    }
    let commit = String::from_utf8(head.stdout).ok()?.trim().to_owned();
    if !is_valid_git_oid(&commit) {
        return None;
    }

    let status = git_command(workspace_root)
        .args(["status", "--porcelain"])
        .output()
        .ok()?;
    if !status.status.success() {
        return None;
    }
    let dirty = if status.stdout.is_empty() {
        "false"
    } else {
        "true"
    };
    Some((commit, dirty.to_owned()))
}

fn resolve_git_common_dir(workspace_root: &Path) -> Option<PathBuf> {
    let output = git_command(workspace_root)
        .args(["rev-parse", "--git-common-dir"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let raw = String::from_utf8(output.stdout).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let candidate = Path::new(trimmed);
    if candidate.is_absolute() {
        Some(candidate.to_path_buf())
    } else {
        Some(workspace_root.join(candidate))
    }
}

fn resolve_git_dir(git_entry: &Path) -> Option<PathBuf> {
    if git_entry.is_dir() {
        return Some(git_entry.to_path_buf());
    }
    let text = fs::read_to_string(git_entry).ok()?;
    let rel = text.trim().strip_prefix("gitdir:")?.trim();
    let candidate = Path::new(rel);
    if candidate.is_absolute() {
        Some(candidate.to_path_buf())
    } else {
        Some(git_entry.parent()?.join(candidate))
    }
}

fn emit_git_rerun_hints(git_dir: &Path, common_dir: &Path) {
    let head_path = git_dir.join("HEAD");
    if head_path.exists() {
        println!("cargo:rerun-if-changed={}", head_path.display());
        if let Ok(head_contents) = fs::read_to_string(&head_path)
            && let Some(reference) = head_contents.trim().strip_prefix("ref:")
        {
            let ref_path = common_dir.join(reference.trim());
            if ref_path.exists() {
                println!("cargo:rerun-if-changed={}", ref_path.display());
            }
            if let Some(parent) = ref_path.parent()
                && parent.exists()
            {
                println!("cargo:rerun-if-changed={}", parent.display());
            }
        }
    }
    let index_path = git_dir.join("index");
    if index_path.exists() {
        println!("cargo:rerun-if-changed={}", index_path.display());
    }
    let packed_refs = common_dir.join("packed-refs");
    if packed_refs.exists() {
        println!("cargo:rerun-if-changed={}", packed_refs.display());
    }
    // Cargo stops watching working-tree files once any `rerun-if-*` directive
    // is emitted, which would otherwise cache a stale `dirty` flag across
    // unstaged edits or new untracked files. On `.git` builds only (env-pinned
    // builds stay cached via `rerun-if-env-changed`), point at a nonexistent
    // sentinel so Cargo always re-probes `git status --porcelain`.
    let always_recheck = git_dir.join(".frankensim-version-dirty-recheck-sentinel");
    if !always_recheck.exists() {
        println!("cargo:rerun-if-changed={}", always_recheck.display());
    }
}

fn resolve_rustc_version() -> String {
    let rustc = env::var_os("RUSTC").expect("RUSTC set by Cargo");
    let output = Command::new(rustc)
        .arg("--version")
        .output()
        .expect("failed to execute RUSTC --version");
    assert!(
        output.status.success(),
        "RUSTC --version failed with status {}",
        output.status
    );
    let version = String::from_utf8(output.stdout)
        .expect("RUSTC --version output must be valid UTF-8")
        .trim()
        .to_owned();
    assert!(!version.is_empty(), "RUSTC --version produced empty output");
    version
}

fn resolve_toolchain_channel(workspace_root: &Path) -> Option<String> {
    let path = workspace_root.join("rust-toolchain.toml");
    if !path.exists() {
        return None;
    }
    println!("cargo:rerun-if-changed={}", path.display());
    let contents = fs::read_to_string(&path).ok()?;
    for line in contents.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("channel") {
            let rest = rest.trim_start();
            if let Some(rest) = rest.strip_prefix('=') {
                let value = rest.trim();
                if let Some(unquoted) = value
                    .strip_prefix('"')
                    .and_then(|inner| inner.strip_suffix('"'))
                    && !unquoted.is_empty()
                {
                    return Some(unquoted.to_owned());
                }
            }
        }
    }
    None
}

fn declared_feature_names(manifest_dir: &Path) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    let Ok(contents) = fs::read_to_string(manifest_dir.join("Cargo.toml")) else {
        return map;
    };
    let mut in_features = false;
    for raw_line in contents.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            in_features = line == "[features]";
            continue;
        }
        if in_features && let Some((key, _)) = line.split_once('=') {
            let name = key.trim().trim_matches('"');
            if !name.is_empty() && name != "default" {
                let env_suffix = name.to_ascii_uppercase().replace('-', "_");
                map.insert(env_suffix, name.to_owned());
            }
        }
    }
    map
}

fn resolve_enabled_features(manifest_dir: &Path) -> String {
    let declared = declared_feature_names(manifest_dir);
    let mut enabled = BTreeSet::new();
    for (key, _) in env::vars() {
        if let Some(suffix) = key.strip_prefix("CARGO_FEATURE_") {
            if suffix == "DEFAULT" {
                continue;
            }
            if let Some(exact) = declared.get(suffix) {
                enabled.insert(exact.clone());
            } else {
                enabled.insert(suffix.to_ascii_lowercase().replace('_', "-"));
            }
        }
    }
    enabled.into_iter().collect::<Vec<_>>().join(",")
}
