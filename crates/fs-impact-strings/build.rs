//! Compile-time provenance capture for `build_attestation()` (Artifact M6).
#![forbid(unsafe_code)]

use std::env;
use std::path::Path;
use std::process::Command;

fn run_capture(program: &str, args: &[&str], dir: &Path) -> Option<String> {
    let out = Command::new(program).args(args).current_dir(dir).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8(out.stdout).ok()?;
    let trimmed = s.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn main() {
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| ".".to_string());
    let dir = Path::new(&manifest_dir);
    println!("cargo:rerun-if-changed=Cargo.lock");
    println!("cargo:rerun-if-env-changed=FRANKENSIM_GIT_HEAD");
    println!("cargo:rerun-if-env-changed=FRANKENSIM_CARGO_LOCK_BLAKE3");
    println!("cargo:rerun-if-env-changed=FRANKENSIM_BUILT_AT_UTC");

    let git_head = env::var("FRANKENSIM_GIT_HEAD")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| run_capture("git", &["rev-parse", "HEAD"], dir))
        .unwrap_or_else(|| "unknown".to_string());

    let lock_blake3 = env::var("FRANKENSIM_CARGO_LOCK_BLAKE3")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| run_capture("b3sum", &["--no-names", "Cargo.lock"], dir))
        .unwrap_or_else(|| "unavailable".to_string());

    let built_at_utc = env::var("FRANKENSIM_BUILT_AT_UTC")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| run_capture("date", &["-u", "+%Y-%m-%dT%H:%M:%SZ"], dir))
        .unwrap_or_else(|| "1970-01-01T00:00:00Z".to_string());

    let mut features = Vec::new();
    for (k, _) in env::vars() {
        if let Some(feat) = k.strip_prefix("CARGO_FEATURE_") {
            features.push(feat.to_ascii_lowercase().replace('_', "-"));
        }
    }
    features.sort();
    let feature_set = if features.is_empty() {
        "default".to_string()
    } else {
        features.join(",")
    };

    println!("cargo:rustc-env=FRANKENSIM_BUILD_GIT_HEAD={git_head}");
    println!("cargo:rustc-env=FRANKENSIM_BUILD_LOCK_BLAKE3={lock_blake3}");
    println!("cargo:rustc-env=FRANKENSIM_BUILD_AT_UTC={built_at_utc}");
    println!("cargo:rustc-env=FRANKENSIM_BUILD_FEATURE_SET={feature_set}");
}
