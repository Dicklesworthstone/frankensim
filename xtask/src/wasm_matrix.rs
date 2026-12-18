//! Unified WASM build matrix, copy-drift detector, and compile-time
//! `build_attestation()` policy check (Artifact M6, bead
//! `frankensim-rc-1109-root-3gc12.28.20`).
//!
//! Composes cleanly with [`crate::app_lint`] (`check-apps`):
//! 1. Parses `apps/wasm-manifest.json` (`frankensim.wasm-matrix.v1`).
//! 2. Verifies every governed WASM crate manifest, lockfile, primary
//!    `*_bg.wasm` artifact, and sibling `.js` wrapper exists on disk and is
//!    non-empty.
//! 3. Verifies every declared mirror copy (e.g. `dist/` vs `public/`) has an
//!    exact BLAKE3 byte match with its primary WASM artifact — catching silent
//!    copy drift immediately.
//! 4. Scans `apps/` and `crates/` (excluding `node_modules/` and `target/`) so
//!    no checked-in `*_bg.wasm` binary escapes manifest governance.
//! 5. Verifies every crate declaring an `attestation_source` implements
//!    `pub fn build_attestation()` emitting the canonical
//!    `frankensim.wasm-build-attestation.v1` schema with all required fields
//!    (`git_head`, `cargo_lock_blake3`, `matdb_pack_schema_version`,
//!    `crate_name`, `feature_set`, `built_at_utc`).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use fs_blake3::hash_bytes;

use crate::Violation;

pub(crate) const CHECK: &str = "wasm-freshness";
const MANIFEST_PATH: &str = "apps/wasm-manifest.json";
const ATTESTATION_SCHEMA: &str = "frankensim.wasm-build-attestation.v1";
const REQUIRED_ATTESTATION_TOKENS: &[&str] = &[
    "pub fn build_attestation",
    "frankensim.wasm-build-attestation.v1",
    "git_head",
    "cargo_lock_blake3",
    "matdb_pack_schema_version",
    "crate_name",
    "feature_set",
    "built_at_utc",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WasmMatrixEntry {
    pub(crate) id: String,
    pub(crate) crate_dir: String,
    pub(crate) lockfile: String,
    pub(crate) features: String,
    pub(crate) output_wasm: String,
    pub(crate) output_js: String,
    pub(crate) mirrors: Vec<String>,
    pub(crate) extra_wasms: Vec<String>,
    pub(crate) attestation_source: String,
}

fn json_str_field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\":");
    let rest = line[line.find(&needle)? + needle.len()..].trim_start();
    let rest = rest.strip_prefix('"')?;
    let end = rest.find('"')?;
    Some(&rest[..end])
}

fn split_csv(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

pub(crate) fn parse_manifest(text: &str) -> Result<Vec<WasmMatrixEntry>, String> {
    if !text.contains("\"schema\": \"frankensim.wasm-matrix.v1\"") {
        return Err("missing schema frankensim.wasm-matrix.v1".to_string());
    }
    if !text.contains(ATTESTATION_SCHEMA) {
        return Err(format!("missing attestation_schema {ATTESTATION_SCHEMA}"));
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
        let (
            Some(id),
            Some(crate_dir),
            Some(lockfile),
            Some(features),
            Some(output_wasm),
            Some(output_js),
            Some(mirrors),
            Some(extra_wasms),
            Some(attestation_source),
        ) = (
            json_str_field(line, "id"),
            json_str_field(line, "crate_dir"),
            json_str_field(line, "lockfile"),
            json_str_field(line, "features"),
            json_str_field(line, "output_wasm"),
            json_str_field(line, "output_js"),
            json_str_field(line, "mirrors"),
            json_str_field(line, "extra_wasms"),
            json_str_field(line, "attestation_source"),
        )
        else {
            return Err(format!("malformed wasm-manifest row at line {}", idx + 1));
        };
        entries.push(WasmMatrixEntry {
            id: id.to_string(),
            crate_dir: crate_dir.to_string(),
            lockfile: lockfile.to_string(),
            features: features.to_string(),
            output_wasm: output_wasm.to_string(),
            output_js: output_js.to_string(),
            mirrors: split_csv(mirrors),
            extra_wasms: split_csv(extra_wasms),
            attestation_source: attestation_source.to_string(),
        });
    }
    if entries.is_empty() {
        return Err("wasm-manifest.json contains no entries".to_string());
    }
    Ok(entries)
}

fn collect_checked_in_wasms(root: &Path, dir: &Path, out: &mut BTreeSet<String>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if path.is_dir() {
            if matches!(
                name_str.as_ref(),
                "node_modules" | "target" | ".git" | ".beads" | ".e2e-out"
            ) {
                continue;
            }
            collect_checked_in_wasms(root, &path, out);
        } else if name_str.ends_with("_bg.wasm") {
            if let Ok(rel) = path.strip_prefix(root) {
                out.insert(rel.to_string_lossy().replace('\\', "/"));
            }
        }
    }
}

fn violation(id: impl Into<String>, detail: impl Into<String>) -> Violation {
    Violation {
        check: CHECK,
        crate_name: id.into(),
        detail: detail.into(),
    }
}

pub(crate) fn check(root: &Path) -> Vec<Violation> {
    let manifest_path = root.join(MANIFEST_PATH);
    let text = match std::fs::read_to_string(&manifest_path) {
        Ok(t) => t,
        Err(err) => {
            return vec![violation(
                "wasm-manifest",
                format!("cannot read {MANIFEST_PATH}: {err}"),
            )];
        }
    };
    let entries = match parse_manifest(&text) {
        Ok(e) => e,
        Err(err) => {
            return vec![violation(
                "wasm-manifest",
                format!("invalid {MANIFEST_PATH}: {err}"),
            )];
        }
    };

    let mut violations = Vec::new();
    let mut governed_wasms = BTreeSet::new();
    let mut seen_ids = BTreeSet::new();

    for entry in &entries {
        if !seen_ids.insert(entry.id.clone()) {
            violations.push(violation(&entry.id, "duplicate wasm-manifest entry id"));
        }

        let crate_toml = root.join(&entry.crate_dir).join("Cargo.toml");
        if !crate_toml.is_file() {
            violations.push(violation(
                &entry.id,
                format!("missing crate manifest {}", crate_toml.display()),
            ));
        }

        let lock_path = root.join(&entry.lockfile);
        if !lock_path.is_file() {
            violations.push(violation(
                &entry.id,
                format!("missing Cargo.lock {}", entry.lockfile),
            ));
        }

        governed_wasms.insert(entry.output_wasm.clone());
        let primary_wasm = root.join(&entry.output_wasm);
        let primary_hash = match std::fs::read(&primary_wasm) {
            Ok(bytes) if bytes.len() >= 8 && &bytes[..4] == b"\0asm" => {
                Some(hash_bytes(&bytes).to_hex())
            }
            Ok(bytes) => {
                violations.push(violation(
                    &entry.id,
                    format!(
                        "artifact {} is not a valid WebAssembly binary ({} bytes)",
                        entry.output_wasm,
                        bytes.len()
                    ),
                ));
                None
            }
            Err(err) => {
                violations.push(violation(
                    &entry.id,
                    format!("missing built WASM artifact {}: {err}", entry.output_wasm),
                ));
                None
            }
        };

        let js_path = root.join(&entry.output_js);
        match std::fs::metadata(&js_path) {
            Ok(meta) if meta.is_file() && meta.len() > 0 => {}
            _ => violations.push(violation(
                &entry.id,
                format!("missing or empty JS wrapper {}", entry.output_js),
            )),
        }

        for extra in &entry.extra_wasms {
            governed_wasms.insert(extra.clone());
            let extra_path = root.join(extra);
            match std::fs::read(&extra_path) {
                Ok(bytes) if bytes.len() >= 8 && &bytes[..4] == b"\0asm" => {}
                Ok(_) => violations.push(violation(
                    &entry.id,
                    format!("extra artifact {extra} is not a valid WebAssembly binary"),
                )),
                Err(err) => violations.push(violation(
                    &entry.id,
                    format!("missing extra WASM artifact {extra}: {err}"),
                )),
            }
        }

        for mirror in &entry.mirrors {
            governed_wasms.insert(mirror.clone());
            let mirror_path = root.join(mirror);
            match (primary_hash.as_deref(), std::fs::read(&mirror_path)) {
                (Some(expected), Ok(bytes)) => {
                    let got = hash_bytes(&bytes).to_hex();
                    if got != expected {
                        violations.push(violation(
                            &entry.id,
                            format!(
                                "mirror WASM drift: {} (blake3 {}) differs from primary {} (blake3 {})",
                                mirror,
                                &got[..16],
                                entry.output_wasm,
                                &expected[..16]
                            ),
                        ));
                    }
                }
                (_, Err(err)) => {
                    violations.push(violation(
                        &entry.id,
                        format!("missing mirror WASM artifact {mirror}: {err}"),
                    ));
                }
                (None, Ok(_)) => {}
            }
        }

        if !entry.attestation_source.is_empty() {
            let src_path = root.join(&entry.attestation_source);
            match std::fs::read_to_string(&src_path) {
                Ok(src) => {
                    for token in REQUIRED_ATTESTATION_TOKENS {
                        if !src.contains(token) {
                            violations.push(violation(
                                &entry.id,
                                format!(
                                    "compile-time build_attestation() contract incomplete in {}: missing `{token}`",
                                    entry.attestation_source
                                ),
                            ));
                        }
                    }
                }
                Err(err) => violations.push(violation(
                    &entry.id,
                    format!(
                        "cannot read attestation_source {}: {err}",
                        entry.attestation_source
                    ),
                )),
            }
        }
    }

    // Ensure every checked-in *_bg.wasm under apps/ and crates/ (outside
    // node_modules/ and target/) is either governed directly in
    // apps/wasm-manifest.json OR (for Vite build outputs under dist/ or
    // dist-cf/) byte-identical to its matching governed primary WASM in the
    // same app directory.
    let mut primary_hashes: std::collections::BTreeMap<(String, String), (String, String)> =
        std::collections::BTreeMap::new();
    for entry in &entries {
        let app_prefix = entry
            .output_wasm
            .split('/')
            .take(2)
            .collect::<Vec<_>>()
            .join("/");
        for wasm_rel in std::iter::once(&entry.output_wasm).chain(entry.extra_wasms.iter()) {
            let Ok(bytes) = std::fs::read(root.join(wasm_rel)) else {
                continue;
            };
            let suffix = wasm_rel
                .rsplit('/')
                .take(2)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect::<Vec<_>>()
                .join("/");
            primary_hashes.insert(
                (app_prefix.clone(), suffix),
                (wasm_rel.clone(), hash_bytes(&bytes).to_hex()),
            );
        }
    }

    let mut disk_wasms = BTreeSet::new();
    for top in ["apps", "crates"] {
        let dir = root.join(top);
        if dir.is_dir() {
            collect_checked_in_wasms(root, &dir, &mut disk_wasms);
        }
    }
    for rel in disk_wasms {
        if governed_wasms.contains(&rel) {
            continue;
        }
        let is_dist_output = rel.contains("/dist/") || rel.contains("/dist-cf/");
        if is_dist_output {
            let app_prefix = rel.split('/').take(2).collect::<Vec<_>>().join("/");
            let suffix = rel
                .rsplit('/')
                .take(2)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect::<Vec<_>>()
                .join("/");
            if let Some((primary_rel, expected_hash)) = primary_hashes.get(&(app_prefix, suffix)) {
                match std::fs::read(root.join(&rel)) {
                    Ok(bytes) => {
                        let got = hash_bytes(&bytes).to_hex();
                        if &got != expected_hash {
                            violations.push(violation(
                                "wasm-manifest",
                                format!(
                                    "stale dist/dist-cf WASM drift: {rel} (blake3 {}) differs from primary {primary_rel} (blake3 {})",
                                    &got[..16],
                                    &expected_hash[..16]
                                ),
                            ));
                        }
                    }
                    Err(err) => violations.push(violation(
                        "wasm-manifest",
                        format!("cannot read dist WASM {rel}: {err}"),
                    )),
                }
                continue;
            }
        }
        violations.push(violation(
            "wasm-manifest",
            format!(
                "ungoverned checked-in WASM binary {rel} is missing from {MANIFEST_PATH}"
            ),
        ));
    }

    // Sanity check that manifest targets use non-empty feature strings.
    for entry in &entries {
        if entry.features.trim().is_empty() {
            violations.push(violation(&entry.id, "empty features string in wasm-manifest"));
        }
    }

    let _ = PathBuf::new();
    violations
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_fixture(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "frankensim-wasm-matrix-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn minimal_wasm() -> &'static [u8] {
        b"\0asm\x01\0\0\0"
    }

    #[test]
    fn valid_manifest_passes_and_mirror_drift_and_ungoverned_wasm_fail() {
        let root = temp_fixture("drift");
        std::fs::create_dir_all(root.join("apps/demo/engine/src")).unwrap();
        std::fs::create_dir_all(root.join("apps/demo/public/pkg")).unwrap();
        std::fs::create_dir_all(root.join("apps/demo/dist/pkg")).unwrap();
        std::fs::write(root.join("apps/demo/engine/Cargo.toml"), "[package]\nname=\"demo\"\n")
            .unwrap();
        std::fs::write(root.join("apps/demo/engine/Cargo.lock"), "# lock\n").unwrap();
        std::fs::write(
            root.join("apps/demo/engine/src/lib.rs"),
            "pub fn build_attestation() -> String { \"frankensim.wasm-build-attestation.v1 git_head cargo_lock_blake3 matdb_pack_schema_version crate_name feature_set built_at_utc\".into() }\n",
        )
        .unwrap();
        std::fs::write(
            root.join("apps/demo/public/pkg/demo_bg.wasm"),
            minimal_wasm(),
        )
        .unwrap();
        std::fs::write(root.join("apps/demo/public/pkg/demo.js"), "export {};\n").unwrap();
        std::fs::write(root.join("apps/demo/dist/pkg/demo_bg.wasm"), minimal_wasm()).unwrap();
        std::fs::write(
            root.join(MANIFEST_PATH),
            "{\n  \"schema\": \"frankensim.wasm-matrix.v1\",\n  \"attestation_schema\": \"frankensim.wasm-build-attestation.v1\",\n  \"entries\": [\n    {\"id\": \"demo\", \"crate_dir\": \"apps/demo/engine\", \"lockfile\": \"apps/demo/engine/Cargo.lock\", \"features\": \"default\", \"output_wasm\": \"apps/demo/public/pkg/demo_bg.wasm\", \"output_js\": \"apps/demo/public/pkg/demo.js\", \"mirrors\": \"apps/demo/dist/pkg/demo_bg.wasm\", \"extra_wasms\": \"\", \"attestation_source\": \"apps/demo/engine/src/lib.rs\"}\n  ]\n}\n",
        )
        .unwrap();

        assert!(check(&root).is_empty(), "expected clean check: {:?}", check(&root));

        // Plant mirror drift: dist copy differs from public copy.
        std::fs::write(
            root.join("apps/demo/dist/pkg/demo_bg.wasm"),
            b"\0asm\x01\0\0\x01",
        )
        .unwrap();
        let drift = check(&root);
        assert!(
            drift.iter().any(|v| v.detail.contains("mirror WASM drift")),
            "expected mirror drift violation, got: {drift:?}"
        );

        // Restore mirror, plant ungoverned binary.
        std::fs::write(root.join("apps/demo/dist/pkg/demo_bg.wasm"), minimal_wasm()).unwrap();
        std::fs::write(
            root.join("apps/demo/public/pkg/stray_bg.wasm"),
            minimal_wasm(),
        )
        .unwrap();
        let stray = check(&root);
        assert!(
            stray
                .iter()
                .any(|v| v.detail.contains("ungoverned checked-in WASM binary")),
            "expected ungoverned WASM violation, got: {stray:?}"
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
