//! `xtask check-doctrine-guards` (beads `frankensim-extreal-program-f85xj.17.7`
//! and `frankensim-extreal-program-f85xj.8.7`):
//!
//! 1. **Default-policy drift guard (`default-policy-drift`, .17.7):**
//!    Parses `ADMITTED_DEFAULTS` directly from `crates/fs-project/src/spec.rs`
//!    and scans every production `.rs` file in `crates/fs-project/src/` to
//!    verify that EVERY `DefaultReceipt { ... }` construction matches an
//!    admitted pattern, that `project-interface-law-missing` and
//!    `fsim-default-in-strict-mode` refusals remain intact, and that `fs-cli`
//!    calls `audit_default_receipts` on both validate and report paths.
//!
//! 2. **Naked-scalar surface guard (`naked-scalar-audit`, .8.7):**
//!    Verifies fail-closed that `fs-report` retains `EvidenceScalar`,
//!    `audit_no_naked_scalars`, and honest `NO-DATA` rendering (Markdown +
//!    JSON), that `fs-cli/src/solve/report_stage.rs` calls
//!    `.audit_no_naked_scalars()` before sealing, and that user-facing CLI
//!    output surfaces carry explicit `no_claim` and `authority` / `DecisionCard`
//!    boundaries.

use std::path::{Path, PathBuf};

use crate::Violation;

/// Machine-readable check identifier for the .17.7 default-policy drift guard.
pub const CHECK_DEFAULTS: &str = "default-policy-drift";

/// Machine-readable check identifier for the .8.7 naked-scalar surface guard.
pub const CHECK_NAKED_SCALARS: &str = "naked-scalar-audit";

/// Slice off any trailing `#[cfg(test)]` block so test-only mutant fixtures
/// do not masquerade as production code.
fn production_prefix(source: &str) -> &str {
    let mut offset = 0usize;
    for line in source.split_inclusive('\n') {
        if line.trim() == "#[cfg(test)]" {
            return &source[..offset];
        }
        offset += line.len();
    }
    source
}

/// Extract the first plain `"..."` string literal following `marker` inside `block`.
fn extract_first_quoted_after(block: &str, marker: &str) -> Option<String> {
    let start = block.find(marker)? + marker.len();
    let tail = &block[start..];
    let q1 = tail.find('"')?;
    let rest = &tail[q1 + 1..];
    let bytes = rest.as_bytes();
    let mut i = 0usize;
    let mut out = String::new();
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            out.push(bytes[i + 1] as char);
            i += 2;
            continue;
        }
        if bytes[i] == b'"' {
            return Some(out);
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    None
}

/// Parse `(field_prefix, field_suffix)` pairs from `ADMITTED_DEFAULTS` in `spec.rs`.
fn parse_admitted_defaults(spec_source: &str) -> Result<Vec<(String, String)>, String> {
    let prod = production_prefix(spec_source);
    let anchor = "pub const ADMITTED_DEFAULTS: &[DefaultPolicyEntry] = &[";
    let Some(start) = prod.find(anchor) else {
        return Err("could not locate `pub const ADMITTED_DEFAULTS` in spec.rs".into());
    };
    let tail = &prod[start + anchor.len()..];
    let Some(end) = tail.find("];") else {
        return Err("unterminated `ADMITTED_DEFAULTS` array in spec.rs".into());
    };
    let body = &tail[..end];
    let mut entries = Vec::new();
    let mut scan = 0usize;
    while let Some(rel) = body[scan..].find("DefaultPolicyEntry {") {
        let block_start = scan + rel + "DefaultPolicyEntry {".len();
        let Some(block_end_rel) = body[block_start..].find('}') else {
            return Err("unterminated `DefaultPolicyEntry` in ADMITTED_DEFAULTS".into());
        };
        let block = &body[block_start..block_start + block_end_rel];
        let prefix = extract_first_quoted_after(block, "field_prefix:")
            .ok_or_else(|| "DefaultPolicyEntry missing `field_prefix` string literal".to_string())?;
        let suffix = extract_first_quoted_after(block, "field_suffix:")
            .ok_or_else(|| "DefaultPolicyEntry missing `field_suffix` string literal".to_string())?;
        entries.push((prefix, suffix));
        scan = block_start + block_end_rel + 1;
    }
    if entries.is_empty() {
        return Err("ADMITTED_DEFAULTS parsed zero entries".into());
    }
    Ok(entries)
}

/// Audit all production `DefaultReceipt { ... }` literals in one source file
/// against the closed `admitted` `(prefix, suffix)` allowlist.
pub fn audit_default_receipts_in_source(
    rel_path: &str,
    source: &str,
    admitted: &[(String, String)],
) -> Vec<Violation> {
    let prod = production_prefix(source);
    let mut violations = Vec::new();
    let mut scan = 0usize;
    while let Some(rel) = prod[scan..].find("DefaultReceipt {") {
        let abs = scan + rel;
        let line_start = prod[..abs].rfind('\n').map_or(0, |p| p + 1);
        let prefix_on_line = prod[line_start..abs].trim();
        let line_no = prod[..abs].bytes().filter(|&b| b == b'\n').count() + 1;
        // Skip comment lines and `pub struct DefaultReceipt {` declaration itself.
        if prefix_on_line.starts_with("//") || prefix_on_line.contains("struct") {
            scan = abs + "DefaultReceipt {".len();
            continue;
        }
        let open_brace = abs + "DefaultReceipt ".len();
        let bytes = prod.as_bytes();
        let mut depth = 0i32;
        let mut end_idx = None;
        let mut i = open_brace;
        while i < bytes.len() {
            match bytes[i] {
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        end_idx = Some(i);
                        break;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        let Some(end_idx) = end_idx else {
            violations.push(Violation {
                check: CHECK_DEFAULTS,
                crate_name: "fs-project".into(),
                detail: format!("{rel_path}:{line_no}: unbalanced DefaultReceipt literal"),
            });
            break;
        };
        let block = &prod[open_brace + 1..end_idx];
        match extract_first_quoted_after(block, "field:") {
            Some(field_lit) => {
                let matched = admitted.iter().any(|(pre, suf)| {
                    field_lit.starts_with(pre.as_str())
                        && field_lit.ends_with(suf.as_str())
                        && field_lit.len() > pre.len() + suf.len()
                });
                if !matched {
                    violations.push(Violation {
                        check: CHECK_DEFAULTS,
                        crate_name: "fs-project".into(),
                        detail: format!(
                            "{rel_path}:{line_no}: DefaultReceipt field `{field_lit}` is not registered in ADMITTED_DEFAULTS (f85xj.17.7)"
                        ),
                    });
                }
            }
            None => {
                violations.push(Violation {
                    check: CHECK_DEFAULTS,
                    crate_name: "fs-project".into(),
                    detail: format!(
                        "{rel_path}:{line_no}: DefaultReceipt literal lacks statically auditable `field:` string literal (f85xj.17.7)"
                    ),
                });
            }
        }
        scan = end_idx + 1;
    }
    violations
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_rs_files(&path, out)?;
        } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(path);
        }
    }
    Ok(())
}

/// Run the `.17.7` default-policy allowlist drift guard across `fs-project` and `fs-cli`.
pub fn check_default_policy_drift(root: &Path) -> Vec<Violation> {
    let mut violations = Vec::new();
    let spec_path = root.join("crates/fs-project/src/spec.rs");
    let spec_source = match std::fs::read_to_string(&spec_path) {
        Ok(s) => s,
        Err(err) => {
            violations.push(Violation {
                check: CHECK_DEFAULTS,
                crate_name: "fs-project".into(),
                detail: format!("cannot read `{}`: {err}", spec_path.display()),
            });
            return violations;
        }
    };

    let admitted = match parse_admitted_defaults(&spec_source) {
        Ok(a) => a,
        Err(detail) => {
            violations.push(Violation {
                check: CHECK_DEFAULTS,
                crate_name: "fs-project".into(),
                detail,
            });
            return violations;
        }
    };

    let spec_prod = production_prefix(&spec_source);
    for (marker, label) in [
        ("pub fn audit_default_receipts(", "audit_default_receipts"),
        (
            "\"project-interface-law-missing\"",
            "project-interface-law-missing refusal",
        ),
    ] {
        if !spec_prod.contains(marker) {
            violations.push(Violation {
                check: CHECK_DEFAULTS,
                crate_name: "fs-project".into(),
                detail: format!("crates/fs-project/src/spec.rs missing required {label}"),
            });
        }
    }

    let wire_path = root.join("crates/fs-project/src/wire.rs");
    match std::fs::read_to_string(&wire_path) {
        Ok(wire) => {
            if !production_prefix(&wire).contains("\"fsim-default-in-strict-mode\"") {
                violations.push(Violation {
                    check: CHECK_DEFAULTS,
                    crate_name: "fs-project".into(),
                    detail: "crates/fs-project/src/wire.rs missing `fsim-default-in-strict-mode` strict-mode refusal".into(),
                });
            }
        }
        Err(err) => violations.push(Violation {
            check: CHECK_DEFAULTS,
            crate_name: "fs-project".into(),
            detail: format!("cannot read `{}`: {err}", wire_path.display()),
        }),
    }

    let mut rs_files = Vec::new();
    let project_src = root.join("crates/fs-project/src");
    if let Err(err) = collect_rs_files(&project_src, &mut rs_files) {
        violations.push(Violation {
            check: CHECK_DEFAULTS,
            crate_name: "fs-project".into(),
            detail: format!("cannot scan `{}`: {err}", project_src.display()),
        });
    } else {
        for path in rs_files {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .display()
                .to_string();
            match std::fs::read_to_string(&path) {
                Ok(src) => violations.extend(audit_default_receipts_in_source(&rel, &src, &admitted)),
                Err(err) => violations.push(Violation {
                    check: CHECK_DEFAULTS,
                    crate_name: "fs-project".into(),
                    detail: format!("cannot read `{rel}`: {err}"),
                }),
            }
        }
    }

    for (rel_path, crate_name) in [
        ("crates/fs-cli/src/lib.rs", "fs-cli"),
        ("crates/fs-cli/src/solve/report_stage.rs", "fs-cli"),
    ] {
        let full = root.join(rel_path);
        match std::fs::read_to_string(&full) {
            Ok(src) => {
                if !production_prefix(&src).contains("audit_default_receipts(") {
                    violations.push(Violation {
                        check: CHECK_DEFAULTS,
                        crate_name: crate_name.into(),
                        detail: format!(
                            "{rel_path} no longer invokes `audit_default_receipts(...)` (f85xj.17.7)"
                        ),
                    });
                }
            }
            Err(err) => violations.push(Violation {
                check: CHECK_DEFAULTS,
                crate_name: crate_name.into(),
                detail: format!("cannot read `{rel_path}`: {err}"),
            }),
        }
    }

    violations
}

/// Audit `crates/fs-cli/src/solve/report_stage.rs` for fail-closed naked-scalar gating.
pub fn audit_report_stage_source(source: &str) -> Vec<Violation> {
    let prod = production_prefix(source);
    let mut violations = Vec::new();
    for (marker, label) in [
        (".audit_no_naked_scalars()", "fail-closed `.audit_no_naked_scalars()` seal gate"),
        ("NoClaimItem", "explicit `NoClaimItem` emission"),
    ] {
        if !prod.contains(marker) {
            violations.push(Violation {
                check: CHECK_NAKED_SCALARS,
                crate_name: "fs-cli".into(),
                detail: format!("crates/fs-cli/src/solve/report_stage.rs missing {label} (f85xj.8.7)"),
            });
        }
    }
    violations
}

/// Audit one user-facing CLI surface for explicit `no_claim` and `authority` / `DecisionCard`.
pub fn audit_cli_surface_source(rel_path: &str, source: &str) -> Vec<Violation> {
    let prod = production_prefix(source);
    let mut violations = Vec::new();
    if !prod.contains("no_claim") {
        violations.push(Violation {
            check: CHECK_NAKED_SCALARS,
            crate_name: "fs-cli".into(),
            detail: format!("{rel_path} lacks explicit `no_claim` boundary in production output (f85xj.8.7)"),
        });
    }
    if !prod.contains("authority") && !prod.contains("DecisionCard") {
        violations.push(Violation {
            check: CHECK_NAKED_SCALARS,
            crate_name: "fs-cli".into(),
            detail: format!("{rel_path} lacks explicit `authority` or `DecisionCard` provenance in production output (f85xj.8.7)"),
        });
    }
    violations
}

/// Run the `.8.7` naked-scalar surface guard across `fs-report` and `fs-cli`.
pub fn check_naked_scalar_surfaces(root: &Path) -> Vec<Violation> {
    let mut violations = Vec::new();

    let report_checks: &[(&str, &[&str])] = &[
        (
            "crates/fs-report/src/evidence_scalar.rs",
            &[
                "pub struct EvidenceScalar",
                "Unmeasured {",
                "UnverifiedExactZero",
                "pub struct NakedScalarViolation",
            ],
        ),
        (
            "crates/fs-report/src/engineering_report.rs",
            &[
                "pub fn audit_no_naked_scalars(",
                "\"NO-DATA\"",
                "+ NO-DATA",
            ],
        ),
        (
            "crates/fs-report/src/decision_card.rs",
            &["\"NO-DATA\"", "\\\"NO-DATA\\\"", "no_claim"],
        ),
    ];
    for &(rel_path, markers) in report_checks {
        let full = root.join(rel_path);
        match std::fs::read_to_string(&full) {
            Ok(src) => {
                let prod = production_prefix(&src);
                for marker in markers {
                    if !prod.contains(marker) {
                        violations.push(Violation {
                            check: CHECK_NAKED_SCALARS,
                            crate_name: "fs-report".into(),
                            detail: format!(
                                "{rel_path} missing required no-naked-scalar marker `{marker}` (f85xj.8.7)"
                            ),
                        });
                    }
                }
            }
            Err(err) => violations.push(Violation {
                check: CHECK_NAKED_SCALARS,
                crate_name: "fs-report".into(),
                detail: format!("cannot read `{rel_path}`: {err}"),
            }),
        }
    }

    let report_stage = root.join("crates/fs-cli/src/solve/report_stage.rs");
    match std::fs::read_to_string(&report_stage) {
        Ok(src) => violations.extend(audit_report_stage_source(&src)),
        Err(err) => violations.push(Violation {
            check: CHECK_NAKED_SCALARS,
            crate_name: "fs-cli".into(),
            detail: format!("cannot read `{}`: {err}", report_stage.display()),
        }),
    }

    for rel_path in [
        "crates/fs-cli/src/compare.rs",
        "crates/fs-cli/src/explain_card.rs",
        "crates/fs-cli/src/study_assembly/mod.rs",
        "crates/fs-cli/src/lib.rs",
    ] {
        let full = root.join(rel_path);
        match std::fs::read_to_string(&full) {
            Ok(src) => violations.extend(audit_cli_surface_source(rel_path, &src)),
            Err(err) => violations.push(Violation {
                check: CHECK_NAKED_SCALARS,
                crate_name: "fs-cli".into(),
                detail: format!("cannot read `{rel_path}`: {err}"),
            }),
        }
    }

    violations
}

/// Run both doctrine guards (`default-policy-drift` + `naked-scalar-audit`).
pub fn check(root: &Path) -> Vec<Violation> {
    let mut violations = check_default_policy_drift(root);
    violations.extend(check_naked_scalar_surfaces(root));
    violations
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_workspace_passes_doctrine_guards() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        let violations = check(root);
        assert!(
            violations.is_empty(),
            "expected zero doctrine-guard violations, got: {violations:#?}"
        );
    }

    #[test]
    fn planted_unregistered_default_receipt_is_rejected() {
        let admitted = vec![(
            "power.dissipation[".to_string(),
            "].duty".to_string(),
        )];
        let mutant = r#"
fn parse_ambient(defaults: &mut Vec<DefaultReceipt>) {
    defaults.push(DefaultReceipt {
        field: format!("environment.ambient_temp"),
        value: "298.15 K".to_string(),
        rationale: "rogue silent ambient default",
    });
}
"#;
        let violations = audit_default_receipts_in_source("crates/fs-project/src/wire.rs", mutant, &admitted);
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].check, CHECK_DEFAULTS);
        assert!(violations[0].detail.contains("environment.ambient_temp"));
    }

    #[test]
    fn planted_missing_naked_scalar_audit_call_is_rejected() {
        let mutant = r#"
fn seal_report(report: EngineeringReport) -> String {
    let _ = NoClaimItem { scope: "x".into(), statement: "y".into() };
    report.render_html()
}
"#;
        let violations = audit_report_stage_source(mutant);
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].check, CHECK_NAKED_SCALARS);
        assert!(violations[0].detail.contains("audit_no_naked_scalars"));
    }

    #[test]
    fn planted_missing_no_claim_surface_is_rejected() {
        let mutant = r#"
pub fn render_naked_summary(temp_k: f64) -> String {
    format!("{{\"temperature_k\": {temp_k}, \"authority\": \"Estimated\"}}")
}
"#;
        let violations = audit_cli_surface_source("crates/fs-cli/src/compare.rs", mutant);
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].check, CHECK_NAKED_SCALARS);
        assert!(violations[0].detail.contains("no_claim"));
    }
}
