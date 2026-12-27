//! `xtask check-cli-provenance` (Artifact M5 / G1, bead
//! `frankensim-rc-1109-root-3gc12.28.17`):
//!
//! Scans the `fn dispatch` table in `crates/fs-cli/src/lib.rs` and verifies
//! fail-closed that EVERY physics solver `Command::*` variant routes through
//! either:
//!   1. a native `fs-ledger` workflow (`CoolingCht`, `KitchenRun`,
//!      `SolveProject`, `Resume`, `Program`, `Import`, `Run`, `RunResume`,
//!      `Study`, `StudyResume`), OR
//!   2. the zero-bypass typestate driver (`workflow_ledger::drive_physics_verb`
//!      or `workflow_ledger::drive_discover_verb`).
//!
//! Non-solver read/help/meta/export/audit commands (`Help`, `HelpSchema`,
//! `Version`, `Validate`, `PlanProgram`, `Report`, `Package`, `Lineage`,
//! `ReplayAudit`, `MeshExport`, `TableExport`, `Explain`, `Compare`,
//! `VvHarvest`, `VvScorecard`) are explicitly closed-listed. Any new or
//! unledgered physics CLI verb added to `fn dispatch` fails
//! `check-cli-provenance` immediately.

use std::collections::BTreeMap;
use std::path::Path;

use crate::Violation;

/// Machine-readable check identifier for `xtask` JSON-lines verdicts.
pub const CHECK: &str = "cli-provenance";

const NATIVE_LEDGER_VARIANTS: &[&str] = &[
    "CoolingCht",
    // Native ledger-branching fork & selective recomputation (`recompute_fork::fork_run_path`).
    "Fork",
    "Import",
    "KitchenRun",
    "Program",
    "Resume",
    "Run",
    "RunResume",
    "SolveProject",
    "Study",
    "StudyResume",
];

const NON_SOLVER_META_VARIANTS: &[&str] = &[
    "Compare",
    "Explain",
    "ForkHelp",
    "Help",
    "HelpAll",
    "HelpOf",
    "HelpRun",
    "HelpSchema",
    "Lineage",
    // Material authoring emits a source-bound card with a content hash and runs no solver.
    "Material",
    // Intentional refusal explaining why `merge` does not exist (`recompute_fork::merge_omitted_refusal`).
    "MergeOmitted",
    "MeshExport",
    // Starter short-form file template generator (`short_form::new_file`); executes no physics solver.
    "New",
    "Package",
    "PlanProgram",
    // Read-only RULE 1.1 resource/admission preflight (`run_preflight_command`).
    "Preflight",
    "ReplayAudit",
    "Report",
    "TableExport",
    "Validate",
    "Version",
    "VvHarvest",
    // Read-only G12 scorecard renderer (`explain_card::run_vv_scorecard_command`).
    "VvScorecard",
];

/// Extract every `Command::<Variant>` match arm body inside `fn dispatch(...)`.
fn extract_dispatch_arms(source: &str) -> Result<BTreeMap<String, String>, String> {
    let Some(start) = source.find("fn dispatch(") else {
        return Err("could not locate `fn dispatch(` in crates/fs-cli/src/lib.rs".into());
    };
    let tail = &source[start..];
    let Some(open_brace) = tail.find('{') else {
        return Err("could not locate opening `{` for `fn dispatch`".into());
    };
    // Walk braces to find matching closing `}` of `fn dispatch`.
    let bytes = tail.as_bytes();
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
        return Err("unbalanced braces in `fn dispatch`".into());
    };
    let body = &tail[open_brace..=end_idx];

    // Collect top-level `Command::<Variant>` occurrences in `fn dispatch`.
    let mut positions: Vec<(usize, String)> = Vec::new();
    let mut scan = 0usize;
    while let Some(rel) = body[scan..].find("Command::") {
        let abs = scan + rel;
        let after = &body[abs + "Command::".len()..];
        let ident_len = after
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
            .count();
        if ident_len > 0 {
            let variant = after[..ident_len].to_owned();
            // Only count match arm patterns (lines starting with whitespace + `Command::`).
            let line_start = body[..abs].rfind('\n').map_or(0, |p| p + 1);
            if body[line_start..abs].trim().is_empty() {
                positions.push((abs, variant));
            }
        }
        scan = abs + "Command::".len() + ident_len.max(1);
    }

    if positions.is_empty() {
        return Err("found zero `Command::*` arms in `fn dispatch`".into());
    }

    let mut arms = BTreeMap::new();
    for idx in 0..positions.len() {
        let (arm_start, ref variant) = positions[idx];
        let arm_end = if idx + 1 < positions.len() {
            positions[idx + 1].0
        } else {
            body.len()
        };
        arms.insert(variant.clone(), body[arm_start..arm_end].to_owned());
    }
    Ok(arms)
}

/// Audit source text of `crates/fs-cli/src/lib.rs` for CLI provenance coverage.
pub fn audit_dispatch_source(source: &str) -> Vec<Violation> {
    let mut violations = Vec::new();
    let arms = match extract_dispatch_arms(source) {
        Ok(arms) => arms,
        Err(detail) => {
            violations.push(Violation {
                check: CHECK,
                crate_name: "fs-cli".into(),
                detail,
            });
            return violations;
        }
    };

    // Confirm typestate driver itself exists in workflow_ledger or lib.rs is wired.
    for (variant, arm_body) in &arms {
        let v = variant.as_str();
        if NATIVE_LEDGER_VARIANTS.contains(&v) || NON_SOLVER_META_VARIANTS.contains(&v) {
            continue;
        }
        let uses_driver = arm_body.contains("workflow_ledger::drive_physics_verb")
            || arm_body.contains("workflow_ledger::drive_discover_verb");
        if !uses_driver {
            violations.push(Violation {
                check: CHECK,
                crate_name: "fs-cli".into(),
                detail: format!(
                    "physics CLI variant `Command::{v}` bypasses `workflow_ledger::drive_physics_verb` (Decalogue P9 provenance split-brain; bead .28.17)"
                ),
            });
        }
    }

    violations
}

/// Run `xtask check-cli-provenance` against the workspace root.
pub fn check(root: &Path) -> Vec<Violation> {
    let lib_path = root.join("crates/fs-cli/src/lib.rs");
    let source = match std::fs::read_to_string(&lib_path) {
        Ok(s) => s,
        Err(err) => {
            return vec![Violation {
                check: CHECK,
                crate_name: "fs-cli".into(),
                detail: format!("cannot read `{}`: {err}", lib_path.display()),
            }];
        }
    };
    let mut violations = audit_dispatch_source(&source);

    // Also verify the zero-bypass typestate markers exist in workflow_ledger.rs.
    let wl_path = root.join("crates/fs-cli/src/workflow_ledger.rs");
    match std::fs::read_to_string(&wl_path) {
        Ok(wl) => {
            for marker in [
                "pub struct UnverifiedInput;",
                "pub struct AdmittedInput;",
                "pub struct LedgerCommitted;",
                "pub struct WitnessPackaged;",
                "pub struct EphemeralNoClaim;",
                "pub trait SealedEmission",
                "pub struct LedgeredSolveDriver<State>",
            ] {
                if !wl.contains(marker) {
                    violations.push(Violation {
                        check: CHECK,
                        crate_name: "fs-cli".into(),
                        detail: format!(
                            "crates/fs-cli/src/workflow_ledger.rs missing required typestate marker `{marker}`"
                        ),
                    });
                }
            }
        }
        Err(err) => {
            violations.push(Violation {
                check: CHECK,
                crate_name: "fs-cli".into(),
                detail: format!("cannot read `{}`: {err}", wl_path.display()),
            });
        }
    }

    violations
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_workspace_fs_cli_passes_check_cli_provenance() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        let violations = check(root);
        assert!(
            violations.is_empty(),
            "expected zero cli-provenance violations, got: {violations:#?}"
        );
    }

    #[test]
    fn planted_bypassing_physics_verb_is_rejected_fail_closed() {
        let forged = r#"
fn dispatch(command: Command, mode: OutputMode) -> CommandOutput {
    match command {
        Command::Help => help(mode),
        Command::Acnet(arguments) => workflow_ledger::drive_physics_verb("acnet", &arguments, mode, |fwd| acnet_command::run(fwd, false)),
        Command::RoguePhysicsVerb(arguments) => rogue_solver::run(&arguments),
    }
}
"#;
        let violations = audit_dispatch_source(forged);
        assert_eq!(violations.len(), 1);
        assert!(violations[0].detail.contains("Command::RoguePhysicsVerb"));
    }
}
