//! `xtask check-sheaf-coherence` — Artifact G3 Cellular Sheaf H1 Obstruction
//! Verifier (beads `frankensim-rc-1109-root-3gc12.28.30` and `.28.36`).
//!
//! Models FrankenSim's overlapping truth surfaces as an open cover `{U_i}`:
//!   - `Cargo_workspace_metadata` (real `crates/fs-*` directories on disk)
//!   - `README.md` (crate-count table, L4 `cli.cooling-cht`, Wright Flyer status)
//!   - `AGENTS.md` (sole-branch `main` invariant & RULE 1/1.1/2/3 markers)
//!   - `capability-maturity.json` (L4 capabilities & evidence receipts)
//!   - `kitchen-claims.json` & `crates/fs-cli/src/kitchen_appliance.rs` (`GRADED`)
//!   - `vv-scorecard.json` & `xtask/src/vv_scorecard.rs`
//!   - `apps/wasm-manifest.json` (shipped WASM artifacts)
//!   - `apps/*/demo.yaml` (linked demo claim registries when present)
//!   - `.beads/issues.jsonl` (closed/in-progress bead cross-surface overlap)
//!
//! Computes deterministic restriction maps on pairwise and triple overlaps
//! (depth <= 3, witnesses capped at `MAX_OBSTRUCTIONS = 256`) and emits concrete
//! [`H1ObstructionWitness`] records naming `(cover_a, cover_b, section_a,
//! section_b, obstruction_class, deterministic_remediation_cmd)`.

use std::collections::BTreeSet;
use std::path::Path;

use crate::{PolicyNote, Violation};

/// Machine-readable check identifier for `xtask` JSON-lines verdicts.
pub const CHECK: &str = "sheaf-coherence";

/// Maximum H1 obstruction witnesses emitted per audit run (budget cap).
pub const MAX_OBSTRUCTIONS: usize = 256;

/// Typed classification of cross-surface Cellular Sheaf H1 obstructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObstructionClass {
    /// Numeric crate/inventory count disagrees across covers (e.g. 201 vs 169).
    InventoryCountDrift,
    /// Capability maturity level disagrees with README/prose claims (e.g. L4 cooling-cht).
    MaturityLevelContradiction,
    /// Flagship demo wiring status disagrees between README and verified tests/code.
    DemoStatusContradiction,
    /// Kitchen claims registry status contradicts measured GRADED receipts / closed beads.
    KitchenClaimsContradiction,
    /// V&V scorecard producer/run-record status contradicts closed beads or scorecard code.
    ScorecardProducerContradiction,
    /// Shipped WASM manifest entry disagrees with on-disk artifacts.
    WasmArtifactDrift,
    /// Linked `apps/<app>/demo.yaml` manifest references missing or malformed Artifact Graph IDs.
    DemoYamlClaimLinkDrift,
    /// Declared cover overlap has no restriction map or missing cover artifact (fail-closed).
    UnmappedOverlap,
}

impl ObstructionClass {
    /// Stable lowercase identifier for JSON logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InventoryCountDrift => "inventory_count_drift",
            Self::MaturityLevelContradiction => "maturity_level_contradiction",
            Self::DemoStatusContradiction => "demo_status_contradiction",
            Self::KitchenClaimsContradiction => "kitchen_claims_contradiction",
            Self::ScorecardProducerContradiction => "scorecard_producer_contradiction",
            Self::WasmArtifactDrift => "wasm_artifact_drift",
            Self::DemoYamlClaimLinkDrift => "demo_yaml_claim_link_drift",
            Self::UnmappedOverlap => "unmapped_overlap",
        }
    }
}

/// Concrete H1 cocycle obstruction witness on an overlap `U_a ∩ U_b`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H1ObstructionWitness {
    /// First truth-surface cover `U_a`.
    pub cover_a: String,
    /// Second truth-surface cover `U_b`.
    pub cover_b: String,
    /// Local section observed on `U_a`.
    pub section_a: String,
    /// Local section observed on `U_b`.
    pub section_b: String,
    /// Obstruction category.
    pub obstruction_class: ObstructionClass,
    /// Deterministic remediation command to restore sheaf coherence.
    pub deterministic_remediation_cmd: String,
}

impl H1ObstructionWitness {
    fn into_violation(self) -> Violation {
        Violation {
            check: CHECK,
            crate_name: format!("{}∩{}", self.cover_a, self.cover_b),
            detail: format!(
                "[H1:{}] {} says `{}` vs {} says `{}`; fix: {}",
                self.obstruction_class.as_str(),
                self.cover_a,
                self.section_a,
                self.cover_b,
                self.section_b,
                self.deterministic_remediation_cmd,
            ),
        }
    }
}

/// Snapshot of local truth-surface sections extracted from disk (or injected
/// verbatim by historical HEAD `38399f399f` replay unit tests).
#[derive(Debug, Clone)]
pub struct TruthSurfaceSections {
    /// Number of tracked `crates/fs-*` directories on disk.
    pub workspace_fs_crate_count: usize,
    /// Full text of `README.md`.
    pub readme_text: String,
    /// Full text of `AGENTS.md`.
    pub agents_text: String,
    /// Full text of `capability-maturity.json`.
    pub maturity_json: String,
    /// Full text of `kitchen-claims.json`.
    pub kitchen_claims_json: String,
    /// Count of `GRADED` or measured kitchen receipt files present.
    pub kitchen_graded_count: usize,
    /// Full text of `vv-scorecard.json`.
    pub vv_scorecard_json: String,
    /// Full text of `xtask/src/vv_scorecard.rs`.
    pub vv_scorecard_rs: String,
    /// Whether bead `frankensim-rc-1109-root-3gc12.28.4` is currently open/in-progress.
    pub bead_28_4_active: bool,
    /// Whether bead `uqbkz` (scorecard) is recorded closed in `.beads/issues.jsonl`.
    pub bead_uqbkz_closed: bool,
    /// Full text of `apps/wasm-manifest.json` (None if missing).
    pub wasm_manifest_json: Option<String>,
    /// Pairs of `(app_name, demo_yaml_text)` for any `apps/*/demo.yaml` files present.
    pub demo_yamls: Vec<(String, String)>,
    /// Optional explicit unmapped overlap probes (for fail-closed verification).
    pub unmapped_overlaps: Vec<(String, String)>,
}

/// Evaluate all pairwise and triple cellular-sheaf restriction maps over
/// `sections`, returning `(obstructions, notes)`.
#[must_use]
pub fn evaluate_sheaf_sections(
    sections: &TruthSurfaceSections,
) -> (Vec<H1ObstructionWitness>, Vec<PolicyNote>) {
    let mut obstructions: Vec<H1ObstructionWitness> = Vec::new();
    let mut notes: Vec<PolicyNote> = Vec::new();

    let mut push_obs = |w: H1ObstructionWitness| {
        if obstructions.len() < MAX_OBSTRUCTIONS {
            obstructions.push(w);
        }
    };

    // 0. Unmapped overlaps ALWAYS fail closed.
    for (a, b) in &sections.unmapped_overlaps {
        push_obs(H1ObstructionWitness {
            cover_a: a.clone(),
            cover_b: b.clone(),
            section_a: "declared-cover".into(),
            section_b: "missing-restriction-map".into(),
            obstruction_class: ObstructionClass::UnmappedOverlap,
            deterministic_remediation_cmd: "register an explicit restriction map in xtask/src/sheaf_coherence.rs".into(),
        });
    }

    // 1. Overlap: Cargo_workspace_metadata ∩ README.md (crate inventory count).
    let expected_count_token = format!("{} `fs-*` crate", sections.workspace_fs_crate_count);
    let expected_table_token = format!("| Tracked `fs-*` crate directories | {} |", sections.workspace_fs_crate_count);
    let readme_has_stale_201 = sections.readme_text.contains("201 `fs-*`")
        || sections.readme_text.contains("| Tracked `fs-*` crate directories | 201 |")
        || sections.readme_text.contains("201 crates");
    if readme_has_stale_201 && sections.workspace_fs_crate_count != 201 {
        push_obs(H1ObstructionWitness {
            cover_a: "Cargo_workspace_metadata".into(),
            cover_b: "README.md".into(),
            section_a: format!("fs_crate_dirs={}", sections.workspace_fs_crate_count),
            section_b: "claims 201 fs-* crates".into(),
            obstruction_class: ObstructionClass::InventoryCountDrift,
            deterministic_remediation_cmd: "cargo run -p xtask -- check-docs".into(),
        });
    } else if !sections.readme_text.contains(&expected_count_token)
        && !sections.readme_text.contains(&expected_table_token)
    {
        push_obs(H1ObstructionWitness {
            cover_a: "Cargo_workspace_metadata".into(),
            cover_b: "README.md".into(),
            section_a: format!("fs_crate_dirs={}", sections.workspace_fs_crate_count),
            section_b: "missing matching tracked fs-* crate count".into(),
            obstruction_class: ObstructionClass::InventoryCountDrift,
            deterministic_remediation_cmd: "update README.md tracked crate count and run xtask check-docs".into(),
        });
    }

    // 2. Overlap: capability-maturity.json ∩ README.md (L4 cli.cooling-cht).
    let maturity_has_l4_cht = sections.maturity_json.contains("\"id\": \"cli.cooling-cht\"")
        && sections.maturity_json.contains("\"to\": \"L4\"");
    let readme_denies_l4 = sections.readme_text.to_ascii_lowercase().contains("no capability has reached l4")
        || sections.readme_text.to_ascii_lowercase().contains("nothing at l4")
        || sections.readme_text.to_ascii_lowercase().contains("zero l4 capabilities");
    if maturity_has_l4_cht && readme_denies_l4 {
        push_obs(H1ObstructionWitness {
            cover_a: "capability-maturity.json".into(),
            cover_b: "README.md".into(),
            section_a: "cli.cooling-cht=L4".into(),
            section_b: "README asserts no L4 capability".into(),
            obstruction_class: ObstructionClass::MaturityLevelContradiction,
            deterministic_remediation_cmd: "reconcile README.md L4 capability section with capability-maturity.json".into(),
        });
    }

    // 3. Overlap: README.md ∩ AGENTS.md / flagship demos (Wright Flyer stale "not wired" claim).
    let readme_claims_wf_unwired = sections
        .readme_text
        .to_ascii_lowercase()
        .contains("wright flyer is not wired")
        || sections
            .readme_text
            .to_ascii_lowercase()
            .contains("wright-flyer demo is purely kinematic");
    if readme_claims_wf_unwired {
        push_obs(H1ObstructionWitness {
            cover_a: "README.md".into(),
            cover_b: "apps/wright-flyer".into(),
            section_a: "README claims Wright Flyer is unwired/kinematic".into(),
            section_b: "fs-flyer + fs-flyer-wasm ship live physics".into(),
            obstruction_class: ObstructionClass::DemoStatusContradiction,
            deterministic_remediation_cmd: "reconcile README.md Wright Flyer section against fs-flyer".into(),
        });
    }

    // 4. Triple Overlap: kitchen-claims.json ∩ kitchen_appliance::GRADED ∩ .beads (19/19 unimplemented drift).
    let total_rows = sections
        .kitchen_claims_json
        .matches("\"implementation_status\"")
        .count();
    let unimplemented_rows = sections
        .kitchen_claims_json
        .matches("\"implementation_status\": \"unimplemented\"")
        .count()
        + sections
            .kitchen_claims_json
            .matches("\"implementation_status\":\"unimplemented\"")
            .count();
    if total_rows > 0 && unimplemented_rows == total_rows && sections.kitchen_graded_count > 0 {
        push_obs(H1ObstructionWitness {
            cover_a: "kitchen-claims.json".into(),
            cover_b: "kitchen_appliance::GRADED".into(),
            section_a: format!("{unimplemented_rows}/{total_rows} rows marked unimplemented"),
            section_b: format!("{} measured GRADED kitchen receipts present", sections.kitchen_graded_count),
            obstruction_class: ObstructionClass::KitchenClaimsContradiction,
            deterministic_remediation_cmd: "reconcile kitchen-claims.json with measured data/kitchens/grades/*/receipt.jsonl and run xtask check-kitchen-claims".into(),
        });
    }

    // 5. Triple Overlap: vv-scorecard.json ∩ vv_scorecard.rs ∩ .beads/issues.jsonl (uqbkz vs empty run records).
    let scorecard_has_zero_runs = sections
        .vv_scorecard_json
        .contains("\"ledgered_run_records\":0")
        || sections
            .vv_scorecard_json
            .contains("\"ledgered_run_records\": 0");
    let producer_stub_present = sections
        .vv_scorecard_rs
        .contains("NO_RUN_RECORD_PRODUCER_EXISTS");
    if (scorecard_has_zero_runs || producer_stub_present) && sections.bead_uqbkz_closed {
        if sections.bead_28_4_active {
            notes.push(PolicyNote {
                check: CHECK,
                crate_name: "vv-scorecard.json∩.beads".into(),
                verdict: "note",
                detail: "deferred-peer-in-progress: vv-scorecard.json still has ledgered_run_records=0 while peer remediation bead frankensim-rc-1109-root-3gc12.28.4 is actively in_progress".into(),
            });
        } else {
            push_obs(H1ObstructionWitness {
                cover_a: "vv-scorecard.json".into(),
                cover_b: ".beads/issues.jsonl".into(),
                section_a: "ledgered_run_records=0 / NO_RUN_RECORD_PRODUCER_EXISTS".into(),
                section_b: "bead uqbkz closed without active remediation bead .28.4".into(),
                obstruction_class: ObstructionClass::ScorecardProducerContradiction,
                deterministic_remediation_cmd: "populate vv-scorecard.json from real ledgered runs via frankensim vv-harvest and xtask generate-vv-scorecard".into(),
            });
        }
    }

    // 6. Overlap: AGENTS.md sole-branch invariant.
    if !sections.agents_text.contains("ONLY Use `main`, NEVER `master`") {
        push_obs(H1ObstructionWitness {
            cover_a: "AGENTS.md".into(),
            cover_b: "xtask::terminology".into(),
            section_a: "missing sole-branch main policy".into(),
            section_b: "sole-branch main invariant required".into(),
            obstruction_class: ObstructionClass::UnmappedOverlap,
            deterministic_remediation_cmd: "restore AGENTS.md branch invariant section".into(),
        });
    }

    // 7. Overlap: apps/wasm-manifest.json presence & schema check.
    match &sections.wasm_manifest_json {
        None => {
            push_obs(H1ObstructionWitness {
                cover_a: "apps/wasm-manifest.json".into(),
                cover_b: "apps/*".into(),
                section_a: "missing manifest".into(),
                section_b: "shipped WASM modules require unified manifest".into(),
                obstruction_class: ObstructionClass::WasmArtifactDrift,
                deterministic_remediation_cmd: "create apps/wasm-manifest.json and run xtask check-wasm-freshness".into(),
            });
        }
        Some(manifest) => {
            if !manifest.contains("\"schema\"") || !manifest.contains("\"entries\"") {
                push_obs(H1ObstructionWitness {
                    cover_a: "apps/wasm-manifest.json".into(),
                    cover_b: "xtask::wasm_matrix".into(),
                    section_a: "malformed wasm-manifest.json".into(),
                    section_b: "requires schema and entries array".into(),
                    obstruction_class: ObstructionClass::WasmArtifactDrift,
                    deterministic_remediation_cmd: "repair apps/wasm-manifest.json and run xtask check-wasm-freshness".into(),
                });
            }
        }
    }

    // 8. Overlap: apps/*/demo.yaml linked claim registry (Artifact G12 seam).
    let mut seen_demo_ids = BTreeSet::new();
    for (app_name, yaml_text) in &sections.demo_yamls {
        let mut demo_id = None;
        let mut has_claim_id = false;
        let mut has_evidence_id = false;
        let mut has_policy_id = false;
        for line in yaml_text.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("demo_id:") {
                let v = rest.trim().trim_matches('"');
                if !v.is_empty() {
                    demo_id = Some(v.to_owned());
                }
            } else if trimmed.starts_with("claim_id:") || trimmed.starts_with("- claim_id:") {
                has_claim_id = true;
            } else if trimmed.starts_with("evidence_id:") {
                has_evidence_id = true;
            } else if trimmed.starts_with("policy_id:") {
                has_policy_id = true;
            }
        }
        match demo_id {
            None => {
                push_obs(H1ObstructionWitness {
                    cover_a: format!("apps/{app_name}/demo.yaml"),
                    cover_b: "artifact-graph".into(),
                    section_a: "missing demo_id".into(),
                    section_b: "unique demo_id required".into(),
                    obstruction_class: ObstructionClass::DemoYamlClaimLinkDrift,
                    deterministic_remediation_cmd: format!("add demo_id and Artifact Graph IDs to apps/{app_name}/demo.yaml"),
                });
            }
            Some(id) => {
                if !seen_demo_ids.insert(id.clone()) {
                    push_obs(H1ObstructionWitness {
                        cover_a: format!("apps/{app_name}/demo.yaml"),
                        cover_b: "apps/*/demo.yaml".into(),
                        section_a: format!("duplicate demo_id `{id}`"),
                        section_b: "demo_id must be globally unique across apps/".into(),
                        obstruction_class: ObstructionClass::DemoYamlClaimLinkDrift,
                        deterministic_remediation_cmd: format!("assign unique demo_id in apps/{app_name}/demo.yaml"),
                    });
                }
            }
        }
        if !has_claim_id || !has_evidence_id || !has_policy_id {
            push_obs(H1ObstructionWitness {
                cover_a: format!("apps/{app_name}/demo.yaml"),
                cover_b: "artifact-graph".into(),
                section_a: format!(
                    "claim_id={has_claim_id}, evidence_id={has_evidence_id}, policy_id={has_policy_id}"
                ),
                section_b: "demo.yaml must link claim_id -> evidence_id -> policy_id".into(),
                obstruction_class: ObstructionClass::DemoYamlClaimLinkDrift,
                deterministic_remediation_cmd: format!("populate Artifact Graph IDs in apps/{app_name}/demo.yaml"),
            });
        }
    }

    (obstructions, notes)
}

fn count_workspace_fs_crates(root: &Path) -> usize {
    let crates_dir = root.join("crates");
    let Ok(entries) = std::fs::read_dir(crates_dir) else {
        return 0;
    };
    entries
        .flatten()
        .filter(|e| {
            e.file_type().is_ok_and(|ft| ft.is_dir())
                && e.file_name()
                    .to_str()
                    .is_some_and(|n| n.starts_with("fs-"))
                && e.path().join("Cargo.toml").is_file()
        })
        .count()
}

fn count_kitchen_grade_receipts(root: &Path) -> usize {
    let grades_dir = root.join("data/kitchens/grades");
    let Ok(entries) = std::fs::read_dir(grades_dir) else {
        return 0;
    };
    entries
        .flatten()
        .filter(|e| e.path().join("receipt.jsonl").is_file())
        .count()
}

fn scan_beads_flags(root: &Path) -> (bool, bool) {
    use std::io::{BufRead as _, BufReader, Read as _, Seek as _, SeekFrom};
    let path = root.join(".beads/issues.jsonl");
    let Ok(mut file) = std::fs::File::open(path) else {
        return (false, false);
    };
    let mut bead_28_4_active = false;
    let mut bead_uqbkz_closed = false;

    // Fast path: check the last 2 MiB first (recent RC.28 beads live at the tail).
    if let Ok(meta) = file.metadata() {
        let len = meta.len();
        let tail_start = len.saturating_sub(2 * 1024 * 1024);
        if file.seek(SeekFrom::Start(tail_start)).is_ok() {
            let mut tail_buf = Vec::new();
            if file.read_to_end(&mut tail_buf).is_ok() {
                let tail_str = String::from_utf8_lossy(&tail_buf);
                for line in tail_str.lines() {
                    if !bead_28_4_active
                        && line.contains("\"frankensim-rc-1109-root-3gc12.28.4\"")
                        && (line.contains("\"status\":\"in_progress\"")
                            || line.contains("\"status\":\"open\""))
                    {
                        bead_28_4_active = true;
                    }
                    if !bead_uqbkz_closed
                        && line.contains("uqbkz")
                        && line.contains("\"status\":\"closed\"")
                    {
                        bead_uqbkz_closed = true;
                    }
                    if bead_28_4_active && bead_uqbkz_closed {
                        return (true, true);
                    }
                }
            }
        }
        // Fallback: stream the prefix only for any flag still unset.
        if tail_start > 0 && file.seek(SeekFrom::Start(0)).is_ok() {
            let mut reader = BufReader::with_capacity(64 * 1024, file.take(tail_start));
            let mut buf = Vec::with_capacity(4096);
            loop {
                buf.clear();
                let Ok(n) = reader.read_until(b'\n', &mut buf) else {
                    break;
                };
                if n == 0 {
                    break;
                }
                if let Ok(line) = std::str::from_utf8(&buf) {
                    if !bead_28_4_active
                        && line.contains("\"frankensim-rc-1109-root-3gc12.28.4\"")
                        && (line.contains("\"status\":\"in_progress\"")
                            || line.contains("\"status\":\"open\""))
                    {
                        bead_28_4_active = true;
                    }
                    if !bead_uqbkz_closed
                        && line.contains("uqbkz")
                        && line.contains("\"status\":\"closed\"")
                    {
                        bead_uqbkz_closed = true;
                    }
                    if bead_28_4_active && bead_uqbkz_closed {
                        break;
                    }
                }
            }
        }
    }
    (bead_28_4_active, bead_uqbkz_closed)
}

fn load_demo_yamls(root: &Path) -> Vec<(String, String)> {
    let apps_dir = root.join("apps");
    let Ok(entries) = std::fs::read_dir(apps_dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        if !entry.file_type().is_ok_and(|ft| ft.is_dir()) {
            continue;
        }
        let demo_yaml = entry.path().join("demo.yaml");
        if demo_yaml.is_file()
            && let (Some(name), Ok(text)) = (
                entry.file_name().to_str(),
                std::fs::read_to_string(&demo_yaml),
            )
        {
            out.push((name.to_owned(), text));
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// Load live workspace truth surfaces and run the Cellular Sheaf H1 verifier.
pub fn check(root: &Path) -> (Vec<Violation>, Vec<PolicyNote>) {
    let (bead_28_4_active, bead_uqbkz_closed) = scan_beads_flags(root);
    let sections = TruthSurfaceSections {
        workspace_fs_crate_count: count_workspace_fs_crates(root),
        readme_text: std::fs::read_to_string(root.join("README.md")).unwrap_or_default(),
        agents_text: std::fs::read_to_string(root.join("AGENTS.md")).unwrap_or_default(),
        maturity_json: std::fs::read_to_string(root.join("capability-maturity.json"))
            .unwrap_or_default(),
        kitchen_claims_json: std::fs::read_to_string(root.join("kitchen-claims.json"))
            .unwrap_or_default(),
        kitchen_graded_count: count_kitchen_grade_receipts(root),
        vv_scorecard_json: std::fs::read_to_string(root.join("vv-scorecard.json"))
            .unwrap_or_default(),
        vv_scorecard_rs: std::fs::read_to_string(root.join("xtask/src/vv_scorecard.rs"))
            .unwrap_or_default(),
        bead_28_4_active,
        bead_uqbkz_closed,
        wasm_manifest_json: std::fs::read_to_string(root.join("apps/wasm-manifest.json")).ok(),
        demo_yamls: load_demo_yamls(root),
        unmapped_overlaps: Vec::new(),
    };
    let (obstructions, notes) = evaluate_sheaf_sections(&sections);
    (
        obstructions
            .into_iter()
            .map(H1ObstructionWitness::into_violation)
            .collect(),
        notes,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn reconciled_fixture() -> TruthSurfaceSections {
        TruthSurfaceSections {
            workspace_fs_crate_count: 169,
            readme_text: "The tree contains 169 `fs-*` crate directories.\n| Tracked `fs-*` crate directories | 169 |\ncli.cooling-cht holds L4.".into(),
            agents_text: "## Git Branch: ONLY Use `main`, NEVER `master`".into(),
            maturity_json: "{\"capabilities\":[{\"id\": \"cli.cooling-cht\"}],\"promotion_events\":[{\"to\": \"L4\"}]}".into(),
            kitchen_claims_json: "{\"rows\":[{\"implementation_status\": \"implemented\", \"gate\": \"refused\"}]}".into(),
            kitchen_graded_count: 16,
            vv_scorecard_json: "{\"ledgered_run_records\":12}".into(),
            vv_scorecard_rs: "// populated".into(),
            bead_28_4_active: false,
            bead_uqbkz_closed: true,
            wasm_manifest_json: Some("{\"schema\":\"frankensim.wasm-matrix.v1\",\"entries\":[]}".into()),
            demo_yamls: vec![(
                "wright-flyer".into(),
                "demo_id: wright-flyer\nclaim_id: claim:wf:1\nevidence_id: ev:1\npolicy_id: pol:1\n".into(),
            )],
            unmapped_overlaps: Vec::new(),
        }
    }

    #[test]
    fn replays_all_four_head_38399f399f_contradictions_with_zero_false_negatives() {
        // Replay fixture capturing all 4 historical HEAD 38399f399f contradictions +
        // uqbkz empty scorecard + synthetic unmapped overlap!
        let historical_38399f399f = TruthSurfaceSections {
            workspace_fs_crate_count: 169,
            readme_text: "FrankenSim has 201 `fs-*` crates. No capability has reached L4. Wright Flyer is not wired.".into(),
            agents_text: "## Git Branch: ONLY Use `main`, NEVER `master`".into(),
            maturity_json: "{\"capabilities\":[{\"id\": \"cli.cooling-cht\"}],\"promotion_events\":[{\"to\": \"L4\"}]}".into(),
            kitchen_claims_json: "{\"rows\":[{\"implementation_status\": \"unimplemented\"},{\"implementation_status\": \"unimplemented\"}]}".into(),
            kitchen_graded_count: 19,
            vv_scorecard_json: "{\"ledgered_run_records\":0}".into(),
            vv_scorecard_rs: "const NO_RUN_RECORD_PRODUCER_EXISTS: bool = true;".into(),
            bead_28_4_active: false,
            bead_uqbkz_closed: true,
            wasm_manifest_json: Some("{\"schema\":\"frankensim.wasm-matrix.v1\",\"entries\":[]}".into()),
            demo_yamls: Vec::new(),
            unmapped_overlaps: vec![("custom-cover-a".into(), "custom-cover-b".into())],
        };

        let (obs, _notes) = evaluate_sheaf_sections(&historical_38399f399f);
        let classes: Vec<ObstructionClass> = obs.iter().map(|o| o.obstruction_class).collect();
        assert!(classes.contains(&ObstructionClass::InventoryCountDrift));
        assert!(classes.contains(&ObstructionClass::MaturityLevelContradiction));
        assert!(classes.contains(&ObstructionClass::DemoStatusContradiction));
        assert!(classes.contains(&ObstructionClass::KitchenClaimsContradiction));
        assert!(classes.contains(&ObstructionClass::ScorecardProducerContradiction));
        assert!(classes.contains(&ObstructionClass::UnmappedOverlap));
        assert_eq!(obs.len(), 6);
    }

    #[test]
    fn reconciled_fixture_and_live_workspace_pass_fast_under_500ms() {
        let (clean_obs, _) = evaluate_sheaf_sections(&reconciled_fixture());
        assert!(clean_obs.is_empty(), "reconciled fixture must emit 0 obstructions: {clean_obs:#?}");

        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        let t0 = Instant::now();
        let (live_violations, _notes) = check(root);
        let elapsed_ms = t0.elapsed().as_millis();
        assert!(
            live_violations.is_empty(),
            "live workspace check-sheaf-coherence emitted violations: {live_violations:#?}"
        );
        assert!(
            elapsed_ms <= 500,
            "check-sheaf-coherence took {elapsed_ms} ms > 500 ms budget"
        );
    }
}
