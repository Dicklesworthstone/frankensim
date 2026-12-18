//! E2E CLI gate tests for `xtask check-kitchen-claims` (bead `frankensim-kdt-root-pgmp3.9.1`, KM8.1).
//!
//! Exercises the real `xtask` binary against:
//! 1. The live repository `kitchen-claims.json` + `data/vv-corpus/kitchen/kitchen-v1.tsv`
//!    (proving all 19 Wave-0 seeded families pass cleanly with honest `ungated`/`unimplemented`
//!    status and zero violations).
//! 2. Isolated scratch git repositories verifying positive lifecycle transitions AND all 6+
//!    planted-negative violation fixtures:
//!    - D21 row deletion against committed `HEAD`,
//!    - D25 `live_default: "yes"` on `ungated` or unbudgeted row,
//!    - RULE 1.1 budget breach (`> 16 GiB RAM`, `> 8 cores`, `> 3600 s wall time`),
//!    - Invalid determinism ceiling upgrade (`cross-isa` over `one-host` owner),
//!    - Unresolved `vvreg:kitchen-*` corpus ref (and wrong namespace),
//!    - Forged/missing evidence file & `gate: "green"` on `unimplemented` row,
//!    - Manifest TSV holdout-ratio `< 25%` parity violation.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_SCRATCH_ID: AtomicU64 = AtomicU64::new(0);

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_xtask")
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask has a parent")
        .to_path_buf()
}

fn run_check(dir: &Path) -> (bool, String) {
    let output = Command::new(bin())
        .arg("check-kitchen-claims")
        .current_dir(dir)
        .output()
        .expect("spawn xtask");
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    if !stderr.trim().is_empty() && !output.status.success() {
        eprintln!("xtask stderr:\n{stderr}");
    }
    (output.status.success(), stdout)
}

fn git(dir: &Path, args: &[&str]) {
    let output = Command::new("git")
        .args(args)
        .current_dir(dir)
        .output()
        .expect("spawn git");
    assert!(
        output.status.success(),
        "git {args:?} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn write_file(dir: &Path, rel: &str, content: &str) {
    let path = dir.join(rel);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("mkdir");
    }
    std::fs::write(path, content).expect("write");
}

struct ScratchRepo {
    dir: PathBuf,
}

impl ScratchRepo {
    fn new(tag: &str) -> Self {
        let seq = NEXT_SCRATCH_ID.fetch_add(1, Ordering::Relaxed);
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("kitchen-claims-{tag}-{}-{seq}", std::process::id()));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).expect("clean stale scratch");
        }
        std::fs::create_dir_all(&dir).expect("mkdir scratch");
        write_file(
            &dir,
            "crates/fs-scratch/Cargo.toml",
            "[package]\nname = \"fs-scratch\"\nversion = \"0.0.1\"\nedition = \"2024\"\n\n\
             [package.metadata.frankensim]\nlayer = \"UTIL\"\n",
        );
        write_file(&dir, "data/vv-corpus/kitchen/kitchen-v1.tsv", SEED_MANIFEST);
        git(&dir, &["init", "-q"]);
        git(
            &dir,
            &["config", "user.email", "kitchen-e2e@frankensim.test"],
        );
        git(&dir, &["config", "user.name", "kitchen-claims e2e"]);
        Self { dir }
    }

    fn commit(&self, msg: &str) {
        git(&self.dir, &["add", "-A"]);
        git(&self.dir, &["commit", "-qm", msg]);
    }
}

impl Drop for ScratchRepo {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

const SEED_MANIFEST: &str = "\
schema_version\tcase_id\tfamily\tlevel\tmetric\treference_value_si\tacceptance\tformula\tsource\tlicense\tretention\tstatus\tpartition\n\
1\tkitchen-astm-f1521-gas-open-top-eff\tgas-ranges\tpublished-standard\teff\t3.85e-1\tinterval=0.35-0.42\tband\tASTM F1521\tfactual\tone scalar\treference-only\toracle-public\n\
1\tkitchen-astm-f2144-elec-fryer-eff\tdeep-fryers\tpublished-standard\teff\t8.0e-1\tmin=0.80\tmin\tASTM F2144\tpublic domain\tone scalar\treference-only\tholdout-locked\n\
1\tkitchen-absent-raw-lab\tabsence\tabsence\tnone\t\t\traw lab traces\tnot yet acquired\tunblocks KQ2\t\tabsent-hunt\tnot-applicable\n";

fn registry(rows: &str) -> String {
    format!(
        "{{\n  \"schema\": \"frankensim-kitchen-claims-v1\",\n  \"doctrine\": \"KM8.1 scratch doctrine\",\n  \"rows\": [{rows}]\n}}\n"
    )
}

#[allow(clippy::too_many_arguments)]
fn row(
    subsystem: &str,
    impl_status: &str,
    gate: &str,
    live_default: &str,
    determinism: &str,
    evidence: &str,
    budget_row: &str,
    corpus_refs: &str,
    notes: &str,
) -> String {
    format!(
        "{{\"subsystem\":\"{subsystem}\",\"numerical_image\":\"s-w1-test\",\"qoi\":\"oracle\",\
         \"owner_crates\":[\"fs-scratch\"],\"exactness\":[\"X-Consist\"],\
         \"implementation_status\":\"{impl_status}\",\"gate\":\"{gate}\",\
         \"live_default\":\"{live_default}\",\"determinism\":\"{determinism}\",\
         \"evidence\":{evidence},\"budget_row\":{budget_row},\
         \"corpus_refs\":{corpus_refs},\"notes\":\"{notes}\"}}"
    )
}

#[test]
fn live_repository_kitchen_claims_registry_and_manifest_are_clean() {
    let (ok, stdout) = run_check(&repo_root());
    assert!(ok, "live kitchen-claims check failed:\n{stdout}");
    assert!(
        stdout.contains("\"check\":\"kitchen-claims\""),
        "missing kitchen-claims check verdict:\n{stdout}"
    );
    assert!(
        stdout.contains(
            "rows=19 ungated=11 green=0 refused=8 live_defaults=0 unimplemented=0 partial=0 implemented=19"
        ),
        "expected reconciled 19-family honest summary (0 unimplemented, 8 measured refused, 11 ungated):\n{stdout}"
    );
    assert!(
        stdout.contains("\"checks\":\"kitchen-claims\"") && stdout.contains("\"violations\":0"),
        "expected zero-violation JSON summary:\n{stdout}"
    );
}

#[test]
fn positive_lifecycle_and_negative_d21_deletion() {
    let repo = ScratchRepo::new("d21");
    let evidence = r#"[{"kind":"test","ref":"crates/fs-scratch/Cargo.toml"}]"#;
    let valid_budget = r#"{"receipt_ref":"crates/fs-scratch/Cargo.toml","host":"ts2","ram_gib":2.5,"cores":4,"wall_time_s":120.0}"#;

    // 1. Valid Wave-0 seed passes and commits as HEAD predecessor.
    let r1 = row(
        "gas-ranges",
        "unimplemented",
        "ungated",
        "no",
        "one-host",
        "[]",
        "null",
        r#"["vvreg:kitchen-astm-f1521-gas-open-top-eff"]"#,
        "seed",
    );
    let r2 = row(
        "deep-fryers",
        "unimplemented",
        "ungated",
        "no",
        "one-host",
        "[]",
        "null",
        r#"["vvreg:kitchen-astm-f2144-elec-fryer-eff"]"#,
        "seed",
    );
    write_file(
        &repo.dir,
        "kitchen-claims.json",
        &registry(&format!("{r1},{r2}")),
    );
    repo.commit("seed");

    let (ok, stdout) = run_check(&repo.dir);
    assert!(ok, "valid seed must pass:\n{stdout}");

    // 2. Promote r1 honestly to implemented + green + budgeted live_default.
    let r1_live = row(
        "gas-ranges",
        "implemented",
        "green",
        "yes",
        "one-host",
        evidence,
        valid_budget,
        r#"["vvreg:kitchen-astm-f1521-gas-open-top-eff"]"#,
        "earned",
    );
    write_file(
        &repo.dir,
        "kitchen-claims.json",
        &registry(&format!("{r1_live},{r2}")),
    );
    let (ok, stdout) = run_check(&repo.dir);
    assert!(ok, "valid implemented live_default must pass:\n{stdout}");
    assert!(
        stdout.contains("ungated -> green"),
        "missing transition:\n{stdout}"
    );

    // 3. Planted negative #1 (D21): deleting r2 against HEAD must fail.
    write_file(&repo.dir, "kitchen-claims.json", &registry(&r1_live));
    let (ok, stdout) = run_check(&repo.dir);
    assert!(!ok, "D21 deletion must be rejected:\n{stdout}");
    assert!(stdout.contains("row deleted"), "wrong message:\n{stdout}");
    assert!(stdout.contains("D21"), "must cite D21:\n{stdout}");

    // 4. Demoting r2 to refused (with reason) is the legal D21 transition.
    let r2_refused = row(
        "deep-fryers",
        "unimplemented",
        "refused",
        "no",
        "one-host",
        "[]",
        "null",
        r#"["vvreg:kitchen-astm-f2144-elec-fryer-eff"]"#,
        "superseded by multi-zone model; retained per D21",
    );
    write_file(
        &repo.dir,
        "kitchen-claims.json",
        &registry(&format!("{r1_live},{r2_refused}")),
    );
    let (ok, stdout) = run_check(&repo.dir);
    assert!(ok, "reasoned D21 refusal must pass:\n{stdout}");
}

#[test]
fn negative_d25_ungated_live_default_and_rule_1_1_breach() {
    let repo = ScratchRepo::new("d25-rule11");
    let evidence = r#"[{"kind":"test","ref":"crates/fs-scratch/Cargo.toml"}]"#;

    // Planted negative #2 (D25): live_default=yes on ungated row refuses.
    write_file(
        &repo.dir,
        "kitchen-claims.json",
        &registry(&row(
            "gas-ranges",
            "unimplemented",
            "ungated",
            "yes",
            "one-host",
            "[]",
            "null",
            r#"["vvreg:kitchen-astm-f1521-gas-open-top-eff"]"#,
            "premature live default",
        )),
    );
    let (ok, stdout) = run_check(&repo.dir);
    assert!(!ok, "D25 ungated live_default must fail:\n{stdout}");
    assert!(stdout.contains("D25 requires gate=green"), "{stdout}");
    assert!(stdout.contains("no budget_row"), "{stdout}");

    // Planted negative #3 (RULE 1.1): >16 GiB RAM, >8 cores, >3600 s wall time all refuse.
    let hog_budget = r#"{"receipt_ref":"blake3:hog","host":"ts2","ram_gib":24.0,"cores":16,"wall_time_s":7200.0}"#;
    write_file(
        &repo.dir,
        "kitchen-claims.json",
        &registry(&row(
            "gas-ranges",
            "implemented",
            "green",
            "yes",
            "one-host",
            evidence,
            hog_budget,
            r#"["vvreg:kitchen-astm-f1521-gas-open-top-eff"]"#,
            "oversized run",
        )),
    );
    let (ok, stdout) = run_check(&repo.dir);
    assert!(!ok, "RULE 1.1 budget breach must fail:\n{stdout}");
    assert!(stdout.contains("ram_gib=24 violates RULE 1.1"), "{stdout}");
    assert!(stdout.contains("cores=16 violates RULE 1.1"), "{stdout}");
    assert!(
        stdout.contains("wall_time_s=7200 violates RULE 1.1"),
        "{stdout}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn negative_determinism_ceiling_unresolved_vvreg_missing_evidence_and_manifest_parity() {
    let repo = ScratchRepo::new("negatives");

    // Planted negative #4: invalid determinism ceiling upgrade (cross-isa over one-host default).
    write_file(
        &repo.dir,
        "kitchen-claims.json",
        &registry(&row(
            "gas-ranges",
            "unimplemented",
            "ungated",
            "no",
            "cross-isa",
            "[]",
            "null",
            r#"["vvreg:kitchen-astm-f1521-gas-open-top-eff"]"#,
            "overclaimed determinism",
        )),
    );
    let (ok, stdout) = run_check(&repo.dir);
    assert!(!ok, "determinism ceiling upgrade must fail:\n{stdout}");
    assert!(
        stdout.contains("exceeds owner crate") && stdout.contains("fs-scratch"),
        "{stdout}"
    );

    // Planted negative #5: unresolved vvreg:kitchen-* ID refuses.
    write_file(
        &repo.dir,
        "kitchen-claims.json",
        &registry(&row(
            "gas-ranges",
            "unimplemented",
            "ungated",
            "no",
            "one-host",
            "[]",
            "null",
            r#"["vvreg:kitchen-phantom-astm-9999"]"#,
            "phantom corpus",
        )),
    );
    let (ok, stdout) = run_check(&repo.dir);
    assert!(!ok, "unresolved vvreg ID must fail:\n{stdout}");
    assert!(stdout.contains("names no registered case_id"), "{stdout}");

    // Planted negative #6: forged missing evidence file refuses.
    write_file(
        &repo.dir,
        "kitchen-claims.json",
        &registry(&row(
            "gas-ranges",
            "implemented",
            "green",
            "no",
            "one-host",
            r#"[{"kind":"test","ref":"crates/fs-scratch/tests/nonexistent.rs::fake_oracle"}]"#,
            "null",
            r#"["vvreg:kitchen-astm-f1521-gas-open-top-eff"]"#,
            "forged evidence",
        )),
    );
    let (ok, stdout) = run_check(&repo.dir);
    assert!(!ok, "forged/missing evidence file must fail:\n{stdout}");
    assert!(stdout.contains("does not resolve in tree"), "{stdout}");

    // Planted negative #7: green claim on unimplemented family refuses even with real file path.
    write_file(
        &repo.dir,
        "kitchen-claims.json",
        &registry(&row(
            "gas-ranges",
            "unimplemented",
            "green",
            "no",
            "one-host",
            r#"[{"kind":"test","ref":"crates/fs-scratch/Cargo.toml"}]"#,
            "null",
            r#"["vvreg:kitchen-astm-f1521-gas-open-top-eff"]"#,
            "dishonest green",
        )),
    );
    let (ok, stdout) = run_check(&repo.dir);
    assert!(!ok, "unimplemented green claim must fail:\n{stdout}");
    assert!(
        stdout.contains("gate=green refused while implementation_status"),
        "{stdout}"
    );

    // Planted negative #8: manifest TSV with < 25% holdout partition refuses.
    write_file(
        &repo.dir,
        "data/vv-corpus/kitchen/kitchen-v1.tsv",
        "schema_version\tcase_id\tfamily\tlevel\tmetric\treference_value_si\tacceptance\tformula\tsource\tlicense\tretention\tstatus\tpartition\n\
         1\tkitchen-astm-f1521-gas-open-top-eff\tgas-ranges\tpublished-standard\teff\t3.85e-1\tinterval=0.35-0.42\tband\tASTM F1521\tfactual\tone scalar\treference-only\toracle-public\n",
    );
    write_file(
        &repo.dir,
        "kitchen-claims.json",
        &registry(&row(
            "gas-ranges",
            "unimplemented",
            "ungated",
            "no",
            "one-host",
            "[]",
            "null",
            r#"["vvreg:kitchen-astm-f1521-gas-open-top-eff"]"#,
            "seed",
        )),
    );
    let (ok, stdout) = run_check(&repo.dir);
    assert!(!ok, "manifest with <25% holdout must fail:\n{stdout}");
    assert!(stdout.contains("< 25%"), "{stdout}");
}

#[test]
fn negative_monotonicity_receipt_regression_and_stripped_receipt_link() {
    let repo = ScratchRepo::new("monotonicity");
    let receipt_path = "data/kitchens/grades/gas-ranges/receipt.jsonl";
    let receipt_ev = format!(r#"[{{"kind":"receipt","ref":"{receipt_path}"}}]"#);

    write_file(
        &repo.dir,
        receipt_path,
        "{\"scenario_id\":\"s-a\",\"verdict\":\"verified-inside\"}\n\
         {\"scenario_id\":\"s-b\",\"verdict\":\"outside\"}\n",
    );
    write_file(
        &repo.dir,
        "kitchen-claims.json",
        &registry(&row(
            "gas-ranges",
            "implemented",
            "refused",
            "no",
            "one-host",
            &receipt_ev,
            "null",
            r#"["vvreg:kitchen-astm-f1521-gas-open-top-eff"]"#,
            "s-b is outside",
        )),
    );
    repo.commit("baseline measured receipt");

    let (ok, stdout) = run_check(&repo.dir);
    assert!(ok, "baseline measured receipt should pass:\n{stdout}");

    // Planted negative #9: regressing verified-inside -> outside and outside -> failed-null-baseline fails.
    write_file(
        &repo.dir,
        receipt_path,
        "{\"scenario_id\":\"s-a\",\"verdict\":\"outside\"}\n\
         {\"scenario_id\":\"s-b\",\"verdict\":\"failed-null-baseline\"}\n",
    );
    let (ok, stdout) = run_check(&repo.dir);
    assert!(!ok, "receipt verdict regression must be rejected:\n{stdout}");
    assert!(
        stdout.contains("non-regression monotonicity gate")
            && stdout.contains("regressed from \\\"verified-inside\\\" to \\\"outside\\\"")
            && stdout.contains("regressed from \\\"outside\\\" to \\\"failed-null-baseline\\\""),
        "{stdout}"
    );

    // Restore baseline receipt, then strip receipt link from kitchen-claims.json -> refused.
    write_file(
        &repo.dir,
        receipt_path,
        "{\"scenario_id\":\"s-a\",\"verdict\":\"verified-inside\"}\n\
         {\"scenario_id\":\"s-b\",\"verdict\":\"outside\"}\n",
    );
    write_file(
        &repo.dir,
        "kitchen-claims.json",
        &registry(&row(
            "gas-ranges",
            "implemented",
            "ungated",
            "no",
            "one-host",
            r#"[{"kind":"test","ref":"crates/fs-scratch/Cargo.toml"}]"#,
            "null",
            r#"["vvreg:kitchen-astm-f1521-gas-open-top-eff"]"#,
            "dropped receipt link",
        )),
    );
    let (ok, stdout) = run_check(&repo.dir);
    assert!(!ok, "stripping measured receipt link must fail:\n{stdout}");
    assert!(
        stdout.contains("stripped from evidence") || stdout.contains("not cited in evidence"),
        "{stdout}"
    );

    // Positive transition: improving s-b outside -> verified-inside and promoting gate=green passes.
    write_file(
        &repo.dir,
        receipt_path,
        "{\"scenario_id\":\"s-a\",\"verdict\":\"verified-inside\"}\n\
         {\"scenario_id\":\"s-b\",\"verdict\":\"verified-inside\"}\n",
    );
    write_file(
        &repo.dir,
        "kitchen-claims.json",
        &registry(&row(
            "gas-ranges",
            "implemented",
            "green",
            "no",
            "one-host",
            &receipt_ev,
            "null",
            r#"["vvreg:kitchen-astm-f1521-gas-open-top-eff"]"#,
            "all scenarios verified-inside",
        )),
    );
    let (ok, stdout) = run_check(&repo.dir);
    assert!(ok, "genuine verdict improvement must pass:\n{stdout}");
    assert!(stdout.contains("outside -> verified-inside"), "{stdout}");
}
