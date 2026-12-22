//! End-to-end integration tests for live coarse-to-fine multifidelity candidate
//! pruning (`frankensim study --multifidelity-prune [--audit-prune]`),
//! mid-race interrupt/resume, constraint early-out via `Cx`, ledger retention,
//! and `frankensim compare <study-a> <study-b>` (bead `frankensim-rc-1109-root-3gc12.29.13`).

use std::path::{Path, PathBuf};
use std::process::Command;

#[allow(dead_code)]
#[path = "../src/json_read.rs"]
mod json_read;

use fs_blake3::ContentHash;
use fs_ledger::Ledger;
use json_read::JsonValue;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
}

fn frankensim_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_frankensim"))
}

fn make_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "fs_cli_29_13_{tag}_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn run_bin(args: &[&str]) -> (i32, String, String) {
    let out = Command::new(frankensim_bin())
        .args(args)
        .output()
        .expect("spawn frankensim");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn load_race_artifact(ledger_path: &Path, receipt: &JsonValue) -> JsonValue {
    let hex = receipt
        .str_field("multifidelity_race")
        .expect("receipt must carry multifidelity_race artifact hash");
    let hash = ContentHash::from_hex(hex).expect("valid 64-hex hash");
    let ledger = Ledger::open(ledger_path.to_str().unwrap()).expect("open ledger");
    let info = ledger
        .artifact_info(&hash)
        .expect("artifact info")
        .expect("race artifact present");
    assert_eq!(info.kind, "study-multifidelity-race");
    let bytes = ledger
        .get_artifact_bounded(&hash, 64 * 1024 * 1024)
        .expect("read artifact")
        .expect("race bytes");
    let text = std::str::from_utf8(&bytes).expect("race UTF-8");
    JsonValue::parse(text).expect("parse race JSON")
}

#[test]
fn heatsink_fin_spacing_study_pruned_matches_exhaustive_and_compares() {
    let root = repo_root();
    let dir = make_temp_dir("heatsink");
    let study = root.join("examples/studies/heatsink_fin_spacing_study.fsim");
    let db = dir.join("heatsink.db");
    let study_s = study.to_str().unwrap();
    let db_s = db.to_str().unwrap();

    // 1. Exhaustive run.
    let (code_ex, out_ex, err_ex) = run_bin(&["--json", "study", study_s, db_s]);
    assert_eq!(code_ex, 0, "exhaustive failed: {err_ex}");
    let json_ex = JsonValue::parse(&out_ex).expect("exhaustive JSON");
    let run_ex = json_ex.str_field("run").expect("ex run").to_owned();
    let rec_ex = json_ex.get("receipt").expect("ex receipt");
    let best_ex = rec_ex.get("best_design").expect("ex best");
    let ex_x = best_ex.get("x").unwrap().as_array().unwrap()[0]
        .as_f64()
        .unwrap();
    let ex_raw = best_ex.f64_field("raw_objective_qoi").unwrap();
    let ex_steps = rec_ex
        .get("solver_work")
        .unwrap()
        .f64_field("steps")
        .unwrap();
    let ex_unk = rec_ex
        .get("solver_work")
        .unwrap()
        .f64_field("unknown_steps")
        .unwrap();

    // 2. Live `--multifidelity-prune` run in the SAME ledger (Text mode to check user wording!).
    let (code_pr_txt, out_pr_txt, err_pr_txt) =
        run_bin(&["study", study_s, db_s, "--multifidelity-prune"]);
    assert_eq!(code_pr_txt, 0, "pruned text failed: {err_pr_txt}");
    assert!(
        out_pr_txt.contains("multifidelity_summary=Evaluated "),
        "text output must show user-facing summary: {out_pr_txt}"
    );
    assert!(
        out_pr_txt.contains("saved "),
        "text output must show savings percentage: {out_pr_txt}"
    );

    // Same-ledger idempotent JSON read of the pruned run.
    let (code_pr, out_pr, err_pr) =
        run_bin(&["--json", "study", study_s, db_s, "--multifidelity-prune"]);
    assert_eq!(code_pr, 0, "pruned json failed: {err_pr}");
    let json_pr = JsonValue::parse(&out_pr).expect("pruned JSON");
    let run_pr = json_pr.str_field("run").expect("pr run").to_owned();
    assert_ne!(run_ex, run_pr, "pruned run must have distinct receipt from exhaustive");
    let rec_pr = json_pr.get("receipt").expect("pr receipt");
    let best_pr = rec_pr.get("best_design").expect("pr best");
    let pr_x = best_pr.get("x").unwrap().as_array().unwrap()[0]
        .as_f64()
        .unwrap();
    let pr_raw = best_pr.f64_field("raw_objective_qoi").unwrap();
    let pr_steps = rec_pr
        .get("solver_work")
        .unwrap()
        .f64_field("steps")
        .unwrap();
    let pr_unk = rec_pr
        .get("solver_work")
        .unwrap()
        .f64_field("unknown_steps")
        .unwrap();

    assert!(
        (ex_x - pr_x).abs() <= 1e-12,
        "heatsink winner x must match exhaustive ({ex_x} vs {pr_x})"
    );
    assert!(
        (ex_raw - pr_raw).abs() <= 1e-9,
        "heatsink winner objective must match exhaustive ({ex_raw} vs {pr_raw})"
    );
    assert!(
        ex_steps / pr_steps >= 1.5,
        "heatsink must save >= 1.5x steps: exhaustive={ex_steps}, pruned={pr_steps} ({:.2}x)",
        ex_steps / pr_steps
    );
    assert!(
        ex_unk / pr_unk >= 1.5,
        "heatsink must save >= 1.5x unknown-steps: exhaustive={ex_unk}, pruned={pr_unk} ({:.2}x)",
        ex_unk / pr_unk
    );

    // Inspect retained ledger race artifact: cancelled candidates + terminating intervals + event log.
    let race = load_race_artifact(&db, rec_pr);
    assert_eq!(race.str_field("axis"), Some("voxel-grid"));
    let cancelled = race
        .get("cancelled_candidates")
        .and_then(JsonValue::as_array)
        .expect("cancelled_candidates array");
    assert!(!cancelled.is_empty(), "heatsink race must cancel losing candidates");
    for c in cancelled {
        assert!(
            c.get("objective_interval").and_then(JsonValue::as_array).is_some(),
            "cancelled candidate must retain terminating interval: {c:?}"
        );
        assert!(
            c.str_field("cancel_reason").is_some(),
            "cancelled candidate must retain cancel_reason"
        );
    }
    let log = race
        .get("event_log")
        .and_then(JsonValue::as_array)
        .expect("event_log array");
    assert!(
        log.iter().any(|e| e.str_field("action") == Some("cancelled")),
        "event_log must record candidate cancellation entries"
    );
    for entry in log {
        assert!(entry.f64_field("candidate_id").is_some());
        assert!(entry.str_field("resolution").is_some());
        assert!(entry.str_field("action").is_some());
        assert!(entry.f64_field("steps").is_some());
    }

    // 3. Audit run (`--multifidelity-prune --audit-prune`): zero wrong cancellations.
    let (code_au, out_au, err_au) = run_bin(&[
        "--json",
        "study",
        study_s,
        db_s,
        "--multifidelity-prune",
        "--audit-prune",
    ]);
    assert_eq!(code_au, 0, "audit failed: {err_au}");
    let json_au = JsonValue::parse(&out_au).expect("audit JSON");
    let mp_au = json_au
        .get("receipt")
        .and_then(|r| r.get("multifidelity_prune"))
        .expect("audit multifidelity_prune");
    assert_eq!(mp_au.f64_field("wrong_cancellations"), Some(0.0));
    assert!(
        mp_au.f64_field("audit_checked").unwrap_or(0.0) >= 1.0,
        "audit must finish cancelled candidates at fine"
    );

    // 4. `frankensim compare <exhaustive> <pruned> <ledger.db>`.
    let (code_cmp, out_cmp, err_cmp) = run_bin(&["--json", "compare", &run_ex, &run_pr, db_s]);
    assert_eq!(code_cmp, 0, "compare failed: {err_cmp}");
    let cmp = JsonValue::parse(&out_cmp).expect("compare JSON");
    assert_eq!(cmp.str_field("kind"), Some("study"));
    assert_eq!(cmp.get("winner_same"), Some(&JsonValue::Bool(true)));
    assert!(cmp.f64_field("step_savings_ratio").unwrap() >= 1.5);
    assert!(cmp.f64_field("work_savings_ratio").unwrap() >= 1.5);
}

#[test]
fn hairspring_rate_study_pruned_matches_exhaustive_and_compares() {
    let root = repo_root();
    let dir = make_temp_dir("hairspring");
    let study = root.join("examples/studies/hairspring_rate_study.fsim");
    let db = dir.join("hairspring.db");
    let study_s = study.to_str().unwrap();
    let db_s = db.to_str().unwrap();

    let (code_ex, out_ex, err_ex) = run_bin(&["--json", "study", study_s, db_s]);
    assert_eq!(code_ex, 0, "exhaustive failed: {err_ex}");
    let json_ex = JsonValue::parse(&out_ex).expect("exhaustive JSON");
    let run_ex = json_ex.str_field("run").expect("ex run").to_owned();
    let rec_ex = json_ex.get("receipt").expect("ex receipt");
    let best_ex = rec_ex.get("best_design").expect("ex best");
    let ex_x = best_ex.get("x").unwrap().as_array().unwrap()[0]
        .as_f64()
        .unwrap();
    let ex_raw = best_ex.f64_field("raw_objective_qoi").unwrap();
    let ex_steps = rec_ex
        .get("solver_work")
        .unwrap()
        .f64_field("steps")
        .unwrap();
    let ex_unk = rec_ex
        .get("solver_work")
        .unwrap()
        .f64_field("unknown_steps")
        .unwrap();

    let (code_pr, out_pr, err_pr) =
        run_bin(&["--json", "study", study_s, db_s, "--multifidelity-prune"]);
    assert_eq!(code_pr, 0, "pruned failed: {err_pr}");
    let json_pr = JsonValue::parse(&out_pr).expect("pruned JSON");
    let run_pr = json_pr.str_field("run").expect("pr run").to_owned();
    let rec_pr = json_pr.get("receipt").expect("pr receipt");
    let best_pr = rec_pr.get("best_design").expect("pr best");
    let pr_x = best_pr.get("x").unwrap().as_array().unwrap()[0]
        .as_f64()
        .unwrap();
    let pr_raw = best_pr.f64_field("raw_objective_qoi").unwrap();
    let pr_steps = rec_pr
        .get("solver_work")
        .unwrap()
        .f64_field("steps")
        .unwrap();
    let pr_unk = rec_pr
        .get("solver_work")
        .unwrap()
        .f64_field("unknown_steps")
        .unwrap();

    assert!(
        (ex_x - pr_x).abs() <= 1e-12,
        "hairspring winner x must match exhaustive ({ex_x} vs {pr_x})"
    );
    assert!(
        (ex_raw - pr_raw).abs() <= 1e-9,
        "hairspring winner beat frequency must match exhaustive ({ex_raw} vs {pr_raw})"
    );
    assert!(
        ex_steps / pr_steps >= 1.5,
        "hairspring must save >= 1.5x steps: exhaustive={ex_steps}, pruned={pr_steps} ({:.2}x)",
        ex_steps / pr_steps
    );
    assert!(
        ex_unk / pr_unk >= 1.5,
        "hairspring must save >= 1.5x unknown-steps: exhaustive={ex_unk}, pruned={pr_unk} ({:.2}x)",
        ex_unk / pr_unk
    );

    let race = load_race_artifact(&db, rec_pr);
    assert_eq!(race.str_field("axis"), Some("time-step"));
    let cancelled = race
        .get("cancelled_candidates")
        .and_then(JsonValue::as_array)
        .expect("cancelled_candidates");
    assert!(
        cancelled.len() >= 5,
        "hairspring must cancel losing candidates; got {}",
        cancelled.len()
    );

    let (code_au, out_au, err_au) = run_bin(&[
        "--json",
        "study",
        study_s,
        db_s,
        "--multifidelity-prune",
        "--audit-prune",
    ]);
    assert_eq!(code_au, 0, "audit failed: {err_au}");
    let json_au = JsonValue::parse(&out_au).expect("audit JSON");
    let mp_au = json_au
        .get("receipt")
        .and_then(|r| r.get("multifidelity_prune"))
        .expect("audit multifidelity_prune");
    assert_eq!(mp_au.f64_field("wrong_cancellations"), Some(0.0));
    assert_eq!(
        mp_au.f64_field("audit_checked"),
        Some(cancelled.len() as f64)
    );

    let (code_cmp, out_cmp, err_cmp) = run_bin(&["--json", "compare", &run_ex, &run_pr, db_s]);
    assert_eq!(code_cmp, 0, "compare failed: {err_cmp}");
    let cmp = JsonValue::parse(&out_cmp).expect("compare JSON");
    assert_eq!(cmp.str_field("kind"), Some("study"));
    assert_eq!(cmp.get("winner_same"), Some(&JsonValue::Bool(true)));
    assert!(cmp.f64_field("step_savings_ratio").unwrap() >= 1.5);
    assert!(cmp.f64_field("work_savings_ratio").unwrap() >= 1.5);
}

#[test]
fn interrupt_and_resume_mid_race_matches_uninterrupted_bit_for_bit() {
    let root = repo_root();
    let dir = make_temp_dir("resume");
    let study = root.join("examples/studies/hairspring_rate_study.fsim");
    let study_s = study.to_str().unwrap();

    // 1. Uninterrupted pruned run in db_full.
    let db_full = dir.join("full.db");
    let (code_f, out_f, err_f) = run_bin(&[
        "--json",
        "study",
        study_s,
        db_full.to_str().unwrap(),
        "--multifidelity-prune",
    ]);
    assert_eq!(code_f, 0, "full failed: {err_f}");
    let rec_f = JsonValue::parse(&out_f)
        .unwrap()
        .get("receipt")
        .unwrap()
        .clone();
    let race_f = load_race_artifact(&db_full, &rec_f);

    // 2. Interrupted mid-race with `--budget 4`, then resumed in chunks of 4 until completed!
    let db_split = dir.join("split.db");
    let split_s = db_split.to_str().unwrap();
    let (mut code, mut stdout, mut stderr) = run_bin(&[
        "--json",
        "study",
        study_s,
        split_s,
        "--multifidelity-prune",
        "--budget",
        "4",
    ]);
    assert_eq!(code, 0, "first slice failed: {stderr}");
    let mut env = JsonValue::parse(&stdout).expect("slice 1 json");
    assert_eq!(
        env.str_field("study_status"),
        Some("paused"),
        "budget 4 must pause mid-race: {stdout}"
    );
    let mut slices = 1usize;
    while env.str_field("study_status") == Some("paused") {
        let ptr = env.str_field("run").unwrap().to_owned();
        (code, stdout, stderr) =
            run_bin(&["--json", "study", "--resume", &ptr, split_s, "--budget", "4"]);
        assert_eq!(code, 0, "resume slice {slices} failed: {stderr}");
        env = JsonValue::parse(&stdout).expect("resume slice json");
        slices += 1;
        assert!(slices < 30, "resume loop did not converge");
    }
    assert!(slices >= 3, "expected multiple resume slices, got {slices}");
    assert_eq!(env.str_field("study_status"), Some("completed"));
    let rec_s = env.get("receipt").unwrap().clone();
    let race_s = load_race_artifact(&db_split, &rec_s);

    assert_eq!(
        rec_f.get("best_design"),
        rec_s.get("best_design"),
        "resumed winner must match uninterrupted bit-for-bit"
    );
    assert_eq!(
        rec_f.get("solver_work"),
        rec_s.get("solver_work"),
        "resumed solver work must match uninterrupted bit-for-bit"
    );
    assert_eq!(
        race_f.get("cancelled_candidates"),
        race_s.get("cancelled_candidates"),
        "resumed cancelled candidate set must match uninterrupted"
    );
    assert_eq!(
        race_f.get("event_log"),
        race_s.get("event_log"),
        "resumed event log must match uninterrupted"
    );
}

#[test]
fn constraint_certain_violation_cancels_candidate_via_cx() {
    let root = repo_root();
    let dir = make_temp_dir("constraint");
    // Build a constrained DOE study over heatsink_fin_spacing where fin_peak_temp must stay
    // below 313.095 K (so narrow-channel designs ~313.10..313.13 K violate the constraint
    // with certainty and are cancelled via Cx, while wide-channel 1.10mm ~313.076 K passes!).
    let study_src = std::fs::read_to_string(
        root.join("examples/studies/heatsink_fin_spacing_study.fsim"),
    )
    .expect("read heatsink study")
    .replace(
        "../assemblies/",
        &format!("{}/examples/assemblies/", root.display()),
    )
    .replace("(allow \"fs-dfo\")", "(allow \"fs-uq\")")
    .replace(":method auto", ":method doe")
    .replace(
        "(objective :probe \"fin_peak_temp\" :stat final :sense minimize)",
        "(objective :probe \"fin_peak_temp\" :stat final :sense minimize)\n  (constraint \"tight_fin_cap\" :probe \"fin_peak_temp\" :stat final :relation at-most :limit 313.095K)",
    );
    let study_path = dir.join("constrained_heatsink.fsim");
    std::fs::write(&study_path, study_src).expect("write constrained study");
    let db = dir.join("constrained.db");

    let (code, out, err) = run_bin(&[
        "--json",
        "study",
        study_path.to_str().unwrap(),
        db.to_str().unwrap(),
        "--multifidelity-prune",
        "--audit-prune",
    ]);
    assert_eq!(code, 0, "constrained study failed: {err}");
    let env = JsonValue::parse(&out).expect("constrained json");
    let rec = env.get("receipt").expect("receipt");
    let mp = rec.get("multifidelity_prune").expect("multifidelity_prune");
    assert_eq!(mp.f64_field("wrong_cancellations"), Some(0.0));
    assert!(
        mp.f64_field("constraint_cancellations").unwrap_or(0.0) >= 1.0,
        "certain constraint violation must trigger constraint cancellation: {mp:?}"
    );
    let race = load_race_artifact(&db, rec);
    let cancelled = race
        .get("cancelled_candidates")
        .and_then(JsonValue::as_array)
        .unwrap();
    assert!(
        cancelled.iter().any(|c| c
            .str_field("cancel_reason")
            .is_some_and(|r| r.contains("constraint-certain-violation"))),
        "ledger race artifact must retain constraint-certain-violation reason"
    );
    let best = rec.get("best_design").unwrap();
    assert_eq!(best.get("feasible"), Some(&JsonValue::Bool(true)));
}

#[test]
fn negative_flags_and_bad_study_compare_refuse_cleanly() {
    let root = repo_root();
    let dir = make_temp_dir("negative");
    let study = root.join("examples/studies/heatsink_fin_spacing_study.fsim");
    let db = dir.join("neg.db");

    // 1. `--audit-prune` without `--multifidelity-prune` must refuse with usage error.
    let (code_au, _out_au, err_au) = run_bin(&[
        "--json",
        "study",
        study.to_str().unwrap(),
        db.to_str().unwrap(),
        "--audit-prune",
    ]);
    assert_ne!(code_au, 0, "--audit-prune alone must refuse");
    assert!(err_au.contains("cli-study-usage"), "{err_au}");

    // 2. `compare` on nonexistent `study-<hash>` must refuse cleanly.
    let missing = format!("study-{}", "0".repeat(64));
    let (code_cmp, _out_cmp, err_cmp) =
        run_bin(&["--json", "compare", &missing, &missing, db.to_str().unwrap()]);
    assert_ne!(code_cmp, 0, "compare on missing study must refuse");
    assert!(err_cmp.contains("cli-compare-study-load") || err_cmp.contains("cli-"), "{err_cmp}");
}
