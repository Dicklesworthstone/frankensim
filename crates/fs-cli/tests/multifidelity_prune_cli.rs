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

fn assert_work(receipt: &JsonValue, race: &JsonValue) {
    let log = race.get("event_log").unwrap().as_array().unwrap();
    let paid = receipt.get("solver_work").unwrap();
    for key in ["steps", "unknown_steps"] {
        let mut total = 0.0;
        let mut audit = 0.0;
        for e in log {
            let cost = e.f64_field(key).unwrap();
            total += cost;
            if e.str_field("action").unwrap().starts_with("audit-") {
                audit += cost;
            }
        }
        assert_eq!(paid.f64_field(key), Some(total), "{key}: {race:?}");
        assert_eq!(race.f64_field(&format!("total_{key}")), Some(total));
        assert_eq!(race.f64_field(&format!("audit_{key}")), Some(audit));
    }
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
    // The saving is in work. Every design is first solved on the coarse grid, so the number of steps may
    // even rise. It looked like 1.6x fewer steps while the exhaustive search solved the design on the
    // bound twice more (`frankensim-cb5jc`).
    assert!(
        ex_unk / pr_unk >= 1.5,
        "heatsink must save >= 1.5x unknown-steps: exhaustive={ex_unk}, pruned={pr_unk} ({:.2}x)",
        ex_unk / pr_unk
    );

    // Inspect retained ledger race artifact: cancelled candidates + terminating intervals + event log.
    let race = load_race_artifact(&db, rec_pr);
    assert_eq!(race.str_field("axis"), Some("voxel-grid"));
    assert_eq!(race.str_field("audit_status"), Some("disabled"));
    assert_eq!(race.get("wrong_cancellations"), Some(&JsonValue::Null));
    assert_work(rec_pr, &race);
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
    let rec_au = json_au.get("receipt").unwrap();
    let run_au = json_au.str_field("run").unwrap();
    let race_au = load_race_artifact(&db, rec_au);
    assert_work(rec_au, &race_au);
    assert_eq!(mp_au.str_field("audit_status"), Some("complete"));
    assert_eq!(mp_au.f64_field("audit_unresolved"), Some(0.0));
    assert_eq!(mp_au.str_field("savings_basis"), Some("projected-all-fine"));
    assert_eq!(rec_au.get("best_design"), rec_pr.get("best_design"));
    let (code, out, err) = run_bin(&["--json", "report", run_au, db_s]);
    assert_eq!(code, 0, "reopen audited design: {err}");
    let report = JsonValue::parse(&out).unwrap();
    let saved = std::fs::read_to_string(report.str_field("report_json").unwrap()).unwrap();
    let reopened = JsonValue::parse(&saved).unwrap();
    assert_eq!(reopened.get("best_design"), rec_au.get("best_design"));
    assert_eq!(reopened.get("solver_work"), rec_au.get("solver_work"));

    let (code, out, err) = run_bin(&["--json", "compare", &run_ex, run_au, db_s]);
    assert_eq!(code, 0, "compare audit: {err}");
    let audited = JsonValue::parse(&out).unwrap();
    assert_eq!(audited.get("winner_same"), Some(&JsonValue::Bool(true)), "{out}");
    assert_eq!(audited.f64_field("right_steps"), mp_au.f64_field("total_steps"));
    assert_eq!(audited.f64_field("right_unknown_steps"), mp_au.f64_field("total_unknown_steps"));
    assert_eq!(audited.f64_field("right_audit_steps"), mp_au.f64_field("audit_steps"));
    // An audit can take more steps but touch fewer unknowns overall.
    assert!(audited.f64_field("step_savings_pct").unwrap() < 0.0, "{out}");
    let paid = mp_au.f64_field("total_unknown_steps").unwrap();
    let actual = audited.f64_field("work_savings_pct").unwrap();
    assert!((actual - 100.0 * (1.0 - paid / ex_unk)).abs() < 1e-10, "{out}");
    let (code, text, err) = run_bin(&["compare", &run_ex, run_au, db_s]);
    assert_eq!(code, 0, "{err}");
    for key in ["right_steps", "right_audit_steps", "right_audit_unknown_steps", "right_unknown_steps", "work_savings_pct"] {
        let value = audited.get(key).unwrap().number_raw().unwrap();
        assert!(text.lines().any(|line| line == format!("{key}={value}")), "{text}");
    }

    // 4. `frankensim compare <exhaustive> <pruned> <ledger.db>`.
    let (code_cmp, out_cmp, err_cmp) = run_bin(&["--json", "compare", &run_ex, &run_pr, db_s]);
    assert_eq!(code_cmp, 0, "compare failed: {err_cmp}");
    let cmp = JsonValue::parse(&out_cmp).expect("compare JSON");
    assert_eq!(cmp.str_field("kind"), Some("study"));
    assert_eq!(cmp.get("winner_same"), Some(&JsonValue::Bool(true)));
    let step_ratio = cmp.f64_field("step_savings_ratio").unwrap();
    assert!(
        (step_ratio - ex_steps / pr_steps).abs() < 1.0e-12,
        "{step_ratio}"
    );
    assert!(cmp.f64_field("work_savings_ratio").unwrap() >= 1.5);
}

#[test]
fn hairspring_rate_study_pruned_reaches_the_same_rate_for_less_work() {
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

    // The study asks for 4 Hz. The race steers by coarse solves, so it tries other designs than the full
    // search near the end and stops at another thickness. The last designs beat almost alike, no coarse
    // solve can tell them apart, and the saving is smaller than on the heatsink.
    for (name, raw) in [("exhaustive", ex_raw), ("pruned", pr_raw)] {
        assert!((raw - 4.0).abs() < 1.0e-4, "{name} ends at {raw} Hz");
    }
    assert!(
        pr_unk < ex_unk,
        "pruning must save work: exhaustive={ex_unk}, pruned={pr_unk}"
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
    assert_eq!(
        cmp.get("winner_same"),
        Some(&JsonValue::Bool((ex_x - pr_x).abs() <= 1.0e-12))
    );
    for (key, full, pruned) in [
        ("step_savings_ratio", ex_steps, pr_steps),
        ("work_savings_ratio", ex_unk, pr_unk),
    ] {
        let told = cmp.f64_field(key).unwrap();
        assert!((told - full / pruned).abs() < 1.0e-12, "{key} {told}");
    }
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
        "--audit-prune",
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
        "--audit-prune",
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
    let mut paused_in_audit = false;
    while env.str_field("study_status") == Some("paused") {
        let summary = env.get("receipt").unwrap().get("multifidelity_prune").unwrap();
        if summary.f64_field("audit_checked").unwrap() > 0.0 {
            assert_eq!(summary.str_field("audit_status"), Some("incomplete"));
            assert_eq!(summary.get("wrong_cancellations"), Some(&JsonValue::Null));
            paused_in_audit = true;
        }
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
    assert!(paused_in_audit, "must pause after at least one independent audit");
    assert_work(&rec_s, &race_s);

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
fn final_constraint_is_only_a_screen_and_the_audit_settles_it() {
    let root = repo_root();
    let dir = make_temp_dir("constraint");
    // Build a constrained DOE study over heatsink_fin_spacing where fin_peak_temp must stay
    // below 313.095 K (so narrow-channel designs ~313.10..313.13 K violate the constraint
    // on the coarse screen, while wide-channel 1.10mm ~313.076 K passes).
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
        "expected a coarse constraint screen: {mp:?}"
    );
    let race = load_race_artifact(&db, rec);
    let cancelled = race
        .get("cancelled_candidates")
        .and_then(JsonValue::as_array)
        .unwrap();
    assert!(
        cancelled.iter().any(|c| c
            .str_field("cancel_reason")
            .is_some_and(|r| r.contains("heuristic-constraint-screen"))),
        "final sample has no monotone prefix bound"
    );
    assert_eq!(mp.f64_field("audit_unresolved"), Some(0.0));
    assert_work(rec, &race);
    let best = rec.get("best_design").unwrap();
    assert_eq!(best.get("feasible"), Some(&JsonValue::Bool(true)));
    assert!(mp.str_field("summary").unwrap().contains("more unknown-steps"));
}

#[test]
fn audit_restores_the_better_spring_and_charges_more_than_the_full_sweep() {
    // The coarse time step reverses the terminal velocity ranking. A
    // 0.4 mm travel limit rules out the fast, long-travel alternative.
    let root = repo_root();
    let dir = make_temp_dir("travel");
    let study_path = dir.join("spring.fsim");
    let study = format!(
        r#"(assembly-study "spring_response"
  (units si)
  (seed 0x614202)
  (versions (schema 1))
  (budget (wall-time 60s) (memory 256MiB) (max-evals 12))
  (capability (allow "fs-system") (allow "fs-uq"))
  (model
    :assembly "{}/examples/assemblies/forced_oscillator.fsim"
    :materials ("{}/examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk")
    :interfaces ()
    :analysis transient)
  (kind design)
  (variables
    (var "stiffness" :target (joint "spring_damper" "stiffness")
      :initial 50000N/m :bounds (20000N/m 160000N/m)))
  (objective :probe "mass_vel" :stat final :sense maximize)
  (constraint "travel" :probe "mass_pos" :stat max :relation at-most :limit 0.0004m)
  (optimizer :method doe :max-iters 10)
)
"#,
        root.display(),
        root.display(),
    );
    std::fs::write(&study_path, study).unwrap();
    let db = dir.join("travel.db");
    let db_s = db.to_str().unwrap();
    let study_s = study_path.to_str().unwrap();
    let run = |flags: &[&str]| {
        let mut args = vec!["--json", "study", study_s, db_s];
        args.extend_from_slice(flags);
        let (code, out, err) = run_bin(&args);
        assert_eq!(code, 0, "{err}");
        JsonValue::parse(&out).unwrap()
    };
    let exhaustive = run(&[]);
    let screened = run(&["--multifidelity-prune"]);
    let env = run(&["--multifidelity-prune", "--audit-prune"]);
    let rec = env.get("receipt").unwrap();
    let race = load_race_artifact(&db, rec);
    assert_work(rec, &race);
    assert_eq!(race.f64_field("audit_checked"), Some(9.0));
    assert_eq!(race.f64_field("wrong_cancellations"), Some(2.0));
    assert_eq!(race.f64_field("screened_leader_id"), Some(8.0));
    assert_eq!(race.f64_field("winner_id"), Some(2.0));
    let best = exhaustive.get("receipt").unwrap().get("best_design").unwrap();
    assert_eq!(rec.get("best_design"), Some(best));
    assert_eq!(rec.get("optimum_budget_design_x"), best.get("x"));
    let id = env.str_field("run").unwrap();
    let (code, out, err) = run_bin(&["--json", "report", id, db_s]);
    assert_eq!(code, 0, "{err}");
    let report = JsonValue::parse(&out).unwrap();
    let saved = std::fs::read_to_string(report.str_field("report_json").unwrap()).unwrap();
    let reopened = JsonValue::parse(&saved).unwrap();
    assert_eq!(reopened.get("best_design"), Some(best));
    assert_eq!(reopened.get("optimum_budget_design_x"), best.get("x"));
    let baseline = exhaustive.str_field("run").unwrap();
    for (other, saves_work) in [(&screened, true), (&env, false)] {
        let id = other.str_field("run").unwrap();
        let (code, out, err) = run_bin(&["--json", "compare", baseline, id, db_s]);
        assert_eq!(code, 0, "{err}");
        let cmp = JsonValue::parse(&out).unwrap();
        assert_eq!(cmp.get("winner_same"), Some(&JsonValue::Bool(!saves_work)), "{out}");
        let delta = cmp.f64_field("objective_delta").unwrap();
        if saves_work {
            assert!(delta < 0.0, "{out}");
        } else {
            assert_eq!(delta, 0.0, "{out}");
        }
        let left = cmp.f64_field("left_unknown_steps").unwrap();
        let right = cmp.f64_field("right_unknown_steps").unwrap();
        let pct = cmp.f64_field("work_savings_pct").unwrap();
        assert_eq!(pct > 0.0, saves_work, "{out}");
        assert!((pct - 100.0 * (1.0 - right / left)).abs() < 1e-10);
    }
}

#[test]
fn only_a_fine_running_maximum_proves_a_prefix_violation() {
    let root = repo_root();
    let dir = make_temp_dir("max-prefix");
    let path = dir.join("max.fsim");
    let db = dir.join("max.db");
    let src = std::fs::read_to_string(root.join("examples/studies/heatsink_fin_spacing_study.fsim"))
        .unwrap()
        .replace("../assemblies/", &format!("{}/examples/assemblies/", root.display()))
        .replace("(allow \"fs-dfo\")", "(allow \"fs-uq\")")
        .replace(":method auto", ":method doe")
        .replace("(max-evals 10)", "(max-evals 6)")
        .replace("(optimizer ", "(constraint \"peak_cap\" :probe \"fin_peak_temp\" :stat max :relation at-most :limit 1K)\n  (optimizer ");
    std::fs::write(&path, src).unwrap();
    let db_s = db.to_str().unwrap();
    let (code, out, err) = run_bin(&[
        "--json", "study", path.to_str().unwrap(), db_s, "--multifidelity-prune", "--audit-prune",
    ]);
    assert_eq!(code, 0, "fine prefix: {err}");
    let env = JsonValue::parse(&out).unwrap();
    let rec = env.get("receipt").unwrap();
    let race = load_race_artifact(&db, rec);
    let events = race.get("event_log").unwrap().as_array().unwrap();
    let prefix = events.iter().find(|e| {
        e.str_field("action") == Some("cancelled-mid-solve")
            && e.str_field("reason").is_some_and(|r| r.contains("fine-constraint-prefix(peak_cap Max"))
    }).unwrap_or_else(|| panic!("no fine prefix: {events:?}"));
    let check = events.iter().find(|e| {
        e.str_field("action") == Some("audit-confirmed-loser")
            && e.get("candidate_id") == prefix.get("candidate_id")
    }).unwrap_or_else(|| panic!("no independent audit: {events:?}"));
    assert_eq!(prefix.get("resolution"), check.get("resolution"));
    assert_eq!(prefix.f64_field("steps"), Some(1.0), "{prefix:?}");
    assert_eq!(check.f64_field("steps"), Some(10.0), "{check:?}");
    assert_eq!(race.f64_field("audit_unresolved"), Some(0.0));
    assert_eq!(race.f64_field("wrong_cancellations"), Some(0.0));
    assert_work(rec, &race);

    let run = env.str_field("run").unwrap();
    let (code, out, err) = run_bin(&["--json", "compare", run, run, db_s]);
    assert_eq!(code, 0, "{err}");
    let cmp = JsonValue::parse(&out).unwrap();
    assert_eq!(cmp.get("comparable"), Some(&JsonValue::Bool(false)), "{out}");
    for key in ["winner_same", "objective_delta", "step_savings_pct", "work_savings_ratio"] {
        assert_eq!(cmp.get(key), Some(&JsonValue::Null), "{key}: {out}");
    }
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
