//! End-to-end integration tests for `frankensim fork`, content-addressed &
//! slack-certified selective stage recomputation (`fs-recompute`), `compare`
//! parent-vs-fork input-first reporting, artifact corruption recompute, and
//! insufficient-slack refusal (bead `frankensim-rc-1109-root-3gc12.29.30`).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use fs_blake3::ContentHash;
use fs_cli::exit;
use fs_ledger::{ExtensionTable, Ledger, MAIN_BRANCH};

fn repo_path(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel)
}

fn scratch_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "frankensim_29_30_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

fn extract_json_str(json: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\":\"");
    let start = json.find(&pat)? + pat.len();
    let end = json[start..].find('"')?;
    Some(json[start..start + end].to_string())
}

fn extract_recompute_stages(json: &str) -> (BTreeSet<String>, BTreeSet<String>) {
    let mut reused = BTreeSet::new();
    let mut ran = BTreeSet::new();
    let Some(log_start) = json.find("\"recompute_log\":[") else {
        return (reused, ran);
    };
    let mut rest = &json[log_start..];
    while let Some(pos) = rest.find("{\"stage\":\"") {
        let s_start = pos + "{\"stage\":\"".len();
        let Some(s_end) = rest[s_start..].find('"') else {
            break;
        };
        let stage = rest[s_start..s_start + s_end].to_string();
        let tail = &rest[s_start + s_end..];
        let is_reused = tail
            .find("\"reused\":")
            .is_some_and(|rp| tail[rp + "\"reused\":".len()..].starts_with("true"));
        if is_reused {
            reused.insert(stage);
        } else {
            ran.insert(stage);
        }
        rest = &rest[s_start + s_end..];
    }
    (reused, ran)
}

fn extract_stage_entry<'a>(json: &'a str, stage: &str) -> Option<&'a str> {
    let pat = format!("{{\"stage\":\"{stage}\"");
    let start = json.find(&pat)?;
    let end = json[start..].find('}')? + 1;
    Some(&json[start..start + end])
}

fn extract_json_f64(slice: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{key}\":");
    let start = slice.find(&pat)? + pat.len();
    let rest = slice[start..].trim_start();
    let end = rest
        .find(|c: char| !matches!(c, '0'..='9' | '.' | '-' | '+' | 'e' | 'E'))
        .unwrap_or(rest.len());
    rest[..end].parse::<f64>().ok()
}

fn extract_qoi_value_from_ledger(db: &Path, run_id: &str, qoi_name: &str) -> f64 {
    let exp = fs_cli::run([
        "--json".to_string(),
        "report".to_string(),
        run_id.to_string(),
        db.to_string_lossy().into_owned(),
    ]);
    assert_eq!(exp.exit_code, exit::SUCCESS, "report {run_id}: {}", exp.stderr);
    let report_json_path = extract_json_str(&exp.stdout, "report_json").expect("report_json path");
    let text = std::fs::read_to_string(&report_json_path).expect("read report json");
    let needle_compact = format!("\"name\":\"{qoi_name}\"");
    let needle_pretty = format!("\"name\": \"{qoi_name}\"");
    let pos = text
        .find(&needle_compact)
        .or_else(|| text.find(&needle_pretty))
        .unwrap_or_else(|| panic!("qoi row `{qoi_name}` in report json: {text}"));
    let window = &text[pos..text.len().min(pos + 600)];
    extract_json_f64(window, "nominal_value")
        .or_else(|| extract_json_f64(window, "value"))
        .unwrap_or_else(|| panic!("no numeric value for {qoi_name} in {window}"))
}

fn setup_heatsink_parent(dir: &Path) -> (PathBuf, String, PathBuf, PathBuf) {
    let fsim = repo_path("examples/heatsink-fan/heatsink-fan.fsim");
    let stl = repo_path("examples/heatsink-fan/heatsink.stl");
    let pack = repo_path("data/reference-project/aa6061.fsmcdpk");
    let db = dir.join("heatsink.db");

    let imp = fs_cli::run([
        "import".to_string(),
        fsim.to_string_lossy().into_owned(),
        stl.to_string_lossy().into_owned(),
        db.to_string_lossy().into_owned(),
        "--unit".to_string(),
        "m".to_string(),
        "--max-hole-edges".to_string(),
        "0".to_string(),
    ]);
    assert_eq!(imp.exit_code, exit::SUCCESS, "import: {}", imp.stderr);

    let solved = fs_cli::run([
        "--json".to_string(),
        "solve".to_string(),
        fsim.to_string_lossy().into_owned(),
        db.to_string_lossy().into_owned(),
        "--materials".to_string(),
        pack.to_string_lossy().into_owned(),
    ]);
    assert_eq!(solved.exit_code, exit::SUCCESS, "solve: {}", solved.stderr);
    let parent_run = extract_json_str(&solved.stdout, "run").expect("parent run id");
    (db, parent_run, stl, pack)
}

fn fresh_heatsink_solve_with_replacement(
    dir: &Path,
    tag: &str,
    from: &str,
    to: &str,
    stl: &Path,
    pack: &Path,
) -> (PathBuf, String) {
    let base = std::fs::read_to_string(repo_path("examples/heatsink-fan/heatsink-fan.fsim"))
        .expect("read base fsim");
    assert!(base.contains(from), "base fsim must contain `{from}`");
    let mutated = base.replacen(from, to, 1);
    let fresh_dir = dir.join(format!("fresh_{tag}"));
    std::fs::create_dir_all(&fresh_dir).expect("create fresh dir");
    let fsim_path = fresh_dir.join(format!("fresh_{tag}.fsim"));
    std::fs::write(&fsim_path, mutated).expect("write mutated fsim");
    let fresh_db = fresh_dir.join("fresh.db");

    let imp = fs_cli::run([
        "import".to_string(),
        fsim_path.to_string_lossy().into_owned(),
        stl.to_string_lossy().into_owned(),
        fresh_db.to_string_lossy().into_owned(),
        "--unit".to_string(),
        "m".to_string(),
        "--max-hole-edges".to_string(),
        "0".to_string(),
    ]);
    assert_eq!(imp.exit_code, exit::SUCCESS, "fresh import: {}", imp.stderr);

    let solved = fs_cli::run([
        "--json".to_string(),
        "solve".to_string(),
        fsim_path.to_string_lossy().into_owned(),
        fresh_db.to_string_lossy().into_owned(),
        "--materials".to_string(),
        pack.to_string_lossy().into_owned(),
    ]);
    assert_eq!(solved.exit_code, exit::SUCCESS, "fresh solve: {}", solved.stderr);
    let run_id = extract_json_str(&solved.stdout, "run").expect("fresh run id");
    (fresh_db, run_id)
}

/// End-to-end heatsink workflow: import -> solve -> fork with new power ->
/// report BOTH parent and fork -> compare parent vs fork (changed input FIRST,
/// then what moved) -> verify real Ledger::fork branch + full recompute log.
#[test]
fn heatsink_fork_end_to_end_new_power_reports_both_and_compare_names_changed_input_first() {
    let dir = scratch_dir("heatsink_e2e");
    let (db, parent_run, _stl, _pack) = setup_heatsink_parent(&dir);

    let forked = fs_cli::run([
        "--json".to_string(),
        "fork".to_string(),
        parent_run.clone(),
        db.to_string_lossy().into_owned(),
        "--set".to_string(),
        "power=4W".to_string(),
    ]);
    assert_eq!(forked.exit_code, exit::SUCCESS, "fork: {}", forked.stderr);
    let fork_run = extract_json_str(&forked.stdout, "run").expect("fork run id");
    assert_ne!(fork_run, parent_run);
    assert_eq!(
        extract_json_str(&forked.stdout, "parent_run").as_deref(),
        Some(parent_run.as_str())
    );
    assert!(
        forked.stdout.contains("\"mesh_reused\":true"),
        "expected cached mesh reuse on power change: {}",
        forked.stdout
    );

    let (reused, ran) = extract_recompute_stages(&forked.stdout);
    let expected_reused: BTreeSet<String> = [
        "import-verify",
        "assign",
        "material-resolve",
        "flow-network",
    ]
    .into_iter()
    .map(str::to_string)
    .collect();
    let expected_ran: BTreeSet<String> = ["conduction", "qoi", "report"]
        .into_iter()
        .map(str::to_string)
        .collect();
    assert_eq!(reused, expected_reused, "fork stdout: {}", forked.stdout);
    assert_eq!(ran, expected_ran, "fork stdout: {}", forked.stdout);

    // Every stage logs stage, input_hash, reused/mode, slack, and seconds_saved.
    for st in [
        "import-verify",
        "assign",
        "material-resolve",
        "flow-network",
        "conduction",
        "qoi",
        "report",
    ] {
        let entry = extract_stage_entry(&forked.stdout, st)
            .unwrap_or_else(|| panic!("missing recompute_log entry for {st}: {}", forked.stdout));
        assert!(entry.contains("\"input_hash\":\""), "{entry}");
        assert!(entry.contains("\"reused\":"), "{entry}");
        assert!(entry.contains("\"slack\":"), "{entry}");
        assert!(entry.contains("\"seconds_saved\":"), "{entry}");
    }

    // Real Ledger::fork branch exists in the ledger.
    let ledger = Ledger::open(db.to_str().unwrap()).expect("open ledger");
    let branches = ledger.branches().expect("list branches");
    assert!(
        branches.iter().any(|b| b.id > MAIN_BRANCH && b.parent == Some(MAIN_BRANCH)),
        "expected forked ledger branch, found {branches:?}"
    );
    drop(ledger);

    // Report BOTH parent and fork cleanly.
    let rep_parent = fs_cli::run([
        "--json".to_string(),
        "report".to_string(),
        parent_run.clone(),
        db.to_string_lossy().into_owned(),
    ]);
    assert_eq!(rep_parent.exit_code, exit::SUCCESS, "report parent: {}", rep_parent.stderr);

    let rep_fork = fs_cli::run([
        "--json".to_string(),
        "report".to_string(),
        fork_run.clone(),
        db.to_string_lossy().into_owned(),
    ]);
    assert_eq!(rep_fork.exit_code, exit::SUCCESS, "report fork: {}", rep_fork.stderr);

    // Compare parent vs fork in Text AND JSON: changed input MUST appear BEFORE what moved!
    let cmp_text = fs_cli::run([
        "compare".to_string(),
        parent_run.clone(),
        fork_run.clone(),
        db.to_string_lossy().into_owned(),
    ]);
    assert_eq!(cmp_text.exit_code, exit::SUCCESS, "compare text: {}", cmp_text.stderr);
    let idx_changed_input = cmp_text
        .stdout
        .find("changed_input.0=power 3 W -> 4 W")
        .unwrap_or_else(|| panic!("missing changed_input.0 in:\n{}", cmp_text.stdout));
    let idx_qoi = cmp_text
        .stdout
        .find("qoi.0=")
        .unwrap_or_else(|| panic!("missing qoi.0 in:\n{}", cmp_text.stdout));
    assert!(
        idx_changed_input < idx_qoi,
        "changed input must appear BEFORE QoI diffs:\n{}",
        cmp_text.stdout
    );
    assert!(
        cmp_text.stdout.contains("summary=changed inputs: power 3 W -> 4 W;"),
        "summary must name changed input first:\n{}",
        cmp_text.stdout
    );

    let cmp_json = fs_cli::run([
        "--json".to_string(),
        "compare".to_string(),
        parent_run,
        fork_run,
        db.to_string_lossy().into_owned(),
    ]);
    assert_eq!(cmp_json.exit_code, exit::SUCCESS, "compare json: {}", cmp_json.stderr);
    let idx_json_inputs = cmp_json
        .stdout
        .find("\"changed_inputs\":[{\"name\":\"power\",\"left\":\"3 W\",\"right\":\"4 W\"}]")
        .unwrap_or_else(|| panic!("missing changed_inputs in {}", cmp_json.stdout));
    let idx_json_qoi = cmp_json
        .stdout
        .find("\"qoi_diffs\":[")
        .expect("qoi_diffs in json");
    assert!(idx_json_inputs < idx_json_qoi, "{}", cmp_json.stdout);
}

/// Bit-for-bit parity: when every reused stage had identical inputs (both partial
/// reuse on power=4W and full conduction reuse on limit=360K, plus assembly fork),
/// every numeric output equals a completely fresh run bit-for-bit.
#[test]
fn exact_reuse_fork_matches_fresh_run_bit_for_bit() {
    let dir = scratch_dir("bit_exact");
    let (db, parent_run, stl, pack) = setup_heatsink_parent(&dir);

    // 1. Power change: 4 stages + volumetric mesh reused; conduction/qoi/report run.
    let fork_4w = fs_cli::run([
        "--json".to_string(),
        "fork".to_string(),
        parent_run.clone(),
        db.to_string_lossy().into_owned(),
        "--set".to_string(),
        "power=4W".to_string(),
    ]);
    assert_eq!(fork_4w.exit_code, exit::SUCCESS, "{}", fork_4w.stderr);
    let fork_4w_run = extract_json_str(&fork_4w.stdout, "run").unwrap();

    let (fresh_4w_db, fresh_4w_run) = fresh_heatsink_solve_with_replacement(
        &dir,
        "4w",
        ":watts 3.0kg·m^2·s^-3",
        ":watts 4.0kg·m^2·s^-3",
        &stl,
        &pack,
    );

    for qoi in ["temperature-max", "pressure-drop", "fan-power"] {
        let v_fork = extract_qoi_value_from_ledger(&db, &fork_4w_run, qoi);
        let v_fresh = extract_qoi_value_from_ledger(&fresh_4w_db, &fresh_4w_run, qoi);
        assert_eq!(
            v_fork.to_bits(),
            v_fresh.to_bits(),
            "exact-reuse power=4W `{qoi}` diverged: fork={v_fork} fresh={v_fresh}"
        );
    }

    // 2. Limit change: 5 stages (including full conduction!) reused; qoi/report run.
    let fork_lim = fs_cli::run([
        "--json".to_string(),
        "fork".to_string(),
        parent_run,
        db.to_string_lossy().into_owned(),
        "--set".to_string(),
        "limit=360K".to_string(),
    ]);
    assert_eq!(fork_lim.exit_code, exit::SUCCESS, "{}", fork_lim.stderr);
    let fork_lim_run = extract_json_str(&fork_lim.stdout, "run").unwrap();
    let (reused_lim, _) = extract_recompute_stages(&fork_lim.stdout);
    assert!(reused_lim.contains("conduction"), "{}", fork_lim.stdout);

    let (fresh_lim_db, fresh_lim_run) = fresh_heatsink_solve_with_replacement(
        &dir,
        "360k",
        ":limit 353.15K",
        ":limit 360.0K",
        &stl,
        &pack,
    );
    for qoi in ["temperature-max", "pressure-drop", "fan-power"] {
        let v_fork = extract_qoi_value_from_ledger(&db, &fork_lim_run, qoi);
        let v_fresh = extract_qoi_value_from_ledger(&fresh_lim_db, &fresh_lim_run, qoi);
        assert_eq!(
            v_fork.to_bits(),
            v_fresh.to_bits(),
            "exact-reuse limit=360K `{qoi}` diverged: fork={v_fork} fresh={v_fresh}"
        );
    }

    // 3. Assembly `run` + `fork`: changing requirement limit reuses lower, plan, run!
    let osc = repo_path("examples/assemblies/forced_oscillator.fsim");
    let osc_pack = repo_path("examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk");
    let asm_db = dir.join("asm.db");
    let asm_parent = fs_cli::run([
        "--json".to_string(),
        "run".to_string(),
        osc.to_string_lossy().into_owned(),
        asm_db.to_string_lossy().into_owned(),
        "--materials".to_string(),
        osc_pack.to_string_lossy().into_owned(),
    ]);
    assert_eq!(asm_parent.exit_code, exit::SUCCESS, "asm parent: {}", asm_parent.stderr);
    let asm_parent_run = extract_json_str(&asm_parent.stdout, "run").unwrap();

    let asm_fork = fs_cli::run([
        "--json".to_string(),
        "fork".to_string(),
        asm_parent_run.clone(),
        asm_db.to_string_lossy().into_owned(),
        "--set".to_string(),
        "requirement.pos_limit.limit=0.08m".to_string(),
    ]);
    assert_eq!(asm_fork.exit_code, exit::SUCCESS, "asm fork: {}", asm_fork.stderr);
    let asm_fork_run = extract_json_str(&asm_fork.stdout, "run").unwrap();
    let (asm_reused, _) = extract_recompute_stages(&asm_fork.stdout);
    assert!(
        asm_reused.contains("lower") && asm_reused.contains("plan") && asm_reused.contains("run"),
        "expected lower/plan/run reused on assembly requirement change: {}",
        asm_fork.stdout
    );

    let asm_cmp = fs_cli::run([
        "compare".to_string(),
        asm_parent_run,
        asm_fork_run,
        asm_db.to_string_lossy().into_owned(),
    ]);
    assert_eq!(asm_cmp.exit_code, exit::SUCCESS, "asm compare: {}", asm_cmp.stderr);
    assert!(
        asm_cmp
            .stdout
            .contains("changed_input.0=requirement.pos_limit.limit"),
        "assembly compare must name changed input first:\n{}",
        asm_cmp.stdout
    );
}

/// Slack-certified reuse: perturbing heatsink power within retained slack reuses
/// `conduction` with a printed proof margin, and the actual difference from a
/// completely fresh run stays strictly inside that printed margin.
#[test]
fn slack_certified_reuse_stays_strictly_inside_printed_margin() {
    let dir = scratch_dir("slack_margin");
    let (db, parent_run, stl, pack) = setup_heatsink_parent(&dir);

    let fork_slack = fs_cli::run([
        "--json".to_string(),
        "fork".to_string(),
        parent_run,
        db.to_string_lossy().into_owned(),
        "--set".to_string(),
        "power=3.01W".to_string(),
    ]);
    assert_eq!(fork_slack.exit_code, exit::SUCCESS, "slack fork: {}", fork_slack.stderr);
    let fork_run = extract_json_str(&fork_slack.stdout, "run").unwrap();

    let cond_entry = extract_stage_entry(&fork_slack.stdout, "conduction")
        .unwrap_or_else(|| panic!("missing conduction entry: {}", fork_slack.stdout));
    assert!(
        cond_entry.contains("\"reused\":true") && cond_entry.contains("\"mode\":\"slack\""),
        "expected slack reuse of conduction at power=3.01W, got: {cond_entry}"
    );
    let printed_margin_k = extract_json_f64(cond_entry, "slack_margin")
        .expect("printed slack_margin on slack-reused conduction");
    assert!(
        printed_margin_k > 0.0 && printed_margin_k < 0.09,
        "unexpected slack margin {printed_margin_k}"
    );

    let (fresh_db, fresh_run) = fresh_heatsink_solve_with_replacement(
        &dir,
        "3p01w",
        ":watts 3.0kg·m^2·s^-3",
        ":watts 3.01kg·m^2·s^-3",
        &stl,
        &pack,
    );
    let t_slack = extract_qoi_value_from_ledger(&db, &fork_run, "temperature-max");
    let t_fresh = extract_qoi_value_from_ledger(&fresh_db, &fresh_run, "temperature-max");
    let diff_k = (t_fresh - t_slack).abs();
    assert!(
        diff_k > 0.0 && diff_k <= printed_margin_k,
        "slack reuse diff {diff_k} K exceeded printed margin {printed_margin_k} K (t_slack={t_slack}, t_fresh={t_fresh})"
    );
}

/// Change each input of the heatsink example in turn and verify the exact set of
/// reused vs repeated stages.
#[test]
fn changing_each_heatsink_input_repeats_only_its_causal_stages() {
    let dir = scratch_dir("heatsink_inputs");
    let (db, parent_run, _stl, _pack) = setup_heatsink_parent(&dir);

    let cases: &[(&str, &[&str], &[&str])] = &[
        (
            "budget-time=120s",
            &[
                "import-verify",
                "assign",
                "material-resolve",
                "flow-network",
                "conduction",
                "qoi",
            ],
            &["report"],
        ),
        (
            "limit=360K",
            &[
                "import-verify",
                "assign",
                "material-resolve",
                "flow-network",
                "conduction",
            ],
            &["qoi", "report"],
        ),
        (
            "power=4W",
            &[
                "import-verify",
                "assign",
                "material-resolve",
                "flow-network",
            ],
            &["conduction", "qoi", "report"],
        ),
        (
            "inlet=300K",
            &[
                "import-verify",
                "assign",
                "material-resolve",
                "flow-network",
            ],
            &["conduction", "qoi", "report"],
        ),
        (
            "fan-speed=0.9",
            &["import-verify", "assign", "material-resolve"],
            &["flow-network", "conduction", "qoi", "report"],
        ),
        (
            "fan-curve-pressure=150Pa",
            &["import-verify", "assign", "material-resolve"],
            &["flow-network", "conduction", "qoi", "report"],
        ),
        (
            "ambient-hi=320K",
            &["import-verify", "assign", "material-resolve"],
            &["flow-network", "conduction", "qoi", "report"],
        ),
        (
            "conductivity-tolerance=0.05",
            &["import-verify", "assign", "flow-network"],
            &["material-resolve", "conduction", "qoi", "report"],
        ),
        (
            "surface-offset=1e-4m",
            &[
                "import-verify",
                "assign",
                "material-resolve",
                "flow-network",
            ],
            &["conduction", "qoi", "report"],
        ),
        (
            "tolerance-rel=1e-7",
            &[
                "import-verify",
                "assign",
                "material-resolve",
                "flow-network",
            ],
            &["conduction", "qoi", "report"],
        ),
        (
            "assign-offset=0.5",
            &["material-resolve", "flow-network"],
            &["import-verify", "assign", "conduction", "qoi", "report"],
        ),
    ];

    for &(override_arg, exp_reused, exp_ran) in cases {
        let out = fs_cli::run([
            "--json".to_string(),
            "fork".to_string(),
            parent_run.clone(),
            db.to_string_lossy().into_owned(),
            "--set".to_string(),
            override_arg.to_string(),
        ]);
        assert_eq!(
            out.exit_code,
            exit::SUCCESS,
            "fork --set {override_arg} failed: {}",
            out.stderr
        );
        let (reused, ran) = extract_recompute_stages(&out.stdout);
        let want_reused: BTreeSet<String> = exp_reused.iter().map(|s| (*s).to_string()).collect();
        let want_ran: BTreeSet<String> = exp_ran.iter().map(|s| (*s).to_string()).collect();
        assert_eq!(
            reused, want_reused,
            "--set {override_arg}: reused mismatch\nstdout={}",
            out.stdout
        );
        assert_eq!(
            ran, want_ran,
            "--set {override_arg}: ran mismatch\nstdout={}",
            out.stdout
        );
    }
}

/// Corrupt a retained cached stage payload artifact AND a retained mesh cache
/// artifact in the ledger; confirm both are detected and recomputed cleanly.
#[test]
fn corrupted_retained_artifact_is_detected_and_recomputed() {
    let dir = scratch_dir("corrupt_recompute");
    let (db, parent_run, stl, pack) = setup_heatsink_parent(&dir);

    // Find the cached flow-network entry's payload_artifact in ExtensionTable::Speculation
    // using a clean fork query first (or direct lookup from parent's recompute_log).
    let flow_key_run = fs_cli::run([
        "--json".to_string(),
        "fork".to_string(),
        parent_run.clone(),
        db.to_string_lossy().into_owned(),
        "--set".to_string(),
        "power=3.5W".to_string(),
    ]);
    assert_eq!(flow_key_run.exit_code, exit::SUCCESS, "{}", flow_key_run.stderr);
    let flow_entry = extract_stage_entry(&flow_key_run.stdout, "flow-network").unwrap();
    let flow_input_hash = extract_json_str(flow_entry, "input_hash").unwrap();

    // Corrupt the cached flow-network payload artifact directly in SQLite!
    {
        let ledger = Ledger::open(db.to_str().unwrap()).expect("open ledger");
        let ext_key = format!("recompute:exact:solve:flow-network:{flow_input_hash}");
        let raw = ledger
            .get_extension(ExtensionTable::Speculation, &ext_key)
            .expect("get ext")
            .expect("flow-network cache entry present");
        let payload_hex = extract_json_str(&raw, "payload_artifact").expect("payload_artifact");
        let payload_hash = ContentHash::from_hex(&payload_hex).expect("valid hash");
        ledger
            .corrupt_artifact_for_test(&payload_hash)
            .expect("corrupt cached flow-network artifact");
    }

    // Now fork again with power=4.5W: flow-network MUST detect corruption and recompute!
    let after_corrupt = fs_cli::run([
        "--json".to_string(),
        "fork".to_string(),
        parent_run,
        db.to_string_lossy().into_owned(),
        "--set".to_string(),
        "power=4.5W".to_string(),
    ]);
    assert_eq!(
        after_corrupt.exit_code,
        exit::SUCCESS,
        "fork after corruption must recover by recomputing: {}",
        after_corrupt.stderr
    );
    let flow_after = extract_stage_entry(&after_corrupt.stdout, "flow-network").unwrap();
    assert!(
        flow_after.contains("\"reused\":false")
            && flow_after.contains("\"reason\":\"corrupted-artifact\""),
        "expected flow-network to detect corruption and recompute, got: {flow_after}"
    );
    let fork_run = extract_json_str(&after_corrupt.stdout, "run").unwrap();
    let (fresh_db, fresh_run) = fresh_heatsink_solve_with_replacement(
        &dir,
        "4p5w",
        ":watts 3.0kg·m^2·s^-3",
        ":watts 4.5kg·m^2·s^-3",
        &stl,
        &pack,
    );
    assert_eq!(
        extract_qoi_value_from_ledger(&db, &fork_run, "temperature-max").to_bits(),
        extract_qoi_value_from_ledger(&fresh_db, &fresh_run, "temperature-max").to_bits(),
        "recomputed answer after corruption must equal fresh run bit-for-bit"
    );
}

/// Force reuse with insufficient slack (large power move AND tightened solver
/// tolerance) and verify refusal; also verify help text explicitly omits merge.
#[test]
fn forced_reuse_with_insufficient_slack_is_refused_and_help_omits_merge() {
    let dir = scratch_dir("insufficient_slack");
    let (db, parent_run, _stl, _pack) = setup_heatsink_parent(&dir);

    // 1. Power change beyond slack with `--force-reuse conduction` -> REFUSED!
    let forced_power = fs_cli::run([
        "--json".to_string(),
        "fork".to_string(),
        parent_run.clone(),
        db.to_string_lossy().into_owned(),
        "--set".to_string(),
        "power=5W".to_string(),
        "--force-reuse".to_string(),
        "conduction".to_string(),
    ]);
    assert_eq!(
        forced_power.exit_code,
        exit::REFUSED,
        "expected refusal on insufficient slack: stdout={} stderr={}",
        forced_power.stdout,
        forced_power.stderr
    );
    assert!(
        forced_power.stderr.contains("cli-recompute-insufficient-slack")
            && forced_power.stderr.contains("bound-exceeds-slack"),
        "expected insufficient-slack diagnostic: {}",
        forced_power.stderr
    );

    // 2. Tightened solver tolerance with `--force-reuse conduction` -> REFUSED!
    let forced_tol = fs_cli::run([
        "--json".to_string(),
        "fork".to_string(),
        parent_run,
        db.to_string_lossy().into_owned(),
        "--set".to_string(),
        "tolerance-rel=1e-9".to_string(),
        "--force-reuse".to_string(),
        "conduction".to_string(),
    ]);
    assert_eq!(
        forced_tol.exit_code,
        exit::REFUSED,
        "expected refusal on tightened tolerance: {}",
        forced_tol.stderr
    );
    assert!(
        forced_tol.stderr.contains("cli-recompute-insufficient-slack")
            && forced_tol.stderr.contains("tolerance-tightened"),
        "expected tolerance-tightened diagnostic: {}",
        forced_tol.stderr
    );

    // 3. Help explicitly notes merging designs is intentionally omitted; `merge` refuses.
    let fork_help = fs_cli::run(["fork".to_string(), "--help".to_string()]);
    assert_eq!(fork_help.exit_code, exit::SUCCESS);
    assert!(
        fork_help.stdout.contains("Merging forked designs is intentionally omitted"),
        "fork --help must state merge is omitted:\n{}",
        fork_help.stdout
    );
    let top_help = fs_cli::run(["--help".to_string()]);
    assert_eq!(top_help.exit_code, exit::SUCCESS);
    assert!(
        top_help.stdout.contains("Merging forked designs is intentionally omitted"),
        "--help must state merge is omitted:\n{}",
        top_help.stdout
    );
    let merge_refused = fs_cli::run(["merge".to_string(), "a".to_string(), "b".to_string()]);
    assert_eq!(merge_refused.exit_code, exit::USAGE);
    assert!(merge_refused.stderr.contains("cli-merge-not-implemented"));
}
