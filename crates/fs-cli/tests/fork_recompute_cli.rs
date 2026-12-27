//! End-to-end integration tests for `frankensim fork`, content-addressed &
//! selective stage recomputation (`fs-recompute`), `compare`
//! parent-vs-fork input-first reporting, artifact corruption recompute, and
//! insufficient-slack refusal (bead `frankensim-rc-1109-root-3gc12.29.30`).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use fs_blake3::ContentHash;
use fs_cli::exit;
use fs_ledger::{ExtensionTable, Ledger, MAIN_BRANCH};
use fs_scenario::kitchen::{JsonValue, parse_canonical_json};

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

/// A stored stage answers only for the assembly it was made from. Each edited
/// file runs in the ledger that holds the first one and in a ledger of its own,
/// and `explain` must list the same receipt for every stage of both.
#[test]
fn an_edited_assembly_ends_in_the_receipts_of_a_ledger_of_its_own() {
    let dir = scratch_dir("asm_edits");
    let source = repo_path("examples/assemblies/forced_oscillator.fsim");
    let source = std::fs::read_to_string(source).expect("read the oscillator");
    let card = "examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk";
    let card = repo_path(card).display().to_string();
    let receipts = |text: &str, ledger: &str| -> Vec<(String, String)> {
        let file = dir.join("oscillator.fsim").display().to_string();
        std::fs::write(&file, text).expect("write the assembly");
        let ledger = dir.join(ledger).display().to_string();
        let run = ["--json", "run", &file, &ledger, "--materials", &card];
        let ran = fs_cli::run(run.map(String::from));
        assert_eq!(ran.exit_code, exit::SUCCESS, "{}", ran.stderr);
        let name = extract_json_str(&ran.stdout, "run").expect("run name");
        let explained = fs_cli::run(["explain".to_string(), name, ledger]);
        assert_eq!(explained.exit_code, exit::SUCCESS, "{}", explained.stderr);
        let stages = explained.stdout.lines().filter_map(|line| {
            let (stage, rest) = line.strip_prefix("stage=")?.split_once(' ')?;
            let (_, receipt) = rest.split_once("receipt=")?;
            Some((stage.to_string(), receipt.to_string()))
        });
        stages.collect()
    };
    let first = receipts(&source, "shared.db");
    assert_eq!(first.len(), 6, "{first:?}");
    for (old, new) in [
        (":horizon 0.05s", ":horizon 0.06s"),
        (
            ":quantity \"velocity\" :dims (1 0 -1 0 0 0)",
            ":quantity \"position\" :dims (1 0 0 0 0 0)",
        ),
        ("(seed 0x22)", "(seed 0x23)"),
        ("(budget (wall 60s)", "(budget (wall 59s)"),
    ] {
        assert_eq!(source.matches(old).count(), 1, "{old}");
        let edited = source.replace(old, new);
        let shared = receipts(&edited, "shared.db");
        assert_ne!(shared, first, "{new}");
        let own = ContentHash::to_hex(&fs_blake3::hash_bytes(new.as_bytes()));
        assert_eq!(shared, receipts(&edited, &format!("{own}.db")), "{new}");
    }
}

/// Start a new process, so reads must use the persisted stage receipts.
fn reopen(verb: &str, run: &str, db: &Path) -> String {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .args(["--json", verb, run])
        .arg(db)
        .output()
        .expect("start frankensim");
    assert!(
        output.status.success(),
        "{verb} {run}: {} {}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    let json = String::from_utf8(output.stdout).expect("CLI JSON");
    assert_eq!(extract_json_str(&json, "run").as_deref(), Some(run));
    json
}

fn heatsink_result(db: &Path, run: &str) -> (f64, Vec<u8>) {
    let export = reopen("report", run, db);
    let report =
        std::fs::read_to_string(extract_json_str(&export, "report_json").unwrap()).unwrap();
    let JsonValue::Object(root) = parse_canonical_json(&report).unwrap() else {
        panic!("missing report for {run}");
    };
    let JsonValue::Array(terms) = &root["budget_terms"] else {
        panic!("missing terms")
    };
    let mut known = 0.0;
    let mut largest = ("", 0.0);
    let mut missing = Vec::new();
    for term in terms {
        let JsonValue::Object(t) = term else {
            panic!("bad term")
        };
        if t["qoi"] != JsonValue::String("temperature-max".into()) {
            continue;
        }
        let JsonValue::String(kind) = &t["kind"] else {
            panic!("bad kind")
        };
        if let JsonValue::Number(width) = t["value"] {
            known += width;
            if width > largest.1 {
                largest = (kind, width);
            }
        } else {
            missing.push(kind.as_str());
        }
    }
    let JsonValue::Array(qois) = &root["qois"] else {
        panic!("missing quantities")
    };
    let JsonValue::Object(q) = &qois[0] else {
        panic!("missing temperature")
    };
    let JsonValue::Number(temperature) = q["value"] else {
        panic!("missing value")
    };
    let JsonValue::Number(subtotal) = q["known_half_width"] else {
        panic!("missing subtotal")
    };
    let JsonValue::String(summary) = &q["compact_summary"] else {
        panic!("missing summary")
    };
    assert_eq!(q["unit"], JsonValue::String("kelvin".into()));
    assert_eq!(largest.0, "boundary-conditions");
    assert_eq!(missing, ["discretization"]);
    // Reconstruct the subtotal from the exported terms alone. Allow for
    // outward rounding of each addition and a different summation order.
    assert!(
        known > 20.0 && (subtotal - known).abs() <= 16.0 * f64::EPSILON * known,
        "{run} {known} {summary}"
    );
    assert!(
        summary.contains(&format!("±{subtotal:.4} known")),
        "{run} {summary}"
    );
    assert!(
        summary.contains("largest known boundary-conditions"),
        "{summary}"
    );
    assert!(summary.contains("NO-DATA: discretization"), "{summary}");
    assert_eq!(q["total_budget"], JsonValue::Null);
    assert_eq!(q["verdict"], JsonValue::String("INDETERMINATE".into()));
    assert_eq!(
        extract_json_str(&export, "verdict").as_deref(),
        Some("indeterminate")
    );
    assert_eq!(extract_json_f64(&report, "required_margin"), Some(5.0));
    let field =
        std::fs::read(extract_json_str(&export, "field_vtu").expect("retained VTU")).unwrap();
    (temperature, field)
}

/// At 3.01 W the old cache returned the 3 W field with an uncharged
/// discrepancy. The edited field, uncertainty and verdict must survive export.
#[test]
fn small_heatsink_power_edit_matches_cold_field_and_preserves_the_budget() {
    let dir = scratch_dir("slack_margin");
    let (db, parent_run, stl, pack) = setup_heatsink_parent(&dir);
    let parent = heatsink_result(&db, &parent_run);
    let fork = |id: &str, ledger: &Path, args: &[&str]| {
        let db_path = ledger.to_str().unwrap();
        let output = fs_cli::run(
            ["--json", "fork", id, db_path]
                .into_iter()
                .chain(args.iter().copied())
                .map(str::to_owned),
        );
        assert_eq!(
            output.exit_code,
            exit::SUCCESS,
            "{id} {args:?} {}",
            output.stderr
        );
        let run = extract_json_str(&output.stdout, "run").unwrap();
        let log = extract_stage_entry(&output.stdout, "conduction")
            .unwrap()
            .to_string();
        (run, log)
    };
    let (fork_run, log) = fork(&parent_run, &db, &["--set", "power=3.01W"]);
    assert!(
        log.contains("\"reused\":false"),
        "{parent_run} -> {fork_run}: {log}"
    );

    let (fresh_db, fresh_run) = fresh_heatsink_solve_with_replacement(
        &dir,
        "3p01w",
        ":watts 3.0kg·m^2·s^-3",
        ":watts 3.01kg·m^2·s^-3",
        &stl,
        &pack,
    );
    let warm = heatsink_result(&db, &fork_run);
    let cold = heatsink_result(&fresh_db, &fresh_run);
    assert!(warm.0 > parent.0 && warm.1 != parent.1, "{fork_run} {log}");
    assert!(
        warm == cold,
        "{fork_run} {} K vs {fresh_run} {} K {log}",
        warm.0,
        cold.0
    );
    let (exact, log) = fork(
        &fork_run,
        &db,
        &["--set", "limit=352K", "--force-reuse", "conduction"],
    );
    assert!(
        log.contains("\"reused\":true") && log.contains("\"mode\":\"exact\""),
        "{log}"
    );
    assert!(heatsink_result(&db, &exact) == cold, "{exact} {log}");
    let (reverse, log) = fork(
        &fresh_run,
        &fresh_db,
        &["--set", "power=3W", "--set", "limit=352K"],
    );
    assert!(log.contains("\"reused\":false"), "{log}");
    assert!(
        heatsink_result(&fresh_db, &reverse) == parent,
        "{reverse} {log}"
    );
    let package = reopen("package", &fork_run, &db);
    assert!(extract_json_str(&package, "merkle_root").is_some());
    assert_eq!(reopen("package", &fork_run, &db), package);
}

#[test]
fn bar_fork_reopens_its_own_temperature_work_and_evidence() {
    let dir = scratch_dir("bar");
    let db = dir.join("heated bar.db");
    let path = db.to_str().unwrap();
    let bar = repo_path("examples/assemblies/steel316_heated_bar.fsim");
    let pack = repo_path("examples/system/steel316/stainless-316-nasa.fsmcdpk");
    let call = |args: &[&str]| fs_cli::run(args.iter().map(|s| (*s).to_owned()));
    let run = |args: &[&str]| {
        let out = call(args);
        assert_eq!(out.exit_code, exit::SUCCESS, "{args:?} {}", out.stderr);
        (extract_json_str(&out.stdout, "run").unwrap(), out.stdout)
    };
    let (parent, _) = run(&[
        "--json",
        "run",
        bar.to_str().unwrap(),
        path,
        "--materials",
        pack.to_str().unwrap(),
    ]);
    let miss = call(&[
        "--json",
        "fork",
        &parent,
        path,
        "--set",
        "source.heater=20.05W",
        "--force-reuse",
        "run",
    ]);
    assert_eq!(miss.exit_code, exit::REFUSED, "{}", miss.stdout);
    assert!(
        miss.stderr.contains("cli-recompute-insufficient-slack"),
        "{}",
        miss.stderr
    );
    let (child, log) = run(&[
        "--json",
        "fork",
        &parent,
        path,
        "--set",
        "source.heater=20.1W",
    ]);
    assert!(extract_recompute_stages(&log).1.contains("run"), "{log}");
    let (exact, saved) = run(&[
        "--json",
        "fork",
        &child,
        path,
        "--set",
        "requirement.bar_temp_cap.limit=294K",
        "--force-reuse",
        "run",
    ]);
    let hit = extract_stage_entry(&saved, "run").unwrap();
    assert!(
        hit.contains("\"mode\":\"exact\"") && hit.contains(&child),
        "{hit}"
    );
    let cold = dir.join("cold.fsim");
    let cold_db = dir.join("cold.db");
    let source = std::fs::read_to_string(&bar)
        .unwrap()
        .replace("constant 20W", "constant 20.1W");
    std::fs::write(&cold, source).unwrap();
    let (fresh, _) = run(&[
        "--json",
        "run",
        cold.to_str().unwrap(),
        cold_db.to_str().unwrap(),
        "--materials",
        pack.to_str().unwrap(),
    ]);
    let observe = |ledger: &Path, id: &str, power: f64| {
        let exp = reopen("explain", id, ledger);
        let (_, samples) = exp
            .split_once("\"name\":\"mean_temperature\"")
            .expect("thermocouple");
        let (_, totals) = exp.split_once("\"totals\":").expect("work ledger");
        let last = extract_json_f64(samples, "final").unwrap();
        let work = extract_json_f64(totals, "dissipated_j").unwrap();
        // Uniform adiabatic bar. Its mean rises by Pt/(density * cp * volume).
        let expected = 290.0 + power / (7960.74 * 467.69 * 0.000016);
        assert!(
            (last - expected).abs() < 1e-9,
            "{id} {power} W: {last} vs {expected} K"
        );
        assert!(
            (work - power).abs() < 1e-10,
            "{id} {power} W for 1 s: {work} J"
        );
        let export = reopen("report", id, ledger);
        assert_eq!(
            extract_json_str(&export, "verdict").as_deref(),
            Some("indeterminate")
        );
        let json =
            std::fs::read_to_string(extract_json_str(&export, "report_json").unwrap()).unwrap();
        assert!(
            json.contains("\"name\": \"mean_temperature.final\""),
            "{id}"
        );
        assert!(json.contains("\"verdict\": \"INDETERMINATE\""), "{id}");
        assert!((extract_json_f64(&json, "value").unwrap() - expected).abs() < 1e-6);
        let pkg = reopen("package", id, ledger);
        let file = extract_json_str(&pkg, "package").unwrap();
        let bytes = std::fs::read_to_string(file).unwrap();
        let seal = fs_package::EvidencePackage::from_json(&bytes)
            .unwrap()
            .try_merkle_root()
            .unwrap();
        assert_eq!(
            extract_json_str(&pkg, "merkle_root").unwrap(),
            seal.to_hex()
        );
        (
            last,
            work,
            extract_json_str(&export, "content_hash").unwrap(),
        )
    };
    let old = observe(&db, &parent, 20.0);
    let edited = observe(&db, &child, 20.1);
    let replay = observe(&db, &exact, 20.1);
    let independent = observe(&cold_db, &fresh, 20.1);
    assert_ne!(old.2, edited.2);
    assert_ne!(edited.2, replay.2);
    assert_eq!((edited.0, edited.1), (replay.0, replay.1));
    assert_eq!((edited.0, edited.1), (independent.0, independent.1));
}

/// Changing one face changes both the temperature difference and the mean
/// conductivity. Pick a limit between independently solved upper endpoints.
#[test]
fn warm_slab_cannot_pass_on_the_other_side_of_a_bounded_decision() {
    let dir = scratch_dir("slab-decision");
    let pack = repo_path("examples/assemblies/packs/eps-nist-srm1453-2013.fsmcdpk");
    let src = include_str!("../../../examples/assemblies/srm1453_slab.fsim");
    let coverage = src
        .lines()
        .find(|l| l.contains("(envelope model-form "))
        .unwrap();
    // The changed face temperature is outside the certificate's nominal dT.
    // This is a hypothetical engineering allowance, not a validation claim.
    let src = src.replace(coverage, concat!(
        r#"  (envelope model-form :probe "slab_heat_rate" :half-width 0.01W "#,
        r#":source "hypothetical model allowance for decision test, not an experimental claim")"#,
    ));
    let run = |args: &[&str]| {
        let out = fs_cli::run(args.iter().map(|s| (*s).to_owned()));
        assert_eq!(out.exit_code, exit::SUCCESS, "{args:?} {}", out.stderr);
        (extract_json_str(&out.stdout, "run").unwrap(), out.stdout)
    };
    let solve = |name: &str, source: &str| {
        let file = dir.join(format!("{name}.fsim"));
        let db = dir.join(format!("{name}.db"));
        std::fs::write(&file, source).unwrap();
        let (id, _) = run(&[
            "--json",
            "run",
            file.to_str().unwrap(),
            db.to_str().unwrap(),
            "--analysis",
            "stationary",
            "--materials",
            pack.to_str().unwrap(),
        ]);
        (db, id)
    };
    let observe = |db: &Path, id: &str| {
        let explain = reopen("explain", id, db);
        let nominal = extract_json_f64(&explain, "nominal").unwrap();
        let export = reopen("report", id, db);
        let report =
            std::fs::read_to_string(extract_json_str(&export, "report_json").unwrap()).unwrap();
        let (_, q) = report
            .split_once(r#""name": "slab_heat_rate.final""#)
            .unwrap();
        let width = extract_json_f64(q, "known_half_width").unwrap();
        let total = extract_json_f64(q, "total_budget").unwrap();
        assert_eq!(total, width, "{id} complete uncertainty budget in W");
        assert_eq!(
            extract_json_f64(q, "value"),
            Some(nominal),
            "{id} nominal W"
        );
        (
            nominal,
            width,
            extract_json_str(&export, "verdict").unwrap(),
        )
    };
    let hot = src.replace("307.15K", "307.25K");
    let (db, parent) = solve("parent", &src);
    let (other, reference) = solve("reference", &hot);
    let (a, da, _) = observe(&db, &parent);
    let (b, dbound, _) = observe(&other, &reference);
    // The card's conductivity at the mean of the faces, 297.15 K and then 297.20 K.
    let k = |mean: f64| 0.00111 - 0.0000424 * 41.0 + 0.000115 * mean;
    let more = 20.1 * k(297.20) / (20.0 * k(297.15));
    assert!((b / a - more).abs() < 1e-12 && a + da < b + dbound);
    let limit = format!("{:.10}W", f64::midpoint(a + da, b + dbound));
    let edit = format!("limit={limit}");
    let fork = [
        "--json",
        "fork",
        &parent,
        db.to_str().unwrap(),
        "--set",
        &edit,
    ];
    let (unchanged, hit) = run(&[fork.as_slice(), &["--force-reuse", "run"]].concat());
    assert!(extract_recompute_stages(&hit).0.contains("run"), "{hit}");
    assert_eq!(observe(&db, &unchanged), (a, da, "satisfied".to_string()));
    let (child, log) = run(&[fork.as_slice(), &["--set", "source.hot_face=307.25K"]].concat());
    assert!(extract_recompute_stages(&log).1.contains("run"), "{log}");
    let (cold_db, cold) = solve("cold", &hot.replace("3.35W", &limit));
    let cold_value = observe(&cold_db, &cold);
    assert_eq!(cold_value, (b, dbound, "indeterminate".to_string()));
    assert_eq!(
        observe(&db, &child),
        cold_value,
        "{parent} -> {child}, cold {cold} at {limit}: {log}"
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
            && forced_power.stderr.contains("no valid exact result or certified perturbation bound")
            && !forced_power.stderr.contains("inf K"),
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
    let all_help = fs_cli::run(["help".to_string(), "all".to_string()]);
    assert_eq!(all_help.exit_code, exit::SUCCESS);
    assert!(
        all_help.stdout.contains("forks are not merged"),
        "help all must state merge is omitted:\n{}",
        all_help.stdout
    );
    let merge_refused = fs_cli::run(["merge".to_string(), "a".to_string(), "b".to_string()]);
    assert_eq!(merge_refused.exit_code, exit::USAGE);
    assert!(merge_refused.stderr.contains("cli-merge-not-implemented"));
}
