//! Zero-mock CLI E2E tests for:
//! 1. Live Putinar SOS polynomial barrier evaluation (`frankensim system barrier-check`)
//!    both pointwise and across live `fs-system` ODE/DAE trajectories, with
//!    live `DecisionCard` L2 `sos_barrier_margin` projection & `NON-COMPLIANT` gating.
//! 2. Live Level-D preregistered blind validation honesty exam CLI surface
//!    (`frankensim vv-harvest --blind-exam`) with `DecisionCard` projection.

#![forbid(unsafe_code)]

use std::path::PathBuf;

use fs_cli::exit;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "frankensim-sos-blind-cli-{tag}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[test]
fn cli_system_barrier_check_evaluates_flagship_barriers_and_gates_decision_card() {
    // 1. List all 4 offline-certified Putinar SOS barriers.
    let list_out = fs_cli::run([
        "--json".into(),
        "system".into(),
        "barrier-check".into(),
        "--list".into(),
    ]);
    assert_eq!(list_out.exit_code, exit::SUCCESS, "stderr={}", list_out.stderr);
    for name in [
        "kitchen-ptfe-260c",
        "wright-flyer-stall-ground",
        "steam-turbine-overspeed",
        "piano-gold-string-uts",
    ] {
        assert!(
            list_out.stdout.contains(name),
            "barrier list missing {name}: {}",
            list_out.stdout
        );
    }

    // 2. Safe Kitchen PTFE temperature (215 C => x = 0.25 => h(x) = 0.8 - 0.0625 = 0.7375).
    let safe_out = fs_cli::run([
        "--json".into(),
        "system".into(),
        "barrier-check".into(),
        "kitchen-ptfe-260c".into(),
        "--temp-c".into(),
        "215.0".into(),
    ]);
    assert_eq!(safe_out.exit_code, exit::SUCCESS, "stderr={}", safe_out.stderr);
    assert!(safe_out.stdout.contains("\"verdict\":\"safe\""), "{}", safe_out.stdout);
    assert!(safe_out.stdout.contains("\"sos_barrier_margin\":7.375"), "{}", safe_out.stdout);

    // 3. Same safe check projected onto DecisionCard L2 populates `sos_barrier_margin` + COMPLIANT!
    let safe_card = fs_cli::run([
        "--json".into(),
        "system".into(),
        "barrier-check".into(),
        "kitchen-ptfe-260c".into(),
        "--temp-c".into(),
        "215.0".into(),
        "--explain-level".into(),
        "2".into(),
    ]);
    assert_eq!(safe_card.exit_code, exit::SUCCESS, "stderr={}", safe_card.stderr);
    assert!(
        safe_card.stdout.contains("\"verdict\":\"COMPLIANT\""),
        "safe SOS barrier must project COMPLIANT: {}",
        safe_card.stdout
    );
    assert!(
        safe_card.stdout.contains("\"sos_barrier_margin\":\"0.7375\""),
        "DecisionCard L2 must project live sos_barrier_margin: {}",
        safe_card.stdout
    );

    // 4. Unsafe Kitchen PTFE temperature (275 C => x = 1.25 => h(x) = 0.8 - 1.5625 = -0.7625)
    //    must refuse fail-closed AND immediately flip DecisionCard to NON-COMPLIANT!
    let unsafe_card = fs_cli::run([
        "--json".into(),
        "system".into(),
        "barrier-check".into(),
        "kitchen-ptfe-260c".into(),
        "--temp-c".into(),
        "275.0".into(),
        "--explain-level".into(),
        "2".into(),
    ]);
    assert_eq!(
        unsafe_card.exit_code,
        exit::REFUSED,
        "unsafe SOS barrier must refuse fail-closed: {}",
        unsafe_card.stdout
    );
    assert!(
        unsafe_card.stdout.contains("\"verdict\":\"NON-COMPLIANT\""),
        "negative sos_barrier_margin must flip DecisionCard to NON-COMPLIANT: {}",
        unsafe_card.stdout
    );
    assert!(
        unsafe_card.stdout.contains("\"sos_barrier_margin\":\"-0.7625\""),
        "DecisionCard L2 must report exact negative sos_barrier_margin: {}",
        unsafe_card.stdout
    );

    // 5. Fail-closed on wrong dimension or NaN state.
    let bad_dim = fs_cli::run([
        "--json".into(),
        "system".into(),
        "barrier-check".into(),
        "wright-flyer-stall-ground".into(),
        "--state".into(),
        "0.25".into(),
    ]);
    assert_eq!(bad_dim.exit_code, exit::REFUSED);
    assert!(bad_dim.stdout.contains("\"verdict\":\"invalid_state\""));

    let nan_out = fs_cli::run([
        "--json".into(),
        "system".into(),
        "barrier-check".into(),
        "piano-gold-string-uts".into(),
        "--state".into(),
        "NaN".into(),
    ]);
    assert_eq!(nan_out.exit_code, exit::REFUSED);
    assert!(nan_out.stdout.contains("\"verdict\":\"invalid_state\""));
}

#[test]
fn cli_system_barrier_check_monitors_live_fs_system_thermal_trajectories() {
    let dir = temp_dir("trajectory");

    // Safe thermal system: pan stays near 200 C (473.15 K -> 483.15 K = 210 C, |x| <= 0.17).
    let safe_scene = dir.join("safe_pan.json");
    std::fs::write(
        &safe_scene,
        r#"{
  "schema": "frankensim.system.v0",
  "duration_s": 50.0,
  "step_s": 5.0,
  "elements": {
    "pan": {"kind": "heat_capacity", "capacity_j_k": 500.0, "temperature_k": 473.15},
    "burner": {"kind": "heater", "power_w": 100.0},
    "ambient": {"kind": "conductance", "conductance_w_k": 10.0}
  },
  "connections": [
    {"join": ["pan.heat", "burner.heat", "ambient.a"]},
    {"prescribe": "ambient.b", "temperature_k": 473.15}
  ]
}"#,
    )
    .expect("write safe scene");

    let safe_res = fs_cli::run([
        "--json".into(),
        "system".into(),
        "barrier-check".into(),
        "kitchen-ptfe-260c".into(),
        "--scene".into(),
        safe_scene.to_string_lossy().into_owned(),
        "--probe".into(),
        "pan.temperature_k".into(),
        "--probe-kelvin".into(),
    ]);
    assert_eq!(safe_res.exit_code, exit::SUCCESS, "stderr={}", safe_res.stderr);
    assert!(safe_res.stdout.contains("\"verdict\":\"safe\""), "{}", safe_res.stdout);
    assert!(
        safe_res.stdout.contains("\"evaluated_points\":11"),
        "expected initial + 10 steps evaluated: {}",
        safe_res.stdout
    );

    // Overheated thermal system: strong burner drives pan well above 260 C (533.15 K) mid-run.
    let hot_scene = dir.join("hot_pan.json");
    std::fs::write(
        &hot_scene,
        r#"{
  "schema": "frankensim.system.v0",
  "duration_s": 100.0,
  "step_s": 5.0,
  "elements": {
    "pan": {"kind": "heat_capacity", "capacity_j_k": 500.0, "temperature_k": 473.15},
    "burner": {"kind": "heater", "power_w": 2000.0},
    "ambient": {"kind": "conductance", "conductance_w_k": 5.0}
  },
  "connections": [
    {"join": ["pan.heat", "burner.heat", "ambient.a"]},
    {"prescribe": "ambient.b", "temperature_k": 473.15}
  ]
}"#,
    )
    .expect("write hot scene");

    let hot_card = fs_cli::run([
        "--json".into(),
        "system".into(),
        "barrier-check".into(),
        "kitchen-ptfe-260c".into(),
        "--scene".into(),
        hot_scene.to_string_lossy().into_owned(),
        "--probe".into(),
        "pan.temperature_k".into(),
        "--probe-kelvin".into(),
        "--explain-level".into(),
        "2".into(),
    ]);
    assert_eq!(
        hot_card.exit_code,
        exit::REFUSED,
        "overheated trajectory must refuse fail-closed: {}",
        hot_card.stdout
    );
    assert!(
        hot_card.stdout.contains("\"verdict\":\"NON-COMPLIANT\""),
        "overheated trajectory must project NON-COMPLIANT DecisionCard: {}",
        hot_card.stdout
    );
}

#[test]
fn cli_vv_harvest_blind_exam_executes_level_d_ceremony_and_projects_decision_card() {
    let dir = temp_dir("blind_exam");
    let ledger = dir.join("blind_cli.db");
    let out_json = dir.join("blind_ceremony.json");

    let raw_out = fs_cli::run([
        "--json".into(),
        "vv-harvest".into(),
        "--blind-exam".into(),
        "--ledger".into(),
        ledger.to_string_lossy().into_owned(),
        "--out".into(),
        out_json.to_string_lossy().into_owned(),
    ]);
    assert_eq!(
        raw_out.exit_code,
        exit::SUCCESS,
        "stdout={} stderr={}",
        raw_out.stdout,
        raw_out.stderr
    );
    assert!(raw_out.stdout.contains("\"command\":\"vv-harvest-blind-exam\""));
    assert!(raw_out.stdout.contains("\"spent_reunseal_refused\":true"));
    assert!(raw_out.stdout.contains("\"overconfident_misses\":0"));
    assert!(raw_out.stdout.contains("\"checker\":\"pass\""));

    let saved = std::fs::read_to_string(&out_json).expect("blind ceremony JSON written");
    assert!(saved.contains("\"frankensim.cli.blind-validation-ceremony.v1\""));

    // Also project directly onto a Galaxy-Brain L2 DecisionCard via `--explain-level 2`.
    let ledger2 = dir.join("blind_cli_card.db");
    let out_json2 = dir.join("blind_ceremony_card.json");
    let card_out = fs_cli::run([
        "--json".into(),
        "vv-harvest".into(),
        "--blind-exam".into(),
        "--ledger".into(),
        ledger2.to_string_lossy().into_owned(),
        "--out".into(),
        out_json2.to_string_lossy().into_owned(),
        "--explain-level".into(),
        "2".into(),
    ]);
    assert_eq!(
        card_out.exit_code,
        exit::SUCCESS,
        "stdout={} stderr={}",
        card_out.stdout,
        card_out.stderr
    );
    assert!(
        card_out.stdout.contains("\"verdict\":\"COMPLIANT\""),
        "Level-D blind exam with 0 overconfident misses must project COMPLIANT: {}",
        card_out.stdout
    );
    assert!(
        card_out.stdout.contains("\"authority\":\"Verified\""),
        "checker=pass blind exam must project Verified: {}",
        card_out.stdout
    );
    assert!(
        card_out.stdout.contains("\"false_acceptance_count\":0"),
        "Level-D blind exam must surface false_acceptance_count=0: {}",
        card_out.stdout
    );
}
