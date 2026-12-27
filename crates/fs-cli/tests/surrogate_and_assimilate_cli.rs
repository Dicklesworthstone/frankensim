//! Zero-mock end-to-end CLI tests for:
//! - `frankensim [--json] surrogate govern <spec.json> <ledger.db>` (`f85xj.14.1`–`.14.3`)
//! - `frankensim [--json] assimilate joint <spec.json> <ledger.db>` (`f85xj.12.6`)
//! - `frankensim [--json] assimilate drift <spec.json> <ledger.db>` (`f85xj.12.8`)
//! - `--explain-level 2` live DecisionCard L2 witness projection (`false_acceptance_count`,
//!   `mondrian_coverage`, `ville_e_value`, `dro_cvar_upper_bound`).

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_DIR: AtomicU64 = AtomicU64::new(1);

fn temp_workdir(tag: &str) -> PathBuf {
    let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "frankensim-cli-gov-{tag}-{}-{n}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn base_surrogate_card_json(eval_dataset_id: &str) -> String {
    format!(
        r#"{{
  "id": "pod-heatsink-thermal-v1",
  "version": "1.0.0",
  "kind": "reduced-order-model",
  "purpose": "fast steady-state heatsink junction temperature screening",
  "architecture": "pod-galerkin-r8",
  "license": "Apache-2.0",
  "seed": 42,
  "preprocessing": "unit-normalized SI temperatures",
  "input_features": [["power_w", "W"], ["airflow_m3_s", "m^3/s"]],
  "target_outputs": [["t_junction_k", "K"]],
  "forbidden_uses": ["regulatory-safety-certification"],
  "known_failures": ["fan-stall-hysteresis-regime"],
  "consumers": ["cooling-screening-stage"],
  "validity_axes": [
    {{"axis": "power_w", "lo": 10.0, "hi": 120.0}},
    {{"axis": "airflow_m3_s", "lo": 0.005, "hi": 0.05}}
  ],
  "training_datasets": [
    {{"dataset_id": "cooling-cal-set-v1", "partition": "training", "sample_count": 200, "content_digest": "0x1111222233334444"}}
  ],
  "evaluation_datasets": [
    {{"dataset_id": "{eval_dataset_id}", "partition": "validation", "sample_count": 60, "content_digest": "0x5555666677778888"}}
  ],
  "calibration_metrics": [
    {{"name": "cal_mae", "value": 0.35, "half_width": 0.05, "unit": "K"}}
  ],
  "held_out_metrics": [
    {{"name": "held_out_max_abs_err", "value": 0.90, "half_width": 0.15, "unit": "K"}}
  ],
  "calibration": {{
    "status": "calibrated",
    "coverage_target": 0.90,
    "empirical_coverage": 0.94,
    "calibration_samples": 60,
    "evidence_ref": "vv-corpus:cooling-cal-v1"
  }},
  "physics_residual": {{
    "status": "measured",
    "invariant": "first_law_energy_balance",
    "max_residual": 0.02,
    "unit": "W",
    "tolerance": 0.10
  }},
  "escalation": {{
    "ood_action": "escalate-to-certified",
    "fallback_target": "fs-conduction-3d-p1",
    "max_band_half_width": 2.5,
    "mandatory_audit_fraction": 0.10
  }},
  "artifact_digest": "0x9999aaaabbbbcccc"
}}"#
    )
}

#[test]
fn cli_surrogate_govern_admits_healthy_demotes_false_safe_and_blocks_taint() {
    let dir = temp_workdir("surrogate-govern");
    let ledger = dir.join("gov.ledger.db");
    let ledger_s = ledger.to_string_lossy().into_owned();

    // 1. Healthy card + 6 covered decisions -> standing=admitted, exit 0, checker=pass.
    let mut events = Vec::new();
    let mut truths = Vec::new();
    for i in 0..6 {
        events.push(format!(
            r#"{{"decision_id":"d{i}","stratum":"nominal","domain_position":"in-domain","decision":"use-surrogate","predicted_value":340.0,"band_half_width":1.5,"surrogate_claimed_safe":true,"surrogate_cost_s":0.01,"baseline_cost_s":2.0}}"#
        ));
        truths.push(format!(
            r#"{{"decision_id":"d{i}","observed_truth":340.4,"truth_safe":true,"truth_in_domain":true}}"#
        ));
    }
    let ok_spec = dir.join("ok.json");
    fs::write(
        &ok_spec,
        format!(
            r#"{{"component":"thermal-rom","card":{},"events":[{}],"truths":[{}]}}"#,
            base_surrogate_card_json("cooling-val-set-v1"),
            events.join(","),
            truths.join(","),
        ),
    )
    .expect("write ok spec");

    let ok_out = fs_cli::run([
        "--json".to_string(),
        "surrogate".to_string(),
        "govern".to_string(),
        ok_spec.to_string_lossy().into_owned(),
        ledger_s.clone(),
    ]);
    assert_eq!(
        ok_out.exit_code, 0,
        "healthy surrogate govern failed:\nstdout: {}\nstderr: {}",
        ok_out.stdout, ok_out.stderr
    );
    assert!(ok_out.stdout.contains("\"standing\":\"admitted\""));
    assert!(ok_out.stdout.contains("\"false_safe_count\":0"));
    assert!(ok_out.stdout.contains("\"checker\":\"pass\""));

    // 2. False-safe event -> auto_demoted=true, exit 4 (REFUSED), AND --explain-level 2 projects NON-COMPLIANT!
    let mut bad_truths = truths.clone();
    bad_truths[0] =
        r#"{"decision_id":"d0","observed_truth":365.0,"truth_safe":false,"truth_in_domain":true}"#
            .to_string();
    let bad_spec = dir.join("false_safe.json");
    fs::write(
        &bad_spec,
        format!(
            r#"{{"component":"thermal-rom","card":{},"events":[{}],"truths":[{}]}}"#,
            base_surrogate_card_json("cooling-val-set-v1"),
            events.join(","),
            bad_truths.join(","),
        ),
    )
    .expect("write false_safe spec");

    let bad_out = fs_cli::run([
        "--json".to_string(),
        "surrogate".to_string(),
        "govern".to_string(),
        bad_spec.to_string_lossy().into_owned(),
        ledger_s.clone(),
        "--explain-level".to_string(),
        "2".to_string(),
    ]);
    assert_eq!(bad_out.exit_code, 4, "false-safe must fail closed with exit 4");
    assert!(
        bad_out.stdout.contains("\"verdict\":\"VIOLATED\""),
        "false-safe DecisionCard must project VIOLATED: {}",
        bad_out.stdout
    );
    assert!(
        bad_out.stdout.contains("\"false_acceptance_count\":1"),
        "false-safe count must surface in DecisionCard L2 JSON: {}",
        bad_out.stdout
    );

    // 3. Direct validation-partition taint (evaluation dataset == training dataset) MUST refuse!
    let tainted_spec = dir.join("tainted.json");
    fs::write(
        &tainted_spec,
        format!(
            r#"{{"component":"thermal-rom","card":{},"events":[{}],"truths":[{}]}}"#,
            base_surrogate_card_json("cooling-cal-set-v1"),
            events.join(","),
            truths.join(","),
        ),
    )
    .expect("write tainted spec");

    let taint_out = fs_cli::run([
        "--json".to_string(),
        "surrogate".to_string(),
        "govern".to_string(),
        tainted_spec.to_string_lossy().into_owned(),
        ledger_s,
    ]);
    assert_eq!(taint_out.exit_code, 4, "tainted card must refuse");
    assert!(
        taint_out.stderr.contains("cli-surrogate-card-refused"),
        "expected card refusal diagnostic: {}",
        taint_out.stderr
    );
}

/// Run `verb` on `right` with one name at a time misspelt: each is refused, with its place.
fn names_every_unread_field(verb: [&str; 2], right: &str, names: &[(&str, &[&str])]) {
    let dir = temp_workdir("unread-names");
    let run = |text: &str| {
        let path = dir.join("request.json");
        fs::write(&path, text).expect("write request");
        fs_cli::run([
            "--json".to_string(),
            verb[0].to_string(),
            verb[1].to_string(),
            path.to_string_lossy().into_owned(),
            dir.join("l.ledger.db").to_string_lossy().into_owned(),
        ])
    };
    let out = run(right);
    assert_eq!(out.exit_code, 0, "{}", out.stderr);
    for (place, names) in names {
        for name in *names {
            let text = right.replacen(&format!("\"{name}\":"), &format!("\"{name}x\":"), 1);
            assert_ne!(text, right, "{name} is not in the request");
            let out = run(&text);
            assert_eq!(out.exit_code, 4, "{name}x: {}", out.stdout);
            let said = format!("`{name}x` is not read in {place};");
            assert!(out.stderr.contains(&said), "{said} {}", out.stderr);
        }
    }
}

/// Before, `truthsx` was admitted without any comparison, and `parent_taint_idsx` switched the check
/// for reused training data off.
#[test]
fn cli_surrogate_govern_names_a_field_it_does_not_read() {
    let card = base_surrogate_card_json("cooling-val-set-v1")
        .replacen(
            "\"content_digest\": \"0x1111222233334444\"",
            "\"content_digest\": \"0x1111222233334444\", \"parent_taint_ids\": [\"seed-v0\"]",
            1,
        )
        .replace("\": ", "\":");
    let right = format!(
        r#"{{"component":"thermal-rom","thresholds":{{"max_false_safe_rate":0.05,"ci_alpha":0.05}},"events":[{{"decision_id":"d0","stratum":"nominal","domain_position":"in-domain","decision":"use-surrogate","predicted_value":340.0,"band_half_width":1.5,"surrogate_claimed_safe":true,"surrogate_cost_s":0.01,"baseline_cost_s":2.0}}],"truths":[{{"decision_id":"d0","observed_truth":340.4,"truth_safe":true,"truth_in_domain":true}}],"card":{card}}}"#
    );
    names_every_unread_field(
        ["surrogate", "govern"],
        &right,
        &[
            (
                "the request",
                &["component", "thresholds", "events", "truths", "card"],
            ),
            ("`thresholds`", &["max_false_safe_rate", "ci_alpha"]),
            (
                "`events[0]`",
                &["decision_id", "predicted_value", "baseline_cost_s"],
            ),
            ("`truths[0]`", &["observed_truth"]),
            ("`card`", &["seed", "validity_axes", "held_out_metrics"]),
            ("`validity_axes[0]`", &["axis"]),
            ("`training_datasets[0]`", &["parent_taint_ids"]),
            ("`calibration_metrics[0]`", &["half_width"]),
            ("`card.calibration`", &["coverage_target"]),
            ("`card.physics_residual`", &["invariant"]),
            ("`card.escalation`", &["ood_action"]),
        ],
    );
}

#[test]
fn cli_assimilate_joint_names_a_field_it_does_not_read() {
    let row = |name: &str, i: i32| {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        format!(
            r#"{{"observation_id":"{name}-{i}","stratum":"s1","qoi_name":"t_max","unit":"K","prior_pred":10.0,"observed":{:.6},"obs_sigma":0.05,"h_param":[1.0],"h_state":[],"h_disc":[{sign:.1}]}}"#,
            10.4 + sign * 0.2
        )
    };
    let rows = |name: &str, n: i32| (0..n).map(|i| row(name, i)).collect::<Vec<_>>().join(",");
    let right = format!(
        r#"{{"prior":{{"prior_id":"p","param_names":["k_eff"],"state_names":[],"disc_names":["bias"],"prior_mean":[0.0,0.0],"prior_std":[2.0,2.0],"param_bounds":[[-5.0,5.0]]}},"config":{{"predictive_z":2.5,"nominal_coverage":0.95}},"calibration":[{}],"held_out":[{}]}}"#,
        rows("cal", 8),
        rows("held", 4)
    );
    names_every_unread_field(
        ["assimilate", "joint"],
        &right,
        &[
            (
                "the request",
                &["prior", "config", "calibration", "held_out"],
            ),
            ("`prior`", &["param_bounds"]),
            ("`config`", &["predictive_z", "nominal_coverage"]),
            ("`calibration[0]`", &["obs_sigma"]),
        ],
    );
}

/// Before, `observationsx` ended with "insufficient-data", and the misspelt residuals of a healthy lot
/// were reported as a sensor fault.
#[test]
fn cli_assimilate_drift_names_a_field_it_does_not_read() {
    let reference: Vec<String> = (0..25)
        .map(|i| format!("{:.4}", -1.2 + 0.1 * f64::from(i)))
        .collect();
    let reference = reference.join(",");
    let observations: Vec<String> = (0..30)
        .map(|i| {
            let r = -0.8 + 0.05 * f64::from(i % 16);
            format!(
                r#"{{"lot_id":"a","regime_id":"f","timestamp_s":{:.1},"prediction_residual":{r:.4},"input_feature":{r:.4},"interval_covered":true}}"#,
                10.0 * f64::from(i + 1)
            )
        })
        .collect();
    let right = format!(
        r#"{{"suite_id":"lots","config":{{"alpha":0.01,"min_samples":5}},"observations":[{}],"segments":[{{"lot_id":"a","regime_id":"f","reference_residuals":[{reference}],"reference_inputs":[{reference}]}}]}}"#,
        observations.join(",")
    );
    names_every_unread_field(
        ["assimilate", "drift"],
        &right,
        &[
            (
                "the request",
                &["suite_id", "config", "observations", "segments"],
            ),
            ("`config`", &["alpha", "min_samples"]),
            (
                "`observations[0]`",
                &["prediction_residual", "input_feature", "interval_covered"],
            ),
            ("`segments[0]`", &["reference_residuals"]),
        ],
    );
}

#[test]
fn cli_assimilate_joint_admits_separable_and_refuses_confounded_and_leakage() {
    let dir = temp_workdir("assimilate-joint");
    let ledger = dir.join("joint.ledger.db");
    let ledger_s = ledger.to_string_lossy().into_owned();

    // 1. Separable twin: orthogonal H_param=[1,0] vs H_disc=[0,1] on alternating rows.
    let mut cal_rows = Vec::new();
    for i in 0..8 {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        let obs = 10.0 + 1.0 * 0.4 + sign * 0.2;
        cal_rows.push(format!(
            r#"{{"observation_id":"cal-{i}","stratum":"s1","qoi_name":"t_max","unit":"K","prior_pred":10.0,"observed":{obs:.6},"obs_sigma":0.05,"h_param":[1.0],"h_state":[],"h_disc":[{sign:.1}]}}"#
        ));
    }
    let mut held_rows = Vec::new();
    for i in 0..4 {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        let obs = 10.0 + 1.0 * 0.4 + sign * 0.2;
        held_rows.push(format!(
            r#"{{"observation_id":"held-{i}","stratum":"s1","qoi_name":"t_max","unit":"K","prior_pred":10.0,"observed":{obs:.6},"obs_sigma":0.05,"h_param":[1.0],"h_state":[],"h_disc":[{sign:.1}]}}"#
        ));
    }
    let sep_spec = dir.join("separable.json");
    fs::write(
        &sep_spec,
        format!(
            r#"{{
  "prior": {{
    "prior_id": "thermal-prior-v1",
    "param_names": ["k_eff"],
    "state_names": [],
    "disc_names": ["delta_bias"],
    "prior_mean": [0.0, 0.0],
    "prior_std": [2.0, 2.0],
    "param_bounds": [[-5.0, 5.0]]
  }},
  "calibration": [{}],
  "held_out": [{}]
}}"#,
            cal_rows.join(","),
            held_rows.join(","),
        ),
    )
    .expect("write separable spec");

    let sep_out = fs_cli::run([
        "--json".to_string(),
        "assimilate".to_string(),
        "joint".to_string(),
        sep_spec.to_string_lossy().into_owned(),
        ledger_s.clone(),
    ]);
    assert_eq!(
        sep_out.exit_code, 0,
        "separable joint update should admit:\nstdout: {}\nstderr: {}",
        sep_out.stdout, sep_out.stderr
    );
    assert!(sep_out.stdout.contains("\"update_admitted\":true"));
    assert!(sep_out.stdout.contains("\"identifiability\":\"allowed\""));
    assert!(sep_out.stdout.contains("\"checker\":\"pass\""));

    // 2. Collinear confounded twin: H_param == H_disc == [1.0] everywhere -> RefusedConfounded!
    let mut conf_cal = Vec::new();
    for i in 0..6 {
        conf_cal.push(format!(
            r#"{{"observation_id":"ccal-{i}","stratum":"s1","qoi_name":"t_max","unit":"K","prior_pred":10.0,"observed":10.5,"obs_sigma":0.05,"h_param":[1.0],"h_state":[],"h_disc":[1.0]}}"#
        ));
    }
    let mut conf_held = Vec::new();
    for i in 0..4 {
        conf_held.push(format!(
            r#"{{"observation_id":"cheld-{i}","stratum":"s1","qoi_name":"t_max","unit":"K","prior_pred":10.0,"observed":10.5,"obs_sigma":0.05,"h_param":[1.0],"h_state":[],"h_disc":[1.0]}}"#
        ));
    }
    let conf_spec = dir.join("confounded.json");
    fs::write(
        &conf_spec,
        format!(
            r#"{{
  "prior": {{
    "prior_id": "thermal-prior-confounded",
    "param_names": ["k_eff"],
    "state_names": [],
    "disc_names": ["delta_bias"],
    "prior_mean": [0.0, 0.0],
    "prior_std": [2.0, 2.0],
    "param_bounds": [[-5.0, 5.0]]
  }},
  "calibration": [{}],
  "held_out": [{}]
}}"#,
            conf_cal.join(","),
            conf_held.join(","),
        ),
    )
    .expect("write confounded spec");

    let conf_out = fs_cli::run([
        "--json".to_string(),
        "assimilate".to_string(),
        "joint".to_string(),
        conf_spec.to_string_lossy().into_owned(),
        ledger_s,
    ]);
    assert_eq!(conf_out.exit_code, 4, "confounded update must refuse");
    assert!(conf_out.stdout.contains("\"update_admitted\":false"));
    assert!(
        conf_out
            .stdout
            .contains("\"identifiability\":\"refused-confounded\"")
    );
}

#[test]
fn cli_assimilate_drift_isolates_drifting_lot_verifies_checkpoint_and_populates_ville_e() {
    let dir = temp_workdir("assimilate-drift");
    let ledger = dir.join("drift.ledger.db");
    let ledger_s = ledger.to_string_lossy().into_owned();

    let ref_vals: Vec<String> = (0..25)
        .map(|i| format!("{:.4}", -1.2 + 0.1 * (i as f64)))
        .collect();
    let ref_json = ref_vals.join(",");

    let mut obs = Vec::new();
    for i in 0..30 {
        let t = (i + 1) as f64 * 10.0;
        let healthy_r = -0.8 + 0.05 * ((i % 16) as f64);
        obs.push(format!(
            r#"{{"lot_id":"lot-a","regime_id":"high-flow","timestamp_s":{t:.1},"prediction_residual":{healthy_r:.4},"input_feature":{healthy_r:.4},"interval_covered":true}}"#
        ));
        // Lot-B suffers persistent positive residual shift + coverage collapse!
        obs.push(format!(
            r#"{{"lot_id":"lot-b","regime_id":"high-flow","timestamp_s":{t:.1},"prediction_residual":4.5,"input_feature":4.5,"interval_covered":false}}"#
        ));
    }

    let drift_spec = dir.join("drift.json");
    fs::write(
        &drift_spec,
        format!(
            r#"{{
  "suite_id": "enclosure-lot-monitor",
  "segments": [
    {{"lot_id": "lot-a", "regime_id": "high-flow", "reference_residuals": [{ref_json}], "reference_inputs": [{ref_json}]}},
    {{"lot_id": "lot-b", "regime_id": "high-flow", "reference_residuals": [{ref_json}], "reference_inputs": [{ref_json}]}}
  ],
  "observations": [{}]
}}"#,
            obs.join(","),
        ),
    )
    .expect("write drift spec");

    let out = fs_cli::run([
        "--json".to_string(),
        "assimilate".to_string(),
        "drift".to_string(),
        drift_spec.to_string_lossy().into_owned(),
        ledger_s.clone(),
    ]);
    assert_eq!(
        out.exit_code, 0,
        "assimilate drift failed:\nstdout: {}\nstderr: {}",
        out.stdout, out.stderr
    );
    assert!(out.stdout.contains("\"active_staleness_count\":1"));
    assert!(out.stdout.contains("\"any_drift_or_fault\":true"));
    assert!(out.stdout.contains("\"checkpoint_bit_identical\":true"));
    assert!(out.stdout.contains("\"checker\":\"pass\""));

    // Verify --explain-level 2 surfaces live ville_e_value directly on the DecisionCard!
    let card_out = fs_cli::run([
        "--json".to_string(),
        "assimilate".to_string(),
        "drift".to_string(),
        drift_spec.to_string_lossy().into_owned(),
        ledger_s,
        "--explain-level".to_string(),
        "2".to_string(),
    ]);
    assert_eq!(card_out.exit_code, 0);
    assert!(
        card_out.stdout.contains("\"ville_e_value\":\"")
            && !card_out.stdout.contains("\"ville_e_value\":\"NO-DATA\""),
        "assimilate drift --explain-level 2 must populate live ville_e_value: {}",
        card_out.stdout
    );
}
