//! CLI integration tests for `frankensim [--json] assimilate <obs.json> <ledger.db>` (`KM7.2`).
//!
//! Runs after applying `/tmp/km7_2_fs_cli_wiring.patch` in central verification.

#![forbid(unsafe_code)]
#![allow(clippy::too_many_lines)]

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_test_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("fs_cli_assimilate_{tag}_{nanos}"));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn cli_assimilate_help_healthy_pool_and_active_sensing_end_to_end() {
    let help = fs_cli::run(["assimilate".to_string(), "--help".to_string()]);
    assert_eq!(help.exit_code, 0);
    assert!(help.stdout.contains("assimilate <obs.json> <ledger.db>"));

    let dir = temp_test_dir("healthy");
    let obs_path = dir.join("obs_healthy.json");
    let ledger_path = dir.join("site_ledger.db");

    // 4 dishes x 3 authoritative observations (N_family = 12 >= 9) + 5 sensing candidates (capped to 3).
    let cal_end: u64 = 1_797_000_000;
    let dishes = ["short_rib", "chicken_thigh", "pork_shoulder", "beef_chuck"];
    let res_vals = [
        -1.10, 0.45, 0.85, -0.35, 1.30, -0.75, 0.60, -1.20, 0.90, 0.25, -0.55, 1.00,
    ];
    let mut obs_json = String::new();
    for (i, &r) in res_vals.iter().enumerate() {
        if i > 0 {
            obs_json.push(',');
        }
        let ts = cal_end - ((12 - i) as u64) * 86_400;
        let dish = dishes[i / 3];
        let _ = write!(
            obs_json,
            "{{\"observation_id\":\"auth-{i:02}\",\"timestamp_epoch_s\":{ts},\"trust_tier\":\"authoritative\",\"sensor_kind\":\"usb_pass_scale_weigh_receipt\",\"parameter_target\":\"combi_humidity_bias\",\"measured_value\":0.002,\"predicted_baseline_value\":0.0,\"measurement_noise_std\":0.02,\"dish_family\":\"braised_proteins\",\"dish_id\":\"{dish}\",\"dish_residual\":{r:.3}}}"
        );
    }

    let payload = format!(
        r#"{{
  "site_id": "SITE-DOWNTOWN-01",
  "archetype_id": "ARCH-COMBI-BRAISE-V1",
  "calibration_window_utc": "2026-11-01T00:00:00Z",
  "calibration_expiry_utc": "2027-01-01T00:00:00Z",
  "as_of_utc": "2026-12-20T00:00:00Z",
  "calibration_end_epoch_s": {cal_end},
  "observations": [{obs_json}],
  "sensing_candidates": [
    {{"unknown_id":"u1","dish_family":"braised_proteins","station_id":"combi-1","prompt_kind":"manual_pass_scale_weigh_in","prompt_text":"Weigh 1 pan braised protein post-cook","baseline_cost_usd_wk":1200,"baseline_std_usd_wk":240,"alt_cost_usd_wk":1185,"alt_std_usd_wk":40,"labor_cost_usd":8,"schedule_slack_minutes":35,"required_measurement_minutes":4}},
    {{"unknown_id":"u2","dish_family":"walkin_cold_chain","station_id":"walkin-1","prompt_kind":"walkin_condenser_delta_t_check","prompt_text":"Log condenser air-on/air-off delta-T","baseline_cost_usd_wk":900,"baseline_std_usd_wk":300,"alt_cost_usd_wk":890,"alt_std_usd_wk":45,"labor_cost_usd":6,"schedule_slack_minutes":45,"required_measurement_minutes":4}},
    {{"unknown_id":"u3","dish_family":"fried_breaded","station_id":"fry-1","prompt_kind":"core_temp_probe_check","prompt_text":"Probe 3 breaded chicken cuts at lift","baseline_cost_usd_wk":850,"baseline_std_usd_wk":180,"alt_cost_usd_wk":840,"alt_std_usd_wk":35,"labor_cost_usd":7,"schedule_slack_minutes":30,"required_measurement_minutes":3}},
    {{"unknown_id":"u4","dish_family":"roasted_starch","station_id":"oven-1","prompt_kind":"core_temp_probe_check","prompt_text":"Probe pan center temperature at pull","baseline_cost_usd_wk":700,"baseline_std_usd_wk":140,"alt_cost_usd_wk":695,"alt_std_usd_wk":30,"labor_cost_usd":9,"schedule_slack_minutes":25,"required_measurement_minutes":4}},
    {{"unknown_id":"u5","dish_family":"chilled_salads","station_id":"garde-1","prompt_kind":"door_gasket_check","prompt_text":"Inspect walk-in door latch compression","baseline_cost_usd_wk":600,"baseline_std_usd_wk":110,"alt_cost_usd_wk":595,"alt_std_usd_wk":25,"labor_cost_usd":10,"schedule_slack_minutes":20,"required_measurement_minutes":4}}
  ]
}}"#
    );
    fs::write(&obs_path, &payload).expect("write healthy obs json");

    let out = fs_cli::run([
        "--json".to_string(),
        "assimilate".to_string(),
        obs_path.to_string_lossy().into_owned(),
        ledger_path.to_string_lossy().into_owned(),
    ]);
    assert_eq!(out.exit_code, 0, "stderr={}", out.stderr);
    assert!(out.stdout.contains("\"color\":\"Estimated\""));
    assert!(out.stdout.contains("\"maturity\":\"M3\""));
    assert!(out.stdout.contains("\"checker\":\"pass\""));
    assert!(out.stdout.contains("\"finite\":true"));
    assert!(out.stdout.contains("\"sensing_decision\":\"act\""));
    assert!(out.stdout.contains("\"sensing_prompt_count\":3"));
    assert!(
        dir.join("arch-combi-braise-v1.assimilation.v1.json")
            .is_file()
    );
    assert!(
        dir.join("arch-combi-braise-v1.assimilation.evidence.fspkg")
            .is_file()
    );
    assert!(out.stdout.contains("\"calibration\":{\"status\":\"in-force\""));

    // The same readings after their stated expiry, and with none stated.
    let expiry = "  \"calibration_expiry_utc\": \"2027-01-01T00:00:00Z\",\n";
    let ask = |name: &str, text: String| {
        let path = dir.join(name);
        fs::write(&path, text).expect("write request");
        let out = fs_cli::run([
            "--json".to_string(),
            "assimilate".to_string(),
            path.to_string_lossy().into_owned(),
            ledger_path.to_string_lossy().into_owned(),
        ]);
        assert_eq!(out.exit_code, 0, "stderr={}", out.stderr);
        out.stdout
    };
    let late = ask(
        "late.json",
        payload.replace("2026-12-20T00:00:00Z", "2027-01-31T00:00:00Z"),
    );
    assert!(late.contains("\"calibration\":{\"status\":\"expired\""));
    assert!(late.contains("\"maturity\":\"M2\""));
    assert!(late.contains("calibration_expired"));
    let unstated = ask("unstated.json", payload.replace(expiry, ""));
    assert!(unstated.contains("\"calibration_expiry_utc\":null"));
    // The last reading is of 2026-12-10, 14:40.
    assert!(
        unstated.contains("no expiry stated, calibrated 9 days ago"),
        "{unstated}"
    );
    assert!(unstated.contains("\"maturity\":\"M3\""));

    // A name outside its list is answered with the list.
    for (right, wrong, list) in [
        (
            "usb_pass_scale_weigh_receipt",
            "scale",
            "one of walkin_temp_probe, door_reed_switch,",
        ),
        (
            "combi_humidity_bias",
            "humidity",
            "one of condenser_fouling_factor, walkin_ua_w_per_k,",
        ),
    ] {
        let path = dir.join("wrong_name.json");
        fs::write(&path, payload.replacen(right, wrong, 1)).expect("write request");
        let out = fs_cli::run([
            "assimilate".to_string(),
            path.to_string_lossy().into_owned(),
            ledger_path.to_string_lossy().into_owned(),
        ]);
        assert_eq!(out.exit_code, 4, "{wrong}: {}", out.stdout);
        assert!(out.stderr.contains(&format!("`{wrong}`; it is {list}")));
    }
}

/// A misspelt name used to be passed over, and this program's own value taken instead.
#[test]
fn cli_assimilate_names_a_field_it_does_not_read() {
    let dir = temp_test_dir("unread_names");
    let right = r#"{
        "site_id":"SITE-1","archetype_id":"ARCH-WALKIN-V1","calibration_end_epoch_s":1797000000,
        "calibration_window_utc":"2026-11-01T00:00:00Z","calibration_expiry_utc":"2027-01-01T00:00:00Z",
        "as_of_utc":"2026-12-20T00:00:00Z","alpha":0.05,"huber_delta_sigma":1.5,
        "innovation_sigma_threshold":3.0,"surrogate_recompile_shift_threshold":0.05,
        "kitchen_run":{"request":"run.json","report":"report.json"},
        "observations":[
            {"observation_id":"a","timestamp_epoch_s":1796990000,"trust_tier":"authoritative",
             "sensor_kind":"walkin_temp_probe","parameter_target":"walkin_ua_w_per_k",
             "measured_value":277.0,"predicted_baseline_value":277.0,"sensitivity_dh_dtheta":0.1,
             "measurement_noise_std":0.2,"dish_family":"f","dish_id":"d","dish_residual":0.1},
            {"observation_id":"b","timestamp_epoch_s":1796990000,"trust_tier":"authoritative",
             "sensor_kind":"walkin_temp_probe","parameter_target":"walkin_ua_w_per_k",
             "metric":"cold_rooms.rooms[1].door_discipline[as_planned].box_peak_k",
             "measured_value":277.0,"measurement_noise_std":0.2}],
        "sensing_candidates":[{"unknown_id":"u1","dish_family":"f","station_id":"s",
             "prompt_kind":"door_gasket_check",
             "prompt_text":"t","baseline_cost_usd_wk":600,"baseline_std_usd_wk":60,"alt_cost_usd_wk":500,
             "alt_std_usd_wk":50,"measurement_reduction":0.7,"labor_cost_usd":2,
             "schedule_slack_minutes":20,"station_window_minutes":60,"required_measurement_minutes":4}],
        "max_prompts_per_week":3,"eol_stop_threshold_usd_per_week":5,"output_dir":"out"
    }"#;
    let refused = |old: &str, new: &str, said: &str| {
        let text = right.replacen(old, new, 1);
        assert_ne!(text, right, "{old} is not in the request");
        let path = dir.join("request.json");
        fs::write(&path, text).expect("write request");
        let out = fs_cli::run([
            "--json".to_string(),
            "assimilate".to_string(),
            path.to_string_lossy().into_owned(),
            dir.join("ledger.db").to_string_lossy().into_owned(),
        ]);
        assert_eq!(out.exit_code, 4, "{new}: {}", out.stdout);
        assert!(out.stderr.contains(said), "{new}: {}", out.stderr);
    };
    for (place, names) in [
        (
            "the request",
            &[
                "site_id",
                "archetype_id",
                "calibration_end_epoch_s",
                "calibration_window_utc",
                "calibration_expiry_utc",
                "as_of_utc",
                "alpha",
                "huber_delta_sigma",
                "innovation_sigma_threshold",
                "surrogate_recompile_shift_threshold",
                "kitchen_run",
                "observations",
                "sensing_candidates",
                "max_prompts_per_week",
                "eol_stop_threshold_usd_per_week",
                "output_dir",
            ][..],
        ),
        ("`kitchen_run`", &["request", "report"][..]),
        (
            "`observations[0]`",
            &[
                "observation_id",
                "timestamp_epoch_s",
                "sensitivity_dh_dtheta",
                "measurement_noise_std",
                "dish_family",
                "dish_id",
                "dish_residual",
            ][..],
        ),
        // Without `metric` the second reading is one that states its own prediction.
        ("`observations[1]`", &["metric"][..]),
        (
            "`sensing_candidates[0]`",
            &[
                "unknown_id",
                "measurement_reduction",
                "station_window_minutes",
                "required_measurement_minutes",
            ][..],
        ),
    ] {
        for name in names {
            refused(
                &format!("\"{name}\":"),
                &format!("\"{name}x\":"),
                &format!("`{name}x` is not read in {place};"),
            );
        }
    }
    // The run gives this reading's prediction, so a stated one would be dropped.
    refused(
        "\"metric\":",
        "\"predicted_baseline_value\":277.0,\"metric\":",
        "`predicted_baseline_value` is not read in `observations[1]`, whose prediction comes from \
         `metric`;",
    );
}

#[test]
fn cli_assimilate_refuses_derived_holdout_oem_and_runs_fouling_plus_stop_gate() {
    let dir = temp_test_dir("neg_and_fault");
    let ledger_path = dir.join("ledger.db");
    let cal_end: u64 = 1_797_000_000;

    // 1. TrustTier::Derived must be hard-refused with cli-assimilate-derived-forbidden.
    let derived_path = dir.join("derived.json");
    fs::write(
        &derived_path,
        format!(
            r#"{{"site_id":"SITE-1","archetype_id":"ARCH-WALKIN-V1","calibration_end_epoch_s":{cal_end},"observations":[{{"observation_id":"bad-derived","timestamp_epoch_s":{},"trust_tier":"derived","sensor_kind":"compressor_ct_clamp","parameter_target":"condenser_fouling_factor","measured_value":1.05,"predicted_baseline_value":1.0,"measurement_noise_std":0.02}}]}}"#,
            cal_end - 3600
        ),
    )
    .expect("write derived json");
    let res_derived = fs_cli::run([
        "--json".to_string(),
        "assimilate".to_string(),
        derived_path.to_string_lossy().into_owned(),
        ledger_path.to_string_lossy().into_owned(),
    ]);
    assert_eq!(res_derived.exit_code, 4);
    let combined_derived = format!("{}{}", res_derived.stdout, res_derived.stderr);
    assert!(
        combined_derived.contains("cli-assimilate-derived-forbidden"),
        "unexpected refusal output: {combined_derived}"
    );

    // 2. Blind holdout leakage (t > calibration_end_epoch_s) must be hard-refused.
    let holdout_path = dir.join("holdout.json");
    fs::write(
        &holdout_path,
        format!(
            r#"{{"site_id":"SITE-1","archetype_id":"ARCH-WALKIN-V1","calibration_end_epoch_s":{cal_end},"observations":[{{"observation_id":"leak-1","timestamp_epoch_s":{},"trust_tier":"authoritative","sensor_kind":"walkin_temp_probe","parameter_target":"walkin_ua_w_per_k","measured_value":28.5,"predicted_baseline_value":28.0,"measurement_noise_std":0.5}}]}}"#,
            cal_end + 60
        ),
    )
    .expect("write holdout json");
    let res_holdout = fs_cli::run([
        "--json".to_string(),
        "assimilate".to_string(),
        holdout_path.to_string_lossy().into_owned(),
        ledger_path.to_string_lossy().into_owned(),
    ]);
    assert_eq!(res_holdout.exit_code, 4);
    let combined_holdout = format!("{}{}", res_holdout.stdout, res_holdout.stderr);
    assert!(combined_holdout.contains("cli-assimilate-holdout-violated"));

    // 3. (Law V-L16 brand refusal removed: the owner lifted V-L16 on 2026-11-28.)

    // 4. Planted +25% condenser fouling ramp + EOL < $25/wk STOP gate end-to-end.
    let fault_path = dir.join("fault_and_stop.json");
    let mut fault_obs = String::new();
    let t0 = cal_end - 72 * 3600;
    for step in 1..=36_u64 {
        if step > 1 {
            fault_obs.push(',');
        }
        let ts = t0 + step * 7200;
        let val = 1.00 + 0.25 * ((step * 2) as f64 / 72.0);
        let _ = write!(
            fault_obs,
            "{{\"observation_id\":\"foul-{step:02}\",\"timestamp_epoch_s\":{ts},\"trust_tier\":\"authoritative\",\"sensor_kind\":\"compressor_ct_clamp\",\"parameter_target\":\"condenser_fouling_factor\",\"measured_value\":{val:.5},\"predicted_baseline_value\":1.0,\"measurement_noise_std\":0.018}}"
        );
    }
    fs::write(
        &fault_path,
        format!(
            r#"{{
  "site_id": "SITE-WALKIN-FAULT",
  "archetype_id": "ARCH-WALKIN-COOLER-V1",
  "calibration_window_utc": "2026-11-01T00:00:00Z",
  "calibration_expiry_utc": "2027-01-01T00:00:00Z",
  "as_of_utc": "2026-12-20T00:00:00Z",
  "calibration_end_epoch_s": {cal_end},
  "observations": [{fault_obs}],
  "sensing_candidates": [
    {{"unknown_id":"low-eol-1","dish_family":"roasted_starch","station_id":"oven-1","prompt_kind":"core_temp_probe_check","prompt_text":"Optional low-value temp check","baseline_cost_usd_wk":500,"baseline_std_usd_wk":10,"alt_cost_usd_wk":570,"alt_std_usd_wk":10,"labor_cost_usd":6,"schedule_slack_minutes":30,"required_measurement_minutes":3}}
  ]
}}"#
        ),
    )
    .expect("write fault json");
    let res_fault = fs_cli::run([
        "--json".to_string(),
        "assimilate".to_string(),
        fault_path.to_string_lossy().into_owned(),
        ledger_path.to_string_lossy().into_owned(),
    ]);
    assert_eq!(res_fault.exit_code, 0, "stderr={}", res_fault.stderr);
    assert!(res_fault.stdout.contains("\"maturity\":\"M2\""));
    assert!(res_fault.stdout.contains("\"condenser_fouling_drift\""));
    assert!(
        res_fault
            .stdout
            .contains("\"recompile_surrogate_pack_required\":true")
    );
    assert!(res_fault.stdout.contains("\"sensing_decision\":\"stop\""));
    assert!(res_fault.stdout.contains("\"sensing_prompt_count\":0"));
}
