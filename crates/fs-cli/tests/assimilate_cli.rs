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
  "calibration_expiry_utc": "2026-12-01T00:00:00Z",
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
    fs::write(&obs_path, payload).expect("write healthy obs json");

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

    // 3. Law V-L16 OEM brand refusal.
    let oem_path = dir.join("oem.json");
    fs::write(
        &oem_path,
        format!(
            r#"{{"site_id":"SITE-1","archetype_id":"ARCH-RATIONAL-COMBI-V1","calibration_end_epoch_s":{cal_end},"observations":[{{"observation_id":"o1","timestamp_epoch_s":{},"trust_tier":"authoritative","sensor_kind":"walkin_temp_probe","parameter_target":"walkin_ua_w_per_k","measured_value":28.1,"predicted_baseline_value":28.0,"measurement_noise_std":0.5}}]}}"#,
            cal_end - 3600
        ),
    )
    .expect("write oem json");
    let res_oem = fs_cli::run([
        "--json".to_string(),
        "assimilate".to_string(),
        oem_path.to_string_lossy().into_owned(),
        ledger_path.to_string_lossy().into_owned(),
    ]);
    assert_eq!(res_oem.exit_code, 4);
    let combined_oem = format!("{}{}", res_oem.stdout, res_oem.stderr);
    assert!(combined_oem.contains("cli-assimilate-law-v-l16-oem-leak"));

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
  "calibration_expiry_utc": "2026-12-01T00:00:00Z",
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
