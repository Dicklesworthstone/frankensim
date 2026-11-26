//! Integration, occlusion-refusal, blind-holdout quarantine, `fs-eproc::PairwiseRace`,
//! Pass-P9, Law V-L16, and committed receipt verification tests for `KM7.5`
//! (`fs-cli::frustum_parity`).
//!
//! Runs after applying `/tmp/km7_5_fs_cli_wiring.patch` in central verification.

#![forbid(unsafe_code)]
#![allow(clippy::too_many_lines)]

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use fs_cli::frustum_parity::{
    FixtureBox3d, FixtureKind3d, FrustumParityError, MAX_CORRIDOR_FLUX_MAPE_PCT,
    MAX_MILESTONE_P90_MAE_MIN, MAX_OCCUPANCY_MAE, MAX_THERMAL_P90_MAE_F, MAX_UTILITY_MAPE_PCT,
    MIN_SPEARMAN_RHO, MIN_UNOCCLUDED_COVERAGE, MIN_YIELD_IMPROVEMENT_VS_M1_PCT, assert_oem_clean,
    assert_pass_p9_clean, canonical_tuesday_surge_fixture, evaluate_camera_visibility,
    grade_kq3_blind_holdout,
};
use fs_evidence::Color;

fn temp_test_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("fs_cli_frustum_parity_{tag}_{nanos}"));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

#[test]
fn frustum_occlusion_projection_passes_clear_view_and_refuses_below_70_pct() {
    let (_holdout, cameras, mut fixtures, zones, agents, _intervals) =
        canonical_tuesday_surge_fixture();

    // 1. Clean overhead 4K camera placement: both zones well above 70% unoccluded coverage.
    let clear = evaluate_camera_visibility(&cameras, &fixtures, &zones, &agents, 8)
        .expect("clear overhead geometry must pass >= 70% coverage");
    assert!(
        clear.min_zone_visibility >= MIN_UNOCCLUDED_COVERAGE,
        "expected min visibility >= 0.70, got {:.3}",
        clear.min_zone_visibility
    );
    assert_eq!(clear.visible_agent_detections, agents.len());

    // 2. Place a tall synthetic speed rack / hood baffle blocking > 30% of zone-prep-pass-west.
    fixtures.push(FixtureBox3d {
        fixture_id: "speed-rack-blocking-prep".to_string(),
        kind: FixtureKind3d::SpeedRack,
        min_m: [1.3, 1.3, 0.0],
        max_m: [3.7, 3.5, 2.35],
    });
    let err = evaluate_camera_visibility(&cameras, &fixtures, &zones, &agents, 8)
        .expect_err("blocking > 30% of a monitored zone MUST refuse deterministically");
    match err {
        FrustumParityError::CameraOccludedBelow70Pct {
            zone_id,
            visible_fraction,
            min_required,
            occluding_fixtures,
        } => {
            assert_eq!(zone_id, "zone-prep-pass-west");
            assert!(visible_fraction < 0.70);
            assert!((min_required - 0.70).abs() < 1.0e-12);
            assert!(
                occluding_fixtures
                    .iter()
                    .any(|id| id == "speed-rack-blocking-prep"),
                "occluder list must name the blocking speed rack: {occluding_fixtures:?}"
            );
        }
        other => panic!("expected CameraOccludedBelow70Pct, got {other:?}"),
    }
}

#[test]
fn blind_holdout_leakage_is_hard_refused() {
    let (holdout, cameras, fixtures, zones, agents, mut intervals) =
        canonical_tuesday_surge_fixture();
    // Plant a single timestamp leaking t == calibration_end_epoch_s.
    intervals[17].timestamp_epoch_s = holdout.calibration_end_epoch_s;

    let err = grade_kq3_blind_holdout(
        &holdout, &cameras, &fixtures, &zones, &agents, &intervals, 0.01,
    )
    .expect_err("leaked timestamp <= calibration_end_epoch_s must be refused");
    assert!(matches!(
        err,
        FrustumParityError::HoldoutLeakageDetected {
            timestamp_epoch_s,
            calibration_end_epoch_s,
            ..
        } if timestamp_epoch_s == holdout.calibration_end_epoch_s
            && calibration_end_epoch_s == holdout.calibration_end_epoch_s
    ));
}

#[test]
fn tuesday_surge_passes_all_7_kq3_gates_and_beats_fldt_stub_v0_via_pairwise_race() {
    let (holdout, cameras, fixtures, zones, agents, intervals) = canonical_tuesday_surge_fixture();
    assert!((700..=1_100).contains(&holdout.meal_count));

    let report_a = grade_kq3_blind_holdout(
        &holdout, &cameras, &fixtures, &zones, &agents, &intervals, 0.01,
    )
    .expect("canonical Tuesday surge must grade cleanly");
    let report_b = grade_kq3_blind_holdout(
        &holdout, &cameras, &fixtures, &zones, &agents, &intervals, 0.01,
    )
    .expect("deterministic replay B");
    assert_eq!(
        report_a, report_b,
        "KQ3 grader must be bit-identical on replay"
    );

    assert!(
        report_a.passed,
        "all 7 KQ3 gates + PairwiseRace must pass; failed={:?}",
        report_a.failed_gates
    );
    assert!(matches!(report_a.color, Color::Estimated { .. }));
    assert!(report_a.metrics.occupancy_mae <= MAX_OCCUPANCY_MAE);
    assert!(report_a.metrics.corridor_flux_mape_pct <= MAX_CORRIDOR_FLUX_MAPE_PCT);
    assert!(report_a.metrics.milestone_p90_mae_min <= MAX_MILESTONE_P90_MAE_MIN);
    assert!(report_a.metrics.spearman_rho >= MIN_SPEARMAN_RHO);
    assert!(report_a.metrics.thermal_p90_mae_f <= MAX_THERMAL_P90_MAE_F);
    assert!(report_a.metrics.yield_improvement_vs_m1_pct >= MIN_YIELD_IMPROVEMENT_VS_M1_PCT);
    assert!(report_a.metrics.utility_mape_pct <= MAX_UTILITY_MAPE_PCT);
    assert!(report_a.metrics.beats_fldt_stub_v0);
    assert!(
        report_a.metrics.pairwise_race_log_e >= report_a.metrics.pairwise_race_threshold,
        "combine_average log_e {:.3} must exceed threshold {:.3}",
        report_a.metrics.pairwise_race_log_e,
        report_a.metrics.pairwise_race_threshold
    );

    // Pass-P9 + Law V-L16 checks on every emitted wire payload.
    assert_pass_p9_clean(&report_a.replay_json).expect("replay JSON Pass-P9 clean");
    assert_pass_p9_clean(&report_a.receipt_jsonl).expect("receipt JSONL Pass-P9 clean");
    assert_pass_p9_clean(&report_a.decisions_json).expect("decisions JSON Pass-P9 clean");
    assert_oem_clean("replay", &report_a.replay_json).expect("replay OEM clean");
    assert_oem_clean("receipt", &report_a.receipt_jsonl).expect("receipt OEM clean");
    assert_eq!(report_a.replay_sha256.len(), 64);
    assert_eq!(report_a.receipt_sha256.len(), 64);
}

#[test]
fn failed_held_out_day_is_recorded_honestly_never_silently_excluded() {
    let (holdout, cameras, fixtures, zones, agents, mut intervals) =
        canonical_tuesday_surge_fixture();
    // Degrade the twin so thermal probe MAE (> 2.5 F) and occupancy MAE (> 1.0) fail honestly.
    for row in &mut intervals {
        row.twin_thermal_f = row.obs_thermal_f + 4.2;
        row.twin_occupancy = row.obs_occupancy + 1.6;
    }

    let report = grade_kq3_blind_holdout(
        &holdout, &cameras, &fixtures, &zones, &agents, &intervals, 0.01,
    )
    .expect("degraded day must grade and record honest failure rather than silently dropping");
    assert!(!report.passed);
    assert!(report.failed_gates.iter().any(|g| g == "thermal_p90_mae_f"));
    assert!(report.failed_gates.iter().any(|g| g == "occupancy_mae"));
    assert!(report.receipt_jsonl.contains("\"verdict\":\"failed\""));
    assert!(report.decisions_json.contains("\"recorded_honestly\":true"));
    assert!(report.decisions_json.contains("\"passed\":false"));
}

#[test]
fn pass_p9_oem_gates_cli_dispatch_and_committed_receipt_hygiene() {
    // 1. Pass-P9 refuses raw SVG, script tags, and embedded video bytes.
    assert!(matches!(
        assert_pass_p9_clean("<svg><rect/></svg>"),
        Err(FrustumParityError::PassP9WireViolation("<svg"))
    ));
    assert!(matches!(
        assert_pass_p9_clean("{\"frame\":\"data:video/mp4;base64,AAAA\"}"),
        Err(FrustumParityError::PassP9WireViolation("data:video/"))
    ));

    // 2. Law V-L16 whole-token check admits PreOperationalDesignScreen and refuses real OEM tokens.
    assert!(assert_oem_clean("authority", "PreOperationalDesignScreen").is_ok());
    assert!(matches!(
        assert_oem_clean("site_id", "SITE-RATIONAL-HOBART-01"),
        Err(FrustumParityError::OemBrandTokenDetected { token, .. }) if token == "rational"
    ));

    // 3. CLI end-to-end tests via fs_cli::run.
    let help = fs_cli::run(["frustum-parity".to_string(), "--help".to_string()]);
    assert_eq!(help.exit_code, 0);

    let dir = temp_test_dir("cli");
    let bench_out = fs_cli::run([
        "--json".to_string(),
        "frustum-parity".to_string(),
        "tuesday-surge-benchmark".to_string(),
        dir.to_string_lossy().into_owned(),
    ]);
    assert_eq!(bench_out.exit_code, 0, "stderr={}", bench_out.stderr);
    assert!(bench_out.stdout.contains("\"passed\":true"));
    assert!(bench_out.stdout.contains("\"no_video_bytes\":true"));
    assert!(bench_out.stdout.contains("\"beats_fldt_stub_v0\":true"));
    assert!(dir.join("kq3_tuesday_surge_receipt.jsonl").is_file());
    assert!(dir.join("kq3_sim_replay.v1.json").is_file());
    assert!(dir.join("decisions.json").is_file());

    // CLI occlusion refusal test.
    let bad_occ_req = dir.join("occ_req.json");
    fs::write(&bad_occ_req, r#"{"inject_blocking_rack":true}"#).expect("write occ req");
    let occ_res = fs_cli::run([
        "--json".to_string(),
        "frustum-parity".to_string(),
        "grade".to_string(),
        bad_occ_req.to_string_lossy().into_owned(),
        dir.to_string_lossy().into_owned(),
    ]);
    assert_eq!(occ_res.exit_code, 4);
    assert!(format!("{}{}", occ_res.stdout, occ_res.stderr).contains("CameraOccludedBelow70Pct"));

    // CLI holdout leakage refusal test.
    let bad_leak_req = dir.join("leak_req.json");
    fs::write(&bad_leak_req, r#"{"inject_holdout_leak":true}"#).expect("write leak req");
    let leak_res = fs_cli::run([
        "--json".to_string(),
        "frustum-parity".to_string(),
        "grade".to_string(),
        bad_leak_req.to_string_lossy().into_owned(),
        dir.to_string_lossy().into_owned(),
    ]);
    assert_eq!(leak_res.exit_code, 4);
    assert!(format!("{}{}", leak_res.stdout, leak_res.stderr).contains("HoldoutLeakageDetected"));

    // 4. Verify committed data/kitchens/grades/kq3_tuesday_surge_receipt.jsonl hygiene & parity.
    let committed_path = repo_root().join("data/kitchens/grades/kq3_tuesday_surge_receipt.jsonl");
    let committed = fs::read_to_string(&committed_path)
        .expect("committed kq3_tuesday_surge_receipt.jsonl must exist");
    let line = committed.trim();
    assert!(!line.is_empty());
    assert_pass_p9_clean(line).expect("committed receipt Pass-P9 clean");
    assert_oem_clean("committed_receipt", line).expect("committed receipt OEM clean");
    assert!(line.contains("\"qualification_tier\":\"KQ3\""));
    assert!(line.contains("\"no_video_bytes\":true"));
    assert!(line.contains("\"color\":\"Estimated\""));
    assert!(line.contains("\"beaten\":true"));
}
