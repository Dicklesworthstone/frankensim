//! Camera-coverage refusal, calibration-cutoff, scoring-arithmetic, Pass-P9 and wording
//! tests for `KM7.5` (`fs-cli::frustum_parity`). No kitchen was measured: the scored day
//! is synthetic, and the command must say so.

#![forbid(unsafe_code)]
#![allow(clippy::too_many_lines)]

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use fs_cli::frustum_parity::{
    FixtureBox3d, FixtureKind3d, FrustumParityError, MAX_CORRIDOR_FLUX_MAPE_PCT,
    MAX_MILESTONE_P90_MAE_MIN, MAX_OCCUPANCY_MAE, MAX_THERMAL_P90_MAE_F, MAX_UTILITY_MAPE_PCT,
    MIN_SPEARMAN_RHO, MIN_UNOCCLUDED_COVERAGE, MIN_YIELD_IMPROVEMENT_VS_M1_PCT, ParityPartition,
    assert_oem_clean, assert_pass_p9_clean, evaluate_camera_visibility, score_kitchen_parity,
    synthetic_surge_fixture,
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
    let (_day, cameras, mut fixtures, zones, agents, _intervals) = synthetic_surge_fixture();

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
fn rows_at_the_calibration_cutoff_and_the_blind_partition_are_refused() {
    let (mut day, cameras, fixtures, zones, agents, mut intervals) = synthetic_surge_fixture();
    assert_eq!(day.partition, ParityPartition::Synthetic);

    // Calling the same numbers a blind holdout is refused before anything is scored.
    day.partition = ParityPartition::BlindHoldout;
    let err = score_kitchen_parity(&day, &cameras, &fixtures, &zones, &agents, &intervals, 0.01)
        .expect_err("the blind-holdout partition must be refused");
    assert!(matches!(
        err,
        FrustumParityError::BlindHoldoutRefused { .. }
    ));
    assert!(err.to_string().contains("no measured file"), "{err}");
    day.partition = ParityPartition::Synthetic;

    // One row exactly at t == calibration_end_epoch_s.
    intervals[17].timestamp_epoch_s = day.calibration_end_epoch_s;
    let err = score_kitchen_parity(&day, &cameras, &fixtures, &zones, &agents, &intervals, 0.01)
        .expect_err("a row at the calibration cutoff must be refused");
    assert!(matches!(
        err,
        FrustumParityError::CalibrationOverlapDetected {
            timestamp_epoch_s,
            calibration_end_epoch_s,
            ..
        } if timestamp_epoch_s == day.calibration_end_epoch_s
            && calibration_end_epoch_s == day.calibration_end_epoch_s
    ));
}

#[test]
fn synthetic_day_scores_inside_all_limits_and_replays_bit_identically() {
    let (day, cameras, fixtures, zones, agents, intervals) = synthetic_surge_fixture();
    assert!((700..=1_100).contains(&day.meal_count));

    let report_a =
        score_kitchen_parity(&day, &cameras, &fixtures, &zones, &agents, &intervals, 0.01)
            .expect("synthetic day must score cleanly");
    let report_b =
        score_kitchen_parity(&day, &cameras, &fixtures, &zones, &agents, &intervals, 0.01)
            .expect("deterministic replay B");
    assert_eq!(
        report_a, report_b,
        "scoring must be bit-identical on replay"
    );

    assert!(
        report_a.within_limits,
        "the fixed offsets lie inside every limit; exceeded={:?}",
        report_a.exceeded_limits
    );
    assert!(matches!(report_a.color, Color::Estimated { .. }));
    assert!(report_a.metrics.occupancy_mae <= MAX_OCCUPANCY_MAE);
    assert!(report_a.metrics.corridor_flux_mape_pct <= MAX_CORRIDOR_FLUX_MAPE_PCT);
    assert!(report_a.metrics.milestone_p90_mae_min <= MAX_MILESTONE_P90_MAE_MIN);
    assert!(report_a.metrics.spearman_rho >= MIN_SPEARMAN_RHO);
    assert!(report_a.metrics.thermal_p90_mae_f <= MAX_THERMAL_P90_MAE_F);
    assert!(report_a.metrics.yield_improvement_vs_m1_pct >= MIN_YIELD_IMPROVEMENT_VS_M1_PCT);
    assert!(report_a.metrics.utility_mape_pct <= MAX_UTILITY_MAPE_PCT);
    assert!(report_a.metrics.race_exceeds_threshold);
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
fn a_day_outside_the_limits_is_recorded_never_silently_excluded() {
    let (day, cameras, fixtures, zones, agents, mut intervals) = synthetic_surge_fixture();
    // Degrade the twin so thermal probe MAE (> 2.5 F) and occupancy MAE (> 1.0) leave the limits.
    for row in &mut intervals {
        row.twin_thermal_f = row.obs_thermal_f + 4.2;
        row.twin_occupancy = row.obs_occupancy + 1.6;
    }

    let report = score_kitchen_parity(&day, &cameras, &fixtures, &zones, &agents, &intervals, 0.01)
        .expect("a degraded day must be scored and recorded, not dropped");
    assert!(!report.within_limits);
    assert!(
        report
            .exceeded_limits
            .iter()
            .any(|g| g == "thermal_p90_mae_f")
    );
    assert!(report.exceeded_limits.iter().any(|g| g == "occupancy_mae"));
    assert!(
        report
            .receipt_jsonl
            .contains("\"result\":\"self-test-outside-limits\"")
    );
    assert!(report.decisions_json.contains("\"within_limits\":false"));
}

#[test]
fn pass_p9_oem_gates_and_committed_receipt_hygiene() {
    // 1. Pass-P9 refuses raw SVG, script tags, and embedded video bytes.
    assert!(matches!(
        assert_pass_p9_clean("<svg><rect/></svg>"),
        Err(FrustumParityError::PassP9WireViolation("<svg"))
    ));
    assert!(matches!(
        assert_pass_p9_clean("{\"frame\":\"data:video/mp4;base64,AAAA\"}"),
        Err(FrustumParityError::PassP9WireViolation("data:video/"))
    ));

    // 2. Brand names are allowed (Law V-L16 lifted by the owner, 2026-11-28).
    assert!(assert_oem_clean("authority", "PreOperationalDesignScreen").is_ok());
    assert!(assert_oem_clean("site_id", "SITE-RATIONAL-HOBART-01").is_ok());

    // 3. The committed KQ3 receipt was withdrawn: its held-out day was a code fixture.
    assert!(
        !repo_root()
            .join("data/kitchens/grades/kq3_tuesday_surge_receipt.jsonl")
            .exists()
    );
}

/// Words that claim a measurement or a test nobody ran.
const WITHDRAWN_WORDS: [&str; 7] = [
    "blind", "holdout", "held-out", "verified", "passed", "beats", "kq3",
];

fn assert_no_withdrawn_words(what: &str, text: &str) {
    let lower = text.to_ascii_lowercase();
    for word in WITHDRAWN_WORDS {
        assert!(!lower.contains(word), "{what} says `{word}`: {text}");
    }
}

fn frustum_cli(json: bool, args: &[&str]) -> fs_cli::CommandOutput {
    let mut argv: Vec<String> = Vec::new();
    if json {
        argv.push("--json".to_string());
    }
    argv.push("frustum-parity".to_string());
    argv.extend(args.iter().map(ToString::to_string));
    fs_cli::run(argv)
}

#[test]
fn self_test_output_and_receipts_say_synthetic_and_claim_no_kitchen() {
    let help = frustum_cli(false, &["--help"]);
    assert_eq!(help.exit_code, 0);
    assert!(help.stdout.contains("No kitchen was measured"));

    let dir = temp_test_dir("self_test");
    let dir_arg = dir.to_string_lossy().into_owned();
    for json in [true, false] {
        let out = frustum_cli(json, &["synthetic-self-test", &dir_arg]);
        assert_eq!(out.exit_code, 0, "stderr={}", out.stderr);
        assert!(out.stdout.contains("synthetic"), "{}", out.stdout);
        assert!(out.stdout.contains("not-assessed"), "{}", out.stdout);
        assert!(
            out.stdout
                .contains("formulas in crates/fs-cli/src/frustum_parity.rs"),
            "the output must name the source of its observations: {}",
            out.stdout
        );
        assert!(out.stdout.contains("Estimated"));
        // The temp folder is ours, so its name cannot hide a withdrawn word.
        assert_no_withdrawn_words("stdout", &out.stdout);
        println!(
            "command=synthetic-self-test json={json} partition=synthetic source=formulas exit={}",
            out.exit_code
        );
    }
    for name in [
        "synthetic_self_test_receipt.jsonl",
        "synthetic_sim_replay.v1.json",
        "decisions.json",
    ] {
        let text = fs::read_to_string(dir.join(name)).expect(name);
        assert!(
            text.contains("\"partition\":\"synthetic\""),
            "{name}: {text}"
        );
        assert_no_withdrawn_words(name, &text);
    }

    // A decision card made from the same output assesses nothing.
    let card = fs_cli::run([
        "--json".to_string(),
        "--explain-level".to_string(),
        "2".to_string(),
        "frustum-parity".to_string(),
        "synthetic-self-test".to_string(),
        dir_arg.clone(),
    ]);
    assert_eq!(card.exit_code, 0, "stderr={}", card.stderr);
    assert!(
        card.stdout.contains("\"verdict\":\"NOT ASSESSED\""),
        "{}",
        card.stdout
    );
    assert!(
        card.stdout.contains("\"authority\":\"Estimated\""),
        "{}",
        card.stdout
    );

    // The former name refuses and says why.
    let old = frustum_cli(true, &["tuesday-surge-benchmark", &dir_arg]);
    assert_eq!(old.exit_code, 4);
    assert!(format!("{}{}", old.stdout, old.stderr).contains("were formulas, not a kitchen"));
}

#[test]
fn grading_a_site_is_refused_with_the_reason_and_writes_nothing() {
    let dir = temp_test_dir("grade_refusal");
    for (tag, request, code, reason) in [
        (
            "blind",
            r#"{"site_id":"MY-RESTAURANT","partition":"blind-holdout"}"#,
            "cli-frustum-blind-holdout-refused",
            "no measured file with a source and a custody record",
        ),
        (
            "plain",
            r#"{"site_id":"MY-RESTAURANT","holdout_day_label":"last-tuesday"}"#,
            "cli-frustum-no-observations",
            "cannot read a site's own observations",
        ),
    ] {
        let request_path = dir.join(format!("{tag}.json"));
        fs::write(&request_path, request).expect("write request");
        let out_dir = dir.join(format!("{tag}-out"));
        let out = frustum_cli(
            true,
            &[
                "grade",
                &request_path.to_string_lossy(),
                &out_dir.to_string_lossy(),
            ],
        );
        let said = format!("{}{}", out.stdout, out.stderr);
        println!(
            "command=grade request={tag} exit={} said={said}",
            out.exit_code
        );
        assert_eq!(out.exit_code, 4, "{said}");
        assert!(said.contains(code), "{said}");
        assert!(said.contains(reason), "{said}");
        assert!(said.contains("MY-RESTAURANT"), "{said}");
        assert!(!out_dir.exists(), "a refused request must leave no receipt");
    }
}
