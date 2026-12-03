//! Integration & planted-negative tests for `kitchengrade` (bead `frankensim-kdt-root-pgmp3.9.1`).
//!
//! Covers:
//! 1. Dual repeatability rulers (`inside`, `loose-only`, `outside`, `no-ruler`).
//! 2. Conservation residual ruler (`KQ0 <= 1e-9` pass vs planted defect refusal/fail).
//! 3. All 3 mandatory null baselines (`static-nameplate`, `lumped-const-h`, `fldt-stub-v0`)
//!    including planted-negative proof that NONE of the 3 null baselines can earn a verified grade!
//! 4. Explicit red grader refusals: `ProbeDetached`, `CameraOccludedBelow70Pct`,
//!    `ScaleTareDrift`, `HoldoutLeakageDetected`, and `PeakNormalizedTraceDetected`.
//! 5. Holdout `>= 25%` manifest lock validation.
//! 6. Deterministic SHA-256 JSONL grade ledger emission, reproducibility, tamper detection, and
//!    real `kitchengrade` CLI binary verification.

use kitchengrade::holdout::{HOLDOUT_MANIFEST_SCHEMA, HoldoutManifest};
use kitchengrade::ledger::{
    GradeVerdict, QualificationTier, append_receipt_jsonl, default_ledger_path, verify_ledger_jsonl,
};
use kitchengrade::nulls::{ScenarioPhysicalInputs, evaluate_all_nulls};
use kitchengrade::ruler::{
    ConservationAudit, DEFAULT_KQ0_CONSERVATION_LIMIT, MetricKind, PhysicalTrace, RefusalCode,
    RepeatabilityRuler, RulerVerdict, SiUnit, TelemetryHealth,
};
use kitchengrade::sha256::sha256_hex;
use kitchengrade::{
    GradeRequest, ObservableBundle, ScalarObservables, bundle_from_null_prediction, grade_scenario,
};
use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

fn fake_sha(ch: char) -> String {
    std::iter::repeat_n(ch, 64).collect()
}

fn valid_holdout_manifest() -> HoldoutManifest {
    let raw = format!(
        r#"{{"schema":"{HOLDOUT_MANIFEST_SCHEMA}","family":"commercial-deep-fryers","calibration_window_end_utc_s":1700000000,"scenarios":[
            {{"id":"cal-load-1","partition":"calibration","timestamp_utc_s":1699990000,"dataset_sha256":"{}"}},
            {{"id":"cal-load-2","partition":"calibration","timestamp_utc_s":1699995000,"dataset_sha256":"{}"}},
            {{"id":"cal-load-3","partition":"calibration","timestamp_utc_s":1699999000,"dataset_sha256":"{}"}},
            {{"id":"holdout-surge-1","partition":"holdout","timestamp_utc_s":1700086400,"dataset_sha256":"{}"}}
        ]}}"#,
        fake_sha('1'),
        fake_sha('2'),
        fake_sha('3'),
        fake_sha('4')
    );
    HoldoutManifest::parse_and_validate(&raw).expect("valid 25% holdout manifest")
}

fn sample_inputs() -> ScenarioPhysicalInputs {
    ScenarioPhysicalInputs {
        is_heating: true,
        initial_temp_k: 263.15,        // -10 C frozen potato load
        ambient_or_setpoint_k: 453.15, // 180 C fryer oil
        rated_power_w: 14_000.0,
        static_efficiency: 0.80,
        mass_kg: 1.5,
        specific_heat_j_per_kg_k: 3400.0,
        const_h_w_per_m2_k: 180.0,
        surface_area_m2: 0.14,
        fldt_carrier_phi: 1.0,
        fldt_decay_k_per_s: 2.0e-4,
        fldt_base_duration_s: 60.0,
        fldt_slope_s_per_kg: 120.0,
        fldt_static_yield_loss_pct: 12.0,
        crew_count: 3,
        turns: 2,
        base_dock_out_min: 18.0,
        hood_listed_exhaust_m3_s: None,
        hood_code_exhaust_m3_s: None,
    }
}

/// Synthetic physically realistic multiphase frying reference curve with ice-thawing plateau
/// near 273 K and evaporative boiling plateau near 373 K (so none of the 3 0D nulls match it!).
fn synthetic_reference_bundle(ts: &[f64]) -> ObservableBundle {
    let core_vals: Vec<f64> = ts
        .iter()
        .map(|&t| {
            if t <= 40.0 {
                // Thawing plateau around 273 K
                263.15 + 10.0 * (t / 40.0)
            } else if t <= 160.0 {
                // Internal conduction lag toward boiling plateau 372 K
                273.15 + 98.5 * (1.0 - (-(t - 40.0) / 70.0).exp())
            } else {
                // Boiling-pinned moist core around 372 K
                371.65 + 0.005 * (t - 160.0)
            }
        })
        .collect();
    let surface_vals: Vec<f64> = ts
        .iter()
        .map(|&t| {
            if t <= 20.0 {
                263.15 + 110.0 * (t / 20.0)
            } else {
                // Evaporative crust desiccation climbing past 373 K to 430 K
                373.15 + 57.0 * (1.0 - (-(t - 20.0) / 80.0).exp())
            }
        })
        .collect();

    ObservableBundle {
        core_temp_k: Some(PhysicalTrace {
            label: "ref-core".to_string(),
            timestamps_s: ts.to_vec(),
            values: core_vals,
            unit: SiUnit::Kelvin,
            peak_normalized: false,
        }),
        surface_temp_k: Some(PhysicalTrace {
            label: "ref-surface".to_string(),
            timestamps_s: ts.to_vec(),
            values: surface_vals,
            unit: SiUnit::Kelvin,
            peak_normalized: false,
        }),
        scalars: ScalarObservables {
            recovery_time_s: Some(95.0),
            yield_loss_pct: Some(26.5),
            energy_j: Some(2_340_000.0), // 0.65 kWh
            sog_out_s: Some(900.0),      // 15 min
            walkin_peak_delta_k: None,
            hood_capture_pct: Some(92.0),
            dock_out_p90_min: Some(24.5),
            occupancy_iou: Some(0.84),
            production_rate_kg_s: None,
            cooking_efficiency_pct: None,
            capture_exhaust_m3_s: None,
        },
    }
}

fn perturb_bundle(
    reference: &ObservableBundle,
    core_bias_k: f64,
    scalar_bias: f64,
) -> ObservableBundle {
    let mut out = reference.clone();
    if let Some(ref mut ct) = out.core_temp_k {
        ct.label = "cand-core".to_string();
        for v in &mut ct.values {
            *v += core_bias_k;
        }
    }
    if let Some(ref mut st) = out.surface_temp_k {
        st.label = "cand-surface".to_string();
        for v in &mut st.values {
            *v += core_bias_k;
        }
    }
    if let Some(ref mut v) = out.scalars.recovery_time_s {
        *v += scalar_bias * 5.0;
    }
    if let Some(ref mut v) = out.scalars.yield_loss_pct {
        *v += scalar_bias;
    }
    if let Some(ref mut v) = out.scalars.energy_j {
        *v += scalar_bias * 36_000.0; // 0.01 kWh per unit
    }
    if let Some(ref mut v) = out.scalars.sog_out_s {
        *v += scalar_bias * 30.0; // 0.5 min per unit
    }
    if let Some(ref mut v) = out.scalars.hood_capture_pct {
        *v += scalar_bias;
    }
    if let Some(ref mut v) = out.scalars.dock_out_p90_min {
        *v += scalar_bias * 0.5;
    }
    if let Some(ref mut v) = out.scalars.occupancy_iou {
        *v = (*v - scalar_bias * 0.02).clamp(0.0, 1.0);
    }
    out
}

fn standard_rulers() -> BTreeMap<MetricKind, RepeatabilityRuler> {
    BTreeMap::from([
        (
            MetricKind::CoreRmseC,
            RepeatabilityRuler {
                strict_bound: Some(1.5),
                loose_bound: Some(3.5),
            },
        ),
        (
            MetricKind::SurfaceRmseC,
            RepeatabilityRuler {
                strict_bound: Some(2.5),
                loose_bound: Some(5.0),
            },
        ),
        (
            MetricKind::RecoveryTimeS,
            RepeatabilityRuler {
                strict_bound: Some(8.0),
                loose_bound: Some(18.0),
            },
        ),
        (
            MetricKind::YieldLossPct,
            RepeatabilityRuler {
                strict_bound: Some(1.5),
                loose_bound: Some(3.0),
            },
        ),
        (
            MetricKind::EnergyKwh,
            RepeatabilityRuler {
                strict_bound: Some(0.05),
                loose_bound: Some(0.12),
            },
        ),
        (
            MetricKind::SogOutMin,
            RepeatabilityRuler {
                strict_bound: Some(1.5),
                loose_bound: Some(4.0),
            },
        ),
        (
            MetricKind::HoodCapturePct,
            RepeatabilityRuler {
                strict_bound: Some(3.0),
                loose_bound: Some(6.0),
            },
        ),
        (
            MetricKind::DockOutP90Min,
            RepeatabilityRuler {
                strict_bound: Some(2.0),
                loose_bound: Some(5.0),
            },
        ),
        (
            MetricKind::OccupancyIou,
            RepeatabilityRuler {
                strict_bound: Some(0.08),
                loose_bound: Some(0.15),
            },
        ),
    ])
}

fn base_request(core_bias_k: f64, scalar_bias: f64) -> GradeRequest {
    let ts: Vec<f64> = (0..=20).map(|i| f64::from(i) * 10.0).collect();
    let reference = synthetic_reference_bundle(&ts);
    let candidate = perturb_bundle(&reference, core_bias_k, scalar_bias);
    GradeRequest {
        family: "commercial-deep-fryers".to_string(),
        scenario_id: "holdout-surge-1".to_string(),
        scenario_timestamp_utc_s: 1_700_086_400,
        qualification_tier: QualificationTier::Kq2,
        holdout_manifest: valid_holdout_manifest(),
        calibration_used_ids: vec!["cal-load-1".to_string(), "cal-load-2".to_string()],
        physical_inputs: sample_inputs(),
        reference,
        candidate,
        conservation: ConservationAudit {
            energy_residual_rel: 1.2e-11,
            mass_residual_rel: 4.5e-12,
            elemental_residual_rel: Some(1.0e-13),
            kq0_limit: DEFAULT_KQ0_CONSERVATION_LIMIT,
        },
        rulers: standard_rulers(),
        telemetry_health: TelemetryHealth {
            camera_visibility_fraction: Some(0.88),
            scale_tare_drift_kg: Some(0.001),
            ..TelemetryHealth::default()
        },
        reference_sha256: fake_sha('4'),
        render_git_sha: "95a7fba8e8000000000000000000000000000000".to_string(),
        host: "ts2-test".to_string(),
        command: vec!["kitchengrade".to_string(), "grade".to_string()],
    }
}

#[test]
fn dual_rulers_classify_inside_loose_only_outside_and_no_ruler() {
    // 1. Inside strict ruler across every metric + beats all 3 nulls + KQ0 conserved.
    let inside_receipt = grade_scenario(&base_request(0.8, 0.5));
    assert_eq!(inside_receipt.verdict, GradeVerdict::VerifiedInside);
    assert!(inside_receipt.verdict.is_verified());
    assert!(
        inside_receipt
            .null_baselines
            .as_ref()
            .expect("null summary")
            .beats_all_three
    );
    assert!(
        inside_receipt
            .metrics
            .iter()
            .all(|m| m.verdict == RulerVerdict::Inside)
    );

    // 2. Outside strict (2.2 K > 1.5 K) but inside loose (2.2 K <= 3.5 K) -> VerifiedLooseOnly.
    let loose_receipt = grade_scenario(&base_request(2.2, 0.5));
    assert_eq!(loose_receipt.verdict, GradeVerdict::VerifiedLooseOnly);
    assert!(loose_receipt.verdict.is_verified());
    let core_metric = loose_receipt
        .metrics
        .iter()
        .find(|m| m.metric == MetricKind::CoreRmseC)
        .expect("core metric");
    assert_eq!(core_metric.verdict, RulerVerdict::LooseOnly);

    // 3. Outside loose ruler (4.5 K > 3.5 K) -> Outside (NOT verified).
    let outside_receipt = grade_scenario(&base_request(4.5, 0.5));
    assert_eq!(outside_receipt.verdict, GradeVerdict::Outside);
    assert!(!outside_receipt.verdict.is_verified());

    // 4. Missing all rulers -> NoRuler (honest ungraded, NOT verified).
    let mut no_ruler_req = base_request(0.8, 0.5);
    no_ruler_req.rulers.clear();
    let no_ruler_receipt = grade_scenario(&no_ruler_req);
    assert_eq!(no_ruler_receipt.verdict, GradeVerdict::NoRuler);
    assert!(!no_ruler_receipt.verdict.is_verified());
}

/// A hood scenario: only the capture-and-containment exhaust is graded (cfm in, m3/s on the wire).
fn capture_request(measured_cfm: f64, model_cfm: f64, rates: Option<(f64, f64)>) -> GradeRequest {
    let bundle = |cfm: f64| ObservableBundle {
        core_temp_k: None,
        surface_temp_k: None,
        scalars: ScalarObservables {
            capture_exhaust_m3_s: Some(cfm / kitchengrade::CFM_PER_M3_S),
            ..ScalarObservables::default()
        },
    };
    let mut req = base_request(0.8, 0.5);
    req.reference = bundle(measured_cfm);
    req.candidate = bundle(model_cfm);
    req.physical_inputs.hood_listed_exhaust_m3_s =
        rates.map(|(listed, _)| listed / kitchengrade::CFM_PER_M3_S);
    req.physical_inputs.hood_code_exhaust_m3_s =
        rates.map(|(_, code)| code / kitchengrade::CFM_PER_M3_S);
    req.rulers = BTreeMap::from([(
        MetricKind::CaptureExhaustCfm,
        RepeatabilityRuler {
            strict_bound: Some(0.05 * measured_cfm),
            loose_bound: Some(250.0),
        },
    )]);
    req
}

#[test]
fn capture_exhaust_grades_against_the_listing_and_the_code_rate() {
    // Measured 1550 cfm, listed 1300, code 1500: the code null misses by 50 cfm.
    let rates = Some((1_300.0, 1_500.0));
    let close = grade_scenario(&capture_request(1_550.0, 1_530.0, rates));
    assert_eq!(close.verdict, GradeVerdict::VerifiedInside, "{close:?}");
    let metric = &close.metrics[0];
    assert_eq!(metric.metric, MetricKind::CaptureExhaustCfm);
    assert!((metric.candidate_error - 20.0).abs() < 1.0e-9, "{metric:?}");
    assert_eq!(MetricKind::CaptureExhaustCfm.error_unit(), "cfm");

    // Inside the strict ruler but further off than the code rate: no better than paper.
    let paper = grade_scenario(&capture_request(1_550.0, 1_610.0, rates));
    assert_eq!(paper.verdict, GradeVerdict::FailedNullBaseline, "{paper:?}");

    // Within the 250 cfm threshold bracket but outside 5 %: loose only, when it beats the nulls.
    let loose = grade_scenario(&capture_request(1_550.0, 1_350.0, Some((900.0, 1_000.0))));
    assert_eq!(loose.verdict, GradeVerdict::VerifiedLooseOnly, "{loose:?}");

    // Further than the bracket: outside.
    let far = grade_scenario(&capture_request(1_550.0, 2_000.0, rates));
    assert_eq!(far.verdict, GradeVerdict::Outside, "{far:?}");

    // No paper rates: the nulls cannot be run, so the grade is refused, not won.
    let refused = grade_scenario(&capture_request(1_550.0, 1_530.0, None));
    assert_eq!(refused.verdict, GradeVerdict::Refused);
    assert!(
        refused
            .refusals
            .iter()
            .any(|r| r.detail.contains("hood_listed_exhaust_m3_s")),
        "{refused:?}"
    );
}

#[test]
fn planted_negative_null_baselines_cannot_earn_verified_grade() {
    // Even if we widen repeatability rulers enormously so a null baseline sits "inside"
    // the ruler, feeding ANY of the 3 mandatory null baselines directly as the candidate
    // MUST fail to earn a verified grade because it cannot strictly beat itself!
    let ts: Vec<f64> = (0..=20).map(|i| f64::from(i) * 10.0).collect();
    let inputs = sample_inputs();
    let reference = synthetic_reference_bundle(&ts);
    let nulls = evaluate_all_nulls(&inputs, &ts);

    let wide_rulers: BTreeMap<MetricKind, RepeatabilityRuler> = standard_rulers()
        .into_keys()
        .map(|k| {
            (
                k,
                RepeatabilityRuler {
                    strict_bound: Some(1_000.0),
                    loose_bound: Some(2_000.0),
                },
            )
        })
        .collect();

    for null_pred in &nulls {
        let mut req = base_request(0.0, 0.0);
        req.rulers = wide_rulers.clone();
        req.candidate = bundle_from_null_prediction(null_pred, &ts, true, true, &reference.scalars);
        let receipt = grade_scenario(&req);
        assert_eq!(
            receipt.verdict,
            GradeVerdict::FailedNullBaseline,
            "null baseline {} must NEVER earn verified grade",
            null_pred.kind.as_str()
        );
        assert!(!receipt.verdict.is_verified());
        let summary = receipt.null_baselines.as_ref().expect("null summary");
        assert!(!summary.beats_all_three);
    }
}

#[test]
fn conservation_residual_failure_blocks_verified_grade() {
    let mut req = base_request(0.2, 0.1);
    req.conservation.energy_residual_rel = 2.5e-6; // exceeds 1e-9 KQ0 ceiling
    let receipt = grade_scenario(&req);
    assert_eq!(receipt.verdict, GradeVerdict::ConservationFailed);
    assert!(!receipt.verdict.is_verified());
    assert!(!receipt.conservation.expect("conservation").passed);
}

#[test]
fn explicit_red_grader_refusals_fire_deterministically() {
    // 1. ProbeDetached via unphysical sudden temperature drop (slew > 25 K/s).
    let mut probe_req = base_request(0.5, 0.2);
    if let Some(ref mut ct) = probe_req.reference.core_temp_k {
        ct.values[5] = 295.0; // instant drop from ~298 K? Force huge spike of +350 K over 10 s (35 K/s)
        ct.values[6] = ct.values[5] + 350.0;
    }
    let probe_receipt = grade_scenario(&probe_req);
    assert_eq!(probe_receipt.verdict, GradeVerdict::Refused);
    assert!(
        probe_receipt
            .refusals
            .iter()
            .any(|r| r.code == RefusalCode::ProbeDetached),
        "{:?}",
        probe_receipt.refusals
    );

    // 2. CameraOccludedBelow70Pct.
    let mut cam_req = base_request(0.5, 0.2);
    cam_req.telemetry_health.camera_visibility_fraction = Some(0.62);
    let cam_receipt = grade_scenario(&cam_req);
    assert_eq!(cam_receipt.verdict, GradeVerdict::Refused);
    assert!(
        cam_receipt
            .refusals
            .iter()
            .any(|r| r.code == RefusalCode::CameraOccludedBelow70Pct)
    );

    // 3. ScaleTareDrift.
    let mut scale_req = base_request(0.5, 0.2);
    scale_req.telemetry_health.scale_tare_drift_kg = Some(0.045); // 45 g > 5 g limit
    let scale_receipt = grade_scenario(&scale_req);
    assert_eq!(scale_receipt.verdict, GradeVerdict::Refused);
    assert!(
        scale_receipt
            .refusals
            .iter()
            .any(|r| r.code == RefusalCode::ScaleTareDrift)
    );

    // 4. HoldoutLeakageDetected (holdout ID present in calibration_used_ids).
    let mut leak_req = base_request(0.5, 0.2);
    leak_req
        .calibration_used_ids
        .push("holdout-surge-1".to_string());
    let leak_receipt = grade_scenario(&leak_req);
    assert_eq!(leak_receipt.verdict, GradeVerdict::Refused);
    assert!(
        leak_receipt
            .refusals
            .iter()
            .any(|r| r.code == RefusalCode::HoldoutLeakageDetected)
    );

    // 5. PeakNormalizedTraceDetected (both explicit flag and rescaled [0, 1] Kelvin values).
    let mut norm_req = base_request(0.5, 0.2);
    if let Some(ref mut ct) = norm_req.candidate.core_temp_k {
        for (i, v) in ct.values.iter_mut().enumerate() {
            *v = (i as f64) / 20.0; // rescaled [0, 1] instead of Kelvin
        }
    }
    let norm_receipt = grade_scenario(&norm_req);
    assert_eq!(norm_receipt.verdict, GradeVerdict::Refused);
    assert!(
        norm_receipt
            .refusals
            .iter()
            .any(|r| r.code == RefusalCode::PeakNormalizedTraceDetected)
    );
}

#[test]
fn jsonl_ledger_sha256_reproducibility_tamper_detection_and_cli() {
    let req = base_request(0.8, 0.5);
    let r1 = grade_scenario(&req);
    let r2 = grade_scenario(&req);
    let line1 = r1.to_jsonl_line().expect("serialize line 1");
    let line2 = r2.to_jsonl_line().expect("serialize line 2");
    assert_eq!(
        line1, line2,
        "JSONL ledger emission must be bit-reproducible"
    );
    assert_eq!(r1.receipt_sha256, r2.receipt_sha256);
    assert_eq!(verify_ledger_jsonl(&line1).expect("valid ledger"), 1);

    // Tampering with a single digit in the verdict or error must be detected by verify_ledger_jsonl.
    let tampered = line1.replace("verified-inside", "verified-loose-only");
    let tamper_err = verify_ledger_jsonl(&tampered).unwrap_err();
    assert!(
        tamper_err.contains("SHA-256 tamper detected"),
        "{tamper_err}"
    );

    // Test writing to temp directory via default_ledger_path + invoking real CLI binary.
    let tmp_root = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("kitchengrade-cli-{}", std::process::id()));
    if tmp_root.exists() {
        std::fs::remove_dir_all(&tmp_root).expect("clean tmp");
    }
    let ledger_path =
        default_ledger_path(&tmp_root, "commercial-deep-fryers").expect("ledger path");
    append_receipt_jsonl(&ledger_path, &r1).expect("append receipt");

    let manifest_path = tmp_root.join("holdout-manifest.json");
    std::fs::write(&manifest_path, req.holdout_manifest.to_canonical_json())
        .expect("write manifest");

    let bin = env!("CARGO_BIN_EXE_kitchengrade");
    let self_out = Command::new(bin)
        .arg("self-check")
        .output()
        .expect("spawn self-check");
    assert!(self_out.status.success());
    assert!(String::from_utf8_lossy(&self_out.stdout).contains(&sha256_hex(b"abc")));

    let holdout_out = Command::new(bin)
        .args(["check-holdout", manifest_path.to_str().expect("utf8 path")])
        .output()
        .expect("spawn check-holdout");
    assert!(
        holdout_out.status.success(),
        "check-holdout failed: {}",
        String::from_utf8_lossy(&holdout_out.stderr)
    );

    let verify_out = Command::new(bin)
        .args(["verify-ledger", ledger_path.to_str().expect("utf8 path")])
        .output()
        .expect("spawn verify-ledger");
    assert!(
        verify_out.status.success(),
        "verify-ledger failed: {}",
        String::from_utf8_lossy(&verify_out.stderr)
    );

    std::fs::remove_dir_all(&tmp_root).expect("cleanup tmp");
}
