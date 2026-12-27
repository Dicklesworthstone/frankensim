//! Integration, quarantine, cold-start family conformal pooling, `Q > 0`
//! gain-health, and planted `+25%` condenser-fouling fault tests for `KM7.2`
//! (`fs-assimilate::kitchen`).

#![forbid(unsafe_code)]
#![allow(clippy::too_many_lines)]

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_assimilate::Color;
use fs_assimilate::kitchen::{
    AssimilationError, CalibrationMaturity, DriftAlertKind, EquipmentParameterKind,
    KITCHEN_ASSIMILATION_AUTHORITY, KITCHEN_ASSIMILATION_COLOR_LABEL,
    KITCHEN_ASSIMILATION_NO_CLAIM, KitchenAssimilationConfig, KitchenAssimilationResult,
    KitchenObservationRecord, PhysicalSensorKind, ProcessNoiseFloor, TrustTier, assert_oem_clean,
    compute_studentized_family_band, det_sqrt, run_nightly_kitchen_assimilation,
};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};

const DAY_S: u64 = 86_400;
const HOUR_S: u64 = 3_600;
const T0_EPOCH: u64 = 1_795_000_000;

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 7201,
                kernel_id: 72,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

/// Deterministic SplitMix64 PRNG (zero external RNG dependencies, zero platform libm).
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_unit_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    /// Approximate standard normal `N(0, 1)` via exact-variance Irwin-Hall sum of 12 uniforms.
    fn next_std_normal(&mut self) -> f64 {
        let mut sum = 0.0_f64;
        for _ in 0..12 {
            sum += self.next_unit_f64();
        }
        sum - 6.0
    }
}

fn make_sensor_obs(
    id: impl Into<String>,
    ts: u64,
    tier: TrustTier,
    sensor: PhysicalSensorKind,
    param: EquipmentParameterKind,
    measured: f64,
    baseline: f64,
    noise_std: f64,
) -> KitchenObservationRecord {
    KitchenObservationRecord {
        observation_id: id.into(),
        timestamp_epoch_s: ts,
        trust_tier: tier,
        sensor_kind: sensor,
        parameter_target: param,
        measured_value: measured,
        predicted_baseline_value: baseline,
        sensitivity_dh_dtheta: 1.0,
        measurement_noise_std: noise_std,
        dish_family: None,
        dish_id: None,
        dish_residual: None,
    }
}

#[test]
fn kitchen_assimilation_hard_refuses_derived_and_simulated_inputs() {
    let cfg = KitchenAssimilationConfig::standard_kitchen(
        "SITE-MAIN-KITCHEN-01",
        "ARCH-WALKIN-COOLER-V1",
        "2026-11-01T00:00:00Z",
        "2026-12-01T00:00:00Z",
        T0_EPOCH + 30 * DAY_S,
    );

    // 1. TrustTier::Derived mixed into authoritative stream must hard-refuse.
    let obs_derived = vec![
        make_sensor_obs(
            "obs-auth-1",
            T0_EPOCH + HOUR_S,
            TrustTier::Authoritative,
            PhysicalSensorKind::WalkInTempProbe,
            EquipmentParameterKind::WalkInUaWPerK,
            28.4,
            28.0,
            0.6,
        ),
        make_sensor_obs(
            "obs-derived-2",
            T0_EPOCH + 2 * HOUR_S,
            TrustTier::Derived,
            PhysicalSensorKind::CompressorCtClamp,
            EquipmentParameterKind::CondenserFoulingFactor,
            1.05,
            1.00,
            0.02,
        ),
    ];

    // 2. TrustTier::Simulated must also hard-refuse with DerivedInputForbidden.
    let obs_simulated = vec![make_sensor_obs(
        "obs-sim-1",
        T0_EPOCH + HOUR_S,
        TrustTier::Simulated,
        PhysicalSensorKind::CarrierTempRhLogger,
        EquipmentParameterKind::GasketInfiltrationCd,
        0.67,
        0.663,
        0.02,
    )];

    // 3. All 7 primary physical sensor kinds are admitted when Authoritative.
    let all_physical = vec![
        make_sensor_obs(
            "obs-p1",
            T0_EPOCH + HOUR_S,
            TrustTier::Authoritative,
            PhysicalSensorKind::WalkInTempProbe,
            EquipmentParameterKind::WalkInUaWPerK,
            28.2,
            28.0,
            0.5,
        ),
        make_sensor_obs(
            "obs-p2",
            T0_EPOCH + 2 * HOUR_S,
            TrustTier::Authoritative,
            PhysicalSensorKind::DoorReedSwitch,
            EquipmentParameterKind::GasketInfiltrationCd,
            0.668,
            0.663,
            0.015,
        ),
        make_sensor_obs(
            "obs-p3",
            T0_EPOCH + 3 * HOUR_S,
            TrustTier::Authoritative,
            PhysicalSensorKind::CompressorCtClamp,
            EquipmentParameterKind::CondenserFoulingFactor,
            1.01,
            1.00,
            0.018,
        ),
        make_sensor_obs(
            "obs-p4",
            T0_EPOCH + 4 * HOUR_S,
            TrustTier::Authoritative,
            PhysicalSensorKind::CarrierTempRhLogger,
            EquipmentParameterKind::CombiHumidityBias,
            0.005,
            0.0,
            0.015,
        ),
        make_sensor_obs(
            "obs-p5",
            T0_EPOCH + 5 * HOUR_S,
            TrustTier::Authoritative,
            PhysicalSensorKind::UsbPassScaleWeighReceipt,
            EquipmentParameterKind::BurnerDeratingFactor,
            0.995,
            1.00,
            0.02,
        ),
        make_sensor_obs(
            "obs-p6",
            T0_EPOCH + 6 * HOUR_S,
            TrustTier::Authoritative,
            PhysicalSensorKind::KdsTimestamp,
            EquipmentParameterKind::BurnerDeratingFactor,
            0.992,
            1.00,
            0.02,
        ),
        make_sensor_obs(
            "obs-p7",
            T0_EPOCH + 7 * HOUR_S,
            TrustTier::Authoritative,
            PhysicalSensorKind::AirlockedTextureTempFlag,
            EquipmentParameterKind::CombiHumidityBias,
            0.004,
            0.0,
            0.015,
        ),
    ];

    with_cx(|cx| {
        assert!(matches!(
            run_nightly_kitchen_assimilation(&cfg, &obs_derived, cx),
            Err(AssimilationError::DerivedInputForbidden {
                tier: TrustTier::Derived,
                ..
            })
        ));
        assert!(matches!(
            run_nightly_kitchen_assimilation(&cfg, &obs_simulated, cx),
            Err(AssimilationError::DerivedInputForbidden {
                tier: TrustTier::Simulated,
                ..
            })
        ));
        let ok = run_nightly_kitchen_assimilation(&cfg, &all_physical, cx)
            .expect("all 7 physical authoritative sensor kinds must succeed");
        assert_eq!(ok.ingested_observations, 7);
        assert!(matches!(ok.color, Color::Estimated { .. }));
    });
}

#[test]
fn kitchen_assimilation_enforces_blind_holdout_boundary_and_q_gt_zero_floor() {
    let cutoff = T0_EPOCH + 14 * DAY_S;
    let cfg = KitchenAssimilationConfig::standard_kitchen(
        "SITE-TEST-02",
        "ARCH-WALKIN-COOLER-V1",
        "2026-11-01T00:00:00Z",
        "2026-12-01T00:00:00Z",
        cutoff,
    );

    // 1. Blind holdout leakage (timestamp strictly after calibration_end_epoch_s) must refuse.
    let leaked = vec![make_sensor_obs(
        "obs-holdout-leak",
        cutoff + 1,
        TrustTier::Authoritative,
        PhysicalSensorKind::CompressorCtClamp,
        EquipmentParameterKind::CondenserFoulingFactor,
        1.02,
        1.00,
        0.02,
    )];

    // 2. Non-positive process-noise floor Q <= 0 must refuse.
    let mut zero_q_cfg = cfg.clone();
    zero_q_cfg.process_noise_floor = ProcessNoiseFloor {
        q_per_hour: [
            0.0, 1.0e-2, 1.0e-5, 1.0e-5, 5.0e-6, 1.0e-5, 1.0e-5, 1.0e-3, 1.0e-5,
        ],
    };
    let mut neg_q_cfg = cfg.clone();
    neg_q_cfg.process_noise_floor = ProcessNoiseFloor {
        q_per_hour: [
            2.0e-5, -1.0e-3, 1.0e-5, 1.0e-5, 5.0e-6, 1.0e-5, 1.0e-5, 1.0e-3, 1.0e-5,
        ],
    };

    // 3. Long 300-step stream with Q > 0 proves steady-state Kalman gain never collapses to zero.
    let mut long_cfg = cfg.clone();
    long_cfg.calibration_end_epoch_s = T0_EPOCH + 1_000 * HOUR_S;
    let mut rng = SplitMix64(72_009);
    let long_stream: Vec<KitchenObservationRecord> = (1..=300_u64)
        .map(|step| {
            make_sensor_obs(
                format!("obs-steady-{step:03}"),
                T0_EPOCH + step * 2 * HOUR_S,
                TrustTier::Authoritative,
                PhysicalSensorKind::CompressorCtClamp,
                EquipmentParameterKind::CondenserFoulingFactor,
                1.00 + 0.018 * rng.next_std_normal(),
                1.00,
                0.018,
            )
        })
        .collect();

    with_cx(|cx| {
        assert!(matches!(
            run_nightly_kitchen_assimilation(&cfg, &leaked, cx),
            Err(AssimilationError::HoldoutBoundaryViolated {
                timestamp_epoch_s,
                calibration_end_epoch_s,
                ..
            }) if timestamp_epoch_s == cutoff + 1 && calibration_end_epoch_s == cutoff
        ));
        assert!(matches!(
            run_nightly_kitchen_assimilation(&zero_q_cfg, &long_stream[..1], cx),
            Err(AssimilationError::NonPositiveProcessNoiseFloor {
                parameter: EquipmentParameterKind::CondenserFoulingFactor,
                ..
            })
        ));
        assert!(matches!(
            run_nightly_kitchen_assimilation(&neg_q_cfg, &long_stream[..1], cx),
            Err(AssimilationError::NonPositiveProcessNoiseFloor {
                parameter: EquipmentParameterKind::WalkInUaWPerK,
                ..
            })
        ));

        let res = run_nightly_kitchen_assimilation(&long_cfg, &long_stream, cx)
            .expect("300-step Q > 0 stream");
        let foul_summary = res.parameters[EquipmentParameterKind::CondenserFoulingFactor.index()];
        assert_eq!(foul_summary.observation_count, 300);
        assert!(
            foul_summary.min_kalman_gain > 0.10 && foul_summary.final_kalman_gain > 0.15,
            "Q > 0 floor must prevent Kalman gain collapse: min={:.4}, final={:.4}",
            foul_summary.min_kalman_gain,
            foul_summary.final_kalman_gain
        );
    });
}

#[test]
fn kitchen_assimilation_cold_start_studentized_family_pooling_coverage() {
    // 1. Single dish with only n = 3 observations cannot produce a finite 90% conformal band.
    let starved =
        compute_studentized_family_band("single_dish_only", &[0.4, -0.9, 0.5], 1, &[], 0.10);
    assert!(!starved.finite);
    assert!(starved.half_width.is_infinite());

    // 2. Pooling 4 distinct dishes x 3 obs each (N_family = 12 >= 9) produces a finite 90% band
    //    inside the 28-day rolling window while dropping stale >28-day residuals.
    let cal_end = T0_EPOCH + 40 * DAY_S;
    let cfg = KitchenAssimilationConfig::standard_kitchen(
        "SITE-POOL-01",
        "ARCH-COMBI-BRAISE-V1",
        "2026-10-15T00:00:00Z",
        "2026-11-15T00:00:00Z",
        cal_end,
    );
    let dishes = ["short_rib", "chicken_thigh", "pork_shoulder", "beef_chuck"];
    let residuals = [
        -1.10, 0.45, 0.85, -0.35, 1.40, -0.75, 0.60, -1.25, 0.95, 0.25, -0.55, 1.05,
    ];
    let mut records = Vec::new();
    // Add one stale residual 35 days before cal_end (must be excluded from 28-day pool!).
    let mut stale = make_sensor_obs(
        "obs-stale-outlier",
        cal_end - 35 * DAY_S,
        TrustTier::Authoritative,
        PhysicalSensorKind::UsbPassScaleWeighReceipt,
        EquipmentParameterKind::CombiHumidityBias,
        0.002,
        0.0,
        0.02,
    );
    stale.dish_family = Some("braised_proteins".to_string());
    stale.dish_id = Some("short_rib".to_string());
    stale.dish_residual = Some(50.0);
    records.push(stale);

    for (i, &res_val) in residuals.iter().enumerate() {
        let mut rec = make_sensor_obs(
            format!("obs-braise-{i:02}"),
            cal_end - ((12 - i) as u64) * DAY_S,
            TrustTier::Authoritative,
            PhysicalSensorKind::UsbPassScaleWeighReceipt,
            EquipmentParameterKind::CombiHumidityBias,
            0.001,
            0.0,
            0.02,
        );
        rec.dish_family = Some("braised_proteins".to_string());
        rec.dish_id = Some(dishes[i / 3].to_string());
        rec.dish_residual = Some(res_val);
        records.push(rec);
    }

    with_cx(|cx| {
        let out = run_nightly_kitchen_assimilation(&cfg, &records, cx)
            .expect("pooled family assimilation");
        assert_eq!(out.family_bands.len(), 1);
        let band = &out.family_bands[0];
        assert_eq!(band.dish_family, "braised_proteins");
        assert_eq!(
            band.pooled_sample_count, 12,
            "stale 35-day outlier must be excluded from 28-day rolling pool"
        );
        assert_eq!(band.distinct_dish_count, 4);
        assert!(band.finite);
        assert!(
            band.half_width > 1.0 && band.half_width < 3.0,
            "stale 50.0 outlier must not inflate finite 28-day pooled half-width: {}",
            band.half_width
        );
    });

    // 3. Deterministic 400-trial Monte Carlo proof: 4 dishes x 3 obs (N = 12) maintains >= 90%
    //    empirical coverage on unseen held-out dishes drawn from the same dish family!
    let mut rng = SplitMix64(72_042);
    let trials = 400_usize;
    let mut covered = 0_usize;
    for _ in 0..trials {
        let mut cal = [0.0_f64; 12];
        for slot in &mut cal {
            *slot = 1.2 * rng.next_std_normal();
        }
        let band = compute_studentized_family_band("braised_proteins", &cal, 4, &[], 0.10);
        assert!(band.finite);
        let held_out = 1.2 * rng.next_std_normal();
        if held_out.abs() <= band.half_width {
            covered += 1;
        }
    }
    let empirical_coverage = (covered as f64) / (trials as f64);
    assert!(
        empirical_coverage >= 0.90,
        "4x3 pooled family conformal must maintain >= 90% held-out coverage, got {empirical_coverage:.3}"
    );
}

#[test]
fn kitchen_assimilation_planted_condenser_fouling_detects_under_72h_with_zero_baseline_false_alarms()
 {
    // 1. Un-fouled 14-day steady baseline across 5 independent deterministic seeds: ZERO false alarms!
    let baseline_end = T0_EPOCH + 14 * DAY_S;
    let base_cfg = KitchenAssimilationConfig::standard_kitchen(
        "SITE-WALKIN-BENCH",
        "ARCH-WALKIN-COOLER-V1",
        "2026-11-01T00:00:00Z",
        "2026-12-01T00:00:00Z",
        baseline_end,
    );
    with_cx(|cx| {
        for seed in 100_u64..105_u64 {
            let mut rng = SplitMix64(seed * 997 + 17);
            let steady_obs: Vec<KitchenObservationRecord> = (1..=168_u64)
                .map(|step| {
                    make_sensor_obs(
                        format!("steady-s{seed}-{step:03}"),
                        T0_EPOCH + step * 2 * HOUR_S,
                        TrustTier::Authoritative,
                        PhysicalSensorKind::CompressorCtClamp,
                        EquipmentParameterKind::CondenserFoulingFactor,
                        1.00 + 0.018 * rng.next_std_normal(),
                        1.00,
                        0.018,
                    )
                })
                .collect();
            let res = run_nightly_kitchen_assimilation(&base_cfg, &steady_obs, cx)
                .expect("steady baseline run");
            assert_eq!(
                res.maturity,
                CalibrationMaturity::M3SiteCalibrated,
                "steady baseline seed {seed} must NOT false-alarm or demote: {:?}",
                res.alerts
            );
            assert!(
                res.alerts
                    .iter()
                    .all(|a| a.kind != DriftAlertKind::CondenserFoulingDrift
                        && a.kind != DriftAlertKind::InnovationResidualShift),
                "steady baseline seed {seed} must emit zero drift/fouling alerts"
            );
            assert!(
                res.parameters[EquipmentParameterKind::CondenserFoulingFactor.index()]
                    .first_alert_elapsed_hours
                    .is_none()
            );
        }

        // 2. Planted +25% condenser-fouling ramp over 72 h (1.00 -> 1.25):
        //    must trigger CondenserFoulingDrift + M3 -> M2 demotion in < 72 h!
        let fault_end = T0_EPOCH + 72 * HOUR_S;
        let mut fault_cfg = base_cfg.clone();
        fault_cfg.calibration_end_epoch_s = fault_end;
        let mut rng = SplitMix64(72_250);
        let fault_obs: Vec<KitchenObservationRecord> = (1..=36_u64)
            .map(|step| {
                let elapsed_hr = (step * 2) as f64;
                let true_fouling = 1.00 + 0.25 * (elapsed_hr / 72.0);
                make_sensor_obs(
                    format!("fault-foul-{step:03}"),
                    T0_EPOCH + step * 2 * HOUR_S,
                    TrustTier::Authoritative,
                    PhysicalSensorKind::CompressorCtClamp,
                    EquipmentParameterKind::CondenserFoulingFactor,
                    true_fouling + 0.018 * rng.next_std_normal(),
                    1.00,
                    0.018,
                )
            })
            .collect();
        let fault_res = run_nightly_kitchen_assimilation(&fault_cfg, &fault_obs, cx)
            .expect("planted fouling run");
        assert_eq!(
            fault_res.maturity,
            CalibrationMaturity::M2DemotedNeedsMaintenance,
            "planted +25% fouling ramp must demote M3 -> M2"
        );
        let foul_alert = fault_res
            .alerts
            .iter()
            .find(|a| a.kind == DriftAlertKind::CondenserFoulingDrift)
            .expect("must emit structured CondenserFoulingDrift alert");
        assert!(
            foul_alert.detected_at_elapsed_hours < 72.0,
            "fouling alert must trigger within < 72 h, got {:.1} h",
            foul_alert.detected_at_elapsed_hours
        );
        let foul_post =
            fault_res.parameters[EquipmentParameterKind::CondenserFoulingFactor.index()];
        assert!(
            foul_post.posterior_mean > 1.15,
            "Q > 0 Kalman filter must track fouling upward: posterior={:.3}",
            foul_post.posterior_mean
        );
        assert!(
            fault_res.recompile_surrogate_pack_required,
            "large posterior fouling shift must request fldt.physics.surrogate_pack.v1 recompile"
        );
    });
}

#[test]
fn kitchen_assimilation_14d_rolling_coverage_collapse_demotes_m3_to_m2() {
    let cal_end = T0_EPOCH + 28 * DAY_S;
    let cfg = KitchenAssimilationConfig::standard_kitchen(
        "SITE-COV-DROP",
        "ARCH-FRYER-V1",
        "2026-11-01T00:00:00Z",
        "2026-12-01T00:00:00Z",
        cal_end,
    );
    let mut obs = Vec::new();
    // Days 1..=14 (early half of 28-day pool): 20 tight residuals (~0.2..0.5 F).
    for i in 0..20_u64 {
        let mut r = make_sensor_obs(
            format!("early-{i:02}"),
            T0_EPOCH + (1 + i / 2) * DAY_S + i * 600,
            TrustTier::Authoritative,
            PhysicalSensorKind::UsbPassScaleWeighReceipt,
            EquipmentParameterKind::BurnerDeratingFactor,
            1.00,
            1.00,
            0.02,
        );
        r.dish_family = Some("fried_breaded".to_string());
        r.dish_id = Some(format!("fry_item_{}", i % 4));
        r.dish_residual = Some(0.25 + 0.01 * (i as f64));
        obs.push(r);
    }
    // Days 16..=28 (recent 14-day window): 6 readings, 2 huge regime-shift outliers -> 66.7% < 85%!
    for (j, &res_val) in [0.30, 0.35, 0.40, 0.32, 4.50, -5.20].iter().enumerate() {
        let mut r = make_sensor_obs(
            format!("recent-{j:02}"),
            cal_end - ((6 - j) as u64) * DAY_S,
            TrustTier::Authoritative,
            PhysicalSensorKind::UsbPassScaleWeighReceipt,
            EquipmentParameterKind::BurnerDeratingFactor,
            1.00,
            1.00,
            0.02,
        );
        r.dish_family = Some("fried_breaded".to_string());
        r.dish_id = Some(format!("fry_item_{}", j % 4));
        r.dish_residual = Some(res_val);
        obs.push(r);
    }

    with_cx(|cx| {
        let res = run_nightly_kitchen_assimilation(&cfg, &obs, cx)
            .expect("coverage collapse assimilation");
        assert_eq!(res.maturity, CalibrationMaturity::M2DemotedNeedsMaintenance);
        assert!(
            res.alerts
                .iter()
                .any(|a| a.kind == DriftAlertKind::RollingCoverageCollapse),
            "14-day empirical coverage < 0.85 must trigger RollingCoverageCollapse alert: {:?}",
            res.alerts
        );
    });
}

#[test]
fn kitchen_assimilation_non_promotion_oem_gate_replay_and_cancellation() {
    assert_eq!(KITCHEN_ASSIMILATION_AUTHORITY, "PreOperationalDesignScreen");
    assert_eq!(KITCHEN_ASSIMILATION_COLOR_LABEL, "Estimated");
    assert!(KITCHEN_ASSIMILATION_NO_CLAIM.contains("Color::Estimated"));
    assert!((det_sqrt(9.0) - 3.0).abs() < 1.0e-14);
    assert!((det_sqrt(2.0) * det_sqrt(2.0) - 2.0).abs() < 1.0e-14);

    // Brand names are allowed (Law V-L16 lifted by the owner, 2026-11-28).
    assert!(assert_oem_clean("authority", "PreOperationalDesignScreen").is_ok());
    assert!(assert_oem_clean("archetype_id", "ARCH-RATIONAL-ICOMBI-10").is_ok());

    let cfg = KitchenAssimilationConfig::standard_kitchen(
        "SITE-REPLAY-01",
        "ARCH-WALKIN-COOLER-V1",
        "2026-11-01T00:00:00Z",
        "2026-12-01T00:00:00Z",
        T0_EPOCH + 10 * DAY_S,
    );
    let obs = vec![
        make_sensor_obs(
            "r-2",
            T0_EPOCH + 4 * HOUR_S,
            TrustTier::Authoritative,
            PhysicalSensorKind::WalkInTempProbe,
            EquipmentParameterKind::WalkInUaWPerK,
            28.5,
            28.0,
            0.5,
        ),
        make_sensor_obs(
            "r-1",
            T0_EPOCH + 2 * HOUR_S,
            TrustTier::Authoritative,
            PhysicalSensorKind::CompressorCtClamp,
            EquipmentParameterKind::CondenserFoulingFactor,
            1.02,
            1.00,
            0.02,
        ),
    ];

    with_cx(|cx| {
        let a = run_nightly_kitchen_assimilation(&cfg, &obs, cx).expect("replay A");
        let b = run_nightly_kitchen_assimilation(&cfg, &[obs[1].clone(), obs[0].clone()], cx)
            .expect("replay B reversed order");
        assert_eq!(
            a, b,
            "chronological canonicalization must make replay bit-exact"
        );
        assert!(matches!(a.color, Color::Estimated { .. }));
        assert_eq!(a.calibration_window_utc, "2026-11-01T00:00:00Z");
        assert_eq!(
            a.calibration_expiry_utc.as_deref(),
            Some("2026-12-01T00:00:00Z")
        );
        assert_eq!(a.maturity, CalibrationMaturity::M3SiteCalibrated);

        // The same readings, asked about before and after the stated expiry, and with none stated.
        let asked = |as_of: &str, expiry: Option<&str>| {
            let mut asked = cfg.clone();
            asked.as_of_utc = Some(as_of.to_string());
            asked.calibration_expiry_utc = expiry.map(str::to_string);
            run_nightly_kitchen_assimilation(&asked, &obs, cx).expect("asked")
        };
        let expired = |r: &KitchenAssimilationResult| {
            r.alerts
                .iter()
                .any(|alert| alert.kind == DriftAlertKind::CalibrationExpired)
        };
        let stated = Some("2026-12-01T00:00:00Z");
        let in_time = asked("2026-12-01T00:00:00Z", stated);
        assert_eq!(in_time.maturity, CalibrationMaturity::M3SiteCalibrated);
        assert!(!expired(&in_time));
        let late = asked("2026-12-01T00:00:01Z", stated);
        assert_eq!(
            late.maturity,
            CalibrationMaturity::M2DemotedNeedsMaintenance
        );
        assert!(expired(&late));
        assert_ne!(late.posterior_digest_hex, in_time.posterior_digest_hex);
        let unstated = asked("2027-12-01T00:00:00Z", None);
        assert_eq!(unstated.calibration_expiry_utc, None);
        assert!(!expired(&unstated));

        // Without readings a parameter grows less certain by its own process noise.
        let floor = ProcessNoiseFloor::kitchen_default();
        let ua = EquipmentParameterKind::WalkInUaWPerK;
        assert!((floor.std_after(ua, 0.3, 0.0) - 0.3).abs() < 1.0e-12);
        assert!((floor.std_after(ua, 0.3, 700.0) - (0.09_f64 + 7.0).sqrt()).abs() < 1.0e-12);

        // Inverted calibration expiry must refuse.
        let mut bad_ts = cfg.clone();
        bad_ts.calibration_expiry_utc = Some("2026-10-01T00:00:00Z".to_string());
        assert!(matches!(
            run_nightly_kitchen_assimilation(&bad_ts, &obs, cx),
            Err(AssimilationError::InvalidTimestamp(_))
        ));
    });

    // Cancelled Cx gate must refuse cleanly.
    let gate = CancelGate::new_clock_free();
    gate.request();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 7202,
                kernel_id: 72,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        assert!(matches!(
            run_nightly_kitchen_assimilation(&cfg, &obs, &cx),
            Err(AssimilationError::Cancelled)
        ));
    });
}
