//! Comprehensive KM7.1 verification battery:
//! - Rectilinear piecewise-multilinear lookup (`d <= 5`) & Q32.32 polynomial (`d > 5`)
//!   pure-`i128` speed (`1,000` queries `< 50 ms`, zero overflow/panics),
//! - Canonical JSON (`fldt.physics.surrogate_pack.v1`) & fixed little-endian
//!   binary (`FSSURPK\0`) exact roundtrip + bit-identical BLAKE3 digest +
//!   tamper / duplicate-key / float-literal / depth / expiry refusals,
//! - Law V-L16 OEM brand denylist & `^(NSF|ARCH)-[A-Z0-9-]+$` archetype regex,
//! - Wave-1 Walk-In 25-pan Stage-1 BTU Wall excursion detection vs FLDT linear
//!   stub + pure-integer T-1/T-0 prep-spread & 2"-pan mitigation (`< 41 F` +
//!   FDA 2-stage cooling compliant),
//! - Empirical 90%/95% joint conformal coverage on Walk-In, insulated carrier,
//!   and immersion-circulator datasets + planted-negative `n < 9/19` & out-of-hull
//!   fail-closed `Escalate`.

use std::time::Instant;

use fs_surrogate::quantized::{
    AxisSpec, FldtSurrogatePackHeader, FldtSurrogatePackV1, FldtUnit, IntegerBoxDomain,
    IntegerHalfSpace, LAW_V_L16_OEM_DENYLIST, QuantizedDecision, QuantizedError,
    QuantizedEvaluator, RectilinearLookupEvaluator, SURROGATE_PACK_BINARY_MAGIC,
    SURROGATE_PACK_COLOR, SURROGATE_PACK_HACCP_DISCLAIMER, SURROGATE_PACK_SCHEMA_ID,
    SURROGATE_PACK_SCHEMA_VERSION, generate_calibration_iid, generate_training_doe_qmc,
    validate_archetype_id,
};
use fs_surrogate::walkin_spread::{
    FDA_BOX_AIR_MAX_DECIDEGF, FDA_STAGE1_MAX_MIN, FDA_STAGE2_MAX_MIN, StageTime,
    WALKIN_STAGE1_ARCHETYPE_ID, WalkInKitchen, WalkInRoom, assess_walkin_wave,
    compile_walkin_stage1_pack, optimize_walkin_cooling_spread, walkin_stage1_physics,
    walkin_stage1_physics_oracle, walkin_validity_domain,
};

const WINDOW_UTC: &str = "2026-11-23T00:00:00Z";
const EXPIRY_UTC: &str = "2026-12-23T00:00:00Z";
const MERKLE_ROOT_SAMPLE: [u8; 32] = [0x5A; 32];

#[test]
fn rectilinear_d5_and_q32_d6_thousand_queries_under_50ms_zero_overflow() {
    // 1. d = 5 rectilinear lookup table (Walk-In Stage-1 BTU Wall pack).
    let walkin_pack = compile_walkin_stage1_pack(
        MERKLE_ROOT_SAMPLE,
        WINDOW_UTC,
        EXPIRY_UTC,
        100,
        100_000,
        777,
    )
    .unwrap();
    assert!(matches!(
        walkin_pack.evaluator,
        QuantizedEvaluator::Rectilinear(_)
    ));
    let walkin_queries =
        generate_calibration_iid(&walkin_pack.domain, 1_000, 0x1234_5678, 9).unwrap();

    let t0 = Instant::now();
    let mut checksum: i128 = 0;
    for q in &walkin_queries {
        let y = walkin_pack
            .evaluator
            .evaluate_i64(&walkin_pack.domain, q)
            .unwrap();
        assert_eq!(y.len(), 4);
        checksum = checksum.wrapping_add(i128::from(y[0]));
    }
    let elapsed_rect = t0.elapsed();
    assert!(checksum > 0);
    assert!(
        elapsed_rect.as_millis() < 50,
        "1,000 pure-i128 5D rectilinear queries took {} ms (budget < 50 ms)",
        elapsed_rect.as_millis()
    );

    // Exact vertex reproduction check: rectilinear evaluator reproduces grid knots bit-identically.
    let knot_pt = [12, 20, 1_400, 10, 12_000];
    let exact_knot = walkin_stage1_physics_oracle(&knot_pt).unwrap();
    let eval_knot = walkin_pack
        .evaluator
        .evaluate_i64(&walkin_pack.domain, &knot_pt)
        .unwrap();
    assert_eq!(eval_knot, exact_knot);

    // 2. d = 6 (> 5) normalized Q32.32 quadratic polynomial pack compiled from QMC DOE + i.i.d. cal.
    let domain_6d = IntegerBoxDomain::new(
        vec![0, 500_000, 1_000, 100, 0, 10_000],
        vec![10_000_000, 5_000_000, 100_000, 10_000, 10_000, 500_000],
        vec![],
    )
    .unwrap();
    let oracle_6d = |x: &[i64]| -> Result<Vec<i64>, QuantizedError> {
        let u: Vec<f64> = (0..6)
            .map(|j| {
                let lo = domain_6d.min()[j] as f64;
                let hi = domain_6d.max()[j] as f64;
                (2.0 * (x[j] as f64) - (lo + hi)) / (hi - lo)
            })
            .collect();
        let y0 = 1_450.0 + 180.0 * u[0] - 90.0 * u[1] + 65.0 * u[2] + 40.0 * u[3] - 25.0 * u[4]
            + 55.0 * u[5]
            + 30.0 * u[0] * u[1]
            - 20.0 * u[2] * u[2]
            + 12.0 * u[0] * u[3] * u[5];
        let y1 = 850_000.0 - 120_000.0 * u[0] + 75_000.0 * u[1] + 45_000.0 * u[2] - 30_000.0 * u[4]
            + 20_000.0 * u[1] * u[5];
        Ok(vec![
            y0.round_ties_even() as i64,
            y1.round_ties_even() as i64,
        ])
    };
    let train_x = generate_training_doe_qmc(&domain_6d, 180, 101).unwrap();
    let cal_x = generate_calibration_iid(&domain_6d, 120, 101, 2).unwrap();
    let inputs_6d = vec![
        AxisSpec {
            name: "batch_mass_mg".into(),
            unit: FldtUnit::Mg,
        },
        AxisSpec {
            name: "dwell_ms".into(),
            unit: FldtUnit::Ms,
        },
        AxisSpec {
            name: "heater_w".into(),
            unit: FldtUnit::W,
        },
        AxisSpec {
            name: "humidity_bps".into(),
            unit: FldtUnit::Bps,
        },
        AxisSpec {
            name: "salinity_ppm".into(),
            unit: FldtUnit::Ppm,
        },
        AxisSpec {
            name: "load_btu_hr".into(),
            unit: FldtUnit::BtuPerHr,
        },
    ];
    let outputs_6d = vec![
        AxisSpec {
            name: "core_temp_decidegf".into(),
            unit: FldtUnit::DecidegF,
        },
        AxisSpec {
            name: "cook_yield_ppm".into(),
            unit: FldtUnit::Ppm,
        },
    ];

    let poly_pack = FldtSurrogatePackV1::compile_q32_polynomial(
        "ARCH-COMBI-THERMAL-6D-V1",
        MERKLE_ROOT_SAMPLE,
        WINDOW_UTC,
        EXPIRY_UTC,
        true,
        inputs_6d,
        outputs_6d,
        domain_6d.clone(),
        true,
        1.0e-4,
        &[10, 5_000],
        100_000,
        &train_x,
        &cal_x,
        oracle_6d,
    )
    .unwrap();
    assert!(matches!(
        poly_pack.evaluator,
        QuantizedEvaluator::Q32Polynomial(_)
    ));

    let queries_6d = generate_calibration_iid(&domain_6d, 1_000, 0x9999, 3).unwrap();
    let t1 = Instant::now();
    let mut sum6: i128 = 0;
    for q in &queries_6d {
        let y = poly_pack.evaluator.evaluate_i64(&domain_6d, q).unwrap();
        assert_eq!(y.len(), 2);
        sum6 = sum6.wrapping_add(i128::from(y[0]));
    }
    let elapsed_poly = t1.elapsed();
    assert!(sum6 > 0);
    assert!(
        elapsed_poly.as_millis() < 50,
        "1,000 pure-i128 6D Q32.32 queries took {} ms (budget < 50 ms)",
        elapsed_poly.as_millis()
    );
}

#[test]
fn canonical_json_and_binary_fssurpk_exact_roundtrip_bit_identical_digest_and_tamper_refusal() {
    // Test BOTH evaluator variants (Rectilinear d<=5 AND Q32Polynomial d>5 with half-space hull).
    let rect_pack = compile_walkin_stage1_pack(
        MERKLE_ROOT_SAMPLE,
        WINDOW_UTC,
        EXPIRY_UTC,
        40,
        100_000,
        2026,
    )
    .unwrap();

    let domain_hull = IntegerBoxDomain::new(
        vec![0, 0],
        vec![1_000, 1_000],
        vec![IntegerHalfSpace {
            coeffs: vec![1, 1],
            rhs: 1_200,
        }],
    )
    .unwrap();
    let train_2d = generate_training_doe_qmc(&domain_hull, 48, 55).unwrap();
    let cal_2d = generate_calibration_iid(&domain_hull, 30, 55, 1).unwrap();
    let poly_pack = FldtSurrogatePackV1::compile_q32_polynomial(
        "NSF-HOLDING-CABINET-V1",
        [0xA7; 32],
        WINDOW_UTC,
        EXPIRY_UTC,
        true,
        vec![
            AxisSpec {
                name: "hold_time_ms".into(),
                unit: FldtUnit::Ms,
            },
            AxisSpec {
                name: "door_open_count".into(),
                unit: FldtUnit::Count,
            },
        ],
        vec![AxisSpec {
            name: "food_temp_decidegf".into(),
            unit: FldtUnit::DecidegF,
        }],
        domain_hull,
        true,
        1.0e-5,
        &[10],
        100_000,
        &train_2d,
        &cal_2d,
        |x| Ok(vec![1_650 - x[0] / 5 - x[1] / 10]),
    )
    .unwrap();

    for pack in [&rect_pack, &poly_pack] {
        assert_eq!(pack.header.schema_id, SURROGATE_PACK_SCHEMA_ID);
        assert_eq!(pack.header.schema_version, SURROGATE_PACK_SCHEMA_VERSION);
        assert_eq!(pack.header.color, SURROGATE_PACK_COLOR);
        assert_eq!(
            pack.header.haccp_disclaimer,
            SURROGATE_PACK_HACCP_DISCLAIMER
        );
        assert!(pack.verify_integrity());

        // 1. Canonical JSON roundtrip (exact structural equality + byte-identical re-emit).
        let json1 = pack.to_canonical_json().unwrap();
        let from_json = FldtSurrogatePackV1::from_canonical_json(&json1).unwrap();
        assert_eq!(&from_json, pack);
        assert_eq!(from_json.digest, pack.digest);
        let json2 = from_json.to_canonical_json().unwrap();
        assert_eq!(json1, json2, "canonical JSON must be byte-deterministic");

        // 2. Binary FSSURPK\0 roundtrip + BIT-IDENTICAL BLAKE3 digest vs JSON!
        let bin1 = pack.to_binary().unwrap();
        assert_eq!(&bin1[..8], &SURROGATE_PACK_BINARY_MAGIC);
        let from_bin = FldtSurrogatePackV1::from_binary(&bin1).unwrap();
        assert_eq!(&from_bin, pack);
        assert_eq!(
            from_bin.digest, from_json.digest,
            "JSON and FSSURPK binary roundtrips must preserve bit-identical BLAKE3 digest"
        );
        assert_eq!(from_bin.to_binary().unwrap(), bin1);

        // 3. Single-bit tamper in binary body -> DigestMismatch!
        let mut tampered_bin = bin1.clone();
        tampered_bin[16] ^= 0x01;
        assert_eq!(
            FldtSurrogatePackV1::from_binary(&tampered_bin),
            Err(QuantizedError::DigestMismatch)
        );

        // 4. Single-bit tamper in binary trailing digest -> DigestMismatch!
        let mut tampered_tail = bin1.clone();
        let last = tampered_tail.len() - 1;
        tampered_tail[last] ^= 0x80;
        assert_eq!(
            FldtSurrogatePackV1::from_binary(&tampered_tail),
            Err(QuantizedError::DigestMismatch)
        );

        // 5. Trailing garbage byte on binary -> DigestMismatch / CodecError!
        let mut extra_bin = bin1;
        extra_bin.push(0x00);
        assert!(FldtSurrogatePackV1::from_binary(&extra_bin).is_err());

        // 6. Tamper inside JSON payload -> DigestMismatch!
        let tampered_json = json1.replacen(
            &format!("\"alpha_ppm\":{}", pack.header.alpha_ppm),
            &format!("\"alpha_ppm\":{}", pack.header.alpha_ppm + 1),
            1,
        );
        // Header alpha_ppm mismatch with band or digest mismatch must fail closed!
        assert!(FldtSurrogatePackV1::from_canonical_json(&tampered_json).is_err());

        // 7. Tamper digest string directly -> DigestMismatch!
        let mut flipped = pack.digest.0;
        flipped[0] ^= 0xFF;
        let bad_hex = fs_blake3::ContentHash(flipped).to_hex();
        let tampered_digest_json = json1.replacen(&pack.digest.to_hex(), &bad_hex, 1);
        assert_eq!(
            FldtSurrogatePackV1::from_canonical_json(&tampered_digest_json),
            Err(QuantizedError::DigestMismatch)
        );
    }

    // 8. Parser hardening: duplicate key, float literal, bad magic, expired UTC query!
    let dup_json = "{\"alpha_ppm\":100000,\"alpha_ppm\":100000}";
    assert!(matches!(
        FldtSurrogatePackV1::from_canonical_json(dup_json),
        Err(QuantizedError::CodecError(_))
    ));
    let float_json = "{\"alpha_ppm\":100000.5}";
    assert!(matches!(
        FldtSurrogatePackV1::from_canonical_json(float_json),
        Err(QuantizedError::CodecError(_))
    ));
    let deep_json = format!("{}{}", "[".repeat(70), "]".repeat(70));
    assert!(matches!(
        FldtSurrogatePackV1::from_canonical_json(&deep_json),
        Err(QuantizedError::CodecError(_))
    ));

    // Expired query fails closed -> Escalate!
    let valid_query = [8, 20, 1_400, 6, 12_000];
    let generous = [100, 100, 100, 5_000];
    assert!(matches!(
        rect_pack
            .query_at_utc(&valid_query, &generous, Some("2026-12-01T12:00:00Z"))
            .unwrap(),
        QuantizedDecision::UseSurrogate { .. }
    ));
    assert!(matches!(
        rect_pack
            .query_at_utc(&valid_query, &generous, Some("2026-12-24T00:00:00Z"))
            .unwrap(),
        QuantizedDecision::Escalate { .. }
    ));

    // Out-of-hull query on half-space domain (`700 + 600 = 1300 > 1200`) -> Escalate!
    assert!(matches!(
        poly_pack.query(&[500, 500], &[100]).unwrap(),
        QuantizedDecision::UseSurrogate { .. }
    ));
    assert!(matches!(
        poly_pack.query(&[700, 600], &[100]).unwrap(),
        QuantizedDecision::Escalate { .. }
    ));
}

#[test]
fn law_v_l16_oem_denylist_and_archetype_regex_enforced_in_json_and_binary() {
    // Valid generic archetypes pass.
    for good in [
        "NSF-WALKIN-COOLER-1",
        "ARCH-COMBI-STEAM-6PAN",
        "ARCH-PASSIVE-CARRIER-V1",
        "NSF-FRYER-OPEN-40LB",
    ] {
        validate_archetype_id(good).unwrap();
    }

    // Invalid regex shapes refused.
    for bad_regex in [
        "",
        "WALKIN-COOLER-1",
        "ARCH-",
        "NSF-",
        "arch-lowercase",
        "ARCH-BAD_UNDERSCORE",
        "ARCH-SPACE 1",
        "OEM-OVEN-1",
    ] {
        assert!(
            matches!(
                validate_archetype_id(bad_regex),
                Err(QuantizedError::InvalidArchetypeId(_))
            ),
            "expected InvalidArchetypeId for `{bad_regex}`"
        );
    }

    // Brand names inside otherwise valid ARCH-/NSF- IDs are allowed (Law V-L16
    // lifted by the owner, 2026-11-28); the id grammar above still applies.
    for branded in [
        "ARCH-RATIONAL-COMBI-1",
        "NSF-CAMBRO-CARRIER-1",
        "ARCH-ALTO-SHAAM-HOLD",
        "NSF-BLODGETT-OVEN-1",
        "ARCH-POLYSCIENCE-SV1",
        "ARCH-TURBOCHEF-RAPID",
        "NSF-HOBART-SLICER",
        "ARCH-KOLPAK-WALKIN",
        "NSF-HATCO-LAMP-1",
    ] {
        assert!(
            validate_archetype_id(branded).is_ok(),
            "`{branded}` must be allowed"
        );
    }

    // A brand name in an axis name is allowed too.
    let branded_header = FldtSurrogatePackHeader::new(
        "ARCH-OVEN-V1",
        MERKLE_ROOT_SAMPLE,
        WINDOW_UTC,
        EXPIRY_UTC,
        20,
        100_000,
        false,
        vec![AxisSpec {
            name: "blodgett_cavity_temp".into(),
            unit: FldtUnit::DecidegF,
        }],
        vec![AxisSpec {
            name: "core_temp_decidegf".into(),
            unit: FldtUnit::DecidegF,
        }],
    );
    assert!(branded_header.is_ok(), "{branded_header:?}");

    // Scan FULL serialized JSON and binary output of the Wave-1 Walk-In pack
    // against every single token in LAW_V_L16_OEM_DENYLIST: zero leaks permitted!
    let walkin_pack =
        compile_walkin_stage1_pack(MERKLE_ROOT_SAMPLE, WINDOW_UTC, EXPIRY_UTC, 40, 100_000, 42)
            .unwrap();
    let json = walkin_pack.to_canonical_json().unwrap();
    let json_scrubbed = json.replace(SURROGATE_PACK_HACCP_DISCLAIMER, "__HACCP_DISCLAIMER__");
    let json_lower = json_scrubbed.to_ascii_lowercase();
    let bin = walkin_pack.to_binary().unwrap();
    let bin_lossy_scrubbed = String::from_utf8_lossy(&bin)
        .replace(SURROGATE_PACK_HACCP_DISCLAIMER, "__HACCP_DISCLAIMER__");
    let bin_lossy_lower = bin_lossy_scrubbed.to_ascii_lowercase();
    for &brand in LAW_V_L16_OEM_DENYLIST {
        assert!(
            !json_lower.contains(brand),
            "Law V-L16 leak: JSON pack contained OEM token `{brand}`"
        );
        assert!(
            !bin_lossy_lower.contains(brand),
            "Law V-L16 leak: FSSURPK binary contained OEM token `{brand}`"
        );
    }
}

// The denominator includes every draw. A missing answer makes no interval
// claim. A finite answer against censored truth always counts as a miss.
fn covers_reported(pred: &[i64], truth: &[i64], widths: &[i64]) -> bool {
    (0..4).all(|i| {
        let stage = i == 1 || i == 2;
        (stage && pred[i] < 0)
            || ((!stage || truth[i] >= 0) && pred[i].abs_diff(truth[i]) <= widths[i] as u64)
    })
}

#[test]
fn walkin_25_pan_stage1_btu_wall_and_single_portion_screen() {
    let domain = walkin_validity_domain().unwrap();
    let held_out_x = generate_calibration_iid(&domain, 400, 0x7777_8888, 5).unwrap();
    let held_out_y: Vec<Vec<i64>> = held_out_x
        .iter()
        .map(|x| walkin_stage1_physics_oracle(x).unwrap())
        .collect();

    // Check BOTH 90% (alpha_ppm = 100_000) and 95% (alpha_ppm = 50_000) safety packs!
    for (alpha_ppm, min_empirical) in [(100_000_u32, 0.87_f64), (50_000_u32, 0.92_f64)] {
        let pack = compile_walkin_stage1_pack(
            MERKLE_ROOT_SAMPLE,
            WINDOW_UTC,
            EXPIRY_UTC,
            200,
            alpha_ppm,
            42,
        )
        .unwrap();
        assert_eq!(pack.header.archetype_id, WALKIN_STAGE1_ARCHETYPE_ID);
        assert!(!pack.band.is_unbounded());

        // Empirical joint coverage on 400 unseen i.i.d. points must meet nominal (1 - alpha).
        let hits = held_out_x
            .iter()
            .zip(&held_out_y)
            .filter(|(x, truth)| {
                let pred = pack.evaluator.evaluate_i64(&pack.domain, x).unwrap();
                covers_reported(&pred, truth, &pack.band.half_widths)
            })
            .count();
        let emp = (hits as f64) / (held_out_x.len() as f64);
        assert!(
            emp >= min_empirical,
            "Walk-In alpha_ppm={alpha_ppm}: held-out joint coverage {emp:.3} < {min_empirical:.3} (hw={:?})",
            pack.band.half_widths
        );

        // 25-pan 4" hot load @ 140 F entering a 12,000 Btu/hr walk-in (8 min/hr door traffic):
        //   1) FLDT linear 6-hour stub FALSELY reports SAFE (~11,295 <= 12,000 Btu/hr)!
        //   2) Compiled physics surrogate CATCHES the Stage-1 BTU Wall (> 41 F air excursion + Stage-1 > 120 m)!
        //   3) A smaller isolated load can pass the screen at the same entry and traffic.
        let report = optimize_walkin_cooling_spread(
            &pack,
            25,
            1_400,
            8,
            12_000,
            Some("2026-11-24T06:30:00Z"),
        )
        .unwrap();

        assert!(
            report.naive_fldt_stub.reported_safe,
            "FLDT flat 6-hour stub should falsely report 25-pan 140F load safe (avg={} Btu/hr)",
            report.naive_fldt_stub.avg_6hr_load_btu_hr
        );
        assert!(
            !report.naive_surrogate.within_screen(),
            "compiled physics surrogate MUST flag 25-pan Stage-1 BTU Wall violation"
        );
        assert!(
            report.naive_surrogate.peak_air_decidegf > FDA_BOX_AIR_MAX_DECIDEGF,
            "naive 25-pan peak box air {} DecidegF must exceed 410 DecidegF (41 F)",
            report.naive_surrogate.peak_air_decidegf
        );
        assert!(
            report.naive_surrogate.stages[0].minutes().unwrap() > FDA_STAGE1_MAX_MIN,
            "{:?}",
            report.naive_surrogate
        );
        assert_eq!(report.naive_surrogate.stages[1].minutes(), None);
        let portion = report.candidate.expect("one conditional load");
        assert!(portion.portions > 1);
        let wave = portion.wave;
        assert_eq!(&wave.query[1..], &[20, 1_400, 8, 12_000]);
        assert_eq!(
            wave.query[0],
            (50 + portion.portions - 1) / portion.portions
        );
        assert!(wave.within_screen());
        assert!(wave.peak_upper_decidegf() <= FDA_BOX_AIR_MAX_DECIDEGF);
        assert!(wave.stages[0].minutes().unwrap() + wave.half_widths[1] <= FDA_STAGE1_MAX_MIN);
        assert!(wave.stages[1].minutes().unwrap() + wave.half_widths[2] <= FDA_STAGE2_MAX_MIN);
    }

    // Planted negatives:
    //   1) n_calibration = 8 at 90% -> unbounded -> Escalate!
    let under_90 =
        compile_walkin_stage1_pack(MERKLE_ROOT_SAMPLE, WINDOW_UTC, EXPIRY_UTC, 8, 100_000, 42)
            .unwrap();
    assert!(under_90.band.is_unbounded());
    assert!(matches!(
        under_90
            .query(&[8, 20, 1_200, 6, 12_000], &[i64::MAX; 4])
            .unwrap(),
        QuantizedDecision::Escalate { .. }
    ));

    //   2) n_calibration = 18 at 95% -> unbounded -> Escalate!
    let under_95 =
        compile_walkin_stage1_pack(MERKLE_ROOT_SAMPLE, WINDOW_UTC, EXPIRY_UTC, 18, 50_000, 42)
            .unwrap();
    assert!(under_95.band.is_unbounded());
    assert!(matches!(
        under_95
            .query(&[8, 20, 1_200, 6, 12_000], &[i64::MAX; 4])
            .unwrap(),
        QuantizedDecision::Escalate { .. }
    ));

    //   3) Out-of-box query (35 pans > 30 max) -> Escalate!
    let valid_pack =
        compile_walkin_stage1_pack(MERKLE_ROOT_SAMPLE, WINDOW_UTC, EXPIRY_UTC, 30, 100_000, 42)
            .unwrap();
    assert!(matches!(
        valid_pack
            .query(&[35, 20, 1_200, 6, 12_000], &[500; 4])
            .unwrap(),
        QuantizedDecision::Escalate { .. }
    ));
}

#[test]
fn walkin_missing_crossings_survive_both_wires_and_only_active_corners_count() {
    let pack =
        compile_walkin_stage1_pack(MERKLE_ROOT_SAMPLE, WINDOW_UTC, EXPIRY_UTC, 150, 50_000, 42)
            .unwrap();
    let incomplete = [18, 40, 1_650, 18, 9_000];
    assert!(optimize_walkin_cooling_spread(&pack, 18, i64::MIN, 18, 9_000, None).is_err());
    // Direct 15-second integration has crossed 135 F but never 70 F.
    assert_eq!(
        walkin_stage1_physics_oracle(&incomplete).unwrap(),
        [780, -2, -1, 18479]
    );
    let adjacent = [12, 40, 1_650, 18, 9_000];
    let truth = walkin_stage1_physics_oracle(&adjacent).unwrap();
    assert!(truth[1] > 0 && truth[2] == -2);
    let entry = |f| walkin_stage1_physics_oracle(&[6, 20, f, 10, 12_000]).unwrap();
    assert!(entry(1350)[1] > 0);
    assert_eq!(entry(1349)[1], StageTime::Unresolved.encode());
    assert!(entry(700)[2] > 0);
    assert_eq!(&entry(410)[1..3], &[-3, -3]);
    for reopened in [
        FldtSurrogatePackV1::from_binary(&pack.to_binary().unwrap()).unwrap(),
        FldtSurrogatePackV1::from_canonical_json(&pack.to_canonical_json().unwrap()).unwrap(),
    ] {
        let wave = |q| assess_walkin_wave(&reopened, q, Some(WINDOW_UTC)).unwrap();
        let ordinary = wave([12, 20, 1_400, 10, 12_000]);
        assert!(ordinary.stages.iter().all(|s| s.minutes().is_some()));
        let missed = wave(incomplete);
        assert_eq!(
            missed.stages,
            [StageTime::Unfinished, StageTime::NotStarted]
        );
        assert_eq!(missed.peak_load_btu_hr, 18_479);
        assert!(!missed.within_screen());
        assert!(
            matches!(reopened.query(&incomplete, &[i64::MAX; 4]).unwrap(),
            QuantizedDecision::Escalate { reason } if reason.contains("not-started"))
        );
        assert_eq!(
            wave(adjacent).stages,
            [StageTime::Elapsed(truth[1]), StageTime::Unfinished]
        );
        assert_eq!(
            wave([13, 40, 1_650, 18, 9_000]).stages,
            [StageTime::Unresolved; 2]
        );
        assert!(
            assess_walkin_wave(&reopened, ordinary.query, Some("2026-12-24T00:00:00Z")).is_err()
        );
        let prior_unknown =
            optimize_walkin_cooling_spread(&reopened, 6, 1_300, 10, 12_000, None).unwrap();
        assert!(prior_unknown.candidate.is_none(), "missing pre-entry time");
        let prior = wave([6, 20, 1_150, 10, 12_000]);
        assert_eq!(prior.stages[0], StageTime::Unresolved);
        assert_eq!(prior.stages[1].minutes(), Some(entry(1150)[2]));
    }
    // Extending a date in memory cannot make an expired calibration usable.
    let mut stale = pack.clone();
    stale.header.calibration_expiry_utc = "2027-12-23T00:00:00Z".into();
    let later = Some("2026-12-24T00:00:00Z");
    assert!(matches!(
        assess_walkin_wave(&stale, [12, 20, 1_400, 10, 12_000], later),
        Err(QuantizedError::DigestMismatch)
    ));
    assert!(matches!(
        optimize_walkin_cooling_spread(&stale, 12, 1_400, 10, 12_000, later),
        Err(QuantizedError::DigestMismatch)
    ));
    // Entry is read by position and times are in whole minutes.
    let reseal = |header| {
        FldtSurrogatePackV1::seal(
            header,
            pack.domain.clone(),
            pack.evaluator.clone(),
            pack.band.clone(),
        )
    };
    let mut swapped = pack.header.clone();
    swapped.inputs.swap(2, 3);
    assert!(matches!(
        reseal(swapped),
        Err(QuantizedError::InvalidHeader(_))
    ));
    let mut wrong = pack.header.clone();
    wrong.outputs[1].unit = FldtUnit::Ms;
    assert!(matches!(
        reseal(wrong),
        Err(QuantizedError::InvalidHeader(_))
    ));
    // Old encodings used the horizon as a crossing and subtracted it
    // twice. Even a valid digest must not turn that zero into elapsed time.
    let mut header = pack.header;
    header.outputs[1].name = "stage1_135_to_70_min".into();
    header.outputs[2].name = "stage2_70_to_41_min".into();
    let QuantizedEvaluator::Rectilinear(grid) = pack.evaluator else {
        unreachable!()
    };
    let mut values = grid.values().to_vec();
    for row in values.chunks_exact_mut(4) {
        if row[1] < 0 {
            row[1] = 417;
            row[2] = 0;
        }
    }
    let grid = RectilinearLookupEvaluator::new(grid.axes().to_vec(), 4, values).unwrap();
    let old = FldtSurrogatePackV1::seal(
        header,
        pack.domain,
        QuantizedEvaluator::Rectilinear(grid),
        pack.band,
    )
    .unwrap();
    assert!(matches!(
        old.query(&incomplete, &[i64::MAX; 4]).unwrap(),
        QuantizedDecision::Escalate { .. }
    ));
    assert_eq!(
        assess_walkin_wave(&old, incomplete, None).unwrap().stages,
        [StageTime::Unresolved; 2]
    );
    // Same table bytes, but an unsealed grid would mix the old zeros into
    // neighboring times. Replacing the evaluator must invalidate the pack.
    let mut unbound = old;
    let QuantizedEvaluator::Rectilinear(grid) = &unbound.evaluator else {
        unreachable!()
    };
    let raw =
        RectilinearLookupEvaluator::new(grid.axes().to_vec(), 4, grid.values().to_vec()).unwrap();
    unbound.evaluator = QuantizedEvaluator::Rectilinear(raw);
    assert!(!unbound.verify_integrity());
    assert!(matches!(
        unbound
            .query_preverified_at_utc(&incomplete, &[i64::MAX; 4], None)
            .unwrap(),
        QuantizedDecision::Escalate { .. }
    ));
}

/// 25 pans at 140 F, 8 min/h of open door, 12,000 Btu/h rated, nothing measured.
fn lunch_kitchen() -> WalkInKitchen {
    WalkInKitchen {
        pans_4in: 25,
        entry_decidegf: 1_400,
        door_open_min_per_hr: 8,
        evap_capacity_btu_hr: 12_000,
        room: WalkInRoom::REFERENCE,
        room_std: WalkInRoom {
            envelope_ua_w_per_k: 0.0,
            door_discharge_coefficient: 0.0,
            evaporator_capacity_fraction: 0.0,
        },
    }
}

fn pack_of(kitchen: &WalkInKitchen) -> FldtSurrogatePackV1 {
    kitchen
        .compile_pack(
            WALKIN_STAGE1_ARCHETYPE_ID,
            MERKLE_ROOT_SAMPLE,
            WINDOW_UTC,
            EXPIRY_UTC,
            false,
            200,
            100_000,
            42,
        )
        .expect("pack")
}

#[test]
fn the_error_bars_belong_to_the_kitchen_the_pack_is_compiled_for() {
    let lunch = lunch_kitchen();
    let bars = |k: &WalkInKitchen| pack_of(k).band.half_widths;
    let few_pans = WalkInKitchen {
        pans_4in: 6,
        ..lunch.clone()
    };
    let hot = WalkInKitchen {
        entry_decidegf: 1_650,
        ..lunch.clone()
    };
    println!(
        "bars {:?} {:?} {:?}",
        bars(&lunch),
        bars(&few_pans),
        bars(&hot)
    );
    assert_ne!(bars(&lunch), bars(&few_pans));
    assert_ne!(bars(&lunch), bars(&hot));

    // They hold: of 400 questions of its own, the kitchen's 90 % bars miss about one in ten, and
    // they are narrower than the bars of a pack for every kitchen.
    for kitchen in [&lunch, &few_pans, &hot] {
        let pack = pack_of(kitchen);
        let questions = generate_calibration_iid(&pack.domain, 400, 0x7777_8888, 5).unwrap();
        let held = questions
            .iter()
            .filter(|x| {
                let says = pack.evaluator.evaluate_i64(&pack.domain, x).unwrap();
                covers_reported(
                    &says,
                    &walkin_stage1_physics(x, &kitchen.room).unwrap(),
                    &pack.band.half_widths,
                )
            })
            .count();
        println!("held {held} of 400, bars {:?}", pack.band.half_widths);
        assert!(held >= 348, "{held} of 400");
    }
    let general =
        compile_walkin_stage1_pack(MERKLE_ROOT_SAMPLE, WINDOW_UTC, EXPIRY_UTC, 200, 100_000, 42)
            .unwrap();
    assert!(bars(&lunch)[0] < general.band.half_widths[0]);

    // A question another kitchen would ask is not answered.
    let bigger_unit = pack_of(&lunch).query(&[25, 40, 1_400, 8, 15_000], &[i64::MAX; 4]);
    assert!(matches!(
        bigger_unit.unwrap(),
        QuantizedDecision::Escalate { .. }
    ));
}

#[test]
fn a_measured_room_changes_the_answer_once_and_a_poor_measurement_widens_the_bars() {
    let lunch = lunch_kitchen();
    let load = [25, 40, 1_400, 8, 12_000];
    let reference = walkin_stage1_physics(&load, &WalkInRoom::REFERENCE).unwrap();
    assert_eq!(reference, walkin_stage1_physics_oracle(&load).unwrap());

    // 20 % of the capacity gone is a unit rated 20 % smaller, not one smaller still.
    let tired = WalkInRoom {
        evaporator_capacity_fraction: 0.8,
        ..WalkInRoom::REFERENCE
    };
    let mut smaller_unit = load;
    smaller_unit[4] = 9_600;
    assert_eq!(
        walkin_stage1_physics(&load, &tired).unwrap(),
        walkin_stage1_physics_oracle(&smaller_unit).unwrap()
    );

    // An envelope that leaks 10 W/K more adds 10 W for each kelvin between kitchen and room: 41 F
    // apart when the load comes in, 777 Btu/h.
    let leaky = WalkInRoom {
        envelope_ua_w_per_k: 38.0,
        ..WalkInRoom::REFERENCE
    };
    let more = walkin_stage1_physics(&load, &leaky).unwrap();
    assert!(
        (more[3] - reference[3] - 777).abs() <= 1,
        "{more:?} {reference:?}"
    );
    assert!(more[0] > reference[0]);

    // A doorway that lets half as much air through is half the open time.
    let calm = WalkInRoom {
        door_discharge_coefficient: 0.663 / 2.0,
        ..WalkInRoom::REFERENCE
    };
    let mut half_open = load;
    half_open[3] = 4;
    assert_eq!(
        walkin_stage1_physics(&load, &calm).unwrap(),
        walkin_stage1_physics_oracle(&half_open).unwrap()
    );

    let sure = pack_of(&lunch).band.half_widths;
    let unsure = pack_of(&WalkInKitchen {
        room_std: WalkInRoom {
            evaporator_capacity_fraction: 0.1,
            ..lunch.room_std
        },
        ..lunch.clone()
    })
    .band
    .half_widths;
    println!("bars {sure:?}, with the capacity known to 10 % {unsure:?}");
    assert!(unsure[0] > 2 * sure[0]);

    let broken = WalkInKitchen {
        room: WalkInRoom {
            evaporator_capacity_fraction: 0.0,
            ..WalkInRoom::REFERENCE
        },
        ..lunch
    };
    assert!(broken.domain().is_err());
}

#[test]
fn passive_carrier_and_immersion_circulator_empirical_conformal_coverage_90_and_95() {
    // 1. Passive insulated pan carrier (d = 3 rectilinear, deconstructable_for_transit = true):
    //    Inputs: [hold_min (0..=240), stops (0..=6), ambient_decidegf (400..=1000)]
    //    Outputs: [final_food_decidegf, cavity_rh_bps]
    let carrier_domain =
        IntegerBoxDomain::new(vec![0, 0, 400], vec![240, 6, 1_000], vec![]).unwrap();
    let carrier_axes = vec![
        vec![0, 60, 120, 180, 240],
        vec![0, 2, 4, 6],
        vec![400, 700, 1_000],
    ];
    let carrier_oracle = |x: &[i64]| -> Result<Vec<i64>, QuantizedError> {
        let t_hr = (x[0] as f64) / 60.0;
        let stops = x[1] as f64;
        let t_amb = (x[2] as f64) / 10.0;
        // Exponential thermal decay with door-open heat dump per milk-run stop.
        let k_eff = 0.055 + 0.012 * stops;
        let t_final = t_amb + (175.0 - t_amb) * fs_surrogate::kitchen_opt::det_exp(-k_eff * t_hr)
            - 1.8 * stops;
        let rh_bps = (6_200.0 + 1_100.0 * t_hr - 320.0 * stops).clamp(3_000.0, 9_800.0);
        Ok(vec![
            (t_final * 10.0).round_ties_even() as i64,
            rh_bps.round_ties_even() as i64,
        ])
    };
    let carrier_cal_x = generate_calibration_iid(&carrier_domain, 150, 303, 1).unwrap();
    let carrier_test_x = generate_calibration_iid(&carrier_domain, 300, 303, 2).unwrap();

    let carrier_pack = FldtSurrogatePackV1::compile_rectilinear(
        "ARCH-PASSIVE-CARRIER-V1",
        MERKLE_ROOT_SAMPLE,
        WINDOW_UTC,
        EXPIRY_UTC,
        true,
        vec![
            AxisSpec {
                name: "hold_duration_min".into(),
                unit: FldtUnit::Count,
            },
            AxisSpec {
                name: "prior_door_open_stops".into(),
                unit: FldtUnit::Count,
            },
            AxisSpec {
                name: "ambient_temp_decidegf".into(),
                unit: FldtUnit::DecidegF,
            },
        ],
        vec![
            AxisSpec {
                name: "food_temp_decidegf".into(),
                unit: FldtUnit::DecidegF,
            },
            AxisSpec {
                name: "cavity_rh_bps".into(),
                unit: FldtUnit::Bps,
            },
        ],
        carrier_domain.clone(),
        carrier_axes,
        &[10, 100],
        50_000, // 95% joint
        &carrier_cal_x,
        carrier_oracle,
    )
    .unwrap();
    assert!(carrier_pack.header.deconstructable_for_transit);
    let hits = carrier_test_x
        .iter()
        .filter(|x| {
            let pred = carrier_pack
                .evaluator
                .evaluate_i64(&carrier_domain, x)
                .unwrap();
            let truth = carrier_oracle(x).unwrap();
            carrier_pack.band.covers_joint(&pred, &truth)
        })
        .count();
    let cov = (hits as f64) / (carrier_test_x.len() as f64);
    assert!(
        cov >= 0.92,
        "passive carrier 95% joint coverage {cov:.3} < 0.92"
    );

    // 2. Immersion circulator / sous-vide thermal pasteurization surrogate (d = 6 Q32.32):
    let sv_domain = IntegerBoxDomain::new(
        vec![1_300, 15, 250_000, 400, 600, 1_000],
        vec![1_600, 65, 2_000_000, 900, 2_500, 2_200],
        vec![],
    )
    .unwrap();
    let sv_oracle = |x: &[i64]| -> Result<Vec<i64>, QuantizedError> {
        let bath_f = (x[0] as f64) / 10.0;
        let thick_mm = x[1] as f64;
        let mass_kg = (x[2] as f64) / 1_000_000.0;
        let init_f = (x[3] as f64) / 10.0;
        let bath_w = x[5] as f64;
        // Come-up time scales quadratically with slab thickness + bath power load.
        let cut_min = 0.042 * thick_mm * thick_mm * ((bath_f - init_f) / 90.0).max(0.2)
            + 6.0 * mass_kg * (1_500.0 / bath_w);
        let yield_ppm = (940_000.0 - 2_800.0 * (bath_f - 130.0) - 450.0 * (thick_mm - 15.0))
            .clamp(700_000.0, 990_000.0);
        Ok(vec![
            (cut_min * 60_000.0).round_ties_even() as i64,
            yield_ppm.round_ties_even() as i64,
        ])
    };
    let sv_train_x = generate_training_doe_qmc(&sv_domain, 160, 404).unwrap();
    let sv_cal_x = generate_calibration_iid(&sv_domain, 150, 404, 1).unwrap();
    let sv_test_x = generate_calibration_iid(&sv_domain, 300, 404, 2).unwrap();
    let sv_pack = FldtSurrogatePackV1::compile_q32_polynomial(
        "ARCH-IMMERSION-CIRCULATOR-V1",
        MERKLE_ROOT_SAMPLE,
        WINDOW_UTC,
        EXPIRY_UTC,
        false,
        vec![
            AxisSpec {
                name: "bath_temp_decidegf".into(),
                unit: FldtUnit::DecidegF,
            },
            AxisSpec {
                name: "pouch_thickness_mm".into(),
                unit: FldtUnit::Count,
            },
            AxisSpec {
                name: "protein_mass_mg".into(),
                unit: FldtUnit::Mg,
            },
            AxisSpec {
                name: "initial_temp_decidegf".into(),
                unit: FldtUnit::DecidegF,
            },
            AxisSpec {
                name: "water_vol_ml".into(),
                unit: FldtUnit::Count,
            },
            AxisSpec {
                name: "heater_power_w".into(),
                unit: FldtUnit::W,
            },
        ],
        vec![
            AxisSpec {
                name: "come_up_time_ms".into(),
                unit: FldtUnit::Ms,
            },
            AxisSpec {
                name: "cook_yield_ppm".into(),
                unit: FldtUnit::Ppm,
            },
        ],
        sv_domain.clone(),
        true,
        1.0e-3,
        &[60_000, 2_000],
        100_000, // 90% joint
        &sv_train_x,
        &sv_cal_x,
        sv_oracle,
    )
    .unwrap();
    let sv_hits = sv_test_x
        .iter()
        .filter(|x| {
            let pred = sv_pack.evaluator.evaluate_i64(&sv_domain, x).unwrap();
            let truth = sv_oracle(x).unwrap();
            sv_pack.band.covers_joint(&pred, &truth)
        })
        .count();
    let sv_cov = (sv_hits as f64) / (sv_test_x.len() as f64);
    assert!(
        sv_cov >= 0.87,
        "immersion circulator 90% joint coverage {sv_cov:.3} < 0.87"
    );

    // Rectilinear evaluator directly rejects out-of-grid query cleanly.
    let rect = RectilinearLookupEvaluator::from_oracle(vec![vec![0, 10], vec![0, 10]], 1, |x| {
        Ok(vec![x[0] + 2 * x[1]])
    })
    .unwrap();
    assert_eq!(rect.evaluate_i64(&[5, 5]).unwrap(), vec![15]);
    assert!(matches!(
        rect.evaluate_i64(&[11, 5]),
        Err(QuantizedError::OutOfGridBounds { axis: 0, .. })
    ));
}
