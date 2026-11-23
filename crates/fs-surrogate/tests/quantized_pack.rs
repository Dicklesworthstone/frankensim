//! Verification battery for exact-integer Q32.32 normalized evaluation,
//! convex-hull validity domain, joint `L_inf`-normalized multi-output
//! split-conformal calibration, QMC training DOE vs i.i.d. calibration split,
//! and BLAKE3 pack integrity (`KM7.1` / Round-2 BUG 4.3 & Physics #9).

use fs_surrogate::quantized::{
    IntegerBoxDomain, IntegerHalfSpace, Q32_ONE, Q32PolynomialEvaluator, Q32TargetModel,
    QuantizedDecision, QuantizedError, QuantizedSurrogatePack,
    calibrate_joint_conformal_from_pairs, calibrate_joint_conformal_from_residuals,
    certify_or_escalate_quantized, f64_to_q32, generate_calibration_iid, generate_training_doe_qmc,
    normalize_box_coord_q32, q32_mul, round_half_to_even_shr,
};

#[test]
fn normalized_q32_evaluator_handles_large_fldt_integer_inputs_without_overflow() {
    // Representative FLDT integer box scales:
    //   x0: mass [mg] in [0, 5_000_000_000_000] (5e12 mg = 5 metric tons)
    //   x1: time [ms] in [0, 86_400_000_000]    (1e11 ms)
    //   x2: burner heat [Btu/h] in [10_000, 10_000_000_000] (1e10 Btu/h)
    // Naive unnormalized `x_i * x_j << 32` would compute ~5e23 * 4e9 > 2^110 and
    // overflow `i128` on quadratic terms or weight products!
    // Box-normalized `x_tilde in [-1, 1]` stays strictly in `[-2^32, +2^32]`.
    let domain = IntegerBoxDomain::new(
        vec![0, 0, 10_000],
        vec![5_000_000_000_000, 86_400_000_000, 10_000_000_000],
        vec![],
    )
    .unwrap();

    // Target 0: temperature in milli-Kelvin (mK), quadratic response on [-1, 1]^3.
    // Target 1: energy in Joules, affine + cross-term response.
    let t0_bias = 350_000.0;
    let t0_lin = [45_000.0, -12_500.0, 80_000.0];
    let t0_quad = [5_000.0, -3_200.0, 2_400.0, 1_800.0, -900.0, 4_100.0];

    let t1_bias = 1_200_000_000.0;
    let t1_lin = [250_000_000.0, 180_000_000.0, -75_000_000.0];
    let t1_quad = [
        15_000_000.0,
        8_000_000.0,
        -4_000_000.0,
        6_000_000.0,
        2_000_000.0,
        9_500_000.0,
    ];

    let eval = Q32PolynomialEvaluator::new(
        3,
        vec![
            Q32TargetModel {
                bias_q32: f64_to_q32(t0_bias).unwrap(),
                linear_q32: t0_lin.iter().map(|&v| f64_to_q32(v).unwrap()).collect(),
                quadratic_q32: t0_quad.iter().map(|&v| f64_to_q32(v).unwrap()).collect(),
            },
            Q32TargetModel {
                bias_q32: f64_to_q32(t1_bias).unwrap(),
                linear_q32: t1_lin.iter().map(|&v| f64_to_q32(v).unwrap()).collect(),
                quadratic_q32: t1_quad.iter().map(|&v| f64_to_q32(v).unwrap()).collect(),
            },
        ],
    )
    .unwrap();

    let test_points = [
        vec![0, 0, 10_000],
        vec![5_000_000_000_000, 86_400_000_000, 10_000_000_000],
        vec![2_500_000_000_000, 43_200_000_000, 5_000_005_000],
        vec![3_750_000_000_000, 12_345_678_901, 7_654_321_000],
    ];

    for x in &test_points {
        assert!(domain.in_validity_domain(x).unwrap());
        let xt = domain.normalize_q32(x).unwrap();
        for &c in &xt {
            assert!(
                (-Q32_ONE..=Q32_ONE).contains(&c),
                "normalized coordinate {c} escaped [-Q32_ONE, Q32_ONE]"
            );
        }
        let y_int = eval.evaluate_i64(&domain, x).unwrap();

        // Independent f64 reference evaluation.
        let xf: Vec<f64> = (0..3)
            .map(|j| {
                let lo = domain.min()[j] as f64;
                let hi = domain.max()[j] as f64;
                (2.0 * (x[j] as f64) - (lo + hi)) / (hi - lo)
            })
            .collect();
        let eval_ref = |bias: f64, lin: &[f64; 3], quad: &[f64; 6]| -> f64 {
            bias + lin[0] * xf[0]
                + lin[1] * xf[1]
                + lin[2] * xf[2]
                + quad[0] * xf[0] * xf[0]
                + quad[1] * xf[0] * xf[1]
                + quad[2] * xf[0] * xf[2]
                + quad[3] * xf[1] * xf[1]
                + quad[4] * xf[1] * xf[2]
                + quad[5] * xf[2] * xf[2]
        };
        let ref0 = eval_ref(t0_bias, &t0_lin, &t0_quad);
        let ref1 = eval_ref(t1_bias, &t1_lin, &t1_quad);
        assert!(
            (y_int[0] as f64 - ref0).abs() <= 1.0,
            "target 0 mismatch: q32={} vs f64={ref0}",
            y_int[0]
        );
        assert!(
            (y_int[1] as f64 - ref1).abs() <= 1.0,
            "target 1 mismatch: q32={} vs f64={ref1}",
            y_int[1]
        );
    }

    // Round-half-to-even sanity check on exact ties (positive and negative).
    assert_eq!(round_half_to_even_shr(1i128 << 31, 32), 0); // 0.5 -> 0 (even)
    assert_eq!(round_half_to_even_shr(3i128 << 31, 32), 2); // 1.5 -> 2 (even)
    assert_eq!(round_half_to_even_shr(-(1i128 << 31), 32), 0); // -0.5 -> 0 (even)
    assert_eq!(round_half_to_even_shr(-(3i128 << 31), 32), -2); // -1.5 -> -2 (even)
}

#[test]
fn joint_l_inf_conformal_achieves_simultaneous_multi_output_coverage() {
    // 4-output physical surrogate with wildly different scales:
    //   target 0: core temperature [mK]         scale = 1_000    (1 K)
    //   target 1: moisture mass [mg]            scale = 10_000   (10 g)
    //   target 2: crust browning index [ppm]    scale = 100      (0.01%)
    //   target 3: energy consumption [J]        scale = 50_000   (50 kJ)
    let domain = IntegerBoxDomain::new(
        vec![0, 0, 0, 0],
        vec![1_000_000, 1_000_000, 1_000_000, 1_000_000],
        vec![],
    )
    .unwrap();

    // Linear Q32 surrogate approximating a mildly nonlinear 4-output truth map
    // (residuals come from genuine unmodeled cubic/cross nonlinearities!).
    let evaluator = Q32PolynomialEvaluator::new(
        4,
        vec![
            Q32TargetModel {
                bias_q32: f64_to_q32(340_000.0).unwrap(),
                linear_q32: vec![
                    f64_to_q32(20_000.0).unwrap(),
                    f64_to_q32(15_000.0).unwrap(),
                    f64_to_q32(-5_000.0).unwrap(),
                    f64_to_q32(8_000.0).unwrap(),
                ],
                quadratic_q32: vec![],
            },
            Q32TargetModel {
                bias_q32: f64_to_q32(500_000.0).unwrap(),
                linear_q32: vec![
                    f64_to_q32(-80_000.0).unwrap(),
                    f64_to_q32(40_000.0).unwrap(),
                    f64_to_q32(10_000.0).unwrap(),
                    f64_to_q32(-20_000.0).unwrap(),
                ],
                quadratic_q32: vec![],
            },
            Q32TargetModel {
                bias_q32: f64_to_q32(5_000.0).unwrap(),
                linear_q32: vec![
                    f64_to_q32(1_200.0).unwrap(),
                    f64_to_q32(900.0).unwrap(),
                    f64_to_q32(300.0).unwrap(),
                    f64_to_q32(400.0).unwrap(),
                ],
                quadratic_q32: vec![],
            },
            Q32TargetModel {
                bias_q32: f64_to_q32(2_000_000.0).unwrap(),
                linear_q32: vec![
                    f64_to_q32(600_000.0).unwrap(),
                    f64_to_q32(300_000.0).unwrap(),
                    f64_to_q32(150_000.0).unwrap(),
                    f64_to_q32(200_000.0).unwrap(),
                ],
                quadratic_q32: vec![],
            },
        ],
    )
    .unwrap();

    // True nonlinear physics oracle (has cubic & cross perturbations absent from linear model).
    let truth_oracle = |x: &[i64]| -> Vec<i64> {
        let u: Vec<f64> = x.iter().map(|&v| (v as f64 / 500_000.0) - 1.0).collect();
        let y0 = 340_000.0 + 20_000.0 * u[0] + 15_000.0 * u[1] - 5_000.0 * u[2]
            + 8_000.0 * u[3]
            + 2_400.0 * u[0] * u[1] * u[1]
            - 1_100.0 * u[2] * u[3];
        let y1 = 500_000.0 - 80_000.0 * u[0] + 40_000.0 * u[1] + 10_000.0 * u[2] - 20_000.0 * u[3]
            + 18_000.0 * u[0] * u[0] * u[3];
        let y2 = 5_000.0
            + 1_200.0 * u[0]
            + 900.0 * u[1]
            + 300.0 * u[2]
            + 400.0 * u[3]
            + 260.0 * u[1] * u[2]
            + 120.0 * u[0] * u[0] * u[0];
        let y3 = 2_000_000.0
            + 600_000.0 * u[0]
            + 300_000.0 * u[1]
            + 150_000.0 * u[2]
            + 200_000.0 * u[3]
            + 95_000.0 * u[0] * u[2] * u[3];
        vec![
            y0.round() as i64,
            y1.round() as i64,
            y2.round() as i64,
            y3.round() as i64,
        ]
    };

    // Draw independent i.i.d. calibration set (n = 250) and fresh i.i.d. test set (m = 500)
    // on distinct Philox stream tiles (exchangeable, NEVER QMC!).
    let calib_x = generate_calibration_iid(&domain, 250, 0xCAFE_BABE, 1).unwrap();
    let test_x = generate_calibration_iid(&domain, 500, 0xCAFE_BABE, 2).unwrap();

    let calib_pred: Vec<Vec<i64>> = calib_x
        .iter()
        .map(|x| evaluator.evaluate_i64(&domain, x).unwrap())
        .collect();
    let calib_truth: Vec<Vec<i64>> = calib_x.iter().map(|x| truth_oracle(x)).collect();
    let scales = [1_000, 10_000, 100, 50_000];

    // 90% joint coverage (alpha_ppm = 100_000) and 95% joint coverage (alpha_ppm = 50_000).
    for (alpha_ppm, min_empirical) in [(100_000u32, 0.86_f64), (50_000u32, 0.92_f64)] {
        let band =
            calibrate_joint_conformal_from_pairs(&calib_pred, &calib_truth, &scales, alpha_ppm)
                .unwrap();
        assert!(!band.is_unbounded());
        assert!(band.half_widths.iter().all(|&q| q > 0 && q < i64::MAX));

        let joint_hits = test_x
            .iter()
            .filter(|x| {
                let pred = evaluator.evaluate_i64(&domain, x).unwrap();
                let truth = truth_oracle(x);
                band.covers_joint(&pred, &truth)
            })
            .count();
        let empirical = joint_hits as f64 / test_x.len() as f64;
        assert!(
            empirical >= min_empirical,
            "alpha_ppm={alpha_ppm}: joint empirical coverage {empirical:.3} below {min_empirical:.3} (half_widths={:?})",
            band.half_widths
        );
    }

    // Seal into a content-addressed pack, verify BLAKE3 integrity + tamper escalation.
    let band90 =
        calibrate_joint_conformal_from_pairs(&calib_pred, &calib_truth, &scales, 100_000).unwrap();
    let mut pack = QuantizedSurrogatePack::seal(domain, evaluator, band90).unwrap();
    assert!(pack.verify_integrity());

    let query = vec![500_000, 500_000, 500_000, 500_000];
    let generous_tol = vec![10_000, 100_000, 1_000, 500_000];
    assert!(matches!(
        pack.query(&query, &generous_tol).unwrap(),
        QuantizedDecision::UseSurrogate { .. }
    ));

    // Tight tolerance forces escalation.
    let tight_tol = vec![10, 10, 10, 10];
    assert!(matches!(
        pack.query(&query, &tight_tol).unwrap(),
        QuantizedDecision::Escalate { .. }
    ));

    // Tampering with one weight invalidates BLAKE3 digest and forces fail-closed Escalate!
    pack.evaluator = Q32PolynomialEvaluator::new(
        4,
        pack.evaluator
            .targets()
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let mut cloned = t.clone();
                if i == 0 {
                    cloned.bias_q32 += 1;
                }
                cloned
            })
            .collect(),
    )
    .unwrap();
    assert!(!pack.verify_integrity());
    assert!(matches!(
        pack.query(&query, &generous_tol).unwrap(),
        QuantizedDecision::Escalate { .. }
    ));
}

#[test]
fn convex_hull_half_spaces_and_qmc_sobol_plus_cbc_training_doe_work() {
    // 1. Simplex convex hull inside [0, 1000]^2: x0 + x1 <= 1000.
    let domain_2d = IntegerBoxDomain::new(
        vec![0, 0],
        vec![1_000, 1_000],
        vec![IntegerHalfSpace {
            coeffs: vec![1, 1],
            rhs: 1_000,
        }],
    )
    .unwrap();
    assert!(domain_2d.in_validity_domain(&[400, 600]).unwrap());
    assert!(!domain_2d.in_validity_domain(&[401, 600]).unwrap());
    assert!(!domain_2d.in_validity_domain(&[-1, 500]).unwrap());

    // 2. Low-dim training DOE (d = 4 <= MAX_SOBOL_DIM) uses scrambled Sobol.
    let box_4d = IntegerBoxDomain::new(vec![-100; 4], vec![100; 4], vec![]).unwrap();
    let doe_4d = generate_training_doe_qmc(&box_4d, 32, 42).unwrap();
    assert_eq!(doe_4d.len(), 32);
    assert!(doe_4d.iter().all(|p| box_4d.in_validity_domain(p).unwrap()));

    // 3. High-dim training DOE (d = 12 > MAX_SOBOL_DIM = 10) routes cleanly to
    //    CBC rank-1 lattice without panicking!
    let box_12d = IntegerBoxDomain::new(vec![0; 12], vec![10_000; 12], vec![]).unwrap();
    let doe_12d = generate_training_doe_qmc(&box_12d, 64, 99).unwrap();
    assert_eq!(doe_12d.len(), 64);
    assert!(
        doe_12d
            .iter()
            .all(|p| box_12d.in_validity_domain(p).unwrap())
    );
    // Distinct seeds produce distinct Cranley-Patterson shifted lattices.
    let doe_12d_other = generate_training_doe_qmc(&box_12d, 64, 100).unwrap();
    assert_ne!(doe_12d, doe_12d_other);

    // 4. Independent i.i.d. calibration draws on distinct tiles differ and stay in-box.
    let cal_a = generate_calibration_iid(&box_12d, 25, 7, 0).unwrap();
    let cal_b = generate_calibration_iid(&box_12d, 25, 7, 1).unwrap();
    assert_ne!(cal_a, cal_b);
    assert!(cal_a.iter().all(|p| box_12d.in_validity_domain(p).unwrap()));
}

#[test]
fn planted_negative_under_calibrated_conformal_and_arithmetic_overflow_refused() {
    let domain = IntegerBoxDomain::new(vec![0, 0], vec![1_000, 1_000], vec![]).unwrap();
    let evaluator = Q32PolynomialEvaluator::new(
        2,
        vec![
            Q32TargetModel {
                bias_q32: 0,
                linear_q32: vec![Q32_ONE, 0],
                quadratic_q32: vec![],
            },
            Q32TargetModel {
                bias_q32: 0,
                linear_q32: vec![0, Q32_ONE],
                quadratic_q32: vec![],
            },
        ],
    )
    .unwrap();

    // 1. Planted negative: n = 8 at 90% (alpha_ppm = 100_000) -> rank = ceil(0.9 * 9) = 9 > 8
    //    MUST fail closed as unbounded (i64::MAX) and force Escalate!
    let band_n8_90 =
        calibrate_joint_conformal_from_residuals(&vec![vec![1, 1]; 8], &[10, 10], 100_000).unwrap();
    assert!(band_n8_90.is_unbounded());
    assert_eq!(band_n8_90.half_widths, vec![i64::MAX, i64::MAX]);
    assert!(matches!(
        certify_or_escalate_quantized(
            &domain,
            &evaluator,
            &band_n8_90,
            &[500, 500],
            &[i64::MAX, i64::MAX],
        )
        .unwrap(),
        QuantizedDecision::Escalate { .. }
    ));

    // At n = 9 and 90% -> rank = ceil(0.9 * 10) = 9 <= 9 -> bounded!
    let band_n9_90 =
        calibrate_joint_conformal_from_residuals(&vec![vec![1, 1]; 9], &[10, 10], 100_000).unwrap();
    assert!(!band_n9_90.is_unbounded());
    // Residual = 1 + 1 LSB outward pad = 2.
    assert_eq!(band_n9_90.half_widths, vec![2, 2]);

    // 2. Planted negative: n = 18 at 95% (alpha_ppm = 50_000) -> rank = ceil(0.95 * 19) = 19 > 18
    //    MUST fail closed; n = 19 -> rank = 19 <= 19 -> bounded!
    let band_n18_95 =
        calibrate_joint_conformal_from_residuals(&vec![vec![1, 1]; 18], &[10, 10], 50_000).unwrap();
    assert!(band_n18_95.is_unbounded());
    assert_eq!(band_n18_95.half_widths, vec![i64::MAX, i64::MAX]);

    let band_n19_95 =
        calibrate_joint_conformal_from_residuals(&vec![vec![1, 1]; 19], &[10, 10], 50_000).unwrap();
    assert!(!band_n19_95.is_unbounded());
    assert_eq!(band_n19_95.half_widths, vec![2, 2]);

    // 3. Planted negative: extreme Q32.32 overflow rejected cleanly (zero panics/wraps).
    assert_eq!(
        q32_mul(i128::MAX / 2, i128::MAX / 2),
        Err(QuantizedError::ArithmeticOverflow)
    );
    let overflow_eval = Q32PolynomialEvaluator::new(
        2,
        vec![Q32TargetModel {
            bias_q32: i128::MAX - 10,
            linear_q32: vec![i128::MAX / 2, 0],
            quadratic_q32: vec![],
        }],
    )
    .unwrap();
    assert_eq!(
        overflow_eval.evaluate_i64(&domain, &[1_000, 500]),
        Err(QuantizedError::ArithmeticOverflow)
    );

    // 4. Planted negative: invalid scale <= 0, invalid alpha_ppm, inverted box bounds.
    assert!(matches!(
        calibrate_joint_conformal_from_residuals(&vec![vec![1]; 10], &[0], 100_000),
        Err(QuantizedError::InvalidScale {
            target: 0,
            scale: 0
        })
    ));
    assert!(matches!(
        calibrate_joint_conformal_from_residuals(&vec![vec![1]; 10], &[-5], 100_000),
        Err(QuantizedError::InvalidScale {
            target: 0,
            scale: -5
        })
    ));
    assert!(matches!(
        calibrate_joint_conformal_from_residuals(&vec![vec![1]; 10], &[10], 0),
        Err(QuantizedError::InvalidAlphaPpm { alpha_ppm: 0 })
    ));
    assert!(matches!(
        calibrate_joint_conformal_from_residuals(&vec![vec![1]; 10], &[10], 1_000_000),
        Err(QuantizedError::InvalidAlphaPpm {
            alpha_ppm: 1_000_000
        })
    ));
    assert!(matches!(
        normalize_box_coord_q32(5, 10, 2),
        Err(QuantizedError::InvalidBounds {
            min: 10,
            max: 2,
            ..
        })
    ));
}

#[test]
fn rectilinear_lookup_exact_multilinear_ties_and_mor_audit_01_quantization_absorption() {
    use fs_surrogate::quantized::{
        AxisSpec, FldtSurrogatePackV1, FldtUnit, RectilinearLookupEvaluator,
    };

    // Exact bilinear surface y = 3*x0 + 5*x1 + 1 on [0, 100]^2:
    // rectilinear multilinear interpolation must reproduce EVERY integer interior point
    // (including half-integer tie coordinates via round-half-to-even) with 0 error!
    let rect =
        RectilinearLookupEvaluator::from_oracle(vec![vec![0, 50, 100], vec![0, 50, 100]], 1, |x| {
            Ok(vec![3 * x[0] + 5 * x[1] + 1])
        })
        .unwrap();
    for x0 in [0, 1, 25, 49, 50, 73, 100] {
        for x1 in [0, 1, 25, 49, 50, 88, 100] {
            let y = rect.evaluate_i64(&[x0, x1]).unwrap();
            assert_eq!(y[0], 3 * x0 + 5 * x1 + 1);
        }
    }

    // Exact tie check: f(0) = 0, f(2) = 1 -> f(1) = 0.5 -> round-half-to-even = 0;
    // f(0) = 1, f(2) = 2 -> f(1) = 1.5 -> round-half-to-even = 2.
    let tie_rect = RectilinearLookupEvaluator::new(vec![vec![0, 2]], 2, vec![0, 1, 1, 2]).unwrap();
    assert_eq!(tie_rect.evaluate_i64(&[1]).unwrap(), vec![0, 2]);

    // MOR-AUDIT-01 quantization-error absorption: even for an exact linear truth where
    // rounding creates +-1 LSB residual, compile_rectilinear calibrates residuals through
    // the quantized evaluator and adds +1 LSB outward pad -> 100% coverage!
    let domain = IntegerBoxDomain::new(vec![0, 0], vec![100, 100], vec![]).unwrap();
    let cal_x = generate_calibration_iid(&domain, 40, 999, 1).unwrap();
    let pack = FldtSurrogatePackV1::compile_rectilinear(
        "ARCH-TEST-BILINEAR-V1",
        [0x11; 32],
        "2026-11-23T00:00:00Z",
        "2026-12-23T00:00:00Z",
        false,
        vec![
            AxisSpec {
                name: "x0".into(),
                unit: FldtUnit::Count,
            },
            AxisSpec {
                name: "x1".into(),
                unit: FldtUnit::Count,
            },
        ],
        vec![AxisSpec {
            name: "y0".into(),
            unit: FldtUnit::Count,
        }],
        domain.clone(),
        vec![vec![0, 100], vec![0, 100]],
        &[1],
        100_000,
        &cal_x,
        |x| Ok(vec![(x[0] * x[0]) / 250 + x[1]]),
    )
    .unwrap();
    assert!(!pack.band.is_unbounded());
    assert!(pack.band.half_widths[0] >= 1);
}
