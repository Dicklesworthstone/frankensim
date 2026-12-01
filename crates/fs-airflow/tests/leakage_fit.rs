use fs_airflow::leakage::{LeakageFitError, fit_power_law};

#[test]
fn signed_measurements_recover_the_law_and_its_physical_limits() {
    for exponent in [0.5, 0.65, 1.0] {
        let points: Vec<_> = [10.0_f64, -15.0, 20.0, -35.0, 50.0, 75.0]
            .into_iter()
            .map(|pressure| (pressure, (0.017 * pressure.abs().powf(exponent)).copysign(pressure)))
            .collect();
        let fit = fit_power_law(&points).unwrap();
        assert!((fit.c / 0.017 - 1.0).abs() < 1e-12);
        assert!((fit.n - exponent).abs() < 1e-12);
        assert!(fit.se_c < 1e-14);
        assert!(fit.se_n < 1e-13);
        assert_eq!(fit.pressure_range_pa, [10.0, 75.0]);
        for p in [4.0_f64, 17.0, 50.0, 90.0] {
            let forward = fit.flow_at_pressure(p).unwrap();
            assert!((forward / (0.017 * p.powf(exponent)) - 1.0).abs() < 1e-12);
            assert_eq!(fit.flow_at_pressure(-p).unwrap(), -forward);
        }
        assert_eq!(fit.flow_at_pressure(0.0), Ok(0.0));
    }
}

#[test]
fn orthogonal_log_noise_has_the_hand_computed_standard_errors() {
    // ln(p) = 1..5. Residuals [.02, -.01, -.02, -.01, .02] are orthogonal
    // to both the intercept and centred pressure column. SSE=.0014, Sxx=10.
    let points = [
        (2.718281828459045, 0.03908474641271879),
        (7.38905609893065, 0.07265573111505619),
        (20.085536923187668, 0.13779020483162588),
        (54.598150033144236, 0.26659543206391556),
        (148.4131591025766, 0.5262267868653179),
    ];
    let fit = fit_power_law(&points).unwrap();
    for (actual, expected) in [
        (fit.c, 0.02),
        (fit.n, 0.65),
        (fit.residual_log_standard_deviation, 0.021602468994692866),
        (fit.se_c, 0.0004531372124791047),
        (fit.se_n, 0.006831300510639731),
        (fit.mean_log_flow_standard_error(points[2].0).unwrap(), 0.009660917830792959),
    ] {
        assert!((actual - expected).abs() < 1e-14, "{actual} vs {expected}");
    }
    assert!(fit.mean_log_flow_standard_error(200.0).unwrap()
        > fit.mean_log_flow_standard_error(points[2].0).unwrap());
    // A unit conversion of the flow scales C and its uncertainty together.
    let scaled: Vec<_> = points.iter().map(|&(p, q)| (p, q * 1000.0)).collect();
    let converted = fit_power_law(&scaled).unwrap();
    assert!((converted.c / fit.c - 1000.0).abs() < 1e-10);
    assert!((converted.se_c / fit.se_c - 1000.0).abs() < 1e-9);
    assert!((converted.n - fit.n).abs() < 1e-14);
    assert!((converted.se_n - fit.se_n).abs() < 1e-14);
}

#[test]
fn invalid_or_unidentifiable_measurements_are_named_refusals() {
    assert_eq!(fit_power_law(&[]), Err(LeakageFitError::TooFewPoints));
    assert_eq!(fit_power_law(&[(20.0, 0.2), (-20.0, -0.3), (20.0, 0.25)]),
        Err(LeakageFitError::NoPressureSpan));
    for point in [(0.0, 0.1), (20.0, 0.0), (20.0, -0.1), (f64::NAN, 0.1),
        (20.0, f64::INFINITY)] {
        assert_eq!(fit_power_law(&[(10.0, 0.1), point, (30.0, 0.3)]),
            Err(LeakageFitError::InvalidPoint { index: 1 }));
    }
    assert!(matches!(fit_power_law(&[(1.0, 1.0), (2.0, 4.0), (3.0, 9.0)]),
        Err(LeakageFitError::ExponentOutOfRange { .. })));
}

#[test]
fn the_fit_drives_the_same_regularized_network_law() {
    use fs_airflow::leakage::PowerLaw;
    let points: Vec<_> = [10.0_f64, 20.0, 40.0, 60.0]
        .into_iter().map(|p| (p, 0.02 * p.powf(0.65))).collect();
    let fit = fit_power_law(&points).unwrap();
    let law = PowerLaw::new(fit.c, fit.n, 0.25).unwrap();
    for dp in [0.25, 4.0, 50.0, -50.0] {
        let flow = law.evaluate(dp).unwrap();
        assert!((flow.q_m3_s / fit.flow_at_pressure(dp).unwrap() - 1.0).abs() < 1e-12);
    }
    let zero = law.evaluate(0.0).unwrap();
    assert_eq!(zero.q_m3_s, 0.0);
    assert!(zero.dq_ddp_m3_s_pa.is_finite() && zero.dq_ddp_m3_s_pa > 0.0);
}
