use super::*;

#[test]
fn psychrolib_reference_states() {
    // PsychroLib 2.5.0, SI CalcPsychrometricsFromRelHum: Celsius bulb
    // temperatures and J/kg dry air. Cases include frozen and liquid wicks.
    for (dry_c, phi, p, w, wet_c, dew_c, h) in [
        (25.0, 0.5, 101325.0, 0.009881043690749623, 17.889432, 13.863973, 50321.958802),
        (-15.0, 0.7, 83523.0, 0.000862819932632033, -15.795391, -18.808210, -12956.160025),
        (33.0, 0.25, 70108.0, 0.011369319151905664, 17.232116, 10.367790, 62330.516008),
        (70.0, 0.2, 101325.0, 0.04081251328217945, 41.602835, 36.878692, 177805.884948),
    ] {
        let a = state(Mode::IdealGasHw, p, dry_c + FREEZING_K, phi, Spec::TPhi).unwrap();
        assert!((a.humidity_ratio - w).abs() < 2e-14);
        assert!((a.enthalpy_j_per_kg_dry_air - h).abs() < 1e-5);
        assert!((a.wet_bulb().unwrap() - FREEZING_K - wet_c).abs() < 0.001);
        assert!((a.dew_point().unwrap().unwrap() - FREEZING_K - dew_c).abs() < 1e-5);
    }
}

#[test]
fn handbook_pairs_match_psychrolib_and_round_trip_across_three_altitudes() {
    // Frozen, independent oracle. Header records version, SI units and inputs.
    let reference = include_str!("../../tests/data/psychrolib_si_grid.tsv");
    let mut rows = reference.lines().filter(|line| !line.starts_with('#'));
    let model = Mode::IdealGasHw;
    for i in 0..100 {
        let t = FREEZING_K - 25.0 + f64::from(i) * 0.7;
        for j in 1..=100 {
            let phi = f64::from(j) / 101.0;
            let mut expected = rows.next().unwrap().split_whitespace()
                .map(|s| s.parse::<f64>().unwrap());
            for z in [0.0, 1600.0, 3000.0] {
                let p = pressure_at_altitude(z);
                let air = state(model, p, t, phi, Spec::TPhi).unwrap();
                let w = air.humidity_ratio;
                let h = air.enthalpy_j_per_kg_dry_air;
                let wet = air.wet_bulb().unwrap();
                let reference_h = expected.next().unwrap();
                let reference_wet_c = expected.next().unwrap();
                assert!((h - reference_h).abs() <= (1e-4 * reference_h.abs()).max(1e-6),
                    "enthalpy: z={z}, T={t}, phi={phi}");
                assert!((wet - FREEZING_K - reference_wet_c).abs() <= 0.01,
                    "wet bulb: z={z}, T={t}, phi={phi}");
                for (a, b, spec) in [
                    (t, w, Spec::TW),
                    (t, h, Spec::TH),
                    (h, w, Spec::HW),
                    (t, air.dew_point().unwrap().unwrap(), Spec::TTdp),
                    (t, wet, Spec::TTwb),
                ] {
                    let recovered = state(model, p, a, b, spec).unwrap();
                    assert!((recovered.temperature_k - t).abs() <= 1e-10);
                    assert!((recovered.humidity_ratio - w).abs() <= 1e-9 * w,
                        "z={z}, T={t}, phi={phi}, pair={spec:?}");
                }
            }
            assert!(expected.next().is_none());
        }
    }
    assert!(rows.next().is_none());
}

#[test]
fn dry_saturated_and_singular_limits() {
    let m = Mode::IdealGasHw;
    let p = 101325.0;
    assert_eq!(pressure_at_altitude(0.0), p);
    for (z, expected) in [(1600.0, 83523.0), (3000.0, 70108.0)] {
        assert!((pressure_at_altitude(z) - expected).abs() < 1.0);
    }
    let dry = state(m, p, 293.15, 0.0, Spec::TW).unwrap();
    assert_eq!(dry.dew_point(), Ok(None));
    assert!(dry.wet_bulb().unwrap() < dry.temperature_k);
    for t in [253.15, FREEZING_K, TRIPLE_POINT_K, 293.15] {
        let sat = state(m, p, t, 1.0, Spec::TPhi).unwrap();
        assert_eq!(sat.dew_point(), Ok(Some(t)));
        assert_eq!(sat.wet_bulb(), Ok(t));
        assert_eq!(state(m, p, t, t, Spec::TTwb).unwrap(), sat);
        assert_eq!(state(m, p, t, t, Spec::TTdp).unwrap(), sat);
    }
    // Dry-bulb temperatures above boiling can still have a physical wet bulb.
    let hot = state(m, p, 403.15, 0.01, Spec::TW).unwrap();
    let wet = hot.wet_bulb().unwrap();
    assert!(wet < 373.15);
    assert!((state(m, p, 403.15, wet, Spec::TTwb).unwrap().humidity_ratio - 0.01).abs() < 1e-12);
    assert_eq!(state(m, p, 293.15, 1.01, Spec::TPhi), Err(PsyError::Supersaturated));
    assert_eq!(state(m, p, 293.15, 1.0, Spec::TW), Err(PsyError::Supersaturated));
    assert_eq!(state(m, p, 0.01, 280.0, Spec::WTdp), Err(PsyError::DependentPair));
    assert_eq!(state(m, p, 35000.0, 280.0, Spec::HTwb), Err(PsyError::IllConditionedPair));
    assert_eq!(state(Mode::Rp1485, p, 293.15, 0.5, Spec::TPhi), Err(PsyError::Rp1485Unavailable));
}

#[test]
fn enthalpy_coordinates_preserve_the_saturation_boundary() {
    let p = 101325.0;
    for i in 0..390 {
        let t = MIN_T_K + f64::from(i) * 0.51;
        let sat = state(Mode::IdealGasHw, p, t, 1.0, Spec::TPhi).unwrap();
        let h = sat.enthalpy_j_per_kg_dry_air;
        let w = sat.humidity_ratio;
        let from_th = state(Mode::IdealGasHw, p, t, h, Spec::TH).unwrap();
        let from_hw = state(Mode::IdealGasHw, p, h, w, Spec::HW).unwrap();
        assert_eq!(from_th, sat);
        let just_below = state(Mode::IdealGasHw, p, t, h.next_down(), Spec::TH).unwrap();
        assert!(just_below.humidity_ratio <= w);
        assert_eq!(state(Mode::IdealGasHw, p, t, h.next_up(), Spec::TH),
            Err(PsyError::Supersaturated));
        assert!((from_hw.temperature_k - t).abs() < 1.0e-10);
        assert_eq!(from_hw.humidity_ratio, w);
        assert_eq!(state(Mode::IdealGasHw, p, from_hw.temperature_k, w, Spec::TW), Ok(from_hw));
        assert_eq!(state(Mode::IdealGasHw, p, t, w.next_up(), Spec::TW),
            Err(PsyError::Supersaturated));
    }
}

#[test]
fn measured_frost_point_at_the_cold_endpoint_is_invertible() {
    let m = Mode::IdealGasHw;
    for p in [7000.0, 70108.0, 83523.0, 101325.0, 1e7] {
        let boundary = state(m, p, 253.15, MIN_T_K, Spec::TTdp).unwrap();
        assert_eq!(boundary.dew_point(), Ok(Some(MIN_T_K)));
        let below = state(m, p, 253.15, boundary.humidity_ratio.next_down(), Spec::TW).unwrap();
        assert_eq!(below.dew_point(), Err(PsyError::OutsideDomain));
    }
}

#[test]
fn dew_point_re_admits_mutated_public_fields() {
    let base = state(Mode::IdealGasHw, 101_325.0, 298.15, 0.5, Spec::TPhi).unwrap();
    let expected = base.dew_point().unwrap();

    // Corrupted cached derived fields are ignored in favor of canonical (T, W).
    let mut stale = base;
    stale.vapor_pressure_pa = f64::NAN;
    stale.relative_humidity = 1.0;
    assert_eq!(stale.dew_point().unwrap(), expected);

    // Invalid primary fields return typed errors instead of fabricating MIN_T_K.
    let mut bad_mode = base;
    bad_mode.mode = Mode::Rp1485;
    assert_eq!(bad_mode.dew_point(), Err(PsyError::Rp1485Unavailable));

    let mut nan_p = base;
    nan_p.pressure_pa = f64::NAN;
    assert_eq!(nan_p.dew_point(), Err(PsyError::NonFinite));

    let mut neg_p = base;
    neg_p.pressure_pa = -100.0;
    assert_eq!(neg_p.dew_point(), Err(PsyError::OutsideDomain));

    let mut nan_w = base;
    nan_w.humidity_ratio = f64::NAN;
    assert_eq!(nan_w.dew_point(), Err(PsyError::NonFinite));

    let mut supersat = base;
    supersat.humidity_ratio = 0.5;
    assert_eq!(supersat.dew_point(), Err(PsyError::Supersaturated));
}
