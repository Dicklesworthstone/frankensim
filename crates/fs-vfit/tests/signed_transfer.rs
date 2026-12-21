//! A signed observation is not an impedance: recover its actual direct terms.
use fs_math::c64::C64;
use fs_vfit::observation::fit_interleaved;
use fs_vfit::{FitOptions, PoleTerm, RationalModel, vector_fit, vector_fit_transfer};

fn grid() -> Vec<f64> {
    (0..120)
        .map(|i| 0.1 * (1000.0_f64).powf(i as f64 / 119.0))
        .collect()
}
fn truth(d: f64, e: f64) -> RationalModel {
    RationalModel {
        terms: vec![PoleTerm::Real {
            pole: -6.0,
            residue: 2.6,
        }],
        d,
        e,
    }
}
fn samples(model: &RationalModel, w: &[f64]) -> Vec<C64> {
    w.iter().map(|&w| model.eval_iw(w)).collect()
}
fn close(a: f64, b: f64) {
    assert!(
        (a - b).abs() < 3e-10 * (1.0 + b.abs()),
        "{a:.17e} versus {b:.17e}"
    );
}

#[test]
fn g1_differential_thermometer_recovers_both_lags_and_reverses_polarity() {
    // Two thermal masses sample the same held temperature once per second.
    // Each obeys T_next = p T + (1-p) T_ambient. Read their difference.
    let sensor = |w: f64| {
        let z = C64::new(w.cos(), -w.sin());
        let lag = |p| C64::from_re(1.0 - p) / (z - C64::from_re(p));
        lag(0.92) - lag(0.55)
    };
    let omega: Vec<_> = (1..=65).map(|i| 0.032 * f64::from(i)).collect();
    let mut h: Vec<_> = omega.iter().copied().map(sensor).collect();
    let fit = fit_interleaved(&omega, &h, 1.0, 2, 12).unwrap();
    let reversed: Vec<_> = h.iter().map(|v| v.scale(-1.0)).collect();
    let other = fit_interleaved(&omega, &reversed, 1.0, 2, 12).unwrap();
    assert!(fit.peak_error < 1e-8 && fit.rms_error < 1e-8);
    assert_eq!(fit.filter.a, other.filter.a);
    for w in [0.0, 0.117, 0.991, 1.871] {
        let predicted = fit.filter.eval(w).unwrap().conj();
        assert!((predicted - sensor(w)).abs() < 1e-8);
        assert_eq!(other.filter.eval(w).unwrap().conj(), predicted.scale(-1.0));
    }
    // An omitted peak must not change the normalization, poles or residues.
    h[3] = h[3] + C64::from_re(3.0);
    let perturbed = fit_interleaved(&omega, &h, 1.0, 2, 12).unwrap();
    assert_eq!(perturbed.filter, fit.filter);
    assert_eq!(perturbed.training_peak, fit.training_peak);
    close(perturbed.peak_error, 3.0 / fit.training_peak);
    close(perturbed.rms_error, perturbed.peak_error / 32.0_f64.sqrt());
}

#[test]
fn silent_sensor_still_checks_clock_and_withheld_samples() {
    let omega = [0.1, 0.2, 0.3, 0.4, 0.5];
    let mut h = [C64::ZERO; 5];
    let zero = fit_interleaved(&omega, &h, 1.0, 2, 12).unwrap();
    assert_eq!(
        (zero.filter.n, zero.training_peak, zero.peak_error),
        (0, 0.0, 0.0)
    );
    assert!(fit_interleaved(&omega, &h, 7.0, 2, 12).is_err());
    assert!(fit_interleaved(&omega, &h, 1.0, usize::MAX, 12).is_err());
    h[1] = C64::from_re(1e-12);
    assert!(fit_interleaved(&omega, &h, 1.0, 2, 12).is_err());
}

#[test]
fn signed_pressure_transfer_and_mode_reversal_recover_direct_term_and_off_grid_response() {
    let w = grid();
    let reference = truth(-0.65, 0.0);
    let h = samples(&reference, &w);
    let opts = FitOptions {
        fit_e: false,
        ..FitOptions::new(1)
    };
    let fitted = vector_fit_transfer(&w, &h, &opts).unwrap();
    assert!(fitted.model.d < 0.0);
    assert_eq!(fitted.model.e, 0.0);
    close(fitted.model.d, reference.d);
    assert!(fitted.model.is_stable());
    assert!(fitted.report.weighted_rms < 1e-11);
    // Signed modal normalization reverses the complete transfer, including D.
    let reversed: Vec<_> = h.iter().map(|v| v.scale(-7.5)).collect();
    let flipped = vector_fit_transfer(&w, &reversed, &opts).unwrap();
    close(flipped.model.d, -7.5 * reference.d);
    for w in [0.13, 0.7, 4.2, 21.3, 63.0] {
        let expected = reference.eval_iw(w);
        assert!((fitted.model.eval_iw(w) - expected).abs() < 2e-10 * expected.abs());
        assert!((flipped.model.eval_iw(w) - expected.scale(-7.5)).abs() < 2e-10 * expected.abs());
    }
    let repeated = vector_fit_transfer(&w, &h, &opts).unwrap();
    assert_eq!(repeated.model, fitted.model);
}

#[test]
fn signed_improper_term_is_recovered_and_disabled_direct_terms_remain_zero() {
    let w = grid();
    let reference = truth(-0.4, -0.015);
    let fitted = vector_fit_transfer(&w, &samples(&reference, &w), &FitOptions::new(1)).unwrap();
    close(fitted.model.d, reference.d);
    close(fitted.model.e, reference.e);
    assert!(fitted.model.d < 0.0 && fitted.model.e < 0.0);
    for w in [0.31, 3.7, 17.9, 79.1] {
        let expected = reference.eval_iw(w);
        assert!((fitted.model.eval_iw(w) - expected).abs() < 2e-10 * expected.abs());
    }
    let proper = truth(0.0, 0.0);
    let pinned = vector_fit_transfer(
        &w,
        &samples(&proper, &w),
        &FitOptions {
            fit_d: false,
            fit_e: false,
            ..FitOptions::new(1)
        },
    )
    .unwrap();
    assert_eq!((pinned.model.d, pinned.model.e), (0.0, 0.0));
    assert!(pinned.report.weighted_rms < 1e-11);
}

#[test]
fn original_impedance_policy_and_positive_data_arithmetic_are_unchanged() {
    let w = grid();
    let signed = truth(-0.65, -0.015);
    let h = samples(&signed, &w);
    let opts = FitOptions::new(1);
    let constrained = vector_fit(&w, &h, &opts).unwrap();
    assert!(constrained.model.d >= 0.0 && constrained.model.e >= 0.0);
    assert!(constrained.report.weighted_rms > 1e-3);
    let fixed = fs_vfit::vf::residue_fit_at_poles(&w, &h, &signed.terms, &opts).unwrap();
    assert!(fixed.model.d >= 0.0 && fixed.model.e >= 0.0);
    let positive = truth(0.65, 0.015);
    let h = samples(&positive, &w);
    let impedance = vector_fit(&w, &h, &opts).unwrap();
    let transfer = vector_fit_transfer(&w, &h, &opts).unwrap();
    assert_eq!(impedance.model, transfer.model);
    assert_eq!(impedance.report.weighted_rms, transfer.report.weighted_rms);
    assert_eq!(
        impedance.report.iterations_run,
        transfer.report.iterations_run
    );
}
