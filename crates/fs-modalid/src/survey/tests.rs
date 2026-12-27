use super::*;
use crate::mac;

/// Responses of `modes` (Hz, damping) with one row of weights per channel, and complex noise of a stated share of each
/// value. The noise has no random source: its angle and size walk by irrational steps.
fn responses(lines: &[f64], modes: &[(f64, f64)], weights: &[Vec<f64>], noise: f64) -> FrfData {
    let mut step = 0.0_f64;
    let channels = weights
        .iter()
        .map(|row| {
            let h = lines
                .iter()
                .map(|&f| {
                    let clean =
                        modes
                            .iter()
                            .zip(row)
                            .fold(C64::ZERO, |sum, (&(fk, zeta), &weight)| {
                                let below = C64::new(fk * fk - f * f, 2.0 * zeta * fk * f);
                                sum + below.recip().scale(weight)
                            });
                    step += 1.0;
                    let size = noise * det::sqrt(2.0 * (0.754_877_666_246_693 * step).fract());
                    let turn = TAU * (0.569_840_290_998_053 * step).fract();
                    clean + clean * C64::new(size * det::cos(turn), size * det::sin(turn))
                })
                .collect();
            (h, None)
        })
        .collect();
    FrfData::new_laplace(lines.iter().map(|f| TAU * f).collect(), channels).unwrap()
}

fn grid(first: f64, step: f64, count: usize) -> Vec<f64> {
    (0..count).map(|i| first + step * i as f64).collect()
}

fn frequencies(found: &Survey) -> Vec<f64> {
    found.modes.iter().map(|m| m.mode.frequency_hz).collect()
}

/// G1: the number of modes, their numbers and shapes come out although nobody said how many there are, and one mode is
/// at rest at the first of three points.
#[test]
fn six_modes_are_found_without_being_told_how_many() {
    let modes = [
        (62.0, 0.012),
        (97.0, 0.009),
        (131.0, 0.015),
        (158.0, 0.008),
        (211.0, 0.010),
        (246.0, 0.007),
    ];
    let weights = vec![
        vec![1.0, -0.8, 0.0, 0.6, 1.1, -0.9],
        vec![0.7, 0.9, 1.0, -1.0, 0.4, 0.8],
        vec![-0.5, 0.6, -0.9, 0.7, 1.0, 1.0],
    ];
    let data = responses(&grid(40.0, 0.5, 461), &modes, &weights, 0.01);
    let found = survey(&data, &SurveyOptions::default()).unwrap();
    assert_eq!(found.end, ClimbEnd::Settled);
    assert_eq!(found.modes.len(), modes.len(), "{:?}", frequencies(&found));
    for (k, (got, (f, zeta))) in found.modes.iter().zip(modes).enumerate() {
        assert!((got.mode.frequency_hz - f).abs() < 1e-3 * f, "{got:?}");
        assert!(
            (got.mode.damping_ratio - zeta).abs() < 0.05 * zeta,
            "{got:?}"
        );
        let truth: Vec<C64> = weights.iter().map(|row| C64::new(0.0, -row[k])).collect();
        assert!(mac(&got.mode.shape, &truth) > 0.999, "{got:?}");
        assert!(got.worth.enough() && got.stable_orders >= 3);
        assert!(got.mode.frequency_ci_hz < 1e-3 * f);
    }
    assert!((found.misfit - 0.01).abs() < 0.005, "{}", found.misfit);
}

/// G2: two modes half a percent apart, each wider than their distance, stay two.
#[test]
fn two_modes_half_a_percent_apart_stay_two() {
    let data = responses(
        &grid(185.0, 0.1, 301),
        &[(200.0, 0.004), (201.0, 0.004)],
        &[vec![1.0, 0.8], vec![0.5, -0.9]],
        0.01,
    );
    let found = survey(&data, &SurveyOptions::default()).unwrap();
    let f = frequencies(&found);
    assert_eq!(f.len(), 2, "{f:?}");
    assert!(
        (f[0] - 200.0).abs() < 0.02 && (f[1] - 201.0).abs() < 0.02,
        "{f:?}"
    );
}

/// Noise alone holds no mode, whether the gate stops it or not.
#[test]
fn noise_alone_has_no_modes() {
    let lines = grid(50.0, 0.5, 200);
    let mut data = responses(&lines, &[(5000.0, 0.01)], &[vec![1.0], vec![1.0]], 0.0);
    for (c, channel) in data.channels.iter_mut().enumerate() {
        for (i, h) in channel.h.iter_mut().enumerate() {
            let turn = TAU * (0.569_840_290_998_053 * (200 * c + i) as f64).fract();
            *h = C64::new(det::cos(turn), det::sin(1.7 * turn));
        }
    }
    let told = survey(&data, &SurveyOptions::default());
    assert!(
        matches!(told, Err(ModalIdError::SnrTooLow { .. })),
        "{told:?}"
    );
    let forced = SurveyOptions {
        snr_floor: 0.0,
        max_order: 16,
        ..SurveyOptions::default()
    };
    let found = survey(&data, &forced).unwrap();
    assert_eq!(frequencies(&found), Vec::<f64>::new());
    assert_eq!(found.end, ClimbEnd::HighestOrder);
}

/// The answer comes after the blow; a conjugated response says that it came before.
#[test]
fn a_conjugated_response_shows_in_its_mean_delay() {
    let data = responses(&grid(40.0, 0.5, 301), &[(100.0, 0.02)], &[vec![1.0]], 0.001);
    let delay = data.mean_delay();
    assert!(delay > 0.0, "{delay}");
    let turned = data.channels[0].h.iter().map(|h| h.conj()).collect();
    let turned = FrfData::new_laplace(data.omega.clone(), vec![(turned, None)]).unwrap();
    assert!((turned.mean_delay() + delay).abs() < 1e-12 * delay);
}

/// The worth of a pole from one factorization is what a second fit without it says.
#[test]
fn the_worth_of_a_pole_is_the_misfit_of_a_fit_without_it() {
    let modes = [(80.0, 0.01), (110.0, 0.02), (150.0, 0.015)];
    let data = responses(
        &grid(60.0, 0.5, 241),
        &modes,
        &[vec![1.0, 0.4, -0.7], vec![0.3, -1.0, 0.8]],
        0.02,
    );
    let poles: Vec<Pole> = modes.iter().map(|&(f, zeta)| (TAU * f, zeta)).collect();
    let channels: Vec<&[C64]> = data.channels.iter().map(|c| c.h.as_slice()).collect();
    let all = weigh(&data.omega, &channels, &poles);
    let line = all.misfit * all.misfit;
    for k in 0..poles.len() {
        let mut others = poles.clone();
        others.remove(k);
        let less = weigh(&data.omega, &channels, &others);
        let lines = (less.misfit * less.misfit - line) * data.omega.len() as f64 / line;
        assert!(
            (all.worth[k].lines - lines).abs() < 1e-8 * lines,
            "{k}: {all:?}",
            all = all.worth
        );
        let own = data
            .omega
            .iter()
            .filter(|&&w| (w - poles[k].0).abs() <= poles[k].0 * poles[k].1)
            .count() as f64;
        assert!((all.worth[k].widths * own / line - lines).abs() < 1e-8 * lines);
    }
}

/// An exponential window adds the same rate to every pole; it is taken off again.
#[test]
fn an_exponential_window_is_taken_off() {
    let (f, zeta, tau) = (120.0, 0.01, 0.2);
    let wn = TAU * f;
    let omega: Vec<f64> = grid(80.0, 0.5, 161).iter().map(|f| TAU * f).collect();
    let h = omega
        .iter()
        .map(|&w| {
            let s = C64::new(1.0 / tau, w);
            (s * s + s.scale(2.0 * zeta * wn) + C64::from_re(wn * wn)).recip()
        })
        .collect();
    let data = FrfData::new_laplace(omega, vec![(h, None)]).unwrap();
    let options = SurveyOptions {
        window_tau: Some(tau),
        ..SurveyOptions::default()
    };
    let found = survey(&data, &options).unwrap();
    assert_eq!(found.modes.len(), 1);
    assert!((found.modes[0].mode.frequency_hz - f).abs() < 1e-6 * f);
    assert!((found.modes[0].mode.damping_ratio - zeta).abs() < 1e-6);
}

#[test]
fn a_survey_refuses_what_it_cannot_read() {
    let short = responses(&grid(40.0, 1.0, 11), &[(45.0, 0.02)], &[vec![1.0]], 0.0);
    let told = survey(&short, &SurveyOptions::default());
    assert!(matches!(told, Err(ModalIdError::Shape { .. })), "{told:?}");
    let enough = responses(&grid(40.0, 0.5, 101), &[(60.0, 0.02)], &[vec![1.0]], 0.0);
    let defaults = SurveyOptions::default();
    for options in [
        SurveyOptions {
            max_order: 2,
            ..defaults
        },
        SurveyOptions {
            snr_floor: f64::NAN,
            ..defaults
        },
        SurveyOptions {
            rule: StabilizationRule {
                required_runs: 0,
                ..defaults.rule
            },
            ..defaults
        },
        SurveyOptions {
            rule: StabilizationRule {
                damp_tol: -0.1,
                ..defaults.rule
            },
            ..defaults
        },
    ] {
        assert!(matches!(
            survey(&enough, &options),
            Err(ModalIdError::Shape { .. })
        ));
    }
    let window = SurveyOptions {
        window_tau: Some(0.0),
        ..SurveyOptions::default()
    };
    let told = survey(&enough, &window);
    assert!(matches!(told, Err(ModalIdError::Shape { .. })), "{told:?}");
}

#[test]
fn response_units_do_not_change_the_delay_or_the_accepted_poles() {
    let original = responses(
        &grid(50.0, 0.5, 301),
        &[(100.0, 0.02)],
        &[vec![1.0], vec![-0.5]],
        0.001,
    );
    let options = SurveyOptions {
        max_order: 14,
        ..SurveyOptions::default()
    };
    let baseline = survey(&original, &options).unwrap();
    assert_eq!(baseline.modes.len(), 1);
    for exponent in [-600, 600] {
        let scale = 2.0_f64.powi(exponent);
        let mut data = original.clone();
        for channel in &mut data.channels {
            for sample in &mut channel.h {
                *sample = sample.scale(scale);
            }
        }
        assert_eq!(data.mean_delay(), original.mean_delay());
        let result = survey(&data, &options).unwrap();
        assert_eq!(frequencies(&result), frequencies(&baseline));
        let mode = &result.modes[0].mode;
        assert_eq!(mode.damping_ratio, baseline.modes[0].mode.damping_ratio);
        for (got, expected) in mode.shape.iter().zip(&baseline.modes[0].mode.shape) {
            assert_eq!(*got, expected.scale(scale));
        }
    }
}
