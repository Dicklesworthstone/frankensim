use super::*;
use crate::{LossModel, Segment, segment_matrix, segment_wave};
use fs_material::gas::GasSpec;
use fs_math::c64::C64 as Complex;
use fs_mms::{LadderSide, OrderGate, RefinementLadder};

fn air() -> GasState {
    GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101_325.0).unwrap()
}

fn sinusoid(n: usize, amplitude: f64) -> Vec<f64> {
    (0..n)
        .map(|i| amplitude * det::sin(TAU * i as f64 / n as f64))
        .collect()
}

fn worst(a: &[f64], b: impl Iterator<Item = f64>) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

#[test]
fn burgers_bessel_axial_order_and_sample_refinement() {
    const LENGTH: f64 = 1.5;
    const P0: f64 = 3_500.0;
    const F0: f64 = 1_000.0;
    let gas = air();
    let bore = Duct {
        segments: vec![Segment::Cone {
            inlet_radius: 0.008,
            outlet_radius: 0.012,
            length: LENGTH,
        }],
    };
    let run = |n, steps| {
        let trace = march_bessel(
            &bore,
            &gas,
            &sinusoid(n, P0),
            n as f64 * F0,
            &[LENGTH],
            LENGTH / steps as f64,
            || false,
        )
        .unwrap();
        assert_eq!(trace.axial_steps, steps);
        trace.stations.into_iter().next().unwrap().pressure_pa
    };

    let reference = run(64, 2048);
    let mut h = Vec::new();
    let mut errors = Vec::new();
    for steps in [64, 128, 256] {
        let dx = LENGTH / steps as f64;
        let p = run(64, steps);
        let err = worst(&p, reference.iter().copied()) / P0;
        h.push(dx);
        errors.push(err);
        println!(
            "{{\"case\":\"burgers_bessel_axial_order\",\"axis\":\"dx\",\"rung\":{steps},\"dx_m\":{dx:e},\"err\":{err:e}}}"
        );
    }
    assert!(errors.windows(2).all(|e| e[1] < e[0]));
    let ladder = RefinementLadder::new(h, errors).unwrap();
    let fit = OrderGate { theoretical: 2.0 }
        .check("burgers_bessel_axial_order", LadderSide::Primal, &ladder)
        .unwrap();
    println!("{}", fit.json_line(true));

    let reference = run(256, 512);
    let mut previous = f64::INFINITY;
    for n in [16, 32, 64] {
        let p = run(n, 512);
        let err = worst(&p, reference.iter().step_by(256 / n).copied()) / P0;
        println!(
            "{{\"case\":\"burgers_bessel_sample_refinement\",\"axis\":\"samples\",\"rung\":{n},\"err\":{err:e}}}"
        );
        assert!(err > 0.0 && err < previous);
        previous = err;
    }
    assert!(previous < 1e-6);
}

fn harmonic(samples: &[f64], k: usize) -> Complex {
    let factor = 2.0 / samples.len() as f64;
    samples
        .iter()
        .enumerate()
        .fold(Complex::ZERO, |sum, (i, &p)| {
            let phase = -TAU * (i * k) as f64 / samples.len() as f64;
            sum + Complex::new(det::cos(phase), det::sin(phase)).scale(factor * p)
        })
}

#[test]
fn burgers_linear_limit_equals_bessel_tmm_transfer() {
    const F0: f64 = 500.0;
    const N: usize = 128;
    const LENGTH: f64 = 0.22;
    const RADIUS: f64 = 0.0025;
    let gas = air();
    let segment = Segment::Cylinder {
        radius: RADIUS,
        length: LENGTH,
    };
    let duct = Duct {
        segments: vec![segment.clone()],
    };
    let run = |input: &[f64]| {
        let trace = march_bessel(
            &duct,
            &gas,
            input,
            N as f64 * F0,
            &[0.0, LENGTH],
            LENGTH / 8.0,
            || false,
        )
        .unwrap();
        assert_eq!(trace.stations[0].pressure_pa, input);
        trace.stations.into_iter().last().unwrap().pressure_pa
    };
    let modes = [1, 3, 7];
    let tiny: Vec<_> = (0..N)
        .map(|i| {
            let phase = TAU * i as f64 / N as f64;
            1e-7 * modes
                .iter()
                .map(|&k| det::sin(k as f64 * phase))
                .sum::<f64>()
        })
        .collect();
    let output = run(&tiny);
    let mut maximum_error = 0.0_f64;
    for k in modes {
        let omega = TAU * F0 * k as f64;
        let wave = segment_wave(&gas, RADIUS, omega, LossModel::Bessel).unwrap();
        let matrix = segment_matrix(&segment, &wave).unwrap();
        // TMM uses exp(-i omega t) with outgoing U=P/Zc. Convert the
        // pressure ratio to positive-frequency FFT and retarded-time conventions.
        let transfer = (matrix[0] + matrix[1] / wave.characteristic_impedance)
            .recip()
            .conj();
        let delay = omega * LENGTH / gas.sound_speed;
        let expected = transfer * Complex::new(det::cos(delay), det::sin(delay));
        let measured = harmonic(&output, k) / harmonic(&tiny, k);
        maximum_error = maximum_error.max((measured / expected - Complex::ONE).abs());
    }
    let a = harmonic(&run(&sinusoid(N, 8.0)), 2).abs();
    let b = harmonic(&run(&sinusoid(N, 4.0)), 2).abs();
    let ratio = a / b;
    println!(
        "{{\"case\":\"burgers_linear_limit_equals_bessel_tmm_transfer\",\"harmonics\":3,\"err\":{maximum_error:e},\"tol\":1e-10,\"quadratic_ratio\":{ratio:e}}}"
    );
    assert!(maximum_error <= 1e-10);
    assert!(b > 1e-6 && (ratio / 4.0 - 1.0).abs() < 0.01);
}

#[test]
fn burgers_bessel_nyquist_and_refusals() {
    const N: usize = 32;
    const FS: f64 = 8_000.0;
    const LENGTH: f64 = 0.4;
    const RADIUS: f64 = 0.005;
    let gas = air();
    let bore = Duct {
        segments: vec![Segment::Cylinder {
            radius: RADIUS,
            length: LENGTH,
        }],
    };
    let input: Vec<_> = (0..N)
        .map(|j| if j % 2 == 0 { 1e-8 } else { -1e-8 })
        .collect();
    let trace = march_bessel(&bore, &gas, &input, FS, &[LENGTH], LENGTH / 4.0, || false).unwrap();
    assert_eq!(
        trace,
        march_bessel(&bore, &gas, &input, FS, &[LENGTH], LENGTH / 4.0, || false).unwrap()
    );
    let omega = TAU * FS / 2.0;
    let wave = segment_wave(&gas, RADIUS, omega, LossModel::Bessel).unwrap();
    let expected = det::exp(-wave.wavenumber.im * LENGTH)
        * det::cos((wave.wavenumber.re - omega / gas.sound_speed) * LENGTH);
    for (&p, &inlet) in trace.stations[0].pressure_pa.iter().zip(&input) {
        assert!((p / inlet - expected).abs() < 1e-10);
    }
    assert!(
        march_bessel(&bore, &gas, &input[..N - 1], FS, &[LENGTH], LENGTH, || {
            false
        })
        .is_err()
    );
    assert!(march_bessel(&bore, &gas, &input, FS, &[LENGTH], 0.0, || false).is_err());
    assert!(
        march_bessel(
            &bore,
            &gas,
            &input,
            FS,
            &[LENGTH],
            f64::MIN_POSITIVE,
            || false
        )
        .is_err()
    );
    let mut cancel_polls = 0;
    let stopped = march_bessel(&bore, &gas, &input, FS, &[LENGTH], LENGTH / 4.0, || {
        cancel_polls += 1;
        cancel_polls > 2
    });
    assert_eq!(stopped, Err(DuctError::Cancelled { completed_steps: 1 }));
    assert_eq!(
        march_bessel(
            &bore,
            &gas,
            &sinusoid(N, 10_000.0),
            FS,
            &[LENGTH],
            LENGTH,
            || false
        ),
        Err(bad(
            "Bessel Burgers axial step exceeds the nonlinear spectral CFL bound"
        ))
    );
}

// Positive convolution of the Cole–Hopf exponential of the inlet primitive.
// This is the real-space form of the modified-Bessel heat series. In the
// Γ=100 shock trough direct summation of signed Fourier terms loses digits.
fn cole_hopf(n: usize, gamma: f64, sigma: f64, panels_per_period: usize) -> Vec<f64> {
    let dtheta = TAU / panels_per_period as f64;
    let limit = 2 * panels_per_period as isize;
    let grid: Vec<_> = (-limit..=limit)
        .map(|j| {
            let a = j as f64 * dtheta;
            (det::sin(a), det::cos(a), -gamma * a * a / (4.0 * sigma))
        })
        .collect();
    (0..n)
        .map(|i| {
            let theta = TAU * i as f64 / n as f64;
            let (sin, cos) = (det::sin(theta), det::cos(theta));
            let (mut numerator, mut denominator) = (0.0, 0.0);
            for &(s, c, gaussian) in &grid {
                let pressure = sin.mul_add(c, cos * s);
                let log_phi = -0.5 * gamma * (1.0 + cos.mul_add(c, -sin * s));
                let weight = det::exp(log_phi + gaussian);
                numerator = weight.mul_add(pressure, numerator);
                denominator += weight;
            }
            numerator / denominator
        })
        .collect()
}

fn heat_half(n: usize, h: f64, gamma: f64) -> Vec<C64> {
    (0..=n / 2)
        .map(|k| C64::new(det::exp(-0.5 * h * (k * k) as f64 / gamma), 0.0))
        .collect()
}

#[test]
#[ignore = "explicit optimized thermoviscous verification"]
fn burgers_cole_hopf_exact() {
    for (gamma, n, steps) in [(10.0, 128, 2048), (100.0, 1024, 8192)] {
        let step = 1.0 / steps as f64;
        let mut split = SplitField::new(&sinusoid(n, 1.0));
        let half = heat_half(n, step, gamma);
        let mut finished = 0;
        for target in [steps / 2, steps, 3 * steps] {
            for _ in finished..target {
                split.advance(&half, step).unwrap();
            }
            finished = target;
            let sigma = target as f64 * step;
            let p = split.samples(1.0);
            let reference = cole_hopf(n, gamma, sigma, 2048);
            let reference_gap = worst(&reference, cole_hopf(n, gamma, sigma, 1024).into_iter());
            let err = worst(&p, reference.into_iter());
            println!(
                "{{\"case\":\"burgers_cole_hopf_exact\",\"gamma\":{gamma},\"sigma\":{sigma},\"samples\":{n},\"dx\":{step:e},\"err\":{err:e},\"reference_gap\":{reference_gap:e},\"tol\":1e-6}}"
            );
            assert!(reference_gap < 1e-10);
            assert!(err <= 1e-6);
        }
    }
}

// Fay's periodic family has a common 2/Γ numerator. Taking Γ to infinity
// gives the sawtooth coefficient 2/[n(1+σ)]. The literal bead coefficient
// divides this published expression by an additional n.
fn fay(n: usize, gamma: f64, sigma: f64, literal_bead: bool) -> Vec<f64> {
    let weights: Vec<_> = (1..=n / 2)
        .map(|k| {
            let b = k as f64 * (1.0 + sigma) / gamma;
            let value = (4.0 / gamma) * det::exp(-b) / -det::expm1(-2.0 * b);
            if literal_bead {
                value / k as f64
            } else {
                value
            }
        })
        .collect();
    (0..n)
        .map(|j| {
            weights
                .iter()
                .enumerate()
                .map(|(k, w)| w * det::sin(TAU * (j * (k + 1)) as f64 / n as f64))
                .sum()
        })
        .collect()
}

#[test]
#[ignore = "explicit optimized Fay and reference-discrepancy verification"]
fn burgers_fay_postshock() {
    for (gamma, n, steps) in [(10.0, 128, 256), (100.0, 512, 2048)] {
        let step = 1.0 / steps as f64;
        let half = heat_half(n, step, gamma);
        let mut split = SplitField::new(&fay(n, gamma, 2.0, false));
        let mut finished = 0;
        for sigma in [3, 6, 12] {
            let target = (sigma - 2) * steps;
            for _ in finished..target {
                split.advance(&half, step).unwrap();
            }
            finished = target;
            let p = split.samples(1.0);
            let exact = fay(n, gamma, sigma as f64, false);
            let err = worst(&p, exact.into_iter());
            println!(
                "{{\"case\":\"burgers_fay_exact_family\",\"gamma\":{gamma},\"sigma\":{sigma},\"err\":{err:e},\"tol\":1e-3}}"
            );
            assert!(err <= 1e-3);

            let reference = cole_hopf(1024, gamma, sigma as f64, 1024);
            let far_field = worst(
                &reference,
                fay(1024, gamma, sigma as f64, false).into_iter(),
            );
            let literal = worst(&reference, fay(1024, gamma, sigma as f64, true).into_iter());
            let verdict = |e| if e <= 1e-3 { "pass" } else { "fail" };
            println!(
                "{{\"case\":\"burgers_fay_sinusoidal_reference\",\"gamma\":{gamma},\"sigma\":{sigma},\"published_err\":{far_field:e},\"published_verdict\":\"{}\",\"literal_err\":{literal:e},\"literal_verdict\":\"{}\",\"tol\":1e-3}}",
                verdict(far_field),
                verdict(literal)
            );
            assert!(literal > 1e-3);
            if sigma == 3 {
                assert!(far_field > 1e-3);
            }
        }
    }
}
