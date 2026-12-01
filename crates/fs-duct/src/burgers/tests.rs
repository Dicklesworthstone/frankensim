use super::*;
use core::f64::consts::{PI, TAU};
use fs_material::gas::GasSpec;
use fs_mms::{LadderSide, OrderGate, RefinementLadder};

const FREQUENCY: f64 = 1_000.0;
const AMPLITUDE: f64 = 2_000.0;

fn air() -> GasState {
    GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101_325.0).unwrap()
}

fn cylinder(length: f64) -> Duct {
    Duct {
        segments: vec![Segment::Cylinder {
            radius: 0.011,
            length,
        }],
    }
}

fn inlet(n: usize) -> Vec<f64> {
    (0..n)
        .map(|j| AMPLITUDE * det::sin(TAU * j as f64 / n as f64))
        .collect()
}

fn shock_distance(gas: &GasState) -> f64 {
    let beta = 0.5 * (gas.gamma + 1.0);
    gas.density * gas.sound_speed.powi(3) / (beta * TAU * FREQUENCY * AMPLITUDE)
}

// Independent integer-order J_n series, with small arguments in this fixture.
fn fubini_harmonic(n: usize, sigma: f64) -> f64 {
    let x = n as f64 * sigma;
    let mut term = 1.0;
    for i in 1..=n {
        term *= x / (2.0 * i as f64);
    }
    let mut sum = term;
    for k in 1..=24 {
        term *= -(0.5 * x).powi(2) / (k * (n + k)) as f64;
        sum += term;
    }
    2.0 * sum / x
}

#[test]
fn burgers_fubini_preshock() {
    let gas = air();
    let sigma = 0.55;
    let station = sigma * shock_distance(&gas);
    let duct = cylinder(station);
    let mut errors = Vec::new();
    let mut clocks = Vec::new();
    for n in [1024, 2048, 4096] {
        let rate = n as f64 * FREQUENCY;
        let result = march_lossless(&duct, &gas, &inlet(n), rate, &[station], || false).unwrap();
        assert_eq!(result.shock_distance_m, None);
        let p = &result.stations[0].pressure_pa;
        let error = (1..=6)
            .map(|mode| {
                let (sin, cos) = p
                    .iter()
                    .enumerate()
                    .fold((0.0, 0.0), |(sin, cos), (j, &v)| {
                        let phase = TAU * (j * mode) as f64 / n as f64;
                        let weight = 2.0 * v / (n as f64 * AMPLITUDE);
                        (
                            sin + weight * det::sin(phase),
                            cos + weight * det::cos(phase),
                        )
                    });
                (sin - fubini_harmonic(mode, sigma)).abs().max(cos.abs())
            })
            .fold(0.0, f64::max);
        println!(
            "{{\"case\":\"burgers_fubini_preshock\",\"axis\":\"samples\",\"rung\":{n},\"sigma\":{sigma},\"err\":{error:e},\"tol\":1e-6}}"
        );
        errors.push(error);
        clocks.push(1.0 / rate);
    }
    assert!(errors[2] <= 1e-6);
    let ladder = RefinementLadder::new(clocks, errors).unwrap();
    let verdict = OrderGate { theoretical: 2.0 }
        .check("burgers_fubini_preshock", LadderSide::Primal, &ladder)
        .unwrap();
    println!("{}", verdict.json_line(true));
}

#[test]
fn burgers_shock_distance() {
    let gas = air();
    let oracle = shock_distance(&gas);
    let duct = cylinder(1.05 * oracle);
    let mut errors = Vec::new();
    for n in [16, 32, 64, 128] {
        let trace = march_lossless(&duct, &gas, &inlet(n), n as f64 * FREQUENCY, &[0.0], || {
            false
        })
        .unwrap();
        let observed = trace.shock_distance_m.unwrap();
        let error = (observed / oracle - 1.0).abs();
        println!(
            "{{\"case\":\"burgers_shock_distance\",\"axis\":\"samples\",\"rung\":{n},\"observed_m\":{observed:e},\"oracle_m\":{oracle:e},\"err\":{error:e},\"tol\":1e-2}}"
        );
        errors.push(error);
    }
    assert!(errors[0] > 0.01 && errors[1] < 0.01);
    assert!(errors.windows(2).all(|w| w[1] < w[0]));
}

#[test]
fn burgers_postshock_entropy_solution() {
    let gas = air();
    let n = 1024;
    let input = inlet(n);
    let sigma = 2.0;
    let station = sigma * shock_distance(&gas);
    let result = march_lossless(
        &cylinder(station),
        &gas,
        &input,
        n as f64 * FREQUENCY,
        &[station],
        || false,
    )
    .unwrap();
    let p = &result.stations[0].pressure_pa;
    // On 0 < theta < pi, the post-shock positive branch has a
    // backward foot in (acos(1/sigma), pi). The other half is odd.
    let exact = |j: usize| {
        let (index, sign) = if j <= n / 2 { (j, 1.0) } else { (n - j, -1.0) };
        let theta = TAU * index as f64 / n as f64;
        let mut lo = PI / 3.0;
        let mut hi = PI;
        for _ in 0..54 {
            let foot = 0.5 * (lo + hi);
            if foot - sigma * det::sin(foot) < theta {
                lo = foot;
            } else {
                hi = foot;
            }
        }
        sign * det::sin(0.5 * (lo + hi))
    };
    let error = (1..n)
        .map(|j| (p[j] / AMPLITUDE - exact(j)).abs())
        .fold(0.0, f64::max);
    let mean_square = |wave: &[f64]| wave.iter().map(|v| v.powi(2)).sum::<f64>() / n as f64;
    let energy_ratio = mean_square(p) / mean_square(&input);
    println!(
        "{{\"case\":\"burgers_postshock_entropy_solution\",\"sigma\":{sigma},\"err\":{error:e},\"tol\":2e-5,\"energy_ratio\":{energy_ratio:e}}}"
    );
    assert!(error <= 2e-5);
    assert!(p[n - 1] < -0.7 * AMPLITUDE && p[1] > 0.7 * AMPLITUDE);
    assert!(energy_ratio < 0.85);
    let repeat = march_lossless(
        &cylinder(station),
        &gas,
        &input,
        n as f64 * FREQUENCY,
        &[station],
        || false,
    )
    .unwrap();
    assert_eq!(result, repeat);
}

#[test]
fn burgers_cone_exposure_and_pressure_gain() {
    let gas = air();
    let n = 256;
    let offset = 125.0;
    let unbiased = inlet(n);
    let input: Vec<_> = unbiased.iter().map(|p| p + offset).collect();
    let length = 1.8;
    let cone = Duct {
        segments: vec![
            Segment::Cone {
                inlet_radius: 0.01,
                outlet_radius: 0.015,
                length: length / 2.0,
            },
            Segment::Cone {
                inlet_radius: 0.015,
                outlet_radius: 0.02,
                length: length / 2.0,
            },
        ],
    };
    let equivalent = length * core::f64::consts::LN_2;
    let clock = n as f64 * FREQUENCY;
    let tapered = march_lossless(&cone, &gas, &input, clock, &[0.0, length], || false).unwrap();
    let straight = march_lossless(
        &cylinder(equivalent),
        &gas,
        &input,
        clock,
        &[equivalent],
        || false,
    )
    .unwrap();
    assert_eq!(tapered.stations[0].pressure_pa, input);
    assert_eq!(tapered.stations[1].linear_delay_s, length / gas.sound_speed);
    for (&a, &b) in tapered.stations[1]
        .pressure_pa
        .iter()
        .zip(&straight.stations[0].pressure_pa)
    {
        assert!((a - 0.5 * b).abs() < 2e-11);
    }

    // This distance lets the uniform pressure offset advance the outgoing
    // waveform by exactly one retarded sample, including the periodic seam.
    let beta = 0.5 * (gas.gamma + 1.0);
    let station = gas.density * gas.sound_speed.powi(3) / (beta * offset * clock);
    let duct = cylinder(station);
    let base = march_lossless(&duct, &gas, &unbiased, clock, &[station], || false).unwrap();
    let shifted = march_lossless(&duct, &gas, &input, clock, &[station], || false).unwrap();
    for (i, &p) in shifted.stations[0].pressure_pa.iter().enumerate() {
        assert!((p - offset - base.stations[0].pressure_pa[(i + 1) % n]).abs() < 3e-10);
    }
}

#[test]
fn burgers_refusals() {
    let gas = air();
    let duct = cylinder(1.0);
    assert!(
        march_lossless(
            &duct,
            &gas,
            &[0.0, 1.0, f64::NAN, 0.0],
            4000.0,
            &[0.0],
            || false
        )
        .is_err()
    );
    assert!(march_lossless(&duct, &gas, &[0.0; 4], 4000.0, &[0.0, 0.0], || false).is_err());
    assert!(march_lossless(&duct, &gas, &[0.0; 4], 4000.0, &[1.01], || false).is_err());
    let jump = Duct {
        segments: vec![
            Segment::Cylinder {
                radius: 0.01,
                length: 1.0,
            },
            Segment::Cylinder {
                radius: 0.02,
                length: 1.0,
            },
        ],
    };
    assert!(march_lossless(&jump, &gas, &[0.0; 4], 4000.0, &[0.0], || false).is_err());
    let mut calls = 0;
    let stopped = march_lossless(&duct, &gas, &[0.0; 4], 4000.0, &[0.0, 0.1], || {
        calls += 1;
        calls >= 2
    });
    assert_eq!(stopped, Err(DuctError::Cancelled { completed_steps: 1 }));
    let n = 8192;
    let distance = 10.0 * shock_distance(&gas);
    assert_eq!(
        march_lossless(
            &cylinder(distance),
            &gas,
            &inlet(n),
            n as f64 * FREQUENCY,
            &[distance],
            || false
        ),
        Err(DuctError::BadParameter {
            what: "Burgers post-shock interval work limit exceeded"
        })
    );
}

#[test]
#[ignore = "explicit optimized DG overlap qualification"]
fn nl_dg_matches_burgers_one_way() {
    use crate::dg::{DgBoundary, DgDuct, DgMesh, nonlinear::IsentropicBoundary};

    const LENGTH: f64 = 1.6;
    const PROBE: f64 = 0.4;
    const DRIVE: f64 = 400.0;
    // At 96 elements the resting subcell clock admits at most 0.971 us.
    // Leave room for the driven wave speed on the finest spatial rung.
    const TICKS: usize = 1280;
    const PERIOD: f64 = 1.0 / FREQUENCY;
    const DT: f64 = PERIOD / TICKS as f64;
    const OMEGA: f64 = TAU * FREQUENCY;

    let gas = air();
    let duct = cylinder(LENGTH);
    let delay = PROBE / gas.sound_speed;
    let first_tick = ((3.0 * PERIOD + delay) / DT).ceil() as usize;
    let last_tick = first_tick + TICKS - 1;
    // The ±1.05c bound encloses the finite-amplitude characteristic speeds
    // at this drive. The final probe sample precedes any outlet reflection.
    assert!(last_tick as f64 * DT < (2.0 * LENGTH - PROBE) / (1.05 * gas.sound_speed));
    let times: Vec<_> = (first_tick..=last_tick).map(|k| k as f64 * DT).collect();

    let run_dg = |elements: usize, substeps: usize| {
        let source = DgDuct::new(
            &duct,
            &gas,
            DgMesh { elements, order: 4 },
            DgBoundary::Matched,
            DgBoundary::Matched,
        )
        .unwrap();
        let mut dg = source.nonlinear_isentropic(None).unwrap();
        let node = dg
            .positions_m()
            .iter()
            .position(|x| (x - PROBE).abs() < 1e-13)
            .unwrap();
        let dt = DT / substeps as f64;
        let mut pressure = Vec::with_capacity(TICKS);
        for step in 0..last_tick * substeps {
            let t = (step as f64 + 0.5) * dt;
            let fade = (t / (2.0 * PERIOD)).min(1.0);
            let drive = DRIVE * (0.5 - 0.5 * det::cos(PI * fade)) * det::sin(OMEGA * t);
            dg.step(
                dt,
                [
                    IsentropicBoundary::IncomingPressurePa(drive),
                    IsentropicBoundary::Matched,
                ],
            )
            .unwrap_or_else(|e| panic!("mesh {elements}, clock {dt:e}, step {step}: {e}"));
            let accepted = step + 1;
            if accepted % substeps == 0 && accepted / substeps >= first_tick {
                pressure.push(dg.sample(node).unwrap().0);
            }
        }
        assert_eq!(pressure.len(), TICKS);
        pressure
    };

    let sample_burgers = |n: usize| {
        let input: Vec<_> = (0..n)
            .map(|j| DRIVE * det::sin(TAU * j as f64 / n as f64))
            .collect();
        let rate = n as f64 * FREQUENCY;
        let trace = march_lossless(&duct, &gas, &input, rate, &[PROBE], || false).unwrap();
        assert_eq!(trace.shock_distance_m, None);
        let station = &trace.stations[0];
        times
            .iter()
            .map(|&t| {
                let tick = ((t - station.linear_delay_s) * rate).rem_euclid(n as f64);
                let j = tick.floor() as usize;
                let a = station.pressure_pa[j % n];
                let b = station.pressure_pa[(j + 1) % n];
                (b - a).mul_add(tick - j as f64, a)
            })
            .collect::<Vec<_>>()
    };

    // A pressure characteristic of the full right-going isentropic Euler
    // simple wave travels at c(p) + u(p). This independent inversion measures
    // the model difference from truncating the travel time at first order.
    let euler = |time: f64| {
        let gamma = gas.gamma;
        let exponent = (gamma - 1.0) / (2.0 * gamma);
        let speed = |p: f64| {
            let sound_shift = det::expm1(exponent * det::ln(1.0 + p / gas.pressure));
            gas.sound_speed * (1.0 + (gamma + 1.0) / (gamma - 1.0) * sound_shift)
        };
        assert!(speed(-DRIVE) > 0.95 * gas.sound_speed && speed(DRIVE) < 1.05 * gas.sound_speed);
        let mut low = time - PROBE / (0.95 * gas.sound_speed);
        let mut high = time - PROBE / (1.05 * gas.sound_speed);
        for _ in 0..56 {
            let foot = low + 0.5 * (high - low);
            let pressure = DRIVE * det::sin(OMEGA * foot);
            if foot + PROBE / speed(pressure) < time {
                low = foot;
            } else {
                high = foot;
            }
        }
        DRIVE * det::sin(OMEGA * (low + 0.5 * (high - low)))
    };
    let gap = |a: &[f64], b: &[f64]| {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    };

    let coarse = run_dg(24, 1);
    let medium = run_dg(48, 1);
    let fine = run_dg(96, 1);
    let half_clock = run_dg(96, 2);
    let burgers_coarse = sample_burgers(2048);
    let burgers = sample_burgers(8192);
    let exact: Vec<_> = times.into_iter().map(euler).collect();
    let coarse_h_gap = gap(&coarse, &medium);
    let fine_h_gap = gap(&medium, &fine);
    let dg_clock_gap = gap(&fine, &half_clock);
    let burgers_clock_gap = gap(&burgers_coarse, &burgers);
    let model_gap = gap(&burgers, &exact);
    let dg_error = gap(&half_clock, &exact);
    let overlap = gap(&half_clock, &burgers);
    let dg_budget = 2.0 * (fine_h_gap + dg_clock_gap);
    let tolerance = model_gap + dg_budget + 2.0 * burgers_clock_gap;
    println!(
        "{{\"case\":\"nl_dg_matches_burgers_one_way\",\"inputs\":\"analytic 400 Pa 1 kHz cylinder\",\"samples\":{TICKS},\"x_m\":{PROBE},\"coarse_h_gap_pa\":{coarse_h_gap:e},\"fine_h_gap_pa\":{fine_h_gap:e},\"dg_clock_gap_pa\":{dg_clock_gap:e},\"burgers_clock_gap_pa\":{burgers_clock_gap:e},\"model_gap_pa\":{model_gap:e},\"dg_error_pa\":{dg_error:e},\"err\":{overlap:e},\"tol\":{tolerance:e}}}"
    );
    assert!(fine_h_gap > 0.0 && fine_h_gap < coarse_h_gap);
    assert!(dg_error <= dg_budget && overlap <= tolerance);
    assert!(overlap <= 1e-3 * DRIVE);
}
