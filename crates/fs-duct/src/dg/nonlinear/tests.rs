use super::*;
use crate::dg::{DgBoundary, DgMesh};
use crate::{Duct, Segment};
use fs_material::gas::GasSpec;
use std::time::Instant;

fn air() -> GasState {
    GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101_325.0).unwrap()
}

fn mesh(segment: Segment, gas: &GasState, elements: usize, order: usize) -> DgDuct<GasState> {
    DgDuct::new(
        &Duct {
            segments: vec![segment],
        },
        gas,
        DgMesh { elements, order },
        DgBoundary::Closed,
        DgBoundary::Closed,
    )
    .unwrap()
}

#[test]
fn nl_dg_entropy_inequality() {
    let gas = air();
    let duct = mesh(
        Segment::Cone {
            inlet_radius: 0.007,
            outlet_radius: 0.017,
            length: 0.3,
        },
        &gas,
        10,
        3,
    );
    let capture = IsentropicShockCapture {
        minimum_signal_pa: 0.0,
        start: 1e-9,
        full: 2e-8,
        maximum_blend: 0.4,
        maximum_saturated_fraction: 1.0,
    };
    let mut dg = duct.nonlinear_isentropic(Some(capture)).unwrap();
    let closed = [IsentropicBoundary::Closed; 2];
    for _ in 0..3 {
        let report = dg.step(1e-6, closed).unwrap();
        assert_eq!(report.maximum_relative_residual, 0.0);
        assert!(dg.state.iter().all(|&state| state == State::default()));
    }
    for (i, state) in dg.state.iter_mut().enumerate() {
        let x = dg.position[i] / duct.total_length();
        state.density = 0.007 * det::cos(core::f64::consts::TAU * x);
        state.momentum = 0.003 * det::sin(core::f64::consts::TAU * x);
    }
    let mut dissipated = 0.0;
    let mut maximum_residual: f64 = 0.0;
    for _ in 0..30 {
        let row = dg.step(1e-6, closed).unwrap();
        assert_eq!(row.boundary_energy_j, 0.0);
        assert!(row.interface_dissipation_j >= 0.0 && row.subcell_dissipation_j >= 0.0);
        dissipated += row.subcell_dissipation_j;
        maximum_residual = maximum_residual.max(row.maximum_relative_residual);
    }
    assert!(dissipated > 0.0);
    assert!(maximum_residual <= ENTROPY_TOLERANCE);
    println!(
        "{{\"case\":\"nl_dg_entropy_inequality\",\"inputs\":\"analytic tapered duct\",\"steps\":30,\"observed\":{maximum_residual:e},\"tol\":{ENTROPY_TOLERANCE:e},\"subcell_loss_j\":{dissipated:e},\"verdict\":\"pass\"}}"
    );
}

#[test]
fn nl_dg_positivity_refusal_and_repeat() {
    let gas = air();
    let duct = mesh(
        Segment::Cylinder {
            radius: 0.009,
            length: 0.3,
        },
        &gas,
        8,
        3,
    );
    let mut a = duct.nonlinear_isentropic(None).unwrap();
    let mut b = duct.nonlinear_isentropic(None).unwrap();
    let drive = [
        IsentropicBoundary::IncomingPressurePa(40.0),
        IsentropicBoundary::Matched,
    ];
    for _ in 0..8 {
        assert_eq!(a.step(1e-6, drive).unwrap(), b.step(1e-6, drive).unwrap());
    }
    assert_eq!(a.state, b.state);
    let outside = [
        IsentropicBoundary::IncomingPressurePa(-2.0 * gas.pressure),
        IsentropicBoundary::Matched,
    ];
    assert_eq!(
        a.step(1e-6, outside),
        Err(IsentropicDgError::Node {
            element: 0,
            node: 0
        })
    );
    assert_eq!(a.state, b.state);
    assert!(matches!(
        a.step(1.0, drive),
        Err(IsentropicDgError::Clock { .. })
    ));
    assert_eq!(a.state, b.state);
}

fn peak_compression_slope(values: &[f64], dt: f64) -> f64 {
    values
        .windows(5)
        .map(|p| (8.0 * (p[3] - p[1]) - (p[4] - p[0])) / (12.0 * dt))
        .fold(0.0, f64::max)
}

#[test]
#[ignore = "explicit optimized shock-distance qualification"]
fn nl_dg_shock_distance() {
    const FREQUENCY: f64 = 1000.0;
    const AMPLITUDE: f64 = 2000.0;
    const TOLERANCE: f64 = 0.01;
    const ORDER: usize = 4;
    let gas = air();
    let omega = core::f64::consts::TAU * FREQUENCY;
    let beta = 0.5 * (gas.gamma + 1.0);
    let oracle = gas.density * gas.sound_speed.powi(3) / (beta * omega * AMPLITUDE);
    let period = 1.0 / FREQUENCY;
    let length = 1.2 * oracle;
    let capture = IsentropicShockCapture {
        minimum_signal_pa: 0.2,
        // Degree-scaled highest-mode threshold. At p=4, a resolved smooth
        // wave should remain below this sensor until its front steepens.
        start: 0.5 / (ORDER as f64).powi(4),
        full: 2.0 / (ORDER as f64).powi(4),
        maximum_blend: 1.0,
        maximum_saturated_fraction: 0.25,
    };
    let mut errors = Vec::new();
    let mut estimates = Vec::new();
    for elements in [48, 80, 128, 192] {
        let started = Instant::now();
        let duct = mesh(
            Segment::Cylinder {
                radius: 0.01,
                length,
            },
            &gas,
            elements,
            ORDER,
        );
        let mut dg = duct.nonlinear_isentropic(Some(capture)).unwrap();
        let dt = 0.28 * dg.minimum_subcell_length / gas.sound_speed;
        // Match the existing nonlinear-bore control's 0.05 m and 1.30 m
        // pre-shock interval. Late pre-shock peak slopes require high
        // harmonics well beyond the coarse mesh's spatial resolution.
        let probes: Vec<_> = [0.05, 0.25, 0.45, 0.65, 0.90, 1.30]
            .into_iter()
            .map(|position| {
                (0..elements)
                    .map(|i| i * (ORDER + 1) + ORDER / 2)
                    .min_by(|&i, &j| {
                        (dg.position[i] - position)
                            .abs()
                            .total_cmp(&(dg.position[j] - position).abs())
                    })
                    .unwrap()
            })
            .collect();
        let start: Vec<_> = probes
            .iter()
            .map(|&i| dg.position[i] / gas.sound_speed + 2.0 * period)
            .collect();
        let mut traces = vec![Vec::new(); probes.len()];
        let mut maximum_blend: f64 = 0.0;
        let mut subcell_loss = 0.0;
        let mut maximum_residual: f64 = 0.0;
        let mut downstream_blend: f64 = 0.0;
        let mut probe_blend = vec![0.0_f64; probes.len()];
        let end = length / gas.sound_speed + 3.0 * period;
        let steps = (end / dt).ceil() as usize;
        for step in 0..steps {
            let t = (step as f64 + 0.5) * dt;
            let fade = (t / (2.0 * period)).min(1.0);
            let amplitude = AMPLITUDE * (0.5 - 0.5 * det::cos(core::f64::consts::PI * fade));
            let p = amplitude * det::sin(omega * t);
            let row = dg
                .step(
                    dt,
                    [
                        IsentropicBoundary::IncomingPressurePa(p),
                        IsentropicBoundary::Matched,
                    ],
                )
                .unwrap_or_else(|e| panic!("mesh {elements}, step {step}, time {t:e}: {e}"));
            maximum_blend = maximum_blend.max(row.maximum_blend);
            maximum_residual = maximum_residual.max(row.maximum_relative_residual);
            subcell_loss += row.subcell_dissipation_j;
            for (i, &blend) in dg.blend.iter().enumerate() {
                if dg.position[i * (ORDER + 1)] > 1.05 * oracle
                    && t > 2.0 * period + oracle / gas.sound_speed
                {
                    downstream_blend = downstream_blend.max(blend);
                }
            }
            for k in 0..probes.len() {
                let sample_time = (step + 1) as f64 * dt;
                if sample_time >= start[k] && sample_time < start[k] + period {
                    traces[k].push(dg.sample(probes[k]).unwrap().0);
                    probe_blend[k] = probe_blend[k].max(dg.blend[probes[k] / (ORDER + 1)]);
                }
            }
        }

        // The pre-shock characteristic has reciprocal compression slope
        // linear in distance. Fit its zero intercept, independently of the
        // capturing indicator, before testing that the downstream front
        // actually activates the dissipative subcells.
        let xs: Vec<_> = probes.iter().map(|&i| dg.position[i]).collect();
        let ys: Vec<_> = traces
            .iter()
            .map(|trace| peak_compression_slope(trace, dt).recip())
            .collect();
        let count = xs.len() as f64;
        let x_mean = xs.iter().sum::<f64>() / count;
        let y_mean = ys.iter().sum::<f64>() / count;
        let slope = xs
            .iter()
            .zip(&ys)
            .map(|(x, y)| (x - x_mean) * (y - y_mean))
            .sum::<f64>()
            / xs.iter().map(|x| (x - x_mean).powi(2)).sum::<f64>();
        let observed = x_mean - y_mean / slope;
        let error = (observed / oracle - 1.0).abs();
        println!(
            "stations_m={xs:?} slopes_pa_s={:?} probe_blend={probe_blend:?}",
            ys.iter().map(|slope| slope.recip()).collect::<Vec<_>>()
        );
        println!(
            "{{\"case\":\"nl_dg_shock_distance\",\"inputs\":\"analytic 2 kPa 1 kHz cylinder\",\"axis\":\"h\",\"rung\":{elements},\"order\":{ORDER},\"steps\":{steps},\"dt_s\":{dt:e},\"observed_m\":{observed:e},\"oracle_m\":{oracle:e},\"err\":{error:e},\"tol\":{TOLERANCE:e},\"maximum_blend\":{maximum_blend:e},\"downstream_blend\":{downstream_blend:e},\"entropy_residual\":{maximum_residual:e},\"subcell_loss_j\":{subcell_loss:e},\"elapsed_s\":{:.3},\"verdict\":\"{}\"}}",
            started.elapsed().as_secs_f64(),
            if error <= TOLERANCE { "pass" } else { "fail" },
        );
        assert!(observed.is_finite());
        if elements >= 128 {
            assert!(
                slope < 0.0,
                "fine-grid reciprocal compression slope does not steepen"
            );
            assert!(probe_blend.iter().all(|&blend| blend == 0.0));
        }
        assert!(downstream_blend > 0.0 && subcell_loss > 0.0);
        errors.push(error);
        estimates.push(observed);
    }
    assert!(
        errors[2..].iter().all(|&error| error <= TOLERANCE),
        "shock-distance errors {errors:?}"
    );
    assert!(
        (estimates[3] - estimates[2]).abs() <= 0.5 * TOLERANCE * oracle,
        "unresolved h ladder {estimates:?}"
    );
}

#[test]
#[ignore = "explicit optimized smooth-order qualification"]
fn nl_dg_manufactured_order() {
    use fs_mms::{LadderSide, OrderGate, RefinementLadder};

    const LENGTH: f64 = 0.60;
    const END: f64 = 0.00025;
    const ORDER: usize = 3;

    // The left-going invariant is constant. Each right-going characteristic
    // retains its initial state and moves at c(rho) + u(rho).
    fn initial(position: f64, gamma: f64) -> (State, f64) {
        let phase = (position - 0.12) / 0.27;
        let density = if (0.0..1.0).contains(&phase) {
            0.01 * det::sin(core::f64::consts::PI * phase).powi(8)
        } else {
            0.0
        };
        let sound_shift = det::expm1(0.5 * (gamma - 1.0) * det::ln(1.0 + density));
        let velocity = 2.0 * sound_shift / (gamma - 1.0);
        (
            State {
                density,
                momentum: (1.0 + density) * velocity,
            },
            1.0 + sound_shift + velocity,
        )
    }

    fn solution(position: f64, gamma: f64, sound: f64) -> State {
        // The clock stops before characteristic crossing or wall reflection.
        let mut lower = position - 2.0 * sound * END;
        let mut upper = position;
        for _ in 0..54 {
            let foot = lower + 0.5 * (upper - lower);
            let (_, speed) = initial(foot, gamma);
            if foot + speed * sound * END < position {
                lower = foot;
            } else {
                upper = foot;
            }
        }
        initial(lower + 0.5 * (upper - lower), gamma).0
    }

    fn field_gap(
        numerical: &[State],
        reference: impl Iterator<Item = State>,
        volumes: &[f64],
    ) -> f64 {
        let sum: f64 = numerical
            .iter()
            .zip(reference)
            .zip(volumes)
            .map(|((&state, exact), &volume)| {
                let difference = state.difference(exact);
                volume * difference.dot(difference)
            })
            .sum();
        det::sqrt(sum / volumes.iter().sum::<f64>())
    }

    fn run(elements: usize, steps: usize) -> (Vec<State>, Vec<f64>, f64) {
        let gas = air();
        let duct = mesh(
            Segment::Cylinder {
                radius: 0.01,
                length: LENGTH,
            },
            &gas,
            elements,
            ORDER,
        );
        let capture = IsentropicShockCapture {
            minimum_signal_pa: 5.0,
            start: 0.015,
            full: 0.04,
            maximum_blend: 1.0,
            maximum_saturated_fraction: 1.0,
        };
        let mut dg = duct.nonlinear_isentropic(Some(capture)).unwrap();
        let gamma = dg.gas.gamma;
        let sound = dg.gas.sound;
        for (state, &position) in dg.state.iter_mut().zip(&dg.position) {
            *state = initial(position, gamma).0;
        }
        let mut max_blend = 0.0_f64;
        let closed = [IsentropicBoundary::Closed; 2];
        for _ in 0..steps {
            let row = dg.step(END / steps as f64, closed).unwrap();
            max_blend = max_blend.max(row.maximum_blend);
        }
        let error = field_gap(
            &dg.state,
            dg.position.iter().map(|&x| solution(x, gamma, sound)),
            &dg.volume,
        );
        println!(
            "{{\"case\":\"nl_dg_manufactured_order\",\"inputs\":\"analytic compact isentropic simple wave\",\"axis\":\"h\",\"rung\":{elements},\"order\":{ORDER},\"steps\":{steps},\"err\":{error:e},\"maximum_blend\":{max_blend:e}}}"
        );
        assert_eq!(max_blend, 0.0, "smooth wave activated shock capture");
        (dg.state, dg.volume, error)
    }

    let (coarse, medium, fine) = (48, 72, 96);
    let steps = 4000;
    let (_, _, coarse_error) = run(coarse, steps);
    let (_, _, medium_error) = run(medium, steps);
    let (field, volume, fine_error) = run(fine, steps);
    let (half_step_field, _, _) = run(fine, steps * 2);
    let clock_gap = field_gap(&field, half_step_field.into_iter(), &volume);
    println!("fine mesh half-clock gap={clock_gap:e}");
    assert!(clock_gap < 0.1 * fine_error, "clock contaminates h ladder");
    let ladder = RefinementLadder::new(
        [coarse, medium, fine].map(|n| LENGTH / n as f64).to_vec(),
        vec![coarse_error, medium_error, fine_error],
    )
    .unwrap();
    let verdict = OrderGate {
        theoretical: (ORDER + 1) as f64,
    }
    .check("nl_dg_manufactured_order", LadderSide::Primal, &ladder)
    .unwrap();
    println!("{}", verdict.json_line(true));
}
