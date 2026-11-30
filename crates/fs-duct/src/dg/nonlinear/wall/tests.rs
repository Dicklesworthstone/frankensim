use super::*;
use crate::dg::nonlinear::{IsentropicBoundary, IsentropicDg, log_near_one};
use crate::dg::{DgBoundary, DgMesh, DgState, DgWallResolution, gauss_legendre_rule};
use crate::{Duct, Segment};
use fs_material::gas::GasSpec;

const LENGTH: f64 = 0.12;
const CLOSED: [IsentropicBoundary; 2] = [IsentropicBoundary::Closed; 2];

fn duct(segment: Segment, elements: usize, order: usize) -> DgDuct<GasState> {
    let gas = GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101_325.0).unwrap();
    DgDuct::new(
        &Duct {
            segments: vec![segment],
        },
        &gas,
        DgMesh { elements, order },
        DgBoundary::Closed,
        DgBoundary::Closed,
    )
    .unwrap()
}

fn cylinder(elements: usize, order: usize) -> DgDuct<GasState> {
    duct(
        Segment::Cylinder {
            radius: 0.001,
            length: LENGTH,
        },
        elements,
        order,
    )
}

fn uniform_wall(elements: usize, order: usize) -> DgDuct<GasState> {
    cylinder(elements, order)
        .with_viscothermal(19, [20.0, 20_000.0], 1e-4)
        .unwrap()
}

fn tapered_wall(elements: usize, order: usize) -> DgDuct<GasState> {
    duct(
        Segment::Cone {
            inlet_radius: 0.001,
            outlet_radius: 0.002,
            length: LENGTH,
        },
        elements,
        order,
    )
    .with_spatial_viscothermal(DgWallResolution {
        poles_per_field: 19,
        quadrature_points: 5,
        band_rad_s: [20.0, 20_000.0].map(|f| f * core::f64::consts::TAU),
        maximum_relative_error: 1e-4,
    })
    .unwrap()
}

fn from_linear_nodes(dg: &mut IsentropicDg, reference: &DgState) {
    for (i, state) in dg.state.iter_mut().enumerate() {
        let gauge = reference.pressure()[i];
        let velocity = reference.volume_flow()[i] / (dg.gas.sound * dg.area[i]);
        let density =
            det::expm1(log_near_one(dg.gas.gamma * gauge / dg.gas.pressure_scale) / dg.gas.gamma);
        *state = State {
            density,
            momentum: (1.0 + density) * velocity,
        };
    }
}

fn independent_wall_integral(dg: &IsentropicDg, old: &[f64], dt: f64) -> f64 {
    let wall = dg.wall.as_ref().unwrap();
    let (points, weights) = gauss_legendre_rule(8);
    let mut integral = 0.0;
    for channel in &wall.channels {
        let start = channel.first_node;
        let x: f64 = channel
            .projection
            .iter()
            .enumerate()
            .map(|(i, weight)| weight * channel.field.coordinate(&dg.gradient[start + i]))
            .sum();
        for i in channel.arms.clone() {
            let arm = &wall.arms[i];
            let initial = arm.gain_root * x - arm.rate_root * old[i];
            // Evaluate the memory trajectory itself at independent quadrature
            // times, resolving the fast boundary layer geometrically.
            let mut left = 0.0;
            for panel in 1..=16 {
                let right = dt * 2.0_f64.powi(panel - 16);
                let half_width = 0.5 * (right - left);
                for (&point, &weight) in points.iter().zip(&weights) {
                    let t = left + half_width * (1.0 + point);
                    let y = old[i] + (initial / arm.rate_root) * (-det::expm1(-arm.rate * t));
                    let slip = arm.gain_root * x - arm.rate_root * y;
                    integral += (half_width * weight) * slip * slip;
                }
                left = right;
            }
        }
        integral += dt * channel.drag * x * x;
    }
    dg.gas.pressure_scale * integral
}

#[test]
fn nl_dg_wall_energy_balance() {
    for (name, source) in [
        ("uniform", uniform_wall(2, 3)),
        ("spatial", tapered_wall(2, 3)),
    ] {
        for dt in [0.5e-6, 1e-6, 2e-6] {
            let mut dg = source.nonlinear_isentropic(None).unwrap();
            assert_eq!(
                dg.wall_memory_dofs(),
                source.total_dofs() - 2 * source.field_dofs()
            );
            let initial = source.project_initial_state(
                |x| 80.0 * det::cos(core::f64::consts::PI * x / LENGTH),
                |x| 3e-7 * det::sin(core::f64::consts::PI * x / LENGTH),
            );
            from_linear_nodes(&mut dg, &initial);
            let (mut worst, mut worst_loss, mut missing_wall) = (0.0_f64, 0.0_f64, 0.0_f64);
            for i in 0..16 {
                let old = dg.wall.as_ref().unwrap().accepted.clone();
                let before = dg.stored_energy_j();
                let drive = IsentropicBoundary::IncomingPressurePa(65.0 + i as f64);
                let row = dg.step(dt, [drive, IsentropicBoundary::Closed]).unwrap();
                let loss = independent_wall_integral(&dg, &old, dt);
                assert!(
                    loss > 0.0 && row.wall_dissipation_j > 0.0 && dg.wall_stored_energy_j() > 0.0
                );
                let change = dg.stored_energy_j() - before;
                let numerical = row.interface_dissipation_j + row.subcell_dissipation_j;
                let unaccounted = change - row.boundary_energy_j + numerical;
                let scale = before.max(dg.stored_energy_j())
                    + row.boundary_energy_j.abs()
                    + numerical
                    + loss;
                worst = worst.max((unaccounted + loss).abs() / scale);
                missing_wall = missing_wall.max(unaccounted.abs() / scale);
                worst_loss = worst_loss.max((row.wall_dissipation_j / loss - 1.0).abs());
            }
            println!(
                "{{\"case\":\"nl_dg_wall_energy_balance\",\"wall\":\"{name}\",\"dt_s\":{dt:e},\"steps\":16,\"memory\":{},\"error\":{worst:e},\"wall_loss_error\":{worst_loss:e},\"without_wall\":{missing_wall:e},\"tol\":1e-12}}",
                dg.wall_memory_dofs()
            );
            assert!(worst <= 1e-12 && worst_loss <= 1e-12);
            assert!(missing_wall > 1e-5);
            let before = dg.stored_energy_j();
            let wall_before = dg.wall.as_ref().unwrap().accepted.clone();
            assert!(dg.step(1.0, CLOSED).is_err());
            assert_eq!(dg.stored_energy_j(), before);
            assert_eq!(dg.wall.as_ref().unwrap().accepted, wall_before);
        }
    }
}

fn standing_state(source: &DgDuct<GasState>, amplitude: f64) -> DgState {
    source.project_initial_state(
        |x| amplitude * det::cos(core::f64::consts::PI * x / LENGTH),
        |_| 0.0,
    )
}

#[derive(Clone, Copy, Default)]
struct LimitError {
    normalized: f64,
    pressure_pa: f64,
    loss_j: f64,
}

fn run_linear_limit(source: &DgDuct<GasState>, clocks: &[usize]) -> (Vec<LimitError>, Vec<f64>) {
    let interval = 16e-6;
    // This is the original .84 complete augmented exponential, using its
    // sparse action on the unchanged generator for the whole trajectory.
    // Even 120 times the action tolerance at one pascal is far below the
    // 1e-8 gate in coordinates scaled by the reference pressure and speed.
    let linear_substeps = 8;
    let linear_step = source
        .build_krylov_propagator(interval / f64::from(linear_substeps), 2e-12)
        .unwrap();
    let mut reference = standing_state(source, 1.0);
    let mut solvers: Vec<_> = clocks
        .iter()
        .map(|_| {
            let mut dg = source.nonlinear_isentropic(None).unwrap();
            from_linear_nodes(&mut dg, &reference);
            dg
        })
        .collect();
    let mut errors = vec![LimitError::default(); clocks.len()];
    let mut clock_gaps = vec![0.0_f64; clocks.len() - 1];
    for _ in 0..15 {
        for _ in 0..linear_substeps {
            linear_step.step(&mut reference, &[]).unwrap();
        }
        linear_step.sync_nodal(&mut reference).unwrap();
        for ((dg, &substeps), error) in solvers.iter_mut().zip(clocks).zip(&mut errors) {
            let dt = interval / substeps as f64;
            for _ in 0..substeps {
                error.loss_j += dg.step(dt, CLOSED).unwrap().wall_dissipation_j;
            }
            for i in 0..dg.position.len() {
                let (p, u) = dg.sample(i).unwrap();
                let pressure_gap = (p - reference.pressure()[i]).abs();
                let linear_u = reference.volume_flow()[i] / dg.area[i];
                error.pressure_pa = error.pressure_pa.max(pressure_gap);
                error.normalized = error
                    .normalized
                    .max(pressure_gap / dg.gas.pressure_scale)
                    .max((u - linear_u).abs() / dg.gas.sound);
            }
        }
        // Compare adjacent clocks directly on the same grid to isolate
        // temporal convergence from the two DG spatial operators' bias.
        for (pair, gap) in solvers.windows(2).zip(&mut clock_gaps) {
            let (a, b) = (&pair[0], &pair[1]);
            for i in 0..a.position.len() {
                let (p_a, u_a) = a.sample(i).unwrap();
                let (p_b, u_b) = b.sample(i).unwrap();
                *gap = gap
                    .max((p_a - p_b).abs() / a.gas.pressure_scale)
                    .max((u_a - u_b).abs() / a.gas.sound);
            }
        }
    }
    assert!(errors.iter().all(|error| error.loss_j > 0.0));
    (errors, clock_gaps)
}

fn quadratic_response(source: &DgDuct<GasState>, amplitude: f64) -> f64 {
    let mut positive = source.nonlinear_isentropic(None).unwrap();
    let mut negative = source.nonlinear_isentropic(None).unwrap();
    from_linear_nodes(&mut positive, &standing_state(source, amplitude));
    from_linear_nodes(&mut negative, &standing_state(source, -amplitude));
    let mut maximum: f64 = 0.0;
    for _ in 0..300 {
        positive.step(0.4e-6, CLOSED).unwrap();
        negative.step(0.4e-6, CLOSED).unwrap();
        for i in 0..positive.position.len() {
            // The even component cancels the full linear response, including
            // the linear wall and spatial errors, without subtracting a second
            // approximate trajectory as the amplitude tends to zero.
            let even_pressure =
                0.5 * (positive.sample(i).unwrap().0 + negative.sample(i).unwrap().0);
            maximum = maximum.max(even_pressure.abs());
        }
    }
    maximum
}

#[test]
fn nl_dg_small_amplitude_reduces_to_linear() {
    check_linear_limit("uniform", uniform_wall);
    check_linear_limit("spatial", tapered_wall);
}

fn check_linear_limit(wall: &str, make: fn(usize, usize) -> DgDuct<GasState>) {
    const TOL: f64 = 1e-8;
    let sources = [2, 4, 8].map(|elements| make(elements, 4));
    let clocks = [20, 40, 80];
    let (fine, clock_gaps) = run_linear_limit(&sources[2], &clocks);
    let coarse = run_linear_limit(&sources[0], &[40]).0[0];
    let middle = run_linear_limit(&sources[1], &[40]).0[0];
    let h = [coarse, middle, fine[1]];
    for (source, metrics) in sources.iter().zip(h) {
        let elements = source.mesh().elements;
        let LimitError {
            normalized: error,
            pressure_pa,
            loss_j: loss,
        } = metrics;
        println!(
            "{{\"case\":\"nl_dg_one_pascal_limit\",\"wall\":\"{wall}\",\"axis\":\"h\",\"rung\":{elements},\"error\":{error:e},\"pressure_error_pa\":{pressure_pa:e},\"wall_loss_j\":{loss:e},\"tol\":{TOL:e}}}"
        );
    }
    assert!(h.windows(2).all(|e| e[1].normalized < e[0].normalized));
    assert!(h[2].normalized <= TOL);
    for (substeps, metrics) in clocks.into_iter().zip(fine) {
        let LimitError {
            normalized: error,
            pressure_pa,
            loss_j: loss,
        } = metrics;
        println!(
            "{{\"case\":\"nl_dg_one_pascal_limit\",\"wall\":\"{wall}\",\"axis\":\"dt\",\"rung\":{substeps},\"error\":{error:e},\"pressure_error_pa\":{pressure_pa:e},\"wall_loss_j\":{loss:e},\"tol\":{TOL:e}}}"
        );
        assert!(error <= TOL, "{wall} clock substeps {substeps}: {error:e}");
    }
    println!(
        "{{\"case\":\"nl_dg_one_pascal_clock_refinement\",\"wall\":\"{wall}\",\"adjacent_gaps\":{clock_gaps:?}}}"
    );
    assert!(clock_gaps[0] > clock_gaps[1] && clock_gaps[1] > 0.0);
    let even = [1.0, 0.5, 0.25].map(|amplitude| quadratic_response(&sources[2], amplitude));
    for pair in even.windows(2) {
        let ratio = pair[0] / pair[1];
        assert!((ratio / 4.0 - 1.0).abs() <= 0.02, "even pressures {even:?}");
    }
    println!(
        "{{\"case\":\"nl_dg_amplitude_quarters\",\"wall\":\"{wall}\",\"even_pressure_pa\":{even:?}}}"
    );
}
