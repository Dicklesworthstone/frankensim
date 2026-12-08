//! Coupled blade/wake advancement against independent momentum and work oracles.
//!
//! These native tests do not require the optional fs-ports component adapter.

use std::cell::Cell;

use fs_airscrew::dynamic_inflow::{CoupledRotorStep, UniformAxialInflow};
use fs_airscrew::{BladeStation, Refusal, Rotor, RotorInput, SectionRefusal};

const RADIUS: f64 = 1.1;
const RHO: f64 = 1.225;
const DEFAULT_HUB: f64 = 0.24;

fn rotor() -> Rotor {
    Rotor {
        radius_m: RADIUS,
        n_blades: 2,
        camber_ratio: 0.02,
        stations: [(0.3, 0.1, 0.6), (0.55, 0.15, 0.42), (0.8, 0.12, 0.32)]
            .map(|(r_over_r, chord_m, beta_rad)| BladeStation {
                r_over_r,
                chord_m,
                beta_rad,
            })
            .to_vec(),
    }
}

fn near(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
        "actual {actual:e}, expected {expected:e}, tolerance {tolerance:e}"
    );
}

fn disk_constants() -> (f64, f64) {
    (
        (8.0 / 3.0) * RHO * RADIUS.powi(3),
        2.0 * RHO * std::f64::consts::PI * RADIUS.powi(2),
    )
}

/// At zero spin every station is fully separated: alpha = beta - pi/2.
/// Direct normal-pressure projection gives T=-kt*(V+vi)^2 and Q=-kq*(V+vi)^2.
/// The explicit radial cells are [hub,.425], [.425,.675], [.675,1].
fn stopped_coefficients(geometry: &Rotor, hub: f64) -> (f64, f64) {
    let mut kt = 0.0;
    let mut kq = 0.0;
    for (station, width_ratio) in geometry.stations.iter().zip([0.425 - hub, 0.25, 0.325]) {
        assert!((station.beta_rad - std::f64::consts::FRAC_PI_2).abs() > 0.45);
        let area = f64::from(geometry.n_blades) * station.chord_m * width_ratio * RADIUS;
        let pressure = 0.5 * RHO * 1.98 * area;
        let radius = station.r_over_r * RADIUS;
        kt += pressure * station.beta_rad.cos().powi(2);
        kq += pressure * radius * station.beta_rad.cos() * station.beta_rad.sin();
    }
    (kt, kq)
}

/// Separable Riccati equation:
/// m*vi' = -(V+vi)*(kt*V+(kt+k)*vi).
/// For V>0, z=(vi-equilibrium)/(vi+V) decays as exp(-k*V*t/m).
fn stopped_solution(old: f64, axial: f64, time: f64, kt: f64) -> f64 {
    let (mass, flux_coefficient) = disk_constants();
    if axial == 0.0 {
        return old / (1.0 + (kt + flux_coefficient) * old * time / mass);
    }
    let equilibrium = -kt * axial / (kt + flux_coefficient);
    let z0 = (old - equilibrium) / (old + axial);
    let z = z0 * (-flux_coefficient * axial * time / mass).exp();
    (equilibrium + axial * z) / (1.0 - z)
}

/// Reconstruct all receipts from dimensional disk momentum and quadratic
/// storage, then close shaft/body/wake/heat work without trusting residual fields.
fn check_accounting(step: &CoupledRotorStep, old: f64, axial: f64, omega: f64, dt: f64) {
    let wake = step.inflow;
    let (mass, flux_coefficient) = disk_constants();
    let mid = 0.5 * (old + wake.induced_mps);
    let flux = flux_coefficient * mid * (axial + mid);
    let before = 0.5 * mass * old * old;
    let after = 0.5 * mass * wake.induced_mps * wake.induced_mps;
    let momentum = mass * (wake.induced_mps - old) - dt * step.thrust_n + dt * flux;
    let induced_work = dt * mid * step.thrust_n;
    let transport_work = dt * mid * flux;
    let energy = after - before - induced_work + transport_work;
    let impulse_scale = (mass * (wake.induced_mps - old))
        .abs()
        .max((dt * step.thrust_n).abs())
        .max((dt * flux).abs())
        .max(1.0);
    let work_scale = before
        .abs()
        .max(after.abs())
        .max(induced_work.abs())
        .max(transport_work.abs())
        .max(1.0);

    near(wake.midpoint_induced_mps, mid, 2.0e-14);
    near(wake.thrust_impulse_ns, dt * step.thrust_n, 2.0e-13);
    near(wake.transport_impulse_ns, dt * flux, 2.0e-13);
    near(wake.kinetic_before_j, before, 2.0e-13);
    near(wake.kinetic_after_j, after, 2.0e-13);
    near(wake.induced_work_j, induced_work, 2.0e-13);
    near(wake.transport_work_j, transport_work, 2.0e-13);
    near(wake.momentum_residual_ns, momentum, 2.0e-12);
    near(wake.energy_residual_j, energy, 2.0e-12);
    assert!(
        momentum.abs() < 2.0e-10 * impulse_scale,
        "momentum {momentum:e}"
    );
    assert!(
        energy.abs() < 2.0e-10 * work_scale,
        "wake energy {energy:e}"
    );

    let shaft_work = dt * omega * step.torque_nm;
    let axial_work = dt * axial * step.thrust_n;
    let profile_work = shaft_work - dt * (axial + mid) * step.thrust_n;
    let heat = profile_work + transport_work;
    let total_residual = shaft_work - axial_work - (after - before) - heat;
    let total_scale = work_scale
        .max(shaft_work.abs())
        .max(axial_work.abs())
        .max(heat.abs());
    assert!(
        profile_work >= -2.0e-11 * total_scale,
        "profile work {profile_work:e}"
    );
    assert!(heat >= -2.0e-11 * total_scale, "heat {heat:e}");
    assert!(
        total_residual.abs() < 2.0e-10 * total_scale,
        "total work {total_residual:e}"
    );
}

#[test]
fn stopped_rotor_coupled_transient_matches_riccati_with_second_order_refinement() {
    let model = UniformAxialInflow::new(RADIUS, RHO).unwrap();
    let geometry = rotor();
    let (kt, kq) = stopped_coefficients(&geometry, DEFAULT_HUB);
    let (_, flux_coefficient) = disk_constants();
    let axial = 6.0;
    let equilibrium = -kt * axial / (kt + flux_coefficient);
    assert!(equilibrium > -0.4 * axial && equilibrium < 0.0);
    let steady = model
        .step_rotor(&geometry, equilibrium, axial, 0.0, 0.05)
        .unwrap();
    near(steady.inflow.induced_mps, equilibrium, 2.0e-12);
    check_accounting(&steady, equilibrium, axial, 0.0, 0.05);

    let duration = 0.2;
    let exact = stopped_solution(0.0, axial, duration, kt);
    let mut errors = Vec::new();
    for count in [8, 16, 32] {
        let dt = duration / f64::from(count);
        let mut induced = 0.0;
        for _ in 0..count {
            let step = model
                .step_rotor(&geometry, induced, axial, 0.0, dt)
                .unwrap();
            check_accounting(&step, induced, axial, 0.0, dt);
            let throughflow = axial + step.inflow.midpoint_induced_mps;
            near(step.thrust_n, -kt * throughflow.powi(2), 3.0e-12);
            near(step.torque_nm, -kq * throughflow.powi(2), 3.0e-12);
            assert!(step.inflow.induced_mps < induced);
            assert!(step.inflow.induced_mps > equilibrium);
            induced = step.inflow.induced_mps;
        }
        errors.push((induced - exact).abs());
    }
    for pair in errors.windows(2) {
        let order_ratio = pair[0] / pair[1];
        assert!(
            (3.8..4.2).contains(&order_ratio),
            "Riccati errors {errors:?}"
        );
    }
    assert!(errors[2] < 1.5e-5, "Riccati errors {errors:?}");
}

#[test]
fn residual_wake_loads_unpowered_stationary_blades_and_closes_its_energy_loss() {
    let model = UniformAxialInflow::new(RADIUS, RHO).unwrap();
    let geometry = rotor();
    let (kt, kq) = stopped_coefficients(&geometry, DEFAULT_HUB);
    let old = 1.25;
    let dt = 0.04;
    let step = model.step_rotor(&geometry, old, 0.0, 0.0, dt).unwrap();
    let unloaded = model.step_held(old, 0.0, 0.0, dt).unwrap();
    let mid = step.inflow.midpoint_induced_mps;
    near(step.thrust_n, -kt * mid * mid, 3.0e-12);
    near(step.torque_nm, -kq * mid * mid, 3.0e-12);
    assert!(step.thrust_n < 0.0 && step.torque_nm < 0.0);
    assert!(step.inflow.induced_mps > 0.0);
    assert!(step.inflow.induced_mps < unloaded.induced_mps);
    assert!(step.inflow.kinetic_after_j < step.inflow.kinetic_before_j);
    check_accounting(&step, old, 0.0, 0.0, dt);

    // The continuous zero-incident-speed limit is rational decay, not an
    // unloaded wake: the blades add kt to the momentum-flux coefficient.
    let duration = 0.2;
    let mut induced = old;
    for _ in 0..32 {
        induced = model
            .step_rotor(&geometry, induced, 0.0, 0.0, duration / 32.0)
            .unwrap()
            .inflow
            .induced_mps;
    }
    near(induced, stopped_solution(old, 0.0, duration, kt), 2.0e-5);
}

#[test]
fn real_spinning_blades_relax_to_the_same_continuous_equilibrium_from_both_sides() {
    let model = UniformAxialInflow::new(RADIUS, RHO).unwrap();
    let geometry = rotor();
    let axial = 6.0;
    let omega = 80.0;

    // Independently bracket the continuous momentum balance. This is not the
    // annular BEMT equilibrium, whose radial and Prandtl closure is different.
    let mut lo = 0.0;
    let mut hi = 20.0;
    assert!(
        model
            .evaluate(&geometry, axial, lo, omega)
            .unwrap()
            .inflow
            .acceleration_mps2
            > 0.0
    );
    assert!(
        model
            .evaluate(&geometry, axial, hi, omega)
            .unwrap()
            .inflow
            .acceleration_mps2
            < 0.0
    );
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if model
            .evaluate(&geometry, axial, mid, omega)
            .unwrap()
            .inflow
            .acceleration_mps2
            > 0.0
        {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let equilibrium = 0.5 * (lo + hi);
    let evaluation = model
        .evaluate(&geometry, axial, equilibrium, omega)
        .unwrap();
    let (_, flux_coefficient) = disk_constants();
    assert!(evaluation.thrust_n > 0.0 && evaluation.torque_nm > 0.0);
    near(
        evaluation.thrust_n,
        flux_coefficient * equilibrium * (axial + equilibrium),
        2.0e-12,
    );
    let steady = model
        .step_rotor(&geometry, equilibrium, axial, omega, 0.03)
        .unwrap();
    near(steady.inflow.induced_mps, equilibrium, 2.0e-12);
    check_accounting(&steady, equilibrium, axial, omega, 0.03);

    for initial in [0.0, 1.5 * equilibrium] {
        let mut induced = initial;
        for _ in 0..24 {
            let step = model
                .step_rotor(&geometry, induced, axial, omega, 0.02)
                .unwrap();
            check_accounting(&step, induced, axial, omega, 0.02);
            let midpoint_loads = model
                .evaluate(&geometry, axial, step.inflow.midpoint_induced_mps, omega)
                .unwrap();
            near(step.thrust_n, midpoint_loads.thrust_n, 2.0e-13);
            near(step.torque_nm, midpoint_loads.torque_nm, 2.0e-13);
            assert!((step.inflow.induced_mps - equilibrium).abs() < (induced - equilibrium).abs());
            assert!((step.inflow.induced_mps - equilibrium) * (induced - equilibrium) > 0.0);
            induced = step.inflow.induced_mps;
        }
        assert!((induced - equilibrium).abs() < 0.05 * (initial - equilibrium).abs());
    }
}

/// Manufactured zero-profile-drag section with constant integrated thrust.
/// It chooses lift from force projection, independently of the wake solver.
struct ConstantThrust {
    geometry: Rotor,
    thrust_n: f64,
}

impl RotorInput for ConstantThrust {
    fn geometry(&self) -> &Rotor {
        &self.geometry
    }

    fn section_cl_cd(
        &self,
        index: usize,
        alpha: f64,
        density: f64,
        speed: f64,
    ) -> Result<(f64, f64), SectionRefusal> {
        let station = &self.geometry.stations[index];
        let phi = station.beta_rad - alpha;
        let active_span = RADIUS * (1.0 - DEFAULT_HUB);
        let projection = 0.5
            * density
            * speed
            * speed
            * f64::from(self.geometry.n_blades)
            * station.chord_m
            * phi.cos()
            * active_span;
        Ok((self.thrust_n / projection, 0.0))
    }
}

#[test]
fn constant_thrust_native_step_reduces_to_the_analytic_held_thrust_solution() {
    let model = UniformAxialInflow::new(RADIUS, RHO).unwrap();
    let omega = 80.0;
    for (old, axial, thrust, dt) in [
        (0.0, 0.0, 35.0, 0.04),
        (0.0, 6.0, 20.0, 0.03),
        (0.4, 6.0, -5.0, 0.02),
    ] {
        let input = ConstantThrust {
            geometry: rotor(),
            thrust_n: thrust,
        };
        let step = model.step_rotor(&input, old, axial, omega, dt).unwrap();
        let held = model.step_held(old, axial, thrust, dt).unwrap();
        near(step.thrust_n, thrust, 2.0e-12);
        near(step.inflow.induced_mps, held.induced_mps, 2.0e-12);
        near(
            step.inflow.midpoint_induced_mps,
            held.midpoint_induced_mps,
            2.0e-12,
        );
        near(step.inflow.induced_work_j, held.induced_work_j, 2.0e-12);
        near(step.inflow.transport_work_j, held.transport_work_j, 2.0e-12);
        near(
            step.torque_nm,
            thrust * (axial + held.midpoint_induced_mps) / omega,
            2.0e-12,
        );
        check_accounting(&step, old, axial, omega, dt);
    }
}

struct ExplicitHub {
    geometry: Rotor,
    hub: f64,
}

impl RotorInput for ExplicitHub {
    fn geometry(&self) -> &Rotor {
        &self.geometry
    }

    fn hub_radius_ratio(&self) -> Option<f64> {
        Some(self.hub)
    }

    fn section_cl_cd(
        &self,
        index: usize,
        alpha: f64,
        density: f64,
        speed: f64,
    ) -> Result<(f64, f64), SectionRefusal> {
        self.geometry.section_cl_cd(index, alpha, density, speed)
    }
}

#[test]
fn explicit_hub_changes_the_actual_radial_integral_in_evaluation_and_coupled_steps() {
    let model = UniformAxialInflow::new(RADIUS, RHO).unwrap();
    let input = ExplicitHub {
        geometry: rotor(),
        hub: 0.1,
    };
    let (kt, kq) = stopped_coefficients(&input.geometry, input.hub);
    let evaluated = model.evaluate(&input, 6.0, -0.25, 0.0).unwrap();
    near(evaluated.thrust_n, -kt * 5.75_f64.powi(2), 3.0e-12);
    near(evaluated.torque_nm, -kq * 5.75_f64.powi(2), 3.0e-12);
    let default = model.evaluate(&input.geometry, 6.0, -0.25, 0.0).unwrap();
    assert!(evaluated.thrust_n < default.thrust_n);
    assert!(evaluated.torque_nm < default.torque_nm);

    let step = model.step_rotor(&input, 0.0, 6.0, 0.0, 0.02).unwrap();
    let mid = step.inflow.midpoint_induced_mps;
    near(step.thrust_n, -kt * (6.0 + mid).powi(2), 3.0e-12);
    near(step.torque_nm, -kq * (6.0 + mid).powi(2), 3.0e-12);
    check_accounting(&step, 0.0, 6.0, 0.0, 0.02);
    let default_step = model
        .step_rotor(&input.geometry, 0.0, 6.0, 0.0, 0.02)
        .unwrap();
    assert!(step.inflow.induced_mps < default_step.inflow.induced_mps);

    for hub in [-0.01, 0.3, f64::NAN] {
        let bad = ExplicitHub {
            geometry: rotor(),
            hub,
        };
        assert!(model.evaluate(&bad, 6.0, 0.0, 0.0).is_err());
        assert!(model.step_rotor(&bad, 0.0, 6.0, 0.0, 0.02).is_err());
    }
}

#[derive(Debug, PartialEq, Eq)]
enum CheckedError {
    Cancelled(usize),
    Physics(Refusal),
}

impl From<Refusal> for CheckedError {
    fn from(error: Refusal) -> Self {
        Self::Physics(error)
    }
}

#[test]
fn caller_checkpoint_error_survives_initial_iterative_and_final_checks() {
    let model = UniformAxialInflow::new(RADIUS, RHO).unwrap();
    let geometry = rotor();
    let count = Cell::new(0);
    let completed = model
        .step_rotor_checkpointed::<CheckedError>(&geometry, 0.0, 6.0, 80.0, 0.02, || {
            count.set(count.get() + 1);
            Ok(())
        })
        .unwrap();
    let total = count.get();
    assert!(total >= 3, "need initial, working and final checkpoints");
    let plain = model.step_rotor(&geometry, 0.0, 6.0, 80.0, 0.02).unwrap();
    assert_eq!(
        completed.inflow.induced_mps.to_bits(),
        plain.inflow.induced_mps.to_bits()
    );
    assert_eq!(completed.thrust_n.to_bits(), plain.thrust_n.to_bits());
    assert_eq!(completed.torque_nm.to_bits(), plain.torque_nm.to_bits());

    for stop in [1, total / 2, total] {
        count.set(0);
        let error = model
            .step_rotor_checkpointed::<CheckedError>(&geometry, 0.0, 6.0, 80.0, 0.02, || {
                count.set(count.get() + 1);
                if count.get() == stop {
                    Err(CheckedError::Cancelled(stop))
                } else {
                    Ok(())
                }
            })
            .unwrap_err();
        assert_eq!(error, CheckedError::Cancelled(stop));
        assert_eq!(count.get(), stop);
    }
}

#[test]
fn a_braking_step_whose_endpoint_leaves_normal_flow_refuses_without_clamping() {
    let model = UniformAxialInflow::new(RADIUS, RHO).unwrap();
    let mut geometry = rotor();
    for station in &mut geometry.stations {
        station.chord_m *= 100.0;
    }
    let (kt, _) = stopped_coefficients(&geometry, DEFAULT_HUB);
    let (mass, flux_coefficient) = disk_constants();
    let axial = 6.0;
    let dt = 0.05;
    // For this quadratic blade law, the midpoint root is independently
    // available in closed form. The midpoint is admitted, but the endpoint is not.
    let a = kt + flux_coefficient;
    let b = 2.0 * mass / dt + (2.0 * kt + flux_coefficient) * axial;
    let c = kt * axial * axial;
    let midpoint = -2.0 * c / (b + (b * b - 4.0 * a * c).sqrt());
    assert!(midpoint > -0.4 * axial);
    assert!(2.0 * midpoint < -0.4 * axial);
    assert_eq!(
        model
            .step_rotor(&geometry, 0.0, axial, 0.0, dt)
            .unwrap_err()
            .code,
        "dynamic-inflow-wake-domain"
    );

    let shorter = model
        .step_rotor(&geometry, 0.0, axial, 0.0, 0.0001)
        .unwrap();
    assert!(shorter.inflow.induced_mps < 0.0);
    assert!(shorter.inflow.induced_mps > -0.4 * axial);
    check_accounting(&shorter, 0.0, axial, 0.0, 0.0001);
}
