//! External wake work remains distinct from blade work in the native midpoint owner.

use core::cell::Cell;

use fs_airfoil::Refusal as SectionRefusal;
use fs_airscrew::dynamic_inflow::{CoupledRotorStep, UniformAxialInflow};
use fs_airscrew::{BladeStation, Refusal, Rotor, RotorInput};

const RADIUS: f64 = 1.1;
const RHO: f64 = 1.225;
const OMEGA: f64 = 80.0;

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

fn model() -> UniformAxialInflow {
    UniformAxialInflow::new(RADIUS, RHO).unwrap()
}

fn near(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "actual={actual:e}, expected={expected:e}, tolerance={tolerance:e}"
    );
}

/// Manufactured lift-only section: dividing by the independent axial force
/// projection gives constant blade thrust while leaving shaft work physical.
struct ConstantThrust {
    rotor: Rotor,
    thrust_n: f64,
}

impl RotorInput for ConstantThrust {
    fn geometry(&self) -> &Rotor {
        &self.rotor
    }

    fn section_cl_cd(
        &self,
        index: usize,
        alpha: f64,
        density: f64,
        speed: f64,
    ) -> Result<(f64, f64), SectionRefusal> {
        let station = &self.rotor.stations[index];
        let phi = station.beta_rad - alpha;
        let blade_area = f64::from(self.rotor.n_blades)
            * station.chord_m
            * RADIUS
            * (1.0 - 0.8 * self.rotor.stations[0].r_over_r);
        let lift_projection = 0.5 * density * speed * speed * blade_area * phi.cos();
        Ok((self.thrust_n / lift_projection, 0.0))
    }
}

#[test]
fn loaded_midpoint_matches_independent_quadratic_and_separates_blade_and_external_work() {
    let air_mass = (8.0 / 3.0) * RHO * RADIUS.powi(3);
    let flux_coefficient = 2.0 * RHO * core::f64::consts::PI * RADIUS.powi(2);
    for (old, axial, thrust, load, dt) in [
        (0.0, 0.0, 35.0, 15.0, 0.04),
        (0.4, 6.0, 20.0, -12.0, 0.03),
        (0.0, 6.0, 0.0, -5.0, 0.02),
        (1.0, 6.0, -5.0, 25.0, 0.02),
    ] {
        let input = ConstantThrust {
            rotor: rotor(),
            thrust_n: thrust,
        };
        let step = model()
            .step_rotor_with_load(&input, old, axial, OMEGA, load, dt)
            .unwrap();
        let f = step.inflow;
        // Solve k u^2 + (2m/dt + k V)u = 2m v_old/dt + T + e.
        let b = 2.0 * air_mass / dt + flux_coefficient * axial;
        let rhs = 2.0 * air_mass * old / dt + thrust + load;
        let midpoint = 2.0 * rhs / (b + (b * b + 4.0 * flux_coefficient * rhs).sqrt());
        let after = 2.0 * midpoint - old;
        let flux = flux_coefficient * midpoint * (axial + midpoint);
        near(f.midpoint_induced_mps, midpoint, 2.0e-13);
        near(f.induced_mps, after, 4.0e-13);
        near(step.thrust_n, thrust, 2.0e-12);
        near(step.torque_nm, thrust * (axial + midpoint) / OMEGA, 2.0e-12);
        near(f.thrust_impulse_ns, thrust * dt, 2.0e-13);
        near(f.external_impulse_ns, load * dt, 2.0e-13);
        near(f.induced_work_j, thrust * midpoint * dt, 2.0e-13);
        near(f.external_work_j, load * midpoint * dt, 2.0e-13);
        near(f.transport_impulse_ns, flux * dt, 2.0e-13);
        near(f.transport_work_j, flux * midpoint * dt, 2.0e-13);
        near(
            air_mass * (f.induced_mps - old),
            (thrust + load - flux) * dt,
            3.0e-12,
        );
        near(f.momentum_residual_ns, 0.0, 3.0e-12);
        near(f.energy_residual_j, 0.0, 3.0e-12);
        // No profile drag: shaft work less mount work, plus the independently
        // accounted wake load, supplies exactly wake storage and transport.
        let supplied_work =
            (OMEGA * step.torque_nm - axial * step.thrust_n) * dt + f.external_work_j;
        near(
            supplied_work,
            f.kinetic_after_j - f.kinetic_before_j + f.transport_work_j,
            3.0e-12,
        );
    }
}

#[test]
fn loaded_hover_follows_the_analytic_transient_with_second_order_refinement() {
    let thrust = 25.0;
    let load = 35.0;
    let input = ConstantThrust {
        rotor: rotor(),
        thrust_n: thrust,
    };
    let air_mass = (8.0 / 3.0) * RHO * RADIUS.powi(3);
    let k = 2.0 * RHO * core::f64::consts::PI * RADIUS.powi(2);
    let equilibrium = ((thrust + load) / k).sqrt();
    let end_time = 0.2;
    let expected = equilibrium * (k * equilibrium * end_time / air_mass).tanh();
    let mut errors = Vec::new();
    for count in [10, 20, 40] {
        let dt = end_time / f64::from(count);
        let mut induced = 0.0;
        let mut total_work = 0.0;
        let mut total_impulse = 0.0;
        for _ in 0..count {
            let next = model()
                .step_rotor_with_load(&input, induced, 0.0, OMEGA, load, dt)
                .unwrap();
            let f = next.inflow;
            assert!(f.induced_mps > induced && f.induced_mps < equilibrium);
            total_work += f.induced_work_j + f.external_work_j - f.transport_work_j;
            total_impulse += f.thrust_impulse_ns + f.external_impulse_ns - f.transport_impulse_ns;
            induced = f.induced_mps;
        }
        near(air_mass * induced, total_impulse, 4.0e-12);
        near(0.5 * air_mass * induced * induced, total_work, 4.0e-12);
        errors.push((induced - expected).abs());
    }
    for pair in errors.windows(2) {
        assert!(
            pair[0] / pair[1] > 3.9 && pair[0] / pair[1] < 4.1,
            "{errors:?}"
        );
    }
}

fn step_bits(step: CoupledRotorStep) -> [u64; 14] {
    let f = step.inflow;
    [
        f.induced_mps,
        f.midpoint_induced_mps,
        f.thrust_impulse_ns,
        f.external_impulse_ns,
        f.transport_impulse_ns,
        f.momentum_residual_ns,
        f.kinetic_before_j,
        f.kinetic_after_j,
        f.induced_work_j,
        f.external_work_j,
        f.transport_work_j,
        f.energy_residual_j,
        step.thrust_n,
        step.torque_nm,
    ]
    .map(f64::to_bits)
}

#[test]
fn zero_external_load_preserves_every_existing_step_value_and_checkpoint() {
    let geometry = rotor();
    for (old, axial, omega, dt) in [
        (0.0, 0.0, OMEGA, 0.02),
        (0.6, 6.0, OMEGA, 0.03),
        (0.0, 6.0, 0.0, 0.02),
        (0.0, 0.0, 0.0, 0.02),
    ] {
        let expected = model()
            .step_rotor(&geometry, old, axial, omega, dt)
            .unwrap();
        assert_eq!(
            expected.inflow.external_impulse_ns.to_bits(),
            0.0f64.to_bits()
        );
        assert_eq!(expected.inflow.external_work_j.to_bits(), 0.0f64.to_bits());
        for load in [0.0, -0.0] {
            let actual = model()
                .step_rotor_with_load(&geometry, old, axial, omega, load, dt)
                .unwrap();
            assert_eq!(step_bits(actual), step_bits(expected));
        }
        let mut legacy_checks = 0;
        let checked_legacy = model()
            .step_rotor_checkpointed::<Refusal>(&geometry, old, axial, omega, dt, || {
                legacy_checks += 1;
                Ok(())
            })
            .unwrap();
        let mut loaded_checks = 0;
        let checked_loaded = model()
            .step_rotor_with_load_checkpointed::<Refusal>(
                &geometry,
                old,
                axial,
                omega,
                0.0,
                dt,
                || {
                    loaded_checks += 1;
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(step_bits(checked_loaded), step_bits(checked_legacy));
        assert_eq!(loaded_checks, legacy_checks);
    }
    let held = model().step_held(1.0, 6.0, 35.0, 0.02).unwrap();
    assert_eq!(held.external_impulse_ns.to_bits(), 0.0f64.to_bits());
    assert_eq!(held.external_work_j.to_bits(), 0.0f64.to_bits());
}

#[test]
fn a_signed_load_changes_induction_and_actual_blade_loads_at_the_accepted_midpoint() {
    let geometry = rotor();
    let baseline = model()
        .step_rotor(&geometry, 1.0, 6.0, OMEGA, 0.02)
        .unwrap();
    for load in [-20.0, 20.0] {
        let step = model()
            .step_rotor_with_load(&geometry, 1.0, 6.0, OMEGA, load, 0.02)
            .unwrap();
        let actual = model()
            .evaluate(&geometry, 6.0, step.inflow.midpoint_induced_mps, OMEGA)
            .unwrap();
        assert_eq!(step.thrust_n.to_bits(), actual.thrust_n.to_bits());
        assert_eq!(step.torque_nm.to_bits(), actual.torque_nm.to_bits());
        assert_eq!(
            (step.inflow.induced_mps - baseline.inflow.induced_mps).is_sign_positive(),
            load > 0.0
        );
        assert_eq!(step.inflow.external_work_j.is_sign_positive(), load > 0.0);
        assert_ne!(step.thrust_n.to_bits(), baseline.thrust_n.to_bits());
        near(step.inflow.momentum_residual_ns, 0.0, 3.0e-11);
        near(step.inflow.energy_residual_j, 0.0, 3.0e-11);
    }
}

#[test]
fn invalid_external_force_and_departure_from_normal_flow_refuse() {
    let input = ConstantThrust {
        rotor: rotor(),
        thrust_n: 0.0,
    };
    for load in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let error = model()
            .step_rotor_with_load(&input, 0.0, 6.0, OMEGA, load, 0.02)
            .unwrap_err();
        assert_eq!(error.code, "dynamic-inflow-invalid");
    }
    // Moderate braking is signed and admitted; static reverse induction and
    // a strong enough braking load are refused instead of clipping the state.
    let braking = model()
        .step_rotor_with_load(&input, 0.0, 6.0, OMEGA, -5.0, 0.02)
        .unwrap();
    assert!(braking.inflow.induced_mps < 0.0);
    assert!(
        model()
            .step_rotor_with_load(&input, 0.0, 0.0, OMEGA, -5.0, 0.02)
            .is_err()
    );
    assert!(
        model()
            .step_rotor_with_load(&input, 0.0, 6.0, OMEGA, -1.0e5, 0.02)
            .is_err()
    );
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
fn loaded_step_propagates_exact_checkpoint_error_before_during_and_after_solving() {
    let geometry = rotor();
    let checks = Cell::new(0);
    model()
        .step_rotor_with_load_checkpointed::<CheckedError>(
            &geometry,
            1.0,
            6.0,
            OMEGA,
            -20.0,
            0.02,
            || {
                checks.set(checks.get() + 1);
                Ok(())
            },
        )
        .unwrap();
    let total = checks.get();
    assert!(total >= 3);
    for stop in [1, total / 2, total] {
        checks.set(0);
        let error = model()
            .step_rotor_with_load_checkpointed::<CheckedError>(
                &geometry,
                1.0,
                6.0,
                OMEGA,
                -20.0,
                0.02,
                || {
                    checks.set(checks.get() + 1);
                    if checks.get() == stop {
                        Err(CheckedError::Cancelled(stop))
                    } else {
                        Ok(())
                    }
                },
            )
            .unwrap_err();
        assert_eq!(error, CheckedError::Cancelled(stop));
        assert_eq!(checks.get(), stop);
    }
}
