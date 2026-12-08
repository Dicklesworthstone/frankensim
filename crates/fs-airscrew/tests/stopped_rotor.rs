//! Stopped and slowly windmilling blades retain the native full-angle forces.

use std::cell::Cell;

use fs_airscrew::dynamic_inflow::UniformAxialInflow;
use fs_airscrew::{BladeStation, Rotor, RotorInput, SectionRefusal};

const RADIUS: f64 = 1.1;
const RHO: f64 = 1.225;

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

fn near(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 3.0e-12 * expected.abs().max(1.0),
        "actual {actual:e}, expected {expected:e}"
    );
}

/// Independent pressure-normal projection, without calling section or station
/// helpers. Every sample lies beyond the attached/separated blend: Cn=1.98 sin α.
fn plate_loads(axial: f64, induced: f64, omega: f64) -> [f64; 3] {
    let mut sums = [0.0; 3];
    for (station, width_ratio) in rotor().stations.iter().zip([0.185, 0.25, 0.325]) {
        let radius = RADIUS * station.r_over_r;
        let speed = (axial + induced).hypot(omega * radius);
        let alpha = station.beta_rad - (axial + induced).atan2(omega * radius);
        assert!(alpha.abs() > 0.45);
        let normal_coefficient = 1.98 * alpha.sin();
        let area = 2.0 * station.chord_m * width_ratio * RADIUS;
        let dynamic_force = 0.5 * RHO * speed * speed * area;
        sums[0] += dynamic_force * normal_coefficient * station.beta_rad.cos();
        sums[1] += dynamic_force * radius * normal_coefficient * station.beta_rad.sin();
        sums[2] += dynamic_force * normal_coefficient * alpha.sin() * speed;
    }
    sums
}

#[test]
fn stopped_blades_match_independent_drag_torque_and_wake_power() {
    let model = UniformAxialInflow::new(RADIUS, RHO).unwrap();
    for axial in [4.0, 6.0, 12.0] {
        for induced in [-0.25 * axial, 0.0, 1.25] {
            let actual = model.evaluate(&rotor(), axial, induced, 0.0).unwrap();
            let [thrust, torque, profile_power] = plate_loads(axial, induced, 0.0);
            near(actual.thrust_n, thrust);
            near(actual.torque_nm, torque);
            assert!(thrust < 0.0, "a stopped blade resists the incident flow");
            assert!(torque < 0.0, "air load tends to start positive windmilling");
            near((axial + induced) * thrust + profile_power, 0.0);
            let flux =
                2.0 * RHO * std::f64::consts::PI * RADIUS.powi(2) * induced * (axial + induced);
            near(actual.inflow.momentum_flux_n, flux);
            near(
                model.apparent_mass_kg() * actual.inflow.acceleration_mps2,
                thrust - flux,
            );
            // Shaft work is zero. Air/body work supplies profile dissipation
            // plus the momentum transport after actual wake storage changes.
            let storage_rate = model.apparent_mass_kg() * induced * actual.inflow.acceleration_mps2;
            near(
                -axial * thrust - storage_rate,
                profile_power + induced * flux,
            );
        }
    }
}

#[test]
fn slow_windmilling_is_continuous_and_preserves_negative_shaft_power() {
    let model = UniformAxialInflow::new(RADIUS, RHO).unwrap();
    let stopped = model.evaluate(&rotor(), 6.0, -0.5, 0.0).unwrap();
    let mut previous_error = f64::INFINITY;
    for omega in [0.1, 0.001, 0.00001] {
        let actual = model.evaluate(&rotor(), 6.0, -0.5, omega).unwrap();
        let [thrust, torque, profile_power] = plate_loads(6.0, -0.5, omega);
        near(actual.thrust_n, thrust);
        near(actual.torque_nm, torque);
        assert!(omega * actual.torque_nm < 0.0);
        near(omega * torque - 5.5 * thrust, profile_power);
        let error = (actual.thrust_n - stopped.thrust_n).abs()
            + (actual.torque_nm - stopped.torque_nm).abs();
        assert!(error < previous_error / 50.0);
        previous_error = error;
    }
    assert!(previous_error < 1.0e-5);
}

struct NonzeroSpeedSections {
    rotor: Rotor,
    queries: Cell<usize>,
}

impl RotorInput for NonzeroSpeedSections {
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
        self.queries.set(self.queries.get() + 1);
        if speed == 0.0 {
            return Err(SectionRefusal {
                code: "zero-reynolds-outside-section-domain",
                message: "the section polar is undefined at zero Reynolds number".into(),
                ranked_repairs: Vec::new(),
            });
        }
        self.rotor.section_cl_cd(index, alpha, density, speed)
    }
}

#[test]
fn only_true_quiescence_skips_section_queries_and_existing_wake_still_loads_blades() {
    let model = UniformAxialInflow::new(RADIUS, RHO).unwrap();
    let input = NonzeroSpeedSections {
        rotor: rotor(),
        queries: Cell::new(0),
    };
    let quiet = model.evaluate(&input, 0.0, 0.0, 0.0).unwrap();
    assert_eq!(input.queries.get(), 0);
    near(quiet.thrust_n, 0.0);
    near(quiet.torque_nm, 0.0);
    near(quiet.inflow.acceleration_mps2, 0.0);
    let wake = model.evaluate(&input, 0.0, 2.0, 0.0).unwrap();
    let [thrust, torque, _] = plate_loads(0.0, 2.0, 0.0);
    near(wake.thrust_n, thrust);
    near(wake.torque_nm, torque);
    assert_eq!(input.queries.get(), input.rotor.stations.len());
    assert!(wake.inflow.acceleration_mps2 < 0.0);
}

#[test]
fn stopped_operation_preserves_native_geometry_flow_and_reverse_spin_refusals() {
    let model = UniformAxialInflow::new(RADIUS, RHO).unwrap();
    let rotor = rotor();
    for omega in [-1.0, -1.0e-12, f64::NAN, f64::INFINITY] {
        assert_eq!(
            model.evaluate(&rotor, 6.0, 0.0, omega).unwrap_err().code,
            "dynamic-inflow-invalid"
        );
    }
    for (axial, induced) in [(-1.0, 0.0), (f64::NAN, 0.0), (6.0, f64::INFINITY)] {
        assert!(model.evaluate(&rotor, axial, induced, 0.0).is_err());
    }
    assert!(model.evaluate(&rotor, 6.0, -0.4 * 6.0, 0.0).is_ok());
    assert_eq!(
        model
            .evaluate(&rotor, 6.0, -2.400001, 0.0)
            .unwrap_err()
            .code,
        "dynamic-inflow-wake-domain"
    );
    let mut wrong_radius = rotor.clone();
    wrong_radius.radius_m = 1.2;
    assert!(model.evaluate(&wrong_radius, 6.0, 0.0, 0.0).is_err());
    let mut invalid_geometry = rotor;
    invalid_geometry.n_blades = 0;
    assert!(model.evaluate(&invalid_geometry, 0.0, 0.0, 0.0).is_err());
}
