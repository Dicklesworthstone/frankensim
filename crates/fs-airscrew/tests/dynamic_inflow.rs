//! G0/G1 physical wake inertia, independent blade forces and analytic transients.
use fs_airscrew::dynamic_inflow::{AxialFlow, UniformAxialInflow};
use fs_airscrew::{BladeStation, Rotor};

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

fn model() -> UniformAxialInflow {
    UniformAxialInflow::new(RADIUS, RHO).unwrap()
}

fn coefficient() -> f64 {
    2.0 * RHO * std::f64::consts::PI * RADIUS.powi(2)
}

fn independent_attached_loads(axial: f64, induced: f64, omega: f64) -> [f64; 2] {
    let rotor = rotor();
    let mut total = [0.0; 2];
    // Independent station-cell boundaries for this concrete radial fixture.
    for (station, width) in rotor.stations.iter().zip([0.185, 0.25, 0.325]) {
        let r = RADIUS * station.r_over_r;
        let phi = (axial + induced).atan2(omega * r);
        let alpha = station.beta_rad - phi;
        assert!(alpha.abs() < 0.25);
        let cl = std::f64::consts::TAU * (alpha + 0.04);
        let cd = 0.012 + 0.8 * alpha * alpha;
        let area = station.chord_m * width * RADIUS * 2.0;
        let pressure = 0.5 * RHO * ((axial + induced).powi(2) + (omega * r).powi(2));
        total[0] += pressure * area * (cl * phi.cos() - cd * phi.sin());
        total[1] += pressure * area * r * (cl * phi.sin() + cd * phi.cos());
    }
    total
}

#[test]
fn stored_induction_drives_actual_blade_forces_and_physical_air_inertia() {
    let model = model();
    let air_mass = (8.0 / 3.0) * RHO * RADIUS.powi(3);
    assert!((model.apparent_mass_kg() - air_mass).abs() < 1e-15);
    for induction in [0.0, 1.2, 2.0] {
        let result = model.evaluate(&rotor(), 6.0, induction, 45.0).unwrap();
        let expected = independent_attached_loads(6.0, induction, 45.0);
        assert!((result.thrust_n - expected[0]).abs() < 2e-12);
        assert!((result.torque_nm - expected[1]).abs() < 2e-12);
        let flux = coefficient() * induction * (6.0 + induction);
        assert!((result.inflow.momentum_flux_n - flux).abs() < 2e-13);
        assert!((air_mass * result.inflow.acceleration_mps2 + flux - expected[0]).abs() < 2e-12);
    }
    let fresh = model.evaluate(&rotor(), 6.0, 0.0, 45.0).unwrap();
    let developed = model.evaluate(&rotor(), 6.0, 2.0, 45.0).unwrap();
    assert!(fresh.thrust_n > developed.thrust_n + 20.0);
    assert!(fresh.inflow.acceleration_mps2 > 0.0);
}

#[test]
fn zero_and_signed_steady_limits_preserve_momentum_without_a_flow_floor() {
    let model = model();
    let zero = model.step_held(0.0, 0.0, 0.0, 0.01).unwrap();
    assert_eq!(zero.induced_mps, 0.0);
    assert_eq!(zero.momentum_residual_ns, 0.0);
    assert_eq!(zero.energy_residual_j, 0.0);
    for (axial, induction) in [(0.0, 3.0), (8.0, 2.0), (8.0, -2.0)] {
        let thrust = coefficient() * induction * (axial + induction);
        let rate = model.rate(axial, induction, thrust).unwrap();
        assert!(rate.acceleration_mps2.abs() < 1e-14);
        let next = model.step_held(induction, axial, thrust, 0.03).unwrap();
        assert!((next.induced_mps - induction).abs() < 2e-15);
        assert!(next.momentum_residual_ns.abs() < 1e-13);
        assert!(next.energy_residual_j.abs() < 1e-12);
        assert!(next.transport_work_j >= 0.0);
    }
}

#[test]
fn hover_thrust_step_matches_analytic_tanh_with_second_order_and_closed_work() {
    let model = model();
    let equilibrium = 4.0;
    let thrust = coefficient() * equilibrium * equilibrium;
    let end_time = 0.2;
    let exact =
        equilibrium * (coefficient() / model.apparent_mass_kg() * equilibrium * end_time).tanh();
    let mut errors = Vec::new();
    for count in [10, 20, 40] {
        let dt = end_time / f64::from(count);
        let mut induction = 0.0;
        let mut impulse = 0.0;
        let mut work = 0.0;
        for _ in 0..count {
            let next = model.step_held(induction, 0.0, thrust, dt).unwrap();
            assert!(next.induced_mps > induction && next.induced_mps < equilibrium);
            assert!(next.momentum_residual_ns.abs() < 2e-14);
            assert!(next.energy_residual_j.abs() < 1e-13);
            impulse += next.thrust_impulse_ns - next.transport_impulse_ns;
            work += next.induced_work_j - next.transport_work_j;
            induction = next.induced_mps;
        }
        assert!((model.apparent_mass_kg() * induction - impulse).abs() < 2e-13);
        assert!((0.5 * model.apparent_mass_kg() * induction * induction - work).abs() < 2e-12);
        errors.push((induction - exact).abs());
    }
    println!("hover analytic inflow errors: {errors:?}");
    assert!(errors[0] / errors[1] > 3.8 && errors[1] / errors[2] > 3.8);
    assert!(errors[0] / errors[1] < 4.2 && errors[1] / errors[2] < 4.2);
}

#[test]
fn unpowered_wake_decays_by_momentum_transport_without_instant_reset() {
    let model = model();
    let initial = 4.0;
    let end_time = 0.2;
    let exact = initial / (1.0 + coefficient() / model.apparent_mass_kg() * initial * end_time);
    let mut errors = Vec::new();
    for count in [20, 40, 80] {
        let mut induction = initial;
        for _ in 0..count {
            let next = model
                .step_held(induction, 0.0, 0.0, end_time / f64::from(count))
                .unwrap();
            assert!(next.induced_mps > 0.0 && next.induced_mps < induction);
            assert_eq!(next.induced_work_j, 0.0);
            assert!(next.transport_work_j > 0.0);
            assert!(next.kinetic_after_j < next.kinetic_before_j);
            induction = next.induced_mps;
        }
        errors.push((induction - exact).abs());
    }
    println!("free-wake analytic inflow errors: {errors:?}");
    assert!(errors[0] / errors[1] > 3.9 && errors[1] / errors[2] > 3.9);
}

#[test]
fn actual_blade_equilibrium_matches_independent_uniform_disk_balance() {
    let model = model();
    let mut low = 0.0;
    let mut high = 3.0;
    for _ in 0..60 {
        let middle = 0.5 * (low + high);
        let thrust = independent_attached_loads(6.0, middle, 45.0)[0];
        if thrust > coefficient() * middle * (6.0 + middle) {
            low = middle;
        } else {
            high = middle;
        }
    }
    let induction = 0.5 * (low + high);
    assert!(induction > 0.5 && induction < 2.5);
    let actual = model.evaluate(&rotor(), 6.0, induction, 45.0).unwrap();
    assert!(actual.inflow.acceleration_mps2.abs() < 5e-13);
    let after = model
        .step_held(induction, 6.0, actual.thrust_n, 0.02)
        .unwrap();
    assert!((after.induced_mps - induction).abs() < 1e-14);
}

/// Over every flow the momentum flux has no jump and rises with the induction, so one thrust has one steady
/// induction. A tail flow is the head flow turned round. In the normal range it is the normal law, bit for bit.
#[test]
fn the_law_for_every_flow_is_one_curve() {
    let normal = model();
    let any = normal.over(AxialFlow::Any);
    let flux = |axial: f64, induced: f64| any.rate(axial, induced, 0.0).unwrap().momentum_flux_n;
    for axial in [-9.0, -0.5, 0.0, 0.5, 9.0] {
        let mut last = f64::NEG_INFINITY;
        for k in -3000..=3000 {
            let induced = f64::from(k) * 0.01;
            let now = flux(axial, induced);
            assert!(
                now >= last,
                "V {axial}, v {induced}: {now} N after {last} N"
            );
            // The steepest it gets is momentum theory's slope at the far end.
            let steepest = coefficient() * 0.01 * (2.0 * induced.abs() + 2.0 * axial.abs() + 0.02);
            assert!(
                last.is_infinite() || now - last <= steepest,
                "a jump at V {axial}, v {induced}"
            );
            assert!((now + flux(-axial, -induced)).abs() <= 1.0e-12 * now.abs());
            if let Ok(expected) = normal.rate(axial, induced, 0.0)
                && induced >= -0.34 * axial
            {
                assert_eq!(now.to_bits(), expected.momentum_flux_n.to_bits());
            }
            last = now;
        }
    }
}

#[test]
fn invalid_or_excessive_braking_steps_refuse_instead_of_clipping() {
    let model = model();
    assert_eq!(
        model.rate(-1.0, 2.0, 1.0).unwrap_err().code,
        "dynamic-inflow-invalid"
    );
    assert_eq!(
        model.rate(10.0, -4.1, -50.0).unwrap_err().code,
        "dynamic-inflow-wake-domain"
    );
    assert!(model.step_held(0.0, 0.0, -1.0, 0.001).is_err());
    assert!(model.evaluate(&rotor(), 6.0, 1.0, -1.0).is_err());
    assert!(model.step_held(1.0, 6.0, 50.0, f64::NAN).is_err());
}

/// The Wright brothers' propeller of 1911, as measured at NASA Langley: r/R, chord [in] and angle to the plane of
/// rotation [deg] (Wang, Ash and Bobbitt, NTRS 20020080869; the same table is in
/// `data/wright-flyer/prop-geometry-v1.json`). Its sections are published as drawings only; 4 % camber is assumed.
fn propeller_1911() -> Rotor {
    Rotor {
        radius_m: 51.0 * 0.0254,
        n_blades: 2,
        camber_ratio: 0.04,
        stations: [
            (0.2, 5.7546, 61.578),
            (0.3, 6.3967, 52.827),
            (0.4, 7.4621, 44.821),
            (0.5, 8.697, 38.567),
            (0.6, 10.0083, 33.92),
            (0.7, 11.2063, 29.64),
            (0.8, 10.967, 26.509),
            (0.9, 10.7179, 23.298),
        ]
        .map(
            |(r_over_r, chord_in, beta_deg): (f64, f64, f64)| BladeStation {
                r_over_r,
                chord_m: chord_in * 0.0254,
                beta_rad: beta_deg.to_radians(),
            },
        )
        .to_vec(),
    }
}

/// Efficiency in steady flight at the advance ratio `j`, where the disk's wake carries the blades' thrust.
fn steady_efficiency(disk: UniformAxialInflow, rotor: &Rotor, j: f64) -> f64 {
    let turns = 350.0 / 60.0;
    let (omega, axial) = (
        std::f64::consts::TAU * turns,
        j * turns * 2.0 * rotor.radius_m,
    );
    let (mut low, mut high) = (0.0, 20.0);
    for _ in 0..60 {
        let middle = 0.5 * (low + high);
        let here = disk.evaluate(rotor, axial, middle, omega).unwrap();
        if here.inflow.acceleration_mps2 > 0.0 {
            low = middle;
        } else {
            high = middle;
        }
    }
    let there = disk.evaluate(rotor, axial, low, omega).unwrap();
    axial * there.thrust_n / (omega * there.torque_nm)
}

/// G2: the measured efficiency of the 1911 propeller, up to its best point (tables 3.01 to 3.03 of the same report).
/// The disk whose blades meet its mean wash misses every one of these by more than the limit.
#[test]
fn finite_blades_give_the_1911_propeller_its_measured_efficiency() {
    let rotor = propeller_1911();
    let disk = UniformAxialInflow::new(rotor.radius_m, RHO).unwrap();
    for (j, measured) in [
        (0.6, 0.63),
        (0.8, 0.752),
        (1.0, 0.83),
        (1.1, 0.859),
        (1.15, 0.87),
    ] {
        let finite = steady_efficiency(disk.finite_blades(), &rotor, j);
        let innumerable = steady_efficiency(disk, &rotor, j);
        println!(
            "J {j}: measured {measured}, finite blades {finite:.3}, innumerable {innumerable:.3}"
        );
        assert!((finite / measured - 1.0).abs() < 0.035);
        assert!(innumerable / measured - 1.0 > 0.035);
    }
}

/// G0: the tip vortices take energy and never give any, whichever way the air, the wake and the blades move, and the
/// loads stay continuous where a section's thrust changes sign.
#[test]
fn tip_vortices_only_ever_take_energy() {
    let rotor = propeller_1911();
    let disk = UniformAxialInflow::new(rotor.radius_m, RHO)
        .unwrap()
        .over(AxialFlow::Any);
    let (mut least, mut steepest, mut states) = (f64::INFINITY, 0.0_f64, 0);
    for omega in [-20.0, 0.0, 12.0, 37.0, 60.0] {
        for axial in [-18.0, -4.0, 0.0, 6.0, 13.0, 22.0, 35.0] {
            let mut before: Option<(f64, f64)> = None;
            for step in -120..=120 {
                let induced = 0.05 * f64::from(step);
                let here = disk
                    .finite_blades()
                    .evaluate(&rotor, axial, induced, omega)
                    .unwrap();
                let shaft = here.torque_nm * omega;
                let left = shaft - here.thrust_n * (axial + induced);
                least = least.min(
                    left / (shaft.abs() + here.thrust_n.abs() * (axial + induced).abs()).max(1.0),
                );
                if let Some((thrust, torque)) = before {
                    steepest = steepest
                        .max((here.thrust_n - thrust).abs() / 0.05)
                        .max((here.torque_nm - torque).abs() / 0.05);
                }
                before = Some((here.thrust_n, here.torque_nm));
                states += 1;
            }
        }
    }
    println!(
        "{states} states: least loss {least:.3e} of the power, steepest load {steepest:.0} per m/s"
    );
    assert!(least > -1.0e-12);
    assert!(steepest < 300.0);
}
