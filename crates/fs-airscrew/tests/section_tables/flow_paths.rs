//! The prepared section law follows each force owner's actual local velocity.
use super::*;
use fs_airscrew::dynamic_inflow::UniformAxialInflow;
use fs_airscrew::dynamic_inflow::first_harmonic::HarmonicInduction;
use fs_airscrew::oblique::{AzimuthQuadrature, DiskFrame, SpinDirection};
use fs_airscrew::swirl;

const OMEGA: f64 = 60.0;

fn flow_rotor() -> Rotor {
    Rotor {
        radius_m: 1.0,
        n_blades: 3,
        camber_ratio: 0.02,
        stations: [0.25, 0.45, 0.65, 0.85]
            .map(|r| BladeStation {
                r_over_r: r,
                chord_m: 0.12 - 0.04 * r,
                beta_rad: 9.0_f64.atan2(OMEGA * r) + 0.06,
            })
            .to_vec(),
    }
}

fn frame() -> DiskFrame {
    DiskFrame::new([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], SpinDirection::AlongThrust).unwrap()
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[test]
fn uniform_wake_and_oblique_axial_limit_use_stored_induction_in_reynolds() {
    let rotor = flow_rotor();
    let (cl, cd) = tables();
    let model = PreparedRotorSections::new(&rotor, &cl, &cd, MU).unwrap();
    let wake = UniformAxialInflow::new(rotor.radius_m, RHO).unwrap();
    let rule = AzimuthQuadrature::new(32).unwrap();
    for induced in [0.0, 2.0, 4.0] {
        let actual = wake.evaluate(&model, 7.0, induced, OMEGA).unwrap();
        let mut expected = [0.0; 3];
        for (station, dr) in rotor.stations.iter().zip([0.15, 0.2, 0.2, 0.25]) {
            let ua: f64 = 7.0 + induced;
            let ut = OMEGA * station.r_over_r;
            let speed = ua.hypot(ut);
            let alpha = station.beta_rad - ua.atan2(ut);
            let log_re = (RHO * speed * station.chord_m / MU).log10();
            let (cl, cd) = coefficients(alpha, rotor.camber_ratio, log_re);
            let q = 0.5 * RHO * speed * speed * station.chord_m * 3.0 * dr;
            expected[0] += q * (cl * ut - cd * ua) / speed;
            expected[1] += q * station.r_over_r * (cl * ua + cd * ut) / speed;
            expected[2] += q * cd * speed;
        }
        close(actual.thrust_n, expected[0], 3e-13);
        close(actual.torque_nm, expected[1], 3e-13);
        close(
            OMEGA * actual.torque_nm - (7.0 + induced) * actual.thrust_n,
            expected[2],
            3e-13,
        );
        let flux = 2.0 * RHO * std::f64::consts::PI * induced * (7.0 + induced);
        close(actual.inflow.momentum_flux_n, flux, 3e-14);
        close(
            actual.inflow.acceleration_mps2,
            (expected[0] - flux) / ((8.0 / 3.0) * RHO),
            3e-13,
        );
        let oblique = rule
            .evaluate(
                &model,
                RHO,
                frame(),
                [7.0, 0.0, 0.0],
                [0.0; 3],
                induced,
                OMEGA,
            )
            .unwrap();
        close(oblique.thrust_n, expected[0], 3e-13);
        close(oblique.torque_nm, expected[1], 3e-13);
        close(oblique.profile_dissipation_w, expected[2], 3e-13);
        close(oblique.power_residual_w, 0.0, 3e-11);
        let harmonic = rule
            .evaluate_first_harmonic(
                &model,
                RHO,
                frame(),
                [7.0, 0.0, 0.0],
                [0.0; 3],
                HarmonicInduction {
                    mean_mps: induced,
                    first_mps: [0.0; 2],
                },
                OMEGA,
            )
            .unwrap();
        assert_eq!(harmonic, oblique);
    }
}

fn incident_variation(arm: [f64; 3]) -> [f64; 3] {
    [
        0.5 * arm[1] + 0.2 * arm[2] * arm[2],
        -0.15 * arm[2],
        0.2 * arm[1],
    ]
}

#[test]
fn oblique_source_loads_and_work_follow_each_harmonic_and_incident_strip_velocity() {
    let rotor = flow_rotor();
    let (cl, cd) = tables();
    let model = PreparedRotorSections::new(&rotor, &cl, &cd, MU).unwrap();
    let rule = AzimuthQuadrature::new(64).unwrap();
    let velocity = [7.0, 0.8, -0.5];
    let rate = [11.0, 0.2, -0.3];
    let induction = HarmonicInduction {
        mean_mps: 2.0,
        first_mps: [0.2, -0.1],
    };
    let offsets = rule.section_offsets(&model, frame()).unwrap();
    let actual = rule
        .evaluate_with_incident_variation(
            &model,
            RHO,
            frame(),
            velocity,
            rate,
            induction,
            OMEGA,
            |sample, arm| {
                assert_eq!(arm, offsets[sample]);
                Ok(incident_variation(arm))
            },
        )
        .unwrap();

    // G1: independently sample midpoint azimuths, project lift/drag with unit
    // velocities, and evaluate the manufactured affine residual directly.
    // Spanwise velocity is deliberately nonzero but is not part of 2D strip Re.
    let mut force = [0.0; 3];
    let mut moment = [0.0; 3];
    let mut profile = 0.0;
    let mut induced_work = 0.0;
    let mut incident_work = 0.0;
    let points = 2048;
    for (station, dr) in rotor.stations.iter().zip([0.15, 0.2, 0.2, 0.25]) {
        let r = station.r_over_r;
        for k in 0..points {
            let theta = std::f64::consts::TAU * (f64::from(k) + 0.5) / f64::from(points);
            let arm = [0.0, r * theta.cos(), r * theta.sin()];
            let tangent = [0.0, -theta.sin(), theta.cos()];
            let tilt_velocity = cross([0.0, rate[1], rate[2]], arm);
            let delta = incident_variation(arm);
            let incident = core::array::from_fn(|j| velocity[j] + tilt_velocity[j] + delta[j]);
            let vi = 2.0 + 0.2 * arm[1] - 0.1 * arm[2];
            let ua = incident[0] + vi;
            let ut = OMEGA * r + dot(incident, tangent);
            let speed = ua.hypot(ut);
            let alpha = station.beta_rad - ua.atan2(ut);
            assert!(alpha.abs() < 0.25);
            let log_re = (RHO * speed * station.chord_m / MU).log10();
            let (cl, cd) = coefficients(alpha, rotor.camber_ratio, log_re);
            let q = 0.5 * RHO * speed * speed * station.chord_m * 3.0 * dr / f64::from(points);
            let axial = q * (cl * ut - cd * ua) / speed;
            let tangential = q * (cl * ua + cd * ut) / speed;
            let f = [axial, -tangential * tangent[1], -tangential * tangent[2]];
            let m = cross(arm, f);
            for j in 0..3 {
                force[j] += f[j];
                moment[j] += m[j];
            }
            profile += q * cd * speed;
            induced_work += axial * vi;
            incident_work += dot(f, delta);
        }
    }
    for j in 0..3 {
        close(actual.force_n[j], force[j], 4e-11);
        close(
            actual.hub_moment_nm[j],
            if j == 0 { 0.0 } else { moment[j] },
            4e-11,
        );
    }
    close(actual.torque_nm, -moment[0], 4e-11);
    close(actual.profile_dissipation_w, profile, 4e-11);
    close(actual.induced_work_w, induced_work, 4e-11);
    close(actual.incident_variation_work_w, incident_work, 4e-11);
    close(actual.power_residual_w, 0.0, 3e-10);
    assert!(actual.maximum_spanwise_speed_mps > 0.5);
    assert!(actual.hub_moment_nm[1].abs() + actual.hub_moment_nm[2].abs() > 0.1);
}

#[test]
fn swirling_source_sections_close_independent_momentum_and_every_power_channel() {
    let rotor = flow_rotor();
    let (cl, cd) = tables();
    let model = PreparedRotorSections::new(&rotor, &cl, &cd, MU).unwrap();
    let solved =
        swirl::bemt_solve(&model, RHO, 7.0, OMEGA, swirl::Controls::default(), None).unwrap();
    let mut totals = [0.0; 5];
    for ((station, accepted), dr) in rotor
        .stations
        .iter()
        .zip(&solved.stations)
        .zip([0.15, 0.2, 0.2, 0.25])
    {
        let r = station.r_over_r;
        let w = accepted.induction.axial_mps;
        let u = accepted.induction.tangential_mps;
        let ua = 7.0 + w;
        let ut = OMEGA * r - u;
        let speed = ua.hypot(ut);
        let alpha = station.beta_rad - ua.atan2(ut);
        let (cl, cd) = coefficients(
            alpha,
            rotor.camber_ratio,
            (RHO * speed * station.chord_m / MU).log10(),
        );
        let q = 0.5 * RHO * speed * speed * station.chord_m * 3.0 * dr;
        let thrust = q * (cl * ut - cd * ua) / speed;
        let torque = q * r * (cl * ua + cd * ut) / speed;
        let factor = |distance: f64| {
            2.0 / std::f64::consts::PI * (-1.5 * distance * speed / (r * ua.abs())).exp().acos()
        };
        let prandtl = (factor(1.0 - r) * factor(r - 0.2)).clamp(1e-3, 1.0);
        let momentum = 4.0 * std::f64::consts::PI * RHO * prandtl * r * ua * dr;
        close(accepted.thrust_n, thrust, 3e-13);
        close(accepted.torque_nm, torque, 3e-13);
        close(accepted.axial_momentum_flux_n, momentum * w, 3e-13);
        close(accepted.angular_momentum_flux_nm, momentum * r * u, 3e-13);
        close(thrust, momentum * w, 3e-10);
        close(torque, momentum * r * u, 3e-10);
        totals[0] += thrust;
        totals[1] += torque;
        totals[2] += thrust * w;
        totals[3] += torque * u / r;
        totals[4] += q * cd * speed;
    }
    close(solved.thrust_n, totals[0], 3e-13);
    close(solved.torque_nm, totals[1], 3e-13);
    close(solved.power.axial_induced_w, totals[2], 3e-13);
    close(solved.power.swirl_w, totals[3], 3e-13);
    close(solved.power.profile_drag_w, totals[4], 3e-13);
    close(
        OMEGA * totals[1],
        7.0 * totals[0] + totals[2] + totals[3] + totals[4],
        3e-13,
    );
    close(solved.power.residual_w, 0.0, 3e-11);
    assert!(
        solved
            .stations
            .iter()
            .all(|station| station.induction.tangential_mps > 0.0)
    );
}

#[test]
fn prepared_fitted_domain_refuses_across_every_force_path() {
    let rotor = flow_rotor();
    let (mut cl, cd) = tables();
    // The first two radial stations are admitted. The outer sections exceed
    // this fitted Reynolds range, so no partial rotor load may be returned.
    cl.patches[0].surface.axes[1].hi = 5.4;
    let model = PreparedRotorSections::new(&rotor, &cl, &cd, MU).unwrap();
    let wake = UniformAxialInflow::new(1.0, RHO).unwrap();
    let rule = AzimuthQuadrature::new(32).unwrap();
    let induction = HarmonicInduction {
        mean_mps: 2.0,
        first_mps: [0.0; 2],
    };
    for refusal in [
        wake.evaluate(&model, 7.0, 2.0, OMEGA).unwrap_err(),
        rule.evaluate(&model, RHO, frame(), [7.0, 0.0, 0.0], [0.0; 3], 2.0, OMEGA)
            .unwrap_err(),
        rule.evaluate_first_harmonic(
            &model,
            RHO,
            frame(),
            [7.0, 0.0, 0.0],
            [0.0; 3],
            induction,
            OMEGA,
        )
        .unwrap_err(),
        rule.evaluate_with_incident_variation(
            &model,
            RHO,
            frame(),
            [7.0, 0.0, 0.0],
            [0.0; 3],
            induction,
            OMEGA,
            |_, _| Ok([0.0; 3]),
        )
        .unwrap_err(),
        swirl::bemt_solve(&model, RHO, 7.0, OMEGA, swirl::Controls::default(), None).unwrap_err(),
    ] {
        assert_eq!(refusal.code, "station-section-domain");
        assert!(refusal.message.contains("outside the fitted box"));
    }
}
