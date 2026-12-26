//! A duckbill outlet and a relief flap, with answers worked out apart from
//! the solver.
use super::*;

const DT: f64 = 1.0 / 192_000.0;

fn outlet() -> (FlapSpec, FlapSetting) {
    (
        FlapSpec {
            width_m: 0.02,
            thickness_m: 0.003,
            hinge_m: [0.0, 0.006],
            quality_open: 2.0,
            quality_shut: 0.5,
            contact_stiffness: 3.0,
            downstream_area_m2: 4.0e-4,
            edge_sag_m: 0.0,
            edge_power: 2.0,
        },
        FlapSetting {
            mass_kg: 4.0e-4,
            stiffness_n_m: 900.0,
            rest_m: [0.001, -0.0004],
        },
    )
}

/// Shut and loaded, the flaps come to rest where springs, contact and the
/// pressure on their faces balance. The balance is solved here by fixed
/// point iteration.
#[test]
fn g2_shut_outlet_settles_on_the_static_balance() {
    let (spec, at) = outlet();
    let mut valve = FlapValve::new(spec, at).unwrap();
    let head = 60.0;
    let mut last = FlapReading::default();
    for _ in 0..60_000 {
        last = valve.step(DT, &at, 1.2, 1.5e-5, (head, 0.0), (0.0, 0.0), 0.0);
    }
    let [x, y] = valve.position_m;
    assert!(y < 0.0, "the outlet stands open");
    let k = 0.5 * at.stiffness_n_m;
    let push = 0.5 * spec.width_m * head;
    let (mut u, mut v) = (at.rest_m[0], at.rest_m[1]);
    for _ in 0..200 {
        let edge = spec.width_m * spec.thickness_m * 0.5 * head;
        (u, v) = (
            at.rest_m[0] - push * (v - spec.hinge_m[1]) / k,
            (k * at.rest_m[1] + push * (u - spec.hinge_m[0]) + edge)
                / (k * (1.0 + spec.contact_stiffness)),
        );
    }
    assert!(
        (x - u).abs() < 1.0e-8 && (y - v).abs() < 1.0e-8,
        "{x} {y} against {u} {v}"
    );
    assert!((last.contact_n + spec.contact_stiffness * k * y).abs() < 1.0e-12);
    assert_eq!(last.jet_m3_s, 0.0);
}

/// Held open, the slit passes what Bernoulli and the mixing behind it
/// allow, less a small viscous part.
#[test]
fn g2_open_outlet_passes_the_orifice_flow() {
    let (spec, mut at) = outlet();
    at.rest_m = [0.0, 0.0008];
    at.stiffness_n_m = 1.0e9;
    at.mass_kg = 1.0;
    let mut valve = FlapValve::new(spec, at).unwrap();
    let head = 1500.0;
    let mut r = FlapReading::default();
    for _ in 0..40_000 {
        r = valve.step(DT, &at, 1.2, 1.5e-5, (head, 0.0), (0.0, 0.0), 0.0);
    }
    let (a, b) = (valve.area_m2(), spec.downstream_area_m2);
    let ideal = (2.0 * head / 1.2 / (1.0 / (a * a) - 2.0 / b * (1.0 / a - 1.0 / b))).sqrt();
    assert!(
        r.jet_m3_s < ideal && r.jet_m3_s > 0.98 * ideal,
        "{} {ideal}",
        r.jet_m3_s
    );
}

/// Area and drag integral of a slit with curved edges against sums over
/// strips, and the power law of its area while it is shorter than the flaps:
/// 1.5 for the arcs of a vocal fold, 2 for the diamond of a duckbill.
#[test]
fn g2_curved_edges_close_from_the_ends_by_the_power_of_their_shape() {
    let (spec, _) = outlet();
    for power in [1.0, 1.25, 2.0, 4.0] {
        let s = FlapSpec {
            edge_sag_m: 1.0e-3,
            edge_power: power,
            ..spec
        };
        for gap in [0.05e-3, 0.4e-3, 1.0e-3, 1.7e-3] {
            let strips = 200_000;
            let (mut area, mut cube) = (0.0, 0.0);
            for i in 0..strips {
                let at = (f64::from(i) + 0.5) / f64::from(strips);
                let height = (gap - s.edge_sag_m * at.powf(power)).max(0.0);
                area += height;
                cube += height.powi(3);
            }
            let share = s.width_m / f64::from(strips);
            let (a, c) = s.slit(gap);
            assert!((a / (area * share) - 1.0).abs() < 1.0e-6, "{power} {gap}");
            assert!((c / (cube * share) - 1.0).abs() < 1.0e-6, "{power} {gap}");
        }
        let slope = (s.slit(0.4e-3).0 / s.slit(0.1e-3).0).ln() / 4.0_f64.ln();
        assert!(
            (slope - (1.0 + 1.0 / power)).abs() < 1.0e-9,
            "{power} {slope}"
        );
    }
}

/// The jet and the area it went through belong to one instant, so their
/// quotient stays under the speed the head allows while the slit shuts.
#[test]
fn g2_the_jet_of_a_closing_slit_is_never_faster_than_its_head() {
    let (spec, mut at) = outlet();
    let spec = FlapSpec {
        edge_sag_m: 1.0e-3,
        edge_power: 1.25,
        ..spec
    };
    // Held by stiff arms, so that the pinch alone decides the opening.
    at.rest_m = [0.0, 0.0006];
    at.stiffness_n_m = 1.0e9;
    at.mass_kg = 1.0;
    let mut valve = FlapValve::new(spec, at).unwrap();
    let head = 1500.0;
    let load = ((head, 0.0), (0.0, 0.0));
    for _ in 0..20_000 {
        valve.step(DT, &at, 1.2, 1.5e-5, load.0, load.1, 0.0);
    }
    // A slow pinch: gas in the slit has time to follow.
    let open = at.rest_m[1];
    let limit = (2.0 * head / 1.2_f64).sqrt() * 1.35;
    let (mut fastest, mut shut) = (0.0_f64, false);
    for i in 0..60_000 {
        at.rest_m[1] = open - 1.4e-3 * f64::from(i) / 60_000.0;
        let r = valve.step(DT, &at, 1.2, 1.5e-5, load.0, load.1, 0.0);
        if r.jet_m3_s > 0.0 {
            fastest = fastest.max(r.jet_m3_s / valve.jet_area_m2());
        } else {
            shut = true;
        }
    }
    assert!(
        shut && fastest < limit && fastest > 0.5 * limit,
        "{fastest} {limit}"
    );
}

/// The force of the pressure drop does exactly the work of the volume it
/// moves, so a pair with no jet cannot gain energy from a passive load.
#[test]
fn g1_swept_volume_and_pressure_force_exchange_equal_work() {
    let (spec, at) = outlet();
    let mut valve = FlapValve::new(
        FlapSpec {
            thickness_m: 1.0e-12,
            contact_stiffness: 0.0,
            quality_open: 1.0e9,
            quality_shut: 1.0e9,
            ..spec
        },
        at,
    )
    .unwrap();
    // Shut well inside, against two springs of gas.
    valve.position_m = [0.0012, -0.004];
    let at = FlapSetting {
        rest_m: [0.001, -0.004],
        ..at
    };
    let stiffness = [2.0e10, 3.0e10];
    let mut stored = [0.0_f64; 2];
    let mut worst = 0.0_f64;
    let mut start = 0.0;
    for i in 0..40_000 {
        let load = |n: usize| (stored[n], 0.5 * DT * stiffness[n]);
        let r = valve.step(DT, &at, 1.2, 0.0, load(0), load(1), 0.0);
        assert_eq!(r.jet_m3_s, 0.0);
        stored[0] -= DT * stiffness[0] * r.swept_m3_s;
        stored[1] += DT * stiffness[1] * r.swept_m3_s;
        let gas: f64 = (0..2)
            .map(|n| 0.5 * stored[n] * stored[n] / stiffness[n])
            .sum();
        let springs: f64 = (0..2)
            .map(|n| {
                0.5 * at.stiffness_n_m * (valve.position_m[n] - at.rest_m[n]).powi(2)
                    + 0.5 * at.mass_kg * valve.velocity_m_s[n].powi(2)
            })
            .sum();
        let total = gas + springs;
        if i == 200 {
            start = total;
        }
        if i > 200 {
            worst = worst.max((total / start - 1.0).abs());
        }
    }
    assert!(worst < 0.03, "{worst}");
}

/// A pressure in series with the jet moves the same flow as that much more
/// head, and leaves the force on the flaps alone.
#[test]
fn g2_unsteady_pressure_drives_the_jet_and_not_the_flaps() {
    let (spec, mut at) = outlet();
    at.rest_m = [0.0, 0.0008];
    let settle = |stiffness: f64, head: f64, series: f64| {
        // The mass goes with the stiffness, so both pairs swing at 755 Hz.
        let at = FlapSetting {
            stiffness_n_m: stiffness,
            mass_kg: stiffness * at.mass_kg / 9.0e3,
            ..at
        };
        let mut valve = FlapValve::new(spec, at).unwrap();
        let mut r = FlapReading::default();
        for _ in 0..60_000 {
            r = valve.step(DT, &at, 1.2, 1.5e-5, (head, 0.0), (0.0, 0.0), series);
        }
        (r.jet_m3_s, valve.position_m)
    };
    let (by_head, _) = settle(1.0e9, 1500.0, 0.0);
    let (by_series, _) = settle(1.0e9, 1100.0, 400.0);
    assert!(
        (by_head / by_series - 1.0).abs() < 1.0e-5,
        "{by_head} {by_series}"
    );
    // With no head the soft flaps feel only the suction in the slit.
    let (jet, at_rest) = settle(9.0e3, 0.0, 400.0);
    let suction = -1.2 * {
        let (a, b) = (
            1.0 / (spec.width_m * 2.0 * at_rest[1]),
            1.0 / spec.downstream_area_m2,
        );
        b * (a - b) * jet * jet
    };
    let expect = 0.0008 + spec.width_m * spec.thickness_m * suction / 4.5e3;
    assert!(
        jet > 0.0 && (at_rest[1] - expect).abs() < 1.0e-9,
        "{} {expect}",
        at_rest[1]
    );
}
