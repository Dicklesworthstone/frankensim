//! Cases outside music: a siren duct, a bypassed exhaust, a hammered pipe.
use super::*;

const DT: f64 = 1.0 / 192_000.0;

fn air() -> GasMedium {
    GasMedium {
        density: 1.2,
        bulk_modulus: 1.4 * 101_325.0,
        kinematic_viscosity: 0.0,
        prandtl: 0.71,
        gamma: 1.4,
    }
}

fn pipe(length: f64, radius: f64, gas: GasMedium) -> LineSpec {
    LineSpec {
        stations_m: vec![[0.0, radius], [length, radius]],
        gas: [gas; 2],
    }
}

// Pull a sealed pneumatic strut, then compare the integrated compression
// and the reaction on its handle against conservation of gas and p A.
#[test]
fn g1_strut_sweeps_area_times_stroke() {
    let (l, r, stroke) = (1.0, 0.015, 0.001);
    let mut net = LineNetwork::new(DT);
    net.set_finite_amplitude(false);
    let n = net.add_line(&pipe(l, r, air()), 1.2).unwrap().len() - 1;
    let span = 10..n - 9;
    assert!(net.add_extension(0..n, 0.0).is_err());
    assert!(net.add_extension(4..5, 0.0).is_err());
    let id = net.add_extension(span.clone(), 0.0).unwrap();
    assert!(net.add_extension(span.clone(), 0.0).is_err());
    assert!(net.extend(id, -stroke).is_err());
    net.settle(1.0);
    for k in 1..=4096 {
        net.begin();
        net.extend(id, stroke * k as f64 / 4096.0).unwrap();
        net.finish();
    }
    net.begin();
    let area = PI * r * r;
    let compressed: f64 = (0..=n)
        .map(|i| net.pressures()[i] * net.volume_m3(i) / air().bulk_modulus)
        .sum();
    assert!((compressed / (area * stroke) + 1.0).abs() < 1e-10);
    let force = net.extend(id, stroke).unwrap();
    let expected = -air().bulk_modulus * stroke / (l + stroke) * area;
    assert!(
        (force / expected - 1.0).abs() < 0.01,
        "{force} vs {expected}"
    );
}

#[test]
fn g2_telescope_changes_transit_by_added_length_over_c() {
    let transit = |extension: Option<f64>| {
        let mut net = LineNetwork::new(DT);
        let n = net.add_line(&pipe(1.0, 0.01, air()), 1.2).unwrap().len() - 1;
        let id = extension.map(|start| net.add_extension(2..n - 1, start).unwrap());
        let mut samples = Vec::new();
        for k in 0..1100 {
            net.begin();
            if let Some(i) = id {
                net.extend(i, extension.unwrap()).unwrap();
            }
            samples.push(net.pressures()[n]);
            net.inject(0, 1e-7 * (-((k as f64 - 80.0) / 22.0).powi(2)).exp());
            net.finish();
        }
        samples
    };
    let direct = transit(None);
    assert_eq!(direct, transit(Some(0.0)));
    let peak = |p: &[f64]| {
        p.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap()
            .0
    };
    let delay = peak(&transit(Some(0.48))) - peak(&direct);
    assert!((delay as f64 * DT - 0.48 / air().sound_speed()).abs() < 2.0 * DT);
}

fn component(x: &[f64], hz: f64) -> f64 {
    let (mut c, mut s) = (0.0, 0.0);
    for (i, v) in x.iter().enumerate() {
        let a = std::f64::consts::TAU * hz * i as f64 * DT;
        c += v * a.cos();
        s += v * a.sin();
    }
    2.0 * c.hypot(s) / x.len() as f64
}

/// A pure tone sent down a long lossless duct grows harmonics as Fubini
/// (1935) found: `p_n = p 2 J_n(n s) / (n s)`, `s` = distance over shock
/// distance. Nothing in the solver knows that series.
#[test]
fn g2_tone_in_a_siren_duct_grows_the_fubini_harmonics() {
    let gas = air();
    let c = gas.sound_speed();
    let (radius, hz, amplitude) = (0.02, 1000.0, 3000.0);
    let area = PI * radius * radius;
    let mut net = LineNetwork::new(DT);
    let line = net.add_line(&pipe(8.0, radius, gas), 1.06).unwrap();
    let dx = 8.0 / (line.len() - 1) as f64;
    let shock = gas.bulk_modulus * c / (1.2 * std::f64::consts::TAU * hz * amplitude);
    let station = (0.5 * shock / dx).round();
    let sigma = station * dx / shock;
    let mut record = Vec::new();
    let period = (1.0 / (hz * DT)) as usize;
    let arrival = (station * dx / c / DT) as usize + 6 * period;
    // Stop before the far wall answers.
    for i in 0..arrival + 4 * period {
        net.begin();
        let t = (i as f64 + 0.5) * DT;
        let ramp = (t * hz / 4.0).min(1.0);
        net.inject(
            0,
            ramp * area * amplitude / (gas.density * c) * (std::f64::consts::TAU * hz * t).sin(),
        );
        net.finish();
        if i >= arrival {
            record.push(net.pressures()[station as usize]);
        }
    }
    let first = component(&record, hz);
    // Bessel functions by their series, evaluated here.
    let j = |n: i32, x: f64| {
        let mut term = (0..n).fold(1.0, |a, k| a * 0.5 * x / f64::from(k + 1));
        let mut sum = term;
        for k in 1..20 {
            term *= -0.25 * x * x / f64::from(k * (k + n));
            sum += term;
        }
        sum
    };
    for n in 1..=4 {
        let s = f64::from(n) * sigma;
        let expected = 2.0 * j(n, s) / s;
        let got = component(&record, f64::from(n) * hz) / amplitude;
        assert!(
            (got - expected).abs() < 0.02,
            "harmonic {n}: {got} against {expected}"
        );
    }
    assert!(first < amplitude);
}

/// The linear switch removes the growth and nothing else.
#[test]
fn g0_tangent_law_grows_no_harmonics() {
    let gas = air();
    let mut net = LineNetwork::new(DT);
    net.set_finite_amplitude(false);
    net.add_line(&pipe(3.0, 0.02, gas), 1.06).unwrap();
    let mut record = Vec::new();
    for i in 0..1728 {
        net.begin();
        let t = (i as f64 + 0.5) * DT;
        net.inject(
            0,
            0.01 * (std::f64::consts::TAU * 1000.0 * t).sin() * (t * 500.0).min(1.0),
        );
        net.finish();
        if i >= 1152 {
            record.push(net.pressures()[300]);
        }
    }
    assert!(component(&record, 2000.0) < 2.0e-3 * component(&record, 1000.0));
}

fn bypass(u: f64) -> (f64, f64) {
    // Two metres of pipe, a flap, and a loop of 0.6 m beside it.
    let gas = air();
    let radius = 0.015;
    let area = PI * radius * radius;
    let mut net = LineNetwork::new(DT);
    let a = net.add_line(&pipe(1.0, radius, gas), 1.06).unwrap();
    let b = net.add_line(&pipe(3.0, radius, gas), 1.06).unwrap();
    let around = net.add_line(&pipe(0.6, radius, gas), 1.06).unwrap();
    let cell = 1.06 * gas.sound_speed() * DT;
    let mut ports = Vec::new();
    for (from, to) in [
        (a.end - 1, b.start),
        (a.end - 1, around.start),
        (around.end - 1, b.start),
    ] {
        ports.push(
            net.add_port(PortSpec {
                from,
                to,
                length_m: cell,
                area_m2: area,
                duct_area_m2: area,
                contraction: 0.62,
            })
            .unwrap(),
        );
    }
    for node in [a.end - 1, b.start, around.start, around.end - 1] {
        net.enlarge(node, 0.5 * cell * area);
    }
    net.set_port_area(ports[0], area * (1.0 - u));
    net.set_port_area(ports[1], area * u);
    net.set_port_area(ports[2], area * u);
    let probe = b.start + 100;
    let (mut best, mut at) = (0.0, 0);
    for i in 0..2400 {
        net.begin();
        let x = (i as f64 - 60.0) / 15.0;
        net.inject(0, 1.0e-6 * (-x * x).exp());
        net.finish();
        let p = net.pressures()[probe];
        if p > best {
            (best, at) = (p, i);
        }
    }
    (at as f64 * DT * gas.sound_speed(), best)
}

/// Routing a pipe through a side loop delays a pulse by the loop and the
/// second passage it has to cross.
#[test]
fn g2_bypass_lengthens_the_path_by_its_own_length() {
    let (straight, p0) = bypass(0.0);
    let (around, p1) = bypass(1.0);
    let longer = 0.6 + 1.06 * air().sound_speed() * DT;
    assert!(
        (around - straight - longer).abs() < 0.003,
        "{} against {longer}",
        around - straight
    );
    assert!((p1 / p0 - 1.0).abs() < 0.03, "{p1} {p0}");
    // Half way the pulse divides and a part goes back.
    let (_, half) = bypass(0.5);
    assert!(half < 0.95 * p0);
}

/// Shutting a port on a moving column strands the pressure behind it and
/// never makes energy.
#[test]
fn g1_shutting_a_port_on_moving_gas_only_loses_energy() {
    let gas = air();
    let mut net = LineNetwork::new(DT);
    net.set_finite_amplitude(false);
    let a = net.add_line(&pipe(0.5, 0.01, gas), 1.06).unwrap();
    let b = net.add_line(&pipe(0.4, 0.01, gas), 1.06).unwrap();
    let area = PI * 1.0e-4;
    let port = net
        .add_port(PortSpec {
            from: a.end - 1,
            to: b.start,
            length_m: 0.004,
            area_m2: area,
            duct_area_m2: area,
            contraction: 0.62,
        })
        .unwrap();
    for node in [a.end - 1, b.start] {
        net.enlarge(node, 0.5 * 0.004 * area);
    }
    for i in a.clone() {
        net.y[i] = 500.0;
    }
    let energy = |net: &LineNetwork| {
        let stored: f64 = (0..net.y.len())
            .map(|i| net.y[i] * net.y[i] * net.volumes[i] / (2.0 * gas.bulk_modulus))
            .sum();
        let moving: f64 = net
            .q
            .iter()
            .zip(&net.edge_gain)
            .filter(|e| *e.1 > 0.0)
            .map(|(q, g)| 0.5 * DT / g * q * q)
            .sum();
        stored + moving
    };
    let start = energy(&net);
    let mut worst = 0.0_f64;
    for i in 0..4000 {
        net.set_port_area(port, area * (1.0 - i as f64 / 1200.0).max(0.0));
        net.begin();
        net.finish();
        worst = worst.max(energy(&net));
    }
    // Staggered in time, so this sum breathes by a small part of itself.
    assert!(worst < 1.03 * start, "{worst} {start}");
    assert!(energy(&net) < start);
    assert_eq!(net.port_flow(port), 0.0);
}

/// The branch behind a shut bypass flap that has fallen silent costs no
/// work, and leaving it out changes nothing: the main duct stays the same to
/// the last bit, and once the flap opens again the two solves differ by no
/// more than the pressure that was forgotten.
#[test]
fn g1_a_silent_branch_behind_a_shut_flap_rests() {
    const QUIET: f64 = 0.5;
    let mut gas = air();
    gas.kinematic_viscosity = 1.5e-5;
    let area = PI * 1.0e-4;
    let build = || {
        let mut net = LineNetwork::new(DT);
        let main = net.add_line(&pipe(1.0, 0.01, gas), 1.06).unwrap();
        let branch = net.add_line(&pipe(0.3, 0.01, gas), 1.06).unwrap();
        let flap = net
            .add_port(PortSpec {
                from: main.start + 200,
                to: branch.start,
                length_m: 0.004,
                area_m2: area,
                duct_area_m2: area,
                contraction: 0.62,
            })
            .unwrap();
        net.enlarge(main.start + 200, 0.5 * 0.004 * area);
        net.enlarge(branch.start, 0.5 * 0.004 * area);
        net.add_open_end(main.end - 1, 0.01, gas);
        (net, main, branch, flap)
    };
    let (mut whole, main, branch, flap) = build();
    let (mut lazy, ..) = build();
    let all = lazy.awake_nodes();
    assert_eq!(all, main.len() + branch.len());
    let pulse = |i: usize| 2.0e-5 * (-((i as f64 % 9600.0 - 60.0) / 15.0).powi(2)).exp();
    let run = |net: &mut LineNetwork, i: usize, open: f64| {
        net.set_port_area(flap, area * open);
        net.begin();
        net.inject(0, pulse(i));
        net.finish();
    };
    let apart = |a: &LineNetwork, b: &LineNetwork| {
        a.pressures()
            .iter()
            .zip(b.pressures())
            .fold(0.0_f64, |m, (p, q)| m.max((p - q).abs()))
    };
    let mut rested = 0;
    // Open, then shut while the branch is loud, long enough to die away.
    for i in 0..96_000 {
        let open = (1.0 - (i as f64 - 2400.0) / 600.0).clamp(0.0, 1.0);
        run(&mut whole, i, open);
        run(&mut lazy, i, open);
        if i % 256 == 0 {
            lazy.settle(QUIET);
        }
        if lazy.awake_nodes() < all {
            rested += 1;
            assert!(apart(&whole, &lazy) < 3.0 * QUIET);
        } else {
            // It never rests while the flap is open or the branch sounds.
            assert_eq!(whole.pressures(), lazy.pressures());
        }
        assert_eq!(
            whole.pressures()[main.clone()],
            lazy.pressures()[main.clone()]
        );
    }
    assert!(rested > 19_200, "{rested}");
    // A port that opens wakes it.
    for i in 0..2400 {
        run(&mut whole, i, 1.0);
        run(&mut lazy, i, 1.0);
        assert!(apart(&whole, &lazy) < 3.0 * QUIET);
    }
    assert_eq!(lazy.awake_nodes(), all);
}

/// Attenuation of a tone in a narrow pipe against Kirchhoff's wide-tube
/// law. The solver holds that law as five lags fitted to `sqrt(s)`, never to
/// a decay.
#[test]
fn g2_thermoviscous_decay_matches_kirchhoff() {
    let gas = GasMedium {
        kinematic_viscosity: 1.5e-5,
        ..air()
    };
    let radius = 0.005;
    for hz in [250.0, 1000.0, 4000.0] {
        let mut net = LineNetwork::new(DT);
        net.set_finite_amplitude(false);
        let line = net.add_line(&pipe(6.0, radius, gas), 1.06).unwrap();
        let dx = 6.0 / (line.len() - 1) as f64;
        let (near, far) = ((0.5 / dx) as usize, (3.5 / dx) as usize);
        let (mut a, mut b) = (Vec::new(), Vec::new());
        let period = (1.0 / (hz * DT)).round() as usize;
        let from = (4.3 / gas.sound_speed() / DT) as usize;
        let count = (768 / period).max(1) * period;
        for i in 0..from + count {
            net.begin();
            let t = (i as f64 + 0.5) * DT;
            net.inject(
                0,
                1.0e-5 * (std::f64::consts::TAU * hz * t).sin() * (t * 1000.0).min(1.0),
            );
            net.finish();
            if i >= from {
                a.push(net.pressures()[near]);
                b.push(net.pressures()[far]);
            }
        }
        let got = (component(&a, hz) / component(&b, hz)).ln() / 3.0;
        let omega = std::f64::consts::TAU * hz;
        let expected = (0.5 * omega * 1.5e-5_f64).sqrt() / (radius * gas.sound_speed())
            * (1.0 + 0.4 / 0.71_f64.sqrt());
        assert!(
            (got / expected - 1.0).abs() < 0.04,
            "{hz} Hz: {got} against {expected}"
        );
    }
}

/// A pulse sent down a pipe reaches the open end once. What the end reports
/// as its arriving wave is that pulse, seen halfway down before it got
/// there, whatever part of it the opening then sends back.
#[test]
fn g2_open_end_reports_the_wave_that_arrives() {
    let gas = air();
    let radius = 0.05;
    let mut net = LineNetwork::new(DT);
    net.set_finite_amplitude(false);
    let line = net.add_line(&pipe(4.0, radius, gas), 1.06).unwrap();
    let end = net.add_open_end(line.end - 1, radius, gas);
    let per_pa = PI * radius * radius / (gas.density * gas.sound_speed());
    let (mut passing, mut arriving, mut leaving) = (Vec::new(), Vec::new(), Vec::new());
    // Stop before the echo comes back from the closed end.
    for i in 0..(7.0 / gas.sound_speed() / DT) as usize {
        net.begin();
        let t = i as f64 * DT / 1.0e-3;
        let shape = if t < 1.0 { (PI * t).sin().powi(2) } else { 0.0 };
        net.inject(0, 1.0e-3 * shape);
        net.finish();
        if i < (5.5 / gas.sound_speed() / DT) as usize {
            passing.push(net.pressures()[line.len() / 2] * per_pa);
        }
        arriving.push(net.outlet_wave(end));
        leaving.push(net.outlet_flow(end));
    }
    let peak = |x: &[f64]| x.iter().fold(0.0_f64, |a, &b| a.max(b));
    assert!((peak(&arriving) / (2.0 * peak(&passing)) - 1.0).abs() < 0.01);
    let (sum, seen): (f64, f64) = (arriving.iter().sum(), passing.iter().sum());
    assert!((sum / (2.0 * seen) - 1.0).abs() < 0.01, "{sum} {seen}");
    // The plain flow has another shape: the opening's inertia holds it back.
    assert!(peak(&leaving) < 0.97 * peak(&arriving));
}
