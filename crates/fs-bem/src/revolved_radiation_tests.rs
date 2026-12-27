//! The sphere has every answer in closed form; the can has the laws of a small
//! source and of reciprocity.

use super::*;

fn ball(pieces: usize) -> Vec<(f64, f64)> {
    (0..=pieces)
        .map(|i| {
            let (s, c) = det::sin_cos(PI * i as f64 / pieces as f64);
            (if i == 0 || i == pieces { 0.0 } else { s }, -c)
        })
        .collect()
}

/// `-h_l(x) / (i h_l'(x))`: what the gas outside a unit sphere answers to the
/// spherical harmonic of degree `l`, per unit of `rho c`.
fn sphere_impedance(l: usize, x: f64) -> C64 {
    let (s, c) = det::sin_cos(x);
    let wave = C64::new(c, s);
    let mut below = wave.scale(1.0 / x); // h_{-1}
    let mut here = wave * C64::new(0.0, -1.0 / x); // h_0
    for degree in 0..l {
        let next = here.scale((2 * degree + 1) as f64 / x) - below;
        below = here;
        here = next;
    }
    let slope = below - here.scale((l + 1) as f64 / x);
    here * C64::new(0.0, 1.0) / slope
}

/// Degree, order and value of a few associated Legendre functions, by the height.
type Harmonic = (usize, usize, fn(f64) -> f64);
const HARMONICS: [Harmonic; 6] = [
    (0, 0, |_| 1.0),
    (1, 0, |z| z),
    (2, 0, |z| 1.5 * z * z - 0.5),
    (1, 1, |z| (1.0 - z * z).max(0.0).sqrt()),
    (2, 1, |z| z * (1.0 - z * z).max(0.0).sqrt()),
    (2, 2, |z| 1.0 - z * z),
];

fn harmonics(body: &RevolvedBody) -> Vec<(Motion, Vec<usize>)> {
    (0..3)
        .map(|order| {
            let (mut shapes, mut degrees) = (vec![], vec![]);
            for (l, _, shape) in HARMONICS.iter().filter(|h| h.1 == order) {
                shapes.push(body.nodes().iter().map(|p| shape(p.height / det::hypot(p.radius, p.height))).collect());
                degrees.push(*l);
            }
            (Motion { order, shapes }, degrees)
        })
        .collect()
}

/// Largest relative error of the diagonal loads and their far resistances.
fn sphere_error(body: &RevolvedBody, k: f64) -> Result<f64, String> {
    let driven = harmonics(body);
    let motions: Vec<Motion> = driven.iter().map(|d| d.0.clone()).collect();
    let mut worst = 0.0f64;
    for (load, (motion, degrees)) in body.loads(k, &motions)?.iter().zip(&driven) {
        let n = degrees.len();
        let share = if motion.order == 0 { 1.0 } else { 0.5 };
        for (i, &l) in degrees.iter().enumerate() {
            let square: f64 =
                body.nodes().iter().zip(&motion.shapes[i]).map(|(p, v)| share * p.area * v * v).sum();
            let exact = sphere_impedance(l, k);
            worst = worst.max((load.impedance[i * n + i].scale(1.0 / square) - exact).abs() / exact.abs());
            worst = worst.max((load.resistance[i * n + i] / square - exact.re).abs() / exact.re);
        }
    }
    Ok(worst)
}

#[test]
fn g1_a_sphere_meets_the_spherical_waves_also_at_the_resonances_of_its_inside() {
    let body = RevolvedBody::new(&ball(48), 5.0, 1).unwrap();
    // pi and 4.4934 are inner resonances of the unit sphere (degrees 0 and 1).
    for k in [0.1, 1.0, PI, 4.493_409_457_909_064] {
        let error = sphere_error(&body, k).unwrap();
        assert!(error < 6e-3, "k = {k}: {error:.2e}");
    }
}

#[test]
fn g3_only_the_points_inside_refuse_a_ghost_that_the_surface_equation_admits() {
    // At k = pi equal pressure all round a sphere that does not move solves the
    // surface equation. Seen from inside, that pressure is not silence.
    let body = RevolvedBody::new(&ball(48), 5.0, 1).unwrap();
    let n = body.nodes.len();
    let ghost = |k: f64| {
        let kernels = body.kernels(k, 0);
        let seen = |row: usize| kernels[row * n..(row + 1) * n].iter().fold(C64::ZERO, |sum, g| sum + g[1]);
        let surface = (0..n).map(|row| (C64::from_re(0.5) - seen(row)).abs()).fold(0.0, f64::max);
        let inside = (n..n + body.inside.len()).map(|row| seen(row).abs()).fold(0.0, f64::max);
        (surface, inside)
    };
    let (surface, inside) = ghost(PI);
    assert!(surface < 0.01 && inside > 0.5, "on the surface {surface:.1e}, inside {inside:.1e}");
    let (elsewhere, _) = ghost(1.0);
    assert!(elsewhere > 0.5, "off the resonance the surface equation refuses it too: {elsewhere:.1e}");
}

/// A can of unit radius: a piston in its upper end, a wave of one nodal line
/// there, and a piston in its lower end.
fn can(depth: f64, k: f64, refinement: usize) -> (RevolvedBody, Vec<Motion>) {
    let body = RevolvedBody::new(&[(0.0, -depth), (1.0, -depth), (1.0, 0.0), (0.0, 0.0)], k, refinement).unwrap();
    let on = |height: f64, shape: fn(f64) -> f64| -> Vec<f64> {
        body.nodes()
            .iter()
            .map(|p| if p.normal[0] == 0.0 && (p.height - height).abs() < 1e-12 { shape(p.radius) } else { 0.0 })
            .collect()
    };
    let motions = vec![
        Motion { order: 0, shapes: vec![on(0.0, |_| 1.0), on(0.0, |r| 1.0 - r * r), on(-depth, |_| 1.0)] },
        Motion { order: 1, shapes: vec![on(0.0, |r| r * (1.0 - r * r)), on(-depth, |r| r)] },
    ];
    (body, motions)
}

#[test]
fn g1_a_small_can_with_a_piston_radiates_as_a_point_source() {
    let (body, motions) = can(1.5, 0.05, 1);
    let loads = body.loads(0.05, &motions).unwrap();
    // R = k^2 S^2 / (4 pi) for any small source of volume velocity S v; the
    // next term is of order k^2.
    let expected = 0.05f64.powi(2) * PI * PI / (4.0 * PI);
    let r = loads[0].resistance[0];
    assert!((r / expected - 1.0).abs() < 5e-3, "{r} against {expected}");
    // Both ends breathing out is one source of twice the strength.
    let both = r + 2.0 * loads[0].resistance[2] + loads[0].resistance[8];
    assert!((both / (4.0 * expected) - 1.0).abs() < 5e-3, "{both}");
    // The gas on the piston moves as a mass: more than the 0.61 radii at a thin
    // tube's mouth, less than the 8 / (3 pi) = 0.85 in a wall.
    let mass = -loads[0].impedance[0].im / 0.05 / PI;
    assert!((0.62..0.84).contains(&mass), "{mass}");
}

#[test]
fn g3_the_two_ends_of_a_can_answer_each_other_alike_and_power_arrives() {
    for k in [0.3, 2.0, 3.9, 7.5] {
        let (body, motions) = can(1.0, 8.0, 1);
        for load in body.loads(k, &motions).unwrap() {
            let n = motions[load.order].shapes.len();
            let largest = load.impedance.iter().fold(0.0f64, |a, z| a.max(z.abs()));
            for r in 0..n {
                for s in 0..r {
                    let apart = (load.impedance[r * n + s] - load.impedance[s * n + r]).abs();
                    assert!(apart < 2e-3 * largest, "k {k} order {}: {apart:.1e} of {largest:.1e}", load.order);
                }
            }
            assert!(load.power_defect < 5e-3, "k {k} order {}: {:.1e}", load.order, load.power_defect);
        }
    }
}

#[test]
fn g3_a_finer_outline_changes_little_and_a_foreign_one_is_refused() {
    let at = |refinement| {
        let (body, motions) = can(1.0, 6.0, refinement);
        body.loads(6.0, &motions).unwrap()[1].impedance[0]
    };
    let (coarse, fine) = (at(1), at(2));
    assert!((coarse - fine).abs() < 1e-3 * fine.abs(), "{coarse:?} {fine:?}");

    let good = [(0.0, -1.0), (1.0, -1.0), (1.0, 0.0), (0.0, 0.0)];
    assert!(RevolvedBody::new(&good[1..], 1.0, 1).is_err(), "it starts off the axis");
    assert!(RevolvedBody::new(&[(0.0, 0.0), (1.0, 0.0), (1.0, -1.0), (0.0, -1.0)], 1.0, 1).is_err(), "downwards");
    assert!(RevolvedBody::new(&good, 1e6, 1).is_err(), "too many unknowns");
    // Layers towards a corner end before they are thinner than the numbers that place them.
    let spindle = RevolvedBody::new(&[(0.0, 0.0), (1.0, 0.1), (0.0, 0.2)], 1.0, 36).unwrap();
    assert!(spindle.nodes().iter().all(|n| n.area > 0.0 && (n.normal[0].hypot(n.normal[1]) - 1.0).abs() < 1e-6));
    let (body, motions) = can(1.0, 1.0, 1);
    assert!(body.loads(1.5, &motions).is_err(), "above its wavenumber");
    assert!(body.loads(0.5, &[Motion { order: 0, shapes: vec![vec![1.0; 3]] }]).is_err(), "another length");
}

#[test]
fn g1_plane_waves_on_a_sphere_leave_the_pressure_of_its_series() {
    // p = sum (2 l + 1) (-i)^l P_l(cos) i / (x^2 h_l'(x)) on a unit sphere at rest.
    let body = RevolvedBody::new(&ball(60), 9.0, 1).unwrap();
    let series = |x: f64, cos: f64| {
        let (s, c) = det::sin_cos(x);
        let wave = C64::new(c, s);
        let (mut below, mut here) = (wave.scale(1.0 / x), wave * C64::new(0.0, -1.0 / x));
        let (mut p_below, mut p_here) = (0.0, 1.0);
        let mut turn = C64::ONE;
        let mut sum = C64::ZERO;
        for l in 0..30 {
            let odd = (2 * l + 1) as f64;
            let slope = below - here.scale((l + 1) as f64 / x);
            sum = sum + turn * C64::new(0.0, odd * p_here / (x * x)) / slope;
            (below, here) = (here, here.scale(odd / x) - below);
            (p_below, p_here) = (p_here, (odd * cos * p_here - l as f64 * p_below) / (l + 1) as f64);
            turn = turn * C64::new(0.0, -1.0);
        }
        sum
    };
    for k in [0.2, 4.493_409_457_909_064, 9.0] {
        let lit = body.under_plane_waves(k, &[1.0, 0.3]).unwrap();
        for (node, place) in body.nodes().iter().enumerate() {
            let along = lit[0][0][node];
            let error = (along - series(k, place.height)).abs();
            assert!(error < 2e-2, "k {k}, height {}: {error:.1e}", place.height);
            // The same wave from another side, seen at the azimuth of its own half plane.
            let aslant = lit.iter().fold(C64::ZERO, |sum, order| sum + order[1][node]);
            let cos = 0.3 * place.height + (1.0f64 - 0.09).sqrt() * place.radius;
            let error = (aslant - series(k, cos)).abs();
            assert!(error < 2e-2, "k {k}, from 0.3, height {}: {error:.1e}", place.height);
        }
    }
}

#[test]
fn g3_what_a_piston_sends_out_is_what_plane_waves_bring_it() {
    // Reciprocity: a surface moving as `v` sends F(d) = k / (4 pi) int v P_d dS
    // far away, P_d the pressure that a plane wave from d leaves on the body at
    // rest. Its squares over all directions are the resistance, which `loads`
    // finds from another kernel.
    let k = 4.0;
    let (body, motions) = can(1.4, k, 1);
    let (cosines, weights) = gauss_legendre(24);
    let lit = body.under_plane_waves(k, &cosines).unwrap();
    for (load, motion) in body.loads(k, &motions).unwrap().iter().zip(&motions) {
        let turn = if motion.order == 0 { 2.0 * PI } else { PI };
        let share = if motion.order == 0 { 1.0 } else { 0.5 };
        let count = motion.shapes.len();
        for (i, shape) in motion.shapes.iter().enumerate() {
            let power: f64 = lit[motion.order]
                .iter()
                .zip(&weights)
                .map(|(pressure, w)| {
                    let far = body.nodes().iter().zip(shape).zip(pressure).fold(C64::ZERO, |sum, ((node, &v), p)| {
                        sum + p.scale(share * k / (4.0 * PI) * node.area * v)
                    });
                    turn * w * (far.re * far.re + far.im * far.im)
                })
                .sum();
            let resistance = load.resistance[i * count + i];
            assert!((power / resistance - 1.0).abs() < 1e-2, "order {} shape {i}: {power} against {resistance}", motion.order);
        }
    }
    assert!(body.under_plane_waves(k, &[1.1]).is_err(), "no such direction");
    assert!(body.under_plane_waves(2.0 * k, &[0.5]).is_err(), "above its wavenumber");
}

#[test]
fn g1_an_end_is_heard_as_in_free_space_when_small_and_as_in_a_wall_when_large() {
    let cosines = [1.0, 0.5, 0.0, -0.5, -1.0];
    let at = |k: f64| can(1.6, k, 1).0.end_against_wall(k, &cosines).unwrap();
    // A source small against the wave sends half the wall's pressure to every side.
    for v in at(0.03) {
        assert!((v - C64::from_re(0.5)).abs() < 0.03, "{v:?}");
    }
    let large = at(16.0);
    // The wall's own along the axis, half of it level with the end, little behind.
    assert!((large[0] - C64::ONE).abs() < 0.03, "{:?}", large[0]);
    assert!((large[2].abs() - 0.53).abs() < 0.04, "{:?}", large[2]);
    assert!(large[3].abs() < 0.15 && large[4].abs() < 0.05, "{:?} {:?}", large[3], large[4]);
    // Raising the body moves every sound and its reference alike.
    let raised = RevolvedBody::new(&[(0.0, 0.7), (1.0, 0.7), (1.0, 2.3), (0.0, 2.3)], 3.0, 1).unwrap();
    for (a, b) in raised.end_against_wall(3.0, &cosines).unwrap().iter().zip(&can(1.6, 3.0, 1).0.end_against_wall(3.0, &cosines).unwrap()) {
        assert!((*a - *b).abs() < 2e-3, "{a:?} {b:?}");
    }
    assert!(RevolvedBody::new(&ball(48), 1.0, 1).unwrap().end_against_wall(0.5, &cosines).is_err(), "no flat end");
}
