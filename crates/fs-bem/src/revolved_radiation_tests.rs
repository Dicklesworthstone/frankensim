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
