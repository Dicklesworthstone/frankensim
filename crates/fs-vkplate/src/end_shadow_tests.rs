use super::*;

const SPEED: f64 = 343.23;
const RATE: f64 = 48_000.0;

/// A housing 0.24 m wide.
fn housing(depth: f64) -> FreeCylinder {
    FreeCylinder { top: [0.0, 0.0, 0.3], radius: 0.12, depth }
}

/// A place 3 m from the middle of the upper end, at this elevation above it.
fn from_top(body: &FreeCylinder, degrees: f64) -> [f64; 3] {
    let (s, c) = degrees.to_radians().sin_cos();
    [body.top[0] + 3.0 * c, body.top[1], body.top[2] + 3.0 * s]
}

/// Response of a path at `hz`, its lead taken off.
fn at(taps: &[f64], hz: f64) -> C64 {
    taps.iter().enumerate().fold(C64::ZERO, |sum, (i, h)| {
        let (s, c) = (2.0 * PI * hz / RATE * (i as f64 - LEAD as f64)).sin_cos();
        sum + C64::new(h * c, -h * s)
    })
}

#[test]
fn g0_long_waves_pass_every_side_at_half_the_walls_pressure() {
    let body = housing(0.2);
    for degrees in [-80.0, -20.0, 0.0, 35.0, 90.0] {
        for path in body.paths(from_top(&body, degrees), SPEED, RATE).unwrap() {
            assert!((at(&path.taps, 5.0) - C64::from_re(0.5)).abs() < 0.01, "{degrees} degrees");
        }
    }
}

#[test]
fn g0_short_waves_keep_to_the_side_an_end_faces() {
    let body = housing(0.2);
    let heard = |degrees: f64, hz: f64| at(&body.paths(from_top(&body, degrees), SPEED, RATE).unwrap()[0].taps, hz).abs();
    // k a = 26 at 12 kHz.
    assert!((heard(60.0, 12_000.0) - 1.0).abs() < 0.05);
    assert!((heard(0.0, 12_000.0) - 0.53).abs() < 0.04);
    assert!(heard(-60.0, 12_000.0) < 0.08);
    // Beyond the table's end nothing jumps.
    let table = TABLE.as_ref().unwrap();
    let edge = table.ka[table.ka.len() - 1] * SPEED / (2.0 * PI * body.radius);
    for degrees in [60.0, 5.0, -5.0, -60.0] {
        assert!((heard(degrees, edge - 200.0) - heard(degrees, edge + 200.0)).abs() < 0.03, "{degrees} degrees");
    }
}

/// Oracle: two flat covers that move the same way are the whole cylinder
/// moving along its axis, whose far sound at long waves is a dipole as long as
/// (displaced gas + added mass) / (gas density x area of an end). The added
/// mass of a cylinder as long as it is wide is 0.5845 of what it displaces:
/// potential flow, M. Loewenberg, and equation A1 of arXiv 2303.15909, made
/// for cylinders that settle in water.
#[test]
fn g1_two_covers_that_move_the_same_way_carry_the_added_mass_of_the_whole_body() {
    let table = TABLE.as_ref().unwrap();
    // In radii: the table's own lowest wavenumber, straight above and straight below.
    let (depth, k) = (2.0, table.ka[0]);
    let up = table.row(depth, FRAC_PI_2).unwrap()[0];
    let down = table.row(depth, -FRAC_PI_2).unwrap()[0];
    // Each value refers to its own end: seen from above, the lower one is `depth` further away.
    let (s, c) = (k * depth).sin_cos();
    let lower = down * C64::new(c, -s);
    let length = 2.0 * (up - lower).abs() / k / (up + lower).abs();
    let expected = depth * (1.0 + 0.5845);
    assert!((length / expected - 1.0).abs() < 0.01, "{length:.4} radii against {expected:.4}");
}

#[test]
fn an_end_that_faces_away_is_heard_at_the_mirror_image_of_the_place() {
    let body = housing(0.2);
    let place = from_top(&body, 40.0);
    let [upper, lower] = body.paths(place, SPEED, RATE).unwrap();
    assert_eq!(upper.place, place);
    let below = body.top[2] - body.depth;
    assert!((lower.place[2] - (2.0 * below - place[2])).abs() < 1e-12 && lower.place[..2] == place[..2]);
    // Level with an end it is heard from just in front of it.
    let level = body.paths([3.0, 0.0, 0.3], SPEED, RATE).unwrap();
    assert!(level[0].place[2] > 0.3 && level[0].place[2] < 0.302);
}

#[test]
fn the_sum_is_the_convolution_and_a_cleared_one_is_silent() {
    let body = housing(0.2);
    let place = from_top(&body, 30.0);
    let floor = Some(crate::floor_z(-0.5));
    let (places, mut sum) = RoundTheRims::new(body, place, floor, SPEED, RATE).unwrap();
    assert_eq!(places.len(), 4);
    let signal = |path: usize, i: usize| ((i * (path + 3)) as f64 * 0.37).sin();
    let paths: Vec<EndPath> = body
        .paths(place, SPEED, RATE)
        .unwrap()
        .into_iter()
        .chain(body.paths(floor.unwrap().image(place), SPEED, RATE).unwrap())
        .collect();
    for i in 0..400 {
        let got = sum.sum((0..4).map(|p| signal(p, i)));
        let expected: f64 = paths
            .iter()
            .enumerate()
            .map(|(p, path)| path.taps.iter().enumerate().take(i + 1).map(|(j, h)| h * signal(p, i - j)).sum::<f64>())
            .sum();
        assert!((got - expected).abs() < 1e-12, "sample {i}");
    }
    sum.clear();
    assert_eq!(sum.sum([0.0; 4].into_iter()), 0.0);
}

#[test]
fn a_bad_request_is_refused() {
    let place = [3.0, 0.0, 1.0];
    assert!(housing(0.2).paths([0.1, 0.0, 0.4], SPEED, RATE).is_err(), "too near");
    assert!(housing(0.02).paths(place, SPEED, RATE).is_err(), "flatter than the table");
    assert!(housing(2.0).paths(place, SPEED, RATE).is_err(), "deeper than the table");
    assert!(housing(0.2).paths(place, 0.0, RATE).is_err(), "no sound");
    // The table's own ends, where the quotient of two lengths rounds past them.
    for (radius, depth) in [(0.085, 0.051), (0.071, 0.1491)] {
        assert!(FreeCylinder { radius, ..housing(depth) }.paths(place, SPEED, RATE).is_ok(), "{depth} m deep on {radius} m");
    }
    assert!(housing(0.2).paths([f64::NAN, 0.0, 1.0], SPEED, RATE).is_err(), "no place");
    assert!(Table::parse("something else").is_err());
    let whole = include_str!("../data/end-shadow-closed-cylinders.tsv");
    let cut = whole.trim_end().rsplit_once('\n').unwrap().0;
    assert!(Table::parse(cut).is_err(), "a row is missing");
}
