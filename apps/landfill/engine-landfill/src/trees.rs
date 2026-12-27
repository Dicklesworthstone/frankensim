//! Stand description and wind-driven tip displacements.

pub use fs_runtime::landfill::trees::*;

#[test]
fn the_seeded_pine_matches_the_original_browser_tips() {
    let (h, d) = (20.0_f64, 0.28);
    let pine = [
        0.0,
        0.0,
        h,
        0.5 * d / (1.0 - 1.37 / h).powf(0.75),
        0.75,
        9.7e9 * 0.44,
        960.0,
        0.3 * 960.0 * std::f64::consts::PI * 0.25 * d * d * h * 0.45,
        0.55 * h,
        0.75 * h,
        0.45 * h * 0.2 * h,
        0.5,
        -0.43,
    ];
    let mut stand = Stand::new(&pine, 4.0, 11).unwrap();
    for _ in 0..60 {
        stand.step(1.0 / 60.0).unwrap();
    }
    assert!((stand.hertz(0) - 0.193_461_72).abs() < 1e-6);
    assert!((stand.tips[0] - 0.505_699_2).abs() < 1e-5);
    assert!((stand.tips[1] + 0.082_366_4).abs() < 1e-5);
}
