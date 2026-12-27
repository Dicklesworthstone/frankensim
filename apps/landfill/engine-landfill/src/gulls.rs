//! Flight inputs and the trimmed beat for each gull.

pub use fs_runtime::landfill::gulls::*;

#[test]
fn trim_and_glide_match_both_browser_cruise_speeds() {
    for (mass_kg, span_m, area_m2, speed, hz, half_stroke, power, sink) in [
        (
            0.404, 1.10, 0.138, 12.9, 2.8, 0.568_347, 5.086_403, 1.246_413,
        ),
        (
            0.705, 1.35, 0.200, 13.4, 2.5, 0.536_359, 8.588_290, 1.195_546,
        ),
    ] {
        let bird = Gull {
            mass_kg,
            span_m,
            area_m2,
            upstroke_span: 0.75,
            outline: vec![1.0, 1.06, 1.08, 1.06, 1.0, 0.88, 0.7, 0.42],
        };
        let (beat, glide) = bird.flight(speed, hz, 1.0, 0.0).unwrap();
        assert!((beat.half_stroke_rad - half_stroke).abs() < 1e-5);
        assert!((beat.power.muscle_w - power).abs() < 1e-5);
        assert!((glide - sink).abs() < 1e-5);
        assert_eq!(beat.bob_m.len(), 48);
    }
}
