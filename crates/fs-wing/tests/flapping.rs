//! Gulls in cruising flight: what comes out must not have been put in.
//!
//! Mass, span, wing area and cruising speed are Table 1 of Pennycuick, Akesson and Hedenstrom, "Air speeds of
//! migrating birds observed by ornithodolite and compared with predictions from flight theory" (J. R. Soc. Interface
//! 10, 2013). Body drag follows the same paper: a coefficient of 0.1 on a frontal area of 0.00813 m^0.666. Beats a
//! second are Blake's field counts (Condor 50, 1948): 2.5 for the herring gull and 3.0 for the smaller laughing gull.
//! The common gull lies between them in size and is given 2.8. Section properties are assumed, and so is a wing that keeps three quarters of its span
//! on the upstroke.
use fs_wing::flapping::{BEAT_STEPS, Beat, Bird, Cruise};

const G: f64 = 9.806_65;

/// A gull's wing: broad to the wrist, then tapering to a point.
fn gull(mass_kg: f64, span_m: f64, area_m2: f64) -> Bird {
    let outline = [1.0, 1.06, 1.08, 1.06, 1.0, 0.88, 0.7, 0.42];
    let strip = 0.5 * span_m / outline.len() as f64;
    let scale = area_m2 / (2.0 * strip * outline.iter().sum::<f64>());
    Bird {
        mass_kg,
        wings_kg: 0.13 * mass_kg,
        span_m,
        upstroke_span: 0.75,
        chords_m: outline.iter().map(|c| c * scale).collect(),
        body_drag_area_m2: 0.1 * 0.008_13 * mass_kg.powf(0.666),
        lift_slope_per_rad: 5.7,
        max_lift: 1.5,
        drag_at_no_lift: 0.02,
        drag_with_lift: 0.01,
        span_efficiency: 0.9,
    }
}
fn common() -> (Bird, Cruise) {
    (gull(0.404, 1.10, 0.138), at(12.9, 2.8))
}
fn herring() -> (Bird, Cruise) {
    (gull(0.705, 1.35, 0.200), at(13.4, 2.5))
}
fn at(airspeed_m_s: f64, beat_hz: f64) -> Cruise {
    Cruise {
        airspeed_m_s,
        air_kg_m3: 1.225,
        load_factor: 1.0,
        climb_m_s: 0.0,
        beat_hz,
    }
}
fn degrees(beat: &Beat) -> f64 {
    2.0 * beat.half_stroke_rad.to_degrees()
}

#[test]
fn gulls_sweep_the_angle_that_birds_of_their_span_do() {
    // Nudds, Taylor and Thomas (Proc. R. Soc. B 271, 2004) find that the stroke angle of 60 species follows
    // 67 b^-0.24 degrees. Nothing here is fitted to that, though the assumed upstroke span has a say in it.
    for (name, (bird, cruise)) in [("common", common()), ("herring", herring())] {
        let beat = bird.cruise(&cruise).unwrap();
        let seen = 67.0 * bird.span_m.powf(-0.24);
        println!(
            "{name} gull sweeps {:.1} degrees, birds of its span {seen:.1}: {beat:?}",
            degrees(&beat)
        );
        assert!(
            (degrees(&beat) / seen - 1.0).abs() < 0.35,
            "{name}: {}",
            degrees(&beat)
        );
    }
}

#[test]
fn muscle_power_is_what_the_air_and_the_climb_take() {
    let (bird, level) = common();
    let up = Cruise {
        climb_m_s: 0.5,
        ..level
    };
    let turn = Cruise {
        load_factor: 1.3,
        ..level
    };
    for cruise in [level, up, turn] {
        let p = bird.cruise(&cruise).unwrap().power;
        let taken = p.body_w + p.profile_w + p.wake_w + p.climb_w;
        assert!((p.muscle_w / taken - 1.0).abs() < 0.01, "{p:?}");
    }
    let [flat, climbing] = [level, up].map(|c| bird.cruise(&c).unwrap().power.muscle_w);
    let lifted = bird.mass_kg * G * 0.5;
    println!(
        "level {flat:.2} W, climbing at 0.5 m/s {climbing:.2} W, of which height {lifted:.2} W"
    );
    assert!(
        climbing - flat > lifted,
        "no wing lifts for less than the work done"
    );
    assert!(climbing - flat < 1.6 * lifted);
}

#[test]
fn no_nearby_twist_is_cheaper() {
    let (bird, cruise) = common();
    let best = bird.cruise(&cruise).unwrap();
    println!("twists out {:.3} of the inflow", best.twist);
    assert!((0.1..0.9).contains(&best.twist));
    let power = |twist: f64| bird.beat(&cruise, twist).unwrap().power.muscle_w;
    for by in [-0.04, 0.04] {
        assert!(power(best.twist + by) > best.power.muscle_w);
    }
    // A wing that cannot twist wastes more, and so does one that cannot draw in.
    assert!(power(0.0) > 1.02 * best.power.muscle_w);
    let stiff = Bird {
        upstroke_span: 1.0,
        ..bird.clone()
    };
    assert!(stiff.cruise(&cruise).unwrap().power.muscle_w > 1.02 * best.power.muscle_w);
}

#[test]
fn the_body_bobs_against_the_wings() {
    let (bird, cruise) = common();
    let beat = bird.cruise(&cruise).unwrap();
    assert_eq!(beat.bob_m.len(), BEAT_STEPS);
    assert!((beat.bob_m.iter().sum::<f64>() / BEAT_STEPS as f64).abs() < 0.003);
    let top = |bob: &[f64]| {
        (0..BEAT_STEPS)
            .max_by(|a, b| bob[*a].total_cmp(&bob[*b]))
            .unwrap()
    };
    let swing = |bob: &[f64]| {
        bob.iter().copied().fold(f64::MIN, f64::max) - bob.iter().copied().fold(f64::MAX, f64::min)
    };
    println!(
        "bobs {:.1} mm, highest at step {}",
        1000.0 * swing(&beat.bob_m),
        top(&beat.bob_m)
    );
    // The downstroke lifts the bird, so it is highest once that is mostly done and lowest after the upstroke. Steps
    // run 0 to 47 from level on the way up: the downstroke is 12 to 36.
    assert!((24..=47).contains(&top(&beat.bob_m)), "{:?}", beat.bob_m);
    // A quicker beat leaves less time to rise and fall.
    let quick = Cruise {
        beat_hz: 2.0 * cruise.beat_hz,
        ..cruise
    };
    assert!(swing(&bird.cruise(&quick).unwrap().bob_m) < swing(&beat.bob_m));
}

#[test]
fn a_glide_costs_height_at_the_rate_the_air_takes_energy() {
    let (bird, mut cruise) = common();
    let sinks: Vec<(f64, f64)> = (29..70)
        .map(|k| {
            cruise.airspeed_m_s = 0.2 * f64::from(k);
            (cruise.airspeed_m_s, bird.glide(&cruise).unwrap().sink_m_s)
        })
        .collect();
    let best = |score: fn(&(f64, f64)) -> f64| {
        sinks
            .iter()
            .copied()
            .min_by(|a, b| score(a).total_cmp(&score(b)))
            .unwrap()
    };
    let (slowest_fall, flattest) = (best(|s| s.1), best(|s| s.1 / s.0));
    println!(
        "least sink {slowest_fall:?}, flattest glide {flattest:?}, 1 in {:.1}",
        flattest.0 / flattest.1
    );
    // For a parabolic polar the flattest glide is 3^(1/4) times as fast as the one that sinks least.
    let ratio = flattest.0 / slowest_fall.0;
    assert!((ratio - 3.0_f64.powf(0.25)).abs() < 0.06, "{ratio}");
}

#[test]
fn impossible_birds_and_flights_are_refused() {
    let (bird, cruise) = common();
    let mut broken = bird.clone();
    broken.chords_m[3] = 0.0;
    assert_eq!(
        broken.cruise(&cruise).unwrap_err().code,
        "flapping-bird-invalid"
    );
    let hover = Cruise {
        airspeed_m_s: 0.0,
        ..cruise
    };
    assert_eq!(
        bird.cruise(&hover).unwrap_err().code,
        "flapping-cruise-invalid"
    );
    assert_eq!(
        bird.beat(&cruise, 1.2).unwrap_err().code,
        "flapping-twist-invalid"
    );
    // At 5 m/s with three weights on its wings a gull has to stall, and no gull climbs at 5 m/s.
    let hard = Cruise {
        airspeed_m_s: 5.0,
        load_factor: 3.0,
        ..cruise
    };
    assert_eq!(bird.glide(&hard).unwrap_err().code, "flapping-stalls");
    assert_eq!(bird.cruise(&hard).unwrap_err().code, "flapping-stalls");
    let steep = Cruise {
        climb_m_s: 5.0,
        ..cruise
    };
    let why = bird.cruise(&steep).unwrap_err().code;
    assert!(
        why == "flapping-stalls" || why == "flapping-no-trim",
        "{why}"
    );
}
