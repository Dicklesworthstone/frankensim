//! G0 domain and G3 live gestures. The player sets contraction, not
//! strike speed. A change of leverage has to reach the real solver.
use fs_impact_strings::{
    Config, Description, LivePiano, midi_velocity_to_m_s,
    refmods::course_cards::hammer_parameters, touch::press,
};

#[test]
fn controller_range_reaches_the_jack_at_both_ends_of_the_keyboard() {
    for key in [21, 22, 60, 61, 106, 108] {
        let kg = hammer_parameters(key).unwrap().0;
        for digit in 1..=5 {
            let mut previous = None;
            for v in 1..=127 {
                let effort = midi_velocity_to_m_s(v);
                let t = press(key, digit, effort, kg)
                    .unwrap_or_else(|| panic!("refused key {key}, finger {digit}, velocity {v}"));
                assert!(t.peak_normal_n > 0. && t.peak_flexor_n > 0.);
                assert!((0. ..0.008).contains(&t.peak_compression_m));
                if let Some((time, speed)) = previous {
                    assert!(t.elapsed_s < time, "{key} {digit} {v}: {t:?}, prev {time}");
                    assert!(t.hammer_m_s > speed, "{key} {digit} {v}: {t:?}, prev {speed}");
                }
                previous = Some((t.elapsed_s, t.hammer_m_s));
            }
        }
    }
}

#[test]
fn mass_digit_and_contact_station_reach_the_wire() {
    let kg = hammer_parameters(60).unwrap().0;
    let index = press(60, 2, 3., kg).unwrap();
    let thumb = press(60, 1, 3., kg).unwrap();
    let near = press(61, 2, 3., kg).unwrap();
    let heavy = press(60, 2, 3., 1.2 * kg).unwrap();
    assert_eq!(index, press(60, 2, 3., kg).unwrap());
    assert!(heavy.elapsed_s > index.elapsed_s);
    assert_ne!(near.hammer_m_s, index.hammer_m_s);
    assert_ne!(thumb.peak_normal_n, index.peak_normal_n);
    let desc = Description::embedded().unwrap().truncated(8).unwrap();
    let energy = |speed| {
        let mut engine = LivePiano::new(&desc, Config::live(48_000)).unwrap();
        engine.note_on(60, speed).unwrap();
        let mut power = 0.;
        for _ in 0..2400 { power += engine.step().powi(2); }
        assert!(engine.take_error().is_none());
        assert!(power > 0. && power.is_finite());
        power
    };
    assert_ne!(energy(thumb.hammer_m_s), energy(index.hammer_m_s));
}

/// G3. Keep tendon drive, digit, lever inertia and key-up fixed.
/// Only the fingertip's initial momentum changes. The difference must
/// propagate through tissue, jack and hammer to wave motion.
#[test]
fn pressed_and_struck_attacks_reach_the_receiver() {
    use fs_impact_strings::touch::Approach;
    let desc = Description::embedded().unwrap().truncated(8).unwrap();
    let mut config = Config::live(48_000);
    config.damper_guide = Some(fs_impact_strings::concert_guide());
    let initial = LivePiano::new(&desc, config).unwrap();
    let play = |kind| {
        let mut model = initial.clone();
        let stroke = match kind {
            Some(a) => model.articulate(60, 2, 3.5, a),
            None => model.press_key(60, 2, 3.5),
        }.unwrap();
        let pressure: Vec<_> = (0..2400).map(|_| model.step()).collect();
        assert!(model.take_error().is_none());
        assert!(pressure.iter().any(|&p| p != 0.));
        assert_eq!(model.counters.contact_failures, 0);
        (stroke, pressure)
    };
    let (pressed, a) = play(Some(Approach::Pressed));
    let (natural, b) = play(Some(Approach::Natural));
    let (struck, c) = play(Some(Approach::Struck));
    assert_eq!(play(None), (natural, b));
    assert_eq!(pressed.approach_m_s, 0.);
    assert!(natural.approach_m_s > 0. && struck.approach_m_s > natural.approach_m_s);
    assert_eq!(pressed.motor_m_s, struck.motor_m_s);
    assert_ne!(pressed.peak_normal_n, struck.peak_normal_n);
    assert_ne!(pressed.elapsed_s, struck.elapsed_s);
    assert_ne!(pressed.hammer_m_s, struck.hammer_m_s);
    assert!(a != c);
}

#[test]
fn no_throw_in_the_absence_of_a_valid_effort_finger_and_lever() {
    for effort in [0., -1., f64::NAN, f64::INFINITY, 4.5001] {
        assert!(press(60, 2, effort, 0.008).is_none());
    }
    for digit in [0, 6, usize::MAX] {
        assert!(press(60, digit, 2., 0.008).is_none());
    }
    assert!(press(109, 2, 3., 0.008).is_none());
    assert!(press(60, 2, 3., 0.).is_none());
}

#[test]
fn g3_live_release_travels_through_the_key_before_the_pad_seats() {
    let desc = Description::embedded().unwrap().truncated(8).unwrap();
    let mut config = Config::live(48_000);
    let guide = fs_impact_strings::concert_guide();
    config.damper_guide = Some(guide);
    let mut p = LivePiano::new(&desc, config).unwrap();
    assert_eq!(p.key_dip_m(60), Some(0.));
    p.press_key(60, 2, 3.).unwrap();
    p.press_key(108, 5, 2.5).unwrap();
    assert!((p.key_dip_m(60).unwrap()-0.0088).abs() < 1e-7);
    for _ in 0..4800 { p.step(); }
    assert!(p.key_dip_m(60).unwrap() > 0.0095);
    assert!(p.key_dip_m(108).unwrap() > 0.0095);
    let mut slow = p.clone();
    for (model, seconds) in [(&mut p, 0.018), (&mut slow, 0.070)] {
        model.release_key(60, guide.stroke_m()/seconds).unwrap();
        model.note_off(108);
        for _ in 0..1440 { model.step(); }
    }
    assert!(p.key_dip_m(60) < slow.key_dip_m(60));
    assert!(p.damper_height_m(60) < slow.damper_height_m(60));
    for m in [&mut p, &mut slow] {
        for _ in 0..8200 { m.step(); }
        assert!(m.take_error().is_none());
        assert_eq!(m.damper_height_m(60), Some(0.));
        assert!(m.key_dip_m(60).unwrap().abs() < 1e-4);
        assert!(m.key_dip_m(108).unwrap().abs() < 1e-4);
        m.press_key(60, 1, 3.).unwrap();
        m.all_notes_off();
        assert_eq!(m.key_dip_m(60), Some(0.));
    }
}

#[test]
fn g3_contact_probe_and_attack_follow_the_sounding_key_without_advancing_it() {
    let desc = Description::embedded().unwrap().truncated(8).unwrap();
    let guide = fs_impact_strings::concert_guide();
    let mut cfg = Config::live(48_000);
    cfg.damper_guide = Some(guide);
    let mut p = LivePiano::new(&desc, cfg).unwrap();
    assert!(p.finger_contact(60).is_none() && p.finger_attack(60).is_none());
    for (key, digit) in [(60, 1), (61, 3), (108, 5)] {
        let t = p.articulate(key, digit, 3., fs_impact_strings::touch::Approach::Struck).unwrap();
        let a = p.finger_attack(key).unwrap();
        assert_eq!(a[0].elapsed_s, 0.);
        assert_eq!(a[0].state[1], t.approach_m_s);
        assert!(a.windows(2).all(|pair| pair[0].elapsed_s < pair[1].elapsed_s));
        let last = a.last().unwrap();
        assert_eq!(last.elapsed_s, t.elapsed_s);
        assert_eq!(a.iter().map(|s| s.forces.patch.force).fold(0., f64::max), t.peak_normal_n);
        let launch = p.finger_contact(key).unwrap();
        for (u, v) in last.state.iter().zip(launch.state) {
            assert!((u - v).abs() < 1e-8);
        }
        let mut reference = p.clone();
        for i in 0..6000 {
            if i == 180 {
                for piano in [&mut p, &mut reference] {
                    piano.release_key(key, guide.stroke_m() / 0.0355).unwrap();
                }
            }
            let s = p.finger_contact(key).unwrap();
            let patch = s.forces.patch;
            assert_eq!(s.state[2], p.key_dip_m(key).unwrap());
            let compression = (s.state[0] - (0.246 - t.depth_m) / 0.226 * s.state[2]).max(0.);
            assert!((compression - patch.skin_m - patch.pulp_m).abs() < 1e-10);
            assert!(s.fields().iter().all(|v| v.is_finite()));
            assert_eq!(p.step().to_bits(), reference.step().to_bits());
        }
        assert_eq!(p.finger_contact(key).unwrap().forces.patch.force, 0.);
        p.all_notes_off();
        assert!(p.finger_attack(key).is_none() && p.finger_contact(key).is_none());
    }
}

#[test]
fn g3_repetition_catches_the_returning_lever_and_changes_the_next_blow() {
    let desc = Description::embedded().unwrap().truncated(8).unwrap();
    let mut config = Config::live(48_000);
    let guide = fs_impact_strings::concert_guide();
    config.damper_guide = Some(guide);
    let mut p = LivePiano::new(&desc, config).unwrap();
    let cold = p.press_key(60, 2, 3.).unwrap();
    assert_eq!((cold.pickup_m, cold.pickup_m_s), (0., 0.));
    for _ in 0..4800 { p.step(); }
    p.release_key(60, guide.stroke_m() / 0.0355).unwrap();

    // A controller can send both edges in one packet. The first
    // admissible reset lies inside the previous release trajectory.
    let mut fast = p.clone();
    let early = fast.press_key(60, 2, 3.).unwrap();
    assert!((early.pickup_m - 0.010 * 2. / 3.).abs() < 1e-10);
    assert!(early.pickup_m_s < 0.);
    let mut crossing = None;
    for _ in 0..5000 {
        p.step();
        let q = p.key_dip_m(60).unwrap();
        if q <= early.pickup_m && crossing.is_none() {
            crossing = Some(q);
        }
        if q <= 0.004 { break; }
    }
    assert!((early.pickup_m - crossing.unwrap()).abs() < 0.0001);
    let dip = p.key_dip_m(60).unwrap();
    assert!((0.0039..=0.004).contains(&dip));
    let mut later = p.clone();
    let mut reference = p.clone();
    let repeated = p.press_key(60, 2, 3.).unwrap();
    assert_eq!(repeated.pickup_m, dip);
    assert!(repeated.pickup_m_s < 0.);
    assert!(repeated.elapsed_s < cold.elapsed_s);
    assert_ne!(repeated.hammer_m_s, cold.hammer_m_s);
    assert_ne!(repeated.hammer_m_s, early.hammer_m_s);
    // Hold the vibrating wire and all prior events fixed. Drive
    // the comparison with the isolated stroke's let-off speed.
    reference.note_on(60, cold.hammer_m_s).unwrap();
    let mut difference = 0_f64;
    for _ in 0..2400 { difference += (p.step() - reference.step()).powi(2); }
    assert!(difference.is_finite() && difference > 0.);
    assert!(p.take_error().is_none() && reference.take_error().is_none());
    for _ in 0..15_000 { later.step(); }
    assert_eq!(later.press_key(60, 2, 3.).unwrap(), cold);
}
