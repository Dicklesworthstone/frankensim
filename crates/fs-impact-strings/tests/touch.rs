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
