//! G0 domain and G3 live gestures. The player sets contraction, not
//! strike speed. A change of leverage has to reach the real solver.
use fs_impact_strings::{
    Config, Description, LivePiano, midi_velocity_to_m_s,
    refmods::course_cards::hammer_parameters, touch::{Intent, press, strike},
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

/// G3. The wanted blow against the solved one. The lever, the flesh and
/// the hammer's mass differ from key to key and from finger to finger, so
/// one effort for all of them misses (the wrong case at the end).
#[test]
fn a_practised_blow_has_the_wanted_speed_under_every_finger() {
    for key in [21, 22, 60, 61, 106, 108] {
        let kg = hammer_parameters(key).unwrap().0;
        for digit in 1..=5 {
            let mut previous: Option<fs_impact_strings::touch::Throw> = None;
            for wanted in [0.75, 1.3, 2.54, 3.63, 4.42] {
                let t = strike(key, digit, wanted, kg)
                    .unwrap_or_else(|| panic!("refused key {key}, finger {digit}, {wanted} m/s"));
                assert!((t.hammer_m_s / wanted - 1.).abs() <= 0.02, "{key} {digit} {wanted}: {t:?}");
                assert_eq!(t, strike(key, digit, wanted, kg).unwrap());
                if let Some(softer) = previous {
                    assert!(t.elapsed_s < softer.elapsed_s && t.motor_m_s > softer.motor_m_s);
                    assert!(t.peak_normal_n > softer.peak_normal_n);
                }
                previous = Some(t);
            }
            // Beyond what flesh and key can do: the nearest blow, not a refusal.
            let faint = strike(key, digit, 1e-3, kg).unwrap();
            assert!(faint.hammer_m_s < 0.75 && faint.motor_m_s < 0.0625, "{key} {digit}: {faint:?}");
        }
    }
    let kg = hammer_parameters(60).unwrap().0;
    let effort = |digit| press(60, digit, 2.6, kg).unwrap().hammer_m_s;
    assert!((effort(1) / effort(2) - 1.).abs() > 0.02);
    for refused in [0., -1., f64::NAN, f64::INFINITY, 8.001] {
        assert!(strike(60, 2, refused, kg).is_none());
    }
}

/// G3/G5. A blow stated by its speed excites the same string as the same
/// blow stated by its effort, also when the key is caught on its way up.
#[test]
fn a_wanted_blow_reaches_the_string_through_the_same_lever() {
    use fs_impact_strings::touch::Approach;
    let desc = Description::embedded().unwrap().truncated(8).unwrap();
    let mut config = Config::live(48_000);
    config.damper_guide = Some(fs_impact_strings::concert_guide());
    let mut p = LivePiano::new(&desc, config).unwrap();
    for approach in [Approach::Natural, Approach::Pressed, Approach::Struck] {
        let blow = p.articulate(55, 3, Intent::Hammer(1.3), approach).unwrap();
        assert!((blow.hammer_m_s / 1.3 - 1.).abs() <= 0.02, "{approach:?} {blow:?}");
        for _ in 0..2400 { p.step(); }
        p.note_off(55);
        // Not yet back on the rail: the next finger meets a moving lever.
        for _ in 0..1920 { p.step(); }
    }
    assert!(p.take_error().is_none());
    assert_eq!(p.counters.contact_failures, 0);
    assert!(p.articulate(55, 3, Intent::Hammer(0.), Approach::Natural).is_err());
}

#[test]
fn mass_digit_and_contact_station_reach_the_wire() {
    let kg = hammer_parameters(60).unwrap().0;
    let index = press(60, 2, 3., kg).unwrap();
    let thumb = press(60, 1, 3., kg).unwrap();
    let near = press(61, 2, 3., kg).unwrap();
    assert_eq!(index.depth_m, 36. * 0.001);
    assert!(thumb.depth_m < index.depth_m && index.depth_m < near.depth_m);
    assert!(press(60, usize::MAX, 3., kg).is_none());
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

/// G1/G3. Three compact baffled pistons on a machine enclosure, with
/// reflected paths on both sides of every partition boundary. Compare
/// to explicit retarded summation, including an incomplete final block.
#[test]
fn retarded_surface_matches_direct_quadrature() {
    use fs_impact_strings::field::FieldPair;
    use fs_couple::pcm_wav::decimate::Decimator;
    let mut d = Decimator::new_differentiating(1, 2, 48_000).unwrap();
    let arrivals = [64, 123, 511, 512, 663, 2047, 2048, 3185, 8191, 8192, 32767, 32768, 32795];
    let mut k = vec![0_f32; 6 * 32796];
    for (i, &lag) in arrivals.iter().enumerate() {
        // Rayleigh pressure of a compact piston, air rho=1.2, c=340 SI.
        let range = lag as f64 * 340. / 48_000.;
        let gain = 1.2 * 0.003_f64.powi(2) / (2. * range);
        k[6 * lag + 2 * (i % 3) + (i % 2)] = gain as f32;
    }
    let mut field = FieldPair::new(48_000, 3, &k).unwrap();
    let mut history = Vec::new();
    let mut worst = 0_f64;
    let mut peak = 0_f64;
    assert!(field.step(&[0.; 2]).is_err());
    for t in 0..66_000 {
        let v = [19, 29, 37].map(|n| (((t+1)*n % 101) as f64-50.) / 500.);
        history.push(v);
        let mut sum = [0.; 2];
        for (i, &lag) in arrivals.iter().enumerate() {
            if t >= lag {
                let index = 6 * lag + 2 * (i % 3) + (i % 2);
                sum[i%2] += k[index] as f64 * history[t-lag][i%3];
            }
        }
        let p = field.step(&v).unwrap();
        let expected = d.preview(&sum).unwrap();
        for ear in 0..2 {
            worst = worst.max((expected[ear]-p[ear]).abs());
            peak = peak.max(expected[ear].abs());
        }
        d.commit();
    }
    assert!(peak > 0. && worst < peak * 1e-10, "{worst} at peak {peak}");
    k[63*6] = 1.;
    assert!(FieldPair::new(48_000, 3, &k).is_err());
}

/// G3/G5. The integral must not alter the trajectory or enter a native
/// continuation without its history, including after time in silence.
#[test]
fn enclosed_pair_binds_to_the_surface_before_starting() {
    use fs_impact_strings::kernel::continuation::Recording;
    let desc = Description::embedded().unwrap().truncated(8).unwrap();
    let mut cfg = Config::live(48_000);
    cfg.damper_guide = Some(fs_impact_strings::concert_guide());
    let second = [1.82, 0.75, 0.53];
    let mut meta = vec![48_000.];
    meta.extend(cfg.microphone_m);
    meta.extend(second);
    let mut p = LivePiano::listening_pair(&desc, cfg, second).unwrap();
    let gas = p.acoustic_gas();
    meta.splice(1..1, [gas.density, gas.sound_speed]);
    meta.extend(p.board_frequencies_hz());
    let mut k = vec![0.; 16 * 1000];
    k[16 * 199] = 0.01;
    k[16 * 255 + 1] = -0.01;
    let mut free = p.clone();
    let mut recording = Recording::new(&free, [0; 32]).unwrap();
    for i in [0, 1, 3, 8, 10] {
        let mut wrong = meta.clone();
        wrong[i] += 1.;
        assert!(p.enclose(&wrong, &k).is_err());
    }
    p.enclose(&meta, &k).unwrap();
    assert!(Recording::new(&p, [0; 32]).is_err());
    let mut fresh = p.clone();
    fresh.step();
    assert!(recording.observe(&fresh).is_err());
    free.press_key(55, 3, 3.).unwrap();
    p.press_key(55, 3, 3.).unwrap();
    let mut a = vec![0.; 4096];
    let mut b = a.clone();
    p.render_pair(&mut a).unwrap();
    free.render_pair(&mut b).unwrap();
    assert_eq!(p.stored_energy_j(), free.stored_energy_j());
    assert_ne!(a, b);
    assert!(free.enclose(&meta, &k).is_err());
    assert!(a.iter().any(|&v| v != 0.));
    for i in 0..2048-56 { assert!((a[i] + a[2048+i+56]).abs() < 1e-8); }
    p.clone().render_pair(&mut b).unwrap();
    p.render_pair(&mut a).unwrap();
    assert_eq!(a, b);
}

/// G3/G5. One pressure trace per receiver. A second receiver must not
/// change the force, phase, propagation delay, or level of the first.
#[test]
fn listening_pair_matches_two_independent_observers() {
    let desc = Description::embedded().unwrap().truncated(8).unwrap();
    let points = [[1.82, 0.17, 0.53], [1.82, 0.75, 0.53]];
    for rate in [44_100, 48_000] {
        let config = |point| {
            let mut cfg = Config::live(rate);
            cfg.damper_guide = Some(fs_impact_strings::concert_guide());
            cfg.microphone_m = point;
            cfg.partitioned_receiver = rate == 48_000;
            cfg
        };
        let mut pair = LivePiano::listening_pair(&desc, config(points[0]), points[1]).unwrap();
        let [mut l, mut r] = points.map(|p| LivePiano::new(&desc, config(p)).unwrap());
        assert_eq!(pair.partner_m(), Some(points[1]));
        assert!(l.render_pair(&mut [0.; 2]).is_err());
        assert!(pair.render_pair(&mut [0.; 3]).is_err());
        for p in [&mut pair, &mut l, &mut r] {
            assert_eq!(p.counters.samples, 0);
            p.render(&mut [0.; 91]);
            p.press_key(53, 3, 3.0).unwrap();
        }
        let mut distinct = false;
        for n in [1, 17, 256, 511, 0, 127, 2049] {
            let mut block = vec![0.; n * 2];
            let mut replay = block.clone();
            let mut left = vec![0.; n];
            let mut right = vec![0.; n];
            pair.clone().render_pair(&mut replay).unwrap();
            pair.render_pair(&mut block).unwrap();
            l.render(&mut left);
            r.render(&mut right);
            assert_eq!(block, replay);
            assert_eq!(block.split_at(n), (left.as_slice(), right.as_slice()));
            distinct |= left != right && left.iter().any(|&p| p != 0.) && right.iter().any(|&p| p != 0.);
            assert_eq!(pair.step(), l.step());
            r.step();
        }
        assert!(distinct);
        assert_eq!(pair.counters.peak_pa, l.counters.peak_pa.max(r.counters.peak_pa));
        assert!(pair.take_error().is_none());
    }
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
            Some(a) => model.articulate(60, 2, Intent::Effort(3.5), a),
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
        let t = p.articulate(key, digit, Intent::Effort(3.), fs_impact_strings::touch::Approach::Struck).unwrap();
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
