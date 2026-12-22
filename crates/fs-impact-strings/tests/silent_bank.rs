//! The silent-string bank (`Config::silent_bank_hz`): every partial up to the band of every
//! string that is not sounding moves, driven by the bridge.
//! - Against the same partials attached as dynamic strings (every other key held down
//!   silently, the partial band at the bank's band), both under the full sustain pedal so
//!   no pad touches either, an A3 strike follows the same coupled equations.
//! - The books close without a bank coupling-work source, through a struck key handing
//!   its bank partials to the dynamic set, returning them when it retires, and a re-strike.
use fs_impact_strings::{Config, Description, LivePiano};

// Note: the unit tests for `fs_modal::shared_pad` and `fs_modal::bank_flow`
// now live and execute directly in `crates/fs-modal`.

const RATE: u32 = 48_000;

fn render(p: &mut LivePiano, seconds: f64) -> Vec<f32> {
    let mut out = vec![0.0_f32; (seconds * f64::from(RATE)) as usize];
    p.render(&mut out);
    out
}

#[test]
fn rest_keeps_the_pedal_and_pressure_clocks_and_never_gates_a_tail() {
    // G3/G5. A non-block-size rest moves the guide even though there
    // is no load. Compare an actual attack after resetting that pedal.
    let mut cfg = Config::live(RATE);
    cfg.silent_bank_hz = 600.;
    cfg.damper_guide = Some(fs_impact_strings::concert_guide());
    cfg.partitioned_receiver = true;
    let mut p = LivePiano::new(&Description::embedded().unwrap(), cfg).unwrap();
    let mut baseline = p.clone();
    p.set_sustain(1.).unwrap();
    for _ in 0..997 { assert_eq!(p.step(), 0.); }
    assert!(p.damper_height_m(60).unwrap() > 0.);
    p.set_sustain(0.).unwrap();
    for _ in 0..4000 { assert_eq!(p.step(), 0.); }
    assert_eq!(p.counters.samples, 4997);
    assert_eq!(p.damper_height_m(60), baseline.damper_height_m(60));
    for engine in [&mut p, &mut baseline] {
        engine.note_on(60, 2.75).unwrap();
        engine.apply_pending_notes();
    }
    let a = render(&mut p, 0.1);
    let b = render(&mut baseline, 0.1);
    assert!(a.iter().any(|x| x.abs() > 1e-5));
    for (x,y) in a.iter().zip(b) { assert!((*x-y).abs() < 1e-7); }
    // A statistics reset must never put a ringing instrument to sleep.
    p.note_off(60);
    let mut ringing = p.clone();
    p.counters.note_ons = 0;
    assert_eq!(render(&mut p, 0.4), render(&mut ringing, 0.4));
    assert!(p.take_error().is_none());
}

#[test]
fn the_bank_sounds_as_the_same_partials_attached_as_strings() {
    let desc = Description::embedded().unwrap();
    let band = 300.0;
    let mut cfg = Config::live(RATE);
    cfg.max_courses = 88;
    cfg.max_dynamic_modes = 1 << 20;
    cfg.retire_ringing_j = 0.0;
    cfg.retire_damped_j = 0.0;

    let mut strings = LivePiano::new(&desc, cfg.clone()).unwrap();
    strings.set_sustain(1.0).unwrap();
    strings.set_quality(200, band, 1 << 20).unwrap();
    // Only keys with partials in the band: an attached string always keeps at least one.
    let held: Vec<u8> = (21..=108).filter(|&m| m != 57 && strings.partials_hz(m)[0] <= band).collect();
    for midi in held {
        strings.silent_key_down(midi).unwrap();
    }
    strings.apply_pending_notes();
    strings.set_quality(200, 0.45 * f64::from(RATE), 1 << 20).unwrap();
    strings.note_on(57, 2.0).unwrap();
    let a = render(&mut strings, 1.0);

    let mut cfg_bank = cfg;
    cfg_bank.silent_bank_hz = band;
    let mut bank = LivePiano::new(&desc, cfg_bank).unwrap();
    bank.set_sustain(1.0).unwrap();
    bank.note_on(57, 2.0).unwrap();
    let b = render(&mut bank, 1.0);

    let (mut num, mut den) = (0.0, 0.0);
    for (x, y) in a.iter().zip(&b) {
        num += f64::from(x - y).powi(2);
        den += f64::from(*x).powi(2);
    }
    let db = 10.0 * (num / den).log10();
    println!("bank vs attached strings: {db:.1} dB");
    assert!(db < -90.0, "the bank differs from the attached strings by {db:.1} dB");
    // And the bank changes the strike: without it the silent strings are rigid chords.
    let mut none = LivePiano::new(&desc, Config::live(RATE)).unwrap();
    none.set_sustain(1.0).unwrap();
    none.note_on(57, 2.0).unwrap();
    let c = render(&mut none, 1.0);
    let moved: f64 = c.iter().zip(&a).map(|(x, y)| f64::from(x - y).powi(2)).sum::<f64>() / den;
    assert!(10.0 * moved.log10() > -20.0, "the silent strings must matter here");
}

#[test]
fn the_books_close_through_retirement_and_restrike_without_bank_coupling_work() {
    let mut cfg = Config::live(RATE);
    cfg.silent_bank_hz = 600.0;
    cfg.rt0425_string_damping = true;
    cfg.rt0425_hammer_stiffness = true;
    cfg.rt0425_hammer_dissipation = true;
    let mut p = LivePiano::new(&Description::embedded().unwrap(), cfg).unwrap();
    p.note_on(57, 3.0).unwrap();
    p.note_on(45, 2.0).unwrap();
    render(&mut p, 0.4);
    p.note_off(57);
    p.note_off(45);
    render(&mut p, 2.0);
    assert!(p.counters.retirements > 0, "the struck keys must have returned their partials to the bank");
    p.note_on(57, 2.0).unwrap();
    p.set_sustain(1.0).unwrap();
    render(&mut p, 0.5);
    let l = p.close_ledger();
    println!("{l:?}");
    assert!(l.residual_j.abs() < 1.0e-9 * l.input_j, "residual {:e} of {:e} J", l.residual_j, l.input_j);
    assert_eq!(l.coupling_j, 0.0, "linear bank exchange must not book a numerical energy source");
    assert!(l.damper_loss_j > 0.0 && p.take_error().is_none());
}

#[test]
fn borrowing_a_sounding_bank_prefix_preserves_the_coupled_trajectory() {
    let mut desc = Description::embedded().unwrap().truncated(4).unwrap();
    desc.courses.retain(|c| [45, 57].contains(&c.midi));
    let mut cfg = Config::live(RATE);
    cfg.max_partials = 16;
    cfg.course_mode_budget = 48;
    cfg.duplex = false;
    cfg.silent_bank_hz = 1_200.0;
    cfg.retire_ringing_j = 0.0;
    cfg.retire_damped_j = 0.0;
    let mut bank = LivePiano::new(&desc, cfg).unwrap();
    bank.set_sustain(1.0).unwrap();
    bank.note_on(57, 2.0).unwrap();
    render(&mut bank, 0.08);
    let mut borrowed = bank.clone();
    let before = borrowed.stored_energy_j();
    let bank_before = borrowed.bank_modes();
    let dynamic_before = borrowed.dynamic_modes();
    // Keep exactly the same retained union. Only ownership of the ringing
    // bass string's first partial changes; the higher bank tail remains.
    borrowed.set_quality(1, 1_200.0, 2_400).unwrap();
    borrowed.silent_key_down(45).unwrap();
    borrowed.apply_pending_notes();
    assert_eq!(borrowed.sounding_keys(), 2);
    assert_eq!(bank.sounding_keys(), 1);
    assert_eq!(bank_before - borrowed.bank_modes(), borrowed.dynamic_modes() - dynamic_before);
    assert!(borrowed.bank_modes() > 0);
    assert!((borrowed.stored_energy_j() - before).abs() < 1e-10 * borrowed.ledger.input_j);
    let (mut error, mut signal) = (0.0, 0.0);
    for _ in 0..4096 {
        let a = bank.step();
        let b = borrowed.step();
        assert!(a.is_finite() && b.is_finite());
        error += (a - b).powi(2);
        signal += a * a;
    }
    assert!(signal > 0.0);
    assert!(error < 1e-14 * signal, "ownership changed the trajectory: relative error {}", (error / signal).sqrt());
    for engine in [&mut bank, &mut borrowed] {
        let ledger = engine.close_ledger();
        assert_eq!(ledger.coupling_j, 0.0);
        assert!(ledger.residual_j.abs() < 1e-8 * ledger.input_j, "{ledger:?}");
        assert!(engine.take_error().is_none());
    }
}

#[test]
fn silent_strings_use_supplied_pads_above_the_estimated_break_and_the_same_pedal_factor() {
    let mut desc = Description::embedded().unwrap().truncated(4).unwrap();
    desc.courses.retain(|c| [57, 89].contains(&c.midi));
    let length = desc.courses[1].length_m;
    let make = |pad: Option<(f64, f64, f64)>, sustain: f64| {
        let row = pad.map_or_else(|| "free,89".into(), |(start, end, drag)|
            format!("pad,89,{},{},{drag}", start * length, end * length));
        let mut cfg = Config::live(RATE);
        cfg.max_partials = 16;
        cfg.course_mode_budget = 48;
        cfg.duplex = false;
        cfg.silent_bank_hz = 2_000.0;
        cfg.retire_ringing_j = 0.0;
        cfg.retire_damped_j = 0.0;
        cfg.damper_specification = Some(format!("frankensim-piano-dampers-v1\nfree,57\n{row}\n"));
        let mut piano = LivePiano::new(&desc, cfg).unwrap();
        piano.set_sustain(sustain).unwrap();
        piano.note_on(57, 2.0).unwrap();
        piano
    };
    let mut half_pedal = make(Some((0.31, 0.39, 0.4)), 0.5);
    let mut quarter_drag = make(Some((0.31, 0.39, 0.1)), 0.0);
    let mut moved = make(Some((0.21, 0.29, 0.1)), 0.0);
    let mut free = make(None, 0.0);
    let mut raised = make(Some((0.31, 0.39, 0.4)), 1.0);
    let a = render(&mut half_pedal, 0.08);
    assert!(render(&mut quarter_drag, 0.08) == a);
    let b = render(&mut moved, 0.08);
    let c = render(&mut free, 0.08);
    assert!(render(&mut raised, 0.08) == c, "a fully raised supplied pad acts as a free row");
    assert_eq!(half_pedal.sounding_keys(), 1, "the padded string must still be owned by the silent bank");
    assert!(half_pedal.ledger.damper_loss_j > 0.0, "an unplayed pad above MIDI 88 must dissipate bridge-driven motion");
    assert_eq!(half_pedal.ledger.damper_loss_j.to_bits(), quarter_drag.ledger.damper_loss_j.to_bits());
    assert!(moved.ledger.damper_loss_j > 0.0 && b != a, "the bank must use the supplied station geometry");
    assert_eq!(free.ledger.damper_loss_j, 0.0);
    assert_eq!(raised.ledger.damper_loss_j, 0.0);

    // The same pad remains attached when the sympathetic key moves from the
    // silent bank to the dynamic set and is caught, then released by the rod.
    let before = half_pedal.stored_energy_j();
    half_pedal.silent_key_down(89).unwrap();
    half_pedal.apply_pending_notes();
    assert_eq!(half_pedal.sounding_keys(), 2);
    assert!((half_pedal.stored_energy_j() - before).abs() < 1e-10 * half_pedal.ledger.input_j);
    half_pedal.set_sostenuto(true);
    half_pedal.note_off(89);
    let loss = half_pedal.ledger.damper_loss_j;
    render(&mut half_pedal, 0.02);
    assert_eq!(half_pedal.ledger.damper_loss_j, loss);
    half_pedal.set_sostenuto(false);
    render(&mut half_pedal, 0.02);
    assert!(half_pedal.ledger.damper_loss_j > loss);
    for piano in [&mut half_pedal, &mut quarter_drag, &mut moved, &mut free, &mut raised] {
        let ledger = piano.close_ledger();
        assert!(ledger.residual_j.abs() < 1e-8 * ledger.input_j);
        assert!(piano.take_error().is_none());
    }
}

#[test]
fn a_strong_supplied_pad_is_passive_and_can_lift_while_its_string_stays_in_the_bank() {
    let mut desc = Description::embedded().unwrap().truncated(4).unwrap();
    desc.courses.retain(|c| [57, 60].contains(&c.midi));
    let length = desc.courses[0].length_m;
    let mut cfg = Config::live(RATE);
    cfg.max_partials = 16;
    cfg.duplex = false;
    cfg.silent_bank_hz = 600.0;
    cfg.retire_ringing_j = 0.0;
    cfg.retire_damped_j = 0.0;
    cfg.damper_specification = Some(format!(
        "frankensim-piano-dampers-v1\npad,57,{},{},1000000\nfree,60\n",
        0.31 * length, 0.39 * length));
    // This same physical pad was admitted for active strings but refused
    // by the bank's former per-partial underdamped approximation.
    let mut piano = LivePiano::new(&desc, cfg).unwrap();
    piano.note_on(60, 2.0).unwrap();
    let out = render(&mut piano, 0.08);
    assert!(out.iter().all(|v| v.is_finite()) && out.iter().any(|v| *v != 0.0));
    assert_eq!(piano.sounding_keys(), 1, "the strongly damped key must remain in the bank");
    assert!(piano.bank_modes() > 0);
    let heat = piano.ledger.damper_loss_j;
    assert!(heat.is_finite() && heat > 0.0);

    piano.set_sustain(1.0).unwrap();
    render(&mut piano, 0.02);
    assert_eq!(piano.ledger.damper_loss_j, heat, "lifting the pad stops its heat");
    let ledger = piano.close_ledger();
    assert!(ledger.residual_j.abs() < 1e-8 * ledger.input_j, "{ledger:?}");
    assert!(heat <= ledger.input_j + ledger.coupling_j.max(0.0) + 1e-8 * ledger.input_j);
    assert!(piano.take_error().is_none());
}

#[test]
fn one_pad_follows_a_string_split_between_active_modes_and_a_bank_tail() {
    let mut desc = Description::embedded().unwrap().truncated(4).unwrap();
    desc.courses.retain(|c| [45, 57].contains(&c.midi));
    let length = desc.courses[0].length_m;
    let mut cfg = Config::live(RATE);
    cfg.max_partials = 16;
    cfg.course_mode_budget = 48;
    cfg.duplex = false;
    cfg.silent_bank_hz = 1_200.0;
    cfg.retire_ringing_j = 0.0;
    cfg.retire_damped_j = 0.0;
    cfg.damper_specification = Some(format!(
        "frankensim-piano-dampers-v1\npad,45,{},{},0.7\nfree,57\n",
        0.31 * length, 0.39 * length));
    let mut piano = LivePiano::new(&desc, cfg).unwrap();
    piano.note_on(57, 2.0).unwrap();
    render(&mut piano, 0.08);

    // The unplayed bass string already rings. Transfer only its first partial
    // per string; its remaining bank modes still belong to the SAME pad.
    let before = piano.stored_energy_j();
    let bank_before = piano.bank_modes();
    let dynamic_before = piano.dynamic_modes();
    piano.set_quality(1, 1_200.0, 2_400).unwrap();
    piano.silent_key_down(45).unwrap();
    piano.apply_pending_notes();
    assert_eq!(piano.sounding_keys(), 2);
    assert_eq!(piano.grant_for(45).unwrap().0, 1);
    assert_eq!(bank_before - piano.bank_modes(), piano.dynamic_modes() - dynamic_before);
    assert!(piano.bank_modes() > 0, "the sympathetic string must retain a bank tail");
    assert!((piano.stored_energy_j() - before).abs() < 1e-10 * piano.ledger.input_j);

    piano.set_sostenuto(true);
    piano.note_off(45);
    let held_heat = piano.ledger.damper_loss_j;
    render(&mut piano, 0.02);
    assert_eq!(piano.ledger.damper_loss_j, held_heat);

    let mut raised = piano.clone();
    piano.set_sostenuto(false);
    let damped = render(&mut piano, 0.04);
    let free = render(&mut raised, 0.04);
    assert!(damped.iter().all(|v| v.is_finite()) && free.iter().all(|v| v.is_finite()));
    assert_ne!(damped, free, "the shared finite pad must reach the physical motion");
    assert!(piano.ledger.damper_loss_j > held_heat);
    assert_eq!(raised.ledger.damper_loss_j, held_heat);
    for engine in [&mut piano, &mut raised] {
        let ledger = engine.close_ledger();
        assert!(ledger.residual_j.abs() < 1e-8 * ledger.input_j, "{ledger:?}");
        assert!(engine.take_error().is_none());
    }
}
