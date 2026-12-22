//! G1 ballistic follower, G3 prescribed support and pedal catches, G5 replay.
use fs_impact_strings::guided_stop::{Follower, Guide};
use fs_impact_strings::{Config, Description, LivePiano, concert_guide};

#[test]
fn gravity_brake_lands_at_the_ballistic_time_and_rests_on_a_moving_cam() {
    let g = Guide::new(0.02, 0.002, 10.).unwrap();
    let mut shoe = Follower::default();
    let dt = 0.0001;
    shoe.step(g, 0.02, dt).unwrap();
    let landing = (2.0_f64 * 0.02 / 10.0).sqrt();
    for i in 1..=700 {
        shoe.step(g, 0., dt).unwrap();
        let t = i as f64 * dt;
        assert!((shoe.height_m() - (0.02 - 5.0 * t * t).max(0.)).abs() < 1e-14);
        assert_eq!(shoe.height_m() == 0.0, t >= landing);
    }
    shoe.step(g, 0.001, dt).unwrap();
    assert_eq!(shoe.engagement(g), 0.25);
    for i in 1..=25 {
        let height = 0.001 - 0.005 * i as f64 * dt;
        shoe.step(g, height, dt).unwrap();
        assert!(shoe.height_m() >= height);
        if i > 10 { assert_eq!(shoe.height_m(), height); }
    }
    let before = shoe.height_m();
    assert!(shoe.step(g, f64::NAN, dt).is_err());
    assert!(shoe.step(g, 0.0, 0.0).is_err());
    assert_eq!(shoe.height_m(), before);
}

fn guided() -> LivePiano {
    let mut c = Config::live(48_000);
    c.damper_guide = Some(concert_guide());
    c.silent_bank_hz = 600.0;
    let desc = Description::embedded().unwrap().truncated(8).unwrap();
    LivePiano::new(&desc, c).unwrap()
}

fn advance(p: &mut LivePiano, frames: usize) {
    for _ in 0..frames { assert!(p.step().is_finite()); }
    assert!(p.take_error().is_none());
}

#[test]
fn a_fast_release_separates_from_the_support_while_a_slow_lift_carries_the_head() {
    let mut fast = guided();
    fast.note_on(60, 3.0).unwrap();
    advance(&mut fast, 6_000);
    let mut slow = fast.clone();
    let mut held = fast.clone();
    assert!(fast.release_key(60, -0.01).is_err());
    fast.release_key(60, 0.4).unwrap();
    slow.release_key(60, 0.045).unwrap();
    for i in 0..1_200 {
        let reference = held.step();
        assert_eq!(fast.step(), reference, "before contact at {i}");
        assert_eq!(slow.step(), reference);
    }
    let expected = concert_guide().stroke_m() - 0.5 * 9.80665 * 0.025_f64.powi(2);
    assert!((fast.damper_height_m(60).unwrap() - expected).abs() < 1e-14);
    assert!(slow.damper_height_m(60).unwrap() > expected);
    let mut replay = fast.clone();
    let mut pressure_difference = 0.0;
    for _ in 0..1_600 {
        let y = fast.step();
        assert_eq!(y, replay.step());
        let quiet = slow.step();
        assert_eq!(quiet, held.step());
        pressure_difference += (y - quiet).abs();
    }
    assert!(pressure_difference > 0.0);
    assert_eq!(fast.damper_height_m(60), Some(0.0));
    assert!(fast.ledger.damper_loss_j > slow.ledger.damper_loss_j);
    assert!(fast.close_ledger().residual_j.abs() < 1e-8);
}

#[test]
fn rail_and_sostenuto_catch_a_return_and_the_next_strike_cancels_it() {
    let mut p = guided();
    let h = concert_guide().stroke_m();
    assert_eq!(p.damper_height_m(108), None);
    p.silent_key_down(60).unwrap();
    advance(&mut p, 2);
    p.set_sostenuto(true);
    p.release_key(60, 0.2).unwrap();
    advance(&mut p, 2_000);
    assert_eq!(p.damper_height_m(60), Some(h));
    assert_eq!(p.damper_height_m(62), Some(0.));
    p.set_sostenuto(false);
    advance(&mut p, 600);
    assert!(p.damper_height_m(60).unwrap() < h);
    p.set_sustain(0.1).unwrap();
    advance(&mut p, 1_200);
    assert_eq!(p.damper_height_m(60), Some(0.1 * h));
    // The unplayed sympathetic bank sees the same partially engaged rail.
    assert_eq!(p.damper_height_m(62), p.damper_height_m(60));
    p.set_sustain(0.).unwrap();
    p.note_on(60, 2.0).unwrap();
    advance(&mut p, 2_000);
    p.release_key(60, 0.03).unwrap();
    advance(&mut p, 500);
    p.note_on(60, 1.8).unwrap();
    advance(&mut p, 500);
    assert_eq!(p.damper_height_m(60), Some(h));
    assert!(p.set_key_support(60, Some(h + 1e-6)).is_err());
    p.set_key_support(60, Some(0.2 * h)).unwrap();
    advance(&mut p, 1_600);
    assert_eq!(p.damper_height_m(60), Some(0.2 * h));
    p.all_notes_off();
    advance(&mut p, 1_600);
    assert_eq!(p.damper_height_m(60), Some(0.));
    assert!(p.close_ledger().residual_j.abs() < 1e-8);
}
