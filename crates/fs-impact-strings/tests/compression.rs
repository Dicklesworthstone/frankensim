//! G1 uniform load and work, G2 fixed anvil, G3 real strings.
use fs_impact_strings::{
    Config, Description, LivePiano,
    compression::CompressionSeries,
    fastfelt::Site,
    refmods::{course_cards, shank::Prepared},
    voiced_felt,
};
use fs_material::Uniaxial;

#[test]
fn segmented_package_stop_carries_the_whole_load() {
    // Two grades of a packing stop. A central grade has the geometric
    // mean force. Subdividing the platen must preserve total work.
    let card = CompressionSeries {
        samples: &[(0, 15., 2.), (6, 60., 3.)],
        indentation_m: 0.003,
        crush_fraction: 0.1,
        unload_excess: 0.4,
        densification_strain: 0.6,
    };
    let (t, a) = (0.02, 0.09 * 0.06);
    let (law, _) = card.material(3, t, a).unwrap();
    let state = law.initial_state();
    for pieces in [1, 2, 7] {
        let area = a / f64::from(pieces);
        let (force, _) = Site::new(&law, &state, 0., t, area).force(0.003);
        let work = f64::from(pieces) * force * 0.003;
        assert!((work - 30. * 0.003 / 3.5).abs() < 1e-14);
    }
    assert!(card.material(1, t, 0.).is_err());
    let duplicate = CompressionSeries { samples: &[(1, 1., 2.), (1, 2., 2.)], ..card };
    assert!(duplicate.material(1, t, a).is_err());
}

fn anvil_peak(midi: u8, speed: f64) -> f64 {
    const RATE: u32 = 48_000;
    let mass = course_cards::hammer_parameters(midi).unwrap().0;
    let mut link = Prepared::from_geometry(course_cards::link_geometry(), mass, RATE).unwrap();
    let (t, a) = (0.008, 1e-4);
    let (law, _) = voiced_felt().material(midi, t, a).unwrap();
    let mut history = law.initial_state();
    let mut state = link.launch(0., speed);
    let mut pulse = Vec::new();
    for _ in 0..240 {
        let (free, _) = link.advance(&state, 0., 0.).unwrap();
        let site = Site::new(&law, &history, link.position(&state), t, a);
        let force = site.solve(link.position(&free), link.compliance(), 0.).unwrap();
        (state, _) = link.advance(&state, -force, 0.).unwrap();
        let x = link.position(&state);
        history = law.update_state(x / t, &history);
        pulse.push(force);
        if x < 0. { break; }
    }
    assert!(link.position(&state) < 0.);
    // The maximum of |omega F(omega)| on the stationary transducer.
    let shock = |hz: u32| {
        let w = std::f64::consts::TAU * f64::from(hz) / f64::from(RATE);
        let mut xy = [0., 0.];
        for (i, force) in pulse.iter().enumerate() {
            let (s, c) = (i as f64 * w).sin_cos();
            xy[0] += c * force;
            xy[1] += s * force;
        }
        w * xy[0].hypot(xy[1])
    };
    f64::from((10..=8000).step_by(10).max_by(|&a, &b| shock(a).total_cmp(&shock(b))).unwrap())
}

#[test]
fn flexible_link_preserves_the_effective_shock_band_and_velocity_dependence() {
    // Fig 7, Russell & Rossing (1998). Consistency of the fitted envelope,
    // including bending, gravity and time discretization. No audio oracle.
    for (midi, low, high) in [(21, 775., 1370.), (101, 1300., 3038.)] {
        for (speed, expected) in [(1., low), (4., high)] {
            let hz = anvil_peak(midi, speed);
            assert!((hz / expected - 1.).abs() < 0.08, "{midi} at {speed}: {hz}");
        }
    }
}

#[test]
fn separated_throws_keep_the_unison_and_moving_substrate_passive() {
    let mut cfg = Config::live(48_000);
    cfg.compression_series = Some(voiced_felt());
    let desc = Description::embedded().unwrap().truncated(8).unwrap();
    let mut engine = LivePiano::new(&desc, cfg.clone()).unwrap();
    for speed in [4.7, 1.4, 3.5] {
        for midi in [24, 60, 79, 101] {
            engine.note_on(midi, speed).unwrap();
        }
        for _ in 0..4800 { assert!(engine.step().is_finite()); }
        assert!(engine.take_error().is_none());
        assert!(engine.close_ledger().residual_j.abs() < 1e-8);
    }
    assert_eq!(engine.counters.contact_failures, 0);
    assert!(engine.ledger.felt_loss_j > 0.);
    cfg.felt_pack_hammers = true;
    assert!(LivePiano::new(&desc, cfg).is_err());
}

#[test]
fn recessed_sites_meet_the_same_head_in_geometric_order() {
    // G1/G3. A plane platen crossing three parallel stops. With no
    // creep, measured compression must be exactly the positive part
    // of advance minus support motion minus the installed gap.
    let mut cfg = Config::live(48_000);
    cfg.rt0425_hammer_stiffness = true;
    cfg.rt0425_hammer_dissipation = true;
    let desc = Description::embedded().unwrap().truncated(8).unwrap();
    let mut p = LivePiano::new(&desc, cfg).unwrap();
    let gaps = [0.00024, 0., 0.00012];
    p.seat_contacts(69, &gaps).unwrap();
    for bad in [[0., 0., f64::NAN], [0., -0.001, 0.], [0., 0., 0.01], [1e-6; 3]] {
        assert!(p.seat_contacts(69, &bad).is_err());
    }
    assert!(p.seat_contacts(69, &gaps[..2]).is_err());
    assert!(p.seat_contacts(0, &gaps).is_err());
    assert!(fs_impact_strings::describe(&p).contains("\"69\":[0.00024, 0.0, 0.00012]"));
    p.note_on(69, 3.).unwrap();
    assert!(p.seat_contacts(69, &[0.; 3]).is_err());
    let mut start = [None; 3];
    for i in 0..600 {
        assert!(p.step().is_finite());
        let s = p.strike_probe(69).unwrap();
        if !s.flying { continue; }
        for m in 0..3 {
            let travel = s.crown_m - s.wire_m[m] - gaps[m];
            assert!((s.elastic_m[m] - travel.max(0.)).abs() < 1e-12);
            if s.force_n[m] > 0. { start[m].get_or_insert(i); }
        }
    }
    assert!(start.iter().all(Option::is_some));
    assert!(start[1] < start[2] && start[2] < start[0], "{start:?}");
    assert!(p.take_error().is_none());
    assert!(p.close_ledger().residual_j.abs() < 1e-9);
}

#[test]
fn a_flush_face_is_the_same_throw_and_a_shift_still_misses_the_last_member() {
    let desc = Description::embedded().unwrap().truncated(8).unwrap();
    let mut a = LivePiano::new(&desc, Config::live(48_000)).unwrap();
    let mut b = a.clone();
    b.seat_contacts(84, &[0.; 3]).unwrap();
    let mut shift = a.clone();
    shift.seat_contacts(84, &[0.00015, 0.00005, 0.]).unwrap();
    shift.set_una_corda(true);
    for p in [&mut a, &mut b, &mut shift] { p.note_on(84, 3.).unwrap(); }
    let mut load = 0.;
    for _ in 0..1200 {
        assert_eq!(a.step().to_bits(), b.step().to_bits());
        assert!(shift.step().is_finite());
        let forces = shift.strike_probe(84).unwrap().force_n;
        assert_eq!(forces[2], 0.);
        load += forces[0] + forces[1];
    }
    assert!(load > 0.);
    assert!(shift.take_error().is_none());
    assert!(shift.close_ledger().residual_j.abs() < 1e-9);
}
