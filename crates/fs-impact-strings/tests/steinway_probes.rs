//! G1 project FE velocities independently, G3 vary launch energy, G5 prove
//! that observing the blow does not change even a single pressure sample.
use fs_impact_strings::{Config, Description, LivePiano};

fn strike(speed: f64) -> (usize, f64, f64) {
    let desc = Description::embedded().unwrap();
    let mut cfg = Config::live(48_000);
    cfg.partitioned_receiver = true;
    cfg.active_coefficients = true;
    let mut piano = LivePiano::new(&desc, cfg.clone()).unwrap();
    let mut control = LivePiano::new(&desc, cfg).unwrap();
    assert!(piano.strike_probe(57).is_none());
    assert!(piano.board_velocities(&mut []).is_err());
    let mut velocity = vec![0.; desc.board.len()];
    let mut snapshot = Vec::new();
    for p in [&mut piano, &mut control] {
        p.silent_key_down(57).unwrap();
        for _ in 0..240 {
            assert_eq!(p.step(), 0.);
        }
        p.note_on(57, speed).unwrap();
    }
    let mut first = None;
    let (mut peak, mut peak_bridge) = (0_f64, 0_f64);
    let mut caught = false;
    for frame in 0..2_400 {
        let a = piano.step();
        let b = control.step();
        assert_eq!(a.to_bits(), b.to_bits());
        piano.board_velocities(&mut velocity).unwrap();
        let v: f64 = desc
            .board
            .iter()
            .zip(&velocity)
            .map(|(mode, u)| mode.bridge[57 - 21] * u)
            .sum();
        let p = piano.strike_probe(57).unwrap();
        assert_eq!(p.members, 3);
        assert!((v - p.bridge_m_s).abs() < 1e-11);
        peak_bridge = peak_bridge.max(v.abs());
        let total: f64 = p.force_n.into_iter().sum();
        assert!(p.force_n.iter().all(|x| *x >= 0.));
        assert!((total - piano.hammer_force(57).unwrap()).abs() < 1e-10);
        if total > 0. {
            first.get_or_insert(frame);
            assert!(p.flying);
            assert!(!caught);
            peak = peak.max(total);
        }
        if !p.flying {
            caught = true;
        }
        if frame % 400 == 0 {
            piano.snapshot(&mut snapshot);
            assert_eq!(
                snapshot.len(),
                19 + desc.board.len() + 9 + LivePiano::stations()
            );
        }
    }
    assert!(caught && peak > 0. && peak_bridge > 0.);
    assert_eq!(piano.counters.contact_failures, 0);
    assert!(piano.close_ledger().residual_j.abs() < 1e-8);
    (first.unwrap(), peak, peak_bridge)
}

#[test]
fn earlier_contact_and_more_force_when_the_same_hammer_is_thrown_harder() {
    let soft = strike(0.6);
    let loud = strike(4.5);
    assert!(soft.0 > loud.0 && soft.1 < loud.1 && soft.2 < loud.2);
}

#[test]
fn g3_the_beam_stock_affects_contact_and_must_be_admissible() {
    use fs_impact_strings::refmods::course_cards;
    let desc = Description::embedded().unwrap();
    let mut cfg = Config::live(48_000);
    let blow = |cfg| {
        let mut piano = LivePiano::new(&desc, cfg).unwrap();
        piano.note_on(70, 3.0).unwrap();
        let forces = (0..500)
            .map(|_| {
                piano.step();
                piano.hammer_force(70).unwrap()
            })
            .collect::<Vec<_>>();
        assert!(forces.iter().any(|&x| x > 0.));
        assert!(piano.close_ledger().residual_j.abs() < 1e-8);
        forces
    };
    let original = blow(cfg.clone());
    let mut beam = course_cards::link_geometry();
    cfg.hammer_shank = Some(beam);
    assert_eq!(blow(cfg.clone()), original);
    beam.young_pa *= 2.;
    cfg.hammer_shank = Some(beam);
    assert_ne!(blow(cfg.clone()), original);
    beam.area_m2 = f64::NAN;
    cfg.hammer_shank = Some(beam);
    assert!(LivePiano::new(&desc, cfg).is_err());
}
