//! Bitwise-exact control, provenance-class, and source-audit tests for the
//! Salamander drum-kit preset card (`data/instruments/descriptions/kit/salamander-kit.preset.tsv`,
//! bead `frankensim-rc-1109-root-3gc12.12.3`).

use fs_vkplate::Law;
use fs_vkplate::kit;
use fs_vkplate::kit_card;

const CANONICAL_CLASSES: [&str; 6] = [
    "measured-with-source",
    "derived-from-physics",
    "empirical-whole-instrument-law",
    "borrowed-from-specimen",
    "hand-set",
    "fitted-to-recording",
];

fn assert_bits(actual: f64, expected: f64, label: &str) {
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "{label}: expected {expected:?} (0x{:016x}), got {actual:?} (0x{:016x})",
        expected.to_bits(),
        actual.to_bits()
    );
}

fn assert_law_bits(actual: Law, expected: (f64, f64, f64), label: &str) {
    let Law::Power { k, alpha, mu } = actual;
    assert_bits(k, expected.0, &format!("{label}.k"));
    assert_bits(alpha, expected.1, &format!("{label}.alpha"));
    assert_bits(mu, expected.2, &format!("{label}.mu"));
}

#[test]
fn kit_preset_card_reproduces_every_scalar_and_table_bit_for_bit() {
    assert_bits(*kit::STICK_TIP_KG, 0.00724314, "STICK_TIP_KG");
    assert_bits(*kit::HIHAT_STICK_TIP_RADIUS_M, 0.004, "HIHAT_STICK_TIP_RADIUS_M");
    assert_bits(kit::BRONZE.0, 1.05e11, "BRONZE.E");
    assert_bits(kit::BRONZE.1, 0.33, "BRONZE.nu");
    assert_bits(kit::BRONZE.2, 8600.0, "BRONZE.rho");
    assert_bits(kit::CUSN8.0, 1.15e11, "CUSN8.E");
    assert_bits(kit::CUSN8.1, 0.33, "CUSN8.nu");
    assert_bits(kit::CUSN8.2, 8800.0, "CUSN8.rho");
    assert_bits(*kit::DECLARED_STICK_LOSS_S_M, 0.2, "DECLARED_STICK_LOSS_S_M");
    assert_bits(*kit::BRONZE_RIM_FRICTION, 0.6, "BRONZE_RIM_FRICTION");
    assert_law_bits(*kit::HIHAT_RIM_LAW, (2.0e9, 1.5, 0.08), "HIHAT_RIM_LAW");
    assert_law_bits(*kit::DECLARED_HIHAT_RIM_LAW, (2.0e9, 1.5, 0.0), "DECLARED_HIHAT_RIM_LAW");

    assert_bits(kit::FITTED_CYMBAL_INTERFACE.stick_loss_s_m, 0.05, "fitted.stick_loss");
    assert_bits(kit::FITTED_CYMBAL_INTERFACE.hat_stick_tip_m, 0.004, "fitted.hat_tip");
    assert_bits(kit::FITTED_CYMBAL_INTERFACE.hat_rim_waviness_m, 7.5e-5, "fitted.waviness");
    assert_bits(kit::FITTED_CYMBAL_INTERFACE.hat_rim_friction, 0.6, "fitted.friction");

    assert_bits(kit::DECLARED_CYMBAL_INTERFACE.stick_loss_s_m, 0.2, "declared.stick_loss");
    assert_bits(kit::DECLARED_CYMBAL_INTERFACE.hat_stick_tip_m, 0.005, "declared.hat_tip");
    assert_bits(kit::DECLARED_CYMBAL_INTERFACE.hat_rim_waviness_m, 0.0, "declared.waviness");
    assert_bits(kit::DECLARED_CYMBAL_INTERFACE.hat_rim_friction, 0.6, "declared.friction");

    let expected_skrodzka = [
        (0usize, 1usize, 0.0507_f64),
        (1, 1, 0.0110),
        (2, 1, 0.0107),
        (0, 2, 0.0116),
        (3, 2, 0.0124),
        (3, 1, 0.0077),
    ];
    for (i, (&(m, n, z), &(em, en, ez))) in kit::SKRODZKA_2006_TABLE_1
        .iter()
        .zip(expected_skrodzka.iter())
        .enumerate()
    {
        assert_eq!((m, n), (em, en), "skrodzka[{i}] mode indices");
        assert_bits(z, ez, &format!("skrodzka[{i}].zeta"));
    }

    let w_est = kit::Wires::estimated();
    assert_eq!(w_est.strands, 18);
    assert_bits(w_est.spacing, 0.004, "wires_est.spacing");
    assert_bits(w_est.length, 0.36, "wires_est.length");
    assert_bits(w_est.mass_per_m, 0.004, "wires_est.mass_per_m");
    assert_bits(w_est.tension, 0.8, "wires_est.tension");
    assert_bits(w_est.preload_per_m, 0.22, "wires_est.preload_per_m");
    assert_bits(w_est.t60, 0.35, "wires_est.t60");
    assert_law_bits(w_est.contact, (3.0e7, 1.5, 0.35), "wires_est.contact");
}

#[test]
fn kit_preset_card_reproduces_every_drum_and_cymbal_spec_bit_for_bit() {
    let s = kit::snare();
    assert_bits(s.radius, 0.1703, "snare.radius");
    assert_bits(s.depth, 0.1524, "snare.depth");
    assert_bits(s.batter.thickness, 2.54e-4, "snare.batter.thickness");
    assert_bits(s.batter.tension, 1450.0, "snare.batter.tension");
    assert_bits(s.reso.thickness, 7.62e-5, "snare.reso.thickness");
    assert_bits(s.reso.tension, 2250.0, "snare.reso.tension");
    assert_bits(s.strike_xy.0, 0.072, "snare.strike_x");
    assert_bits(s.strike_xy.1, 0.025, "snare.strike_y");
    assert_bits(s.striker.0, 0.0060, "snare.striker_mass");
    assert!(s.floor.is_some(), "snare.floor");
    assert_bits(kit_card::shipped().drums["snare 14x6"].floor_coord, -0.65, "snare.floor_z");

    let k = kit::kick();
    assert_bits(k.radius, 0.221, "kick.radius");
    assert_bits(k.depth, 0.4572, "kick.depth");
    assert_bits(k.batter.thickness, 3.56e-4, "kick.batter.thickness");
    assert_bits(k.batter.tension, 358.0, "kick.batter.tension");
    assert_bits(k.reso.tension, 253.0, "kick.reso.tension");
    assert_bits(k.mic[1], 0.221_f64 + 1.0, "kick.mic_y");
    assert!(k.floor.is_some(), "kick.floor");
    assert_bits(kit_card::shipped().drums["kick 18x18"].floor_coord, -0.241, "kick.floor_y");
    assert_bits(k.striker.0, 0.032, "kick.striker_mass");
    assert_law_bits(k.striker.1, (5.5e9, 2.25, 0.04), "kick.striker_law");

    let t12 = kit::tom(12.0);
    assert_bits(t12.radius, 0.146, "tom12.radius");
    assert_bits(t12.strike_xy.0, 0.275_f64 * 0.146_f64, "tom12.strike_x");
    assert_bits(t12.batter.tension, 1300.0, "tom12.batter.tension");
    assert_bits(t12.reso.tension, 975.0, "tom12.reso.tension");

    let t14 = kit::tom(14.0);
    assert_bits(t14.radius, 0.1703, "tom14.radius");
    assert_bits(t14.strike_xy.0, 0.43_f64 * 0.1703_f64, "tom14.strike_x");
    assert_bits(t14.batter.tension, 410.0, "tom14.batter.tension");
    assert_bits(t14.reso.tension, 215.0, "tom14.reso.tension");

    let cs = kit::card_drum(&s).unwrap();
    assert_bits(cs.batter.tension, 1646.0, "card_snare.batter.tension");
    assert_bits(cs.reso.tension, 1646.0 * 2080.0 / 1330.0, "card_snare.reso.tension");
    assert_eq!(cs.wires.unwrap().strands, 20);

    let ck = kit::card_drum(&k).unwrap();
    assert_bits(ck.batter.tension, 375.5, "card_kick.batter.tension");
    assert_bits(ck.reso.tension, 375.5 * 253.0 / 358.0, "card_kick.reso.tension");
    assert_bits(ck.striker.0, 0.12, "card_kick.striker_mass");
    assert_law_bits(ck.striker.1, (1.0e8, 2.5, 0.3), "card_kick.striker_law");

    let ct12 = kit::card_drum(&t12).unwrap();
    assert_bits(ct12.strike_xy.0, 0.35_f64 * 0.146_f64, "card_tom12.strike_x");
    assert_bits(ct12.reso.tension, 1530.0 * 950.0 / 1270.0, "card_tom12.reso.tension");

    let ct14 = kit::card_drum(&t14).unwrap();
    assert_bits(ct14.strike_xy.0, 0.35_f64 * 0.1703_f64, "card_tom14.strike_x");
    assert_bits(ct14.reso.tension, 478.0 * 175.0 / 330.0, "card_tom14.reso.tension");

    assert_bits(kit::splash().bow_thickness, 0.68e-3, "splash.bow_t");
    assert_bits(kit::card_splash().bow_thickness, 4.06e-4, "card_splash.bow_t");
    assert_bits(kit::card_splash().bell_thickness, 8.96e-4, "card_splash.bell_t");
    assert_bits(kit::crash().bow_thickness, 0.95e-3, "crash.bow_t");
    assert_bits(kit::card_crash().bow_thickness, 0.892e-3, "card_crash.bow_t");
    assert_bits(kit::ride().bow_thickness, 1.65e-3, "ride.bow_t");
    assert_bits(kit::card_ride().bow_thickness, 1.213e-3, "card_ride.bow_t");
    let (ht, hb) = kit::hihat_spec();
    for (label, spec, bow_t) in [("hihat_top", ht, 0.85e-3_f64), ("hihat_bot", hb, 1.1e-3_f64)] {
        assert_bits(spec.radius, 0.1778, &format!("{label}.radius"));
        assert_bits(spec.bow_thickness, bow_t, &format!("{label}.bow_t"));
        assert_bits(spec.bell_thickness, 1.4e-3, &format!("{label}.bell_t"));
        assert_bits(spec.bell_radius, 0.055, &format!("{label}.bell_r"));
        assert_bits(spec.bow_rise, 0.015, &format!("{label}.bow_rise"));
        assert_bits(spec.bell_rise, 0.01, &format!("{label}.bell_rise"));
        assert_bits(spec.grid, 5.5e-3, &format!("{label}.grid"));
        assert_bits(spec.t60[0].0, 500.0, &format!("{label}.t60[0].f"));
        assert_bits(spec.t60[0].1, 8.0, &format!("{label}.t60[0].t"));
        assert_bits(spec.t60[1].0, 10000.0, &format!("{label}.t60[1].f"));
        assert_bits(spec.t60[1].1, 1.5, &format!("{label}.t60[1].t"));
        assert_bits(spec.elastic.0, 1.05e11, &format!("{label}.elastic.E"));
        assert_bits(spec.elastic.1, 0.33, &format!("{label}.elastic.nu"));
        assert_bits(spec.elastic.2, 8600.0, &format!("{label}.elastic.rho"));
    }
    let (cht, chb) = kit::card_hihat_spec();
    assert_bits(cht.bow_thickness, 1.141e-3, "card_hihat_top.bow_t");
    assert_bits(cht.bell_thickness, 1.879e-3, "card_hihat_top.bell_t");
    assert_bits(chb.bow_thickness, 1.413e-3, "card_hihat_bot.bow_t");
    assert_bits(chb.bell_thickness, 1.798e-3, "card_hihat_bot.bell_t");
}

#[test]
fn kit_preset_card_provenance_classes_are_canonical_and_engine_has_no_hardcoded_tables() {
    let card = kit_card::shipped();
    assert!(
        card.provenance_classes.len() >= 50,
        "expected >= 50 provenance-tagged rows in salamander-kit.preset.tsv, got {}",
        card.provenance_classes.len()
    );
    for (key, class) in &card.provenance_classes {
        assert!(
            CANONICAL_CLASSES.contains(&class.as_str()),
            "kit preset row `{key}` has non-canonical provenance class `{class}`"
        );
    }

    let kit_src = include_str!("../src/kit.rs");
    for forbidden in [
        "const MYLAR:",
        "const PLY1:",
        "const PLY2:",
        "const SNARE_SIDE:",
        "const RESO:",
        "const CARD_DRUMS:",
        "const PRESET_HICKORY:",
        "const FITTED_STICK_LOSS_S_M:",
        "0.0507",
        "1450.0",
        "2250.0",
    ] {
        assert!(
            !kit_src.contains(forbidden),
            "crates/fs-vkplate/src/kit.rs must not contain hardcoded preset literal `{forbidden}`"
        );
    }
}
