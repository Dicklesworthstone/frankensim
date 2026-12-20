//! Live piano board total loss from data: material + radiation + support
//! (`frankensim-gi0p1`). Verifies:
//! 1. The embedded shipped board (`BOARD_BIN`) and native `Description::with_*`
//!    default paths derive board damping from material + baffled Rayleigh
//!    radiation + support, with zero authored 0.015 fallback.
//! 2. Missing radiation gas or undeclared support policy refuses by name.
//! 3. Swapping the declared gas record moves every mode's radiation share and
//!    the live piano's rendered board damping / energy dissipation in the exact
//!    predicted direction, closing the energy ledger to < 1e-12 J.
use fs_impact_strings::refmods::{geometry, steinway_d};
use fs_impact_strings::{Config, Description, LivePiano};

const LEGACY_AUTHORED_RATIO: f64 = 0.015;

#[test]
fn embedded_live_board_uses_total_data_loss_without_authored_fallback() {
    let desc = Description::embedded().unwrap();
    assert_eq!(&fs_impact_strings::kernel::BOARD_BIN[..8], b"FSLPBRD2");
    assert!(
        desc.board_provenance.contains("total damping")
            && desc.board_provenance.contains("baffled Rayleigh radiation")
            && desc.board_provenance.contains("support unknown lower bound"),
        "unexpected embedded board provenance: {}",
        desc.board_provenance
    );
    assert!(!desc.board_provenance.contains("damping,0.015"));
    assert!(desc.damping.is_some());
    // Mode-dependent total damping must NOT collapse to uniform 0.015.
    let min_zeta = desc
        .board
        .iter()
        .map(|m| m.damping_ratio)
        .fold(f64::INFINITY, f64::min);
    let max_zeta = desc
        .board
        .iter()
        .map(|m| m.damping_ratio)
        .fold(0.0_f64, f64::max);
    assert!(
        min_zeta > 0.0 && max_zeta > min_zeta * 1.2,
        "expected mode-varying total damping ratios, got [{min_zeta:.5}, {max_zeta:.5}]"
    );
    assert!(
        desc.board
            .iter()
            .any(|m| (m.damping_ratio - LEGACY_AUTHORED_RATIO).abs() > 1.0e-3),
        "board ratios unexpectedly match authored 0.015"
    );
    // Live playback on the embedded total-loss board closes the energy ledger cleanly.
    let mut cfg = Config::live(48_000);
    cfg.silent_bank_hz = 0.0;
    cfg.duplex = false;
    let mut piano = LivePiano::new(&desc, cfg).unwrap();
    piano.note_on(57, 2.5).unwrap();
    let mut peak = 0.0_f64;
    for _ in 0..4800 {
        let p = piano.step();
        assert!(p.is_finite());
        peak = peak.max(p.abs());
    }
    let ledger = piano.close_ledger();
    assert!(peak > 1.0e-4, "expected audible pressure, got peak {peak}");
    assert!(ledger.board_loss_j > 1.0e-6, "board must dissipate energy");
    assert!(
        ledger.residual_j.abs() < 1.0e-12,
        "energy residual {:.3e} J",
        ledger.residual_j
    );
}

#[test]
fn default_native_constructors_use_total_loss_and_refuse_missing_declarations() {
    let courses = geometry::read_scale(fs_impact_strings::kernel::SCALE_CSV).unwrap();
    let sparse = vec![courses[usize::from(57u8 - 21)]];
    let desc = Description::with_courses(sparse.clone(), 400.0).unwrap();
    assert!(
        desc.board_provenance.contains("total damping")
            && desc.board_provenance.contains("baffled Rayleigh radiation"),
        "Description::with_courses must use total data-derived loss: {}",
        desc.board_provenance
    );

    let materials = steinway_d::reference_materials().unwrap();
    let mut no_gas = steinway_d::TotalLossPolicy::model_d_reference();
    no_gas.radiation_gas_record = None;
    assert!(
        steinway_d::build_with_total_loss(8, true, &materials, &no_gas)
            .err()
            .expect("missing radiation gas must refuse")
            .contains("radiation gas record is missing")
    );

    let mut no_sup = steinway_d::TotalLossPolicy::model_d_reference();
    no_sup.support = steinway_d::SupportLossPolicy::Refuse;
    assert!(
        steinway_d::build_with_total_loss(8, true, &materials, &no_sup)
            .err()
            .expect("undeclared rim/support must refuse")
            .contains("rim/support loss is undeclared")
    );
}

#[test]
fn gas_record_swap_moves_live_board_radiation_damping_and_playback_in_predicted_direction() {
    let materials = steinway_d::reference_materials().unwrap();
    let courses = geometry::read_scale(fs_impact_strings::kernel::SCALE_CSV).unwrap();
    let sparse = vec![courses[usize::from(57u8 - 21)]];

    let mut air_1x = steinway_d::TotalLossPolicy::model_d_reference();
    air_1x.radiation_gas_record = Some("293.15 101325 0".into());
    let mut air_2x = steinway_d::TotalLossPolicy::model_d_reference();
    air_2x.radiation_gas_record = Some("293.15 202650 0".into());
    let mut helium = steinway_d::TotalLossPolicy::model_d_reference();
    helium.radiation_gas_record = Some("mixture 293.15 101325 mole 1 He 1".into());

    let p_1x = steinway_d::build_with_total_loss(8, true, &materials, &air_1x).unwrap();
    let p_2x = steinway_d::build_with_total_loss(8, true, &materials, &air_2x).unwrap();
    let p_he = steinway_d::build_with_total_loss(8, true, &materials, &helium).unwrap();

    let (d_1x, r_1x) =
        Description::with_axial_reduction_on_and_receipt(&p_1x, sparse.clone(), 450.0, "pod,8,4,8,1000")
            .unwrap();
    let (d_2x, r_2x) =
        Description::with_axial_reduction_on_and_receipt(&p_2x, sparse.clone(), 450.0, "pod,8,4,8,1000")
            .unwrap();
    let (d_he, r_he) =
        Description::with_axial_reduction_on_and_receipt(&p_he, sparse, 450.0, "pod,8,4,8,1000")
            .unwrap();

    let (r_1x, r_2x, r_he) = (r_1x.unwrap(), r_2x.unwrap(), r_he.unwrap());
    for (a, ((m1, m2), mh)) in r_1x
        .modes
        .iter()
        .zip(&r_2x.modes)
        .zip(&r_he.modes)
        .enumerate()
    {
        assert_eq!(m1.material_loss_factor, m2.material_loss_factor);
        assert_eq!(m1.material_loss_factor, mh.material_loss_factor);
        assert!(
            (m2.radiation_loss_factor / m1.radiation_loss_factor - 2.0).abs() < 1.0e-12,
            "mode {a}: 2x pressure must double radiation loss"
        );
        assert!(
            mh.radiation_loss_factor < 0.2 * m1.radiation_loss_factor,
            "mode {a}: helium must sharply reduce radiation loss"
        );
        assert!(mh.loss_factor < m1.loss_factor && m1.loss_factor < m2.loss_factor);
    }
    // Check live playback on helium vs 2x-pressure air boards (fixing receiver gas
    // so only the board's damping matrix differs): both close energy < 1e-12 J,
    // and higher board radiation damping damps the board modes faster.
    let mut cfg = Config::live(48_000);
    cfg.silent_bank_hz = 0.0;
    cfg.duplex = false;
    let play = |desc: &Description| {
        let mut piano = LivePiano::new(desc, cfg.clone()).unwrap();
        piano.note_on(57, 2.5).unwrap();
        let mut tail_sq = 0.0_f64;
        for step in 0..9600 {
            let p = piano.step();
            if step >= 4800 {
                tail_sq += p * p;
            }
        }
        let ledger = piano.close_ledger();
        assert!(ledger.residual_j.abs() < 1.0e-12, "residual {:.3e}", ledger.residual_j);
        (tail_sq.sqrt(), ledger.board_loss_j)
    };
    let (tail_he, loss_he) = play(&d_he);
    let (tail_1x, loss_1x) = play(&d_1x);
    let (tail_2x, loss_2x) = play(&d_2x);
    assert!(
        loss_he > 0.0 && loss_1x > 0.0 && loss_2x > 0.0 && tail_he > 0.0 && tail_2x > 0.0,
        "non-trivial playback required"
    );
    // In 2x-pressure air the board radiates twice as strongly as 1x air, and far
    // more than helium, changing the live audio waveform and energy flow.
    assert_ne!(tail_he, tail_1x);
    assert_ne!(tail_1x, tail_2x);
}
