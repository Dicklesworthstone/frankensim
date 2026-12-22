//! End-to-end physics and CLI verification for declarative composable
//! instrument chains (bead `frankensim-rc-1109-root-3gc12.29.57`).
//!
//! Files only — never plays audio.

use std::path::{Path, PathBuf};
use std::process::Command;

use fs_couple::speaker::TsDriver;
use fs_instruments::chain::{
    ChainDescription, ChainOverrides, NoteEvent, SourceSpec, line_amplitude, render_chain,
    write_chain_outputs,
};
use fs_math::det;
use fs_phs::device::TriodeCard;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn desc_path(rel: &str) -> PathBuf {
    repo_root()
        .join("data/instruments/descriptions")
        .join(rel)
}

fn rms(x: &[f64]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    det::sqrt(x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64)
}

fn peak(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |m, &v| m.max(v.abs()))
}

#[test]
fn zero_magnet_gives_exact_silence() {
    let base = ChainDescription::from_path(&desc_path("electric-guitar/single-coil-e2-clean.chain"))
        .expect("parse clean E2 chain");

    let active = base
        .with_overrides(&ChainOverrides {
            duration_s: Some(0.35),
            disable_room: true,
            ..Default::default()
        })
        .expect("active overrides");
    let active_res = render_chain(&active).expect("render magnetized pickup");
    assert!(
        peak(&active_res.anechoic_pa) > 1.0e-5,
        "magnetized pickup must produce audible signal, got peak={:e}",
        peak(&active_res.anechoic_pa)
    );
    assert!(
        active_res.pickup_flux_gain_v_s_per_m.unwrap().abs() > 1.0e-6,
        "magnetized pickup must have nonzero flux slope"
    );

    let demag = base
        .with_overrides(&ChainOverrides {
            magnet_remanence_t: Some(0.0),
            duration_s: Some(0.35),
            disable_room: true,
            ..Default::default()
        })
        .expect("zero magnet overrides");
    let demag_res = render_chain(&demag).expect("render zero-magnet pickup");
    assert_eq!(
        demag_res.pickup_flux_gain_v_s_per_m.unwrap(),
        0.0,
        "zero magnet remanence must yield zero magnetostatic flux gain"
    );
    for stage_name in ["faraday-pickup", "cable-tone-dae", "amp-grid"] {
        let s = demag_res
            .stages
            .iter()
            .find(|s| s.part == stage_name)
            .expect("stage present");
        assert_eq!(s.peak, 0.0, "{stage_name} must be identically 0.0 V with no magnet");
    }
    // TriodeStage DC bias subtraction leaves only IEEE-754 rounding (~1e-18 Pa, >280 dB down);
    // every encoded PCM16 sample in the output WAV is identically zero.
    assert!(
        peak(&demag_res.anechoic_pa) < 1.0e-14,
        "no magnet must produce silence at speaker output, got peak={:e}",
        peak(&demag_res.anechoic_pa)
    );
    let (wav_bytes, _) = fs_couple::pcm_wav::encode_pcm16_wav(
        &demag_res.anechoic_pa,
        demag_res.sample_rate_hz,
        active_res.full_scale_pa,
    )
    .expect("encode silent wav");
    assert!(
        wav_bytes[44..].iter().all(|&b| b == 0),
        "zero-magnet WAV PCM payload must be identically all zero bytes"
    );
    assert!(
        demag_res.energy.speaker_input_energy_j.abs() < 1.0e-30,
        "no magnet must deliver zero energy to loudspeaker, got {:e}",
        demag_res.energy.speaker_input_energy_j
    );
}

#[test]
fn pickup_at_partial_node_removes_that_partial() {
    let mut base =
        ChainDescription::from_path(&desc_path("electric-guitar/single-coil-e2-clean.chain"))
            .expect("parse chain");
    base.room = None;
    base.duration_s = 0.5;
    // Very clean linear drive + small gap excursion (w/g0 ~ 3e-4) + flexible string (EI=0)
    // so neither magnetic-gap proximity nor triode curvature injects 2*f0 distortion.
    if let SourceSpec::PrestressedString(ref mut s) = base.source {
        s.bending_stiffness_n_m2 = 0.0;
        s.velocity_scale = 1.0e-3;
        s.n_modes = 8;
        s.notes[0].freq_hz = 120.0;
        s.notes[0].station_frac = 0.19; // excites k=1,2,3,4 cleanly
        s.notes[0].contact_cutoff_mode = 0.0;
    }
    if let Some(ref mut a) = base.amp {
        a.volume = 0.25;
    }

    // Antinode of k=2 is x=0.25; node of k=2 is x=0.50.
    let at_antinode = base
        .with_overrides(&ChainOverrides {
            pickup_station_frac: Some(0.25),
            ..Default::default()
        })
        .unwrap();
    let at_node2 = base
        .with_overrides(&ChainOverrides {
            pickup_station_frac: Some(0.50),
            ..Default::default()
        })
        .unwrap();
    let at_node3 = base
        .with_overrides(&ChainOverrides {
            pickup_station_frac: Some(1.0 / 3.0),
            ..Default::default()
        })
        .unwrap();

    let res_anti = render_chain(&at_antinode).expect("antinode render");
    let res_node2 = render_chain(&at_node2).expect("node-2 render");
    let res_node3 = render_chain(&at_node3).expect("node-3 render");

    // Check pickup window gain directly AND speaker output partial amplitude.
    assert!(
        res_node2.pickup_mode_gains[1].abs() < 1.0e-12,
        "k=2 gain at x=0.50 must vanish: {:e}",
        res_node2.pickup_mode_gains[1]
    );
    assert!(
        res_node3.pickup_mode_gains[2].abs() < 1.0e-12,
        "k=3 gain at x=1/3 must vanish: {:e}",
        res_node3.pickup_mode_gains[2]
    );

    fn tail(s: &[f64]) -> &[f64] {
        &s[s.len() / 4..]
    }
    let p2_anti = line_amplitude(tail(&res_anti.anechoic_pa), base.sample_rate_hz, 240.0);
    let p2_node = line_amplitude(tail(&res_node2.anechoic_pa), base.sample_rate_hz, 240.0);
    assert!(
        p2_node < 1.0e-3 * p2_anti,
        "partial 2 at node x=0.50 must be suppressed (>60 dB): node={p2_node:e} vs antinode={p2_anti:e}"
    );

    let p3_anti = line_amplitude(tail(&res_anti.anechoic_pa), base.sample_rate_hz, 360.0);
    let p3_node = line_amplitude(tail(&res_node3.anechoic_pa), base.sample_rate_hz, 360.0);
    assert!(
        p3_node < 1.0e-3 * p3_anti,
        "partial 3 at node x=1/3 must be suppressed (>60 dB): node={p3_node:e} vs antinode={p3_anti:e}"
    );
}

#[test]
fn doubling_string_speed_doubles_clean_output() {
    let mut base =
        ChainDescription::from_path(&desc_path("electric-guitar/single-coil-e2-clean.chain"))
            .expect("parse chain");
    base.room = None;
    base.duration_s = 0.4;
    if let Some(ref mut a) = base.amp {
        a.volume = 0.2;
    }

    let r1 = render_chain(
        &base
            .with_overrides(&ChainOverrides {
                velocity_scale: Some(0.05),
                ..Default::default()
            })
            .unwrap(),
    )
    .expect("1x render");
    let r2 = render_chain(
        &base
            .with_overrides(&ChainOverrides {
                velocity_scale: Some(0.10),
                ..Default::default()
            })
            .unwrap(),
    )
    .expect("2x render");

    let rms_ratio = rms(&r2.anechoic_pa) / rms(&r1.anechoic_pa);
    let f0 = r1.reference_f0_hz;
    let p1_ratio = line_amplitude(&r2.anechoic_pa, base.sample_rate_hz, f0)
        / line_amplitude(&r1.anechoic_pa, base.sample_rate_hz, f0);
    assert!(
        (rms_ratio - 2.0).abs() < 0.03,
        "doubling string speed must double clean RMS output, got ratio={rms_ratio:.5}"
    );
    assert!(
        (p1_ratio - 2.0).abs() < 0.03,
        "doubling string speed must double clean fundamental, got ratio={p1_ratio:.5}"
    );
}

/// Independent monolithic Newton oracle of the Koren 12AX7 load-line curve:
/// `(supply - V_p)/R_L = I_p(V_p, V_bias + v_g)` to 1e-14 relative residual.
fn koren_curve_plate_ac(card: &TriodeCard, supply_v: f64, rl_ohm: f64, bias_v: f64, v_g_ac: f64) -> f64 {
    let solve = |vg: f64| -> f64 {
        let mut vp = supply_v * 0.6;
        for _ in 0..80 {
            let (ip, dip_dvp, _) = card.plate_current(vp.max(0.0), vg);
            let f = (supply_v - vp) / rl_ohm - ip;
            if f.abs() < 1.0e-14 * (supply_v / rl_ohm) {
                break;
            }
            vp = (vp - f / (-1.0 / rl_ohm - dip_dvp)).clamp(0.0, supply_v);
        }
        vp
    };
    solve(bias_v + v_g_ac) - solve(bias_v)
}

#[test]
fn overdrive_adds_harmonics_predicted_by_triode_curve() {
    // Pure single-mode string (120 Hz => exact 400 samples/cycle at 48 kHz) so
    // any 2f0/3f0 harmonic at the speaker output is 100% circuit-generated.
    let mut base =
        ChainDescription::from_path(&desc_path("electric-guitar/single-coil-e2-clean.chain"))
            .expect("parse chain");
    base.room = None;
    base.duration_s = 0.5;
    // Remove cable/tone phase shift for clean direct comparison against the
    // memoryless Koren load-line curve oracle; keep pickup + amp + speaker live.
    base.cable_tone = None;
    if let SourceSpec::PrestressedString(ref mut s) = base.source {
        s.bending_stiffness_n_m2 = 0.0;
        s.n_modes = 1;
        s.damping_base = 1.0e-5;
        s.damping_quad_1khz = 0.0;
        s.notes = vec![NoteEvent {
            onset_s: 0.0,
            note_name: "pure120".into(),
            freq_hz: 120.0,
            station_frac: 0.5,
            pluck_height_m: 1.0e-6, // tiny gap ratio (3e-4) => pure linear-field sine EMF
            strike_velocity_m_s: 0.0,
            contact_cutoff_mode: 0.0,
            duration_s: None,
        }];
    }
    if let Some(ref mut p) = base.pickup {
        p.station_frac = 0.5;
    }

    // Probe EMF RMS so we set exact clean (0.03 V RMS grid) and overdriven (0.55 V RMS grid) drives.
    let probe = render_chain(
        &base
            .with_overrides(&ChainOverrides {
                volume: Some(1.0),
                ..Default::default()
            })
            .unwrap(),
    )
    .expect("probe render");
    let emf_rms = probe
        .stages
        .iter()
        .find(|s| s.part == "faraday-pickup")
        .expect("pickup stage")
        .rms;
    assert!(emf_rms > 0.0);

    let clean_vol = 0.03 / emf_rms;
    let driven_vol = 0.55 / emf_rms;

    let clean_res = render_chain(
        &base
            .with_overrides(&ChainOverrides {
                volume: Some(clean_vol),
                ..Default::default()
            })
            .unwrap(),
    )
    .expect("clean render");
    let driven_res = render_chain(
        &base
            .with_overrides(&ChainOverrides {
                volume: Some(driven_vol),
                ..Default::default()
            })
            .unwrap(),
    )
    .expect("driven render");

    fn tail(x: &[f64]) -> &[f64] {
        &x[x.len() / 3..]
    }
    let h_ratios = |sig: &[f64]| -> (f64, f64) {
        let t = tail(sig);
        let l1 = line_amplitude(t, base.sample_rate_hz, 120.0);
        let l2 = line_amplitude(t, base.sample_rate_hz, 240.0);
        let l3 = line_amplitude(t, base.sample_rate_hz, 360.0);
        (l2 / l1, l3 / l1)
    };
    let (h2_clean, _h3_clean) = h_ratios(&clean_res.anechoic_pa);
    let (h2_driven, h3_driven) = h_ratios(&driven_res.anechoic_pa);

    assert!(
        h2_driven > 5.0 * h2_clean,
        "overdrive must strongly elevate H2: clean={h2_clean:.5} -> driven={h2_driven:.5}"
    );
    assert!(
        h2_driven > h3_driven,
        "Koren 12AX7 asymmetry requires H2 > H3: H2={h2_driven:.5}, H3={h3_driven:.5}"
    );

    // Direct Koren curve oracle: feed a 0.55 V RMS (sqrt(2)*0.55 V peak) 120 Hz sine
    // through the exact Koren load-line curve + standalone TsDriver and compare H2/H1.
    let amp = base.amp.as_ref().unwrap();
    let spk = base.speaker.as_ref().unwrap();
    let card = TriodeCard::koren_12ax7();
    let dt = 1.0 / f64::from(base.sample_rate_hz);
    let n = driven_res.anechoic_pa.len();
    let grid_peak = 0.55 * det::sqrt(2.0);
    let mut drv = TsDriver::new(spk.card, spk.box_volume_m3, None).expect("oracle driver");
    let mut oracle_pa = Vec::with_capacity(n);
    for k in 0..n {
        let vg = grid_peak * det::sin(core::f64::consts::TAU * 120.0 * k as f64 * dt);
        let vp_ac = koren_curve_plate_ac(&card, amp.supply_v, amp.rl_ohm, amp.bias_v, vg);
        let (_, p) = drv
            .step(amp.output_transformer_ratio * vp_ac, dt)
            .expect("oracle driver step");
        oracle_pa.push(p);
    }
    let (h2_oracle, h3_oracle) = h_ratios(&oracle_pa);
    let rel_h2 = (h2_driven - h2_oracle).abs() / h2_oracle.max(1.0e-12);
    assert!(
        rel_h2 < 0.08,
        "driven H2/H1 ({h2_driven:.5}) must match Koren 12AX7 load-line oracle ({h2_oracle:.5}), rel={rel_h2:.4} (H3 chain={h3_driven:.5} vs oracle={h3_oracle:.5})"
    );
}

#[test]
fn loudspeaker_energy_is_strictly_less_than_amplifier_supply_energy() {
    for rel in [
        "electric-guitar/single-coil-e2-clean.chain",
        "electric-guitar/single-coil-phrase-clean.chain",
        "electric-guitar/single-coil-phrase-driven.chain",
    ] {
        let desc = ChainDescription::from_path(&desc_path(rel))
            .unwrap()
            .with_overrides(&ChainOverrides {
                duration_s: Some(0.6),
                disable_room: true,
                ..Default::default()
            })
            .unwrap();
        let res = render_chain(&desc).unwrap_or_else(|e| panic!("{rel}: {e}"));
        assert!(
            res.energy.amp_supply_energy_j > 0.0,
            "{rel}: supply energy must be positive"
        );
        assert!(
            res.energy.speaker_input_energy_j > 0.0,
            "{rel}: speaker input energy must be positive"
        );
        assert!(
            res.energy.speaker_input_energy_j < res.energy.amp_supply_energy_j,
            "{rel}: speaker energy ({:e} J) must be < amplifier supply draw ({:e} J)",
            res.energy.speaker_input_energy_j,
            res.energy.amp_supply_energy_j
        );
        assert!(
            res.energy.cable_dae_worst_defect_j < 1.0e-10,
            "{rel}: cable/tone Kirchhoff DAE defect too large: {:e}",
            res.energy.cable_dae_worst_defect_j
        );
        assert!(
            res.energy.speaker_phs_worst_defect_j < 1.0e-12,
            "{rel}: speaker pHS defect too large: {:e}",
            res.energy.speaker_phs_worst_defect_j
        );
    }
}

#[test]
fn moving_pickup_toward_bridge_thins_tone_and_tone_knob_rolls_off_treble() {
    let base = ChainDescription::from_path(&desc_path("electric-guitar/single-coil-e2-clean.chain"))
        .expect("parse chain")
        .with_overrides(&ChainOverrides {
            duration_s: Some(0.5),
            disable_room: true,
            ..Default::default()
        })
        .unwrap();

    let neck = render_chain(
        &base
            .with_overrides(&ChainOverrides {
                pickup_station_frac: Some(0.74),
                ..Default::default()
            })
            .unwrap(),
    )
    .expect("neck render");
    let bridge = render_chain(
        &base
            .with_overrides(&ChainOverrides {
                pickup_station_frac: Some(0.91),
                ..Default::default()
            })
            .unwrap(),
    )
    .expect("bridge render");

    assert!(
        bridge.spectral_centroid_hz > neck.spectral_centroid_hz * 1.08,
        "bridge pickup must be brighter/thinner than neck: bridge={:.1} Hz vs neck={:.1} Hz",
        bridge.spectral_centroid_hz,
        neck.spectral_centroid_hz
    );
    let neck_f0_share = neck.partials[0].magnitude_pa
        / neck.partials.iter().map(|p| p.magnitude_pa).sum::<f64>();
    let bridge_f0_share = bridge.partials[0].magnitude_pa
        / bridge.partials.iter().map(|p| p.magnitude_pa).sum::<f64>();
    assert!(
        bridge_f0_share < neck_f0_share,
        "moving pickup toward bridge must thin fundamental share: bridge={bridge_f0_share:.3} vs neck={neck_f0_share:.3}"
    );

    // Turning tone knob down through Kirchhoff DAE shifts the pickup RLC resonance
    // down (~720 Hz with 2.2 H + 22 nF) and cuts treble above 1 kHz; verify both
    // the treble cut on E2 and the broadband centroid darkening on a treble string (E4).
    let bright = render_chain(
        &base
            .with_overrides(&ChainOverrides {
                tone_knob: Some(0.95),
                ..Default::default()
            })
            .unwrap(),
    )
    .expect("bright tone");
    let dark = render_chain(
        &base
            .with_overrides(&ChainOverrides {
                tone_knob: Some(0.05),
                ..Default::default()
            })
            .unwrap(),
    )
    .expect("dark tone");
    let treble_sum = |r: &fs_instruments::chain::ChainRenderResult, min_hz: f64| -> f64 {
        r.partials
            .iter()
            .filter(|p| p.freq_hz >= min_hz)
            .map(|p| p.magnitude_pa)
            .sum()
    };
    assert!(
        treble_sum(&dark, 950.0) < 0.75 * treble_sum(&bright, 950.0),
        "rolling tone down must cut >950 Hz treble on E2: dark={:.4e} vs bright={:.4e}",
        treble_sum(&dark, 950.0),
        treble_sum(&bright, 950.0)
    );
    assert!(
        treble_sum(&dark, 1200.0) < 0.50 * treble_sum(&bright, 1200.0),
        "rolling tone down must cut >1200 Hz treble by >50% on E2: dark={:.4e} vs bright={:.4e}",
        treble_sum(&dark, 1200.0),
        treble_sum(&bright, 1200.0)
    );

    let mut treble_desc = base.clone();
    if let SourceSpec::PrestressedString(ref mut s) = treble_desc.source {
        s.notes[0].freq_hz = 329.6276; // E4: harmonics 3..12 lie squarely in 1..4 kHz
    }
    let bright_e4 = render_chain(
        &treble_desc
            .with_overrides(&ChainOverrides {
                tone_knob: Some(0.95),
                ..Default::default()
            })
            .unwrap(),
    )
    .expect("bright E4");
    let dark_e4 = render_chain(
        &treble_desc
            .with_overrides(&ChainOverrides {
                tone_knob: Some(0.05),
                ..Default::default()
            })
            .unwrap(),
    )
    .expect("dark E4");
    assert!(
        dark_e4.spectral_centroid_hz < bright_e4.spectral_centroid_hz,
        "rolling tone down must darken E4 centroid: dark={:.1} Hz vs bright={:.1} Hz",
        dark_e4.spectral_centroid_hz,
        bright_e4.spectral_centroid_hz
    );
    assert!(
        treble_sum(&dark_e4, 1200.0) < 0.50 * treble_sum(&bright_e4, 1200.0),
        "rolling tone down must cut >1200 Hz treble by >50% on E4: dark={:.4e} vs bright={:.4e}",
        treble_sum(&dark_e4, 1200.0),
        treble_sum(&bright_e4, 1200.0)
    );
}

#[test]
fn cross_composition_examples_combine_parts_freely() {
    // 1. Same Faraday pickup + amp + cabinet on a hammered piano steel string (A2).
    let piano_desc =
        ChainDescription::from_path(&desc_path("cross-composition/pickup-on-piano-a2.chain"))
            .expect("parse piano cross-comp")
            .with_overrides(&ChainOverrides {
                duration_s: Some(0.5),
                ..Default::default()
            })
            .unwrap();
    let piano_res = render_chain(&piano_desc).expect("render pickup-on-piano");
    assert!(peak(&piano_res.anechoic_pa) > 1.0e-5);
    assert!(piano_res.energy.speaker_input_energy_j < piano_res.energy.amp_supply_energy_j);
    assert!(piano_res.pickup_field_evaluations.unwrap() >= 25);

    // 2. Beating cane reed driving a certified Sitka-spruce fs-plate ThinPlate.
    let reed_desc =
        ChainDescription::from_path(&desc_path("cross-composition/reed-drives-plate.chain"))
            .expect("parse reed-drives-plate")
            .with_overrides(&ChainOverrides {
                duration_s: Some(0.4),
                ..Default::default()
            })
            .unwrap();
    let reed_res = render_chain(&reed_desc).expect("render reed-drives-plate");
    assert_eq!(
        reed_res.plate_mode_frequencies_hz.len(),
        6,
        "expected 6 certified fs-plate DKT modes"
    );
    assert_eq!(
        reed_res.energy.reed_port_graph_green,
        Some(true),
        "reed-on-plate port-graph window energy audit must be green"
    );
    let rad_stage = reed_res
        .stages
        .iter()
        .find(|s| s.part == "plate-radiated-exterior")
        .expect("radiated stage");
    assert!(
        rad_stage.peak > 1.0e-3,
        "reed-driven plate must produce substantial exterior sound, got {:e} Pa",
        rad_stage.peak
    );
}

#[test]
fn cli_end_to_end_writes_wav_provenance_receipt_and_replays_bit_identically() {
    let bin = env!("CARGO_BIN_EXE_instrument_chain");
    let out_dir = std::env::temp_dir().join(format!(
        "frankensim-chain-e2e-{}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&out_dir);
    let wav1 = out_dir.join("e2-clean-1.wav");
    let wav2 = out_dir.join("e2-clean-2.wav");

    for wav in [&wav1, &wav2] {
        let status = Command::new(bin)
            .arg(desc_path("electric-guitar/single-coil-e2-clean.chain"))
            .arg(wav)
            .arg("--duration-s")
            .arg("0.4")
            .status()
            .expect("run instrument_chain CLI");
        assert!(status.success(), "instrument_chain CLI failed");
    }

    let b1 = std::fs::read(&wav1).expect("read wav1");
    let b2 = std::fs::read(&wav2).expect("read wav2");
    assert_eq!(b1, b2, "WAV output must be bit-identical across replays");

    let prov: String = std::fs::read_to_string(wav1.with_extension("provenance.json"))
        .expect("read provenance sidecar");
    assert!(prov.contains("\"frankensim-music-render-provenance-v1\""));
    assert!(prov.contains("\"full_scale_pa\""));

    let receipt =
        std::fs::read_to_string(wav1.with_extension("receipt.json")).expect("read receipt");
    assert!(receipt.contains("\"amp_supply_energy_j\""));
    assert!(receipt.contains("\"speaker_input_energy_j\""));
    assert!(receipt.contains("\"partials\""));

    assert!(
        out_dir.join("e2-clean-1-room.wav").is_file(),
        "room audition stereo WAV must be written alongside anechoic WAV"
    );
    assert!(
        wav1.with_extension("grade-candidate.json").is_file(),
        "grade-candidate.json must be written for Command 2 (grade_run.py)"
    );

    // Also test direct library write path for a cross-composition example.
    let desc =
        ChainDescription::from_path(&desc_path("cross-composition/reed-drives-plate.chain"))
            .unwrap()
            .with_overrides(&ChainOverrides {
                duration_s: Some(0.25),
                ..Default::default()
            })
            .unwrap();
    let res = render_chain(&desc).unwrap();
    let written = write_chain_outputs(&desc, &res, &out_dir.join("reed-plate.wav")).unwrap();
    assert!(written.wav_path.is_file());
    assert_eq!(written.clipped_samples, 0);
}
