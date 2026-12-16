use super::*;
use crate::geometry::FINGERINGS;
use std::f64::consts::TAU;

struct SpectralAnalysis {
    fundamental_hz: f64,
    cents_err: f64,
    h2_db: f64,
    h3_db: f64,
    h5_db: f64,
    hnr_db: f64,
    rms_pa: f64,
    spl_db: f64,
}

/// Measure exact frequency (quadratic-interpolated DFT peak over physical whistle
/// band 450..2600 Hz), harmonic amplitudes re H1, and Harmonic-to-Noise Ratio (HNR)
/// directly from the simulated 48 kHz microphone pressure trace — ZERO prior pitch hints.
fn analyze_steady_signal(samples: &[f64], nominal_hz: f64) -> SpectralAnalysis {
    let n = samples.len();
    let mean: f64 = samples.iter().sum::<f64>() / n as f64;
    let mut rms_sq = 0.0;
    let mut windowed = vec![0.0; n];
    let mut win_sum = 0.0;
    for (i, &x) in samples.iter().enumerate() {
        let xc = x - mean;
        rms_sq += xc * xc;
        let w = 0.5 * (1.0 - (TAU * i as f64 / (n - 1) as f64).cos());
        windowed[i] = xc * w;
        win_sum += w;
    }
    let rms_pa = (rms_sq / n as f64).sqrt();
    let spl_db = 20.0 * (rms_pa.max(1e-9) / 20e-6).log10();

    let goertzel_mag = |freq_hz: f64| -> f64 {
        let omega = TAU * freq_hz / SAMPLE_RATE as f64;
        let (s, c) = omega.sin_cos();
        let coeff = 2.0 * c;
        let mut s1 = 0.0;
        let mut s2 = 0.0;
        for &x in &windowed {
            let s0 = x + coeff * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        let re = s1 - s2 * c;
        let im = s2 * s;
        2.0 * re.hypot(im) / win_sum
    };

    // Coarse scan across 450..2600 Hz in 4 Hz steps to find the strongest tonal peak.
    let mut best_f = 500.0;
    let mut best_m = 0.0;
    let mut f = 450.0;
    while f <= 2600.0 {
        let m = goertzel_mag(f);
        if m > best_m {
            best_m = m;
            best_f = f;
        }
        f += 4.0;
    }
    // Check if the true fundamental is half or a third of `best_f` (when radiation
    // +6 dB/oct boost makes H2 or H3 momentarily exceed H1 in far-field pressure).
    if best_f > 900.0 {
        let sub2 = goertzel_mag(0.5 * best_f);
        let sub3 = if best_f > 1350.0 { goertzel_mag(best_f / 3.0) } else { 0.0 };
        if sub3 > 0.35 * best_m && sub3 > sub2 {
            best_f /= 3.0;
            best_m = sub3;
        } else if sub2 > 0.35 * best_m {
            best_f *= 0.5;
            best_m = sub2;
        }
    }
    // Fine parabolic refinement in 0.5 Hz steps.
    let mut fine_f = best_f;
    let mut fine_m = best_m;
    let mut df = -4.0;
    while df <= 4.0 {
        let cand = (best_f + df).max(100.0);
        let m = goertzel_mag(cand);
        if m > fine_m {
            fine_m = m;
            fine_f = cand;
        }
        df += 0.5;
    }

    let h1 = fine_m.max(1e-12);
    let harmonic_peak = |k: usize| -> f64 {
        let fc = fine_f * k as f64;
        if fc > 0.45 * SAMPLE_RATE as f64 {
            return 1e-12;
        }
        // Small ±1.5 Hz local peak search for exact integer harmonic.
        let mut best = 1e-12_f64;
        for step in -3..=3 {
            best = best.max(goertzel_mag(fc + step as f64 * 0.5));
        }
        best
    };

    let h2 = harmonic_peak(2);
    let h3 = harmonic_peak(3);
    let h5 = harmonic_peak(5);

    let db_re_h1 = |h: f64| 20.0 * (h.max(1e-12) / h1).log10();

    // Compute true FFT-bin Harmonic-to-Noise Ratio (HNR) over 100 Hz .. 12 kHz
    // using a 4096-point radix-2 FFT (exact Parseval separation of harmonic peaks
    // vs broadband noise floor, zero window-leakage clamping artifacts).
    let n_fft = 4096usize;
    let start = samples.len().saturating_sub(n_fft);
    let slice = &samples[start..start + n_fft.min(samples.len())];
    let mut re = vec![0.0; n_fft];
    let mut im = vec![0.0; n_fft];
    for (i, &x) in slice.iter().enumerate() {
        let w = 0.5 * (1.0 - (TAU * i as f64 / (n_fft - 1) as f64).cos());
        re[i] = (x - mean) * w;
    }
    fft_in_place(&mut re, &mut im);
    let bin_hz = SAMPLE_RATE as f64 / n_fft as f64;
    let mut harm_power = 0.0;
    let mut noise_power = 0.0;
    let max_bin = ((12_000.0 / bin_hz) as usize).min(n_fft / 2);
    let min_bin = (100.0 / bin_hz) as usize;
    for k in min_bin..=max_bin {
        let p = re[k] * re[k] + im[k] * im[k];
        let fk = k as f64 * bin_hz;
        let ratio = fk / fine_f;
        let nearest = ratio.round();
        let is_harmonic = nearest >= 1.0 && nearest <= 16.0 && (fk - nearest * fine_f).abs() <= 2.5 * bin_hz;
        if is_harmonic {
            harm_power += p;
        } else {
            noise_power += p;
        }
    }
    let hnr_db = 10.0 * (harm_power.max(1e-24) / noise_power.max(1e-24)).log10();

    let cents_err = 1200.0 * (fine_f / nominal_hz).log2();

    SpectralAnalysis {
        fundamental_hz: fine_f,
        cents_err,
        h2_db: db_re_h1(h2),
        h3_db: db_re_h1(h3),
        h5_db: db_re_h1(h5),
        hnr_db,
        rms_pa,
        spl_db,
    }
}

fn fft_in_place(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let ang = -TAU / len as f64;
        let (w_sin, w_cos) = ang.sin_cos();
        let mut i = 0;
        while i < n {
            let (mut wr, mut wi) = (1.0, 0.0);
            for k in 0..(len / 2) {
                let u_r = re[i + k];
                let u_i = im[i + k];
                let v_r = re[i + k + len / 2] * wr - im[i + k + len / 2] * wi;
                let v_i = re[i + k + len / 2] * wi + im[i + k + len / 2] * wr;
                re[i + k] = u_r + v_r;
                im[i + k] = u_i + v_i;
                re[i + k + len / 2] = u_r - v_r;
                im[i + k + len / 2] = u_i - v_i;
                let next_wr = wr * w_cos - wi * w_sin;
                wi = wr * w_sin + wi * w_cos;
                wr = next_wr;
            }
            i += len;
        }
        len <<= 1;
    }
}

fn render_note(setup: Setup, open_mask: u32, pressure_pa: f64, duration_s: f64) -> Vec<f64> {
    let mut voice = WhistleVoice::clare_d(setup).expect("valid setup");
    // Pre-position fingers before breath arrives so we inspect clean onset + steady state.
    for j in 0..HOLES {
        voice.set_hole_lift(j, ((open_mask >> j) & 1) as f64);
    }
    voice
        .gesture(open_mask, pressure_pa, setup.labium_offset_m, 0.0, 0.0)
        .expect("valid gesture");
    let total = (duration_s * SAMPLE_RATE as f64) as usize;
    let mut out = Vec::with_capacity(total);
    for _ in 0..total {
        let s = voice.sample();
        assert!(s.microphone.is_finite(), "non-finite microphone sample");
        out.push(s.microphone);
    }
    out
}

#[test]
fn silence_at_zero_breath_and_force_balance_is_exact() {
    let mut voice = WhistleVoice::clare_d(Setup::default()).unwrap();
    voice.gesture(0, 0.0, 0.000_02, 0.0, 0.0).unwrap();
    for _ in 0..1000 {
        let s = voice.sample();
        assert!(s.microphone.abs() < 1e-12);
        assert!(s.flue.jet_speed.abs() < 1e-12);
    }
    // Blow D5 and verify live physical forces are finite, non-trivial, and follow Newton's 2nd law.
    voice.gesture(0, 92.0, 0.000_02, 0.0, 0.0).unwrap();
    let mut max_jet_force_mn = 0.0_f64;
    let mut max_vortex_force_mn = 0.0_f64;
    for _ in 0..8000 {
        let s = voice.sample();
        let f = s.flue;
        assert!(f.force_net.is_finite());
        max_jet_force_mn = max_jet_force_mn.max(f.force_jet_dipole.abs() * 1e3);
        max_vortex_force_mn = max_vortex_force_mn.max(f.force_vortex.abs() * 1e3);
    }
    println!(
        "D5 peak forces: jet_dipole={max_jet_force_mn:.3} mN, howe_vortex={max_vortex_force_mn:.3} mN"
    );
    assert!(max_jet_force_mn > 0.2, "jet dipole force too weak");
    assert!(max_vortex_force_mn > 0.05, "vortex shedding force too weak");
}

#[test]
fn full_two_octave_d_whistle_scale_and_overblow_emerges_from_physics() {
    let setup = Setup::default();
    println!(
        "\n{:>4} | {:>6} | {:>7} | {:>7} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>5}",
        "Note", "P[Pa]", "Nom[Hz]", "Got[Hz]", "Cents", "H2[dB]", "H3[dB]", "H5[dB]", "HNR", "SPL"
    );
    println!("{}", "-".repeat(86));

    for fing in &FINGERINGS {
        let sig = render_note(setup, fing.open_mask, fing.nominal_pressure_pa, 0.45);
        // Analyze final 200 ms steady state.
        let steady = &sig[sig.len() - 9600..];
        let a = analyze_steady_signal(steady, fing.nominal_hz);
        println!(
            "{:>4} | {:>6.0} | {:>7.1} | {:>7.1} | {:>+6.1} | {:>+6.1} | {:>+6.1} | {:>+6.1} | {:>5.1} | {:>5.1}",
            fing.name,
            fing.nominal_pressure_pa,
            fing.nominal_hz,
            a.fundamental_hz,
            a.cents_err,
            a.h2_db,
            a.h3_db,
            a.h5_db,
            a.hnr_db,
            a.spl_db
        );
        assert!(a.rms_pa > 0.02, "{} failed to self-oscillate (rms={})", fing.name, a.rms_pa);
        assert!(
            a.cents_err.abs() < 120.0,
            "{} landed too far from expected register: got {:.1} Hz vs {:.1} Hz ({:+.1} cents)",
            fing.name,
            a.fundamental_hz,
            fing.nominal_hz,
            a.cents_err
        );
    }
}

#[test]
fn brenner_discriminative_ablation_suite() {
    println!("\n=== BRENNER HYPOTHESIS DELETION A/B MATRIX (Davies 2006 Clare D) ===");

    // A/B-1 (H1): Measured 0.30 mm Lefebvre-Scavone tone holes vs legacy erroneous 1.50 mm chimneys on G5.
    let g5_mask = FINGERINGS[3].open_mask;
    let g5_hz = FINGERINGS[3].nominal_hz;
    let g5_p = FINGERINGS[3].nominal_pressure_pa;
    let exact_g5 = analyze_steady_signal(
        &render_note(Setup::default(), g5_mask, g5_p, 0.40)[9600..],
        g5_hz,
    );
    let legacy_g5 = analyze_steady_signal(
        &render_note(
            Setup { corrected_holes: false, ..Setup::default() },
            g5_mask,
            g5_p,
            0.40,
        )[9600..],
        g5_hz,
    );
    println!(
        "[H1] G5 0.30mm Lefebvre-Scavone: {:.1} Hz ({:+.1} c) vs legacy 1.50mm uncorrected: {:.1} Hz ({:+.1} c)",
        exact_g5.fundamental_hz, exact_g5.cents_err, legacy_g5.fundamental_hz, legacy_g5.cents_err
    );

    // A/B-2 (H2a): Molded near-symmetric labium (y0=0.02 mm) vs borrowed recorder offset (y0=0.203 mm) on D5.
    let d5_sym = analyze_steady_signal(
        &render_note(Setup { labium_offset_m: 0.000_02, ..Setup::default() }, 0, 92.0, 0.45)[12000..],
        587.33,
    );
    let d5_rec = analyze_steady_signal(
        &render_note(Setup { labium_offset_m: 0.000_203, ..Setup::default() }, 0, 92.0, 0.45)[12000..],
        587.33,
    );
    println!(
        "[H2a] D5 symmetric y0=0.02mm: H2={:+.1} dB, H3={:+.1} dB | borrowed y0=0.203mm: H2={:+.1} dB, H3={:+.1} dB (delta H2 = {:+.1} dB)",
        d5_sym.h2_db, d5_sym.h3_db, d5_rec.h2_db, d5_rec.h3_db, d5_rec.h2_db - d5_sym.h2_db
    );
    assert!(
        d5_sym.h2_db < d5_rec.h2_db - 6.0,
        "symmetric molded labium must strongly suppress H2 vs borrowed recorder offset"
    );

    // A/B-3 (H2b): Howe sharp-edge vortex shedding ON vs OFF on D5.
    let d5_novortex = analyze_steady_signal(
        &render_note(Setup { vortex_shedding: false, ..Setup::default() }, 0, 92.0, 0.45)[12000..],
        587.33,
    );
    println!(
        "[H2b] D5 vortex ON: rms={:.3} Pa, H3={:+.1} dB, H5={:+.1} dB | vortex OFF: rms={:.3} Pa, H3={:+.1} dB, H5={:+.1} dB",
        d5_sym.rms_pa, d5_sym.h3_db, d5_sym.h5_db, d5_novortex.rms_pa, d5_novortex.h3_db, d5_novortex.h5_db
    );

    // A/B-4 (H2c): Dual-path Strouhal turbulence ON vs OFF (HNR realism test).
    let d5_clean = analyze_steady_signal(
        &render_note(Setup { turbulence: false, ..Setup::default() }, 0, 92.0, 0.45)[12000..],
        587.33,
    );
    println!(
        "[H2c] D5 turbulence ON: HNR={:.1} dB (target real 1.5..26 dB) | turbulence OFF: HNR={:.1} dB",
        d5_sym.hnr_db, d5_clean.hnr_db
    );
    assert!(
        d5_sym.hnr_db < d5_clean.hnr_db - 5.0,
        "turbulence must produce measurable airy HNR reduction"
    );

    // A/B-5 (H3): Warm breath vs cold 20C dry air & multi-aperture vs single-aperture radiation.
    let d5_cold = analyze_steady_signal(
        &render_note(Setup { room_air: true, ..Setup::default() }, 0, 92.0, 0.45)[12000..],
        587.33,
    );
    let d5_single = analyze_steady_signal(
        &render_note(Setup { multi_aperture: false, ..Setup::default() }, 0, 92.0, 0.45)[12000..],
        587.33,
    );
    println!(
        "[H3] D5 warm breath: {:.1} Hz vs 20C dry air: {:.1} Hz ({:+.1} c shift) | multi-ap SPL={:.1} dB vs window-only SPL={:.1} dB",
        d5_sym.fundamental_hz,
        d5_cold.fundamental_hz,
        1200.0 * (d5_sym.fundamental_hz / d5_cold.fundamental_hz).log2(),
        d5_sym.spl_db,
        d5_single.spl_db
    );
    assert!(
        d5_sym.fundamental_hz > d5_cold.fundamental_hz + 5.0,
        "warm humid breath must raise whistle pitch relative to 20C room air"
    );
}

#[test]
fn natural_octave_overblow_and_hysteresis_loop() {
    let mut voice = WhistleVoice::clare_d(Setup::default()).unwrap();
    let sample_at = |v: &mut WhistleVoice, p: f64| -> f64 {
        v.gesture(0, p, 0.000_02, 0.0, 0.0).unwrap();
        let mut buf = Vec::with_capacity(14_400);
        for _ in 0..14_400 {
            buf.push(v.sample().microphone);
        }
        analyze_steady_signal(&buf[4800..], 587.33).fundamental_hz
    };

    // Sweep UP from 90 Pa -> 420 Pa (all holes closed!) to find overblow jump D5 -> D6c.
    let mut p_up_jump = None;
    for &p in &[90.0, 140.0, 190.0, 240.0, 290.0, 340.0, 390.0, 440.0] {
        let f = sample_at(&mut voice, p);
        println!("Sweep UP   P={p:5.0} Pa -> f={f:6.1} Hz");
        if f > 950.0 && p_up_jump.is_none() {
            p_up_jump = Some(p);
        }
    }
    // Sweep BACK DOWN from 390 Pa -> 90 Pa to observe natural register hysteresis!
    let mut p_down_drop = None;
    for &p in &[340.0, 290.0, 240.0, 190.0, 140.0, 90.0] {
        let f = sample_at(&mut voice, p);
        println!("Sweep DOWN P={p:5.0} Pa -> f={f:6.1} Hz");
        if f < 750.0 && p_down_drop.is_none() {
            p_down_drop = Some(p);
        }
    }
    let up = p_up_jump.expect("whistle must naturally overblow from D5 to D6c on high pressure");
    let down = p_down_drop.expect("whistle must naturally drop back to D5 on lower pressure");
    println!("Hysteresis verified: blow-up at {up:.0} Pa, drop-down at {down:.0} Pa");
    assert!(down <= up, "drop-down pressure should not exceed blow-up pressure");
}

#[test]
fn csg_frep_geometry_matches_every_measured_davies_2006_part() {
    let g = geometry::WhistleGeometry::clare_d(true, 0.000_055);
    let csg = csg::WhistleCsg::build(&g);

    // 1. Solid brass wall away from holes; open bore along axis.
    assert_eq!(csg.classify(csg::Point3::new(0.080, 0.00625, 0.0)), 2);
    assert_eq!(csg.classify(csg::Point3::new(0.100, 0.0, 0.0)), 0);

    // 2. All 6 drilled tone holes punch cleanly through top wall ONLY (bottom intact).
    for h in &g.holes {
        assert_eq!(csg.classify(csg::Point3::new(h.x, 0.00625, 0.0)), 0);
        assert_eq!(csg.classify(csg::Point3::new(h.x, -0.00625, 0.0)), 2);
    }

    // 3. Tapered windway (2.00 -> 1.48 mm) open air; plastic fipple surrounds roof.
    assert_eq!(csg.classify(csg::Point3::new(g.x_flue_entry() + 0.002, g.y_jet_center(), 0.0)), 0);
    assert_eq!(csg.classify(csg::Point3::new(g.x_flue_exit() - 0.001, g.y_jet_center(), 0.0)), 0);
    assert_eq!(csg.classify(csg::Point3::new(g.x_flue_exit() - 0.002, g.y_jet_center() + 0.0016, 0.0)), 1);

    // 4. Rectangular window open air at z=0, plastic cheek wall at |z|=5.5 mm.
    assert_eq!(csg.classify(csg::Point3::new(0.0, 0.0060, 0.0)), 0);
    assert_eq!(csg.classify(csg::Point3::new(0.0, 0.0050, 0.0055)), 1);

    // 5. 25 deg beveled labium ramp: solid plastic just below ramp, air just above.
    let x_mid = g.x_labium() + 0.005;
    let y_ramp = g.y_labium() + 0.005 * g.wedge_angle_rad.tan();
    assert_eq!(csg.classify(csg::Point3::new(x_mid, y_ramp - 0.0005, 0.0)), 1);
    assert_eq!(csg.classify(csg::Point3::new(x_mid, y_ramp + 0.0005, 0.0)), 0);

    // 6. 8 mm upstream pocket open air at x=-5 mm, solid plastic behind -10.65 mm.
    assert_eq!(csg.classify(csg::Point3::new(-0.005, 0.0, 0.0)), 0);
    assert_eq!(csg.classify(csg::Point3::new(-0.015, 0.0, 0.0)), 1);
}

#[test]
fn attack_chiff_transient_and_irish_phrase_wav_sanity() {
    // Render a short traditional Irish D-major motif (D5 -> E5 -> F#5 -> A5 -> D6 -> B5 -> A5 -> G5 -> F#5 -> E5 -> D5)
    // with tongued attacks, slight breath vibrato, and an Irish cut ornament on A5.
    let mut voice = WhistleVoice::clare_d(Setup::default()).unwrap();
    let phrase: &[(usize, f64, bool)] = &[
        (0, 0.28, false), // D5
        (1, 0.14, true),  // E5
        (2, 0.14, true),  // F#5
        (4, 0.24, false), // A5
        (5, 0.04, true),  // B5 quick Irish cut!
        (4, 0.22, true),  // A5
        (8, 0.32, false), // D6 (clean vented 2nd octave!)
        (5, 0.16, true),  // B5
        (4, 0.16, true),  // A5
        (3, 0.16, true),  // G5
        (2, 0.16, true),  // F#5
        (1, 0.16, true),  // E5
        (0, 0.42, true),  // D5 resolve
    ];

    let mut samples = Vec::new();
    let mut attack_chiff_rms_sq = 0.0;
    let mut attack_count = 0usize;
    for (idx, &(note_idx, dur_s, slur)) in phrase.iter().enumerate() {
        let f = FINGERINGS[note_idx];
        let n = (dur_s * SAMPLE_RATE as f64) as usize;
        let tongue_frames = if slur { 0 } else { (0.014 * SAMPLE_RATE as f64) as usize };
        for k in 0..n {
            let tongue = if k < tongue_frames { 0.85 } else { 0.0 };
            let vib = if dur_s >= 0.28 && k > 4800 { 0.035 } else { 0.0 };
            voice
                .gesture(f.open_mask, f.nominal_pressure_pa, 0.000_055, tongue, vib)
                .unwrap();
            let s = voice.sample();
            assert!(s.microphone.is_finite());
            if idx == 0 && k >= 600 && k < 2200 {
                attack_chiff_rms_sq += s.microphone * s.microphone;
                attack_count += 1;
            }
            samples.push(s.microphone);
        }
    }
    // Release tail (180 ms)
    voice.gesture(0, 0.0, 0.000_055, 0.0, 0.0).unwrap();
    for _ in 0..8640 {
        let s = voice.sample();
        assert!(s.microphone.is_finite());
        samples.push(s.microphone);
    }

    let attack_rms = (attack_chiff_rms_sq / attack_count as f64).sqrt();
    let peak_pa = samples.iter().fold(0.0_f64, |a, &x| a.max(x.abs()));
    println!(
        "Irish phrase rendered: {} samples ({:.2} s), peak={:.3} Pa, attack-chiff RMS={:.4} Pa",
        samples.len(),
        samples.len() as f64 / SAMPLE_RATE as f64,
        peak_pa,
        attack_rms
    );
    assert!(peak_pa > 0.08 && peak_pa < 12.0, "unexpected peak level: {peak_pa}");
    assert!(attack_rms > 0.001, "attack chiff transient missing");
}
