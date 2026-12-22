//! Verification and end-to-end test suite for profile-driven struck church bells
//! (`fs_instruments::bell_strike`, bead `frankensim-rc-1109-root-3gc12.29.58`).
//!
//! Covers all required gates:
//! 1. Shallow spherical shell analytical frequencies (Reissner 1946 / Soedel 2004).
//! 2. Mesh refinement convergence order on the shallow spherical shell.
//! 3. Exact 2x geometric scaling law (scaling bell by 2 halves every partial).
//! 4. Rim thickness sensitivity (thickening/thinning soundbow moves the tierce & audio peak).
//! 5. Published Taylor D5 (1983) five principal partials against Perrin et al. (1983)
//!    measurements in cents BEFORE any adjustment, plus 3-D Burton-Miller BEM radiation,
//!    van Houten (1997) bronze damping, and Hertz clapper strike energy conservation.
//! 6. End-to-end one-command CLI execution (`bell_strike`) producing partials table + WAV
//!    with bit-exact deterministic replay (files only; no audio playback).

use std::f64::consts::TAU;
use std::path::PathBuf;
use std::process::Command;

use fs_instruments::bell_strike::{
    BellCard, ClassifiedPartial, RadiationMethod, format_partials_tsv, radiate_bell_modes,
    reissner_soedel_shallow_spherical_hz, shallow_spherical_panel_s2_frequencies, solve_bell_modes,
    strike_bell,
};
use fs_math::det;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf()
}

fn taylor_card_path() -> PathBuf {
    repo_root().join("data/instruments/descriptions/bell/taylor-d5-1983.bell")
}

fn find_partial<'a>(partials: &'a [ClassifiedPartial], label: &str) -> &'a ClassifiedPartial {
    partials
        .iter()
        .find(|p| p.label == label)
        .unwrap_or_else(|| {
            let names: Vec<_> = partials.iter().map(|p| p.label.as_str()).collect();
            panic!("missing partial `{label}` in classified partials: {names:?}");
        })
}

fn dft_magnitude_at_hz(samples: &[f64], rate_hz: f64, freq_hz: f64) -> f64 {
    let omega = TAU * freq_hz / rate_hz;
    let (mut re, mut im) = (0.0_f64, 0.0_f64);
    for (k, &x) in samples.iter().enumerate() {
        let ang = omega * (k as f64);
        re += x * det::cos(ang);
        im -= x * det::sin(ang);
    }
    det::sqrt(re * re + im * im) / (samples.len() as f64)
}

#[test]
fn shallow_spherical_shell_matches_reissner_soedel_analytic_frequencies() {
    // Shallow spherical square panel with S2 simply-supported diaphragm edges:
    // a = b = 0.40 m, h = 0.004 m, R = 4.0 m (rise H = a^2/(8R) = 5 mm << a, h/a = 0.01).
    let a = 0.40;
    let b = 0.40;
    let r = 4.0;
    let h = 0.004;
    let e = 103.0e9;
    let nu = 0.30;
    let rho = 8850.0;

    // Exact Reissner (1946) / Soedel (2004) frequencies for (1,1), (1,2)/(2,1), (2,2):
    let f11_exact = reissner_soedel_shallow_spherical_hz(a, b, r, h, e, nu, rho, 1, 1);
    let f12_exact = reissner_soedel_shallow_spherical_hz(a, b, r, h, e, nu, rho, 1, 2);
    let f22_exact = reissner_soedel_shallow_spherical_hz(a, b, r, h, e, nu, rho, 2, 2);
    // Flat plate limit (R = 1e6 m) for comparison — curvature adds strong membrane stiffening!
    let f11_flat = reissner_soedel_shallow_spherical_hz(a, b, 1.0e6, h, e, nu, rho, 1, 1);
    assert!(
        f11_exact > f11_flat * 1.5,
        "test must exercise genuine spherical curvature stiffening: curved={f11_exact:.2} Hz vs flat={f11_flat:.2} Hz"
    );

    let computed =
        shallow_spherical_panel_s2_frequencies(a, b, r, h, e, nu, rho, 20, 20, (50.0, 1200.0))
            .expect("shallow spherical panel eigensolve");
    assert!(
        computed.len() >= 4,
        "expected >= 4 bending modes, got {:?}",
        computed
    );

    let err_11 = (computed[0] - f11_exact).abs() / f11_exact;
    let err_12a = (computed[1] - f12_exact).abs() / f12_exact;
    let err_12b = (computed[2] - f12_exact).abs() / f12_exact;
    let err_22 = (computed[3] - f22_exact).abs() / f22_exact;

    println!(
        "SHALLOW_SPHERICAL_ORACLE flat_f11={f11_flat:.2}Hz exact=({f11_exact:.2}, {f12_exact:.2}, {f22_exact:.2})Hz \
         fem=({:.2}, {:.2}, {:.2}, {:.2})Hz rel_err=({:.4}%, {:.4}%, {:.4}%, {:.4}%)",
        computed[0],
        computed[1],
        computed[2],
        computed[3],
        100.0 * err_11,
        100.0 * err_12a,
        100.0 * err_12b,
        100.0 * err_22
    );

    assert!(
        err_11 < 0.015,
        "mode (1,1) relative error {:.4}% exceeds 1.5%: fem={:.2} vs exact={f11_exact:.2}",
        100.0 * err_11,
        computed[0]
    );
    assert!(
        err_12a < 0.025 && err_12b < 0.025,
        "modes (1,2)/(2,1) relative error {:.4}%/{:.4}% exceeds 2.5%",
        100.0 * err_12a,
        100.0 * err_12b
    );
    assert!(
        err_22 < 0.035,
        "mode (2,2) relative error {:.4}% exceeds 3.5%",
        100.0 * err_22
    );
}

#[test]
fn shallow_spherical_shell_mesh_refinement_converges_at_expected_order() {
    let a = 0.40;
    let b = 0.40;
    let r = 4.0;
    let h = 0.004;
    let e = 103.0e9;
    let nu = 0.30;
    let rho = 8850.0;
    let f11_exact = reissner_soedel_shallow_spherical_hz(a, b, r, h, e, nu, rho, 1, 1);

    // Three nested refinements: n = 6, 12, 24 (exact 2x mesh-size halving h, h/2, h/4).
    let f6 = shallow_spherical_panel_s2_frequencies(a, b, r, h, e, nu, rho, 6, 6, (50.0, 500.0))
        .expect("n=6 solve")[0];
    let f12 = shallow_spherical_panel_s2_frequencies(a, b, r, h, e, nu, rho, 12, 12, (50.0, 500.0))
        .expect("n=12 solve")[0];
    let f24 = shallow_spherical_panel_s2_frequencies(a, b, r, h, e, nu, rho, 24, 24, (50.0, 500.0))
        .expect("n=24 solve")[0];

    let e6 = (f6 - f11_exact).abs();
    let e12 = (f12 - f11_exact).abs();
    let e24 = (f24 - f11_exact).abs();
    let step_1 = (f6 - f12).abs();
    let step_2 = (f12 - f24).abs();
    let richardson_order = det::ln(step_1 / step_2) / core::f64::consts::LN_2;

    println!(
        "SHALLOW_SPHERICAL_CONVERGENCE exact={f11_exact:.4}Hz n6={f6:.4}(err={e6:.4}) \
         n12={f12:.4}(err={e12:.4}) n24={f24:.4}(err={e24:.4}) order={richardson_order:.3}"
    );

    assert!(
        e12 < e6 && e24 < e12,
        "mesh refinement must decrease error monotonically: e6={e6:.4}, e12={e12:.4}, e24={e24:.4}"
    );
    assert!(
        richardson_order > 1.5,
        "observed Richardson convergence order {richardson_order:.3} below expected ~O(h^2) (>1.5)"
    );
    assert!(
        e24 / f11_exact < 0.005,
        "finest n=24 relative error {:.4}% exceeds 0.5%",
        100.0 * e24 / f11_exact
    );
}

#[test]
fn scaling_bell_by_two_halves_every_partial() {
    let mut base = BellCard::load(&taylor_card_path(), &repo_root()).expect("load taylor card");
    // Use 24 azimuths for a fast, exact geometric scaling check.
    base.azimuths = 24;
    let doubled = base.scaled(2.0).expect("2x scaled bell");

    let s1 = solve_bell_modes(&base).expect("base bell modes");
    let s2 = solve_bell_modes(&doubled).expect("2x bell modes");

    assert!(
        (s2.shell.mass_kg / s1.shell.mass_kg - 8.0).abs() < 1.0e-9,
        "2x scaled bell mass must increase by 2^3 = 8x: {} vs {}",
        s2.shell.mass_kg,
        s1.shell.mass_kg
    );

    for label in ["hum", "prime", "tierce", "quint", "nominal"] {
        let p1 = find_partial(&s1.partials, label);
        let p2 = find_partial(&s2.partials, label);
        let ratio = p2.freq_hz / p1.freq_hz;
        println!(
            "BELL_SCALE_2X partial={label} f_1x={:.4}Hz f_2x={:.4}Hz ratio={ratio:.9}",
            p1.freq_hz, p2.freq_hz
        );
        assert!(
            (ratio - 0.5).abs() < 1.0e-6,
            "partial `{label}` failed 1/L scaling law: f(2L)/f(L) = {ratio:.9} (expected 0.5)"
        );
    }
}

#[test]
fn changing_rim_thickness_moves_tierce_and_changes_audio_spectrum() {
    let mut base = BellCard::load(&taylor_card_path(), &repo_root()).expect("load taylor card");
    base.azimuths = 24;
    base.duration_s = 0.35; // fast 350 ms window (~2.9 Hz DFT bin width)

    let thin = base.with_rim_thickness_scale(0.85).expect("thin rim");
    let thick = base.with_rim_thickness_scale(1.15).expect("thick rim");

    let s_thin = solve_bell_modes(&thin).expect("thin rim modes");
    let s_base = solve_bell_modes(&base).expect("base modes");
    let s_thick = solve_bell_modes(&thick).expect("thick rim modes");

    let t_thin = find_partial(&s_thin.partials, "tierce").freq_hz;
    let t_base = find_partial(&s_base.partials, "tierce").freq_hz;
    let t_thick = find_partial(&s_thick.partials, "tierce").freq_hz;

    let shift_down_cents = 1200.0 * det::ln(t_thin / t_base) / core::f64::consts::LN_2;
    let shift_up_cents = 1200.0 * det::ln(t_thick / t_base) / core::f64::consts::LN_2;
    println!(
        "BELL_RIM_TIERCE_SHIFT thin={t_thin:.2}Hz ({shift_down_cents:+.1}c) base={t_base:.2}Hz thick={t_thick:.2}Hz ({shift_up_cents:+.1}c)"
    );
    assert!(
        shift_down_cents < -40.0 && shift_up_cents > 40.0,
        "rim thickness +/-15% must shift tierce by >40 cents: down={shift_down_cents:+.1}c, up={shift_up_cents:+.1}c"
    );

    // Strike both base and thick-rim bells and confirm the tierce spectral peak in the synthesized
    // acoustic pressure WAV actually moves to the shifted tierce frequency.
    let rad_base = radiate_bell_modes(&base, &s_base).expect("base radiation");
    let rad_thick = radiate_bell_modes(&thick, &s_thick).expect("thick radiation");
    let st_base = strike_bell(&base, &s_base, &rad_base).expect("strike base");
    let st_thick = strike_bell(&thick, &s_thick, &rad_thick).expect("strike thick");

    let rate = f64::from(base.sample_rate_hz);
    let amp_base_at_base = dft_magnitude_at_hz(&st_base.samples_pa, rate, t_base);
    let amp_base_at_thick = dft_magnitude_at_hz(&st_base.samples_pa, rate, t_thick);
    let amp_thick_at_thick = dft_magnitude_at_hz(&st_thick.samples_pa, rate, t_thick);
    let amp_thick_at_base = dft_magnitude_at_hz(&st_thick.samples_pa, rate, t_base);

    assert!(
        amp_base_at_base > 3.0 * amp_base_at_thick && amp_thick_at_thick > 3.0 * amp_thick_at_base,
        "struck audio spectrum must track the moved tierce: base=({amp_base_at_base:.3e} vs {amp_base_at_thick:.3e}), thick=({amp_thick_at_thick:.3e} vs {amp_thick_at_base:.3e})"
    );
}

#[test]
fn taylor_d5_five_partials_against_perrin_1983_measurement_radiation_and_strike() {
    let mut card = BellCard::load(&taylor_card_path(), &repo_root()).expect("load taylor card");
    card.duration_s = 1.0;

    let structure = solve_bell_modes(&card).expect("solve Taylor D5 modes");
    let radiation = radiate_bell_modes(&card, &structure).expect("radiate Taylor D5 modes");
    let stroke = strike_bell(&card, &structure, &radiation).expect("strike Taylor D5");

    let table = format_partials_tsv(&structure, Some(&radiation));
    println!(
        "=== TAYLOR D5 (1983) UNADJUSTED COMPUTED PARTIALS (mass={:.1} kg vs published 214 kg, bem_panels={}, bem_vol={:.5} m^3) ===\n{table}",
        structure.shell.mass_kg, radiation.bem_panels, radiation.enclosed_volume_m3
    );

    // 1. Shell mass and closed BEM solid volume consistency.
    let expected_vol = structure.shell.mass_kg / card.bronze_density_kg_m3;
    let vol_rel_err = (radiation.enclosed_volume_m3 - expected_vol).abs() / expected_vol;
    assert!(
        vol_rel_err < 0.15,
        "closed BEM solid volume {:.6} m^3 diverges from shell mass/rho {:.6} m^3 ({:.1}%)",
        radiation.enclosed_volume_m3,
        expected_vol,
        100.0 * vol_rel_err
    );
    assert!(
        (structure.shell.mass_kg - 214.0).abs() / 214.0 < 0.12,
        "reconstructed Taylor D5 bronze mass {:.1} kg outside 12% of published 214 kg",
        structure.shell.mass_kg
    );

    // 2. All five canonical Simpson partials identified purely by (m, n) mode shape,
    //    in ascending musical order, with honest cents miss reported against Perrin et al. (1983).
    let hum = find_partial(&structure.partials, "hum");
    let prime = find_partial(&structure.partials, "prime");
    let tierce = find_partial(&structure.partials, "tierce");
    let quint = find_partial(&structure.partials, "quint");
    let nominal = find_partial(&structure.partials, "nominal");

    assert!(
        hum.freq_hz < prime.freq_hz
            && prime.freq_hz < tierce.freq_hz
            && tierce.freq_hz < quint.freq_hz
            && quint.freq_hz < nominal.freq_hz,
        "five Simpson partials must ascend in frequency: hum={:.1} prime={:.1} tierce={:.1} quint={:.1} nominal={:.1}",
        hum.freq_hz,
        prime.freq_hz,
        tierce.freq_hz,
        quint.freq_hz,
        nominal.freq_hz
    );

    assert_eq!(
        radiation.modes[hum.mode_indices[0]].method,
        RadiationMethod::BurtonMillerBem,
        "hum partial must be resolved by 3-D Burton-Miller BEM"
    );

    for p in [hum, prime, tierce, quint, nominal] {
        assert!(
            p.reference_hz.is_some() && p.error_cents.is_some(),
            "partial `{}` missing Perrin 1983 reference",
            p.label
        );
        // Degenerate azimuthal doublet partners on an axisymmetric bell must sit within 10 cents.
        assert!(
            p.doublet_split_cents < 10.0,
            "partial `{}` doublet split {:.2} cents too large",
            p.label,
            p.doublet_split_cents
        );
        let mr = &radiation.modes[p.mode_indices[0]];
        assert!(
            mr.radiated_power_w > 0.0 && mr.t60_s > 0.0 && mr.t60_s.is_finite(),
            "partial `{}` invalid radiation: method={:?}, W={:e}, T60={:e}",
            p.label,
            mr.method,
            mr.radiated_power_w,
            mr.t60_s
        );
    }

    // Emergent acoustic physics: higher-frequency nominal (m=4) decays faster than low hum (m=2).
    let hum_t60 = radiation.modes[hum.mode_indices[0]].t60_s;
    let nom_t60 = radiation.modes[nominal.mode_indices[0]].t60_s;
    assert!(
        hum_t60 > nom_t60,
        "hum must sustain longer than nominal from first-principles radiation + bronze loss: hum_t60={hum_t60:.2}s vs nom_t60={nom_t60:.2}s"
    );

    // 3. Hertz clapper strike physics & energy ledger closure.
    assert!(
        stroke.peak_force_n > 1_000.0 && stroke.contact_time_s > 0.0 && stroke.contact_time_s < 0.02,
        "unphysical clapper impact: peak_force={:.1} N, contact_time={:.5} s",
        stroke.peak_force_n,
        stroke.contact_time_s
    );
    assert!(
        stroke.peak_pa > 1.0e-3 && stroke.rms_pa > 1.0e-4,
        "bell strike produced near-silent pressure: peak={:e} Pa, rms={:e} Pa",
        stroke.peak_pa,
        stroke.rms_pa
    );
    assert!(
        stroke.modal_energy_residual_j.abs() <= 1.0e-8 * stroke.modal_work_j.max(1.0),
        "modal energy ledger residual {:e} J too large vs work {:e} J",
        stroke.modal_energy_residual_j,
        stroke.modal_work_j
    );
}

#[test]
fn end_to_end_bell_strike_cli_profile_to_partials_and_wav_deterministic() {
    let bin = env!("CARGO_BIN_EXE_bell_strike");
    let card = taylor_card_path();
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let out1 = std::env::temp_dir().join(format!("fs_bell_strike_e2e_1_{stamp}"));
    let out2 = std::env::temp_dir().join(format!("fs_bell_strike_e2e_2_{stamp}"));

    for out in [&out1, &out2] {
        let output = Command::new(bin)
            .current_dir(repo_root())
            .arg(&card)
            .arg("--azimuths")
            .arg("24")
            .arg(out)
            .output()
            .expect("spawn bell_strike binary");
        assert!(
            output.status.success(),
            "bell_strike failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        for key in ["mode\tm", "hum\t2", "prime\t2", "tierce\t3", "quint\t3", "nominal\t4"] {
            assert!(
                stdout.contains(key),
                "CLI stdout missing `{key}`:\n{stdout}"
            );
        }
        for name in [
            "taylor-d5-1983-partials.tsv",
            "taylor-d5-1983-receipt.json",
            "taylor-d5-1983.wav",
            "taylor-d5-1983-f32.wav",
            "taylor-d5-1983-force.tsv",
        ] {
            let p = out.join(name);
            let meta = std::fs::metadata(&p)
                .unwrap_or_else(|e| panic!("missing output {}: {e}", p.display()));
            assert!(meta.len() > 44, "output {} too small ({} B)", p.display(), meta.len());
        }
    }

    let wav1 = std::fs::read(out1.join("taylor-d5-1983.wav")).expect("read wav1");
    let wav2 = std::fs::read(out2.join("taylor-d5-1983.wav")).expect("read wav2");
    assert_eq!(&wav1[0..4], b"RIFF", "invalid WAV header");
    assert_eq!(&wav1[8..12], b"WAVE", "invalid WAVE tag");
    assert_eq!(wav1, wav2, "bell_strike WAV output must replay bit-for-bit deterministically");
}
