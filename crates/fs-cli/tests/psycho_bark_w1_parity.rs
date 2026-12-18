//! Layer-L6 cross-verification of `fs-psycho` (L3) exact `O(B)` 1D Bark
//! Wasserstein-1 against `fs-uq::tail_risk::wasserstein_1d_exact` (L4).
//!
//! Enforces the strict layer boundary (`L3` `fs-psycho` never imports `L4`
//! `fs-uq`; parity is proven here at `L6` `fs-cli`).

use fs_psycho::bark_wasserstein::{
    BARK_24_CENTERS, N_BARK_BANDS, bark24_wasserstein_1d, compare_bark_perceptual,
    compare_modal_physics, pcm_to_bark24_power, specific_loudness_wasserstein_1d,
};
use fs_psycho::{N_BARK_STEPS, N_THIRD_OCTAVE_BANDS, SoundField, loudness_stationary};
use fs_uq::tail_risk::wasserstein_1d_exact;

fn normalize(xs: &[f64]) -> Vec<f64> {
    let s: f64 = xs.iter().sum();
    xs.iter().map(|&v| v / s).collect()
}

#[test]
fn bark24_o_b_matches_fs_uq_wasserstein_1d_exact_to_machine_precision() {
    let cases: [([f64; N_BARK_BANDS], [f64; N_BARK_BANDS]); 3] = [
        // 1. Dirac impulse shift across 11 critical bands.
        (
            core::array::from_fn(|i| if i == 3 { 5.0 } else { 0.0 }),
            core::array::from_fn(|i| if i == 14 { 2.0 } else { 0.0 }),
        ),
        // 2. Smooth 1/f vs 1/f^2 spectral envelopes.
        (
            core::array::from_fn(|i| 1.0 / (1.0 + i as f64)),
            core::array::from_fn(|i| 1.0 / (1.0 + i as f64).powi(2)),
        ),
        // 3. Bimodal formant shift with zeros in between.
        (
            core::array::from_fn(|i| match i {
                2 => 4.0,
                3 => 7.0,
                11 => 3.5,
                12 => 2.5,
                _ => 0.0,
            }),
            core::array::from_fn(|i| match i {
                5 => 3.0,
                6 => 6.0,
                16 => 5.0,
                17 => 1.0,
                _ => 0.0,
            }),
        ),
    ];

    for (idx, (a, b)) in cases.iter().enumerate() {
        let fast = bark24_wasserstein_1d(a, b).unwrap();
        let pa = normalize(a);
        let pb = normalize(b);
        let exact =
            wasserstein_1d_exact(&BARK_24_CENTERS, Some(&pa), &BARK_24_CENTERS, Some(&pb)).unwrap();
        let err = (fast.w1_bark - exact.w1).abs();
        assert!(
            err < 1e-13,
            "case {idx}: L3 O(B) Bark W_1 ({}) diverged from L4 fs-uq exact W_1 ({}) by {err:e}",
            fast.w1_bark,
            exact.w1
        );
    }
}

#[test]
fn specific_loudness_240_bin_matches_fs_uq_wasserstein_1d_exact() {
    let mut dark = [55.0; N_THIRD_OCTAVE_BANDS];
    let mut bright = [55.0; N_THIRD_OCTAVE_BANDS];
    for i in 0..N_THIRD_OCTAVE_BANDS {
        dark[i] = 72.0 - 0.8 * (i as f64);
        bright[i] = 52.0 + 0.7 * (i as f64);
    }
    let l_dark = loudness_stationary(&dark, SoundField::Free).unwrap();
    let l_bright = loudness_stationary(&bright, SoundField::Free).unwrap();

    let fast = specific_loudness_wasserstein_1d(&l_bright, &l_dark).unwrap();
    let grid: Vec<f64> = (0..N_BARK_STEPS).map(|i| (i as f64 + 0.5) * 0.1).collect();
    let pa = normalize(&l_bright.specific);
    let pb = normalize(&l_dark.specific);
    let exact = wasserstein_1d_exact(&grid, Some(&pa), &grid, Some(&pb)).unwrap();

    assert!(
        (fast.w1_bark - exact.w1).abs() < 1e-13,
        "240-bin specific loudness W_1 mismatch: {} vs {}",
        fast.w1_bark,
        exact.w1
    );
    assert!(
        fast.signed_centroid_shift_bark > 2.0,
        "bright spectrum should shift centroid upward in Bark: {}",
        fast.signed_centroid_shift_bark
    );
}

#[test]
fn pcm_bark_w1_and_loudness_t60_jointly_discriminate_tilt_gain_and_phase() {
    let sr = 48_000.0;
    let n = 4096;
    let f0 = 330.0;
    let make = |delay_s: f64, tilt_db_oct: f64, gain: f64| -> Vec<f64> {
        (0..n)
            .map(|i| {
                let t = i as f64 / sr + delay_s;
                (1..=14)
                    .map(|k| {
                        let fk = f0 * k as f64;
                        let g = gain
                            * 10.0_f64.powf(tilt_db_oct * (fk / f0).log2() / 20.0)
                            / (k as f64);
                        g * (2.0 * core::f64::consts::PI * fk * t).sin()
                    })
                    .sum()
            })
            .collect()
    };

    let ref_b = pcm_to_bark24_power(&make(0.0, 0.0, 1.0), sr).unwrap();
    let phase_b = pcm_to_bark24_power(&make(0.000_37, 0.0, 1.0), sr).unwrap();
    let tilt_b = pcm_to_bark24_power(&make(0.0, 3.0, 1.0), sr).unwrap();
    let gain_b = pcm_to_bark24_power(&make(0.0, 0.0, 2.0), sr).unwrap();

    let w1_phase = bark24_wasserstein_1d(&phase_b, &ref_b).unwrap().w1_bark;
    let w1_tilt = bark24_wasserstein_1d(&tilt_b, &ref_b).unwrap().w1_bark;
    assert!(w1_phase < 0.02, "phase offset leaked into Bark W_1: {w1_phase}");
    assert!(w1_tilt > 0.8, "3 dB/oct tilt did not register in Bark W_1: {w1_tilt}");

    let l_ref = loudness_stationary(&[60.0; N_THIRD_OCTAVE_BANDS], SoundField::Free).unwrap();
    let l_loud = loudness_stationary(&[66.0; N_THIRD_OCTAVE_BANDS], SoundField::Free).unwrap();
    let modal = compare_modal_physics(&[1.4, 0.7], &[2.0, 1.0], Some(4.5e-4), Some(3.0e-4)).unwrap();
    let cmp = compare_bark_perceptual(&gain_b, &ref_b, Some(&l_loud), Some(&l_ref), Some(modal))
        .unwrap();
    assert!(cmp.spectral_w1.w1_bark < 1e-13);
    assert!(cmp.loudness_diff_sone.unwrap() > 5.0);
    assert!((cmp.modal_physics.unwrap().max_t60_rel_error - 0.3).abs() < 1e-12);
}
