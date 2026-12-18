//! Exact `O(B)` 1D Wasserstein-1 optimal transport on ISO 532-1 / Zwicker
//! critical-band (Bark) spectral energy distributions, paired with stationary
//! loudness (`sones`), sharpness (`acum`), and optional physical modal decay
//! `T60(f)` and inharmonicity `B` invariants.
//!
//! # Why Bark-warped 1D Wasserstein-1?
//!
//! Raw waveform `L2` MSE punishes benign sub-millisecond phase offsets and
//! sub-cent dispersion shifts while remaining insensitive to perceptually
//! salient frequency-dependent spectral-envelope and modal-decay tilts. On
//! the pre-ordered 1D Bark axis `z_0 < z_1 < ... < z_{B-1}`, the exact
//! 1-Wasserstein distance between normalized spectral energy distributions
//! `mu` and `nu` (`sum mu_b = sum nu_b = 1`) has the closed-form Vallender
//! (1974) / Kantorovich-Rubinstein CDF integral:
//!
//! ```text
//! W_1(mu, nu) = sum_{b = 0}^{B - 2} |F_mu(b) - F_nu(b)| * (z_{b + 1} - z_b)
//! ```
//!
//! where `F_mu(b) = sum_{i = 0}^b mu_i` and `F_nu(b) = sum_{i = 0}^b nu_i`.
//! This executes in `O(B)` linear time with zero sorting, zero Sinkhorn
//! entropic bias, and zero matrix-scaling instability, while matching general
//! 1D monotone-quantile optimal transport (`fs-uq::tail_risk::wasserstein_1d_exact`)
//! to machine precision without violating the L3 -> L4 layer boundary.
//!
//! Because per-frame normalization factors out uniform overall gain, `W_1`
//! isolates frequency-dependent spectral-envelope and differential modal-decay
//! tilt across critical bands. Uniform level shifts and overall decay rate are
//! caught explicitly by pairing `W_1` with ISO 532-1 stationary loudness
//! (`crate::loudness_stationary` / `crate::signal::loudness_stationary_pcm`),
//! DIN 45692 sharpness (`crate::sharpness_din`), modal `T60(f)`, and
//! inharmonicity coefficient `B`.
//!
//! THESE METRICS ARE NEVER A SUBSTITUTE FOR HUMAN LISTENING (crate law).

#![deny(unsafe_code)]

use crate::dw_tables::BARK_FREQS;
use crate::{Loudness, N_BARK_STEPS, PsychoError, sharpness_din};
use fs_fft::{C64, GeneralFft, GeneralFftBudget, GeneralFftError};
use fs_math::det;

/// Number of Zwicker integer critical bands (0..24 Bark, 0 Hz .. 15.5 kHz).
pub const N_BARK_BANDS: usize = 24;

/// Zwicker Table 6.1 integer critical-band edges in Hz (`0, 1, ..., 24` Bark),
/// sourced directly from `dw_tables::BARK_FREQS` at even indices `2 * b`.
pub const BARK_24_EDGES_HZ: [f64; N_BARK_BANDS + 1] = [
    BARK_FREQS[0],
    BARK_FREQS[2],
    BARK_FREQS[4],
    BARK_FREQS[6],
    BARK_FREQS[8],
    BARK_FREQS[10],
    BARK_FREQS[12],
    BARK_FREQS[14],
    BARK_FREQS[16],
    BARK_FREQS[18],
    BARK_FREQS[20],
    BARK_FREQS[22],
    BARK_FREQS[24],
    BARK_FREQS[26],
    BARK_FREQS[28],
    BARK_FREQS[30],
    BARK_FREQS[32],
    BARK_FREQS[34],
    BARK_FREQS[36],
    BARK_FREQS[38],
    BARK_FREQS[40],
    BARK_FREQS[42],
    BARK_FREQS[44],
    BARK_FREQS[46],
    BARK_FREQS[48],
];

/// Zwicker critical-band centers on the Bark scale (`0.5, 1.5, ..., 23.5` Bark).
pub const BARK_24_CENTERS: [f64; N_BARK_BANDS] = [
    0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5, 12.5, 13.5, 14.5, 15.5, 16.5,
    17.5, 18.5, 19.5, 20.5, 21.5, 22.5, 23.5,
];

/// Exact `O(B)` 1D Bark Wasserstein-1 distance report between two normalized
/// spectral distributions on a strictly increasing Bark grid.
#[derive(Debug, Clone, PartialEq)]
pub struct BarkWassersteinReport {
    /// Exact 1-Wasserstein earth-mover distance in Bark units (`>= 0.0`).
    pub w1_bark: f64,
    /// Signed spectral-centroid shift `E[Z_cand] - E[Z_ref]` in Bark units.
    /// Positive means candidate energy shifted toward higher Bark (brighter).
    pub signed_centroid_shift_bark: f64,
    /// Per-interval CDF difference `F_cand(b) - F_ref(b)` for `b in 0..B-1`.
    pub per_band_cdf_diff: Vec<f64>,
    /// Interval index `b` with largest `|F_cand(b) - F_ref(b)| * (z_{b+1} - z_b)`.
    pub peak_cdf_interval: usize,
    /// Number of Bark grid bins `B`.
    pub band_count: usize,
}

/// Optional physical modal-decay and dispersion invariants paired with
/// Bark Wasserstein-1 so uniform decay-rate and pitch-dispersion shifts are
/// never masked by spectral-shape normalization.
#[derive(Debug, Clone, PartialEq)]
pub struct ModalPhysicsComparison {
    /// Per-mode decay-time error `T60_cand(m) - T60_ref(m)` [s].
    pub t60_errors_s: Vec<f64>,
    /// Maximum absolute relative T60 error `max_m |T60_cand - T60_ref| / T60_ref`.
    pub max_t60_rel_error: f64,
    /// Relative error in stiff-string / bar inharmonicity coefficient `B`,
    /// `|B_cand - B_ref| / max(|B_ref|, 1e-12)`, when both are supplied.
    pub inharmonicity_b_rel_error: Option<f64>,
}

/// Combined perceptual-physics comparison report for a candidate vs reference
/// instrument render.
///
/// Explicitly carries objective perceptual-physics axes only; human listening
/// adjudicates musical acceptance.
#[derive(Debug, Clone, PartialEq)]
pub struct BarkPerceptualComparison {
    /// Exact `O(B)` Bark 1-Wasserstein distance over normalized 24-band power
    /// spectra (isolates frequency-dependent spectral-envelope / decay tilt).
    pub spectral_w1: BarkWassersteinReport,
    /// Exact `O(240)` Bark 1-Wasserstein distance over normalized ISO 532-1
    /// specific-loudness patterns (when calibrated loudness objects are given).
    pub specific_loudness_w1: Option<BarkWassersteinReport>,
    /// Candidate stationary Zwicker loudness [sone] (catches uniform gain shift).
    pub loudness_cand_sone: Option<f64>,
    /// Reference stationary Zwicker loudness [sone].
    pub loudness_ref_sone: Option<f64>,
    /// Loudness difference `N_cand - N_ref` [sone].
    pub loudness_diff_sone: Option<f64>,
    /// Loudness ratio `N_cand / N_ref` (when `N_ref > 0`).
    pub loudness_ratio: Option<f64>,
    /// DIN 45692 sharpness difference `S_cand - S_ref` [acum].
    pub sharpness_diff_acum: Option<f64>,
    /// Optional modal decay `T60(f)` and inharmonicity `B` invariant report.
    pub modal_physics: Option<ModalPhysicsComparison>,
}

fn usize_f64(n: usize) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    {
        n as f64
    }
}

fn validate_nonneg_weights(w: &[f64], label: &'static str) -> Result<f64, PsychoError> {
    if w.is_empty() {
        return Err(PsychoError::Shape { what: label });
    }
    let mut total = 0.0f64;
    for &v in w {
        if !v.is_finite() {
            return Err(PsychoError::NonFinite { what: label });
        }
        if v < 0.0 {
            return Err(PsychoError::InvalidParameter { what: label });
        }
        total += v;
    }
    if !(total.is_finite() && total > 0.0) {
        return Err(PsychoError::DegenerateSignal { what: label });
    }
    Ok(total)
}

/// Exact `O(B)` 1D Wasserstein-1 distance between two non-negative energy
/// distributions on a pre-ordered, strictly increasing Bark grid `z_bark`.
///
/// Both `cand_weights` and `ref_weights` are normalized internally to unit
/// probability mass (`mu`, `nu`) before evaluating the exact CDF integral:
/// `W_1(mu, nu) = sum_{b=0}^{B-2} |F_mu(b) - F_nu(b)| * (z_{b+1} - z_b)`.
///
/// # Errors
/// Returns [`PsychoError::Shape`], [`PsychoError::InvalidParameter`],
/// [`PsychoError::NonFinite`], or [`PsychoError::DegenerateSignal`] on empty,
/// mismatched, non-monotone, negative, non-finite, or zero-energy inputs.
pub fn bark_wasserstein_1d_ordered(
    z_bark: &[f64],
    cand_weights: &[f64],
    ref_weights: &[f64],
) -> Result<BarkWassersteinReport, PsychoError> {
    let b = z_bark.len();
    if b == 0 || cand_weights.len() != b || ref_weights.len() != b {
        return Err(PsychoError::Shape {
            what: "z_bark, cand_weights, and ref_weights must be non-empty and equal length",
        });
    }
    for (idx, &z) in z_bark.iter().enumerate() {
        if !z.is_finite() {
            return Err(PsychoError::NonFinite {
                what: "Bark coordinate",
            });
        }
        if idx > 0 && !(z > z_bark[idx - 1]) {
            return Err(PsychoError::InvalidParameter {
                what: "z_bark must be strictly increasing",
            });
        }
    }

    let sum_cand = validate_nonneg_weights(cand_weights, "candidate Bark weights")?;
    let sum_ref = validate_nonneg_weights(ref_weights, "reference Bark weights")?;

    if b == 1 {
        return Ok(BarkWassersteinReport {
            w1_bark: 0.0,
            signed_centroid_shift_bark: 0.0,
            per_band_cdf_diff: Vec::new(),
            peak_cdf_interval: 0,
            band_count: 1,
        });
    }

    let mut cdf_cand = 0.0f64;
    let mut cdf_ref = 0.0f64;
    let mut w1 = 0.0f64;
    let mut signed_shift = 0.0f64;
    let mut per_band_cdf_diff = Vec::with_capacity(b - 1);
    let mut peak_cdf_interval = 0usize;
    let mut peak_contrib = -1.0f64;

    for i in 0..(b - 1) {
        cdf_cand += cand_weights[i] / sum_cand;
        cdf_ref += ref_weights[i] / sum_ref;
        let diff = cdf_cand - cdf_ref;
        let dz = z_bark[i + 1] - z_bark[i];
        let contrib = diff.abs() * dz;
        w1 += contrib;
        // E[Z_cand] - E[Z_ref] = int (F_ref(z) - F_cand(z)) dz
        signed_shift += (-diff) * dz;
        per_band_cdf_diff.push(diff);
        if contrib > peak_contrib {
            peak_contrib = contrib;
            peak_cdf_interval = i;
        }
    }

    if !w1.is_finite() || !signed_shift.is_finite() {
        return Err(PsychoError::NonFinite {
            what: "Bark Wasserstein integral",
        });
    }

    Ok(BarkWassersteinReport {
        w1_bark: w1,
        signed_centroid_shift_bark: signed_shift,
        per_band_cdf_diff,
        peak_cdf_interval,
        band_count: b,
    })
}

/// Exact `O(24)` 1D Wasserstein-1 distance on the 24 Zwicker critical bands
/// ([`BARK_24_CENTERS`]).
///
/// # Errors
/// Propagates validation errors from [`bark_wasserstein_1d_ordered`].
pub fn bark24_wasserstein_1d(
    cand_band_energy: &[f64; N_BARK_BANDS],
    ref_band_energy: &[f64; N_BARK_BANDS],
) -> Result<BarkWassersteinReport, PsychoError> {
    bark_wasserstein_1d_ordered(&BARK_24_CENTERS, cand_band_energy, ref_band_energy)
}

/// Exact `O(240)` 1D Wasserstein-1 distance between two ISO 532-1 specific
/// loudness patterns on the 0.1-Bark grid (`0.05, 0.15, ..., 23.95` Bark).
///
/// # Errors
/// Propagates shape/degeneracy errors if either `Loudness::specific` does not
/// have [`N_BARK_STEPS`] finite non-negative entries with positive sum.
pub fn specific_loudness_wasserstein_1d(
    cand: &Loudness,
    reference: &Loudness,
) -> Result<BarkWassersteinReport, PsychoError> {
    if cand.specific.len() != N_BARK_STEPS || reference.specific.len() != N_BARK_STEPS {
        return Err(PsychoError::Shape {
            what: "Loudness::specific must have 240 0.1-Bark samples",
        });
    }
    let mut grid = [0.0f64; N_BARK_STEPS];
    for (i, slot) in grid.iter_mut().enumerate() {
        *slot = (usize_f64(i) + 0.5) * 0.1;
    }
    bark_wasserstein_1d_ordered(&grid, &cand.specific, &reference.specific)
}

/// Project a one-sided power spectrum `(freqs_hz, power)` onto the 24 Zwicker
/// Table 6.1 critical bands ([`BARK_24_EDGES_HZ`], `0 Hz .. 15.5 kHz`).
///
/// Frequencies outside `[0, 15500]` Hz are ignored; frequencies at the upper
/// boundary `15500 Hz` are placed in band 23.
///
/// # Errors
/// Returns [`PsychoError::Shape`], [`PsychoError::NonFinite`],
/// [`PsychoError::InvalidParameter`], or [`PsychoError::DegenerateSignal`] on
/// invalid or zero-energy spectra.
pub fn project_power_spectrum_to_bark24(
    freqs_hz: &[f64],
    power: &[f64],
) -> Result<[f64; N_BARK_BANDS], PsychoError> {
    if freqs_hz.is_empty() || freqs_hz.len() != power.len() {
        return Err(PsychoError::Shape {
            what: "freqs_hz and power must be non-empty and equal length",
        });
    }
    let mut bands = [0.0f64; N_BARK_BANDS];
    let mut total = 0.0f64;
    let f_max = BARK_24_EDGES_HZ[N_BARK_BANDS];
    for (&f, &p) in freqs_hz.iter().zip(power.iter()) {
        if !f.is_finite() || !p.is_finite() {
            return Err(PsychoError::NonFinite {
                what: "power spectrum bin",
            });
        }
        if f < 0.0 || p < 0.0 {
            return Err(PsychoError::InvalidParameter {
                what: "frequency and power must be non-negative",
            });
        }
        if f > f_max || p == 0.0 {
            continue;
        }
        // Binary search on the 25 monotone edges in O(log 24) = 5 comparisons.
        let band = if f >= f_max {
            N_BARK_BANDS - 1
        } else {
            let idx = BARK_24_EDGES_HZ.partition_point(|&edge| edge <= f);
            idx.saturating_sub(1).min(N_BARK_BANDS - 1)
        };
        bands[band] += p;
        total += p;
    }
    if !(total.is_finite() && total > 0.0) {
        return Err(PsychoError::DegenerateSignal {
            what: "zero spectral energy inside 0..15.5 kHz Bark range",
        });
    }
    Ok(bands)
}

fn fft_error(err: GeneralFftError) -> PsychoError {
    match err {
        GeneralFftError::NonFinite { .. } => PsychoError::NonFinite {
            what: "Bark spectrum FFT coefficient",
        },
        _ => PsychoError::InvalidParameter {
            what: "Bark spectrum FFT failed",
        },
    }
}

/// Compute Hann-windowed one-sided power spectrum of `pcm` at `sample_rate_hz`
/// via `fs-fft::GeneralFft` and project it onto the 24 Zwicker critical bands.
///
/// Works on any positive sample rate (`> 0`) and any record length `>= 2`.
///
/// # Errors
/// Returns [`PsychoError`] on invalid sample rate, empty/short/silent PCM, or
/// non-finite samples.
pub fn pcm_to_bark24_power(
    pcm: &[f64],
    sample_rate_hz: f64,
) -> Result<[f64; N_BARK_BANDS], PsychoError> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(PsychoError::InvalidParameter {
            what: "sample_rate_hz must be finite and positive",
        });
    }
    let n = pcm.len();
    if n < 2 {
        return Err(PsychoError::DegenerateSignal {
            what: "PCM record requires at least 2 samples",
        });
    }
    if pcm.iter().any(|x| !x.is_finite()) {
        return Err(PsychoError::NonFinite {
            what: "PCM sample",
        });
    }
    let fft = GeneralFft::new(
        n,
        GeneralFftBudget {
            max_samples: n,
            max_workspace_bytes: GeneralFft::required_workspace_bytes(n).map_err(fft_error)?,
        },
    )
    .map_err(fft_error)?;

    let denom = usize_f64(n - 1);
    let mut w_sq_sum = 0.0f64;
    let mut buf = Vec::with_capacity(n);
    for (i, &x) in pcm.iter().enumerate() {
        let w = 0.5 - 0.5 * det::cos(2.0 * core::f64::consts::PI * usize_f64(i) / denom);
        w_sq_sum += w * w;
        buf.push(C64::new(x * w, 0.0));
    }
    if !(w_sq_sum > 0.0) {
        return Err(PsychoError::DegenerateSignal {
            what: "window energy is zero",
        });
    }

    let mut scratch = vec![C64::new(0.0, 0.0); fft.scratch_len()];
    fft.forward(&mut buf, &mut scratch).map_err(fft_error)?;

    let half = n / 2 + 1;
    let df = sample_rate_hz / usize_f64(n);
    let mut freqs = Vec::with_capacity(half);
    let mut power = Vec::with_capacity(half);
    for (k, c) in buf[..half].iter().enumerate() {
        let scale = if k == 0 || (n % 2 == 0 && k == half - 1) {
            1.0
        } else {
            2.0
        };
        freqs.push(usize_f64(k) * df);
        power.push(scale * c.norm_sq() / (w_sq_sum * usize_f64(n)));
    }
    project_power_spectrum_to_bark24(&freqs, &power)
}

/// Compare candidate and reference modal decay times `T60(f)` [s] and optional
/// inharmonicity coefficient `B`.
///
/// # Errors
/// Returns [`PsychoError`] on mismatched, empty, non-finite, or non-positive
/// reference `T60` values.
pub fn compare_modal_physics(
    cand_t60_s: &[f64],
    ref_t60_s: &[f64],
    cand_inharmonicity_b: Option<f64>,
    ref_inharmonicity_b: Option<f64>,
) -> Result<ModalPhysicsComparison, PsychoError> {
    if cand_t60_s.is_empty() || cand_t60_s.len() != ref_t60_s.len() {
        return Err(PsychoError::Shape {
            what: "cand_t60_s and ref_t60_s must be non-empty and equal length",
        });
    }
    let mut t60_errors_s = Vec::with_capacity(cand_t60_s.len());
    let mut max_t60_rel_error = 0.0f64;
    for (&tc, &tr) in cand_t60_s.iter().zip(ref_t60_s.iter()) {
        if !tc.is_finite() || !tr.is_finite() {
            return Err(PsychoError::NonFinite {
                what: "modal T60 value",
            });
        }
        if tc <= 0.0 || tr <= 0.0 {
            return Err(PsychoError::InvalidParameter {
                what: "modal T60 values must be strictly positive",
            });
        }
        let err = tc - tr;
        let rel = err.abs() / tr;
        t60_errors_s.push(err);
        if rel > max_t60_rel_error {
            max_t60_rel_error = rel;
        }
    }
    let inharmonicity_b_rel_error = match (cand_inharmonicity_b, ref_inharmonicity_b) {
        (Some(bc), Some(br)) => {
            if !bc.is_finite() || !br.is_finite() {
                return Err(PsychoError::NonFinite {
                    what: "inharmonicity coefficient B",
                });
            }
            if bc < 0.0 || br < 0.0 {
                return Err(PsychoError::InvalidParameter {
                    what: "inharmonicity coefficient B must be non-negative",
                });
            }
            Some((bc - br).abs() / br.abs().max(1.0e-12))
        }
        (None, None) => None,
        _ => {
            return Err(PsychoError::Shape {
                what: "both candidate and reference inharmonicity B must be provided together",
            });
        }
    };
    Ok(ModalPhysicsComparison {
        t60_errors_s,
        max_t60_rel_error,
        inharmonicity_b_rel_error,
    })
}

/// Build a combined perceptual-physics comparison pairing exact `O(B)` Bark
/// 1-Wasserstein distance with ISO 532-1 stationary loudness, DIN 45692
/// sharpness, and optional modal `T60(f)` / inharmonicity `B` invariants.
///
/// # Errors
/// Propagates validation errors from the component evaluators.
pub fn compare_bark_perceptual(
    cand_band_energy: &[f64; N_BARK_BANDS],
    ref_band_energy: &[f64; N_BARK_BANDS],
    cand_loudness: Option<&Loudness>,
    ref_loudness: Option<&Loudness>,
    modal_physics: Option<ModalPhysicsComparison>,
) -> Result<BarkPerceptualComparison, PsychoError> {
    let spectral_w1 = bark24_wasserstein_1d(cand_band_energy, ref_band_energy)?;
    let (
        specific_loudness_w1,
        loudness_cand_sone,
        loudness_ref_sone,
        loudness_diff_sone,
        loudness_ratio,
        sharpness_diff_acum,
    ) = match (cand_loudness, ref_loudness) {
        (Some(cl), Some(rl)) => {
            let sl_w1 = specific_loudness_wasserstein_1d(cl, rl)?;
            let ratio = if rl.sones > 0.0 {
                Some(cl.sones / rl.sones)
            } else {
                None
            };
            let sharp_diff = match (sharpness_din(&cl.specific), sharpness_din(&rl.specific)) {
                (Ok(sc), Ok(sr)) => Some(sc - sr),
                _ => None,
            };
            (
                Some(sl_w1),
                Some(cl.sones),
                Some(rl.sones),
                Some(cl.sones - rl.sones),
                ratio,
                sharp_diff,
            )
        }
        (None, None) => (None, None, None, None, None, None),
        _ => {
            return Err(PsychoError::Shape {
                what: "both candidate and reference Loudness must be provided together",
            });
        }
    };

    Ok(BarkPerceptualComparison {
        spectral_w1,
        specific_loudness_w1,
        loudness_cand_sone,
        loudness_ref_sone,
        loudness_diff_sone,
        loudness_ratio,
        sharpness_diff_acum,
        modal_physics,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SoundField, loudness_stationary};

    #[test]
    fn bark24_metric_axioms_and_exact_dirac_shift() {
        let mut p = [0.0; N_BARK_BANDS];
        let mut q = [0.0; N_BARK_BANDS];
        let mut r = [0.0; N_BARK_BANDS];
        p[2] = 1.0;
        q[9] = 1.0;
        r[17] = 1.0;

        // Exact Dirac transport cost equals |z_i - z_j| = |2.5 - 9.5| = 7.0 Bark.
        let pq = bark24_wasserstein_1d(&p, &q).unwrap();
        let qp = bark24_wasserstein_1d(&q, &p).unwrap();
        let pp = bark24_wasserstein_1d(&p, &p).unwrap();
        assert!((pq.w1_bark - 7.0).abs() < 1e-14, "got {}", pq.w1_bark);
        assert!((pq.w1_bark - qp.w1_bark).abs() < 1e-14);
        assert_eq!(pp.w1_bark, 0.0);
        // p is at 2.5 Bark, q is at 9.5 Bark -> E[Z_p] - E[Z_q] = -7.0 Bark.
        assert!((pq.signed_centroid_shift_bark + 7.0).abs() < 1e-14);
        assert!((qp.signed_centroid_shift_bark - 7.0).abs() < 1e-14);

        // General non-Dirac distributions obey identity, symmetry, and triangle inequality.
        let a: [f64; N_BARK_BANDS] = core::array::from_fn(|i| 1.0 / (1.0 + i as f64));
        let b: [f64; N_BARK_BANDS] =
            core::array::from_fn(|i| 1.0 / (1.0 + ((i as f64) - 8.0).powi(2)));
        let c: [f64; N_BARK_BANDS] =
            core::array::from_fn(|i| 1.0 / (1.0 + ((i as f64) - 18.0).powi(2)));
        let dab = bark24_wasserstein_1d(&a, &b).unwrap().w1_bark;
        let dba = bark24_wasserstein_1d(&b, &a).unwrap().w1_bark;
        let dbc = bark24_wasserstein_1d(&b, &c).unwrap().w1_bark;
        let dac = bark24_wasserstein_1d(&a, &c).unwrap().w1_bark;
        assert!((dab - dba).abs() < 1e-14);
        assert!(
            dac <= dab + dbc + 1e-13,
            "triangle inequality violated: {dac} > {dab} + {dbc}"
        );

        let pr = bark24_wasserstein_1d(&p, &r).unwrap().w1_bark;
        let qr = bark24_wasserstein_1d(&q, &r).unwrap().w1_bark;
        assert!((pr - (pq.w1_bark + qr)).abs() < 1e-14);
    }

    #[test]
    fn phase_shift_invariance_vs_3db_spectral_tilt_sensitivity() {
        let sr = 48_000.0;
        let n = 8192;
        let f0 = 220.0;
        let synth = |phase_offset_s: f64, tilt_db_per_oct: f64| -> Vec<f64> {
            (0..n)
                .map(|i| {
                    let t = i as f64 / sr + phase_offset_s;
                    let mut s = 0.0;
                    for k in 1..=16 {
                        let fk = f0 * k as f64;
                        let oct = (fk / f0).log2();
                        let gain = 10.0_f64.powf((tilt_db_per_oct * oct) / 20.0) / (k as f64);
                        s += gain * (2.0 * core::f64::consts::PI * fk * t).sin();
                    }
                    s
                })
                .collect()
        };

        let ref_pcm = synth(0.0, 0.0);
        // 0.45 ms sub-millisecond timing offset: huge raw waveform L2 MSE,
        // yet identical timbre to human hearing.
        let phase_pcm = synth(0.000_45, 0.0);
        // +3 dB/octave frequency-dependent spectral tilt: perceptually bright.
        let tilted_pcm = synth(0.0, 3.0);

        let raw_l2_phase: f64 = ref_pcm
            .iter()
            .zip(&phase_pcm)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        let ref_norm: f64 = ref_pcm.iter().map(|a| a * a).sum::<f64>().sqrt();
        assert!(
            raw_l2_phase / ref_norm > 0.5,
            "sanity check: phase shift must strongly perturb raw L2"
        );

        let ref_bark = pcm_to_bark24_power(&ref_pcm, sr).unwrap();
        let phase_bark = pcm_to_bark24_power(&phase_pcm, sr).unwrap();
        let tilted_bark = pcm_to_bark24_power(&tilted_pcm, sr).unwrap();

        let w1_phase = bark24_wasserstein_1d(&phase_bark, &ref_bark).unwrap();
        let w1_tilt = bark24_wasserstein_1d(&tilted_bark, &ref_bark).unwrap();

        assert!(
            w1_phase.w1_bark < 0.01,
            "sub-ms phase offset must keep Bark W_1 near zero, got {}",
            w1_phase.w1_bark
        );
        assert!(
            w1_tilt.w1_bark > 1.0 && w1_tilt.signed_centroid_shift_bark > 1.0,
            "3 dB/oct spectral tilt must strongly register in Bark W_1, got {:?}",
            w1_tilt
        );
        assert!(
            w1_tilt.w1_bark > 100.0 * w1_phase.w1_bark.max(1e-6),
            "tilt signal ({}) should dwarf phase jitter ({})",
            w1_tilt.w1_bark,
            w1_phase.w1_bark
        );
    }

    #[test]
    fn uniform_gain_caught_by_loudness_and_t60_while_w1_isolates_tilt() {
        let mut ref_bands = [1.0; N_BARK_BANDS];
        ref_bands[5] = 10.0;
        ref_bands[10] = 4.0;
        // Uniform +6 dB (4x power) shift across every band.
        let scaled_bands: [f64; N_BARK_BANDS] = ref_bands.map(|v| v * 4.0);

        let ref_levels = [60.0; crate::N_THIRD_OCTAVE_BANDS];
        let loud_levels = [66.0; crate::N_THIRD_OCTAVE_BANDS];
        let l_ref = loudness_stationary(&ref_levels, SoundField::Free).unwrap();
        let l_cand = loudness_stationary(&loud_levels, SoundField::Free).unwrap();

        let modal = compare_modal_physics(
            &[1.6, 0.9, 0.4],
            &[2.0, 1.2, 0.5],
            Some(0.000_42),
            Some(0.000_35),
        )
        .unwrap();

        let cmp = compare_bark_perceptual(
            &scaled_bands,
            &ref_bands,
            Some(&l_cand),
            Some(&l_ref),
            Some(modal),
        )
        .unwrap();

        // Normalized W_1 isolates spectral shape -> exactly 0 under uniform scaling.
        assert!(cmp.spectral_w1.w1_bark < 1e-14);
        // ISO 532-1 loudness catches the uniform +6 dB level increase decisively.
        assert!(cmp.loudness_diff_sone.unwrap() > 5.0);
        assert!(cmp.loudness_ratio.unwrap() > 1.3);
        // Modal physics catches the T60 and inharmonicity deviations.
        let mp = cmp.modal_physics.unwrap();
        assert!((mp.max_t60_rel_error - 0.25).abs() < 1e-12);
        assert!((mp.inharmonicity_b_rel_error.unwrap() - 0.2).abs() < 1e-12);
    }

    #[test]
    fn rejects_invalid_and_degenerate_inputs() {
        assert!(matches!(
            bark_wasserstein_1d_ordered(&[1.0, 1.0], &[1.0, 1.0], &[1.0, 1.0]),
            Err(PsychoError::InvalidParameter { .. })
        ));
        assert!(matches!(
            bark_wasserstein_1d_ordered(&[0.5, 1.5], &[-1.0, 2.0], &[1.0, 1.0]),
            Err(PsychoError::InvalidParameter { .. })
        ));
        assert!(matches!(
            bark_wasserstein_1d_ordered(&[0.5, 1.5], &[0.0, 0.0], &[1.0, 1.0]),
            Err(PsychoError::DegenerateSignal { .. })
        ));
        assert!(matches!(
            bark_wasserstein_1d_ordered(&[0.5, 1.5], &[f64::NAN, 1.0], &[1.0, 1.0]),
            Err(PsychoError::NonFinite { .. })
        ));
        assert!(matches!(
            bark_wasserstein_1d_ordered(&[0.5, 1.5], &[1.0], &[1.0, 1.0]),
            Err(PsychoError::Shape { .. })
        ));
    }
}
