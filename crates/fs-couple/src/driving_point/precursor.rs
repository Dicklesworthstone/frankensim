//! Moment-matched causalization of the characteristic FIR's precursor skirt.
use super::{
    LineLadder, LineRung, PASSIVITY_TOL, analyze_oversampled_reflectance, first_peaks_shift_cents,
    fold_precursor_in_place, oversampled_peak_bin, oversampled_spectrum, precursor_fold_len,
    realize_reflectance_ir_from_positive_spectrum,
};
use fs_math::c64::C64;

/// Precursor treatment of a characteristic FIR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrecursorFold {
    /// No precursor fold, as on the untapered route.
    None,
    /// Mirror each precursor tap onto the corresponding positive lag.
    V0,
    /// Preserve the signed moments through order two.
    Mc2,
    /// Preserve the signed moments through order three.
    Mc3,
}

/// An attempted fold's measured 4x peak and its source and causalization data.
#[derive(Debug, Clone, PartialEq)]
pub struct FoldPassivityAttempt {
    /// Rung length.
    pub n_fft: usize,
    /// Realization tested on that rung.
    pub fold: PrecursorFold,
    /// Signed excess above unit reflection magnitude.
    pub excess: f64,
    /// Frequency of the 4x peak [Hz].
    pub frequency_hz: f64,
    /// `Σ m h[-m]`, the moment of the precursor weighted by positive lag [samples].
    pub first_moment: f64,
    /// `1 - |R|` from the two bracketing source bins at the peak.
    pub sampled_margin: f64,
    /// Magnitude of the fold's complex error relative to the signed precursor at the peak.
    pub fold_error: f64,
}

impl core::fmt::Display for FoldPassivityAttempt {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{:?} n_fft={} excess={:.6e} at {:.6} Hz M1={:.6e} sampled_margin={:.6e} fold_error={:.6e}",
            self.fold,
            self.n_fft,
            self.excess,
            self.frequency_hz,
            self.first_moment,
            self.sampled_margin,
            self.fold_error,
        )
    }
}

struct FoldInput<'a> {
    samples: &'a [C64],
    mirror: Vec<f64>,
    skirt: Vec<f64>,
    first_moment: f64,
    third_moment: f64,
}

impl<'a> FoldInput<'a> {
    fn from_samples(samples: &'a [C64]) -> Self {
        let n_fft = 2 * (samples.len() - 1);
        let mut unfolded =
            realize_reflectance_ir_from_positive_spectrum(samples, n_fft, 0.0, false);
        let skirt: Vec<_> = unfolded[n_fft - precursor_fold_len(n_fft)..]
            .iter()
            .rev()
            .copied()
            .collect();
        let mut first_moment = 0.0;
        let mut third_moment = 0.0;
        for (offset, &tap) in skirt.iter().enumerate() {
            let m = (offset + 1) as f64;
            first_moment += m * tap;
            third_moment += m * m * m * tap;
        }
        fold_precursor_in_place(&mut unfolded);
        Self {
            samples,
            mirror: unfolded,
            skirt,
            first_moment,
            third_moment,
        }
    }

    // The mirror preserves moments 0 and 2 and adds 2*M1 and 2*M3 to
    // moments 1 and 3. For z=e^(-iθ), set d=1-z. The corrections are
    // 2*M1*(d+d²/2) and 2*M1*(d+d²/2+d³/3)+M3*d³/3, respectively.
    // They use only lags 0..=3 and leave the DC gain exactly as authored
    // in exact arithmetic. No correction depends on the observed excess.
    fn correction(&self, fold: PrecursorFold) -> [f64; 4] {
        let m1 = self.first_moment;
        let m3 = self.third_moment / 3.0;
        match fold {
            PrecursorFold::Mc2 => [3.0 * m1, -4.0 * m1, m1, 0.0],
            PrecursorFold::Mc3 => [
                (11.0 / 3.0) * m1 + m3,
                -6.0 * m1 - 3.0 * m3,
                3.0 * m1 + 3.0 * m3,
                -(2.0 / 3.0) * m1 - m3,
            ],
            PrecursorFold::V0 | PrecursorFold::None => [0.0; 4],
        }
    }

    fn diagnostic(&self, fold: PrecursorFold, peak: f64, at: f64, dt: f64) -> FoldPassivityAttempt {
        let theta = at * core::f64::consts::PI;
        // Relative to the signed-time windowed reconstruction, the mirror
        // moves -2i Σ h[-m] sin(mθ). The correction cancels its first term
        // (MC2, error O(θ³)) or its first and third terms (MC3, O(θ⁴)).
        // If the magnitude of this error fits the reference's passivity
        // margin, the triangle inequality certifies the fold at that θ.
        // Between the source bins the actual reconstructed FIR is checked
        // directly on the same 4x grid as the ordinary realization.
        let imaginary_shift = -2.0
            * self
                .skirt
                .iter()
                .enumerate()
                .map(|(offset, tap)| tap * (theta * (offset + 1) as f64).sin())
                .sum::<f64>();
        let correction = self.correction(fold).iter().enumerate().fold(
            C64::new(0.0, imaginary_shift),
            |delta, (j, &tap)| {
                let (sin, cos) = (theta * j as f64).sin_cos();
                delta + C64::new(tap * cos, -tap * sin)
            },
        );
        let source_bin = at * (self.samples.len() - 1) as f64;
        let bin = source_bin as usize;
        let next = (bin + 1).min(self.samples.len() - 1);
        let fraction = source_bin - bin as f64;
        let magnitude = |z: C64| z.re.hypot(z.im);
        let sampled_margin = (1.0 - fraction) * (1.0 - magnitude(self.samples[bin]))
            + fraction * (1.0 - magnitude(self.samples[next]));
        FoldPassivityAttempt {
            n_fft: self.mirror.len(),
            fold,
            excess: peak - 1.0,
            frequency_hz: at / (2.0 * dt),
            first_moment: self.first_moment,
            sampled_margin,
            fold_error: correction.re.hypot(correction.im),
        }
    }

    fn verify(
        &self,
        fold: PrecursorFold,
        dt: f64,
        geo_delay: f64,
        ladder: &LineLadder,
        attempts: &mut Vec<FoldPassivityAttempt>,
    ) -> Option<AdmittedRung> {
        let mut taps = self.mirror.clone();
        for (tap, correction) in taps.iter_mut().zip(self.correction(fold)) {
            *tap += correction;
        }
        let spectrum = oversampled_spectrum(&taps);
        let (peak, at) = oversampled_peak_bin(&spectrum);
        attempts.push(self.diagnostic(fold, peak, at, dt));
        if !(peak <= 1.0 + PASSIVITY_TOL) || taps.iter().any(|tap| !tap.is_finite()) {
            return None;
        }
        let total = taps.iter().map(|tap| tap * tap).sum::<f64>();
        let tail = taps[3 * (taps.len() / 4)..]
            .iter()
            .map(|tap| tap * tap)
            .sum::<f64>();
        let tail_energy = if total > 0.0 { tail / total } else { 0.0 };
        if !(tail_energy < ladder.tail_tol) {
            return None;
        }
        let (_, peaks) = analyze_oversampled_reflectance(&taps, &spectrum, dt, geo_delay);
        Some(AdmittedRung {
            taps,
            tail_energy,
            peaks,
        })
    }
}

struct AdmittedRung {
    taps: Vec<f64>,
    tail_energy: f64,
    peaks: Vec<f64>,
}

/// Try the same moment correction on both adjacent rungs of the passive source.
/// Each must meet the delay, tail and 4x bounds, and the pair must converge in peaks.
pub(super) fn moment_matched_pair(
    samples: &[C64],
    ordinary: &[f64],
    dt: f64,
    geo_delay: f64,
    ladder: &LineLadder,
    attempts: &mut Vec<FoldPassivityAttempt>,
) -> Option<(Vec<f64>, Vec<LineRung>, PrecursorFold)> {
    let n_fft = ordinary.len();
    let upper = FoldInput::from_samples(samples);
    let (peak, at) = oversampled_peak_bin(&oversampled_spectrum(ordinary));
    attempts.clear();
    attempts.push(upper.diagnostic(PrecursorFold::V0, peak, at, dt));
    let lower_n = n_fft / 2;
    if lower_n as f64 <= geo_delay + 2.0
        || n_fft < 512
        || samples.iter().any(|z| !(z.re.hypot(z.im) <= 1.0))
    {
        return None;
    }
    let downsampled: Vec<_> = samples.iter().step_by(2).copied().collect();
    let lower = FoldInput::from_samples(&downsampled);
    for fold in [PrecursorFold::Mc2, PrecursorFold::Mc3] {
        let Some(hi) = upper.verify(fold, dt, geo_delay, ladder, attempts) else {
            continue;
        };
        let Some(lo) = lower.verify(fold, dt, geo_delay, ladder, attempts) else {
            continue;
        };
        let peak_shift_cents = first_peaks_shift_cents(&lo.peaks, &hi.peaks);
        if peak_shift_cents < ladder.peak_tol_cents {
            return Some((
                hi.taps,
                vec![
                    LineRung {
                        n_fft: lower_n,
                        tail_energy: lo.tail_energy,
                        peak_shift_cents: f64::INFINITY,
                    },
                    LineRung {
                        n_fft,
                        tail_energy: hi.tail_energy,
                        peak_shift_cents,
                    },
                ],
                fold,
            ));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driving_point::{
        DrivingPointError, LineDc, LineRealization, PassivityFallback, bulk_delay_pole_state,
        molecular::MolecularDrivingPoint, realize_characteristic_response,
    };
    use fs_duct::{ConeSlices, Duct, Segment, Termination, compose::ComposeOptions};
    use fs_material::gas_species::input::read_gas_record;
    use fs_material::relaxation::input::{medium_from_record, read_relaxation};
    use fs_vfit::discretize::DelayedFilter;

    const RATE: u32 = 8000;
    const DT: f64 = 1.0 / RATE as f64;

    #[test]
    fn five_signed_taps_need_moment_matching_to_keep_passivity() {
        // Signed indices and authored coefficients of the passive control.
        let signed = [
            (-1_i32, 0.0102),
            (1, 0.0664),
            (2, -0.0133),
            (7, 0.0115),
            (8, 0.9252),
        ];
        let n_fft = 512;
        let mut mirror = vec![0.0; n_fft];
        for &(index, tap) in &signed {
            mirror[index.rem_euclid(n_fft as i32) as usize] = tap;
        }
        fold_precursor_in_place(&mut mirror);
        let input = FoldInput {
            samples: &[],
            mirror,
            skirt: vec![signed[0].1],
            first_moment: signed[0].1,
            third_moment: signed[0].1,
        };
        let (peak, _) = oversampled_peak_bin(&oversampled_spectrum(&input.mirror));
        assert!(peak > 1.0 + 1e-3);

        for bin in 0..=2 * n_fft {
            let theta = core::f64::consts::PI * bin as f64 / (2 * n_fft) as f64;
            let response = signed.iter().fold(C64::ZERO, |sum, &(index, tap)| {
                let (sin, cos) = (theta * f64::from(index)).sin_cos();
                sum + C64::new(tap * cos, -tap * sin)
            });
            assert!(response.re.hypot(response.im) <= 1.0 + PASSIVITY_TOL);
        }
        for (fold, order) in [(PrecursorFold::Mc2, 2), (PrecursorFold::Mc3, 3)] {
            let mut taps = input.mirror.clone();
            for (tap, adjustment) in taps.iter_mut().zip(input.correction(fold)) {
                *tap += adjustment;
            }
            let (peak, _) = oversampled_peak_bin(&oversampled_spectrum(&taps));
            assert!(peak <= 1.0 + PASSIVITY_TOL, "{fold:?}: peak {peak:.17e}");
            for k in 0..=order {
                let expected = signed
                    .iter()
                    .map(|&(index, tap)| f64::from(index).powi(k) * tap)
                    .sum::<f64>();
                let actual = taps
                    .iter()
                    .enumerate()
                    .map(|(j, tap)| (j as f64).powi(k) * tap)
                    .sum::<f64>();
                assert!((actual - expected).abs() <= 2.0 * f64::EPSILON * expected.abs().max(1.0));
            }
        }
    }

    fn sampled_delay(
        delay: f64,
        magnitude: f64,
        fallback: PassivityFallback,
    ) -> Result<(DelayedFilter, crate::driving_point::LineRealization), DrivingPointError> {
        realize_characteristic_response(
            delay,
            LineDc::Explicit(-magnitude),
            RATE,
            1.0,
            Vec::new(),
            &LineLadder {
                max_taps: 16_384,
                ..LineLadder::default()
            },
            fallback,
            |omega| {
                let (sin, cos) = (omega * DT * delay).sin_cos();
                Ok::<_, DrivingPointError>(C64::new(-magnitude * cos, -magnitude * sin))
            },
        )
    }

    #[test]
    fn fractional_near_lossless_delay_refuses_with_each_fold_and_its_defect() {
        let error = sampled_delay(
            7.291_457_269_157_01,
            1.0 - 4e-13,
            PassivityFallback::MomentMatched,
        )
        .unwrap_err();
        let DrivingPointError::NonPassiveRealization { attempts } = &error else {
            panic!("wrong refusal: {error}");
        };
        for fold in [PrecursorFold::V0, PrecursorFold::Mc2, PrecursorFold::Mc3] {
            let attempt = attempts
                .iter()
                .find(|attempt| attempt.fold == fold)
                .unwrap();
            assert!(attempt.excess > 1e-4, "{attempt}");
            assert!(
                (3000.0..RATE as f64 / 2.0).contains(&attempt.frequency_hz),
                "{attempt}"
            );
            assert!(attempt.first_moment.is_finite() && attempt.first_moment != 0.0);
            assert!(
                (3e-13..5e-13).contains(&attempt.sampled_margin),
                "{attempt}"
            );
            assert!(attempt.fold_error > 0.0 && attempt.fold_error.is_finite());
        }
        let report = error.to_string();
        for label in [
            "V0",
            "Mc2",
            "Mc3",
            "excess=",
            "Hz",
            "M1=",
            "sampled_margin=",
            "fold_error=",
        ] {
            assert!(report.contains(label), "{report}");
        }
    }

    fn impulse(mut line: DelayedFilter, n_fft: usize) -> Vec<f64> {
        (0..n_fft)
            .map(|k| line.push(if k == 0 { 1.0 } else { 0.0 }).unwrap())
            .collect()
    }

    fn assert_same_impulse(
        (old, old_receipt): (DelayedFilter, LineRealization),
        (new, new_receipt): (DelayedFilter, LineRealization),
    ) -> f64 {
        assert_eq!(old_receipt, new_receipt);
        assert!(matches!(
            new_receipt.fold(),
            PrecursorFold::V0 | PrecursorFold::None
        ));
        let old_taps = impulse(old, old_receipt.n_fft);
        let new_taps = impulse(new, new_receipt.n_fft);
        let digest = |taps: &[f64]| {
            let bytes: Vec<_> = taps
                .iter()
                .flat_map(|tap| tap.to_bits().to_le_bytes())
                .collect();
            fs_blake3::hash_domain("org.frankensim.characteristic-impulse.v1", &bytes)
        };
        assert_eq!(digest(&old_taps), digest(&new_taps));
        let (peak, _) = oversampled_peak_bin(&oversampled_spectrum(&new_taps));
        assert!(peak <= 1.0 + PASSIVITY_TOL);
        peak
    }

    #[test]
    fn opt_in_preserves_already_passive_realizations_bit_for_bit() {
        let old = sampled_delay(9.0, 0.9, PassivityFallback::Refuse).unwrap();
        let new = sampled_delay(9.0, 0.9, PassivityFallback::MomentMatched).unwrap();
        assert_eq!(old.1.fold(), PrecursorFold::V0);
        assert_same_impulse(old, new);

        // The 8 kHz uniform sibling of reed-molecular-synthetic, with the
        // same reservoirs and flanged termination, and its wall switched off.
        let card = include_str!("../../examples/reed-molecular-synthetic.performance");
        let record = |prefix: &str| {
            card.lines()
                .find_map(|line| line.strip_prefix(prefix))
                .unwrap()
                .split_ascii_whitespace()
        };
        let gas_record = read_gas_record(&mut record("ambient "), None, None).unwrap();
        let medium = medium_from_record(&gas_record).unwrap();
        let law = read_relaxation(&mut record("molecular ")).unwrap();
        let geometry = Duct {
            segments: vec![Segment::Cylinder {
                radius: 0.001,
                length: 0.15,
            }],
        };
        let point = MolecularDrivingPoint::new(
            &geometry,
            law.evaluate(&medium).unwrap(),
            None,
            ConeSlices::Fixed(8),
            ComposeOptions {
                maximum_blocks: 4096,
                ..ComposeOptions::default()
            },
            *gas_record.state(),
        )
        .unwrap();
        let delay = 2.0 * point.one_way_wavefront_s() * f64::from(RATE);
        let termination = Termination::FlangedOpen;
        let gas = point.inlet_gas();
        let radius = point.inlet_radius_m();
        let zc = gas.density * gas.sound_speed / (core::f64::consts::PI * radius * radius);
        let dc = point.reflectance(1e-3, termination, zc).unwrap().re;
        let ladder = LineLadder::default();
        let old = realize_characteristic_response(
            delay,
            LineDc::Explicit(dc),
            RATE,
            zc,
            vec![bulk_delay_pole_state(delay)],
            &ladder,
            PassivityFallback::Refuse,
            |omega| point.reflectance(omega, termination, zc),
        )
        .unwrap();
        let new = point.realize_line(termination, RATE, zc, &ladder).unwrap();
        let peak = assert_same_impulse(old, new);
        assert!(
            (peak - 0.999_999_999_999_61).abs() < 8e-15,
            "uniform peak {peak:.17e}"
        );
    }
}
