//! Discrete scattering energy for a real FIR with an autocorrelation certificate.

use super::DelayedFilter;

/// Energy of the last accepted plain FIR scattering sample, in joules.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FirEnergyWindow {
    /// Retained energy at the start of the held sample.
    pub storage_before_j: f64,
    /// Retained energy at the end of the held sample.
    pub storage_after_j: f64,
    /// Nonnegative energy leaving for the loss channels during the sample.
    pub dissipated_j: f64,
    /// Signed work into the line, measured from the incident and reflected waves.
    pub work_j: f64,
    /// Absolute roundoff allowance on the discrete first-law residual.
    pub tolerance_j: f64,
    /// Lower bound on `1 - |H|²` over the entire unit circle.
    pub passivity_margin: f64,
}

/// Reasons a FIR scattering window cannot be certified.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FirEnergyError {
    /// The realization has an IIR, allpass, or explicit pole stage.
    NotPlainFir,
    /// No sample was accepted since construction or a coefficient change.
    NoAcceptedSample,
    /// Direct history inspection would exceed the supported tap count.
    TapLimitExceeded,
    /// The coefficient bound could not establish a positive passivity margin.
    NoPositiveMargin,
    /// The sample interval divided by characteristic impedance is invalid.
    InvalidEnergyScale,
    /// The evaluated energy or its tolerance is outside the finite range.
    NonFiniteEnergy,
}

/// The direct certificate and storage inspection both have quadratic tap cost.
const MAX_TAPS: usize = 16_384;

#[derive(Clone, Debug)]
pub(super) struct FirCertificate {
    diagonal: f64,
    margin: f64,
    relative_tolerance: f64,
    // Each lag stores (signed autocorrelation, sum of absolute correlations at
    // this lag and later). The latter is the lag's outstanding loss-channel energy.
    lags: Vec<(f64, f64)>,
}

impl FirCertificate {
    fn build(taps: &[f64]) -> Result<Self, FirEnergyError> {
        if taps.len() > MAX_TAPS {
            return Err(FirEnergyError::TapLimitExceeded);
        }
        let norm: f64 = taps.iter().map(|h| h.abs()).sum();
        let diagonal_power: f64 = taps.iter().map(|h| h * h).sum();
        let lag_power = (1..taps.len()).map(|lag| {
            taps.iter()
                .zip(&taps[lag..])
                .map(|(left, right)| left * right)
                .sum::<f64>()
        });
        let mut lags: Vec<_> = lag_power.map(|power| (power, 0.0)).collect();
        let mut total = 0.0;
        for (power, tail) in lags.iter_mut().rev() {
            total += power.abs();
            *tail = total;
        }
        let diagonal = 1.0 - diagonal_power - 2.0 * total;
        // The sum of the absolute products across all two-sided lags is
        // ||h||₁². Bound the dot-product, tail-sum, and norm rounding using
        // that sum and a depth proportional to the tap count.
        let rounding = (taps.len() as f64 + 4.0) * f64::EPSILON * (1.0 + norm * norm);
        let margin = diagonal - 16.0 * rounding;
        if !(margin > 0.0 && margin.is_finite()) {
            return Err(FirEnergyError::NoPositiveMargin);
        }
        Ok(Self {
            diagonal,
            margin,
            // Young's convolution inequality bounds the total squared
            // magnitude of all reflected dot products by ||h||₁² ||history||₂².
            // Allow for their evaluation, storage and loss sums, and port work.
            relative_tolerance: 192.0 * rounding,
            lags,
        })
    }
}

impl DelayedFilter {
    /// Number of accepted FIR pushes since construction or a coefficient reset.
    #[must_use]
    pub fn fir_steps(&self) -> u64 {
        self.fir_steps
    }

    pub(super) fn invalidate_fir_energy(&mut self) {
        self.fir_certificate.take();
        self.fir_steps = 0;
    }

    /// Inspect the last accepted sample using the actual ring history. The
    /// render path does not evaluate storage, loss, or the certificate.
    ///
    /// Future zero-input outputs of the reflected channel and each squared
    /// loss channel define storage. Together the channels have unit total
    /// power at every frequency, so storage change plus the current loss
    /// equals incident minus reflected energy.
    ///
    /// # Errors
    /// Requires a plain FIR of at most 16,384 taps with a positive certified
    /// margin, an accepted sample, and representable energy at positive
    /// characteristic impedance in Pa·s/m³.
    pub fn last_fir_energy_window(
        &self,
        impedance: f64,
    ) -> Result<FirEnergyWindow, FirEnergyError> {
        if self.fir.is_empty()
            || !self.disp_x1.is_empty()
            || self.compliance_gain != 0.0
            || !self.exact_poles.is_empty()
        {
            return Err(FirEnergyError::NotPlainFir);
        }
        if self.fir_steps == 0 {
            return Err(FirEnergyError::NoAcceptedSample);
        }
        let scale = self.filter.t_s / impedance;
        if !(scale > 0.0 && scale.is_finite()) {
            return Err(FirEnergyError::InvalidEnergyScale);
        }
        let certificate = self
            .fir_certificate
            .get_or_init(|| FirCertificate::build(&self.fir))
            .as_ref()
            .map_err(|error| *error)?;

        let history: Vec<_> = self.buf[self.write..]
            .iter()
            .chain(&self.buf[..self.write])
            .rev()
            .copied()
            .collect();
        let current = history[0];
        let previous_history = &history[1..];
        let live_history = previous_history
            .iter()
            .rposition(|sample| *sample != 0.0)
            .map_or(&previous_history[..0], |last| &previous_history[..=last]);
        let mut before = 0.0;
        let mut after = 0.0;
        let mut loss = certificate.diagonal * current * current;
        for (j, &tap) in self.fir.iter().enumerate() {
            let future: f64 = self.fir[j + 1..]
                .iter()
                .zip(live_history)
                .map(|(h, x)| h * x)
                .sum();
            before += future * future;
            // After advancing the clock, the j = 0 output has already left.
            if j != 0 {
                let future = future + tap * current;
                after += future * future;
            }
        }
        for (lag, &(power, tail)) in certificate.lags.iter().enumerate() {
            let previous = history[lag + 1];
            let shifted = history[lag];
            before += tail * previous * previous;
            after += tail * shifted * shifted;
            let difference = current - power.signum() * previous;
            loss += power.abs() * difference * difference;
        }
        let history_norm: f64 = history.iter().map(|x| x * x).sum();
        let window = FirEnergyWindow {
            storage_before_j: scale * before,
            storage_after_j: scale * after,
            dissipated_j: scale * loss,
            work_j: scale * (current - self.last) * (current + self.last),
            tolerance_j: scale
                * (certificate.relative_tolerance * history_norm + f64::MIN_POSITIVE),
            passivity_margin: certificate.margin,
        };
        if [
            window.storage_before_j,
            window.storage_after_j,
            window.dissipated_j,
            window.work_j,
            window.tolerance_j,
        ]
        .iter()
        .all(|value| value.is_finite())
        {
            Ok(window)
        } else {
            Err(FirEnergyError::NonFiniteEnergy)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_balance(window: FirEnergyWindow) {
        assert!(window.passivity_margin > 0.0);
        assert!(window.storage_before_j >= 0.0 && window.storage_after_j >= 0.0);
        assert!(window.dissipated_j >= 0.0);
        let residual =
            window.storage_after_j - window.storage_before_j + window.dissipated_j - window.work_j;
        assert!(
            residual.abs() <= window.tolerance_j,
            "{residual:e}: {window:?}"
        );
    }

    #[test]
    fn pure_two_sample_delay_stores_and_releases_reflected_energy() {
        let mut line = DelayedFilter::from_impulse_response(0.5, vec![0.0, 0.0, 0.5, 0.0]).unwrap();
        assert_eq!(
            line.last_fir_energy_window(2.0),
            Err(FirEnergyError::NoAcceptedSample)
        );
        for (input, reflected, stored, loss, work) in [
            (4.0, 0.0, 1.0, 3.0, 4.0),
            (0.0, 0.0, 1.0, 0.0, 0.0),
            (0.0, 2.0, 0.0, 0.0, -1.0),
        ] {
            assert_eq!(line.push(input).unwrap(), reflected);
            let window = line.last_fir_energy_window(2.0).unwrap();
            check_balance(window);
            assert_eq!(window.storage_after_j, stored);
            assert_eq!(window.dissipated_j, loss);
            assert_eq!(window.work_j, work);
        }
    }

    #[test]
    fn signed_lag_ledger_telescopes_across_ring_wraps_and_refusal() {
        let mut line = DelayedFilter::from_impulse_response_with_history(
            0.001,
            vec![0.25, -0.12, -0.2, 0.03, -0.05],
            &[3.0, -1.0, 5.0],
        )
        .unwrap();
        let mut previous: Option<FirEnergyWindow> = None;
        for input in [2.0, -9.0, 4.0, -3.5, 1.5, 8.0, -2.0, 0.0, 0.0, 0.0, 0.0] {
            line.push(input).unwrap();
            let window = line.last_fir_energy_window(107.0).unwrap();
            check_balance(window);
            if let Some(old) = previous {
                assert!(
                    (window.storage_before_j - old.storage_after_j).abs()
                        <= window.tolerance_j + old.tolerance_j
                );
            }
            previous = Some(window);
        }
        let accepted = previous.unwrap();
        assert_eq!(accepted.storage_after_j, 0.0);
        assert!(line.push(f64::NAN).is_err());
        assert_eq!(line.fir_steps(), 11);
        assert_eq!(line.last_fir_energy_window(107.0), Ok(accepted));
        assert_eq!(
            line.last_fir_energy_window(0.0),
            Err(FirEnergyError::InvalidEnergyScale)
        );
    }

    #[test]
    fn coefficient_updates_require_a_new_sample_and_certificate() {
        let mut line =
            DelayedFilter::from_impulse_response(0.001, vec![0.5, 0.0, 0.0, 0.0]).unwrap();
        line.push(1.0).unwrap();
        check_balance(line.last_fir_energy_window(2.0).unwrap());
        line.pin_magnitude_at(0.0, 1.1);
        assert_eq!(
            line.last_fir_energy_window(2.0),
            Err(FirEnergyError::NoAcceptedSample)
        );
        line.push(1.0).unwrap();
        assert_eq!(
            line.last_fir_energy_window(2.0),
            Err(FirEnergyError::NoPositiveMargin)
        );
        let mut dispersed = line.with_dispersion(0.5, 1).unwrap();
        dispersed.push(1.0).unwrap();
        assert_eq!(
            dispersed.last_fir_energy_window(2.0),
            Err(FirEnergyError::NotPlainFir)
        );
    }
}
