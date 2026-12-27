//! One inverse FFT plan per frequency grid, independent of port count.
//! A duct, its side branches and their mutual transfers can share a grid.

use crate::DuctError;
use fs_fft::{C64 as Bin, Fft};
use fs_math::c64::C64;

/// Convert harmonic responses to real, circular impulse responses.
///
/// Supply the acoustic response in the `exp(-iωt)` convention and a
/// dimensionless window in DFT convention. The impulse coefficients have
/// the transfer's units. This operation establishes neither causality nor
/// passivity. The caller chooses the window and admits the resulting line.
pub struct ReflectionPlan<'a> {
    window: &'a [C64],
    fft: Fft,
    scratch: Vec<Bin>,
    bins: Vec<Bin>,
}

impl<'a> ReflectionPlan<'a> {
    /// The window includes DC and Nyquist. Its length fixes the real
    /// transform length N = 2 (bins − 1), a power of two up to 1,048,576.
    pub fn new(window: &'a [C64]) -> Result<Self, DuctError> {
        let n = 2 * window.len().saturating_sub(1);
        if !n.is_power_of_two() || n > 1_048_576 {
            return Err(DuctError::BadParameter {
                what: "reflection window needs N/2 + 1 bins for power-of-two N in 2..=1048576",
            });
        }
        Ok(Self {
            window,
            fft: Fft::new(n),
            scratch: vec![Bin::default(); n],
            bins: vec![Bin::default(); n],
        })
    }

    /// Invert one response on the planned grid. The static limit passes
    /// unchanged. Nyquist has only a real degree of freedom. All internal
    /// bins are assigned on every call, so channels share no signal history.
    /// The caller supplies finite samples and checks the resulting taps.
    pub fn impulse_response(&mut self, response: &[C64]) -> Result<Vec<f64>, DuctError> {
        if response.len() != self.window.len() {
            return Err(DuctError::BadParameter {
                what: "duct response and reflection window must share a frequency grid",
            });
        }
        let n = self.bins.len();
        self.bins[0] = Bin::new(response[0].re, 0.0);
        for (k, z) in response.iter().enumerate().skip(1) {
            // Conjugate before applying the DFT window. Reversing these
            // operations would change the phase of every non-real window.
            let w = C64::new(z.re, -z.im) * self.window[k];
            if k == n / 2 {
                self.bins[k] = Bin::new(w.re, 0.0);
            } else {
                self.bins[k] = Bin::new(w.re, w.im);
                self.bins[n - k] = Bin::new(w.re, -w.im);
            }
        }
        self.fft.inverse(&mut self.bins, &mut self.scratch);
        Ok(self.bins.iter().map(|z| z.re).collect())
    }
}
