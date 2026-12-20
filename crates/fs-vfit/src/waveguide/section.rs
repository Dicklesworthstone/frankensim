//! Orthogonal scattering of one incident wave and one storage coordinate.
//! A rerouted or moving line retains the coordinate when its delay changes.
use crate::waveguide::WaveguideError;

/// Admitted first-order allpass. A zero coefficient delays one sample.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AllpassSection {
    a: f64,
    b: f64,
}

impl AllpassSection {
    /// Admit a stable allpass coefficient without allocating.
    ///
    /// # Errors
    /// Refuses a cancelled pole or an unrepresentable storage coefficient.
    pub fn new(a: f64) -> Result<Self, WaveguideError> {
        if !a.is_finite() || a.abs() >= 1.0 {
            return Err(WaveguideError(
                "allpass coefficient must be finite and strictly inside (-1,1)",
            ));
        }
        let b = fs_math::det::sqrt((1.0 - a) * (1.0 + a));
        if !b.is_finite() || b <= 0.0 {
            return Err(WaveguideError(
                "allpass scattering coefficient is not representable",
            ));
        }
        Ok(Self {
            a: if a == 0.0 { 0.0 } else { a },
            b,
        })
    }

    /// A one-sample shift with zero feedthrough.
    pub const UNIT_DELAY: Self = Self { a: 0., b: 1. };

    /// Set the zero-frequency group delay in samples. This form keeps
    /// one rounding order when a boundary moves between time steps.
    ///
    /// # Errors
    /// Rejects delays that approach a cancelled pole in machine arithmetic.
    pub fn from_delay(samples: f64) -> Result<Self, WaveguideError> {
        let a = (1. - samples) / (1. + samples);
        if !(samples > 0. && a.abs() < 1.) {
            return Err(WaveguideError("unresolved first-order group delay"));
        }
        Ok(Self {
            a,
            b: (1. - a * a).sqrt(),
        })
    }

    /// Direct feedthrough of this section.
    #[must_use]
    pub const fn coefficient(&self) -> f64 {
        self.a
    }

    /// Return (transmitted wave, next memory) without committing either.
    /// Both inputs use the same wave normalization. Their squared norm is
    /// preserved even when the caller changes delay between steps.
    #[inline]
    #[must_use]
    pub fn scatter(self, input: f64, state: f64) -> (f64, f64) {
        (
            self.a * input + self.b * state,
            self.b * input - self.a * state,
        )
    }
}
