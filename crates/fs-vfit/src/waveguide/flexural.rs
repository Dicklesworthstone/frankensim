//! Long-wave propagation in tensioned cables, flexible shafts and conveyor
//! belts. For μω² = T k² + EI k⁴ the phase along a span of transit time t
//! in samples is t (w - β w³/2 + O(w⁵)), β = EI μ (rate/T)². A first-order
//! section contributes d w - (d³-d) w³/12. Return the *remaining* delay
//! to the transport owner after subtracting the N section delays.
use super::section::AllpassSection;
use crate::waveguide::WaveguideError;

/// Dimensionless flexural dispersion for a line at a given integration rate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Flexure(f64);

impl Flexure {
    /// # Errors
    /// Requires nonnegative bending rigidity, positive tension, linear
    /// density and integration rate, and a representable dispersion.
    pub fn new(
        ei_nm2: f64,
        tension_n: f64,
        kg_per_m: f64,
        rate_hz: f64,
    ) -> Result<Self, WaveguideError> {
        let beta = ei_nm2 * kg_per_m * (rate_hz / tension_n).powi(2);
        if ei_nm2 < 0.
            || !beta.is_finite()
            || [tension_n, kg_per_m, rate_hz]
                .iter()
                .any(|&x| x <= 0. || !x.is_finite())
            || (ei_nm2 > 0. && beta == 0.)
        {
            return Err(WaveguideError("invalid flexural properties"));
        }
        Ok(Self(beta))
    }
}

#[derive(Clone, Copy)]
struct Transit {
    section: AllpassSection,
    samples: f64,
    beta: Flexure,
    delay: f64,
}

/// Storage for one direction and one polarization. Coefficients may move
/// while their orthogonally normalized history stays in physical time.
#[derive(Clone)]
pub struct FlexuralTransit<const N: usize> {
    memory: [f64; N],
    transit: Option<Transit>,
}

impl<const N: usize> Default for FlexuralTransit<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> FlexuralTransit<N> {
    /// Quiescent, straight-through connection before the first tuning.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            memory: [0.; N],
            transit: None,
        }
    }

    /// Set the unbent transit time in samples and return the residual
    /// delay. This matches low-frequency phase through cubic order.
    ///
    /// # Errors
    /// Refuses an unresolved transit without modifying the previous path.
    pub fn tune(&mut self, samples: f64, beta: Flexure) -> Result<f64, WaveguideError> {
        if let Some(t) = self.transit
            && t.samples == samples
            && t.beta == beta
        {
            return Ok(samples - t.delay);
        }
        let target = 6. * beta.0 * samples / N as f64;
        if N == 0 || samples < N as f64 || !target.is_finite() {
            return Err(WaveguideError("insufficient or invalid transit time"));
        }
        let mut d = (target + 1.).cbrt();
        for _ in 0..4 {
            d -= (d * d * d - d - target) / (3. * d * d - 1.);
        }
        let delay = N as f64 * d;
        if !delay.is_finite() || delay > samples {
            return Err(WaveguideError("bending delay exceeds resolved span"));
        }
        let section = AllpassSection::from_delay(d)?;
        self.transit = Some(Transit {
            section,
            samples,
            beta,
            delay,
        });
        Ok(samples - delay)
    }

    /// Copy parameters only, for a return direction or another polarization.
    pub fn follow(&mut self, other: &Self) {
        self.transit = other.transit;
    }

    /// Transit already accounted for by the section cascade, in samples.
    #[must_use]
    pub fn delay(&self) -> f64 {
        self.transit.map_or(0., |t| t.delay)
    }

    /// Stored squared wave amplitudes. For velocity waves, multiply by
    /// line impedance and step duration to obtain energy in joules.
    #[must_use]
    pub fn storage(&self) -> f64 {
        self.memory.iter().map(|s| s * s).sum()
    }

    /// Propagate one finite wave sample.
    #[inline]
    pub fn pass(&mut self, mut x: f64) -> f64 {
        if let Some(t) = self.transit {
            for s in &mut self.memory {
                (x, *s) = t.section.scatter(x, *s);
            }
        }
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_conveyor_belt_phase_matches_the_travelling_root() {
        let beta = Flexure::new(0.006, 80., 0.3, 4000.).unwrap();
        let mut line = FlexuralTransit::<6>::new();
        let samples = 160.;
        let remaining = line.tune(samples, beta).unwrap();
        let w = std::f64::consts::TAU * 12. / 4000.;
        let root = (2. / (1. + (1. + 4. * beta.0 * w * w).sqrt())).sqrt();
        let mut quadrature = 0.;
        for i in 0..512 {
            let y = line.pass(f64::from(i == 0));
            quadrature += y * (w * (i as f64 + remaining - samples * root)).sin();
        }
        assert!(quadrature.abs() < 1e-5);
    }

    #[test]
    fn g0_failed_transit_preserves_dispersion_and_storage() {
        let beta = Flexure::new(0.1, 150., 0.25, 8000.).unwrap();
        let mut line = FlexuralTransit::<4>::new();
        line.tune(200., beta).unwrap();
        let transmitted = line.pass(2.);
        let delay = line.delay();
        assert!(line.tune(6., beta).is_err());
        assert_eq!(line.delay().to_bits(), delay.to_bits());
        assert!((transmitted.powi(2) + line.storage() - 4.).abs() < 1e-12);
        assert!(FlexuralTransit::<0>::new().tune(200., beta).is_err());
    }
}
