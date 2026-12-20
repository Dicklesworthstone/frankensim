//! Bidirectional short section between two force ports. A bearing on a
//! shaft, two rollers on a belt and a clamp on a suspension line can
//! each transmit a load to the next port in less than a time step.
use super::section::AllpassSection;
use crate::waveguide::WaveguideError;

/// Exact integer transport and lossless fractional storage. The two
/// ports use the same characteristic impedance. Index 0 corresponds
/// to the same port in the incoming, applied and outgoing arrays.
#[derive(Clone, Debug)]
pub struct ShortSpan<const CAP: usize> {
    delay: f64,
    queue: [[f64; 2]; CAP],
    slot: usize,
    section: Option<AllpassSection>,
    state: [f64; 2],
}

impl<const CAP: usize> ShortSpan<CAP> {
    /// Prepare a quiescent section with a one-way delay in samples.
    ///
    /// # Errors
    /// Refuses negative, nonfinite, out-of-budget or unresolved delays.
    pub fn new(delay: f64) -> Result<Self, WaveguideError> {
        if !delay.is_finite() || delay < 0. || delay.floor() > CAP as f64 {
            return Err(WaveguideError("short transit exceeds its storage budget"));
        }
        let section = (delay.fract() != 0.)
            .then(|| AllpassSection::from_delay(delay.fract()))
            .transpose()?;
        Ok(Self {
            delay,
            queue: [[0.; 2]; CAP],
            slot: 0,
            section,
            state: [0.; 2],
        })
    }

    /// Nominal travel in integration steps.
    #[must_use]
    pub const fn delay(&self) -> f64 {
        self.delay
    }

    /// Same-step transmission into the opposite port. Include this
    /// in both off-diagonals of a simultaneous contact solve.
    #[must_use]
    pub fn direct(&self) -> f64 {
        if self.delay < 1. {
            self.section.map_or(1., |s| s.coefficient())
        } else {
            0.
        }
    }

    /// Predict transmitted velocity waves in m/s without moving storage.
    #[inline]
    #[must_use]
    pub fn incoming(&self, outside: [f64; 2]) -> [f64; 2] {
        let x = if self.delay < 1. {
            outside
        } else {
            self.queue[self.slot]
        };
        std::array::from_fn(|i| {
            self.section
                .map_or(x[1 - i], |s| s.scatter(x[1 - i], self.state[1 - i]).0)
        })
    }

    /// Accept incident waves and applied velocity jumps F/(2Z), both
    /// in m/s. Return outgoing waves. The work at each end is force
    /// times the sum of incident and outgoing velocities times dt.
    #[inline]
    pub fn scatter(&mut self, outside: [f64; 2], jump: [f64; 2]) -> [f64; 2] {
        let mut x = [outside[0] + jump[0], outside[1] + jump[1]];
        let back = self.incoming(x);
        let n = self.delay as usize;
        if n > 0 {
            std::mem::swap(&mut x, &mut self.queue[self.slot]);
            self.slot += 1;
            if self.slot == n {
                self.slot = 0;
            }
        }
        if let Some(section) = self.section {
            self.state = std::array::from_fn(|i| section.scatter(x[i], self.state[i]).1);
        }
        [back[0] + jump[0], back[1] + jump[1]]
    }

    /// Squared-wave storage on both legs. Multiply by Z dt for joules
    /// when the wave variable is a velocity.
    #[must_use]
    pub fn storage(&self) -> f64 {
        let norm = |v: [f64; 2]| v[0] * v[0] + v[1] * v[1];
        norm(self.state)
            + self.queue[..self.delay as usize]
                .iter()
                .copied()
                .map(norm)
                .sum::<f64>()
    }
}

#[cfg(test)]
mod tests {
    use super::ShortSpan;

    #[test]
    fn g1_two_belt_rollers_share_the_short_path_mobility() {
        let mut span = ShortSpan::<0>::new(0.25).unwrap();
        let z = 8.;
        let first = span.scatter([0.; 2], [2. / (2. * z), 0.]);
        assert_eq!(first, [0.125, 0.075]);
        assert!((span.incoming([0.; 2])[1] - 0.08).abs() < 1e-15);
        assert!(ShortSpan::<0>::new(1.).is_err());
        assert!(ShortSpan::<8>::new(9.).is_err());
        assert!(ShortSpan::<8>::new(f64::NAN).is_err());
    }

    #[test]
    fn g0_span_balances_work_including_simultaneous_force_inputs() {
        for delay in [0., 0.13, 0.341, 1., 2.5, 4.68, 8.] {
            let mut span = ShortSpan::<8>::new(delay).unwrap();
            let norm = |v: [f64; 2]| v[0] * v[0] + v[1] * v[1];
            let z = 1.42;
            for i in 0..2000 {
                let t = i as f64;
                let wave = [t.sin(), (2.7 * t).cos()];
                let f = [(0.2 * t).cos(), (0.3 * t).sin()];
                let prev = span.storage();
                let out = span.scatter(wave, f.map(|x| x / (2. * z)));
                let power = f[0] * (wave[0] + out[0]) + f[1] * (wave[1] + out[1]);
                let balance = z * (span.storage() - prev + norm(out) - norm(wave));
                assert!((power - balance).abs() < 1e-13);
            }
        }
    }
}
