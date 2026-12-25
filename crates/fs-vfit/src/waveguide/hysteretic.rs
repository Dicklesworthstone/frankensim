//! Real-time loss of travelling bending waves in a tensioned member whose
//! material turns a fixed share of its elastic energy into heat in every
//! cycle: a conveyor belt, a hoist rope, a drawn tape. The law is
//! `causal_transit::Medium::attenuation`. That module solves one long
//! response per length offline. Here a symmetric kernel of N pairs applies
//! the attenuation alone, for a length that moves while waves are under
//! way. Transport and dispersion stay with the delay line and with
//! `FlexuralTransit`.
//!
//! Take the cosine coefficients of exp(-loss), keep N pairs and put the
//! remainder on the last, so that a static load passes unchanged. The
//! kernel does not resolve a loss that is linear in frequency below about
//! 1/N rad per step. A caller that needs it for the lowest mode keeps that
//! share in the reflection of an end.
use super::causal_transit::Medium;
use crate::waveguide::WaveguideError;
use std::f64::consts::PI;

/// Lengths tabulated between the shortest and the longest path.
const LENGTHS: usize = 17;
const LAUNCHES: usize = 64;
const GRID: usize = 1024;

/// Attenuation along one path, in one direction and one polarization.
#[derive(Clone)]
pub struct HystereticTransit<const N: usize> {
    table: [[f64; N]; LENGTHS],
    ends: [f64; 2],
    side: [f64; N],
    launch: [f64; LAUNCHES],
    head: usize,
}

impl<const N: usize> HystereticTransit<N> {
    /// Paths of `shortest` to `longest` steps at the tension-only wave
    /// speed, `rate` steps per second. Prepared at the longest.
    ///
    /// # Errors
    /// Refuses an active or nonfinite medium, an empty range and a kernel
    /// outside 2 to 31 pairs.
    pub fn new(
        medium: Medium,
        rate: f64,
        [shortest, longest]: [f64; 2],
    ) -> Result<Self, WaveguideError> {
        if !(2..LAUNCHES / 2).contains(&N)
            || shortest <= 0.
            || longest < shortest
            || rate <= 0.
            || [shortest, longest, rate].iter().any(|v| !v.is_finite())
            || [medium.bend, medium.tension_loss, medium.bending_loss]
                .iter()
                .any(|&v| !v.is_finite() || v < 0.)
        {
            return Err(WaveguideError("invalid lossy path"));
        }
        let mut table = [[0.; N]; LENGTHS];
        for (i, sides) in table.iter_mut().enumerate() {
            let part = i as f64 / (LENGTHS - 1) as f64;
            let samples = shortest + (longest - shortest) * part;
            *sides = Self::sides(medium, samples / rate, rate)?;
        }
        Ok(Self {
            side: table[LENGTHS - 1],
            table,
            ends: [shortest, longest],
            launch: [0.; LAUNCHES],
            head: 0,
        })
    }

    fn sides(medium: Medium, seconds: f64, rate: f64) -> Result<[f64; N], WaveguideError> {
        let mut h = [0.; N];
        let mut centre = 0.;
        for j in 0..=GRID {
            let w = PI * j as f64 / GRID as f64;
            let end = if j % GRID == 0 { 0.5 } else { 1. };
            let gain = end / GRID as f64 * (-medium.attenuation(seconds, w * rate)).exp();
            centre += gain;
            let x = w.cos();
            let (mut before, mut now) = (1., x);
            for v in &mut h {
                *v += gain * now;
                (before, now) = (now, 2. * x * now - before);
            }
        }
        h[N - 1] += 0.5 * (1. - centre) - h.iter().sum::<f64>();
        // 1 - G = (1 - cos w) D with D = 2 sum_n h_n F_n, where
        // F_n = (1 - cos nw)/(1 - cos w) obeys F_n+1 = 2 cos w F_n
        // - F_n-1 + 2. D >= 0 everywhere means that no wave gains energy.
        let (mut least, mut most, mut reach) = (f64::INFINITY, 0_f64, 0_f64);
        for j in 0..=GRID {
            let x = (PI * j as f64 / GRID as f64).cos();
            let (mut before, mut now, mut d) = (0., 1., 0.);
            for v in &h {
                d += 2. * v * now;
                (before, now) = (now, 2. * x * now - before + 2.);
            }
            least = least.min(d);
            most = most.max(d.abs());
            reach = reach.max((1. - x) * d);
        }
        // Bernstein: |D''| <= N² max|D|. The minimum of D lies within half
        // a grid step of a sample, where its slope vanishes.
        let between = 0.5 * (N as f64 * PI / (2 * GRID) as f64).powi(2) * most;
        let excess = (between - least).max(0.);
        if !excess.is_finite() || reach > 1.5 {
            return Err(WaveguideError("unresolved attenuation"));
        }
        // [1, 2, 1]/4 has the same static transfer and D = 1/2. Mix in
        // just enough of it.
        let mix = excess / (0.5 + excess);
        for v in &mut h {
            *v *= 1. - mix;
        }
        h[0] += 0.25 * mix;
        Ok(h)
    }

    /// Follow a moving end. Between two tabulated lengths the kernel is
    /// their weighted mean, which gains no energy if neither does.
    pub fn prepare(&mut self, samples: f64) {
        let [a, b] = self.ends;
        let u = if b > a {
            ((samples - a) / (b - a)).clamp(0., 1.) * (LENGTHS - 1) as f64
        } else {
            0.
        };
        let i = (u as usize).min(LENGTHS - 2);
        let t = u - i as f64;
        for (n, v) in self.side.iter_mut().enumerate() {
            *v = (1. - t) * self.table[i][n] + t * self.table[i + 1][n];
        }
    }

    /// Take this step's wave and return the attenuated wave of N steps
    /// ago. The caller counts those steps once in the transit time.
    #[inline]
    pub fn transmit(&mut self, y: f64) -> f64 {
        self.launch[self.head] = y;
        let at = self.head + LAUNCHES - N;
        self.head = (self.head + 1) % LAUNCHES;
        let read = |j: usize| self.launch[j % LAUNCHES];
        let middle = read(at);
        let mut value = middle;
        // Differences from the middle leave a static load untouched.
        for (n, v) in (1..).zip(&self.side) {
            value += v * ((read(at + n) - middle) + (read(at - n) - middle));
        }
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: f64 = 8000.;

    // A hoist rope of 2.1 kg/m under 40 kN, up to 25 m of it paid out.
    // Bending in the strands loses far more than stretching them.
    fn rope() -> (Medium, impl Fn(f64) -> f64) {
        let (mu, tension, ei) = (2.1_f64, 40_000_f64, 40.);
        let medium = Medium {
            bend: ei * mu / (tension * tension),
            tension_loss: 0.0004,
            bending_loss: 0.02,
        };
        (medium, move |metres| 2. * metres * (mu / tension).sqrt())
    }

    fn gain(path: &HystereticTransit<24>, w: f64) -> f64 {
        let sum: f64 = (1..)
            .zip(&path.side)
            .map(|(n, v)| 2. * v * ((n as f64 * w).cos() - 1.))
            .sum();
        1. + sum
    }

    #[test]
    fn g1_hoist_rope_loses_what_its_strands_lose() {
        let (medium, seconds) = rope();
        let ends = [9., 25.].map(|m| seconds(m) * RATE);
        let mut path = HystereticTransit::<24>::new(medium, RATE, ends).unwrap();
        for metres in [25., 17.3, 9.] {
            path.prepare(seconds(metres) * RATE);
            for w in [0.05, 0.1, 0.2, 0.35, 0.5, 0.8] {
                let expected = (-medium.attenuation(seconds(metres), w * RATE)).exp();
                assert!((gain(&path, w) - expected).abs() < 0.015, "{metres} m, {w}");
                // The running filter does what its spectrum says, and
                // returns the wave of 24 steps ago.
                let mut worst = 0_f64;
                for t in 0..400 {
                    let y = path.transmit((t as f64 * w).sin());
                    if t >= 64 {
                        let wave = ((t - 24) as f64 * w).sin();
                        worst = worst.max((y - gain(&path, w) * wave).abs());
                    }
                }
                assert!(worst < 1e-12);
            }
        }
        // The same waves on a rope a third as long keep much more. The
        // check above would reject a path of the wrong length.
        path.prepare(ends[0]);
        let far = (-medium.attenuation(seconds(25.), 0.35 * RATE)).exp();
        assert!(gain(&path, 0.35) - far > 0.15);
    }

    #[test]
    fn g0_static_load_passes_and_no_wave_gains() {
        let (medium, seconds) = rope();
        let lossless = Medium {
            tension_loss: 0.,
            bending_loss: 0.,
            ..medium
        };
        let steel = Medium {
            tension_loss: 0.001,
            bending_loss: 0.001,
            ..medium
        };
        for material in [medium, steel, lossless] {
            let ends = [3., 25.].map(|m| seconds(m) * RATE);
            let mut path = HystereticTransit::<24>::new(material, RATE, ends).unwrap();
            for i in 0..=40 {
                path.prepare(ends[0] + (ends[1] - ends[0]) * i as f64 / 40.);
                for j in 0..=2003 {
                    let g = gain(&path, PI * j as f64 / 2003.);
                    assert!((-1. ..=1. + 1e-15).contains(&g));
                }
            }
            let mut held = 0.;
            for _ in 0..256 {
                held = path.transmit(0.37);
            }
            assert_eq!(held, 0.37);
        }
    }

    #[test]
    fn g0_active_and_empty_paths_are_refused() {
        let (medium, _) = rope();
        let active = Medium {
            bending_loss: -0.01,
            ..medium
        };
        assert!(HystereticTransit::<24>::new(active, RATE, [40., 90.]).is_err());
        assert!(HystereticTransit::<24>::new(medium, RATE, [90., 40.]).is_err());
        assert!(HystereticTransit::<24>::new(medium, RATE, [0., 40.]).is_err());
        assert!(HystereticTransit::<32>::new(medium, RATE, [40., 90.]).is_err());
    }
}
