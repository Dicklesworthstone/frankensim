//! Transverse waves on a tensioned continuum in a surrounding fluid.
//! Examples include wire ropes, conveyor belts and drawn glass filaments.
//! Complex velocity transfer between sections of the same guide. The
//! time-domain impulse starts one integration step after the launch.
use std::f64::consts::PI;

pub const HISTORY: usize = 1024;
/// Positive-frequency bins of Z_f / (2 μ), in reciprocal seconds.
pub type Fluid = [(f64, f64); HISTORY / 2];

#[derive(Clone, Copy)]
pub struct Medium {
    pub bend: f64,
    pub tension_loss: f64,
    pub bending_loss: f64,
}

impl Medium {
    // sqrt(1 + 4 EIμ (ω/T)²), one in the flexible limit.
    fn stiffening(self, w: f64) -> f64 {
        (1. + 4. * self.bend * w * w).sqrt()
    }

    /// Time the energy of a wave at `w` rad/s takes over a span that the
    /// tension-only wave crosses in `seconds`. Bending makes it faster.
    pub fn crossing(self, seconds: f64, w: f64) -> f64 {
        let factor = self.stiffening(w);
        seconds * ((1. + factor) / 2.).sqrt() / factor
    }

    /// Amplitude loss in nepers over that span from the material alone.
    /// Loss factors η_T and η_B make both terms of μω² = Tk² + EI k⁴
    /// complex. To first order δk = -iω/(2 Q c_group) with
    /// 1/Q = (T k² η_T + EI k⁴ η_B)/(μω²), so a wave dies at the rate
    /// ω/2Q in time, for as long as its energy is under way.
    pub fn attenuation(self, seconds: f64, w: f64) -> f64 {
        let ratio = 2. / (1. + self.stiffening(w));
        let inv_q = ratio * self.tension_loss + (1. - ratio) * self.bending_loss;
        0.5 * w * inv_q * self.crossing(seconds, w)
    }

    // Exact travelling roots of μω² = Tk² + EI k⁴. Store EIμ/T² in bend.
    // Mansour, Woodhouse & Scavone (2016) Part 1, Eqs. 2, 6 and 7.
    pub fn propagation(self, seconds: f64, w: f64) -> (f64, f64) {
        let ratio = 2. / (1. + self.stiffening(w));
        let gain = (-self.attenuation(seconds, w)).exp();
        let (s, c) = (-w * seconds * ratio.sqrt()).sin_cos();
        (gain * c, gain * s)
    }

    fn spectrum(self, samples: f64, fluid: &Fluid, rate: f64) -> [(f64, f64); HISTORY] {
        // Inverse transform once per length. A smooth sampling guard
        // above 0.2 times the sample rate suppresses wraparound.
        let mut spectrum = [(0., 0.); HISTORY];
        for j in 0..HISTORY / 2 {
            let u = 2. * j as f64 / HISTORY as f64;
            let w = u * PI * rate;
            let (x, y) = self.propagation(samples / rate, w);
            // Perturb the propagating root by the fluid's distributed
            // mechanical impedance Zf. With exp(iwt-ikx), delta k is
            // -i Zf/(2 mu c_group). The imaginary load delays the wave.
            let time = self.crossing(samples / rate, w);
            let (drag, inertia) = fluid[j];
            let (s, c) = (-inertia * time).sin_cos();
            let attenuation = (-drag * time).exp();
            let (x, y) = (attenuation * (x * c - y * s), attenuation * (x * s + y * c));
            let window = (PI * (u - 0.4).max(0.) / 1.2).cos().powi(4);
            spectrum[j] = (x * window, y * window);
            if j > 0 {
                spectrum[HISTORY - j] = (x * window, -y * window);
            }
        }
        spectrum
    }

    pub fn transit(self, samples: f64, fluid: &Fluid, rate: f64) -> Vec<f64> {
        let mut spectrum = self.spectrum(samples, fluid, rate);
        Self::transform(&mut spectrum);
        // The receiver cannot see this step's outgoing wave. Retain the
        // physical precursor and a tail past the slow transverse arrival.
        let n = samples.ceil() as usize + 96;
        let h = &spectrum[1..=n];
        let dc: f64 = h.iter().map(|z| z.0).sum();
        assert!(
            (dc / HISTORY as f64 - 1.).abs() < 0.01,
            "unresolved path: {samples} steps"
        );
        // Truncation can give very short spans a small active reflection.
        // Check the resulting mechanical transmission on a 4x finer grid.
        let mut check = [(0., 0.); 4 * HISTORY];
        for (a, b) in check.iter_mut().zip(h) {
            a.0 = b.0;
        }
        Self::transform(&mut check);
        let peak = check
            .iter()
            .fold(dc * dc, |m, (x, y)| m.max(x * x + y * y))
            .sqrt();
        h.iter().map(|z| z.0 / peak).collect()
    }

    /// Fixed one-way span of 2 to 32 integration steps at the tension-only
    /// wave speed. Direct truncation of the inverse transform
    /// discards part of the precursor at the transmitting end. Solve for
    /// the *causal* polynomial instead. No material parameter is adjusted.
    ///
    /// Alternating direction method of multipliers (ADMM) splits the
    /// unit-disc constraint in frequency from support in time. Target
    /// sum |H-G|² / u⁴ for the continuum transfer G and
    /// normalized frequency u. This measures displacement error under a
    /// step in incident velocity. DC is a separate affine constraint.
    /// Equal penalty at the sampling guard (u=0.4). The fixed work budget
    /// is for setup only. Check the realized response before admitting it.
    pub fn short_span(
        self,
        samples: f64,
        fluid: &Fluid,
        rate: f64,
    ) -> Result<Vec<f64>, &'static str> {
        if !(2.0..=32.0).contains(&samples) {
            return Err("short span requires 2 to 32 transit steps");
        }
        if !rate.is_finite()
            || rate <= 0.
            || [self.bend, self.tension_loss, self.bending_loss]
                .iter()
                .any(|v| !v.is_finite() || *v < 0.)
            || fluid[0].1 != 0.
            || fluid
                .iter()
                .any(|&(r, x)| r < 0. || !r.is_finite() || !x.is_finite())
        {
            return Err("invalid rate, medium or fluid load");
        }
        let goal = self.spectrum(samples, fluid, rate);
        if goal.iter().any(|(x, y)| !x.is_finite() || !y.is_finite()) {
            return Err("nonfinite continuum transfer");
        }
        let n = samples.ceil() as usize + 16;
        let weight: [f64; HISTORY] = std::array::from_fn(|j| {
            let u = 2. * j.min(HISTORY - j) as f64 / HISTORY as f64;
            1. / (1. + (u / 0.4).powi(4))
        });
        let mut y = goal;
        let mut dual = [(0., 0.); HISTORY];
        let mut h = vec![0.; n];
        for _ in 0..512 {
            for j in 0..HISTORY {
                let (r, i) = (y[j].0 - dual[j].0, y[j].1 - dual[j].1);
                let re = r + weight[j] * (goal[j].0 - r);
                let im = i + weight[j] * (goal[j].1 - i);
                let norm = (re * re + im * im).sqrt().max(1.);
                dual[j].0 += re / norm;
                dual[j].1 += im / norm;
            }
            y = dual;
            Self::transform(&mut y);
            // Sample zero belongs to the local junction. Projection
            // onto the prescribed static response shifts all taps alike.
            for (a, z) in h.iter_mut().zip(&y[1..]) {
                *a = z.0 / HISTORY as f64;
            }
            let shift = (goal[0].0 - h.iter().sum::<f64>()) / n as f64;
            y.fill((0., 0.));
            for (a, z) in h.iter_mut().zip(&mut y[1..]) {
                *a += shift;
                z.0 = *a;
            }
            Self::transform(&mut y);
            for (z, d) in y.iter_mut().zip(&mut dual) {
                z.1 = -z.1;
                d.0 -= z.0;
                d.1 -= z.1;
            }
        }
        Self::constrain(&mut h, samples, goal[0].0);
        // Summing the rounded taps can exceed unity by an ulp. Leave
        // headroom for an n-term dot product in either summation order.
        let margin = n as f64 * f64::EPSILON * h.iter().map(|v| v.abs()).sum::<f64>();
        for tap in &mut h {
            *tap *= 1. - margin;
        }
        if (h.iter().sum::<f64>() - goal[0].0).abs() > 1e-13 {
            return Err("short span misses static transfer");
        }
        // Test the returned impulse including its one-step delay. This is
        // a finite grid through rate/16, not a continuum error certificate.
        y.fill((0., 0.));
        for (z, a) in y[1..].iter_mut().zip(&h) {
            z.0 = *a;
        }
        Self::transform(&mut y);
        for j in 0..=HISTORY / 16 {
            let error = (goal[j].0 - y[j].0).hypot(goal[j].1 + y[j].1);
            if !error.is_finite() || error >= 0.01 {
                return Err("short span misses continuum transfer");
            }
        }
        Ok(h)
    }

    // Scaling by the peak would bleed away static reactions at a support.
    // Factor out the DC zero instead. With c_k the autocorrelation of h,
    // |H(0)|² - |H(w)|² = 2(1-cos w) D(w), where
    // D = sum_k c_k (k + 2 sum_{j=1..k-1} (k-j) cos(j w)).
    fn constrain(h: &mut [f64], samples: f64, dc: f64) {
        let mut grid = [(0., 0.); HISTORY * 4];
        for k in 1..h.len() {
            let c: f64 = h[k..].iter().zip(h.iter()).map(|(a, b)| a * b).sum();
            for (j, z) in grid[..k].iter_mut().enumerate() {
                z.0 += (k - j) as f64 * c;
            }
        }
        // The minimum lies within π/M of a grid point. Taylor at that
        // minimum bounds the difference by half the curvature times dx².
        let curvature: f64 = grid[..h.len()]
            .iter()
            .enumerate()
            .map(|(j, z)| (j * j) as f64 * z.0.abs())
            .sum();
        let constant = grid[0].0;
        Self::transform(&mut grid);
        let min = grid
            .iter()
            .map(|z| 2. * z.0 - constant)
            .fold(f64::INFINITY, f64::min);
        let excess = (curvature * (PI / grid.len() as f64).powi(2) - min).max(0.);
        // |H| <= 1 + excess (1-cos w). A linear fractional delay
        // convolved with [1,2,1]/4 has magnitude <= 1 - (1-cos w)/2.
        // Mix just enough of that passive, equal-DC path to cancel excess.
        let mix = excess / (0.5 + excess);
        for tap in h.iter_mut() {
            *tap *= 1. - mix;
        }
        let start = samples.floor() as usize - 2;
        let t = samples.fract();
        for (tap, value) in h[start..].iter_mut().zip([1. - t, 2. - t, 1. + t, t]) {
            *tap += 0.25 * dc * mix * value;
        }
    }

    fn transform<const N: usize>(spectrum: &mut [(f64, f64); N]) {
        for i in 0..N {
            let j = i.reverse_bits() >> (usize::BITS - N.ilog2());
            if j > i {
                spectrum.swap(i, j);
            }
        }
        for level in 1..=N.ilog2() {
            let size = 1 << level;
            for j in 0..size / 2 {
                let (s, c) = (2. * PI * j as f64 / size as f64).sin_cos();
                for chunk in spectrum.chunks_exact_mut(size) {
                    let (a, b) = chunk[j];
                    let (x, y) = chunk[j + size / 2];
                    let (re, im) = (x * c - y * s, x * s + y * c);
                    chunk[j] = (a + re, b + im);
                    chunk[j + size / 2] = (a - re, b - im);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn response(h: &[f64], omega: f64) -> (f64, f64) {
        let (mut re, mut im) = (0., 0.);
        for (j, &tap) in h.iter().enumerate() {
            let (s, c) = (-omega * (j + 1) as f64).sin_cos();
            re += tap * c;
            im += tap * s;
        }
        (re, im)
    }

    #[test]
    fn g1_short_tensioned_conveyor_span_and_g0_no_amplification() {
        // Manufactured conveyor belt between two closely spaced rollers.
        // Compare with the positive root in k², including off-grid points.
        let (mu, tension, ei, rate) = (0.08_f64, 200., 0.0025, 2400.);
        let belt = Medium {
            bend: ei * mu / (tension * tension),
            tension_loss: 0.,
            bending_loss: 0.,
        };
        for length in [0.0784, 0.1175, 0.231] {
            let samples = rate * length * (mu / tension).sqrt();
            let h = belt
                .short_span(samples, &[(0., 0.); HISTORY / 2], rate)
                .unwrap();
            // A fixed support carries a constant load through repeated
            // reflections. Even a 0.01% loss per pass would erase it.
            assert!((h.iter().sum::<f64>() - 1.).abs() < 1e-13);
            for j in 0..=10007 {
                let omega = PI * j as f64 / 10007.;
                let (x, y) = response(&h, omega);
                assert!(
                    x.hypot(y) <= 1.,
                    "span {samples} bin {j} magnitude {}",
                    x.hypot(y)
                );
                if omega <= PI / 8. {
                    let k2 = ((tension.powi(2) + 4. * ei * mu * (rate * omega).powi(2)).sqrt()
                        - tension)
                        / (2. * ei);
                    let (s, c) = (-k2.sqrt() * length).sin_cos();
                    assert!((x - c).hypot(y - s) < 0.005);
                }
            }
        }
    }

    #[test]
    fn g1_lossy_belt_matches_the_complex_travelling_root() {
        // A steel-cored conveyor belt between rollers. Give both elastic
        // terms a complex modulus and solve the quadratic in k² itself:
        // 2 EI* k² = -T* + sqrt(T*² + 4 EI* μ ω²), then k, in (re, im).
        let (mu, tension, ei, length) = (6.5_f64, 9000., 480., 7.3);
        let (stretch, bend) = (0.004, 0.03);
        let belt = Medium {
            bend: ei * mu / (tension * tension),
            tension_loss: stretch,
            bending_loss: bend,
        };
        let root = |(x, y): (f64, f64)| {
            let r = x.hypot(y);
            (((r + x) / 2.).sqrt(), ((r - x) / 2.).sqrt().copysign(y))
        };
        let seconds = length * (mu / tension).sqrt();
        let mut furthest = 0_f64;
        for hz in [0.7, 4., 11., 29., 60.] {
            let w = 2. * PI * hz;
            let load = 4. * ei * mu * w * w;
            let (u, v) = root((
                tension * tension * (1. - stretch * stretch) + load,
                2. * tension * tension * stretch + load * bend,
            ));
            let (u, v) = (u - tension, v - tension * stretch);
            let scale = 2. * ei * (1. + bend * bend);
            let (k, loss) = root(((u + v * bend) / scale, (v - u * bend) / scale));
            assert!(loss <= 0.);
            let nepers = belt.attenuation(seconds, w);
            assert!((nepers / (-loss * length) - 1.).abs() < 1e-3, "{hz} Hz");
            let (x, y) = belt.propagation(seconds, w);
            assert!((x.hypot(y).ln() + nepers).abs() < 1e-12);
            // The realized phase is that of the lossless root.
            let (s, c) = (-k * length).sin_cos();
            assert!((x * c + y * s) / x.hypot(y) > 1. - 1e-4);
            // Charging the loss for the time of the slower tension wave
            // is wrong as soon as bending carries part of the load.
            furthest = furthest.max(seconds / belt.crossing(seconds, w));
        }
        assert!(furthest > 1.5);
    }

    #[test]
    fn g3_fluid_drag_survives_the_projection() {
        // On a perfectly flexible span the group and wave speeds agree.
        // Distributed drag therefore multiplies the transit by exp(-r t).
        let guide = Medium {
            bend: 0.,
            tension_loss: 0.,
            bending_loss: 0.,
        };
        let solve = |drag| guide.short_span(5.5, &[(drag, 0.); HISTORY / 2], 1000.);
        let dry = solve(0.).unwrap();
        let wet = solve(50.).unwrap();
        assert!((wet.iter().sum::<f64>() - (-0.275_f64).exp()).abs() < 1e-13);
        for omega in [0., 0.1, 0.3] {
            let (x, y) = response(&dry, omega);
            let (u, v) = response(&wet, omega);
            assert!((u.hypot(v) / x.hypot(y) - (-0.275_f64).exp()).abs() < 0.005);
        }
        // A reactive load delays the wave. Check phase, not just gain.
        let fluid =
            std::array::from_fn(|j| (50., 0.025 * 2. * PI * j as f64 * 1000. / HISTORY as f64));
        let loaded = guide.short_span(5.5, &fluid, 1000.).unwrap();
        let (x, y) = response(&loaded, 0.3);
        let (s, c) = (-0.3_f64 * 5.5 * 1.025).sin_cos();
        let g = (-0.275_f64).exp();
        assert!((x - g * c).hypot(y - g * s) < 0.005);
        assert!(solve(-1.).is_err());
        let unresolved = Medium { bend: 1e6, ..guide };
        assert!(
            unresolved
                .short_span(2., &[(0., 0.); HISTORY / 2], 1000.)
                .is_err()
        );
        assert!(
            guide
                .short_span(1.5, &[(0., 0.); HISTORY / 2], 1000.)
                .is_err()
        );
    }
}
