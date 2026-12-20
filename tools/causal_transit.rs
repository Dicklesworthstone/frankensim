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
    // Exact travelling roots of μω² = Tk² + EI k⁴. Store EIμ/T² in bend.
    // Mansour, Woodhouse & Scavone (2016) Part 1, Eqs. 2, 6 and 7.
    pub fn propagation(self, seconds: f64, w: f64) -> (f64, f64) {
        let ratio = 2. / (1. + (1. + 4. * self.bend * w * w).sqrt());
        let inv_q = ratio * self.tension_loss + (1. - ratio) * self.bending_loss;
        let gain = (-0.5 * seconds * w * inv_q).exp();
        let (s, c) = (-w * seconds * ratio.sqrt()).sin_cos();
        (gain * c, gain * s)
    }

    pub fn transit(self, samples: f64, fluid: &Fluid, rate: f64) -> Vec<f64> {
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
            let factor = (1. + 4. * self.bend * w * w).sqrt();
            let time = samples / rate * ((1. + factor) / 2.).sqrt() / factor;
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
