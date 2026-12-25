//! One direction of a tensioned member between moving stations.
//! Examples include a towed cable in water, a translating belt at a
//! guide and torsional waves along a shaft. A second direction can
//! share the transfer functions while retaining its own wave history.
//! Offline only. New distances may allocate and solve a sampled transfer.

use super::causal_transit::{Fluid, HISTORY, Medium};
use crate::waveguide::WaveguideError;
use std::{
    f64::consts::PI,
    sync::{Arc, OnceLock},
};

const GRID: f64 = 8.;

#[derive(Default)]
struct Responses {
    fixed: OnceLock<Vec<f64>>,
    moving: OnceLock<Vec<OnceLock<Vec<f64>>>>,
}

/// At zero rigidity the loss input describes attenuation per reference
/// cycle. At nonzero rigidity the transfer follows the complex travelling
/// root, including any distributed fluid impedance.
#[derive(Clone)]
pub struct LoadedSpan {
    line: [f64; 2 * HISTORY],
    head: usize,
    started: bool,
    medium: Medium,
    fluid: Arc<Fluid>,
    nominal: f64,
    rate: f64,
    responses: Arc<Responses>,
    attenuation: f64,
}

impl LoadedSpan {
    /// Supply time of flight in samples, wave speed in m/s, EI/T in m²,
    /// dimensionless axial and bending loss factors, transit as a fraction
    /// of the reference period for the flexible limit, and steps per second.
    /// Long round trips must be split before propagation.
    ///
    /// # Errors
    /// Admits finite material parameters and at most two 900-step legs.
    pub fn new(
        time: f64,
        speed: f64,
        ei_t: f64,
        [eta, eta_b]: [f64; 2],
        cycles: f64,
        rate: f64,
    ) -> Result<Self, WaveguideError> {
        let bend = ei_t / speed.powi(2);
        if !(0.0..1800.).contains(&time)
            || speed <= 0.
            || rate <= 0.
            || [speed, rate, ei_t, bend, eta, eta_b, cycles]
                .iter()
                .any(|&v| !v.is_finite() || v < 0.)
        {
            return Err(WaveguideError("invalid characteristic span"));
        }
        Ok(Self {
            line: [0.; 2 * HISTORY],
            head: 0,
            started: false,
            nominal: time,
            rate,
            fluid: Arc::new([(0., 0.); HISTORY / 2]),
            responses: Arc::default(),
            medium: Medium {
                bend,
                tension_loss: eta,
                bending_loss: eta_b,
            },
            attenuation: (-PI * eta * cycles).exp(),
        })
    }

    /// Unshortened flight time in steps.
    #[must_use]
    pub fn nominal(&self) -> f64 {
        self.nominal
    }

    /// Most recent unfiltered launch. In the sub-step limit the
    /// current wave must also be solved at the ports.
    #[must_use]
    pub fn last_launch(&self) -> f64 {
        self.line[self.head]
    }

    /// Reference attenuation in the nondispersive limit.
    #[must_use]
    pub fn transmission(&self) -> f64 {
        self.attenuation
    }

    fn unprepared(&self) -> bool {
        !self.started
            && self.responses.fixed.get().is_none()
            && self.responses.moving.get().is_none()
    }

    /// Attach distributed drag and added mass before preparation.
    /// A cloned path can enter a different medium without sharing its
    /// response with the original path.
    ///
    /// # Errors
    /// Rejects active paths, nonfinite loads and negative resistance.
    pub fn immerse(&mut self, fluid: Arc<Fluid>) -> Result<(), WaveguideError> {
        if !self.unprepared()
            || fluid
                .iter()
                .any(|&(r, x)| !r.is_finite() || r < 0. || !x.is_finite())
        {
            return Err(WaveguideError("invalid fluid or already prepared span"));
        }
        self.fluid = fluid;
        self.responses = Arc::default();
        Ok(())
    }

    /// Divide a resting round trip into two reciprocal one-way paths.
    ///
    /// # Errors
    /// Refuses unresolved or active spans before mutating either leg.
    pub fn split_return(&mut self) -> Result<Self, WaveguideError> {
        if !self.unprepared() || !(4.0..1800.).contains(&self.nominal) {
            return Err(WaveguideError("unresolved or active terminal span"));
        }
        self.nominal *= 0.5;
        self.attenuation = self.attenuation.sqrt();
        self.responses = Arc::default();
        Ok(self.clone())
    }

    /// Prepare one short, fixed dispersive response in both directions.
    /// Longer spans and the flexible limit already use their native paths.
    ///
    /// # Errors
    /// Refuses mismatched or active spans and unresolved short transfers.
    pub fn prepare_pair(&self, reverse: &Self) -> Result<(), WaveguideError> {
        if !self.unprepared()
            || !reverse.unprepared()
            || self.nominal != reverse.nominal
            || self.rate != reverse.rate
            || self.medium.bend != reverse.medium.bend
            || self.medium.tension_loss != reverse.medium.tension_loss
            || self.medium.bending_loss != reverse.medium.bending_loss
            || self.attenuation != reverse.attenuation
            || self.fluid != reverse.fluid
        {
            return Err(WaveguideError("incompatible reciprocal spans"));
        }
        if self.medium.bend > 0. && self.nominal <= 32. {
            let h = self
                .medium
                .short_span(self.nominal, &self.fluid, self.rate)
                .map_err(WaveguideError)?;
            if !Arc::ptr_eq(&self.responses, &reverse.responses) {
                reverse.responses.fixed.set(h.clone()).unwrap();
            }
            self.responses.fixed.set(h).unwrap();
        }
        Ok(())
    }

    /// Incident velocity wave in m/s. Moving stations interpolate nearby
    /// physical solutions at one eighth of a time step spacing. The caller
    /// accounts for work at the moving constraint.
    ///
    /// # Panics
    /// Requires a resolved time in [2, 900) steps (1 for flexible lines),
    /// within the nominal span for a moving dispersive station. The
    /// sampled continuum must fit the causal transit history.
    #[must_use]
    pub fn read(&self, samples: f64) -> f64 {
        let line = &self.line[self.head..self.head + HISTORY];
        // Below two steps cubic interpolation would need the present launch.
        if self.medium.bend == 0. && (1.0..2.).contains(&samples) {
            return self.attenuation * (line[0] + (samples - 1.) * (line[1] - line[0]));
        }
        assert!((2.0..900.).contains(&samples), "path outside delay budget");
        if self.medium.bend == 0. {
            // Non-dispersive torsion and the analytic flexible-string limit.
            let n = samples as usize;
            let t = samples - n as f64;
            let (y, z) = (line[n - 1], line[n]);
            let left = line[n - 2] - 2. * y + z;
            let right = y - 2. * z + line[n + 1];
            let curve = t * (t - 1.) / 6. * ((2. - t) * left + (1. + t) * right);
            return self.attenuation * (y + t * (z - y) + curve);
        }
        let convolve = |h: &[f64]| {
            let mut sums = [0.; 4];
            for (a, b) in line.chunks_exact(4).zip(h.chunks_exact(4)) {
                for j in 0..4 {
                    sums[j] += a[j] * b[j];
                }
            }
            let mut total = sums.iter().sum::<f64>();
            for k in h.len() / 4 * 4..h.len() {
                total += line[k] * h[k];
            }
            total
        };
        if samples == self.nominal {
            return convolve(
                self.responses
                    .fixed
                    .get_or_init(|| self.medium.transit(samples, &self.fluid, self.rate)),
            );
        }
        let grid = self
            .responses
            .moving
            .get_or_init(|| vec![OnceLock::new(); (self.nominal * GRID).ceil() as usize + 2]);
        let value = |index: usize| {
            convolve(grid[index].get_or_init(|| {
                self.medium
                    .transit(index as f64 / GRID, &self.fluid, self.rate)
            }))
        };
        let u = samples * GRID;
        let i = u as usize;
        let a = value(i);
        a + (u - i as f64) * (value(i + 1) - a)
    }

    /// Launch a velocity wave in m/s after solving the port.
    pub fn push(&mut self, x: f64) {
        self.started = true;
        self.head = (self.head + HISTORY - 1) % HISTORY;
        self.line[self.head] = x;
        self.line[self.head + HISTORY] = x;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_damped_belt_between_two_guide_rollers() {
        // A 1.1 m trip at 100 m/s. Steady transport across the two
        // half-spans has gain exp(-r t) at zero frequency.
        let mut a = LoadedSpan::new(11., 100., 1e-8, [0., 0.], 1., 1000.).unwrap();
        a.immerse(Arc::new([(50., 0.); HISTORY / 2])).unwrap();
        let mut b = a.split_return().unwrap();
        a.prepare_pair(&b).unwrap();
        assert!(a.split_return().is_err());
        for _ in 0..2 * HISTORY {
            b.push(a.read(a.nominal()));
            a.push(1.);
        }
        assert!((b.read(b.nominal()) - (-0.55_f64).exp()).abs() < 1e-12);
        assert!(b.immerse(Arc::new([(0., 0.); HISTORY / 2])).is_err());
    }

    #[test]
    fn g3_tow_line_has_separate_wet_and_dry_arrivals() {
        let mut dry = LoadedSpan::new(80., 100., 1e-8, [0., 0.], 1., 1000.).unwrap();
        let mut wet = dry.clone();
        let added =
            std::array::from_fn(|j| (0., 0.025 * 2. * PI * j as f64 * 1000. / HISTORY as f64));
        wet.immerse(Arc::new(added)).unwrap();
        assert!(wet.prepare_pair(&dry).is_err());
        // A ramp measures the first moment in steps at each station.
        for span in [&mut dry, &mut wet] {
            span.push(1.);
            for _ in 1..HISTORY {
                span.push(span.last_launch() + 1.);
            }
        }
        for delay in [80., 71.375, 66.06] {
            let extra = dry.read(delay) - wet.read(delay);
            assert!(
                (extra - 0.025 * delay).abs() < 0.01,
                "arrival shift {extra}"
            );
        }
    }
}
