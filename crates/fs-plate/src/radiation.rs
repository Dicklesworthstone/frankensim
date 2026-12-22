//! Retarded pressure of a prescribed flat surface in an infinite rigid baffle.
//! Positions are in a local frame with the fluid at z > 0. Outward acceleration
//! is positive. There is no reflected field, fluid backreaction or rim diffraction.

use fs_math::{dd::Dd, det};
use std::collections::BTreeMap;
use std::f64::consts::TAU;

/// Maximum number of independent source coordinates per point.
pub const MAX_INPUTS: usize = 128;
/// Maximum number of retained frames per coordinate.
pub const MAX_HISTORY: usize = 32_768;
/// Maximum number of spatial quadrature points per receiver.
pub const MAX_PATCHES: usize = 120_000;

/// Accumulate signed contributions to a delayed linear observation. A
/// coefficient can be much smaller than any of the terms that produce it.
/// Keep both product and sum residuals until a delay row is complete.
#[derive(Default)]
pub struct DelayedProjection {
    rows: BTreeMap<usize, Vec<Dd>>,
    channels: usize,
    refused: bool,
}

impl DelayedProjection {
    /// Add the product of a physical gain, interpolation weight and shape.
    /// Invalid terms invalidate the whole projection at [Self::finish].
    pub fn add(&mut self, delay: usize, gain: f64, weight: f64, shapes: &[f64]) {
        self.add_scaled(delay, Dd::from_f64(gain) * Dd::from_f64(weight), shapes);
    }

    /// Add a scale that already carries the low word of a quadrature product.
    pub fn add_scaled(&mut self, delay: usize, scale: Dd, shapes: &[f64]) {
        if self.refused
            || delay >= MAX_HISTORY
            || !(1..=MAX_INPUTS).contains(&shapes.len())
            || (self.channels != 0 && self.channels != shapes.len())
        {
            self.refused = true;
            return;
        }
        self.channels = shapes.len();
        let row = self
            .rows
            .entry(delay)
            .or_insert_with(|| vec![Dd::ZERO; shapes.len()]);
        for (value, &shape) in row.iter_mut().zip(shapes) {
            *value = *value + scale * Dd::from_f64(shape);
        }
    }

    /// Return one row per delay, in increasing order, retaining exact zeros.
    ///
    /// # Errors
    /// Refuses inconsistent widths, empty or oversized support and overflow.
    pub fn finish(self) -> Result<Vec<(usize, Vec<f64>)>, String> {
        if self.refused {
            return Err("inconsistent or oversized delayed projection".into());
        }
        if self.rows.is_empty() {
            return Err("empty Rayleigh radiation kernel".into());
        }
        self.rows
            .into_iter()
            .map(|(delay, row)| {
                let weights = row
                    .into_iter()
                    .map(|v| {
                        let weight = v.to_f64();
                        if v.hi.is_finite() && v.lo.is_finite() && weight.is_finite() {
                            Ok(weight)
                        } else {
                            Err("Rayleigh radiation kernel overflow")
                        }
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok((delay, weights))
            })
            .collect()
    }
}

/// One quadrature point with a borrowed row of signed normal-motion coefficients.
pub struct Patch<'a> {
    /// Physical position [m] in the z = 0 plane.
    pub position_m: [f64; 3],
    /// Physical integration area [m²].
    pub area_m2: f64,
    /// Normal acceleration per unit source acceleration, in source order.
    pub shapes: &'a [f64],
}

/// Fixed observation point and nondispersive fluid at the output clock.
#[derive(Clone, Copy, Debug)]
pub struct RayleighReceiver {
    /// Position [m] relative to the same plane as the supplied patches.
    pub position_m: [f64; 3],
    /// Fluid density [kg/m³].
    pub density_kg_m3: f64,
    /// Propagation speed [m/s].
    pub sound_speed_m_s: f64,
    /// Rate of the acceleration history [Hz].
    pub rate_hz: u32,
}

/// Causal weights taking normal patch acceleration and velocity to Pa.
/// The second bank is empty for a pure pressure observation.
pub struct RayleighKernels {
    /// Radiating term, indexed by delay in output frames.
    pub acceleration: Vec<(usize, Vec<f64>)>,
    /// Reactive term, on the same clock and spatial basis.
    pub velocity: Vec<(usize, Vec<f64>)>,
}

impl RayleighReceiver {
    /// Delay [frames] and two gains [Pa per m/s², Pa per m/s] for one patch.
    /// For a unit front axis pointing toward a source, the capsule measures
    /// α p − (1−α) ρ c (front · u). The radial particle velocity u includes
    /// both a travelling term and the local 1/r² term.
    ///
    /// # Errors
    /// Refuses an invalid fraction, non-unit axis, singular or nonfinite path.
    pub fn first_order_path(
        self,
        source_m: [f64; 3],
        area_m2: f64,
        alpha: f64,
        front: [f64; 3],
    ) -> Result<(f64, f64, f64), String> {
        let delta: [f64; 3] = std::array::from_fn(|i| self.position_m[i] - source_m[i]);
        let r = det::sqrt(delta.iter().map(|x| x * x).sum());
        let delay = r * f64::from(self.rate_hz) / self.sound_speed_m_s;
        let gain = self.density_kg_m3 * area_m2 / (TAU * r);
        if !(delay.is_finite()
            && delay > 0.
            && gain.is_finite()
            && area_m2 > 0.
            && self.density_kg_m3 > 0.
            && (0.0..=1.0).contains(&alpha)
            && (det::sqrt(front.iter().map(|x| x * x).sum()) - 1.).abs() <= 1e-12)
        {
            return Err("invalid first-order Rayleigh path or pickup".into());
        }
        if alpha == 1.0 {
            return Ok((delay, gain, 0.));
        }
        let cosine = (0..3).map(|i| front[i] * delta[i] / r).sum::<f64>();
        let a = gain * (alpha - (1. - alpha) * cosine);
        let v = -gain * (1. - alpha) * self.sound_speed_m_s * cosine / r;
        if !a.is_finite() || !v.is_finite() {
            return Err("first-order Rayleigh gain overflow".into());
        }
        Ok((delay, a, v))
    }

    /// Each patch contributes ρ A / (2πr) times the normal acceleration
    /// retarded by r/c. Linear interpolation preserves the sum and first
    /// moment of the impulse. The caller controls spatial resolution,
    /// acceleration bandwidth and the medium's range of validity.
    ///
    /// # Errors
    /// Requires positive fluid properties, a receiver above the plane,
    /// finite real shapes on positive areas and delays that fit the history.
    /// Cancellation between 256-patch tiles publishes no partial result.
    pub fn acceleration_kernel<'a>(
        self,
        inputs: usize,
        patches: impl ExactSizeIterator<Item = Patch<'a>>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<Vec<(usize, Vec<f64>)>, String> {
        self.first_order_kernel(inputs, patches, 1., [0., 0., 1.], cancelled)
            .map(|k| k.acceleration)
    }

    /// Project a first-order receiver onto signed patch shapes. Supply both
    /// acceleration and velocity at the same physical instant.
    ///
    /// # Errors
    /// Applies the geometry and clock limits of [Self::acceleration_kernel]
    /// and the pickup requirements of [Self::first_order_path].
    pub fn first_order_kernel<'a>(
        self,
        inputs: usize,
        patches: impl ExactSizeIterator<Item = Patch<'a>>,
        alpha: f64,
        front: [f64; 3],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<RayleighKernels, String> {
        if !(1..=MAX_INPUTS).contains(&inputs)
            || !(1..=MAX_PATCHES).contains(&patches.len())
            || self.rate_hz == 0
            || self.position_m.iter().any(|x| !x.is_finite())
            || self.position_m[2] <= 0.
            || !self.density_kg_m3.is_finite()
            || self.density_kg_m3 <= 0.
            || !self.sound_speed_m_s.is_finite()
            || self.sound_speed_m_s <= 0.
        {
            return Err("invalid baffled receiver, fluid or source dimensions".into());
        }
        let mut bins = DelayedProjection::default();
        let mut velocity = DelayedProjection::default();
        for (index, p) in patches.enumerate() {
            if index % 256 == 0 && cancelled() {
                return Err("Rayleigh projection cancelled".into());
            }
            if !p.area_m2.is_finite()
                || p.area_m2 <= 0.
                || p.position_m.iter().any(|x| !x.is_finite())
                || p.position_m[2] != 0.
                || p.shapes.len() != inputs
                || p.shapes.iter().any(|x| !x.is_finite())
            {
                return Err(
                    "Rayleigh sample must be a finite flat-panel area with all modal shapes".into(),
                );
            }
            let (delay, gain, reactive) =
                self.first_order_path(p.position_m, p.area_m2, alpha, front)?;
            if !delay.is_finite() || delay < 1. || delay >= (MAX_HISTORY - 2) as f64 {
                return Err(
                    "microphone propagation delay exceeds the causal history budget".into(),
                );
            }
            let first = delay.floor() as usize;
            let fraction = delay - first as f64;
            bins.add(first, gain, 1. - fraction, p.shapes);
            bins.add(first + 1, gain, fraction, p.shapes);
            if alpha != 1. {
                velocity.add(first, reactive, 1. - fraction, p.shapes);
                velocity.add(first + 1, reactive, fraction, p.shapes);
            }
        }
        Ok(RayleighKernels {
            acceleration: bins.finish()?,
            velocity: if alpha == 1. {
                Vec::new()
            } else {
                velocity.finish()?
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_submerged_piston_converges_to_axial_pressure_and_preserves_travel_time() {
        // Each annulus has constant distance to the receiver. Two opposite
        // points integrate its uniform and antisymmetric shapes separately.
        let (radius, height) = (0.25_f64, 0.5_f64);
        let receiver = RayleighReceiver {
            position_m: [0., 0., height],
            density_kg_m3: 1000.,
            sound_speed_m_s: 1500.,
            rate_hz: 384_000,
        };
        let error = |n: u32| {
            let area = TAU * radius.powi(2) / (4. * f64::from(n));
            let patches = (0..2 * n).map(|i| {
                let r = radius * ((f64::from(i / 2) + 0.5) / f64::from(n)).sqrt();
                let (x, shapes) = if i % 2 == 0 {
                    (r, &[1., 1.])
                } else {
                    (-r, &[1., -1.])
                };
                Patch {
                    position_m: [x, 0., 0.],
                    area_m2: area,
                    shapes,
                }
            });
            let rows = receiver.acceleration_kernel(2, patches, || false).unwrap();
            let mut dc = 0.;
            let mut first_moment = 0.;
            for (index, weights) in rows {
                assert!((128..=144).contains(&index));
                assert_eq!(weights[1], 0.);
                dc += weights[0];
                first_moment += index as f64 * weights[0] / f64::from(receiver.rate_hz);
            }
            // Integrate ρ r dr / sqrt(h²+r²), then its time moment.
            let exact = 1000. * (height.hypot(radius) - height);
            let exact_moment = 1000. * radius.powi(2) / (2. * 1500.);
            assert!((first_moment - exact_moment).abs() < 1e-15);
            (dc - exact).abs() / exact
        };
        let (coarse, fine) = (error(16), error(32));
        assert!(fine < 2e-6 && (3.99..4.01).contains(&(coarse / fine)));
    }

    #[test]
    fn g0_ragged_projection_and_invalid_or_cancelled_surfaces_refuse() {
        let mut bins = DelayedProjection::default();
        bins.add(3, 1., 1., &[1., 2.]);
        bins.add(4, 1., 1., &[1.]);
        assert!(bins.finish().is_err());
        let receiver = RayleighReceiver {
            position_m: [0., 0., 1.],
            density_kg_m3: 1.,
            sound_speed_m_s: 340.,
            rate_hz: 48_000,
        };
        let patch = |z| {
            std::iter::once(Patch {
                position_m: [0., 0., z],
                area_m2: 1.,
                shapes: &[1.],
            })
        };
        assert!(
            receiver
                .acceleration_kernel(1, patch(0.1), || false)
                .is_err()
        );
        assert!(receiver.acceleration_kernel(1, patch(0.), || true).is_err());
    }
}
