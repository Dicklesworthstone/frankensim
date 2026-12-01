//! Lossless one-way nonlinear pressure propagation in retarded time.
//!
//! For radius `r(x)`, set `q = r(x) p / r(0)` and
//! `s = ∫ r(0)/r(x) dx`. With retarded time `t - x/c`, the horn term
//! cancels and `-β q/(ρ c³)` solves inviscid Burgers in `s`.
//! The periodic inlet interpolant is propagated directly to each station.

use crate::{Duct, DuctError, Segment, validate_gas};
use fs_material::gas::GasState;
use fs_math::det;

mod split;
pub use split::{BesselBurgersTrace, march_bessel};

#[cfg(test)]
mod tests;

/// Maximum number of pressure samples returned across all stations.
pub const MAX_TRACE_POINTS: usize = 8 * 1024 * 1024;

/// Maximum number of inlet intervals inspected by one post-shock trace.
pub const MAX_POST_SHOCK_INTERVALS: usize = 64 * 1024 * 1024;

/// Diagnostic-only one-way pressure result.
#[derive(Debug, Clone, PartialEq)]
pub struct LosslessBurgersTrace {
    /// Rate of the periodic inlet and station pressure samples [Hz].
    pub sample_rate_hz: f64,
    /// First characteristic crossing [m], if it occurs inside the duct.
    pub shock_distance_m: Option<f64>,
    /// Results in the requested station order.
    pub stations: Vec<BurgersStation>,
}

/// One axial pressure trace in the frame moving at the reference sound speed.
#[derive(Debug, Clone, PartialEq)]
pub struct BurgersStation {
    /// Axial distance from the inlet [m].
    pub distance_m: f64,
    /// Add this delay to the sample time at the inlet rate to read physical time [s].
    pub linear_delay_s: f64,
    /// Periodic gauge pressure samples [Pa], indexed in retarded time.
    pub pressure_pa: Vec<f64>,
}

/// Station type used by the lossless diagnostic.
pub type LosslessBurgersStation = BurgersStation;

/// Propagate sampled periodic inlet pressure in a continuous, rigid cylinder/cone duct.
///
/// Provide one period without duplicating its endpoint, sampled at `sample_rate_hz`.
/// The solver reconstructs it piecewise linearly. Smooth characteristics are
/// inverted on this interpolant. Where they cross, the Hopf–Lax minimum of
/// the integrated inlet selects the entropy solution, with the left foot
/// selected at an exact tie. Cone exposure is integrated analytically.
///
/// This diagnostic describes a prescribed outgoing wave. It excludes
/// reflections, wall dissipation, tone holes and abrupt radius jumps.
/// Stations must be strictly increasing and inside the duct. A cancellation
/// returns no partial trace.
///
/// # Errors
/// Refuses incoherent gas, unsupported geometry, unrepresentable scales,
/// non-finite input, work above the trace limits, or cancellation.
pub fn march_lossless(
    duct: &Duct,
    gas: &GasState,
    inlet_pa: &[f64],
    sample_rate_hz: f64,
    stations_m: &[f64],
    mut cancelled: impl FnMut() -> bool,
) -> Result<LosslessBurgersTrace, DuctError> {
    let bore = admit(duct, gas, inlet_pa, sample_rate_hz, stations_m)?;
    let pulse = Pulse::new(inlet_pa);
    let beta = 0.5 * (gas.gamma + 1.0);
    let nonlinearity =
        beta * (pulse.peak / (gas.density * gas.sound_speed.powi(3))) * sample_rate_hz;
    if !nonlinearity.is_finite() || (pulse.peak > 0.0 && nonlinearity <= 0.0) {
        return Err(bad("Burgers nonlinear clock is unrepresentable"));
    }
    let first_crossing = if pulse.compression > 0.0 {
        (1.0 / pulse.compression) / nonlinearity
    } else {
        f64::INFINITY
    };
    let shock_distance_m = bore.distance_at_exposure(first_crossing);
    let mut stations = Vec::with_capacity(stations_m.len());
    let mut interval_budget = MAX_POST_SHOCK_INTERVALS;
    let mut piece_index = 0;
    for &x in stations_m {
        while x > bore.pieces[piece_index].end {
            piece_index += 1;
        }
        let piece = &bore.pieces[piece_index];
        let exposure = piece.exposure_at(x, bore.inlet_radius);
        let clock = nonlinearity * exposure;
        let gain = bore.inlet_radius / piece.radius_at(x);
        let pressure_scale = -pulse.peak * gain;
        let linear_delay_s = x / gas.sound_speed;
        if !clock.is_finite() || !pressure_scale.is_finite() || !linear_delay_s.is_finite() {
            return Err(bad(
                "Burgers station pressure, delay or nonlinear clock is unrepresentable",
            ));
        }
        let crossed = clock * pulse.compression >= 1.0;
        if crossed {
            let n = inlet_pa.len();
            let width = ((clock * (pulse.max - pulse.min)).min(n as f64)).ceil() as usize;
            let intervals = n.saturating_mul(width + 2);
            interval_budget = interval_budget
                .checked_sub(intervals)
                .ok_or(bad("Burgers post-shock interval work limit exceeded"))?;
        }
        let mut pressure_pa = Vec::with_capacity(inlet_pa.len());
        let phase_shift = (clock * pulse.mean).rem_euclid(inlet_pa.len() as f64);
        for (index, &inlet) in inlet_pa.iter().enumerate() {
            if index % 256 == 0 && cancelled() {
                return Err(DuctError::Cancelled {
                    completed_steps: stations.len(),
                });
            }
            let pressure = if clock == 0.0 {
                inlet * gain
            } else {
                let target = index as f64 - phase_shift;
                pressure_scale * pulse.velocity(target, clock, crossed)
            };
            if !pressure.is_finite() {
                return Err(bad("Burgers station pressure is unrepresentable"));
            }
            pressure_pa.push(pressure);
        }
        stations.push(BurgersStation {
            distance_m: x,
            linear_delay_s,
            pressure_pa,
        });
    }
    Ok(LosslessBurgersTrace {
        sample_rate_hz,
        shock_distance_m,
        stations,
    })
}

fn admit(
    duct: &Duct,
    gas: &GasState,
    inlet_pa: &[f64],
    sample_rate_hz: f64,
    stations_m: &[f64],
) -> Result<Bore, DuctError> {
    validate_gas(gas)?;
    if inlet_pa.len() < 4
        || inlet_pa.len() > MAX_TRACE_POINTS
        || inlet_pa.iter().any(|p| !p.is_finite())
        || !(sample_rate_hz.is_finite() && sample_rate_hz > 0.0)
    {
        return Err(bad(
            "Burgers inlet needs finite periodic samples and a positive sample rate",
        ));
    }
    if stations_m.is_empty()
        || stations_m.len() > MAX_TRACE_POINTS / inlet_pa.len()
        || stations_m.iter().any(|x| !x.is_finite() || *x < 0.0)
        || stations_m.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(bad(
            "Burgers stations must be finite, strictly increasing and within the trace limit",
        ));
    }
    let bore = Bore::new(duct)?;
    if *stations_m.last().unwrap() > bore.pieces.last().unwrap().end {
        return Err(bad("Burgers station is beyond the duct outlet"));
    }
    Ok(bore)
}

fn bad(what: &'static str) -> DuctError {
    DuctError::BadParameter { what }
}

struct Bore {
    pieces: Vec<Piece>,
    inlet_radius: f64,
}

struct Piece {
    start: f64,
    end: f64,
    left_radius: f64,
    right_radius: f64,
    exposure_before: f64,
    exposure_after: f64,
}

impl Piece {
    fn radius_at(&self, x: f64) -> f64 {
        if x == self.end || self.left_radius == self.right_radius {
            return self.right_radius;
        }
        let fraction = (x - self.start) / (self.end - self.start);
        (1.0 - fraction) * self.left_radius + fraction * self.right_radius
    }

    fn exposure_at(&self, x: f64, inlet_radius: f64) -> f64 {
        self.exposure_before + self.exposure_between(self.start, x, inlet_radius)
    }

    fn exposure_between(&self, left: f64, right: f64, inlet_radius: f64) -> f64 {
        let r_left = self.radius_at(left);
        let r_right = self.radius_at(right);
        let delta = (r_right - r_left) / r_left;
        // lim log(1+δ)/δ = 1. The small-δ polynomial avoids cancellation.
        let log_ratio = if delta.abs() <= 1e-4 {
            1.0 + delta * (-0.5 + delta * (1.0 / 3.0 - 0.25 * delta))
        } else {
            det::ln(r_right / r_left) / delta
        };
        (right - left) * (inlet_radius / r_left) * log_ratio
    }
}

impl Bore {
    fn new(duct: &Duct) -> Result<Self, DuctError> {
        if duct.segments.is_empty() {
            return Err(DuctError::EmptyDuct);
        }
        let mut pieces: Vec<Piece> = Vec::with_capacity(duct.segments.len());
        let mut inlet_radius = 0.0;
        for segment in &duct.segments {
            segment.validate()?;
            let (left_radius, right_radius, length) = match *segment {
                Segment::Cylinder { radius, length } => (radius, radius, length),
                Segment::Cone {
                    inlet_radius,
                    outlet_radius,
                    length,
                } => (inlet_radius, outlet_radius, length),
                _ => {
                    return Err(bad(
                        "Burgers geometry requires continuous cylinders and cones",
                    ));
                }
            };
            let (start, exposure_before) = if let Some(previous) = pieces.last() {
                if previous.right_radius != left_radius {
                    return Err(bad("Burgers geometry has an abrupt radius jump"));
                }
                (previous.end, previous.exposure_after)
            } else {
                inlet_radius = left_radius;
                (0.0, 0.0)
            };
            let end = start + length;
            if !end.is_finite() || end <= start {
                return Err(bad("Burgers segment length is unrepresentable"));
            }
            let mut piece = Piece {
                start,
                end,
                left_radius,
                right_radius,
                exposure_before,
                exposure_after: 0.0,
            };
            piece.exposure_after = piece.exposure_at(end, inlet_radius);
            if !piece.exposure_after.is_finite() || piece.exposure_after <= exposure_before {
                return Err(bad("Burgers segment exposure is unrepresentable"));
            }
            pieces.push(piece);
        }
        Ok(Self {
            pieces,
            inlet_radius,
        })
    }

    fn distance_at_exposure(&self, exposure: f64) -> Option<f64> {
        let piece = self.pieces.iter().find(|p| p.exposure_after >= exposure)?;
        let mut low = piece.start;
        let mut high = piece.end;
        for _ in 0..54 {
            let mid = low + 0.5 * (high - low);
            if piece.exposure_at(mid, self.inlet_radius) < exposure {
                low = mid;
            } else {
                high = mid;
            }
        }
        Some(high)
    }
}

struct Pulse {
    velocity: Vec<f64>,
    integral: Vec<f64>,
    peak: f64,
    mean: f64,
    min: f64,
    max: f64,
    compression: f64,
}

impl Pulse {
    fn new(inlet: &[f64]) -> Self {
        let peak = inlet.iter().map(|p| p.abs()).fold(0.0, f64::max);
        let divisor = if peak == 0.0 { 1.0 } else { peak };
        // The signed velocity is in units of the peak Burgers velocity.
        let velocity: Vec<_> = inlet.iter().map(|p| -p / divisor).collect();
        let n = velocity.len();
        let mut integral = Vec::with_capacity(n + 1);
        integral.push(0.0);
        let mut compression = 0.0_f64;
        let (mut min, mut max) = (f64::INFINITY, f64::NEG_INFINITY);
        for (i, &a) in velocity.iter().enumerate() {
            let b = velocity[(i + 1) % n];
            compression = compression.max(a - b);
            min = min.min(a);
            max = max.max(a);
            integral.push(integral[i] + 0.5 * (a + b));
        }
        let mean = integral[n] / n as f64;
        Self {
            velocity,
            integral,
            peak,
            mean,
            min: min - mean,
            max: max - mean,
            compression,
        }
    }

    fn velocity(&self, target: f64, clock: f64, crossed: bool) -> f64 {
        let period = self.velocity.len() as i64;
        let left = target - clock * self.max;
        let right = target - clock * self.min;
        let foot = if crossed {
            // The centered primitive is periodic. Of identical phases only
            // the image nearest the target can minimize the quadratic.
            let half = 0.5 * period as f64;
            self.entropy_foot(
                target,
                clock,
                left.max(target - half),
                right.min(target + half),
            )
        } else {
            let mut low = left.floor() as i64 - 1;
            let mut high = right.ceil() as i64 + 1;
            while high - low > 1 {
                let mid = low + (high - low) / 2;
                let value = self.velocity[mid.rem_euclid(period) as usize] - self.mean;
                if clock.mul_add(value, mid as f64) <= target {
                    low = mid;
                } else {
                    high = mid;
                }
            }
            let a = self.velocity[low.rem_euclid(period) as usize];
            let b = self.velocity[high.rem_euclid(period) as usize];
            let fraction =
                (-(a - self.mean)).mul_add(clock, target - low as f64) / clock.mul_add(b - a, 1.0);
            low as f64 + fraction.clamp(0.0, 1.0)
        };
        let cell = foot.floor() as i64;
        let a = self.velocity[cell.rem_euclid(period) as usize];
        let b = self.velocity[(cell + 1).rem_euclid(period) as usize];
        (b - a).mul_add(foot - cell as f64, a)
    }

    fn entropy_foot(&self, target: f64, clock: f64, left: f64, right: f64) -> f64 {
        let period = self.velocity.len() as i64;
        let inverse_clock = 1.0 / clock;
        let mut best_cost = f64::INFINITY;
        let mut best_foot = left;
        for cell in left.floor() as i64..=right.floor() as i64 {
            let i = cell.rem_euclid(period) as usize;
            let a = self.velocity[i] - self.mean;
            let slope = self.velocity[(i + 1) % period as usize] - self.velocity[i];
            let offset = cell as f64 - target;
            let start = (left - cell as f64).max(0.0);
            let end = (right - cell as f64).min(1.0);
            let primitive = (-self.mean).mul_add(i as f64, self.integral[i]);
            let cost = |z: f64| {
                primitive + z * a + 0.5 * (z * z * slope + (offset + z).powi(2) * inverse_clock)
            };
            let curvature = slope + inverse_clock;
            let candidate = if curvature > 0.0 {
                ((-offset * inverse_clock - a) / curvature).clamp(start, end)
            } else if cost(start) <= cost(end) {
                start
            } else {
                end
            };
            let score = cost(candidate);
            if score < best_cost {
                best_cost = score;
                best_foot = cell as f64 + candidate;
            }
        }
        best_foot
    }
}
