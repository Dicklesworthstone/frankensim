//! Fixed-clock passive baffled-piston memory and its isentropic DG binding.

use super::{Face, Gas, IsentropicDgError, Primitive, State, log_near_one};
use fs_math::{det, special::semicircle_hat_weights};

#[cfg(test)]
mod tests;

const MAXIMUM_TAPS: usize = 1_048_576;
const TRACE_REFUSAL: IsentropicDgError =
    IsentropicDgError::Unsupported("no converged subsonic radiation trace");

/// Positive-lag convolution and storage window for a fixed-clock piston.
/// The caller supplies a consistent normalization for flow and step work.
pub(in crate::dg) struct PistonMemory {
    step_s: f64,
    energy_scale: f64,
    weights: Vec<f64>,
    tails: Vec<f64>,
    gain: f64,
    history: Vec<f64>,
    next: usize,
    held: f64,
}

impl PistonMemory {
    pub(in crate::dg) fn new(
        step_s: f64,
        transit_s: f64,
        energy_scale: f64,
    ) -> Result<Self, &'static str> {
        if !(energy_scale.is_finite() && energy_scale > 0.0) {
            return Err("invalid radiation energy scale");
        }
        let mut weights = semicircle_hat_weights(step_s / transit_s, MAXIMUM_TAPS)?;
        // The unit feedthrough minus the zero-lag tap is the sum of the
        // positive-lag weights. Use this identity to preserve the DC zero.
        weights.remove(0);
        let mut tails = vec![0.0; weights.len()];
        let mut gain = 0.0;
        for (&weight, tail) in weights.iter().zip(&mut tails).rev() {
            gain += weight;
            *tail = gain;
        }
        Ok(Self {
            step_s,
            energy_scale,
            history: vec![0.0; weights.len()],
            weights,
            tails,
            gain,
            next: 0,
            held: 0.0,
        })
    }

    fn history_by_lag(&self) -> impl Iterator<Item = f64> + '_ {
        let (older, newer) = self.history.split_at(self.next);
        older.iter().rev().chain(newer.iter().rev()).copied()
    }

    pub(in crate::dg) fn prepare(&mut self, step_s: f64) -> Result<(), &'static str> {
        if step_s != self.step_s {
            return Err("radiation outlet requires its bound clock");
        }
        self.held = self
            .weights
            .iter()
            .zip(self.history_by_lag())
            .map(|(w, m)| w * m)
            .sum();
        Ok(())
    }

    /// The normalized effort is the feedthrough times flow minus held lag.
    pub(in crate::dg) fn coefficients(&self) -> (f64, f64) {
        (self.gain, self.held)
    }

    // For each lag, m(m - old) splits into a nonnegative square and
    // (m² - old²)/2, the change in a storage window of that length.
    pub(in crate::dg) fn dissipation(&self, flow: f64) -> f64 {
        let sum: f64 = self
            .weights
            .iter()
            .zip(self.history_by_lag())
            .map(|(w, old)| w * (flow - old).powi(2))
            .sum();
        0.5 * self.energy_scale * sum
    }

    pub(in crate::dg) fn stored(&self) -> f64 {
        let sum: f64 = self
            .tails
            .iter()
            .zip(self.history_by_lag())
            .map(|(w, m)| w * m * m)
            .sum();
        0.5 * self.energy_scale * sum
    }

    #[cfg(feature = "nonlinear-euler")]
    pub(in crate::dg) fn two_stage_balance(&self, [first, last]: [f64; 2]) -> [f64; 3] {
        let mean = 0.5 * first + 0.5 * last;
        let difference = 0.5 * (first - last);
        let variance = self.energy_scale * self.gain * difference * difference;
        let storage = self
            .weights
            .iter()
            .zip(self.history_by_lag())
            .map(|(w, old)| w * (mean - old) * (mean + old))
            .sum::<f64>();
        [
            mean,
            0.5 * self.energy_scale * storage,
            self.dissipation(mean) + variance,
        ]
    }

    pub(in crate::dg) fn commit(&mut self, flow: f64) {
        self.history[self.next] = flow;
        self.next = (self.next + 1) % self.history.len();
    }
}

pub(super) struct Outlet {
    memory: PistonMemory,
    trial_mass: f64,
}

impl Outlet {
    pub(super) fn new(gas: Gas, area: f64, step_s: f64) -> Result<Self, IsentropicDgError> {
        let energy_scale = step_s * gas.sound * gas.pressure_scale * area;
        let radius = det::sqrt(area / core::f64::consts::PI);
        let transit_s = 2.0 * radius / gas.sound;
        let memory = PistonMemory::new(step_s, transit_s, energy_scale)
            .map_err(IsentropicDgError::Unsupported)?;
        Ok(Self {
            memory,
            trial_mass: 0.0,
        })
    }

    pub(super) fn prepare(&mut self, step_s: f64) -> Result<(), IsentropicDgError> {
        self.memory
            .prepare(step_s)
            .map_err(IsentropicDgError::Unsupported)
    }

    pub(super) fn dissipation(&self) -> f64 {
        self.memory.dissipation(self.trial_mass)
    }

    pub(super) fn stored(&self) -> f64 {
        self.memory.stored()
    }

    pub(super) fn commit(&mut self) {
        self.memory.commit(self.trial_mass);
    }

    fn evaluate(&self, gas: Gas, outgoing: f64, offset: f64) -> Option<(Primitive, f64)> {
        let sound_delta = 0.5 * (gas.gamma - 1.0) * offset;
        let density = det::expm1(2.0 * log_near_one(sound_delta) / (gas.gamma - 1.0));
        let velocity = outgoing - offset;
        let trace = gas.primitive(State {
            density,
            momentum: (1.0 + density) * velocity,
        })?;
        let (gain, held) = self.memory.coefficients();
        let residual = head(trace) - gain * trace.state.momentum + held;
        Some((trace, residual))
    }

    fn trace(&self, gas: Gas, inner: Primitive) -> Result<Primitive, IsentropicDgError> {
        let g = gas.gamma - 1.0;
        // Hold the outgoing Riemann invariant. Along this characteristic,
        // the residual derivative is strictly positive in the subsonic interval.
        let mut offset = 2.0 * det::expm1(0.5 * g * inner.log_density) / g;
        let outgoing = inner.velocity + offset;
        let (mut trace, mut residual) =
            self.evaluate(gas, outgoing, offset).ok_or(TRACE_REFUSAL)?;
        let (gain, held) = self.memory.coefficients();
        for _ in 0..24 {
            let scale =
                outgoing.abs() + head(trace).abs() + gain * trace.state.momentum.abs() + held.abs();
            if residual.abs() <= 16.0 * f64::EPSILON * scale {
                return Ok(trace);
            }
            let derivative = (trace.sound - trace.velocity)
                * (1.0 + gain * (1.0 + trace.state.density) / trace.sound);
            let mut correction = residual / derivative;
            let mut improved = false;
            for _ in 0..24 {
                let candidate = offset - correction;
                if let Some((new_trace, new_residual)) = self.evaluate(gas, outgoing, candidate)
                    && new_residual.abs() < residual.abs()
                {
                    (offset, trace, residual) = (candidate, new_trace, new_residual);
                    improved = true;
                    break;
                }
                correction *= 0.5;
            }
            if !improved {
                break;
            }
        }
        Err(TRACE_REFUSAL)
    }

    pub(super) fn face(
        &mut self,
        gas: Gas,
        inner: Primitive,
        area: f64,
    ) -> Result<(Primitive, Face), IsentropicDgError> {
        let trace = self.trace(gas, inner)?;
        let mass = trace.state.momentum;
        let flux = State {
            density: area * mass,
            momentum: area * (mass * trace.velocity + trace.pressure),
        };
        let entropy = flux.density * head(trace);
        let v = inner.entropy_variables();
        let potential = area * inner.pressure * inner.velocity;
        let penalty = v.dot(flux) - potential - entropy;
        // Along the outgoing characteristic F'(rho) = (u-c)[1,u-c].
        // Its dot product with v'(rho') has the opposite sign for every
        // pair of subsonic states on that curve. Integrating gives
        // v_inner·F_trace - potential_inner - entropy_trace >= 0.
        let work_scale = (v.density * flux.density).abs()
            + (v.momentum * flux.momentum).abs()
            + potential.abs()
            + entropy.abs();
        // At a quiet wavefront these products can be subnormal. Keep a
        // rounding allowance in that range even if EPSILON * work underflows.
        let roundoff = 32.0 * f64::EPSILON * work_scale.max(f64::MIN_POSITIVE);
        if !penalty.is_finite() || penalty < -roundoff {
            return Err(IsentropicDgError::Unsupported(
                "negative radiation face entropy production",
            ));
        }
        self.trial_mass = mass;
        Ok((
            trace,
            Face {
                flux,
                entropy,
                dissipation: 2.0 * penalty.max(0.0),
            },
        ))
    }
}

fn head(trace: Primitive) -> f64 {
    trace.enthalpy + 0.5 * trace.velocity * trace.velocity
}
