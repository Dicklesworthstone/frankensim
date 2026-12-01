//! Adjoint coupling of the admitted Foster arms to the held entropy variables.

use super::{DgDuct, GasState, IsentropicDgError, State};
use crate::dg::viscothermal::{ViscothermalMemory, WallChannel};
use fs_math::det;
use fs_phs::ZkDiffusiveTerm;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy)]
enum Field {
    Density,
    Momentum,
}

impl Field {
    fn coordinate(self, state: &State) -> &f64 {
        match self {
            Self::Density => &state.density,
            Self::Momentum => &state.momentum,
        }
    }

    fn coordinate_mut(self, state: &mut State) -> &mut f64 {
        match self {
            Self::Density => &mut state.density,
            Self::Momentum => &mut state.momentum,
        }
    }
}

struct Channel {
    field: Field,
    first_node: usize,
    element: usize,
    // The linear owner's energy projection composed with physical pressure or
    // volume flow, divided by sqrt(rho c²). Units are sqrt(m³).
    projection: Box<[f64]>,
    drag: f64,
    arms: core::ops::Range<usize>,
}

impl Channel {
    fn drive(&self, gradient: &[State]) -> f64 {
        self.projection
            .iter()
            .enumerate()
            .map(|(i, weight)| weight * self.field.coordinate(&gradient[self.first_node + i]))
            .sum()
    }
}

struct Arm {
    gain_root: f64,
    rate_root: f64,
    rate: f64,
    integral: f64,
    square_integral: f64,
}

impl Arm {
    fn slip(&self, drive: f64, old: f64) -> f64 {
        self.gain_root.mul_add(drive, -self.rate_root * old)
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Balance {
    pub(super) stored_change: f64,
    pub(super) stored_scale: f64,
    pub(super) loss: f64,
}

pub(super) struct Wall {
    channels: Vec<Channel>,
    arms: Vec<Arm>,
    accepted: Vec<f64>,
    trial: Vec<f64>,
    dt: f64,
    pub(super) increment: Vec<State>,
    pub(super) balance: Vec<Balance>,
}

impl Wall {
    pub(super) fn from_duct(
        duct: &DgDuct<GasState>,
        volume: &[f64],
        pressure_scale: f64,
    ) -> Result<Option<Self>, IsentropicDgError> {
        let Some(model) = &duct.viscothermal else {
            return Ok(None);
        };
        let local = duct.lgl.nodes.len();
        let mut wall = Self {
            channels: Vec::new(),
            arms: Vec::with_capacity(duct.memory_dofs),
            accepted: vec![0.0; duct.memory_dofs],
            trial: vec![0.0; duct.memory_dofs],
            dt: 0.0,
            increment: vec![State::default(); volume.len()],
            balance: vec![Balance::default(); duct.elements.len()],
        };
        match model {
            ViscothermalMemory::Uniform(law) => {
                for (i, &node_volume) in volume.iter().enumerate() {
                    let projection = det::sqrt(node_volume);
                    for (field, drag, terms) in [
                        (Field::Density, 0.0, law.shunt_terms()),
                        (Field::Momentum, law.series_drag_per_s(), law.series_terms()),
                    ] {
                        wall.add_channel(field, i, i / local, Box::new([projection]), drag, terms);
                    }
                }
            }
            ViscothermalMemory::Spatial(spatial) => {
                for channel in spatial.channels() {
                    wall.add_spatial_channel(duct, channel, pressure_scale)?;
                }
            }
        }
        if wall.arms.len() != duct.memory_dofs {
            return Err(IsentropicDgError::Unsupported(
                "wall projection does not retain every admitted memory",
            ));
        }
        Ok(Some(wall))
    }

    fn add_channel(
        &mut self,
        field: Field,
        first_node: usize,
        element: usize,
        projection: Box<[f64]>,
        drag: f64,
        terms: &[ZkDiffusiveTerm],
    ) {
        let start = self.arms.len();
        self.arms.extend(terms.iter().map(|term| Arm {
            gain_root: det::sqrt(term.gain_per_s),
            rate_root: det::sqrt(term.rate_per_s),
            rate: term.rate_per_s,
            integral: 0.0,
            square_integral: 0.0,
        }));
        self.channels.push(Channel {
            field,
            first_node,
            element,
            projection,
            drag,
            arms: start..self.arms.len(),
        });
    }

    fn add_spatial_channel(
        &mut self,
        duct: &DgDuct<GasState>,
        channel: &WallChannel,
        pressure_scale: f64,
    ) -> Result<(), IsentropicDgError> {
        let first_node = channel.field_start % duct.field_dofs;
        let local = duct.lgl.nodes.len();
        let element = first_node / local;
        let geometry = &duct.elements[element];
        let (field, mass_root) = if channel.field_start < duct.field_dofs {
            (Field::Density, &geometry.mp_sqrt)
        } else {
            (Field::Momentum, &geometry.mq_sqrt)
        };
        let energy_root = det::sqrt(pressure_scale);
        let projection: Box<[f64]> = (0..local)
            .map(|j| {
                let physical_scale = match field {
                    Field::Density => pressure_scale,
                    Field::Momentum => duct.gas.sound_speed * geometry.areas[j],
                };
                let original_projection: f64 = channel
                    .projection
                    .iter()
                    .enumerate()
                    .map(|(i, &weight)| weight * mass_root[i * local + j])
                    .sum();
                original_projection * (physical_scale / energy_root)
            })
            .collect();
        if projection.iter().any(|v| !v.is_finite()) {
            return Err(IsentropicDgError::Unsupported(
                "nonlinear wall projection is unrepresentable",
            ));
        }
        self.add_channel(
            field,
            first_node,
            element,
            projection,
            channel.drag_per_s,
            &channel.terms,
        );
        Ok(())
    }

    pub(super) fn prepare(&mut self, dt: f64) {
        if dt.to_bits() == self.dt.to_bits() {
            return;
        }
        self.dt = dt;
        for arm in &mut self.arms {
            let clock = arm.rate * dt;
            let integrate = |clock: f64| {
                if clock == 0.0 {
                    dt
                } else {
                    dt * (-det::expm1(-clock) / clock)
                }
            };
            arm.integral = integrate(clock);
            arm.square_integral = integrate(2.0 * clock);
        }
    }

    pub(super) fn evaluate(&mut self, gradient: &[State], volume: &[f64]) {
        self.increment.fill(State::default());
        for channel in &self.channels {
            let x = channel.drive(gradient);
            let mut impulse = channel.drag * self.dt * x;
            for i in channel.arms.clone() {
                let arm = &self.arms[i];
                let slip = arm.slip(x, self.accepted[i]);
                impulse += arm.gain_root * (slip * arm.integral);
            }
            for (i, &weight) in channel.projection.iter().enumerate() {
                let node = channel.first_node + i;
                *channel.field.coordinate_mut(&mut self.increment[node]) -=
                    weight * impulse / volume[node];
            }
        }
    }

    // Only a stage that has converged needs its trial wall state and ledger.
    // Reuse the same held drive and initial slip as the field impulse.
    pub(super) fn prepare_balance(&mut self, gradient: &[State]) {
        self.balance.fill(Balance::default());
        for channel in &self.channels {
            let x = channel.drive(gradient);
            let direct = channel.drag * self.dt * x;
            let balance = &mut self.balance[channel.element];
            balance.loss += direct * x;
            for i in channel.arms.clone() {
                let arm = &self.arms[i];
                let old = self.accepted[i];
                let slip = arm.slip(x, old);
                let integrated_slip = slip * arm.integral;
                let next = arm.rate_root.mul_add(integrated_slip, old);
                self.trial[i] = next;
                balance.loss += slip * slip * arm.square_integral;
                balance.stored_change += 0.5 * (next + old) * (next - old);
                balance.stored_scale += 0.5 * (old * old + next * next);
            }
        }
    }

    pub(super) fn commit(&mut self) {
        core::mem::swap(&mut self.accepted, &mut self.trial);
    }

    pub(super) fn stored(&self) -> f64 {
        0.5 * self.accepted.iter().map(|value| value * value).sum::<f64>()
    }

    pub(super) fn memory_dofs(&self) -> usize {
        self.accepted.len()
    }
}
