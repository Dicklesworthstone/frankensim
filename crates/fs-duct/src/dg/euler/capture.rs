//! Automatic modal selection for the existing conservative subcell residual.

use super::{DgEulerShockCapture, DgEulerSpatial, MAX_DG_ORDER};
use crate::dg::nonlinear::ModalProjection;
use fs_gas::multicomponent::{Conserved, Error};

pub(super) struct Capture {
    controls: DgEulerShockCapture,
    mode: ModalProjection,
    equilibrium_pa: f64,
    pressure_scale: f64,
    momentum_scale: f64,
    floor: f64,
    pub(super) trial: Vec<f64>,
    pub(super) accepted: Vec<f64>,
}

impl Capture {
    pub(super) fn new(
        spatial: &DgEulerSpatial<'_>,
        controls: DgEulerShockCapture,
    ) -> Result<Self, Error> {
        let gas = &spatial.duct.gas;
        let momentum_scale = gas.density * gas.sound_speed;
        let pressure_scale = momentum_scale * gas.sound_speed;
        if !(controls.is_valid() && pressure_scale.is_finite() && pressure_scale > 0.0) {
            return Err(Error::Invalid("invalid full-energy DG capture controls"));
        }
        let count = spatial.duct.elements.len();
        Ok(Self {
            controls,
            mode: ModalProjection::new(&spatial.duct.lgl),
            equilibrium_pa: gas.pressure,
            pressure_scale,
            momentum_scale,
            floor: 2.0 * (controls.minimum_signal_pa / pressure_scale).powi(2),
            trial: vec![0.0; count],
            accepted: vec![0.0; count],
        })
    }

    pub(super) fn prepare(
        &mut self,
        spatial: &DgEulerSpatial<'_>,
        states: &[Conserved],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<f64, Error> {
        spatial.validate_field(states, &[])?;
        let rule = &spatial.duct.lgl;
        let n = rule.nodes.len();
        let mut samples = [[0.0; 2]; MAX_DG_ORDER + 1];
        let support = &states[0].partial_densities;
        let mut speed = 0.0_f64;
        let mut saturated = 0;
        for (nodes, blend) in states.chunks_exact(n).zip(&mut self.trial) {
            for (node, sample) in nodes.iter().zip(&mut samples[..n]) {
                let p = spatial.gas.primitive(node.as_cell(), &mut *cancelled)?;
                if node
                    .partial_densities
                    .iter()
                    .zip(support)
                    .any(|(&a, &b)| (a == 0.0) != (b == 0.0))
                {
                    return Err(Error::Invalid(
                        "full-energy Euler DG requires common species support",
                    ));
                }
                speed = speed.max(p.velocity.abs() + p.sound_speed);
                *sample = [
                    (p.pressure - self.equilibrium_pa) / self.pressure_scale,
                    node.momentum / self.momentum_scale,
                ];
                if !sample.iter().all(|value| value.is_finite()) {
                    return Err(Error::Invalid("nonfinite full-energy DG capture signal"));
                }
            }
            let level = self.mode.level(
                rule,
                self.controls,
                self.floor,
                samples[..n].iter().copied(),
            );
            *blend = self.controls.maximum_blend * level;
            saturated += usize::from(level == 1.0);
        }
        if saturated as f64 / self.trial.len() as f64 > self.controls.maximum_saturated_fraction {
            return Err(Error::Invalid(
                "full-energy DG capture saturated too many elements",
            ));
        }
        Ok(speed)
    }

    pub(super) fn commit(&mut self) {
        core::mem::swap(&mut self.trial, &mut self.accepted);
    }
}
