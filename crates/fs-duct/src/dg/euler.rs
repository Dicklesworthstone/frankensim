//! Semidiscrete full-energy Euler flow on the duct's LGL mesh.
//!
//! The volume discretization uses the two oriented area-integrated fluxes
//! from the source gas. Their unequal pressure forces include the geometric
//! momentum source. Equal-area interfaces use the entropy-stable gas flux.

use super::{DgBoundary, DgDuct, DgMedium, GasState, MAX_DG_ORDER};
use fs_gas::multicomponent::{Cell, Conserved, Error, MAX_SPECIES, MixtureGas};

const MAX_COMPONENTS: usize = MAX_SPECIES + 2;

/// Signed contributions to the mathematical entropy rate of the spatial residual.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DgEulerSpatialReport {
    /// Largest endpoint acoustic signal speed [m/s].
    pub maximum_signal_speed_m_s: f64,
    /// Production by all interior faces and reflecting ends [W/K].
    pub face_entropy_production_w_k: f64,
    /// Weighted entropy-conservative volume-pair defects [W/K].
    pub volume_entropy_defect_w_k: f64,
}

/// Closed, inviscid Euler spatial operator with a reusable residual workspace.
///
/// The caller supplies conservative densities in element-major LGL order.
/// This operator evaluates their instantaneous rates. Time advancement,
/// subcell limiting and external work enter through separate discretizations.
pub struct DgEulerSpatial<'a> {
    duct: &'a DgDuct<GasState>,
    gas: &'a MixtureGas,
    volumes: Vec<f64>,
    exterior_fluxes: Vec<f64>,
    trial: Vec<f64>,
}

impl DgDuct<GasState> {
    /// Bind an original caloric mixture to this duct's closed, rigid mesh.
    ///
    /// The mixture supplies the EOS and evolving composition. Refuses abrupt
    /// area junctions, open ends and attached physical models.
    pub fn nonlinear_euler_spatial<'a>(
        &'a self,
        gas: &'a MixtureGas,
    ) -> Result<DgEulerSpatial<'a>, Error> {
        if self.inlet != DgBoundary::Closed
            || self.outlet != DgBoundary::Closed
            || self.gas_field.is_some()
            || self.memory_dofs != 0
            || self.viscothermal.is_some()
            || self.compliant_wall.is_some()
            || self.molecular.is_some()
            || self.gas.porous_diffusive_model().is_some()
            || !self.side_ports.is_empty()
        {
            return Err(Error::Invalid(
                "full-energy Euler DG requires closed rigid ends",
            ));
        }
        let m = gas.species_count() + 2;
        let mut volumes = Vec::with_capacity(self.field_dofs);
        let mut previous_area: Option<f64> = None;
        for element in &self.elements {
            let first_area = element.areas[0];
            if let Some(previous) = previous_area
                && (first_area - previous).abs() > 64.0 * f64::EPSILON * first_area.max(previous)
            {
                return Err(Error::Invalid(
                    "full-energy Euler DG requires a junction law for discontinuous area",
                ));
            }
            previous_area = element.areas.last().copied();
            for (&weight, &area) in self.lgl.weights.iter().zip(&element.areas) {
                let volume = 0.5 * element.length * weight * area;
                if !volume.is_finite() || volume <= 0.0 {
                    return Err(Error::Invalid("full-energy Euler DG nodal volume"));
                }
                volumes.push(volume);
            }
        }
        Ok(DgEulerSpatial {
            duct: self,
            gas,
            volumes,
            exterior_fluxes: vec![0.0; (self.elements.len() + 1) * m],
            trial: vec![0.0; self.field_dofs * m],
        })
    }
}

impl DgEulerSpatial<'_> {
    /// LGL mass weights, including the Jacobian and local cross-sectional area [m³].
    pub fn nodal_volumes_m3(&self) -> &[f64] {
        &self.volumes
    }

    /// Evaluate rates in node-major species, momentum and referenced-energy order.
    ///
    /// The input is unaffected by evaluation. Output retains its prior values
    /// on refusal, including a bad state, differing species support or cancellation.
    pub fn residual(
        &mut self,
        states: &[Conserved],
        out: &mut [f64],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<DgEulerSpatialReport, Error> {
        if states.len() != self.volumes.len() || out.len() != self.trial.len() {
            return Err(Error::Invalid("full-energy Euler DG residual dimensions"));
        }
        let n = self.duct.lgl.nodes.len();
        let m = self.gas.species_count() + 2;
        let elements = &self.duct.elements;
        let mut report = DgEulerSpatialReport::default();
        // Each interior flux has one owner and is applied to both traces.
        for (face, flux) in self.exterior_fluxes.chunks_exact_mut(m).enumerate() {
            let (left, right, area, entropy_weight) = if face == 0 {
                let interior = states[0].as_cell();
                (mirror(interior), interior, elements[0].areas[0], 0.5)
            } else if face == elements.len() {
                let interior = states[face * n - 1].as_cell();
                (
                    interior,
                    mirror(interior),
                    elements[face - 1].areas[n - 1],
                    0.5,
                )
            } else {
                let area = 0.5 * elements[face - 1].areas[n - 1] + 0.5 * elements[face].areas[0];
                (
                    states[face * n - 1].as_cell(),
                    states[face * n].as_cell(),
                    area,
                    1.0,
                )
            };
            let face_report = self
                .gas
                .entropy_stable_flux(left, right, flux, &mut cancelled)?;
            report.maximum_signal_speed_m_s = report
                .maximum_signal_speed_m_s
                .max(face_report.signal_speed);
            // At a rigid wall the mirror reverses entropy potential and
            // momentum conjugate. Only the interior half enters the balance.
            report.face_entropy_production_w_k +=
                entropy_weight * area * face_report.entropy_production_w_m2_k;
            for value in flux {
                *value *= area;
            }
        }

        let lgl = &self.duct.lgl;
        let mut diagonal = [[0.0; MAX_COMPONENTS]; MAX_DG_ORDER + 1];
        let mut left_flux = [0.0; MAX_COMPONENTS];
        let mut right_flux = [0.0; MAX_COMPONENTS];
        for (e, element) in elements.iter().enumerate() {
            let first = e * n;
            let states = &states[first..first + n];
            let rates = &mut self.trial[first * m..(first + n) * m];
            rates.fill(0.0);
            for (i, state) in states.iter().enumerate() {
                let physical = self.gas.entropy_conservative_flux(
                    state.as_cell(),
                    state.as_cell(),
                    &mut diagonal[i][..m],
                    &mut cancelled,
                )?;
                report.maximum_signal_speed_m_s =
                    report.maximum_signal_speed_m_s.max(physical.signal_speed);
                for value in &mut diagonal[i][..m] {
                    *value *= element.areas[i];
                }
            }
            for i in 0..n {
                for j in i + 1..n {
                    let pair = self.gas.quasi_1d_entropy_conservative_flux(
                        states[i].as_cell(),
                        states[j].as_cell(),
                        [element.areas[i], element.areas[j]],
                        &mut left_flux[..m],
                        &mut right_flux[..m],
                        &mut cancelled,
                    )?;
                    let qi = lgl.weights[i] * lgl.diff_matrix[i * n + j];
                    let qj = lgl.weights[j] * lgl.diff_matrix[j * n + i];
                    report.volume_entropy_defect_w_k +=
                        2.0 * qi * pair.entropy_conservative_residual_w_k;
                    for k in 0..m {
                        rates[i * m + k] -= 2.0 * qi * (left_flux[k] - diagonal[i][k]);
                        rates[j * m + k] -= 2.0 * qj * (right_flux[k] - diagonal[j][k]);
                    }
                }
            }
            let left = &self.exterior_fluxes[e * m..][..m];
            let right = &self.exterior_fluxes[(e + 1) * m..][..m];
            for k in 0..m {
                rates[k] += left[k] - diagonal[0][k];
                rates[(n - 1) * m + k] -= right[k] - diagonal[n - 1][k];
            }
            for (i, rate) in rates.chunks_exact_mut(m).enumerate() {
                for value in rate {
                    *value /= self.volumes[first + i];
                }
            }
        }
        if !report.face_entropy_production_w_k.is_finite()
            || !report.volume_entropy_defect_w_k.is_finite()
            || !self.trial.iter().all(|value| value.is_finite())
        {
            return Err(Error::Invalid("nonfinite full-energy Euler DG residual"));
        }
        if cancelled() {
            return Err(Error::Cancelled);
        }
        out.copy_from_slice(&self.trial);
        Ok(report)
    }
}

fn mirror(state: Cell<'_>) -> Cell<'_> {
    Cell {
        momentum: -state.momentum,
        ..state
    }
}
