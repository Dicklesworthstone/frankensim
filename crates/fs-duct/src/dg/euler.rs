//! Semidiscrete full-energy Euler flow on the duct's LGL mesh.
//!
//! The volume discretization uses the two oriented area-integrated fluxes
//! from the source gas. Their unequal pressure forces include the geometric
//! momentum source. Equal-area interfaces use the entropy-stable gas flux.

use super::{DgBoundary, DgDuct, DgMedium, GasState, LglRule, MAX_DG_ORDER};
use fs_gas::multicomponent::{Cell, Conserved, Error, MAX_SPECIES, MixtureGas};

mod capture;
pub use super::nonlinear::IsentropicShockCapture as DgEulerShockCapture;
mod step;
pub use step::{DgEulerElementEntropy, DgEulerStep, DgEulerStepControl, DgEulerStepper};
mod viscous;
pub use viscous::DgEulerViscousReport;
mod thermal;
pub use thermal::DgEulerThermalReport;
mod radiation;
pub use radiation::DgEulerRadiationReport;
mod acoustic;
pub use acoustic::DgEulerAcousticReport;

const MAX_COMPONENTS: usize = MAX_SPECIES + 2;

/// Signed contributions to the mathematical entropy rate of the spatial residual.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DgEulerSpatialReport {
    /// Largest endpoint acoustic signal speed [m/s].
    pub maximum_signal_speed_m_s: f64,
    /// Production by all interior faces and reflecting ends [W/K].
    pub face_entropy_production_w_k: f64,
    /// Weighted production at subcell faces within elements [W/K].
    pub subcell_entropy_production_w_k: f64,
    /// Weighted entropy-conservative volume-pair defects [W/K].
    pub volume_entropy_defect_w_k: f64,
}

/// Closed, inviscid Euler spatial operator with a reusable residual workspace.
///
/// The caller supplies conservative densities in element-major LGL order.
/// This operator evaluates their instantaneous rates with optional subcell
/// blending. Time advancement and external work have separate discretizations.
pub struct DgEulerSpatial<'a> {
    duct: &'a DgDuct<GasState>,
    gas: &'a MixtureGas,
    volumes: Vec<f64>,
    face_areas: Vec<f64>,
    exterior_fluxes: Vec<f64>,
    trial: Vec<f64>,
    radiation: Option<radiation::RadiationOutlet>,
    acoustic: [Option<acoustic::AcousticBoundary>; 2],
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
        if self.memory_dofs != 0 || self.viscothermal.is_some() {
            return Err(Error::Invalid(
                "full-energy Euler DG requires an explicit wall step",
            ));
        }
        self.euler_geometry(gas)
    }

    /// Start the closed full-energy stepper using the uniform Bessel series
    /// resistance and pole data stamped by [Self::with_viscothermal].
    ///
    /// The series law exchanges momentum with the gas and deposits its
    /// irreversible loss as internal energy. This entry point selects the
    /// viscous series response. It models rigid circular walls and closed ends.
    pub fn nonlinear_euler_viscous<'a>(
        &'a self,
        gas: &'a MixtureGas,
    ) -> Result<DgEulerStepper<'a>, Error> {
        let Some(super::viscothermal::ViscothermalMemory::Uniform(law)) = &self.viscothermal else {
            return Err(Error::Invalid(
                "full-energy Euler DG requires uniform Bessel pole data",
            ));
        };
        let spatial = self.euler_geometry(gas)?;
        let wall = viscous::ViscousWall::new(&spatial, law, self.gas.density)?;
        Ok(spatial.into_viscous_stepper(wall))
    }

    /// Start closed full-energy DG with the admitted uniform Bessel series
    /// and thermal shunt stamped by [Self::with_viscothermal].
    ///
    /// The outer reservoir is held at the stamped material temperature.
    /// The evolving wall temperatures and accumulated reservoir heat
    /// participate in the combined energy and entropy balances.
    pub fn nonlinear_euler_viscothermal<'a>(
        &'a self,
        gas: &'a MixtureGas,
    ) -> Result<DgEulerStepper<'a>, Error> {
        let Some(super::viscothermal::ViscothermalMemory::Uniform(law)) = &self.viscothermal else {
            return Err(Error::Invalid(
                "full-energy Euler DG requires uniform Bessel pole data",
            ));
        };
        let spatial = self.euler_geometry(gas)?;
        let mut wall = viscous::ViscousWall::new(&spatial, law, self.gas.density)?;
        wall.thermal = Some(thermal::ThermalWall::new(&spatial, law)?);
        Ok(spatial.into_viscous_stepper(wall))
    }

    fn euler_geometry<'a>(&'a self, gas: &'a MixtureGas) -> Result<DgEulerSpatial<'a>, Error> {
        if self.inlet != DgBoundary::Closed
            || self.outlet != DgBoundary::Closed
            || self.gas_field.is_some()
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
        let mut face_areas = Vec::with_capacity(self.elements.len() + 1);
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
            face_areas.push(previous_area.map_or(first_area, |area| 0.5 * area + 0.5 * first_area));
            previous_area = element.areas.last().copied();
            for (&weight, &area) in self.lgl.weights.iter().zip(&element.areas) {
                let volume = 0.5 * element.length * weight * area;
                if !volume.is_finite() || volume <= 0.0 {
                    return Err(Error::Invalid("full-energy Euler DG nodal volume"));
                }
                volumes.push(volume);
            }
        }
        face_areas.push(previous_area.expect("admitted duct has elements"));
        let exterior_fluxes = vec![0.0; face_areas.len() * m];
        Ok(DgEulerSpatial {
            duct: self,
            gas,
            volumes,
            face_areas,
            exterior_fluxes,
            trial: vec![0.0; self.field_dofs * m],
            radiation: None,
            acoustic: [None, None],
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
        cancelled: impl FnMut() -> bool,
    ) -> Result<DgEulerSpatialReport, Error> {
        self.residual_with_subcell_blend(states, &[], out, cancelled)
    }

    /// Evaluate the same rates with one subcell fraction in [0, 1] per element.
    ///
    /// An empty slice selects pure DG everywhere. Both residuals use the same
    /// element face flux, so a blend can vary between elements and still
    /// conserve species and total energy. Refusal leaves the output untouched.
    /// The fraction selects spatial dissipation. A caller still needs a
    /// finite-step caloric and positivity check.
    pub fn residual_with_subcell_blend(
        &mut self,
        states: &[Conserved],
        subcell_fractions: &[f64],
        out: &mut [f64],
        cancelled: impl FnMut() -> bool,
    ) -> Result<DgEulerSpatialReport, Error> {
        self.residual_stage(states, subcell_fractions, 0.0, out, cancelled)
    }

    fn residual_stage(
        &mut self,
        states: &[Conserved],
        subcell_fractions: &[f64],
        incident_pa: f64,
        out: &mut [f64],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<DgEulerSpatialReport, Error> {
        if out.len() != self.trial.len() {
            return Err(Error::Invalid("full-energy Euler DG residual dimensions"));
        }
        self.validate_field(states, subcell_fractions)?;
        let n = self.duct.lgl.nodes.len();
        let m = self.gas.species_count() + 2;
        let elements = &self.duct.elements;
        let mut report = DgEulerSpatialReport::default();
        // Each interior flux has one owner and is applied to both traces.
        for (face, flux) in self.exterior_fluxes.chunks_exact_mut(m).enumerate() {
            let area = self.face_areas[face];
            if (face == 0 || face == elements.len())
                && let Some(acoustic) = &mut self.acoustic[usize::from(face != 0)]
            {
                let (node, drive) = if face == 0 {
                    (0, incident_pa)
                } else {
                    (face * n - 1, 0.0)
                };
                let speed = acoustic.flux(
                    self.gas,
                    states[node].as_cell(),
                    drive,
                    flux,
                    &mut cancelled,
                )?;
                report.maximum_signal_speed_m_s = report.maximum_signal_speed_m_s.max(speed);
                continue;
            }
            if face == elements.len()
                && let Some(outlet) = &mut self.radiation
            {
                let speed = outlet.flux(
                    self.gas,
                    states[face * n - 1].as_cell(),
                    flux,
                    &mut cancelled,
                )?;
                report.maximum_signal_speed_m_s = report.maximum_signal_speed_m_s.max(speed);
                continue;
            }
            let (left, right, entropy_weight) = if face == 0 {
                let interior = states[0].as_cell();
                (mirror(interior), interior, 0.5)
            } else if face == elements.len() {
                let interior = states[face * n - 1].as_cell();
                (interior, mirror(interior), 0.5)
            } else {
                (
                    states[face * n - 1].as_cell(),
                    states[face * n].as_cell(),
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

        for (e, element) in elements.iter().enumerate() {
            let first = e * n;
            let states = &states[first..first + n];
            let rates = &mut self.trial[first * m..(first + n) * m];
            rates.fill(0.0);
            let left = &self.exterior_fluxes[e * m..][..m];
            let right = &self.exterior_fluxes[(e + 1) * m..][..m];
            let blend = subcell_fractions.get(e).copied().unwrap_or(0.0);
            if blend < 1.0 {
                let (speed, defect) = dg_rates(
                    self.gas,
                    &self.duct.lgl,
                    states,
                    &element.areas,
                    [left, right],
                    rates,
                    &mut cancelled,
                )?;
                report.maximum_signal_speed_m_s = report.maximum_signal_speed_m_s.max(speed);
                report.volume_entropy_defect_w_k += (1.0 - blend) * defect;
            }
            if blend > 0.0 {
                let (speed, production) = add_subcell_rates(
                    self.gas,
                    states,
                    &element.areas,
                    [(self.face_areas[e], left), (self.face_areas[e + 1], right)],
                    rates,
                    blend,
                    &mut cancelled,
                )?;
                report.maximum_signal_speed_m_s = report.maximum_signal_speed_m_s.max(speed);
                report.subcell_entropy_production_w_k += blend * production;
            }
            for (i, rate) in rates.chunks_exact_mut(m).enumerate() {
                for value in rate {
                    *value /= self.volumes[first + i];
                }
            }
        }
        if !report.face_entropy_production_w_k.is_finite()
            || !report.volume_entropy_defect_w_k.is_finite()
            || !report.subcell_entropy_production_w_k.is_finite()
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

    fn validate_field(&self, states: &[Conserved], subcell_fractions: &[f64]) -> Result<(), Error> {
        if states.len() != self.volumes.len() {
            return Err(Error::Invalid("full-energy Euler DG residual dimensions"));
        }
        if !subcell_fractions.is_empty()
            && (subcell_fractions.len() != self.duct.elements.len()
                || subcell_fractions.iter().any(|x| !(0.0..=1.0).contains(x)))
        {
            return Err(Error::Invalid("full-energy Euler DG subcell fractions"));
        }
        Ok(())
    }
}

fn dg_rates(
    gas: &MixtureGas,
    lgl: &LglRule,
    states: &[Conserved],
    areas: &[f64],
    [left, right]: [&[f64]; 2],
    rates: &mut [f64],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(f64, f64), Error> {
    let n = states.len();
    let m = gas.species_count() + 2;
    let mut speed: f64 = 0.0;
    let mut defect = 0.0;
    let first = gas.prepare_entropy_flux_state(states[0].as_cell(), &mut *cancelled)?;
    let mut prepared = [first; MAX_DG_ORDER + 1];
    for (slot, state) in prepared[1..n].iter_mut().zip(&states[1..]) {
        *slot = gas.prepare_entropy_flux_state(state.as_cell(), &mut *cancelled)?;
    }
    let mut diagonal = [[0.0; MAX_COMPONENTS]; MAX_DG_ORDER + 1];
    for (i, state) in prepared[..n].iter().enumerate() {
        let physical = gas.entropy_flux_diagonal(state, &mut diagonal[i][..m], &mut *cancelled)?;
        speed = speed.max(physical.signal_speed);
        for value in &mut diagonal[i][..m] {
            *value *= areas[i];
        }
    }
    let mut flux_i = [0.0; MAX_COMPONENTS];
    let mut flux_j = [0.0; MAX_COMPONENTS];
    for i in 0..n {
        for j in i + 1..n {
            let pair = gas.quasi_1d_entropy_conservative_flux_prepared(
                [&prepared[i], &prepared[j]],
                [areas[i], areas[j]],
                &mut flux_i[..m],
                &mut flux_j[..m],
                &mut *cancelled,
            )?;
            let qi = lgl.weights[i] * lgl.diff_matrix[i * n + j];
            let qj = lgl.weights[j] * lgl.diff_matrix[j * n + i];
            defect += 2.0 * qi * pair.entropy_conservative_residual_w_k;
            for k in 0..m {
                rates[i * m + k] -= 2.0 * qi * (flux_i[k] - diagonal[i][k]);
                rates[j * m + k] -= 2.0 * qj * (flux_j[k] - diagonal[j][k]);
            }
        }
    }
    for k in 0..m {
        rates[k] += left[k] - diagonal[0][k];
        rates[(n - 1) * m + k] -= right[k] - diagonal[n - 1][k];
    }
    Ok((speed, defect))
}

fn add_subcell_rates(
    gas: &MixtureGas,
    states: &[Conserved],
    areas: &[f64],
    ends: [(f64, &[f64]); 2],
    rates: &mut [f64],
    blend: f64,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(f64, f64), Error> {
    let momentum = gas.species_count();
    let m = momentum + 2;
    let mut pressure = [0.0; MAX_DG_ORDER + 1];
    for (p, state) in pressure.iter_mut().zip(states) {
        *p = gas.primitive(state.as_cell(), &mut *cancelled)?.pressure;
    }
    for rate in &mut *rates {
        *rate *= 1.0 - blend;
    }
    // Each subcell contributes its own pressure times the difference of
    // its face areas. Contracting that source with u/T yields the same
    // geometric entropy potential used at the shared face.
    let mut flux = [0.0; MAX_COMPONENTS];
    let mut speed: f64 = 0.0;
    let mut production = 0.0;
    for i in 0..states.len() - 1 {
        let j = i + 1;
        let area = 0.5 * areas[i] + 0.5 * areas[j];
        let face = gas.entropy_stable_flux(
            states[i].as_cell(),
            states[j].as_cell(),
            &mut flux[..m],
            &mut *cancelled,
        )?;
        speed = speed.max(face.signal_speed);
        production += area * face.entropy_production_w_m2_k;
        for k in 0..m {
            let value = flux[k] * area;
            if k == momentum {
                rates[i * m + k] -= blend * (value - area * pressure[i]);
                rates[j * m + k] += blend * (value - area * pressure[j]);
            } else {
                let transfer = blend * value;
                rates[i * m + k] -= transfer;
                rates[j * m + k] += transfer;
            }
        }
    }
    for ((area, flux), (i, sign)) in ends.into_iter().zip([(0, 1.0), (states.len() - 1, -1.0)]) {
        for k in 0..m {
            let source = if k == momentum {
                area * pressure[i]
            } else {
                0.0
            };
            rates[i * m + k] += sign * blend * (flux[k] - source);
        }
    }
    Ok((speed, production))
}

fn mirror(state: Cell<'_>) -> Cell<'_> {
    Cell {
        momentum: -state.momentum,
        ..state
    }
}
