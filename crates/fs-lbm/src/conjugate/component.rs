//! Executable [`fs_ports::component::Component`] adapter over the validated
//! voxel conjugate heat-transfer solver (`simple_flow` + `solve_energy` +
//! `transient::energy_step`, bead `frankensim-rc-1109-root-3gc12.11.19`).
//!
//! # Port contract (positive heat INTO the CHT domain)
//! - `base_heat` (`Carrier::Heat`, `PortRole::EffortIn`): receives isothermal
//!   base-wall temperature `T_base` [K] applied to `base_face`, returns exact
//!   step heat rate `Q_base_in` [W] entering the domain across `base_face`.
//! - `convection_sink` (`Carrier::Heat`, `PortRole::EffortIn`): receives
//!   airstream inlet/ambient temperature `T_in` [K] applied to `inflow_face`
//!   and `outflow_face`, returns net step heat rate `Q_air_in` [W] entering
//!   through the airstream and remaining boundaries (`-Q_outflow - Q_base_in`).
//! - `source_heat` (`Carrier::Heat`, `PortRole::FlowIn`): receives uniform
//!   solid (or domain-wide when all-fluid) volumetric heat load `Q_src` [W],
//!   returns weighted mean temperature `T_src` [K].
//! - `probes` (`Carrier::Signal`, `PortRole::SignalOut`, width 4):
//!   `[max_solid_temperature_k, max_temperature_k, q_base_in_w, advective_outflow_w]`.
//!
//! # No-claim boundaries
//! - Frozen forced-convection flow field computed once by `simple_flow`
//!   (no buoyancy feedback or variable fluid density).
//! - L4 experimental validation scope is strictly laminar flat-strip fins
//!   (`Re in [820, 2000]`); [`VoxelChtDomain::from_laminar_flow`] refuses
//!   `Re > max_laminar_re` loudly.
//! - First-order backward Euler in time; `entropy_generated_j_per_k` is
//!   reported as `0.0` (transport-closure accounting only, matching
//!   `ConductionBody`).

#![deny(unsafe_code)]

use core::cell::RefCell;
use core::fmt;
use core::num::NonZeroUsize;

use fs_blake3::DomainHasher;
use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_ports::StableId;
use fs_ports::component::{
    Class, Component, PortLayout, PortRole, PortSpec, PortTangent, Proposal, Receipt,
};

use super::domain::{FluidProperties, SolidMaterial, Voxel, VoxelDomain};
use super::energy::{
    CachedTransientEnergy, EnergyConfig, EnergySolution, ThermalFace, ThermalSetup, solve_energy,
};
use super::flow::FlowField;
use super::simple::{SimpleConfig, simple_flow};
use super::transient::{energy_step, heat_capacity};
use super::{ChtError, finite, finite_positive};
use crate::d3q19::Face3;

/// Number of scalar diagnostic outputs emitted on the `probes` signal port.
pub const CHT_PROBE_COUNT: usize = 4;

/// Maximum laminar Reynolds number admitted by the L4 flat-strip fin regime.
pub const MAX_LAMINAR_FLAT_FIN_RE: f64 = 2_000.0;

/// Codec magic/version tag for [`VoxelChtState`] durable snapshots.
const STATE_CODEC_TAG: u64 = 0x4653_4348_5456_0001;

/// Accepted/candidate state owned by `fs-system` for [`VoxelChtDomain`]:
/// one cell-centre temperature [K] per voxel in `VoxelDomain` linear order.
#[derive(Debug, Clone, PartialEq)]
pub struct VoxelChtState {
    /// Cell temperatures [K] (length `domain.cell_count()`).
    pub temperature_k: Vec<f64>,
}

impl VoxelChtState {
    /// Construct a uniform-temperature initial state.
    ///
    /// # Errors
    /// Refuses zero cells or non-positive / non-finite Kelvin temperature.
    pub fn uniform(n_cells: usize, temperature_k: f64) -> Result<Self, ChtError> {
        if n_cells == 0 {
            return Err(ChtError::InvalidDomain {
                reason: "VoxelChtState requires at least one cell".into(),
            });
        }
        finite_positive("cht_state.temperature_k", temperature_k)?;
        Ok(Self {
            temperature_k: vec![temperature_k; n_cells],
        })
    }

    /// Validate cell count and positive-finite Kelvin temperatures.
    ///
    /// # Errors
    /// Returns [`ChtError::InvalidInput`] on length mismatch or bad temperature.
    pub fn validate(&self, expected_cells: usize) -> Result<(), ChtError> {
        if self.temperature_k.len() != expected_cells {
            return Err(ChtError::InvalidInput {
                field: "cht_state.temperature_k",
                reason: format!(
                    "expected {expected_cells} cell temperatures, got {}",
                    self.temperature_k.len()
                ),
            });
        }
        for &t in &self.temperature_k {
            finite_positive("cht_state.temperature_k", t)?;
        }
        Ok(())
    }
}

/// Voxel conjugate heat-transfer domain exposed on the frozen v1
/// [`Component`] + [`PortTangent`] contract.
pub struct VoxelChtDomain {
    domain: VoxelDomain,
    fluid: FluidProperties,
    solids: Vec<SolidMaterial>,
    flow: FlowField,
    base_setup: ThermalSetup,
    energy_config: EnergyConfig,
    capacity_j_k: Vec<f64>,
    solids_present: bool,
    source_weights: Vec<f64>,
    base_face: Face3,
    inflow_face: Face3,
    outflow_face: Face3,
    reynolds_number: Option<f64>,
    ports: [PortSpec; 4],
    layout: PortLayout,
    identity_digest: [u64; 4],
    cached_transient: RefCell<Option<CachedTransientEnergy>>,
}

impl fmt::Debug for VoxelChtDomain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VoxelChtDomain")
            .field("domain", &self.domain)
            .field("fluid", &self.fluid)
            .field("solids", &self.solids)
            .field("energy_config", &self.energy_config)
            .field("base_face", &self.base_face)
            .field("inflow_face", &self.inflow_face)
            .field("outflow_face", &self.outflow_face)
            .field("reynolds_number", &self.reynolds_number)
            .finish_non_exhaustive()
    }
}

impl Clone for VoxelChtDomain {
    fn clone(&self) -> Self {
        Self {
            domain: self.domain.clone(),
            fluid: self.fluid,
            solids: self.solids.clone(),
            flow: self.flow.clone(),
            base_setup: self.base_setup.clone(),
            energy_config: self.energy_config,
            capacity_j_k: self.capacity_j_k.clone(),
            solids_present: self.solids_present,
            source_weights: self.source_weights.clone(),
            base_face: self.base_face,
            inflow_face: self.inflow_face,
            outflow_face: self.outflow_face,
            reynolds_number: self.reynolds_number,
            ports: self.ports.clone(),
            layout: self.layout.clone(),
            identity_digest: self.identity_digest,
            cached_transient: RefCell::new(None),
        }
    }
}

impl VoxelChtDomain {
    /// Construct a [`VoxelChtDomain`] over an already-solved divergence-free
    /// [`FlowField`].
    ///
    /// # Errors
    /// Refuses invalid fluid/solid properties, missing solid volumetric heat
    /// capacity, temperature-dependent solid laws unsupported by the constant-
    /// capacity `Component` tier, overlapping boundary faces, flow crossing
    /// `base_face`, or cancellation.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        domain: VoxelDomain,
        fluid: FluidProperties,
        solids: Vec<SolidMaterial>,
        flow: FlowField,
        base_setup: ThermalSetup,
        energy_config: EnergyConfig,
        base_face: Face3,
        inflow_face: Face3,
        outflow_face: Face3,
        reynolds_number: Option<f64>,
        cx: &Cx<'_>,
    ) -> Result<Self, ChtError> {
        if cx.cancel_gate().is_requested() {
            return Err(ChtError::Cancelled);
        }
        fluid.validate()?;
        domain.check_materials(solids.len())?;
        if base_face == inflow_face || base_face == outflow_face || inflow_face == outflow_face {
            return Err(ChtError::InvalidInput {
                field: "cht.faces",
                reason: "base_face, inflow_face, and outflow_face must be distinct".into(),
            });
        }
        if !base_setup.compact_components.is_empty()
            || !base_setup.fixed_temperature.is_empty()
            || !base_setup.source_face_contacts.is_empty()
            || !base_setup.compact_heat_storage.is_empty()
        {
            return Err(ChtError::InvalidInput {
                field: "cht.base_setup",
                reason: "VoxelChtDomain does not support compact components, fixed cells, or source-contact tables".into(),
            });
        }
        for solid in &solids {
            if solid.volumetric_heat_capacity_table_j_m3_k.is_some()
                || solid.has_temperature_dependent_conductivity()
            {
                return Err(ChtError::InvalidInput {
                    field: "cht.solids",
                    reason: format!(
                        "solid `{}` requires constant conductivity and volumetric heat capacity on VoxelChtDomain",
                        solid.label
                    ),
                });
            }
        }
        if let Some(re) = reynolds_number {
            finite_positive("reynolds_number", re)?;
        }

        let cells = domain.cell_count();
        let base_idx = base_face as usize;
        for c in 0..cells {
            if domain.neighbor(c, base_idx).is_none() {
                let q = flow.outward(&domain, c, base_idx);
                if q != 0.0 {
                    return Err(ChtError::FlowThroughClosedFace {
                        face: base_face,
                        net_flux_m3_s: q,
                    });
                }
            }
        }

        let init_ref = vec![300.0; cells];
        let capacity_j_k = heat_capacity(
            &domain,
            &fluid,
            &solids,
            &base_setup,
            &init_ref,
            cx.cancel_gate(),
        )?;
        let solids_present = (0..cells).any(|c| !domain.is_fluid(c));
        let mut source_weights = vec![0.0; cells];
        if solids_present {
            let mut total_vol = 0.0;
            for c in 0..cells {
                if !domain.is_fluid(c) {
                    total_vol += domain.volume(c);
                }
            }
            for (c, w) in source_weights.iter_mut().enumerate() {
                if !domain.is_fluid(c) {
                    *w = domain.volume(c) / total_vol;
                }
            }
        } else {
            let total_vol: f64 = (0..cells).map(|c| domain.volume(c)).sum();
            for (c, w) in source_weights.iter_mut().enumerate() {
                *w = domain.volume(c) / total_vol;
            }
        }

        let ports = build_ports()?;
        let layout = PortLayout::new(&ports).map_err(|err| ChtError::InvalidInput {
            field: "cht.ports",
            reason: format!("invalid VoxelChtDomain port layout: {err:?}"),
        })?;
        let identity_digest = compute_identity_digest(
            &domain,
            &fluid,
            &solids,
            &flow,
            &base_setup,
            &energy_config,
            base_face,
            inflow_face,
            outflow_face,
        );

        Ok(Self {
            domain,
            fluid,
            solids,
            flow,
            base_setup,
            energy_config,
            capacity_j_k,
            solids_present,
            source_weights,
            base_face,
            inflow_face,
            outflow_face,
            reynolds_number,
            ports,
            layout,
            identity_digest,
            cached_transient: RefCell::new(None),
        })
    }

    /// Solve steady laminar flow with `simple_flow` and wrap the converged
    /// velocity field as a [`VoxelChtDomain`], refusing `reynolds_number >
    /// max_laminar_re` loudly.
    ///
    /// # Errors
    /// Refuses non-finite/non-positive or supercritical `reynolds_number`,
    /// flow solver non-convergence, invalid domain/cards, or cancellation.
    #[allow(clippy::too_many_arguments)]
    pub fn from_laminar_flow(
        domain: VoxelDomain,
        fluid: FluidProperties,
        solids: Vec<SolidMaterial>,
        flow_config: &SimpleConfig,
        base_setup: ThermalSetup,
        energy_config: EnergyConfig,
        base_face: Face3,
        inflow_face: Face3,
        outflow_face: Face3,
        reynolds_number: f64,
        max_laminar_re: f64,
        cx: &Cx<'_>,
    ) -> Result<Self, ChtError> {
        if cx.cancel_gate().is_requested() {
            return Err(ChtError::Cancelled);
        }
        finite_positive("reynolds_number", reynolds_number)?;
        finite_positive("max_laminar_re", max_laminar_re)?;
        if reynolds_number > max_laminar_re {
            return Err(ChtError::InvalidInput {
                field: "reynolds_number",
                reason: format!(
                    "Reynolds number {reynolds_number:.3} exceeds laminar CHT ceiling {max_laminar_re:.3}"
                ),
            });
        }
        let solved = simple_flow(&domain, &fluid, flow_config, cx.cancel_gate())?;
        Self::new(
            domain,
            fluid,
            solids,
            solved.field,
            base_setup,
            energy_config,
            base_face,
            inflow_face,
            outflow_face,
            Some(reynolds_number),
            cx,
        )
    }

    /// Underlying voxel grid.
    #[must_use]
    pub const fn domain(&self) -> &VoxelDomain {
        &self.domain
    }

    /// Fluid thermophysical properties.
    #[must_use]
    pub const fn fluid(&self) -> &FluidProperties {
        &self.fluid
    }

    /// Solid material table.
    #[must_use]
    pub fn solids(&self) -> &[SolidMaterial] {
        &self.solids
    }

    /// Pre-solved divergence-free face flux field.
    #[must_use]
    pub const fn flow(&self) -> &FlowField {
        &self.flow
    }

    /// Declared channel Reynolds number when constructed via [`Self::from_laminar_flow`].
    #[must_use]
    pub const fn reynolds_number(&self) -> Option<f64> {
        self.reynolds_number
    }

    /// Build a uniform initial [`VoxelChtState`] for this domain.
    ///
    /// # Errors
    /// Refuses non-positive / non-finite temperature.
    pub fn uniform_state(&self, temperature_k: f64) -> Result<VoxelChtState, ChtError> {
        VoxelChtState::uniform(self.domain.cell_count(), temperature_k)
    }

    /// Solve the exact steady-state conjugate energy equation for prescribed
    /// port boundary values `(t_base_k, t_inlet_k, q_source_w)` using the
    /// exact validated `solve_energy` kernel (bit-identical to `cooling-cht`).
    ///
    /// # Errors
    /// Propagates input validation, Krylov non-convergence, or cancellation.
    pub fn solve_steady(
        &self,
        t_base_k: f64,
        t_inlet_k: f64,
        q_source_w: f64,
        cx: &Cx<'_>,
    ) -> Result<EnergySolution, ChtError> {
        if cx.cancel_gate().is_requested() {
            return Err(ChtError::Cancelled);
        }
        let setup = self.build_step_setup(t_base_k, t_inlet_k, q_source_w)?;
        solve_energy(
            &self.domain,
            &self.fluid,
            &self.solids,
            &self.flow,
            &setup,
            &self.energy_config,
            cx.cancel_gate(),
        )
    }

    /// Exact diffusive heat rate [W] entering the domain through `base_face`
    /// held at `t_base_k` [K], using the identical half-cell two-point
    /// conductance assembled by `energy::solve_energy`.
    #[must_use]
    pub fn base_face_inflow_w(&self, temperatures: &[f64], t_base_k: f64) -> f64 {
        let f = self.base_face as usize;
        let axis = f / 2;
        let mut q_in_w = 0.0;
        for (c, &t_cell) in temperatures.iter().enumerate() {
            if self.domain.neighbor(c, f).is_none() {
                let area = self.domain.face_area(c, axis);
                let half_c = 0.5 * self.domain.widths(c)[axis];
                let k_axis = match self.domain.voxel_at(c) {
                    Voxel::Fluid => self.fluid.conductivity_w_m_k,
                    Voxel::Solid(m) => {
                        let s = &self.solids[usize::from(m)];
                        s.orthotropic_w_m_k
                            .map_or(s.conductivity_w_m_k, |o| o[axis])
                    }
                };
                let g = area * k_axis / half_c;
                q_in_w += g * (t_base_k - t_cell);
            }
        }
        q_in_w
    }

    fn build_step_setup(
        &self,
        t_base_k: f64,
        t_inlet_k: f64,
        q_source_w: f64,
    ) -> Result<ThermalSetup, ChtError> {
        finite_positive("cht.base_heat.temperature_k", t_base_k)?;
        finite_positive("cht.convection_sink.temperature_k", t_inlet_k)?;
        finite("cht.source_heat.power_w", q_source_w)?;

        let mut setup = self.base_setup.clone();
        setup.faces[self.base_face as usize] = ThermalFace::Temperature(t_base_k);
        setup.faces[self.inflow_face as usize] = ThermalFace::Inflow {
            temperature: t_inlet_k,
        };
        setup.faces[self.outflow_face as usize] = ThermalFace::Outflow {
            backflow_temperature: t_inlet_k,
        };

        let cells = self.domain.cell_count();
        if setup.power_w.is_empty() {
            if q_source_w != 0.0 {
                setup.power_w = self.source_weights.iter().map(|w| w * q_source_w).collect();
            }
        } else if setup.power_w.len() == cells {
            for (dst, &w) in setup.power_w.iter_mut().zip(&self.source_weights) {
                *dst += w * q_source_w;
            }
        } else {
            return Err(ChtError::InvalidInput {
                field: "thermal.power_w",
                reason: format!(
                    "expected {cells} entries in base_setup.power_w, got {}",
                    setup.power_w.len()
                ),
            });
        }
        Ok(setup)
    }

    fn stored_energy_of_temperatures(&self, temperatures: &[f64]) -> f64 {
        self.capacity_j_k
            .iter()
            .zip(temperatures)
            .map(|(c, t)| c * t)
            .sum()
    }

    fn eval_outputs_into(
        &self,
        old: &VoxelChtState,
        dt_s: f64,
        inputs: &[f64],
        out_state: Option<&mut VoxelChtState>,
        cx: &Cx<'_>,
    ) -> Result<([f64; 3 + CHT_PROBE_COUNT], Receipt), ChtError> {
        if cx.cancel_gate().is_requested() {
            return Err(ChtError::Cancelled);
        }
        old.validate(self.domain.cell_count())?;
        finite_positive("dt_s", dt_s)?;
        if inputs.len() != self.layout.input_len() {
            return Err(ChtError::InvalidInput {
                field: "inputs",
                reason: format!(
                    "expected {} port inputs, got {}",
                    self.layout.input_len(),
                    inputs.len()
                ),
            });
        }
        let (t_base_k, t_inlet_k, q_source_w) = (inputs[0], inputs[1], inputs[2]);
        finite_positive("cht.base_heat.temperature_k", t_base_k)?;
        finite_positive("cht.convection_sink.temperature_k", t_inlet_k)?;
        finite("cht.source_heat.power_w", q_source_w)?;

        {
            let mut slot = self.cached_transient.borrow_mut();
            let needs_build = !slot
                .as_ref()
                .is_some_and(|cached| cached.matches_dt(dt_s));
            if needs_build {
                *slot = CachedTransientEnergy::build(
                    &self.domain,
                    &self.fluid,
                    &self.solids,
                    &self.flow,
                    &self.base_setup,
                    &self.energy_config,
                    &self.capacity_j_k,
                    self.base_face,
                    self.inflow_face,
                    self.outflow_face,
                    dt_s,
                    cx.cancel_gate(),
                )?;
            }
            if let Some(cached) = slot.as_mut() {
                let out_vec = out_state.map(|s| &mut s.temperature_k);
                let step_out = cached.solve_into(
                    &self.domain,
                    &self.fluid,
                    &self.flow,
                    &self.base_setup,
                    &self.energy_config,
                    &self.capacity_j_k,
                    &self.source_weights,
                    self.solids_present,
                    self.base_face,
                    self.inflow_face,
                    self.outflow_face,
                    &old.temperature_k,
                    t_base_k,
                    t_inlet_k,
                    q_source_w,
                    out_vec,
                    cx.cancel_gate(),
                )?;
                let solved_t = cached.temperature();
                let q_base_in = self.base_face_inflow_w(solved_t, t_base_k);
                let q_air_in = -(step_out.boundary_outflow_j / dt_s) - q_base_in;
                let t_src: f64 = self
                    .source_weights
                    .iter()
                    .zip(solved_t)
                    .map(|(w, t)| w * t)
                    .sum();
                let max_solid = if self.solids_present {
                    step_out.max_solid_temperature_k
                } else {
                    step_out.max_temperature_k
                };
                let e_old = self.stored_energy_of_temperatures(&old.temperature_k);
                let e_new = self.stored_energy_of_temperatures(solved_t);
                let port_scale = dt_s * (q_base_in.abs() + q_air_in.abs() + q_source_w.abs());
                let energy_tol =
                    1024.0 * f64::EPSILON * (e_old.abs() + e_new.abs() + port_scale + 1.0)
                        + 4.0 * step_out.closure_j.abs();
                let receipt = Receipt {
                    stored_change_j: step_out.stored_energy_change_j,
                    dissipated_j: 0.0,
                    numerical_loss_j: -step_out.closure_j,
                    entropy_generated_j_per_k: 0.0,
                    energy_tolerance_j: energy_tol,
                    residual: step_out.relative_residual,
                    tolerance: self.energy_config.tolerance,
                };
                let outputs = [
                    q_base_in,
                    q_air_in,
                    t_src,
                    max_solid,
                    step_out.max_temperature_k,
                    q_base_in,
                    step_out.advective_outflow_w,
                ];
                return Ok((outputs, receipt));
            }
        }

        let setup = self.build_step_setup(t_base_k, t_inlet_k, q_source_w)?;
        let storage: Vec<f64> = self.capacity_j_k.iter().map(|c| c / dt_s).collect();
        let (sol, rec) = energy_step(
            &self.domain,
            &self.fluid,
            &self.solids,
            &self.flow,
            &setup,
            &self.energy_config,
            (&self.capacity_j_k, &storage),
            &old.temperature_k,
            (dt_s, dt_s, self.solids_present),
            None,
            None,
            cx.cancel_gate(),
        )?;

        let q_base_in = self.base_face_inflow_w(&sol.temperature, t_base_k);
        let q_air_in = -(rec.boundary_outflow_j / dt_s) - q_base_in;
        let t_src: f64 = self
            .source_weights
            .iter()
            .zip(&sol.temperature)
            .map(|(w, t)| w * t)
            .sum();
        let max_solid = if self.solids_present {
            rec.max_solid_temperature_k
        } else {
            rec.max_temperature_k
        };

        let e_old = self.stored_energy_of_temperatures(&old.temperature_k);
        let e_new = self.stored_energy_of_temperatures(&sol.temperature);
        if let Some(dst) = out_state {
            dst.temperature_k.clear();
            dst.temperature_k.extend_from_slice(&sol.temperature);
        }
        let port_scale = dt_s * (q_base_in.abs() + q_air_in.abs() + q_source_w.abs());
        let energy_tol = 1024.0 * f64::EPSILON * (e_old.abs() + e_new.abs() + port_scale + 1.0)
            + 4.0 * rec.closure_j.abs();

        let receipt = Receipt {
            stored_change_j: rec.stored_energy_change_j,
            dissipated_j: 0.0,
            numerical_loss_j: -rec.closure_j,
            entropy_generated_j_per_k: 0.0,
            energy_tolerance_j: energy_tol,
            residual: sol.report.relative_residual,
            tolerance: self.energy_config.tolerance,
        };
        let outputs = [
            q_base_in,
            q_air_in,
            t_src,
            max_solid,
            rec.max_temperature_k,
            q_base_in,
            sol.report.balance.advective_outflow_w,
        ];
        Ok((outputs, receipt))
    }

    fn tangent_column(
        &self,
        old: &VoxelChtState,
        dt_s: f64,
        inputs: &[f64],
        col: usize,
        cx: &Cx<'_>,
    ) -> Result<[f64; 3 + CHT_PROBE_COUNT], ChtError> {
        let h = 1.0e-3 * inputs[col].abs().max(1.0);
        let mut plus = [inputs[0], inputs[1], inputs[2]];
        let mut minus = plus;
        plus[col] += h;
        minus[col] -= h;
        let (y_plus, _) = self.eval_outputs_into(old, dt_s, &plus, None, cx)?;
        let (y_minus, _) = self.eval_outputs_into(old, dt_s, &minus, None, cx)?;
        let inv_2h = 0.5 / h;
        let mut deriv = [0.0; 3 + CHT_PROBE_COUNT];
        for i in 0..deriv.len() {
            deriv[i] = (y_plus[i] - y_minus[i]) * inv_2h;
        }
        Ok(deriv)
    }
}

impl Component for VoxelChtDomain {
    type State = VoxelChtState;
    type Error = ChtError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-lbm::VoxelChtDomain",
        state_family: "voxel-cht-temperature-v1",
        schema_grammar: "per-voxel cell-centre temperatures [K] in VoxelDomain linear order (x fastest, y, z)",
        codec_grammar: "little-endian u64 words: codec tag, cell_count, then cell_count f64 Kelvin bit patterns",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        state.validate(self.domain.cell_count())?;
        Ok(self
            .capacity_j_k
            .iter()
            .zip(&state.temperature_k)
            .map(|(c, t)| c * t)
            .sum())
    }

    fn propose(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        new: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        if outputs.len() != self.layout.output_len() {
            return Err(ChtError::InvalidInput {
                field: "outputs",
                reason: format!(
                    "expected {} port outputs, got {}",
                    self.layout.output_len(),
                    outputs.len()
                ),
            });
        }
        let (out_vals, receipt) = self.eval_outputs_into(old, dt_s, inputs, Some(new), cx)?;
        outputs.copy_from_slice(&out_vals);
        Ok(Proposal::Step(receipt))
    }

    fn encode_state(&self, state: &Self::State, words: &mut Vec<u64>) -> bool {
        if state.validate(self.domain.cell_count()).is_err() {
            return false;
        }
        words.push(STATE_CODEC_TAG);
        words.push(state.temperature_k.len() as u64);
        words.extend(state.temperature_k.iter().map(|t| t.to_bits()));
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Self::State> {
        let cells = self.domain.cell_count();
        if words.len() != 2 + cells || words[0] != STATE_CODEC_TAG || words[1] != cells as u64 {
            return None;
        }
        let temperature_k: Vec<f64> = words[2..].iter().copied().map(f64::from_bits).collect();
        let state = VoxelChtState { temperature_k };
        state.validate(cells).ok().map(|()| state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend_from_slice(&self.identity_digest);
    }
}

impl PortTangent for VoxelChtDomain {
    fn jvp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        if cx.cancel_gate().is_requested() {
            return Err(ChtError::Cancelled);
        }
        old.validate(self.domain.cell_count())?;
        finite_positive("dt_s", dt_s)?;
        if inputs.len() != self.layout.input_len()
            || d_inputs.len() != self.layout.input_len()
            || d_outputs.len() != self.layout.output_len()
        {
            return Err(ChtError::InvalidInput {
                field: "port_tangent",
                reason: "jvp slice length mismatch".into(),
            });
        }
        d_outputs.fill(0.0);
        for (col, &du) in d_inputs.iter().enumerate() {
            if !du.is_finite() {
                return Err(ChtError::InvalidInput {
                    field: "d_inputs",
                    reason: "jvp direction must be finite".into(),
                });
            }
            if du == 0.0 {
                continue;
            }
            let deriv = self.tangent_column(old, dt_s, inputs, col, cx)?;
            for (dst, &d) in d_outputs.iter_mut().zip(&deriv) {
                *dst += d * du;
            }
        }
        Ok(())
    }

    fn vjp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        if cx.cancel_gate().is_requested() {
            return Err(ChtError::Cancelled);
        }
        old.validate(self.domain.cell_count())?;
        finite_positive("dt_s", dt_s)?;
        if inputs.len() != self.layout.input_len()
            || bar_outputs.len() != self.layout.output_len()
            || bar_inputs.len() != self.layout.input_len()
        {
            return Err(ChtError::InvalidInput {
                field: "port_tangent",
                reason: "vjp slice length mismatch".into(),
            });
        }
        if !bar_outputs.iter().all(|v| v.is_finite()) {
            return Err(ChtError::InvalidInput {
                field: "bar_outputs",
                reason: "vjp cotangent must be finite".into(),
            });
        }
        bar_inputs.fill(0.0);
        if bar_outputs.iter().all(|&v| v == 0.0) {
            return Ok(());
        }
        for (col, slot) in bar_inputs.iter_mut().enumerate() {
            let deriv = self.tangent_column(old, dt_s, inputs, col, cx)?;
            *slot = deriv.iter().zip(bar_outputs).map(|(d, b)| d * b).sum();
        }
        Ok(())
    }
}

fn build_ports() -> Result<[PortSpec; 4], ChtError> {
    let mk_id = |name: &'static str| {
        StableId::new(name).map_err(|_| ChtError::InvalidInput {
            field: name,
            reason: "invalid port stable id".into(),
        })
    };
    let base_heat =
        PortSpec::heat(mk_id("base_heat")?, PortRole::EffortIn).map_err(|err| {
            ChtError::InvalidInput {
                field: "base_heat",
                reason: format!("{err:?}"),
            }
        })?;
    let convection_sink = PortSpec::heat(mk_id("convection_sink")?, PortRole::EffortIn).map_err(
        |err| ChtError::InvalidInput {
            field: "convection_sink",
            reason: format!("{err:?}"),
        },
    )?;
    let source_heat = PortSpec::heat(mk_id("source_heat")?, PortRole::FlowIn).map_err(|err| {
        ChtError::InvalidInput {
            field: "source_heat",
            reason: format!("{err:?}"),
        }
    })?;
    let probe_width = NonZeroUsize::new(CHT_PROBE_COUNT).expect("CHT_PROBE_COUNT > 0");
    let probes = PortSpec::signal_out(mk_id("probes")?, probe_width);
    Ok([base_heat, convection_sink, source_heat, probes])
}

#[allow(clippy::too_many_arguments)]
fn compute_identity_digest(
    domain: &VoxelDomain,
    fluid: &FluidProperties,
    solids: &[SolidMaterial],
    flow: &FlowField,
    base_setup: &ThermalSetup,
    energy_config: &EnergyConfig,
    base_face: Face3,
    inflow_face: Face3,
    outflow_face: Face3,
) -> [u64; 4] {
    let mut h = DomainHasher::new("frankensim.fs_lbm.voxel_cht_component.v1");
    let dims = domain.dims();
    for d in dims {
        h.update(&(d as u64).to_le_bytes());
    }
    for axis in 0..3 {
        for i in 0..dims[axis] {
            h.update(&domain.width(axis, i).to_bits().to_le_bytes());
        }
    }
    for c in 0..domain.cell_count() {
        let tag: u32 = match domain.voxel_at(c) {
            Voxel::Fluid => 0,
            Voxel::Solid(m) => 1 + u32::from(m),
        };
        h.update(&tag.to_le_bytes());
    }
    for v in [
        fluid.density_kg_m3,
        fluid.specific_heat_j_kg_k,
        fluid.conductivity_w_m_k,
        fluid.kinematic_viscosity_m2_s,
    ] {
        h.update(&v.to_bits().to_le_bytes());
    }
    h.update(&(solids.len() as u64).to_le_bytes());
    for s in solids {
        h.update(&s.conductivity_w_m_k.to_bits().to_le_bytes());
        h.update(&s.volumetric_heat_capacity_j_m3_k.unwrap_or(0.0).to_bits().to_le_bytes());
        if let Some(o) = s.orthotropic_w_m_k {
            h.update(&[1]);
            for k in o {
                h.update(&k.to_bits().to_le_bytes());
            }
        } else {
            h.update(&[0]);
        }
    }
    for arr in flow.face_arrays() {
        h.update(&(arr.len() as u64).to_le_bytes());
        for &q in arr {
            h.update(&q.to_bits().to_le_bytes());
        }
    }
    h.update(&[base_face as u8, inflow_face as u8, outflow_face as u8]);
    h.update(&(energy_config.scheme as u8).to_le_bytes());
    h.update(&energy_config.tolerance.to_bits().to_le_bytes());
    h.update(&(base_setup.power_w.len() as u64).to_le_bytes());
    for &p in &base_setup.power_w {
        h.update(&p.to_bits().to_le_bytes());
    }
    let digest = h.finalize();
    let bytes = digest.as_bytes();
    [
        u64::from_le_bytes(bytes[0..8].try_into().unwrap()),
        u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
        u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
        u64::from_le_bytes(bytes[24..32].try_into().unwrap()),
    ]
}
