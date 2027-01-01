//! Executable [`fs_ports::component::Component`] adapter for the 1D ALE
//! deformable multiphase porous solver ([`PorousBody1d`]).
//!
//! # Port Contract (All Storage Ports Use `PortRole::FlowIn`, Positive INTO Body)
//! - `surface_heat_inner` (optional, `Slab` only): scalar `Carrier::Heat`
//! - `surface_heat_outer`: scalar `Carrier::Heat`
//! - `surface_gas_stream`: `Carrier::Stream` on `kitchen_gas_v1` (`janaf-298.15K-formation`)
//! - `surface_liquid_stream` (optional): `Carrier::Stream` on `kitchen_liquid_v1`
//!   (`janaf-298.15K-formation`; required when yeast glucose fermentation is enabled
//!   so `solute_sugar -> 2 C2H5OH + 2 CO2` closes [`ElementalMatrix`] stoichiometry)
//! - `volumetric_heat` (optional): `PortSpec::heat_field` of width `N` receiving
//!   cell-integrated heat loads `Q_i = q'''_i * V_i` [W] and returning cell
//!   step-average temperatures `T_i` [K]
//! - `probes`: 12-wide `SignalOut` diagnostic vector

use crate::PorousError;
use crate::kinetics::{
    KINETICS_FIELD_COUNT, KineticsState, MOLAR_MASS_CO2_KG_MOL, MOLAR_MASS_ETOH_KG_MOL,
    MOLAR_MASS_GLUCOSE_KG_MOL,
};
use crate::solver1d::{
    BoundaryCondition1d, CO2_GAS_FORMATION_ENTHALPY_298K_J_KG, DirectBoundaryStreamIn,
    ETOH_LIQUID_FORMATION_ENTHALPY_298K_J_KG, ETOH_VAPOR_FORMATION_ENTHALPY_298K_J_KG,
    FaceFluxMode, Geometry1d, OIL_FORMATION_ENTHALPY_298K_J_KG, PorousCellState,
    PorousMaterialSpec, PorousScratch1d, PorousSolver1d, PorousState1d, StepConfig1d,
};
use core::num::NonZeroUsize;
use std::sync::Mutex;
use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_ports::StableId;
use fs_ports::component::{
    Class, Component, ElementalMatrix, MolarMass, PortLayout, PortRole, PortSpec, PortTangent,
    Proposal, Receipt, STREAM_CARRIED, STREAM_ENTHALPY_RATE, STREAM_MASS_RATE, STREAM_PRESSURE,
    STREAM_SPECIFIC_ENTHALPY, SpeciesId, StreamQuantity, kitchen_gas_v1, kitchen_liquid_v1,
};
use fs_qty::chemistry::ElementId;
use fs_thermochem::caloric::proximate::JANAF_REFERENCE_TEMPERATURE_K;

/// Fixed width of the `probes` `SignalOut` port on [`PorousBody1d`].
pub const PROBE_COUNT: usize = 12;

/// Number of non-core gas species tracked in `aux_gas_kg`:
/// `[O2, N2, CH4, C3H8, CO, grease_vapor]`.
const AUX_GAS_COUNT: usize = 6;
/// Number of non-core liquid species tracked in `aux_liq_kg`:
/// `[ffa, glycerol, solute_salt, solute_fond]`.
const AUX_LIQ_COUNT: usize = 4;
/// Codec magic/version tag for `PorousBodyState` durable snapshots.
const STATE_CODEC_TAG: u64 = 0x4653_504F_524F_0001;
/// Number of `u64` words encoded per cell (`13` state scalars + `KINETICS_FIELD_COUNT`).
const WORDS_PER_CELL: usize = 13 + KINETICS_FIELD_COUNT;

/// Configuration for building a [`PorousBody1d`] `fs-ports::Component`.
#[derive(Debug, Clone, PartialEq)]
pub struct PorousBody1dConfig {
    /// 1D symmetric geometry (`Slab`, `Cylinder`, or `Sphere`).
    pub geometry: Geometry1d,
    /// Number of finite-volume cells (`N in [2, 512]`).
    pub n_cells: usize,
    /// Thermophysical, sorption, capillary, ALE, and kinetics specification.
    pub material: PorousMaterialSpec,
    /// Implicit thermal time-stepping configuration.
    pub step_config: StepConfig1d,
    /// Expose `surface_heat_inner` (allowed only for `Geometry1d::Slab`).
    pub include_inner_heat_port: bool,
    /// Expose `surface_liquid_stream` (`kitchen_liquid_v1`). Required whenever
    /// yeast fermentation is enabled so `solute_sugar` closes `ElementalMatrix`.
    pub include_liquid_stream: bool,
    /// Expose `volumetric_heat` (`PortSpec::heat_field`, width `N`, cell-integrated Watts).
    pub include_volumetric_heat: bool,
}

/// Complete accepted/candidate state owned by `fs-system` for [`PorousBody1d`].
#[derive(Debug, Clone, PartialEq)]
pub struct PorousBodyState {
    /// Underlying 1D ALE finite-volume state across all `N` cells.
    pub inner: PorousState1d,
    /// Exact per-species inventory of non-core gas species `[O2, N2, CH4, C3H8, CO, grease_vapor]`
    /// whose sum equals `sum_i inner.cells[i].m_a` identically.
    pub aux_gas_kg: [f64; AUX_GAS_COUNT],
    /// Exact per-species inventory of non-core liquid species `[ffa, glycerol, solute_salt, solute_fond]`.
    pub aux_liq_kg: [f64; AUX_LIQ_COUNT],
    /// Initial total mass including auxiliary liquid inventories [kg].
    pub initial_total_mass_kg: f64,
    /// Cumulative glucose mass consumed by internal yeast fermentation [kg]
    /// (enables exact step `carried_production` even under simultaneous stream flows).
    pub cumulative_ferm_sugar_consumed_kg: f64,
}

impl PorousBodyState {
    /// Total stored mass [kg] across cells and auxiliary non-air liquid inventories.
    #[must_use]
    pub fn total_mass_kg(&self) -> f64 {
        let aux_liq_sum: f64 = self.aux_liq_kg.iter().sum();
        self.inner.total_mass_kg() + aux_liq_sum
    }

    /// Validate state finiteness, non-negativity, and cell count.
    pub fn validate(&self, expected_cells: usize) -> Result<(), PorousError> {
        if self.inner.cells.len() != expected_cells {
            return Err(PorousError::InvalidConfig {
                parameter: "state.inner.cells",
                reason: "cell count mismatch with PorousBody1d",
            });
        }
        if !(self.inner.time_s.is_finite()
            && self.inner.initial_mass_kg.is_finite()
            && self.inner.initial_volume_m3.is_finite()
            && self.initial_total_mass_kg.is_finite()
            && self.initial_total_mass_kg > 0.0
            && self.cumulative_ferm_sugar_consumed_kg.is_finite()
            && self.cumulative_ferm_sugar_consumed_kg >= 0.0)
        {
            return Err(PorousError::InvalidConfig {
                parameter: "state.header",
                reason: "state header fields must be finite and valid",
            });
        }
        for cell in &self.inner.cells {
            cell.validate()?;
        }
        for &m in self.aux_gas_kg.iter().chain(&self.aux_liq_kg) {
            if !m.is_finite() || m < 0.0 {
                return Err(PorousError::InvalidScalar {
                    quantity: "aux_species_kg",
                    value: m,
                    reason: "auxiliary species inventory must be finite and nonnegative",
                });
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
struct PortIndices {
    inner_heat: Option<usize>,
    outer_heat: usize,
    gas_stream: usize,
    liquid_stream: Option<usize>,
    volumetric_heat: Option<usize>,
    probes: usize,
}

/// 1D `[S]` ALE deformable multiphase porous food/material body implementing
/// [`fs_ports::component::Component`].
#[derive(Debug)]
pub struct PorousBody1d {
    solver: PorousSolver1d,
    ports: Vec<PortSpec>,
    layout: PortLayout,
    indices: PortIndices,
    reaction_elemental: Option<ElementalMatrix>,
    reaction_molar_masses: Vec<(SpeciesId, MolarMass)>,
    scratch: Mutex<Option<PorousScratch1d>>,
}

impl Clone for PorousBody1d {
    fn clone(&self) -> Self {
        Self {
            solver: self.solver.clone(),
            ports: self.ports.clone(),
            layout: self.layout.clone(),
            indices: self.indices,
            reaction_elemental: self.reaction_elemental.clone(),
            reaction_molar_masses: self.reaction_molar_masses.clone(),
            scratch: Mutex::new(None),
        }
    }
}

impl PorousBody1d {
    /// Construct and validate a [`PorousBody1d`] `Component`.
    pub fn new(config: PorousBody1dConfig) -> Result<Self, PorousError> {
        if config.include_inner_heat_port && !matches!(config.geometry, Geometry1d::Slab { .. }) {
            return Err(PorousError::InvalidConfig {
                parameter: "include_inner_heat_port",
                reason: "inner heat port is only valid for Geometry1d::Slab",
            });
        }
        if config.material.kinetics.fermentation.yeast_enabled && !config.include_liquid_stream {
            return Err(PorousError::InvalidConfig {
                parameter: "include_liquid_stream",
                reason: "yeast fermentation requires surface_liquid_stream (kitchen_liquid_v1) \
                         so solute_sugar closes ElementalMatrix stoichiometry",
            });
        }
        let (ports, indices) = build_ports(&config)?;
        let solver = PorousSolver1d::new(
            config.geometry,
            config.n_cells,
            config.material,
            config.step_config,
        )?;
        let layout = PortLayout::new(&ports)?;
        let (reaction_elemental, reaction_molar_masses) =
            if solver.material().kinetics.fermentation.yeast_enabled {
                let (elem, mm) = build_fermentation_reaction_basis()?;
                (Some(elem), mm)
            } else {
                (None, Vec::new())
            };
        Ok(Self {
            solver,
            ports,
            layout,
            indices,
            reaction_elemental,
            reaction_molar_masses,
            scratch: Mutex::new(None),
        })
    }

    /// Borrow the underlying 1D ALE porous solver.
    #[must_use]
    pub const fn solver(&self) -> &PorousSolver1d {
        &self.solver
    }

    /// Borrow the validated [`PortLayout`].
    #[must_use]
    pub const fn layout(&self) -> &PortLayout {
        &self.layout
    }

    /// Construct a uniform initial [`PorousBodyState`] with consistent air-species
    /// split (`23.3% O2`, `76.7% N2`).
    pub fn initial_uniform_state(
        &self,
        initial_temp_k: f64,
        initial_oil_saturation: f64,
    ) -> Result<PorousBodyState, PorousError> {
        let inner = self
            .solver
            .initial_uniform_state(initial_temp_k, initial_oil_saturation)?;
        let total_air: f64 = inner.cells.iter().map(|c| c.m_a).sum();
        let initial_total_mass_kg = inner.initial_mass_kg;
        Ok(PorousBodyState {
            inner,
            aux_gas_kg: [0.233 * total_air, 0.767 * total_air, 0.0, 0.0, 0.0, 0.0],
            aux_liq_kg: [0.0; AUX_LIQ_COUNT],
            initial_total_mass_kg,
            cumulative_ferm_sugar_consumed_kg: 0.0,
        })
    }

    /// Construct a spatially varying initial [`PorousBodyState`] from per-cell
    /// temperatures [K] and dry-basis moisture contents `X_w = m_w / m_s`.
    pub fn initial_profile_state(
        &self,
        temps_k: &[f64],
        dry_basis_water: &[f64],
        oil_mass_per_solid: Option<&[f64]>,
    ) -> Result<PorousBodyState, PorousError> {
        let inner =
            self.solver
                .initial_profile_state(temps_k, dry_basis_water, oil_mass_per_solid)?;
        let total_air: f64 = inner.cells.iter().map(|c| c.m_a).sum();
        let initial_total_mass_kg = inner.initial_mass_kg;
        Ok(PorousBodyState {
            inner,
            aux_gas_kg: [0.233 * total_air, 0.767 * total_air, 0.0, 0.0, 0.0, 0.0],
            aux_liq_kg: [0.0; AUX_LIQ_COUNT],
            initial_total_mass_kg,
            cumulative_ferm_sugar_consumed_kg: 0.0,
        })
    }

    /// Look up the index of `surface_heat_inner`, if configured.
    #[must_use]
    pub const fn inner_heat_port_index(&self) -> Option<usize> {
        self.indices.inner_heat
    }

    /// Index of `surface_heat_outer`.
    #[must_use]
    pub const fn outer_heat_port_index(&self) -> usize {
        self.indices.outer_heat
    }

    /// Index of `surface_gas_stream`.
    #[must_use]
    pub const fn gas_stream_port_index(&self) -> usize {
        self.indices.gas_stream
    }

    /// Index of `surface_liquid_stream`, if configured.
    #[must_use]
    pub const fn liquid_stream_port_index(&self) -> Option<usize> {
        self.indices.liquid_stream
    }

    /// Index of `volumetric_heat`, if configured.
    #[must_use]
    pub const fn volumetric_heat_port_index(&self) -> Option<usize> {
        self.indices.volumetric_heat
    }

    /// Index of `probes`.
    #[must_use]
    pub const fn probes_port_index(&self) -> usize {
        self.indices.probes
    }

    /// Whether this body supports the exact analytical thermal `PortTangent`
    /// (`jvp`/`vjp`) for rigid inert constant-thermal-override conduction.
    #[must_use]
    pub fn supports_exact_thermal_tangent(&self) -> bool {
        self.solver.supports_exact_thermal_tangent() && self.indices.liquid_stream.is_none()
    }

    fn write_port_outputs(
        &self,
        old: &PorousBodyState,
        new: &PorousBodyState,
        inner_surface_temp_k: f64,
        outer_surface_temp_k: f64,
        outputs: &mut [f64],
    ) -> Result<(), PorousError> {
        outputs.fill(0.0);
        if let Some(p_in) = self.indices.inner_heat {
            outputs[self.layout.output_range(p_in)][0] = inner_surface_temp_k;
        }
        outputs[self.layout.output_range(self.indices.outer_heat)][0] = outer_surface_temp_k;

        let n = new.inner.cells.len();
        let outer = &new.inner.cells[n - 1];
        let rho_s = self.solver.material().solid_density_kg_m3;
        let (p_g, _, _, _) = outer.gas_pressures_pa(rho_s);

        // Gas stream output: [P_g, h_g, y_H2O, y_C2H5OH, y_CO2, y_O2, y_N2, y_CH4, y_C3H8, y_CO, y_grease]
        let gas_out = &mut outputs[self.layout.output_range(self.indices.gas_stream)];
        let m_gas_tot = (outer.m_v + outer.m_etoh_v + outer.m_co2 + outer.m_a).max(1.0e-18);
        let aux_air_sum = new.aux_gas_kg.iter().sum::<f64>().max(1.0e-18);
        let y_v = outer.m_v / m_gas_tot;
        let y_etoh = outer.m_etoh_v / m_gas_tot;
        let y_co2 = outer.m_co2 / m_gas_tot;
        let y_a = outer.m_a / m_gas_tot;
        let dt_ref = outer.temperature_k - JANAF_REFERENCE_TEMPERATURE_K;
        let h_g = y_v * self.solver.vapor_enthalpy_janaf_j_kg(outer.temperature_k)
            + y_etoh * (ETOH_VAPOR_FORMATION_ENTHALPY_298K_J_KG + 1_420.0 * dt_ref)
            + y_co2 * (CO2_GAS_FORMATION_ENTHALPY_298K_J_KG + 846.0 * dt_ref)
            + y_a * (1_006.0 * dt_ref);
        gas_out[STREAM_PRESSURE] = p_g;
        gas_out[STREAM_SPECIFIC_ENTHALPY] = h_g;
        gas_out[STREAM_CARRIED] = y_v;
        gas_out[STREAM_CARRIED + 1] = y_etoh;
        gas_out[STREAM_CARRIED + 2] = y_co2;
        for k in 0..AUX_GAS_COUNT {
            gas_out[STREAM_CARRIED + 3 + k] = y_a * (new.aux_gas_kg[k] / aux_air_sum);
        }

        // Optional liquid stream output:
        // [P_liq, h_liq, y_H2O, y_C2H5OH, y_triglyceride, y_ffa, y_glycerol, y_salt, y_sugar, y_fond]
        if let Some(p_liq) = self.indices.liquid_stream {
            let liq_out = &mut outputs[self.layout.output_range(p_liq)];
            let (s_w, s_ice, s_o, s_g) = outer.saturations(rho_s);
            let (_, p_c, _, _) = self
                .solver
                .material()
                .capillary
                .evaluate_four_phase(s_w, s_ice, s_o, s_g);
            let m_liq_tot = (outer.m_w + outer.m_etoh_l + outer.m_o + outer.m_sugar).max(1.0e-18);
            let y_w = outer.m_w / m_liq_tot;
            let y_e = outer.m_etoh_l / m_liq_tot;
            let y_o = outer.m_o / m_liq_tot;
            let y_sug = outer.m_sugar / m_liq_tot;
            let h_liq = y_w * self.solver.water_enthalpy_janaf_j_kg(outer.temperature_k)
                + y_e * (ETOH_LIQUID_FORMATION_ENTHALPY_298K_J_KG + 2_440.0 * dt_ref)
                + y_o * (OIL_FORMATION_ENTHALPY_298K_J_KG + 2_050.0 * dt_ref)
                + y_sug
                    * (self.solver.material().sugar_formation_enthalpy_298k_j_kg()
                        + 1_244.0 * dt_ref);
            liq_out[STREAM_PRESSURE] = (p_g - p_c).max(1.0);
            liq_out[STREAM_SPECIFIC_ENTHALPY] = h_liq;
            liq_out[STREAM_CARRIED] = y_w;
            liq_out[STREAM_CARRIED + 1] = y_e;
            liq_out[STREAM_CARRIED + 2] = y_o;
            liq_out[STREAM_CARRIED + 3] = 0.0;
            liq_out[STREAM_CARRIED + 4] = 0.0;
            liq_out[STREAM_CARRIED + 5] = 0.0;
            liq_out[STREAM_CARRIED + 6] = y_sug;
            liq_out[STREAM_CARRIED + 7] = 0.0;
        }

        // Optional volumetric_heat field output: step-average cell temperatures [K].
        if let Some(p_vol) = self.indices.volumetric_heat {
            let vol_out = &mut outputs[self.layout.output_range(p_vol)];
            for (i, slot) in vol_out.iter_mut().enumerate().take(n) {
                *slot = 0.5 * (old.inner.cells[i].temperature_k + new.inner.cells[i].temperature_k);
            }
        }

        // 12-wide probes SignalOut.
        let p_pasteur = new.inner.coldest_pasteurization_s();
        let log10_red = self
            .solver
            .material()
            .kinetics
            .safety
            .log10_reduction(p_pasteur);
        let crisp_margin = self.solver.outer_crust_crispness_margin_k(&new.inner)?;
        let mass_kg = new.total_mass_kg();
        let yield_ppm = 1_000_000.0 * mass_kg / new.initial_total_mass_kg.max(1.0e-15);
        let probes = &mut outputs[self.layout.output_range(self.indices.probes)];
        probes[0] = new.inner.cells[0].temperature_k;
        probes[1] = outer_surface_temp_k;
        probes[2] = self.solver.cell_water_activity(outer);
        probes[3] = self.solver.crust_thickness_mm(&new.inner);
        probes[4] = mass_kg;
        probes[5] = yield_ppm;
        probes[6] = p_pasteur;
        probes[7] = log10_red;
        probes[8] = outer
            .kinetics
            .maillard_delta_e(&self.solver.material().kinetics.maillard);
        probes[9] = new.inner.volume_ratio();
        probes[10] = crisp_margin;
        probes[11] = new.inner.max_fda_danger_zone_s();
        Ok(())
    }
}

impl Component for PorousBody1d {
    type State = PorousBodyState;
    type Error = PorousError;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        state.validate(self.solver.n_cells())?;
        Ok(state.inner.total_enthalpy_j())
    }

    fn stored_mass_kg(&self, state: &Self::State) -> Result<Option<f64>, Self::Error> {
        state.validate(self.solver.n_cells())?;
        Ok(Some(state.total_mass_kg()))
    }

    fn stored_carried_quantity(
        &self,
        state: &Self::State,
        carried: usize,
    ) -> Result<Option<f64>, Self::Error> {
        state.validate(self.solver.n_cells())?;
        let Some(StreamQuantity::SpeciesMass(species)) =
            self.layout.carried_quantities().get(carried)
        else {
            return Ok(None);
        };
        let amount = match species.as_str() {
            "H2O" => state.inner.total_h2o_kg(),
            "C2H5OH" => state.inner.total_etoh_kg(),
            "CO2" => state.inner.total_co2_kg(),
            "O2" => state.aux_gas_kg[0],
            "N2" => state.aux_gas_kg[1],
            "CH4" => state.aux_gas_kg[2],
            "C3H8" => state.aux_gas_kg[3],
            "CO" => state.aux_gas_kg[4],
            "grease_vapor" => state.aux_gas_kg[5],
            "triglyceride" => state.inner.total_oil_kg(),
            "ffa" => state.aux_liq_kg[0],
            "glycerol" => state.aux_liq_kg[1],
            "solute_salt" => state.aux_liq_kg[2],
            "solute_sugar" => state.inner.total_sugar_kg(),
            "solute_fond" => state.aux_liq_kg[3],
            _ => return Ok(None),
        };
        Ok(Some(amount))
    }

    fn carried_production(
        &self,
        old: &Self::State,
        new: &Self::State,
        dt_s: f64,
        carried: usize,
    ) -> Result<Option<f64>, Self::Error> {
        if !self.solver.material().kinetics.fermentation.yeast_enabled {
            return Ok(None);
        }
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(PorousError::InvalidScalar {
                quantity: "dt_s",
                value: dt_s,
                reason: "must be finite and strictly positive",
            });
        }
        let dm_sugar = (new.cumulative_ferm_sugar_consumed_kg
            - old.cumulative_ferm_sugar_consumed_kg)
            .max(0.0);
        if dm_sugar == 0.0 {
            return Ok(Some(0.0));
        }
        let Some(StreamQuantity::SpeciesMass(species)) =
            self.layout.carried_quantities().get(carried)
        else {
            return Ok(Some(0.0));
        };
        let rate = match species.as_str() {
            "solute_sugar" => -dm_sugar / dt_s,
            "C2H5OH" => {
                (dm_sugar * 2.0 * MOLAR_MASS_ETOH_KG_MOL / MOLAR_MASS_GLUCOSE_KG_MOL) / dt_s
            }
            "CO2" => (dm_sugar * 2.0 * MOLAR_MASS_CO2_KG_MOL / MOLAR_MASS_GLUCOSE_KG_MOL) / dt_s,
            _ => 0.0,
        };
        Ok(Some(rate))
    }

    fn reaction_basis(&self) -> Option<(&ElementalMatrix, &[(SpeciesId, MolarMass)])> {
        self.reaction_elemental
            .as_ref()
            .map(|elem| (elem, self.reaction_molar_masses.as_slice()))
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
        cx.checkpoint()?;
        old.validate(self.solver.n_cells())?;
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(PorousError::InvalidScalar {
                quantity: "dt_s",
                value: dt_s,
                reason: "step must be finite and strictly positive",
            });
        }
        if inputs.len() != self.layout.input_len() || outputs.len() != self.layout.output_len() {
            return Err(PorousError::InvalidConfig {
                parameter: "port_vectors",
                reason: "inputs or outputs length does not match PortLayout",
            });
        }
        if !inputs.iter().all(|v| v.is_finite()) {
            return Err(PorousError::InvalidConfig {
                parameter: "inputs",
                reason: "all port input coefficients must be finite",
            });
        }

        let q_inner = self
            .indices
            .inner_heat
            .map_or(0.0, |p| inputs[self.layout.input_range(p)][0]);
        let q_outer = inputs[self.layout.input_range(self.indices.outer_heat)][0];
        let gas_in = &inputs[self.layout.input_range(self.indices.gas_stream)];
        let (mut streams, next_aux_gas) = parse_gas_stream_in(gas_in, old.aux_gas_kg, dt_s)?;
        let next_aux_liq = if let Some(p_liq) = self.indices.liquid_stream {
            let liq_in = &inputs[self.layout.input_range(p_liq)];
            parse_liquid_stream_in(liq_in, old.aux_liq_kg, dt_s, &mut streams)?
        } else {
            old.aux_liq_kg
        };
        let q_vol = self
            .indices
            .volumetric_heat
            .map(|p| &inputs[self.layout.input_range(p)]);

        let bc = BoundaryCondition1d {
            inner: if self.indices.inner_heat.is_some() {
                FaceFluxMode::PrescribedHeat { q_in_w: q_inner }
            } else {
                FaceFluxMode::Insulated
            },
            outer: FaceFluxMode::PrescribedHeat { q_in_w: q_outer },
        };

        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
            .unwrap_or_default();
        let step_res = self.solver.advance_step_with_streams_into(
            &old.inner,
            dt_s,
            bc,
            streams,
            q_vol,
            &mut new.inner,
            &mut scratch,
            false,
            cx,
        );
        if step_res.is_ok()
            && self.supports_exact_thermal_tangent()
            && is_zero_gas_mass_flow(gas_in)
        {
            self.solver.record_thermal_tangent_cache(
                &old.inner.cells,
                old.aux_gas_kg,
                dt_s,
                inputs,
                q_inner,
                q_outer,
                &new.inner.cells,
                &mut scratch,
            );
        }
        *self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(scratch);
        let receipt = step_res?;

        new.aux_gas_kg = next_aux_gas;
        new.aux_liq_kg = next_aux_liq;
        new.initial_total_mass_kg = old.initial_total_mass_kg;
        new.cumulative_ferm_sugar_consumed_kg =
            old.cumulative_ferm_sugar_consumed_kg + receipt.total_sugar_consumed_kg;

        self.write_port_outputs(
            old,
            new,
            receipt.inner_surface_temp_k,
            receipt.outer_surface_temp_k,
            outputs,
        )?;

        let e_old = old.inner.total_enthalpy_j();
        let e_new = new.inner.total_enthalpy_j();
        let port_e_in = receipt.inner_heat_in_j
            + receipt.outer_heat_in_j
            + receipt.boundary_stream_enthalpy_in_j
            + receipt.volumetric_heat_in_j;
        let energy_tol = 256.0 * f64::EPSILON * (e_old.abs() + e_new.abs() + port_e_in.abs() + 1.0);
        let step_receipt = Receipt {
            stored_change_j: e_new - e_old,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: 0.0,
            energy_tolerance_j: energy_tol,
            residual: 0.0,
            tolerance: 0.0,
        };
        Ok(Proposal::Step(step_receipt))
    }

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-porous::PorousBody1d",
        state_family: "multiphase-ale-v1",
        schema_grammar: "time_s, initial_mass_kg, initial_volume_m3, initial_total_mass_kg, cumulative_ferm_sugar_consumed_kg, aux_gas_kg[6], aux_liq_kg[4], cell_count, and per-cell (volume_m3, m_s, m_sugar, m_w, m_ice, m_v, m_a, m_o, m_co2, m_etoh_l, m_etoh_v, total_enthalpy_j, temperature_k, kinetics[16]) in coherent SI on janaf-298.15K-formation",
        codec_grammar: "little-endian u64 words: codec tag, cell_count, 15 header f64 bits, then per-cell 29 f64 bits in declaration order",
        codec_version: 1,
    });

    fn encode_state(&self, state: &Self::State, words: &mut Vec<u64>) -> bool {
        if state.validate(self.solver.n_cells()).is_err() {
            return false;
        }
        words.push(STATE_CODEC_TAG);
        words.push(state.inner.cells.len() as u64);
        words.push(state.inner.time_s.to_bits());
        words.push(state.inner.initial_mass_kg.to_bits());
        words.push(state.inner.initial_volume_m3.to_bits());
        words.push(state.initial_total_mass_kg.to_bits());
        words.push(state.cumulative_ferm_sugar_consumed_kg.to_bits());
        for &m in &state.aux_gas_kg {
            words.push(m.to_bits());
        }
        for &m in &state.aux_liq_kg {
            words.push(m.to_bits());
        }
        for c in &state.inner.cells {
            let scalars = [
                c.volume_m3,
                c.m_s,
                c.m_sugar,
                c.m_w,
                c.m_ice,
                c.m_v,
                c.m_a,
                c.m_o,
                c.m_co2,
                c.m_etoh_l,
                c.m_etoh_v,
                c.total_enthalpy_j,
                c.temperature_k,
            ];
            words.extend(scalars.iter().map(|v| v.to_bits()));
            c.kinetics.encode_words(words);
        }
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Self::State> {
        let header_len = 2 + 5 + AUX_GAS_COUNT + AUX_LIQ_COUNT;
        let expected_cells = self.solver.n_cells();
        if words.len() != header_len + expected_cells * WORDS_PER_CELL {
            return None;
        }
        if words[0] != STATE_CODEC_TAG || words[1] != expected_cells as u64 {
            return None;
        }
        let time_s = f64::from_bits(words[2]);
        let initial_mass_kg = f64::from_bits(words[3]);
        let initial_volume_m3 = f64::from_bits(words[4]);
        let initial_total_mass_kg = f64::from_bits(words[5]);
        let cumulative_ferm_sugar_consumed_kg = f64::from_bits(words[6]);
        let mut aux_gas_kg = [0.0; AUX_GAS_COUNT];
        for (k, slot) in aux_gas_kg.iter_mut().enumerate() {
            *slot = f64::from_bits(words[7 + k]);
        }
        let mut aux_liq_kg = [0.0; AUX_LIQ_COUNT];
        for (k, slot) in aux_liq_kg.iter_mut().enumerate() {
            *slot = f64::from_bits(words[7 + AUX_GAS_COUNT + k]);
        }
        let mut cells = Vec::with_capacity(expected_cells);
        for i in 0..expected_cells {
            let base = header_len + i * WORDS_PER_CELL;
            let kinetics = KineticsState::decode_words(&words[base + 13..base + WORDS_PER_CELL])?;
            cells.push(PorousCellState {
                volume_m3: f64::from_bits(words[base]),
                m_s: f64::from_bits(words[base + 1]),
                m_sugar: f64::from_bits(words[base + 2]),
                m_w: f64::from_bits(words[base + 3]),
                m_ice: f64::from_bits(words[base + 4]),
                m_v: f64::from_bits(words[base + 5]),
                m_a: f64::from_bits(words[base + 6]),
                m_o: f64::from_bits(words[base + 7]),
                m_co2: f64::from_bits(words[base + 8]),
                m_etoh_l: f64::from_bits(words[base + 9]),
                m_etoh_v: f64::from_bits(words[base + 10]),
                total_enthalpy_j: f64::from_bits(words[base + 11]),
                temperature_k: f64::from_bits(words[base + 12]),
                kinetics,
            });
        }
        let state = PorousBodyState {
            inner: PorousState1d {
                time_s,
                initial_mass_kg,
                initial_volume_m3,
                cells,
            },
            aux_gas_kg,
            aux_liq_kg,
            initial_total_mass_kg,
            cumulative_ferm_sugar_consumed_kg,
        };
        state.validate(expected_cells).ok().map(|()| state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        self.solver.geometry().append_identity_words(words);
        words.push(self.solver.n_cells() as u64);
        words.push(u64::from(self.indices.inner_heat.is_some()));
        words.push(u64::from(self.indices.liquid_stream.is_some()));
        words.push(u64::from(self.indices.volumetric_heat.is_some()));
        let mat = self.solver.material();
        let p = &mat.proximate;
        let scalars = [
            p.water(),
            p.protein(),
            p.fat(),
            p.carbohydrate(),
            p.fiber(),
            p.ash(),
            p.initial_freezing_point_k(),
            mat.solid_density_kg_m3,
            mat.initial_gas_volume_fraction,
            mat.initial_sugar_fraction_of_solids,
            mat.ambient_pressure_pa,
            mat.crust_moisture_threshold,
            mat.capillary.intrinsic_permeability_m2,
            mat.capillary.liquid_permeability_factor,
            mat.capillary.irreducible_water_saturation,
            mat.capillary.van_genuchten_p0_pa,
            mat.capillary.van_genuchten_n,
            mat.capillary.evaporation_rate_coeff_per_s,
            mat.ale.dough_matrix_viscosity_pa_s,
            mat.ale.dough_setting_stiffness_gain,
            mat.kinetics.fermentation.delta_h_ferm_j_per_mol_co2,
            mat.kinetics.gordon_taylor.tg_solid_k,
            mat.kinetics.gordon_taylor.k_gt,
            self.solver.step_config().theta,
        ];
        words.extend(scalars.iter().map(|v| v.to_bits()));
        if let Some(crust) = mat.capillary.dried_crust {
            words.push(crust.thickness_m.to_bits());
            words.push(crust.vapor_share_of_air.to_bits());
        }
        if mat.gas_in_bubbles {
            words.push(1);
        }
        words.push(u64::from(mat.kinetics.fermentation.yeast_enabled));
        words.push(u64::from(mat.ale.shrinkage_enabled));
        words.push(u64::from(mat.ale.dough_expansion_enabled));
        words.push(u64::from(mat.ale.freezing_expansion_enabled));
        words.push(u64::from(mat.luikov.enabled));
        words.push(mat.luikov.moisture_diffusivity_m2_s.to_bits());
        words.push(mat.luikov.thermogradient_coeff_1_per_k.to_bits());
        words.push(mat.luikov.phase_change_criterion.to_bits());
        words.push(mat.luikov.latent_vaporization_j_kg.to_bits());
        match mat.constant_thermal_override {
            None => words.push(0),
            Some(ov) => {
                words.push(1);
                for v in [
                    ov.cp_liquid_j_kg_k,
                    ov.cp_ice_j_kg_k,
                    ov.cp_solid_j_kg_k,
                    ov.k_liquid_w_m_k,
                    ov.k_ice_w_m_k,
                    ov.latent_fusion_j_kg,
                    ov.t_freeze_k,
                    ov.mushy_delta_t_k,
                ] {
                    words.push(v.to_bits());
                }
            }
        }
    }
}

impl PorousBody1d {
    fn ensure_tangent_cache_ready(
        &self,
        old: &PorousBodyState,
        dt_s: f64,
        inputs: &[f64],
        scratch: &mut PorousScratch1d,
        cx: &Cx<'_>,
    ) -> Result<(), PorousError> {
        cx.checkpoint()?;
        if !self.supports_exact_thermal_tangent() {
            return Err(PorousError::InvalidConfig {
                parameter: "PortTangent",
                reason: "exact thermal tangent requires rigid inert constant-thermal-override body without liquid stream",
            });
        }
        old.validate(self.solver.n_cells())?;
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(PorousError::InvalidScalar {
                quantity: "dt_s",
                value: dt_s,
                reason: "step must be finite and strictly positive",
            });
        }
        if inputs.len() != self.layout.input_len() {
            return Err(PorousError::InvalidConfig {
                parameter: "inputs",
                reason: "inputs length does not match PortLayout",
            });
        }
        if !inputs.iter().all(|v| v.is_finite()) {
            return Err(PorousError::InvalidConfig {
                parameter: "inputs",
                reason: "all port input coefficients must be finite",
            });
        }
        let gas_in = &inputs[self.layout.input_range(self.indices.gas_stream)];
        if !is_zero_gas_mass_flow(gas_in) {
            return Err(PorousError::InvalidConfig {
                parameter: "surface_gas_stream",
                reason: "exact thermal tangent requires zero gas mass flow",
            });
        }

        if !scratch
            .tangent_cache
            .matches(&old.inner.cells, old.aux_gas_kg, dt_s, inputs)
        {
            let q_inner = self
                .indices
                .inner_heat
                .map_or(0.0, |p| inputs[self.layout.input_range(p)][0]);
            let q_outer = inputs[self.layout.input_range(self.indices.outer_heat)][0];
            let (streams, _) = parse_gas_stream_in(gas_in, old.aux_gas_kg, dt_s)?;
            let q_vol = self
                .indices
                .volumetric_heat
                .map(|p| &inputs[self.layout.input_range(p)]);
            let bc = BoundaryCondition1d {
                inner: if self.indices.inner_heat.is_some() {
                    FaceFluxMode::PrescribedHeat { q_in_w: q_inner }
                } else {
                    FaceFluxMode::Insulated
                },
                outer: FaceFluxMode::PrescribedHeat { q_in_w: q_outer },
            };
            let mut tmp = scratch.tangent_tmp_state.take().unwrap_or_else(|| {
                PorousState1d {
                    time_s: 0.0,
                    initial_mass_kg: old.inner.initial_mass_kg,
                    initial_volume_m3: old.inner.initial_volume_m3,
                    cells: Vec::with_capacity(self.solver.n_cells()),
                }
            });
            let step_res = self.solver.advance_step_with_streams_into(
                &old.inner,
                dt_s,
                bc,
                streams,
                q_vol,
                &mut tmp,
                scratch,
                false,
                cx,
            );
            if step_res.is_ok() {
                self.solver.record_thermal_tangent_cache(
                    &old.inner.cells,
                    old.aux_gas_kg,
                    dt_s,
                    inputs,
                    q_inner,
                    q_outer,
                    &tmp.cells,
                    scratch,
                );
            }
            scratch.tangent_tmp_state = Some(tmp);
            step_res?;
        }

        self.solver
            .prepare_thermal_tangent_jacobian(self.indices.inner_heat.is_some(), scratch)
    }
}

impl PortTangent for PorousBody1d {
    fn jvp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        if d_inputs.len() != self.layout.input_len() || d_outputs.len() != self.layout.output_len()
        {
            return Err(PorousError::InvalidConfig {
                parameter: "port_vectors",
                reason: "d_inputs or d_outputs length does not match PortLayout",
            });
        }
        if !d_inputs.iter().all(|v| v.is_finite()) {
            return Err(PorousError::InvalidConfig {
                parameter: "d_inputs",
                reason: "all tangent input directions must be finite",
            });
        }
        let d_gas = &d_inputs[self.layout.input_range(self.indices.gas_stream)];
        if !is_zero_gas_mass_flow(d_gas) {
            return Err(PorousError::InvalidConfig {
                parameter: "surface_gas_stream",
                reason: "exact thermal tangent requires zero gas mass flow perturbation",
            });
        }

        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
            .unwrap_or_default();
        let res = (|| -> Result<(), PorousError> {
            self.ensure_tangent_cache_ready(old, dt_s, inputs, &mut scratch, cx)?;
            let n = self.solver.n_cells();
            scratch.rhs.resize(n, 0.0);
            scratch.rhs.fill(0.0);

            let d_q_inner = self
                .indices
                .inner_heat
                .map_or(0.0, |p| d_inputs[self.layout.input_range(p)][0]);
            let d_q_outer = d_inputs[self.layout.input_range(self.indices.outer_heat)][0];
            let d_gas_hdot = d_gas[STREAM_ENTHALPY_RATE];
            if self.indices.inner_heat.is_some() {
                scratch.rhs[0] += dt_s * d_q_inner;
            }
            scratch.rhs[n - 1] += dt_s * (d_q_outer + d_gas_hdot);
            if let Some(p_vol) = self.indices.volumetric_heat {
                let d_q_vol = &d_inputs[self.layout.input_range(p_vol)];
                for i in 0..n {
                    scratch.rhs[i] += dt_s * d_q_vol[i];
                }
            }

            PorousSolver1d::solve_cached_thermal_jacobian(&mut scratch)?;
            let dt_vec = &scratch.tri_x;
            let cache = &scratch.tangent_cache;

            d_outputs.fill(0.0);
            if let Some(p_in) = self.indices.inner_heat {
                d_outputs[self.layout.output_range(p_in)][0] =
                    cache.c_in_t * dt_vec[0] + cache.c_in_q * d_q_inner;
            }
            let d_outer_surf = cache.c_out_t * dt_vec[n - 1] + cache.c_out_q * d_q_outer;
            d_outputs[self.layout.output_range(self.indices.outer_heat)][0] = d_outer_surf;

            let gas_out = &mut d_outputs[self.layout.output_range(self.indices.gas_stream)];
            gas_out[STREAM_PRESSURE] = cache.outer_dpg_dt * dt_vec[n - 1];
            gas_out[STREAM_SPECIFIC_ENTHALPY] = cache.outer_dhg_dt * dt_vec[n - 1];

            if let Some(p_vol) = self.indices.volumetric_heat {
                let vol_out = &mut d_outputs[self.layout.output_range(p_vol)];
                for i in 0..n {
                    vol_out[i] = 0.5 * dt_vec[i];
                }
            }

            let probes = &mut d_outputs[self.layout.output_range(self.indices.probes)];
            probes[0] = dt_vec[0];
            probes[1] = d_outer_surf;
            probes[2] = cache.outer_daw_dt * dt_vec[n - 1];
            probes[10] = cache.outer_dcrisp_dt * dt_vec[n - 1];
            Ok(())
        })();
        *self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(scratch);
        res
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
        if bar_outputs.len() != self.layout.output_len()
            || bar_inputs.len() != self.layout.input_len()
        {
            return Err(PorousError::InvalidConfig {
                parameter: "port_vectors",
                reason: "bar_outputs or bar_inputs length does not match PortLayout",
            });
        }
        if !bar_outputs.iter().all(|v| v.is_finite()) {
            return Err(PorousError::InvalidConfig {
                parameter: "bar_outputs",
                reason: "all adjoint output weights must be finite",
            });
        }

        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
            .unwrap_or_default();
        let res = (|| -> Result<(), PorousError> {
            self.ensure_tangent_cache_ready(old, dt_s, inputs, &mut scratch, cx)?;
            let n = self.solver.n_cells();
            scratch.rhs.resize(n, 0.0);
            scratch.rhs.fill(0.0);

            let (c_in_t, c_in_q, c_out_t, c_out_q, dpg_dt, dhg_dt, daw_dt, dcrisp_dt) = {
                let c = &scratch.tangent_cache;
                (
                    c.c_in_t,
                    c.c_in_q,
                    c.c_out_t,
                    c.c_out_q,
                    c.outer_dpg_dt,
                    c.outer_dhg_dt,
                    c.outer_daw_dt,
                    c.outer_dcrisp_dt,
                )
            };

            let bar_inner = self
                .indices
                .inner_heat
                .map_or(0.0, |p| bar_outputs[self.layout.output_range(p)][0]);
            let bar_probes = &bar_outputs[self.layout.output_range(self.indices.probes)];
            let bar_outer_surf =
                bar_outputs[self.layout.output_range(self.indices.outer_heat)][0] + bar_probes[1];
            let bar_gas = &bar_outputs[self.layout.output_range(self.indices.gas_stream)];

            scratch.rhs[0] += c_in_t * bar_inner + bar_probes[0];
            scratch.rhs[n - 1] += c_out_t * bar_outer_surf
                + dpg_dt * bar_gas[STREAM_PRESSURE]
                + dhg_dt * bar_gas[STREAM_SPECIFIC_ENTHALPY]
                + daw_dt * bar_probes[2]
                + dcrisp_dt * bar_probes[10];
            if let Some(p_vol) = self.indices.volumetric_heat {
                let bar_vol = &bar_outputs[self.layout.output_range(p_vol)];
                for i in 0..n {
                    scratch.rhs[i] += 0.5 * bar_vol[i];
                }
            }

            PorousSolver1d::solve_cached_thermal_jacobian_transpose(&mut scratch)?;
            let lambda = &scratch.tri_x;

            bar_inputs.fill(0.0);
            if let Some(p_in) = self.indices.inner_heat {
                bar_inputs[self.layout.input_range(p_in)][0] =
                    c_in_q * bar_inner + dt_s * lambda[0];
            }
            bar_inputs[self.layout.input_range(self.indices.outer_heat)][0] =
                c_out_q * bar_outer_surf + dt_s * lambda[n - 1];
            bar_inputs[self.layout.input_range(self.indices.gas_stream)][STREAM_ENTHALPY_RATE] =
                dt_s * lambda[n - 1];
            if let Some(p_vol) = self.indices.volumetric_heat {
                let bar_vol_in = &mut bar_inputs[self.layout.input_range(p_vol)];
                for i in 0..n {
                    bar_vol_in[i] = dt_s * lambda[i];
                }
            }
            Ok(())
        })();
        *self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(scratch);
        res
    }
}

fn is_zero_gas_mass_flow(gas_in: &[f64]) -> bool {
    gas_in[STREAM_MASS_RATE] == 0.0 && gas_in[STREAM_CARRIED..].iter().all(|&v| v == 0.0)
}

fn build_ports(config: &PorousBody1dConfig) -> Result<(Vec<PortSpec>, PortIndices), PorousError> {
    let mut ports = Vec::new();
    let inner_heat = if config.include_inner_heat_port {
        let idx = ports.len();
        let id = StableId::new("surface_heat_inner").map_err(|_| PorousError::InvalidConfig {
            parameter: "surface_heat_inner",
            reason: "failed to build stable id",
        })?;
        ports.push(PortSpec::heat(id, PortRole::FlowIn)?);
        Some(idx)
    } else {
        None
    };

    let outer_heat = ports.len();
    let outer_id = StableId::new("surface_heat_outer").map_err(|_| PorousError::InvalidConfig {
        parameter: "surface_heat_outer",
        reason: "failed to build stable id",
    })?;
    ports.push(PortSpec::heat(outer_id, PortRole::FlowIn)?);

    let gas_stream = ports.len();
    let gas_id = StableId::new("surface_gas_stream").map_err(|_| PorousError::InvalidConfig {
        parameter: "surface_gas_stream",
        reason: "failed to build stable id",
    })?;
    ports.push(PortSpec::identified_stream(
        gas_id,
        PortRole::FlowIn,
        kitchen_gas_v1()?,
    )?);

    let liquid_stream = if config.include_liquid_stream {
        let idx = ports.len();
        let liq_id =
            StableId::new("surface_liquid_stream").map_err(|_| PorousError::InvalidConfig {
                parameter: "surface_liquid_stream",
                reason: "failed to build stable id",
            })?;
        ports.push(PortSpec::identified_stream(
            liq_id,
            PortRole::FlowIn,
            kitchen_liquid_v1()?,
        )?);
        Some(idx)
    } else {
        None
    };

    let volumetric_heat = if config.include_volumetric_heat {
        let idx = ports.len();
        let vol_id = StableId::new("volumetric_heat").map_err(|_| PorousError::InvalidConfig {
            parameter: "volumetric_heat",
            reason: "failed to build stable id",
        })?;
        let width = NonZeroUsize::new(config.n_cells).ok_or(PorousError::InvalidConfig {
            parameter: "n_cells",
            reason: "volumetric_heat width must be nonzero",
        })?;
        ports.push(PortSpec::heat_field(vol_id, PortRole::FlowIn, width)?);
        Some(idx)
    } else {
        None
    };

    let probes = ports.len();
    let probes_id = StableId::new("probes").map_err(|_| PorousError::InvalidConfig {
        parameter: "probes",
        reason: "failed to build stable id",
    })?;
    let probe_width = NonZeroUsize::new(PROBE_COUNT).ok_or(PorousError::InvalidConfig {
        parameter: "probes",
        reason: "probe width must be nonzero",
    })?;
    ports.push(PortSpec::signal_out(probes_id, probe_width));

    Ok((
        ports,
        PortIndices {
            inner_heat,
            outer_heat,
            gas_stream,
            liquid_stream,
            volumetric_heat,
            probes,
        },
    ))
}

fn build_fermentation_reaction_basis()
-> Result<(ElementalMatrix, Vec<(SpeciesId, MolarMass)>), PorousError> {
    let el = |s: &str| {
        ElementId::new(s).map_err(|_| PorousError::InvalidConfig {
            parameter: "reaction_basis",
            reason: "invalid element symbol",
        })
    };
    let sp = |s: &str| {
        SpeciesId::new(s).map_err(|_| PorousError::InvalidConfig {
            parameter: "reaction_basis",
            reason: "invalid species identifier",
        })
    };
    // C6H12O6 (solute_sugar) -> 2 C2H5OH + 2 CO2
    let elemental = ElementalMatrix::new(
        vec![el("C")?, el("H")?, el("O")?],
        vec![sp("C2H5OH")?, sp("CO2")?, sp("solute_sugar")?],
        vec![
            vec![2, 1, 6],  // C
            vec![6, 0, 12], // H
            vec![1, 2, 6],  // O
        ],
    )
    .map_err(|_| PorousError::InvalidConfig {
        parameter: "reaction_basis",
        reason: "failed to construct fermentation ElementalMatrix",
    })?;
    let molar_masses = vec![
        (sp("C2H5OH")?, MolarMass::new(MOLAR_MASS_ETOH_KG_MOL)),
        (sp("CO2")?, MolarMass::new(MOLAR_MASS_CO2_KG_MOL)),
        (
            sp("solute_sugar")?,
            MolarMass::new(MOLAR_MASS_GLUCOSE_KG_MOL),
        ),
    ];
    Ok((elemental, molar_masses))
}

fn parse_gas_stream_in(
    gas_in: &[f64],
    old_aux_gas: [f64; AUX_GAS_COUNT],
    dt_s: f64,
) -> Result<(DirectBoundaryStreamIn, [f64; AUX_GAS_COUNT]), PorousError> {
    // kitchen_gas_v1 wire order: [H2O, C2H5OH, CO2, O2, N2, CH4, C3H8, CO, grease_vapor]
    let mdot_tot = gas_in[STREAM_MASS_RATE];
    let hdot_tot = gas_in[STREAM_ENTHALPY_RATE];
    let carried = &gas_in[STREAM_CARRIED..];
    let species_sum: f64 = carried.iter().sum();
    let abs_scale = mdot_tot.abs() + carried.iter().map(|v| v.abs()).sum::<f64>() + 1.0e-12;
    if (mdot_tot - species_sum).abs() > 1.0e-10 * abs_scale {
        return Err(PorousError::InconsistentStreamMassFlow {
            port: "surface_gas_stream",
            declared_total_kg_s: mdot_tot,
            species_sum_kg_s: species_sum,
        });
    }
    let mut next_aux = old_aux_gas;
    let mut dm_a_rate = 0.0;
    for k in 0..AUX_GAS_COUNT {
        let rate = carried[3 + k];
        let val = old_aux_gas[k] + dt_s * rate;
        if val < -1.0e-12 {
            return Err(PorousError::DepletedInventory {
                cell: 0,
                species: "aux_gas",
            });
        }
        next_aux[k] = val.max(0.0);
        dm_a_rate += rate;
    }
    let streams = DirectBoundaryStreamIn {
        gas_enthalpy_rate_w: hdot_tot,
        gas_dm_v_kg_s: carried[0],
        gas_dm_etoh_v_kg_s: carried[1],
        gas_dm_co2_kg_s: carried[2],
        gas_dm_a_kg_s: dm_a_rate,
        ..DirectBoundaryStreamIn::default()
    };
    Ok((streams, next_aux))
}

fn parse_liquid_stream_in(
    liq_in: &[f64],
    old_aux_liq: [f64; AUX_LIQ_COUNT],
    dt_s: f64,
    streams: &mut DirectBoundaryStreamIn,
) -> Result<[f64; AUX_LIQ_COUNT], PorousError> {
    // kitchen_liquid_v1 wire order: [H2O, C2H5OH, triglyceride, ffa, glycerol, solute_salt, solute_sugar, solute_fond]
    let mdot_tot = liq_in[STREAM_MASS_RATE];
    let hdot_tot = liq_in[STREAM_ENTHALPY_RATE];
    let carried = &liq_in[STREAM_CARRIED..];
    let species_sum: f64 = carried.iter().sum();
    let abs_scale = mdot_tot.abs() + carried.iter().map(|v| v.abs()).sum::<f64>() + 1.0e-12;
    if (mdot_tot - species_sum).abs() > 1.0e-10 * abs_scale {
        return Err(PorousError::InconsistentStreamMassFlow {
            port: "surface_liquid_stream",
            declared_total_kg_s: mdot_tot,
            species_sum_kg_s: species_sum,
        });
    }
    streams.liq_enthalpy_rate_w = hdot_tot;
    streams.liq_dm_w_kg_s = carried[0];
    streams.liq_dm_etoh_l_kg_s = carried[1];
    streams.liq_dm_o_kg_s = carried[2];
    streams.liq_dm_sugar_kg_s = carried[6];

    let aux_rates = [carried[3], carried[4], carried[5], carried[7]];
    let mut next_aux = old_aux_liq;
    for k in 0..AUX_LIQ_COUNT {
        let val = old_aux_liq[k] + dt_s * aux_rates[k];
        if val < -1.0e-12 {
            return Err(PorousError::DepletedInventory {
                cell: 0,
                species: "aux_liquid",
            });
        }
        next_aux[k] = val.max(0.0);
    }
    Ok(next_aux)
}

#[cfg(test)]
mod tangent_tests {
    use super::*;
    use crate::solver1d::ConstantThermalOverride;
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
    use fs_ports::component::PortTangent;

    fn with_cx(f: impl FnOnce(&Cx<'_>)) {
        let gate = CancelGate::new_clock_free();
        let pool = ArenaPool::new(ArenaConfig::default());
        pool.scope(|arena| {
            f(&Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 1101,
                    kernel_id: 1,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            ))
        });
    }

    fn stefan_test_body(include_vol: bool) -> PorousBody1d {
        let mut mat = PorousMaterialSpec::stefan_water_slab(273.15).expect("stefan preset");
        mat.constant_thermal_override = Some(ConstantThermalOverride {
            cp_liquid_j_kg_k: 4_182.0,
            cp_ice_j_kg_k: 2_108.0,
            cp_solid_j_kg_k: 4_182.0,
            k_liquid_w_m_k: 0.56,
            k_ice_w_m_k: 2.22,
            latent_fusion_j_kg: 333_550.0,
            t_freeze_k: 273.15,
            mushy_delta_t_k: 0.25,
        });
        PorousBody1d::new(PorousBody1dConfig {
            geometry: Geometry1d::Slab {
                thickness_m: 0.02,
                area_m2: 0.01,
            },
            n_cells: 16,
            material: mat,
            step_config: StepConfig1d {
                theta: 0.5,
                max_newton_iters: 64,
                thermal_rel_tol: 1.0e-14,
            },
            include_inner_heat_port: true,
            include_liquid_stream: false,
            include_volumetric_heat: include_vol,
        })
        .expect("build stefan body")
    }

    #[test]
    fn exact_thermal_tangent_matches_finite_diff_and_vjp_in_mushy_zone() {
        with_cx(|cx| {
        let body = stefan_test_body(true);
        assert!(body.supports_exact_thermal_tangent());
        // Start with cell 0 right inside the mushy zone and outer cell near freezing
        // so both df_ice/dT and dk/dT are large and non-trivial.
        let mut old = body.initial_uniform_state(273.10, 0.0).expect("init");
        old.inner.cells[0].temperature_k = 273.05;
        let n = old.inner.cells.len();
        old.inner.cells[n - 1].temperature_k = 273.20;
        for c in &mut old.inner.cells {
            let (mw, mice) = body.solver().split_water_ice(
                c.m_w + c.m_ice,
                c.total_dry_solid_kg(),
                c.temperature_k,
            );
            c.m_w = mw;
            c.m_ice = mice;
            c.total_enthalpy_j = body.solver().cell_enthalpy_j(c, c.temperature_k);
        }

        let n_in = body.layout().input_len();
        let n_out = body.layout().output_len();
        let mut inputs = vec![0.0; n_in];
        inputs[body.layout().input_range(body.inner_heat_port_index().unwrap())][0] = -120.0;
        inputs[body.layout().input_range(body.outer_heat_port_index())][0] = 35.0;
        inputs[body.layout().input_range(body.gas_stream_port_index())][STREAM_ENTHALPY_RATE] =
            12.0;
        let vol_idx = body.volumetric_heat_port_index().unwrap();
        for (i, slot) in inputs[body.layout().input_range(vol_idx)]
            .iter_mut()
            .enumerate()
        {
            *slot = if i % 2 == 0 { 1.5 } else { -0.7 };
        }

        let dt_s = 1.0;
        let mut d_in = vec![0.0; n_in];
        d_in[body.layout().input_range(body.inner_heat_port_index().unwrap())][0] = 0.73;
        d_in[body.layout().input_range(body.outer_heat_port_index())][0] = -0.41;
        d_in[body.layout().input_range(body.gas_stream_port_index())][STREAM_ENTHALPY_RATE] = 0.29;
        for (i, slot) in d_in[body.layout().input_range(vol_idx)]
            .iter_mut()
            .enumerate()
        {
            *slot = 0.1 * ((i as f64) - 7.5);
        }

        // Cold cache-miss JVP first.
        let mut jvp_cold = vec![0.0; n_out];
        body.jvp(&old, dt_s, &inputs, &d_in, &mut jvp_cold, cx)
            .expect("cold jvp");

        // Warm cache-hit JVP right after propose must match bit-for-bit.
        let mut cand = old.clone();
        let mut out_base = vec![0.0; n_out];
        body.propose(&old, dt_s, &inputs, &mut cand, &mut out_base, cx)
            .expect("propose");
        let mut jvp_warm = vec![0.0; n_out];
        body.jvp(&old, dt_s, &inputs, &d_in, &mut jvp_warm, cx)
            .expect("warm jvp");
        assert_eq!(jvp_cold, jvp_warm, "cold and warm jvp must be identical");

        // Central finite difference check against propose.
        // Account for float64 ULP quantization from large baselines (P_g ~ 1e5 Pa,
        // JANAF cell enthalpy ~ -1.46e5 J when gas_enthalpy_rate_w is perturbed).
        let eps = 1.0e-2;
        let plus: Vec<f64> = inputs
            .iter()
            .zip(&d_in)
            .map(|(x, d)| x + eps * d)
            .collect();
        let minus: Vec<f64> = inputs
            .iter()
            .zip(&d_in)
            .map(|(x, d)| x - eps * d)
            .collect();
        let mut out_p = vec![0.0; n_out];
        let mut out_m = vec![0.0; n_out];
        body.propose(&old, dt_s, &plus, &mut cand, &mut out_p, cx)
            .expect("propose +");
        body.propose(&old, dt_s, &minus, &mut cand, &mut out_m, cx)
            .expect("propose -");

        for k in 0..n_out {
            let fd = (out_p[k] - out_m[k]) / (2.0 * eps);
            let err = (fd - jvp_warm[k]).abs();
            let scale = fd.abs().max(jvp_warm[k].abs()).max(1.0e-9);
            let fd_cancellation_floor = 1.0e-12 * out_base[k].abs() / eps;
            assert!(
                err <= 1.0e-6 * scale + fd_cancellation_floor,
                "output {k}: fd={fd:.12e} jvp={:.12e} err={err:.3e}",
                jvp_warm[k]
            );
        }

        // Exact adjoint dot-product identity: <bar, J d> == <J^T bar, d>.
        let bar: Vec<f64> = (0..n_out)
            .map(|i| ((i as f64) * 0.37 - 1.1).sin())
            .collect();
        let mut vjp_out = vec![0.0; n_in];
        body.vjp(&old, dt_s, &inputs, &bar, &mut vjp_out, cx)
            .expect("vjp");
        let lhs: f64 = bar.iter().zip(&jvp_warm).map(|(a, b)| a * b).sum();
        let rhs: f64 = vjp_out.iter().zip(&d_in).map(|(a, b)| a * b).sum();
        let mag: f64 = bar.iter().zip(&jvp_warm).map(|(a, b)| (a * b).abs()).sum::<f64>()
            + vjp_out.iter().zip(&d_in).map(|(a, b)| (a * b).abs()).sum::<f64>();
        assert!(
            (lhs - rhs).abs() <= 64.0 * f64::EPSILON * mag + 1.0e-15,
            "vjp transpose mismatch: lhs={lhs:.16e} rhs={rhs:.16e} diff={:.3e}",
            (lhs - rhs).abs()
        );
        });
    }
}
