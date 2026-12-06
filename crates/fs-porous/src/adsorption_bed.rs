//! Packed-bed competitive Langmuir / Linear-Driving-Force (LDF) adsorption
//! column behind `fs-ports::Component` v1 (bead `frankensim-rc-1109-root-3gc12.9.7`).
//!
//! Replaces time-marching adsorption network process simulators inside
//! `fs-material` (`adsorption::competitive::network`, `aqueous_adsorption`) with
//! a zero-allocation L3 physics-owner `Component` carrying stream + heat ports,
//! exact total-mass and per-species conservation across void gas and solid
//! sorbent, exothermic/endothermic isosteric adsorption energy accounting
//! (`numerical_loss_j = 0.0`), implicit midpoint LDF kinetics, and analytical
//! IFT `PortTangent` (`jvp`/`vjp`).

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_math::det;
use fs_ports::StableId;
use fs_ports::component::{
    Class, Component, PortRole, PortSpec, PortTangent, Proposal, Receipt, STREAM_CARRIED,
    STREAM_ENTHALPY_RATE, STREAM_MASS_RATE, STREAM_PRESSURE, STREAM_SPECIFIC_ENTHALPY, StreamBasis,
};

use crate::PorousError;

/// Universal gas constant [J/(mol·K)] (2019 SI exact).
const R_UNIV: f64 = 8.314_462_618_153_24;

/// Maximum number of gas/adsorbate species supported inline (zero-alloc).
pub const MAX_ADSORPTION_SPECIES: usize = 6;

/// Codec/identity tag for [`AdsorptionBed`].
const ADSORPTION_BED_TAG: u64 = 0x4653_4144_5342_0001;

/// Thermodynamic and competitive Langmuir LDF specification for one species in [`AdsorptionBed`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdsorbateSpecies {
    /// Molar mass `M_k` [kg/mol].
    pub molar_mass_kg_mol: f64,
    /// Constant-volume gas/adsorbed specific heat `c_{v,k}` [J/(kg·K)].
    pub cv_j_kg_k: f64,
    /// Maximum Langmuir sorbent capacity `q_{max,k}` [kg_adsorbate / kg_sorbent] (`0.0` = non-adsorbing carrier).
    pub q_max_kg_per_kg: f64,
    /// Reference Langmuir affinity `b_{0,k}` at `reference_temperature_k` [1/Pa] (`>= 0.0`).
    pub affinity_ref_pa_inv: f64,
    /// Isosteric heat of adsorption `Delta H_{ads,k}` [J/kg] (`> 0` exothermic adsorption, `0.0` = inert).
    pub isosteric_heat_j_kg: f64,
    /// Linear-driving-force mass-transfer rate constant `k_{LDF,k}` [1/s] (`0.0` = non-adsorbing).
    pub ldf_rate_s_inv: f64,
}

/// Accepted Markov state of an [`AdsorptionBed`] (`Copy`, zero-alloc).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdsorptionBedState {
    /// Void-space gas mass for each species `0..species_count` [kg].
    pub gas_mass_kg: [f64; MAX_ADSORPTION_SPECIES],
    /// Adsorbed solid-phase mass for each species `0..species_count` [kg].
    pub adsorbed_mass_kg: [f64; MAX_ADSORPTION_SPECIES],
    /// Combined gas + sorbent + adsorbed internal energy [J]:
    /// `E = (C_solid + sum_k (m_{g,k} + m_{a,k}) * c_{v,k}) * (T - T_ref) - sum_k m_{a,k} * Delta H_{ads,k}`.
    pub total_energy_j: f64,
}

impl AdsorptionBedState {
    /// Total mass (void gas + adsorbed) [kg] across active species.
    #[must_use]
    pub fn total_mass_kg(&self, species_count: usize) -> f64 {
        (0..species_count)
            .map(|k| self.gas_mass_kg[k] + self.adsorbed_mass_kg[k])
            .sum()
    }
}

fn solve_small_ads(
    n: usize,
    a: &mut [[f64; MAX_ADSORPTION_SPECIES]; MAX_ADSORPTION_SPECIES],
    b: &mut [f64; MAX_ADSORPTION_SPECIES],
) -> Option<[f64; MAX_ADSORPTION_SPECIES]> {
    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_abs = a[col][col].abs();
        for (r, row) in a.iter().enumerate().take(n).skip(col + 1) {
            let cand = row[col].abs();
            if cand > pivot_abs {
                pivot_abs = cand;
                pivot_row = r;
            }
        }
        if !(pivot_abs.is_finite() && pivot_abs > 1.0e-30) {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let diag = a[col][col];
        for r in (col + 1)..n {
            let factor = a[r][col] / diag;
            a[r][col] = 0.0;
            for c in (col + 1)..n {
                a[r][c] -= factor * a[col][c];
            }
            b[r] -= factor * b[col];
        }
    }
    let mut x = [0.0; MAX_ADSORPTION_SPECIES];
    for r in (0..n).rev() {
        let mut sum = b[r];
        for c in (r + 1)..n {
            sum -= a[r][c] * x[c];
        }
        let val = sum / a[r][r];
        if !val.is_finite() {
            return None;
        }
        x[r] = val;
    }
    Some(x)
}

/// Packed-bed competitive Langmuir + LDF adsorption column [`Component`] v1
/// with stream + heat ports, exact mass/species/energy conservation, and
/// analytical IFT `PortTangent` (`jvp`/`vjp`).
///
/// Ports in order:
/// 0. `stream` (`Carrier::Stream`, `PortRole::FlowIn`, `carried = N - 1`):
///    inputs `[mdot_in, hdot_in, mdot_0..mdot_{N-2}]`, outputs
///    `[p_mid, h_gas_mid, y_gas_mid_0..y_gas_mid_{N-2}]`.
/// 1. `heat` (`Carrier::Heat`, `PortRole::FlowIn`):
///    input `Q_in [W]`, output `T_mid [K]`.
#[derive(Debug, Clone)]
pub struct AdsorptionBed {
    void_volume_m3: f64,
    sorbent_mass_kg: f64,
    solid_heat_capacity_j_k: f64,
    reference_temperature_k: f64,
    temperature_range_k: [f64; 2],
    minimum_gas_mass_kg: f64,
    species_count: usize,
    species: [AdsorbateSpecies; MAX_ADSORPTION_SPECIES],
    r_spec_j_kg_k: [f64; MAX_ADSORPTION_SPECIES],
    vant_hoff_temp_k: [f64; MAX_ADSORPTION_SPECIES],
    ports: [PortSpec; 2],
}

impl AdsorptionBed {
    /// Construct a validated packed-bed [`AdsorptionBed`] for `2..=MAX_ADSORPTION_SPECIES` species.
    ///
    /// # Errors
    /// Returns [`PorousError::InvalidConfig`] / [`PorousError::InvalidScalar`] on invalid bounds.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        basis: Option<StreamBasis>,
        void_volume_m3: f64,
        sorbent_mass_kg: f64,
        solid_heat_capacity_j_k: f64,
        reference_temperature_k: f64,
        temperature_range_k: [f64; 2],
        minimum_gas_mass_kg: f64,
        species: &[AdsorbateSpecies],
    ) -> Result<Self, PorousError> {
        let n = species.len();
        if !(2..=MAX_ADSORPTION_SPECIES).contains(&n) {
            return Err(PorousError::InvalidConfig {
                parameter: "species",
                reason: "adsorption bed requires 2..=6 species",
            });
        }
        let carried = n - 1;
        if let Some(ref b) = basis
            && b.quantities().len() != carried
        {
            return Err(PorousError::InvalidConfig {
                parameter: "basis",
                reason: "stream basis carried count must equal species_count - 1",
            });
        }
        for (name, val) in [
            ("void_volume_m3", void_volume_m3),
            ("sorbent_mass_kg", sorbent_mass_kg),
            ("solid_heat_capacity_j_k", solid_heat_capacity_j_k),
            ("reference_temperature_k", reference_temperature_k),
            ("minimum_gas_mass_kg", minimum_gas_mass_kg),
        ] {
            if !(val.is_finite() && val > 0.0) {
                return Err(PorousError::InvalidScalar {
                    quantity: name,
                    value: val,
                    reason: "must be positive finite",
                });
            }
        }
        let [t_min, t_max] = temperature_range_k;
        if !(t_min.is_finite() && t_max.is_finite() && t_min > 0.0 && t_min < t_max) {
            return Err(PorousError::InvalidConfig {
                parameter: "temperature_range_k",
                reason: "must satisfy 0 < t_min < t_max",
            });
        }

        let mut sp_arr = [AdsorbateSpecies {
            molar_mass_kg_mol: 1.0,
            cv_j_kg_k: 1.0,
            q_max_kg_per_kg: 0.0,
            affinity_ref_pa_inv: 0.0,
            isosteric_heat_j_kg: 0.0,
            ldf_rate_s_inv: 0.0,
        }; MAX_ADSORPTION_SPECIES];
        let mut r_spec = [0.0; MAX_ADSORPTION_SPECIES];
        let mut vh_temp = [0.0; MAX_ADSORPTION_SPECIES];

        for (k, sp) in species.iter().enumerate() {
            if !(sp.molar_mass_kg_mol.is_finite()
                && sp.molar_mass_kg_mol > 0.0
                && sp.cv_j_kg_k.is_finite()
                && sp.cv_j_kg_k > 0.0
                && sp.q_max_kg_per_kg.is_finite()
                && sp.q_max_kg_per_kg >= 0.0
                && sp.affinity_ref_pa_inv.is_finite()
                && sp.affinity_ref_pa_inv >= 0.0
                && sp.isosteric_heat_j_kg.is_finite()
                && sp.ldf_rate_s_inv.is_finite()
                && sp.ldf_rate_s_inv >= 0.0)
            {
                return Err(PorousError::InvalidConfig {
                    parameter: "species",
                    reason: "invalid adsorbate species parameter domain",
                });
            }
            sp_arr[k] = *sp;
            r_spec[k] = R_UNIV / sp.molar_mass_kg_mol;
            vh_temp[k] = sp.isosteric_heat_j_kg * sp.molar_mass_kg_mol / R_UNIV;
        }

        let stream_id = StableId::new("stream").expect("static port id stream");
        let stream_port = match basis {
            Some(b) => PortSpec::identified_stream(stream_id, PortRole::FlowIn, b),
            None => PortSpec::stream(stream_id, PortRole::FlowIn, carried),
        }
        .map_err(PorousError::PortContract)?;
        let heat_port = PortSpec::heat(
            StableId::new("heat").expect("static port id heat"),
            PortRole::FlowIn,
        )
        .map_err(PorousError::PortContract)?;

        Ok(Self {
            void_volume_m3,
            sorbent_mass_kg,
            solid_heat_capacity_j_k,
            reference_temperature_k,
            temperature_range_k,
            minimum_gas_mass_kg,
            species_count: n,
            species: sp_arr,
            r_spec_j_kg_k: r_spec,
            vant_hoff_temp_k: vh_temp,
            ports: [stream_port, heat_port],
        })
    }

    /// Construct a validated initial [`AdsorptionBedState`].
    ///
    /// # Errors
    /// Returns [`PorousError`] if slice lengths, masses, or temperature are invalid.
    pub fn state_at(
        &self,
        gas_masses_kg: &[f64],
        adsorbed_masses_kg: &[f64],
        temperature_k: f64,
    ) -> Result<AdsorptionBedState, PorousError> {
        let n = self.species_count;
        if gas_masses_kg.len() != n || adsorbed_masses_kg.len() != n {
            return Err(PorousError::InvalidConfig {
                parameter: "masses",
                reason: "gas and adsorbed mass slices must match species_count",
            });
        }
        if !(temperature_k.is_finite()
            && temperature_k >= self.temperature_range_k[0]
            && temperature_k <= self.temperature_range_k[1])
        {
            return Err(PorousError::InvalidScalar {
                quantity: "temperature_k",
                value: temperature_k,
                reason: "outside admitted bed temperature range",
            });
        }
        let mut gas_mass_kg = [0.0; MAX_ADSORPTION_SPECIES];
        let mut adsorbed_mass_kg = [0.0; MAX_ADSORPTION_SPECIES];
        let mut m_gas_tot = 0.0;
        let mut c_tot = self.solid_heat_capacity_j_k;
        let mut ads_energy = 0.0;
        for k in 0..n {
            let mg = gas_masses_kg[k];
            let ma = adsorbed_masses_kg[k];
            if !(mg.is_finite() && mg >= 0.0 && ma.is_finite() && ma >= 0.0) {
                return Err(PorousError::InvalidConfig {
                    parameter: "masses",
                    reason: "gas and adsorbed masses must be non-negative finite",
                });
            }
            gas_mass_kg[k] = mg;
            adsorbed_mass_kg[k] = ma;
            m_gas_tot += mg;
            c_tot += (mg + ma) * self.species[k].cv_j_kg_k;
            ads_energy += ma * self.species[k].isosteric_heat_j_kg;
        }
        if m_gas_tot <= self.minimum_gas_mass_kg {
            return Err(PorousError::InvalidScalar {
                quantity: "total_gas_mass_kg",
                value: m_gas_tot,
                reason: "must exceed minimum_gas_mass_kg",
            });
        }
        let total_energy_j = c_tot * (temperature_k - self.reference_temperature_k) - ads_energy;
        Ok(AdsorptionBedState {
            gas_mass_kg,
            adsorbed_mass_kg,
            total_energy_j,
        })
    }

    /// Recover `(temperature_k, pressure_pa, h_gas_j_kg, m_gas_tot, c_tot)` from bed arrays.
    fn thermo_of(
        &self,
        gas: &[f64; MAX_ADSORPTION_SPECIES],
        ads: &[f64; MAX_ADSORPTION_SPECIES],
        total_energy_j: f64,
    ) -> Result<(f64, f64, f64, f64, f64), PorousError> {
        if !total_energy_j.is_finite() {
            return Err(PorousError::InvalidScalar {
                quantity: "total_energy_j",
                value: total_energy_j,
                reason: "must be finite",
            });
        }
        let n = self.species_count;
        let mut m_gas_tot = 0.0;
        let mut c_tot = self.solid_heat_capacity_j_k;
        let mut ads_energy = 0.0;
        let mut r_gas_tot = 0.0;
        let mut cv_gas_tot = 0.0;
        for k in 0..n {
            let mg = gas[k];
            let ma = ads[k];
            if !(mg.is_finite() && mg >= 0.0 && ma.is_finite() && ma >= 0.0) {
                return Err(PorousError::InvalidConfig {
                    parameter: "state",
                    reason: "bed species masses must be non-negative finite",
                });
            }
            m_gas_tot += mg;
            c_tot += (mg + ma) * self.species[k].cv_j_kg_k;
            ads_energy += ma * self.species[k].isosteric_heat_j_kg;
            r_gas_tot += mg * self.r_spec_j_kg_k[k];
            cv_gas_tot += mg * self.species[k].cv_j_kg_k;
        }
        if m_gas_tot <= self.minimum_gas_mass_kg {
            return Err(PorousError::InvalidScalar {
                quantity: "m_gas_tot",
                value: m_gas_tot,
                reason: "below minimum_gas_mass_kg",
            });
        }
        let temp_k = self.reference_temperature_k + (total_energy_j + ads_energy) / c_tot;
        if !(temp_k.is_finite()
            && temp_k >= self.temperature_range_k[0]
            && temp_k <= self.temperature_range_k[1])
        {
            return Err(PorousError::InvalidScalar {
                quantity: "temperature_k",
                value: temp_k,
                reason: "outside admitted bed temperature range",
            });
        }
        let pressure_pa = (r_gas_tot * temp_k) / self.void_volume_m3;
        let u_gas = cv_gas_tot * (temp_k - self.reference_temperature_k);
        let h_gas_j_kg = (u_gas + pressure_pa * self.void_volume_m3) / m_gas_tot;
        Ok((temp_k, pressure_pa, h_gas_j_kg, m_gas_tot, c_tot))
    }

    /// Bed temperature [K] at `state`.
    ///
    /// # Errors
    /// Propagates [`PorousError`] if `state` is out of bounds.
    pub fn temperature_k(&self, state: &AdsorptionBedState) -> Result<f64, PorousError> {
        Ok(self
            .thermo_of(&state.gas_mass_kg, &state.adsorbed_mass_kg, state.total_energy_j)?
            .0)
    }

    /// Void-space gas pressure [Pa] at `state`.
    ///
    /// # Errors
    /// Propagates [`PorousError`] if `state` is out of bounds.
    pub fn pressure_pa(&self, state: &AdsorptionBedState) -> Result<f64, PorousError> {
        Ok(self
            .thermo_of(&state.gas_mass_kg, &state.adsorbed_mass_kg, state.total_energy_j)?
            .1)
    }

    /// Equilibrium competitive Langmuir adsorbed mass `m_{ads,eq,k}` [kg] at `(gas_masses, temp_k)`.
    #[must_use]
    pub fn equilibrium_adsorbed_kg(
        &self,
        gas_masses: &[f64; MAX_ADSORPTION_SPECIES],
        temp_k: f64,
    ) -> [f64; MAX_ADSORPTION_SPECIES] {
        let n = self.species_count;
        let inv_t_diff = 1.0 / temp_k - 1.0 / self.reference_temperature_k;
        let mut bp = [0.0; MAX_ADSORPTION_SPECIES];
        let mut denom = 1.0;
        for k in 0..n {
            if self.species[k].q_max_kg_per_kg > 0.0 && self.species[k].affinity_ref_pa_inv > 0.0 {
                let bk = self.species[k].affinity_ref_pa_inv
                    * det::exp(self.vant_hoff_temp_k[k] * inv_t_diff);
                let pk = (gas_masses[k] * self.r_spec_j_kg_k[k] * temp_k) / self.void_volume_m3;
                bp[k] = bk * pk;
                denom += bp[k];
            }
        }
        let mut eq = [0.0; MAX_ADSORPTION_SPECIES];
        for k in 0..n {
            eq[k] = self.sorbent_mass_kg * self.species[k].q_max_kg_per_kg * bp[k] / denom;
        }
        eq
    }

    /// Evaluate equilibrium adsorbed masses and exact partial derivatives
    /// `(eq_k, deq_k/dm_g_j, deq_k/dT)` at `(gas, temp_k)`.
    #[allow(clippy::type_complexity)]
    fn eq_and_partials(
        &self,
        gas: &[f64; MAX_ADSORPTION_SPECIES],
        temp_k: f64,
    ) -> (
        [f64; MAX_ADSORPTION_SPECIES],
        [[f64; MAX_ADSORPTION_SPECIES]; MAX_ADSORPTION_SPECIES],
        [f64; MAX_ADSORPTION_SPECIES],
    ) {
        let n = self.species_count;
        let inv_t_diff = 1.0 / temp_k - 1.0 / self.reference_temperature_k;
        let inv_t = 1.0 / temp_k;
        let inv_t2 = inv_t * inv_t;

        let mut bk = [0.0; MAX_ADSORPTION_SPECIES];
        let mut pk = [0.0; MAX_ADSORPTION_SPECIES];
        let mut bp = [0.0; MAX_ADSORPTION_SPECIES];
        let mut dbp_dmg = [0.0; MAX_ADSORPTION_SPECIES];
        let mut dbp_dt = [0.0; MAX_ADSORPTION_SPECIES];
        let mut denom = 1.0;
        let mut ddenom_dt = 0.0;

        for k in 0..n {
            if self.species[k].q_max_kg_per_kg > 0.0 && self.species[k].affinity_ref_pa_inv > 0.0 {
                bk[k] = self.species[k].affinity_ref_pa_inv
                    * det::exp(self.vant_hoff_temp_k[k] * inv_t_diff);
                pk[k] = (gas[k] * self.r_spec_j_kg_k[k] * temp_k) / self.void_volume_m3;
                bp[k] = bk[k] * pk[k];
                dbp_dmg[k] = bk[k] * (self.r_spec_j_kg_k[k] * temp_k) / self.void_volume_m3;
                // d(b_k * p_k)/dT = b_k * p_k * (1/T - DeltaH*M/(R*T^2))
                dbp_dt[k] = bp[k] * (inv_t - self.vant_hoff_temp_k[k] * inv_t2);
                denom += bp[k];
                ddenom_dt += dbp_dt[k];
            }
        }

        let mut eq = [0.0; MAX_ADSORPTION_SPECIES];
        let mut deq_dmg = [[0.0; MAX_ADSORPTION_SPECIES]; MAX_ADSORPTION_SPECIES];
        let mut deq_dt = [0.0; MAX_ADSORPTION_SPECIES];
        let inv_d2 = 1.0 / (denom * denom);

        for k in 0..n {
            let cap = self.sorbent_mass_kg * self.species[k].q_max_kg_per_kg;
            eq[k] = cap * bp[k] / denom;
            deq_dt[k] = cap * (dbp_dt[k] * denom - bp[k] * ddenom_dt) * inv_d2;
            for j in 0..n {
                let num = (if k == j { dbp_dmg[j] * denom } else { 0.0 }) - bp[k] * dbp_dmg[j];
                deq_dmg[k][j] = cap * num * inv_d2;
            }
        }
        (eq, deq_dmg, deq_dt)
    }

    #[allow(clippy::type_complexity)]
    fn solve_step(
        &self,
        old: &AdsorptionBedState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<
        Option<(
            AdsorptionBedState,
            [f64; MAX_ADSORPTION_SPECIES + 2],
            f64,
        )>,
        PorousError,
    > {
        let n = self.species_count;
        let carried = n - 1;
        let mdot_in = inputs[STREAM_MASS_RATE];
        let hdot_in = inputs[STREAM_ENTHALPY_RATE];
        let q_in = inputs[STREAM_CARRIED + carried];

        let (t_old, p_old, h_old, m_gas_old, _) =
            self.thermo_of(&old.gas_mass_kg, &old.adsorbed_mass_kg, old.total_energy_j)?;

        let mut m_tot_old = [0.0; MAX_ADSORPTION_SPECIES];
        let mut m_tot_new = [0.0; MAX_ADSORPTION_SPECIES];
        let mut m_tot_mid = [0.0; MAX_ADSORPTION_SPECIES];
        let mut sum_carried_rate = 0.0;
        for k in 0..n {
            m_tot_old[k] = old.gas_mass_kg[k] + old.adsorbed_mass_kg[k];
            let rate = if k < carried {
                let r = inputs[STREAM_CARRIED + k];
                sum_carried_rate += r;
                r
            } else {
                mdot_in - sum_carried_rate
            };
            m_tot_new[k] = m_tot_old[k] + dt_s * rate;
            if !(m_tot_new[k].is_finite() && m_tot_new[k] >= -1.0e-14) {
                return Ok(None);
            }
            if m_tot_new[k] < 0.0 {
                m_tot_new[k] = 0.0;
            }
            m_tot_mid[k] = 0.5 * (m_tot_old[k] + m_tot_new[k]);
        }

        let e_new = old.total_energy_j + dt_s * (hdot_in + q_in);
        if !e_new.is_finite() {
            return Ok(None);
        }
        let e_mid = 0.5 * (old.total_energy_j + e_new);

        // Implicit midpoint Newton solve for adsorbed mass increments da_k = m_a_new_k - m_a_old_k:
        //   F_k(da) = da_k - dt_s * k_ldf_k * (m_ads_eq_k(m_g_mid, T_mid) - m_a_mid_k) = 0
        let mut da = [0.0; MAX_ADSORPTION_SPECIES];
        let mut last_res = f64::INFINITY;
        let mut converged = false;

        for _iter in 0..30 {
            let mut ads_mid = [0.0; MAX_ADSORPTION_SPECIES];
            let mut gas_mid = [0.0; MAX_ADSORPTION_SPECIES];
            for k in 0..n {
                ads_mid[k] = old.adsorbed_mass_kg[k] + 0.5 * da[k];
                gas_mid[k] = m_tot_mid[k] - ads_mid[k];
                if ads_mid[k] < -1.0e-15 || gas_mid[k] < -1.0e-15 {
                    return Ok(None);
                }
                ads_mid[k] = ads_mid[k].max(0.0);
                gas_mid[k] = gas_mid[k].max(0.0);
            }
            let Ok((t_mid, _, _, _, c_mid)) = self.thermo_of(&gas_mid, &ads_mid, e_mid) else {
                return Ok(None);
            };
            let (eq, deq_dmg, deq_dt) = self.eq_and_partials(&gas_mid, t_mid);

            let mut f = [0.0; MAX_ADSORPTION_SPECIES];
            let mut max_f = 0.0_f64;
            let mut scale = 1.0_f64;
            for k in 0..n {
                let kl = self.species[k].ldf_rate_s_inv;
                let rhs = if kl > 0.0 {
                    dt_s * kl * (eq[k] - ads_mid[k])
                } else {
                    0.0
                };
                f[k] = da[k] - rhs;
                max_f = max_f.max(f[k].abs());
                scale = scale.max(da[k].abs()).max(rhs.abs());
            }
            last_res = max_f;
            if max_f <= 1.0e-13 * scale {
                converged = true;
                break;
            }

            // Assemble dF_k / d(da_j)
            let mut jac = [[0.0; MAX_ADSORPTION_SPECIES]; MAX_ADSORPTION_SPECIES];
            let mut rhs_vec = [0.0; MAX_ADSORPTION_SPECIES];
            for k in 0..n {
                rhs_vec[k] = -f[k];
                let kl = self.species[k].ldf_rate_s_inv;
                for j in 0..n {
                    let diag = if k == j { 1.0 } else { 0.0 };
                    if kl == 0.0 {
                        jac[k][j] = diag;
                    } else {
                        // dm_a_mid_j/d(da_j) = +0.5, dm_g_mid_j/d(da_j) = -0.5,
                        // dT_mid/d(da_j) = +0.5 * isosteric_heat_j / c_mid
                        let deq_dda = -0.5 * deq_dmg[k][j]
                            + deq_dt[k] * (0.5 * self.species[j].isosteric_heat_j_kg / c_mid);
                        let dmid_dda = if k == j { 0.5 } else { 0.0 };
                        jac[k][j] = diag - dt_s * kl * (deq_dda - dmid_dda);
                    }
                }
            }
            let Some(delta) = solve_small_ads(n, &mut jac, &mut rhs_vec) else {
                return Ok(None);
            };
            let mut alpha = 1.0;
            let mut accepted = false;
            for _ in 0..8 {
                let mut da_try = da;
                let mut ok = true;
                let mut ads_try_mid = [0.0; MAX_ADSORPTION_SPECIES];
                let mut gas_try_mid = [0.0; MAX_ADSORPTION_SPECIES];
                for k in 0..n {
                    da_try[k] += alpha * delta[k];
                    let a_new = old.adsorbed_mass_kg[k] + da_try[k];
                    let g_new = m_tot_new[k] - a_new;
                    ads_try_mid[k] = old.adsorbed_mass_kg[k] + 0.5 * da_try[k];
                    gas_try_mid[k] = m_tot_mid[k] - ads_try_mid[k];
                    if !(a_new.is_finite()
                        && g_new.is_finite()
                        && a_new >= -1.0e-14
                        && g_new >= -1.0e-14
                        && ads_try_mid[k] >= -1.0e-14
                        && gas_try_mid[k] >= -1.0e-14)
                    {
                        ok = false;
                        break;
                    }
                    ads_try_mid[k] = ads_try_mid[k].max(0.0);
                    gas_try_mid[k] = gas_try_mid[k].max(0.0);
                }
                if ok && self.thermo_of(&gas_try_mid, &ads_try_mid, e_mid).is_ok() {
                    da = da_try;
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !accepted {
                return Ok(None);
            }
        }
        if !converged {
            return Ok(None);
        }

        let mut ads_new = [0.0; MAX_ADSORPTION_SPECIES];
        let mut gas_new = [0.0; MAX_ADSORPTION_SPECIES];
        for k in 0..n {
            ads_new[k] = (old.adsorbed_mass_kg[k] + da[k]).max(0.0);
            gas_new[k] = m_tot_new[k] - ads_new[k];
            if gas_new[k] < -1.0e-14 {
                return Ok(None);
            }
            if gas_new[k] < 0.0 {
                gas_new[k] = 0.0;
                ads_new[k] = m_tot_new[k];
            }
        }
        let Ok((t_new, p_new, h_new, m_gas_new, _)) = self.thermo_of(&gas_new, &ads_new, e_new)
        else {
            return Ok(None);
        };

        let mut out = [0.0; MAX_ADSORPTION_SPECIES + 2];
        out[STREAM_PRESSURE] = 0.5 * (p_old + p_new);
        out[STREAM_SPECIFIC_ENTHALPY] = 0.5 * (h_old + h_new);
        for k in 0..carried {
            out[STREAM_CARRIED + k] =
                0.5 * (old.gas_mass_kg[k] / m_gas_old + gas_new[k] / m_gas_new);
        }
        out[STREAM_CARRIED + carried] = 0.5 * (t_old + t_new);

        let new_state = AdsorptionBedState {
            gas_mass_kg: gas_new,
            adsorbed_mass_kg: ads_new,
            total_energy_j: e_new,
        };
        Ok(Some((new_state, out, last_res)))
    }

    fn exact_jacobian(
        &self,
        old: &AdsorptionBedState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<[[f64; MAX_ADSORPTION_SPECIES + 2]; MAX_ADSORPTION_SPECIES + 2], PorousError> {
        let n = self.species_count;
        let carried = n - 1;
        let dim = n + 2;
        let Some((new_state, _, _)) = self.solve_step(old, dt_s, inputs)? else {
            return Err(PorousError::InvalidConfig {
                parameter: "dt_s",
                reason: "cannot differentiate shortened AdsorptionBed step",
            });
        };

        let mut gas_mid = [0.0; MAX_ADSORPTION_SPECIES];
        let mut ads_mid = [0.0; MAX_ADSORPTION_SPECIES];
        for k in 0..n {
            gas_mid[k] = 0.5 * (old.gas_mass_kg[k] + new_state.gas_mass_kg[k]);
            ads_mid[k] = 0.5 * (old.adsorbed_mass_kg[k] + new_state.adsorbed_mass_kg[k]);
        }
        let e_mid = 0.5 * (old.total_energy_j + new_state.total_energy_j);
        let (t_mid, _, _, _, c_mid) = self.thermo_of(&gas_mid, &ads_mid, e_mid)?;
        let (t_new, _, h_new, m_gas_new, c_new) = self.thermo_of(
            &new_state.gas_mass_kg,
            &new_state.adsorbed_mass_kg,
            new_state.total_energy_j,
        )?;
        let (_, deq_dmg, deq_dt) = self.eq_and_partials(&gas_mid, t_mid);

        // Assemble dF_k / d(da_j)
        let mut df_dda = [[0.0; MAX_ADSORPTION_SPECIES]; MAX_ADSORPTION_SPECIES];
        for k in 0..n {
            let kl = self.species[k].ldf_rate_s_inv;
            for j in 0..n {
                let diag = if k == j { 1.0 } else { 0.0 };
                if kl == 0.0 {
                    df_dda[k][j] = diag;
                } else {
                    let deq_dda = -0.5 * deq_dmg[k][j]
                        + deq_dt[k] * (0.5 * self.species[j].isosteric_heat_j_kg / c_mid);
                    let dmid_dda = if k == j { 0.5 } else { 0.0 };
                    df_dda[k][j] = diag - dt_s * kl * (deq_dda - dmid_dda);
                }
            }
        }

        let dt_ref_mid = t_mid - self.reference_temperature_k;
        let dt_ref_new = t_new - self.reference_temperature_k;
        let mut r_gas_new = 0.0;
        let mut cv_gas_new = 0.0;
        for k in 0..n {
            r_gas_new += new_state.gas_mass_kg[k] * self.r_spec_j_kg_k[k];
            cv_gas_new += new_state.gas_mass_kg[k] * self.species[k].cv_j_kg_k;
        }

        let mut j_out = [[0.0; MAX_ADSORPTION_SPECIES + 2]; MAX_ADSORPTION_SPECIES + 2];
        for col in 0..dim {
            let mut dm_tot = [0.0; MAX_ADSORPTION_SPECIES];
            let mut de_new = 0.0;
            if col == STREAM_MASS_RATE {
                dm_tot[n - 1] = dt_s;
            } else if col == STREAM_ENTHALPY_RATE || col == STREAM_CARRIED + carried {
                de_new = dt_s;
            } else {
                let k = col - STREAM_CARRIED;
                dm_tot[k] = dt_s;
                dm_tot[n - 1] = -dt_s;
            }

            // Direct partial derivative of T_mid wrt u_col at fixed da:
            let mut dc_mid_du = 0.0;
            for k in 0..n {
                dc_mid_du += 0.5 * dm_tot[k] * self.species[k].cv_j_kg_k;
            }
            let dt_mid_du = (0.5 * de_new - dt_ref_mid * dc_mid_du) / c_mid;

            let mut rhs = [0.0; MAX_ADSORPTION_SPECIES];
            for k in 0..n {
                let kl = self.species[k].ldf_rate_s_inv;
                if kl > 0.0 {
                    let mut deq_du = deq_dt[k] * dt_mid_du;
                    for j in 0..n {
                        deq_du += deq_dmg[k][j] * (0.5 * dm_tot[j]);
                    }
                    rhs[k] = dt_s * kl * deq_du;
                }
            }
            let mut a_copy = df_dda;
            let Some(dda) = solve_small_ads(n, &mut a_copy, &mut rhs) else {
                return Err(PorousError::InvalidConfig {
                    parameter: "jacobian",
                    reason: "singular AdsorptionBed Jacobian in PortTangent",
                });
            };

            let mut dmg_new = [0.0; MAX_ADSORPTION_SPECIES];
            let mut dmg_tot_new = 0.0;
            let mut dc_new = 0.0;
            let mut dads_energy = 0.0;
            let mut dr_gas = 0.0;
            let mut dcv_gas = 0.0;
            for k in 0..n {
                dmg_new[k] = dm_tot[k] - dda[k];
                dmg_tot_new += dmg_new[k];
                dc_new += dm_tot[k] * self.species[k].cv_j_kg_k;
                dads_energy += dda[k] * self.species[k].isosteric_heat_j_kg;
                dr_gas += dmg_new[k] * self.r_spec_j_kg_k[k];
                dcv_gas += dmg_new[k] * self.species[k].cv_j_kg_k;
            }
            let dt_new = (de_new + dads_energy - dt_ref_new * dc_new) / c_new;
            let dp_new = (dr_gas * t_new + r_gas_new * dt_new) / self.void_volume_m3;
            let du_gas_new = dcv_gas * dt_ref_new + cv_gas_new * dt_new;
            let dh_new =
                (du_gas_new + dp_new * self.void_volume_m3 - h_new * dmg_tot_new) / m_gas_new;

            j_out[STREAM_PRESSURE][col] = 0.5 * dp_new;
            j_out[STREAM_SPECIFIC_ENTHALPY][col] = 0.5 * dh_new;
            for k in 0..carried {
                let dy_new = (dmg_new[k] * m_gas_new - new_state.gas_mass_kg[k] * dmg_tot_new)
                    / (m_gas_new * m_gas_new);
                j_out[STREAM_CARRIED + k][col] = 0.5 * dy_new;
            }
            j_out[STREAM_CARRIED + carried][col] = 0.5 * dt_new;
        }
        Ok(j_out)
    }
}

impl Component for AdsorptionBed {
    type State = AdsorptionBedState;
    type Error = PorousError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-porous::adsorption_bed::AdsorptionBed",
        state_family: "adsorption-bed-langmuir-ldf-v1",
        schema_grammar: "gas_mass_kg [f64; N] [kg]; adsorbed_mass_kg [f64; N] [kg]; total_energy_j f64 [J]",
        codec_grammar: "u64 words: codec tag, species_count, N gas bits, N adsorbed bits, total_energy_j bits",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        let _ = self.thermo_of(&state.gas_mass_kg, &state.adsorbed_mass_kg, state.total_energy_j)?;
        Ok(state.total_energy_j)
    }

    fn stored_mass_kg(&self, state: &Self::State) -> Result<Option<f64>, Self::Error> {
        let _ = self.thermo_of(&state.gas_mass_kg, &state.adsorbed_mass_kg, state.total_energy_j)?;
        Ok(Some(state.total_mass_kg(self.species_count)))
    }

    fn stored_carried_quantity(
        &self,
        state: &Self::State,
        carried: usize,
    ) -> Result<Option<f64>, Self::Error> {
        if carried >= self.species_count - 1 {
            return Ok(None);
        }
        let _ = self.thermo_of(&state.gas_mass_kg, &state.adsorbed_mass_kg, state.total_energy_j)?;
        Ok(Some(
            state.gas_mass_kg[carried] + state.adsorbed_mass_kg[carried],
        ))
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
        cx.checkpoint().map_err(PorousError::Cancelled)?;
        let dim = self.species_count + 2;
        if !(dt_s.is_finite() && dt_s > 0.0) || inputs.len() != dim || outputs.len() != dim {
            return Err(PorousError::InvalidConfig {
                parameter: "step",
                reason: "invalid AdsorptionBed step dimensions or dt_s",
            });
        }
        if !inputs.iter().all(|v| v.is_finite()) {
            return Err(PorousError::InvalidConfig {
                parameter: "inputs",
                reason: "non-finite AdsorptionBed input",
            });
        }
        let Some((new_state, out, residual)) = self.solve_step(old, dt_s, inputs)? else {
            return Ok(Proposal::Shorten { dt_s: 0.5 * dt_s });
        };
        *new = new_state;
        outputs.copy_from_slice(&out[..dim]);

        let change_j = dt_s * (inputs[STREAM_ENTHALPY_RATE] + inputs[dim - 1]);
        let scale = old
            .total_energy_j
            .abs()
            .max(new_state.total_energy_j.abs())
            .max(change_j.abs())
            .max(1.0);
        Ok(Proposal::Step(Receipt {
            stored_change_j: change_j,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: 0.0,
            energy_tolerance_j: 128.0 * f64::EPSILON * scale,
            residual,
            tolerance: 1.0e-12,
        }))
    }

    fn encode_state(&self, state: &Self::State, words: &mut Vec<u64>) -> bool {
        words.push(ADSORPTION_BED_TAG);
        words.push(self.species_count as u64);
        for k in 0..self.species_count {
            words.push(state.gas_mass_kg[k].to_bits());
        }
        for k in 0..self.species_count {
            words.push(state.adsorbed_mass_kg[k].to_bits());
        }
        words.push(state.total_energy_j.to_bits());
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Self::State> {
        let n = self.species_count;
        if words.len() != 2 * n + 3 || words[0] != ADSORPTION_BED_TAG || words[1] != n as u64 {
            return None;
        }
        let mut gas_mass_kg = [0.0; MAX_ADSORPTION_SPECIES];
        let mut adsorbed_mass_kg = [0.0; MAX_ADSORPTION_SPECIES];
        for k in 0..n {
            gas_mass_kg[k] = f64::from_bits(words[2 + k]);
            adsorbed_mass_kg[k] = f64::from_bits(words[2 + n + k]);
        }
        let total_energy_j = f64::from_bits(words[2 + 2 * n]);
        let st = AdsorptionBedState {
            gas_mass_kg,
            adsorbed_mass_kg,
            total_energy_j,
        };
        self.thermo_of(&st.gas_mass_kg, &st.adsorbed_mass_kg, st.total_energy_j)
            .ok()
            .map(|_| st)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(ADSORPTION_BED_TAG);
        words.push(self.void_volume_m3.to_bits());
        words.push(self.sorbent_mass_kg.to_bits());
        words.push(self.solid_heat_capacity_j_k.to_bits());
        words.push(self.reference_temperature_k.to_bits());
        words.push(self.species_count as u64);
        for k in 0..self.species_count {
            let sp = &self.species[k];
            words.push(sp.molar_mass_kg_mol.to_bits());
            words.push(sp.cv_j_kg_k.to_bits());
            words.push(sp.q_max_kg_per_kg.to_bits());
            words.push(sp.affinity_ref_pa_inv.to_bits());
            words.push(sp.isosteric_heat_j_kg.to_bits());
            words.push(sp.ldf_rate_s_inv.to_bits());
        }
    }
}

impl PortTangent for AdsorptionBed {
    fn jvp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        cx.checkpoint().map_err(PorousError::Cancelled)?;
        let dim = self.species_count + 2;
        if d_inputs.len() != dim || d_outputs.len() != dim {
            return Err(PorousError::InvalidConfig {
                parameter: "jvp",
                reason: "AdsorptionBed jvp length mismatch",
            });
        }
        let j = self.exact_jacobian(old, dt_s, inputs)?;
        for (row, out) in d_outputs.iter_mut().enumerate().take(dim) {
            let mut sum = 0.0;
            for (col, &di) in d_inputs.iter().enumerate().take(dim) {
                sum += j[row][col] * di;
            }
            *out = sum;
        }
        Ok(())
    }

    fn vjp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        adj_outputs: &[f64],
        adj_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        cx.checkpoint().map_err(PorousError::Cancelled)?;
        let dim = self.species_count + 2;
        if adj_outputs.len() != dim || adj_inputs.len() != dim {
            return Err(PorousError::InvalidConfig {
                parameter: "vjp",
                reason: "AdsorptionBed vjp length mismatch",
            });
        }
        let j = self.exact_jacobian(old, dt_s, inputs)?;
        for (col, out) in adj_inputs.iter_mut().enumerate().take(dim) {
            let mut sum = 0.0;
            for (row, &ao) in adj_outputs.iter().enumerate().take(dim) {
                sum += j[row][col] * ao;
            }
            *out = sum;
        }
        Ok(())
    }
}
