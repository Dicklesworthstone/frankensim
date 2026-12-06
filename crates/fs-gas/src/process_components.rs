//! Composable process unit-operation Components (`ReactionVolume` and
//! `MembraneSeparator`) behind the frozen `fs-ports::Component` v1 contract
//! (bead `frankensim-rc-1109-root-3gc12.9.7`).
//!
//! Replaces time-marching reactor and membrane-network process solvers inside
//! `fs-material` (`reaction_batch`, `reaction_flow`, `thermochemical_gas`
//! species/membrane networks, `osmosis`) with zero-allocation L3 physics-owner
//! `Component`s that compose directly on `fs-system` graphs with
//! `fs_system::elements::{GasVolume, Restriction, HeatCapacity, Conductance}`,
//! [`crate::component::GasCavity`], and `fs_porous::adsorption_bed::AdsorptionBed`.
//!
//! # Stream coordinate convention
//!
//! Matches `fs_system::elements::GasVolume` and `Restriction::for_gas`: an
//! `N`-species gas mixture (`2 <= N <= MAX_PROCESS_SPECIES`) carries `N - 1`
//! explicit carried species (`0..N-1`) on the `Stream` port, with species
//! `N - 1` serving as the balance species (`y_{N-1} = 1 - sum_{k<N-1} y_k` and
//! `mdot_{N-1} = mdot_in - sum_{k<N-1} mdot_k`). This guarantees that total
//! mass, elemental atom counts, and per-species fluxes remain exact even under
//! single-coordinate perturbations in `PortTangent` / `check_port_tangent`.

use core::fmt;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_math::det;
use fs_ports::StableId;
use fs_ports::component::{
    Class, Component, PortRole, PortSpec, PortTangent, Proposal, Receipt, STREAM_CARRIED,
    STREAM_ENTHALPY_RATE, STREAM_MASS_RATE, STREAM_PRESSURE, STREAM_SPECIFIC_ENTHALPY, StreamBasis,
};

/// Universal gas constant [J/(mol·K)] (2019 SI exact).
pub const UNIVERSAL_GAS_CONSTANT_J_MOL_K: f64 = 8.314_462_618_153_24;

/// Maximum number of chemical species supported inline (zero-alloc).
pub const MAX_PROCESS_SPECIES: usize = 8;

/// Maximum number of elementary reactions supported inline in [`ReactionVolume`].
pub const MAX_REACTIONS: usize = 4;

/// Maximum number of conserved atomic elements tracked per species.
pub const MAX_ELEMENTS: usize = 4;

/// Codec/identity tag for [`ReactionVolume`].
const REACTION_VOLUME_TAG: u64 = 0x4653_5258_4E56_0001;

/// Codec/identity tag for [`MembraneSeparator`].
const MEMBRANE_SEPARATOR_TAG: u64 = 0x4653_4D45_4D42_0001;

/// Structured refusal returned by [`ReactionVolume`] and [`MembraneSeparator`].
#[derive(Debug, Clone, PartialEq)]
pub enum ProcessComponentError {
    /// Invalid configuration, stoichiometry violation, or out-of-range input/state.
    Invalid(&'static str),
    /// Elemental balance `sum_k nu_k * atoms[k][e] != 0` failed at construction.
    ElementImbalance {
        /// Reaction index.
        reaction: usize,
        /// Element index (`0..MAX_ELEMENTS`).
        element: usize,
        /// Non-zero net stoichiometric atom balance.
        net_atoms: i32,
    },
    /// Mass balance `sum_k nu_k * M_k != 0` failed at construction.
    MassImbalance {
        /// Reaction index.
        reaction: usize,
        /// Non-zero net molar mass change [kg/mol].
        net_kg_per_mol: f64,
    },
    /// Implicit midpoint reaction Newton solve did not converge within budget.
    NotConverged {
        /// Remaining infinity-norm residual [mol].
        residual: f64,
    },
    /// Step or tangent evaluation cancelled via `Cx`.
    Cancelled,
}

impl fmt::Display for ProcessComponentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(msg) => write!(f, "process component invalid: {msg}"),
            Self::ElementImbalance {
                reaction,
                element,
                net_atoms,
            } => write!(
                f,
                "reaction {reaction} violates element {element} conservation (net atoms = {net_atoms})"
            ),
            Self::MassImbalance {
                reaction,
                net_kg_per_mol,
            } => write!(
                f,
                "reaction {reaction} violates mass conservation (net molar mass = {net_kg_per_mol:.3e} kg/mol)"
            ),
            Self::NotConverged { residual } => {
                write!(f, "implicit reaction solve did not converge (residual = {residual:.3e})")
            }
            Self::Cancelled => write!(f, "process component cancelled"),
        }
    }
}

impl std::error::Error for ProcessComponentError {}

#[inline]
fn check_positive(v: f64, msg: &'static str) -> Result<f64, ProcessComponentError> {
    if v.is_finite() && v > 0.0 {
        Ok(v)
    } else {
        Err(ProcessComponentError::Invalid(msg))
    }
}

#[inline]
fn check_non_negative(v: f64, msg: &'static str) -> Result<f64, ProcessComponentError> {
    if v.is_finite() && v >= 0.0 {
        Ok(v)
    } else {
        Err(ProcessComponentError::Invalid(msg))
    }
}

#[inline]
fn int_pow(base: f64, exp: u8) -> f64 {
    match exp {
        0 => 1.0,
        1 => base,
        2 => base * base,
        3 => base * base * base,
        _ => {
            let mut acc = 1.0;
            for _ in 0..exp {
                acc *= base;
            }
            acc
        }
    }
}

/// Solve an `n x n` linear system `a * x = b` (`n <= MAX_REACTIONS`) in place
/// via partial-pivoted Gaussian elimination on stack arrays (zero allocation).
fn solve_small_linear(
    n: usize,
    a: &mut [[f64; MAX_REACTIONS]; MAX_REACTIONS],
    b: &mut [f64; MAX_REACTIONS],
) -> Option<[f64; MAX_REACTIONS]> {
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
    let mut x = [0.0; MAX_REACTIONS];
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

// ============================================================================
// 1. ReactionVolume (Well-Mixed Multicomponent Reacting Gas Control Volume)
// ============================================================================

/// Thermodynamic and atomic specification of one species in [`ReactionVolume`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReactorSpecies {
    /// Molar mass `M_k` [kg/mol].
    pub molar_mass_kg_mol: f64,
    /// Constant-volume specific heat `c_{v,k}` [J/(kg·K)].
    pub cv_j_kg_k: f64,
    /// Specific internal energy of formation at `reference_temperature_k` [J/kg].
    ///
    /// Differences in `u_form_j_kg` across reactants and products automatically
    /// drive exothermic heating or endothermic cooling under total energy
    /// conservation (zero hardcoded reaction-heat source terms).
    pub u_form_j_kg: f64,
    /// Atomic counts per conserved element slot (e.g. `[C, H, O, N]`).
    pub element_atoms: [u8; MAX_ELEMENTS],
}

/// One elementary reversible or irreversible mass-action reaction in [`ReactionVolume`].
///
/// Net molar rate per unit volume [mol/(m³·s)]:
/// `w = A_f * exp(-T_{a,f}/T) * prod_k c_k^{alpha_k} - A_r * exp(-T_{a,r}/T) * prod_k c_k^{beta_k}`
/// where `c_k = m_k / (M_k * V)` [mol/m³].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElementaryReaction {
    /// Net stoichiometric coefficients `nu_k = product_k - reactant_k` for each species.
    pub stoich_nu: [i8; MAX_PROCESS_SPECIES],
    /// Forward reaction orders `alpha_k` for each species.
    pub forward_order: [u8; MAX_PROCESS_SPECIES],
    /// Reverse reaction orders `beta_k` for each species.
    pub reverse_order: [u8; MAX_PROCESS_SPECIES],
    /// Forward Arrhenius pre-exponential factor `A_f` (SI molar concentration units).
    pub arrhenius_a_f: f64,
    /// Forward activation temperature `E_{a,f} / R` [K].
    pub activation_temp_f_k: f64,
    /// Reverse Arrhenius pre-exponential factor `A_r` (`0.0` for irreversible).
    pub arrhenius_a_r: f64,
    /// Reverse activation temperature `E_{a,r} / R` [K].
    pub activation_temp_r_k: f64,
}

/// Accepted Markov state of a [`ReactionVolume`] (`Copy`, zero-alloc).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReactionVolumeState {
    /// Mass of each active species `0..species_count` [kg] (inactive slots are `0.0`).
    pub species_mass_kg: [f64; MAX_PROCESS_SPECIES],
    /// Total internal energy `U = sum_k m_k * (u_form_k + cv_k * (T - T_ref))` [J].
    pub internal_energy_j: f64,
}

impl ReactionVolumeState {
    /// Total gas mass [kg] across active slots.
    #[must_use]
    pub fn total_mass_kg(&self, species_count: usize) -> f64 {
        self.species_mass_kg[..species_count].iter().sum()
    }
}

/// Well-mixed constant-volume multicomponent reacting gas [`Component`] v1
/// with implicit midpoint kinetics, exact elemental/mass/energy conservation,
/// analytical IFT `PortTangent`, and zero warm allocations.
///
/// Ports in order:
/// 0. `stream` (`Carrier::Stream`, `PortRole::FlowIn`, `carried = N - 1`):
///    inputs `[mdot_in, hdot_in, mdot_0..mdot_{N-2}]`, outputs
///    `[p_mid, h_mid, y_mid_0..y_mid_{N-2}]`.
/// 1. `heat` (`Carrier::Heat`, `PortRole::FlowIn`):
///    input `Q_in [W]`, output `T_mid [K]`.
#[derive(Debug, Clone)]
pub struct ReactionVolume {
    volume_m3: f64,
    reference_temperature_k: f64,
    temperature_range_k: [f64; 2],
    minimum_mass_kg: f64,
    species_count: usize,
    reaction_count: usize,
    species: [ReactorSpecies; MAX_PROCESS_SPECIES],
    r_spec_j_kg_k: [f64; MAX_PROCESS_SPECIES],
    reactions: [ElementaryReaction; MAX_REACTIONS],
    ports: [PortSpec; 2],
}

impl ReactionVolume {
    /// Construct a validated [`ReactionVolume`], verifying exact elemental atom
    /// conservation `sum_k nu_k * atoms[k][e] == 0` and exact molar mass
    /// conservation `sum_k nu_k * M_k == 0` for every reaction.
    ///
    /// # Errors
    /// Returns [`ProcessComponentError`] on invalid bounds, species/reaction count
    /// outside `2..=MAX_PROCESS_SPECIES` / `1..=MAX_REACTIONS`, or stoichiometry
    /// violations.
    pub fn new(
        basis: Option<StreamBasis>,
        volume_m3: f64,
        reference_temperature_k: f64,
        temperature_range_k: [f64; 2],
        minimum_mass_kg: f64,
        species: &[ReactorSpecies],
        reactions: &[ElementaryReaction],
    ) -> Result<Self, ProcessComponentError> {
        let n = species.len();
        let r_cnt = reactions.len();
        if !(2..=MAX_PROCESS_SPECIES).contains(&n) {
            return Err(ProcessComponentError::Invalid(
                "reaction volume requires 2..=8 species",
            ));
        }
        if !(1..=MAX_REACTIONS).contains(&r_cnt) {
            return Err(ProcessComponentError::Invalid(
                "reaction volume requires 1..=4 reactions",
            ));
        }
        check_positive(volume_m3, "volume_m3")?;
        check_positive(reference_temperature_k, "reference_temperature_k")?;
        check_positive(minimum_mass_kg, "minimum_mass_kg")?;
        let [t_min, t_max] = temperature_range_k;
        if !(t_min.is_finite() && t_max.is_finite() && t_min > 0.0 && t_min < t_max) {
            return Err(ProcessComponentError::Invalid(
                "invalid reactor temperature range",
            ));
        }
        let carried = n - 1;
        if let Some(ref b) = basis
            && b.quantities().len() != carried
        {
            return Err(ProcessComponentError::Invalid(
                "stream basis carried count must equal species_count - 1",
            ));
        }

        let mut sp_arr = [ReactorSpecies {
            molar_mass_kg_mol: 1.0,
            cv_j_kg_k: 1.0,
            u_form_j_kg: 0.0,
            element_atoms: [0; MAX_ELEMENTS],
        }; MAX_PROCESS_SPECIES];
        let mut r_spec = [0.0; MAX_PROCESS_SPECIES];
        for (i, sp) in species.iter().enumerate() {
            check_positive(sp.molar_mass_kg_mol, "molar_mass_kg_mol")?;
            check_positive(sp.cv_j_kg_k, "cv_j_kg_k")?;
            if !sp.u_form_j_kg.is_finite() {
                return Err(ProcessComponentError::Invalid("u_form_j_kg must be finite"));
            }
            sp_arr[i] = *sp;
            r_spec[i] = UNIVERSAL_GAS_CONSTANT_J_MOL_K / sp.molar_mass_kg_mol;
        }

        let mut rxn_arr = [ElementaryReaction {
            stoich_nu: [0; MAX_PROCESS_SPECIES],
            forward_order: [0; MAX_PROCESS_SPECIES],
            reverse_order: [0; MAX_PROCESS_SPECIES],
            arrhenius_a_f: 0.0,
            activation_temp_f_k: 0.0,
            arrhenius_a_r: 0.0,
            activation_temp_r_k: 0.0,
        }; MAX_REACTIONS];
        for (r, rxn) in reactions.iter().enumerate() {
            check_non_negative(rxn.arrhenius_a_f, "arrhenius_a_f")?;
            check_non_negative(rxn.activation_temp_f_k, "activation_temp_f_k")?;
            check_non_negative(rxn.arrhenius_a_r, "arrhenius_a_r")?;
            check_non_negative(rxn.activation_temp_r_k, "activation_temp_r_k")?;
            for k in n..MAX_PROCESS_SPECIES {
                if rxn.stoich_nu[k] != 0 || rxn.forward_order[k] != 0 || rxn.reverse_order[k] != 0 {
                    return Err(ProcessComponentError::Invalid(
                        "inactive species slots must have zero stoichiometry and reaction order",
                    ));
                }
            }
            for e in 0..MAX_ELEMENTS {
                let mut net: i32 = 0;
                for k in 0..n {
                    net += i32::from(rxn.stoich_nu[k]) * i32::from(sp_arr[k].element_atoms[e]);
                }
                if net != 0 {
                    return Err(ProcessComponentError::ElementImbalance {
                        reaction: r,
                        element: e,
                        net_atoms: net,
                    });
                }
            }
            let mut net_m = 0.0;
            let mut scale_m = 0.0_f64;
            for k in 0..n {
                let term = f64::from(rxn.stoich_nu[k]) * sp_arr[k].molar_mass_kg_mol;
                net_m += term;
                scale_m += term.abs();
            }
            if net_m.abs() > 1.0e-12 * scale_m.max(1.0) {
                return Err(ProcessComponentError::MassImbalance {
                    reaction: r,
                    net_kg_per_mol: net_m,
                });
            }
            rxn_arr[r] = *rxn;
        }

        let stream_id = StableId::new("stream").expect("static port id stream");
        let stream_port = match basis {
            Some(b) => PortSpec::identified_stream(stream_id, PortRole::FlowIn, b),
            None => PortSpec::stream(stream_id, PortRole::FlowIn, carried),
        }
        .map_err(|_| ProcessComponentError::Invalid("invalid reaction volume stream port"))?;
        let heat_port = PortSpec::heat(
            StableId::new("heat").expect("static port id heat"),
            PortRole::FlowIn,
        )
        .map_err(|_| ProcessComponentError::Invalid("invalid reaction volume heat port"))?;

        Ok(Self {
            volume_m3,
            reference_temperature_k,
            temperature_range_k,
            minimum_mass_kg,
            species_count: n,
            reaction_count: r_cnt,
            species: sp_arr,
            r_spec_j_kg_k: r_spec,
            reactions: rxn_arr,
            ports: [stream_port, heat_port],
        })
    }

    /// Number of active chemical species.
    #[must_use]
    pub const fn species_count(&self) -> usize {
        self.species_count
    }

    /// Construct a validated state from explicit species masses `masses_kg` and
    /// initial temperature `temperature_k`.
    ///
    /// # Errors
    /// Refuses wrong slice length, negative species mass, total mass below
    /// `minimum_mass_kg`, or temperature outside `temperature_range_k`.
    pub fn state_at(
        &self,
        masses_kg: &[f64],
        temperature_k: f64,
    ) -> Result<ReactionVolumeState, ProcessComponentError> {
        if masses_kg.len() != self.species_count {
            return Err(ProcessComponentError::Invalid(
                "masses_kg length must equal species_count",
            ));
        }
        if !temperature_k.is_finite()
            || temperature_k < self.temperature_range_k[0]
            || temperature_k > self.temperature_range_k[1]
        {
            return Err(ProcessComponentError::Invalid(
                "initial reactor temperature outside admitted range",
            ));
        }
        let mut species_mass_kg = [0.0; MAX_PROCESS_SPECIES];
        let mut total_m = 0.0;
        let mut u_j = 0.0;
        let dt_ref = temperature_k - self.reference_temperature_k;
        for (k, &m) in masses_kg.iter().enumerate() {
            check_non_negative(m, "species mass_kg")?;
            species_mass_kg[k] = m;
            total_m += m;
            u_j += m * (self.species[k].u_form_j_kg + self.species[k].cv_j_kg_k * dt_ref);
        }
        if total_m <= self.minimum_mass_kg || !u_j.is_finite() {
            return Err(ProcessComponentError::Invalid(
                "reactor total mass must exceed minimum_mass_kg",
            ));
        }
        Ok(ReactionVolumeState {
            species_mass_kg,
            internal_energy_j: u_j,
        })
    }

    /// Recover `(temperature_k, pressure_pa, specific_enthalpy_j_kg, total_mass_kg)`
    /// from `(masses, internal_energy_j)`.
    fn thermo_of(
        &self,
        masses: &[f64; MAX_PROCESS_SPECIES],
        internal_energy_j: f64,
    ) -> Result<(f64, f64, f64, f64), ProcessComponentError> {
        if !internal_energy_j.is_finite() {
            return Err(ProcessComponentError::Invalid(
                "non-finite reactor internal energy",
            ));
        }
        let mut m_tot = 0.0;
        let mut cv_tot = 0.0;
        let mut u_form_tot = 0.0;
        let mut r_tot = 0.0;
        for k in 0..self.species_count {
            let m = masses[k];
            if !(m.is_finite() && m >= 0.0) {
                return Err(ProcessComponentError::Invalid("invalid species mass"));
            }
            m_tot += m;
            cv_tot += m * self.species[k].cv_j_kg_k;
            u_form_tot += m * self.species[k].u_form_j_kg;
            r_tot += m * self.r_spec_j_kg_k[k];
        }
        if !(m_tot > self.minimum_mass_kg && cv_tot > 0.0 && r_tot > 0.0) {
            return Err(ProcessComponentError::Invalid(
                "reactor mass below minimum_mass_kg",
            ));
        }
        let temp_k = self.reference_temperature_k + (internal_energy_j - u_form_tot) / cv_tot;
        if !(temp_k.is_finite()
            && temp_k >= self.temperature_range_k[0]
            && temp_k <= self.temperature_range_k[1])
        {
            return Err(ProcessComponentError::Invalid(
                "reactor temperature outside admitted range",
            ));
        }
        let pressure_pa = (r_tot * temp_k) / self.volume_m3;
        let h_j_kg = (internal_energy_j + pressure_pa * self.volume_m3) / m_tot;
        if !(pressure_pa.is_finite() && h_j_kg.is_finite()) {
            return Err(ProcessComponentError::Invalid(
                "non-finite reactor pressure or enthalpy",
            ));
        }
        Ok((temp_k, pressure_pa, h_j_kg, m_tot))
    }

    /// Temperature [K] of `state`.
    ///
    /// # Errors
    /// Returns [`ProcessComponentError::Invalid`] if `state` is out of range.
    pub fn temperature_k(&self, state: &ReactionVolumeState) -> Result<f64, ProcessComponentError> {
        Ok(self.thermo_of(&state.species_mass_kg, state.internal_energy_j)?.0)
    }

    /// Pressure [Pa] of `state`.
    ///
    /// # Errors
    /// Returns [`ProcessComponentError::Invalid`] if `state` is out of range.
    pub fn pressure_pa(&self, state: &ReactionVolumeState) -> Result<f64, ProcessComponentError> {
        Ok(self.thermo_of(&state.species_mass_kg, state.internal_energy_j)?.1)
    }

    /// Exact conserved atomic mole inventory `[mol]` for each element `0..MAX_ELEMENTS`.
    #[must_use]
    pub fn element_moles(&self, state: &ReactionVolumeState) -> [f64; MAX_ELEMENTS] {
        let mut elems = [0.0; MAX_ELEMENTS];
        for k in 0..self.species_count {
            let n_k = state.species_mass_kg[k] / self.species[k].molar_mass_kg_mol;
            for (e, elem) in elems.iter_mut().enumerate() {
                *elem += n_k * f64::from(self.species[k].element_atoms[e]);
            }
        }
        elems
    }

    /// Evaluate molar reaction rates `w_r [mol/(m³·s)]` and partial derivatives
    /// `(dw_r / dm_mid_k, dw_r / dT_mid)` at midpoint `(m_mid, T_mid)`.
    fn reaction_rates_and_partials(
        &self,
        m_mid: &[f64; MAX_PROCESS_SPECIES],
        t_mid: f64,
    ) -> (
        [f64; MAX_REACTIONS],
        [[f64; MAX_PROCESS_SPECIES]; MAX_REACTIONS],
        [f64; MAX_REACTIONS],
    ) {
        let mut c_mid = [0.0; MAX_PROCESS_SPECIES];
        for k in 0..self.species_count {
            c_mid[k] = (m_mid[k] / (self.species[k].molar_mass_kg_mol * self.volume_m3)).max(0.0);
        }
        let inv_t = 1.0 / t_mid;
        let inv_t2 = inv_t * inv_t;

        let mut w = [0.0; MAX_REACTIONS];
        let mut dw_dm = [[0.0; MAX_PROCESS_SPECIES]; MAX_REACTIONS];
        let mut dw_dt = [0.0; MAX_REACTIONS];

        for r in 0..self.reaction_count {
            let rxn = &self.reactions[r];
            let kf = if rxn.arrhenius_a_f > 0.0 {
                rxn.arrhenius_a_f * det::exp(-rxn.activation_temp_f_k * inv_t)
            } else {
                0.0
            };
            let kr = if rxn.arrhenius_a_r > 0.0 {
                rxn.arrhenius_a_r * det::exp(-rxn.activation_temp_r_k * inv_t)
            } else {
                0.0
            };

            let mut prod_f = 1.0;
            let mut prod_r = 1.0;
            for k in 0..self.species_count {
                prod_f *= int_pow(c_mid[k], rxn.forward_order[k]);
                prod_r *= int_pow(c_mid[k], rxn.reverse_order[k]);
            }
            let rf = kf * prod_f;
            let rr = kr * prod_r;
            w[r] = rf - rr;

            let dkf_dt = kf * rxn.activation_temp_f_k * inv_t2;
            let dkr_dt = kr * rxn.activation_temp_r_k * inv_t2;
            dw_dt[r] = dkf_dt * prod_f - dkr_dt * prod_r;

            for k in 0..self.species_count {
                let dc_dm = 1.0 / (self.species[k].molar_mass_kg_mol * self.volume_m3);
                let mut d_rf = 0.0;
                if rxn.forward_order[k] > 0 {
                    let mut p = kf * f64::from(rxn.forward_order[k])
                        * int_pow(c_mid[k], rxn.forward_order[k] - 1);
                    for j in 0..self.species_count {
                        if j != k {
                            p *= int_pow(c_mid[j], rxn.forward_order[j]);
                        }
                    }
                    d_rf = p * dc_dm;
                }
                let mut d_rr = 0.0;
                if rxn.reverse_order[k] > 0 {
                    let mut p = kr * f64::from(rxn.reverse_order[k])
                        * int_pow(c_mid[k], rxn.reverse_order[k] - 1);
                    for j in 0..self.species_count {
                        if j != k {
                            p *= int_pow(c_mid[j], rxn.reverse_order[j]);
                        }
                    }
                    d_rr = p * dc_dm;
                }
                dw_dm[r][k] = d_rf - d_rr;
            }
        }
        (w, dw_dm, dw_dt)
    }

    /// Solve implicit midpoint extents `xi` [mol] and return
    /// `(new_state, outputs, xi, residual_norm)` or `None` if step must shorten.
    #[allow(clippy::type_complexity)]
    fn solve_step(
        &self,
        old: &ReactionVolumeState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<
        Option<(
            ReactionVolumeState,
            [f64; MAX_PROCESS_SPECIES + 2],
            [f64; MAX_REACTIONS],
            f64,
        )>,
        ProcessComponentError,
    > {
        let n = self.species_count;
        let carried = n - 1;
        let mdot_in = inputs[STREAM_MASS_RATE];
        let hdot_in = inputs[STREAM_ENTHALPY_RATE];
        let q_in = inputs[STREAM_CARRIED + carried];

        let mut m_stream = [0.0; MAX_PROCESS_SPECIES];
        let mut sum_carried_rate = 0.0;
        for k in 0..carried {
            let rate = inputs[STREAM_CARRIED + k];
            sum_carried_rate += rate;
            m_stream[k] = old.species_mass_kg[k] + dt_s * rate;
        }
        m_stream[n - 1] = old.species_mass_kg[n - 1] + dt_s * (mdot_in - sum_carried_rate);

        let m_tot_new: f64 = m_stream[..n].iter().sum();
        if !m_tot_new.is_finite() || m_tot_new <= self.minimum_mass_kg {
            return Ok(None);
        }
        let u_new = old.internal_energy_j + dt_s * (hdot_in + q_in);
        if !u_new.is_finite() {
            return Ok(None);
        }
        let u_mid = 0.5 * (old.internal_energy_j + u_new);

        let (t_old, p_old, h_old, m_tot_old) =
            self.thermo_of(&old.species_mass_kg, old.internal_energy_j)?;

        // Implicit midpoint Newton solve for reaction extents xi [mol]:
        //   F_r(xi) = xi_r - dt_s * V * w_r(m_mid(xi), T_mid(xi)) = 0
        let mut xi = [0.0; MAX_REACTIONS];
        let mut last_res = f64::INFINITY;
        let mut converged = false;

        for _iter in 0..30 {
            let mut m_new = m_stream;
            let mut m_mid = [0.0; MAX_PROCESS_SPECIES];
            let mut positive_ok = true;
            for k in 0..n {
                let mut dm = 0.0;
                for (r, &xi_r) in xi.iter().enumerate().take(self.reaction_count) {
                    dm += f64::from(self.reactions[r].stoich_nu[k])
                        * self.species[k].molar_mass_kg_mol
                        * xi_r;
                }
                m_new[k] += dm;
                m_mid[k] = 0.5 * (old.species_mass_kg[k] + m_new[k]);
                if !(m_new[k].is_finite() && m_mid[k] >= -1.0e-15) {
                    positive_ok = false;
                }
            }
            if !positive_ok {
                return Ok(None);
            }
            let Ok((t_mid, _, _, _)) = self.thermo_of(&m_mid, u_mid) else {
                return Ok(None);
            };
            let (w, dw_dm, dw_dt) = self.reaction_rates_and_partials(&m_mid, t_mid);

            let mut f = [0.0; MAX_REACTIONS];
            let mut max_f = 0.0_f64;
            let mut scale = 1.0_f64;
            for r in 0..self.reaction_count {
                let rhs = dt_s * self.volume_m3 * w[r];
                f[r] = xi[r] - rhs;
                max_f = max_f.max(f[r].abs());
                scale = scale.max(xi[r].abs()).max(rhs.abs());
            }
            last_res = max_f;
            if max_f <= 1.0e-13 * scale {
                converged = true;
                break;
            }

            // Compute dT_mid / dm_mid_k
            let mut cv_mid = 0.0;
            for k in 0..n {
                cv_mid += m_mid[k] * self.species[k].cv_j_kg_k;
            }
            let dt_ref_mid = t_mid - self.reference_temperature_k;
            let mut dt_dm = [0.0; MAX_PROCESS_SPECIES];
            for k in 0..n {
                dt_dm[k] =
                    -(self.species[k].u_form_j_kg + self.species[k].cv_j_kg_k * dt_ref_mid)
                        / cv_mid;
            }

            // Assemble dF_r / dxi_q
            let mut jac = [[0.0; MAX_REACTIONS]; MAX_REACTIONS];
            let mut rhs_vec = [0.0; MAX_REACTIONS];
            for r in 0..self.reaction_count {
                rhs_vec[r] = -f[r];
                for q in 0..self.reaction_count {
                    let mut dw_dxi = 0.0;
                    for k in 0..n {
                        let dm_mid_dxi = 0.5
                            * f64::from(self.reactions[q].stoich_nu[k])
                            * self.species[k].molar_mass_kg_mol;
                        dw_dxi += (dw_dm[r][k] + dw_dt[r] * dt_dm[k]) * dm_mid_dxi;
                    }
                    jac[r][q] = (if r == q { 1.0 } else { 0.0 }) - dt_s * self.volume_m3 * dw_dxi;
                }
            }
            let Some(delta) = solve_small_linear(self.reaction_count, &mut jac, &mut rhs_vec) else {
                return Ok(None);
            };
            // Backtrack damping if update drives any species negative or temperature out of range.
            let mut alpha = 1.0;
            let mut accepted = false;
            for _ in 0..8 {
                let mut xi_try = xi;
                for r in 0..self.reaction_count {
                    xi_try[r] += alpha * delta[r];
                }
                let mut ok = true;
                let mut m_mid_try = [0.0; MAX_PROCESS_SPECIES];
                for k in 0..n {
                    let mut m_try = m_stream[k];
                    for (r, &xi_r) in xi_try.iter().enumerate().take(self.reaction_count) {
                        m_try += f64::from(self.reactions[r].stoich_nu[k])
                            * self.species[k].molar_mass_kg_mol
                            * xi_r;
                    }
                    m_mid_try[k] = 0.5 * (old.species_mass_kg[k] + m_try);
                    if !(m_try.is_finite() && m_try >= -1.0e-14 && m_mid_try[k] >= 0.0) {
                        ok = false;
                        break;
                    }
                }
                if ok && self.thermo_of(&m_mid_try, u_mid).is_ok() {
                    xi = xi_try;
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

        let mut new_masses = m_stream;
        for k in 0..n {
            for (r, &xi_r) in xi.iter().enumerate().take(self.reaction_count) {
                new_masses[k] += f64::from(self.reactions[r].stoich_nu[k])
                    * self.species[k].molar_mass_kg_mol
                    * xi_r;
            }
            if new_masses[k] < -1.0e-14 {
                return Ok(None);
            }
            if new_masses[k] < 0.0 {
                new_masses[k] = 0.0;
            }
        }
        let Ok((t_new, p_new, h_new, m_tot_after)) = self.thermo_of(&new_masses, u_new) else {
            return Ok(None);
        };

        let mut out = [0.0; MAX_PROCESS_SPECIES + 2];
        out[STREAM_PRESSURE] = 0.5 * (p_old + p_new);
        out[STREAM_SPECIFIC_ENTHALPY] = 0.5 * (h_old + h_new);
        for k in 0..carried {
            out[STREAM_CARRIED + k] =
                0.5 * (old.species_mass_kg[k] / m_tot_old + new_masses[k] / m_tot_after);
        }
        out[STREAM_CARRIED + carried] = 0.5 * (t_old + t_new);

        let new_state = ReactionVolumeState {
            species_mass_kg: new_masses,
            internal_energy_j: u_new,
        };
        Ok(Some((new_state, out, xi, last_res)))
    }

    /// Compute exact analytical output Jacobian `dy_i / du_j` (`(N+2) x (N+2)`)
    /// via the implicit function theorem on stack arrays (zero allocation).
    fn exact_jacobian(
        &self,
        old: &ReactionVolumeState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<[[f64; MAX_PROCESS_SPECIES + 2]; MAX_PROCESS_SPECIES + 2], ProcessComponentError>
    {
        let n = self.species_count;
        let carried = n - 1;
        let dim = n + 2;
        let Some((new_state, _, _, _)) = self.solve_step(old, dt_s, inputs)? else {
            return Err(ProcessComponentError::Invalid(
                "cannot differentiate shortened ReactionVolume step",
            ));
        };

        let mut m_mid = [0.0; MAX_PROCESS_SPECIES];
        for k in 0..n {
            m_mid[k] = 0.5 * (old.species_mass_kg[k] + new_state.species_mass_kg[k]);
        }
        let u_mid = 0.5 * (old.internal_energy_j + new_state.internal_energy_j);
        let (t_mid, _, _, _) = self.thermo_of(&m_mid, u_mid)?;
        let (t_new, p_new, h_new, m_tot_new) =
            self.thermo_of(&new_state.species_mass_kg, new_state.internal_energy_j)?;
        let (_, dw_dm, dw_dt) = self.reaction_rates_and_partials(&m_mid, t_mid);

        // dT_mid / dm_mid_k and dT_mid / dU_mid
        let mut cv_mid = 0.0;
        for k in 0..n {
            cv_mid += m_mid[k] * self.species[k].cv_j_kg_k;
        }
        let dt_ref_mid = t_mid - self.reference_temperature_k;
        let mut dt_mid_dm_mid = [0.0; MAX_PROCESS_SPECIES];
        for k in 0..n {
            dt_mid_dm_mid[k] =
                -(self.species[k].u_form_j_kg + self.species[k].cv_j_kg_k * dt_ref_mid) / cv_mid;
        }
        let dt_mid_du_mid = 1.0 / cv_mid;

        // dF_r / dxi_q
        let mut df_dxi = [[0.0; MAX_REACTIONS]; MAX_REACTIONS];
        for r in 0..self.reaction_count {
            for q in 0..self.reaction_count {
                let mut dw_dxi = 0.0;
                for k in 0..n {
                    let dm_mid_dxi = 0.5
                        * f64::from(self.reactions[q].stoich_nu[k])
                        * self.species[k].molar_mass_kg_mol;
                    dw_dxi += (dw_dm[r][k] + dw_dt[r] * dt_mid_dm_mid[k]) * dm_mid_dxi;
                }
                df_dxi[r][q] = (if r == q { 1.0 } else { 0.0 }) - dt_s * self.volume_m3 * dw_dxi;
            }
        }

        // Endpoint partial derivatives at `new_state`:
        let mut cv_new = 0.0;
        let mut r_new = 0.0;
        for k in 0..n {
            cv_new += new_state.species_mass_kg[k] * self.species[k].cv_j_kg_k;
            r_new += new_state.species_mass_kg[k] * self.r_spec_j_kg_k[k];
        }
        let dt_ref_new = t_new - self.reference_temperature_k;

        let mut j_out = [[0.0; MAX_PROCESS_SPECIES + 2]; MAX_PROCESS_SPECIES + 2];
        for col in 0..dim {
            // Direct derivatives of m_stream and U_new wrt inputs[col]:
            let mut dm_stream = [0.0; MAX_PROCESS_SPECIES];
            let mut du_new = 0.0;
            if col == STREAM_MASS_RATE {
                dm_stream[n - 1] = dt_s;
            } else if col == STREAM_ENTHALPY_RATE || col == STREAM_CARRIED + carried {
                du_new = dt_s;
            } else {
                let k = col - STREAM_CARRIED;
                dm_stream[k] = dt_s;
                dm_stream[n - 1] = -dt_s;
            }

            // Solve (dF/dxi) * dxi = -(dF/du_col) = +dt * V * (dw/du_col)
            let mut rhs = [0.0; MAX_REACTIONS];
            for r in 0..self.reaction_count {
                let mut dw_du = dw_dt[r] * (dt_mid_du_mid * 0.5 * du_new);
                for k in 0..n {
                    dw_du += (dw_dm[r][k] + dw_dt[r] * dt_mid_dm_mid[k]) * (0.5 * dm_stream[k]);
                }
                rhs[r] = dt_s * self.volume_m3 * dw_du;
            }
            let mut a_copy = df_dxi;
            let Some(dxi) = solve_small_linear(self.reaction_count, &mut a_copy, &mut rhs) else {
                return Err(ProcessComponentError::Invalid(
                    "singular reaction Jacobian in PortTangent",
                ));
            };

            let mut dm_new = dm_stream;
            let mut dm_tot_new = 0.0;
            for k in 0..n {
                for (r, &dxi_r) in dxi.iter().enumerate().take(self.reaction_count) {
                    dm_new[k] += f64::from(self.reactions[r].stoich_nu[k])
                        * self.species[k].molar_mass_kg_mol
                        * dxi_r;
                }
                dm_tot_new += dm_new[k];
            }

            let mut dt_new = du_new / cv_new;
            let mut dr_new = 0.0;
            for k in 0..n {
                dt_new -= dm_new[k]
                    * (self.species[k].u_form_j_kg + self.species[k].cv_j_kg_k * dt_ref_new)
                    / cv_new;
                dr_new += dm_new[k] * self.r_spec_j_kg_k[k];
            }
            let dp_new = (dr_new * t_new + r_new * dt_new) / self.volume_m3;
            let dh_new = (du_new + dp_new * self.volume_m3 - h_new * dm_tot_new) / m_tot_new;

            j_out[STREAM_PRESSURE][col] = 0.5 * dp_new;
            j_out[STREAM_SPECIFIC_ENTHALPY][col] = 0.5 * dh_new;
            for k in 0..carried {
                let dy_new =
                    (dm_new[k] * m_tot_new - new_state.species_mass_kg[k] * dm_tot_new)
                        / (m_tot_new * m_tot_new);
                j_out[STREAM_CARRIED + k][col] = 0.5 * dy_new;
            }
            j_out[STREAM_CARRIED + carried][col] = 0.5 * dt_new;
        }
        let _ = p_new;
        Ok(j_out)
    }
}

impl Component for ReactionVolume {
    type State = ReactionVolumeState;
    type Error = ProcessComponentError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-gas::process_components::ReactionVolume",
        state_family: "reaction-volume-multicomponent-v1",
        schema_grammar: "species_mass_kg [f64; N] [kg]; internal_energy_j f64 [J]",
        codec_grammar: "u64 words: codec tag, species_count, N species_mass_kg bits, internal_energy_j bits",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        let _ = self.thermo_of(&state.species_mass_kg, state.internal_energy_j)?;
        Ok(state.internal_energy_j)
    }

    fn stored_mass_kg(&self, state: &Self::State) -> Result<Option<f64>, Self::Error> {
        let (_, _, _, m_tot) = self.thermo_of(&state.species_mass_kg, state.internal_energy_j)?;
        Ok(Some(m_tot))
    }

    fn stored_carried_quantity(
        &self,
        _state: &Self::State,
        _carried: usize,
    ) -> Result<Option<f64>, Self::Error> {
        // Individual reacting species transform internally while total mass and
        // atomic elements are conserved identically (audited via `stored_mass_kg`
        // and `element_moles`).
        Ok(None)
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
        if cx.checkpoint().is_err() {
            return Err(ProcessComponentError::Cancelled);
        }
        let dim = self.species_count + 2;
        if !(dt_s.is_finite() && dt_s > 0.0) || inputs.len() != dim || outputs.len() != dim {
            return Err(ProcessComponentError::Invalid(
                "invalid ReactionVolume step dimensions or dt_s",
            ));
        }
        if !inputs.iter().all(|v| v.is_finite()) {
            return Err(ProcessComponentError::Invalid(
                "non-finite ReactionVolume input",
            ));
        }
        let Some((new_state, out, _, residual)) = self.solve_step(old, dt_s, inputs)? else {
            return Ok(Proposal::Shorten { dt_s: 0.5 * dt_s });
        };

        *new = new_state;
        outputs.copy_from_slice(&out[..dim]);

        let hdot_in = inputs[STREAM_ENTHALPY_RATE];
        let q_in = inputs[dim - 1];
        let change_j = dt_s * (hdot_in + q_in);
        let scale = old
            .internal_energy_j
            .abs()
            .max(new_state.internal_energy_j.abs())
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
        words.push(REACTION_VOLUME_TAG);
        words.push(self.species_count as u64);
        for k in 0..self.species_count {
            words.push(state.species_mass_kg[k].to_bits());
        }
        words.push(state.internal_energy_j.to_bits());
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Self::State> {
        if words.len() != self.species_count + 3
            || words[0] != REACTION_VOLUME_TAG
            || words[1] != self.species_count as u64
        {
            return None;
        }
        let mut species_mass_kg = [0.0; MAX_PROCESS_SPECIES];
        for (k, slot) in species_mass_kg.iter_mut().enumerate().take(self.species_count) {
            *slot = f64::from_bits(words[2 + k]);
        }
        let internal_energy_j = f64::from_bits(words[2 + self.species_count]);
        let st = ReactionVolumeState {
            species_mass_kg,
            internal_energy_j,
        };
        self.thermo_of(&st.species_mass_kg, st.internal_energy_j)
            .ok()
            .map(|_| st)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(REACTION_VOLUME_TAG);
        words.push(self.volume_m3.to_bits());
        words.push(self.reference_temperature_k.to_bits());
        words.push(self.species_count as u64);
        words.push(self.reaction_count as u64);
        for k in 0..self.species_count {
            let sp = &self.species[k];
            words.push(sp.molar_mass_kg_mol.to_bits());
            words.push(sp.cv_j_kg_k.to_bits());
            words.push(sp.u_form_j_kg.to_bits());
        }
        for r in 0..self.reaction_count {
            let rxn = &self.reactions[r];
            words.push(rxn.arrhenius_a_f.to_bits());
            words.push(rxn.activation_temp_f_k.to_bits());
            words.push(rxn.arrhenius_a_r.to_bits());
            words.push(rxn.activation_temp_r_k.to_bits());
        }
    }
}

impl PortTangent for ReactionVolume {
    fn jvp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        if cx.checkpoint().is_err() {
            return Err(ProcessComponentError::Cancelled);
        }
        let dim = self.species_count + 2;
        if d_inputs.len() != dim || d_outputs.len() != dim {
            return Err(ProcessComponentError::Invalid(
                "ReactionVolume jvp length mismatch",
            ));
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
        if cx.checkpoint().is_err() {
            return Err(ProcessComponentError::Cancelled);
        }
        let dim = self.species_count + 2;
        if adj_outputs.len() != dim || adj_inputs.len() != dim {
            return Err(ProcessComponentError::Invalid(
                "ReactionVolume vjp length mismatch",
            ));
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

// ============================================================================
// 2. MembraneSeparator (Permselective Multicomponent Two-Stream Interface)
// ============================================================================

/// Per-species molar mass and membrane permeance in [`MembraneSeparator`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MembraneSpecies {
    /// Molar mass `M_k` [kg/mol].
    pub molar_mass_kg_mol: f64,
    /// Membrane mass permeance `P_k` [kg/(s·Pa)] (`>= 0.0`; `0.0` = impermeable).
    pub permeance_kg_s_pa: f64,
}

/// Stateless, zero-allocation permselective two-stream membrane separator
/// (`Component` v1 + analytical `PortTangent`).
///
/// Ports in order:
/// 0. `side_a` (`Carrier::Stream`, `PortRole::EffortIn`, `carried = N - 1`):
///    inputs `[p_a, h_a, y_{a,0}..y_{a,N-2}]`, outputs `[mdot_a, hdot_a, mdot_{a,0}..mdot_{a,N-2}]`.
/// 1. `side_b` (`Carrier::Stream`, `PortRole::EffortIn`, `carried = N - 1`):
///    inputs `[p_b, h_b, y_{b,0}..y_{b,N-2}]`, outputs `[mdot_b, hdot_b, mdot_{b,0}..mdot_{b,N-2}]`.
///
/// Each species `k` permeates down its partial-pressure gradient:
/// `J_k = P_k * (p_{a,k} - p_{b,k})` [kg/s], conserving mass (`mdot_a + mdot_b == 0`),
/// every species (`mdot_{a,k} + mdot_{b,k} == 0`), and total enthalpy
/// (`hdot_a + hdot_b == 0`), with non-negative permeation entropy generation.
#[derive(Debug, Clone)]
pub struct MembraneSeparator {
    species_count: usize,
    species: [MembraneSpecies; MAX_PROCESS_SPECIES],
    ports: [PortSpec; 2],
}

impl MembraneSeparator {
    /// Construct a validated permselective membrane for `2..=MAX_PROCESS_SPECIES` species.
    ///
    /// # Errors
    /// Refuses species counts outside `2..=8`, non-positive molar masses,
    /// negative permeances, or mismatched `StreamBasis` carried count.
    pub fn new(
        basis: Option<StreamBasis>,
        species: &[MembraneSpecies],
    ) -> Result<Self, ProcessComponentError> {
        let n = species.len();
        if !(2..=MAX_PROCESS_SPECIES).contains(&n) {
            return Err(ProcessComponentError::Invalid(
                "membrane separator requires 2..=8 species",
            ));
        }
        let carried = n - 1;
        if let Some(ref b) = basis
            && b.quantities().len() != carried
        {
            return Err(ProcessComponentError::Invalid(
                "membrane stream basis carried count must equal species_count - 1",
            ));
        }
        let mut sp_arr = [MembraneSpecies {
            molar_mass_kg_mol: 1.0,
            permeance_kg_s_pa: 0.0,
        }; MAX_PROCESS_SPECIES];
        for (i, sp) in species.iter().enumerate() {
            check_positive(sp.molar_mass_kg_mol, "molar_mass_kg_mol")?;
            check_non_negative(sp.permeance_kg_s_pa, "permeance_kg_s_pa")?;
            sp_arr[i] = *sp;
        }
        let make_port = |name: &'static str, b: Option<StreamBasis>| {
            let id = StableId::new(name).expect("static membrane port id");
            match b {
                Some(bs) => PortSpec::identified_stream(id, PortRole::EffortIn, bs),
                None => PortSpec::stream(id, PortRole::EffortIn, carried),
            }
            .map_err(|_| ProcessComponentError::Invalid("invalid membrane stream port"))
        };
        let pa = make_port("side_a", basis.clone())?;
        let pb = make_port("side_b", basis)?;
        Ok(Self {
            species_count: n,
            species: sp_arr,
            ports: [pa, pb],
        })
    }

    /// Evaluate partial pressures `p_k [Pa]` and their derivatives
    /// `(dp_k / dp, dp_k / dy_j)` for one stream side `[p, h, y_0..y_{N-2}]`.
    fn side_partial_pressures(
        &self,
        side: &[f64],
    ) -> Result<
        (
            [f64; MAX_PROCESS_SPECIES],
            [f64; MAX_PROCESS_SPECIES],
            [[f64; MAX_PROCESS_SPECIES]; MAX_PROCESS_SPECIES],
        ),
        ProcessComponentError,
    > {
        let n = self.species_count;
        let carried = n - 1;
        let p = side[STREAM_PRESSURE];
        if !(p.is_finite() && p >= 0.0) {
            return Err(ProcessComponentError::Invalid(
                "membrane stream pressure must be non-negative finite",
            ));
        }
        let mut y = [0.0; MAX_PROCESS_SPECIES];
        let mut sum_y = 0.0;
        for k in 0..carried {
            let yk = side[STREAM_CARRIED + k];
            if !(yk.is_finite() && yk >= -1.0e-12 && yk <= 1.0 + 1.0e-12) {
                return Err(ProcessComponentError::Invalid(
                    "membrane mass fraction out of [0, 1]",
                ));
            }
            y[k] = yk;
            sum_y += yk;
        }
        let y_last = 1.0 - sum_y;
        if y_last < -1.0e-12 {
            return Err(ProcessComponentError::Invalid(
                "membrane mass fractions sum above 1",
            ));
        }
        y[n - 1] = y_last;

        let mut inv_m = [0.0; MAX_PROCESS_SPECIES];
        let mut s_mol = 0.0;
        for k in 0..n {
            inv_m[k] = 1.0 / self.species[k].molar_mass_kg_mol;
            s_mol += y[k] * inv_m[k];
        }
        if !(s_mol.is_finite() && s_mol > 0.0) {
            return Err(ProcessComponentError::Invalid(
                "membrane mixture inverse molar mass must be positive",
            ));
        }

        let mut pk = [0.0; MAX_PROCESS_SPECIES];
        let mut xk = [0.0; MAX_PROCESS_SPECIES];
        let mut dpk_dy = [[0.0; MAX_PROCESS_SPECIES]; MAX_PROCESS_SPECIES];
        for k in 0..n {
            xk[k] = (y[k] * inv_m[k]) / s_mol;
            pk[k] = p * xk[k];
        }
        // Derivative wrt independent carried mass fraction y_j (j < n - 1),
        // remembering dy_{n-1}/dy_j = -1 and d(s_mol)/dy_j = inv_m[j] - inv_m[n-1].
        for j in 0..carried {
            let ds_dyj = inv_m[j] - inv_m[n - 1];
            for k in 0..n {
                let d_num = if k == j {
                    inv_m[k]
                } else if k == n - 1 {
                    -inv_m[k]
                } else {
                    0.0
                };
                let dxk_dyj = (d_num - xk[k] * ds_dyj) / s_mol;
                dpk_dy[k][j] = p * dxk_dyj;
            }
        }
        Ok((pk, xk, dpk_dy))
    }

    /// Evaluate fluxes `outputs` and exact Jacobian `dy_out / du_in`.
    #[allow(clippy::type_complexity)]
    fn eval_fluxes(
        &self,
        inputs: &[f64],
    ) -> Result<
        (
            [f64; 2 * (MAX_PROCESS_SPECIES + 1)],
            [[f64; 2 * (MAX_PROCESS_SPECIES + 1)]; 2 * (MAX_PROCESS_SPECIES + 1)],
            f64,
        ),
        ProcessComponentError,
    > {
        let n = self.species_count;
        let carried = n - 1;
        let w = n + 1; // width per stream port: [p, h, y_0..y_{n-2}]
        let side_a = &inputs[0..w];
        let side_b = &inputs[w..2 * w];
        let h_a = side_a[STREAM_SPECIFIC_ENTHALPY];
        let h_b = side_b[STREAM_SPECIFIC_ENTHALPY];
        let (pa, xa, dpa_dy) = self.side_partial_pressures(side_a)?;
        let (pb, xb, dpb_dy) = self.side_partial_pressures(side_b)?;

        let mut fluxes = [0.0; MAX_PROCESS_SPECIES];
        let mut mdot_a = 0.0;
        let mut hdot_a = 0.0;
        let mut s_rate_j_s_k = 0.0;

        for k in 0..n {
            let perm = self.species[k].permeance_kg_s_pa;
            let jk = perm * (pa[k] - pb[k]);
            fluxes[k] = jk;
            mdot_a += jk;
            let h_up = if jk >= 0.0 { h_a } else { h_b };
            hdot_a += jk * h_up;
            // Isothermal ideal-gas permeation entropy generation rate:
            //   (J_k / M_k) * R_u * ln(p_{a,k} / p_{b,k}) >= 0
            if jk.abs() > 0.0 && pa[k] > 1.0e-30 && pb[k] > 1.0e-30 {
                let s_k = (jk / self.species[k].molar_mass_kg_mol)
                    * UNIVERSAL_GAS_CONSTANT_J_MOL_K
                    * det::ln(pa[k] / pb[k]);
                if s_k.is_finite() && s_k > 0.0 {
                    s_rate_j_s_k += s_k;
                }
            }
        }

        let mut out = [0.0; 2 * (MAX_PROCESS_SPECIES + 1)];
        out[STREAM_MASS_RATE] = mdot_a;
        out[STREAM_ENTHALPY_RATE] = hdot_a;
        for k in 0..carried {
            out[STREAM_CARRIED + k] = fluxes[k];
        }
        // Exact conservation on side_b = -side_a
        for i in 0..w {
            out[w + i] = -out[i];
        }

        // Exact analytical Jacobian for side_a outputs (and negated for side_b):
        let mut jac = [[0.0; 2 * (MAX_PROCESS_SPECIES + 1)]; 2 * (MAX_PROCESS_SPECIES + 1)];
        for k in 0..n {
            let perm = self.species[k].permeance_kg_s_pa;
            let h_up = if fluxes[k] >= 0.0 { h_a } else { h_b };

            // dJ_k / dp_a and dJ_k / dp_b
            let dj_dpa = perm * xa[k];
            let dj_dpb = -perm * xb[k];
            jac[STREAM_MASS_RATE][STREAM_PRESSURE] += dj_dpa;
            jac[STREAM_MASS_RATE][w + STREAM_PRESSURE] += dj_dpb;
            jac[STREAM_ENTHALPY_RATE][STREAM_PRESSURE] += dj_dpa * h_up;
            jac[STREAM_ENTHALPY_RATE][w + STREAM_PRESSURE] += dj_dpb * h_up;
            if k < carried {
                jac[STREAM_CARRIED + k][STREAM_PRESSURE] += dj_dpa;
                jac[STREAM_CARRIED + k][w + STREAM_PRESSURE] += dj_dpb;
            }

            // d(hdot_a) / dh_a or dh_b
            if fluxes[k] >= 0.0 {
                jac[STREAM_ENTHALPY_RATE][STREAM_SPECIFIC_ENTHALPY] += fluxes[k];
            } else {
                jac[STREAM_ENTHALPY_RATE][w + STREAM_SPECIFIC_ENTHALPY] += fluxes[k];
            }

            // dJ_k / dy_{a,j} and dJ_k / dy_{b,j}
            for j in 0..carried {
                let dj_dya = perm * dpa_dy[k][j];
                let dj_dyb = -perm * dpb_dy[k][j];
                jac[STREAM_MASS_RATE][STREAM_CARRIED + j] += dj_dya;
                jac[STREAM_MASS_RATE][w + STREAM_CARRIED + j] += dj_dyb;
                jac[STREAM_ENTHALPY_RATE][STREAM_CARRIED + j] += dj_dya * h_up;
                jac[STREAM_ENTHALPY_RATE][w + STREAM_CARRIED + j] += dj_dyb * h_up;
                if k < carried {
                    jac[STREAM_CARRIED + k][STREAM_CARRIED + j] += dj_dya;
                    jac[STREAM_CARRIED + k][w + STREAM_CARRIED + j] += dj_dyb;
                }
            }
        }
        for row in 0..w {
            for col in 0..(2 * w) {
                jac[w + row][col] = -jac[row][col];
            }
        }
        Ok((out, jac, s_rate_j_s_k))
    }
}

impl Component for MembraneSeparator {
    type State = ();
    type Error = ProcessComponentError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-gas::process_components::MembraneSeparator",
        state_family: "membrane-separator-stateless-v1",
        schema_grammar: "stateless unit ()",
        codec_grammar: "one u64 word: codec tag",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, (): &()) -> Result<f64, Self::Error> {
        Ok(0.0)
    }

    fn stored_mass_kg(&self, (): &()) -> Result<Option<f64>, Self::Error> {
        Ok(Some(0.0))
    }

    fn stored_carried_quantity(
        &self,
        (): &(),
        carried: usize,
    ) -> Result<Option<f64>, Self::Error> {
        if carried < self.species_count - 1 {
            Ok(Some(0.0))
        } else {
            Ok(None)
        }
    }

    fn propose(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        (): &mut (),
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        if cx.checkpoint().is_err() {
            return Err(ProcessComponentError::Cancelled);
        }
        let dim = 2 * (self.species_count + 1);
        if !(dt_s.is_finite() && dt_s > 0.0) || inputs.len() != dim || outputs.len() != dim {
            return Err(ProcessComponentError::Invalid(
                "invalid MembraneSeparator step dimensions or dt_s",
            ));
        }
        if !inputs.iter().all(|v| v.is_finite()) {
            return Err(ProcessComponentError::Invalid(
                "non-finite MembraneSeparator input",
            ));
        }
        let (out, _, s_rate) = self.eval_fluxes(inputs)?;
        outputs.copy_from_slice(&out[..dim]);
        let h_scale = (dt_s * out[STREAM_ENTHALPY_RATE].abs()).max(1.0);
        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: (dt_s * s_rate).max(0.0),
            energy_tolerance_j: 128.0 * f64::EPSILON * h_scale,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }

    fn encode_state(&self, (): &(), words: &mut Vec<u64>) -> bool {
        words.push(MEMBRANE_SEPARATOR_TAG);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<()> {
        (words == [MEMBRANE_SEPARATOR_TAG]).then_some(())
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(MEMBRANE_SEPARATOR_TAG);
        words.push(self.species_count as u64);
        for k in 0..self.species_count {
            words.push(self.species[k].molar_mass_kg_mol.to_bits());
            words.push(self.species[k].permeance_kg_s_pa.to_bits());
        }
    }
}

impl PortTangent for MembraneSeparator {
    fn jvp(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        if cx.checkpoint().is_err() {
            return Err(ProcessComponentError::Cancelled);
        }
        let dim = 2 * (self.species_count + 1);
        if !(dt_s.is_finite() && dt_s > 0.0) || d_inputs.len() != dim || d_outputs.len() != dim {
            return Err(ProcessComponentError::Invalid(
                "MembraneSeparator jvp length mismatch",
            ));
        }
        let (_, jac, _) = self.eval_fluxes(inputs)?;
        for (row, out) in d_outputs.iter_mut().enumerate().take(dim) {
            let mut sum = 0.0;
            for (col, &di) in d_inputs.iter().enumerate().take(dim) {
                sum += jac[row][col] * di;
            }
            *out = sum;
        }
        Ok(())
    }

    fn vjp(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        adj_outputs: &[f64],
        adj_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        if cx.checkpoint().is_err() {
            return Err(ProcessComponentError::Cancelled);
        }
        let dim = 2 * (self.species_count + 1);
        if !(dt_s.is_finite() && dt_s > 0.0) || adj_outputs.len() != dim || adj_inputs.len() != dim
        {
            return Err(ProcessComponentError::Invalid(
                "MembraneSeparator vjp length mismatch",
            ));
        }
        let (_, jac, _) = self.eval_fluxes(inputs)?;
        for (col, out) in adj_inputs.iter_mut().enumerate().take(dim) {
            let mut sum = 0.0;
            for (row, &ao) in adj_outputs.iter().enumerate().take(dim) {
                sum += jac[row][col] * ao;
            }
            *out = sum;
        }
        Ok(())
    }
}
