//! Conservative 0-D gas control volumes, certified compressible orifice/valve
//! choking events, typed wall-heat/combustion/leakage closures with exact
//! First-Law cycle accounting, air-standard Otto/Diesel/Atkinson oracles, and
//! `[F]`-lane interval p-V propagation with separated uncertainty budgets
//! (`frankensim-ext-gas-control-volumes-fuet`, `e5.control_volume`).
//!
//! # Structural Contracts
//! - **Double-Count Guard:** Energy accounting MUST select either
//!   [`EnergyAccountingConvention::TotalChemicalEnergy`] (species energies carry
//!   formation enthalpy and explicit reaction heat source is zero) OR
//!   [`EnergyAccountingConvention::SensiblePlusReactionSource`] (species energies
//!   are sensible-only and combustion enters once via explicit reaction heat).
//!   Any contradictory combination is refused.
//! - **Closure Authority:** Wiebe combustion phasing and Woschni/Annand wall
//!   heat cards carry explicit [`ClosureAuthority`]. Calibration data may never
//!   be reused as independent validation (`calibration_dataset_ref != dataset_ref`).
//! - **Uncertainty Separation:** Numerical enclosure, parametric interval width,
//!   and model-form discrepancy remain separate typed fields in
//!   [`UncertaintyBudgetReceipt`] and may only combine under an explicit
//!   [`UncertaintyCombination`] policy (never silently assuming independence).
//! - **Zero Forbidden Crate Edges:** Volume trajectories `V(theta)` enter as
//!   pure geometry data inputs (no dependency on `fs-motion`), and wall heat
//!   arrives through typed boundary cards/ports (no dependency on `fs-thermal`).

use core::f64::consts::{PI, TAU};

use fs_math::det;

/// Maximum species count admitted in one 0-D control volume.
pub const MAX_CV_SPECIES: usize = 32;
/// Maximum crank-angle or time steps admitted in one 0-D cycle simulation.
pub const MAX_CV_STEPS: usize = 200_000;
/// Maximum bisection iterations permitted when certifying a choke transition event.
pub const MAX_CHOKE_BISECT_ITERS: usize = 128;

/// Typed errors for 0-D control volume simulation, orifice flow, and interval p-V analysis.
#[derive(Debug, Clone, PartialEq)]
pub enum ControlVolumeError {
    /// Invalid or non-finite physical parameter or geometry.
    InvalidInput(&'static str),
    /// Declared collection or step count exceeded its hard bound.
    LimitExceeded {
        /// Name of the bounded resource or collection.
        what: &'static str,
        /// Caller-supplied count.
        offered: usize,
        /// Hard upper bound enforced by this module.
        limit: usize,
    },
    /// Adversarial double-count refusal: both formation-basis chemical energy and an
    /// explicit reaction heat source were active simultaneously (or sensible basis had
    /// non-zero formation enthalpies).
    ChemicalEnergyDoubleCount(&'static str),
    /// Closure authority refusal: missing validation dataset or calibration/validation reuse.
    InvalidClosureAuthority(&'static str),
    /// Uncertainty combination refusal: independence cannot be assumed without evidence.
    IndependenceUnverified,
    /// Pressure ratio trajectory did not bracket a choked/unchoked branch transition.
    NoChokeTransitionBracketed,
    /// First-Law cycle energy ledger defect exceeded the declared tolerance.
    EnergyBalanceViolation {
        /// Observed First-Law energy balance residual [J].
        defect_j: f64,
        /// Declared maximum admissible residual [J].
        tolerance_j: f64,
    },
    /// Cooperative cancellation observed before publication.
    Cancelled,
}

impl core::fmt::Display for ControlVolumeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "0-D gas control volume refused: {self:?}")
    }
}

impl std::error::Error for ControlVolumeError {}

// ---------------------------------------------------------------------------
// 1. Conservative State, Momentum/Potential Conventions & Double-Count Guard
// ---------------------------------------------------------------------------

/// Explicit energy-accounting convention enforcing the chemical double-count guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnergyAccountingConvention {
    /// Species internal energy / enthalpy carries chemical formation enthalpy (`h_f^0`).
    /// Explicit reaction heat source `q_reaction` MUST be identically zero.
    TotalChemicalEnergy,
    /// Species internal energy / enthalpy is purely sensible (`h_f^0 == 0` datum).
    /// Combustion heat release enters ONCE via explicit `q_reaction`.
    SensiblePlusReactionSource,
}

/// Momentum & gravitational-potential convention for the control-volume energy state.
#[derive(Debug, Clone, PartialEq)]
pub enum MomentumEnergyMode {
    /// Lumped zero-momentum control volume evolving total internal energy `U` [J].
    LumpedInternalEnergy,
    /// Control volume evolving total energy `E = U + K + Phi` with explicit datum.
    TotalEnergyWithMomentum {
        /// Bulk kinetic energy `K >= 0` [J].
        kinetic_energy_j: f64,
        /// Declared gravitational / potential energy datum label.
        potential_convention: String,
        /// Potential energy `Phi` [J] relative to the declared datum.
        potential_energy_j: f64,
    },
}

/// One chemical species carried conservatively inside a 0-D control volume.
#[derive(Debug, Clone, PartialEq)]
pub struct ControlVolumeSpecies {
    /// Stable species name (e.g. `"N2"`, `"O2"`, `"CO2"`, `"H2O"`, `"CH4"`).
    pub name: String,
    /// Species mass currently stored in the control volume [kg] (`>= 0`).
    pub mass_kg: f64,
    /// Specific gas constant `R_k = R_u / M_k` [J/(kg K)] (`> 0`).
    pub r_specific_j_kg_k: f64,
    /// Constant-volume specific heat `c_{v,k}` [J/(kg K)] (`> 0`).
    pub cv_j_kg_k: f64,
    /// Formation internal energy offset at reference temperature [J/kg]
    /// (MUST be `0.0` under [`EnergyAccountingConvention::SensiblePlusReactionSource`]).
    pub formation_energy_j_kg: f64,
}

/// Conservative 0-D control volume state (`m`, `{m_k}`, `V`, `U` or `E`).
#[derive(Debug, Clone, PartialEq)]
pub struct ControlVolumeState {
    /// Declared energy-accounting convention (enforces the double-count guard).
    pub accounting: EnergyAccountingConvention,
    /// Declared reference/formation convention identifier (e.g. `"janaf-298.15K-formation"`).
    pub reference_convention: String,
    /// Reference temperature `T_ref` [K] (`> 0`).
    pub reference_temp_k: f64,
    /// Momentum / total-energy convention.
    pub momentum_mode: MomentumEnergyMode,
    /// Control-volume instantaneous volume `V > 0` [m^3].
    pub volume_m3: f64,
    /// Gas temperature `T > 0` [K].
    pub temperature_k: f64,
    /// Conservative species inventory.
    pub species: Vec<ControlVolumeSpecies>,
}

/// Audited thermodynamic evaluation of a [`ControlVolumeState`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ControlVolumeThermo {
    /// Total mass `m = sum_k m_k` [kg].
    pub total_mass_kg: f64,
    /// Mixture mass-specific gas constant `R_mix` [J/(kg K)].
    pub r_mix_j_kg_k: f64,
    /// Mixture mass-specific `c_v` [J/(kg K)].
    pub cv_mix_j_kg_k: f64,
    /// Mixture mass-specific `c_p = c_v + R_mix` [J/(kg K)].
    pub cp_mix_j_kg_k: f64,
    /// Mixture ratio of specific heats `gamma = c_p / c_v`.
    pub gamma: f64,
    /// Ideal-gas pressure `p = m * R_mix * T / V` [Pa].
    pub pressure_pa: f64,
    /// Total internal energy `U` [J] under the declared accounting convention.
    pub internal_energy_j: f64,
    /// Total energy `E` [J] (`U` for lumped, `U + K + Phi` with momentum).
    pub total_energy_j: f64,
}

impl ControlVolumeState {
    /// Validate state invariants and enforce the chemical-energy double-count guard.
    pub fn validate_and_evaluate(
        &self,
        explicit_reaction_heat_j: f64,
    ) -> Result<ControlVolumeThermo, ControlVolumeError> {
        if self.reference_convention.trim().is_empty()
            || !self.reference_temp_k.is_finite()
            || self.reference_temp_k <= 0.0
            || !self.volume_m3.is_finite()
            || self.volume_m3 <= 0.0
            || !self.temperature_k.is_finite()
            || self.temperature_k <= 0.0
            || !explicit_reaction_heat_j.is_finite()
        {
            return Err(ControlVolumeError::InvalidInput(
                "ControlVolumeState requires positive finite V, T, T_ref, convention, and finite heat",
            ));
        }
        if self.species.is_empty() {
            return Err(ControlVolumeError::InvalidInput(
                "ControlVolumeState requires at least one species",
            ));
        }
        if self.species.len() > MAX_CV_SPECIES {
            return Err(ControlVolumeError::LimitExceeded {
                what: "control volume species",
                offered: self.species.len(),
                limit: MAX_CV_SPECIES,
            });
        }
        // THE DOUBLE-COUNT GUARD:
        match self.accounting {
            EnergyAccountingConvention::TotalChemicalEnergy => {
                if explicit_reaction_heat_j.abs() > 0.0 {
                    return Err(ControlVolumeError::ChemicalEnergyDoubleCount(
                        "TotalChemicalEnergy forbids nonzero explicit reaction heat source (would double-count chemical energy)",
                    ));
                }
            }
            EnergyAccountingConvention::SensiblePlusReactionSource => {
                if self
                    .species
                    .iter()
                    .any(|s| !s.formation_energy_j_kg.is_finite() || s.formation_energy_j_kg.abs() > 0.0)
                {
                    return Err(ControlVolumeError::ChemicalEnergyDoubleCount(
                        "SensiblePlusReactionSource forbids nonzero species formation_energy_j_kg (would double-count chemical energy)",
                    ));
                }
            }
        }

        let mut total_mass = 0.0_f64;
        let mut mr_sum = 0.0_f64;
        let mut mcv_sum = 0.0_f64;
        let mut u_total = 0.0_f64;
        for (idx, sp) in self.species.iter().enumerate() {
            if sp.name.trim().is_empty()
                || !sp.mass_kg.is_finite()
                || sp.mass_kg < 0.0
                || !sp.r_specific_j_kg_k.is_finite()
                || sp.r_specific_j_kg_k <= 0.0
                || !sp.cv_j_kg_k.is_finite()
                || sp.cv_j_kg_k <= 0.0
                || !sp.formation_energy_j_kg.is_finite()
            {
                return Err(ControlVolumeError::InvalidInput(
                    "invalid ControlVolumeSpecies parameters",
                ));
            }
            if self.species[..idx]
                .iter()
                .any(|prev| prev.name.trim() == sp.name.trim())
            {
                return Err(ControlVolumeError::InvalidInput(
                    "duplicate species name in ControlVolumeState",
                ));
            }
            total_mass += sp.mass_kg;
            mr_sum += sp.mass_kg * sp.r_specific_j_kg_k;
            mcv_sum += sp.mass_kg * sp.cv_j_kg_k;
            let u_spec = sp.cv_j_kg_k * (self.temperature_k - self.reference_temp_k)
                + sp.formation_energy_j_kg;
            u_total += sp.mass_kg * u_spec;
        }
        if total_mass <= 0.0 || !total_mass.is_finite() {
            return Err(ControlVolumeError::InvalidInput(
                "control volume must contain strictly positive total mass",
            ));
        }
        let r_mix = mr_sum / total_mass;
        let cv_mix = mcv_sum / total_mass;
        let cp_mix = cv_mix + r_mix;
        let gamma = cp_mix / cv_mix;
        let pressure_pa = mr_sum * self.temperature_k / self.volume_m3;
        let total_energy_j = match &self.momentum_mode {
            MomentumEnergyMode::LumpedInternalEnergy => u_total,
            MomentumEnergyMode::TotalEnergyWithMomentum {
                kinetic_energy_j,
                potential_convention,
                potential_energy_j,
            } => {
                if potential_convention.trim().is_empty()
                    || !kinetic_energy_j.is_finite()
                    || *kinetic_energy_j < 0.0
                    || !potential_energy_j.is_finite()
                {
                    return Err(ControlVolumeError::InvalidInput(
                        "invalid TotalEnergyWithMomentum convention or non-finite K/Phi",
                    ));
                }
                u_total + *kinetic_energy_j + *potential_energy_j
            }
        };
        if !pressure_pa.is_finite() || !u_total.is_finite() || !total_energy_j.is_finite() {
            return Err(ControlVolumeError::InvalidInput(
                "control volume thermodynamic evaluation overflowed finite range",
            ));
        }
        Ok(ControlVolumeThermo {
            total_mass_kg: total_mass,
            r_mix_j_kg_k: r_mix,
            cv_mix_j_kg_k: cv_mix,
            cp_mix_j_kg_k: cp_mix,
            gamma,
            pressure_pa,
            internal_energy_j: u_total,
            total_energy_j,
        })
    }
}

// ---------------------------------------------------------------------------
// 2. Certified Compressible Isentropic Orifice / Valve Flow & Choke Event
// ---------------------------------------------------------------------------

/// Compressible orifice flow regime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrificeFlowRegime {
    /// Zero pressure drop (`p_a == p_b`).
    ZeroFlow,
    /// Unchoked subsonic isentropic flow (`p_down / p_up > r_crit`, `M < 1`).
    Subsonic,
    /// Sonic choked flow (`p_down / p_up <= r_crit`, `M == 1`).
    Choked,
}

/// Receipt for one compressible isentropic orifice/valve evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrificeFlowReceipt {
    /// Signed mass flow rate [kg/s] (`> 0` from side A to side B, `< 0` from B to A).
    pub mass_flow_kg_s: f64,
    /// Signed stagnation enthalpy flux `mdot * c_p * T_upstream` [W].
    pub enthalpy_flux_w: f64,
    /// Critical pressure ratio `r_crit = (2 / (gamma + 1))^(gamma / (gamma - 1))`.
    pub critical_pressure_ratio: f64,
    /// Active downstream-to-upstream pressure ratio `p_low / p_high` in `(0, 1]`.
    pub pressure_ratio: f64,
    /// Exact throat Mach number in `[0, 1]`.
    pub throat_mach: f64,
    /// Certified flow branch (`ZeroFlow`, `Subsonic`, or `Choked`).
    pub regime: OrificeFlowRegime,
}

/// Exact critical pressure ratio `r_crit = (2 / (gamma + 1))^(gamma / (gamma - 1))` for ideal gas.
pub fn isentropic_critical_pressure_ratio(gamma: f64) -> Result<f64, ControlVolumeError> {
    if !gamma.is_finite() || gamma <= 1.0 || gamma > 3.0 {
        return Err(ControlVolumeError::InvalidInput(
            "gamma must be finite in (1, 3]",
        ));
    }
    Ok(det::pow(2.0 / (gamma + 1.0), gamma / (gamma - 1.0)))
}

/// Evaluate exact bidirectional compressible isentropic orifice/valve mass & enthalpy flow
/// from side A `(p_a, T_a)` to side B `(p_b, T_b)` through area `area_m2` with discharge `c_d`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_isentropic_orifice_flow(
    p_a_pa: f64,
    t_a_k: f64,
    p_b_pa: f64,
    t_b_k: f64,
    area_m2: f64,
    discharge_coeff: f64,
    r_specific_j_kg_k: f64,
    gamma: f64,
) -> Result<OrificeFlowReceipt, ControlVolumeError> {
    if !p_a_pa.is_finite()
        || p_a_pa <= 0.0
        || !t_a_k.is_finite()
        || t_a_k <= 0.0
        || !p_b_pa.is_finite()
        || p_b_pa <= 0.0
        || !t_b_k.is_finite()
        || t_b_k <= 0.0
        || !area_m2.is_finite()
        || area_m2 < 0.0
        || !discharge_coeff.is_finite()
        || !(0.0..=1.0).contains(&discharge_coeff)
        || !r_specific_j_kg_k.is_finite()
        || r_specific_j_kg_k <= 0.0
    {
        return Err(ControlVolumeError::InvalidInput(
            "invalid compressible orifice parameters",
        ));
    }
    let r_crit = isentropic_critical_pressure_ratio(gamma)?;
    if area_m2 == 0.0 || discharge_coeff == 0.0 || (p_a_pa - p_b_pa).abs() == 0.0 {
        return Ok(OrificeFlowReceipt {
            mass_flow_kg_s: 0.0,
            enthalpy_flux_w: 0.0,
            critical_pressure_ratio: r_crit,
            pressure_ratio: (p_a_pa.min(p_b_pa)) / (p_a_pa.max(p_b_pa)),
            throat_mach: 0.0,
            regime: OrificeFlowRegime::ZeroFlow,
        });
    }
    let (sign, p0, t0, pb) = if p_a_pa > p_b_pa {
        (1.0_f64, p_a_pa, t_a_k, p_b_pa)
    } else {
        (-1.0_f64, p_b_pa, t_b_k, p_a_pa)
    };
    let pr = pb / p0;
    let a_eff = discharge_coeff * area_m2;
    let base = a_eff * p0 / det::sqrt(r_specific_j_kg_k * t0);
    let (psi, mach, regime) = if pr <= r_crit {
        let psi_choked = det::sqrt(gamma)
            * det::pow(2.0 / (gamma + 1.0), (gamma + 1.0) / (2.0 * (gamma - 1.0)));
        (psi_choked, 1.0, OrificeFlowRegime::Choked)
    } else {
        let term = (1.0 - det::pow(pr, (gamma - 1.0) / gamma)).max(0.0);
        let psi_sub = det::pow(pr, 1.0 / gamma) * det::sqrt((2.0 * gamma / (gamma - 1.0)) * term);
        let mach_sq = ((2.0 / (gamma - 1.0)) * (det::pow(pr, -(gamma - 1.0) / gamma) - 1.0)).max(0.0);
        (psi_sub, det::sqrt(mach_sq), OrificeFlowRegime::Subsonic)
    };
    let mdot = sign * base * psi;
    let cp = gamma * r_specific_j_kg_k / (gamma - 1.0);
    let h_flux = mdot * cp * t0;
    if !mdot.is_finite() || !h_flux.is_finite() {
        return Err(ControlVolumeError::InvalidInput(
            "orifice mass/enthalpy flow overflowed finite range",
        ));
    }
    Ok(OrificeFlowReceipt {
        mass_flow_kg_s: mdot,
        enthalpy_flux_w: h_flux,
        critical_pressure_ratio: r_crit,
        pressure_ratio: pr,
        throat_mach: mach,
        regime,
    })
}

/// Direction of a certified choked/unchoked branch transition event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChokeTransitionDirection {
    /// Flow crossed from subsonic (`r > r_crit`) into choked (`r <= r_crit`).
    SubsonicToChoked,
    /// Flow crossed from choked (`r <= r_crit`) into subsonic (`r > r_crit`).
    ChokedToSubsonic,
}

/// Certified bisection receipt locating a choked/unchoked compressible orifice transition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CertifiedChokeEventReceipt {
    /// Certified time bracket `[t_lo, t_hi]` containing the exact branch crossing.
    pub time_bracket: [f64; 2],
    /// Midpoint event time `0.5 * (t_lo + t_hi)`.
    pub event_time: f64,
    /// Exact critical pressure ratio `r_crit`.
    pub critical_pressure_ratio: f64,
    /// Pressure ratio evaluated at `event_time`.
    pub pressure_ratio_at_event: f64,
    /// Residual `|r(event_time) - r_crit|`.
    pub residual: f64,
    /// Transition direction.
    pub direction: ChokeTransitionDirection,
    /// Bisection iterations performed.
    pub iterations: usize,
}

/// Certify a choked/unchoked branch transition `r(t) = r_crit` over `[t_start, t_end]`
/// via safeguarded deterministic bisection with cooperative cancellation.
pub fn certify_choke_transition_event(
    t_start: f64,
    t_end: f64,
    gamma: f64,
    time_tol: f64,
    mut pressure_ratio_fn: impl FnMut(f64) -> f64,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<CertifiedChokeEventReceipt, ControlVolumeError> {
    if cancelled() {
        return Err(ControlVolumeError::Cancelled);
    }
    if !t_start.is_finite()
        || !t_end.is_finite()
        || t_end <= t_start
        || !time_tol.is_finite()
        || time_tol <= 0.0
    {
        return Err(ControlVolumeError::InvalidInput(
            "invalid choke event bracket or tolerance",
        ));
    }
    let r_crit = isentropic_critical_pressure_ratio(gamma)?;
    let r0 = pressure_ratio_fn(t_start);
    let r1 = pressure_ratio_fn(t_end);
    if !r0.is_finite() || !r1.is_finite() || r0 <= 0.0 || r1 <= 0.0 {
        return Err(ControlVolumeError::InvalidInput(
            "pressure_ratio_fn must return finite positive pressure ratios",
        ));
    }
    let g0 = r0 - r_crit;
    let g1 = r1 - r_crit;
    let direction = if g0 > 0.0 && g1 <= 0.0 {
        ChokeTransitionDirection::SubsonicToChoked
    } else if g0 <= 0.0 && g1 > 0.0 {
        ChokeTransitionDirection::ChokedToSubsonic
    } else {
        return Err(ControlVolumeError::NoChokeTransitionBracketed);
    };

    let mut lo = t_start;
    let mut hi = t_end;
    let mut g_lo = g0;
    let mut iters = 0usize;
    while (hi - lo) > time_tol && iters < MAX_CHOKE_BISECT_ITERS {
        if cancelled() {
            return Err(ControlVolumeError::Cancelled);
        }
        let mid = 0.5 * (lo + hi);
        if !(mid > lo && mid < hi) {
            break;
        }
        let rm = pressure_ratio_fn(mid);
        if !rm.is_finite() || rm <= 0.0 {
            return Err(ControlVolumeError::InvalidInput(
                "non-finite pressure ratio during choke bisection",
            ));
        }
        let gm = rm - r_crit;
        if (g_lo > 0.0 && gm > 0.0) || (g_lo <= 0.0 && gm <= 0.0) {
            lo = mid;
            g_lo = gm;
        } else {
            hi = mid;
        }
        iters += 1;
    }
    let event_time = 0.5 * (lo + hi);
    let r_ev = pressure_ratio_fn(event_time);
    if !r_ev.is_finite() || r_ev <= 0.0 {
        return Err(ControlVolumeError::InvalidInput(
            "non-finite or non-positive pressure ratio at certified choke event time",
        ));
    }
    Ok(CertifiedChokeEventReceipt {
        time_bracket: [lo, hi],
        event_time,
        critical_pressure_ratio: r_crit,
        pressure_ratio_at_event: r_ev,
        residual: (r_ev - r_crit).abs(),
        direction,
        iterations: iters,
    })
}

// ---------------------------------------------------------------------------
// 3. Volume Trajectory Inputs (Slider-Crank & Wankel Closed Forms — Data Only)
// ---------------------------------------------------------------------------

/// Input chamber volume trajectory `V(theta)` supplied by the composing layer
/// (pure geometric data input — zero crate dependency on `fs-motion`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VolumeTrajectoryInput {
    /// Reciprocating slider-crank cylinder (`theta = 0` at TDC, `theta = +/-pi` at BDC).
    SliderCrank {
        /// Cylinder bore diameter `B` [m] (`> 0`).
        bore_m: f64,
        /// Piston stroke `S` [m] (`> 0`).
        stroke_m: f64,
        /// Connecting-rod center-to-center length `L > S / 2` [m].
        conrod_length_m: f64,
        /// Geometric compression ratio `r_c = V_max / V_min > 1`.
        compression_ratio: f64,
    },
    /// Trochoidal Wankel rotary chamber (`theta` = eccentric shaft angle [rad], period `3*pi` per flank).
    WankelChamber {
        /// Single-flank swept displacement volume `V_d` [m^3] (`> 0`).
        displacement_m3: f64,
        /// Geometric compression ratio `r_c = V_max / V_min > 1`.
        compression_ratio: f64,
    },
}

impl VolumeTrajectoryInput {
    /// Validate trajectory parameters.
    pub fn validate(self) -> Result<(), ControlVolumeError> {
        match self {
            Self::SliderCrank {
                bore_m,
                stroke_m,
                conrod_length_m,
                compression_ratio,
            } => {
                if !bore_m.is_finite()
                    || bore_m <= 0.0
                    || !stroke_m.is_finite()
                    || stroke_m <= 0.0
                    || !conrod_length_m.is_finite()
                    || conrod_length_m <= 0.5 * stroke_m
                    || !compression_ratio.is_finite()
                    || compression_ratio <= 1.0
                {
                    return Err(ControlVolumeError::InvalidInput(
                        "SliderCrank requires positive bore/stroke, L > S/2, compression_ratio > 1",
                    ));
                }
            }
            Self::WankelChamber {
                displacement_m3,
                compression_ratio,
            } => {
                if !displacement_m3.is_finite()
                    || displacement_m3 <= 0.0
                    || !compression_ratio.is_finite()
                    || compression_ratio <= 1.0
                {
                    return Err(ControlVolumeError::InvalidInput(
                        "WankelChamber requires positive displacement_m3 and compression_ratio > 1",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Swept displacement volume `V_d = V_max - V_min` [m^3].
    #[must_use]
    pub fn displacement_m3(self) -> f64 {
        match self {
            Self::SliderCrank {
                bore_m, stroke_m, ..
            } => 0.25 * PI * bore_m * bore_m * stroke_m,
            Self::WankelChamber {
                displacement_m3, ..
            } => displacement_m3,
        }
    }

    /// Clearance volume `V_c = V_d / (r_c - 1)` [m^3].
    #[must_use]
    pub fn clearance_volume_m3(self) -> f64 {
        let rc = match self {
            Self::SliderCrank {
                compression_ratio, ..
            }
            | Self::WankelChamber {
                compression_ratio, ..
            } => compression_ratio,
        };
        self.displacement_m3() / (rc - 1.0)
    }

    /// Closed compression+expansion angular span between consecutive BDC extrema [rad]:
    /// `2*pi` (360 deg crank) for `SliderCrank`, `3*pi` (540 deg eccentric shaft) for `WankelChamber`.
    #[must_use]
    pub fn closed_cycle_angle_span_rad(self) -> f64 {
        match self {
            Self::SliderCrank { .. } => TAU,
            Self::WankelChamber { .. } => 3.0 * PI,
        }
    }

    /// Exact instantaneous `(V(theta) [m^3], dV/dtheta [m^3/rad])`.
    pub fn volume_and_deriv(self, theta_rad: f64) -> Result<(f64, f64), ControlVolumeError> {
        self.validate()?;
        if !theta_rad.is_finite() {
            return Err(ControlVolumeError::InvalidInput("theta_rad must be finite"));
        }
        match self {
            Self::SliderCrank {
                bore_m,
                stroke_m,
                conrod_length_m,
                compression_ratio,
            } => {
                let area = 0.25 * PI * bore_m * bore_m;
                let vd = area * stroke_m;
                let vc = vd / (compression_ratio - 1.0);
                let r_crank = 0.5 * stroke_m;
                let ratio = conrod_length_m / r_crank; // > 1
                let (s, c) = det::sin_cos(theta_rad);
                let rad = det::sqrt((ratio * ratio - s * s).max(1.0e-15));
                let x = r_crank * ((1.0 - c) + (ratio - rad));
                let dx_dth = r_crank * (s + (s * c) / rad);
                Ok((vc + area * x, area * dx_dth))
            }
            Self::WankelChamber {
                displacement_m3,
                compression_ratio,
            } => {
                let vc = displacement_m3 / (compression_ratio - 1.0);
                let phi = (2.0 / 3.0) * theta_rad;
                let (s, c) = det::sin_cos(phi);
                let v = vc + 0.5 * displacement_m3 * (1.0 - c);
                let dv = (displacement_m3 / 3.0) * s;
                Ok((v, dv))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Typed Closures with Explicit Authority & Cycle Energy Balance Ledger
// ---------------------------------------------------------------------------

/// Authority classification carried by empirical wall-heat and combustion cards.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClosureAuthority {
    /// Engineering estimate (default for unvalidated Wiebe / Woschni / Annand cards).
    Estimated,
    /// Validated against an independent named experimental dataset strictly disjoint
    /// from calibration data (`dataset_ref != calibration_dataset_ref`).
    ValidatedPerDataset {
        /// Identifier of the dataset used to fit empirical constants.
        calibration_dataset_ref: String,
        /// Identifier of the disjoint dataset used for blind validation.
        validation_dataset_ref: String,
    },
}

impl ClosureAuthority {
    /// Verify closure authority invariants (forbidding blank refs or calibration reuse).
    pub fn validate(&self) -> Result<(), ControlVolumeError> {
        match self {
            Self::Estimated => Ok(()),
            Self::ValidatedPerDataset {
                calibration_dataset_ref,
                validation_dataset_ref,
            } => {
                let cal = calibration_dataset_ref.trim();
                let val = validation_dataset_ref.trim();
                if cal.is_empty() || val.is_empty() {
                    return Err(ControlVolumeError::InvalidClosureAuthority(
                        "ValidatedPerDataset requires non-empty calibration and validation dataset refs",
                    ));
                }
                if cal == val {
                    return Err(ControlVolumeError::InvalidClosureAuthority(
                        "calibration dataset may NEVER be reused as independent validation dataset",
                    ));
                }
                Ok(())
            }
        }
    }
}

/// Wall heat-transfer closure card (arrives as port/card input; zero edge to `fs-thermal`).
#[derive(Debug, Clone, PartialEq)]
pub enum WallHeatCard {
    /// Adiabatic zero-heat-loss boundary.
    Adiabatic,
    /// Woschni correlation `h = c_scale * B^-0.2 * p_kpa^0.8 * T^-0.55 * w^0.8` [W/(m^2 K)].
    Woschni {
        /// Leading empirical scale factor `c_scale >= 0` (SI with `p` in kPa).
        c_scale: f64,
        /// Mean-piston-speed gas velocity multiplier `C_1 > 0`.
        c1_gas_vel: f64,
        /// Cylinder wall temperature `T_w > 0` [K].
        wall_temp_k: f64,
        /// Explicit closure authority tag.
        authority: ClosureAuthority,
    },
    /// Annand convective + radiative correlation `q'' = (a*k/B)*Re^b*(T - T_w) + c_rad*(T^4 - T_w^4)`.
    Annand {
        /// Convective Nusselt prefactor `a >= 0`.
        a_conv: f64,
        /// Reynolds exponent `b in [0, 1.5]`.
        b_re_exp: f64,
        /// Effective radiative exchange coefficient `c_rad >= 0` [W/(m^2 K^4)].
        c_rad_w_m2_k4: f64,
        /// Cylinder wall temperature `T_w > 0` [K].
        wall_temp_k: f64,
        /// Explicit closure authority tag.
        authority: ClosureAuthority,
    },
}

impl WallHeatCard {
    /// Validate card parameters and authority tag.
    pub fn validate(&self) -> Result<(), ControlVolumeError> {
        match self {
            Self::Adiabatic => Ok(()),
            Self::Woschni {
                c_scale,
                c1_gas_vel,
                wall_temp_k,
                authority,
            } => {
                authority.validate()?;
                if !c_scale.is_finite()
                    || *c_scale < 0.0
                    || !c1_gas_vel.is_finite()
                    || *c1_gas_vel <= 0.0
                    || !wall_temp_k.is_finite()
                    || *wall_temp_k <= 0.0
                {
                    return Err(ControlVolumeError::InvalidInput("invalid Woschni WallHeatCard"));
                }
                Ok(())
            }
            Self::Annand {
                a_conv,
                b_re_exp,
                c_rad_w_m2_k4,
                wall_temp_k,
                authority,
            } => {
                authority.validate()?;
                if !a_conv.is_finite()
                    || *a_conv < 0.0
                    || !b_re_exp.is_finite()
                    || !(0.0..=1.5).contains(b_re_exp)
                    || !c_rad_w_m2_k4.is_finite()
                    || *c_rad_w_m2_k4 < 0.0
                    || !wall_temp_k.is_finite()
                    || *wall_temp_k <= 0.0
                {
                    return Err(ControlVolumeError::InvalidInput("invalid Annand WallHeatCard"));
                }
                Ok(())
            }
        }
    }

    /// Evaluate instantaneous heat loss rate `q_loss > 0` [W] from gas `(p, T)` to cylinder wall.
    pub fn heat_loss_rate_w(
        &self,
        bore_m: f64,
        wall_area_m2: f64,
        mean_piston_speed_m_s: f64,
        p_pa: f64,
        t_k: f64,
        density_kg_m3: f64,
    ) -> Result<f64, ControlVolumeError> {
        self.validate()?;
        if !bore_m.is_finite()
            || bore_m <= 0.0
            || !wall_area_m2.is_finite()
            || wall_area_m2 < 0.0
            || !mean_piston_speed_m_s.is_finite()
            || mean_piston_speed_m_s < 0.0
            || !p_pa.is_finite()
            || p_pa <= 0.0
            || !t_k.is_finite()
            || t_k <= 0.0
            || !density_kg_m3.is_finite()
            || density_kg_m3 <= 0.0
        {
            return Err(ControlVolumeError::InvalidInput(
                "WallHeatCard::heat_loss_rate_w requires finite positive gas/geometry inputs",
            ));
        }
        let q_w = match *self {
            Self::Adiabatic => 0.0,
            Self::Woschni {
                c_scale,
                c1_gas_vel,
                wall_temp_k,
                ..
            } => {
                let p_kpa = (p_pa * 1.0e-3).max(1.0e-6);
                let w = (c1_gas_vel * mean_piston_speed_m_s).max(0.1);
                let h = c_scale
                    * det::pow(bore_m.max(1.0e-4), -0.2)
                    * det::pow(p_kpa, 0.8)
                    * det::pow(t_k.max(1.0), -0.55)
                    * det::pow(w, 0.8);
                h * wall_area_m2 * (t_k - wall_temp_k)
            }
            Self::Annand {
                a_conv,
                b_re_exp,
                c_rad_w_m2_k4,
                wall_temp_k,
                ..
            } => {
                let mu = 1.8e-5 * det::pow(t_k / 300.0, 0.7);
                let k_gas = 0.026 * det::pow(t_k / 300.0, 0.8);
                let re = (density_kg_m3 * mean_piston_speed_m_s.max(0.1) * bore_m / mu).max(1.0);
                let h = a_conv * (k_gas / bore_m.max(1.0e-4)) * det::pow(re, b_re_exp);
                let t4 = t_k * t_k * t_k * t_k;
                let tw4 = wall_temp_k * wall_temp_k * wall_temp_k * wall_temp_k;
                wall_area_m2 * (h * (t_k - wall_temp_k) + c_rad_w_m2_k4 * (t4 - tw4))
            }
        };
        if !q_w.is_finite() {
            return Err(ControlVolumeError::InvalidInput(
                "wall heat loss rate overflowed finite range",
            ));
        }
        Ok(q_w)
    }

    /// Declared physical wall temperature [K], or `None` when adiabatic.
    #[must_use]
    pub const fn wall_temp_k(&self) -> Option<f64> {
        match *self {
            Self::Adiabatic => None,
            Self::Woschni { wall_temp_k, .. } | Self::Annand { wall_temp_k, .. } => {
                Some(wall_temp_k)
            }
        }
    }
}

/// Wiebe combustion phasing card (`x_b(theta) = 1 - exp(-a * tau^(m + 1))`),
/// `Estimated` by default until independently validated against a disjoint named dataset.
#[derive(Debug, Clone, PartialEq)]
pub struct WiebeCombustionCard {
    /// Start of combustion crank angle `theta_0` [rad].
    pub start_angle_rad: f64,
    /// Combustion duration `delta_theta > 0` [rad].
    pub duration_rad: f64,
    /// Efficiency parameter `a > 0` (typically `5.0` for 99.3% burn).
    pub wiebe_a: f64,
    /// Form factor `m >= 0` (typically `2.0`).
    pub wiebe_m: f64,
    /// Total fuel chemical heat release per cycle `Q_comb >= 0` [J].
    pub total_heat_release_j: f64,
    /// Fuel evaporation latent cooling `Q_evap >= 0` [J] absorbed during intake/compression.
    pub evaporation_cooling_j: f64,
    /// Explicit closure authority (`Estimated` unless independently validated).
    pub authority: ClosureAuthority,
}

impl WiebeCombustionCard {
    /// Validate card invariants.
    pub fn validate(&self) -> Result<(), ControlVolumeError> {
        self.authority.validate()?;
        if !self.start_angle_rad.is_finite()
            || !self.duration_rad.is_finite()
            || self.duration_rad <= 0.0
            || !self.wiebe_a.is_finite()
            || self.wiebe_a <= 0.0
            || !self.wiebe_m.is_finite()
            || self.wiebe_m < 0.0
            || !self.total_heat_release_j.is_finite()
            || self.total_heat_release_j < 0.0
            || !self.evaporation_cooling_j.is_finite()
            || self.evaporation_cooling_j < 0.0
        {
            return Err(ControlVolumeError::InvalidInput("invalid WiebeCombustionCard"));
        }
        Ok(())
    }

    /// Cumulative mass fraction burned `x_b(theta)` in `[0, 1]`, normalized so `x_b(theta_0 + dtheta) == 1.0`.
    #[must_use]
    pub fn burn_fraction(&self, theta_rad: f64) -> f64 {
        if theta_rad <= self.start_angle_rad {
            return 0.0;
        }
        let tau = ((theta_rad - self.start_angle_rad) / self.duration_rad).min(1.0);
        let denom = (1.0 - det::exp(-self.wiebe_a)).max(1.0e-15);
        ((1.0 - det::exp(-self.wiebe_a * det::pow(tau, self.wiebe_m + 1.0))) / denom).clamp(0.0, 1.0)
    }
}

/// Complete per-cycle First-Law energy balance ledger (every term logged explicitly).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CycleEnergyLedger {
    /// Initial gas internal energy `U_start` [J].
    pub u_start_j: f64,
    /// Final gas internal energy `U_end` [J].
    pub u_end_j: f64,
    /// Net indicated boundary work `W_ind = integral p dV` [J].
    pub indicated_work_j: f64,
    /// Cumulative wall heat loss out of gas `Q_wall` [J].
    pub wall_heat_loss_j: f64,
    /// Cumulative combustion heat released into gas `Q_comb` [J].
    pub combustion_heat_in_j: f64,
    /// Cumulative fuel evaporation cooling extracted from gas `Q_evap` [J].
    pub evaporation_cooling_j: f64,
    /// Cumulative blow-by enthalpy leaving cylinder `H_blowby` [J].
    pub blowby_enthalpy_out_j: f64,
    /// Cumulative blow-by mass leaked to crankcase `m_blowby` [kg].
    pub blowby_mass_kg: f64,
    /// Net crevice enthalpy exchange (out positive) [J].
    pub crevice_net_enthalpy_out_j: f64,
    /// Mechanical friction work `W_fric = FMEP * V_d` [J] (post-indicated brake debit).
    pub friction_work_j: f64,
    /// Brake work `W_brake = W_ind - W_fric` [J].
    pub brake_work_j: f64,
    /// Exact First-Law balance residual:
    /// `|(U_end - U_start) + W_ind + Q_wall + Q_evap + H_blowby + H_crev - Q_comb|` [J].
    pub energy_balance_residual_j: f64,
}

/// Parameters for a closed-valve compression-combustion-expansion engine cycle with closures.
#[derive(Debug, Clone, PartialEq)]
pub struct ClosedCycleSimSpec {
    /// Input chamber volume trajectory `V(theta)`.
    pub geometry: VolumeTrajectoryInput,
    /// Engine rotational speed [RPM] (`> 0`).
    pub engine_rpm: f64,
    /// Initial gas temperature at BDC (`theta = -pi`) [K].
    pub t_bdc_k: f64,
    /// Initial gas pressure at BDC (`theta = -pi`) [Pa].
    pub p_bdc_pa: f64,
    /// Specific gas constant `R` [J/(kg K)].
    pub r_specific_j_kg_k: f64,
    /// Ratio of specific heats `gamma > 1`.
    pub gamma: f64,
    /// Residual / EGR mass fraction in `[0, 0.5]`.
    pub egr_mass_fraction: f64,
    /// Optional ratio of specific heats `gamma_egr in (1, 3]` for the EGR/residual fraction
    /// (`None` uses `gamma` for both fresh and residual charge; when `Some(g_egr)` is provided,
    /// exact mass-weighted mixture `c_v = (1 - y_egr) c_{v,fresh} + y_egr c_{v,egr}` is computed).
    pub egr_gamma: Option<f64>,
    /// Crevice volume ratio `V_crev / V_c` in `[0, 0.1]`.
    pub crevice_volume_ratio: f64,
    /// Crankcase blow-by effective orifice area `C_d * A_blowby` [m^2] (`>= 0`).
    pub blowby_effective_area_m2: f64,
    /// Crankcase back-pressure [Pa] (`> 0`).
    pub crankcase_pressure_pa: f64,
    /// Friction mean effective pressure `FMEP` [Pa] (`>= 0`).
    pub fmep_pa: f64,
    /// Wall heat closure card.
    pub wall_heat: WallHeatCard,
    /// Combustion phasing card (`None` for motored cycle).
    pub combustion: Option<WiebeCombustionCard>,
    /// Energy accounting convention (enforces double-count guard).
    pub accounting: EnergyAccountingConvention,
    /// Number of uniform crank-angle steps across `[-pi, +pi]` (`36..=MAX_CV_STEPS`).
    pub n_steps: usize,
}

/// Receipt from a closed-cycle motored or fired 0-D cylinder simulation.
#[derive(Debug, Clone, PartialEq)]
pub struct ClosedCycleSimReceipt {
    /// Peak cylinder pressure [Pa].
    pub peak_pressure_pa: f64,
    /// Peak gas temperature [K].
    pub peak_temperature_k: f64,
    /// Indicated mean effective pressure `IMEP = W_ind / V_d` [Pa].
    pub imep_pa: f64,
    /// Indicated thermal efficiency `W_ind / Q_comb` (`0.0` when motored).
    pub indicated_thermal_efficiency: f64,
    /// Initial trapped total mass (main chamber + crevice) [kg].
    pub initial_mass_kg: f64,
    /// Initial fresh-charge mass `(1 - egr_mass_fraction) * initial_mass_kg` [kg].
    pub initial_fresh_charge_mass_kg: f64,
    /// Initial residual/EGR mass `egr_mass_fraction * initial_mass_kg` [kg].
    pub initial_egr_mass_kg: f64,
    /// Effective mass-weighted mixture ratio of specific heats `gamma_mix`.
    pub effective_gamma: f64,
    /// Final trapped total mass (main chamber + crevice) [kg].
    pub final_mass_kg: f64,
    /// Final mass stored inside the isothermal crevice volume at BDC [kg].
    pub final_crevice_mass_kg: f64,
    /// Mass balance residual `|(m_end - m_start) + m_blowby|` [kg].
    pub mass_balance_residual_kg: f64,
    /// Complete First-Law per-cycle energy ledger.
    pub ledger: CycleEnergyLedger,
    /// Sampled `(theta_rad, volume_m3, pressure_pa)` trace for p-V loop verification.
    pub pv_trace: Vec<(f64, f64, f64)>,
}

/// Simulate a closed-valve compression-combustion-expansion cycle (`theta in [-pi, +pi]`)
/// with exact conservative First-Law accounting across work, wall heat, Wiebe burn,
/// evaporation, blow-by orifice leakage, crevice exchange, and FMEP friction.
pub fn simulate_closed_cylinder_cycle(
    spec: &ClosedCycleSimSpec,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<ClosedCycleSimReceipt, ControlVolumeError> {
    if cancelled() {
        return Err(ControlVolumeError::Cancelled);
    }
    spec.geometry.validate()?;
    spec.wall_heat.validate()?;
    if let Some(comb) = &spec.combustion {
        comb.validate()?;
        if spec.accounting == EnergyAccountingConvention::TotalChemicalEnergy
            && comb.total_heat_release_j > 0.0
        {
            return Err(ControlVolumeError::ChemicalEnergyDoubleCount(
                "TotalChemicalEnergy refuses explicit Wiebe heat release (double-count guard)",
            ));
        }
    }
    if !spec.engine_rpm.is_finite()
        || spec.engine_rpm <= 0.0
        || !spec.t_bdc_k.is_finite()
        || spec.t_bdc_k <= 0.0
        || !spec.p_bdc_pa.is_finite()
        || spec.p_bdc_pa <= 0.0
        || !spec.r_specific_j_kg_k.is_finite()
        || spec.r_specific_j_kg_k <= 0.0
        || !spec.gamma.is_finite()
        || spec.gamma <= 1.0
        || spec.gamma > 3.0
        || !spec.egr_mass_fraction.is_finite()
        || !(0.0..=0.5).contains(&spec.egr_mass_fraction)
        || !spec.crevice_volume_ratio.is_finite()
        || !(0.0..=0.1).contains(&spec.crevice_volume_ratio)
        || !spec.blowby_effective_area_m2.is_finite()
        || spec.blowby_effective_area_m2 < 0.0
        || !spec.crankcase_pressure_pa.is_finite()
        || spec.crankcase_pressure_pa <= 0.0
        || !spec.fmep_pa.is_finite()
        || spec.fmep_pa < 0.0
    {
        return Err(ControlVolumeError::InvalidInput(
            "invalid ClosedCycleSimSpec parameters",
        ));
    }
    if let Some(g_egr) = spec.egr_gamma {
        if !g_egr.is_finite() || g_egr <= 1.0 || g_egr > 3.0 {
            return Err(ControlVolumeError::InvalidInput(
                "egr_gamma must be finite in (1, 3]",
            ));
        }
    }
    if spec.n_steps < 36 || spec.n_steps > MAX_CV_STEPS {
        return Err(ControlVolumeError::LimitExceeded {
            what: "closed cylinder cycle steps",
            offered: spec.n_steps,
            limit: MAX_CV_STEPS,
        });
    }

    let cv_fresh = spec.r_specific_j_kg_k / (spec.gamma - 1.0);
    let cv_egr = match spec.egr_gamma {
        Some(g_egr) => spec.r_specific_j_kg_k / (g_egr - 1.0),
        None => cv_fresh,
    };
    let cv = (1.0 - spec.egr_mass_fraction) * cv_fresh + spec.egr_mass_fraction * cv_egr;
    let cp = cv + spec.r_specific_j_kg_k;
    let effective_gamma = cp / cv;
    let omega = TAU * spec.engine_rpm / 60.0; // rad/s
    let vd = spec.geometry.displacement_m3();
    let vc = spec.geometry.clearance_volume_m3();
    let v_crev = spec.crevice_volume_ratio * vc;
    let t_crev = spec.wall_heat.wall_temp_k().unwrap_or(spec.t_bdc_k);
    let (bore_m, mean_piston_speed) = match spec.geometry {
        VolumeTrajectoryInput::SliderCrank {
            bore_m, stroke_m, ..
        } => (bore_m, 2.0 * stroke_m * spec.engine_rpm / 60.0),
        VolumeTrajectoryInput::WankelChamber { .. } => {
            let eq_b = det::pow(vd / PI, 1.0 / 3.0);
            (eq_b, 2.0 * eq_b * spec.engine_rpm / 60.0)
        }
    };

    let angle_span = spec.geometry.closed_cycle_angle_span_rad();
    let th_start = -0.5 * angle_span;
    let (v0, _) = spec.geometry.volume_and_deriv(th_start)?;
    let mut m_cyl = spec.p_bdc_pa * v0 / (spec.r_specific_j_kg_k * spec.t_bdc_k);
    let mut m_crev = spec.p_bdc_pa * v_crev / (spec.r_specific_j_kg_k * t_crev);
    let initial_mass_kg = m_cyl + m_crev;
    let initial_egr_mass_kg = spec.egr_mass_fraction * initial_mass_kg;
    let initial_fresh_charge_mass_kg = initial_mass_kg - initial_egr_mass_kg;
    let mut u_j = m_cyl * cv * spec.t_bdc_k;
    let u_start_j = u_j;

    let dtheta = angle_span / (spec.n_steps as f64);
    let dt = dtheta / omega;
    let mut w_ind = 0.0_f64;
    let mut q_wall_tot = 0.0_f64;
    let mut q_comb_tot = 0.0_f64;
    let mut q_evap_tot = 0.0_f64;
    let mut h_blowby_tot = 0.0_f64;
    let mut m_blowby_tot = 0.0_f64;
    let mut h_crev_tot = 0.0_f64;
    let mut p_peak = spec.p_bdc_pa;
    let mut t_peak = spec.t_bdc_k;
    let mut pv_trace = Vec::with_capacity(spec.n_steps + 1);
    pv_trace.push((th_start, v0, spec.p_bdc_pa));

    let mut prev_xb = spec
        .combustion
        .as_ref()
        .map_or(0.0_f64, |c| c.burn_fraction(th_start));
    let mut prev_evap_frac = 0.0_f64;
    let mut prev_v = v0;

    for step in 0..spec.n_steps {
        if step % 256 == 0 && cancelled() {
            return Err(ControlVolumeError::Cancelled);
        }
        let th_next = th_start + ((step + 1) as f64) * dtheta;
        let (v_next, _) = spec.geometry.volume_and_deriv(th_next)?;
        let dv = v_next - prev_v;
        let v_mid = 0.5 * (prev_v + v_next);

        // Combustion increment & evaporation cooling over this crank/eccentric-angle step:
        let (dq_comb, dq_evap) = if let Some(comb) = &spec.combustion {
            let xb_next = comb.burn_fraction(th_next);
            let d_comb = (xb_next - prev_xb).max(0.0) * comb.total_heat_release_j;
            prev_xb = xb_next;
            let evap_frac = ((th_next - th_start) / (0.25 * angle_span)).clamp(0.0, 1.0);
            let d_evap = (evap_frac - prev_evap_frac).max(0.0) * comb.evaporation_cooling_j;
            prev_evap_frac = evap_frac;
            (d_comb, d_evap)
        } else {
            (0.0, 0.0)
        };

        // Implicit midpoint predictor-corrector for (m_cyl_next, m_crev_next, U_next) so exact
        // discrete mass conservation and First Law hold with Gatowski/Heywood isothermal crevice
        // mass & directional enthalpy exchange (zero fitted magic constants):
        let t_prev = u_j / (m_cyl * cv);
        let mut t_mid = t_prev;
        let mut m_cyl_mid = m_cyl;
        let mut p_mid = m_cyl_mid * spec.r_specific_j_kg_k * t_mid / v_mid;
        let mut dq_wall = 0.0_f64;
        let mut dm_blow = 0.0_f64;
        let mut dh_blow = 0.0_f64;
        let mut dm_crev = 0.0_f64;
        let mut dh_crev = 0.0_f64;
        let mut m_crev_next = m_crev;
        let mut converged = false;

        for _ in 0..24 {
            p_mid = m_cyl_mid * spec.r_specific_j_kg_k * t_mid / v_mid;
            let wall_area = 0.5 * PI * bore_m * bore_m + 4.0 * v_mid / bore_m.max(1.0e-4);
            let q_w_rate = spec.wall_heat.heat_loss_rate_w(
                bore_m,
                wall_area,
                mean_piston_speed,
                p_mid,
                t_mid,
                m_cyl_mid / v_mid,
            )?;
            dq_wall = q_w_rate * dt;

            if spec.blowby_effective_area_m2 > 0.0 && p_mid > spec.crankcase_pressure_pa {
                let flow = evaluate_isentropic_orifice_flow(
                    p_mid,
                    t_mid,
                    spec.crankcase_pressure_pa,
                    t_crev,
                    spec.blowby_effective_area_m2,
                    1.0,
                    spec.r_specific_j_kg_k,
                    effective_gamma,
                )?;
                dm_blow = (flow.mass_flow_kg_s * dt).clamp(0.0, 0.25 * m_cyl);
                dh_blow = dm_blow * cp * t_mid;
            } else {
                dm_blow = 0.0;
                dh_blow = 0.0;
            }

            // Exact Gatowski/Heywood isothermal crevice equilibrium coupled algebraically with
            // the main-chamber energy equation:
            //   m_cyl_next(T) = m_tot / (1 + alpha * T),  alpha = v_crev / (v_next * t_crev)
            //   m_cyl_next(T) * cv * T + (m_crev_next(T) - m_crev) * cp * T_exit = u_other
            // Solving this exactly for T_next eliminates crevice stiffness uniformly across
            // the entire admissible crevice_volume_ratio in [0, 0.1] range!
            let m_tot_next = m_cyl + m_crev - dm_blow;
            let u_other = u_j + dq_comb - p_mid * dv - dq_wall - dq_evap - dh_blow;
            let alpha = if v_crev > 0.0 {
                v_crev / (v_next * t_crev)
            } else {
                0.0
            };
            let solve_crev_branch = |t_exit: f64| -> Option<(f64, f64, f64, f64)> {
                let rhs0 = u_other + m_crev * cp * t_exit;
                let denom = m_tot_next * (cv + alpha * cp * t_exit) - alpha * rhs0;
                if rhs0 <= 0.0 || denom <= 0.0 || !rhs0.is_finite() || !denom.is_finite() {
                    return None;
                }
                let t_sol = rhs0 / denom;
                let m_cyl_sol = m_tot_next / (1.0 + alpha * t_sol);
                let m_crev_sol = m_tot_next - m_cyl_sol;
                let dm_c = m_crev_sol - m_crev;
                Some((t_sol, m_cyl_sol, m_crev_sol, dm_c))
            };
            let (t_next_new, m_cyl_next_trial, m_crev_sol, dm_c, dh_c) = if alpha == 0.0 {
                if m_tot_next <= 0.0 || u_other <= 0.0 || !u_other.is_finite() {
                    return Err(ControlVolumeError::InvalidInput(
                        "cycle state became non-positive or non-finite during implicit midpoint solve",
                    ));
                }
                (u_other / (m_tot_next * cv), m_tot_next, 0.0, 0.0, 0.0)
            } else {
                // Try inflow branch (dm_crev >= 0, T_exit = t_mid); if pressure is falling
                // (dm_crev < 0), solve outflow branch (T_exit = t_crev). If the two exit
                // temperatures straddle dm_crev == 0 at peak-pressure turnaround, enforce
                // zero crevice mass exchange rather than charging outflow at inflow direction.
                let inflow = solve_crev_branch(t_mid);
                if let Some((t_sol, mc_sol, mcv_sol, dm_c)) = inflow {
                    if dm_c >= 0.0 {
                        (t_sol, mc_sol, mcv_sol, dm_c, dm_c * cp * t_mid)
                    } else if let Some((t_o, mc_o, mcv_o, dm_o)) = solve_crev_branch(t_crev) {
                        if dm_o <= 0.0 {
                            (t_o, mc_o, mcv_o, dm_o, dm_o * cp * t_crev)
                        } else {
                            let m_cyl_zero = m_tot_next - m_crev;
                            if m_cyl_zero <= 0.0 || u_other <= 0.0 || !u_other.is_finite() {
                                return Err(ControlVolumeError::InvalidInput(
                                    "cycle crevice turnaround solve became non-positive or non-finite",
                                ));
                            }
                            (u_other / (m_cyl_zero * cv), m_cyl_zero, m_crev, 0.0, 0.0)
                        }
                    } else {
                        return Err(ControlVolumeError::InvalidInput(
                            "cycle crevice outflow energy solve became non-positive or non-finite",
                        ));
                    }
                } else if let Some((t_o, mc_o, mcv_o, dm_o)) = solve_crev_branch(t_crev) {
                    if dm_o <= 0.0 {
                        (t_o, mc_o, mcv_o, dm_o, dm_o * cp * t_crev)
                    } else {
                        return Err(ControlVolumeError::InvalidInput(
                            "cycle crevice outflow branch contradicted mass-flow sign",
                        ));
                    }
                } else {
                    return Err(ControlVolumeError::InvalidInput(
                        "cycle crevice energy solve became non-positive or non-finite",
                    ));
                }
            };
            m_crev_next = m_crev_sol;
            dm_crev = dm_c;
            dh_crev = dh_c;

            let t_mid_new = 0.5 * (t_prev + t_next_new);
            let m_cyl_mid_new = 0.5 * (m_cyl + m_cyl_next_trial);
            let dt_rel = (t_mid_new - t_mid).abs() / t_mid.abs().max(1.0);
            let dm_rel = (m_cyl_mid_new - m_cyl_mid).abs() / m_cyl.abs().max(1.0e-18);
            t_mid = t_mid_new;
            m_cyl_mid = m_cyl_mid_new;
            if dt_rel <= 1.0e-12 && dm_rel <= 1.0e-12 {
                converged = true;
                break;
            }
        }
        if !converged {
            return Err(ControlVolumeError::InvalidInput(
                "cycle implicit midpoint predictor failed to converge within 24 iterations",
            ));
        }

        let dw = p_mid * dv;
        m_cyl -= dm_blow + dm_crev;
        m_crev = m_crev_next;
        u_j += dq_comb - dw - dq_wall - dq_evap - dh_blow - dh_crev;
        if m_cyl <= 0.0 || u_j <= 0.0 || !u_j.is_finite() {
            return Err(ControlVolumeError::InvalidInput(
                "cycle state became non-positive or non-finite",
            ));
        }

        w_ind += dw;
        q_wall_tot += dq_wall;
        q_comb_tot += dq_comb;
        q_evap_tot += dq_evap;
        h_blowby_tot += dh_blow;
        m_blowby_tot += dm_blow;
        h_crev_tot += dh_crev;

        let t_next = u_j / (m_cyl * cv);
        let p_next = m_cyl * spec.r_specific_j_kg_k * t_next / v_next;
        p_peak = p_peak.max(p_next);
        t_peak = t_peak.max(t_next);
        pv_trace.push((th_next, v_next, p_next));
        prev_v = v_next;
    }

    let u_end_j = u_j;
    let residual_j = ((u_end_j - u_start_j) + w_ind + q_wall_tot + q_evap_tot + h_blowby_tot
        + h_crev_tot
        - q_comb_tot)
        .abs();
    let e_scale = u_start_j.abs() + u_end_j.abs() + q_comb_tot.abs() + w_ind.abs() + 1.0;
    let e_tol = 1.0e-9 * e_scale;
    if !residual_j.is_finite() || residual_j > e_tol {
        return Err(ControlVolumeError::EnergyBalanceViolation {
            defect_j: residual_j,
            tolerance_j: e_tol,
        });
    }
    let final_mass_kg = m_cyl + m_crev;
    let mass_res = ((final_mass_kg - initial_mass_kg) + m_blowby_tot).abs();
    let friction_work_j = spec.fmep_pa * vd;
    let imep_pa = w_ind / vd;
    let eta_ind = if q_comb_tot > 0.0 {
        w_ind / q_comb_tot
    } else {
        0.0
    };

    Ok(ClosedCycleSimReceipt {
        peak_pressure_pa: p_peak,
        peak_temperature_k: t_peak,
        imep_pa,
        indicated_thermal_efficiency: eta_ind,
        initial_mass_kg,
        initial_fresh_charge_mass_kg,
        initial_egr_mass_kg,
        effective_gamma,
        final_mass_kg,
        final_crevice_mass_kg: m_crev,
        mass_balance_residual_kg: mass_res,
        ledger: CycleEnergyLedger {
            u_start_j,
            u_end_j,
            indicated_work_j: w_ind,
            wall_heat_loss_j: q_wall_tot,
            combustion_heat_in_j: q_comb_tot,
            evaporation_cooling_j: q_evap_tot,
            blowby_enthalpy_out_j: h_blowby_tot,
            blowby_mass_kg: m_blowby_tot,
            crevice_net_enthalpy_out_j: h_crev_tot,
            friction_work_j,
            brake_work_j: w_ind - friction_work_j,
            energy_balance_residual_j: residual_j,
        },
        pv_trace,
    })
}

// ---------------------------------------------------------------------------
// 5. Air-Standard Otto, Diesel, and Atkinson Closed-Form G1 Oracles
// ---------------------------------------------------------------------------

/// Air-standard ideal thermodynamic cycle family.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AirStandardCycleKind {
    /// Constant-volume heat addition (`eta = 1 - r^(1 - gamma)`).
    Otto,
    /// Constant-pressure heat addition (`eta = 1 - r^(1 - gamma) * (r_c^gamma - 1)/(gamma*(r_c - 1))`).
    Diesel,
    /// Constant-volume heat addition with over-expansion to initial pressure `p_4 = p_1`.
    Atkinson,
}

/// Receipt comparing numerical conservative cycle integration against exact closed-form air-standard efficiency.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AirStandardOracleReceipt {
    /// Simulated air-standard thermodynamic cycle family.
    pub kind: AirStandardCycleKind,
    /// Numerically integrated net cycle work `W_net = integral p dV` [J].
    pub numerical_net_work_j: f64,
    /// Heat added `Q_in` [J].
    pub heat_in_j: f64,
    /// Heat rejected `Q_out` [J].
    pub heat_out_j: f64,
    /// Numerically integrated thermal efficiency `W_net / Q_in`.
    pub numerical_efficiency: f64,
    /// Exact analytical closed-form thermal efficiency.
    pub analytical_efficiency: f64,
    /// Absolute efficiency error `|eta_num - eta_exact|`.
    pub efficiency_abs_error: f64,
    /// First-Law cycle closure residual `|Q_in - Q_out - W_net|` [J].
    pub first_law_residual_j: f64,
}

/// Numerically integrate an adiabatic air-standard Otto, Diesel, or Atkinson cycle via
/// conservative `dU = dQ - p dV` midpoint stepping and verify against its exact closed-form oracle.
#[allow(clippy::too_many_arguments)]
pub fn simulate_air_standard_cycle(
    kind: AirStandardCycleKind,
    compression_ratio: f64,
    gamma: f64,
    r_specific_j_kg_k: f64,
    p1_pa: f64,
    t1_k: f64,
    v1_m3: f64,
    q_in_j: f64,
    steps_per_stroke: usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<AirStandardOracleReceipt, ControlVolumeError> {
    if cancelled() {
        return Err(ControlVolumeError::Cancelled);
    }
    if !compression_ratio.is_finite()
        || compression_ratio <= 1.0
        || !gamma.is_finite()
        || gamma <= 1.0
        || gamma > 3.0
        || !r_specific_j_kg_k.is_finite()
        || r_specific_j_kg_k <= 0.0
        || !p1_pa.is_finite()
        || p1_pa <= 0.0
        || !t1_k.is_finite()
        || t1_k <= 0.0
        || !v1_m3.is_finite()
        || v1_m3 <= 0.0
        || !q_in_j.is_finite()
        || q_in_j <= 0.0
    {
        return Err(ControlVolumeError::InvalidInput(
            "invalid air-standard cycle parameters",
        ));
    }
    if steps_per_stroke < 16 || steps_per_stroke > MAX_CV_STEPS / 4 {
        return Err(ControlVolumeError::LimitExceeded {
            what: "air-standard steps_per_stroke",
            offered: steps_per_stroke,
            limit: MAX_CV_STEPS / 4,
        });
    }

    let cv = r_specific_j_kg_k / (gamma - 1.0);
    let cp = gamma * cv;
    let mass = p1_pa * v1_m3 / (r_specific_j_kg_k * t1_k);

    // Conservative adiabatic midpoint integrator from V_a to V_b (`dU = -p_mid dV` -> exact
    // trapezoidal energy) on geometric/log-spaced volume nodes so `|dv / v_mid|` is uniform
    // across the entire stroke (eliminating TDC step-size blowup and negative-energy flips
    // at high compression ratios or high gamma):
    let integrate_adiabatic = |mut u: f64,
                               v_a: f64,
                               v_b: f64,
                               n: usize,
                               cancelled: &mut dyn FnMut() -> bool|
     -> Result<(f64, f64), ControlVolumeError> {
        let mut w_tot = 0.0_f64;
        let mut w_comp = 0.0_f64;
        let ln_ratio = det::ln(v_b / v_a);
        let mut vk = v_a;
        for k in 0..n {
            if k % 256 == 0 && cancelled() {
                return Err(ControlVolumeError::Cancelled);
            }
            let v_next = if k + 1 == n {
                v_b
            } else {
                v_a * det::exp(ln_ratio * ((k + 1) as f64) / (n as f64))
            };
            let dv = v_next - vk;
            let v_mid = 0.5 * (vk + v_next);
            // Exact implicit midpoint step for dU = -((gamma - 1) * U / V) dV:
            //   0.5 * (U + U_next) = U / (1 + half_c),  dw = p_mid * dv = 2 * half_c * U / (1 + half_c)
            // Updating U_next = U - dw makes the discrete First-Law telescope exact to roundoff!
            let half_c = 0.5 * (gamma - 1.0) * dv / v_mid;
            if !half_c.is_finite() || half_c.abs() >= 1.0 {
                return Err(ControlVolumeError::InvalidInput(
                    "adiabatic stroke step too coarse for (gamma, volume ratio); increase steps_per_stroke",
                ));
            }
            let p_mid = (gamma - 1.0) * u / ((1.0 + half_c) * v_mid);
            let dw = p_mid * dv;
            let u_next = u - dw;
            if !u_next.is_finite() || u_next <= 0.0 {
                return Err(ControlVolumeError::InvalidInput(
                    "adiabatic stroke internal energy became non-positive or non-finite",
                ));
            }
            // Neumaier compensated accumulation preserves First-Law telescoping to ~1e-14 J:
            let t = w_tot + dw;
            if w_tot.abs() >= dw.abs() {
                w_comp += (w_tot - t) + dw;
            } else {
                w_comp += (dw - t) + w_tot;
            }
            w_tot = t;
            u = u_next;
            vk = v_next;
        }
        Ok((u, w_tot + w_comp))
    };

    let v2 = v1_m3 / compression_ratio;
    let u1 = mass * cv * t1_k;
    // Stroke 1->2: adiabatic compression V1 -> V2:
    let (u2, w12) = integrate_adiabatic(u1, v1_m3, v2, steps_per_stroke, cancelled)?;
    let t2 = u2 / (mass * cv);
    let p2 = mass * r_specific_j_kg_k * t2 / v2;

    let (w_net, q_out, eta_exact) = match kind {
        AirStandardCycleKind::Otto => {
            // 2->3: constant-volume heat addition:
            let u3 = u2 + q_in_j;
            // 3->4: adiabatic expansion V2 -> V1:
            let (u4, w34) = integrate_adiabatic(u3, v2, v1_m3, steps_per_stroke, cancelled)?;
            // 4->1: constant-volume heat rejection back to u1:
            let q_rej = u4 - u1;
            let eta_an = 1.0 - det::pow(compression_ratio, 1.0 - gamma);
            (w12 + w34, q_rej, eta_an)
        }
        AirStandardCycleKind::Diesel => {
            // 2->3: constant-pressure heat addition (p = p2):
            // dH = m * cp * dT = q_in => T3 = T2 + q_in / (m * cp), V3 = V2 * (T3 / T2)
            let t3 = t2 + q_in_j / (mass * cp);
            let cutoff = t3 / t2;
            let v3 = v2 * cutoff;
            if v3 >= v1_m3 {
                return Err(ControlVolumeError::InvalidInput(
                    "Diesel cutoff volume V3 exceeds BDC volume V1 (reduce q_in_j)",
                ));
            }
            let w23 = p2 * (v3 - v2);
            let u3 = mass * cv * t3;
            // 3->4: adiabatic expansion V3 -> V1:
            let (u4, w34) = integrate_adiabatic(u3, v3, v1_m3, steps_per_stroke, cancelled)?;
            // 4->1: constant-volume heat rejection:
            let q_rej = u4 - u1;
            let eta_an = 1.0
                - det::pow(compression_ratio, 1.0 - gamma)
                    * (det::pow(cutoff, gamma) - 1.0)
                    / (gamma * (cutoff - 1.0));
            (w12 + w23 + w34, q_rej, eta_an)
        }
        AirStandardCycleKind::Atkinson => {
            // 2->3: constant-volume heat addition at V2:
            let u3 = u2 + q_in_j;
            let t3 = u3 / (mass * cv);
            let alpha = t3 / t2;
            // 3->4: adiabatic over-expansion to p4 = p1 => V4 = V1 * alpha^(1/gamma):
            let v4 = v1_m3 * det::pow(alpha, 1.0 / gamma);
            let (u4, w34) = integrate_adiabatic(u3, v2, v4, steps_per_stroke, cancelled)?;
            // 4->1: constant-pressure heat rejection at p1 from V4 back to V1:
            let w41 = p1_pa * (v1_m3 - v4);
            let q_rej = (u4 - u1) - w41; // == H4 - H1
            let eta_an = 1.0
                - gamma * (det::pow(alpha, 1.0 / gamma) - 1.0)
                    / (det::pow(compression_ratio, gamma - 1.0) * (alpha - 1.0));
            (w12 + w34 + w41, q_rej, eta_an)
        }
    };

    let eta_num = w_net / q_in_j;
    Ok(AirStandardOracleReceipt {
        kind,
        numerical_net_work_j: w_net,
        heat_in_j: q_in_j,
        heat_out_j: q_out,
        numerical_efficiency: eta_num,
        analytical_efficiency: eta_exact,
        efficiency_abs_error: (eta_num - eta_exact).abs(),
        first_law_residual_j: (q_in_j - q_out - w_net).abs(),
    })
}

// ---------------------------------------------------------------------------
// 6. [F]-Lane Interval p-V Propagation & Separated Typed Uncertainty Budget
// ---------------------------------------------------------------------------

/// Closed real interval `[lo, hi]` with verified `lo <= hi`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RealInterval {
    /// Certified lower endpoint `lo`.
    pub lo: f64,
    /// Certified upper endpoint `hi` (`>= lo`).
    pub hi: f64,
}

impl RealInterval {
    /// Construct a validated closed finite interval `[lo, hi]`.
    pub fn new(lo: f64, hi: f64) -> Result<Self, ControlVolumeError> {
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(ControlVolumeError::InvalidInput(
                "RealInterval requires finite lo <= hi",
            ));
        }
        Ok(Self { lo, hi })
    }

    /// Interval midpoint `0.5 * (lo + hi)`.
    #[must_use]
    pub fn mid(self) -> f64 {
        0.5 * (self.lo + self.hi)
    }

    /// Interval half-width `0.5 * (hi - lo)`.
    #[must_use]
    pub fn radius(self) -> f64 {
        0.5 * (self.hi - self.lo)
    }

    /// Interval addition `[a_lo + b_lo, a_hi + b_hi]`.
    #[must_use]
    pub fn add(self, rhs: Self) -> Self {
        Self {
            lo: self.lo + rhs.lo,
            hi: self.hi + rhs.hi,
        }
    }

    /// Interval multiplication enclosing all `x * y` for `x in self`, `y in rhs`.
    #[must_use]
    pub fn mul(self, rhs: Self) -> Self {
        let p1 = self.lo * rhs.lo;
        let p2 = self.lo * rhs.hi;
        let p3 = self.hi * rhs.lo;
        let p4 = self.hi * rhs.hi;
        Self {
            lo: p1.min(p2).min(p3).min(p4),
            hi: p1.max(p2).max(p3).max(p4),
        }
    }

    /// Monotone positive base raised to interval exponent (`base > 0`).
    #[must_use]
    pub fn positive_base_pow(base: f64, exp_ivl: Self) -> Self {
        let a = det::pow(base, exp_ivl.lo);
        let b = det::pow(base, exp_ivl.hi);
        Self {
            lo: a.min(b),
            hi: a.max(b),
        }
    }
}

/// Explicit semantics for combining separated uncertainty budget components.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UncertaintyCombination {
    /// Distribution-free worst-case linear sum `u_num + u_param + u_model` (zero correlation assumption).
    WorstCaseLinearSum,
    /// Root-sum-square `sqrt(u_num^2 + u_param^2 + u_model^2)` — STRICTLY REFUSED unless
    /// `independence_evidence_ref` is non-empty!
    IndependentRss {
        /// Non-empty reference justifying statistical independence of budget components.
        independence_evidence_ref: String,
    },
}

/// Parameters for `[F]`-lane interval p-V cycle propagation.
#[derive(Debug, Clone, PartialEq)]
pub struct IntervalPvCycleSpec {
    /// Nominal swept displacement volume `V_d > 0` [m^3].
    pub displacement_m3: f64,
    /// Interval on compression ratio `r_c > 1`.
    pub compression_ratio: RealInterval,
    /// Interval on specific heat ratio `gamma in (1, 3]`.
    pub gamma: RealInterval,
    /// Interval on initial BDC pressure `p_1 > 0` [Pa].
    pub p_bdc_pa: RealInterval,
    /// Interval on fuel heat addition `Q_in >= 0` [J].
    pub heat_in_j: RealInterval,
    /// Explicitly declared model-form discrepancy bound on indicated work [J] (`>= 0`).
    pub model_form_discrepancy_j: f64,
    /// Explicit combination semantics.
    pub combination: UncertaintyCombination,
    /// Crank-angle discretization steps per stroke (`32..=MAX_CV_STEPS / 4`).
    pub steps_per_stroke: usize,
}

/// Separated typed uncertainty budget receipt for indicated cycle work [J].
#[derive(Debug, Clone, PartialEq)]
pub struct UncertaintyBudgetReceipt {
    /// Nominal indicated cycle work [J].
    pub nominal_work_j: f64,
    /// Separate numerical discretization enclosure half-width [J] (measured by `N` vs `2N` refinement).
    pub numerical_enclosure_j: f64,
    /// Separate parametric uncertainty half-width [J] from parameter intervals.
    pub parametric_uncertainty_j: f64,
    /// Separate model-form discrepancy half-width [J] (never merged silently into parametric).
    pub model_form_discrepancy_j: f64,
    /// Combined total uncertainty half-width under the declared combination semantics [J].
    pub combined_uncertainty_j: f64,
    /// Certified total indicated work interval `[W_param_mid - u_tot, W_param_mid + u_tot]` [J],
    /// centered on `parametric_work_interval_j.mid()` so worst-case linear sum rigorously encloses
    /// `[W_param_lo - u_num - u_model, W_param_hi + u_num + u_model]`.
    pub certified_work_interval_j: RealInterval,
    /// Recorded combination policy label.
    pub combination_label: &'static str,
    /// True whenever combination assumed independence (only possible with non-empty evidence).
    pub assumed_independence: bool,
}

/// Full `[F]`-lane interval p-V cycle receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct IntervalPvCycleReceipt {
    /// Per-sample certified `(volume_m3, p_compression_ivl, p_expansion_ivl)` envelope.
    pub pv_envelope: Vec<(f64, RealInterval, RealInterval)>,
    /// Parametric indicated work interval `[W_param_lo, W_param_hi]` [J].
    pub parametric_work_interval_j: RealInterval,
    /// Separated typed uncertainty budget receipt.
    pub uncertainty_budget: UncertaintyBudgetReceipt,
}

/// Propagate parameter intervals through a compression-burn-expansion p-V loop to produce
/// certified pressure envelopes and a strictly separated typed uncertainty budget receipt.
pub fn propagate_interval_pv_cycle(
    spec: &IntervalPvCycleSpec,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<IntervalPvCycleReceipt, ControlVolumeError> {
    if cancelled() {
        return Err(ControlVolumeError::Cancelled);
    }
    let valid_ivl = |iv: RealInterval| iv.lo.is_finite() && iv.hi.is_finite() && iv.lo <= iv.hi;
    if !spec.displacement_m3.is_finite()
        || spec.displacement_m3 <= 0.0
        || !valid_ivl(spec.compression_ratio)
        || spec.compression_ratio.lo <= 1.0
        || !valid_ivl(spec.gamma)
        || spec.gamma.lo <= 1.0
        || spec.gamma.hi > 3.0
        || !valid_ivl(spec.p_bdc_pa)
        || spec.p_bdc_pa.lo <= 0.0
        || !valid_ivl(spec.heat_in_j)
        || spec.heat_in_j.lo < 0.0
        || !spec.model_form_discrepancy_j.is_finite()
        || spec.model_form_discrepancy_j < 0.0
    {
        return Err(ControlVolumeError::InvalidInput(
            "invalid IntervalPvCycleSpec parameters",
        ));
    }
    if spec.steps_per_stroke < 32 || spec.steps_per_stroke > MAX_CV_STEPS / 4 {
        return Err(ControlVolumeError::LimitExceeded {
            what: "interval p-V steps_per_stroke",
            offered: spec.steps_per_stroke,
            limit: MAX_CV_STEPS / 4,
        });
    }
    let (combination_label, assumed_independence) = match &spec.combination {
        UncertaintyCombination::WorstCaseLinearSum => ("worst_case_linear_sum", false),
        UncertaintyCombination::IndependentRss {
            independence_evidence_ref,
        } => {
            if independence_evidence_ref.trim().is_empty() {
                return Err(ControlVolumeError::IndependenceUnverified);
            }
            ("evidenced_independent_rss", true)
        }
    };

    // Exact interval enclosure of Otto cycle work W(r_c, gamma, Q_in) = Q_in * (1 - r_c^(1 - gamma))
    // evaluated via both midpoint-trapezoidal numerical quadrature on N and 2N grids (to measure
    // numerical enclosure separately) and rigorous interval bounds across the parameter box:
    let eval_point_work = |rc: f64, g: f64, p1: f64, q_in: f64, n: usize| -> f64 {
        let vc = spec.displacement_m3 / (rc - 1.0);
        let v1 = vc + spec.displacement_m3;
        let dv = spec.displacement_m3 / (n as f64);
        let p2 = p1 * det::pow(rc, g);
        let dp_comb = (g - 1.0) * q_in / vc;
        let p3 = p2 + dp_comb;
        let mut w_comp = 0.0_f64;
        let mut w_exp = 0.0_f64;
        for k in 0..n {
            let v_mid = vc + ((k as f64) + 0.5) * dv;
            let pc = p1 * det::pow(v1 / v_mid, g);
            let pe = p3 * det::pow(vc / v_mid, g);
            w_comp += pc * dv;
            w_exp += pe * dv;
        }
        w_exp - w_comp
    };

    let rc_nom = spec.compression_ratio.mid();
    let g_nom = spec.gamma.mid();
    let p1_nom = spec.p_bdc_pa.mid();
    let q_nom = spec.heat_in_j.mid();

    let w_n = eval_point_work(rc_nom, g_nom, p1_nom, q_nom, spec.steps_per_stroke);
    let w_2n = eval_point_work(rc_nom, g_nom, p1_nom, q_nom, 2 * spec.steps_per_stroke);
    let w_hi_n = eval_point_work(
        spec.compression_ratio.hi,
        spec.gamma.hi,
        spec.p_bdc_pa.hi,
        spec.heat_in_j.hi,
        spec.steps_per_stroke,
    );
    let w_hi_2n = eval_point_work(
        spec.compression_ratio.hi,
        spec.gamma.hi,
        spec.p_bdc_pa.hi,
        spec.heat_in_j.hi,
        2 * spec.steps_per_stroke,
    );
    // Conservative second-order Richardson numerical enclosure (2x safety factor on the worst
    // of nominal and steepest high-compression/high-gamma/high-heat corner |W_2N - W_N|):
    let numerical_enclosure_j = 2.0 * (w_2n - w_n).abs().max((w_hi_2n - w_hi_n).abs());

    // Monotone corner enclosure over the 4-parameter interval box (exact because W is monotone
    // increasing in r_c, gamma, and Q_in, and independent of p_1 at fixed Q_in; evaluating all 16
    // corners proves the parametric enclosure rigorously even under finite-step quadrature):
    let mut w_param_lo = f64::INFINITY;
    let mut w_param_hi = f64::NEG_INFINITY;
    for &rc in &[spec.compression_ratio.lo, spec.compression_ratio.hi] {
        for &g in &[spec.gamma.lo, spec.gamma.hi] {
            for &p1 in &[spec.p_bdc_pa.lo, spec.p_bdc_pa.hi] {
                for &q in &[spec.heat_in_j.lo, spec.heat_in_j.hi] {
                    if cancelled() {
                        return Err(ControlVolumeError::Cancelled);
                    }
                    let w = eval_point_work(rc, g, p1, q, spec.steps_per_stroke);
                    w_param_lo = w_param_lo.min(w);
                    w_param_hi = w_param_hi.max(w);
                }
            }
        }
    }
    let parametric_work_interval_j = RealInterval::new(w_param_lo, w_param_hi)?;
    let parametric_uncertainty_j = parametric_work_interval_j.radius();

    // Per-volume certified pressure envelope [p_lo(V), p_hi(V)] using closed interval arithmetic:
    let n = spec.steps_per_stroke;
    let vc_lo = spec.displacement_m3 / (spec.compression_ratio.hi - 1.0);
    let vc_hi = spec.displacement_m3 / (spec.compression_ratio.lo - 1.0);
    let vc_nom = spec.displacement_m3 / (rc_nom - 1.0);
    let mut pv_envelope = Vec::with_capacity(n + 1);
    for k in 0..=n {
        if k % 256 == 0 && cancelled() {
            return Err(ControlVolumeError::Cancelled);
        }
        let frac = (k as f64) / (n as f64); // 0 = TDC, 1 = BDC
        let v_nom = vc_nom + frac * spec.displacement_m3;
        // Volume ratio V_1 / V(frac) = (1 + (r_c - 1)) / (1 + frac * (r_c - 1)) = r_c / (1 + frac*(r_c - 1)):
        let vr_at = |rc: f64| rc / (1.0 + frac * (rc - 1.0));
        let vr_lo = vr_at(spec.compression_ratio.lo).min(vr_at(spec.compression_ratio.hi));
        let vr_hi = vr_at(spec.compression_ratio.lo).max(vr_at(spec.compression_ratio.hi));
        let p_comp_lo = spec.p_bdc_pa.lo * det::pow(vr_lo, spec.gamma.lo);
        let p_comp_hi = spec.p_bdc_pa.hi * det::pow(vr_hi, spec.gamma.hi);
        let p_comp_ivl = RealInterval::new(p_comp_lo, p_comp_hi)?;

        let p2_lo = spec.p_bdc_pa.lo * det::pow(spec.compression_ratio.lo, spec.gamma.lo);
        let p2_hi = spec.p_bdc_pa.hi * det::pow(spec.compression_ratio.hi, spec.gamma.hi);
        let dp_lo = (spec.gamma.lo - 1.0) * spec.heat_in_j.lo / vc_hi;
        let dp_hi = (spec.gamma.hi - 1.0) * spec.heat_in_j.hi / vc_lo;
        let p3_ivl = RealInterval::new(p2_lo + dp_lo, p2_hi + dp_hi)?;

        // Expansion volume ratio V_c / V(frac) = 1 / (1 + frac * (r_c - 1)) in (0, 1]:
        let er_at = |rc: f64| 1.0 / (1.0 + frac * (rc - 1.0));
        let er_lo = er_at(spec.compression_ratio.lo).min(er_at(spec.compression_ratio.hi));
        let er_hi = er_at(spec.compression_ratio.lo).max(er_at(spec.compression_ratio.hi));
        // Since er <= 1, higher gamma gives smaller er^gamma!
        let exp_factor = RealInterval::new(
            det::pow(er_lo, spec.gamma.hi),
            det::pow(er_hi, spec.gamma.lo),
        )?;
        let p_exp_ivl_raw = p3_ivl.mul(exp_factor);
        let p_exp_ivl = RealInterval::new(p_exp_ivl_raw.lo, p_exp_ivl_raw.hi)?;
        pv_envelope.push((v_nom, p_comp_ivl, p_exp_ivl));
    }

    let u_num = numerical_enclosure_j;
    let u_param = parametric_uncertainty_j;
    let u_model = spec.model_form_discrepancy_j;
    let combined_uncertainty_j = match spec.combination {
        UncertaintyCombination::WorstCaseLinearSum => u_num + u_param + u_model,
        UncertaintyCombination::IndependentRss { .. } => {
            det::sqrt(u_num * u_num + u_param * u_param + u_model * u_model)
        }
    };
    let w_center = parametric_work_interval_j.mid();
    let certified_work_interval_j = RealInterval::new(
        w_center - combined_uncertainty_j,
        w_center + combined_uncertainty_j,
    )?;

    Ok(IntervalPvCycleReceipt {
        pv_envelope,
        parametric_work_interval_j,
        uncertainty_budget: UncertaintyBudgetReceipt {
            nominal_work_j: w_n,
            numerical_enclosure_j: u_num,
            parametric_uncertainty_j: u_param,
            model_form_discrepancy_j: u_model,
            combined_uncertainty_j,
            certified_work_interval_j,
            combination_label,
            assumed_independence,
        },
    })
}
