//! Commercial kitchen gas combustion burner physics, equilibrium chemistry,
//! emergent impinging-jet/radiative pan-vs-exhaust heat split, GRI-Mech 3.0
//! rich-CO finite-rate audit, and `fs-ports::Component` adapter (KM4.3).
//!
//! # Physics & Conservation Architecture
//! - **Thermochemical source:** All `[S]`-mode equilibrium and `[F]`-mode
//!   finite-rate evaluations reuse `fs-thermochem`'s pinned Cantera 3.2.0
//!   GRI-Mech 3.0 NASA-9 standard-state models (`Gri30Calorics::ContinuousAt300K`)
//!   on the `"janaf-298.15K-formation"` enthalpy convention so chemical heat
//!   release enters the energy ledger exactly once with zero phantom heat sources.
//! - **Emergent pan-vs-exhaust energy split:** Net pan heating efficiency is
//!   never hardcoded. It emerges from adiabatic flame temperature `T_ad(phi)`,
//!   momentum-conserving flame-jet velocity (`u_hot = u_cold * sqrt(rho_in / rho_flame)`
//!   plus buoyant acceleration across `H_gap`), Martin (1977) Eq. (21) impinging
//!   round-nozzle convective Nusselt heat transfer + NTU effectiveness, and
//!   Smith-Shen-Friedman (1982) 3-gray-gas WSGGM `CO2`/`H2O` flame radiation
//!   (plus self-consistent porous ceramic plaque radiation for infrared burners).
//! - **Authority boundary:** Every report is explicitly tagged
//!   [`BURNER_AUTHORITY_TAG`] (`"PreOperationalDesignScreen"`). This module never
//!   certifies UL/ANSI Z83.11 burner CO emissions or NFPA 54 gas safety.

#![warn(missing_docs)]

use core::f64::consts::PI;
use core::fmt;

use fs_math::det::{exp, pow, sqrt};
use fs_qty::{Amount, Energy, MolarMass, Pressure, Temperature};
use fs_thermochem::equilibrium::composition::{
    EquilibriumEnthalpySolveV1, EquilibriumSolveV1, IdealGasEquilibriumSolutionV1,
    IdealGasEquilibriumV1,
};
use fs_thermochem::kinetics::gri30::{
    CANONICAL_SPECIES as GRI30_SPECIES, Gri30Calorics, cantera_gri30,
};
use fs_thermochem::kinetics::{IdealGasKineticsV1, KineticWorkspaceV1, KineticsErrorV1};
use fs_thermochem::{
    ChargeVector, ElementId, ElementalMatrix, Nasa9StandardStateModelV1, SpeciesId,
    UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K as R_GAS,
};

#[cfg(feature = "component")]
use core::num::NonZeroUsize;
#[cfg(feature = "component")]
use fs_exec::Cx;
#[cfg(feature = "component")]
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
#[cfg(feature = "component")]
use fs_ports::StableId;
#[cfg(feature = "component")]
use fs_ports::component::{
    Class, Component, EndOfStep, PortLayout, PortRole, PortSpec, Proposal, Receipt, STREAM_CARRIED,
    STREAM_ENTHALPY_RATE, STREAM_MASS_RATE, STREAM_PRESSURE, STREAM_SPECIFIC_ENTHALPY,
    kitchen_gas_v1,
};

/// Explicit engineering-screen authority tag carried by all burner evaluations.
///
/// Commercial burner simulations are pre-operational design screens only; they
/// never certify UL/ANSI Z83.11 CO emission compliance or NFPA 54 gas safety.
pub const BURNER_AUTHORITY_TAG: &str = "PreOperationalDesignScreen";

/// Number of carried species in `fs_ports::component::kitchen_gas_v1`.
pub const KITCHEN_GAS_SPECIES_COUNT: usize = 9;

/// `kitchen_gas_v1` carried slot index for water vapor (`H2O`).
pub const SLOT_H2O: usize = 0;
/// `kitchen_gas_v1` carried slot index for ethanol vapor (`C2H5OH`).
pub const SLOT_C2H5OH: usize = 1;
/// `kitchen_gas_v1` carried slot index for carbon dioxide (`CO2`).
pub const SLOT_CO2: usize = 2;
/// `kitchen_gas_v1` carried slot index for molecular oxygen (`O2`).
pub const SLOT_O2: usize = 3;
/// `kitchen_gas_v1` carried slot index for molecular nitrogen (`N2`).
pub const SLOT_N2: usize = 4;
/// `kitchen_gas_v1` carried slot index for methane (`CH4`).
pub const SLOT_CH4: usize = 5;
/// `kitchen_gas_v1` carried slot index for propane (`C3H8`).
pub const SLOT_C3H8: usize = 6;
/// `kitchen_gas_v1` carried slot index for carbon monoxide (`CO`).
pub const SLOT_CO: usize = 7;
/// `kitchen_gas_v1` carried slot index for grease vapor (`grease_vapor`).
pub const SLOT_GREASE_VAPOR: usize = 8;

/// Standard sea-level atmospheric pressure [Pa] used as the orifice rating datum.
pub const SEA_LEVEL_PRESSURE_PA: f64 = 101_325.0;

/// Reference barometric pressure [Pa] at Denver elevation (5,280 ft / 1,609 m).
pub const DENVER_PRESSURE_PA: f64 = 83_400.0;

/// Stefan-Boltzmann constant [W/(m^2 K^4)].
const SIGMA_SB: f64 = 5.670_374_419e-8;

/// Standard gravitational acceleration [m/s^2].
const G_GRAV: f64 = 9.806_65;

/// Standard dry-air molar `N2 / O2` ratio (`0.79 / 0.21 ≈ 3.76`).
const AIR_N2_TO_O2_MOL: f64 = 3.76;

/// GRI-Mech 3.0 lower source validity temperature [K] (`N2` and `C3H8`).
const GRI30_MIN_TEMP_K: f64 = 300.0;

/// GRI-Mech 3.0 common upper source validity temperature [K].
const GRI30_MAX_TEMP_K: f64 = 3000.0;

/// Atomic-weight-consistent molar masses [kg/mol] from `fs-thermochem::kinetics::gri30`
/// (`C=12.011, H=1.008, N=14.007, O=15.999` g/mol).
const M_H2O: f64 = 0.018_015;
const M_CO2: f64 = 0.044_009;
const M_O2: f64 = 0.031_998;
const M_N2: f64 = 0.028_014;
const M_CH4: f64 = 0.016_043;
const M_C3H8: f64 = 0.044_097;
const M_CO: f64 = 0.028_010;
const M_NO2: f64 = 0.046_005;

/// Standard IAPWS-IF97 / NIST molar latent heat of vaporization of water at
/// `298.15 K` (`2,441.7 kJ/kg * 0.018015 kg/mol = 43,987.2 J/mol`), used to
/// report rating-sheet `mg/kWh` and `ng/J` on both LHV and HHV fuel bases.
const H_FG_H2O_298K_J_MOL: f64 = 43_987.2255;

/// Explicit disclosure string for combustion outputs that do not compute
/// finite-rate pollutant emissions.
pub const EMISSIONS_NOT_COMPUTED: &str = "not computed";

/// Explicit disclosure string for soot on GRI-Mech 3.0 outputs (GRI-Mech 3.0
/// covers small hydrocarbon and nitrogen chemistry and is not a soot model).
pub const SOOT_NOT_COMPUTED: &str = "not computed";

/// Standard appliance/boiler rating-sheet dry reference oxygen mole fraction (`3% O2` dry).
pub const DEFAULT_REFERENCE_O2_DRY_FRACTION: f64 = 0.03;

/// 19-species `[C, H, N, O]` GRI-Mech 3.0 flame + NOx equilibrium subbank
/// (alphabetical canonical order, excluding inert `Ar`).
const NOX_EQ_BANK_SPECIES: [&str; 19] = [
    "C2H6", "C3H8", "CH4", "CO", "CO2", "H", "H2", "H2O", "H2O2", "HO2", "N", "N2", "N2O", "NH3",
    "NO", "NO2", "O", "O2", "OH",
];

/// `[C, H, N, O]` atom counts for [`NOX_EQ_BANK_SPECIES`].
const NOX_EQ_BANK_ATOMS: [[i128; 19]; 4] = [
    [2, 3, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // C
    [6, 8, 4, 0, 0, 1, 2, 2, 2, 1, 0, 0, 0, 3, 0, 0, 0, 0, 1], // H
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 2, 1, 1, 1, 0, 0, 0], // N
    [0, 0, 0, 1, 2, 0, 0, 1, 2, 2, 0, 0, 1, 0, 1, 2, 1, 2, 1], // O
];

/// 14-species nitrogen-frozen (`N2`-only) GRI-Mech 3.0 flame equilibrium subbank
/// used to initialize post-flame finite-rate NOx integration at exact reactant
/// enthalpy `H_in(T_in)` with zero pre-formed `NO`/`NO2`.
const N_FROZEN_FLAME_SPECIES: [&str; 14] = [
    "C2H6", "C3H8", "CH4", "CO", "CO2", "H", "H2", "H2O", "H2O2", "HO2", "N2", "O", "O2", "OH",
];

/// `[C, H, N, O]` atom counts for [`N_FROZEN_FLAME_SPECIES`].
const N_FROZEN_FLAME_ATOMS: [[i128; 14]; 4] = [
    [2, 3, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], // C
    [6, 8, 4, 0, 0, 1, 2, 2, 2, 1, 0, 0, 0, 1], // H
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0], // N
    [0, 0, 0, 1, 2, 0, 0, 1, 2, 2, 0, 1, 2, 1], // O
];

/// 12-species flame-equilibrium subset of GRI-Mech 3.0 (alphabetical canonical order).
const FLAME_BANK_SPECIES: [&str; 12] = [
    "C3H8", "CH4", "CO", "CO2", "H", "H2", "H2O", "N2", "NO", "O", "O2", "OH",
];

/// `[C, H, N, O]` atom counts for [`FLAME_BANK_SPECIES`].
const FLAME_BANK_ATOMS: [[i128; 12]; 4] = [
    [3, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], // C
    [8, 4, 0, 0, 1, 2, 2, 0, 0, 0, 0, 1], // H
    [0, 0, 0, 0, 0, 0, 0, 2, 1, 0, 0, 0], // N
    [0, 0, 1, 2, 0, 0, 1, 0, 1, 1, 2, 1], // O
];

/// 7-species `kitchen_gas_v1` reacting exhaust subset (alphabetical canonical order).
const EXHAUST_BANK_SPECIES: [&str; 7] = ["C3H8", "CH4", "CO", "CO2", "H2O", "N2", "O2"];

/// `[C, H, N, O]` atom counts for [`EXHAUST_BANK_SPECIES`].
const EXHAUST_BANK_ATOMS: [[i128; 7]; 4] = [
    [3, 1, 1, 1, 0, 0, 0], // C
    [8, 4, 0, 0, 2, 0, 0], // H
    [0, 0, 0, 0, 0, 2, 0], // N
    [0, 0, 1, 2, 1, 0, 2], // O
];

/// Corresponding `kitchen_gas_v1` slot index for each entry in [`EXHAUST_BANK_SPECIES`].
const EXHAUST_TO_KITCHEN_SLOT: [usize; 7] = [
    SLOT_C3H8, SLOT_CH4, SLOT_CO, SLOT_CO2, SLOT_H2O, SLOT_N2, SLOT_O2,
];

/// Corresponding consistent molar mass [kg/mol] for each entry in [`EXHAUST_BANK_SPECIES`].
const EXHAUST_MOLAR_MASSES: [f64; 7] = [M_C3H8, M_CH4, M_CO, M_CO2, M_H2O, M_N2, M_O2];

/// Smith, Shen & Friedman (1982) ASME J. Heat Transfer 104:602-608 3-gray-gas
/// WSGGM absorption coefficients `k_j [(atm m)^-1]` for `p_H2O / p_CO2 = 2`.
const WSGGM_K_ATM_M: [f64; 3] = [0.4201, 6.516, 131.9];

/// Smith, Shen & Friedman (1982) polynomial emissivity weights `b_{j,0..3}`.
const WSGGM_B_COEFFS: [[f64; 4]; 3] = [
    [0.4334, 0.2620e-3, -0.1560e-6, 0.02565e-9],
    [0.1596, 0.1297e-3, -0.1055e-6, 0.02094e-9],
    [0.0566, 0.0480e-3, -0.0446e-6, 0.01025e-9],
];

/// Commercial burner port index for fuel stream (`kitchen_gas_v1`, `EffortIn`).
#[cfg(feature = "component")]
pub const PORT_FUEL_STREAM: usize = 0;
/// Commercial burner port index for combustion air stream (`kitchen_gas_v1`, `EffortIn`).
#[cfg(feature = "component")]
pub const PORT_AIR_STREAM: usize = 1;
/// Commercial burner port index for post-pan exhaust stream (`kitchen_gas_v1`, `EffortIn`).
#[cfg(feature = "component")]
pub const PORT_EXHAUST_STREAM: usize = 2;
/// Commercial burner port index for cookware bottom heat exchange (`Heat`, `EffortIn`).
#[cfg(feature = "component")]
pub const PORT_PAN_HEAT: usize = 3;
/// Commercial burner port index for fuel valve turndown signal `u in [0, 1]` (`SignalIn`).
#[cfg(feature = "component")]
pub const PORT_VALVE_TURNDOWN: usize = 4;
/// Commercial burner port index for ambient barometric pressure `P_atm(z)` [Pa] (`SignalIn`).
#[cfg(feature = "component")]
pub const PORT_AMBIENT_PRESSURE: usize = 5;
/// Commercial burner port index for diagnostic telemetry `[T_ad, T_exh, phi, eta, y_CO, lit]` (`SignalOut`).
#[cfg(feature = "component")]
pub const PORT_DIAGNOSTICS: usize = 6;

/// Supported gaseous commercial kitchen fuels on the `janaf-298.15K-formation` basis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BurnerFuel {
    /// Natural gas modeled as pure methane (`CH4`).
    Methane,
    /// Commercial LPG modeled as pure propane (`C3H8`).
    Propane,
    /// Methane/propane gaseous fuel blend with specified `CH4` mole fraction in `[0, 1]`.
    MethanePropaneBlend {
        /// Mole fraction of `CH4` in the fuel stream (`1 - x_CH4` is `C3H8`).
        ch4_mole_fraction: f64,
    },
}

impl BurnerFuel {
    /// Zabetakis lean and rich equivalence-ratio flammability limits in air at ~300 K.
    #[must_use]
    pub fn flammability_limits(self) -> (f64, f64) {
        match self {
            Self::Methane => (0.48, 1.65),
            Self::Propane => (0.50, 2.30),
            Self::MethanePropaneBlend { ch4_mole_fraction } => {
                let x = ch4_mole_fraction.clamp(0.0, 1.0);
                (0.50 + x * (0.48 - 0.50), 2.30 + x * (1.65 - 2.30))
            }
        }
    }

    /// Standard appliance diaphragm regulator gauge pressure [Pa]
    /// (`3.5 in WC = 871.8 Pa` for natural gas, `10 in WC = 2491.0 Pa` for LPG).
    #[must_use]
    pub fn default_regulator_gauge_pa(self) -> f64 {
        match self {
            Self::Methane => 871.8,
            Self::Propane => 2_491.0,
            Self::MethanePropaneBlend { ch4_mole_fraction } => {
                let x = ch4_mole_fraction.clamp(0.0, 1.0);
                2_491.0 + x * (871.8 - 2_491.0)
            }
        }
    }

    /// Pure-fuel `kitchen_gas_v1` mass-fraction vector `[H2O, ..., CH4, C3H8, ...]`.
    #[must_use]
    pub fn mass_fractions(self) -> [f64; KITCHEN_GAS_SPECIES_COUNT] {
        let mut y = [0.0; KITCHEN_GAS_SPECIES_COUNT];
        match self {
            Self::Methane => y[SLOT_CH4] = 1.0,
            Self::Propane => y[SLOT_C3H8] = 1.0,
            Self::MethanePropaneBlend { ch4_mole_fraction } => {
                let x_ch4 = ch4_mole_fraction.clamp(0.0, 1.0);
                let x_c3h8 = 1.0 - x_ch4;
                let m_ch4 = x_ch4 * M_CH4;
                let m_c3h8 = x_c3h8 * M_C3H8;
                let m_tot = m_ch4 + m_c3h8;
                y[SLOT_CH4] = m_ch4 / m_tot;
                y[SLOT_C3H8] = m_c3h8 / m_tot;
            }
        }
        y
    }

    #[cfg(feature = "component")]
    fn discriminant(self) -> u64 {
        match self {
            Self::Methane => 1,
            Self::Propane => 2,
            Self::MethanePropaneBlend { .. } => 3,
        }
    }
}

/// Physical burner head architecture governing air entrainment, standoff gap,
/// and ceramic-plaque radiative transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BurnerStyle {
    /// Commercial open-top cast-iron star/ring grate burner (30-35k BTU/h class).
    OpenTop,
    /// Sealed burner with recessed spill bowl and controlled secondary air gap.
    Sealed,
    /// Premixed porous ceramic-plaque infrared burner with surface-combustion radiation.
    Infrared,
}

impl BurnerStyle {
    #[cfg(feature = "component")]
    const fn discriminant(self) -> u64 {
        match self {
            Self::OpenTop => 1,
            Self::Sealed => 2,
            Self::Infrared => 3,
        }
    }
}

/// Typed errors returned by burner configuration, combustion equilibrium,
/// flammability checks, component steps, and GRI-Mech 3.0 audits.
#[derive(Debug, Clone, PartialEq)]
pub enum BurnerError {
    /// Invalid physical burner configuration parameter.
    InvalidConfig(&'static str),
    /// Malformed, non-finite, or out-of-range runtime input.
    InvalidInput(&'static str),
    /// Fuel stream contains no combustible hydrocarbon (`CH4` or `C3H8`).
    NoCombustibleFuel,
    /// Air/oxidizer stream contains no molecular oxygen (`O2`).
    InsufficientOxidizer,
    /// Equivalence ratio lies outside the fuel's flammability envelope (flame-out).
    FlameOut {
        /// Evaluated fuel-air equivalence ratio `phi`.
        equivalence_ratio: f64,
        /// Lower (lean) flammability limit.
        lean_limit: f64,
        /// Upper (rich) flammability limit.
        rich_limit: f64,
    },
    /// Underlying `fs-thermochem` equilibrium or NASA-9 evaluation refusal.
    Thermochemistry(String),
    /// Underlying GRI-Mech 3.0 finite-rate integration refusal.
    KineticsAudit(String),
    /// Requested fuel lies outside GRI-Mech 3.0's methane / natural-gas emissions domain.
    UnsupportedEmissionsFuel {
        /// Fuel name or label that was refused.
        fuel: String,
        /// Reason the fuel is outside mechanism coverage.
        reason: &'static str,
    },
    /// Cancellation requested before completion.
    Cancelled,
}

impl fmt::Display for BurnerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid burner configuration: {msg}"),
            Self::InvalidInput(msg) => write!(f, "invalid burner input: {msg}"),
            Self::NoCombustibleFuel => {
                f.write_str("fuel stream carries no combustible CH4 or C3H8")
            }
            Self::InsufficientOxidizer => {
                f.write_str("air stream carries no molecular O2 oxidizer")
            }
            Self::FlameOut {
                equivalence_ratio,
                lean_limit,
                rich_limit,
            } => write!(
                f,
                "burner flame-out: equivalence ratio phi={equivalence_ratio:.4} outside flammability limits [{lean_limit:.3}, {rich_limit:.3}]"
            ),
            Self::Thermochemistry(msg) => write!(f, "burner thermochemistry error: {msg}"),
            Self::KineticsAudit(msg) => {
                write!(f, "burner GRI-Mech 3.0 kinetics audit error: {msg}")
            }
            Self::UnsupportedEmissionsFuel { fuel, reason } => write!(
                f,
                "unsupported fuel `{fuel}` for GRI-Mech 3.0 finite-rate emissions: {reason}"
            ),
            Self::Cancelled => f.write_str("burner evaluation cancelled"),
        }
    }
}

impl std::error::Error for BurnerError {}

/// Physical hardware geometry and operating configuration for a commercial
/// gas burner.
///
/// Notice that **no thermal efficiency parameter exists** on this struct:
/// pan-vs-exhaust heat split emerges strictly from combustion thermodynamics,
/// impinging-jet Nusselt heat transfer, and gas-band / ceramic-plaque radiation.
#[derive(Debug, Clone, PartialEq)]
pub struct BurnerConfig {
    /// Burner head style (open-top grate, sealed bowl, or infrared ceramic plaque).
    pub style: BurnerStyle,
    /// Nominal design fuel (used for default flammability limits and regulator dP).
    pub fuel: BurnerFuel,
    /// Nameplate sea-level lower-heating-value firing rate [W] at `u = 1.0`.
    pub rated_input_w: f64,
    /// Cookware bottom diameter `D_pan` [m].
    pub pan_diameter_m: f64,
    /// Vertical standoff clearance `H_gap` [m] between burner ports and pan bottom.
    pub standoff_gap_m: f64,
    /// Characteristic burner ring / plaque radius `R_burner` [m].
    pub burner_radius_m: f64,
    /// Aggregate open port cross-sectional area `A_ports` [m^2].
    pub port_total_area_m2: f64,
    /// Design overall fuel-air equivalence ratio `phi` at sea level (including secondary air).
    pub design_equivalence_ratio: f64,
    /// Fraction of total combustion air supplied through the primary Venturi mixer `(0, 1]`.
    pub primary_air_fraction: f64,
    /// Infrared emissivity of the cookware bottom surface `(0, 1]`.
    pub pan_emissivity: f64,
    /// Appliance regulator gauge pressure `P_manifold - P_atm` [Pa].
    pub regulator_gauge_pressure_pa: f64,
    /// Lean equivalence-ratio blowoff / flammability limit.
    pub lean_flammability_limit: f64,
    /// Rich equivalence-ratio extinction / flammability limit.
    pub rich_flammability_limit: f64,
    /// Ceramic plaque emissivity `(0, 1]` (active only for [`BurnerStyle::Infrared`]).
    pub plaque_emissivity: f64,
    /// Internal porous-matrix convective HTC [W/(m^2 K)] (active only for [`BurnerStyle::Infrared`]).
    pub plaque_matrix_htc_w_m2_k: f64,
}

impl BurnerConfig {
    /// Commercial 34,000 BTU/h (`10.0 kW` LHV) open-top star/ring grate burner
    /// firing onto a cookware bottom of diameter `pan_diameter_m` [m].
    #[must_use]
    pub fn commercial_open_top(pan_diameter_m: f64) -> Self {
        let fuel = BurnerFuel::Methane;
        let (lean, rich) = fuel.flammability_limits();
        // 48 cast-iron burner ports of 3.2 mm diameter.
        let port_area = 48.0 * PI * 0.25 * 0.0032 * 0.0032;
        Self {
            style: BurnerStyle::OpenTop,
            fuel,
            rated_input_w: 10_000.0,
            pan_diameter_m,
            standoff_gap_m: 0.038,
            burner_radius_m: 0.060,
            port_total_area_m2: port_area,
            design_equivalence_ratio: 0.72,
            primary_air_fraction: 0.50,
            pan_emissivity: 0.78,
            regulator_gauge_pressure_pa: fuel.default_regulator_gauge_pa(),
            lean_flammability_limit: lean,
            rich_flammability_limit: rich,
            plaque_emissivity: 0.90,
            plaque_matrix_htc_w_m2_k: 260.0,
        }
    }

    /// Commercial sealed range burner (`7.0 kW` / ~24,000 BTU/h LHV) with
    /// tighter standoff gap (`22 mm`) and controlled secondary air entrainment.
    #[must_use]
    pub fn commercial_sealed(pan_diameter_m: f64) -> Self {
        let fuel = BurnerFuel::Methane;
        let (lean, rich) = fuel.flammability_limits();
        // 36 burner ports of 2.8 mm diameter.
        let port_area = 36.0 * PI * 0.25 * 0.0028 * 0.0028;
        Self {
            style: BurnerStyle::Sealed,
            fuel,
            rated_input_w: 7_000.0,
            pan_diameter_m,
            standoff_gap_m: 0.022,
            burner_radius_m: 0.050,
            port_total_area_m2: port_area,
            design_equivalence_ratio: 0.85,
            primary_air_fraction: 0.55,
            pan_emissivity: 0.78,
            regulator_gauge_pressure_pa: fuel.default_regulator_gauge_pa(),
            lean_flammability_limit: lean,
            rich_flammability_limit: rich,
            plaque_emissivity: 0.90,
            plaque_matrix_htc_w_m2_k: 260.0,
        }
    }

    /// Commercial porous ceramic-plaque infrared burner (`10.0 kW` LHV).
    #[must_use]
    pub fn commercial_infrared(pan_diameter_m: f64) -> Self {
        let fuel = BurnerFuel::Methane;
        let (lean, rich) = fuel.flammability_limits();
        // 64 effective plaque manifold channels of 2.4 mm diameter.
        let port_area = 64.0 * PI * 0.25 * 0.0024 * 0.0024;
        Self {
            style: BurnerStyle::Infrared,
            fuel,
            rated_input_w: 10_000.0,
            pan_diameter_m,
            standoff_gap_m: 0.025,
            burner_radius_m: 0.062,
            port_total_area_m2: port_area,
            design_equivalence_ratio: 0.88,
            primary_air_fraction: 0.90,
            pan_emissivity: 0.80,
            regulator_gauge_pressure_pa: fuel.default_regulator_gauge_pa(),
            lean_flammability_limit: lean,
            rich_flammability_limit: rich,
            plaque_emissivity: 0.90,
            plaque_matrix_htc_w_m2_k: 260.0,
        }
    }

    /// Override the nominal fuel, updating flammability limits and regulator dP.
    #[must_use]
    pub fn with_fuel(mut self, fuel: BurnerFuel) -> Self {
        let (lean, rich) = fuel.flammability_limits();
        self.fuel = fuel;
        self.lean_flammability_limit = lean;
        self.rich_flammability_limit = rich;
        self.regulator_gauge_pressure_pa = fuel.default_regulator_gauge_pa();
        self
    }

    /// Override the nameplate sea-level LHV firing rate [W].
    #[must_use]
    pub const fn with_rated_input_w(mut self, rated_input_w: f64) -> Self {
        self.rated_input_w = rated_input_w;
        self
    }

    /// Override the design overall equivalence ratio `phi`.
    #[must_use]
    pub const fn with_equivalence_ratio(mut self, phi: f64) -> Self {
        self.design_equivalence_ratio = phi;
        self
    }

    /// Override the burner-to-pan standoff gap `H_gap` [m].
    #[must_use]
    pub const fn with_standoff_gap_m(mut self, standoff_gap_m: f64) -> Self {
        self.standoff_gap_m = standoff_gap_m;
        self
    }

    /// Validate all physical bounds on the burner hardware configuration.
    pub fn validate(&self) -> Result<(), BurnerError> {
        if let BurnerFuel::MethanePropaneBlend { ch4_mole_fraction } = self.fuel
            && (!ch4_mole_fraction.is_finite() || !(0.0..=1.0).contains(&ch4_mole_fraction))
        {
            return Err(BurnerError::InvalidConfig(
                "CH4 mole fraction in fuel blend must lie in [0, 1]",
            ));
        }
        if !positive_finite(self.rated_input_w) {
            return Err(BurnerError::InvalidConfig(
                "rated_input_w must be positive and finite",
            ));
        }
        if !positive_finite(self.pan_diameter_m) || self.pan_diameter_m < 0.05 {
            return Err(BurnerError::InvalidConfig(
                "pan_diameter_m must be finite and at least 0.05 m",
            ));
        }
        if !positive_finite(self.standoff_gap_m) || self.standoff_gap_m < 0.004 {
            return Err(BurnerError::InvalidConfig(
                "standoff_gap_m must be finite and at least 0.004 m",
            ));
        }
        if !positive_finite(self.burner_radius_m) {
            return Err(BurnerError::InvalidConfig(
                "burner_radius_m must be positive and finite",
            ));
        }
        if !positive_finite(self.port_total_area_m2) {
            return Err(BurnerError::InvalidConfig(
                "port_total_area_m2 must be positive and finite",
            ));
        }
        if !positive_finite(self.design_equivalence_ratio) {
            return Err(BurnerError::InvalidConfig(
                "design_equivalence_ratio must be positive and finite",
            ));
        }
        if !self.primary_air_fraction.is_finite()
            || self.primary_air_fraction <= 0.0
            || self.primary_air_fraction > 1.0
        {
            return Err(BurnerError::InvalidConfig(
                "primary_air_fraction must lie in (0, 1]",
            ));
        }
        if !self.pan_emissivity.is_finite()
            || self.pan_emissivity <= 0.0
            || self.pan_emissivity > 1.0
        {
            return Err(BurnerError::InvalidConfig(
                "pan_emissivity must lie in (0, 1]",
            ));
        }
        if !positive_finite(self.regulator_gauge_pressure_pa) {
            return Err(BurnerError::InvalidConfig(
                "regulator_gauge_pressure_pa must be positive and finite",
            ));
        }
        if !positive_finite(self.lean_flammability_limit)
            || !positive_finite(self.rich_flammability_limit)
            || self.lean_flammability_limit >= self.rich_flammability_limit
        {
            return Err(BurnerError::InvalidConfig(
                "flammability limits must satisfy 0 < lean < rich",
            ));
        }
        if !self.plaque_emissivity.is_finite()
            || self.plaque_emissivity <= 0.0
            || self.plaque_emissivity > 1.0
        {
            return Err(BurnerError::InvalidConfig(
                "plaque_emissivity must lie in (0, 1]",
            ));
        }
        if !positive_finite(self.plaque_matrix_htc_w_m2_k) {
            return Err(BurnerError::InvalidConfig(
                "plaque_matrix_htc_w_m2_k must be positive and finite",
            ));
        }
        Ok(())
    }
}

/// Source-owned GRI-Mech 3.0 equilibrium banks and elemental conservation basis
/// shared by standalone burner queries and `CombustionBurnerComponent`.
#[derive(Debug, Clone)]
pub struct BurnerThermochemBank {
    flame_eq: IdealGasEquilibriumV1,
    exhaust_eq: IdealGasEquilibriumV1,
    elemental_matrix: ElementalMatrix,
    molar_masses: Vec<(SpeciesId, MolarMass)>,
}

impl BurnerThermochemBank {
    /// Construct the 12-species flame bank and 7-species `kitchen_gas_v1`
    /// exhaust bank directly from `fs-thermochem`'s pinned Cantera 3.2.0
    /// GRI-Mech 3.0 `ContinuousAt300K` NASA-9 models.
    pub fn new() -> Result<Self, BurnerError> {
        let gri = cantera_gri30(Gri30Calorics::ContinuousAt300K)
            .map_err(|e| BurnerError::Thermochemistry(e.to_string()))?;
        let full_models = gri.thermodynamics().models();

        let flame_eq = build_subbank(full_models, &FLAME_BANK_SPECIES, &FLAME_BANK_ATOMS)?;
        let exhaust_eq = build_subbank(full_models, &EXHAUST_BANK_SPECIES, &EXHAUST_BANK_ATOMS)?;

        let elemental_matrix = exhaust_eq.elemental_matrix().clone();
        let mut molar_masses = Vec::with_capacity(EXHAUST_BANK_SPECIES.len());
        for (name, &mass) in EXHAUST_BANK_SPECIES.iter().zip(&EXHAUST_MOLAR_MASSES) {
            let id =
                SpeciesId::new(*name).map_err(|e| BurnerError::Thermochemistry(e.to_string()))?;
            molar_masses.push((id, MolarMass::new(mass)));
        }

        Ok(Self {
            flame_eq,
            exhaust_eq,
            elemental_matrix,
            molar_masses,
        })
    }

    /// Borrow the `[C, H, N, O]` elemental stoichiometry matrix for the reacting
    /// `kitchen_gas_v1` species.
    #[must_use]
    pub const fn elemental_matrix(&self) -> &ElementalMatrix {
        &self.elemental_matrix
    }

    /// Borrow the GRI-Mech 3.0 atomic-weight-consistent molar masses [kg/mol]
    /// paired with canonical species identifiers.
    #[must_use]
    pub fn molar_masses(&self) -> &[(SpeciesId, MolarMass)] {
        &self.molar_masses
    }

    /// Evaluate mixture specific enthalpy [J/kg] on the `"janaf-298.15K-formation"`
    /// datum for a `kitchen_gas_v1` reacting gas stream at `temperature_k` [K].
    ///
    /// For temperatures slightly below GRI-Mech 3.0's `300.0 K` lower chart
    /// bound (down to `250.0 K`, covering `298.15 K` NIST standard ambient),
    /// linear constant-`Cp` continuation anchored at `300.0 K` is used.
    pub fn specific_enthalpy_janaf_j_kg(
        &self,
        temperature_k: f64,
        mass_fractions: &[f64; KITCHEN_GAS_SPECIES_COUNT],
    ) -> Result<f64, BurnerError> {
        if !temperature_k.is_finite() || !(250.0..=GRI30_MAX_TEMP_K).contains(&temperature_k) {
            return Err(BurnerError::InvalidInput(
                "inlet temperature must lie in [250, 3000] K",
            ));
        }
        validate_mass_fractions(mass_fractions)?;
        if mass_fractions[SLOT_C2H5OH] > 0.0 || mass_fractions[SLOT_GREASE_VAPOR] > 0.0 {
            return Err(BurnerError::InvalidInput(
                "burner enthalpy evaluator requires zero ethanol and grease_vapor fractions",
            ));
        }
        let mut h_j_kg = 0.0;
        for (idx, &slot) in EXHAUST_TO_KITCHEN_SLOT.iter().enumerate() {
            let y = mass_fractions[slot];
            if y == 0.0 {
                continue;
            }
            let model = &self.exhaust_eq.models()[idx];
            let h_mol = species_molar_enthalpy(model, temperature_k)?;
            h_j_kg += y * (h_mol / EXHAUST_MOLAR_MASSES[idx]);
        }
        if !h_j_kg.is_finite() {
            return Err(BurnerError::Thermochemistry(
                "non-finite mixture specific enthalpy".into(),
            ));
        }
        Ok(h_j_kg)
    }

    /// Compute the exact lower heating value (LHV) [J/kg] of a `kitchen_gas_v1`
    /// fuel stream at `300.0 K` directly from the GRI-Mech 3.0 formation enthalpies.
    pub fn lhv_j_kg(
        &self,
        fuel_mass_fractions: &[f64; KITCHEN_GAS_SPECIES_COUNT],
    ) -> Result<f64, BurnerError> {
        validate_mass_fractions(fuel_mass_fractions)?;
        let t_ref = Temperature::new(GRI30_MIN_TEMP_K);
        let models = self.exhaust_eq.models();
        // EXHAUST_BANK_SPECIES order: [0:C3H8, 1:CH4, 2:CO, 3:CO2, 4:H2O, 5:N2, 6:O2]
        let h_c3h8 = eval_h_mol(&models[0], t_ref)?;
        let h_ch4 = eval_h_mol(&models[1], t_ref)?;
        let h_co2 = eval_h_mol(&models[3], t_ref)?;
        let h_h2o = eval_h_mol(&models[4], t_ref)?;
        let h_o2 = eval_h_mol(&models[6], t_ref)?;

        let lhv_ch4_j_mol = h_ch4 + 2.0 * h_o2 - h_co2 - 2.0 * h_h2o;
        let lhv_c3h8_j_mol = h_c3h8 + 5.0 * h_o2 - 3.0 * h_co2 - 4.0 * h_h2o;

        let lhv = fuel_mass_fractions[SLOT_CH4] * (lhv_ch4_j_mol / M_CH4)
            + fuel_mass_fractions[SLOT_C3H8] * (lhv_c3h8_j_mol / M_C3H8);
        if !positive_finite(lhv) {
            return Err(BurnerError::NoCombustibleFuel);
        }
        Ok(lhv)
    }

    /// Solve `[S]`-mode adiabatic flame temperature and post-flame equilibrium
    /// species for `fuel` in dry air (`O2 + 3.76 N2`) at `(equivalence_ratio,
    /// inlet_temp_k, pressure_pa)`.
    ///
    /// Refuses equivalence ratios outside the fuel's flammability limits with
    /// [`BurnerError::FlameOut`].
    pub fn adiabatic_flame_equilibrium(
        &self,
        fuel: BurnerFuel,
        equivalence_ratio: f64,
        inlet_temp_k: f64,
        pressure_pa: f64,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<AdiabaticFlameReport, BurnerError> {
        if cancelled() {
            return Err(BurnerError::Cancelled);
        }
        if !positive_finite(equivalence_ratio)
            || !positive_finite(pressure_pa)
            || !inlet_temp_k.is_finite()
            || !(250.0..=1_500.0).contains(&inlet_temp_k)
        {
            return Err(BurnerError::InvalidInput(
                "invalid phi, pressure, or inlet temperature for adiabatic flame equilibrium",
            ));
        }
        let (lean_limit, rich_limit) = fuel.flammability_limits();
        if equivalence_ratio < lean_limit || equivalence_ratio > rich_limit {
            return Err(BurnerError::FlameOut {
                equivalence_ratio,
                lean_limit,
                rich_limit,
            });
        }

        let (x_ch4, x_c3h8) = match fuel {
            BurnerFuel::Methane => (1.0, 0.0),
            BurnerFuel::Propane => (0.0, 1.0),
            BurnerFuel::MethanePropaneBlend { ch4_mole_fraction } => {
                if !ch4_mole_fraction.is_finite() || !(0.0..=1.0).contains(&ch4_mole_fraction) {
                    return Err(BurnerError::InvalidConfig(
                        "CH4 mole fraction must lie in [0, 1]",
                    ));
                }
                (ch4_mole_fraction, 1.0 - ch4_mole_fraction)
            }
        };
        let o2_stoich = 2.0 * x_ch4 + 5.0 * x_c3h8;
        let n_o2 = o2_stoich / equivalence_ratio;
        let n_n2 = n_o2 * AIR_N2_TO_O2_MOL;

        let mut feed = Vec::with_capacity(4);
        if x_ch4 > 0.0 {
            feed.push((species_id("CH4")?, Amount::new(x_ch4)));
        }
        if x_c3h8 > 0.0 {
            feed.push((species_id("C3H8")?, Amount::new(x_c3h8)));
        }
        feed.push((species_id("O2")?, Amount::new(n_o2)));
        feed.push((species_id("N2")?, Amount::new(n_n2)));

        let h_in = self.feed_enthalpy_on_flame_bank(&feed, inlet_temp_k)?;
        let controls = hp_controls(h_in.abs().max(1.0));
        let sol = self
            .flame_eq
            .equilibrate_hp_enthalpy(
                Pressure::new(pressure_pa),
                &feed,
                Energy::new(h_in),
                controls,
                &mut cancelled,
            )
            .map_err(map_eq_error)?;

        let n_tot = sol.total_amount().value();
        let m_mix = sol.mass().value() / n_tot;
        Ok(AdiabaticFlameReport {
            authority: BURNER_AUTHORITY_TAG,
            temperature_k: sol.temperature().value(),
            pressure_pa,
            equivalence_ratio,
            y_co2: mole_fraction_of(&sol, "CO2"),
            y_h2o: mole_fraction_of(&sol, "H2O"),
            y_n2: mole_fraction_of(&sol, "N2"),
            y_o2: mole_fraction_of(&sol, "O2"),
            y_co: mole_fraction_of(&sol, "CO"),
            y_h2: mole_fraction_of(&sol, "H2"),
            y_oh: mole_fraction_of(&sol, "OH"),
            y_no: mole_fraction_of(&sol, "NO"),
            mixture_molar_mass_kg_mol: m_mix,
            max_relative_elemental_residual: sol.residuals().maximum_relative_element_residual,
        })
    }

    /// Evaluate a complete burner steady-flow operating point: fixed-orifice
    /// altitude-adjusted firing rate, `[S]`-mode flame equilibrium, emergent
    /// impinging-jet + WSGGM/IR pan heat split, and element-conserving
    /// `kitchen_gas_v1` post-pan exhaust equilibrium.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn evaluate_operating_point(
        &self,
        config: &BurnerConfig,
        fuel_h_j_kg: f64,
        fuel_y: &[f64; KITCHEN_GAS_SPECIES_COUNT],
        air_h_j_kg: f64,
        air_y: &[f64; KITCHEN_GAS_SPECIES_COUNT],
        pan_temp_k: f64,
        turndown_u: f64,
        ambient_pressure_pa: f64,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<BurnerOperatingPoint, BurnerError> {
        if cancelled() {
            return Err(BurnerError::Cancelled);
        }
        config.validate()?;
        if !fuel_h_j_kg.is_finite() || !air_h_j_kg.is_finite() {
            return Err(BurnerError::InvalidInput(
                "stream specific enthalpies must be finite",
            ));
        }
        if !positive_finite(pan_temp_k) || !(200.0..=2_500.0).contains(&pan_temp_k) {
            return Err(BurnerError::InvalidInput(
                "pan temperature must lie in [200, 2500] K",
            ));
        }
        if !turndown_u.is_finite() || !(0.0..=1.0).contains(&turndown_u) {
            return Err(BurnerError::InvalidInput(
                "valve turndown u must lie in [0, 1]",
            ));
        }
        if !ambient_pressure_pa.is_finite()
            || !(20_000.0..=300_000.0).contains(&ambient_pressure_pa)
        {
            return Err(BurnerError::InvalidInput(
                "ambient barometric pressure must lie in [20 kPa, 300 kPa]",
            ));
        }
        validate_mass_fractions(fuel_y)?;
        validate_mass_fractions(air_y)?;
        if fuel_y[SLOT_C2H5OH] > 0.0
            || fuel_y[SLOT_GREASE_VAPOR] > 0.0
            || air_y[SLOT_C2H5OH] > 0.0
            || air_y[SLOT_GREASE_VAPOR] > 0.0
        {
            return Err(BurnerError::InvalidInput(
                "burner requires clean fuel/air streams without ethanol or grease_vapor",
            ));
        }

        if turndown_u == 0.0 {
            return Ok(BurnerOperatingPoint::off());
        }

        // 1. Stoichiometry & exact GRI-Mech 3.0 LHV from wire fuel composition.
        let o2_stoich_mol_per_kg_fuel =
            2.0 * (fuel_y[SLOT_CH4] / M_CH4) + 5.0 * (fuel_y[SLOT_C3H8] / M_C3H8);
        if !positive_finite(o2_stoich_mol_per_kg_fuel) {
            return Err(BurnerError::NoCombustibleFuel);
        }
        let o2_mol_per_kg_air = air_y[SLOT_O2] / M_O2;
        if !positive_finite(o2_mol_per_kg_air) {
            return Err(BurnerError::InsufficientOxidizer);
        }
        let afr_stoich = o2_stoich_mol_per_kg_fuel / o2_mol_per_kg_air;
        let lhv_fuel_j_kg = self.lhv_j_kg(fuel_y)?;

        // 2. Fixed-orifice altitude scaling (never hardcodes sea level!).
        let dp_reg = config.regulator_gauge_pressure_pa;
        let orifice_density_ratio =
            (ambient_pressure_pa + dp_reg) / (SEA_LEVEL_PRESSURE_PA + dp_reg);
        let m_dot_fuel =
            turndown_u * (config.rated_input_w / lhv_fuel_j_kg) * sqrt(orifice_density_ratio);
        let firing_rate_lhv_w = m_dot_fuel * lhv_fuel_j_kg;

        // Atmospheric secondary-air buoyancy entrainment scales linearly with P_atm
        // while primary Venturi entrainment tracks fuel density ratio, causing
        // realistic altitude richening at Denver elevation.
        let p_ratio = ambient_pressure_pa / SEA_LEVEL_PRESSURE_PA;
        let air_entrainment_factor =
            config.primary_air_fraction + (1.0 - config.primary_air_fraction) * sqrt(p_ratio);
        let phi_eff = config.design_equivalence_ratio / air_entrainment_factor;

        // 3. Flammability limit gate (typed flame-out refusal, zero NaN/panic).
        if phi_eff < config.lean_flammability_limit || phi_eff > config.rich_flammability_limit {
            return Err(BurnerError::FlameOut {
                equivalence_ratio: phi_eff,
                lean_limit: config.lean_flammability_limit,
                rich_limit: config.rich_flammability_limit,
            });
        }

        let m_dot_air = m_dot_fuel * (afr_stoich / phi_eff);
        let m_dot_in = m_dot_fuel + m_dot_air;
        let h_dot_in = m_dot_fuel * fuel_h_j_kg + m_dot_air * air_h_j_kg;

        // Build exact incoming species mass rates [kg/s] and molar feed rates [mol/s].
        let mut m_in_slots = [0.0; KITCHEN_GAS_SPECIES_COUNT];
        for s in 0..KITCHEN_GAS_SPECIES_COUNT {
            m_in_slots[s] = m_dot_fuel * fuel_y[s] + m_dot_air * air_y[s];
        }
        let mut feed_mol_s = Vec::with_capacity(EXHAUST_BANK_SPECIES.len());
        let mut n_in_bank = [0.0; 7];
        for (idx, (&name, &slot)) in EXHAUST_BANK_SPECIES
            .iter()
            .zip(&EXHAUST_TO_KITCHEN_SLOT)
            .enumerate()
        {
            let n_dot = m_in_slots[slot] / EXHAUST_MOLAR_MASSES[idx];
            n_in_bank[idx] = n_dot;
            if n_dot > 0.0 {
                feed_mol_s.push((species_id(name)?, Amount::new(n_dot)));
            }
        }

        // 4. [S] mode 12-species GRI-Mech 3.0 adiabatic flame equilibrium.
        let h_scale = h_dot_in.abs().max(firing_rate_lhv_w).max(1.0);
        let flame_sol = self
            .flame_eq
            .equilibrate_hp_enthalpy(
                Pressure::new(ambient_pressure_pa),
                &feed_mol_s,
                Energy::new(h_dot_in),
                hp_controls(h_scale),
                &mut cancelled,
            )
            .map_err(map_eq_error)?;

        let t_ad = flame_sol.temperature().value();
        let n_flame_tot = flame_sol.total_amount().value();
        let y_co2_flame = mole_fraction_of(&flame_sol, "CO2");
        let y_h2o_flame = mole_fraction_of(&flame_sol, "H2O");
        let m_mix_flame = flame_sol.mass().value() / n_flame_tot;

        // 5. Emergent impinging-jet + WSGGM gas-band (+ IR ceramic plaque) pan heat transfer.
        let t_film = (0.5 * (t_ad + pan_temp_k)).clamp(GRI30_MIN_TEMP_K, GRI30_MAX_TEMP_K);
        let cp_mix = self.flame_mixture_cp_j_kg_k(&flame_sol, t_film)?;
        let t_amb_est = 300.0;
        let ht = compute_impinging_heat_split(
            config,
            m_dot_fuel,
            m_dot_air,
            t_ad,
            pan_temp_k,
            t_amb_est,
            ambient_pressure_pa,
            y_co2_flame,
            y_h2o_flame,
            m_mix_flame,
            cp_mix,
        );

        // Enforce Second Law + NASA-9 lower validity ceiling (T_exhaust >= max(T_pan + 20, 400 K)).
        let t_floor = (pan_temp_k + 20.0).max(400.0);
        let h_floor = self
            .exhaust_eq
            .equilibrate_tp(
                Temperature::new(t_floor),
                Pressure::new(ambient_pressure_pa),
                &feed_mol_s,
                equilibrium_controls(),
                &mut cancelled,
            )
            .map_err(map_eq_error)?
            .enthalpy()
            .value();
        let max_extractable_w = (h_dot_in - h_floor).max(0.0);
        let q_pan_w = ht.q_total_w.clamp(0.0, max_extractable_w);
        let scale_q = if ht.q_total_w > 0.0 {
            q_pan_w / ht.q_total_w
        } else {
            0.0
        };
        let q_conv_w = ht.q_conv_w * scale_q;
        let q_rad_gas_w = ht.q_rad_gas_w * scale_q;
        let q_rad_plaque_w = ht.q_rad_plaque_w * scale_q;

        // 6. Post-pan exhaust equilibrium on the 7-species kitchen_gas_v1 bank.
        let h_exhaust_target = h_dot_in - q_pan_w;
        let exhaust_sol = self
            .exhaust_eq
            .equilibrate_hp_enthalpy(
                Pressure::new(ambient_pressure_pa),
                &feed_mol_s,
                Energy::new(h_exhaust_target),
                hp_controls(h_scale.max(h_exhaust_target.abs())),
                &mut cancelled,
            )
            .map_err(map_eq_error)?;

        let t_exhaust = exhaust_sol.temperature().value();
        let mut n_exh_bank = [0.0; 7];
        for (idx, sp) in exhaust_sol.species().iter().enumerate() {
            n_exh_bank[idx] = sp.amount.value();
        }
        // N2 is the sole nitrogen-bearing species in the 7-species exhaust bank,
        // so it is strictly inert. Lock its molar flow before polishing so N-atom
        // closure is exact and avoids 1-ULP round-trip noise in carried_production.
        n_exh_bank[5] = n_in_bank[5];
        // Polish 1e-14 Newton elemental residual down to machine precision (~1e-16)
        // on the 4 abundant major species so both audit_mass_step and audit_carried_reactions
        // close to machine precision.
        polish_elemental_closure(&n_in_bank, &mut n_exh_bank);

        // Evaluate exact thermodynamic enthalpy of the polished exhaust vector at T_exhaust.
        let t_exh_qty = Temperature::new(t_exhaust);
        let mut h_dot_exhaust = 0.0;
        let mut m_exh_slots = [0.0; KITCHEN_GAS_SPECIES_COUNT];
        let mut m_dot_exhaust = 0.0;
        let mut n_exh_tot = 0.0;
        for idx in 0..7 {
            let n_dot = n_exh_bank[idx];
            let slot = EXHAUST_TO_KITCHEN_SLOT[idx];
            let m_dot = if idx == 5 {
                // Preserve inert N2 mass rate bitwise so species_production_kg_s[SLOT_N2] == 0.0.
                m_in_slots[slot]
            } else {
                n_dot * EXHAUST_MOLAR_MASSES[idx]
            };
            m_exh_slots[slot] = m_dot;
            m_dot_exhaust += m_dot;
            n_exh_tot += n_dot;
            if n_dot > 0.0 {
                let h_mol = eval_h_mol(&self.exhaust_eq.models()[idx], t_exh_qty)?;
                h_dot_exhaust += n_dot * h_mol;
            }
        }
        if !positive_finite(m_dot_exhaust) || !h_dot_exhaust.is_finite() {
            return Err(BurnerError::Thermochemistry(
                "non-finite post-pan exhaust mass or enthalpy".into(),
            ));
        }

        let mut exhaust_mass_fractions = [0.0; KITCHEN_GAS_SPECIES_COUNT];
        let mut species_production_kg_s = [0.0; KITCHEN_GAS_SPECIES_COUNT];
        for s in 0..KITCHEN_GAS_SPECIES_COUNT {
            exhaust_mass_fractions[s] = m_exh_slots[s] / m_dot_exhaust;
            species_production_kg_s[s] = m_exh_slots[s] - m_in_slots[s];
        }
        // Zero out exact-zero inert slots to avoid signed-zero noise.
        species_production_kg_s[SLOT_C2H5OH] = 0.0;
        species_production_kg_s[SLOT_GREASE_VAPOR] = 0.0;

        let max_rel_elem = max_relative_elemental_residual(&n_in_bank, &n_exh_bank);
        let rel_h_res = (h_dot_in - q_pan_w - h_dot_exhaust).abs() / h_scale;
        let y_co_exhaust = if n_exh_tot > 0.0 {
            n_exh_bank[2] / n_exh_tot
        } else {
            0.0
        };
        let emergent_pan_efficiency = q_pan_w / firing_rate_lhv_w;

        // Sanity verify mass closure against input stream mass.
        if (m_dot_exhaust - m_dot_in).abs() > 1.0e-12 * m_dot_in {
            return Err(BurnerError::Thermochemistry(format!(
                "exhaust mass closure drift {:.3e}",
                (m_dot_exhaust - m_dot_in).abs() / m_dot_in
            )));
        }

        Ok(BurnerOperatingPoint {
            authority: BURNER_AUTHORITY_TAG,
            flame_lit: true,
            fuel_mass_rate_kg_s: m_dot_fuel,
            air_mass_rate_kg_s: m_dot_air,
            exhaust_mass_rate_kg_s: m_dot_exhaust,
            equivalence_ratio: phi_eff,
            adiabatic_flame_temp_k: t_ad,
            exhaust_temp_k: t_exhaust,
            firing_rate_lhv_w,
            pan_convection_w: q_conv_w,
            pan_gas_radiation_w: q_rad_gas_w,
            pan_plaque_radiation_w: q_rad_plaque_w,
            pan_total_heat_w: q_pan_w,
            exhaust_enthalpy_rate_w: h_dot_exhaust,
            emergent_pan_efficiency,
            convective_htc_w_m2_k: ht.h_conv_w_m2_k,
            reynolds_d: ht.reynolds_d,
            nusselt_d: ht.nusselt_d,
            ntu: ht.ntu,
            gas_emissivity_wsggm: ht.eps_gas,
            view_factor: ht.view_factor,
            exhaust_mass_fractions,
            species_production_kg_s,
            y_co_exhaust,
            max_relative_elemental_residual: max_rel_elem,
            relative_enthalpy_residual: rel_h_res,
        })
    }

    fn feed_enthalpy_on_flame_bank(
        &self,
        feed: &[(SpeciesId, Amount)],
        inlet_temp_k: f64,
    ) -> Result<f64, BurnerError> {
        let mut total_h = 0.0;
        let models = self.flame_eq.models();
        for (id, amount) in feed {
            let idx = self
                .flame_eq
                .elemental_matrix()
                .species()
                .binary_search(id)
                .map_err(|_| BurnerError::Thermochemistry(format!("unknown species {id}")))?;
            let h_mol = species_molar_enthalpy(&models[idx], inlet_temp_k)?;
            total_h += amount.value() * h_mol;
        }
        if !total_h.is_finite() {
            return Err(BurnerError::Thermochemistry(
                "non-finite adiabatic feed enthalpy".into(),
            ));
        }
        Ok(total_h)
    }

    fn flame_mixture_cp_j_kg_k(
        &self,
        sol: &IdealGasEquilibriumSolutionV1,
        temperature_k: f64,
    ) -> Result<f64, BurnerError> {
        let t_qty = Temperature::new(temperature_k);
        let models = self.flame_eq.models();
        let mut cp_tot_j_k = 0.0;
        for (idx, sp) in sol.species().iter().enumerate() {
            let n = sp.amount.value();
            if n <= 0.0 {
                continue;
            }
            let props = models[idx]
                .evaluate_properties(t_qty)
                .map_err(|e| BurnerError::Thermochemistry(e.to_string()))?;
            cp_tot_j_k += n * props.cp().value();
        }
        let cp_mass = cp_tot_j_k / sol.mass().value();
        if !positive_finite(cp_mass) {
            return Err(BurnerError::Thermochemistry(
                "non-positive flame mixture heat capacity".into(),
            ));
        }
        Ok(cp_mass)
    }
}

/// Output of `[S]`-mode adiabatic flame equilibrium (`T_ad(phi)` and species).
#[derive(Debug, Clone, PartialEq)]
pub struct AdiabaticFlameReport {
    /// Authority boundary tag ([`BURNER_AUTHORITY_TAG`]).
    pub authority: &'static str,
    /// Adiabatic flame temperature [K].
    pub temperature_k: f64,
    /// Pressure [Pa].
    pub pressure_pa: f64,
    /// Fuel-air equivalence ratio `phi`.
    pub equivalence_ratio: f64,
    /// Post-flame equilibrium `CO2` mole fraction.
    pub y_co2: f64,
    /// Post-flame equilibrium `H2O` mole fraction.
    pub y_h2o: f64,
    /// Post-flame equilibrium `N2` mole fraction.
    pub y_n2: f64,
    /// Post-flame equilibrium `O2` mole fraction.
    pub y_o2: f64,
    /// Post-flame equilibrium `CO` mole fraction.
    pub y_co: f64,
    /// Post-flame equilibrium `H2` mole fraction.
    pub y_h2: f64,
    /// Post-flame equilibrium `OH` mole fraction.
    pub y_oh: f64,
    /// Post-flame equilibrium `NO` mole fraction.
    pub y_no: f64,
    /// Mixture mean molar mass [kg/mol].
    pub mixture_molar_mass_kg_mol: f64,
    /// Maximum relative elemental closure residual across `[C, H, N, O]`.
    pub max_relative_elemental_residual: f64,
}

/// Complete steady-flow commercial burner operating-point evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct BurnerOperatingPoint {
    /// Authority boundary tag ([`BURNER_AUTHORITY_TAG`]).
    pub authority: &'static str,
    /// Whether combustion is active (`u > 0` and inside flammability limits).
    pub flame_lit: bool,
    /// Fuel stream mass flow rate into burner [kg/s].
    pub fuel_mass_rate_kg_s: f64,
    /// Combustion air mass flow rate into burner [kg/s].
    pub air_mass_rate_kg_s: f64,
    /// Post-pan exhaust mass flow rate leaving burner [kg/s].
    pub exhaust_mass_rate_kg_s: f64,
    /// Effective overall equivalence ratio `phi` at `P_atm(z)`.
    pub equivalence_ratio: f64,
    /// Adiabatic flame temperature `T_ad(phi)` [K].
    pub adiabatic_flame_temp_k: f64,
    /// Post-pan exhaust gas temperature leaving into the hood plume [K].
    pub exhaust_temp_k: f64,
    /// Actual altitude-adjusted fuel lower heating value firing rate [W].
    pub firing_rate_lhv_w: f64,
    /// Impinging-jet convective heat transfer into cookware bottom [W].
    pub pan_convection_w: f64,
    /// Non-luminous `CO2`/`H2O` gas-band flame radiation into cookware bottom [W].
    pub pan_gas_radiation_w: f64,
    /// Ceramic plaque radiation into cookware bottom [W] (`0.0` for non-IR burners).
    pub pan_plaque_radiation_w: f64,
    /// Total emergent heat transfer rate into cookware bottom [W].
    pub pan_total_heat_w: f64,
    /// Total formation+sensible enthalpy rate carried out by exhaust stream [W].
    pub exhaust_enthalpy_rate_w: f64,
    /// Emergent thermal efficiency `pan_total_heat_w / firing_rate_lhv_w` (never hardcoded).
    pub emergent_pan_efficiency: f64,
    /// Area-averaged impinging-jet convective HTC [W/(m^2 K)].
    pub convective_htc_w_m2_k: f64,
    /// Impinging-jet Reynolds number `Re_D`.
    pub reynolds_d: f64,
    /// Area-averaged Martin (1977) Nusselt number `Nu_D`.
    pub nusselt_d: f64,
    /// Convective number of transfer units `h A_pan / (m_dot c_p)`.
    pub ntu: f64,
    /// Smith-Shen-Friedman (1982) WSGGM `CO2`/`H2O` gas emissivity.
    pub gas_emissivity_wsggm: f64,
    /// Coaxial disk radiation view factor `F_{flame -> pan}`.
    pub view_factor: f64,
    /// Post-pan exhaust species mass fractions in `kitchen_gas_v1` wire order.
    pub exhaust_mass_fractions: [f64; KITCHEN_GAS_SPECIES_COUNT],
    /// Net internal reactive species production rates [kg/s] in `kitchen_gas_v1` order.
    pub species_production_kg_s: [f64; KITCHEN_GAS_SPECIES_COUNT],
    /// Post-pan exhaust `CO` mole fraction.
    pub y_co_exhaust: f64,
    /// Maximum relative elemental residual across `[C, H, N, O]`.
    pub max_relative_elemental_residual: f64,
    /// Relative enthalpy-conservation residual `|H_in - Q_pan - H_exh| / H_scale`.
    pub relative_enthalpy_residual: f64,
}

impl BurnerOperatingPoint {
    fn off() -> Self {
        Self {
            authority: BURNER_AUTHORITY_TAG,
            flame_lit: false,
            fuel_mass_rate_kg_s: 0.0,
            air_mass_rate_kg_s: 0.0,
            exhaust_mass_rate_kg_s: 0.0,
            equivalence_ratio: 0.0,
            adiabatic_flame_temp_k: 0.0,
            exhaust_temp_k: 0.0,
            firing_rate_lhv_w: 0.0,
            pan_convection_w: 0.0,
            pan_gas_radiation_w: 0.0,
            pan_plaque_radiation_w: 0.0,
            pan_total_heat_w: 0.0,
            exhaust_enthalpy_rate_w: 0.0,
            emergent_pan_efficiency: 0.0,
            convective_htc_w_m2_k: 0.0,
            reynolds_d: 0.0,
            nusselt_d: 0.0,
            ntu: 0.0,
            gas_emissivity_wsggm: 0.0,
            view_factor: 0.0,
            exhaust_mass_fractions: [0.0; KITCHEN_GAS_SPECIES_COUNT],
            species_production_kg_s: [0.0; KITCHEN_GAS_SPECIES_COUNT],
            y_co_exhaust: 0.0,
            max_relative_elemental_residual: 0.0,
            relative_enthalpy_residual: 0.0,
        }
    }
}

/// Output of an `[F]`-mode complete 53-species / 325-reaction GRI-Mech 3.0
/// constant-pressure finite-rate chemistry audit.
#[derive(Debug, Clone, PartialEq)]
pub struct Gri30RichCoAuditReport {
    /// Authority boundary tag ([`BURNER_AUTHORITY_TAG`]).
    pub authority: &'static str,
    /// Audited equivalence ratio `phi`.
    pub equivalence_ratio: f64,
    /// Isobaric pressure [Pa].
    pub pressure_pa: f64,
    /// Initial pre-ignition kernel temperature [K].
    pub initial_temp_k: f64,
    /// Final post-reaction gas temperature [K].
    pub final_temp_k: f64,
    /// Integrated physical residence duration [s].
    pub duration_s: f64,
    /// Whether thermal runaway ignition occurred (`final_temp_k - initial_temp_k > 350 K`).
    pub ignited: bool,
    /// Final `CO` mole fraction from full 53-species GRI-Mech 3.0 kinetics.
    pub co_mole_fraction: f64,
    /// Final `CO2` mole fraction from full 53-species GRI-Mech 3.0 kinetics.
    pub co2_mole_fraction: f64,
    /// Final molar `CO / CO2` ratio (diagnostic indicator of rich-combustion CO spike).
    pub co_to_co2_ratio: f64,
    /// Maximum relative elemental closure residual across `[Ar, C, H, N, O]`.
    pub max_relative_element_residual: f64,
    /// Enthalpy-conservation residual [J] over the isobaric reactor step.
    pub energy_residual_j: f64,
    /// Number of accepted adaptive implicit time steps.
    pub accepted_steps: usize,
}

/// Run an `[F]`-mode constant-pressure finite-rate audit against `fs-thermochem`'s
/// complete 53-species / 325-reaction Cantera 3.2.0 GRI-Mech 3.0 mechanism.
///
/// Integrates the full 53-species / 325-reaction isobaric adiabatic ODE system
/// directly in molar-species space (`53 x 53` damped implicit backward Euler
/// with exact analytic Jacobian and adiabatic enthalpy root-finding `H(n, T) = H_0`),
/// avoiding dense `325 x 325` reaction-extent linear fallbacks so verification
/// completes in seconds even in debug builds while conserving elements to machine
/// precision.
#[allow(clippy::too_many_lines)]
pub fn run_gri30_kinetics_audit(
    fuel: BurnerFuel,
    equivalence_ratio: f64,
    pressure_pa: f64,
    initial_temp_k: f64,
    duration_s: f64,
    mut cancelled: impl FnMut() -> bool,
) -> Result<Gri30RichCoAuditReport, BurnerError> {
    if cancelled() {
        return Err(BurnerError::Cancelled);
    }
    if !positive_finite(equivalence_ratio)
        || !positive_finite(pressure_pa)
        || !positive_finite(duration_s)
        || !initial_temp_k.is_finite()
        || !(GRI30_MIN_TEMP_K..=2_000.0).contains(&initial_temp_k)
    {
        return Err(BurnerError::InvalidInput(
            "invalid GRI-Mech 3.0 audit parameters",
        ));
    }

    let mechanism = cantera_gri30(Gri30Calorics::ContinuousAt300K)
        .map_err(|e| BurnerError::KineticsAudit(e.to_string()))?;

    let (x_ch4, x_c3h8) = match fuel {
        BurnerFuel::Methane => (1.0, 0.0),
        BurnerFuel::Propane => (0.0, 1.0),
        BurnerFuel::MethanePropaneBlend { ch4_mole_fraction } => {
            if !ch4_mole_fraction.is_finite() || !(0.0..=1.0).contains(&ch4_mole_fraction) {
                return Err(BurnerError::InvalidConfig(
                    "CH4 mole fraction must lie in [0, 1]",
                ));
            }
            (ch4_mole_fraction, 1.0 - ch4_mole_fraction)
        }
    };
    let o2_stoich = 2.0 * x_ch4 + 5.0 * x_c3h8;
    let n_o2_rel = o2_stoich / equivalence_ratio;
    let n_n2_rel = n_o2_rel * AIR_N2_TO_O2_MOL;
    let n_rel_tot = x_ch4 + x_c3h8 + n_o2_rel + n_n2_rel;
    // Normalize to 1e-3 m^3 ideal-gas parcel at (initial_temp_k, pressure_pa).
    let parcel_moles = (pressure_pa * 1.0e-3) / (R_GAS * initial_temp_k);
    let unit = parcel_moles / n_rel_tot;

    let ns = GRI30_SPECIES.len();
    let mut n_init = vec![0.0_f64; ns];
    let set_species = |buf: &mut [f64], name: &str, amount: f64| -> Result<(), BurnerError> {
        let pos = GRI30_SPECIES
            .iter()
            .position(|&s| s == name)
            .ok_or_else(|| BurnerError::KineticsAudit(format!("missing GRI-30 species {name}")))?;
        buf[pos] = amount;
        Ok(())
    };
    if x_ch4 > 0.0 {
        set_species(&mut n_init, "CH4", x_ch4 * unit)?;
    }
    if x_c3h8 > 0.0 {
        set_species(&mut n_init, "C3H8", x_c3h8 * unit)?;
    }
    set_species(&mut n_init, "O2", n_o2_rel * unit)?;
    set_species(&mut n_init, "N2", n_n2_rel * unit)?;

    let integration = integrate_gri30_isobaric_adiabatic(
        &mechanism,
        &n_init,
        pressure_pa,
        initial_temp_k,
        duration_s,
        &mut cancelled,
    )?;

    let mut total_moles = 0.0;
    let mut co_moles = 0.0;
    let mut co2_moles = 0.0;
    for (&name, &n) in GRI30_SPECIES.iter().zip(&integration.amounts) {
        total_moles += n;
        if name == "CO" {
            co_moles = n;
        } else if name == "CO2" {
            co2_moles = n;
        }
    }
    let co_mf = if total_moles > 0.0 {
        co_moles / total_moles
    } else {
        0.0
    };
    let co2_mf = if total_moles > 0.0 {
        co2_moles / total_moles
    } else {
        0.0
    };
    let co_to_co2 = if co2_mf > 1.0e-15 {
        co_mf / co2_mf
    } else {
        0.0
    };
    let final_temp_k = integration.final_temp_k;

    Ok(Gri30RichCoAuditReport {
        authority: BURNER_AUTHORITY_TAG,
        equivalence_ratio,
        pressure_pa,
        initial_temp_k,
        final_temp_k,
        duration_s,
        ignited: (final_temp_k - initial_temp_k) > 350.0,
        co_mole_fraction: co_mf,
        co2_mole_fraction: co2_mf,
        co_to_co2_ratio: co_to_co2,
        max_relative_element_residual: integration.max_relative_element_residual,
        energy_residual_j: integration.energy_residual_j,
        accepted_steps: integration.accepted_steps,
    })
}

/// Fuel composition admitted for finite-rate GRI-Mech 3.0 burner NOx/CO
/// emissions calculations.
///
/// GRI-Mech 3.0 covers methane and natural gas (`CH4` with minor pipeline
/// `C2H6`, `C3H8`, `N2`, `CO2`). Other fuels (propane/LPG, butane, diesel,
/// ethanol, wood, hydrogen) are refused explicitly rather than extrapolated.
#[derive(Debug, Clone, PartialEq)]
pub enum BurnerEmissionsFuel {
    /// Pure methane (`100% CH4`).
    Methane,
    /// Pipeline natural gas mole-fraction composition (must sum to `1.0` within
    /// `1e-9` and contain at least `70%` `CH4` mole fraction).
    NaturalGas {
        /// Methane (`CH4`) mole fraction (`>= 0.70`).
        ch4_mole_fraction: f64,
        /// Ethane (`C2H6`) mole fraction (`>= 0.0`).
        c2h6_mole_fraction: f64,
        /// Propane (`C3H8`) mole fraction (`>= 0.0`).
        c3h8_mole_fraction: f64,
        /// Inert nitrogen (`N2`) mole fraction (`>= 0.0`).
        n2_mole_fraction: f64,
        /// Inert carbon dioxide (`CO2`) mole fraction (`>= 0.0`).
        co2_mole_fraction: f64,
    },
    /// Named fuel outside methane / natural gas coverage (always refused).
    Other(String),
}

impl BurnerEmissionsFuel {
    /// Typical North American pipeline natural gas composition (`93.5% CH4`,
    /// `3.5% C2H6`, `0.7% C3H8`, `1.5% N2`, `0.8% CO2` by mole).
    #[must_use]
    pub const fn us_pipeline_natural_gas() -> Self {
        Self::NaturalGas {
            ch4_mole_fraction: 0.935,
            c2h6_mole_fraction: 0.035,
            c3h8_mole_fraction: 0.007,
            n2_mole_fraction: 0.015,
            co2_mole_fraction: 0.008,
        }
    }

    /// Convert a [`BurnerFuel`] into an admitted [`BurnerEmissionsFuel`],
    /// refusing propane/LPG and non-natural-gas blends.
    pub fn from_burner_fuel(fuel: BurnerFuel) -> Result<Self, BurnerError> {
        match fuel {
            BurnerFuel::Methane => Ok(Self::Methane),
            BurnerFuel::Propane => Err(BurnerError::UnsupportedEmissionsFuel {
                fuel: "propane".to_owned(),
                reason: "GRI-Mech 3.0 finite-rate NOx chemistry covers methane and natural gas only, not propane/LPG",
            }),
            BurnerFuel::MethanePropaneBlend { ch4_mole_fraction } => {
                if !ch4_mole_fraction.is_finite() || !(0.0..=1.0).contains(&ch4_mole_fraction) {
                    return Err(BurnerError::InvalidConfig(
                        "CH4 mole fraction must lie in [0, 1]",
                    ));
                }
                if ch4_mole_fraction < 0.70 {
                    return Err(BurnerError::UnsupportedEmissionsFuel {
                        fuel: format!(
                            "methane-propane-blend(CH4={:.1}%)",
                            ch4_mole_fraction * 100.0
                        ),
                        reason: "GRI-Mech 3.0 finite-rate NOx chemistry requires methane or natural gas (>= 70 mol% CH4)",
                    });
                }
                Ok(Self::NaturalGas {
                    ch4_mole_fraction,
                    c2h6_mole_fraction: 0.0,
                    c3h8_mole_fraction: 1.0 - ch4_mole_fraction,
                    n2_mole_fraction: 0.0,
                    co2_mole_fraction: 0.0,
                })
            }
        }
    }

    /// Human-readable label for reports and diagnostics.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Methane => "methane".to_owned(),
            Self::NaturalGas { .. } => "natural_gas".to_owned(),
            Self::Other(name) => name.clone(),
        }
    }

    fn validated_mole_fractions(&self) -> Result<[f64; 5], BurnerError> {
        match self {
            Self::Methane => Ok([1.0, 0.0, 0.0, 0.0, 0.0]),
            Self::NaturalGas {
                ch4_mole_fraction,
                c2h6_mole_fraction,
                c3h8_mole_fraction,
                n2_mole_fraction,
                co2_mole_fraction,
            } => {
                let vals = [
                    *ch4_mole_fraction,
                    *c2h6_mole_fraction,
                    *c3h8_mole_fraction,
                    *n2_mole_fraction,
                    *co2_mole_fraction,
                ];
                let mut sum = 0.0;
                for v in vals {
                    if !v.is_finite() || v < 0.0 || v > 1.0 {
                        return Err(BurnerError::InvalidInput(
                            "natural gas mole fractions must be finite and in [0, 1]",
                        ));
                    }
                    sum += v;
                }
                if (sum - 1.0).abs() > 1.0e-9 {
                    return Err(BurnerError::InvalidInput(
                        "natural gas mole fractions must sum to 1.0 within 1e-9",
                    ));
                }
                if *ch4_mole_fraction < 0.70 {
                    return Err(BurnerError::UnsupportedEmissionsFuel {
                        fuel: format!("natural_gas(CH4={:.1}%)", ch4_mole_fraction * 100.0),
                        reason: "GRI-Mech 3.0 finite-rate NOx chemistry requires methane or natural gas (>= 70 mol% CH4)",
                    });
                }
                Ok(vals)
            }
            Self::Other(name) => Err(BurnerError::UnsupportedEmissionsFuel {
                fuel: name.clone(),
                reason: "GRI-Mech 3.0 finite-rate NOx chemistry covers methane and natural gas only",
            }),
        }
    }
}

/// Burner emissions expressed in standard rating-sheet units:
/// dry `ppm` corrected to a stated oxygen volume fraction (typically `3% O2`
/// dry), plus fuel-energy-specific `mg/kWh` (LHV and HHV) and `ng/J` (HHV)
/// with `NOx` mass reported as `NO2` equivalent (`M_NO2 = 46.005 g/mol`) per
/// EN 15502 / EN 676 / EPA Method 7E / SCAQMD conventions.
#[derive(Debug, Clone, PartialEq)]
pub struct RatingSheetEmissions {
    /// Stated dry reference oxygen mole fraction (e.g. `0.03` = 3% O2 dry,
    /// `0.0` = air-free dry).
    pub reference_o2_dry_fraction: f64,
    /// Exhaust dry oxygen mole fraction `X_O2,dry`.
    pub exhaust_o2_dry_fraction: f64,
    /// Exhaust wet oxygen mole fraction `y_O2`.
    pub exhaust_o2_wet_fraction: f64,
    /// Exhaust wet water-vapor mole fraction `y_H2O`.
    pub exhaust_h2o_wet_fraction: f64,
    /// Wet `NO` concentration [ppm].
    pub no_ppm_wet: f64,
    /// Wet `NO2` concentration [ppm].
    pub no2_ppm_wet: f64,
    /// Wet `NOx = NO + NO2` concentration [ppm].
    pub nox_ppm_wet: f64,
    /// Wet `CO` concentration [ppm].
    pub co_ppm_wet: f64,
    /// Dry `NO` corrected to `reference_o2_dry_fraction` [ppm].
    pub no_ppm_dry_at_ref_o2: f64,
    /// Dry `NO2` corrected to `reference_o2_dry_fraction` [ppm].
    pub no2_ppm_dry_at_ref_o2: f64,
    /// Dry `NOx = NO + NO2` corrected to `reference_o2_dry_fraction` [ppm].
    pub nox_ppm_dry_at_ref_o2: f64,
    /// Dry `CO` corrected to `reference_o2_dry_fraction` [ppm].
    pub co_ppm_dry_at_ref_o2: f64,
    /// `NOx` (as `NO2` equivalent mass) per fuel lower heating value [mg/kWh].
    pub nox_mg_per_kwh_lhv: f64,
    /// `NOx` (as `NO2` equivalent mass) per fuel higher heating value [mg/kWh].
    pub nox_mg_per_kwh_hhv: f64,
    /// `NOx` (as `NO2` equivalent mass) per fuel higher heating value [ng/J].
    pub nox_ng_per_j_hhv: f64,
    /// `CO` mass per fuel lower heating value [mg/kWh].
    pub co_mg_per_kwh_lhv: f64,
    /// `CO` mass per fuel higher heating value [mg/kWh].
    pub co_mg_per_kwh_hhv: f64,
    /// `CO` mass per fuel higher heating value [ng/J].
    pub co_ng_per_j_hhv: f64,
}

/// Complete finite-rate 53-species / 325-reaction GRI-Mech 3.0 gas-burner
/// emissions report (`NO`, `NO2`, `NOx`, `CO`), equilibrium `NO` comparison,
/// rating-sheet unit conversions, nitrogen-atom conservation residual, and
/// explicit soot disclosure (`"not computed"`).
#[derive(Debug, Clone, PartialEq)]
pub struct Gri30BurnerEmissionsReport {
    /// Authority boundary tag ([`BURNER_AUTHORITY_TAG`]).
    pub authority: &'static str,
    /// Validation grading status (`"ungraded"` — un-tuned first-principles calculation).
    pub grade: &'static str,
    /// Fuel identifier (`"methane"` or `"natural_gas"`).
    pub fuel: String,
    /// Pinned kinetic mechanism identity.
    pub mechanism: &'static str,
    /// Explicit soot status (always [`SOOT_NOT_COMPUTED`]).
    pub soot: &'static str,
    /// Overall equivalence ratio `phi`.
    pub equivalence_ratio: f64,
    /// Isobaric pressure [Pa].
    pub pressure_pa: f64,
    /// Reactant inlet temperature [K] defining total adiabatic enthalpy `H_in`.
    pub inlet_temp_k: f64,
    /// Finite-rate post-flame hot-gas residence duration [s].
    pub residence_time_s: f64,
    /// Final post-reaction gas temperature [K].
    pub final_temp_k: f64,
    /// GRI-Mech 3.0 adiabatic flame equilibrium temperature [K] at `(H_in, P)`.
    pub equilibrium_temp_k: f64,
    /// Finite-rate `NO` wet mole fraction.
    pub y_no: f64,
    /// Finite-rate `NO2` wet mole fraction.
    pub y_no2: f64,
    /// Finite-rate `N2O` wet mole fraction.
    pub y_n2o: f64,
    /// Finite-rate `NOx = NO + NO2` wet mole fraction.
    pub y_nox: f64,
    /// Finite-rate `CO` wet mole fraction.
    pub y_co: f64,
    /// Finite-rate `CO2` wet mole fraction.
    pub y_co2: f64,
    /// Finite-rate `O2` wet mole fraction.
    pub y_o2: f64,
    /// Finite-rate `H2O` wet mole fraction.
    pub y_h2o: f64,
    /// Adiabatic equilibrium `NO` wet mole fraction at `(H_in, P)`.
    pub equilibrium_y_no: f64,
    /// Adiabatic equilibrium `NO2` wet mole fraction at `(H_in, P)`.
    pub equilibrium_y_no2: f64,
    /// Adiabatic equilibrium `NO` [ppm wet].
    pub equilibrium_no_ppm_wet: f64,
    /// Rating-sheet conversions (`ppm` dry at stated `O2`, `mg/kWh`, `ng/J`).
    pub rating_sheet: RatingSheetEmissions,
    /// Relative nitrogen-atom balance residual `|N_final - N_init| / N_init` across all 53 species.
    pub nitrogen_atom_relative_residual: f64,
    /// Maximum relative elemental closure residual across `[Ar, C, H, N, O]`.
    pub max_relative_element_residual: f64,
    /// Enthalpy-conservation residual `H_final - H_in` [J].
    pub energy_residual_j: f64,
    /// Number of accepted adaptive implicit time steps.
    pub accepted_steps: usize,
}

/// Predict finite-rate `NO`, `NO2`, `NOx`, and `CO` emissions of a methane or
/// natural-gas burner using the complete 53-species / 325-reaction GRI-Mech 3.0
/// mechanism at exact reactant enthalpy `H_in(inlet_temp_k)` and isobaric
/// pressure `pressure_pa`.
///
/// The hot-gas parcel starts from the nitrogen-frozen (`N2`-only) flame
/// equilibrium state at `(H_in, pressure_pa)`—preserving exact enthalpy and
/// elemental inventory with zero pre-formed `NO`/`NO2`—and integrates all 53
/// species and 325 elementary channels for `residence_time_s`, returning
/// rating-sheet units (`ppm` dry at `reference_o2_dry_fraction`, `mg/kWh` LHV
/// and HHV as `NO2` equivalent, and `ng/J` HHV) alongside adiabatic equilibrium
/// `NO` and nitrogen-atom balance verification.
///
/// Refuses fuels outside methane and natural gas with
/// [`BurnerError::UnsupportedEmissionsFuel`].
#[allow(clippy::too_many_lines)]
pub fn run_gri30_burner_emissions_audit(
    fuel: &BurnerEmissionsFuel,
    equivalence_ratio: f64,
    pressure_pa: f64,
    inlet_temp_k: f64,
    residence_time_s: f64,
    reference_o2_dry_fraction: f64,
    mut cancelled: impl FnMut() -> bool,
) -> Result<Gri30BurnerEmissionsReport, BurnerError> {
    if cancelled() {
        return Err(BurnerError::Cancelled);
    }
    let [x_ch4, x_c2h6, x_c3h8, x_n2_fuel, x_co2_fuel] = fuel.validated_mole_fractions()?;
    if !positive_finite(equivalence_ratio)
        || !positive_finite(pressure_pa)
        || !(20_000.0..=500_000.0).contains(&pressure_pa)
        || !inlet_temp_k.is_finite()
        || !(250.0..=1_500.0).contains(&inlet_temp_k)
        || !positive_finite(residence_time_s)
        || !reference_o2_dry_fraction.is_finite()
        || !(0.0..0.20).contains(&reference_o2_dry_fraction)
    {
        return Err(BurnerError::InvalidInput(
            "invalid GRI-Mech 3.0 burner emissions parameters",
        ));
    }
    let (lean_limit, rich_limit) = BurnerFuel::Methane.flammability_limits();
    if equivalence_ratio < lean_limit || equivalence_ratio > rich_limit {
        return Err(BurnerError::FlameOut {
            equivalence_ratio,
            lean_limit,
            rich_limit,
        });
    }

    let mechanism = cantera_gri30(Gri30Calorics::ContinuousAt300K)
        .map_err(|e| BurnerError::KineticsAudit(e.to_string()))?;
    let full_models = mechanism.thermodynamics().models();
    let ns = GRI30_SPECIES.len();

    let o2_stoich = 2.0 * x_ch4 + 3.5 * x_c2h6 + 5.0 * x_c3h8;
    if !positive_finite(o2_stoich) {
        return Err(BurnerError::NoCombustibleFuel);
    }
    let n_o2_rel = o2_stoich / equivalence_ratio;
    let n_n2_air_rel = n_o2_rel * AIR_N2_TO_O2_MOL;
    let n_n2_rel = n_n2_air_rel + x_n2_fuel;
    let n_rel_tot = x_ch4 + x_c2h6 + x_c3h8 + x_co2_fuel + n_o2_rel + n_n2_rel;
    let parcel_moles = (pressure_pa * 1.0e-3) / (R_GAS * inlet_temp_k);
    let unit = parcel_moles / n_rel_tot;

    let gri30_index = |name: &str| -> Result<usize, BurnerError> {
        GRI30_SPECIES
            .iter()
            .position(|&s| s == name)
            .ok_or_else(|| BurnerError::KineticsAudit(format!("missing GRI-30 species {name}")))
    };

    // Build exact unburned reactant vector in full 53-species GRI-30 order.
    let mut n_feed_53 = vec![0.0_f64; ns];
    let mut feed_pairs: Vec<(SpeciesId, Amount)> = Vec::with_capacity(6);
    for (name, rel) in [
        ("CH4", x_ch4),
        ("C2H6", x_c2h6),
        ("C3H8", x_c3h8),
        ("CO2", x_co2_fuel),
        ("O2", n_o2_rel),
        ("N2", n_n2_rel),
    ] {
        if rel > 0.0 {
            let amt = rel * unit;
            n_feed_53[gri30_index(name)?] = amt;
            feed_pairs.push((species_id(name)?, Amount::new(amt)));
        }
    }

    // Exact reactant total enthalpy H_in(inlet_temp_k) on GRI-30 NASA-9 models.
    let mut h_in_sum = NeumaierSum::default();
    for (idx, &n) in n_feed_53.iter().enumerate() {
        if n > 0.0 {
            h_in_sum.add(n * species_molar_enthalpy(&full_models[idx], inlet_temp_k)?);
        }
    }
    let h_in = h_in_sum.value();
    if !h_in.is_finite() {
        return Err(BurnerError::Thermochemistry(
            "non-finite reactant enthalpy for burner emissions".into(),
        ));
    }

    // Exact parcel fuel chemical energy (LHV and HHV) from GRI-30 standard enthalpies at 300 K.
    let t_ref = Temperature::new(GRI30_MIN_TEMP_K);
    let h_ch4_ref = eval_h_mol(&full_models[gri30_index("CH4")?], t_ref)?;
    let h_c2h6_ref = eval_h_mol(&full_models[gri30_index("C2H6")?], t_ref)?;
    let h_c3h8_ref = eval_h_mol(&full_models[gri30_index("C3H8")?], t_ref)?;
    let h_co2_ref = eval_h_mol(&full_models[gri30_index("CO2")?], t_ref)?;
    let h_h2o_ref = eval_h_mol(&full_models[gri30_index("H2O")?], t_ref)?;
    let h_o2_ref = eval_h_mol(&full_models[gri30_index("O2")?], t_ref)?;

    let lhv_ch4 = h_ch4_ref + 2.0 * h_o2_ref - h_co2_ref - 2.0 * h_h2o_ref;
    let lhv_c2h6 = h_c2h6_ref + 3.5 * h_o2_ref - 2.0 * h_co2_ref - 3.0 * h_h2o_ref;
    let lhv_c3h8 = h_c3h8_ref + 5.0 * h_o2_ref - 3.0 * h_co2_ref - 4.0 * h_h2o_ref;

    let n_ch4 = x_ch4 * unit;
    let n_c2h6 = x_c2h6 * unit;
    let n_c3h8 = x_c3h8 * unit;
    let e_fuel_lhv_j = n_ch4 * lhv_ch4 + n_c2h6 * lhv_c2h6 + n_c3h8 * lhv_c3h8;
    let n_h2o_stoich = 2.0 * n_ch4 + 3.0 * n_c2h6 + 4.0 * n_c3h8;
    let e_fuel_hhv_j = e_fuel_lhv_j + n_h2o_stoich * H_FG_H2O_298K_J_MOL;
    if !positive_finite(e_fuel_lhv_j) || !positive_finite(e_fuel_hhv_j) {
        return Err(BurnerError::NoCombustibleFuel);
    }

    // 1. Full [C, H, N, O] GRI-30 adiabatic flame equilibrium (for equilibrium NO / NO2).
    let nox_eq_bank = build_subbank(full_models, &NOX_EQ_BANK_SPECIES, &NOX_EQ_BANK_ATOMS)?;
    let eq_controls = hp_controls(h_in.abs().max(e_fuel_lhv_j).max(1.0));
    let eq_sol = nox_eq_bank
        .equilibrate_hp_enthalpy(
            Pressure::new(pressure_pa),
            &feed_pairs,
            Energy::new(h_in),
            eq_controls,
            &mut cancelled,
        )
        .map_err(map_eq_error)?;
    let equilibrium_temp_k = eq_sol.temperature().value();
    let equilibrium_y_no = mole_fraction_of(&eq_sol, "NO");
    let equilibrium_y_no2 = mole_fraction_of(&eq_sol, "NO2");

    // 2. Nitrogen-frozen (N2-only) post-flame equilibrium at exact H_in(inlet_temp_k).
    let n_frozen_bank = build_subbank(full_models, &N_FROZEN_FLAME_SPECIES, &N_FROZEN_FLAME_ATOMS)?;
    let frozen_sol = n_frozen_bank
        .equilibrate_hp_enthalpy(
            Pressure::new(pressure_pa),
            &feed_pairs,
            Energy::new(h_in),
            eq_controls,
            &mut cancelled,
        )
        .map_err(map_eq_error)?;
    let mut n_post_flame = vec![0.0_f64; ns];
    for sp in frozen_sol.species() {
        let pos = gri30_index(sp.species.as_str())?;
        n_post_flame[pos] = sp.amount.value();
    }
    // Lock strictly inert N2 molar amount to reactant inventory to eliminate 1-ULP drift.
    let n2_pos = gri30_index("N2")?;
    n_post_flame[n2_pos] = n_feed_53[n2_pos];
    let h_tol = (1.0e-12 * h_in.abs().max(1.0)).max(1.0e-12);
    let t_post_flame = resolve_adiabatic_temp(
        full_models,
        &n_post_flame,
        h_in,
        h_tol,
        frozen_sol.temperature().value(),
    )?
    .unwrap_or_else(|| frozen_sol.temperature().value());

    // 3. Full 53-species / 325-reaction GRI-Mech 3.0 finite-rate integration.
    let dt_max_cap = (residence_time_s * 0.25).max(2.0e-3).min(residence_time_s);
    let integration = integrate_gri30_isobaric_adiabatic_with_opts(
        &mechanism,
        &n_post_flame,
        pressure_pa,
        t_post_flame,
        residence_time_s,
        Gri30IntegrationOpts {
            dt_max_cap_s: dt_max_cap,
            atol_mol: (1.0e-14 * parcel_moles).max(1.0e-18),
            max_step_attempts: 4_000,
            logarithmic_cap: true,
        },
        &mut cancelled,
    )?;

    // Audit elemental and nitrogen-atom closure against original unburned reactants.
    let n_elem_res = gri30_element_residual(&mechanism, &n_feed_53, &integration.amounts)?;
    let nitrogen_res = gri30_nitrogen_atom_residual(&mechanism, &n_feed_53, &integration.amounts)?;
    if !n_elem_res.is_finite() || n_elem_res > 1.0e-9 {
        return Err(BurnerError::KineticsAudit(format!(
            "GRI-30 emissions elemental residual {n_elem_res:.3e} exceeded 1e-9"
        )));
    }
    let (h_final, _) = eval_mixture_h_cp(full_models, &integration.amounts, integration.final_temp_k)?;
    let energy_residual_j = h_final - h_in;

    let mut total_moles = NeumaierSum::default();
    for &n in &integration.amounts {
        total_moles.add(n);
    }
    let n_tot = total_moles.value();
    if !positive_finite(n_tot) {
        return Err(BurnerError::KineticsAudit(
            "non-positive final moles in burner emissions integration".into(),
        ));
    }

    let n_no = integration.amounts[gri30_index("NO")?];
    let n_no2 = integration.amounts[gri30_index("NO2")?];
    let n_n2o = integration.amounts[gri30_index("N2O")?];
    let n_nox = n_no + n_no2;
    let n_co = integration.amounts[gri30_index("CO")?];
    let n_co2 = integration.amounts[gri30_index("CO2")?];
    let n_o2 = integration.amounts[gri30_index("O2")?];
    let n_h2o = integration.amounts[gri30_index("H2O")?];

    let y_no = n_no / n_tot;
    let y_no2 = n_no2 / n_tot;
    let y_n2o = n_n2o / n_tot;
    let y_nox = n_nox / n_tot;
    let y_co = n_co / n_tot;
    let y_co2 = n_co2 / n_tot;
    let y_o2 = n_o2 / n_tot;
    let y_h2o = n_h2o / n_tot;

    let n_dry = (n_tot - n_h2o).max(1.0e-30);
    let x_o2_dry = n_o2 / n_dry;
    let x_o2_air = 1.0 / (1.0 + AIR_N2_TO_O2_MOL);
    let o2_denom = (x_o2_air - x_o2_dry).max(1.0e-9);
    let o2_corr = (x_o2_air - reference_o2_dry_fraction) / o2_denom;

    let no_ppm_dry_at_ref_o2 = (n_no / n_dry) * o2_corr * 1.0e6;
    let no2_ppm_dry_at_ref_o2 = (n_no2 / n_dry) * o2_corr * 1.0e6;
    let nox_ppm_dry_at_ref_o2 = (n_nox / n_dry) * o2_corr * 1.0e6;
    let co_ppm_dry_at_ref_o2 = (n_co / n_dry) * o2_corr * 1.0e6;

    // Mass emissions in mg/kWh (LHV & HHV) and ng/J (HHV); NOx as NO2 equivalent.
    let nox_mass_kg = n_nox * M_NO2;
    let co_mass_kg = n_co * M_CO;
    let e_lhv_kwh = e_fuel_lhv_j / 3.6e6;
    let e_hhv_kwh = e_fuel_hhv_j / 3.6e6;

    let rating_sheet = RatingSheetEmissions {
        reference_o2_dry_fraction,
        exhaust_o2_dry_fraction: x_o2_dry,
        exhaust_o2_wet_fraction: y_o2,
        exhaust_h2o_wet_fraction: y_h2o,
        no_ppm_wet: y_no * 1.0e6,
        no2_ppm_wet: y_no2 * 1.0e6,
        nox_ppm_wet: y_nox * 1.0e6,
        co_ppm_wet: y_co * 1.0e6,
        no_ppm_dry_at_ref_o2,
        no2_ppm_dry_at_ref_o2,
        nox_ppm_dry_at_ref_o2,
        co_ppm_dry_at_ref_o2,
        nox_mg_per_kwh_lhv: (nox_mass_kg * 1.0e6) / e_lhv_kwh,
        nox_mg_per_kwh_hhv: (nox_mass_kg * 1.0e6) / e_hhv_kwh,
        nox_ng_per_j_hhv: (nox_mass_kg * 1.0e12) / e_fuel_hhv_j,
        co_mg_per_kwh_lhv: (co_mass_kg * 1.0e6) / e_lhv_kwh,
        co_mg_per_kwh_hhv: (co_mass_kg * 1.0e6) / e_hhv_kwh,
        co_ng_per_j_hhv: (co_mass_kg * 1.0e12) / e_fuel_hhv_j,
    };

    Ok(Gri30BurnerEmissionsReport {
        authority: BURNER_AUTHORITY_TAG,
        grade: "ungraded",
        fuel: fuel.label(),
        mechanism: "cantera-v3.2.0-gri30-continuous-300k",
        soot: SOOT_NOT_COMPUTED,
        equivalence_ratio,
        pressure_pa,
        inlet_temp_k,
        residence_time_s,
        final_temp_k: integration.final_temp_k,
        equilibrium_temp_k,
        y_no,
        y_no2,
        y_n2o,
        y_nox,
        y_co,
        y_co2,
        y_o2,
        y_h2o,
        equilibrium_y_no,
        equilibrium_y_no2,
        equilibrium_no_ppm_wet: equilibrium_y_no * 1.0e6,
        rating_sheet,
        nitrogen_atom_relative_residual: nitrogen_res,
        max_relative_element_residual: n_elem_res,
        energy_residual_j,
        accepted_steps: integration.accepted_steps,
    })
}

/// Estimate the physical hot-gas flame-zone residence time `H_gap / u_eff` [s]
/// of a [`BurnerConfig`] operating at [`BurnerOperatingPoint`] from the same
/// momentum-and-buoyancy jet kinematics used by the burner heat-transfer solver.
#[must_use]
pub fn estimate_burner_flame_residence_time_s(
    config: &BurnerConfig,
    op: &BurnerOperatingPoint,
    ambient_pressure_pa: f64,
) -> f64 {
    if !op.flame_lit || op.adiabatic_flame_temp_k <= 300.0 || op.fuel_mass_rate_kg_s <= 0.0 {
        return 0.0;
    }
    let t_amb = 300.0;
    let m_mix_est = 0.0275;
    let rho_flame = (ambient_pressure_pa * m_mix_est) / (R_GAS * op.adiabatic_flame_temp_k);
    let rho_in = (ambient_pressure_pa * 0.0285) / (R_GAS * t_amb);
    let m_prim = op.fuel_mass_rate_kg_s + config.primary_air_fraction * op.air_mass_rate_kg_s;
    let u_cold = m_prim / (rho_in * config.port_total_area_m2);
    let u_jet = if config.style == BurnerStyle::Infrared {
        u_cold
    } else {
        u_cold * sqrt(rho_in / rho_flame)
    };
    let u_buoy = sqrt(
        2.0 * G_GRAV
            * config.standoff_gap_m
            * ((op.adiabatic_flame_temp_k - t_amb).max(0.0) / t_amb),
    );
    let u_eff = sqrt(u_jet * u_jet + u_buoy * u_buoy).max(0.05);
    (config.standoff_gap_m / u_eff).clamp(1.0e-4, 0.25)
}

/// Evaluate finite-rate GRI-Mech 3.0 `NO`, `NO2`, `NOx`, and `CO` emissions
/// for a configured commercial gas burner at its operating point.
///
/// Uses the burner's altitude-adjusted equivalence ratio `phi_eff` and
/// emergent jet transit residence time `H_gap / u_eff`, refusing fuels outside
/// methane / natural gas (`Propane`, low-`CH4` blends) with
/// [`BurnerError::UnsupportedEmissionsFuel`].
pub fn evaluate_burner_emissions(
    config: &BurnerConfig,
    inlet_temp_k: f64,
    pan_temp_k: f64,
    turndown_u: f64,
    ambient_pressure_pa: f64,
    reference_o2_dry_fraction: f64,
    mut cancelled: impl FnMut() -> bool,
) -> Result<Gri30BurnerEmissionsReport, BurnerError> {
    if cancelled() {
        return Err(BurnerError::Cancelled);
    }
    config.validate()?;
    let emissions_fuel = BurnerEmissionsFuel::from_burner_fuel(config.fuel)?;
    if !positive_finite(turndown_u) || turndown_u > 1.0 {
        return Err(BurnerError::InvalidInput(
            "turndown_u must lie in (0, 1] to evaluate lit burner emissions",
        ));
    }
    let bank = BurnerThermochemBank::new()?;
    let fuel_y = config.fuel.mass_fractions();
    let air_y = dry_air_mass_fractions();
    let fuel_h = bank.specific_enthalpy_janaf_j_kg(inlet_temp_k, &fuel_y)?;
    let air_h = bank.specific_enthalpy_janaf_j_kg(inlet_temp_k, &air_y)?;
    let op = bank.evaluate_operating_point(
        config,
        fuel_h,
        &fuel_y,
        air_h,
        &air_y,
        pan_temp_k,
        turndown_u,
        ambient_pressure_pa,
        &mut cancelled,
    )?;
    let residence_time_s = estimate_burner_flame_residence_time_s(config, &op, ambient_pressure_pa);
    run_gri30_burner_emissions_audit(
        &emissions_fuel,
        op.equivalence_ratio,
        ambient_pressure_pa,
        inlet_temp_k,
        residence_time_s,
        reference_o2_dry_fraction,
        cancelled,
    )
}

/// Canonical standard dry-air `kitchen_gas_v1` mass fractions (`23.2% O2 / 76.8% N2`
/// derived from `O2 + 3.76 N2` molar dry air using GRI-Mech 3.0 molar masses).
#[must_use]
pub fn dry_air_mass_fractions() -> [f64; KITCHEN_GAS_SPECIES_COUNT] {
    let m_o2 = M_O2;
    let m_n2 = AIR_N2_TO_O2_MOL * M_N2;
    let m_tot = m_o2 + m_n2;
    let mut y = [0.0; KITCHEN_GAS_SPECIES_COUNT];
    y[SLOT_O2] = m_o2 / m_tot;
    y[SLOT_N2] = m_n2 / m_tot;
    y
}

// -----------------------------------------------------------------------------
// Emergent Impinging-Jet + WSGGM Flame Radiation + Ceramic Plaque Physics
// -----------------------------------------------------------------------------

struct ImpingingHeatResult {
    q_conv_w: f64,
    q_rad_gas_w: f64,
    q_rad_plaque_w: f64,
    q_total_w: f64,
    h_conv_w_m2_k: f64,
    reynolds_d: f64,
    nusselt_d: f64,
    ntu: f64,
    eps_gas: f64,
    view_factor: f64,
}

/// Smith, Shen & Friedman (1982) 3-gray-gas WSGGM total emissivity for
/// non-luminous `CO2`/`H2O` combustion products.
fn wsggm_gas_emissivity(temp_k: f64, p_co2_plus_h2o_pa: f64, beam_length_m: f64) -> f64 {
    let p_l = (p_co2_plus_h2o_pa / SEA_LEVEL_PRESSURE_PA) * beam_length_m;
    if p_l <= 0.0 {
        return 0.0;
    }
    let t2 = temp_k * temp_k;
    let t3 = t2 * temp_k;
    let mut eps = 0.0;
    for (k_j, b) in WSGGM_K_ATM_M.iter().zip(&WSGGM_B_COEFFS) {
        let a_j = b[0] + b[1] * temp_k + b[2] * t2 + b[3] * t3;
        if a_j > 0.0 {
            eps += a_j * (1.0 - exp(-k_j * p_l));
        }
    }
    eps.clamp(0.0, 0.95)
}

/// Exact analytic radiation view factor `F_{1->2}` between two coaxial parallel
/// disks of radii `r1_m` (flame/plaque) and `r2_m` (pan bottom) separated by `h_m`.
fn coaxial_disk_view_factor(r1_m: f64, r2_m: f64, h_m: f64) -> f64 {
    let r1 = r1_m / h_m;
    let r2 = r2_m / h_m;
    let x = 1.0 + (1.0 + r2 * r2) / (r1 * r1);
    let ratio = r2 / r1;
    let disc = (x * x - 4.0 * ratio * ratio).max(0.0);
    (0.5 * (x - sqrt(disc))).clamp(0.0, 1.0)
}

/// Martin (1977) *Advances in Heat Transfer* Vol. 13, Eq. (21) area-averaged
/// Nusselt number for a single/equivalent round impinging nozzle over a target
/// disk of radius `R_pan` at standoff `H_gap`.
fn martin_1977_impinging_nu(re_d: f64, pr: f64, h_over_d: f64, r_over_d: f64) -> f64 {
    let rd = r_over_d.max(1.6);
    let hd = h_over_d.max(1.0);
    let f_re = 2.0 * sqrt(re_d) * sqrt(1.0 + 0.005 * pow(re_d, 0.55));
    let g_geom = (1.0 / rd) * (1.0 - 1.1 / rd) / (1.0 + 0.1 * (hd - 6.0) / rd);
    pow(pr, 0.42) * g_geom * f_re
}

/// Flue-gas dynamic viscosity [Pa s] via Sutherland's law for N2-dominated
/// combustion gas at film temperature `t_film_k`.
fn flue_gas_viscosity_pa_s(t_film_k: f64) -> f64 {
    const MU_0: f64 = 1.716e-5;
    const T_0: f64 = 273.15;
    const S_SUTH: f64 = 110.4;
    let ratio = t_film_k / T_0;
    MU_0 * ratio * sqrt(ratio) * ((T_0 + S_SUTH) / (t_film_k + S_SUTH))
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn compute_impinging_heat_split(
    config: &BurnerConfig,
    m_dot_fuel: f64,
    m_dot_air: f64,
    t_ad: f64,
    t_pan: f64,
    t_amb: f64,
    p_atm_pa: f64,
    y_co2: f64,
    y_h2o: f64,
    m_mix_kg_mol: f64,
    cp_mix_j_kg_k: f64,
) -> ImpingingHeatResult {
    let m_dot_gas = m_dot_fuel + m_dot_air;
    if t_ad <= t_pan || m_dot_gas <= 0.0 {
        return ImpingingHeatResult {
            q_conv_w: 0.0,
            q_rad_gas_w: 0.0,
            q_rad_plaque_w: 0.0,
            q_total_w: 0.0,
            h_conv_w_m2_k: 0.0,
            reynolds_d: 0.0,
            nusselt_d: 0.0,
            ntu: 0.0,
            eps_gas: 0.0,
            view_factor: 0.0,
        };
    }

    let r_pan = 0.5 * config.pan_diameter_m;
    let a_pan = PI * r_pan * r_pan;
    let c_dot = m_dot_gas * cp_mix_j_kg_k;
    let f_burner_pan =
        coaxial_disk_view_factor(config.burner_radius_m, r_pan, config.standoff_gap_m);

    // 1. Self-consistent 3-surface gray diffuse radiosity balance (plaque-pan-ambient)
    //    for porous ceramic Infrared burners, solved first so post-plaque gas temperature
    //    governs downstream convective film properties and buoyancy.
    let mut q_rad_plaque_w = 0.0;
    let mut t_gas_into_conv = t_ad;
    if config.style == BurnerStyle::Infrared {
        let eps_p = config.plaque_emissivity;
        let eps_pan = config.pan_emissivity;
        let a_plaque = PI * config.burner_radius_m * config.burner_radius_m;
        let f_pan_burner = ((a_plaque / a_pan) * f_burner_pan).clamp(0.0, 1.0);
        let refl_p = 1.0 - eps_p;
        let refl_pan = 1.0 - eps_pan;
        let eb_pan = SIGMA_SB * pow4(t_pan);
        let eb_amb = SIGMA_SB * pow4(t_amb);
        let det = 1.0 - (refl_p * f_burner_pan) * (refl_pan * f_pan_burner);
        let h_mat = config.plaque_matrix_htc_w_m2_k;

        let plaque_radiosity = |t_p: f64| -> (f64, f64) {
            let eb_p = SIGMA_SB * pow4(t_p);
            let rhs_p = eps_p * eb_p + refl_p * (1.0 - f_burner_pan) * eb_amb;
            let rhs_pan = eps_pan * eb_pan + refl_pan * (1.0 - f_pan_burner) * eb_amb;
            let j_p = (rhs_p + refl_p * f_burner_pan * rhs_pan) / det;
            let j_pan = (rhs_pan + refl_pan * f_pan_burner * rhs_p) / det;
            let q_out = if refl_p > 1.0e-12 {
                a_plaque * (eps_p / refl_p) * (eb_p - j_p)
            } else {
                a_plaque * (eb_p - f_burner_pan * j_pan - (1.0 - f_burner_pan) * eb_amb)
            };
            let q_to_pan = (a_plaque * f_burner_pan * (j_p - j_pan)).max(0.0);
            (q_out, q_to_pan)
        };

        let mut lo_p = t_pan;
        let mut hi_p = t_ad;
        for _ in 0..56 {
            let mid = 0.5 * (lo_p + hi_p);
            let conv_in = a_plaque * h_mat * (t_ad - mid);
            let (rad_out, _) = plaque_radiosity(mid);
            if conv_in > rad_out {
                lo_p = mid;
            } else {
                hi_p = mid;
            }
        }
        let t_plaque = 0.5 * (lo_p + hi_p);
        let (q_plaque_total, q_to_pan) = plaque_radiosity(t_plaque);
        q_rad_plaque_w = q_to_pan;
        t_gas_into_conv = (t_ad - q_plaque_total.max(0.0) / c_dot).max(t_pan + 10.0);
    }

    // 2. Thermophysical flue-gas properties at the post-plaque / flame film temperature.
    let t_film = 0.5 * (t_gas_into_conv + t_pan);
    let mu_g = flue_gas_viscosity_pa_s(t_film);
    let pr = 0.72;
    let k_g = mu_g * cp_mix_j_kg_k / pr;

    let rho_flame = (p_atm_pa * m_mix_kg_mol) / (R_GAS * t_gas_into_conv);
    let rho_in = (p_atm_pa * 0.0285) / (R_GAS * t_amb);

    // Axial momentum conservation across a free constant-pressure flame sheet for
    // discrete-port burners: rho_in * u_cold^2 = rho_flame * u_hot^2. For porous
    // ceramic Infrared plaques, combustion stabilizes inside the porous matrix,
    // dissipating expansion momentum before exiting the plaque face (u_jet = u_cold).
    let d_eq = sqrt((4.0 * config.port_total_area_m2) / PI);
    let m_prim = m_dot_fuel + config.primary_air_fraction * m_dot_air;
    let u_cold = m_prim / (rho_in * config.port_total_area_m2);
    let u_jet = if config.style == BurnerStyle::Infrared {
        u_cold
    } else {
        u_cold * sqrt(rho_in / rho_flame)
    };
    let u_buoy =
        sqrt(2.0 * G_GRAV * config.standoff_gap_m * ((t_gas_into_conv - t_amb).max(0.0) / t_amb));
    let u_eff = sqrt(u_jet * u_jet + u_buoy * u_buoy);

    let re_d = (rho_flame * u_eff * d_eq) / mu_g;

    // 3. Impinging-jet convection + exact single-stream NTU heat-exchanger effectiveness.
    let nu_d = martin_1977_impinging_nu(re_d, pr, config.standoff_gap_m / d_eq, r_pan / d_eq);
    let h_conv = (nu_d * k_g) / d_eq;
    let ntu = (h_conv * a_pan) / c_dot;
    let eps_hx = 1.0 - exp(-ntu);
    let q_conv_w = (c_dot * (t_gas_into_conv - t_pan) * eps_hx).max(0.0);

    // 4. Non-luminous CO2/H2O gas-band flame radiation via Smith-Shen-Friedman WSGGM.
    //    Flame-sheet thickness and emitting disk radius are anchored to burner port
    //    geometry (h_sheet = 2 * d_eq), so increasing standoff gap H_gap strictly
    //    reduces the flame-to-pan view factor F_{flame -> pan}.
    let t_gas_exit_conv = t_gas_into_conv - q_conv_w / c_dot;
    let t_g_mean = 0.5 * (t_gas_into_conv + t_gas_exit_conv);
    let h_sheet = 2.0 * d_eq;
    let l_beam = 1.8 * h_sheet;
    let eps_gas = wsggm_gas_emissivity(t_g_mean, (y_co2 + y_h2o) * p_atm_pa, l_beam);
    let r_flame = r_pan.min(config.burner_radius_m + 0.5 * h_sheet);
    let f_gas = coaxial_disk_view_factor(r_flame, r_pan, config.standoff_gap_m);
    let a_flame = PI * r_flame * r_flame;
    let q_rad_gas_w = if eps_gas > 1.0e-9 && t_g_mean > t_pan {
        let eps_net_g = 1.0 / (1.0 / eps_gas + 1.0 / config.pan_emissivity - 1.0);
        (a_flame * f_gas * eps_net_g * SIGMA_SB * (pow4(t_g_mean) - pow4(t_pan))).max(0.0)
    } else {
        0.0
    };

    let q_total_w = q_conv_w + q_rad_gas_w + q_rad_plaque_w;
    ImpingingHeatResult {
        q_conv_w,
        q_rad_gas_w,
        q_rad_plaque_w,
        q_total_w,
        h_conv_w_m2_k: h_conv,
        reynolds_d: re_d,
        nusselt_d: nu_d,
        ntu,
        eps_gas,
        view_factor: f_gas,
    }
}

// -----------------------------------------------------------------------------
// fs-ports::Component Adapter (`#[cfg(feature = "component")]`)
// -----------------------------------------------------------------------------

/// Accepted and candidate state of [`CombustionBurnerComponent`].
///
/// The flame zone is modeled as quasi-steady at kitchen timescales (`0.0 kg`
/// stored mass, `0.0 J` stored energy inside the burner control volume), while
/// retaining the last accepted flame telemetry and step-averaged reactive
/// species production rates [kg/s] for snapshot serialization and KM6.1a
/// [`Component::carried_production`] elemental audits.
#[cfg(feature = "component")]
#[derive(Debug, Clone, PartialEq)]
pub struct CombustionBurnerState {
    /// Whether the flame was lit on the last accepted step.
    pub flame_lit: bool,
    /// Last accepted adiabatic flame temperature [K] (`0.0` when off).
    pub adiabatic_flame_temp_k: f64,
    /// Last accepted post-pan exhaust temperature [K] (`0.0` when off).
    pub exhaust_temp_k: f64,
    /// Last accepted effective equivalence ratio `phi` (`0.0` when off).
    pub equivalence_ratio: f64,
    /// Last accepted emergent pan heat transfer rate [W] (`0.0` when off).
    pub pan_heat_w: f64,
    /// Last accepted emergent pan thermal efficiency (`0.0` when off).
    pub pan_efficiency: f64,
    /// Last accepted net internal reactive species production rates [kg/s]
    /// in `kitchen_gas_v1` wire order `[H2O, C2H5OH, CO2, O2, N2, CH4, C3H8, CO, grease_vapor]`.
    pub species_production_kg_s: [f64; KITCHEN_GAS_SPECIES_COUNT],
}

#[cfg(feature = "component")]
impl CombustionBurnerState {
    /// Initial unlit burner state with zero heat and zero species production.
    #[must_use]
    pub const fn off() -> Self {
        Self {
            flame_lit: false,
            adiabatic_flame_temp_k: 0.0,
            exhaust_temp_k: 0.0,
            equivalence_ratio: 0.0,
            pan_heat_w: 0.0,
            pan_efficiency: 0.0,
            species_production_kg_s: [0.0; KITCHEN_GAS_SPECIES_COUNT],
        }
    }

    fn is_valid(&self) -> bool {
        let scalars_ok = self.adiabatic_flame_temp_k.is_finite()
            && self.adiabatic_flame_temp_k >= 0.0
            && self.exhaust_temp_k.is_finite()
            && self.exhaust_temp_k >= 0.0
            && self.equivalence_ratio.is_finite()
            && self.equivalence_ratio >= 0.0
            && self.pan_heat_w.is_finite()
            && self.pan_heat_w >= 0.0
            && self.pan_efficiency.is_finite()
            && self.pan_efficiency >= 0.0
            && self.pan_efficiency <= 1.0;
        let species_ok = self.species_production_kg_s.iter().all(|v| v.is_finite());
        let off_consistent = self.flame_lit
            || (self.adiabatic_flame_temp_k == 0.0
                && self.exhaust_temp_k == 0.0
                && self.equivalence_ratio == 0.0
                && self.pan_heat_w == 0.0
                && self.pan_efficiency == 0.0
                && self.species_production_kg_s.iter().all(|&v| v == 0.0));
        scalars_ok && species_ok && off_consistent
    }
}

#[cfg(feature = "component")]
impl Default for CombustionBurnerState {
    fn default() -> Self {
        Self::off()
    }
}

/// Source-backed commercial kitchen gas burner implementing `fs_ports::Component`.
///
/// # Ports (declaration order)
/// 0. `fuel_stream` (`kitchen_gas_v1`, `EffortIn`) — incoming CH4/C3H8 fuel manifold stream.
/// 1. `air_stream` (`kitchen_gas_v1`, `EffortIn`) — incoming primary + secondary kitchen air stream.
/// 2. `exhaust_stream` (`kitchen_gas_v1`, `EffortIn`) — outgoing post-pan exhaust plume stream.
/// 3. `pan_heat` (`Heat`, `EffortIn`) — cookware bottom temperature in, negative pan heat rate out.
/// 4. `valve_turndown` (`SignalIn`, width 1) — fuel valve turndown `u in [0, 1]`.
/// 5. `ambient_pressure` (`SignalIn`, width 1) — ambient barometric pressure `P_atm(z)` [Pa].
/// 6. `diagnostics` (`SignalOut`, width 6) — `[T_ad_K, T_exhaust_K, phi, eta_pan, y_CO_exh, lit]`.
#[cfg(feature = "component")]
#[derive(Debug, Clone)]
pub struct CombustionBurnerComponent {
    config: BurnerConfig,
    bank: BurnerThermochemBank,
    ports: Vec<PortSpec>,
    layout: PortLayout,
}

#[cfg(feature = "component")]
impl CombustionBurnerComponent {
    /// Construct a validated commercial gas burner component backed by
    /// `fs-thermochem`'s pinned GRI-Mech 3.0 equilibrium models and the
    /// `kitchen_gas_v1` `"janaf-298.15K-formation"` stream basis.
    pub fn new(config: BurnerConfig) -> Result<Self, BurnerError> {
        config.validate()?;
        let bank = BurnerThermochemBank::new()?;
        let basis = kitchen_gas_v1().map_err(|e| BurnerError::InvalidConfig(leak_or_static(&e)))?;
        let ports = vec![
            PortSpec::identified_stream(
                stable_id("fuel_stream")?,
                PortRole::EffortIn,
                basis.clone(),
            )
            .map_err(|e| BurnerError::InvalidConfig(leak_or_static(&e)))?,
            PortSpec::identified_stream(
                stable_id("air_stream")?,
                PortRole::EffortIn,
                basis.clone(),
            )
            .map_err(|e| BurnerError::InvalidConfig(leak_or_static(&e)))?,
            PortSpec::identified_stream(stable_id("exhaust_stream")?, PortRole::EffortIn, basis)
                .map_err(|e| BurnerError::InvalidConfig(leak_or_static(&e)))?,
            PortSpec::heat(stable_id("pan_heat")?, PortRole::EffortIn)
                .map_err(|e| BurnerError::InvalidConfig(leak_or_static(&e)))?,
            PortSpec::signal_in(stable_id("valve_turndown")?, NonZeroUsize::MIN),
            PortSpec::signal_in(stable_id("ambient_pressure")?, NonZeroUsize::MIN),
            PortSpec::signal_out(
                stable_id("diagnostics")?,
                NonZeroUsize::new(6)
                    .ok_or(BurnerError::InvalidConfig("nonzero diagnostics width"))?,
            ),
        ];
        let layout =
            PortLayout::new(&ports).map_err(|e| BurnerError::InvalidConfig(leak_or_static(&e)))?;
        Ok(Self {
            config,
            bank,
            ports,
            layout,
        })
    }

    /// Borrow the burner's physical hardware configuration.
    #[must_use]
    pub const fn config(&self) -> &BurnerConfig {
        &self.config
    }

    /// Borrow the underlying GRI-Mech 3.0 thermochemical equilibrium bank.
    #[must_use]
    pub const fn thermochem_bank(&self) -> &BurnerThermochemBank {
        &self.bank
    }

    /// Borrow the component's validated port layout.
    #[must_use]
    pub const fn layout(&self) -> &PortLayout {
        &self.layout
    }

    /// Assemble a packed input vector matching [`Self::layout`] for tests and
    /// standalone operating-point checks.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn pack_inputs(
        &self,
        fuel_p_pa: f64,
        fuel_h_j_kg: f64,
        fuel_y: &[f64; KITCHEN_GAS_SPECIES_COUNT],
        air_p_pa: f64,
        air_h_j_kg: f64,
        air_y: &[f64; KITCHEN_GAS_SPECIES_COUNT],
        exhaust_p_pa: f64,
        pan_temp_k: f64,
        turndown_u: f64,
        ambient_pressure_pa: f64,
    ) -> Vec<f64> {
        let mut inputs = vec![0.0; self.layout.input_len()];
        let f_slice = &mut inputs[self.layout.input_range(PORT_FUEL_STREAM)];
        f_slice[STREAM_PRESSURE] = fuel_p_pa;
        f_slice[STREAM_SPECIFIC_ENTHALPY] = fuel_h_j_kg;
        f_slice[STREAM_CARRIED..].copy_from_slice(fuel_y);

        let a_slice = &mut inputs[self.layout.input_range(PORT_AIR_STREAM)];
        a_slice[STREAM_PRESSURE] = air_p_pa;
        a_slice[STREAM_SPECIFIC_ENTHALPY] = air_h_j_kg;
        a_slice[STREAM_CARRIED..].copy_from_slice(air_y);

        let e_slice = &mut inputs[self.layout.input_range(PORT_EXHAUST_STREAM)];
        e_slice[STREAM_PRESSURE] = exhaust_p_pa;
        e_slice[STREAM_SPECIFIC_ENTHALPY] = air_h_j_kg;
        e_slice[STREAM_CARRIED..].copy_from_slice(air_y);

        inputs[self.layout.input_range(PORT_PAN_HEAT)][0] = pan_temp_k;
        inputs[self.layout.input_range(PORT_VALVE_TURNDOWN)][0] = turndown_u;
        inputs[self.layout.input_range(PORT_AMBIENT_PRESSURE)][0] = ambient_pressure_pa;
        inputs
    }
}

#[cfg(feature = "component")]
impl Component for CombustionBurnerComponent {
    type State = CombustionBurnerState;
    type Error = BurnerError;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        if !state.is_valid() {
            return Err(BurnerError::InvalidInput("invalid burner state"));
        }
        Ok(0.0)
    }

    fn stored_mass_kg(&self, state: &Self::State) -> Result<Option<f64>, Self::Error> {
        if !state.is_valid() {
            return Err(BurnerError::InvalidInput("invalid burner state"));
        }
        Ok(Some(0.0))
    }

    fn carried_production(
        &self,
        _old: &Self::State,
        new: &Self::State,
        _dt_s: f64,
        carried: usize,
    ) -> Result<Option<f64>, Self::Error> {
        let Some(&rate) = new.species_production_kg_s.get(carried) else {
            return Ok(None);
        };
        if !rate.is_finite() {
            return Err(BurnerError::InvalidInput("non-finite species production"));
        }
        Ok((rate != 0.0).then_some(rate))
    }

    fn reaction_basis(&self) -> Option<(&ElementalMatrix, &[(SpeciesId, MolarMass)])> {
        Some((self.bank.elemental_matrix(), self.bank.molar_masses()))
    }

    fn end_of_step(&self, _port: usize) -> EndOfStep {
        EndOfStep::Untold
    }

    #[allow(clippy::too_many_lines)]
    fn propose(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        new: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        cx.checkpoint().map_err(|_| BurnerError::Cancelled)?;
        if !old.is_valid() {
            return Err(BurnerError::InvalidInput("invalid accepted burner state"));
        }
        if !positive_finite(dt_s) {
            return Err(BurnerError::InvalidInput(
                "step duration dt_s must be positive and finite",
            ));
        }
        if inputs.len() != self.layout.input_len() {
            return Err(BurnerError::InvalidInput(
                "unexpected burner input vector length",
            ));
        }
        if outputs.len() != self.layout.output_len() {
            return Err(BurnerError::InvalidInput(
                "unexpected burner output vector length",
            ));
        }
        if !inputs.iter().all(|v| v.is_finite()) {
            return Err(BurnerError::InvalidInput(
                "burner inputs contain non-finite value",
            ));
        }

        let fuel_in = &inputs[self.layout.input_range(PORT_FUEL_STREAM)];
        let air_in = &inputs[self.layout.input_range(PORT_AIR_STREAM)];
        let exh_in = &inputs[self.layout.input_range(PORT_EXHAUST_STREAM)];
        let pan_temp_k = inputs[self.layout.input_range(PORT_PAN_HEAT)][0];
        let turndown_u = inputs[self.layout.input_range(PORT_VALVE_TURNDOWN)][0];
        let ambient_pressure_pa = inputs[self.layout.input_range(PORT_AMBIENT_PRESSURE)][0];

        if !positive_finite(fuel_in[STREAM_PRESSURE])
            || !positive_finite(air_in[STREAM_PRESSURE])
            || !positive_finite(exh_in[STREAM_PRESSURE])
        {
            return Err(BurnerError::InvalidInput(
                "stream port pressures must be positive and finite",
            ));
        }

        let mut fuel_y = [0.0; KITCHEN_GAS_SPECIES_COUNT];
        fuel_y.copy_from_slice(&fuel_in[STREAM_CARRIED..]);
        let mut air_y = [0.0; KITCHEN_GAS_SPECIES_COUNT];
        air_y.copy_from_slice(&air_in[STREAM_CARRIED..]);

        let op = self.bank.evaluate_operating_point(
            &self.config,
            fuel_in[STREAM_SPECIFIC_ENTHALPY],
            &fuel_y,
            air_in[STREAM_SPECIFIC_ENTHALPY],
            &air_y,
            pan_temp_k,
            turndown_u,
            ambient_pressure_pa,
            || cx.is_cancel_requested(),
        )?;

        cx.checkpoint().map_err(|_| BurnerError::Cancelled)?;

        // Write candidate state completely (never read stale `new`).
        *new = CombustionBurnerState {
            flame_lit: op.flame_lit,
            adiabatic_flame_temp_k: op.adiabatic_flame_temp_k,
            exhaust_temp_k: op.exhaust_temp_k,
            equivalence_ratio: op.equivalence_ratio,
            pan_heat_w: op.pan_total_heat_w,
            pan_efficiency: op.emergent_pan_efficiency,
            species_production_kg_s: op.species_production_kg_s,
        };

        // Write all port outputs completely (positive flow = into burner).
        outputs.fill(0.0);
        {
            let fuel_out = &mut outputs[self.layout.output_range(PORT_FUEL_STREAM)];
            fuel_out[STREAM_MASS_RATE] = op.fuel_mass_rate_kg_s;
            fuel_out[STREAM_ENTHALPY_RATE] =
                op.fuel_mass_rate_kg_s * fuel_in[STREAM_SPECIFIC_ENTHALPY];
            for (dst, &y) in fuel_out[STREAM_CARRIED..].iter_mut().zip(&fuel_y) {
                *dst = op.fuel_mass_rate_kg_s * y;
            }
        }
        {
            let air_out = &mut outputs[self.layout.output_range(PORT_AIR_STREAM)];
            air_out[STREAM_MASS_RATE] = op.air_mass_rate_kg_s;
            air_out[STREAM_ENTHALPY_RATE] =
                op.air_mass_rate_kg_s * air_in[STREAM_SPECIFIC_ENTHALPY];
            for (dst, &y) in air_out[STREAM_CARRIED..].iter_mut().zip(&air_y) {
                *dst = op.air_mass_rate_kg_s * y;
            }
        }
        {
            let exh_out = &mut outputs[self.layout.output_range(PORT_EXHAUST_STREAM)];
            exh_out[STREAM_MASS_RATE] = -op.exhaust_mass_rate_kg_s;
            exh_out[STREAM_ENTHALPY_RATE] = -op.exhaust_enthalpy_rate_w;
            for (dst, &y) in exh_out[STREAM_CARRIED..]
                .iter_mut()
                .zip(&op.exhaust_mass_fractions)
            {
                *dst = -op.exhaust_mass_rate_kg_s * y;
            }
        }
        // Heat port: EffortIn returns heat rate INTO burner, so heat delivered to pan is negative.
        outputs[self.layout.output_range(PORT_PAN_HEAT)][0] = -op.pan_total_heat_w;

        let diag = &mut outputs[self.layout.output_range(PORT_DIAGNOSTICS)];
        diag[0] = op.adiabatic_flame_temp_k;
        diag[1] = op.exhaust_temp_k;
        diag[2] = op.equivalence_ratio;
        diag[3] = op.emergent_pan_efficiency;
        diag[4] = op.y_co_exhaust;
        diag[5] = if op.flame_lit { 1.0 } else { 0.0 };

        // Nonnegative thermal-transfer entropy generation (Second Law).
        let t_gas_mean = 0.5 * (op.adiabatic_flame_temp_k + op.exhaust_temp_k);
        let s_gen = if op.flame_lit && op.pan_total_heat_w > 0.0 && t_gas_mean > pan_temp_k {
            dt_s * op.pan_total_heat_w * (1.0 / pan_temp_k - 1.0 / t_gas_mean)
        } else {
            0.0
        };

        let h_in_total = op.fuel_mass_rate_kg_s * fuel_in[STREAM_SPECIFIC_ENTHALPY]
            + op.air_mass_rate_kg_s * air_in[STREAM_SPECIFIC_ENTHALPY];
        let e_scale = dt_s
            * h_in_total
                .abs()
                .max(op.exhaust_enthalpy_rate_w.abs())
                .max(op.firing_rate_lhv_w)
                .max(1.0);
        let tol_j = 1.0e-10 * e_scale;
        let residual_j =
            (dt_s * (h_in_total - op.pan_total_heat_w - op.exhaust_enthalpy_rate_w)).abs();

        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: s_gen.max(0.0),
            energy_tolerance_j: tol_j,
            residual: residual_j,
            tolerance: tol_j,
        }))
    }

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-gas::CombustionBurner",
        state_family: "combustion-burner-v1",
        schema_grammar: "quasi-steady commercial kitchen burner flame state: flame_lit flag, adiabatic/exhaust temperatures [K], equivalence ratio, pan heat [W], pan efficiency, and 9 kitchen_gas_v1 species production rates [kg/s]",
        codec_grammar: "15 u64 words: word 0 flame_lit (0|1), words 1..6 f64 bits for T_ad, T_exhaust, phi, pan_heat_w, pan_efficiency, words 6..15 f64 bits for kitchen_gas_v1 species production rates",
        codec_version: 1,
    });

    fn encode_state(&self, state: &Self::State, words: &mut Vec<u64>) -> bool {
        if !state.is_valid() {
            return false;
        }
        words.reserve(15);
        words.push(u64::from(state.flame_lit));
        words.push(state.adiabatic_flame_temp_k.to_bits());
        words.push(state.exhaust_temp_k.to_bits());
        words.push(state.equivalence_ratio.to_bits());
        words.push(state.pan_heat_w.to_bits());
        words.push(state.pan_efficiency.to_bits());
        for &rate in &state.species_production_kg_s {
            words.push(rate.to_bits());
        }
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Self::State> {
        if words.len() != 15 {
            return None;
        }
        let flame_lit = match words[0] {
            0 => false,
            1 => true,
            _ => return None,
        };
        let mut species_production_kg_s = [0.0; KITCHEN_GAS_SPECIES_COUNT];
        for (slot, &word) in words[6..15].iter().enumerate() {
            species_production_kg_s[slot] = f64::from_bits(word);
        }
        let state = CombustionBurnerState {
            flame_lit,
            adiabatic_flame_temp_k: f64::from_bits(words[1]),
            exhaust_temp_k: f64::from_bits(words[2]),
            equivalence_ratio: f64::from_bits(words[3]),
            pan_heat_w: f64::from_bits(words[4]),
            pan_efficiency: f64::from_bits(words[5]),
            species_production_kg_s,
        };
        state.is_valid().then_some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(0x4B44_5442_5552_4E31); // "KDTBURN1"
        words.push(self.config.style.discriminant());
        words.push(self.config.fuel.discriminant());
        if let BurnerFuel::MethanePropaneBlend { ch4_mole_fraction } = self.config.fuel {
            words.push(ch4_mole_fraction.to_bits());
        }
        for value in [
            self.config.rated_input_w,
            self.config.pan_diameter_m,
            self.config.standoff_gap_m,
            self.config.burner_radius_m,
            self.config.port_total_area_m2,
            self.config.design_equivalence_ratio,
            self.config.primary_air_fraction,
            self.config.pan_emissivity,
            self.config.regulator_gauge_pressure_pa,
            self.config.lean_flammability_limit,
            self.config.rich_flammability_limit,
            self.config.plaque_emissivity,
            self.config.plaque_matrix_htc_w_m2_k,
        ] {
            words.push(value.to_bits());
        }
    }
}

// -----------------------------------------------------------------------------
// Internal Thermochemistry & Conservation Helpers
// -----------------------------------------------------------------------------

fn positive_finite(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

fn pow4(x: f64) -> f64 {
    let x2 = x * x;
    x2 * x2
}

fn species_id(name: &str) -> Result<SpeciesId, BurnerError> {
    SpeciesId::new(name).map_err(|e| BurnerError::Thermochemistry(e.to_string()))
}

#[cfg(feature = "component")]
fn stable_id(name: &str) -> Result<StableId, BurnerError> {
    StableId::new(name).map_err(|_| BurnerError::InvalidConfig("invalid burner port identifier"))
}

#[cfg(feature = "component")]
fn leak_or_static(_err: &fs_ports::component::ContractViolation) -> &'static str {
    "burner port contract violation"
}

fn validate_mass_fractions(y: &[f64; KITCHEN_GAS_SPECIES_COUNT]) -> Result<(), BurnerError> {
    let mut sum = 0.0;
    for &v in y {
        if !v.is_finite() || v < 0.0 || v > 1.0 + 1.0e-9 {
            return Err(BurnerError::InvalidInput(
                "species mass fractions must be finite and in [0, 1]",
            ));
        }
        sum += v;
    }
    if (sum - 1.0).abs() > 1.0e-12 {
        return Err(BurnerError::InvalidInput(
            "species mass fractions must sum to 1.0 within 1e-12",
        ));
    }
    Ok(())
}

fn equilibrium_controls() -> EquilibriumSolveV1 {
    // Keep the 10x potential-to-balance tolerance ratio matching
    // EquilibriumSolveV1::default() so the max-norm merit function does not
    // stall on cold 300-400 K trace hydrocarbon species while still closing
    // elemental residuals to ~1e-16.
    EquilibriumSolveV1 {
        relative_balance_tolerance: 1.0e-12,
        dimensionless_potential_tolerance: 1.0e-11,
        maximum_iterations: 512,
        maximum_backtracks: 48,
    }
}

fn hp_controls(enthalpy_scale_j: f64) -> EquilibriumEnthalpySolveV1 {
    EquilibriumEnthalpySolveV1 {
        equilibrium: equilibrium_controls(),
        minimum_temperature_k: GRI30_MIN_TEMP_K,
        maximum_temperature_k: GRI30_MAX_TEMP_K,
        enthalpy_tolerance_j: (1.0e-12 * enthalpy_scale_j).max(1.0e-11),
        maximum_temperature_iterations: 96,
    }
}

fn map_eq_error(
    err: fs_thermochem::equilibrium::composition::CompositionEquilibriumErrorV1,
) -> BurnerError {
    match err {
        fs_thermochem::equilibrium::composition::CompositionEquilibriumErrorV1::Cancelled => {
            BurnerError::Cancelled
        }
        other => BurnerError::Thermochemistry(other.to_string()),
    }
}

fn build_subbank<const N: usize>(
    full_models: &[Nasa9StandardStateModelV1],
    species_names: &[&str; N],
    atom_rows: &[[i128; N]; 4],
) -> Result<IdealGasEquilibriumV1, BurnerError> {
    let elements = ["C", "H", "N", "O"]
        .iter()
        .map(|e| ElementId::new(*e))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| BurnerError::Thermochemistry(e.to_string()))?;
    let mut ids = Vec::with_capacity(N);
    let mut models = Vec::with_capacity(N);
    for &name in species_names {
        let id = species_id(name)?;
        let pos = GRI30_SPECIES
            .iter()
            .position(|&s| s == name)
            .ok_or_else(|| {
                BurnerError::Thermochemistry(format!("missing GRI-30 species {name}"))
            })?;
        ids.push(id);
        models.push(full_models[pos].clone());
    }
    let rows: Vec<Vec<i128>> = atom_rows.iter().map(|row| row.to_vec()).collect();
    let elemental = ElementalMatrix::new(elements, ids.clone(), rows)
        .map_err(|e| BurnerError::Thermochemistry(e.to_string()))?;
    let charges = ChargeVector::new(ids, vec![0; N])
        .map_err(|e| BurnerError::Thermochemistry(e.to_string()))?;
    IdealGasEquilibriumV1::new(elemental, charges, models).map_err(map_eq_error)
}

fn eval_h_mol(
    model: &Nasa9StandardStateModelV1,
    temperature: Temperature,
) -> Result<f64, BurnerError> {
    let props = model
        .evaluate_properties(temperature)
        .map_err(|e| BurnerError::Thermochemistry(e.to_string()))?;
    Ok(props.h().value())
}

fn species_molar_enthalpy(
    model: &Nasa9StandardStateModelV1,
    temperature_k: f64,
) -> Result<f64, BurnerError> {
    if temperature_k >= GRI30_MIN_TEMP_K {
        eval_h_mol(model, Temperature::new(temperature_k))
    } else {
        let props = model
            .evaluate_properties(Temperature::new(GRI30_MIN_TEMP_K))
            .map_err(|e| BurnerError::Thermochemistry(e.to_string()))?;
        Ok(props.h().value() + props.cp().value() * (temperature_k - GRI30_MIN_TEMP_K))
    }
}

fn mole_fraction_of(sol: &IdealGasEquilibriumSolutionV1, name: &str) -> f64 {
    sol.species()
        .iter()
        .find(|s| s.species.as_str() == name)
        .map_or(0.0, |s| s.mole_fraction)
}

/// Exact 4-element residual cleanup on `[N2, H2O, CO2, O2|CO]` after
/// `equilibrate_hp_enthalpy` converges to `~1e-13`, bringing `A * (n_exh - n_in)`
/// and `sum(M * (n_exh - n_in))` down to floating-point machine epsilon without
/// ever creating negative species amounts.
fn polish_elemental_closure(n_in: &[f64; 7], n_exh: &mut [f64; 7]) {
    // EXHAUST_BANK_SPECIES: [0:C3H8, 1:CH4, 2:CO, 3:CO2, 4:H2O, 5:N2, 6:O2]
    let mut b_in = [0.0; 4];
    let mut b_exh = [0.0; 4];
    for e in 0..4 {
        for s in 0..7 {
            let a = EXHAUST_BANK_ATOMS[e][s] as f64;
            b_in[e] += a * n_in[s];
            b_exh[e] += a * n_exh[s];
        }
    }
    let dc = b_in[0] - b_exh[0];
    let dh = b_in[1] - b_exh[1];
    let dn = b_in[2] - b_exh[2];
    let dox = b_in[3] - b_exh[3];

    let dn_n2 = 0.5 * dn;
    let dn_h2o = 0.5 * dh;
    let mut dn_co2 = dc;
    let mut dn_o2 = 0.0;
    let mut dn_co = 0.0;

    let rem_o = dox - 2.0 * dn_co2 - dn_h2o;
    let n_tot: f64 = n_exh.iter().sum();
    if n_exh[6] > 1.0e-12 * n_tot && n_exh[6] + 0.5 * rem_o >= 0.0 {
        dn_o2 = 0.5 * rem_o;
    } else if n_exh[2] > 1.0e-12 * n_tot
        && n_exh[2] - rem_o >= 0.0
        && n_exh[3] + dn_co2 + rem_o >= 0.0
    {
        dn_co2 += rem_o;
        dn_co = -rem_o;
    } else {
        return;
    }

    let cand_co = n_exh[2] + dn_co;
    let cand_co2 = n_exh[3] + dn_co2;
    let cand_h2o = n_exh[4] + dn_h2o;
    let cand_n2 = n_exh[5] + dn_n2;
    let cand_o2 = n_exh[6] + dn_o2;
    if cand_co >= 0.0 && cand_co2 >= 0.0 && cand_h2o >= 0.0 && cand_n2 >= 0.0 && cand_o2 >= 0.0 {
        n_exh[2] = cand_co;
        n_exh[3] = cand_co2;
        n_exh[4] = cand_h2o;
        n_exh[5] = cand_n2;
        n_exh[6] = cand_o2;
    }
}

fn max_relative_elemental_residual(n_in: &[f64; 7], n_exh: &[f64; 7]) -> f64 {
    let mut worst = 0.0_f64;
    for row in &EXHAUST_BANK_ATOMS {
        let mut b_in = 0.0;
        let mut b_exh = 0.0;
        for ((&coeff, &ni), &ne) in row.iter().zip(n_in).zip(n_exh) {
            let a = coeff as f64;
            b_in += a * ni;
            b_exh += a * ne;
        }
        if b_in > 0.0 {
            worst = worst.max((b_exh - b_in).abs() / b_in);
        }
    }
    worst
}

// -----------------------------------------------------------------------------
// Complete 53-Species / 325-Reaction GRI-Mech 3.0 Isobaric Adiabatic Integrator
// -----------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct NeumaierSum {
    sum: f64,
    corr: f64,
}

impl NeumaierSum {
    fn add(&mut self, x: f64) {
        let next = self.sum + x;
        if self.sum.abs() >= x.abs() {
            self.corr += (self.sum - next) + x;
        } else {
            self.corr += (x - next) + self.sum;
        }
        self.sum = next;
    }

    fn value(self) -> f64 {
        self.sum + self.corr
    }
}

struct Gri30IsobaricOutcome {
    amounts: Vec<f64>,
    final_temp_k: f64,
    max_relative_element_residual: f64,
    energy_residual_j: f64,
    accepted_steps: usize,
}

fn map_kinetics_error(err: KineticsErrorV1) -> BurnerError {
    match err {
        KineticsErrorV1::Cancelled => BurnerError::Cancelled,
        other => BurnerError::KineticsAudit(other.to_string()),
    }
}

fn eval_mixture_h_cp(
    models: &[Nasa9StandardStateModelV1],
    amounts: &[f64],
    temp_k: f64,
) -> Result<(f64, f64), BurnerError> {
    let t_qty = Temperature::new(temp_k);
    let mut h_sum = NeumaierSum::default();
    let mut cp_sum = NeumaierSum::default();
    for (model, &n) in models.iter().zip(amounts) {
        if n <= 0.0 {
            continue;
        }
        let props = model
            .evaluate_properties(t_qty)
            .map_err(|e| BurnerError::KineticsAudit(e.to_string()))?;
        h_sum.add(n * props.h().value());
        cp_sum.add(n * props.cp().value());
    }
    let h = h_sum.value();
    let cp = cp_sum.value();
    if !h.is_finite() || !positive_finite(cp) {
        return Err(BurnerError::KineticsAudit(
            "non-finite or non-positive GRI-30 mixture enthalpy/Cp".into(),
        ));
    }
    Ok((h, cp))
}

fn resolve_adiabatic_temp(
    models: &[Nasa9StandardStateModelV1],
    amounts: &[f64],
    h_target: f64,
    h_tol: f64,
    hint_k: f64,
) -> Result<Option<f64>, BurnerError> {
    let mut lo = GRI30_MIN_TEMP_K;
    let mut hi = GRI30_MAX_TEMP_K;
    let mut t = hint_k.clamp(lo, hi);
    let (h_init, mut cp) = eval_mixture_h_cp(models, amounts, t)?;
    let mut res = h_init - h_target;
    if res.abs() <= h_tol {
        return Ok(Some(t));
    }
    let (h_lo, _) = eval_mixture_h_cp(models, amounts, lo)?;
    let res_lo = h_lo - h_target;
    if res_lo.abs() <= h_tol {
        return Ok(Some(lo));
    }
    let (h_hi, _) = eval_mixture_h_cp(models, amounts, hi)?;
    let res_hi = h_hi - h_target;
    if res_hi.abs() <= h_tol {
        return Ok(Some(hi));
    }
    if !(res_lo < 0.0 && res_hi > 0.0) {
        return Ok(None);
    }
    for _ in 0..64 {
        if res < 0.0 {
            lo = t;
        } else {
            hi = t;
        }
        let next = t - res / cp;
        t = if next > lo && next < hi {
            next
        } else {
            lo + 0.5 * (hi - lo)
        };
        let (h_cur, cp_cur) = eval_mixture_h_cp(models, amounts, t)?;
        res = h_cur - h_target;
        cp = cp_cur;
        if res.abs() <= h_tol {
            return Ok(Some(t));
        }
        if t == lo || t == hi {
            return Ok(None);
        }
    }
    Ok(None)
}

#[allow(clippy::needless_range_loop)]
fn solve_linear_scaled(a: &mut [f64], b: &mut [f64], scale: &mut [f64], n: usize) -> bool {
    for i in 0..n {
        let row = &a[i * n..(i + 1) * n];
        let mut max_abs = 0.0_f64;
        for &val in row {
            if !val.is_finite() {
                return false;
            }
            max_abs = max_abs.max(val.abs());
        }
        if !positive_finite(max_abs) || !b[i].is_finite() {
            return false;
        }
        scale[i] = max_abs;
    }
    for k in 0..n {
        let mut pivot = k;
        let mut best = a[k * n + k].abs() / scale[k];
        for i in (k + 1)..n {
            let cand = a[i * n + k].abs() / scale[i];
            if cand > best {
                best = cand;
                pivot = i;
            }
        }
        if !best.is_finite() || best <= f64::EPSILON * n as f64 {
            return false;
        }
        if pivot != k {
            for j in 0..n {
                a.swap(k * n + j, pivot * n + j);
            }
            b.swap(k, pivot);
            scale.swap(k, pivot);
        }
        let diag = a[k * n + k];
        for i in (k + 1)..n {
            let factor = a[i * n + k] / diag;
            a[i * n + k] = 0.0;
            for j in (k + 1)..n {
                a[i * n + j] -= factor * a[k * n + j];
            }
            b[i] -= factor * b[k];
        }
    }
    for i in (0..n).rev() {
        let mut acc = NeumaierSum::default();
        acc.add(b[i]);
        for j in (i + 1)..n {
            acc.add(-a[i * n + j] * b[j]);
        }
        b[i] = acc.value() / a[i * n + i];
        if !b[i].is_finite() {
            return false;
        }
    }
    true
}

fn gri30_element_residual(
    mechanism: &IdealGasKineticsV1,
    n_init: &[f64],
    n_final: &[f64],
) -> Result<f64, BurnerError> {
    let matrix = mechanism.thermodynamics().elemental_matrix();
    let mut worst = 0.0_f64;
    for row in 0..matrix.row_count() {
        let mut b_init = NeumaierSum::default();
        let mut b_diff = NeumaierSum::default();
        for (i, (&ni, &nf)) in n_init.iter().zip(n_final).enumerate() {
            let coeff = matrix
                .get(row, i)
                .ok_or_else(|| BurnerError::KineticsAudit("missing element entry".into()))?
                as f64;
            if coeff == 0.0 {
                continue;
            }
            b_init.add(coeff * ni);
            b_diff.add(coeff * (nf - ni));
        }
        let init_val = b_init.value();
        let diff_val = b_diff.value().abs();
        if !init_val.is_finite() || !diff_val.is_finite() {
            return Ok(f64::INFINITY);
        }
        if init_val > 0.0 {
            worst = worst.max(diff_val / init_val);
        } else if diff_val > 0.0 {
            return Ok(f64::INFINITY);
        }
    }
    Ok(worst)
}

fn gri30_nitrogen_atom_residual(
    mechanism: &IdealGasKineticsV1,
    n_init: &[f64],
    n_final: &[f64],
) -> Result<f64, BurnerError> {
    let matrix = mechanism.thermodynamics().elemental_matrix();
    let n_row = matrix
        .elements()
        .iter()
        .position(|e| e.as_str() == "N")
        .ok_or_else(|| BurnerError::KineticsAudit("missing N element row in GRI-30".into()))?;
    let mut b_init = NeumaierSum::default();
    let mut b_diff = NeumaierSum::default();
    for (i, (&ni, &nf)) in n_init.iter().zip(n_final).enumerate() {
        let coeff = matrix
            .get(n_row, i)
            .ok_or_else(|| BurnerError::KineticsAudit("missing N stoichiometry entry".into()))?
            as f64;
        if coeff == 0.0 {
            continue;
        }
        b_init.add(coeff * ni);
        b_diff.add(coeff * (nf - ni));
    }
    let init_val = b_init.value();
    let diff_val = b_diff.value().abs();
    if !init_val.is_finite() || !diff_val.is_finite() {
        return Ok(f64::INFINITY);
    }
    if init_val > 0.0 {
        Ok(diff_val / init_val)
    } else if diff_val > 0.0 {
        Ok(f64::INFINITY)
    } else {
        Ok(0.0)
    }
}

#[derive(Clone, Copy)]
struct Gri30IntegrationOpts {
    dt_max_cap_s: f64,
    atol_mol: f64,
    max_step_attempts: usize,
    logarithmic_cap: bool,
}

fn integrate_gri30_isobaric_adiabatic(
    mechanism: &IdealGasKineticsV1,
    n_init: &[f64],
    pressure_pa: f64,
    initial_temp_k: f64,
    duration_s: f64,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Gri30IsobaricOutcome, BurnerError> {
    integrate_gri30_isobaric_adiabatic_with_opts(
        mechanism,
        n_init,
        pressure_pa,
        initial_temp_k,
        duration_s,
        Gri30IntegrationOpts {
            dt_max_cap_s: 2.0e-3,
            atol_mol: 1.0e-10,
            max_step_attempts: 2_000,
            logarithmic_cap: false,
        },
        cancelled,
    )
}

#[allow(clippy::too_many_lines, clippy::needless_range_loop)]
fn integrate_gri30_isobaric_adiabatic_with_opts(
    mechanism: &IdealGasKineticsV1,
    n_init: &[f64],
    pressure_pa: f64,
    initial_temp_k: f64,
    duration_s: f64,
    opts: Gri30IntegrationOpts,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Gri30IsobaricOutcome, BurnerError> {
    const RTOL: f64 = 1.0e-3;
    const DT_MAX_STEP_K: f64 = 35.0;
    const MAX_NEWTON_ITERS: usize = 16;
    const MAX_BACKTRACKS: usize = 14;
    let atol_mol = opts.atol_mol;
    let max_step_attempts = opts.max_step_attempts;

    let models = mechanism.thermodynamics().models();
    let ns = models.len();
    let nr = mechanism.reactions().len();
    if n_init.len() != ns {
        return Err(BurnerError::KineticsAudit(
            "GRI-30 feed length does not match mechanism species count".into(),
        ));
    }

    let mut work = KineticWorkspaceV1::new(mechanism).map_err(map_kinetics_error)?;

    // Build exact sparse CSR rows of the stoichiometric matrix nu (1,227 nonzeros for GRI-30).
    let mut nu_offsets = Vec::with_capacity(ns + 1);
    let mut nu_entries: Vec<(usize, f64)> = Vec::new();
    nu_offsets.push(0);
    for i in 0..ns {
        for j in 0..nr {
            let coeff =
                mechanism.stoichiometry().get(i, j).ok_or_else(|| {
                    BurnerError::KineticsAudit("missing stoichiometry entry".into())
                })? as f64;
            if coeff != 0.0 {
                nu_entries.push((j, coeff));
            }
        }
        nu_offsets.push(nu_entries.len());
    }

    let (h_target, _) = eval_mixture_h_cp(models, n_init, initial_temp_k)?;
    let h_tol = (1.0e-12 * h_target.abs().max(1.0)).max(1.0e-12);

    let mut n_tot_init_sum = NeumaierSum::default();
    for &n in n_init {
        n_tot_init_sum.add(n);
    }
    let n_tot_init = n_tot_init_sum.value();
    if !positive_finite(n_tot_init) {
        return Err(BurnerError::KineticsAudit(
            "non-positive GRI-30 initial parcel moles".into(),
        ));
    }

    let mut n_cur = n_init.to_vec();
    let mut n_try = vec![0.0_f64; ns];
    let mut cand = vec![0.0_f64; ns];
    let mut conc = vec![0.0_f64; ns];
    let mut res_vec = vec![0.0_f64; ns];
    let mut dt_dn = vec![0.0_f64; ns];
    let mut dil_base = vec![0.0_f64; nr];
    let mut jac_mat = vec![0.0_f64; ns * ns];
    let mut rhs = vec![0.0_f64; ns];
    let mut row_scale = vec![0.0_f64; ns];

    let dt_max = (duration_s * 0.25)
        .min(opts.dt_max_cap_s)
        .max(1.0e-12)
        .min(duration_s);
    let mut dt = 1.0e-6_f64.min(duration_s).min(dt_max);
    let mut t_cur = initial_temp_k;
    let mut elapsed = 0.0_f64;
    let mut accepted_steps = 0_usize;
    let mut rejected_steps = 0_usize;

    while elapsed < duration_s {
        if cancelled() {
            return Err(BurnerError::Cancelled);
        }
        if accepted_steps + rejected_steps >= max_step_attempts {
            return Err(BurnerError::KineticsAudit(format!(
                "GRI-30 integration hit step budget at t={elapsed:.3e}s/{duration_s:.3e}s"
            )));
        }
        let rem = duration_s - elapsed;
        let dyn_cap = if opts.logarithmic_cap {
            (elapsed * 0.5).max(5.0e-5).min(dt_max)
        } else {
            dt_max
        };
        dt = dt.min(rem).min(dyn_cap);
        if !positive_finite(dt) || (dt < rem && elapsed + dt == elapsed) {
            return Err(BurnerError::KineticsAudit(
                "GRI-30 adaptive step underflowed representable time".into(),
            ));
        }

        n_try.copy_from_slice(&n_cur);
        let mut t_try = t_cur;
        let mut converged = false;
        let mut used_iters = 0_usize;

        for iter in 0..MAX_NEWTON_ITERS {
            if cancelled() {
                return Err(BurnerError::Cancelled);
            }
            used_iters = iter + 1;

            let mut n_tot_sum = NeumaierSum::default();
            for &n in &n_try {
                n_tot_sum.add(n);
            }
            let n_tot = n_tot_sum.value();
            if !positive_finite(n_tot) {
                break;
            }
            let volume_m3 = (n_tot * R_GAS * t_try) / pressure_pa;
            if !positive_finite(volume_m3) {
                break;
            }
            for i in 0..ns {
                conc[i] = n_try[i] / volume_m3;
            }

            mechanism
                .evaluate(Temperature::new(t_try), &conc, &mut work, &mut *cancelled)
                .map_err(map_kinetics_error)?;

            let sp_rates = work.species_rates();
            let mut res_norm = 0.0_f64;
            let mut all_zero_res = true;
            for i in 0..ns {
                let r_i = (n_try[i] - n_cur[i]) - dt * (volume_m3 * sp_rates[i]);
                res_vec[i] = r_i;
                if r_i != 0.0 {
                    all_zero_res = false;
                }
                let sc = atol_mol + RTOL * n_try[i].abs().max(n_cur[i].abs());
                res_norm = res_norm.max(r_i.abs() / sc);
            }
            if !res_norm.is_finite() {
                break;
            }
            if res_norm <= 0.05 && (iter > 0 || all_zero_res) {
                converged = true;
                break;
            }

            // Assemble exact isobaric adiabatic 53x53 Newton Jacobian:
            //   J_n = d(V * nu * r)/dn + [d(V * nu * r)/dT] * (dT/dn)
            // where dT/dn_k = -h_k / Cp_tot from constant-enthalpy constraint H(n, T) = H_0.
            let rates = work.reaction_rates();
            let dr_dc = work.rate_jacobian();
            let dr_dt = work.temperature_derivatives();
            let sp_h = work.species_enthalpies();
            let sp_cv = work.species_heat_capacities_v();

            let mut cp_tot_sum = NeumaierSum::default();
            for i in 0..ns {
                if n_try[i] > 0.0 {
                    cp_tot_sum.add(n_try[i] * (sp_cv[i] + R_GAS));
                }
            }
            let cp_tot = cp_tot_sum.value();
            if !positive_finite(cp_tot) {
                break;
            }
            for k in 0..ns {
                dt_dn[k] = -sp_h[k] / cp_tot;
            }

            for j in 0..nr {
                let row_dc = &dr_dc[j * ns..(j + 1) * ns];
                let mut dc_dot_c = 0.0;
                for k in 0..ns {
                    dc_dot_c += row_dc[k] * conc[k];
                }
                dil_base[j] = rates[j] - dc_dot_c;
            }

            let v_over_ntot = volume_m3 / n_tot;
            let v_over_t = volume_m3 / t_try;
            for i in 0..ns {
                let row_entries = &nu_entries[nu_offsets[i]..nu_offsets[i + 1]];
                let mut df_dt_i = 0.0;
                let mut dil_sum_i = 0.0;
                for &(j, coeff) in row_entries {
                    df_dt_i += coeff * (volume_m3 * dr_dt[j] + v_over_t * dil_base[j]);
                    dil_sum_i += coeff * (v_over_ntot * dil_base[j]);
                }
                let a_row = &mut jac_mat[i * ns..(i + 1) * ns];
                for k in 0..ns {
                    a_row[k] = dil_sum_i + df_dt_i * dt_dn[k];
                }
                for &(j, coeff) in row_entries {
                    let row_dc = &dr_dc[j * ns..(j + 1) * ns];
                    for k in 0..ns {
                        a_row[k] += coeff * row_dc[k];
                    }
                }
                for k in 0..ns {
                    a_row[k] = if i == k { 1.0 } else { 0.0 } - dt * a_row[k];
                }
                rhs[i] = -res_vec[i];
            }

            if !solve_linear_scaled(&mut jac_mat, &mut rhs, &mut row_scale, ns) {
                break;
            }

            let mut alpha = 1.0_f64;
            let mut step_ok = false;
            let neg_floor = -1.0e-18 * n_tot_init;
            for _ in 0..MAX_BACKTRACKS {
                let mut domain_ok = true;
                for i in 0..ns {
                    let v = n_try[i] + alpha * rhs[i];
                    if !v.is_finite() || v < neg_floor {
                        domain_ok = false;
                        break;
                    }
                    cand[i] = if v < 0.0 { 0.0 } else { v };
                }
                if domain_ok
                    && let Some(t_cand) =
                        resolve_adiabatic_temp(models, &cand, h_target, h_tol, t_try)?
                {
                    n_try.copy_from_slice(&cand);
                    t_try = t_cand;
                    step_ok = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !step_ok {
                break;
            }
            if alpha == 1.0 {
                let mut delta_norm = 0.0_f64;
                for i in 0..ns {
                    let sc = atol_mol + RTOL * n_try[i].abs().max(n_cur[i].abs());
                    delta_norm = delta_norm.max(rhs[i].abs() / sc);
                }
                if delta_norm <= 0.05 {
                    converged = true;
                    break;
                }
            }
        }

        if converged {
            let d_temp = (t_try - t_cur).abs();
            if d_temp > DT_MAX_STEP_K && dt > 1.0e-11 {
                rejected_steps += 1;
                dt *= ((0.65 * DT_MAX_STEP_K) / d_temp).max(0.2);
                continue;
            }
            n_cur.copy_from_slice(&n_try);
            t_cur = t_try;
            elapsed = if dt >= rem { duration_s } else { elapsed + dt };
            accepted_steps += 1;
            if d_temp < 0.15 * DT_MAX_STEP_K && used_iters <= 4 {
                dt = (dt * 1.8).min(dt_max);
            } else if d_temp < 0.5 * DT_MAX_STEP_K && used_iters <= 6 {
                dt = (dt * 1.25).min(dt_max);
            } else {
                dt = (dt * 0.85).max(1.0e-14).min(dt_max);
            }
        } else {
            rejected_steps += 1;
            dt *= 0.4;
            if dt < 1.0e-15 {
                return Err(BurnerError::KineticsAudit(format!(
                    "GRI-30 Newton step failed at t={elapsed:.3e}s, T={t_cur:.1}K"
                )));
            }
        }
    }

    // Final endpoint enthalpy polish and strict elemental + energy conservation audit.
    if let Some(t_exact) = resolve_adiabatic_temp(models, &n_cur, h_target, h_tol, t_cur)? {
        t_cur = t_exact;
    }
    let (h_final, _) = eval_mixture_h_cp(models, &n_cur, t_cur)?;
    let energy_residual_j = h_final - h_target;
    let max_relative_element_residual = gri30_element_residual(mechanism, n_init, &n_cur)?;
    if !energy_residual_j.is_finite()
        || energy_residual_j.abs() > 1.0e-6 * h_target.abs().max(1.0)
        || !max_relative_element_residual.is_finite()
        || max_relative_element_residual > 1.0e-9
    {
        return Err(BurnerError::KineticsAudit(format!(
            "GRI-30 conservation audit exceeded tolerance (elem={max_relative_element_residual:.3e}, dH={energy_residual_j:.3e} J)"
        )));
    }

    Ok(Gri30IsobaricOutcome {
        amounts: n_cur,
        final_temp_k: t_cur,
        max_relative_element_residual,
        energy_residual_j,
        accepted_steps,
    })
}
