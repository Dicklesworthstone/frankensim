//! Reusable `fs-ports::Component` adapters for commercial kitchen compartments,
//! Gosney–Olama stratified doorways, fan-duct networks, NTU heat exchangers, and
//! Wave-1 `[S-W1]` thermostat-gated lumped cooling coils (KM4.2).
//!
//! # Composition Architecture (Rule 1: Compose, Do Not Enumerate)
//! Every owner in this module exposes explicit typed ports on the canonical
//! `fs-ports::component::kitchen_gas_v1` and `kitchen_liquid_v1` stream bases
//! using the `"janaf-298.15K-formation"` enthalpy convention so chemical,
//! sensible, and latent energy flow through `fs-system::Ledger` without phantom
//! energy sources:
//! 1. [`TwoZoneCompartmentComponent`]: wraps `fs_gas::multicomponent::compartment::TwoZone`
//!    via [`crate::compartment`] JANAF-298.15K gauge bridges, explicit barometric
//!    pressure `P_atm(z)`, and [`crate::wbgt::solve_indoor_wbgt_with_geometry`]
//!    coupled indoor WBGT probes (never raw `T_wb` or raw `MRT`).
//! 2. [`StratifiedOpeningComponent`]: wraps [`crate::opening::solve_gosney_olama_infiltration`]
//!    with Gosney–Olama `C_d = 0.663` (overriding `SHARP_EDGED_ORIFICE_CD = 0.61`),
//!    KM0.4 strip-curtain / air-curtain transmission cards, explicit `P_atm(z)`,
//!    door-open signal `u in [0, 1]`, and exact analytical [`PortTangent`]
//!    (`jvp` / `vjp`) smooth and non-singular at `u = 0`.
//! 3. [`FanDuctComponent`]: wraps crate-root [`crate::FanCurve`], [`crate::FanBank`],
//!    [`crate::LossNetwork`], and [`crate::compartment::mechanical::FanModel`]
//!    with density-affinity altitude scaling, electrical power draw, and shaft/motor
//!    heat conservation.
//! 4. [`HeatExchangerComponent`]: exact NTU-effectiveness sensible/latent air-to-air
//!    (counterflow, co-current, crossflow unmixed, optional enthalpy wheel) and
//!    air-to-heat-port MUA/RTU tempering coil closing First Law (`< 1e-11`) and
//!    Second Law (`S_gen >= 0`).
//! 5. [`LumpedCoolingCoilComponent`] (**Wave-1 `[S-W1]` rung**): thermostat-gated
//!    cooling & dehumidification coil driven by KM0.4 rated coil cards
//!    (`lumped-cooling-coil-walkin`, `lumped-cooling-coil-blast-chiller`), with
//!    hysteresis deadband, scheduled defrost `next_event_s`, altitude & ambient
//!    derates, electrical power draw, condenser rejection `Q_cond = Q_evap + W_elec`,
//!    and explicit liquid condensate drain on `kitchen_liquid_v1`.
//!
//! # Authority & Fidelity Boundaries
//! - All outputs carry [`AIRFLOW_COMPONENT_AUTHORITY_TAG`] (`"PreOperationalDesignScreen"`).
//! - [`LumpedCoolingCoilComponent`] is explicitly labeled [`LUMPED_COIL_FIDELITY_RUNG`]
//!   (`"[S-W1]"`) with zero frost accumulation and zero two-phase refrigerant
//!   dynamics; Wave-2 upgrades to Peng–Robinson EOS frosting without altering
//!   topology.

#![warn(missing_docs)]

use core::fmt;
use core::num::NonZeroUsize;
use std::collections::BTreeMap;

use fs_evidence::ValidityDomain;
use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_gas::multicomponent::compartment::{Layer, LayerRates, TwoZone, ZoneError, ZoneSolve};
use fs_gas::multicomponent::{CaloricDomain, MixtureGas};
use fs_matdb::{ConstitutiveModelCard, InitialStatePolicy, LawId, LawParameter, Provenance};
use fs_math::det::{exp, ln, pow};
use fs_ports::component::{
    Class, Component, ContractViolation, EndOfStep, PortLayout, PortRole, PortSpec, PortTangent,
    Proposal, Receipt, STREAM_CARRIED, STREAM_ENTHALPY_RATE, STREAM_MASS_RATE, STREAM_PRESSURE,
    STREAM_SPECIFIC_ENTHALPY, kitchen_gas_v1, kitchen_liquid_v1,
};
use fs_ports::{PortKind, StableId};
use fs_qty::{Area, Density, Length, MolarMass, Pressure, Temperature, Time};
use fs_thermochem::equilibrium::composition::IdealGasEquilibriumV1;
use fs_thermochem::{
    ChargeVector, ElementId, ElementalMatrix, ElementalReferenceIdV1, Nasa9RegionV1,
    Nasa9StandardStateModelV1, ReferenceEquationOfStateV1, SpeciesId, StandardStateConventionV1,
    StandardStatePhaseV1, UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K, required_nasa9_parameter_dims,
};

use crate::compartment::mechanical::{FanControl, FanDomain, FanEnergy, FanError, FanModel};
use crate::compartment::{
    NetworkError, janaf_layer_rates, layer_janaf_specific_enthalpy_j_kg, physical_internal_energy_j,
};
use crate::conjugate::caloric::exchanger::FlowArrangement;
use crate::opening::{
    DoorwaySpec, GOSNEY_OLAMA_CD, GosneyOlamaSolution, InfiltrationDirection, MoistAirState,
    OpeningError, saturation_vapor_pressure_moist_air_pa, solve_gosney_olama_infiltration,
};
use crate::wbgt::{
    WbgtError, WbgtGeometry, WbgtInputs, WbgtSolution, solve_indoor_wbgt_with_geometry,
};
use crate::{AirflowError, FanArrangement, FanBank, FanCurve, LossNetwork, SourceProvenance};

/// Explicit engineering-screen authority tag for all KM4.2 airflow components.
pub const AIRFLOW_COMPONENT_AUTHORITY_TAG: &str = "PreOperationalDesignScreen";

/// Explicit Wave-1 fidelity rung label for [`LumpedCoolingCoilComponent`].
pub const LUMPED_COIL_FIDELITY_RUNG: &str = "[S-W1]";

/// Explicit no-frost / no-two-phase limitation notice for [`LumpedCoolingCoilComponent`].
pub const LUMPED_COIL_NO_FROST_LIMITATION: &str = "Wave-1 [S-W1] lumped cooling coil: steady rated-card evaporator/condenser map with zero frost accumulation and zero two-phase refrigerant dynamics; Wave-2 upgrades to KM2.3 Peng-Robinson EOS frosting cycle.";

/// Number of carried species in `fs_ports::component::kitchen_gas_v1`.
pub const KITCHEN_GAS_SPECIES_COUNT: usize = 9;

/// Number of carried species in `fs_ports::component::kitchen_liquid_v1`.
pub const KITCHEN_LIQUID_SPECIES_COUNT: usize = 8;

/// Wire width of a `kitchen_gas_v1` stream port (`2 + 9 = 11`).
pub const KITCHEN_GAS_STREAM_WIDTH: usize = STREAM_CARRIED + KITCHEN_GAS_SPECIES_COUNT;

/// Wire width of a `kitchen_liquid_v1` stream port (`2 + 8 = 10`).
pub const KITCHEN_LIQUID_STREAM_WIDTH: usize = STREAM_CARRIED + KITCHEN_LIQUID_SPECIES_COUNT;

/// `kitchen_gas_v1` wire slot index for water vapor (`H2O`).
pub const SLOT_GAS_H2O: usize = 0;
/// `kitchen_gas_v1` wire slot index for ethanol vapor (`C2H5OH`).
pub const SLOT_GAS_C2H5OH: usize = 1;
/// `kitchen_gas_v1` wire slot index for carbon dioxide (`CO2`).
pub const SLOT_GAS_CO2: usize = 2;
/// `kitchen_gas_v1` wire slot index for molecular oxygen (`O2`).
pub const SLOT_GAS_O2: usize = 3;
/// `kitchen_gas_v1` wire slot index for molecular nitrogen (`N2`).
pub const SLOT_GAS_N2: usize = 4;
/// `kitchen_gas_v1` wire slot index for methane (`CH4`).
pub const SLOT_GAS_CH4: usize = 5;
/// `kitchen_gas_v1` wire slot index for propane (`C3H8`).
pub const SLOT_GAS_C3H8: usize = 6;
/// `kitchen_gas_v1` wire slot index for carbon monoxide (`CO`).
pub const SLOT_GAS_CO: usize = 7;
/// `kitchen_gas_v1` wire slot index for cooking grease vapor (`grease_vapor`).
pub const SLOT_GAS_GREASE_VAPOR: usize = 8;

/// `kitchen_liquid_v1` wire slot index for liquid water (`H2O`).
pub const SLOT_LIQ_H2O: usize = 0;

/// Standard sea-level barometric pressure [Pa].
pub const STANDARD_ATMOSPHERE_PA: f64 = 101_325.0;

/// Reference Denver barometric pressure [Pa] (~1,609 m elevation).
pub const DENVER_BAROMETRIC_PRESSURE_PA: f64 = 83_500.0;

/// Reference JANAF temperature [K].
const JANAF_T_REF_K: f64 = 298.15;

/// Standard gravitational acceleration [m/s^2].
const STANDARD_GRAVITY_M_S2: f64 = 9.806_65;

/// Common minimum caloric temperature [K] for the `kitchen_gas_v1` NASA-9 bank.
pub const KITCHEN_GAS_MIN_TEMP_K: f64 = 200.0;

/// Common maximum caloric temperature [K] for the `kitchen_gas_v1` NASA-9 bank.
pub const KITCHEN_GAS_MAX_TEMP_K: f64 = 2_000.0;

/// Universal gas constant [J/(mol K)].
const R_GAS: f64 = UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K;

/// Dry-air specific gas constant matching `crate::opening` [J/(kg K)].
const OPENING_R_DA: f64 = 8.314_462_618 / 0.028_964_7;
/// Water-to-dry-air molar mass ratio matching `crate::opening`.
const OPENING_EPS_W: f64 = 18.015_28 / 28.964_7;
/// Water-vapor specific gas constant matching `crate::opening` [J/(kg K)].
const OPENING_R_WV: f64 = OPENING_R_DA / OPENING_EPS_W;
/// Dry-air specific heat matching `crate::opening` [J/(kg K)].
const OPENING_CP_DA: f64 = 1_006.0;
/// Water-vapor specific heat matching `crate::opening` [J/(kg K)].
const OPENING_CP_WV: f64 = 1_860.0;
/// Latent heat of vaporization at 0 C matching `crate::opening` [J/kg].
const OPENING_HFG_0C: f64 = 2_501_000.0;
/// Freezing point of water [K].
const FREEZING_POINT_K: f64 = 273.15;

/// Standard dry-air mass fractions on the `kitchen_gas_v1` species basis
/// (`76.64% N2`, `23.30% O2`, `0.06% CO2` — atmospheric N2/O2/CO2 without Ar).
const DRY_AIR_Y_N2: f64 = 0.7664;
const DRY_AIR_Y_O2: f64 = 0.2330;
const DRY_AIR_Y_CO2: f64 = 0.0006;

/// Liquid water JANAF-298.15K formation specific enthalpy [J/kg]
/// (`-285_830 J/mol / 0.01801528 kg/mol`).
const H_F_H2O_LIQ_298_J_KG: f64 = -285_830.0 / 0.018_015_28;

/// Liquid water specific heat [J/(kg K)].
const CP_H2O_LIQ_J_KG_K: f64 = 4_184.0;

/// Species descriptor in `kitchen_gas_v1` wire order.
#[derive(Clone, Copy)]
struct KitchenGasSpeciesSpec {
    name: &'static str,
    molar_mass_kg_mol: f64,
    cp_j_kg_k: f64,
    hf_298_j_mol: f64,
    atoms_c_h_n_o: [i128; 4],
}

/// Canonical `kitchen_gas_v1` thermochemical properties in wire slot order:
/// `[0:H2O, 1:C2H5OH, 2:CO2, 3:O2, 4:N2, 5:CH4, 6:C3H8, 7:CO, 8:grease_vapor]`.
const KITCHEN_GAS_WIRE_SPECS: [KitchenGasSpeciesSpec; KITCHEN_GAS_SPECIES_COUNT] = [
    KitchenGasSpeciesSpec {
        name: "H2O",
        molar_mass_kg_mol: 0.018_015_28,
        cp_j_kg_k: 1_864.0,
        hf_298_j_mol: -241_826.0,
        atoms_c_h_n_o: [0, 2, 0, 1],
    },
    KitchenGasSpeciesSpec {
        name: "C2H5OH",
        molar_mass_kg_mol: 0.046_068_4,
        cp_j_kg_k: 1_424.0,
        hf_298_j_mol: -234_950.0,
        atoms_c_h_n_o: [2, 6, 0, 1],
    },
    KitchenGasSpeciesSpec {
        name: "CO2",
        molar_mass_kg_mol: 0.044_009_5,
        cp_j_kg_k: 844.0,
        hf_298_j_mol: -393_510.0,
        atoms_c_h_n_o: [1, 0, 0, 2],
    },
    KitchenGasSpeciesSpec {
        name: "O2",
        molar_mass_kg_mol: 0.031_998_8,
        cp_j_kg_k: 918.1,
        hf_298_j_mol: 0.0,
        atoms_c_h_n_o: [0, 0, 0, 2],
    },
    KitchenGasSpeciesSpec {
        name: "N2",
        molar_mass_kg_mol: 0.028_013_4,
        cp_j_kg_k: 1_039.6,
        hf_298_j_mol: 0.0,
        atoms_c_h_n_o: [0, 0, 2, 0],
    },
    KitchenGasSpeciesSpec {
        name: "CH4",
        molar_mass_kg_mol: 0.016_042_5,
        cp_j_kg_k: 2_226.0,
        hf_298_j_mol: -74_873.0,
        atoms_c_h_n_o: [1, 4, 0, 0],
    },
    KitchenGasSpeciesSpec {
        name: "C3H8",
        molar_mass_kg_mol: 0.044_095_6,
        cp_j_kg_k: 1_679.0,
        hf_298_j_mol: -104_680.0,
        atoms_c_h_n_o: [3, 8, 0, 0],
    },
    KitchenGasSpeciesSpec {
        name: "CO",
        molar_mass_kg_mol: 0.028_010_1,
        cp_j_kg_k: 1_040.0,
        hf_298_j_mol: -110_530.0,
        atoms_c_h_n_o: [1, 0, 0, 1],
    },
    KitchenGasSpeciesSpec {
        name: "grease_vapor",
        molar_mass_kg_mol: 0.282_461,
        cp_j_kg_k: 1_800.0,
        hf_298_j_mol: -670_000.0,
        atoms_c_h_n_o: [18, 34, 0, 2],
    },
];

/// Port index constants for [`TwoZoneCompartmentComponent`].
pub mod two_zone_ports {
    /// Upper-layer `kitchen_gas_v1` `FlowIn` stream port.
    pub const UPPER_STREAM: usize = 0;
    /// Lower-layer `kitchen_gas_v1` `FlowIn` stream port.
    pub const LOWER_STREAM: usize = 1;
    /// Upper-layer `Heat` `FlowIn` port.
    pub const UPPER_HEAT: usize = 2;
    /// Lower-layer `Heat` `FlowIn` port.
    pub const LOWER_HEAT: usize = 3;
    /// Ambient barometric pressure `P_atm(z)` [Pa] (`SignalIn`, width 1).
    pub const AMBIENT_PRESSURE: usize = 4;
    /// Radiant comfort context `[MRT_K, air_speed_m_s]` (`SignalIn`, width 2).
    pub const RADIANT_CONTEXT: usize = 5;
    /// Zone telemetry `[T_lower, T_upper, z_int, P, rho_lower, rho_upper, rh_lower, rh_upper]` (`SignalOut`, width 8).
    pub const ZONE_TELEMETRY: usize = 6;
    /// Coupled indoor WBGT probe `[wbgt_in_K, T_nw_K, T_g_K, T_wb_K, valid_flag]` (`SignalOut`, width 5).
    pub const WBGT_PROBE: usize = 7;
}

/// Port index constants for [`StratifiedOpeningComponent`].
pub mod opening_ports {
    /// Side A `kitchen_gas_v1` `EffortIn` stream port (e.g. ambient kitchen).
    pub const SIDE_A: usize = 0;
    /// Side B `kitchen_gas_v1` `EffortIn` stream port (e.g. walk-in box or oven).
    pub const SIDE_B: usize = 1;
    /// Door-open area fraction `u in [0, 1]` (`SignalIn`, width 1).
    pub const DOOR_OPEN_FRACTION: usize = 2;
    /// Ambient barometric pressure `P_atm(z)` [Pa] (`SignalIn`, width 1).
    pub const AMBIENT_PRESSURE: usize = 3;
    /// Diagnostics `[mdot_kg_s, q_sens_w, q_lat_w, q_tot_ashrae_w, neutral_plane_m, moisture_kg_s]` (`SignalOut`, width 6).
    pub const DIAGNOSTICS: usize = 4;
}

/// Port index constants for [`FanDuctComponent`].
pub mod fan_duct_ports {
    /// Upstream donor `kitchen_gas_v1` `EffortIn` stream port.
    pub const AIR_IN: usize = 0;
    /// Downstream receiver `kitchen_gas_v1` `EffortIn` stream port.
    pub const AIR_OUT: usize = 1;
    /// Electrical supply `ElectricalVoltageCurrent` `EffortIn` power port.
    pub const ELECTRICAL_POWER: usize = 2;
    /// Motor / shaft rejected heat `Heat` `EffortIn` port.
    pub const MOTOR_HEAT: usize = 3;
    /// Fan speed ratio `u` (`0.0` off, or inside curve `speed_ratio_domain`) (`SignalIn`, width 1).
    pub const SPEED_COMMAND: usize = 4;
    /// Diagnostics `[vol_flow_m3_s, mass_flow_kg_s, total_rise_pa, shaft_power_w, elec_power_w, gas_heat_w]` (`SignalOut`, width 6).
    pub const DIAGNOSTICS: usize = 5;
}

/// Port index constants for [`HeatExchangerComponent`] in air-to-air mode.
pub mod hx_air_to_air_ports {
    /// Primary inlet `kitchen_gas_v1` `EffortIn` stream port.
    pub const PRIMARY_IN: usize = 0;
    /// Primary outlet `kitchen_gas_v1` `EffortIn` stream port.
    pub const PRIMARY_OUT: usize = 1;
    /// Secondary inlet `kitchen_gas_v1` `EffortIn` stream port.
    pub const SECONDARY_IN: usize = 2;
    /// Secondary outlet `kitchen_gas_v1` `EffortIn` stream port.
    pub const SECONDARY_OUT: usize = 3;
    /// Prescribed mass flow rates `[mdot_primary_kg_s, mdot_secondary_kg_s]` (`SignalIn`, width 2).
    pub const FLOW_RATES: usize = 4;
    /// Diagnostics `[q_sens_w, q_lat_w, effectiveness, ntu, t_primary_out_k, t_secondary_out_k]` (`SignalOut`, width 6).
    pub const DIAGNOSTICS: usize = 5;
}

/// Port index constants for [`HeatExchangerComponent`] in air-to-heat-port mode.
pub mod hx_air_to_heat_ports {
    /// Air inlet `kitchen_gas_v1` `EffortIn` stream port.
    pub const AIR_IN: usize = 0;
    /// Air outlet `kitchen_gas_v1` `EffortIn` stream port.
    pub const AIR_OUT: usize = 1;
    /// Hydronic/electric coil thermal exchange `Heat` `EffortIn` port.
    pub const COIL_HEAT: usize = 2;
    /// Prescribed air mass flow rate `[mdot_air_kg_s]` (`SignalIn`, width 1).
    pub const FLOW_RATE: usize = 3;
    /// Diagnostics `[q_sens_w, q_lat_w, effectiveness, ntu, t_air_out_k, t_coil_k]` (`SignalOut`, width 6).
    pub const DIAGNOSTICS: usize = 4;
}

/// Port index constants for [`LumpedCoolingCoilComponent`].
pub mod cooling_coil_ports {
    /// Return air from box `kitchen_gas_v1` `EffortIn` stream port.
    pub const AIR_IN: usize = 0;
    /// Supply air back to box `kitchen_gas_v1` `EffortIn` stream port.
    pub const AIR_OUT: usize = 1;
    /// Liquid condensate drain `kitchen_liquid_v1` `EffortIn` stream port.
    pub const CONDENSATE_OUT: usize = 2;
    /// Condenser heat rejection `Heat` `EffortIn` port (ambient `T_amb` in, `-Q_cond` out).
    pub const CONDENSER_HEAT: usize = 3;
    /// Electrical supply `ElectricalVoltageCurrent` `EffortIn` power port (`V_line` in, `+I_draw` out).
    pub const ELECTRICAL_POWER: usize = 4;
    /// Ambient barometric pressure `P_atm(z)` [Pa] (`SignalIn`, width 1).
    pub const AMBIENT_PRESSURE: usize = 5;
    /// Diagnostics `[q_evap_w, q_sens_w, q_lat_w, w_elec_w, q_cond_w, cop_eff, mdot_cond_kg_s, mode_code]` (`SignalOut`, width 8).
    pub const DIAGNOSTICS: usize = 6;
}

/// Typed refusal returned by all KM4.2 `fs-airflow` `Component` owners.
#[derive(Debug, Clone, PartialEq)]
pub enum AirflowComponentError {
    /// Execution cancelled via [`Cx::checkpoint`].
    Cancelled,
    /// Invalid static component configuration.
    InvalidConfig(&'static str),
    /// Invalid dynamic port input or step length.
    InvalidInput(&'static str),
    /// Invalid component state.
    InvalidState(&'static str),
    /// `fs-ports` contract violation while building ports or layout.
    Contract(ContractViolation),
    /// Underlying two-zone compartment bridge error.
    Compartment(NetworkError),
    /// Underlying `TwoZone` solver error.
    Zone(ZoneError),
    /// Underlying Gosney–Olama opening kernel error.
    Opening(OpeningError),
    /// Underlying indoor WBGT kernel error.
    Wbgt(WbgtError),
    /// Underlying crate-root fan/loss error.
    Airflow(AirflowError),
    /// Underlying `compartment::mechanical::FanModel` error.
    Fan(FanError),
    /// Operating condition exceeded declared `fs-matdb` card `ValidityDomain`.
    OutOfValidityDomain {
        /// Violated physical axis name.
        parameter: &'static str,
        /// Supplied out-of-range value.
        value: f64,
        /// Inclusive minimum bound.
        min: f64,
        /// Inclusive maximum bound.
        max: f64,
    },
    /// Malformed or incomplete KM0.4 `fs-matdb` card or TSV payload.
    MatDbCard(&'static str),
}

impl fmt::Display for AirflowComponentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => write!(f, "fs-airflow component: cancelled"),
            Self::InvalidConfig(msg) => write!(f, "fs-airflow component invalid config: {msg}"),
            Self::InvalidInput(msg) => write!(f, "fs-airflow component invalid input: {msg}"),
            Self::InvalidState(msg) => write!(f, "fs-airflow component invalid state: {msg}"),
            Self::Contract(err) => write!(f, "fs-airflow component contract error: {err}"),
            Self::Compartment(err) => write!(f, "fs-airflow component compartment error: {err}"),
            Self::Zone(err) => write!(f, "fs-airflow component zone error: {err}"),
            Self::Opening(err) => write!(f, "fs-airflow component opening error: {err}"),
            Self::Wbgt(err) => write!(f, "fs-airflow component wbgt error: {err}"),
            Self::Airflow(err) => write!(f, "fs-airflow component airflow error: {err}"),
            Self::Fan(err) => write!(f, "fs-airflow component fan error: {err}"),
            Self::OutOfValidityDomain {
                parameter,
                value,
                min,
                max,
            } => write!(
                f,
                "fs-airflow component out of validity domain for {parameter}: {value} outside [{min}, {max}]"
            ),
            Self::MatDbCard(msg) => write!(f, "fs-airflow component matdb card error: {msg}"),
        }
    }
}

impl std::error::Error for AirflowComponentError {}

impl From<ContractViolation> for AirflowComponentError {
    fn from(value: ContractViolation) -> Self {
        Self::Contract(value)
    }
}

impl From<NetworkError> for AirflowComponentError {
    fn from(value: NetworkError) -> Self {
        match value {
            NetworkError::Cancelled => Self::Cancelled,
            other => Self::Compartment(other),
        }
    }
}

impl From<ZoneError> for AirflowComponentError {
    fn from(value: ZoneError) -> Self {
        match value {
            ZoneError::Cancelled => Self::Cancelled,
            other => Self::Zone(other),
        }
    }
}

impl From<OpeningError> for AirflowComponentError {
    fn from(value: OpeningError) -> Self {
        Self::Opening(value)
    }
}

impl From<WbgtError> for AirflowComponentError {
    fn from(value: WbgtError) -> Self {
        Self::Wbgt(value)
    }
}

impl From<AirflowError> for AirflowComponentError {
    fn from(value: AirflowError) -> Self {
        Self::Airflow(value)
    }
}

impl From<FanError> for AirflowComponentError {
    fn from(value: FanError) -> Self {
        match value {
            FanError::Cancelled => Self::Cancelled,
            other => Self::Fan(other),
        }
    }
}

// =============================================================================
// Shared kitchen_gas_v1 / kitchen_liquid_v1 JANAF-298.15K Caloric Helpers
// =============================================================================

fn stable_id(name: &'static str) -> Result<StableId, AirflowComponentError> {
    StableId::new(name).map_err(|_| AirflowComponentError::InvalidConfig("invalid port StableId"))
}

fn check_positive_finite(value: f64, msg: &'static str) -> Result<f64, AirflowComponentError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(AirflowComponentError::InvalidInput(msg))
    }
}

fn check_config_positive(value: f64, msg: &'static str) -> Result<f64, AirflowComponentError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(AirflowComponentError::InvalidConfig(msg))
    }
}

fn check_dt_and_lengths(
    dt_s: f64,
    inputs: &[f64],
    outputs: &[f64],
    layout: &PortLayout,
) -> Result<(), AirflowComponentError> {
    check_positive_finite(dt_s, "dt_s must be finite and positive")?;
    if inputs.len() != layout.input_len() {
        return Err(AirflowComponentError::InvalidInput(
            "input vector length mismatch",
        ));
    }
    if outputs.len() != layout.output_len() {
        return Err(AirflowComponentError::InvalidInput(
            "output vector length mismatch",
        ));
    }
    if !inputs.iter().all(|v| v.is_finite()) {
        return Err(AirflowComponentError::InvalidInput(
            "non-finite value in component inputs",
        ));
    }
    Ok(())
}

fn energy_roundoff_j(scale_j: f64) -> f64 {
    let base = scale_j.abs().max(1.0);
    1.0e-11 * base
}

fn validate_wire_mass_fractions(
    slice: &[f64],
) -> Result<[f64; KITCHEN_GAS_SPECIES_COUNT], AirflowComponentError> {
    if slice.len() != KITCHEN_GAS_SPECIES_COUNT {
        return Err(AirflowComponentError::InvalidInput(
            "wire mass-fraction slice length must be 9",
        ));
    }
    let mut out = [0.0_f64; KITCHEN_GAS_SPECIES_COUNT];
    let mut sum = 0.0_f64;
    for (dst, &val) in out.iter_mut().zip(slice.iter()) {
        if !val.is_finite() || val < 0.0 {
            return Err(AirflowComponentError::InvalidInput(
                "negative or non-finite species mass fraction",
            ));
        }
        *dst = val;
        sum += val;
    }
    if (sum - 1.0).abs() > 1.0e-6 {
        return Err(AirflowComponentError::InvalidInput(
            "species mass fractions must sum to 1.0",
        ));
    }
    Ok(out)
}

fn species_specific_enthalpy_janaf(spec: KitchenGasSpeciesSpec, temperature_k: f64) -> f64 {
    let h_298 = spec.hf_298_j_mol / spec.molar_mass_kg_mol;
    h_298 + spec.cp_j_kg_k * (temperature_k - JANAF_T_REF_K)
}

/// Construct the canonical 9-species `MixtureGas` covering `kitchen_gas_v1()`
/// on the `"janaf-298.15K-formation"` enthalpy datum over `[200 K, 2000 K]`.
///
/// The temperature support `[200 K, 2000 K]` spans blast chillers (`233 K`),
/// walk-in freezers (`255 K`), walk-in coolers (`276 K`), kitchen air
/// (`298–315 K`), commercial ovens (`533 K`), and hot exhaust plumes (`900 K`).
#[allow(clippy::too_many_lines)]
pub fn kitchen_gas_v1_mixture() -> Result<MixtureGas, AirflowComponentError> {
    // Alphabetical order required by IdealGasEquilibriumV1::new:
    // ["C2H5OH", "C3H8", "CH4", "CO", "CO2", "H2O", "N2", "O2", "grease_vapor"]
    let mut sorted_specs: Vec<KitchenGasSpeciesSpec> = KITCHEN_GAS_WIRE_SPECS.to_vec();
    sorted_specs.sort_by(|a, b| a.name.cmp(b.name));

    let mut models = Vec::with_capacity(KITCHEN_GAS_SPECIES_COUNT);
    let mut species_ids = Vec::with_capacity(KITCHEN_GAS_SPECIES_COUNT);
    let mut rows = vec![Vec::with_capacity(KITCHEN_GAS_SPECIES_COUNT); 4];

    for spec in &sorted_specs {
        let cp_over_r = (spec.cp_j_kg_k * spec.molar_mass_kg_mol) / R_GAS;
        let a8_formation_k = spec.hf_298_j_mol / R_GAS - cp_over_r * JANAF_T_REF_K;
        let coefficients = [0.0, 0.0, cp_over_r, 0.0, 0.0, 0.0, 0.0, a8_formation_k, 0.0];
        let mut parameters = BTreeMap::new();
        for ((key, dims), value) in required_nasa9_parameter_dims()
            .into_iter()
            .take(9)
            .zip(coefficients)
        {
            parameters.insert(key.into(), LawParameter { value, dims });
        }
        parameters.insert(
            "reference_pressure".into(),
            LawParameter {
                value: 100_000.0,
                dims: Pressure::DIMS,
            },
        );
        let card = ConstitutiveModelCard {
            law: LawId("nasa9-standard-state".into()),
            law_version: 1,
            parameters,
            state_schema_version: 0,
            initial_state: InitialStatePolicy::ZeroInternalState,
            validity: ValidityDomain::unconstrained().with(
                "T",
                KITCHEN_GAS_MIN_TEMP_K,
                KITCHEN_GAS_MAX_TEMP_K,
            ),
            sources: Vec::new(),
            provenance: Provenance {
                source: "NIST-JANAF-298.15K-kitchen-gas-v1".into(),
                license: "public-domain-reference".into(),
                artifact: None,
            },
        };
        let sp_id = SpeciesId::new(spec.name)
            .map_err(|_| AirflowComponentError::InvalidConfig("invalid kitchen_gas_v1 species"))?;
        let convention = StandardStateConventionV1::new(
            StandardStatePhaseV1::Gas,
            ReferenceEquationOfStateV1::IdealGas,
            Pressure::new(100_000.0),
            ElementalReferenceIdV1::new("janaf-298.15K-formation").map_err(|_| {
                AirflowComponentError::InvalidConfig("invalid JANAF elemental reference")
            })?,
        )
        .map_err(|_| AirflowComponentError::InvalidConfig("invalid NASA-9 convention"))?;
        let region = Nasa9RegionV1::from_card(card)
            .map_err(|_| AirflowComponentError::InvalidConfig("invalid NASA-9 caloric card"))?;
        let model = Nasa9StandardStateModelV1::new(
            sp_id.clone(),
            MolarMass::new(spec.molar_mass_kg_mol),
            convention,
            vec![region],
        )
        .map_err(|_| AirflowComponentError::InvalidConfig("invalid NASA-9 species model"))?;
        models.push(model);
        species_ids.push(sp_id);
        for (elem_idx, row) in rows.iter_mut().enumerate() {
            row.push(spec.atoms_c_h_n_o[elem_idx]);
        }
    }

    let elements = vec![
        ElementId::new("C").map_err(|_| AirflowComponentError::InvalidConfig("invalid element"))?,
        ElementId::new("H").map_err(|_| AirflowComponentError::InvalidConfig("invalid element"))?,
        ElementId::new("N").map_err(|_| AirflowComponentError::InvalidConfig("invalid element"))?,
        ElementId::new("O").map_err(|_| AirflowComponentError::InvalidConfig("invalid element"))?,
    ];
    let elemental = ElementalMatrix::new(elements, species_ids.clone(), rows).map_err(|_| {
        AirflowComponentError::InvalidConfig("invalid kitchen_gas_v1 stoichiometry")
    })?;
    let charges = ChargeVector::new(species_ids, vec![0; KITCHEN_GAS_SPECIES_COUNT])
        .map_err(|_| AirflowComponentError::InvalidConfig("invalid kitchen_gas_v1 charges"))?;
    let bank = IdealGasEquilibriumV1::new(elemental, charges, models)
        .map_err(|_| AirflowComponentError::InvalidConfig("invalid kitchen_gas_v1 equilibrium"))?;
    MixtureGas::new(
        bank,
        CaloricDomain::new(
            Temperature::new(KITCHEN_GAS_MIN_TEMP_K),
            Temperature::new(KITCHEN_GAS_MAX_TEMP_K),
        ),
        || false,
    )
    .map_err(|_| {
        AirflowComponentError::InvalidConfig("failed to initialize kitchen_gas_v1 MixtureGas")
    })
}

/// Build the exact wire-slot-to-`MixtureGas`-index permutation for a `MixtureGas`
/// carrying all 9 `kitchen_gas_v1` species.
fn build_wire_to_gas_permutation(
    gas: &MixtureGas,
) -> Result<[usize; KITCHEN_GAS_SPECIES_COUNT], AirflowComponentError> {
    let models = gas.source().models();
    if models.len() != KITCHEN_GAS_SPECIES_COUNT {
        return Err(AirflowComponentError::InvalidConfig(
            "MixtureGas must declare exactly the 9 kitchen_gas_v1 species",
        ));
    }
    let mut wire_to_gas = [0_usize; KITCHEN_GAS_SPECIES_COUNT];
    for (wire_idx, spec) in KITCHEN_GAS_WIRE_SPECS.iter().enumerate() {
        let Some(gas_idx) = models
            .iter()
            .position(|m| m.species().as_str() == spec.name)
        else {
            return Err(AirflowComponentError::InvalidConfig(
                "MixtureGas missing required kitchen_gas_v1 species",
            ));
        };
        wire_to_gas[wire_idx] = gas_idx;
    }
    Ok(wire_to_gas)
}

/// Exact mixture specific heat `c_p` [J/(kg K)] on the `kitchen_gas_v1` basis.
#[must_use]
pub fn kitchen_gas_cp_j_kg_k(mass_fractions_wire: &[f64; KITCHEN_GAS_SPECIES_COUNT]) -> f64 {
    let mut cp = 0.0_f64;
    for (&y, spec) in mass_fractions_wire
        .iter()
        .zip(KITCHEN_GAS_WIRE_SPECS.iter())
    {
        cp += y * spec.cp_j_kg_k;
    }
    cp
}

/// Exact specific enthalpy [J/kg] on `"janaf-298.15K-formation"` for a
/// `kitchen_gas_v1` gas mixture at `temperature_k`.
pub fn kitchen_gas_enthalpy_j_kg(
    temperature_k: f64,
    mass_fractions_wire: &[f64; KITCHEN_GAS_SPECIES_COUNT],
) -> Result<f64, AirflowComponentError> {
    if !temperature_k.is_finite()
        || !(KITCHEN_GAS_MIN_TEMP_K..=KITCHEN_GAS_MAX_TEMP_K).contains(&temperature_k)
    {
        return Err(AirflowComponentError::InvalidInput(
            "gas temperature outside [200, 2000] K caloric domain",
        ));
    }
    let mut h = 0.0_f64;
    for (&y, spec) in mass_fractions_wire
        .iter()
        .zip(KITCHEN_GAS_WIRE_SPECS.iter())
    {
        h += y * species_specific_enthalpy_janaf(*spec, temperature_k);
    }
    if !h.is_finite() {
        return Err(AirflowComponentError::InvalidInput(
            "non-finite mixture specific enthalpy",
        ));
    }
    Ok(h)
}

/// Exact closed-form temperature [K] recovered from `kitchen_gas_v1`
/// `"janaf-298.15K-formation"` specific enthalpy and wire mass fractions.
pub fn kitchen_gas_temperature_k(
    specific_enthalpy_j_kg: f64,
    mass_fractions_wire: &[f64; KITCHEN_GAS_SPECIES_COUNT],
) -> Result<f64, AirflowComponentError> {
    if !specific_enthalpy_j_kg.is_finite() {
        return Err(AirflowComponentError::InvalidInput(
            "non-finite specific enthalpy",
        ));
    }
    let mut h_298 = 0.0_f64;
    let mut cp = 0.0_f64;
    for (&y, spec) in mass_fractions_wire
        .iter()
        .zip(KITCHEN_GAS_WIRE_SPECS.iter())
    {
        h_298 += y * (spec.hf_298_j_mol / spec.molar_mass_kg_mol);
        cp += y * spec.cp_j_kg_k;
    }
    if !cp.is_finite() || cp <= 0.0 {
        return Err(AirflowComponentError::InvalidInput(
            "non-positive mixture specific heat",
        ));
    }
    let temp = JANAF_T_REF_K + (specific_enthalpy_j_kg - h_298) / cp;
    if !temp.is_finite() || !(KITCHEN_GAS_MIN_TEMP_K..=KITCHEN_GAS_MAX_TEMP_K).contains(&temp) {
        return Err(AirflowComponentError::InvalidInput(
            "recovered gas temperature outside [200, 2000] K caloric domain",
        ));
    }
    Ok(temp)
}

/// Ideal-gas mixture density [kg/m^3] on the `kitchen_gas_v1` species basis.
pub fn kitchen_gas_density_kg_m3(
    pressure_pa: f64,
    temperature_k: f64,
    mass_fractions_wire: &[f64; KITCHEN_GAS_SPECIES_COUNT],
) -> Result<f64, AirflowComponentError> {
    check_positive_finite(pressure_pa, "pressure_pa must be positive")?;
    check_positive_finite(temperature_k, "temperature_k must be positive")?;
    let mut inv_m = 0.0_f64;
    for (&y, spec) in mass_fractions_wire
        .iter()
        .zip(KITCHEN_GAS_WIRE_SPECS.iter())
    {
        inv_m += y / spec.molar_mass_kg_mol;
    }
    if !inv_m.is_finite() || inv_m <= 0.0 {
        return Err(AirflowComponentError::InvalidInput(
            "invalid mixture inverse molar mass",
        ));
    }
    let rho = pressure_pa / (R_GAS * temperature_k * inv_m);
    check_positive_finite(rho, "non-finite gas density")
}

/// Relative humidity `RH in [0, 1]` derived from `kitchen_gas_v1` `H2O` mass
/// fraction, temperature, and barometric pressure using IAPWS-95 saturation.
pub fn kitchen_gas_relative_humidity(
    pressure_pa: f64,
    temperature_k: f64,
    mass_fractions_wire: &[f64; KITCHEN_GAS_SPECIES_COUNT],
) -> Result<f64, AirflowComponentError> {
    check_positive_finite(pressure_pa, "pressure_pa must be positive")?;
    let mut inv_m = 0.0_f64;
    for (&y, spec) in mass_fractions_wire
        .iter()
        .zip(KITCHEN_GAS_WIRE_SPECS.iter())
    {
        inv_m += y / spec.molar_mass_kg_mol;
    }
    if !inv_m.is_finite() || inv_m <= 0.0 {
        return Err(AirflowComponentError::InvalidInput(
            "invalid mixture inverse molar mass",
        ));
    }
    let x_h2o = (mass_fractions_wire[SLOT_GAS_H2O]
        / KITCHEN_GAS_WIRE_SPECS[SLOT_GAS_H2O].molar_mass_kg_mol)
        / inv_m;
    let p_v = x_h2o * pressure_pa;
    let p_sat = saturation_vapor_pressure_moist_air_pa(temperature_k)?;
    Ok((p_v / p_sat).clamp(0.0, 1.0))
}

/// Construct standard commercial-kitchen moist air mass fractions in
/// `kitchen_gas_v1` wire order at explicit `(temperature_k, relative_humidity, pressure_pa)`.
pub fn kitchen_moist_air_wire_fractions(
    temperature_k: f64,
    relative_humidity: f64,
    pressure_pa: f64,
) -> Result<[f64; KITCHEN_GAS_SPECIES_COUNT], AirflowComponentError> {
    check_positive_finite(pressure_pa, "pressure_pa must be positive")?;
    if !relative_humidity.is_finite() || !(0.0..=1.0).contains(&relative_humidity) {
        return Err(AirflowComponentError::InvalidInput(
            "relative_humidity must lie in [0, 1]",
        ));
    }
    let p_sat = saturation_vapor_pressure_moist_air_pa(temperature_k)?;
    let p_v = relative_humidity * p_sat;
    if p_v >= 0.999 * pressure_pa {
        return Err(AirflowComponentError::InvalidInput(
            "vapor pressure meets or exceeds barometric pressure",
        ));
    }
    let x_v = p_v / pressure_pa;
    let inv_m_dry = DRY_AIR_Y_N2 / KITCHEN_GAS_WIRE_SPECS[SLOT_GAS_N2].molar_mass_kg_mol
        + DRY_AIR_Y_O2 / KITCHEN_GAS_WIRE_SPECS[SLOT_GAS_O2].molar_mass_kg_mol
        + DRY_AIR_Y_CO2 / KITCHEN_GAS_WIRE_SPECS[SLOT_GAS_CO2].molar_mass_kg_mol;
    let m_dry = 1.0 / inv_m_dry;
    let m_h2o = KITCHEN_GAS_WIRE_SPECS[SLOT_GAS_H2O].molar_mass_kg_mol;
    let m_mix = x_v * m_h2o + (1.0 - x_v) * m_dry;
    let y_h2o = (x_v * m_h2o) / m_mix;
    let y_dry = 1.0 - y_h2o;

    let mut y = [0.0_f64; KITCHEN_GAS_SPECIES_COUNT];
    y[SLOT_GAS_H2O] = y_h2o;
    y[SLOT_GAS_CO2] = y_dry * DRY_AIR_Y_CO2;
    y[SLOT_GAS_O2] = y_dry * DRY_AIR_Y_O2;
    y[SLOT_GAS_N2] = y_dry * DRY_AIR_Y_N2;
    Ok(y)
}

/// Build an 11-element `kitchen_gas_v1` stream effort slice `[P, h_JANAF, y_0..y_8]`.
pub fn kitchen_gas_stream_effort(
    pressure_pa: f64,
    temperature_k: f64,
    mass_fractions_wire: &[f64; KITCHEN_GAS_SPECIES_COUNT],
) -> Result<[f64; KITCHEN_GAS_STREAM_WIDTH], AirflowComponentError> {
    check_positive_finite(pressure_pa, "pressure_pa must be positive")?;
    let h = kitchen_gas_enthalpy_j_kg(temperature_k, mass_fractions_wire)?;
    let mut effort = [0.0_f64; KITCHEN_GAS_STREAM_WIDTH];
    effort[STREAM_PRESSURE] = pressure_pa;
    effort[STREAM_SPECIFIC_ENTHALPY] = h;
    effort[STREAM_CARRIED..].copy_from_slice(mass_fractions_wire);
    Ok(effort)
}

/// Specific enthalpy [J/kg] of liquid water (`H2O(l)`) on `"janaf-298.15K-formation"`.
///
/// Exact difference `h_H2O(g, 273.15 K) - h_H2O(l, 273.15 K) = 2.5006 MJ/kg`
/// matches IAPWS-95 `h_fg(0 C)` to `0.012%` with zero phantom latent-heat offset.
#[must_use]
pub fn kitchen_liquid_water_enthalpy_j_kg(temperature_k: f64) -> f64 {
    H_F_H2O_LIQ_298_J_KG + CP_H2O_LIQ_J_KG_K * (temperature_k - JANAF_T_REF_K)
}

fn wire_to_gas_vec(
    wire: &[f64; KITCHEN_GAS_SPECIES_COUNT],
    wire_to_gas: &[usize; KITCHEN_GAS_SPECIES_COUNT],
) -> Vec<f64> {
    let mut gas_vec = vec![0.0_f64; KITCHEN_GAS_SPECIES_COUNT];
    for (w, &g) in wire_to_gas.iter().enumerate() {
        gas_vec[g] = wire[w];
    }
    gas_vec
}

fn gas_slice_to_wire(
    gas_slice: &[f64],
    wire_to_gas: &[usize; KITCHEN_GAS_SPECIES_COUNT],
) -> [f64; KITCHEN_GAS_SPECIES_COUNT] {
    let mut wire = [0.0_f64; KITCHEN_GAS_SPECIES_COUNT];
    for (w, &g) in wire_to_gas.iter().enumerate() {
        wire[w] = gas_slice[g];
    }
    wire
}

// =============================================================================
// 1. TwoZoneCompartmentComponent
// =============================================================================

/// Static configuration for [`TwoZoneCompartmentComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct TwoZoneCompartmentConfig {
    /// Compartment floor area [m^2], strictly positive.
    pub floor_area_m2: f64,
    /// Compartment ceiling height [m], strictly positive.
    pub height_m: f64,
    /// Initial lower-layer interface elevation above floor [m], in `[0, height_m]`.
    pub initial_interface_height_m: f64,
    /// Explicit local barometric reference pressure `P_atm(z)` [Pa] (never hardcoded).
    pub reference_barometric_pressure_pa: f64,
    /// Sensor geometry for the coupled indoor WBGT probe (default ISO 7243 150 mm globe).
    pub wbgt_geometry: WbgtGeometry,
    /// Bounded two-zone interface/pressure solve controls.
    pub zone_solve: ZoneSolve,
    /// Original 9-species `kitchen_gas_v1` `MixtureGas` caloric owner.
    pub gas: MixtureGas,
}

impl TwoZoneCompartmentConfig {
    /// Construct a validated configuration backed by [`kitchen_gas_v1_mixture`].
    pub fn new(
        floor_area_m2: f64,
        height_m: f64,
        initial_interface_height_m: f64,
        reference_barometric_pressure_pa: f64,
    ) -> Result<Self, AirflowComponentError> {
        let gas = kitchen_gas_v1_mixture()?;
        let config = Self {
            floor_area_m2,
            height_m,
            initial_interface_height_m,
            reference_barometric_pressure_pa,
            wbgt_geometry: WbgtGeometry::default(),
            zone_solve: ZoneSolve::default(),
            gas,
        };
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), AirflowComponentError> {
        check_config_positive(self.floor_area_m2, "floor_area_m2 must be positive")?;
        check_config_positive(self.height_m, "height_m must be positive")?;
        check_config_positive(
            self.reference_barometric_pressure_pa,
            "reference_barometric_pressure_pa must be positive",
        )?;
        if !self.initial_interface_height_m.is_finite()
            || self.initial_interface_height_m < 0.0
            || self.initial_interface_height_m > self.height_m
        {
            return Err(AirflowComponentError::InvalidConfig(
                "initial_interface_height_m must lie in [0, height_m]",
            ));
        }
        build_wire_to_gas_permutation(&self.gas)?;
        Ok(())
    }
}

/// Accepted / candidate state of [`TwoZoneCompartmentComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct TwoZoneCompartmentState {
    /// Physical elapsed simulation time [s].
    pub elapsed_s: f64,
    /// Underlying conservative two-layer gas control volume (clock pinned to 0 via `apply_split`).
    pub zone: TwoZone,
}

impl TwoZoneCompartmentState {
    /// Lower-layer temperature [K].
    #[must_use]
    pub fn lower_temperature_k(&self) -> f64 {
        self.zone.layer(Layer::Lower).temperature().value()
    }

    /// Upper-layer temperature [K].
    #[must_use]
    pub fn upper_temperature_k(&self) -> f64 {
        self.zone.layer(Layer::Upper).temperature().value()
    }

    /// Common compartment thermodynamic pressure [Pa].
    #[must_use]
    pub fn pressure_pa(&self) -> f64 {
        self.zone.pressure().value()
    }

    /// Lower-layer interface height above floor [m].
    #[must_use]
    pub fn interface_height_m(&self) -> f64 {
        self.zone.interface_height().value()
    }

    /// Total gas mass across both layers [kg].
    #[must_use]
    pub fn total_mass_kg(&self) -> f64 {
        self.zone.layer(Layer::Lower).mass_kg() + self.zone.layer(Layer::Upper).mass_kg()
    }
}

/// Reusable `fs_ports::Component` wrapping `fs_gas::multicomponent::compartment::TwoZone`,
/// `crate::compartment` JANAF-298.15K sensible-gauge bridges, explicit `P_atm(z)`, and
/// `crate::wbgt` coupled indoor WBGT probes.
#[derive(Debug, Clone)]
pub struct TwoZoneCompartmentComponent {
    config: TwoZoneCompartmentConfig,
    wire_to_gas: [usize; KITCHEN_GAS_SPECIES_COUNT],
    ports: Vec<PortSpec>,
    layout: PortLayout,
}

impl TwoZoneCompartmentComponent {
    /// Construct a validated two-zone compartment component.
    pub fn new(config: TwoZoneCompartmentConfig) -> Result<Self, AirflowComponentError> {
        config.validate()?;
        let wire_to_gas = build_wire_to_gas_permutation(&config.gas)?;
        let basis = kitchen_gas_v1()?;
        let two =
            NonZeroUsize::new(2).ok_or(AirflowComponentError::InvalidConfig("non-zero width"))?;
        let five =
            NonZeroUsize::new(5).ok_or(AirflowComponentError::InvalidConfig("non-zero width"))?;
        let eight =
            NonZeroUsize::new(8).ok_or(AirflowComponentError::InvalidConfig("non-zero width"))?;

        let ports = vec![
            PortSpec::identified_stream(
                stable_id("upper_stream")?,
                PortRole::FlowIn,
                basis.clone(),
            )?,
            PortSpec::identified_stream(stable_id("lower_stream")?, PortRole::FlowIn, basis)?,
            PortSpec::heat(stable_id("upper_heat")?, PortRole::FlowIn)?,
            PortSpec::heat(stable_id("lower_heat")?, PortRole::FlowIn)?,
            PortSpec::signal_in(stable_id("ambient_pressure")?, NonZeroUsize::MIN),
            PortSpec::signal_in(stable_id("radiant_context")?, two),
            PortSpec::signal_out(stable_id("zone_telemetry")?, eight),
            PortSpec::signal_out(stable_id("wbgt_probe")?, five),
        ];
        let layout = PortLayout::new(&ports)?;
        Ok(Self {
            config,
            wire_to_gas,
            ports,
            layout,
        })
    }

    /// Borrow the static compartment configuration.
    #[must_use]
    pub const fn config(&self) -> &TwoZoneCompartmentConfig {
        &self.config
    }

    /// Borrow the computed port wire layout.
    #[must_use]
    pub const fn layout(&self) -> &PortLayout {
        &self.layout
    }

    /// Build a valid initial compartment state at explicit pressure, layer temperatures,
    /// and `kitchen_gas_v1` wire-order mass fractions.
    pub fn initial_state(
        &self,
        lower_temp_k: f64,
        upper_temp_k: f64,
        lower_mass_fractions_wire: &[f64; KITCHEN_GAS_SPECIES_COUNT],
        upper_mass_fractions_wire: &[f64; KITCHEN_GAS_SPECIES_COUNT],
    ) -> Result<TwoZoneCompartmentState, AirflowComponentError> {
        validate_wire_mass_fractions(lower_mass_fractions_wire)?;
        validate_wire_mass_fractions(upper_mass_fractions_wire)?;
        let lower_gas = wire_to_gas_vec(lower_mass_fractions_wire, &self.wire_to_gas);
        let upper_gas = wire_to_gas_vec(upper_mass_fractions_wire, &self.wire_to_gas);
        let zone = TwoZone::new(
            self.config.gas.clone(),
            Area::new(self.config.floor_area_m2),
            Length::new(self.config.height_m),
            Length::new(self.config.initial_interface_height_m),
            Pressure::new(self.config.reference_barometric_pressure_pa),
            [
                Temperature::new(lower_temp_k),
                Temperature::new(upper_temp_k),
            ],
            [lower_gas, upper_gas],
            || false,
        )?;
        Ok(TwoZoneCompartmentState {
            elapsed_s: 0.0,
            zone,
        })
    }

    fn layer_wire_fractions(
        &self,
        zone: &TwoZone,
        layer: Layer,
    ) -> [f64; KITCHEN_GAS_SPECIES_COUNT] {
        let state = zone.layer(layer);
        let mass = state.mass_kg();
        if mass > 0.0 {
            let mut wire = gas_slice_to_wire(state.species_masses(), &self.wire_to_gas);
            for value in &mut wire {
                *value /= mass;
            }
            return wire;
        }
        let other = match layer {
            Layer::Lower => Layer::Upper,
            Layer::Upper => Layer::Lower,
        };
        let other_state = zone.layer(other);
        let other_mass = other_state.mass_kg();
        if other_mass > 0.0 {
            let mut wire = gas_slice_to_wire(other_state.species_masses(), &self.wire_to_gas);
            for value in &mut wire {
                *value /= other_mass;
            }
            return wire;
        }
        let mut fallback = [0.0_f64; KITCHEN_GAS_SPECIES_COUNT];
        fallback[SLOT_GAS_N2] = DRY_AIR_Y_N2;
        fallback[SLOT_GAS_O2] = DRY_AIR_Y_O2;
        fallback[SLOT_GAS_CO2] = DRY_AIR_Y_CO2;
        fallback
    }

    fn layer_stream_effort(
        &self,
        zone: &TwoZone,
        layer: Layer,
    ) -> Result<[f64; KITCHEN_GAS_STREAM_WIDTH], AirflowComponentError> {
        let state = zone.layer(layer);
        let y_wire = self.layer_wire_fractions(zone, layer);
        let h_wire = if state.mass_kg() > 0.0 {
            layer_janaf_specific_enthalpy_j_kg(zone, layer)?
        } else {
            kitchen_gas_enthalpy_j_kg(state.temperature().value(), &y_wire)?
        };
        let mut out = [0.0_f64; KITCHEN_GAS_STREAM_WIDTH];
        out[STREAM_PRESSURE] = zone.pressure().value();
        out[STREAM_SPECIFIC_ENTHALPY] = h_wire;
        out[STREAM_CARRIED..].copy_from_slice(&y_wire);
        Ok(out)
    }

    fn parse_stream_flow_into_rates(
        &self,
        stream_in: &[f64],
        direct_heat_w: f64,
    ) -> Result<LayerRates, AirflowComponentError> {
        let total_mdot = stream_in[STREAM_MASS_RATE];
        let wire_enthalpy_w = stream_in[STREAM_ENTHALPY_RATE];
        let mut mdot_gas = [0.0_f64; KITCHEN_GAS_SPECIES_COUNT];
        let mut species_sum = 0.0_f64;
        for (w, &g) in self.wire_to_gas.iter().enumerate() {
            let rate = stream_in[STREAM_CARRIED + w];
            species_sum += rate;
            mdot_gas[g] = rate;
        }
        let scale = total_mdot.abs().max(species_sum.abs()).max(1.0);
        if (species_sum - total_mdot).abs() > 1.0e-9 * scale {
            return Err(AirflowComponentError::InvalidInput(
                "stream total mass rate disagrees with sum of species mass rates",
            ));
        }
        let rates =
            janaf_layer_rates(&self.config.gas, &mdot_gas, wire_enthalpy_w + direct_heat_w)?;
        Ok(rates)
    }
}

impl Component for TwoZoneCompartmentComponent {
    type State = TwoZoneCompartmentState;
    type Error = AirflowComponentError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-airflow::TwoZoneCompartment",
        state_family: "two-zone-compartment-v1",
        schema_grammar: "elapsed_s:f64;pressure_pa:f64;interface_height_m:f64;t_lower_k:f64;t_upper_k:f64;y_lower_wire:9xf64;y_upper_wire:9xf64",
        codec_grammar: "23xu64-ieee754-le-words",
        codec_version: 1,
    });

    fn encode_state(&self, state: &Self::State, words: &mut Vec<u64>) -> bool {
        let y_lower = self.layer_wire_fractions(&state.zone, Layer::Lower);
        let y_upper = self.layer_wire_fractions(&state.zone, Layer::Upper);
        words.push(state.elapsed_s.to_bits());
        words.push(state.zone.pressure().value().to_bits());
        words.push(state.zone.interface_height().value().to_bits());
        words.push(
            state
                .zone
                .layer(Layer::Lower)
                .temperature()
                .value()
                .to_bits(),
        );
        words.push(
            state
                .zone
                .layer(Layer::Upper)
                .temperature()
                .value()
                .to_bits(),
        );
        for &v in &y_lower {
            words.push(v.to_bits());
        }
        for &v in &y_upper {
            words.push(v.to_bits());
        }
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Self::State> {
        if words.len() != 5 + 2 * KITCHEN_GAS_SPECIES_COUNT {
            return None;
        }
        let elapsed_s = f64::from_bits(words[0]);
        let pressure_pa = f64::from_bits(words[1]);
        let interface_height_m = f64::from_bits(words[2]);
        let t_lower_k = f64::from_bits(words[3]);
        let t_upper_k = f64::from_bits(words[4]);
        if !elapsed_s.is_finite()
            || elapsed_s < 0.0
            || !pressure_pa.is_finite()
            || pressure_pa <= 0.0
            || !interface_height_m.is_finite()
            || interface_height_m < 0.0
            || interface_height_m > self.config.height_m
        {
            return None;
        }
        let mut y_lower = [0.0_f64; KITCHEN_GAS_SPECIES_COUNT];
        let mut y_upper = [0.0_f64; KITCHEN_GAS_SPECIES_COUNT];
        for (i, dst) in y_lower.iter_mut().enumerate() {
            *dst = f64::from_bits(words[5 + i]);
        }
        for (i, dst) in y_upper.iter_mut().enumerate() {
            *dst = f64::from_bits(words[5 + KITCHEN_GAS_SPECIES_COUNT + i]);
        }
        if validate_wire_mass_fractions(&y_lower).is_err()
            || validate_wire_mass_fractions(&y_upper).is_err()
        {
            return None;
        }
        let lower_gas = wire_to_gas_vec(&y_lower, &self.wire_to_gas);
        let upper_gas = wire_to_gas_vec(&y_upper, &self.wire_to_gas);
        let zone = TwoZone::new(
            self.config.gas.clone(),
            Area::new(self.config.floor_area_m2),
            Length::new(self.config.height_m),
            Length::new(interface_height_m),
            Pressure::new(pressure_pa),
            [Temperature::new(t_lower_k), Temperature::new(t_upper_k)],
            [lower_gas, upper_gas],
            || false,
        )
        .ok()?;
        Some(TwoZoneCompartmentState { elapsed_s, zone })
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend([
            self.config.floor_area_m2.to_bits(),
            self.config.height_m.to_bits(),
            self.config.initial_interface_height_m.to_bits(),
            self.config.reference_barometric_pressure_pa.to_bits(),
            self.config.wbgt_geometry.globe_diameter_m.to_bits(),
            self.config.wbgt_geometry.globe_emissivity.to_bits(),
            self.config.wbgt_geometry.wick_diameter_m.to_bits(),
            self.config.wbgt_geometry.wick_length_m.to_bits(),
            self.config.wbgt_geometry.wick_emissivity.to_bits(),
        ]);
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        Ok(physical_internal_energy_j(&state.zone)?)
    }

    fn stored_mass_kg(&self, state: &Self::State) -> Result<Option<f64>, Self::Error> {
        let total = state.total_mass_kg();
        if !total.is_finite() || total < 0.0 {
            return Err(AirflowComponentError::InvalidState(
                "non-finite or negative two-zone stored mass",
            ));
        }
        Ok(Some(total))
    }

    fn stored_carried_quantity(
        &self,
        state: &Self::State,
        carried: usize,
    ) -> Result<Option<f64>, Self::Error> {
        if carried >= KITCHEN_GAS_SPECIES_COUNT {
            return Ok(None);
        }
        let gas_idx = self.wire_to_gas[carried];
        let total = state.zone.layer(Layer::Lower).species_masses()[gas_idx]
            + state.zone.layer(Layer::Upper).species_masses()[gas_idx];
        if !total.is_finite() || total < 0.0 {
            return Err(AirflowComponentError::InvalidState(
                "non-finite or negative two-zone species inventory",
            ));
        }
        Ok(Some(total))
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
        cx.checkpoint()
            .map_err(|_| AirflowComponentError::Cancelled)?;
        check_dt_and_lengths(dt_s, inputs, outputs, &self.layout)?;
        if !old.elapsed_s.is_finite() || old.elapsed_s < 0.0 {
            return Err(AirflowComponentError::InvalidState(
                "invalid elapsed_s in accepted state",
            ));
        }

        let upper_stream_in = &inputs[self.layout.input_range(two_zone_ports::UPPER_STREAM)];
        let lower_stream_in = &inputs[self.layout.input_range(two_zone_ports::LOWER_STREAM)];
        let q_upper_w = inputs[self.layout.input_range(two_zone_ports::UPPER_HEAT)][0];
        let q_lower_w = inputs[self.layout.input_range(two_zone_ports::LOWER_HEAT)][0];
        let p_atm_pa = check_positive_finite(
            inputs[self.layout.input_range(two_zone_ports::AMBIENT_PRESSURE)][0],
            "ambient_pressure must be positive",
        )?;
        let radiant_in = &inputs[self.layout.input_range(two_zone_ports::RADIANT_CONTEXT)];
        let mrt_k =
            check_positive_finite(radiant_in[0], "mean_radiant_temperature_k must be positive")?;
        let air_speed_m_s = radiant_in[1];
        if !air_speed_m_s.is_finite() || air_speed_m_s < 0.0 {
            return Err(AirflowComponentError::InvalidInput(
                "occupied air speed must be finite and non-negative",
            ));
        }

        let upper_rates = self.parse_stream_flow_into_rates(upper_stream_in, q_upper_w)?;
        let lower_rates = self.parse_stream_flow_into_rates(lower_stream_in, q_lower_w)?;

        let u_old_j = physical_internal_energy_j(&old.zone)?;
        let mut next_zone = old.zone.clone();
        let report = next_zone.apply_split(
            Time::new(dt_s),
            [lower_rates, upper_rates],
            self.config.zone_solve,
            || cx.checkpoint().is_err(),
        )?;
        cx.checkpoint()
            .map_err(|_| AirflowComponentError::Cancelled)?;

        let u_new_j = physical_internal_energy_j(&next_zone)?;
        let stored_change_j = u_new_j - u_old_j;
        let port_energy_in_j = dt_s
            * (upper_stream_in[STREAM_ENTHALPY_RATE]
                + lower_stream_in[STREAM_ENTHALPY_RATE]
                + q_upper_w
                + q_lower_w);

        let upper_effort = self.layer_stream_effort(&next_zone, Layer::Upper)?;
        let lower_effort = self.layer_stream_effort(&next_zone, Layer::Lower)?;
        let t_lower_k = next_zone.layer(Layer::Lower).temperature().value();
        let t_upper_k = next_zone.layer(Layer::Upper).temperature().value();
        let y_lower = self.layer_wire_fractions(&next_zone, Layer::Lower);
        let y_upper = self.layer_wire_fractions(&next_zone, Layer::Upper);
        let p_zone_pa = next_zone.pressure().value();
        let rho_lower = next_zone
            .layer(Layer::Lower)
            .density_kg_m3()
            .unwrap_or_else(|| {
                kitchen_gas_density_kg_m3(p_zone_pa, t_lower_k, &y_lower).unwrap_or(0.0)
            });
        let rho_upper = next_zone
            .layer(Layer::Upper)
            .density_kg_m3()
            .unwrap_or_else(|| {
                kitchen_gas_density_kg_m3(p_zone_pa, t_upper_k, &y_upper).unwrap_or(0.0)
            });
        let rh_lower = kitchen_gas_relative_humidity(p_zone_pa, t_lower_k, &y_lower).unwrap_or(0.0);
        let rh_upper = kitchen_gas_relative_humidity(p_zone_pa, t_upper_k, &y_upper).unwrap_or(0.0);

        // Coupled indoor WBGT evaluation on the occupied lower layer (falls back to upper if lower absent).
        let (t_occ, rh_occ) = if next_zone.layer(Layer::Lower).mass_kg() > 0.0 {
            (t_lower_k, rh_lower)
        } else {
            (t_upper_k, rh_upper)
        };
        let wbgt_in = WbgtInputs::new(t_occ, rh_occ, mrt_k, air_speed_m_s)
            .with_barometric_pressure_pa(p_atm_pa);
        let wbgt_out = match solve_indoor_wbgt_with_geometry(wbgt_in, self.config.wbgt_geometry) {
            Ok(WbgtSolution {
                wbgt_indoor_k,
                natural_wet_bulb_k,
                globe_temperature_k,
                psychrometric_wet_bulb_k,
                ..
            }) => [
                wbgt_indoor_k,
                natural_wet_bulb_k,
                globe_temperature_k,
                psychrometric_wet_bulb_k,
                1.0,
            ],
            Err(WbgtError::AmbientAtOrAboveBoiling { .. } | WbgtError::OutOfDomain { .. }) => {
                [0.0, 0.0, 0.0, 0.0, 0.0]
            }
            Err(err) => return Err(AirflowComponentError::Wbgt(err)),
        };

        outputs[self.layout.output_range(two_zone_ports::UPPER_STREAM)]
            .copy_from_slice(&upper_effort);
        outputs[self.layout.output_range(two_zone_ports::LOWER_STREAM)]
            .copy_from_slice(&lower_effort);
        outputs[self.layout.output_range(two_zone_ports::UPPER_HEAT)][0] = t_upper_k;
        outputs[self.layout.output_range(two_zone_ports::LOWER_HEAT)][0] = t_lower_k;
        outputs[self.layout.output_range(two_zone_ports::ZONE_TELEMETRY)].copy_from_slice(&[
            t_lower_k,
            t_upper_k,
            next_zone.interface_height().value(),
            p_zone_pa,
            rho_lower,
            rho_upper,
            rh_lower,
            rh_upper,
        ]);
        outputs[self.layout.output_range(two_zone_ports::WBGT_PROBE)].copy_from_slice(&wbgt_out);

        *new = TwoZoneCompartmentState {
            elapsed_s: old.elapsed_s + dt_s,
            zone: next_zone,
        };

        let scale_j = u_old_j
            .abs()
            .max(u_new_j.abs())
            .max(port_energy_in_j.abs())
            .max(1.0);
        let tol_j = (1.0e-11 * scale_j)
            .max(self.config.zone_solve.absolute_energy_tolerance_j)
            .max(report.physical_energy_residual_j.abs() * 4.0 + 1.0e-11 * scale_j);
        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: 0.0,
            energy_tolerance_j: tol_j,
            residual: report.physical_energy_residual_j.abs(),
            tolerance: tol_j,
        }))
    }
}

// =============================================================================
// 2. StratifiedOpeningComponent (Gosney–Olama + Exact Analytical PortTangent)
// =============================================================================

/// Static doorway geometry and KM0.4 discharge / strip-curtain card configuration
/// for [`StratifiedOpeningComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct StratifiedOpeningConfig {
    /// Provenance card identifier (e.g. `"open_door_bare"`, `"vinyl_strip_curtain"`).
    pub card_id: String,
    /// Clear doorway width [m], strictly positive.
    pub width_m: f64,
    /// Clear doorway height [m], strictly positive.
    pub height_m: f64,
    /// Gosney–Olama discharge coefficient `C_d in (0, 1]` (default `0.663`).
    pub discharge_coefficient: f64,
    /// Strip-curtain or air-curtain transmission factor `1 - E` in `[0, 1]`.
    pub curtain_transmission: f64,
    /// ASHRAE Ch. 24 doorway flow factor `D_f` in `[0, 1]`.
    pub doorway_factor: f64,
    /// Gravitational acceleration [m/s^2].
    pub gravity_m_s2: f64,
}

impl StratifiedOpeningConfig {
    /// Construct a bare unobstructed Gosney–Olama doorway (`C_d = 0.663`, `tau = 1.0`, `D_f = 1.0`).
    pub fn gosney_olama_bare(width_m: f64, height_m: f64) -> Result<Self, AirflowComponentError> {
        let cfg = Self {
            card_id: "open_door_bare".to_string(),
            width_m,
            height_m,
            discharge_coefficient: GOSNEY_OLAMA_CD,
            curtain_transmission: 1.0,
            doorway_factor: 1.0,
            gravity_m_s2: STANDARD_GRAVITY_M_S2,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Set curtain effectiveness `E in [0, 1]` (sets `curtain_transmission = 1 - E`).
    pub fn with_curtain_effectiveness(
        mut self,
        effectiveness: f64,
    ) -> Result<Self, AirflowComponentError> {
        if !effectiveness.is_finite() || !(0.0..=1.0).contains(&effectiveness) {
            return Err(AirflowComponentError::InvalidConfig(
                "curtain effectiveness must lie in [0, 1]",
            ));
        }
        self.curtain_transmission = 1.0 - effectiveness;
        Ok(self)
    }

    /// Set ASHRAE doorway flow factor `D_f in [0, 1]`.
    pub fn with_doorway_factor(
        mut self,
        doorway_factor: f64,
    ) -> Result<Self, AirflowComponentError> {
        if !doorway_factor.is_finite() || !(0.0..=1.0).contains(&doorway_factor) {
            return Err(AirflowComponentError::InvalidConfig(
                "doorway_factor must lie in [0, 1]",
            ));
        }
        self.doorway_factor = doorway_factor;
        Ok(self)
    }

    /// Load a doorway discharge/curtain configuration from a KM0.4
    /// `doorway-gosney-olama-infiltration/constitutive.tsv` payload.
    pub fn from_matdb_constitutive_tsv(
        tsv_content: &str,
        model_name: &str,
        width_m: f64,
        height_m: f64,
    ) -> Result<Self, AirflowComponentError> {
        let parsed = parse_constitutive_tsv_model(tsv_content, model_name)?;
        if parsed.law_id != "kitchen-doorway-infiltration-v1" {
            return Err(AirflowComponentError::MatDbCard(
                "expected kitchen-doorway-infiltration-v1 law id",
            ));
        }
        if let Some(&(h_min, h_max)) = parsed.validity.get("H_door")
            && !(h_min..=h_max).contains(&height_m)
        {
            return Err(AirflowComponentError::OutOfValidityDomain {
                parameter: "H_door",
                value: height_m,
                min: h_min,
                max: h_max,
            });
        }
        let cd = parsed.require_param("discharge_coeff_cd", "1")?;
        let df = parsed.require_param("doorway_flow_factor_df", "1")?;
        let eff = parsed.require_param("effectiveness_reduction", "1")?;
        if !(0.0..=1.0).contains(&eff) {
            return Err(AirflowComponentError::MatDbCard(
                "effectiveness_reduction outside [0, 1]",
            ));
        }
        let cfg = Self {
            card_id: model_name.to_string(),
            width_m,
            height_m,
            discharge_coefficient: cd,
            curtain_transmission: 1.0 - eff,
            doorway_factor: df,
            gravity_m_s2: STANDARD_GRAVITY_M_S2,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Load a doorway discharge/curtain configuration from an in-memory
    /// `fs_matdb::ConstitutiveModelCard`.
    pub fn from_matdb_card(
        card: &ConstitutiveModelCard,
        model_name: &str,
        width_m: f64,
        height_m: f64,
    ) -> Result<Self, AirflowComponentError> {
        card.validate().map_err(|_| {
            AirflowComponentError::MatDbCard("doorway ConstitutiveModelCard invalid")
        })?;
        if card.law.0 != "kitchen-doorway-infiltration-v1" {
            return Err(AirflowComponentError::MatDbCard(
                "expected kitchen-doorway-infiltration-v1 card",
            ));
        }
        if let Some((h_min, h_max)) = card.validity.bound("H_door")
            && !(h_min..=h_max).contains(&height_m)
        {
            return Err(AirflowComponentError::OutOfValidityDomain {
                parameter: "H_door",
                value: height_m,
                min: h_min,
                max: h_max,
            });
        }
        let cd = card
            .parameters
            .get("discharge_coeff_cd")
            .ok_or(AirflowComponentError::MatDbCard(
                "missing discharge_coeff_cd",
            ))?
            .value;
        let df = card
            .parameters
            .get("doorway_flow_factor_df")
            .ok_or(AirflowComponentError::MatDbCard(
                "missing doorway_flow_factor_df",
            ))?
            .value;
        let eff = card
            .parameters
            .get("effectiveness_reduction")
            .ok_or(AirflowComponentError::MatDbCard(
                "missing effectiveness_reduction",
            ))?
            .value;
        let cfg = Self {
            card_id: model_name.to_string(),
            width_m,
            height_m,
            discharge_coefficient: cd,
            curtain_transmission: 1.0 - eff,
            doorway_factor: df,
            gravity_m_s2: STANDARD_GRAVITY_M_S2,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<(), AirflowComponentError> {
        check_config_positive(self.width_m, "width_m must be positive")?;
        check_config_positive(self.height_m, "height_m must be positive")?;
        if !self.discharge_coefficient.is_finite()
            || self.discharge_coefficient <= 0.0
            || self.discharge_coefficient > 1.0
        {
            return Err(AirflowComponentError::InvalidConfig(
                "discharge_coefficient must lie in (0, 1]",
            ));
        }
        if !self.curtain_transmission.is_finite()
            || !(0.0..=1.0).contains(&self.curtain_transmission)
        {
            return Err(AirflowComponentError::InvalidConfig(
                "curtain_transmission must lie in [0, 1]",
            ));
        }
        if !self.doorway_factor.is_finite() || !(0.0..=1.0).contains(&self.doorway_factor) {
            return Err(AirflowComponentError::InvalidConfig(
                "doorway_factor must lie in [0, 1]",
            ));
        }
        if !self.gravity_m_s2.is_finite() || self.gravity_m_s2 < 0.0 {
            return Err(AirflowComponentError::InvalidConfig(
                "gravity_m_s2 must be finite and non-negative",
            ));
        }
        Ok(())
    }

    fn doorway_spec(&self, open_fraction: f64, p_atm_pa: f64) -> DoorwaySpec {
        let mut spec = DoorwaySpec::gosney_olama(self.width_m, self.height_m)
            .with_discharge_coefficient(self.discharge_coefficient)
            .with_open_fraction(open_fraction)
            .with_curtain_transmission(self.curtain_transmission)
            .with_doorway_factor(self.doorway_factor)
            .with_barometric_pressure_pa(p_atm_pa);
        spec.gravity_m_s2 = self.gravity_m_s2;
        spec
    }
}

/// Stateless Gosney–Olama doorway & stratified infiltration component
/// implementing [`Component`] and exact analytical [`PortTangent`].
#[derive(Debug, Clone)]
pub struct StratifiedOpeningComponent {
    config: StratifiedOpeningConfig,
    ports: Vec<PortSpec>,
    layout: PortLayout,
}

#[test]
fn g1_saturated_doorway_tangent_stays_on_its_phase_at_freezing() {
    // Both cold states are on the saturated branch for this warm, humid feed.
    let p = STANDARD_ATMOSPHERE_PA;
    let y = kitchen_moist_air_wire_fractions(298.15, 0.8, p).unwrap();
    for (t, step) in [(FREEZING_POINT_K, 1e-5), (FREEZING_POINT_K - 1e-6, -1e-5)] {
        let side = StratifiedOpeningComponent::side_deriv(t, &y, p).unwrap();
        let slope = (saturation_vapor_pressure_moist_air_pa(t + step).unwrap()
            - saturation_vapor_pressure_moist_air_pa(t).unwrap())
            / step;
        assert!((side.dpv_dt - slope).abs() < 1e-6 * slope);
    }
}

/// Decoded inputs + Gosney–Olama solution for [`StratifiedOpeningComponent`].
struct OpeningEvaluation {
    h_a: f64,
    y_a: [f64; KITCHEN_GAS_SPECIES_COUNT],
    t_a: f64,
    h_b: f64,
    y_b: [f64; KITCHEN_GAS_SPECIES_COUNT],
    t_b: f64,
    u: f64,
    p_atm: f64,
    sol_full: GosneyOlamaSolution,
    sol: GosneyOlamaSolution,
}

/// Side-level moist-air derivatives for exact analytical `PortTangent`.
struct OpeningSideDeriv {
    dt_dh: f64,
    dt_dy: [f64; KITCHEN_GAS_SPECIES_COUNT],
    dpv_dp_atm: f64,
    dpv_dt: f64,
    dpv_dy: [f64; KITCHEN_GAS_SPECIES_COUNT],
    drho_dp_atm: f64,
    drho_dpv: f64,
    drho_dt: f64,
    dw_dp_atm: f64,
    dw_dpv: f64,
    dyv_dw: f64,
    dhm_dt: f64,
    dhm_dw: f64,
    yv: f64,
    t: f64,
    h_m: f64,
    rho: f64,
}

impl StratifiedOpeningComponent {
    /// Construct a validated Gosney–Olama stratified doorway component.
    pub fn new(config: StratifiedOpeningConfig) -> Result<Self, AirflowComponentError> {
        config.validate()?;
        let basis = kitchen_gas_v1()?;
        let six =
            NonZeroUsize::new(6).ok_or(AirflowComponentError::InvalidConfig("non-zero width"))?;
        let ports = vec![
            PortSpec::identified_stream(stable_id("side_a")?, PortRole::EffortIn, basis.clone())?,
            PortSpec::identified_stream(stable_id("side_b")?, PortRole::EffortIn, basis)?,
            PortSpec::signal_in(stable_id("door_open_fraction")?, NonZeroUsize::MIN),
            PortSpec::signal_in(stable_id("ambient_pressure")?, NonZeroUsize::MIN),
            PortSpec::signal_out(stable_id("diagnostics")?, six),
        ];
        let layout = PortLayout::new(&ports)?;
        Ok(Self {
            config,
            ports,
            layout,
        })
    }

    /// Borrow the static doorway configuration.
    #[must_use]
    pub const fn config(&self) -> &StratifiedOpeningConfig {
        &self.config
    }

    fn evaluate(&self, inputs: &[f64]) -> Result<OpeningEvaluation, AirflowComponentError> {
        let side_a = &inputs[self.layout.input_range(opening_ports::SIDE_A)];
        let side_b = &inputs[self.layout.input_range(opening_ports::SIDE_B)];
        let u = inputs[self.layout.input_range(opening_ports::DOOR_OPEN_FRACTION)][0];
        let p_atm = check_positive_finite(
            inputs[self.layout.input_range(opening_ports::AMBIENT_PRESSURE)][0],
            "ambient_pressure must be positive",
        )?;
        check_positive_finite(side_a[STREAM_PRESSURE], "side_a pressure must be positive")?;
        check_positive_finite(side_b[STREAM_PRESSURE], "side_b pressure must be positive")?;
        if !u.is_finite() || !(0.0..=1.0).contains(&u) {
            return Err(AirflowComponentError::InvalidInput(
                "door_open_fraction u must lie in [0, 1]",
            ));
        }

        let h_a = side_a[STREAM_SPECIFIC_ENTHALPY];
        let y_a = validate_wire_mass_fractions(&side_a[STREAM_CARRIED..])?;
        let t_a = kitchen_gas_temperature_k(h_a, &y_a)?;
        let rh_a = kitchen_gas_relative_humidity(p_atm, t_a, &y_a)?;

        let h_b = side_b[STREAM_SPECIFIC_ENTHALPY];
        let y_b = validate_wire_mass_fractions(&side_b[STREAM_CARRIED..])?;
        let t_b = kitchen_gas_temperature_k(h_b, &y_b)?;
        let rh_b = kitchen_gas_relative_humidity(p_atm, t_b, &y_b)?;

        let door_full = self.config.doorway_spec(1.0, p_atm);
        let door = self.config.doorway_spec(u, p_atm);
        let sol_full = solve_gosney_olama_infiltration(
            door_full,
            MoistAirState::new(t_a, rh_a),
            MoistAirState::new(t_b, rh_b),
        )?;
        let sol = solve_gosney_olama_infiltration(
            door,
            MoistAirState::new(t_a, rh_a),
            MoistAirState::new(t_b, rh_b),
        )?;

        Ok(OpeningEvaluation {
            h_a,
            y_a,
            t_a,
            h_b,
            y_b,
            t_b,
            u,
            p_atm,
            sol_full,
            sol,
        })
    }

    fn side_deriv(
        t_k: f64,
        y: &[f64; KITCHEN_GAS_SPECIES_COUNT],
        p_atm: f64,
    ) -> Result<OpeningSideDeriv, AirflowComponentError> {
        let cp = kitchen_gas_cp_j_kg_k(y);
        let dt_dh = 1.0 / cp;
        let mut dt_dy = [0.0_f64; KITCHEN_GAS_SPECIES_COUNT];
        for (i, spec) in KITCHEN_GAS_WIRE_SPECS.iter().enumerate() {
            dt_dy[i] = -species_specific_enthalpy_janaf(*spec, t_k) / cp;
        }
        let mut inv_m = 0.0_f64;
        for (&yi, spec) in y.iter().zip(KITCHEN_GAS_WIRE_SPECS.iter()) {
            inv_m += yi / spec.molar_mass_kg_mol;
        }
        let m0 = KITCHEN_GAS_WIRE_SPECS[SLOT_GAS_H2O].molar_mass_kg_mol;
        let x_w = (y[SLOT_GAS_H2O] / m0) / inv_m;
        let pv_raw = x_w * p_atm;
        let (p_sat, dp_sat_dt) = fs_thermochem::psychrometrics::wagner_pressure_and_slope(t_k)
            .map_err(|_| OpeningError::InvalidTemperature {
                side: "psychrometric",
                temperature_k: t_k,
            })?;

        let (pv, dpv_dp_atm, dpv_dt, dpv_dy) = if pv_raw < p_sat {
            let mut dy = [0.0_f64; KITCHEN_GAS_SPECIES_COUNT];
            let inv_m2 = inv_m * inv_m;
            for (i, spec) in KITCHEN_GAS_WIRE_SPECS.iter().enumerate() {
                let d_num = if i == SLOT_GAS_H2O { 1.0 / m0 } else { 0.0 };
                let dx_dyi =
                    (d_num * inv_m - (y[SLOT_GAS_H2O] / m0) / spec.molar_mass_kg_mol) / inv_m2;
                dy[i] = p_atm * dx_dyi;
            }
            (pv_raw, x_w, 0.0, dy)
        } else {
            // Differentiate the selected phase only. A centered difference
            // across freezing includes the jump between the two curves.
            (p_sat, 0.0, dp_sat_dt, [0.0_f64; KITCHEN_GAS_SPECIES_COUNT])
        };

        let pd = p_atm - pv;
        let rho = pd / (OPENING_R_DA * t_k) + pv / (OPENING_R_WV * t_k);
        let drho_dp_atm = 1.0 / (OPENING_R_DA * t_k);
        let drho_dpv = (1.0 / OPENING_R_WV - 1.0 / OPENING_R_DA) / t_k;
        let drho_dt = -rho / t_k;

        let w = (OPENING_EPS_W * pv) / pd;
        let dw_dpv = (OPENING_EPS_W * p_atm) / (pd * pd);
        let dw_dp_atm = -(OPENING_EPS_W * pv) / (pd * pd);

        let one_plus_w = 1.0 + w;
        let yv = w / one_plus_w;
        let dyv_dw = 1.0 / (one_plus_w * one_plus_w);
        let tc = t_k - FREEZING_POINT_K;
        let h_m = (OPENING_CP_DA * tc + w * (OPENING_HFG_0C + OPENING_CP_WV * tc)) / one_plus_w;
        let dhm_dt = (1.0 - yv) * OPENING_CP_DA + yv * OPENING_CP_WV;
        let dhm_dw = ((OPENING_HFG_0C + OPENING_CP_WV * tc) - h_m) / one_plus_w;

        Ok(OpeningSideDeriv {
            dt_dh,
            dt_dy,
            dpv_dp_atm,
            dpv_dt,
            dpv_dy,
            drho_dp_atm,
            drho_dpv,
            drho_dt,
            dw_dp_atm,
            dw_dpv,
            dyv_dw,
            dhm_dt,
            dhm_dw,
            yv,
            t: t_k,
            h_m,
            rho,
        })
    }

    /// Assemble the exact analytical `28 x 24` Jacobian `J = d(outputs)/d(inputs)`.
    /// Smooth and non-singular at `u = 0` and at every `rho_a != rho_b`.
    #[allow(clippy::too_many_lines)]
    fn analytical_jacobian(
        &self,
        eval: &OpeningEvaluation,
    ) -> Result<[[f64; 24]; 28], AirflowComponentError> {
        let mut jac = [[0.0_f64; 24]; 28];
        let sa = Self::side_deriv(eval.t_a, &eval.y_a, eval.p_atm)?;
        let sb = Self::side_deriv(eval.t_b, &eval.y_b, eval.p_atm)?;

        // Input column indices:
        // 0..11: side_a [P_a=0, h_a=1, y_a=2..11]
        // 11..22: side_b [P_b=11, h_b=12, y_b=13..22]
        // 22: u
        // 23: p_atm
        const COL_H_A: usize = 1;
        const COL_Y_A: usize = 2;
        const COL_H_B: usize = 12;
        const COL_Y_B: usize = 13;
        const COL_U: usize = 22;
        const COL_PATM: usize = 23;

        // Build gradients of (T_a, rho_a, yv_a, hm_a) and (T_b, rho_b, yv_b, hm_b) wrt all 24 inputs.
        let mut grad_ta = [0.0_f64; 24];
        let mut grad_tb = [0.0_f64; 24];
        let mut grad_rho_a = [0.0_f64; 24];
        let mut grad_rho_b = [0.0_f64; 24];
        let mut grad_yv_a = [0.0_f64; 24];
        let mut grad_yv_b = [0.0_f64; 24];
        let mut grad_hm_a = [0.0_f64; 24];
        let mut grad_hm_b = [0.0_f64; 24];

        let fill_side_grads = |sd: &OpeningSideDeriv,
                               col_h: usize,
                               col_y: usize,
                               g_t: &mut [f64; 24],
                               g_rho: &mut [f64; 24],
                               g_yv: &mut [f64; 24],
                               g_hm: &mut [f64; 24]| {
            g_t[col_h] = sd.dt_dh;
            g_t[col_y..col_y + KITCHEN_GAS_SPECIES_COUNT].copy_from_slice(&sd.dt_dy);
            for col in 0..24 {
                let dt = g_t[col];
                let d_patm = if col == COL_PATM { 1.0 } else { 0.0 };
                let dpv_direct = if col >= col_y && col < col_y + KITCHEN_GAS_SPECIES_COUNT {
                    sd.dpv_dy[col - col_y]
                } else {
                    0.0
                };
                let dpv = sd.dpv_dp_atm * d_patm + sd.dpv_dt * dt + dpv_direct;
                let dw = sd.dw_dp_atm * d_patm + sd.dw_dpv * dpv;
                g_rho[col] = sd.drho_dp_atm * d_patm + sd.drho_dpv * dpv + sd.drho_dt * dt;
                g_yv[col] = sd.dyv_dw * dw;
                g_hm[col] = sd.dhm_dt * dt + sd.dhm_dw * dw;
            }
        };

        fill_side_grads(
            &sa,
            COL_H_A,
            COL_Y_A,
            &mut grad_ta,
            &mut grad_rho_a,
            &mut grad_yv_a,
            &mut grad_hm_a,
        );
        fill_side_grads(
            &sb,
            COL_H_B,
            COL_Y_B,
            &mut grad_tb,
            &mut grad_rho_b,
            &mut grad_yv_b,
            &mut grad_hm_b,
        );

        let m_open = eval.sol_full.mass_flow_in_kg_s;
        let m_dot = eval.sol.mass_flow_in_kg_s;

        // Gradient of m_open and neutral_plane_m wrt all 24 inputs.
        let mut grad_m_open = [0.0_f64; 24];
        let mut grad_zn = [0.0_f64; 24];

        match eval.sol_full.direction {
            InfiltrationDirection::Zero => {}
            InfiltrationDirection::WarmTopInColdBottomOut
            | InfiltrationDirection::CoolBottomInHotTopOut => {
                let (rho_h, rho_l, g_h, g_l) =
                    if eval.sol_full.direction == InfiltrationDirection::WarmTopInColdBottomOut {
                        (sb.rho, sa.rho, &grad_rho_b, &grad_rho_a)
                    } else {
                        (sa.rho, sb.rho, &grad_rho_a, &grad_rho_b)
                    };
                let r = rho_h / rho_l;
                let c = pow(r, 1.0 / 3.0);
                let one_plus_c = 1.0 + c;
                let d_lnm_drho_h = 0.5 / (rho_h * one_plus_c) + 0.5 / (rho_h - rho_l);
                let d_lnm_drho_l = -0.5 / (rho_h - rho_l) + 0.5 * c / (rho_l * one_plus_c);
                let dm_drho_h = m_open * d_lnm_drho_h;
                let dm_drho_l = m_open * d_lnm_drho_l;
                let h_door = self.config.height_m;
                let dzn_drho_h = -h_door * (c / (3.0 * rho_h)) / (one_plus_c * one_plus_c);
                let dzn_drho_l = h_door * (c / (3.0 * rho_l)) / (one_plus_c * one_plus_c);

                for col in 0..24 {
                    grad_m_open[col] = dm_drho_h * g_h[col] + dm_drho_l * g_l[col];
                    grad_zn[col] = dzn_drho_h * g_h[col] + dzn_drho_l * g_l[col];
                }
            }
        }

        // Gradient of m_dot = u * m_open.
        // Smooth & non-singular at u == 0: grad_m[COL_U] = m_open, all others = 0.0!
        let mut grad_m = [0.0_f64; 24];
        for (dst, &src) in grad_m.iter_mut().zip(grad_m_open.iter()) {
            *dst = eval.u * src;
        }
        grad_m[COL_U] = m_open;

        // Output rows 0..11: side_a crossing flow [0, m*(h_a - h_b), m*(y_a - y_b)]
        // Output rows 11..22: side_b crossing flow = -side_a
        let dh_wire = eval.h_a - eval.h_b;
        for col in 0..24 {
            let d_dh = if col == COL_H_A {
                1.0
            } else if col == COL_H_B {
                -1.0
            } else {
                0.0
            };
            let val = grad_m[col] * dh_wire + m_dot * d_dh;
            jac[STREAM_ENTHALPY_RATE][col] = val;
            jac[KITCHEN_GAS_STREAM_WIDTH + STREAM_ENTHALPY_RATE][col] = -val;
        }
        for i in 0..KITCHEN_GAS_SPECIES_COUNT {
            let dy_i = eval.y_a[i] - eval.y_b[i];
            let row_a = STREAM_CARRIED + i;
            let row_b = KITCHEN_GAS_STREAM_WIDTH + row_a;
            for col in 0..24 {
                let d_dy = if col == COL_Y_A + i {
                    1.0
                } else if col == COL_Y_B + i {
                    -1.0
                } else {
                    0.0
                };
                let val = grad_m[col] * dy_i + m_dot * d_dy;
                jac[row_a][col] = val;
                jac[row_b][col] = -val;
            }
        }

        // Output rows 22..28: diagnostics
        // [22: m_dot, 23: q_sens, 24: q_lat, 25: q_tot_ashrae, 26: neutral_plane_m, 27: moisture_inf]
        let cp_moist_a = (1.0 - sa.yv) * OPENING_CP_DA + sa.yv * OPENING_CP_WV;
        let lat_spec = OPENING_HFG_0C + (OPENING_CP_WV - OPENING_CP_DA) * (sb.t - FREEZING_POINT_K);
        let dyv = sa.yv - sb.yv;
        let dt_ab = sa.t - sb.t;
        let dhm_ab = sa.h_m - sb.h_m;
        let moist_inf = m_dot * dyv;

        for col in 0..24 {
            jac[22][col] = grad_m[col];
            let d_cp_a = (OPENING_CP_WV - OPENING_CP_DA) * grad_yv_a[col];
            jac[23][col] = grad_m[col] * cp_moist_a * dt_ab
                + m_dot * d_cp_a * dt_ab
                + m_dot * cp_moist_a * (grad_ta[col] - grad_tb[col]);
            let d_moist = grad_m[col] * dyv + m_dot * (grad_yv_a[col] - grad_yv_b[col]);
            let d_lat_spec = (OPENING_CP_WV - OPENING_CP_DA) * grad_tb[col];
            jac[24][col] = d_moist * lat_spec + moist_inf * d_lat_spec;
            jac[25][col] = grad_m[col] * dhm_ab + m_dot * (grad_hm_a[col] - grad_hm_b[col]);
            jac[26][col] = grad_zn[col];
            jac[27][col] = d_moist;
        }
        Ok(jac)
    }
}

impl Component for StratifiedOpeningComponent {
    type State = ();
    type Error = AirflowComponentError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-airflow::StratifiedOpening",
        state_family: "stratified-opening-v1",
        schema_grammar: "(): stateless Gosney-Olama bidirectional opening",
        codec_grammar: "no words",
        codec_version: 1,
    });

    fn encode_state(&self, (): &(), _words: &mut Vec<u64>) -> bool {
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<()> {
        words.is_empty().then_some(())
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend([
            self.config.width_m.to_bits(),
            self.config.height_m.to_bits(),
            self.config.discharge_coefficient.to_bits(),
            self.config.curtain_transmission.to_bits(),
            self.config.doorway_factor.to_bits(),
            self.config.gravity_m_s2.to_bits(),
        ]);
    }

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

    fn stored_carried_quantity(&self, (): &(), carried: usize) -> Result<Option<f64>, Self::Error> {
        Ok((carried < KITCHEN_GAS_SPECIES_COUNT).then_some(0.0))
    }

    fn end_of_step(&self, _port: usize) -> EndOfStep {
        EndOfStep::Untold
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
        cx.checkpoint()
            .map_err(|_| AirflowComponentError::Cancelled)?;
        check_dt_and_lengths(dt_s, inputs, outputs, &self.layout)?;
        let eval = self.evaluate(inputs)?;

        let m_dot = eval.sol.mass_flow_in_kg_s;
        let h_dot_a = m_dot * (eval.h_a - eval.h_b);

        let mut flow_a = [0.0_f64; KITCHEN_GAS_STREAM_WIDTH];
        let mut flow_b = [0.0_f64; KITCHEN_GAS_STREAM_WIDTH];
        flow_a[STREAM_MASS_RATE] = 0.0;
        flow_a[STREAM_ENTHALPY_RATE] = h_dot_a;
        flow_b[STREAM_MASS_RATE] = 0.0;
        flow_b[STREAM_ENTHALPY_RATE] = -h_dot_a;
        for i in 0..KITCHEN_GAS_SPECIES_COUNT {
            let m_i = m_dot * (eval.y_a[i] - eval.y_b[i]);
            flow_a[STREAM_CARRIED + i] = m_i;
            flow_b[STREAM_CARRIED + i] = -m_i;
        }

        outputs[self.layout.output_range(opening_ports::SIDE_A)].copy_from_slice(&flow_a);
        outputs[self.layout.output_range(opening_ports::SIDE_B)].copy_from_slice(&flow_b);
        outputs[self.layout.output_range(opening_ports::DIAGNOSTICS)].copy_from_slice(&[
            eval.sol.mass_flow_in_kg_s,
            eval.sol.sensible_infiltration_power_w,
            eval.sol.latent_infiltration_power_w,
            eval.sol.total_infiltration_power_w,
            eval.sol.neutral_plane_height_m,
            eval.sol.moisture_infiltration_kg_s,
        ]);

        let t_cold = eval.t_a.min(eval.t_b);
        let t_hot = eval.t_a.max(eval.t_b);
        let q_sens_abs = eval.sol.sensible_infiltration_power_w.abs();
        let s_gen = if t_hot > t_cold {
            dt_s * q_sens_abs * (1.0 / t_cold - 1.0 / t_hot)
        } else {
            0.0
        };
        let scale_j = dt_s * h_dot_a.abs();
        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: s_gen.max(0.0),
            energy_tolerance_j: energy_roundoff_j(scale_j),
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl PortTangent for StratifiedOpeningComponent {
    fn jvp(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        cx.checkpoint()
            .map_err(|_| AirflowComponentError::Cancelled)?;
        check_dt_and_lengths(dt_s, inputs, d_outputs, &self.layout)?;
        if d_inputs.len() != self.layout.input_len() || !d_inputs.iter().all(|v| v.is_finite()) {
            return Err(AirflowComponentError::InvalidInput(
                "invalid d_inputs vector for StratifiedOpeningComponent::jvp",
            ));
        }
        let eval = self.evaluate(inputs)?;
        let jac = self.analytical_jacobian(&eval)?;
        for (row, out_val) in d_outputs.iter_mut().enumerate() {
            let mut sum = 0.0_f64;
            for (col, &dx) in d_inputs.iter().enumerate() {
                sum += jac[row][col] * dx;
            }
            *out_val = sum;
        }
        Ok(())
    }

    fn vjp(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        cx.checkpoint()
            .map_err(|_| AirflowComponentError::Cancelled)?;
        check_positive_finite(dt_s, "dt_s must be positive")?;
        if inputs.len() != self.layout.input_len()
            || bar_inputs.len() != self.layout.input_len()
            || bar_outputs.len() != self.layout.output_len()
            || !inputs.iter().all(|v| v.is_finite())
            || !bar_outputs.iter().all(|v| v.is_finite())
        {
            return Err(AirflowComponentError::InvalidInput(
                "invalid vector length or non-finite value in StratifiedOpeningComponent::vjp",
            ));
        }
        let eval = self.evaluate(inputs)?;
        let jac = self.analytical_jacobian(&eval)?;
        for (col, bar_in) in bar_inputs.iter_mut().enumerate() {
            let mut sum = 0.0_f64;
            for (row, &bo) in bar_outputs.iter().enumerate() {
                sum += jac[row][col] * bo;
            }
            *bar_in = sum;
        }
        Ok(())
    }
}

// =============================================================================
// 3. FanDuctComponent
// =============================================================================

/// Static fan-bank, ductwork loss network, and motor efficiency configuration
/// for [`FanDuctComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct FanDuctConfig {
    /// Original validated AMCA static fan curve.
    pub curve: FanCurve,
    /// Number of identical fans in the bank (`>= 1`).
    pub count: usize,
    /// Series or parallel fan bank arrangement.
    pub arrangement: FanArrangement,
    /// Ductwork, filter, and fitting quadratic loss network.
    pub losses: LossNetwork,
    /// Reference density [kg/m^3] at which `curve` and `losses` were rated (e.g. `1.204`).
    pub reference_density_kg_m3: f64,
    /// Per-fan outlet discharge area [m^2] for outlet velocity pressure recovery.
    pub outlet_area_per_fan_m2: f64,
    /// Fan aerodynamic total efficiency and shaft heat rejection declaration.
    pub energy: FanEnergy,
    /// Electrical motor efficiency `eta_motor in (0, 1]` (`W_shaft / W_elec`).
    pub motor_efficiency: f64,
    /// Whether motor electrical heat loss enters the airstream (`true` for
    /// evaporator/oven blowers; `false` for belt-driven external exhaust motors).
    pub motor_in_airstream: bool,
    /// Incompressible density-affinity and pressure-fraction domain bounds.
    pub domain: FanDomain,
    /// Bounded operating-point root solver controls.
    pub controls: FanControl,
}

impl FanDuctConfig {
    /// Construct a validated fan-duct configuration with wide kitchen density-affinity
    /// domain (`[0.35, 2.0]`, covering hot ovens, cold walk-ins, and Denver altitude).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        curve: FanCurve,
        count: usize,
        arrangement: FanArrangement,
        losses: LossNetwork,
        reference_density_kg_m3: f64,
        outlet_area_per_fan_m2: f64,
        total_efficiency: f64,
        motor_efficiency: f64,
        motor_in_airstream: bool,
        source: SourceProvenance,
    ) -> Result<Self, AirflowComponentError> {
        let cfg = Self {
            curve,
            count,
            arrangement,
            losses,
            reference_density_kg_m3,
            outlet_area_per_fan_m2,
            energy: FanEnergy {
                total_efficiency,
                rejected_loss_fraction: if motor_in_airstream { 0.0 } else { 0.2 },
                source,
            },
            motor_efficiency,
            motor_in_airstream,
            domain: FanDomain {
                density_ratio: [0.35, 2.0],
                maximum_pressure_fraction: 0.1,
            },
            controls: FanControl::default(),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<(), AirflowComponentError> {
        if self.count == 0 {
            return Err(AirflowComponentError::InvalidConfig(
                "fan count must be >= 1",
            ));
        }
        check_config_positive(
            self.reference_density_kg_m3,
            "reference_density_kg_m3 must be positive",
        )?;
        check_config_positive(
            self.outlet_area_per_fan_m2,
            "outlet_area_per_fan_m2 must be positive",
        )?;
        if !self.motor_efficiency.is_finite()
            || self.motor_efficiency <= 0.0
            || self.motor_efficiency > 1.0
        {
            return Err(AirflowComponentError::InvalidConfig(
                "motor_efficiency must lie in (0, 1]",
            ));
        }
        // Validate nominal speed_ratio = 1.0 through FanModel::new immediately.
        let bank = FanBank::new(self.curve.clone(), self.count, self.arrangement, 1.0)?;
        FanModel::new(
            bank,
            self.losses.clone(),
            Density::new(self.reference_density_kg_m3),
            Area::new(self.outlet_area_per_fan_m2),
            self.energy.clone(),
            self.domain,
            || false,
        )?;
        Ok(())
    }
}

/// Accepted / candidate operating-point telemetry state of [`FanDuctComponent`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FanDuctState {
    /// Last accepted volumetric flow rate [m^3/s].
    pub volume_flow_m3_s: f64,
    /// Last accepted air mass flow rate [kg/s].
    pub mass_flow_kg_s: f64,
    /// Last accepted electrical power draw [W].
    pub electrical_power_w: f64,
    /// Last accepted thermal/shaft power deposited into the airstream [W].
    pub gas_heat_w: f64,
    /// Last accepted normalized speed ratio (`0.0` when off).
    pub speed_ratio: f64,
}

impl FanDuctState {
    /// Initial fan-off state.
    #[must_use]
    pub const fn off() -> Self {
        Self {
            volume_flow_m3_s: 0.0,
            mass_flow_kg_s: 0.0,
            electrical_power_w: 0.0,
            gas_heat_w: 0.0,
            speed_ratio: 0.0,
        }
    }

    fn is_valid(&self) -> bool {
        self.volume_flow_m3_s.is_finite()
            && self.volume_flow_m3_s >= 0.0
            && self.mass_flow_kg_s.is_finite()
            && self.mass_flow_kg_s >= 0.0
            && self.electrical_power_w.is_finite()
            && self.electrical_power_w >= 0.0
            && self.gas_heat_w.is_finite()
            && self.gas_heat_w >= 0.0
            && self.speed_ratio.is_finite()
            && self.speed_ratio >= 0.0
    }
}

impl Default for FanDuctState {
    fn default() -> Self {
        Self::off()
    }
}

/// Reusable `fs_ports::Component` wrapping crate-root [`FanCurve`], [`FanBank`],
/// [`LossNetwork`], and [`FanModel`] with density-affinity altitude scaling,
/// electrical power draw, and exact airstream shaft-heat conservation.
#[derive(Debug, Clone)]
pub struct FanDuctComponent {
    config: FanDuctConfig,
    ports: Vec<PortSpec>,
    layout: PortLayout,
}

impl FanDuctComponent {
    /// Construct a validated fan-and-duct component.
    pub fn new(config: FanDuctConfig) -> Result<Self, AirflowComponentError> {
        config.validate()?;
        let basis = kitchen_gas_v1()?;
        let six =
            NonZeroUsize::new(6).ok_or(AirflowComponentError::InvalidConfig("non-zero width"))?;
        let ports = vec![
            PortSpec::identified_stream(stable_id("air_in")?, PortRole::EffortIn, basis.clone())?,
            PortSpec::identified_stream(stable_id("air_out")?, PortRole::EffortIn, basis)?,
            PortSpec::power(
                stable_id("electrical_power")?,
                PortKind::ElectricalVoltageCurrent,
                PortRole::EffortIn,
                NonZeroUsize::MIN,
            )?,
            PortSpec::heat(stable_id("motor_heat")?, PortRole::EffortIn)?,
            PortSpec::signal_in(stable_id("speed_command")?, NonZeroUsize::MIN),
            PortSpec::signal_out(stable_id("diagnostics")?, six),
        ];
        let layout = PortLayout::new(&ports)?;
        Ok(Self {
            config,
            ports,
            layout,
        })
    }

    /// Borrow the static fan-duct configuration.
    #[must_use]
    pub const fn config(&self) -> &FanDuctConfig {
        &self.config
    }
}

impl Component for FanDuctComponent {
    type State = FanDuctState;
    type Error = AirflowComponentError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-airflow::FanDuct",
        state_family: "fan-duct-v1",
        schema_grammar: "volume_flow_m3_s:f64;mass_flow_kg_s:f64;electrical_power_w:f64;gas_heat_w:f64;speed_ratio:f64",
        codec_grammar: "5xu64-ieee754-le-words",
        codec_version: 1,
    });

    fn encode_state(&self, state: &Self::State, words: &mut Vec<u64>) -> bool {
        words.extend([
            state.volume_flow_m3_s.to_bits(),
            state.mass_flow_kg_s.to_bits(),
            state.electrical_power_w.to_bits(),
            state.gas_heat_w.to_bits(),
            state.speed_ratio.to_bits(),
        ]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Self::State> {
        if words.len() != 5 {
            return None;
        }
        let state = FanDuctState {
            volume_flow_m3_s: f64::from_bits(words[0]),
            mass_flow_kg_s: f64::from_bits(words[1]),
            electrical_power_w: f64::from_bits(words[2]),
            gas_heat_w: f64::from_bits(words[3]),
            speed_ratio: f64::from_bits(words[4]),
        };
        state.is_valid().then_some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend([
            self.config.count as u64,
            match self.config.arrangement {
                FanArrangement::Series => 1,
                FanArrangement::Parallel => 2,
            },
            self.config.reference_density_kg_m3.to_bits(),
            self.config.outlet_area_per_fan_m2.to_bits(),
            self.config.energy.total_efficiency.to_bits(),
            self.config.energy.rejected_loss_fraction.to_bits(),
            self.config.motor_efficiency.to_bits(),
            u64::from(self.config.motor_in_airstream),
            self.config.losses.equivalent_resistance().value().to_bits(),
        ]);
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, _state: &Self::State) -> Result<f64, Self::Error> {
        Ok(0.0)
    }

    fn stored_mass_kg(&self, _state: &Self::State) -> Result<Option<f64>, Self::Error> {
        Ok(Some(0.0))
    }

    fn stored_carried_quantity(
        &self,
        _state: &Self::State,
        carried: usize,
    ) -> Result<Option<f64>, Self::Error> {
        Ok((carried < KITCHEN_GAS_SPECIES_COUNT).then_some(0.0))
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
        cx.checkpoint()
            .map_err(|_| AirflowComponentError::Cancelled)?;
        check_dt_and_lengths(dt_s, inputs, outputs, &self.layout)?;
        if !old.is_valid() {
            return Err(AirflowComponentError::InvalidState(
                "invalid accepted FanDuctState",
            ));
        }

        let air_in = &inputs[self.layout.input_range(fan_duct_ports::AIR_IN)];
        let air_out = &inputs[self.layout.input_range(fan_duct_ports::AIR_OUT)];
        let v_line = check_positive_finite(
            inputs[self.layout.input_range(fan_duct_ports::ELECTRICAL_POWER)][0],
            "electrical supply voltage must be positive",
        )?;
        let t_amb_motor = check_positive_finite(
            inputs[self.layout.input_range(fan_duct_ports::MOTOR_HEAT)][0],
            "motor ambient temperature must be positive",
        )?;
        let speed = inputs[self.layout.input_range(fan_duct_ports::SPEED_COMMAND)][0];
        if !speed.is_finite() || speed < 0.0 {
            return Err(AirflowComponentError::InvalidInput(
                "speed_command must be finite and non-negative",
            ));
        }

        let p_in =
            check_positive_finite(air_in[STREAM_PRESSURE], "air_in pressure must be positive")?;
        let p_out = check_positive_finite(
            air_out[STREAM_PRESSURE],
            "air_out pressure must be positive",
        )?;
        let h_in = air_in[STREAM_SPECIFIC_ENTHALPY];
        let y_in = validate_wire_mass_fractions(&air_in[STREAM_CARRIED..])?;
        let t_in = kitchen_gas_temperature_k(h_in, &y_in)?;
        let rho_in = kitchen_gas_density_kg_m3(p_in, t_in, &y_in)?;

        // Fan off (ideal closed damper): exact zero mass, enthalpy, and electrical draw.
        if speed == 0.0 {
            outputs.fill(0.0);
            *new = FanDuctState::off();
            return Ok(Proposal::Step(Receipt::lossless(
                0.0,
                energy_roundoff_j(1.0),
            )));
        }

        let bank = FanBank::new(
            self.config.curve.clone(),
            self.config.count,
            self.config.arrangement,
            speed,
        )?;
        let model = FanModel::new(
            bank,
            self.config.losses.clone(),
            Density::new(self.config.reference_density_kg_m3),
            Area::new(self.config.outlet_area_per_fan_m2),
            self.config.energy.clone(),
            self.config.domain,
            || cx.checkpoint().is_err(),
        )?;
        let op = model.operating_point(
            Pressure::new(p_in),
            Pressure::new(p_out),
            Density::new(rho_in),
            self.config.controls,
            || cx.checkpoint().is_err(),
        )?;

        let q_vol = op.volume_flow.value();
        let m_dot = op.mass_rate.value();
        let shaft_w = op.shaft_power.value();
        let elec_w = shaft_w / self.config.motor_efficiency;
        let motor_loss_w = elec_w - shaft_w;

        let (gas_heat_w, reject_heat_w) = if self.config.motor_in_airstream {
            (
                op.gas_power.value() + motor_loss_w,
                op.rejected_power.value(),
            )
        } else {
            (
                op.gas_power.value(),
                op.rejected_power.value() + motor_loss_w,
            )
        };
        let i_draw_a = elec_w / v_line;

        let h_in_rate_w = m_dot * h_in;
        let h_out_rate_w = h_in_rate_w + gas_heat_w;

        let mut flow_in = [0.0_f64; KITCHEN_GAS_STREAM_WIDTH];
        let mut flow_out = [0.0_f64; KITCHEN_GAS_STREAM_WIDTH];
        flow_in[STREAM_MASS_RATE] = m_dot;
        flow_in[STREAM_ENTHALPY_RATE] = h_in_rate_w;
        flow_out[STREAM_MASS_RATE] = -m_dot;
        flow_out[STREAM_ENTHALPY_RATE] = -h_out_rate_w;
        for i in 0..KITCHEN_GAS_SPECIES_COUNT {
            let m_i = m_dot * y_in[i];
            flow_in[STREAM_CARRIED + i] = m_i;
            flow_out[STREAM_CARRIED + i] = -m_i;
        }

        outputs[self.layout.output_range(fan_duct_ports::AIR_IN)].copy_from_slice(&flow_in);
        outputs[self.layout.output_range(fan_duct_ports::AIR_OUT)].copy_from_slice(&flow_out);
        outputs[self.layout.output_range(fan_duct_ports::ELECTRICAL_POWER)][0] = i_draw_a;
        outputs[self.layout.output_range(fan_duct_ports::MOTOR_HEAT)][0] = -reject_heat_w;
        outputs[self.layout.output_range(fan_duct_ports::DIAGNOSTICS)].copy_from_slice(&[
            q_vol,
            m_dot,
            op.total_pressure_rise.value(),
            shaft_w,
            elec_w,
            gas_heat_w,
        ]);

        *new = FanDuctState {
            volume_flow_m3_s: q_vol,
            mass_flow_kg_s: m_dot,
            electrical_power_w: elec_w,
            gas_heat_w,
            speed_ratio: speed,
        };

        let useful_dp_w = (q_vol * (p_out - p_in)).max(0.0);
        let dissipated_w = (elec_w - useful_dp_w).max(0.0);
        let gas_irrev_w = (gas_heat_w - useful_dp_w).max(0.0);
        let s_gen_j_k = dt_s * (reject_heat_w / t_amb_motor + gas_irrev_w / t_in);
        let scale_j = dt_s * (h_in_rate_w.abs() + h_out_rate_w.abs() + elec_w);

        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j: dt_s * dissipated_w,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: s_gen_j_k.max(0.0),
            energy_tolerance_j: energy_roundoff_j(scale_j),
            residual: op.pressure_residual_pa.abs(),
            tolerance: self.config.controls.pressure_tolerance_pa,
        }))
    }
}

// =============================================================================
// 4. HeatExchangerComponent (NTU-Effectiveness Sensible/Latent & MUA Coil)
// =============================================================================

/// Flow geometry for air-to-air NTU-effectiveness heat exchange.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExchangerArrangement {
    /// Counterflow heat exchanger.
    Counterflow,
    /// Co-current (parallel-flow) heat exchanger.
    CoCurrent,
    /// Crossflow with both fluids unmixed (plate/fin kitchen HRV/RTU cores).
    CrossflowUnmixed,
}

impl From<FlowArrangement> for ExchangerArrangement {
    fn from(value: FlowArrangement) -> Self {
        match value {
            FlowArrangement::CoCurrent => Self::CoCurrent,
            FlowArrangement::Counterflow => Self::Counterflow,
        }
    }
}

/// Operating mode of [`HeatExchangerComponent`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HeatExchangerMode {
    /// Two `kitchen_gas_v1` air streams (sensible plate/coil or enthalpy recovery wheel).
    AirToAir {
        /// Stream flow arrangement.
        arrangement: ExchangerArrangement,
        /// Overall sensible thermal conductance `UA` [W/K], strictly positive.
        ua_sensible_w_k: f64,
        /// Optional latent moisture exchange effectiveness in `[0, 1]`
        /// (`0.0` for sensible-only exchangers; e.g. `0.65` for enthalpy wheel).
        latent_effectiveness: f64,
    },
    /// Single `kitchen_gas_v1` air stream exchanging heat with a `Carrier::Heat` port
    /// (MUA tempering coil, hydronic air-to-water heating/cooling coil, or electric duct heater).
    AirToHeatPort {
        /// Overall air-side thermal conductance `UA` [W/K], strictly positive.
        ua_sensible_w_k: f64,
    },
}

/// Accepted / candidate diagnostic state of [`HeatExchangerComponent`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeatExchangerState {
    /// Last accepted sensible heat transfer rate [W] (positive primary -> secondary or coil -> air).
    pub q_sensible_w: f64,
    /// Last accepted latent moisture enthalpy transfer rate [W].
    pub q_latent_w: f64,
    /// Last accepted thermal effectiveness in `[0, 1]`.
    pub effectiveness: f64,
    /// Last accepted primary (or air) outlet temperature [K].
    pub t_primary_out_k: f64,
    /// Last accepted secondary outlet (or coil) temperature [K].
    pub t_secondary_out_k: f64,
}

impl HeatExchangerState {
    /// Initial idle state before first step.
    #[must_use]
    pub const fn idle() -> Self {
        Self {
            q_sensible_w: 0.0,
            q_latent_w: 0.0,
            effectiveness: 0.0,
            t_primary_out_k: JANAF_T_REF_K,
            t_secondary_out_k: JANAF_T_REF_K,
        }
    }

    fn is_valid(&self) -> bool {
        self.q_sensible_w.is_finite()
            && self.q_latent_w.is_finite()
            && self.effectiveness.is_finite()
            && (0.0..=1.0).contains(&self.effectiveness)
            && self.t_primary_out_k.is_finite()
            && self.t_primary_out_k > 0.0
            && self.t_secondary_out_k.is_finite()
            && self.t_secondary_out_k > 0.0
    }
}

impl Default for HeatExchangerState {
    fn default() -> Self {
        Self::idle()
    }
}

/// Reusable `fs_ports::Component` implementing exact NTU-effectiveness air-to-air
/// (sensible + optional enthalpy-wheel latent) and air-to-heat-port MUA/RTU coils.
#[derive(Debug, Clone)]
pub struct HeatExchangerComponent {
    mode: HeatExchangerMode,
    ports: Vec<PortSpec>,
    layout: PortLayout,
}

fn ntu_effectiveness(arrangement: ExchangerArrangement, ntu: f64, c_r: f64) -> f64 {
    if ntu <= 0.0 {
        return 0.0;
    }
    let cr = c_r.clamp(0.0, 1.0);
    if cr < 1.0e-12 {
        return (1.0 - exp(-ntu)).clamp(0.0, 1.0);
    }
    match arrangement {
        ExchangerArrangement::Counterflow => {
            if (1.0 - cr).abs() < 1.0e-9 {
                (ntu / (1.0 + ntu)).clamp(0.0, 1.0)
            } else {
                let e = exp(-ntu * (1.0 - cr));
                ((1.0 - e) / (1.0 - cr * e)).clamp(0.0, 1.0)
            }
        }
        ExchangerArrangement::CoCurrent => {
            ((1.0 - exp(-ntu * (1.0 + cr))) / (1.0 + cr)).clamp(0.0, 1.0)
        }
        ExchangerArrangement::CrossflowUnmixed => {
            let ntu_022 = pow(ntu, 0.22);
            let ntu_078 = pow(ntu, 0.78);
            let inner = (ntu_022 / cr) * (exp(-cr * ntu_078) - 1.0);
            (1.0 - exp(inner)).clamp(0.0, 1.0)
        }
    }
}

impl HeatExchangerComponent {
    /// Construct an air-to-air NTU-effectiveness heat exchanger (`latent_effectiveness = 0.0`
    /// for sensible plate/coil exchangers, `> 0.0` for enthalpy recovery wheels).
    pub fn air_to_air(
        arrangement: ExchangerArrangement,
        ua_sensible_w_k: f64,
        latent_effectiveness: f64,
    ) -> Result<Self, AirflowComponentError> {
        check_config_positive(ua_sensible_w_k, "ua_sensible_w_k must be positive")?;
        if !latent_effectiveness.is_finite() || !(0.0..=1.0).contains(&latent_effectiveness) {
            return Err(AirflowComponentError::InvalidConfig(
                "latent_effectiveness must lie in [0, 1]",
            ));
        }
        let basis = kitchen_gas_v1()?;
        let two =
            NonZeroUsize::new(2).ok_or(AirflowComponentError::InvalidConfig("non-zero width"))?;
        let six =
            NonZeroUsize::new(6).ok_or(AirflowComponentError::InvalidConfig("non-zero width"))?;
        let ports = vec![
            PortSpec::identified_stream(
                stable_id("primary_in")?,
                PortRole::EffortIn,
                basis.clone(),
            )?,
            PortSpec::identified_stream(
                stable_id("primary_out")?,
                PortRole::EffortIn,
                basis.clone(),
            )?,
            PortSpec::identified_stream(
                stable_id("secondary_in")?,
                PortRole::EffortIn,
                basis.clone(),
            )?,
            PortSpec::identified_stream(stable_id("secondary_out")?, PortRole::EffortIn, basis)?,
            PortSpec::signal_in(stable_id("flow_rates")?, two),
            PortSpec::signal_out(stable_id("diagnostics")?, six),
        ];
        let layout = PortLayout::new(&ports)?;
        Ok(Self {
            mode: HeatExchangerMode::AirToAir {
                arrangement,
                ua_sensible_w_k,
                latent_effectiveness,
            },
            ports,
            layout,
        })
    }

    /// Construct an air-to-air exchanger directly from `crate::conjugate::caloric::exchanger::FlowArrangement`.
    pub fn from_caloric_arrangement(
        arrangement: FlowArrangement,
        ua_sensible_w_k: f64,
        latent_effectiveness: f64,
    ) -> Result<Self, AirflowComponentError> {
        Self::air_to_air(arrangement.into(), ua_sensible_w_k, latent_effectiveness)
    }

    /// Construct an air-to-heat-port tempering/hydronic coil (`kitchen_gas_v1` + `Carrier::Heat`).
    pub fn air_to_heat_port(ua_sensible_w_k: f64) -> Result<Self, AirflowComponentError> {
        check_config_positive(ua_sensible_w_k, "ua_sensible_w_k must be positive")?;
        let basis = kitchen_gas_v1()?;
        let six =
            NonZeroUsize::new(6).ok_or(AirflowComponentError::InvalidConfig("non-zero width"))?;
        let ports = vec![
            PortSpec::identified_stream(stable_id("air_in")?, PortRole::EffortIn, basis.clone())?,
            PortSpec::identified_stream(stable_id("air_out")?, PortRole::EffortIn, basis)?,
            PortSpec::heat(stable_id("coil_heat")?, PortRole::EffortIn)?,
            PortSpec::signal_in(stable_id("flow_rate")?, NonZeroUsize::MIN),
            PortSpec::signal_out(stable_id("diagnostics")?, six),
        ];
        let layout = PortLayout::new(&ports)?;
        Ok(Self {
            mode: HeatExchangerMode::AirToHeatPort { ua_sensible_w_k },
            ports,
            layout,
        })
    }

    /// Declared operating mode.
    #[must_use]
    pub const fn mode(&self) -> HeatExchangerMode {
        self.mode
    }

    #[allow(clippy::too_many_lines)]
    fn propose_air_to_air(
        &self,
        arrangement: ExchangerArrangement,
        ua_w_k: f64,
        eps_lat: f64,
        dt_s: f64,
        inputs: &[f64],
        new: &mut HeatExchangerState,
        outputs: &mut [f64],
    ) -> Result<Proposal, AirflowComponentError> {
        let p_in = &inputs[self.layout.input_range(hx_air_to_air_ports::PRIMARY_IN)];
        let p_out_peer = &inputs[self.layout.input_range(hx_air_to_air_ports::PRIMARY_OUT)];
        let s_in = &inputs[self.layout.input_range(hx_air_to_air_ports::SECONDARY_IN)];
        let s_out_peer = &inputs[self.layout.input_range(hx_air_to_air_ports::SECONDARY_OUT)];
        let flows = &inputs[self.layout.input_range(hx_air_to_air_ports::FLOW_RATES)];

        check_positive_finite(
            p_in[STREAM_PRESSURE],
            "primary_in pressure must be positive",
        )?;
        check_positive_finite(
            p_out_peer[STREAM_PRESSURE],
            "primary_out pressure must be positive",
        )?;
        check_positive_finite(
            s_in[STREAM_PRESSURE],
            "secondary_in pressure must be positive",
        )?;
        check_positive_finite(
            s_out_peer[STREAM_PRESSURE],
            "secondary_out pressure must be positive",
        )?;

        let mdot_1 = flows[0];
        let mdot_2 = flows[1];
        if !mdot_1.is_finite() || mdot_1 < 0.0 || !mdot_2.is_finite() || mdot_2 < 0.0 {
            return Err(AirflowComponentError::InvalidInput(
                "heat exchanger mass flows must be non-negative",
            ));
        }

        let h_1 = p_in[STREAM_SPECIFIC_ENTHALPY];
        let y_1 = validate_wire_mass_fractions(&p_in[STREAM_CARRIED..])?;
        let t_1 = kitchen_gas_temperature_k(h_1, &y_1)?;
        let cp_1 = kitchen_gas_cp_j_kg_k(&y_1);

        let h_2 = s_in[STREAM_SPECIFIC_ENTHALPY];
        let y_2 = validate_wire_mass_fractions(&s_in[STREAM_CARRIED..])?;
        let t_2 = kitchen_gas_temperature_k(h_2, &y_2)?;
        let cp_2 = kitchen_gas_cp_j_kg_k(&y_2);

        if mdot_1 == 0.0 || mdot_2 == 0.0 {
            // Pass any active stream straight through adiabatically, zero heat exchange.
            let write_pass =
                |m: f64, h: f64, y: &[f64; 9], in_dst: &mut [f64], out_dst: &mut [f64]| {
                    in_dst[STREAM_MASS_RATE] = m;
                    in_dst[STREAM_ENTHALPY_RATE] = m * h;
                    out_dst[STREAM_MASS_RATE] = -m;
                    out_dst[STREAM_ENTHALPY_RATE] = -m * h;
                    for i in 0..KITCHEN_GAS_SPECIES_COUNT {
                        let mi = m * y[i];
                        in_dst[STREAM_CARRIED + i] = mi;
                        out_dst[STREAM_CARRIED + i] = -mi;
                    }
                };
            let mut p_in_f = [0.0_f64; KITCHEN_GAS_STREAM_WIDTH];
            let mut p_out_f = [0.0_f64; KITCHEN_GAS_STREAM_WIDTH];
            let mut s_in_f = [0.0_f64; KITCHEN_GAS_STREAM_WIDTH];
            let mut s_out_f = [0.0_f64; KITCHEN_GAS_STREAM_WIDTH];
            write_pass(mdot_1, h_1, &y_1, &mut p_in_f, &mut p_out_f);
            write_pass(mdot_2, h_2, &y_2, &mut s_in_f, &mut s_out_f);
            outputs[self.layout.output_range(hx_air_to_air_ports::PRIMARY_IN)]
                .copy_from_slice(&p_in_f);
            outputs[self.layout.output_range(hx_air_to_air_ports::PRIMARY_OUT)]
                .copy_from_slice(&p_out_f);
            outputs[self.layout.output_range(hx_air_to_air_ports::SECONDARY_IN)]
                .copy_from_slice(&s_in_f);
            outputs[self.layout.output_range(hx_air_to_air_ports::SECONDARY_OUT)]
                .copy_from_slice(&s_out_f);
            outputs[self.layout.output_range(hx_air_to_air_ports::DIAGNOSTICS)]
                .copy_from_slice(&[0.0, 0.0, 0.0, 0.0, t_1, t_2]);
            *new = HeatExchangerState {
                q_sensible_w: 0.0,
                q_latent_w: 0.0,
                effectiveness: 0.0,
                t_primary_out_k: t_1,
                t_secondary_out_k: t_2,
            };
            let scale_j = dt_s * ((mdot_1 * h_1).abs() + (mdot_2 * h_2).abs());
            return Ok(Proposal::Step(Receipt::lossless(
                0.0,
                energy_roundoff_j(scale_j),
            )));
        }

        let c_1 = mdot_1 * cp_1;
        let c_2 = mdot_2 * cp_2;
        let c_min = c_1.min(c_2);
        let c_max = c_1.max(c_2);
        let c_r = c_min / c_max;
        let ntu = ua_w_k / c_min;
        let eps = ntu_effectiveness(arrangement, ntu, c_r);
        let q_sens_w = eps * c_min * (t_1 - t_2);

        let t_1_out = t_1 - q_sens_w / c_1;
        let t_2_out = t_2 + q_sens_w / c_2;

        // Optional enthalpy-wheel water-vapor exchange (conserves mass, H2O, and enthalpy identically).
        let raw_m_w_xfer = eps_lat * mdot_1.min(mdot_2) * (y_1[SLOT_GAS_H2O] - y_2[SLOT_GAS_H2O]);
        let max_from_1 = 0.95 * mdot_1 * y_1[SLOT_GAS_H2O];
        let max_from_2 = 0.95 * mdot_2 * y_2[SLOT_GAS_H2O];
        let m_w_xfer = raw_m_w_xfer.clamp(-max_from_2, max_from_1);
        let t_donor_w = if m_w_xfer >= 0.0 { t_1 } else { t_2 };
        let h_h2o_donor =
            species_specific_enthalpy_janaf(KITCHEN_GAS_WIRE_SPECS[SLOT_GAS_H2O], t_donor_w);
        let h_xfer_w = m_w_xfer * h_h2o_donor;
        let q_lat_reporting_w = m_w_xfer * OPENING_HFG_0C;

        let h_1_in_w = mdot_1 * h_1;
        let h_2_in_w = mdot_2 * h_2;
        let h_1_out_w = h_1_in_w - q_sens_w - h_xfer_w;
        let h_2_out_w = h_2_in_w + q_sens_w + h_xfer_w;

        let mut p_in_f = [0.0_f64; KITCHEN_GAS_STREAM_WIDTH];
        let mut p_out_f = [0.0_f64; KITCHEN_GAS_STREAM_WIDTH];
        let mut s_in_f = [0.0_f64; KITCHEN_GAS_STREAM_WIDTH];
        let mut s_out_f = [0.0_f64; KITCHEN_GAS_STREAM_WIDTH];

        p_in_f[STREAM_MASS_RATE] = mdot_1;
        p_in_f[STREAM_ENTHALPY_RATE] = h_1_in_w;
        p_out_f[STREAM_MASS_RATE] = -(mdot_1 - m_w_xfer);
        p_out_f[STREAM_ENTHALPY_RATE] = -h_1_out_w;

        s_in_f[STREAM_MASS_RATE] = mdot_2;
        s_in_f[STREAM_ENTHALPY_RATE] = h_2_in_w;
        s_out_f[STREAM_MASS_RATE] = -(mdot_2 + m_w_xfer);
        s_out_f[STREAM_ENTHALPY_RATE] = -h_2_out_w;

        for i in 0..KITCHEN_GAS_SPECIES_COUNT {
            let m1i = mdot_1 * y_1[i];
            let m2i = mdot_2 * y_2[i];
            p_in_f[STREAM_CARRIED + i] = m1i;
            s_in_f[STREAM_CARRIED + i] = m2i;
            if i == SLOT_GAS_H2O {
                p_out_f[STREAM_CARRIED + i] = -(m1i - m_w_xfer);
                s_out_f[STREAM_CARRIED + i] = -(m2i + m_w_xfer);
            } else {
                p_out_f[STREAM_CARRIED + i] = -m1i;
                s_out_f[STREAM_CARRIED + i] = -m2i;
            }
        }

        outputs[self.layout.output_range(hx_air_to_air_ports::PRIMARY_IN)].copy_from_slice(&p_in_f);
        outputs[self.layout.output_range(hx_air_to_air_ports::PRIMARY_OUT)]
            .copy_from_slice(&p_out_f);
        outputs[self.layout.output_range(hx_air_to_air_ports::SECONDARY_IN)]
            .copy_from_slice(&s_in_f);
        outputs[self.layout.output_range(hx_air_to_air_ports::SECONDARY_OUT)]
            .copy_from_slice(&s_out_f);
        outputs[self.layout.output_range(hx_air_to_air_ports::DIAGNOSTICS)].copy_from_slice(&[
            q_sens_w,
            q_lat_reporting_w,
            eps,
            ntu,
            t_1_out,
            t_2_out,
        ]);

        *new = HeatExchangerState {
            q_sensible_w: q_sens_w,
            q_latent_w: q_lat_reporting_w,
            effectiveness: eps,
            t_primary_out_k: t_1_out,
            t_secondary_out_k: t_2_out,
        };

        let s_gen_rate = (c_1 * ln(t_1_out / t_1) + c_2 * ln(t_2_out / t_2)).max(0.0);
        let scale_j = dt_s
            * (h_1_in_w.abs()
                + h_1_out_w.abs()
                + h_2_in_w.abs()
                + h_2_out_w.abs()
                + q_sens_w.abs());
        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: dt_s * s_gen_rate,
            energy_tolerance_j: energy_roundoff_j(scale_j),
            residual: 0.0,
            tolerance: 0.0,
        }))
    }

    #[allow(clippy::too_many_lines)]
    fn propose_air_to_heat(
        &self,
        ua_w_k: f64,
        dt_s: f64,
        inputs: &[f64],
        new: &mut HeatExchangerState,
        outputs: &mut [f64],
    ) -> Result<Proposal, AirflowComponentError> {
        let air_in = &inputs[self.layout.input_range(hx_air_to_heat_ports::AIR_IN)];
        let air_out_peer = &inputs[self.layout.input_range(hx_air_to_heat_ports::AIR_OUT)];
        let t_coil_k = check_positive_finite(
            inputs[self.layout.input_range(hx_air_to_heat_ports::COIL_HEAT)][0],
            "coil temperature must be positive",
        )?;
        let mdot = inputs[self.layout.input_range(hx_air_to_heat_ports::FLOW_RATE)][0];
        if !mdot.is_finite() || mdot < 0.0 {
            return Err(AirflowComponentError::InvalidInput(
                "air mass flow rate must be non-negative",
            ));
        }
        check_positive_finite(air_in[STREAM_PRESSURE], "air_in pressure must be positive")?;
        check_positive_finite(
            air_out_peer[STREAM_PRESSURE],
            "air_out pressure must be positive",
        )?;

        let h_in = air_in[STREAM_SPECIFIC_ENTHALPY];
        let y_in = validate_wire_mass_fractions(&air_in[STREAM_CARRIED..])?;
        let t_in = kitchen_gas_temperature_k(h_in, &y_in)?;
        let cp = kitchen_gas_cp_j_kg_k(&y_in);

        if mdot == 0.0 {
            outputs.fill(0.0);
            outputs[self.layout.output_range(hx_air_to_heat_ports::DIAGNOSTICS)]
                .copy_from_slice(&[0.0, 0.0, 0.0, 0.0, t_in, t_coil_k]);
            *new = HeatExchangerState {
                q_sensible_w: 0.0,
                q_latent_w: 0.0,
                effectiveness: 0.0,
                t_primary_out_k: t_in,
                t_secondary_out_k: t_coil_k,
            };
            return Ok(Proposal::Step(Receipt::lossless(
                0.0,
                energy_roundoff_j(1.0),
            )));
        }

        let c_air = mdot * cp;
        let ntu = ua_w_k / c_air;
        let eps = (1.0 - exp(-ntu)).clamp(0.0, 1.0);
        // Positive heat enters the exchanger from the coil port into the airstream.
        let q_to_air_w = eps * c_air * (t_coil_k - t_in);
        let t_out = t_in + q_to_air_w / c_air;
        let h_in_w = mdot * h_in;
        let h_out_w = h_in_w + q_to_air_w;

        let mut in_f = [0.0_f64; KITCHEN_GAS_STREAM_WIDTH];
        let mut out_f = [0.0_f64; KITCHEN_GAS_STREAM_WIDTH];
        in_f[STREAM_MASS_RATE] = mdot;
        in_f[STREAM_ENTHALPY_RATE] = h_in_w;
        out_f[STREAM_MASS_RATE] = -mdot;
        out_f[STREAM_ENTHALPY_RATE] = -h_out_w;
        for i in 0..KITCHEN_GAS_SPECIES_COUNT {
            let mi = mdot * y_in[i];
            in_f[STREAM_CARRIED + i] = mi;
            out_f[STREAM_CARRIED + i] = -mi;
        }

        outputs[self.layout.output_range(hx_air_to_heat_ports::AIR_IN)].copy_from_slice(&in_f);
        outputs[self.layout.output_range(hx_air_to_heat_ports::AIR_OUT)].copy_from_slice(&out_f);
        outputs[self.layout.output_range(hx_air_to_heat_ports::COIL_HEAT)][0] = q_to_air_w;
        outputs[self.layout.output_range(hx_air_to_heat_ports::DIAGNOSTICS)]
            .copy_from_slice(&[q_to_air_w, 0.0, eps, ntu, t_out, t_coil_k]);

        *new = HeatExchangerState {
            q_sensible_w: q_to_air_w,
            q_latent_w: 0.0,
            effectiveness: eps,
            t_primary_out_k: t_out,
            t_secondary_out_k: t_coil_k,
        };

        let s_gen_rate = (c_air * ln(t_out / t_in) - q_to_air_w / t_coil_k).max(0.0);
        let scale_j = dt_s * (h_in_w.abs() + h_out_w.abs() + q_to_air_w.abs());
        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: dt_s * s_gen_rate,
            energy_tolerance_j: energy_roundoff_j(scale_j),
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl Component for HeatExchangerComponent {
    type State = HeatExchangerState;
    type Error = AirflowComponentError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-airflow::HeatExchanger",
        state_family: "heat-exchanger-v1",
        schema_grammar: "q_sensible_w:f64;q_latent_w:f64;effectiveness:f64;t_primary_out_k:f64;t_secondary_out_k:f64",
        codec_grammar: "5xu64-ieee754-le-words",
        codec_version: 1,
    });

    fn encode_state(&self, state: &Self::State, words: &mut Vec<u64>) -> bool {
        words.extend([
            state.q_sensible_w.to_bits(),
            state.q_latent_w.to_bits(),
            state.effectiveness.to_bits(),
            state.t_primary_out_k.to_bits(),
            state.t_secondary_out_k.to_bits(),
        ]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Self::State> {
        if words.len() != 5 {
            return None;
        }
        let state = HeatExchangerState {
            q_sensible_w: f64::from_bits(words[0]),
            q_latent_w: f64::from_bits(words[1]),
            effectiveness: f64::from_bits(words[2]),
            t_primary_out_k: f64::from_bits(words[3]),
            t_secondary_out_k: f64::from_bits(words[4]),
        };
        state.is_valid().then_some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        match self.mode {
            HeatExchangerMode::AirToAir {
                arrangement,
                ua_sensible_w_k,
                latent_effectiveness,
            } => {
                words.extend([
                    1_u64,
                    match arrangement {
                        ExchangerArrangement::Counterflow => 1,
                        ExchangerArrangement::CoCurrent => 2,
                        ExchangerArrangement::CrossflowUnmixed => 3,
                    },
                    ua_sensible_w_k.to_bits(),
                    latent_effectiveness.to_bits(),
                ]);
            }
            HeatExchangerMode::AirToHeatPort { ua_sensible_w_k } => {
                words.extend([2_u64, ua_sensible_w_k.to_bits()]);
            }
        }
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, _state: &Self::State) -> Result<f64, Self::Error> {
        Ok(0.0)
    }

    fn stored_mass_kg(&self, _state: &Self::State) -> Result<Option<f64>, Self::Error> {
        Ok(Some(0.0))
    }

    fn stored_carried_quantity(
        &self,
        _state: &Self::State,
        carried: usize,
    ) -> Result<Option<f64>, Self::Error> {
        Ok((carried < KITCHEN_GAS_SPECIES_COUNT).then_some(0.0))
    }

    fn end_of_step(&self, _port: usize) -> EndOfStep {
        EndOfStep::Untold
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
        cx.checkpoint()
            .map_err(|_| AirflowComponentError::Cancelled)?;
        check_dt_and_lengths(dt_s, inputs, outputs, &self.layout)?;
        if !old.is_valid() {
            return Err(AirflowComponentError::InvalidState(
                "invalid accepted HeatExchangerState",
            ));
        }
        match self.mode {
            HeatExchangerMode::AirToAir {
                arrangement,
                ua_sensible_w_k,
                latent_effectiveness,
            } => self.propose_air_to_air(
                arrangement,
                ua_sensible_w_k,
                latent_effectiveness,
                dt_s,
                inputs,
                new,
                outputs,
            ),
            HeatExchangerMode::AirToHeatPort { ua_sensible_w_k } => {
                self.propose_air_to_heat(ua_sensible_w_k, dt_s, inputs, new, outputs)
            }
        }
    }
}

// =============================================================================
// 5. LumpedCoolingCoilComponent (Wave-1 [S-W1] Thermostat-Gated Rated Coil)
// =============================================================================

/// KM0.4 rated cooling-coil performance card (`kitchen-lumped-cooling-coil-v1`).
///
/// Explicitly tagged `[S-W1]` (steady rated-capacity evaporator/condenser map,
/// zero frost accumulation, zero two-phase refrigerant dynamics).
#[derive(Debug, Clone, PartialEq)]
pub struct LumpedCoolingCoilCard {
    /// Card model identifier (e.g. `"walkin_cooler_18k_btuh"`).
    pub model_id: String,
    /// Nominal net cooling capacity [W] at `(t_box_nom_k, t_amb_nom_k, p_atm_nom_pa)`.
    pub q_nom_w: f64,
    /// Evaporator air-side thermal conductance `UA_evap` [W/K].
    pub ua_evap_w_k: f64,
    /// Condenser air-side thermal conductance `UA_cond` [W/K].
    pub ua_cond_w_k: f64,
    /// Nominal box rating air temperature [K].
    pub t_box_nom_k: f64,
    /// Nominal ambient condenser rating temperature [K].
    pub t_amb_nom_k: f64,
    /// Nominal barometric rating pressure [Pa].
    pub p_atm_nom_pa: f64,
    /// Nominal compressor COP (`Q_evap / W_elec`).
    pub cop_nom: f64,
    /// Nominal sensible heat ratio (`Q_sens / Q_evap`) in `(0, 1]`.
    pub sensible_heat_ratio: f64,
    /// Electric defrost heater power [W] (`0.0` for off-cycle air defrost).
    pub defrost_power_w: f64,
    /// Fraction of operating time spent in scheduled defrost in `[0, 0.5]`.
    pub defrost_duty_fraction: f64,
    /// Barometric altitude capacity derate exponent (`(P_atm / P_nom)^exp`).
    pub altitude_derate_exp: f64,
    /// Linear condenser ambient derate slope [K^-1] (typically negative, e.g. `-0.015`).
    pub amb_derate_per_k: f64,
    /// Declared `ValidityDomain` bounds for box air temperature `T_box` [K].
    pub t_box_bounds_k: (f64, f64),
    /// Declared `ValidityDomain` bounds for ambient condenser temperature `T_amb` [K].
    pub t_amb_bounds_k: (f64, f64),
    /// Declared `ValidityDomain` bounds for barometric pressure `P_atm` [Pa].
    pub p_atm_bounds_pa: (f64, f64),
}

impl LumpedCoolingCoilCard {
    /// Canonical KM0.4 18,000 BTU/h (`5,275 W`) walk-in cooler card.
    #[must_use]
    pub fn walkin_cooler_18k_btuh() -> Self {
        Self {
            model_id: "walkin_cooler_18k_btuh".to_string(),
            q_nom_w: 5_275.0,
            ua_evap_w_k: 660.0,
            ua_cond_w_k: 780.0,
            t_box_nom_k: 274.82,
            t_amb_nom_k: 308.15,
            p_atm_nom_pa: STANDARD_ATMOSPHERE_PA,
            cop_nom: 2.65,
            sensible_heat_ratio: 0.78,
            defrost_power_w: 0.0,
            defrost_duty_fraction: 0.06,
            altitude_derate_exp: 0.8,
            amb_derate_per_k: -0.015,
            t_box_bounds_k: (268.15, 293.15),
            t_amb_bounds_k: (283.15, 325.15),
            p_atm_bounds_pa: (75_000.0, 106_000.0),
        }
    }

    /// Canonical KM0.4 24,000 BTU/h (`7,034 W`) walk-in freezer card.
    #[must_use]
    pub fn walkin_freezer_24k_btuh() -> Self {
        Self {
            model_id: "walkin_freezer_24k_btuh".to_string(),
            q_nom_w: 7_034.0,
            ua_evap_w_k: 820.0,
            ua_cond_w_k: 1_150.0,
            t_box_nom_k: 249.82,
            t_amb_nom_k: 308.15,
            p_atm_nom_pa: STANDARD_ATMOSPHERE_PA,
            cop_nom: 1.45,
            sensible_heat_ratio: 0.88,
            defrost_power_w: 3_600.0,
            defrost_duty_fraction: 0.08,
            altitude_derate_exp: 0.8,
            amb_derate_per_k: -0.018,
            t_box_bounds_k: (238.15, 268.15),
            t_amb_bounds_k: (283.15, 325.15),
            p_atm_bounds_pa: (75_000.0, 106_000.0),
        }
    }

    /// Canonical KM0.4 5-pan (`3,800 W`) blast chiller card.
    #[must_use]
    pub fn blast_chiller_5pan() -> Self {
        Self {
            model_id: "blast_chiller_5pan".to_string(),
            q_nom_w: 3_800.0,
            ua_evap_w_k: 340.0,
            ua_cond_w_k: 520.0,
            t_box_nom_k: 243.15,
            t_amb_nom_k: 305.15,
            p_atm_nom_pa: STANDARD_ATMOSPHERE_PA,
            cop_nom: 1.75,
            sensible_heat_ratio: 0.82,
            defrost_power_w: 1_800.0,
            defrost_duty_fraction: 0.05,
            altitude_derate_exp: 0.8,
            amb_derate_per_k: -0.016,
            t_box_bounds_k: (233.15, 288.15),
            t_amb_bounds_k: (283.15, 325.15),
            p_atm_bounds_pa: (75_000.0, 106_000.0),
        }
    }

    /// Canonical KM0.4 20-pan (`14,500 W`) blast chiller card.
    #[must_use]
    pub fn blast_chiller_20pan() -> Self {
        Self {
            model_id: "blast_chiller_20pan".to_string(),
            q_nom_w: 14_500.0,
            ua_evap_w_k: 1_280.0,
            ua_cond_w_k: 1_950.0,
            t_box_nom_k: 243.15,
            t_amb_nom_k: 305.15,
            p_atm_nom_pa: STANDARD_ATMOSPHERE_PA,
            cop_nom: 1.85,
            sensible_heat_ratio: 0.82,
            defrost_power_w: 6_000.0,
            defrost_duty_fraction: 0.05,
            altitude_derate_exp: 0.8,
            amb_derate_per_k: -0.016,
            t_box_bounds_k: (233.15, 288.15),
            t_amb_bounds_k: (283.15, 325.15),
            p_atm_bounds_pa: (75_000.0, 106_000.0),
        }
    }

    /// Parse a KM0.4 `lumped-cooling-coil-*/constitutive.tsv` model row set directly.
    pub fn from_matdb_constitutive_tsv(
        tsv_content: &str,
        model_name: &str,
    ) -> Result<Self, AirflowComponentError> {
        let parsed = parse_constitutive_tsv_model(tsv_content, model_name)?;
        if parsed.law_id != "kitchen-lumped-cooling-coil-v1" {
            return Err(AirflowComponentError::MatDbCard(
                "expected kitchen-lumped-cooling-coil-v1 law id",
            ));
        }
        let t_box_bounds_k = *parsed
            .validity
            .get("T_box")
            .ok_or(AirflowComponentError::MatDbCard("missing T_box validity"))?;
        let t_amb_bounds_k = *parsed
            .validity
            .get("T_amb")
            .ok_or(AirflowComponentError::MatDbCard("missing T_amb validity"))?;
        let p_atm_bounds_pa = *parsed
            .validity
            .get("P_atm")
            .ok_or(AirflowComponentError::MatDbCard("missing P_atm validity"))?;

        let card = Self {
            model_id: model_name.to_string(),
            q_nom_w: parsed.require_param("q_nom_w", "W")?,
            ua_evap_w_k: parsed.require_param("ua_evap", "W/K")?,
            ua_cond_w_k: parsed.require_param("ua_cond", "W/K")?,
            t_box_nom_k: parsed.require_param("t_box_nom_k", "K")?,
            t_amb_nom_k: parsed.require_param("t_amb_nom_k", "K")?,
            p_atm_nom_pa: parsed.require_param("p_atm_nom_pa", "Pa")?,
            cop_nom: parsed.require_param("cop_nom", "1")?,
            sensible_heat_ratio: parsed.require_param("sensible_heat_ratio", "1")?,
            defrost_power_w: parsed.require_param("defrost_power_w", "W")?,
            defrost_duty_fraction: parsed.require_param("defrost_duty_fraction", "1")?,
            altitude_derate_exp: parsed.require_param("altitude_derate_exp", "1")?,
            amb_derate_per_k: parsed.require_param("amb_derate_per_k", "K^-1")?,
            t_box_bounds_k,
            t_amb_bounds_k,
            p_atm_bounds_pa,
        };
        card.validate()?;
        Ok(card)
    }

    /// Construct from a validated in-memory `fs_matdb::ConstitutiveModelCard`.
    pub fn from_matdb_card(
        card: &ConstitutiveModelCard,
        model_name: &str,
    ) -> Result<Self, AirflowComponentError> {
        card.validate()
            .map_err(|_| AirflowComponentError::MatDbCard("cooling coil card failed validation"))?;
        if card.law.0 != "kitchen-lumped-cooling-coil-v1" {
            return Err(AirflowComponentError::MatDbCard(
                "expected kitchen-lumped-cooling-coil-v1 law id",
            ));
        }
        let get = |key: &str| -> Result<f64, AirflowComponentError> {
            card.parameters
                .get(key)
                .map(|p| p.value)
                .ok_or(AirflowComponentError::MatDbCard(
                    "missing required cooling coil parameter",
                ))
        };
        let t_box_bounds_k =
            card.validity
                .bound("T_box")
                .ok_or(AirflowComponentError::MatDbCard(
                    "missing T_box validity bound",
                ))?;
        let t_amb_bounds_k =
            card.validity
                .bound("T_amb")
                .ok_or(AirflowComponentError::MatDbCard(
                    "missing T_amb validity bound",
                ))?;
        let p_atm_bounds_pa =
            card.validity
                .bound("P_atm")
                .ok_or(AirflowComponentError::MatDbCard(
                    "missing P_atm validity bound",
                ))?;
        let parsed = Self {
            model_id: model_name.to_string(),
            q_nom_w: get("q_nom_w")?,
            ua_evap_w_k: get("ua_evap")?,
            ua_cond_w_k: get("ua_cond")?,
            t_box_nom_k: get("t_box_nom_k")?,
            t_amb_nom_k: get("t_amb_nom_k")?,
            p_atm_nom_pa: get("p_atm_nom_pa")?,
            cop_nom: get("cop_nom")?,
            sensible_heat_ratio: get("sensible_heat_ratio")?,
            defrost_power_w: get("defrost_power_w")?,
            defrost_duty_fraction: get("defrost_duty_fraction")?,
            altitude_derate_exp: get("altitude_derate_exp")?,
            amb_derate_per_k: get("amb_derate_per_k")?,
            t_box_bounds_k,
            t_amb_bounds_k,
            p_atm_bounds_pa,
        };
        parsed.validate()?;
        Ok(parsed)
    }

    fn validate(&self) -> Result<(), AirflowComponentError> {
        check_config_positive(self.q_nom_w, "q_nom_w must be positive")?;
        check_config_positive(self.ua_evap_w_k, "ua_evap_w_k must be positive")?;
        check_config_positive(self.ua_cond_w_k, "ua_cond_w_k must be positive")?;
        check_config_positive(self.t_box_nom_k, "t_box_nom_k must be positive")?;
        check_config_positive(self.t_amb_nom_k, "t_amb_nom_k must be positive")?;
        check_config_positive(self.p_atm_nom_pa, "p_atm_nom_pa must be positive")?;
        check_config_positive(self.cop_nom, "cop_nom must be positive")?;
        if !self.sensible_heat_ratio.is_finite()
            || self.sensible_heat_ratio <= 0.0
            || self.sensible_heat_ratio > 1.0
        {
            return Err(AirflowComponentError::InvalidConfig(
                "sensible_heat_ratio must lie in (0, 1]",
            ));
        }
        if !self.defrost_power_w.is_finite() || self.defrost_power_w < 0.0 {
            return Err(AirflowComponentError::InvalidConfig(
                "defrost_power_w must be non-negative",
            ));
        }
        if !self.defrost_duty_fraction.is_finite()
            || !(0.0..=0.5).contains(&self.defrost_duty_fraction)
        {
            return Err(AirflowComponentError::InvalidConfig(
                "defrost_duty_fraction must lie in [0, 0.5]",
            ));
        }
        if !self.altitude_derate_exp.is_finite() || !(0.0..=2.0).contains(&self.altitude_derate_exp)
        {
            return Err(AirflowComponentError::InvalidConfig(
                "altitude_derate_exp must lie in [0, 2]",
            ));
        }
        if !self.amb_derate_per_k.is_finite() || self.amb_derate_per_k > 0.0 {
            return Err(AirflowComponentError::InvalidConfig(
                "amb_derate_per_k must be finite and <= 0",
            ));
        }
        if self.t_amb_nom_k > self.t_box_nom_k {
            let cop_carnot_nom = self.t_box_nom_k / (self.t_amb_nom_k - self.t_box_nom_k);
            if self.cop_nom >= cop_carnot_nom {
                return Err(AirflowComponentError::InvalidConfig(
                    "nominal COP cannot meet or exceed Carnot COP",
                ));
            }
        }
        for (lo, hi) in [
            self.t_box_bounds_k,
            self.t_amb_bounds_k,
            self.p_atm_bounds_pa,
        ] {
            if !lo.is_finite() || !hi.is_finite() || lo >= hi || lo <= 0.0 {
                return Err(AirflowComponentError::InvalidConfig(
                    "invalid validity domain bounds on cooling coil card",
                ));
            }
        }
        Ok(())
    }

    /// Rated steady evaporator capacity [W] and effective COP at `(t_box_k, t_amb_k, p_atm_pa)`.
    pub fn evaluate_capacity_and_cop(
        &self,
        t_box_k: f64,
        t_amb_k: f64,
        p_atm_pa: f64,
    ) -> Result<(f64, f64), AirflowComponentError> {
        if !(self.t_box_bounds_k.0..=self.t_box_bounds_k.1).contains(&t_box_k) {
            return Err(AirflowComponentError::OutOfValidityDomain {
                parameter: "T_box",
                value: t_box_k,
                min: self.t_box_bounds_k.0,
                max: self.t_box_bounds_k.1,
            });
        }
        if !(self.t_amb_bounds_k.0..=self.t_amb_bounds_k.1).contains(&t_amb_k) {
            return Err(AirflowComponentError::OutOfValidityDomain {
                parameter: "T_amb",
                value: t_amb_k,
                min: self.t_amb_bounds_k.0,
                max: self.t_amb_bounds_k.1,
            });
        }
        if !(self.p_atm_bounds_pa.0..=self.p_atm_bounds_pa.1).contains(&p_atm_pa) {
            return Err(AirflowComponentError::OutOfValidityDomain {
                parameter: "P_atm",
                value: p_atm_pa,
                min: self.p_atm_bounds_pa.0,
                max: self.p_atm_bounds_pa.1,
            });
        }

        let f_amb = (1.0 + self.amb_derate_per_k * (t_amb_k - self.t_amb_nom_k)).clamp(0.25, 1.35);
        let f_alt = pow(p_atm_pa / self.p_atm_nom_pa, self.altitude_derate_exp);
        let f_box = (1.0 + 0.025 * (t_box_k - self.t_box_nom_k)).clamp(0.55, 1.35);
        let q_evap_w = self.q_nom_w * f_amb * f_alt * f_box;

        let dt_lift_nom = (self.t_amb_nom_k - self.t_box_nom_k).max(10.0);
        let dt_lift = (t_amb_k - t_box_k).max(5.0);
        let eta_second_law = (self.cop_nom * dt_lift_nom) / self.t_box_nom_k;
        let cop_carnot_eff = t_box_k / dt_lift;
        let cop_eff = (eta_second_law * cop_carnot_eff).clamp(0.35, 0.85 * cop_carnot_eff);
        Ok((q_evap_w, cop_eff))
    }
}

/// Static configuration for Wave-1 `[S-W1]` [`LumpedCoolingCoilComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct LumpedCoolingCoilConfig {
    /// Rated KM0.4 cooling-coil performance card.
    pub card: LumpedCoolingCoilCard,
    /// Box air thermostat midpoint setpoint [K] (e.g. `275.37 K` = 36 F).
    pub setpoint_k: f64,
    /// Full thermostat hysteresis deadband [K] (cuts in at `setpoint + deadband/2`,
    /// cuts out at `setpoint - deadband/2`).
    pub deadband_k: f64,
    /// Rated evaporator circulation air mass flow [kg/s] at `p_atm_nom_pa`
    /// (scaled linearly with `P_atm / p_atm_nom_pa` for altitude density).
    pub rated_air_mass_flow_kg_s: f64,
    /// Optional continuous evaporator fan parasitic power [W] (enters airstream when on).
    pub evap_fan_power_w: f64,
    /// Scheduled defrost cycle period [s] (`0.0` disables timed defrost events).
    pub defrost_period_s: f64,
}

impl LumpedCoolingCoilConfig {
    /// Construct a validated Wave-1 `[S-W1]` cooling coil configuration.
    pub fn new(
        card: LumpedCoolingCoilCard,
        setpoint_k: f64,
        deadband_k: f64,
        rated_air_mass_flow_kg_s: f64,
        evap_fan_power_w: f64,
        defrost_period_s: f64,
    ) -> Result<Self, AirflowComponentError> {
        card.validate()?;
        check_config_positive(setpoint_k, "setpoint_k must be positive")?;
        if !deadband_k.is_finite() || deadband_k < 0.0 {
            return Err(AirflowComponentError::InvalidConfig(
                "deadband_k must be finite and non-negative",
            ));
        }
        check_config_positive(
            rated_air_mass_flow_kg_s,
            "rated_air_mass_flow_kg_s must be positive",
        )?;
        if !evap_fan_power_w.is_finite() || evap_fan_power_w < 0.0 {
            return Err(AirflowComponentError::InvalidConfig(
                "evap_fan_power_w must be non-negative",
            ));
        }
        if !defrost_period_s.is_finite() || defrost_period_s < 0.0 {
            return Err(AirflowComponentError::InvalidConfig(
                "defrost_period_s must be non-negative",
            ));
        }
        Ok(Self {
            card,
            setpoint_k,
            deadband_k,
            rated_air_mass_flow_kg_s,
            evap_fan_power_w,
            defrost_period_s,
        })
    }

    /// Thermostat cut-in temperature [K] (`setpoint_k + 0.5 * deadband_k`).
    #[must_use]
    pub fn cut_in_temp_k(&self) -> f64 {
        self.setpoint_k + 0.5 * self.deadband_k
    }

    /// Thermostat cut-out temperature [K] (`setpoint_k - 0.5 * deadband_k`).
    #[must_use]
    pub fn cut_out_temp_k(&self) -> f64 {
        self.setpoint_k - 0.5 * self.deadband_k
    }

    fn cooling_window_s(&self) -> f64 {
        self.defrost_period_s * (1.0 - self.card.defrost_duty_fraction)
    }

    fn has_scheduled_defrost(&self) -> bool {
        self.defrost_period_s > 0.0 && self.card.defrost_duty_fraction > 0.0
    }
}

/// Accepted / candidate controller & telemetry state of [`LumpedCoolingCoilComponent`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LumpedCoolingCoilState {
    /// Whether the compressor is engaged (hysteresis memory).
    pub compressor_on: bool,
    /// Whether the coil is currently in its scheduled defrost window.
    pub in_defrost: bool,
    /// Elapsed seconds within the current `[0, defrost_period_s)` cycle.
    pub cycle_clock_s: f64,
    /// Last accepted evaporator heat extraction rate [W].
    pub last_q_evap_w: f64,
    /// Last accepted total electrical draw [W].
    pub last_w_elec_w: f64,
    /// Last accepted condenser heat rejection [W].
    pub last_q_cond_w: f64,
    /// Last accepted condensate mass drain rate [kg/s].
    pub last_condensate_kg_s: f64,
}

impl LumpedCoolingCoilState {
    /// Initial idle state with compressor off and cycle clock at zero.
    #[must_use]
    pub const fn idle() -> Self {
        Self {
            compressor_on: false,
            in_defrost: false,
            cycle_clock_s: 0.0,
            last_q_evap_w: 0.0,
            last_w_elec_w: 0.0,
            last_q_cond_w: 0.0,
            last_condensate_kg_s: 0.0,
        }
    }

    fn is_valid(&self) -> bool {
        self.cycle_clock_s.is_finite()
            && self.cycle_clock_s >= 0.0
            && self.last_q_evap_w.is_finite()
            && self.last_q_evap_w >= 0.0
            && self.last_w_elec_w.is_finite()
            && self.last_w_elec_w >= 0.0
            && self.last_q_cond_w.is_finite()
            && self.last_q_cond_w >= 0.0
            && self.last_condensate_kg_s.is_finite()
            && self.last_condensate_kg_s >= 0.0
    }
}

impl Default for LumpedCoolingCoilState {
    fn default() -> Self {
        Self::idle()
    }
}

/// Wave-1 `[S-W1]` thermostat-gated rated cooling & dehumidification coil
/// implementing [`Component`].
///
/// Explicitly labeled `[S-W1]` (no frost accumulation, no two-phase refrigerant
/// dynamics); Wave-2 upgrades to `KM2.3`'s Peng–Robinson EOS frosting cycle
/// behind the identical port interface.
#[derive(Debug, Clone)]
pub struct LumpedCoolingCoilComponent {
    config: LumpedCoolingCoilConfig,
    ports: Vec<PortSpec>,
    layout: PortLayout,
}

impl LumpedCoolingCoilComponent {
    /// Construct a validated Wave-1 `[S-W1]` lumped cooling coil component.
    pub fn new(config: LumpedCoolingCoilConfig) -> Result<Self, AirflowComponentError> {
        config.card.validate()?;
        let gas_basis = kitchen_gas_v1()?;
        let liq_basis = kitchen_liquid_v1()?;
        let eight =
            NonZeroUsize::new(8).ok_or(AirflowComponentError::InvalidConfig("non-zero width"))?;
        let ports = vec![
            PortSpec::identified_stream(
                stable_id("air_in")?,
                PortRole::EffortIn,
                gas_basis.clone(),
            )?,
            PortSpec::identified_stream(stable_id("air_out")?, PortRole::EffortIn, gas_basis)?,
            PortSpec::identified_stream(
                stable_id("condensate_out")?,
                PortRole::EffortIn,
                liq_basis,
            )?,
            PortSpec::heat(stable_id("condenser_heat")?, PortRole::EffortIn)?,
            PortSpec::power(
                stable_id("electrical_power")?,
                PortKind::ElectricalVoltageCurrent,
                PortRole::EffortIn,
                NonZeroUsize::MIN,
            )?,
            PortSpec::signal_in(stable_id("ambient_pressure")?, NonZeroUsize::MIN),
            PortSpec::signal_out(stable_id("diagnostics")?, eight),
        ];
        let layout = PortLayout::new(&ports)?;
        Ok(Self {
            config,
            ports,
            layout,
        })
    }

    /// Borrow the static coil configuration and KM0.4 card.
    #[must_use]
    pub const fn config(&self) -> &LumpedCoolingCoilConfig {
        &self.config
    }

    /// Explicit Wave-1 fidelity rung identifier (`"[S-W1]"`).
    #[must_use]
    pub const fn fidelity_rung(&self) -> &'static str {
        LUMPED_COIL_FIDELITY_RUNG
    }

    /// Explicit no-frost / no-two-phase limitation disclosure.
    #[must_use]
    pub const fn limitation_notice(&self) -> &'static str {
        LUMPED_COIL_NO_FROST_LIMITATION
    }

    /// Borrow the unified multi-basis `PortLayout` (15 carried slots unifying `H2O`
    /// across `kitchen_gas_v1` and `kitchen_liquid_v1`).
    #[must_use]
    pub const fn layout(&self) -> &PortLayout {
        &self.layout
    }
}

impl Component for LumpedCoolingCoilComponent {
    type State = LumpedCoolingCoilState;
    type Error = AirflowComponentError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-airflow::LumpedCoolingCoil",
        state_family: "lumped-cooling-coil-sw1-v1",
        schema_grammar: "compressor_on:u64;in_defrost:u64;cycle_clock_s:f64;last_q_evap_w:f64;last_w_elec_w:f64;last_q_cond_w:f64;last_condensate_kg_s:f64",
        codec_grammar: "7xu64-ieee754-le-words",
        codec_version: 1,
    });

    fn encode_state(&self, state: &Self::State, words: &mut Vec<u64>) -> bool {
        words.extend([
            u64::from(state.compressor_on),
            u64::from(state.in_defrost),
            state.cycle_clock_s.to_bits(),
            state.last_q_evap_w.to_bits(),
            state.last_w_elec_w.to_bits(),
            state.last_q_cond_w.to_bits(),
            state.last_condensate_kg_s.to_bits(),
        ]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Self::State> {
        if words.len() != 7 || words[0] > 1 || words[1] > 1 {
            return None;
        }
        let state = LumpedCoolingCoilState {
            compressor_on: words[0] == 1,
            in_defrost: words[1] == 1,
            cycle_clock_s: f64::from_bits(words[2]),
            last_q_evap_w: f64::from_bits(words[3]),
            last_w_elec_w: f64::from_bits(words[4]),
            last_q_cond_w: f64::from_bits(words[5]),
            last_condensate_kg_s: f64::from_bits(words[6]),
        };
        if self.config.has_scheduled_defrost()
            && state.cycle_clock_s >= self.config.defrost_period_s
        {
            return None;
        }
        state.is_valid().then_some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend([
            self.config.card.q_nom_w.to_bits(),
            self.config.card.ua_evap_w_k.to_bits(),
            self.config.card.ua_cond_w_k.to_bits(),
            self.config.card.t_box_nom_k.to_bits(),
            self.config.card.t_amb_nom_k.to_bits(),
            self.config.card.p_atm_nom_pa.to_bits(),
            self.config.card.cop_nom.to_bits(),
            self.config.card.sensible_heat_ratio.to_bits(),
            self.config.card.defrost_power_w.to_bits(),
            self.config.card.defrost_duty_fraction.to_bits(),
            self.config.card.altitude_derate_exp.to_bits(),
            self.config.card.amb_derate_per_k.to_bits(),
            self.config.setpoint_k.to_bits(),
            self.config.deadband_k.to_bits(),
            self.config.rated_air_mass_flow_kg_s.to_bits(),
            self.config.evap_fan_power_w.to_bits(),
            self.config.defrost_period_s.to_bits(),
        ]);
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::NonSmooth
    }

    fn stored_energy_j(&self, _state: &Self::State) -> Result<f64, Self::Error> {
        Ok(0.0)
    }

    fn stored_mass_kg(&self, _state: &Self::State) -> Result<Option<f64>, Self::Error> {
        Ok(Some(0.0))
    }

    fn stored_carried_quantity(
        &self,
        _state: &Self::State,
        carried: usize,
    ) -> Result<Option<f64>, Self::Error> {
        Ok((carried < self.layout.carried_len()).then_some(0.0))
    }

    fn next_event_s(&self, state: &Self::State) -> Option<f64> {
        if !self.config.has_scheduled_defrost() || !state.cycle_clock_s.is_finite() {
            return None;
        }
        let period = self.config.defrost_period_s;
        let t_cool_end = self.config.cooling_window_s();
        let clock = state.cycle_clock_s.rem_euclid(period);
        let remaining = if state.in_defrost || clock >= t_cool_end {
            period - clock
        } else {
            t_cool_end - clock
        };
        Some(remaining.max(1.0e-6))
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
        cx.checkpoint()
            .map_err(|_| AirflowComponentError::Cancelled)?;
        check_dt_and_lengths(dt_s, inputs, outputs, &self.layout)?;
        if !old.is_valid() {
            return Err(AirflowComponentError::InvalidState(
                "invalid accepted LumpedCoolingCoilState",
            ));
        }

        let air_in = &inputs[self.layout.input_range(cooling_coil_ports::AIR_IN)];
        let air_out_peer = &inputs[self.layout.input_range(cooling_coil_ports::AIR_OUT)];
        let drain_peer = &inputs[self.layout.input_range(cooling_coil_ports::CONDENSATE_OUT)];
        let t_amb_k = check_positive_finite(
            inputs[self.layout.input_range(cooling_coil_ports::CONDENSER_HEAT)][0],
            "condenser ambient temperature must be positive",
        )?;
        let v_line = check_positive_finite(
            inputs[self
                .layout
                .input_range(cooling_coil_ports::ELECTRICAL_POWER)][0],
            "electrical supply voltage must be positive",
        )?;
        let p_atm_pa = check_positive_finite(
            inputs[self
                .layout
                .input_range(cooling_coil_ports::AMBIENT_PRESSURE)][0],
            "ambient_pressure must be positive",
        )?;

        check_positive_finite(air_in[STREAM_PRESSURE], "air_in pressure must be positive")?;
        check_positive_finite(
            air_out_peer[STREAM_PRESSURE],
            "air_out pressure must be positive",
        )?;
        check_positive_finite(
            drain_peer[STREAM_PRESSURE],
            "condensate_out pressure must be positive",
        )?;

        let h_in = air_in[STREAM_SPECIFIC_ENTHALPY];
        let y_in = validate_wire_mass_fractions(&air_in[STREAM_CARRIED..])?;
        let t_box_k = kitchen_gas_temperature_k(h_in, &y_in)?;

        // Always validate the card ValidityDomain so out-of-domain operating points refuse cleanly.
        let (q_cap_w, cop_eff) = self
            .config
            .card
            .evaluate_capacity_and_cop(t_box_k, t_amb_k, p_atm_pa)?;

        // Advance scheduled defrost clock (step mode stays constant over dt_s; next_event_s bounds transitions).
        let active_defrost = old.in_defrost;
        let (next_clock_s, next_in_defrost) = if self.config.has_scheduled_defrost() {
            let period = self.config.defrost_period_s;
            let t_cool_end = self.config.cooling_window_s();
            let raw_next = old.cycle_clock_s + dt_s;
            let wrapped = raw_next.rem_euclid(period);
            let in_def = wrapped >= t_cool_end - 1.0e-9 && wrapped < period - 1.0e-9;
            (wrapped, in_def)
        } else {
            (0.0, false)
        };

        // Thermostat hysteresis evaluation.
        let compressor_active = if active_defrost {
            false
        } else if t_box_k >= self.config.cut_in_temp_k() {
            true
        } else if t_box_k <= self.config.cut_out_temp_k() {
            false
        } else {
            old.compressor_on
        };

        let mdot_air =
            self.config.rated_air_mass_flow_kg_s * (p_atm_pa / self.config.card.p_atm_nom_pa);
        let h_in_rate_w = mdot_air * h_in;

        let (
            q_evap_w,
            q_sens_w,
            q_lat_w,
            w_elec_w,
            q_cond_w,
            mdot_cond_kg_s,
            h_cond_out_w,
            h_air_out_w,
            mode_code,
            s_gen_rate,
        ) = if active_defrost {
            let w_def = self.config.card.defrost_power_w;
            let h_out = h_in_rate_w + w_def;
            (
                0.0,
                0.0,
                0.0,
                w_def,
                0.0,
                0.0,
                0.0,
                h_out,
                2.0,
                w_def / t_box_k,
            )
        } else if compressor_active {
            let t_coil_surf = (t_box_k - q_cap_w / self.config.card.ua_evap_w_k).max(210.0);
            let t_cond_liq = t_coil_surf.max(FREEZING_POINT_K);
            let h_h2o_g =
                species_specific_enthalpy_janaf(KITCHEN_GAS_WIRE_SPECS[SLOT_GAS_H2O], t_box_k);
            let h_h2o_l = kitchen_liquid_water_enthalpy_j_kg(t_cond_liq);
            let h_fg_local = (h_h2o_g - h_h2o_l).max(1.0e5);

            let y_sat_coil = kitchen_moist_air_wire_fractions(t_coil_surf, 1.0, p_atm_pa)
                .map_or(0.0, |y| y[SLOT_GAS_H2O]);
            let mdot_cond_max = (mdot_air * (y_in[SLOT_GAS_H2O] - y_sat_coil).max(0.0))
                .min(0.90 * mdot_air * y_in[SLOT_GAS_H2O]);
            let q_lat_target = (1.0 - self.config.card.sensible_heat_ratio) * q_cap_w;
            let mdot_cond = (q_lat_target / h_fg_local).clamp(0.0, mdot_cond_max);
            let h_cond_out = mdot_cond * h_h2o_l;

            let mdot_air_out = mdot_air - mdot_cond;
            let mut y_out = [0.0_f64; KITCHEN_GAS_SPECIES_COUNT];
            for (i, dst) in y_out.iter_mut().enumerate() {
                let m_i = if i == SLOT_GAS_H2O {
                    mdot_air * y_in[i] - mdot_cond
                } else {
                    mdot_air * y_in[i]
                };
                *dst = m_i / mdot_air_out;
            }
            let h_out_min =
                kitchen_gas_enthalpy_j_kg(t_coil_surf.max(KITCHEN_GAS_MIN_TEMP_K + 1.0), &y_out)?;
            let q_evap_phys_max = (h_in_rate_w - h_cond_out - mdot_air_out * h_out_min).max(0.0);
            let q_evap = q_cap_w.min(q_evap_phys_max);

            let w_comp = q_evap / cop_eff;
            let w_fan = self.config.evap_fan_power_w;
            let w_elec = w_comp + w_fan;
            let q_cond = q_evap + w_comp;
            // First law: H_in - H_air_out - H_cond_out + (w_comp + w_fan) - (q_evap + w_comp) = 0
            // => H_air_out = H_in - H_cond_out - q_evap + w_fan.
            let h_air_out = h_in_rate_w - h_cond_out - q_evap + w_fan;
            let q_lat = mdot_cond * h_fg_local;
            let q_sens = (q_evap - q_lat).max(0.0);
            let s_gen = (q_cond / t_amb_k - q_evap / t_box_k).max(0.0) + w_fan / t_box_k;
            (
                q_evap, q_sens, q_lat, w_elec, q_cond, mdot_cond, h_cond_out, h_air_out, 1.0, s_gen,
            )
        } else {
            // Compressor off: optional continuous evaporator fan only.
            let w_fan = self.config.evap_fan_power_w;
            let h_out = h_in_rate_w + w_fan;
            (
                0.0,
                0.0,
                0.0,
                w_fan,
                0.0,
                0.0,
                0.0,
                h_out,
                0.0,
                w_fan / t_box_k,
            )
        };

        let mut air_in_f = [0.0_f64; KITCHEN_GAS_STREAM_WIDTH];
        let mut air_out_f = [0.0_f64; KITCHEN_GAS_STREAM_WIDTH];
        let mut cond_out_f = [0.0_f64; KITCHEN_LIQUID_STREAM_WIDTH];

        air_in_f[STREAM_MASS_RATE] = mdot_air;
        air_in_f[STREAM_ENTHALPY_RATE] = h_in_rate_w;
        air_out_f[STREAM_MASS_RATE] = -(mdot_air - mdot_cond_kg_s);
        air_out_f[STREAM_ENTHALPY_RATE] = -h_air_out_w;
        cond_out_f[STREAM_MASS_RATE] = -mdot_cond_kg_s;
        cond_out_f[STREAM_ENTHALPY_RATE] = -h_cond_out_w;
        cond_out_f[STREAM_CARRIED + SLOT_LIQ_H2O] = -mdot_cond_kg_s;

        for i in 0..KITCHEN_GAS_SPECIES_COUNT {
            let mi = mdot_air * y_in[i];
            air_in_f[STREAM_CARRIED + i] = mi;
            if i == SLOT_GAS_H2O {
                air_out_f[STREAM_CARRIED + i] = -(mi - mdot_cond_kg_s);
            } else {
                air_out_f[STREAM_CARRIED + i] = -mi;
            }
        }

        outputs[self.layout.output_range(cooling_coil_ports::AIR_IN)].copy_from_slice(&air_in_f);
        outputs[self.layout.output_range(cooling_coil_ports::AIR_OUT)].copy_from_slice(&air_out_f);
        outputs[self.layout.output_range(cooling_coil_ports::CONDENSATE_OUT)]
            .copy_from_slice(&cond_out_f);
        outputs[self.layout.output_range(cooling_coil_ports::CONDENSER_HEAT)][0] = -q_cond_w;
        outputs[self
            .layout
            .output_range(cooling_coil_ports::ELECTRICAL_POWER)][0] = w_elec_w / v_line;
        outputs[self.layout.output_range(cooling_coil_ports::DIAGNOSTICS)].copy_from_slice(&[
            q_evap_w,
            q_sens_w,
            q_lat_w,
            w_elec_w,
            q_cond_w,
            if w_elec_w > 0.0 && q_evap_w > 0.0 {
                cop_eff
            } else {
                0.0
            },
            mdot_cond_kg_s,
            mode_code,
        ]);

        *new = LumpedCoolingCoilState {
            compressor_on: compressor_active,
            in_defrost: next_in_defrost,
            cycle_clock_s: next_clock_s,
            last_q_evap_w: q_evap_w,
            last_w_elec_w: w_elec_w,
            last_q_cond_w: q_cond_w,
            last_condensate_kg_s: mdot_cond_kg_s,
        };

        let scale_j = dt_s
            * (h_in_rate_w.abs() + h_air_out_w.abs() + h_cond_out_w.abs() + w_elec_w + q_cond_w);
        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: (dt_s * s_gen_rate).max(0.0),
            energy_tolerance_j: energy_roundoff_j(scale_j),
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

// =============================================================================
// Fail-Closed KM0.4 `frankensim.constitutive-source.v1` TSV Parser
// =============================================================================

struct ParsedConstitutiveTsvModel {
    law_id: String,
    params: BTreeMap<String, (f64, String)>,
    validity: BTreeMap<String, (f64, f64)>,
}

impl ParsedConstitutiveTsvModel {
    fn require_param(&self, key: &str, expected_unit: &str) -> Result<f64, AirflowComponentError> {
        let Some((val, unit)) = self.params.get(key) else {
            return Err(AirflowComponentError::MatDbCard(
                "missing required parameter in constitutive.tsv",
            ));
        };
        if unit != expected_unit {
            return Err(AirflowComponentError::MatDbCard(
                "parameter SI unit mismatch in constitutive.tsv",
            ));
        }
        if !val.is_finite() {
            return Err(AirflowComponentError::MatDbCard(
                "non-finite parameter value in constitutive.tsv",
            ));
        }
        Ok(*val)
    }
}

fn parse_constitutive_tsv_model(
    tsv_content: &str,
    model_name: &str,
) -> Result<ParsedConstitutiveTsvModel, AirflowComponentError> {
    let mut lines = tsv_content
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'));
    let header = lines
        .next()
        .ok_or(AirflowComponentError::MatDbCard("empty constitutive.tsv"))?;
    if header != "frankensim.constitutive-source.v1" {
        return Err(AirflowComponentError::MatDbCard(
            "unexpected constitutive.tsv header",
        ));
    }
    let mut law_id: Option<String> = None;
    let mut params = BTreeMap::new();
    let mut validity = BTreeMap::new();

    for line in lines {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 3 || cols[1] != model_name {
            continue;
        }
        match cols[0] {
            "model" => {
                if cols.len() < 7 {
                    return Err(AirflowComponentError::MatDbCard("malformed model row"));
                }
                law_id = Some(cols[2].to_string());
            }
            "parameter" => {
                if cols.len() < 5 {
                    return Err(AirflowComponentError::MatDbCard("malformed parameter row"));
                }
                let val: f64 = cols[3]
                    .parse()
                    .map_err(|_| AirflowComponentError::MatDbCard("invalid parameter float"))?;
                params.insert(cols[2].to_string(), (val, cols[4].to_string()));
            }
            "validity" => {
                if cols.len() < 6 {
                    return Err(AirflowComponentError::MatDbCard("malformed validity row"));
                }
                let lo: f64 = cols[3]
                    .parse()
                    .map_err(|_| AirflowComponentError::MatDbCard("invalid validity min"))?;
                let hi: f64 = cols[4]
                    .parse()
                    .map_err(|_| AirflowComponentError::MatDbCard("invalid validity max"))?;
                validity.insert(cols[2].to_string(), (lo, hi));
            }
            _ => {}
        }
    }

    let law_id = law_id.ok_or(AirflowComponentError::MatDbCard(
        "requested model not found in constitutive.tsv",
    ))?;
    Ok(ParsedConstitutiveTsvModel {
        law_id,
        params,
        validity,
    })
}
