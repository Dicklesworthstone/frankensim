//! Reusable `fs-ports::Component` adapter for Type I / Type II commercial kitchen
//! exhaust hoods: buoyant plume capture & containment, baffle-filter grease-aerosol
//! deposition, makeup-air (MUA) balance, radiant-vs-convective room load split,
//! and coupled indoor WBGT heat-stress telemetry (`KM4.4`).
//!
//! # Composition Architecture (Rule 1: Compose, Do Not Enumerate)
//! [`ExhaustHoodComponent`] wraps the frozen first-principles physics kernels in
//! [`crate::hood_plume`] (Heskestad 1984 buoyant plume entrainment, ASHRAE 154
//! smooth capture-and-containment & MUA depressurization, Stokes inertial-impaction
//! grease-aerosol baffle filtration) and [`crate::wbgt`] (Liljegren/ISO 7243 indoor
//! WBGT) behind the shared [`fs_ports::component::Component`] contract on the
//! canonical `kitchen_gas_v1` stream basis (`"janaf-298.15K-formation"` enthalpy
//! convention):
//!
//! - **Type I grease hoods** (light-duty ovens/steamers, medium-duty griddles/fryers/ranges,
//!   heavy-duty charbroilers): model capture-and-containment fraction
//!   `eta_cap(V_exh, Q_c, v_crossdraft, overhang, side_panels)`, split plume mass,
//!   moisture (`H2O`), combustion products (`CO2`, `CO`), convective heat `Q_c`,
//!   and `grease_vapor` aerosol between captured exhaust and spilled kitchen upper
//!   layer, and retain baffle-deposited grease mass & enthalpy in explicit component
//!   state (`stored_mass_kg`, `stored_carried_quantity`, `stored_energy_j`) so total
//!   mass, all 9 species, and JANAF enthalpy close to `< 1e-11`.
//! - **Type II condensate/heat hoods** (high-temperature dish-pit / 180 °F booster
//!   steam hoods): operate without a Type I baffle grease filter (`baffle_filter = None`),
//!   splitting hot humid steam plumes between exhaust and dish-room upper layer so
//!   undersized hoods drive measurable dish-room RH and indoor WBGT spikes when
//!   coupled to [`crate::component::TwoZoneCompartmentComponent`].
//! - **Radiant vs. convective load separation**: appliance radiant heat `Q_r` is
//!   NEVER captured by hood exhaust airflow and always exits on `room_radiant_out`
//!   into the kitchen HVAC/RTU cooling load, quantifying real gas-vs-induction
//!   exhaust CFM and sensible cooling savings.
//!
//! # Authority & No-Claim Boundaries
//! - All outputs carry [`HOOD_AUTHORITY_TAG`] (`"PreOperationalDesignScreen"`).
//! - See [`HOOD_NO_CERTIFICATION_NOTICE`]: this component NEVER certifies UL 710
//!   exhaust hood listing, UL 1046 grease-filter listing, NFPA 96 fire/grease-duct
//!   code compliance, UL 300 suppression, or OSHA/ASHRAE regulatory compliance.

#![warn(missing_docs)]

use core::fmt;
use core::num::NonZeroUsize;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_ports::StableId;
use fs_ports::component::{
    Class, Component, ContractViolation, EndOfStep, PortLayout, PortRole, PortSpec, Proposal,
    Receipt, STREAM_CARRIED, STREAM_ENTHALPY_RATE, STREAM_MASS_RATE, STREAM_PRESSURE,
    STREAM_SPECIFIC_ENTHALPY, kitchen_gas_v1,
};

use crate::component::{
    AirflowComponentError, KITCHEN_GAS_MAX_TEMP_K, KITCHEN_GAS_MIN_TEMP_K,
    KITCHEN_GAS_SPECIES_COUNT, KITCHEN_GAS_STREAM_WIDTH, SLOT_GAS_GREASE_VAPOR,
    kitchen_gas_cp_j_kg_k, kitchen_gas_density_kg_m3, kitchen_gas_enthalpy_j_kg,
    kitchen_gas_relative_humidity, kitchen_gas_temperature_k,
};
use crate::hood_plume::{
    BaffleFilterSpec, GreaseAerosolSpec, HeskestadPlumeInputs, HoodGeometry, HoodOperatingPoint,
    HoodPlumeError, HoodType, VirtualOriginMode, evaluate_baffle_grease_capture,
    evaluate_hood_capture,
};
use crate::wbgt::{
    WbgtError, WbgtGeometry, WbgtInputs, WbgtSolution, solve_indoor_wbgt_with_geometry,
};

/// Explicit engineering-screen authority tag for [`ExhaustHoodComponent`].
pub const HOOD_AUTHORITY_TAG: &str = "PreOperationalDesignScreen";

/// Explicit regulatory no-claim boundary notice for [`ExhaustHoodComponent`].
pub const HOOD_NO_CERTIFICATION_NOTICE: &str = "NoRegulatoryCertification: PreOperationalDesignScreen engineering model only; does NOT certify UL 710 exhaust hood listing, UL 1046 grease-filter listing, NFPA 96 fire/grease-duct code compliance, UL 300 suppression, or OSHA/ASHRAE regulatory sign-off.";

/// Minimum admitted barometric pressure [Pa] matching [`crate::hood_plume`].
const MIN_BAROMETRIC_PRESSURE_PA: f64 = 10_000.0;
/// Maximum admitted barometric pressure [Pa] matching [`crate::hood_plume`].
const MAX_BAROMETRIC_PRESSURE_PA: f64 = 500_000.0;
/// Minimum baffle filter evaluation temperature [K] matching [`crate::hood_plume`].
const MIN_BAFFLE_TEMP_K: f64 = 200.0;
/// Maximum baffle filter evaluation temperature [K] matching [`crate::hood_plume`].
const MAX_BAFFLE_TEMP_K: f64 = 1_200.0;

/// Pure `grease_vapor` wire-order mass-fraction vector for exact JANAF-298.15K
/// specific enthalpy evaluation via [`crate::component::kitchen_gas_enthalpy_j_kg`].
const PURE_GREASE_WIRE_FRACTIONS: [f64; KITCHEN_GAS_SPECIES_COUNT] =
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];

/// Port index constants for [`ExhaustHoodComponent`].
pub mod hood_ports {
    /// Rising appliance plume `kitchen_gas_v1` `EffortIn` stream port.
    pub const PLUME_IN: usize = 0;
    /// Dedicated makeup-air (MUA) `kitchen_gas_v1` `EffortIn` stream port.
    pub const MUA_IN: usize = 1;
    /// Captured post-baffle exhaust duct `kitchen_gas_v1` `EffortIn` stream port.
    pub const EXHAUST_OUT: usize = 2;
    /// Net kitchen room / upper-layer exchange `kitchen_gas_v1` `EffortIn` stream port
    /// (positive = room air drawn into hood; negative = spilled plume / excess MUA to room).
    pub const ROOM_SPILL_OUT: usize = 3;
    /// Appliance convective plume heat `Heat` `FlowIn` port (`+Q_c` [W] in; `T_plume_bulk` [K] out).
    pub const APPLIANCE_CONV_HEAT: usize = 4;
    /// Appliance direct radiant heat `Heat` `FlowIn` port (`+Q_r` [W] in; `T_room` [K] out).
    pub const APPLIANCE_RAD_HEAT: usize = 5;
    /// Kitchen room radiant thermal load `Heat` `EffortIn` port (`T_room_sink` [K] in; `-Q_r` [W] out).
    pub const ROOM_RADIANT_OUT: usize = 6;
    /// Operating inputs `[m_plume_kg_s, v_exhaust_m3_s, v_mua_m3_s, v_crossdraft_m_s, p_atm_pa]`
    /// (`SignalIn`, width 5).
    pub const OPERATING_INPUTS: usize = 7;
    /// Room work-zone radiant comfort context `[room_mrt_k, room_air_speed_m_s]`
    /// (`SignalIn`, width 2).
    pub const ROOM_WBGT_CONTEXT: usize = 8;
    /// Hood diagnostics `[eta_cap, v_req_m3_s, capture_ratio, q_cap_conv_w, q_spill_conv_w,
    /// q_room_total_w, mua_deficit_m3_s, kitchen_dp_pa, backdraft_warn_flag, baffle_eta_grease,
    /// m_grease_dep_kg_s, m_grease_duct_kg_s]` (`SignalOut`, width 12).
    pub const HOOD_DIAGNOSTICS: usize = 9;
    /// Coupled indoor WBGT probe `[wbgt_indoor_k, t_nw_k, t_g_k, t_wb_k, valid_flag]`
    /// (`SignalOut`, width 5).
    pub const WBGT_PROBE: usize = 10;
}

/// Width of [`hood_ports::OPERATING_INPUTS`].
pub const HOOD_OPERATING_INPUT_WIDTH: usize = 5;
/// Width of [`hood_ports::ROOM_WBGT_CONTEXT`].
pub const HOOD_WBGT_CONTEXT_WIDTH: usize = 2;
/// Width of [`hood_ports::HOOD_DIAGNOSTICS`].
pub const HOOD_DIAGNOSTICS_WIDTH: usize = 12;
/// Width of [`hood_ports::WBGT_PROBE`].
pub const HOOD_WBGT_PROBE_WIDTH: usize = 5;

/// ASHRAE 154 commercial-kitchen appliance duty classification presets.
///
/// These presets supply physical canopy geometry, appliance hydraulic diameter,
/// and Type I/II filter presence only; capture efficiency, required CFM, heat
/// split, and grease deposition are NEVER hardcoded and are always computed
/// emergently from [`crate::hood_plume`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HoodDutyClass {
    /// Type I light-duty canopy (combi oven, deck oven, pressurized steamer).
    LightDuty,
    /// Type I medium-duty canopy (flat-top griddle, deep fryer, commercial range).
    MediumDuty,
    /// Type I heavy-duty canopy (underfired gas charbroiler, wok station).
    HeavyDuty,
    /// Type II condensate/heat canopy (high-temp dish machine / 180 °F booster steam).
    TypeIICondensate,
}

/// Virtual-origin policy for the Heskestad buoyant plume inside [`ExhaustHoodComponent`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HoodVirtualOriginPolicy {
    /// Non-flaming heated cooking surface (`z_0 = -1.02 * D_h`).
    NonFlamingSurface,
    /// Flaming Heskestad correlation driven dynamically by `Q_total = Q_c + Q_r`.
    FlamingTotalHrr,
    /// Explicit caller-declared virtual-origin elevation `z_0` [m].
    ExplicitMeters(f64),
}

/// Type I baffle-filter geometry and incoming grease-aerosol droplet assumptions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HoodBaffleConfig {
    /// Physical stainless baffle filter parameters (`L_b`, `St_50`, `n`).
    pub filter_spec: BaffleFilterSpec,
    /// Total free baffle slot area `A_slot` [m²] (`> 0`) converting `V_exh` into `v_slot`.
    pub slot_area_m2: f64,
    /// Representative cooking-oil droplet diameter `d_p` [m] (`> 0`, e.g., `8e-6` m).
    pub droplet_diameter_m: f64,
    /// Liquid cooking-oil droplet density `rho_p` [kg/m³] (`> 0`, e.g., `915.0` kg/m³).
    pub droplet_density_kg_m3: f64,
}

impl HoodBaffleConfig {
    /// Standard stainless Type I baffle bank (`L_b = 20 mm`, `St_50 = 0.35`, `n = 2.0`,
    /// `A_slot = 0.18 m²`, `d_p = 8 um`, `rho_p = 915 kg/m³`).
    #[must_use]
    pub const fn standard_type_i() -> Self {
        Self {
            filter_spec: BaffleFilterSpec::new(0.020, 0.35, 2.0),
            slot_area_m2: 0.18,
            droplet_diameter_m: 8.0e-6,
            droplet_density_kg_m3: 915.0,
        }
    }
}

/// Static configuration for [`ExhaustHoodComponent`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExhaustHoodConfig {
    /// Physical canopy geometry (Type I or Type II, height, width, depth, overhang, side panels).
    pub hood_geometry: HoodGeometry,
    /// Effective hydraulic diameter of the cooking/steam appliance `D_h` [m] (`> 0`).
    pub appliance_hydraulic_diameter_m: f64,
    /// Virtual-origin policy for the Heskestad plume.
    pub virtual_origin_policy: HoodVirtualOriginPolicy,
    /// Optional effective building-envelope leakage area [m²] (`> 0`) for kitchen
    /// depressurization & backdraft screening under MUA deficit.
    pub envelope_leakage_area_m2: Option<f64>,
    /// Optional Type I baffle grease-filter configuration (`None` required for `HoodType::TypeII`).
    pub baffle_config: Option<HoodBaffleConfig>,
    /// ISO 7243 globe & natural wet-bulb sensor geometry for the coupled indoor WBGT probe.
    pub wbgt_geometry: WbgtGeometry,
}

impl ExhaustHoodConfig {
    /// Build a physically grounded commercial kitchen hood configuration for a
    /// canonical ASHRAE 154 duty class.
    #[must_use]
    pub const fn for_duty_class(duty: HoodDutyClass, side_panel_fraction: f64) -> Self {
        match duty {
            HoodDutyClass::LightDuty => Self {
                hood_geometry: HoodGeometry::standard_type_i(
                    1.10,
                    1.20,
                    1.00,
                    0.15,
                    side_panel_fraction,
                ),
                appliance_hydraulic_diameter_m: 0.70,
                virtual_origin_policy: HoodVirtualOriginPolicy::NonFlamingSurface,
                envelope_leakage_area_m2: Some(0.15),
                baffle_config: Some(HoodBaffleConfig::standard_type_i()),
                wbgt_geometry: WbgtGeometry {
                    globe_diameter_m: 0.150,
                    globe_emissivity: 0.95,
                    wick_diameter_m: 0.007,
                    wick_length_m: 0.0254,
                    wick_emissivity: 0.95,
                    gravity_m_s2: 9.80665,
                },
            },
            HoodDutyClass::MediumDuty => Self {
                hood_geometry: HoodGeometry::standard_type_i(
                    1.20,
                    1.50,
                    1.10,
                    0.15,
                    side_panel_fraction,
                ),
                appliance_hydraulic_diameter_m: 0.90,
                virtual_origin_policy: HoodVirtualOriginPolicy::NonFlamingSurface,
                envelope_leakage_area_m2: Some(0.15),
                baffle_config: Some(HoodBaffleConfig::standard_type_i()),
                wbgt_geometry: WbgtGeometry {
                    globe_diameter_m: 0.150,
                    globe_emissivity: 0.95,
                    wick_diameter_m: 0.007,
                    wick_length_m: 0.0254,
                    wick_emissivity: 0.95,
                    gravity_m_s2: 9.80665,
                },
            },
            HoodDutyClass::HeavyDuty => Self {
                hood_geometry: HoodGeometry::standard_type_i(
                    1.20,
                    1.50,
                    1.20,
                    0.15,
                    side_panel_fraction,
                ),
                appliance_hydraulic_diameter_m: 1.00,
                virtual_origin_policy: HoodVirtualOriginPolicy::NonFlamingSurface,
                envelope_leakage_area_m2: Some(0.15),
                baffle_config: Some(HoodBaffleConfig::standard_type_i()),
                wbgt_geometry: WbgtGeometry {
                    globe_diameter_m: 0.150,
                    globe_emissivity: 0.95,
                    wick_diameter_m: 0.007,
                    wick_length_m: 0.0254,
                    wick_emissivity: 0.95,
                    gravity_m_s2: 9.80665,
                },
            },
            HoodDutyClass::TypeIICondensate => Self {
                hood_geometry: HoodGeometry::standard_type_ii(
                    1.00,
                    1.30,
                    1.10,
                    0.15,
                    side_panel_fraction,
                ),
                appliance_hydraulic_diameter_m: 0.75,
                virtual_origin_policy: HoodVirtualOriginPolicy::NonFlamingSurface,
                envelope_leakage_area_m2: Some(0.15),
                baffle_config: None,
                wbgt_geometry: WbgtGeometry {
                    globe_diameter_m: 0.150,
                    globe_emissivity: 0.95,
                    wick_diameter_m: 0.007,
                    wick_length_m: 0.0254,
                    wick_emissivity: 0.95,
                    gravity_m_s2: 9.80665,
                },
            },
        }
    }

    /// Validate all static geometric, filter, and sensor parameters.
    #[allow(clippy::too_many_lines)]
    fn validate(&self) -> Result<(), ExhaustHoodError> {
        let g = self.hood_geometry;
        if !g.height_above_appliance_m.is_finite() || g.height_above_appliance_m <= 0.0 {
            return Err(ExhaustHoodError::InvalidConfig(
                "hood height_above_appliance_m must be finite and positive",
            ));
        }
        if !g.canopy_width_m.is_finite() || g.canopy_width_m <= 0.0 {
            return Err(ExhaustHoodError::InvalidConfig(
                "hood canopy_width_m must be finite and positive",
            ));
        }
        if !g.canopy_depth_m.is_finite() || g.canopy_depth_m <= 0.0 {
            return Err(ExhaustHoodError::InvalidConfig(
                "hood canopy_depth_m must be finite and positive",
            ));
        }
        if !g.overhang_m.is_finite() || g.overhang_m < 0.0 {
            return Err(ExhaustHoodError::InvalidConfig(
                "hood overhang_m must be finite and non-negative",
            ));
        }
        if !g.side_panel_fraction.is_finite() || !(0.0..=1.0).contains(&g.side_panel_fraction) {
            return Err(ExhaustHoodError::InvalidConfig(
                "hood side_panel_fraction must lie in [0, 1]",
            ));
        }
        if !g.capture_transition_sharpness.is_finite() || g.capture_transition_sharpness <= 0.0 {
            return Err(ExhaustHoodError::InvalidConfig(
                "hood capture_transition_sharpness must be finite and positive",
            ));
        }
        if !g.crossdraft_sensitivity.is_finite() || g.crossdraft_sensitivity < 0.0 {
            return Err(ExhaustHoodError::InvalidConfig(
                "hood crossdraft_sensitivity must be finite and non-negative",
            ));
        }
        if !self.appliance_hydraulic_diameter_m.is_finite()
            || self.appliance_hydraulic_diameter_m <= 0.0
        {
            return Err(ExhaustHoodError::InvalidConfig(
                "appliance_hydraulic_diameter_m must be finite and positive",
            ));
        }
        if let HoodVirtualOriginPolicy::ExplicitMeters(z0) = self.virtual_origin_policy
            && (!z0.is_finite() || z0 >= g.height_above_appliance_m)
        {
            return Err(ExhaustHoodError::InvalidConfig(
                "explicit virtual origin must be finite and strictly below hood height",
            ));
        }
        if let Some(area) = self.envelope_leakage_area_m2
            && (!area.is_finite() || area <= 0.0)
        {
            return Err(ExhaustHoodError::InvalidConfig(
                "envelope_leakage_area_m2 must be finite and positive",
            ));
        }
        if g.hood_type == HoodType::TypeII && self.baffle_config.is_some() {
            return Err(ExhaustHoodError::InvalidConfig(
                "Type II condensate hood cannot carry a Type I grease baffle filter",
            ));
        }
        if let Some(baffle) = self.baffle_config {
            if !baffle.filter_spec.characteristic_width_m.is_finite()
                || baffle.filter_spec.characteristic_width_m <= 0.0
            {
                return Err(ExhaustHoodError::InvalidConfig(
                    "baffle characteristic_width_m must be finite and positive",
                ));
            }
            if !baffle.filter_spec.critical_stokes_50.is_finite()
                || baffle.filter_spec.critical_stokes_50 <= 0.0
            {
                return Err(ExhaustHoodError::InvalidConfig(
                    "baffle critical_stokes_50 must be finite and positive",
                ));
            }
            if !baffle.filter_spec.impaction_steepness.is_finite()
                || baffle.filter_spec.impaction_steepness <= 0.0
            {
                return Err(ExhaustHoodError::InvalidConfig(
                    "baffle impaction_steepness must be finite and positive",
                ));
            }
            if !baffle.slot_area_m2.is_finite() || baffle.slot_area_m2 <= 0.0 {
                return Err(ExhaustHoodError::InvalidConfig(
                    "baffle slot_area_m2 must be finite and positive",
                ));
            }
            if !baffle.droplet_diameter_m.is_finite() || baffle.droplet_diameter_m <= 0.0 {
                return Err(ExhaustHoodError::InvalidConfig(
                    "grease droplet_diameter_m must be finite and positive",
                ));
            }
            if !baffle.droplet_density_kg_m3.is_finite() || baffle.droplet_density_kg_m3 <= 0.0 {
                return Err(ExhaustHoodError::InvalidConfig(
                    "grease droplet_density_kg_m3 must be finite and positive",
                ));
            }
        }
        Ok(())
    }
}

/// Persistent state of [`ExhaustHoodComponent`], tracking cumulative baffle-filter
/// grease mass & JANAF thermal inventory plus last-step diagnostic telemetry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExhaustHoodState {
    /// Elapsed simulation time [s].
    pub elapsed_s: f64,
    /// Cumulative grease-aerosol mass deposited on the Type I baffle filter [kg]
    /// (`0.0` for Type II condensate hoods).
    pub deposited_grease_kg: f64,
    /// Mass-weighted bulk temperature of the deposited baffle grease film [K].
    pub deposited_grease_temp_k: f64,
    /// Last-step capture-and-containment efficiency `eta_cap` in `[0, 1]`.
    pub last_capture_efficiency: f64,
    /// Last-step baffle grease-aerosol capture efficiency `eta_grease` in `[0, 1]`.
    pub last_baffle_efficiency: f64,
    /// Last-step total kitchen room thermal load `Q_spill + Q_rad` [W].
    pub last_room_heat_load_w: f64,
    /// Last-step coupled indoor WBGT temperature [K] (`0.0` if out of domain or uninitialized).
    pub last_wbgt_indoor_k: f64,
}

impl ExhaustHoodState {
    /// Construct a clean, grease-free initial hood state at `initial_temp_k`.
    ///
    /// # Errors
    /// Refuses temperatures outside `[200, 2000] K`.
    pub fn clean(initial_temp_k: f64) -> Result<Self, ExhaustHoodError> {
        if !initial_temp_k.is_finite()
            || !(KITCHEN_GAS_MIN_TEMP_K..=KITCHEN_GAS_MAX_TEMP_K).contains(&initial_temp_k)
        {
            return Err(ExhaustHoodError::InvalidState(
                "initial_temp_k must lie in [200, 2000] K",
            ));
        }
        Ok(Self {
            elapsed_s: 0.0,
            deposited_grease_kg: 0.0,
            deposited_grease_temp_k: initial_temp_k,
            last_capture_efficiency: 0.0,
            last_baffle_efficiency: 0.0,
            last_room_heat_load_w: 0.0,
            last_wbgt_indoor_k: 0.0,
        })
    }

    fn validate(&self) -> Result<(), ExhaustHoodError> {
        if !self.elapsed_s.is_finite() || self.elapsed_s < 0.0 {
            return Err(ExhaustHoodError::InvalidState(
                "elapsed_s must be finite and non-negative",
            ));
        }
        if !self.deposited_grease_kg.is_finite() || self.deposited_grease_kg < 0.0 {
            return Err(ExhaustHoodError::InvalidState(
                "deposited_grease_kg must be finite and non-negative",
            ));
        }
        if !self.deposited_grease_temp_k.is_finite()
            || !(KITCHEN_GAS_MIN_TEMP_K..=KITCHEN_GAS_MAX_TEMP_K)
                .contains(&self.deposited_grease_temp_k)
        {
            return Err(ExhaustHoodError::InvalidState(
                "deposited_grease_temp_k must lie in [200, 2000] K",
            ));
        }
        if !self.last_capture_efficiency.is_finite()
            || !(0.0..=1.0).contains(&self.last_capture_efficiency)
        {
            return Err(ExhaustHoodError::InvalidState(
                "last_capture_efficiency must lie in [0, 1]",
            ));
        }
        if !self.last_baffle_efficiency.is_finite()
            || !(0.0..=1.0).contains(&self.last_baffle_efficiency)
        {
            return Err(ExhaustHoodError::InvalidState(
                "last_baffle_efficiency must lie in [0, 1]",
            ));
        }
        if !self.last_room_heat_load_w.is_finite() || self.last_room_heat_load_w < 0.0 {
            return Err(ExhaustHoodError::InvalidState(
                "last_room_heat_load_w must be finite and non-negative",
            ));
        }
        if !self.last_wbgt_indoor_k.is_finite() || self.last_wbgt_indoor_k < 0.0 {
            return Err(ExhaustHoodError::InvalidState(
                "last_wbgt_indoor_k must be finite and non-negative",
            ));
        }
        Ok(())
    }
}

/// Typed refusal returned by [`ExhaustHoodComponent`].
#[derive(Debug, Clone, PartialEq)]
pub enum ExhaustHoodError {
    /// Execution cancelled via [`Cx::checkpoint`].
    Cancelled,
    /// Invalid static hood configuration.
    InvalidConfig(&'static str),
    /// Invalid dynamic port input or step length.
    InvalidInput(&'static str),
    /// Invalid component state.
    InvalidState(&'static str),
    /// `fs-ports` contract or port-layout violation.
    Contract(ContractViolation),
    /// Refusal from [`crate::hood_plume`] physics kernel.
    HoodPlume(HoodPlumeError),
    /// Refusal from [`crate::wbgt`] indoor WBGT solver.
    Wbgt(WbgtError),
    /// Refusal from shared `kitchen_gas_v1` caloric helpers.
    AirflowComponent(AirflowComponentError),
}

impl fmt::Display for ExhaustHoodError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => write!(f, "exhaust hood component cancelled"),
            Self::InvalidConfig(msg) => write!(f, "exhaust hood invalid config: {msg}"),
            Self::InvalidInput(msg) => write!(f, "exhaust hood invalid input: {msg}"),
            Self::InvalidState(msg) => write!(f, "exhaust hood invalid state: {msg}"),
            Self::Contract(err) => write!(f, "exhaust hood port contract violation: {err}"),
            Self::HoodPlume(err) => write!(f, "exhaust hood plume kernel error: {err}"),
            Self::Wbgt(err) => write!(f, "exhaust hood wbgt error: {err}"),
            Self::AirflowComponent(err) => write!(f, "exhaust hood gas helper error: {err}"),
        }
    }
}

impl std::error::Error for ExhaustHoodError {}

impl From<ContractViolation> for ExhaustHoodError {
    fn from(value: ContractViolation) -> Self {
        Self::Contract(value)
    }
}

impl From<HoodPlumeError> for ExhaustHoodError {
    fn from(value: HoodPlumeError) -> Self {
        Self::HoodPlume(value)
    }
}

impl From<WbgtError> for ExhaustHoodError {
    fn from(value: WbgtError) -> Self {
        Self::Wbgt(value)
    }
}

impl From<AirflowComponentError> for ExhaustHoodError {
    fn from(value: AirflowComponentError) -> Self {
        match value {
            AirflowComponentError::Cancelled => Self::Cancelled,
            other => Self::AirflowComponent(other),
        }
    }
}

/// Reusable `fs-ports::Component` owner for commercial kitchen Type I / Type II
/// exhaust hoods.
#[derive(Clone, Debug)]
pub struct ExhaustHoodComponent {
    config: ExhaustHoodConfig,
    ports: Vec<PortSpec>,
    layout: PortLayout,
}

impl ExhaustHoodComponent {
    /// Construct and validate a commercial kitchen exhaust hood component.
    ///
    /// # Errors
    /// Refuses invalid geometry, Type II hoods carrying a Type I baffle filter,
    /// invalid droplet/slot parameters, or malformed port specifications.
    pub fn new(config: ExhaustHoodConfig) -> Result<Self, ExhaustHoodError> {
        config.validate()?;
        let gas_basis = kitchen_gas_v1()?;
        let non_zero = |w: usize| {
            NonZeroUsize::new(w).ok_or(ExhaustHoodError::InvalidConfig("signal width must be > 0"))
        };
        let ports = vec![
            PortSpec::identified_stream(
                stable_id("plume_in")?,
                PortRole::EffortIn,
                gas_basis.clone(),
            )?,
            PortSpec::identified_stream(
                stable_id("mua_in")?,
                PortRole::EffortIn,
                gas_basis.clone(),
            )?,
            PortSpec::identified_stream(
                stable_id("exhaust_out")?,
                PortRole::EffortIn,
                gas_basis.clone(),
            )?,
            PortSpec::identified_stream(
                stable_id("room_spill_out")?,
                PortRole::EffortIn,
                gas_basis,
            )?,
            PortSpec::heat(stable_id("appliance_conv_heat")?, PortRole::FlowIn)?,
            PortSpec::heat(stable_id("appliance_rad_heat")?, PortRole::FlowIn)?,
            PortSpec::heat(stable_id("room_radiant_out")?, PortRole::EffortIn)?,
            PortSpec::signal_in(
                stable_id("operating_inputs")?,
                non_zero(HOOD_OPERATING_INPUT_WIDTH)?,
            ),
            PortSpec::signal_in(
                stable_id("room_wbgt_context")?,
                non_zero(HOOD_WBGT_CONTEXT_WIDTH)?,
            ),
            PortSpec::signal_out(
                stable_id("hood_diagnostics")?,
                non_zero(HOOD_DIAGNOSTICS_WIDTH)?,
            ),
            PortSpec::signal_out(stable_id("wbgt_probe")?, non_zero(HOOD_WBGT_PROBE_WIDTH)?),
        ];
        let layout = PortLayout::new(&ports)?;
        Ok(Self {
            config,
            ports,
            layout,
        })
    }

    /// Access the validated static hood configuration.
    #[must_use]
    pub const fn config(&self) -> &ExhaustHoodConfig {
        &self.config
    }

    /// Access the computed port wire layout.
    #[must_use]
    pub const fn layout(&self) -> &PortLayout {
        &self.layout
    }
}

/// Exact JANAF-298.15K specific enthalpy [J/kg] of `grease_vapor` at `temperature_k`.
fn grease_specific_enthalpy_janaf(temperature_k: f64) -> Result<f64, ExhaustHoodError> {
    Ok(kitchen_gas_enthalpy_j_kg(
        temperature_k,
        &PURE_GREASE_WIRE_FRACTIONS,
    )?)
}

fn stable_id(name: &'static str) -> Result<StableId, ExhaustHoodError> {
    StableId::new(name).map_err(|_| ExhaustHoodError::InvalidConfig("invalid port StableId"))
}

struct ParsedGasEffort {
    specific_enthalpy_j_kg: f64,
    mass_fractions: [f64; KITCHEN_GAS_SPECIES_COUNT],
    temperature_k: f64,
}

fn parse_gas_effort(slice: &[f64]) -> Result<ParsedGasEffort, ExhaustHoodError> {
    if slice.len() != KITCHEN_GAS_STREAM_WIDTH {
        return Err(ExhaustHoodError::InvalidInput(
            "kitchen_gas_v1 stream effort length mismatch",
        ));
    }
    let pressure_pa = slice[STREAM_PRESSURE];
    if !pressure_pa.is_finite() || pressure_pa <= 0.0 {
        return Err(ExhaustHoodError::InvalidInput(
            "stream pressure_pa must be finite and positive",
        ));
    }
    let specific_enthalpy_j_kg = slice[STREAM_SPECIFIC_ENTHALPY];
    if !specific_enthalpy_j_kg.is_finite() {
        return Err(ExhaustHoodError::InvalidInput(
            "stream specific_enthalpy must be finite",
        ));
    }
    let mut mass_fractions = [0.0_f64; KITCHEN_GAS_SPECIES_COUNT];
    let mut sum = 0.0_f64;
    for (dst, &val) in mass_fractions
        .iter_mut()
        .zip(slice[STREAM_CARRIED..].iter())
    {
        if !val.is_finite() || val < 0.0 {
            return Err(ExhaustHoodError::InvalidInput(
                "negative or non-finite species mass fraction on hood stream port",
            ));
        }
        *dst = val;
        sum += val;
    }
    if (sum - 1.0).abs() > 1.0e-6 {
        return Err(ExhaustHoodError::InvalidInput(
            "species mass fractions on hood stream port must sum to 1.0",
        ));
    }
    let temperature_k = kitchen_gas_temperature_k(specific_enthalpy_j_kg, &mass_fractions)?;
    Ok(ParsedGasEffort {
        specific_enthalpy_j_kg,
        mass_fractions,
        temperature_k,
    })
}

fn write_stream_flow(
    dst: &mut [f64],
    mass_rate_kg_s: f64,
    enthalpy_rate_w: f64,
    species_rates_kg_s: &[f64; KITCHEN_GAS_SPECIES_COUNT],
) {
    dst[STREAM_MASS_RATE] = mass_rate_kg_s;
    dst[STREAM_ENTHALPY_RATE] = enthalpy_rate_w;
    dst[STREAM_CARRIED..].copy_from_slice(species_rates_kg_s);
}

impl Component for ExhaustHoodComponent {
    type State = ExhaustHoodState;
    type Error = ExhaustHoodError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-airflow::ExhaustHood",
        state_family: "exhaust-hood-plume-v1",
        schema_grammar: "elapsed_s:f64;deposited_grease_kg:f64;deposited_grease_temp_k:f64;last_capture_efficiency:f64;last_baffle_efficiency:f64;last_room_heat_load_w:f64;last_wbgt_indoor_k:f64",
        codec_grammar: "7xu64-ieee754-le-words",
        codec_version: 1,
    });

    fn encode_state(&self, state: &Self::State, words: &mut Vec<u64>) -> bool {
        if state.validate().is_err() {
            return false;
        }
        words.extend([
            state.elapsed_s.to_bits(),
            state.deposited_grease_kg.to_bits(),
            state.deposited_grease_temp_k.to_bits(),
            state.last_capture_efficiency.to_bits(),
            state.last_baffle_efficiency.to_bits(),
            state.last_room_heat_load_w.to_bits(),
            state.last_wbgt_indoor_k.to_bits(),
        ]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Self::State> {
        if words.len() != 7 {
            return None;
        }
        let state = ExhaustHoodState {
            elapsed_s: f64::from_bits(words[0]),
            deposited_grease_kg: f64::from_bits(words[1]),
            deposited_grease_temp_k: f64::from_bits(words[2]),
            last_capture_efficiency: f64::from_bits(words[3]),
            last_baffle_efficiency: f64::from_bits(words[4]),
            last_room_heat_load_w: f64::from_bits(words[5]),
            last_wbgt_indoor_k: f64::from_bits(words[6]),
        };
        state.validate().ok()?;
        Some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        let g = self.config.hood_geometry;
        let hood_type_word = match g.hood_type {
            HoodType::TypeI => 1_u64,
            HoodType::TypeII => 2_u64,
        };
        let (vo_tag, vo_val) = match self.config.virtual_origin_policy {
            HoodVirtualOriginPolicy::NonFlamingSurface => (0_u64, 0.0_f64.to_bits()),
            HoodVirtualOriginPolicy::FlamingTotalHrr => (1_u64, 0.0_f64.to_bits()),
            HoodVirtualOriginPolicy::ExplicitMeters(z0) => (2_u64, z0.to_bits()),
        };
        words.extend([
            hood_type_word,
            g.height_above_appliance_m.to_bits(),
            g.canopy_width_m.to_bits(),
            g.canopy_depth_m.to_bits(),
            g.overhang_m.to_bits(),
            g.side_panel_fraction.to_bits(),
            g.capture_transition_sharpness.to_bits(),
            g.crossdraft_sensitivity.to_bits(),
            self.config.appliance_hydraulic_diameter_m.to_bits(),
            vo_tag,
            vo_val,
            self.config
                .envelope_leakage_area_m2
                .map_or(0_u64, f64::to_bits),
            self.config.wbgt_geometry.globe_diameter_m.to_bits(),
            self.config.wbgt_geometry.globe_emissivity.to_bits(),
            self.config.wbgt_geometry.wick_diameter_m.to_bits(),
            self.config.wbgt_geometry.wick_length_m.to_bits(),
            self.config.wbgt_geometry.wick_emissivity.to_bits(),
        ]);
        if let Some(baffle) = self.config.baffle_config {
            words.extend([
                1_u64,
                baffle.filter_spec.characteristic_width_m.to_bits(),
                baffle.filter_spec.critical_stokes_50.to_bits(),
                baffle.filter_spec.impaction_steepness.to_bits(),
                baffle.slot_area_m2.to_bits(),
                baffle.droplet_diameter_m.to_bits(),
                baffle.droplet_density_kg_m3.to_bits(),
            ]);
        } else {
            words.push(0_u64);
        }
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        state.validate()?;
        let h_grease = grease_specific_enthalpy_janaf(state.deposited_grease_temp_k)?;
        Ok(state.deposited_grease_kg * h_grease)
    }

    fn stored_mass_kg(&self, state: &Self::State) -> Result<Option<f64>, Self::Error> {
        state.validate()?;
        Ok(Some(state.deposited_grease_kg))
    }

    fn stored_carried_quantity(
        &self,
        state: &Self::State,
        carried: usize,
    ) -> Result<Option<f64>, Self::Error> {
        state.validate()?;
        if carried >= KITCHEN_GAS_SPECIES_COUNT {
            return Ok(None);
        }
        if carried == SLOT_GAS_GREASE_VAPOR {
            Ok(Some(state.deposited_grease_kg))
        } else {
            Ok(Some(0.0))
        }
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
        cx.checkpoint().map_err(|_| ExhaustHoodError::Cancelled)?;
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(ExhaustHoodError::InvalidInput(
                "dt_s must be finite and positive",
            ));
        }
        if inputs.len() != self.layout.input_len() {
            return Err(ExhaustHoodError::InvalidInput(
                "input vector length mismatch",
            ));
        }
        if outputs.len() != self.layout.output_len() {
            return Err(ExhaustHoodError::InvalidInput(
                "output vector length mismatch",
            ));
        }
        if !inputs.iter().all(|v| v.is_finite()) {
            return Err(ExhaustHoodError::InvalidInput(
                "non-finite value in exhaust hood inputs",
            ));
        }
        old.validate()?;

        // 1. Parse all four kitchen_gas_v1 stream effort ports.
        let plume = parse_gas_effort(&inputs[self.layout.input_range(hood_ports::PLUME_IN)])?;
        let mua = parse_gas_effort(&inputs[self.layout.input_range(hood_ports::MUA_IN)])?;
        let _exhaust_ref =
            parse_gas_effort(&inputs[self.layout.input_range(hood_ports::EXHAUST_OUT)])?;
        let room = parse_gas_effort(&inputs[self.layout.input_range(hood_ports::ROOM_SPILL_OUT)])?;

        // 2. Parse thermal & signal ports.
        let q_c = inputs[self.layout.input_range(hood_ports::APPLIANCE_CONV_HEAT)][0];
        let q_r = inputs[self.layout.input_range(hood_ports::APPLIANCE_RAD_HEAT)][0];
        let room_rad_temp_k = inputs[self.layout.input_range(hood_ports::ROOM_RADIANT_OUT)][0];
        if q_c < 0.0 {
            return Err(ExhaustHoodError::InvalidInput(
                "appliance convective heat rate Q_c must be non-negative",
            ));
        }
        if q_r < 0.0 {
            return Err(ExhaustHoodError::InvalidInput(
                "appliance radiant heat rate Q_r must be non-negative",
            ));
        }
        if room_rad_temp_k <= 0.0 {
            return Err(ExhaustHoodError::InvalidInput(
                "room_radiant_out temperature must be positive",
            ));
        }

        let op = &inputs[self.layout.input_range(hood_ports::OPERATING_INPUTS)];
        let m_plume_in = op[0];
        let v_exhaust_m3_s = op[1];
        let v_mua_m3_s = op[2];
        let v_crossdraft_m_s = op[3];
        let p_atm_pa = op[4];

        if m_plume_in < 0.0 || v_exhaust_m3_s < 0.0 || v_mua_m3_s < 0.0 || v_crossdraft_m_s < 0.0 {
            return Err(ExhaustHoodError::InvalidInput(
                "plume mass flow, exhaust flow, MUA flow, and cross-draft velocity must be non-negative",
            ));
        }
        if !(MIN_BAROMETRIC_PRESSURE_PA..=MAX_BAROMETRIC_PRESSURE_PA).contains(&p_atm_pa) {
            return Err(ExhaustHoodError::InvalidInput(
                "barometric_pressure_pa must lie in [10_000, 500_000] Pa",
            ));
        }

        let wbgt_ctx = &inputs[self.layout.input_range(hood_ports::ROOM_WBGT_CONTEXT)];
        let room_mrt_k = wbgt_ctx[0];
        let room_air_speed_m_s = wbgt_ctx[1];
        if room_mrt_k <= 0.0 || room_air_speed_m_s < 0.0 {
            return Err(ExhaustHoodError::InvalidInput(
                "room_mrt_k must be positive and room_air_speed_m_s non-negative",
            ));
        }

        // 3. Evaluate Heskestad buoyant plume & ASHRAE 154 capture-and-containment.
        let vo_mode = match self.config.virtual_origin_policy {
            HoodVirtualOriginPolicy::NonFlamingSurface => VirtualOriginMode::NonFlamingSurface,
            HoodVirtualOriginPolicy::FlamingTotalHrr => VirtualOriginMode::FlamingHeskestad {
                total_heat_rate_w: q_c + q_r,
            },
            HoodVirtualOriginPolicy::ExplicitMeters(z0) => VirtualOriginMode::ExplicitMeters(z0),
        };
        let mut plume_inputs = HeskestadPlumeInputs::cooking_surface(
            q_c,
            q_r,
            self.config.appliance_hydraulic_diameter_m,
            self.config.hood_geometry.height_above_appliance_m,
            room.temperature_k,
        )
        .with_barometric_pressure_pa(p_atm_pa)
        .with_virtual_origin_mode(vo_mode);
        plume_inputs.ambient_cp_j_kg_k = kitchen_gas_cp_j_kg_k(&room.mass_fractions);

        let operating_point = HoodOperatingPoint {
            exhaust_volume_flow_m3_s: v_exhaust_m3_s,
            mua_volume_flow_m3_s: v_mua_m3_s,
            crossdraft_velocity_m_s: v_crossdraft_m_s,
            envelope_leakage_area_m2: self.config.envelope_leakage_area_m2,
        };
        let capture =
            evaluate_hood_capture(plume_inputs, self.config.hood_geometry, operating_point)?;

        // 4. Compute exact mass-and-enthalpy split across plume, MUA, room, and exhaust.
        let rho_room =
            kitchen_gas_density_kg_m3(p_atm_pa, room.temperature_k, &room.mass_fractions)?;
        let rho_mua = kitchen_gas_density_kg_m3(p_atm_pa, mua.temperature_k, &mua.mass_fractions)?;
        let m_exh_target = v_exhaust_m3_s * rho_room;
        let m_mua_in = v_mua_m3_s * rho_mua;

        let raw_cap_plume = capture.capture_efficiency * m_plume_in;
        let (m_plume_cap, eta_cap_eff) = if m_plume_in > 0.0 && raw_cap_plume > m_exh_target {
            (m_exh_target, (m_exh_target / m_plume_in).clamp(0.0, 1.0))
        } else {
            (raw_cap_plume, capture.capture_efficiency)
        };
        let m_plume_spill = m_plume_in - m_plume_cap;
        let q_c_cap = eta_cap_eff * q_c;
        let q_c_spill = q_c - q_c_cap;

        let m_rem_exh = (m_exh_target - m_plume_cap).max(0.0);
        let m_mua_to_exh = m_mua_in.min(m_rem_exh);
        let m_mua_to_room = m_mua_in - m_mua_to_exh;
        let m_room_drawn = m_rem_exh - m_mua_to_exh;

        let m_exh_pre = m_plume_cap + m_mua_to_exh + m_room_drawn;
        let mut m_exh_pre_sp = [0.0_f64; KITCHEN_GAS_SPECIES_COUNT];
        let mut m_plume_in_sp = [0.0_f64; KITCHEN_GAS_SPECIES_COUNT];
        let mut m_mua_in_sp = [0.0_f64; KITCHEN_GAS_SPECIES_COUNT];
        let mut m_room_port_sp = [0.0_f64; KITCHEN_GAS_SPECIES_COUNT];
        for i in 0..KITCHEN_GAS_SPECIES_COUNT {
            m_plume_in_sp[i] = m_plume_in * plume.mass_fractions[i];
            m_mua_in_sp[i] = m_mua_in * mua.mass_fractions[i];
            m_exh_pre_sp[i] = m_plume_cap * plume.mass_fractions[i]
                + m_mua_to_exh * mua.mass_fractions[i]
                + m_room_drawn * room.mass_fractions[i];
            m_room_port_sp[i] = m_room_drawn * room.mass_fractions[i]
                - m_plume_spill * plume.mass_fractions[i]
                - m_mua_to_room * mua.mass_fractions[i];
        }

        let h_plume_in_w = m_plume_in * plume.specific_enthalpy_j_kg;
        let h_mua_in_w = m_mua_in * mua.specific_enthalpy_j_kg;
        let h_exh_pre_w = m_plume_cap * plume.specific_enthalpy_j_kg
            + m_mua_to_exh * mua.specific_enthalpy_j_kg
            + m_room_drawn * room.specific_enthalpy_j_kg
            + q_c_cap;
        let m_room_port = m_room_drawn - m_plume_spill - m_mua_to_room;
        let h_room_port_w = m_room_drawn * room.specific_enthalpy_j_kg
            - m_plume_spill * plume.specific_enthalpy_j_kg
            - m_mua_to_room * mua.specific_enthalpy_j_kg
            - q_c_spill;

        // 5. Evaluate exhaust filter-face temperature & Type I Stokes baffle grease deposition.
        let t_filter_k = if m_exh_pre > 0.0 {
            let mut y_exh_pre = [0.0_f64; KITCHEN_GAS_SPECIES_COUNT];
            for (dst, &m_sp) in y_exh_pre.iter_mut().zip(m_exh_pre_sp.iter()) {
                *dst = (m_sp / m_exh_pre).max(0.0);
            }
            let h_spec = h_exh_pre_w / m_exh_pre;
            kitchen_gas_temperature_k(h_spec, &y_exh_pre).unwrap_or_else(|_| {
                let cp_mix = kitchen_gas_cp_j_kg_k(&y_exh_pre).max(500.0);
                let h_room_ref = kitchen_gas_enthalpy_j_kg(room.temperature_k, &y_exh_pre)
                    .unwrap_or(room.specific_enthalpy_j_kg);
                (room.temperature_k + (h_spec - h_room_ref) / cp_mix)
                    .clamp(KITCHEN_GAS_MIN_TEMP_K, KITCHEN_GAS_MAX_TEMP_K)
            })
        } else {
            room.temperature_k
        };

        let m_grease_to_baffle = m_exh_pre_sp[SLOT_GAS_GREASE_VAPOR].max(0.0);
        let (baffle_eta_grease, m_grease_dep, m_grease_duct) = if let Some(baffle) =
            self.config.baffle_config
            && v_exhaust_m3_s > 0.0
        {
            let v_slot = v_exhaust_m3_s / baffle.slot_area_m2;
            let t_baffle_eval = t_filter_k.clamp(MIN_BAFFLE_TEMP_K, MAX_BAFFLE_TEMP_K);
            let aerosol = GreaseAerosolSpec::new(
                baffle.droplet_diameter_m,
                baffle.droplet_density_kg_m3,
                v_slot,
                t_baffle_eval,
                m_grease_to_baffle,
            )
            .with_barometric_pressure_pa(p_atm_pa);
            let baffle_sol = evaluate_baffle_grease_capture(baffle.filter_spec, aerosol)?;
            (
                baffle_sol.capture_efficiency,
                baffle_sol.deposited_grease_kg_s,
                baffle_sol.duct_penetrating_grease_kg_s,
            )
        } else {
            (0.0, 0.0, m_grease_to_baffle)
        };

        let h_grease_filter = grease_specific_enthalpy_janaf(t_filter_k)?;
        let m_exh_out = m_exh_pre - m_grease_dep;
        let mut m_exh_out_sp = m_exh_pre_sp;
        m_exh_out_sp[SLOT_GAS_GREASE_VAPOR] = m_grease_duct;
        let h_exh_out_w = h_exh_pre_w - m_grease_dep * h_grease_filter;

        // 6. Update cumulative baffle grease-film mass & thermal inventory via exact
        // nonlinear enthalpy inversion so `e_new - e_old == dm_grease * h_grease_filter`
        // holds to machine precision even across steps with varying filter temperatures.
        let dm_grease = dt_s * m_grease_dep;
        let m_old = old.deposited_grease_kg;
        let m_new = m_old + dm_grease;
        let e_old = m_old * grease_specific_enthalpy_janaf(old.deposited_grease_temp_k)?;
        let e_target = e_old + dm_grease * h_grease_filter;
        let t_grease_new = if m_new > 0.0 {
            kitchen_gas_temperature_k(e_target / m_new, &PURE_GREASE_WIRE_FRACTIONS)?
        } else {
            t_filter_k
        };
        let e_new = m_new * grease_specific_enthalpy_janaf(t_grease_new)?;

        // 7. Evaluate coupled indoor WBGT probe for kitchen work zone.
        let rh_room =
            kitchen_gas_relative_humidity(p_atm_pa, room.temperature_k, &room.mass_fractions)?;
        let wbgt_inputs =
            WbgtInputs::new(room.temperature_k, rh_room, room_mrt_k, room_air_speed_m_s)
                .with_barometric_pressure_pa(p_atm_pa);
        let wbgt_out = match solve_indoor_wbgt_with_geometry(wbgt_inputs, self.config.wbgt_geometry)
        {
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
            Err(err) => return Err(ExhaustHoodError::Wbgt(err)),
        };

        // 8. Populate all 11 output ports with exact sign conventions.
        write_stream_flow(
            &mut outputs[self.layout.output_range(hood_ports::PLUME_IN)],
            m_plume_in,
            h_plume_in_w,
            &m_plume_in_sp,
        );
        write_stream_flow(
            &mut outputs[self.layout.output_range(hood_ports::MUA_IN)],
            m_mua_in,
            h_mua_in_w,
            &m_mua_in_sp,
        );
        let mut neg_exh_out_sp = [0.0_f64; KITCHEN_GAS_SPECIES_COUNT];
        for (dst, &src) in neg_exh_out_sp.iter_mut().zip(m_exh_out_sp.iter()) {
            *dst = -src;
        }
        write_stream_flow(
            &mut outputs[self.layout.output_range(hood_ports::EXHAUST_OUT)],
            -m_exh_out,
            -h_exh_out_w,
            &neg_exh_out_sp,
        );
        write_stream_flow(
            &mut outputs[self.layout.output_range(hood_ports::ROOM_SPILL_OUT)],
            m_room_port,
            h_room_port_w,
            &m_room_port_sp,
        );

        let t_plume_bulk_k =
            (room.temperature_k + capture.plume.bulk_temperature_rise_k).max(plume.temperature_k);
        outputs[self.layout.output_range(hood_ports::APPLIANCE_CONV_HEAT)][0] = t_plume_bulk_k;
        outputs[self.layout.output_range(hood_ports::APPLIANCE_RAD_HEAT)][0] = room.temperature_k;
        outputs[self.layout.output_range(hood_ports::ROOM_RADIANT_OUT)][0] = -q_r;

        let q_room_total_w = q_c_spill + q_r;
        let dp_kitchen_pa = capture.kitchen_pressure_deficit_pa.unwrap_or(0.0);
        let backdraft_flag = if capture.negative_pressure_backdraft_warning {
            1.0
        } else {
            0.0
        };
        outputs[self.layout.output_range(hood_ports::HOOD_DIAGNOSTICS)].copy_from_slice(&[
            eta_cap_eff,
            capture.required_exhaust_volume_flow_m3_s,
            capture.capture_ratio,
            q_c_cap,
            q_c_spill,
            q_room_total_w,
            capture.mua_deficit_m3_s,
            dp_kitchen_pa,
            backdraft_flag,
            baffle_eta_grease,
            m_grease_dep,
            m_grease_duct,
        ]);
        outputs[self.layout.output_range(hood_ports::WBGT_PROBE)].copy_from_slice(&wbgt_out);

        *new = ExhaustHoodState {
            elapsed_s: old.elapsed_s + dt_s,
            deposited_grease_kg: m_new,
            deposited_grease_temp_k: t_grease_new,
            last_capture_efficiency: eta_cap_eff,
            last_baffle_efficiency: baffle_eta_grease,
            last_room_heat_load_w: q_room_total_w,
            last_wbgt_indoor_k: wbgt_out[0],
        };

        let stored_change_j = e_new - e_old;
        let port_energy_in_j =
            dt_s * (h_plume_in_w + h_mua_in_w + h_room_port_w - h_exh_out_w + q_c + q_r - q_r);
        let residual_j = (stored_change_j - port_energy_in_j).abs();
        let port_energy_scale_j = dt_s
            * (h_plume_in_w.abs()
                + h_mua_in_w.abs()
                + h_room_port_w.abs()
                + h_exh_out_w.abs()
                + q_c
                + q_r);
        let scale_j = e_old
            .abs()
            .max(e_new.abs())
            .max(port_energy_in_j.abs())
            .max(port_energy_scale_j)
            .max(1.0);
        let tol_j = 1.0e-11 * scale_j;

        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: 0.0,
            energy_tolerance_j: tol_j,
            residual: residual_j,
            tolerance: tol_j,
        }))
    }
}
