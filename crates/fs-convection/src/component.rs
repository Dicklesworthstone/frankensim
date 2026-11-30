//! Coupled convection and sub-boiling Stefan binary-film evaporation
//! [`Component`] adapter (`[S]`, KM4.1).
//!
//! Wraps any validity-gated [`CorrelationId`] in `fs-convection` coupled via
//! the Chilton–Colburn heat–mass analogy `Sh / Nu = (Sc / Pr)^(1/3)` to
//! [`fs_thermal::evaporation::surface_flux`]'s Stefan binary-film transfer on
//! the shared `janaf-298.15K-formation` enthalpy datum (`kitchen_liquid_v1` and
//! `kitchen_gas_v1`).
//!
//! # Key invariants
//! - **Single-counted latent heat:** Liquid enters the zero-thickness phase
//!   interface at `h_l(T_s)` and vapor leaves at `h_v(T_s) = h_l(T_s) + h_fg(T_s)`
//!   on the shared `janaf-298.15K-formation` datum. `surface_heat` receives
//!   `Q_conv + m_dot * h_fg(T_s)` and `gas_heat` receives `-Q_conv`, closing
//!   first-law energy, total mass, and `H2O` species mass identically without
//!   double-counting latent heat.
//! - **Explicit ambient pressure `P_atm(z)` & single-source boiling refusal:**
//!   Total ambient pressure is read from `gas_stream[STREAM_PRESSURE]` (never
//!   hardcoded to `101325 Pa`). Whenever pure water saturation pressure meets
//!   or exceeds ambient pressure (`p_sat(T_s) >= P_atm`), the interface refuses
//!   with [`ConvEvapError::BoilingThresholdExceeded`] to hand off cleanly to
//!   the dedicated boiling/condensation owner.

#![deny(unsafe_code)]
#![warn(missing_docs)]

use core::fmt;
use core::num::NonZeroUsize;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_math::det;
use fs_ports::StableId;
use fs_ports::component::{
    Class, Component, ContractViolation, PortRole, PortSpec, PortTangent, Proposal, Receipt,
    STREAM_CARRIED, STREAM_ENTHALPY_RATE, STREAM_MASS_RATE, STREAM_PRESSURE, kitchen_gas_v1,
    kitchen_liquid_v1,
};
use fs_qty::Length;
use fs_thermal::evaporation::{
    EvaporationError, EvaporationLaw, EvaporationProperties, GasFilm, MOLAR_GAS_CONSTANT,
    SurfaceFlux, surface_flux,
};

use crate::{CorrelationError, CorrelationId, CorrelationInputs, ThermalConductivity, evaluate};

/// IAPWS-95 molar mass of ordinary water `H2O` [kg/mol].
pub const H2O_MOLAR_MASS_KG_MOL: f64 = 0.018_015_268;
/// NIST-JANAF liquid water standard formation enthalpy at `298.15 K` [J/kg]
/// (`-285.830 kJ/mol / 0.018015268 kg/mol`), matching `fs-thermochem::caloric::proximate`.
pub const H2O_LIQUID_FORMATION_ENTHALPY_298K_J_KG: f64 = -285_830.0 / H2O_MOLAR_MASS_KG_MOL;
/// NIST-JANAF water vapor standard formation enthalpy at `298.15 K` [J/kg]
/// (`-241.826 kJ/mol / 0.018015268 kg/mol`).
pub const H2O_VAPOR_FORMATION_ENTHALPY_298K_J_KG: f64 = -241_826.0 / H2O_MOLAR_MASS_KG_MOL;
/// Reference JANAF temperature [K].
pub const JANAF_REFERENCE_TEMP_K: f64 = 298.15;
/// Representative liquid water constant-pressure specific heat [J/(kg K)].
pub const H2O_LIQUID_CP_J_KG_K: f64 = 4_184.0;
/// Representative water vapor constant-pressure specific heat [J/(kg K)].
pub const H2O_VAPOR_CP_J_KG_K: f64 = 1_865.0;

const H2O_TRIPLE_TEMP_K: f64 = 273.16;
const H2O_CRIT_TEMP_K: f64 = 647.096;
const H2O_CRIT_PRESSURE_PA: f64 = 22.064e6;
const H2O_LIQUID_DENSITY_KG_M3: f64 = 997.0;

/// Species molar masses [kg/mol] in exact `kitchen_gas_v1` wire order:
/// `[H2O, C2H5OH, CO2, O2, N2, CH4, C3H8, CO, grease_vapor]`.
const KITCHEN_GAS_MOLAR_MASSES_KG_MOL: [f64; 9] = [
    H2O_MOLAR_MASS_KG_MOL, // H2O
    0.046_068_44,          // C2H5OH
    0.044_009_5,           // CO2
    0.031_998_8,           // O2
    0.028_013_4,           // N2
    0.016_042_46,          // CH4
    0.044_095_62,          // C3H8
    0.028_010_1,           // CO
    0.282_461_4,           // grease_vapor (oleic acid C18H34O2 proxy)
];

const LIQUID_STREAM_WIDTH: usize = STREAM_CARRIED + 8;
const GAS_STREAM_WIDTH: usize = STREAM_CARRIED + 9;
const IDX_SURFACE_TEMP: usize = 0;
const IDX_GAS_TEMP: usize = 1;
const IDX_LIQUID_START: usize = 2;
const IDX_GAS_START: usize = IDX_LIQUID_START + LIQUID_STREAM_WIDTH;
const IDX_SURFACE_AW: usize = IDX_GAS_START + GAS_STREAM_WIDTH;

/// Typed refusal returned by [`ConvectionEvaporationInterface`].
#[derive(Debug, Clone, PartialEq)]
pub enum ConvEvapError {
    /// Underlying `fs-convection` Nusselt correlation failed validity or domain checks.
    Correlation(CorrelationError),
    /// Single-source-ownership boiling refusal: pure water saturation pressure
    /// met or exceeded ambient pressure `P_atm(z)`. Hand off to the dedicated
    /// boiling/condensation owner.
    BoilingThresholdExceeded {
        /// Surface temperature `T_s` [K].
        surface_temp_k: f64,
        /// Pure water saturation pressure `p_sat(T_s)` [Pa].
        saturation_pressure_pa: f64,
        /// Ambient total pressure `P_atm(z)` [Pa].
        ambient_pressure_pa: f64,
    },
    /// Underlying `fs-thermal::evaporation` Stefan binary-film refusal.
    Evaporation(EvaporationError),
    /// `fs-ports` stream basis or port specification failure.
    Contract(ContractViolation),
    /// Invalid configuration parameter, input slice length, or physical state.
    InvalidInput {
        /// Offending field name.
        field: &'static str,
        /// Human-readable diagnostic detail.
        detail: String,
    },
    /// Cooperative cancellation requested through `Cx`.
    Cancelled,
}

impl fmt::Display for ConvEvapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Correlation(err) => write!(f, "convection correlation error: {err}"),
            Self::BoilingThresholdExceeded {
                surface_temp_k,
                saturation_pressure_pa,
                ambient_pressure_pa,
            } => write!(
                f,
                "boiling threshold exceeded at T_s={surface_temp_k:.3} K: p_sat={saturation_pressure_pa:.2} Pa >= P_atm={ambient_pressure_pa:.2} Pa; hand off to BoilingCondensationInterface"
            ),
            Self::Evaporation(err) => write!(f, "Stefan evaporation error: {err}"),
            Self::Contract(err) => write!(f, "port contract violation: {err}"),
            Self::InvalidInput { field, detail } => {
                write!(
                    f,
                    "invalid convection-evaporation input `{field}`: {detail}"
                )
            }
            Self::Cancelled => write!(f, "convection-evaporation step cancelled"),
        }
    }
}

impl std::error::Error for ConvEvapError {}

impl From<CorrelationError> for ConvEvapError {
    fn from(value: CorrelationError) -> Self {
        Self::Correlation(value)
    }
}

impl From<ContractViolation> for ConvEvapError {
    fn from(value: ContractViolation) -> Self {
        Self::Contract(value)
    }
}

/// IAPWS-95 Wagner–Pruss (1999) water vapor saturation pressure `p_sat(T)` [Pa]
/// and exact analytical temperature derivative `dp_sat/dT` [Pa/K] over
/// `[273.16 K, 647.0 K]`.
///
/// # Errors
/// Refuses non-finite temperatures or values outside `[273.16 K, 647.0 K]`.
pub fn water_saturation_pressure_and_derivative(
    temperature_k: f64,
) -> Result<(f64, f64), ConvEvapError> {
    if !(temperature_k.is_finite() && temperature_k >= H2O_TRIPLE_TEMP_K && temperature_k <= 647.0)
    {
        return Err(ConvEvapError::InvalidInput {
            field: "surface_temp_k",
            detail: format!(
                "water saturation correlation valid over [{H2O_TRIPLE_TEMP_K}, 647.0] K, got {temperature_k}"
            ),
        });
    }
    const A1: f64 = -7.859_517_83;
    const A2: f64 = 1.844_082_59;
    const A3: f64 = -11.786_649_7;
    const A4: f64 = 22.680_741_1;
    const A5: f64 = -15.961_871_9;
    const A6: f64 = 1.801_225_02;

    let theta = temperature_k / H2O_CRIT_TEMP_K;
    let tau = 1.0 - theta;
    let s = det::sqrt(tau);
    let tau2 = tau * tau;
    let tau3 = tau2 * tau;
    let tau4 = tau2 * tau2;
    let tau6 = tau3 * tau3;

    let f = A1 * tau + A2 * tau * s + A3 * tau3 + A4 * tau3 * s + A5 * tau4 + A6 * tau4 * tau3 * s;
    let df_dtau = A1
        + 1.5 * A2 * s
        + 3.0 * A3 * tau2
        + 3.5 * A4 * tau2 * s
        + 4.0 * A5 * tau3
        + 7.5 * A6 * tau6 * s;

    let p_sat = H2O_CRIT_PRESSURE_PA * det::exp(f / theta);
    let dlnp_dt = -(f + theta * df_dtau) / (H2O_CRIT_TEMP_K * theta * theta);
    let dp_dt = p_sat * dlnp_dt;
    if !(p_sat.is_finite() && dp_dt.is_finite() && p_sat > 0.0 && dp_dt > 0.0) {
        return Err(ConvEvapError::InvalidInput {
            field: "surface_temp_k",
            detail: format!("non-finite saturation state at {temperature_k} K"),
        });
    }
    Ok((p_sat, dp_dt))
}

/// Pure water normal/altitude boiling temperature `T_sat(P_atm)` [K] solving
/// `p_sat(T) = ambient_pressure_pa` via safeguarded Newton iteration.
///
/// # Errors
/// Refuses pressures outside the sub-critical liquid-vapor range `[620 Pa, 20e6 Pa]`.
pub fn water_boiling_temperature_k(ambient_pressure_pa: f64) -> Result<f64, ConvEvapError> {
    if !(ambient_pressure_pa.is_finite()
        && ambient_pressure_pa >= 620.0
        && ambient_pressure_pa <= 20.0e6)
    {
        return Err(ConvEvapError::InvalidInput {
            field: "ambient_pressure_pa",
            detail: format!("must lie in [620, 2.0e7] Pa, got {ambient_pressure_pa}"),
        });
    }
    let mut lo = H2O_TRIPLE_TEMP_K;
    let mut hi = 647.0;
    let mut t = 373.15_f64.clamp(lo + 1.0, hi - 1.0);
    for _ in 0..48 {
        let (p, dp) = water_saturation_pressure_and_derivative(t)?;
        let res = p - ambient_pressure_pa;
        if res.abs() <= 1.0e-10 * ambient_pressure_pa {
            return Ok(t);
        }
        if res < 0.0 {
            lo = t;
        } else {
            hi = t;
        }
        let next = t - res / dp;
        t = if next > lo && next < hi {
            next
        } else {
            0.5 * (lo + hi)
        };
    }
    Ok(t)
}

/// Kirchhoff-consistent liquid water specific enthalpy `h_l(T)` on the shared
/// `janaf-298.15K-formation` datum [J/kg].
#[must_use]
pub fn water_liquid_enthalpy_janaf_j_kg(temperature_k: f64) -> f64 {
    H2O_LIQUID_FORMATION_ENTHALPY_298K_J_KG
        + H2O_LIQUID_CP_J_KG_K * (temperature_k - JANAF_REFERENCE_TEMP_K)
}

/// Kirchhoff-consistent water vapor specific enthalpy `h_v(T)` on the shared
/// `janaf-298.15K-formation` datum [J/kg].
#[must_use]
pub fn water_vapor_enthalpy_janaf_j_kg(temperature_k: f64) -> f64 {
    H2O_VAPOR_FORMATION_ENTHALPY_298K_J_KG
        + H2O_VAPOR_CP_J_KG_K * (temperature_k - JANAF_REFERENCE_TEMP_K)
}

/// Exact Kirchhoff-consistent enthalpy of vaporization `h_fg(T) = h_v(T) - h_l(T)` [J/kg].
#[must_use]
pub fn water_latent_heat_j_kg(temperature_k: f64) -> f64 {
    water_vapor_enthalpy_janaf_j_kg(temperature_k) - water_liquid_enthalpy_janaf_j_kg(temperature_k)
}

/// Fuller–Schettler–Giddings binary diffusivity `D_{AB}(T, P)` [m²/s] of water
/// vapor in air (`D_0 = 2.60e-5 m^2/s` at `298.15 K, 101325 Pa`, scaling as
/// `(T / 298.15)^1.75 * (101325 / P)`).
pub fn water_air_diffusivity_m2_s(
    film_temp_k: f64,
    ambient_pressure_pa: f64,
) -> Result<f64, ConvEvapError> {
    require_pos("film_temp_k", film_temp_k)?;
    require_pos("ambient_pressure_pa", ambient_pressure_pa)?;
    let d_ab = 2.60e-5
        * det::pow(film_temp_k / JANAF_REFERENCE_TEMP_K, 1.75)
        * (101_325.0 / ambient_pressure_pa);
    Ok(d_ab)
}

struct WaterActivityEvaporationLaw {
    surface_aw: f64,
}

impl EvaporationLaw for WaterActivityEvaporationLaw {
    fn temperature_range_k(&self) -> [f64; 2] {
        [H2O_TRIPLE_TEMP_K, 647.0]
    }

    fn properties(&self, temperature_k: f64) -> Result<EvaporationProperties, EvaporationError> {
        let (p_sat_pure, dp_sat_pure) = water_saturation_pressure_and_derivative(temperature_k)
            .map_err(|_| EvaporationError::TemperatureOutOfRange {
                temperature_k,
                minimum_k: H2O_TRIPLE_TEMP_K,
                maximum_k: 647.0,
            })?;
        Ok(EvaporationProperties {
            saturation_pressure_pa: self.surface_aw * p_sat_pure,
            saturation_pressure_derivative_pa_k: self.surface_aw * dp_sat_pure,
            latent_heat_j_kg: water_latent_heat_j_kg(temperature_k),
            liquid_density_kg_m3: H2O_LIQUID_DENSITY_KG_M3,
            molar_mass_kg_mol: H2O_MOLAR_MASS_KG_MOL,
        })
    }
}

/// Configuration for [`ConvectionEvaporationInterface`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConvectionEvaporationConfig {
    /// Validity-gated `fs-convection` Nusselt correlation.
    pub correlation: CorrelationId,
    /// Dimensionless flow regime inputs admitted by `correlation`.
    pub correlation_inputs: CorrelationInputs,
    /// Exposed wetted transfer surface area `A` [m²] (`> 0`).
    pub area_m2: f64,
    /// Characteristic length `L` matching `correlation` [m] (`> 0`).
    pub characteristic_length_m: f64,
    /// Carrier-gas thermal conductivity `k_g` [W/(m K)] (`> 0`).
    pub gas_conductivity_w_m_k: f64,
    /// Carrier-gas density `rho_g` [kg/m³] (`> 0`).
    pub gas_density_kg_m3: f64,
    /// Carrier-gas specific heat `c_{p,g}` [J/(kg K)] (`> 0`).
    pub gas_cp_j_kg_k: f64,
    /// Carrier-gas dynamic viscosity `mu_g` [Pa s] (`> 0`).
    pub gas_viscosity_pa_s: f64,
    /// Binary water-vapor / carrier-gas diffusivity `D_{AB}` [m²/s] (`> 0`).
    pub binary_diffusivity_m2_s: f64,
    /// Default surface water activity `a_w` in `[0, 1]` when `dynamic_surface_aw == false`.
    pub default_surface_aw: f64,
    /// When true, adds a width-1 `surface_aw` `SignalIn` port.
    pub dynamic_surface_aw: bool,
}

/// Direct diagnostic evaluation of one coupled convection + Stefan evaporation point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConvEvapPointReport {
    /// Admitted dimensionless Nusselt number `Nu`.
    pub nusselt: f64,
    /// Chilton–Colburn dimensionless Sherwood number `Sh = Nu * (Sc / Pr)^(1/3)`.
    pub sherwood: f64,
    /// Convective heat-transfer coefficient `h = Nu * k_g / L` [W/(m² K)].
    pub h_conv_w_m2_k: f64,
    /// Binary-film mass-transfer coefficient `h_m = Sh * D_{AB} / L` [m/s].
    pub h_mass_m_s: f64,
    /// Sensible convective heat rate `h A (T_s - T_g)` [W] (positive surface -> gas).
    pub sensible_heat_w: f64,
    /// Latent heat rate `m_dot * h_fg(T_s)` [W] (positive evaporating from surface).
    pub latent_heat_w: f64,
    /// Total mass transfer rate `A * j` [kg/s] (positive liquid -> gas).
    pub mass_rate_kg_s: f64,
    /// Stefan surface flux returned by [`fs_thermal::evaporation::surface_flux`].
    pub stefan_flux: SurfaceFlux,
    /// Total `surface_heat` rate into interface `Q_conv + Q_latent` [W].
    pub surface_heat_in_w: f64,
    /// Total `gas_heat` rate into interface `-Q_conv` [W].
    pub gas_heat_in_w: f64,
    /// Liquid stream enthalpy rate into interface `+m_dot * h_l(T_s)` [W].
    pub liquid_enthalpy_in_w: f64,
    /// Gas stream enthalpy rate into interface `-m_dot * h_v(T_s)` [W].
    pub gas_enthalpy_in_w: f64,
    /// Non-negative entropy generation rate across thermal & diffusive films [W/K].
    pub entropy_generation_rate_w_k: f64,
}

/// Coupled convection & Stefan binary-film evaporation [`Component`] (`[S]`, KM4.1).
///
/// Ports in declaration order:
/// - `surface_heat` (`Heat`, `EffortIn`): receives `T_s` [K], returns `Q_surf = Q_conv + m_dot * h_fg(T_s)` [W].
/// - `gas_heat` (`Heat`, `EffortIn`): receives `T_g` [K], returns `Q_gas = -Q_conv` [W].
/// - `liquid_stream` (`Stream`, `EffortIn`, `kitchen_liquid_v1`): receives liquid state, returns `[+m_dot, +m_dot * h_l(T_s), +m_dot (H2O), 0..]`.
/// - `gas_stream` (`Stream`, `EffortIn`, `kitchen_gas_v1`): receives `[P_atm, h_g, Y_0..Y_8]`, returns `[-m_dot, -m_dot * h_v(T_s), -m_dot (H2O), 0..]`.
/// - Optional `surface_aw` (`SignalIn`, width 1): dynamic surface water activity `a_w in [0, 1]`.
#[derive(Debug, Clone)]
pub struct ConvectionEvaporationInterface {
    config: ConvectionEvaporationConfig,
    nusselt: f64,
    sherwood: f64,
    prandtl_film: f64,
    schmidt_film: f64,
    h_conv_w_m2_k: f64,
    h_mass_m_s: f64,
    ports: Vec<PortSpec>,
}

impl ConvectionEvaporationInterface {
    /// Construct a validated convection–evaporation interface component, eagerly
    /// evaluating the selected `fs-convection` correlation inside its validity domain.
    ///
    /// # Errors
    /// Refuses out-of-domain correlation inputs, non-positive geometry or film
    /// properties, or `default_surface_aw` outside `[0, 1]`.
    pub fn new(config: ConvectionEvaporationConfig) -> Result<Self, ConvEvapError> {
        require_pos("area_m2", config.area_m2)?;
        require_pos("characteristic_length_m", config.characteristic_length_m)?;
        require_pos("gas_conductivity_w_m_k", config.gas_conductivity_w_m_k)?;
        require_pos("gas_density_kg_m3", config.gas_density_kg_m3)?;
        require_pos("gas_cp_j_kg_k", config.gas_cp_j_kg_k)?;
        require_pos("gas_viscosity_pa_s", config.gas_viscosity_pa_s)?;
        require_pos("binary_diffusivity_m2_s", config.binary_diffusivity_m2_s)?;
        require_unit_interval("default_surface_aw", config.default_surface_aw)?;

        let nu_eval = evaluate(config.correlation, config.correlation_inputs)?;
        let nusselt = nu_eval.evidence().value;
        let h_ev = nu_eval.heat_transfer_coefficient(
            ThermalConductivity::new(config.gas_conductivity_w_m_k),
            Length::new(config.characteristic_length_m),
        )?;
        let h_conv_w_m2_k = h_ev.value.value();

        let prandtl_film =
            config.gas_viscosity_pa_s * config.gas_cp_j_kg_k / config.gas_conductivity_w_m_k;
        let schmidt_film =
            config.gas_viscosity_pa_s / (config.gas_density_kg_m3 * config.binary_diffusivity_m2_s);
        let sherwood = nusselt * det::pow(schmidt_film / prandtl_film, 1.0 / 3.0);
        let h_mass_m_s = sherwood * config.binary_diffusivity_m2_s / config.characteristic_length_m;
        if !(sherwood.is_finite() && h_mass_m_s.is_finite() && h_mass_m_s > 0.0) {
            return Err(ConvEvapError::InvalidInput {
                field: "binary_diffusivity_m2_s",
                detail: "Chilton-Colburn mass-transfer coefficient is not finite and positive"
                    .to_string(),
            });
        }

        let mut ports = Vec::with_capacity(if config.dynamic_surface_aw { 5 } else { 4 });
        ports.push(PortSpec::heat(
            stable_id("surface_heat")?,
            PortRole::EffortIn,
        )?);
        ports.push(PortSpec::heat(stable_id("gas_heat")?, PortRole::EffortIn)?);
        ports.push(PortSpec::identified_stream(
            stable_id("liquid_stream")?,
            PortRole::EffortIn,
            kitchen_liquid_v1()?,
        )?);
        ports.push(PortSpec::identified_stream(
            stable_id("gas_stream")?,
            PortRole::EffortIn,
            kitchen_gas_v1()?,
        )?);
        if config.dynamic_surface_aw {
            ports.push(PortSpec::signal_in(
                stable_id("surface_aw")?,
                NonZeroUsize::MIN,
            ));
        }

        Ok(Self {
            config,
            nusselt,
            sherwood,
            prandtl_film,
            schmidt_film,
            h_conv_w_m2_k,
            h_mass_m_s,
            ports,
        })
    }

    /// Admitted Nusselt number `Nu`.
    #[must_use]
    pub const fn nusselt(&self) -> f64 {
        self.nusselt
    }

    /// Chilton–Colburn Sherwood number `Sh = Nu * (Sc / Pr)^(1/3)`.
    #[must_use]
    pub const fn sherwood(&self) -> f64 {
        self.sherwood
    }

    /// Film Prandtl number `mu c_p / k`.
    #[must_use]
    pub const fn prandtl_film(&self) -> f64 {
        self.prandtl_film
    }

    /// Film Schmidt number `mu / (rho D_AB)`.
    #[must_use]
    pub const fn schmidt_film(&self) -> f64 {
        self.schmidt_film
    }

    /// Convective heat-transfer coefficient `h` [W/(m² K)].
    #[must_use]
    pub const fn h_conv_w_m2_k(&self) -> f64 {
        self.h_conv_w_m2_k
    }

    /// Binary-film mass-transfer coefficient `h_m` [m/s].
    #[must_use]
    pub const fn h_mass_m_s(&self) -> f64 {
        self.h_mass_m_s
    }

    /// Direct point evaluation of convective + Stefan evaporative heat and mass
    /// transfer at explicit `(T_s, T_g, P_atm, p_{v,inf}, a_w)`.
    ///
    /// # Errors
    /// Returns [`ConvEvapError::BoilingThresholdExceeded`] whenever
    /// `p_sat(T_s) >= P_atm` (when `a_w > 0`), or [`ConvEvapError::Evaporation`]
    /// on underlying Stefan film refusals.
    pub fn evaluate_point(
        &self,
        surface_temp_k: f64,
        gas_temp_k: f64,
        ambient_pressure_pa: f64,
        vapor_partial_pressure_pa: f64,
        surface_aw: f64,
    ) -> Result<ConvEvapPointReport, ConvEvapError> {
        require_pos("surface_temp_k", surface_temp_k)?;
        require_pos("gas_temp_k", gas_temp_k)?;
        require_pos("ambient_pressure_pa", ambient_pressure_pa)?;
        require_nonneg("vapor_partial_pressure_pa", vapor_partial_pressure_pa)?;
        require_unit_interval("surface_aw", surface_aw)?;

        let (p_sat_pure, _) = water_saturation_pressure_and_derivative(surface_temp_k)?;
        if surface_aw > 0.0 && p_sat_pure >= ambient_pressure_pa {
            return Err(ConvEvapError::BoilingThresholdExceeded {
                surface_temp_k,
                saturation_pressure_pa: p_sat_pure,
                ambient_pressure_pa,
            });
        }

        let film = GasFilm {
            total_pressure_pa: ambient_pressure_pa,
            vapor_partial_pressure_pa,
            temperature_k: 0.5 * (surface_temp_k + gas_temp_k),
            mass_transfer_coefficient_m_s: self.h_mass_m_s,
        };
        let law = WaterActivityEvaporationLaw { surface_aw };
        let stefan = surface_flux(&law, surface_temp_k, film).map_err(|err| match err {
            EvaporationError::Boiling {
                saturation_pressure_pa,
                total_pressure_pa,
            } => ConvEvapError::BoilingThresholdExceeded {
                surface_temp_k,
                saturation_pressure_pa,
                ambient_pressure_pa: total_pressure_pa,
            },
            other => ConvEvapError::Evaporation(other),
        })?;

        let area = self.config.area_m2;
        let q_conv = self.h_conv_w_m2_k * area * (surface_temp_k - gas_temp_k);
        let m_dot = area * stefan.mass_flux_kg_m2_s;
        let h_l = water_liquid_enthalpy_janaf_j_kg(surface_temp_k);
        let h_v = water_vapor_enthalpy_janaf_j_kg(surface_temp_k);
        let h_fg = h_v - h_l;
        let q_latent = m_dot * h_fg;

        let s_gen_sensible = q_conv * (1.0 / gas_temp_k - 1.0 / surface_temp_k);
        let p_surf = surface_aw * p_sat_pure;
        let s_gen_mass = if p_surf > 0.0 && vapor_partial_pressure_pa > 0.0 {
            ((m_dot / H2O_MOLAR_MASS_KG_MOL)
                * MOLAR_GAS_CONSTANT
                * det::ln(p_surf / vapor_partial_pressure_pa))
            .max(0.0)
        } else {
            0.0
        };

        Ok(ConvEvapPointReport {
            nusselt: self.nusselt,
            sherwood: self.sherwood,
            h_conv_w_m2_k: self.h_conv_w_m2_k,
            h_mass_m_s: self.h_mass_m_s,
            sensible_heat_w: q_conv,
            latent_heat_w: q_latent,
            mass_rate_kg_s: m_dot,
            stefan_flux: stefan,
            surface_heat_in_w: q_conv + q_latent,
            gas_heat_in_w: -q_conv,
            liquid_enthalpy_in_w: m_dot * h_l,
            gas_enthalpy_in_w: -m_dot * h_v,
            entropy_generation_rate_w_k: (s_gen_sensible + s_gen_mass).max(0.0),
        })
    }

    fn expected_input_len(&self) -> usize {
        if self.config.dynamic_surface_aw {
            IDX_SURFACE_AW + 1
        } else {
            IDX_SURFACE_AW
        }
    }

    fn expected_output_len(&self) -> usize {
        IDX_SURFACE_AW
    }

    fn decode_inputs(&self, inputs: &[f64]) -> Result<DecodedInputs, ConvEvapError> {
        let expected_in = self.expected_input_len();
        if inputs.len() != expected_in {
            return Err(ConvEvapError::InvalidInput {
                field: "inputs",
                detail: format!("length {} != expected {expected_in}", inputs.len()),
            });
        }
        for &v in inputs {
            if !v.is_finite() {
                return Err(ConvEvapError::InvalidInput {
                    field: "inputs",
                    detail: format!("non-finite input value {v}"),
                });
            }
        }
        let surface_temp_k = inputs[IDX_SURFACE_TEMP];
        let gas_temp_k = inputs[IDX_GAS_TEMP];
        let ambient_pressure_pa = inputs[IDX_GAS_START + STREAM_PRESSURE];
        let gas_y = &inputs[IDX_GAS_START + STREAM_CARRIED..IDX_GAS_START + GAS_STREAM_WIDTH];
        let (x_h2o, n_tot) = gas_vapor_mole_fraction(gas_y)?;
        let vapor_partial_pressure_pa = x_h2o * ambient_pressure_pa;
        let surface_aw = if self.config.dynamic_surface_aw {
            inputs[IDX_SURFACE_AW]
        } else {
            self.config.default_surface_aw
        };
        Ok(DecodedInputs {
            surface_temp_k,
            gas_temp_k,
            ambient_pressure_pa,
            x_h2o,
            n_tot,
            vapor_partial_pressure_pa,
            surface_aw,
        })
    }

    /// Compute the gradient vector `d(m_dot) / d(inputs)` of length `expected_input_len()`.
    fn mass_rate_gradient(
        &self,
        dec: &DecodedInputs,
        report: &ConvEvapPointReport,
    ) -> Result<Vec<f64>, ConvEvapError> {
        let n_in = self.expected_input_len();
        let mut dm = vec![0.0_f64; n_in];
        let (p_sat_pure, dp_sat_pure) =
            water_saturation_pressure_and_derivative(dec.surface_temp_k)?;
        let p_s = dec.surface_aw * p_sat_pure;
        let t_f = 0.5 * (dec.surface_temp_k + dec.gas_temp_k);
        let p = dec.ambient_pressure_pa;
        let p_v = dec.vapor_partial_pressure_pa;
        let scale = self.config.area_m2
            * self.h_mass_m_s
            * (H2O_MOLAR_MASS_KG_MOL / MOLAR_GAS_CONSTANT)
            * (p / t_f);
        let carrier_surf = p - p_s;
        let carrier_far = p - p_v;

        dm[IDX_SURFACE_TEMP] = -report.mass_rate_kg_s / (2.0 * t_f)
            + scale * (dec.surface_aw * dp_sat_pure / carrier_surf);
        dm[IDX_GAS_TEMP] = -report.mass_rate_kg_s / (2.0 * t_f);
        dm[IDX_GAS_START + STREAM_PRESSURE] =
            report.mass_rate_kg_s / p - scale * (p_s / (p * carrier_surf));

        let dpv_dy0 = (p / (KITCHEN_GAS_MOLAR_MASSES_KG_MOL[0] * dec.n_tot)) * (1.0 - dec.x_h2o);
        dm[IDX_GAS_START + STREAM_CARRIED] = -(scale / carrier_far) * dpv_dy0;
        for (k, &m_k) in KITCHEN_GAS_MOLAR_MASSES_KG_MOL.iter().enumerate().skip(1) {
            let dpv_dyk = -(p * dec.x_h2o) / (m_k * dec.n_tot);
            dm[IDX_GAS_START + STREAM_CARRIED + k] = -(scale / carrier_far) * dpv_dyk;
        }
        if self.config.dynamic_surface_aw {
            dm[IDX_SURFACE_AW] = scale * (p_sat_pure / carrier_surf);
        }
        Ok(dm)
    }
}

struct DecodedInputs {
    surface_temp_k: f64,
    gas_temp_k: f64,
    ambient_pressure_pa: f64,
    x_h2o: f64,
    n_tot: f64,
    vapor_partial_pressure_pa: f64,
    surface_aw: f64,
}

impl Component for ConvectionEvaporationInterface {
    type State = ();
    type Error = ConvEvapError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-convection::ConvectionEvaporation",
        state_family: "convection-evaporation-v1",
        schema_grammar: "(): stateless Chilton-Colburn convection and Stefan binary-film evaporation interface",
        codec_grammar: "zero u64 words (memoryless heat-mass transport interface)",
        codec_version: 1,
    });

    fn encode_state(&self, (): &(), _words: &mut Vec<u64>) -> bool {
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<()> {
        words.is_empty().then_some(())
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(self.config.correlation as u64);
        for v in [
            self.config.area_m2,
            self.config.characteristic_length_m,
            self.config.gas_conductivity_w_m_k,
            self.config.gas_density_kg_m3,
            self.config.gas_cp_j_kg_k,
            self.config.gas_viscosity_pa_s,
            self.config.binary_diffusivity_m2_s,
            self.config.default_surface_aw,
            self.nusselt,
            self.sherwood,
        ] {
            words.push(canonical_f64_word(v));
        }
        words.push(u64::from(self.config.dynamic_surface_aw));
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

    fn stored_carried_quantity(
        &self,
        (): &(),
        _carried: usize,
    ) -> Result<Option<f64>, Self::Error> {
        Ok(Some(0.0))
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
        cx.checkpoint().map_err(|_| ConvEvapError::Cancelled)?;
        require_pos("dt_s", dt_s)?;
        let expected_out = self.expected_output_len();
        if outputs.len() != expected_out {
            return Err(ConvEvapError::InvalidInput {
                field: "outputs",
                detail: format!("length {} != expected {expected_out}", outputs.len()),
            });
        }
        let dec = self.decode_inputs(inputs)?;
        let rep = self.evaluate_point(
            dec.surface_temp_k,
            dec.gas_temp_k,
            dec.ambient_pressure_pa,
            dec.vapor_partial_pressure_pa,
            dec.surface_aw,
        )?;

        outputs.fill(0.0);
        outputs[IDX_SURFACE_TEMP] = rep.surface_heat_in_w;
        outputs[IDX_GAS_TEMP] = rep.gas_heat_in_w;

        outputs[IDX_LIQUID_START + STREAM_MASS_RATE] = rep.mass_rate_kg_s;
        outputs[IDX_LIQUID_START + STREAM_ENTHALPY_RATE] = rep.liquid_enthalpy_in_w;
        outputs[IDX_LIQUID_START + STREAM_CARRIED] = rep.mass_rate_kg_s;

        outputs[IDX_GAS_START + STREAM_MASS_RATE] = -rep.mass_rate_kg_s;
        outputs[IDX_GAS_START + STREAM_ENTHALPY_RATE] = rep.gas_enthalpy_in_w;
        outputs[IDX_GAS_START + STREAM_CARRIED] = -rep.mass_rate_kg_s;

        let power_scale = rep.surface_heat_in_w.abs()
            + rep.gas_heat_in_w.abs()
            + rep.liquid_enthalpy_in_w.abs()
            + rep.gas_enthalpy_in_w.abs();
        let energy_tolerance_j = 64.0 * f64::EPSILON * dt_s * power_scale.max(1.0);
        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: dt_s * rep.entropy_generation_rate_w_k,
            energy_tolerance_j,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl PortTangent for ConvectionEvaporationInterface {
    fn jvp(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        cx.checkpoint().map_err(|_| ConvEvapError::Cancelled)?;
        require_pos("dt_s", dt_s)?;
        if d_inputs.len() != self.expected_input_len()
            || d_outputs.len() != self.expected_output_len()
        {
            return Err(ConvEvapError::InvalidInput {
                field: "tangent_vectors",
                detail: "tangent input/output slice width mismatch".to_string(),
            });
        }
        let dec = self.decode_inputs(inputs)?;
        let rep = self.evaluate_point(
            dec.surface_temp_k,
            dec.gas_temp_k,
            dec.ambient_pressure_pa,
            dec.vapor_partial_pressure_pa,
            dec.surface_aw,
        )?;
        let dm_grad = self.mass_rate_gradient(&dec, &rep)?;
        let dm_dot: f64 = dm_grad.iter().zip(d_inputs).map(|(&g, &d)| g * d).sum();

        let dt_surf = d_inputs[IDX_SURFACE_TEMP];
        let dt_gas = d_inputs[IDX_GAS_TEMP];
        let ha = self.h_conv_w_m2_k * self.config.area_m2;
        let dq_conv = ha * (dt_surf - dt_gas);
        let h_l = water_liquid_enthalpy_janaf_j_kg(dec.surface_temp_k);
        let h_v = water_vapor_enthalpy_janaf_j_kg(dec.surface_temp_k);
        let h_fg = h_v - h_l;
        let dh_fg_dt = H2O_VAPOR_CP_J_KG_K - H2O_LIQUID_CP_J_KG_K;

        d_outputs.fill(0.0);
        d_outputs[IDX_SURFACE_TEMP] =
            dq_conv + dm_dot * h_fg + rep.mass_rate_kg_s * dh_fg_dt * dt_surf;
        d_outputs[IDX_GAS_TEMP] = -dq_conv;

        d_outputs[IDX_LIQUID_START + STREAM_MASS_RATE] = dm_dot;
        d_outputs[IDX_LIQUID_START + STREAM_ENTHALPY_RATE] =
            dm_dot * h_l + rep.mass_rate_kg_s * H2O_LIQUID_CP_J_KG_K * dt_surf;
        d_outputs[IDX_LIQUID_START + STREAM_CARRIED] = dm_dot;

        d_outputs[IDX_GAS_START + STREAM_MASS_RATE] = -dm_dot;
        d_outputs[IDX_GAS_START + STREAM_ENTHALPY_RATE] =
            -dm_dot * h_v - rep.mass_rate_kg_s * H2O_VAPOR_CP_J_KG_K * dt_surf;
        d_outputs[IDX_GAS_START + STREAM_CARRIED] = -dm_dot;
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
        cx.checkpoint().map_err(|_| ConvEvapError::Cancelled)?;
        require_pos("dt_s", dt_s)?;
        if bar_outputs.len() != self.expected_output_len()
            || bar_inputs.len() != self.expected_input_len()
        {
            return Err(ConvEvapError::InvalidInput {
                field: "adjoint_vectors",
                detail: "adjoint input/output slice width mismatch".to_string(),
            });
        }
        let dec = self.decode_inputs(inputs)?;
        let rep = self.evaluate_point(
            dec.surface_temp_k,
            dec.gas_temp_k,
            dec.ambient_pressure_pa,
            dec.vapor_partial_pressure_pa,
            dec.surface_aw,
        )?;
        let dm_grad = self.mass_rate_gradient(&dec, &rep)?;
        let ha = self.h_conv_w_m2_k * self.config.area_m2;
        let h_l = water_liquid_enthalpy_janaf_j_kg(dec.surface_temp_k);
        let h_v = water_vapor_enthalpy_janaf_j_kg(dec.surface_temp_k);
        let h_fg = h_v - h_l;
        let dh_fg_dt = H2O_VAPOR_CP_J_KG_K - H2O_LIQUID_CP_J_KG_K;

        let b_qs = bar_outputs[IDX_SURFACE_TEMP];
        let b_qg = bar_outputs[IDX_GAS_TEMP];
        let b_ml = bar_outputs[IDX_LIQUID_START + STREAM_MASS_RATE];
        let b_hl = bar_outputs[IDX_LIQUID_START + STREAM_ENTHALPY_RATE];
        let b_wl = bar_outputs[IDX_LIQUID_START + STREAM_CARRIED];
        let b_mg = bar_outputs[IDX_GAS_START + STREAM_MASS_RATE];
        let b_hg = bar_outputs[IDX_GAS_START + STREAM_ENTHALPY_RATE];
        let b_wg = bar_outputs[IDX_GAS_START + STREAM_CARRIED];

        let bar_m_dot = b_qs * h_fg + b_ml + b_hl * h_l + b_wl - b_mg - b_hg * h_v - b_wg;
        for (slot, &g) in bar_inputs.iter_mut().zip(&dm_grad) {
            *slot = bar_m_dot * g;
        }
        bar_inputs[IDX_SURFACE_TEMP] += ha * (b_qs - b_qg)
            + rep.mass_rate_kg_s
                * (b_qs * dh_fg_dt + b_hl * H2O_LIQUID_CP_J_KG_K - b_hg * H2O_VAPOR_CP_J_KG_K);
        bar_inputs[IDX_GAS_TEMP] += ha * (b_qg - b_qs);
        Ok(())
    }
}

fn gas_vapor_mole_fraction(gas_y: &[f64]) -> Result<(f64, f64), ConvEvapError> {
    if gas_y.len() != KITCHEN_GAS_MOLAR_MASSES_KG_MOL.len() {
        return Err(ConvEvapError::InvalidInput {
            field: "gas_mass_fractions",
            detail: format!("expected 9 kitchen_gas_v1 species, got {}", gas_y.len()),
        });
    }
    let mut n_tot = 0.0_f64;
    let mut y_sum = 0.0_f64;
    for (&y, &m) in gas_y.iter().zip(&KITCHEN_GAS_MOLAR_MASSES_KG_MOL) {
        if !(y.is_finite() && y >= 0.0 && y <= 1.0) {
            return Err(ConvEvapError::InvalidInput {
                field: "gas_mass_fractions",
                detail: format!("species mass fraction {y} outside [0, 1]"),
            });
        }
        y_sum += y;
        n_tot += y / m;
    }
    if !(y_sum > 0.0 && y_sum <= 1.0 + 1.0e-6 && n_tot > 0.0) {
        return Err(ConvEvapError::InvalidInput {
            field: "gas_mass_fractions",
            detail: format!("gas species mass fractions sum to {y_sum}, must be in (0, 1]"),
        });
    }
    let x_h2o = (gas_y[0] / KITCHEN_GAS_MOLAR_MASSES_KG_MOL[0]) / n_tot;
    Ok((x_h2o, n_tot))
}

fn stable_id(name: &'static str) -> Result<StableId, ConvEvapError> {
    StableId::new(name).map_err(|error| ConvEvapError::InvalidInput {
        field: name,
        detail: format!("invalid stable port id: {error:?}"),
    })
}

fn require_pos(field: &'static str, value: f64) -> Result<(), ConvEvapError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(ConvEvapError::InvalidInput {
            field,
            detail: format!("must be finite and > 0, got {value}"),
        })
    }
}

fn require_nonneg(field: &'static str, value: f64) -> Result<(), ConvEvapError> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(ConvEvapError::InvalidInput {
            field,
            detail: format!("must be finite and >= 0, got {value}"),
        })
    }
}

fn require_unit_interval(field: &'static str, value: f64) -> Result<(), ConvEvapError> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(ConvEvapError::InvalidInput {
            field,
            detail: format!("must be finite and in [0, 1], got {value}"),
        })
    }
}

fn canonical_f64_word(value: f64) -> u64 {
    if value.to_bits() == (-0.0_f64).to_bits() {
        0.0_f64.to_bits()
    } else {
        value.to_bits()
    }
}
