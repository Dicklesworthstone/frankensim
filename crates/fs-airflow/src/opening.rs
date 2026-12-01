//! Gosney–Olama (1975) bi-directional doorway and walk-in infiltration kernel.
//!
//! Computes exact steady density-driven counterflow across a vertical rectangular
//! opening connecting two spaces at common barometric pressure (such as a warm
//! commercial kitchen and an open walk-in cooler, walk-in freezer, or oven door),
//! per Gosney & Olama (1975, *Proc. Inst. Refrigeration* 72:31–41) and ASHRAE
//! *Handbook — Refrigeration*, Chapter 24:
//!
//! - Exact steady mass balance (`mdot_in == mdot_out == mdot`) yields the
//!   neutral-plane height `z_n / H = 1 / (1 + (rho_heavy / rho_light)^(1/3))`
//!   and the density factor `F_m = (2 / (1 + (rho_heavy / rho_light)^(1/3)))^(3/2)`.
//! - Mass flow rate is
//!   `mdot = (C_d / 3) * A_eff * rho_heavy * sqrt(1 - rho_light / rho_heavy) * sqrt(g * H) * F_m`,
//!   where the Gosney–Olama doorway discharge coefficient `C_d = 0.663` yields
//!   the exact `C_d / 3 = 0.221` factor (overriding sharp-edged `0.61` which is
//!   8% low for full-height doorways).
//! - Explicit card-driven factors (`open_fraction`, `curtain_transmission`,
//!   `doorway_factor`) scale effective exchange linearly with zero hidden magic
//!   constants.
//! - Moist-air psychrometrics use Wagner–Pruss (IAPWS-95) saturation vapor
//!   pressure over liquid water (`>= 273.15 K`) and Wagner–Riethmann–Feistel
//!   (2011) sublimation vapor pressure over Ice Ih (`< 273.15 K`), computing
//!   exact sensible + latent infiltration power and sub-freezing frost-fusion
//!   load on freezer evaporators.
//!
//! ## Scope & No-Claim Boundaries
//! - Steady, zero-net-mass-flow, buoyancy-dominated doorway counterflow without
//!   imposed mechanical pressure differential across the doorway (for nonzero
//!   room-to-room pressure differences, compose with [`crate::stratified`]).
//! - Uses deterministic `fs_math::det` transcendentals and safe Rust only.

use core::fmt;
use fs_math::det;

use crate::wbgt::{
    STANDARD_ATMOSPHERE_PA, STANDARD_GRAVITY_M_S2, saturation_vapor_pressure_water_pa,
};

/// Gosney & Olama (1975) doorway discharge coefficient (`C_d / 3 = 0.221`).
pub const GOSNEY_OLAMA_CD: f64 = 0.663;

const DRY_AIR_GAS_CONSTANT_J_KG_K: f64 = 8.314_462_618 / 0.028_964_7;
const WATER_AIR_MOLAR_MASS_RATIO: f64 = 18.015_28 / 28.964_7;
const CP_DRY_AIR_J_KG_K: f64 = 1006.0;
const CP_WATER_VAPOR_J_KG_K: f64 = 1860.0;
const LATENT_HEAT_VAPORIZATION_0C_J_KG: f64 = 2_501_000.0;
const LATENT_HEAT_FUSION_ICE_J_KG: f64 = 333_550.0;
const FREEZING_POINT_K: f64 = 273.15;
const WATER_TRIPLE_POINT_K: f64 = 273.16;
const WATER_TRIPLE_PRESSURE_PA: f64 = 611.657;
const ICE_SUBLIMATION_A1: f64 = -21.214_400_6;
const ICE_SUBLIMATION_B1: f64 = 0.003_333_333_333_333_333_5;
const ICE_SUBLIMATION_A2: f64 = 27.320_381_9;
const ICE_SUBLIMATION_B2: f64 = 1.206_666_666_666_666_8;
const ICE_SUBLIMATION_A3: f64 = -6.105_981_30;
const ICE_SUBLIMATION_B3: f64 = 1.703_333_333_333_333_4;
const MIN_TEMPERATURE_K: f64 = 180.0;
const MAX_TEMPERATURE_K: f64 = 600.0;
const MIN_PRESSURE_PA: f64 = 10_000.0;
const MAX_PRESSURE_PA: f64 = 500_000.0;

/// Moist-air thermodynamic state on one side of a vertical doorway.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoistAirState {
    /// Dry-bulb air temperature [K].
    pub temperature_k: f64,
    /// Relative humidity fraction in `[0.0, 1.0]`.
    pub relative_humidity: f64,
}

impl MoistAirState {
    /// Construct a moist-air state from dry-bulb temperature [K] and RH in `[0, 1]`.
    #[must_use]
    pub const fn new(temperature_k: f64, relative_humidity: f64) -> Self {
        Self {
            temperature_k,
            relative_humidity,
        }
    }
}

/// Resolved moist-air psychrometric properties at a given barometric pressure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoistAirProperties {
    /// Dry-bulb temperature [K].
    pub temperature_k: f64,
    /// Relative humidity fraction in `[0, 1]`.
    pub relative_humidity: f64,
    /// Water vapor partial pressure [Pa].
    pub vapor_pressure_pa: f64,
    /// Humidity ratio `kg water vapor / kg dry air`.
    pub humidity_ratio_kg_kg_da: f64,
    /// Water vapor mass fraction `kg water vapor / kg moist air`.
    pub vapor_mass_fraction: f64,
    /// Moist-air density [kg/m³].
    pub density_kg_m3: f64,
    /// Moist-air specific enthalpy per kg dry air (ASHRAE 0 °C liquid water ref) [J/kg_da].
    pub enthalpy_j_kg_dry_air: f64,
    /// Moist-air specific enthalpy per kg moist air [J/kg_moist].
    pub enthalpy_j_kg_moist_air: f64,
}

/// Doorway geometry, discharge law, and explicit traffic/curtain attenuation cards.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DoorwaySpec {
    /// Clear opening width [m], strictly positive.
    pub width_m: f64,
    /// Clear opening height [m], strictly positive.
    pub height_m: f64,
    /// Doorway discharge coefficient in `(0, 1]` (default [`GOSNEY_OLAMA_CD`] = `0.663`).
    pub discharge_coefficient: f64,
    /// Instantaneous door-open area fraction `u(t)` in `[0.0, 1.0]` (`0.0` = closed).
    pub open_fraction: f64,
    /// Strip-curtain or air-curtain transmission factor `(1 - E)` in `[0.0, 1.0]`.
    /// `1.0` means bare unobstructed doorway; `0.25` means 75% curtain effectiveness.
    pub curtain_transmission: f64,
    /// Explicit ASHRAE doorway/traffic multiplier (`D_f` or `D_t * D_f`) in `[0.0, 1.0]`.
    /// Defaults to `1.0` for instantaneous full-open doorway flow.
    pub doorway_factor: f64,
    /// Local barometric pressure [Pa] (default `101_325.0` Pa).
    pub barometric_pressure_pa: f64,
    /// Gravitational acceleration [m/s²] (default `9.80665` m/s²).
    pub gravity_m_s2: f64,
}

impl DoorwaySpec {
    /// Construct an unobstructed Gosney–Olama (`C_d = 0.663`) sea-level doorway.
    #[must_use]
    pub const fn gosney_olama(width_m: f64, height_m: f64) -> Self {
        Self {
            width_m,
            height_m,
            discharge_coefficient: GOSNEY_OLAMA_CD,
            open_fraction: 1.0,
            curtain_transmission: 1.0,
            doorway_factor: 1.0,
            barometric_pressure_pa: STANDARD_ATMOSPHERE_PA,
            gravity_m_s2: STANDARD_GRAVITY_M_S2,
        }
    }

    /// Set the explicit door-open fraction `u` in `[0.0, 1.0]`.
    #[must_use]
    pub const fn with_open_fraction(mut self, open_fraction: f64) -> Self {
        self.open_fraction = open_fraction;
        self
    }

    /// Set an explicit strip-curtain or air-curtain transmission factor `(1 - E)` in `[0.0, 1.0]`.
    #[must_use]
    pub const fn with_curtain_transmission(mut self, curtain_transmission: f64) -> Self {
        self.curtain_transmission = curtain_transmission;
        self
    }

    /// Set an explicit ASHRAE doorway flow/traffic factor in `[0.0, 1.0]`.
    #[must_use]
    pub const fn with_doorway_factor(mut self, doorway_factor: f64) -> Self {
        self.doorway_factor = doorway_factor;
        self
    }

    /// Override the doorway discharge coefficient `C_d` in `(0, 1]`.
    #[must_use]
    pub const fn with_discharge_coefficient(mut self, discharge_coefficient: f64) -> Self {
        self.discharge_coefficient = discharge_coefficient;
        self
    }

    /// Override barometric pressure [Pa] for altitude-aware density scaling.
    #[must_use]
    pub const fn with_barometric_pressure_pa(mut self, barometric_pressure_pa: f64) -> Self {
        self.barometric_pressure_pa = barometric_pressure_pa;
        self
    }
}

/// Direction of buoyancy-driven exchange across the doorway.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InfiltrationDirection {
    /// Densities match (`rho_ambient == rho_enclosure`); zero buoyant exchange.
    Zero,
    /// Enclosure air is denser than ambient: cold air spills out bottom, warm air enters top.
    WarmTopInColdBottomOut,
    /// Ambient air is denser than enclosure (e.g. open hot oven): hot air spills out top, cool air enters bottom.
    CoolBottomInHotTopOut,
}

/// Exact Gosney–Olama counterflow mass, neutral-plane, moisture, and thermal loads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GosneyOlamaSolution {
    /// Resolved ambient-side psychrometric state.
    pub ambient: MoistAirProperties,
    /// Resolved enclosure-side psychrometric state.
    pub enclosure: MoistAirProperties,
    /// Direction of buoyant counterflow.
    pub direction: InfiltrationDirection,
    /// Full doorway area `W * H` [m²].
    pub geometric_area_m2: f64,
    /// Effective unobstructed flow area `W * H * open_fraction * curtain_transmission * doorway_factor` [m²].
    pub effective_area_m2: f64,
    /// Gosney–Olama density factor `F_m = (2 / (1 + (rho_heavy / rho_light)^(1/3)))^(3/2)`.
    pub density_factor_fm: f64,
    /// Neutral-pressure-plane elevation above the doorway sill [m].
    /// At `rho_heavy == rho_light`, equals `0.5 * height_m`.
    pub neutral_plane_height_m: f64,
    /// Steady counterflow mass rate entering the enclosure from ambient [kg/s].
    /// Equals `mass_flow_out_kg_s` identically.
    pub mass_flow_in_kg_s: f64,
    /// Steady counterflow mass rate leaving the enclosure to ambient [kg/s].
    /// Equals `mass_flow_in_kg_s` identically.
    pub mass_flow_out_kg_s: f64,
    /// Volumetric flow of infiltrating ambient air evaluated at ambient density [m³/s].
    pub volume_flow_in_m3_s: f64,
    /// Volumetric flow of exfiltrating enclosure air evaluated at enclosure density [m³/s].
    pub volume_flow_out_m3_s: f64,
    /// Signed net water vapor mass rate entering the enclosure [kg H2O / s].
    /// Positive when ambient air carries higher moisture mass fraction than enclosure air.
    pub moisture_infiltration_kg_s: f64,
    /// Signed sensible heat rate entering the enclosure from ambient [W].
    /// Positive heats the enclosure; negative cools a hot oven to cooler ambient air.
    pub sensible_infiltration_power_w: f64,
    /// Signed latent enthalpy rate entering the enclosure from ambient [W].
    /// Satisfies `sensible_infiltration_power_w + latent_infiltration_power_w == total_infiltration_power_w`.
    pub latent_infiltration_power_w: f64,
    /// Exact total moist-air enthalpy infiltration rate `mdot * (h_ambient - h_enclosure)` [W].
    pub total_infiltration_power_w: f64,
    /// Additional latent heat of fusion rejected when infiltrating moisture freezes
    /// as frost on a sub-freezing enclosure (`T_enclosure < 273.15 K` and `moisture_infiltration_kg_s > 0`) [W].
    pub frost_fusion_power_w: f64,
    /// Total refrigeration heat rejection load including frost fusion [W].
    pub total_refrigeration_load_w: f64,
}

/// Structured refusal reasons for invalid doorway or psychrometric inputs.
#[derive(Clone, Debug, PartialEq)]
pub enum OpeningError {
    /// A geometric dimension, discharge coefficient, or gravity value is invalid.
    InvalidGeometry {
        /// Name of the invalid geometry field.
        field: &'static str,
        /// Supplied invalid value.
        value: f64,
    },
    /// A multiplier (`open_fraction`, `curtain_transmission`, `doorway_factor`) is outside `[0, 1]`.
    InvalidFactor {
        /// Name of the invalid scaling factor.
        field: &'static str,
        /// Supplied invalid value.
        value: f64,
    },
    /// Temperature is non-finite, non-positive, or outside `[180, 600] K`.
    InvalidTemperature {
        /// Side of the opening (`"ambient"` or `"enclosure"`).
        side: &'static str,
        /// Supplied temperature [K].
        temperature_k: f64,
    },
    /// Relative humidity is non-finite or outside `[0, 1]`.
    InvalidRelativeHumidity {
        /// Side of the opening (`"ambient"` or `"enclosure"`).
        side: &'static str,
        /// Supplied relative humidity fraction.
        relative_humidity: f64,
    },
    /// Barometric pressure is non-finite or outside `[10_000, 500_000] Pa`.
    InvalidPressure {
        /// Supplied barometric pressure [Pa].
        pressure_pa: f64,
    },
    /// Vapor pressure meets or exceeds barometric pressure (boiling/condensing boundary).
    VaporPressureAtOrAboveTotal {
        /// Side of the opening (`"ambient"` or `"enclosure"`).
        side: &'static str,
        /// Computed vapor pressure [Pa].
        vapor_pressure_pa: f64,
        /// Local barometric pressure [Pa].
        barometric_pressure_pa: f64,
    },
    /// Non-finite intermediate or output quantity.
    NonFinite {
        /// Stage where arithmetic overflowed or produced NaN.
        stage: &'static str,
    },
}

impl fmt::Display for OpeningError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidGeometry { field, value } => {
                write!(f, "opening: invalid geometry {field}={value}")
            }
            Self::InvalidFactor { field, value } => {
                write!(
                    f,
                    "opening: invalid factor {field}={value} (expected [0, 1])"
                )
            }
            Self::InvalidTemperature {
                side,
                temperature_k,
            } => write!(f, "opening: invalid {side} temperature {temperature_k} K"),
            Self::InvalidRelativeHumidity {
                side,
                relative_humidity,
            } => write!(
                f,
                "opening: invalid {side} relative humidity {relative_humidity} (expected [0, 1])"
            ),
            Self::InvalidPressure { pressure_pa } => {
                write!(f, "opening: invalid barometric pressure {pressure_pa} Pa")
            }
            Self::VaporPressureAtOrAboveTotal {
                side,
                vapor_pressure_pa,
                barometric_pressure_pa,
            } => write!(
                f,
                "opening: {side} vapor pressure {vapor_pressure_pa} Pa >= barometric {barometric_pressure_pa} Pa"
            ),
            Self::NonFinite { stage } => write!(f, "opening: non-finite quantity in {stage}"),
        }
    }
}

impl std::error::Error for OpeningError {}

/// Saturation vapor pressure of water over liquid (`T >= 273.15 K`, Wagner–Pruss
/// IAPWS-95) or Ice Ih (`T < 273.15 K`, Wagner–Riethmann–Feistel 2011) [Pa].
pub fn saturation_vapor_pressure_moist_air_pa(temperature_k: f64) -> Result<f64, OpeningError> {
    if !temperature_k.is_finite()
        || !(MIN_TEMPERATURE_K..=MAX_TEMPERATURE_K).contains(&temperature_k)
    {
        return Err(OpeningError::InvalidTemperature {
            side: "psychrometric",
            temperature_k,
        });
    }
    if temperature_k >= FREEZING_POINT_K {
        saturation_vapor_pressure_water_pa(temperature_k).map_err(|_| OpeningError::NonFinite {
            stage: "liquid saturation vapor pressure",
        })
    } else {
        let theta = temperature_k / WATER_TRIPLE_POINT_K;
        let exponent = (ICE_SUBLIMATION_A1 * det::pow(theta, ICE_SUBLIMATION_B1)
            + ICE_SUBLIMATION_A2 * det::pow(theta, ICE_SUBLIMATION_B2)
            + ICE_SUBLIMATION_A3 * det::pow(theta, ICE_SUBLIMATION_B3))
            / theta;
        let p_sat = WATER_TRIPLE_PRESSURE_PA * det::exp(exponent);
        if !p_sat.is_finite() || p_sat <= 0.0 {
            return Err(OpeningError::NonFinite {
                stage: "ice sublimation vapor pressure",
            });
        }
        Ok(p_sat)
    }
}

/// Evaluate moist-air density, humidity ratio, vapor mass fraction, and ASHRAE
/// specific enthalpy at `(temperature_k, relative_humidity, barometric_pressure_pa)`.
pub fn evaluate_moist_air(
    side: &'static str,
    state: MoistAirState,
    barometric_pressure_pa: f64,
) -> Result<MoistAirProperties, OpeningError> {
    if !state.temperature_k.is_finite()
        || state.temperature_k <= 0.0
        || !(MIN_TEMPERATURE_K..=MAX_TEMPERATURE_K).contains(&state.temperature_k)
    {
        return Err(OpeningError::InvalidTemperature {
            side,
            temperature_k: state.temperature_k,
        });
    }
    if !state.relative_humidity.is_finite() || !(0.0..=1.0).contains(&state.relative_humidity) {
        return Err(OpeningError::InvalidRelativeHumidity {
            side,
            relative_humidity: state.relative_humidity,
        });
    }
    if !barometric_pressure_pa.is_finite()
        || !(MIN_PRESSURE_PA..=MAX_PRESSURE_PA).contains(&barometric_pressure_pa)
    {
        return Err(OpeningError::InvalidPressure {
            pressure_pa: barometric_pressure_pa,
        });
    }

    let p_sat = saturation_vapor_pressure_moist_air_pa(state.temperature_k)?;
    let vapor_pressure_pa = state.relative_humidity * p_sat;
    if !vapor_pressure_pa.is_finite() || vapor_pressure_pa >= 0.999 * barometric_pressure_pa {
        return Err(OpeningError::VaporPressureAtOrAboveTotal {
            side,
            vapor_pressure_pa,
            barometric_pressure_pa,
        });
    }

    let dry_pressure_pa = barometric_pressure_pa - vapor_pressure_pa;
    let humidity_ratio_kg_kg_da =
        WATER_AIR_MOLAR_MASS_RATIO * (vapor_pressure_pa / dry_pressure_pa);
    let vapor_mass_fraction = humidity_ratio_kg_kg_da / (1.0 + humidity_ratio_kg_kg_da);
    let density_kg_m3 = (barometric_pressure_pa
        / (DRY_AIR_GAS_CONSTANT_J_KG_K * state.temperature_k))
        * (1.0 - (1.0 - WATER_AIR_MOLAR_MASS_RATIO) * (vapor_pressure_pa / barometric_pressure_pa));

    let t_c = state.temperature_k - FREEZING_POINT_K;
    let enthalpy_j_kg_dry_air = CP_DRY_AIR_J_KG_K * t_c
        + humidity_ratio_kg_kg_da
            * (LATENT_HEAT_VAPORIZATION_0C_J_KG + CP_WATER_VAPOR_J_KG_K * t_c);
    let enthalpy_j_kg_moist_air = enthalpy_j_kg_dry_air / (1.0 + humidity_ratio_kg_kg_da);

    if ![
        humidity_ratio_kg_kg_da,
        vapor_mass_fraction,
        density_kg_m3,
        enthalpy_j_kg_dry_air,
        enthalpy_j_kg_moist_air,
    ]
    .iter()
    .all(|v| v.is_finite())
        || density_kg_m3 <= 0.0
    {
        return Err(OpeningError::NonFinite {
            stage: "moist-air property evaluation",
        });
    }

    Ok(MoistAirProperties {
        temperature_k: state.temperature_k,
        relative_humidity: state.relative_humidity,
        vapor_pressure_pa,
        humidity_ratio_kg_kg_da,
        vapor_mass_fraction,
        density_kg_m3,
        enthalpy_j_kg_dry_air,
        enthalpy_j_kg_moist_air,
    })
}

/// Solve exact Gosney–Olama (1975) bi-directional doorway infiltration between
/// `ambient` (e.g. kitchen air) and `enclosure` (e.g. walk-in cooler/freezer or oven).
pub fn solve_gosney_olama_infiltration(
    doorway: DoorwaySpec,
    ambient: MoistAirState,
    enclosure: MoistAirState,
) -> Result<GosneyOlamaSolution, OpeningError> {
    validate_doorway(doorway)?;
    let amb = evaluate_moist_air("ambient", ambient, doorway.barometric_pressure_pa)?;
    let enc = evaluate_moist_air("enclosure", enclosure, doorway.barometric_pressure_pa)?;

    solve_resolved_opening(doorway, amb, enc)
}

/// Failure to resolve either side's air properties or evaluate the doorway exchange.
#[cfg(feature = "psychrometrics")]
#[derive(Debug)]
pub enum PsychrometricOpeningError {
    /// The observation pair for the named side does not define an admitted air state.
    AirState {
        /// Doorway side, either `ambient` or `enclosure`.
        side: &'static str,
        /// Thermochemical refusal for these measurements.
        source: fs_thermochem::psychrometrics::PsyError,
    },
    /// Invalid doorway geometry or a failure in the counterflow solve.
    Opening(OpeningError),
}

#[cfg(feature = "psychrometrics")]
impl fmt::Display for PsychrometricOpeningError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AirState { side, source } => write!(f, "{side} air state: {source}"),
            Self::Opening(error) => error.fmt(f),
        }
    }
}

#[cfg(feature = "psychrometrics")]
impl std::error::Error for PsychrometricOpeningError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::AirState { source, .. } => Some(source),
            Self::Opening(error) => Some(error),
        }
    }
}

/// A doorway exchange retaining the property model used to resolve both air states.
#[cfg(feature = "psychrometrics")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PsychrometricOpeningSolution {
    /// Thermodynamic model used for both sides of the doorway.
    pub mode: fs_thermochem::psychrometrics::Mode,
    /// Counterflow, heat loads, and resolved ambient and enclosure properties.
    pub exchange: GosneyOlamaSolution,
}

/// Run the doorway exchange from two independently specified psychrometric
/// observation pairs at the doorway's common barometric pressure. The tuple
/// contains the [specification](fs_thermochem::psychrometrics::Spec) and its
/// two SI coordinates in the declared order. For example, the kitchen side
/// can use dry-bulb and wet-bulb temperatures while the cooler uses dry-bulb
/// temperature and humidity ratio.
///
/// Uses the ideal-gas Hyland–Wexler state model. The existing
/// [temperature/RH solver](solve_gosney_olama_infiltration) uses IAPWS
/// saturation curves. Both paths use the same Gosney–Olama counterflow law.
///
/// Enable the `psychrometrics` feature to supply measured coordinate pairs.
/// The temperatures in this example are kelvin and the cooler humidity ratio
/// is kg water vapor per kg dry air.
///
/// ```
/// use fs_airflow::opening::{DoorwaySpec, solve_gosney_olama_with_psychrometrics};
/// use fs_thermochem::psychrometrics::{Mode, Spec};
///
/// let door = DoorwaySpec::gosney_olama(1.0, 2.1);
/// let solution = solve_gosney_olama_with_psychrometrics(
///     door,
///     (Spec::TTwb, 303.15, 293.15),
///     (Spec::TW, 277.15, 0.003),
/// )?;
/// assert_eq!(solution.mode, Mode::IdealGasHw);
/// assert!(solution.exchange.total_refrigeration_load_w > 0.0);
/// # Ok::<(), fs_airflow::opening::PsychrometricOpeningError>(())
/// ```
#[cfg(feature = "psychrometrics")]
pub fn solve_gosney_olama_with_psychrometrics(
    doorway: DoorwaySpec,
    ambient: (fs_thermochem::psychrometrics::Spec, f64, f64),
    enclosure: (fs_thermochem::psychrometrics::Spec, f64, f64),
) -> Result<PsychrometricOpeningSolution, PsychrometricOpeningError> {
    use fs_thermochem::psychrometrics::{Mode, state};

    validate_doorway(doorway).map_err(PsychrometricOpeningError::Opening)?;
    let mode = Mode::IdealGasHw;
    let resolve = |side, (spec, a, b)| -> Result<MoistAirProperties, PsychrometricOpeningError> {
        let air = state(mode, doorway.barometric_pressure_pa, a, b, spec)
            .map_err(|source| PsychrometricOpeningError::AirState { side, source })?;
        // Properties from the canonical solver use a kg-dry-air basis. The
        // counterflow law transports kg of the complete moist-air mixture.
        let moist_mass_per_kg_dry = 1.0 + air.humidity_ratio;
        Ok(MoistAirProperties {
            temperature_k: air.temperature_k,
            relative_humidity: air.relative_humidity,
            vapor_pressure_pa: air.vapor_pressure_pa,
            humidity_ratio_kg_kg_da: air.humidity_ratio,
            vapor_mass_fraction: air.humidity_ratio / moist_mass_per_kg_dry,
            density_kg_m3: moist_mass_per_kg_dry / air.specific_volume_m3_per_kg_dry_air,
            enthalpy_j_kg_dry_air: air.enthalpy_j_per_kg_dry_air,
            enthalpy_j_kg_moist_air: air.enthalpy_j_per_kg_dry_air / moist_mass_per_kg_dry,
        })
    };
    let amb = resolve("ambient", ambient)?;
    let enc = resolve("enclosure", enclosure)?;
    let exchange = solve_resolved_opening(doorway, amb, enc).map_err(PsychrometricOpeningError::Opening)?;
    Ok(PsychrometricOpeningSolution { mode, exchange })
}

fn solve_resolved_opening(
    doorway: DoorwaySpec,
    amb: MoistAirProperties,
    enc: MoistAirProperties,
) -> Result<GosneyOlamaSolution, OpeningError> {
    let geometric_area_m2 = doorway.width_m * doorway.height_m;
    let effective_area_m2 = geometric_area_m2
        * doorway.open_fraction
        * doorway.curtain_transmission
        * doorway.doorway_factor;
    if !geometric_area_m2.is_finite() || geometric_area_m2 <= 0.0 || !effective_area_m2.is_finite()
    {
        return Err(OpeningError::NonFinite {
            stage: "doorway area",
        });
    }

    let (direction, rho_heavy, rho_light) =
        classify_infiltration_direction(amb.density_kg_m3, enc.density_kg_m3);

    if direction == InfiltrationDirection::Zero {
        return Ok(zero_infiltration_solution(
            doorway,
            amb,
            enc,
            geometric_area_m2,
            effective_area_m2,
        ));
    }

    let density_ratio_hl = rho_heavy / rho_light;
    let cbrt_ratio = det::pow(density_ratio_hl, 1.0 / 3.0);
    let denom_ratio = 1.0 + cbrt_ratio;
    let neutral_plane_height_m = doorway.height_m / denom_ratio;
    let density_factor_fm = det::pow(2.0 / denom_ratio, 1.5);

    // Exact cancellation-free (1 - rho_light / rho_heavy) = (rho_heavy - rho_light) / rho_heavy.
    let relative_buoyancy = (rho_heavy - rho_light) / rho_heavy;
    let mass_flow_kg_s = (doorway.discharge_coefficient / 3.0)
        * effective_area_m2
        * rho_heavy
        * det::sqrt(relative_buoyancy)
        * det::sqrt(doorway.gravity_m_s2 * doorway.height_m)
        * density_factor_fm;

    let volume_flow_in_m3_s = mass_flow_kg_s / amb.density_kg_m3;
    let volume_flow_out_m3_s = mass_flow_kg_s / enc.density_kg_m3;
    let (
        moisture_infiltration_kg_s,
        sensible_infiltration_power_w,
        latent_infiltration_power_w,
        total_infiltration_power_w,
        frost_fusion_power_w,
        total_refrigeration_load_w,
    ) = infiltration_thermal_loads(mass_flow_kg_s, amb, enc);

    if ![
        neutral_plane_height_m,
        density_factor_fm,
        mass_flow_kg_s,
        volume_flow_in_m3_s,
        volume_flow_out_m3_s,
        moisture_infiltration_kg_s,
        sensible_infiltration_power_w,
        latent_infiltration_power_w,
        total_infiltration_power_w,
        frost_fusion_power_w,
        total_refrigeration_load_w,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(OpeningError::NonFinite {
            stage: "Gosney-Olama counterflow solution",
        });
    }

    Ok(GosneyOlamaSolution {
        ambient: amb,
        enclosure: enc,
        direction,
        geometric_area_m2,
        effective_area_m2,
        density_factor_fm,
        neutral_plane_height_m,
        mass_flow_in_kg_s: mass_flow_kg_s,
        mass_flow_out_kg_s: mass_flow_kg_s,
        volume_flow_in_m3_s,
        volume_flow_out_m3_s,
        moisture_infiltration_kg_s,
        sensible_infiltration_power_w,
        latent_infiltration_power_w,
        total_infiltration_power_w,
        frost_fusion_power_w,
        total_refrigeration_load_w,
    })
}

fn classify_infiltration_direction(
    rho_ambient: f64,
    rho_enclosure: f64,
) -> (InfiltrationDirection, f64, f64) {
    if rho_enclosure > rho_ambient {
        (
            InfiltrationDirection::WarmTopInColdBottomOut,
            rho_enclosure,
            rho_ambient,
        )
    } else if rho_ambient > rho_enclosure {
        (
            InfiltrationDirection::CoolBottomInHotTopOut,
            rho_ambient,
            rho_enclosure,
        )
    } else {
        (InfiltrationDirection::Zero, rho_enclosure, rho_ambient)
    }
}

fn infiltration_thermal_loads(
    mass_flow_kg_s: f64,
    amb: MoistAirProperties,
    enc: MoistAirProperties,
) -> (f64, f64, f64, f64, f64, f64) {
    let moisture_infiltration_kg_s =
        mass_flow_kg_s * (amb.vapor_mass_fraction - enc.vapor_mass_fraction);
    // Exact algebraic sensible + latent decomposition matching h_m,amb - h_m,enc identically.
    let cp_moist_amb = (1.0 - amb.vapor_mass_fraction) * CP_DRY_AIR_J_KG_K
        + amb.vapor_mass_fraction * CP_WATER_VAPOR_J_KG_K;
    let sensible_infiltration_power_w =
        mass_flow_kg_s * cp_moist_amb * (amb.temperature_k - enc.temperature_k);
    let latent_specific_j_kg = LATENT_HEAT_VAPORIZATION_0C_J_KG
        + (CP_WATER_VAPOR_J_KG_K - CP_DRY_AIR_J_KG_K) * (enc.temperature_k - FREEZING_POINT_K);
    let latent_infiltration_power_w = moisture_infiltration_kg_s * latent_specific_j_kg;
    let total_infiltration_power_w =
        mass_flow_kg_s * (amb.enthalpy_j_kg_moist_air - enc.enthalpy_j_kg_moist_air);
    let frost_fusion_power_w =
        if enc.temperature_k < FREEZING_POINT_K && moisture_infiltration_kg_s > 0.0 {
            moisture_infiltration_kg_s * LATENT_HEAT_FUSION_ICE_J_KG
        } else {
            0.0
        };
    let total_refrigeration_load_w = total_infiltration_power_w + frost_fusion_power_w;
    (
        moisture_infiltration_kg_s,
        sensible_infiltration_power_w,
        latent_infiltration_power_w,
        total_infiltration_power_w,
        frost_fusion_power_w,
        total_refrigeration_load_w,
    )
}

fn zero_infiltration_solution(
    doorway: DoorwaySpec,
    ambient: MoistAirProperties,
    enclosure: MoistAirProperties,
    geometric_area_m2: f64,
    effective_area_m2: f64,
) -> GosneyOlamaSolution {
    GosneyOlamaSolution {
        ambient,
        enclosure,
        direction: InfiltrationDirection::Zero,
        geometric_area_m2,
        effective_area_m2,
        density_factor_fm: 1.0,
        neutral_plane_height_m: 0.5 * doorway.height_m,
        mass_flow_in_kg_s: 0.0,
        mass_flow_out_kg_s: 0.0,
        volume_flow_in_m3_s: 0.0,
        volume_flow_out_m3_s: 0.0,
        moisture_infiltration_kg_s: 0.0,
        sensible_infiltration_power_w: 0.0,
        latent_infiltration_power_w: 0.0,
        total_infiltration_power_w: 0.0,
        frost_fusion_power_w: 0.0,
        total_refrigeration_load_w: 0.0,
    }
}

fn validate_doorway(doorway: DoorwaySpec) -> Result<(), OpeningError> {
    let check_positive = |field: &'static str, value: f64| -> Result<(), OpeningError> {
        if value.is_finite() && value > 0.0 {
            Ok(())
        } else {
            Err(OpeningError::InvalidGeometry { field, value })
        }
    };
    let check_factor = |field: &'static str, value: f64| -> Result<(), OpeningError> {
        if value.is_finite() && (0.0..=1.0).contains(&value) {
            Ok(())
        } else {
            Err(OpeningError::InvalidFactor { field, value })
        }
    };
    check_positive("width_m", doorway.width_m)?;
    check_positive("height_m", doorway.height_m)?;
    if !doorway.discharge_coefficient.is_finite()
        || doorway.discharge_coefficient <= 0.0
        || doorway.discharge_coefficient > 1.0
    {
        return Err(OpeningError::InvalidGeometry {
            field: "discharge_coefficient",
            value: doorway.discharge_coefficient,
        });
    }
    check_factor("open_fraction", doorway.open_fraction)?;
    check_factor("curtain_transmission", doorway.curtain_transmission)?;
    check_factor("doorway_factor", doorway.doorway_factor)?;
    if !doorway.barometric_pressure_pa.is_finite()
        || !(MIN_PRESSURE_PA..=MAX_PRESSURE_PA).contains(&doorway.barometric_pressure_pa)
    {
        return Err(OpeningError::InvalidPressure {
            pressure_pa: doorway.barometric_pressure_pa,
        });
    }
    if !doorway.gravity_m_s2.is_finite() || doorway.gravity_m_s2 < 0.0 {
        return Err(OpeningError::InvalidGeometry {
            field: "gravity_m_s2",
            value: doorway.gravity_m_s2,
        });
    }
    Ok(())
}
