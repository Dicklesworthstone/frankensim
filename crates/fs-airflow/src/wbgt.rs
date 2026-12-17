//! Coupled steady indoor Wet-Bulb Globe Temperature (WBGT) solver.
//!
//! Computes indoor WBGT per ISO 7243 (`WBGT_in = 0.7 * T_nw + 0.3 * T_g`) by
//! solving the physically coupled steady energy balances of:
//!
//! 1. **150 mm matte-black globe thermometer (`T_g`)**: mixed forced (Whitaker
//!    1972) and natural (Churchill 1983) sphere convection balanced against
//!    gray longwave radiative exchange with the indoor Mean Radiant Temperature
//!    (`MRT`),
//!    `h_{c,g}(T_g) * (T_g - T_a) + eps_g * sigma * (T_g^4 - MRT^4) = 0`.
//! 2. **7 mm unaspirated natural wet-bulb wick (`T_nw`)**: mixed forced
//!    (Liljegren et al. 2008 / Bedingfield & Drew 1950 cylinder) and natural
//!    (Churchill & Chu 1975 cylinder) convection plus radiative load from `MRT`
//!    balanced against Stefan logarithmic water evaporation via the
//!    Chilton–Colburn heat–mass analogy,
//!    `h_{c,w}(T_nw) * (T_nw - T_a) + eps_w * sigma * (T_nw^4 - MRT^4) + q_evap(T_nw) = 0`.
//!
//! Both balances use deterministic `fs_math::det` transcendentals, explicit
//! barometric pressure `P_atm` (altitude-aware), and Wagner–Pruss (IAPWS-95)
//! liquid-water saturation vapor pressure. The solver also reports the
//! radiation-free psychrometric wet-bulb temperature `T_wb` so callers can
//! inspect the radiant elevation `T_nw - T_wb` directly.
//!
//! ## Scope & No-Claim Boundaries
//! - Models indoor longwave radiative environments characterized by a single
//!   area-mean radiant temperature `MRT` (no direct solar shortwave beam).
//! - Assumes liquid water wets the wick; when the solved wet-bulb temperature
//!   drops below `273.15 K`, `wick_below_freezing` is flagged (`supercooled`
//!   liquid extrapolation, not an ice-bulb sublimation model).
//! - Occupational heat-stress screening metric (`Estimated` physics model), not
//!   an OSHA/NIOSH regulatory compliance certification.

use core::fmt;
use fs_math::det;

/// CODATA 2019 exact Stefan–Boltzmann constant [W/(m²·K⁴)].
pub const STEFAN_BOLTZMANN_W_M2_K4: f64 = 5.670_374_419e-8;
/// Standard sea-level barometric pressure [Pa].
pub const STANDARD_ATMOSPHERE_PA: f64 = 101_325.0;
/// Standard gravitational acceleration [m/s²].
pub const STANDARD_GRAVITY_M_S2: f64 = 9.80665;

const DRY_AIR_GAS_CONSTANT_J_KG_K: f64 = 8.314_462_618 / 0.028_964_7;
const WATER_AIR_MOLAR_MASS_RATIO: f64 = 18.015_28 / 28.964_7;
const FREEZING_POINT_WATER_K: f64 = 273.15;
const MIN_AIR_TEMPERATURE_K: f64 = 220.0;
const MAX_AIR_TEMPERATURE_K: f64 = 600.0;
const MIN_MRT_K: f64 = 150.0;
const MAX_MRT_K: f64 = 2500.0;
const MIN_PRESSURE_PA: f64 = 10_000.0;
const MAX_PRESSURE_PA: f64 = 500_000.0;
const LILJEGREN_PRANDTL_EXPONENT: f64 = 0.44;
const LILJEGREN_LEWIS_EXPONENT: f64 = 1.0 - LILJEGREN_PRANDTL_EXPONENT;
const MAX_SOLVER_ITERATIONS: usize = 96;
const TEMP_TOLERANCE_K: f64 = 1.0e-11;
const FLUX_TOLERANCE_W_M2: f64 = 1.0e-9;

/// Environmental state driving the indoor WBGT sensor energy balances.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WbgtInputs {
    /// Dry-bulb ambient air temperature [K].
    pub air_temperature_k: f64,
    /// Relative humidity fraction in `[0.0, 1.0]`.
    pub relative_humidity: f64,
    /// Enclosure Mean Radiant Temperature seen by the sensors [K].
    pub mean_radiant_temperature_k: f64,
    /// Local air speed past the sensors [m/s], `>= 0.0`.
    pub air_speed_m_s: f64,
    /// Local barometric pressure [Pa] (default `101_325.0` Pa).
    pub barometric_pressure_pa: f64,
}

impl WbgtInputs {
    /// Construct sea-level (`101_325 Pa`) indoor WBGT inputs.
    #[must_use]
    pub const fn new(
        air_temperature_k: f64,
        relative_humidity: f64,
        mean_radiant_temperature_k: f64,
        air_speed_m_s: f64,
    ) -> Self {
        Self {
            air_temperature_k,
            relative_humidity,
            mean_radiant_temperature_k,
            air_speed_m_s,
            barometric_pressure_pa: STANDARD_ATMOSPHERE_PA,
        }
    }

    /// Override the barometric pressure [Pa] (e.g., `83_500.0` Pa for Denver).
    #[must_use]
    pub const fn with_barometric_pressure_pa(mut self, barometric_pressure_pa: f64) -> Self {
        self.barometric_pressure_pa = barometric_pressure_pa;
        self
    }

    /// Move the inlet air to a warmer sensor location at constant pressure,
    /// without adding water. Radiation and air speed describe the sensor.
    /// Fixed humidity ratio implies fixed vapor partial pressure, so local
    /// RH falls as the liquid-water saturation pressure rises.
    pub fn after_sensible_heating(self, local_k: f64) -> Result<Self, WbgtError> {
        validate_inputs(self, WbgtGeometry::default())?;
        let vapor_pa = self.vapor_pressure_pa()?;
        if !(MIN_AIR_TEMPERATURE_K..=MAX_AIR_TEMPERATURE_K).contains(&local_k) {
            return Err(WbgtError::InvalidAirTemperature {
                temperature_k: local_k,
            });
        }
        if local_k < self.air_temperature_k {
            return Err(WbgtError::OutOfDomain {
                reason: "sensible heating cannot lower the inlet temperature",
            });
        }
        if local_k == self.air_temperature_k {
            return Ok(self);
        }
        let relative_humidity = vapor_pa / saturation_vapor_pressure_water_pa(local_k)?;
        if self.relative_humidity > 0.0 && relative_humidity == 0.0 {
            return Err(WbgtError::OutOfDomain {
                reason: "local humidity underflows after sensible heating",
            });
        }
        Ok(Self {
            air_temperature_k: local_k,
            relative_humidity,
            ..self
        })
    }

    fn vapor_pressure_pa(self) -> Result<f64, WbgtError> {
        let vapor =
            self.relative_humidity * saturation_vapor_pressure_water_pa(self.air_temperature_k)?;
        if !vapor.is_finite() || vapor >= 0.999 * self.barometric_pressure_pa {
            return Err(WbgtError::AmbientAtOrAboveBoiling {
                vapor_pressure_pa: vapor,
                barometric_pressure_pa: self.barometric_pressure_pa,
            });
        }
        Ok(vapor)
    }
}

/// Physical dimensions and radiative properties of the WBGT globe and wick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WbgtGeometry {
    /// Matte-black sphere diameter [m] (ISO 7243 standard: `0.150` m).
    pub globe_diameter_m: f64,
    /// Matte-black globe hemispherical emissivity in `(0, 1]` (default `0.95`).
    pub globe_emissivity: f64,
    /// Cylindrical wet-bulb cotton wick diameter [m] (Liljegren: `0.007` m).
    pub wick_diameter_m: f64,
    /// Cylindrical wet-bulb wick length [m] (Liljegren: `0.0254` m).
    pub wick_length_m: f64,
    /// Wet cotton wick hemispherical emissivity in `(0, 1]` (default `0.95`).
    pub wick_emissivity: f64,
    /// Gravitational acceleration for natural convection [m/s²].
    pub gravity_m_s2: f64,
}

impl Default for WbgtGeometry {
    fn default() -> Self {
        Self {
            globe_diameter_m: 0.150,
            globe_emissivity: 0.95,
            wick_diameter_m: 0.007,
            wick_length_m: 0.0254,
            wick_emissivity: 0.95,
            gravity_m_s2: STANDARD_GRAVITY_M_S2,
        }
    }
}

/// Converged steady indoor WBGT sensor temperatures and residual diagnostics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WbgtSolution {
    /// Indoor Wet-Bulb Globe Temperature `0.7 * T_nw + 0.3 * T_g` [K].
    pub wbgt_indoor_k: f64,
    /// Unaspirated, radiation-coupled natural wet-bulb temperature `T_nw` [K].
    pub natural_wet_bulb_k: f64,
    /// Radiation-free psychrometric wet-bulb temperature `T_wb` [K].
    pub psychrometric_wet_bulb_k: f64,
    /// 150 mm matte-black globe equilibrium temperature `T_g` [K].
    pub globe_temperature_k: f64,
    /// Dew-point temperature [K], or `None` when `relative_humidity == 0.0`.
    pub dew_point_k: Option<f64>,
    /// Ambient water vapor partial pressure `RH * e_s(T_a)` [Pa].
    pub ambient_vapor_pressure_pa: f64,
    /// Globe mixed-convection heat transfer coefficient at equilibrium [W/(m²·K)].
    pub globe_convective_htc_w_m2_k: f64,
    /// Wick mixed-convection heat transfer coefficient at equilibrium [W/(m²·K)].
    pub wick_convective_htc_w_m2_k: f64,
    /// Residual of the steady globe surface energy balance [W/m²].
    pub globe_residual_w_m2: f64,
    /// Residual of the steady natural wet-bulb energy balance [W/m²].
    pub wet_bulb_residual_w_m2: f64,
    /// Residual of the radiation-free psychrometric wet-bulb balance [W/m²].
    pub psychrometric_residual_w_m2: f64,
    /// Iterations consumed by the globe balance root-finder.
    pub globe_iterations: usize,
    /// Iterations consumed by the natural wet-bulb balance root-finder.
    pub wet_bulb_iterations: usize,
    /// True if `natural_wet_bulb_k < 273.15 K` (supercooled liquid wick warning).
    pub wick_below_freezing: bool,
}

/// Structured domain and numerical refusal reasons for the WBGT solver.
#[derive(Clone, Debug, PartialEq)]
pub enum WbgtError {
    /// Dry-bulb temperature is non-finite, non-positive, or outside `[220, 600] K`.
    InvalidAirTemperature {
        /// Supplied dry-bulb temperature [K].
        temperature_k: f64,
    },
    /// Mean radiant temperature is non-finite, non-positive, or outside `[150, 2500] K`.
    InvalidMeanRadiantTemperature {
        /// Supplied mean radiant temperature [K].
        temperature_k: f64,
    },
    /// Relative humidity is non-finite or outside `[0.0, 1.0]`.
    InvalidRelativeHumidity {
        /// Supplied relative humidity fraction.
        relative_humidity: f64,
    },
    /// Air speed is non-finite or negative.
    InvalidAirSpeed {
        /// Supplied air speed [m/s].
        air_speed_m_s: f64,
    },
    /// Barometric pressure is non-finite or outside `[10_000, 500_000] Pa`.
    InvalidBarometricPressure {
        /// Supplied barometric pressure [Pa].
        pressure_pa: f64,
    },
    /// Sensor dimension, emissivity, or gravity parameter is invalid.
    InvalidGeometry {
        /// Name of the invalid sensor geometry parameter.
        field: &'static str,
        /// Supplied invalid parameter value.
        value: f64,
    },
    /// Ambient vapor pressure meets or exceeds barometric pressure.
    AmbientAtOrAboveBoiling {
        /// Computed ambient water vapor partial pressure [Pa].
        vapor_pressure_pa: f64,
        /// Local barometric pressure [Pa].
        barometric_pressure_pa: f64,
    },
    /// Physical model domain exceeded (e.g., radiative load boils wick dry).
    OutOfDomain {
        /// Human-readable description of the violated physical domain boundary.
        reason: &'static str,
    },
    /// Safeguarded root-finder failed to satisfy its residual tolerance.
    NonConverged {
        /// Sensor whose steady balance failed to converge.
        sensor: &'static str,
        /// Final residual heat flux [W/m²].
        residual_w_m2: f64,
    },
}

impl fmt::Display for WbgtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidAirTemperature { temperature_k } => {
                write!(f, "wbgt: invalid air temperature {temperature_k} K")
            }
            Self::InvalidMeanRadiantTemperature { temperature_k } => {
                write!(
                    f,
                    "wbgt: invalid mean radiant temperature {temperature_k} K"
                )
            }
            Self::InvalidRelativeHumidity { relative_humidity } => {
                write!(
                    f,
                    "wbgt: invalid relative humidity {relative_humidity} (must lie in [0, 1])"
                )
            }
            Self::InvalidAirSpeed { air_speed_m_s } => {
                write!(
                    f,
                    "wbgt: invalid air speed {air_speed_m_s} m/s (must be finite and >= 0)"
                )
            }
            Self::InvalidBarometricPressure { pressure_pa } => {
                write!(f, "wbgt: invalid barometric pressure {pressure_pa} Pa")
            }
            Self::InvalidGeometry { field, value } => {
                write!(f, "wbgt: invalid sensor geometry {field}={value}")
            }
            Self::AmbientAtOrAboveBoiling {
                vapor_pressure_pa,
                barometric_pressure_pa,
            } => write!(
                f,
                "wbgt: ambient vapor pressure {vapor_pressure_pa} Pa >= barometric pressure {barometric_pressure_pa} Pa"
            ),
            Self::OutOfDomain { reason } => write!(f, "wbgt: out of physical domain: {reason}"),
            Self::NonConverged {
                sensor,
                residual_w_m2,
            } => write!(
                f,
                "wbgt: {sensor} balance did not converge (residual {residual_w_m2:e} W/m^2)"
            ),
        }
    }
}

impl std::error::Error for WbgtError {}

/// Saturation vapor pressure of liquid water [Pa] via the Wagner–Pruss (IAPWS-95)
/// correlation using deterministic `fs_math::det` transcendentals.
///
/// Valid across `[180.0, 647.096] K` (liquid water above `273.15 K`, smooth
/// supercooled liquid extension below `273.15 K`).
pub fn saturation_vapor_pressure_water_pa(temperature_k: f64) -> Result<f64, WbgtError> {
    fs_thermochem::psychrometrics::liquid_pressure_and_slope(temperature_k)
        .map(|(pressure, _)| pressure)
        .map_err(|_| WbgtError::OutOfDomain {
            reason: "temperature outside water saturation correlation range [180, 647.096] K",
        })
}

/// Solve steady indoor WBGT (`WBGT_in = 0.7 * T_nw + 0.3 * T_g`) using standard
/// ISO 7243 / Liljegren 150 mm globe and 7 mm cotton wick geometry.
pub fn solve_indoor_wbgt(inputs: WbgtInputs) -> Result<WbgtSolution, WbgtError> {
    solve_indoor_wbgt_with_geometry(inputs, WbgtGeometry::default())
}

/// Solve steady indoor WBGT with explicit sensor geometry and gravity.
pub fn solve_indoor_wbgt_with_geometry(
    inputs: WbgtInputs,
    geometry: WbgtGeometry,
) -> Result<WbgtSolution, WbgtError> {
    validate_inputs(inputs, geometry)?;

    let e_a = inputs.vapor_pressure_pa()?;

    let t_boil = invert_saturation_temperature_k(
        inputs.barometric_pressure_pa,
        fs_thermochem::water::CRITICAL_TEMPERATURE_K,
    )?;
    let dew_point_k = if inputs.relative_humidity > 0.0 {
        Some(invert_saturation_temperature_k(
            e_a,
            inputs.air_temperature_k,
        )?)
    } else {
        None
    };

    let (globe_temperature_k, globe_residual_w_m2, globe_iterations) =
        solve_globe_temperature(inputs, geometry)?;
    let globe_convective_htc_w_m2_k = globe_convective_htc(
        globe_temperature_k,
        inputs.air_temperature_k,
        inputs.air_speed_m_s,
        inputs.barometric_pressure_pa,
        geometry,
    );

    let (natural_wet_bulb_k, wet_bulb_residual_w_m2, wet_bulb_iterations) =
        solve_wick_temperature(inputs, geometry, e_a, t_boil, true)?;
    let wick_convective_htc_w_m2_k = wick_convective_htc(
        natural_wet_bulb_k,
        inputs.air_temperature_k,
        inputs.air_speed_m_s,
        inputs.barometric_pressure_pa,
        geometry,
    );

    let (psychrometric_wet_bulb_k, psychrometric_residual_w_m2, _) =
        solve_wick_temperature(inputs, geometry, e_a, t_boil, false)?;

    let wbgt_indoor_k = 0.7 * natural_wet_bulb_k + 0.3 * globe_temperature_k;
    if !wbgt_indoor_k.is_finite() {
        return Err(WbgtError::OutOfDomain {
            reason: "non-finite indoor WBGT result",
        });
    }

    Ok(WbgtSolution {
        wbgt_indoor_k,
        natural_wet_bulb_k,
        psychrometric_wet_bulb_k,
        globe_temperature_k,
        dew_point_k,
        ambient_vapor_pressure_pa: e_a,
        globe_convective_htc_w_m2_k,
        wick_convective_htc_w_m2_k,
        globe_residual_w_m2,
        wet_bulb_residual_w_m2,
        psychrometric_residual_w_m2,
        globe_iterations,
        wet_bulb_iterations,
        wick_below_freezing: natural_wet_bulb_k < FREEZING_POINT_WATER_K,
    })
}

fn validate_inputs(inputs: WbgtInputs, geometry: WbgtGeometry) -> Result<(), WbgtError> {
    if !inputs.air_temperature_k.is_finite()
        || inputs.air_temperature_k <= 0.0
        || !(MIN_AIR_TEMPERATURE_K..=MAX_AIR_TEMPERATURE_K).contains(&inputs.air_temperature_k)
    {
        return Err(WbgtError::InvalidAirTemperature {
            temperature_k: inputs.air_temperature_k,
        });
    }
    if !inputs.mean_radiant_temperature_k.is_finite()
        || inputs.mean_radiant_temperature_k <= 0.0
        || !(MIN_MRT_K..=MAX_MRT_K).contains(&inputs.mean_radiant_temperature_k)
    {
        return Err(WbgtError::InvalidMeanRadiantTemperature {
            temperature_k: inputs.mean_radiant_temperature_k,
        });
    }
    if !inputs.relative_humidity.is_finite() || !(0.0..=1.0).contains(&inputs.relative_humidity) {
        return Err(WbgtError::InvalidRelativeHumidity {
            relative_humidity: inputs.relative_humidity,
        });
    }
    if !inputs.air_speed_m_s.is_finite() || inputs.air_speed_m_s < 0.0 {
        return Err(WbgtError::InvalidAirSpeed {
            air_speed_m_s: inputs.air_speed_m_s,
        });
    }
    if !inputs.barometric_pressure_pa.is_finite()
        || !(MIN_PRESSURE_PA..=MAX_PRESSURE_PA).contains(&inputs.barometric_pressure_pa)
    {
        return Err(WbgtError::InvalidBarometricPressure {
            pressure_pa: inputs.barometric_pressure_pa,
        });
    }
    let check_positive = |field: &'static str, value: f64| -> Result<(), WbgtError> {
        if value.is_finite() && value > 0.0 {
            Ok(())
        } else {
            Err(WbgtError::InvalidGeometry { field, value })
        }
    };
    let check_emissivity = |field: &'static str, value: f64| -> Result<(), WbgtError> {
        if value.is_finite() && value > 0.0 && value <= 1.0 {
            Ok(())
        } else {
            Err(WbgtError::InvalidGeometry { field, value })
        }
    };
    check_positive("globe_diameter_m", geometry.globe_diameter_m)?;
    check_emissivity("globe_emissivity", geometry.globe_emissivity)?;
    check_positive("wick_diameter_m", geometry.wick_diameter_m)?;
    check_positive("wick_length_m", geometry.wick_length_m)?;
    check_emissivity("wick_emissivity", geometry.wick_emissivity)?;
    if !geometry.gravity_m_s2.is_finite() || geometry.gravity_m_s2 < 0.0 {
        return Err(WbgtError::InvalidGeometry {
            field: "gravity_m_s2",
            value: geometry.gravity_m_s2,
        });
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct AirProperties {
    rho_kg_m3: f64,
    mu_pa_s: f64,
    cp_j_kg_k: f64,
    k_w_m_k: f64,
    pr: f64,
    sc: f64,
    nu_m2_s: f64,
    alpha_m2_s: f64,
}

fn dry_air_properties(t_film_k: f64, pressure_pa: f64) -> AirProperties {
    let rho = pressure_pa / (DRY_AIR_GAS_CONSTANT_J_KG_K * t_film_k);
    let t_3_2 = t_film_k * det::sqrt(t_film_k);
    // Sutherland dynamic viscosity and thermal conductivity fits for dry air.
    let mu = 1.458e-6 * t_3_2 / (t_film_k + 110.4);
    let dt = t_film_k - 300.0;
    let cp = 1005.0 + 0.05 * dt + 3.0e-4 * dt * dt;
    let k = 2.495e-3 * t_3_2 / (t_film_k + 194.0);
    let nu = mu / rho;
    let alpha = k / (rho * cp);
    let pr = nu / alpha;
    // Binary diffusivity of water vapor in air (Marrero–Mason / Liljegren 2008).
    let d_va = 2.12e-5
        * det::pow(t_film_k / FREEZING_POINT_WATER_K, 1.81)
        * (STANDARD_ATMOSPHERE_PA / pressure_pa);
    let sc = nu / d_va;
    AirProperties {
        rho_kg_m3: rho,
        mu_pa_s: mu,
        cp_j_kg_k: cp,
        k_w_m_k: k,
        pr,
        sc,
        nu_m2_s: nu,
        alpha_m2_s: alpha,
    }
}

/// Latent heat of vaporization of liquid water [J/kg] (NIST fit across 0–150 °C).
fn latent_heat_vaporization_j_kg(temperature_k: f64) -> f64 {
    let t_c = temperature_k - FREEZING_POINT_WATER_K;
    (2500.9 - 2.311 * t_c - 0.00134 * t_c * t_c) * 1000.0
}

fn fourth_power_difference(a: f64, b: f64) -> f64 {
    (a - b) * (a + b) * a.mul_add(a, b * b)
}

fn positive_pow(x: f64, exponent: f64) -> f64 {
    if x <= 0.0 { 0.0 } else { det::pow(x, exponent) }
}

/// Mixed forced (Whitaker 1972) + natural (Churchill 1983) convection HTC for a sphere.
fn globe_convective_htc(
    t_globe_k: f64,
    t_air_k: f64,
    air_speed_m_s: f64,
    pressure_pa: f64,
    geometry: WbgtGeometry,
) -> f64 {
    let t_film = 0.5 * (t_globe_k + t_air_k);
    let air = dry_air_properties(t_film, pressure_pa);
    let d = geometry.globe_diameter_m;

    let re = air.rho_kg_m3 * air_speed_m_s * d / air.mu_pa_s;
    let nu_forced_excess =
        (0.4 * det::sqrt(re) + 0.06 * positive_pow(re, 2.0 / 3.0)) * positive_pow(air.pr, 0.4);

    let ra = geometry.gravity_m_s2 * (t_globe_k - t_air_k).abs() * d * d * d
        / (t_film * air.nu_m2_s * air.alpha_m2_s);
    let pr_factor = positive_pow(1.0 + positive_pow(0.469 / air.pr, 9.0 / 16.0), 4.0 / 9.0);
    let nu_nat_excess = 0.589 * positive_pow(ra, 0.25) / pr_factor;

    let nu_total = 2.0
        + positive_pow(
            nu_forced_excess * nu_forced_excess * nu_forced_excess
                + nu_nat_excess * nu_nat_excess * nu_nat_excess,
            1.0 / 3.0,
        );
    nu_total * air.k_w_m_k / d
}

/// Mixed forced (Liljegren 2008 / Bedingfield–Drew) + natural (Churchill–Chu) HTC for a cylinder.
fn wick_convective_htc(
    t_wick_k: f64,
    t_air_k: f64,
    air_speed_m_s: f64,
    pressure_pa: f64,
    geometry: WbgtGeometry,
) -> f64 {
    let t_film = 0.5 * (t_wick_k + t_air_k);
    let air = dry_air_properties(t_film, pressure_pa);
    let d = geometry.wick_diameter_m;

    let re = air.rho_kg_m3 * air_speed_m_s * d / air.mu_pa_s;
    let nu_forced =
        0.281 * positive_pow(re, 0.6) * positive_pow(air.pr, LILJEGREN_PRANDTL_EXPONENT);

    let ra = geometry.gravity_m_s2 * (t_wick_k - t_air_k).abs() * d * d * d
        / (t_film * air.nu_m2_s * air.alpha_m2_s);
    let pr_factor = positive_pow(1.0 + positive_pow(0.559 / air.pr, 9.0 / 16.0), 8.0 / 27.0);
    let nu_nat_root = 0.60 + 0.387 * positive_pow(ra, 1.0 / 6.0) / pr_factor;
    let nu_nat = nu_nat_root * nu_nat_root;

    let nu_total = positive_pow(
        nu_forced * nu_forced * nu_forced + nu_nat * nu_nat * nu_nat,
        1.0 / 3.0,
    );
    nu_total * air.k_w_m_k / d
}

fn solve_globe_temperature(
    inputs: WbgtInputs,
    geometry: WbgtGeometry,
) -> Result<(f64, f64, usize), WbgtError> {
    if inputs.air_temperature_k.to_bits() == inputs.mean_radiant_temperature_k.to_bits() {
        return Ok((inputs.air_temperature_k, 0.0, 0));
    }
    let residual = |t_g: f64| -> f64 {
        let h_c = globe_convective_htc(
            t_g,
            inputs.air_temperature_k,
            inputs.air_speed_m_s,
            inputs.barometric_pressure_pa,
            geometry,
        );
        let q_conv = h_c * (t_g - inputs.air_temperature_k);
        let q_rad = geometry.globe_emissivity
            * STEFAN_BOLTZMANN_W_M2_K4
            * fourth_power_difference(t_g, inputs.mean_radiant_temperature_k);
        q_conv + q_rad
    };
    let lo = inputs
        .air_temperature_k
        .min(inputs.mean_radiant_temperature_k);
    let hi = inputs
        .air_temperature_k
        .max(inputs.mean_radiant_temperature_k);
    solve_bracketed_root("globe", lo, hi, residual)
}

fn solve_wick_temperature(
    inputs: WbgtInputs,
    geometry: WbgtGeometry,
    e_a: f64,
    t_boil: f64,
    include_radiation: bool,
) -> Result<(f64, f64, usize), WbgtError> {
    let sensor = if include_radiation {
        "natural-wet-bulb"
    } else {
        "psychrometric-wet-bulb"
    };
    let eval = |t_w: f64| -> Result<f64, WbgtError> {
        let e_s = saturation_vapor_pressure_water_pa(t_w)?;
        let denom = inputs.barometric_pressure_pa - e_s;
        if denom <= 0.0 {
            return Err(WbgtError::OutOfDomain {
                reason: "wick temperature reached or exceeded local boiling point",
            });
        }
        let t_film = 0.5 * (t_w + inputs.air_temperature_k);
        let air = dry_air_properties(t_film, inputs.barometric_pressure_pa);
        let h_c = wick_convective_htc(
            t_w,
            inputs.air_temperature_k,
            inputs.air_speed_m_s,
            inputs.barometric_pressure_pa,
            geometry,
        );
        let h_fg = latent_heat_vaporization_j_kg(t_w);
        let lewis_factor = positive_pow(air.pr / air.sc, LILJEGREN_LEWIS_EXPONENT);
        let stefan_log = det::ln((inputs.barometric_pressure_pa - e_a) / denom);
        let q_conv = h_c * (t_w - inputs.air_temperature_k);
        let q_evap =
            h_c * (WATER_AIR_MOLAR_MASS_RATIO * h_fg / air.cp_j_kg_k) * lewis_factor * stefan_log;
        let q_rad = if include_radiation {
            geometry.wick_emissivity
                * STEFAN_BOLTZMANN_W_M2_K4
                * fourth_power_difference(t_w, inputs.mean_radiant_temperature_k)
        } else {
            0.0
        };
        Ok(q_conv + q_rad + q_evap)
    };

    // Exact isothermal saturated equilibrium shortcut.
    if inputs.relative_humidity.to_bits() == 1.0_f64.to_bits()
        && (!include_radiation
            || inputs.air_temperature_k.to_bits() == inputs.mean_radiant_temperature_k.to_bits())
        && inputs.air_temperature_k < t_boil
    {
        return Ok((inputs.air_temperature_k, 0.0, 0));
    }

    // Lower bracket: strictly below T_a and (if radiating) MRT, clamped to correlation floor.
    let mut lo = if include_radiation {
        inputs
            .air_temperature_k
            .min(inputs.mean_radiant_temperature_k)
    } else {
        inputs.air_temperature_k
    }
    .min(t_boil - 1.0)
    .max(185.0);
    let mut f_lo = eval(lo)?;
    if f_lo > 0.0 {
        let mut step = 10.0_f64;
        while f_lo > 0.0 && lo > 180.0 {
            lo = (lo - step).max(180.0);
            f_lo = eval(lo)?;
            step *= 1.5;
        }
        if f_lo > 0.0 {
            return Err(WbgtError::OutOfDomain {
                reason: "wet-bulb temperature falls below 180 K correlation lower bound",
            });
        }
    }

    // Upper bracket: approach local boiling point smoothly until evaporation dominates.
    let mut hi = inputs
        .air_temperature_k
        .max(if include_radiation {
            inputs.mean_radiant_temperature_k
        } else {
            inputs.air_temperature_k
        })
        .min(t_boil - 1.0e-3);
    if hi <= lo {
        hi = t_boil - 1.0e-3;
    }
    let mut f_hi = eval(hi)?;
    if f_hi < 0.0 {
        for margin in [1.0e-4, 1.0e-6, 1.0e-8, 1.0e-10, 1.0e-12] {
            let candidate = t_boil - margin;
            if candidate > lo
                && let Ok(val) = eval(candidate)
            {
                hi = candidate;
                f_hi = val;
                if f_hi >= 0.0 {
                    break;
                }
            }
        }
        if f_hi < 0.0 {
            return Err(WbgtError::OutOfDomain {
                reason: "radiative and convective heat load boils the wet-bulb wick dry",
            });
        }
    }

    solve_bracketed_root_fallible(sensor, lo, f_lo, hi, f_hi, eval)
}

// The wick is liquid throughout. The handbook dew/frost inverse would
// switch to ice, even though the unaspirated wick remains supercooled.
fn invert_saturation_temperature_k(
    vapor_pressure_pa: f64,
    t_upper_k: f64,
) -> Result<f64, WbgtError> {
    let mut lo = 180.0_f64;
    let mut hi = t_upper_k;
    let floor = saturation_vapor_pressure_water_pa(lo)?;
    if vapor_pressure_pa < floor {
        return Err(WbgtError::OutOfDomain {
            reason: "liquid dew point below 180 K correlation lower bound",
        });
    }
    if vapor_pressure_pa == floor {
        return Ok(lo);
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if mid.to_bits() == lo.to_bits() || mid.to_bits() == hi.to_bits() {
            break;
        }
        if saturation_vapor_pressure_water_pa(mid)? < vapor_pressure_pa {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Safeguarded Illinois/bisection root-finder over a verified sign-change bracket.
fn solve_bracketed_root(
    sensor: &'static str,
    lo: f64,
    hi: f64,
    mut f: impl FnMut(f64) -> f64,
) -> Result<(f64, f64, usize), WbgtError> {
    let f_lo = f(lo);
    let f_hi = f(hi);
    solve_bracketed_root_fallible(sensor, lo, f_lo, hi, f_hi, |x| Ok(f(x)))
}

fn solve_bracketed_root_fallible(
    sensor: &'static str,
    mut a: f64,
    mut fa: f64,
    mut b: f64,
    mut fb: f64,
    mut f: impl FnMut(f64) -> Result<f64, WbgtError>,
) -> Result<(f64, f64, usize), WbgtError> {
    if !fa.is_finite() || !fb.is_finite() {
        return Err(WbgtError::OutOfDomain {
            reason: "non-finite energy balance residual on bracket endpoints",
        });
    }
    if fa.abs() <= FLUX_TOLERANCE_W_M2 {
        return Ok((a, fa, 0));
    }
    if fb.abs() <= FLUX_TOLERANCE_W_M2 {
        return Ok((b, fb, 0));
    }
    if fa * fb > 0.0 {
        return Err(WbgtError::OutOfDomain {
            reason: "energy balance residual did not change sign across bracket",
        });
    }

    let mut wa = fa;
    let mut wb = fb;
    let mut last_side: i8 = 0;
    for iter in 1..=MAX_SOLVER_ITERATIONS {
        let mid = 0.5 * (a + b);
        if (b - a) <= TEMP_TOLERANCE_K
            || mid.to_bits() == a.to_bits()
            || mid.to_bits() == b.to_bits()
        {
            let f_mid = f(mid)?;
            return Ok((mid, f_mid, iter));
        }

        let denom = wb - wa;
        let secant = if denom.is_finite() && denom.abs() > 0.0 {
            b - wb * (b - a) / denom
        } else {
            mid
        };
        let margin = 0.05 * (b - a);
        let x = if iter.is_multiple_of(4)
            || !secant.is_finite()
            || secant <= a + margin
            || secant >= b - margin
        {
            mid
        } else {
            secant
        };

        let fx = f(x)?;
        if !fx.is_finite() {
            return Err(WbgtError::OutOfDomain {
                reason: "non-finite energy balance residual during iteration",
            });
        }
        if fx.abs() <= FLUX_TOLERANCE_W_M2 {
            return Ok((x, fx, iter));
        }

        if (fa < 0.0 && fx < 0.0) || (fa > 0.0 && fx > 0.0) {
            a = x;
            fa = fx;
            wa = fx;
            if last_side == -1 {
                wb *= 0.5;
            } else {
                wb = fb;
            }
            last_side = -1;
        } else {
            b = x;
            fb = fx;
            wb = fx;
            if last_side == 1 {
                wa *= 0.5;
            } else {
                wa = fa;
            }
            last_side = 1;
        }
    }

    let best = 0.5 * (a + b);
    let residual = f(best)?;
    if residual.abs() <= 1.0e-6 {
        Ok((best, residual, MAX_SOLVER_ITERATIONS))
    } else {
        Err(WbgtError::NonConverged {
            sensor,
            residual_w_m2: residual,
        })
    }
}
