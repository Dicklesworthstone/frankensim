//! Weather-driven single-zone infiltration from measured leakage.
//!
//! This is the empirical AIM-2 flow-coefficient formulation documented by
//! EnergyPlus 26.2, based on Walker and Wilson (1998). It estimates outdoor
//! volume entering a small residential building. It does not solve zone
//! pressure, mechanical ventilation interaction, or multizone flow.
//!
//! Q = f C sqrt[(Cs |Ti-To|^n)^2 + (Cw (s v_local)^(2n))^2].
//!
//! Coefficients for the effective-leakage-area model are NOT interchangeable
//! with these coefficients. The residential table constructor fixes n = 0.67;
//! a measured different exponent needs coefficients applicable to that exponent.
//! Every card has an explicit source and caller-declared weather support.
//! Its scalar evaluation is bounded, allocation-free and uses fs_math::det.
//! Sources:
//! - https://energyplus.readthedocs.io/en/v26.2.0/guides/input-output-reference/1.17-group-airflow.html
//! - https://energyplus.readthedocs.io/en/v26.2.0/guides/engineering-reference/3.5-outside-surface-heat-balance.html

use super::PowerLawFit;
use core::fmt;
use fs_math::det;

/// Stable identity of the published correlation; its authority is empirical.
pub const MODEL_ID: &str = "empirical_correlation:aim2-flow-coefficient";
/// Source of the residential coefficient and shelter tables.
pub const RESIDENTIAL_SOURCE: &str =
    "EnergyPlus-26.2:ZoneInfiltration:FlowCoefficient:ASHRAE-2005-enhanced-tables";

/// Invalid input or a request outside the authored correlation support.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeatherLeakageError {
    /// A coefficient, exponent, source identity or declared support is invalid.
    InvalidCard,
    /// Weather, schedule or air density is not physically admissible.
    InvalidInput,
    /// Temperature difference or local wind exceeds the declared card support.
    OutsideWeatherSupport,
    /// A wind sensor height is outside the selected terrain boundary layer.
    OutsideWindProfile,
    /// The requested flow or conversion cannot be represented.
    Unrepresentable,
}

impl fmt::Display for WeatherLeakageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidCard => "invalid AIM-2 coefficients, source or weather support",
            Self::InvalidInput => {
                "weather, schedule and density must be finite and physically admissible"
            }
            Self::OutsideWeatherSupport => "weather exceeds the authored AIM-2 support",
            Self::OutsideWindProfile => "wind height must lie inside its terrain boundary layer",
            Self::Unrepresentable => "weather infiltration or mass conversion is unrepresentable",
        })
    }
}
impl std::error::Error for WeatherLeakageError {}

/// Declared support of this particular building's empirical calibration.
/// These limits are supplied by the caller; they are not an accuracy guarantee.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeatherSupport {
    /// Largest admitted absolute indoor/outdoor temperature difference [K].
    pub max_temperature_difference_k: f64,
    /// Largest admitted local wind speed before applying shelter [m/s].
    pub max_local_wind_m_s: f64,
}

/// Flow-coefficient factors with their exponent-dependent SI units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aim2Coefficients {
    /// Stack factor [(Pa/K)^n].
    pub stack: f64,
    /// Wind factor [(Pa s^2/m^2)^n].
    pub wind: f64,
    /// Dimensionless shelter multiplier of local wind speed, applied once.
    pub shelter: f64,
}

/// Height classes represented by the published residential table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HouseHeight {
    /// One storey.
    One,
    /// Two storeys.
    Two,
    /// Three storeys.
    Three,
}

/// Foundation classes represented by the published wind table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Foundation {
    /// Basement or slab-on-grade.
    BasementOrSlab,
    /// Crawlspace.
    Crawlspace,
}

/// Published local shielding categories, distinct from terrain roughness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shelter {
    /// No local shielding.
    Unobstructed,
    /// Isolated rural house.
    Rural,
    /// Other buildings across a street.
    AcrossStreet,
    /// Urban buildings on larger lots.
    Urban,
    /// Immediately adjacent buildings.
    Adjacent,
}

impl Aim2Coefficients {
    /// ASHRAE enhanced-model tables as reproduced in EnergyPlus 26.2.
    /// The associated residential card uses the table's nominal n = 0.67.
    #[must_use]
    pub fn residential(
        height: HouseHeight,
        foundation: Foundation,
        flue: bool,
        shelter: Shelter,
    ) -> Self {
        let h = match height {
            HouseHeight::One => 0,
            HouseHeight::Two => 1,
            HouseHeight::Three => 2,
        };
        let s = match shelter {
            Shelter::Unobstructed => 0,
            Shelter::Rural => 1,
            Shelter::AcrossStreet => 2,
            Shelter::Urban => 3,
            Shelter::Adjacent => 4,
        };
        let stack = if flue {
            [0.069, 0.089, 0.107][h]
        } else {
            [0.054, 0.078, 0.098][h]
        };
        let wind = match (foundation, flue) {
            (Foundation::BasementOrSlab, true) => [0.142, 0.156, 0.167][h],
            (Foundation::BasementOrSlab, false) => [0.156, 0.170, 0.170][h],
            (Foundation::Crawlspace, true) => [0.128, 0.142, 0.154][h],
            (Foundation::Crawlspace, false) => [0.128, 0.142, 0.151][h],
        };
        let shelter = if flue {
            [
                [1.10, 1.07, 1.06],
                [1.02, 0.98, 0.97],
                [0.86, 0.81, 0.79],
                [0.70, 0.64, 0.61],
                [0.54, 0.47, 0.43],
            ][s][h]
        } else {
            [1.0, 0.9, 0.7, 0.5, 0.3][s]
        };
        Self {
            stack,
            wind,
            shelter,
        }
    }
}

/// Immutable, sourced empirical weather model. C is in m^3/(s Pa^n).
#[derive(Clone, Debug, PartialEq)]
pub struct Aim2Card {
    c: f64,
    n: f64,
    coefficients: Aim2Coefficients,
    support: WeatherSupport,
    source: String,
    fit: Option<PowerLawFit>,
}

impl Aim2Card {
    /// Admit explicitly sourced coefficients for the supplied pressure exponent.
    /// C may be zero for a declared sealed envelope. No uncertainty is invented.
    pub fn new(
        c: f64,
        n: f64,
        coefficients: Aim2Coefficients,
        support: WeatherSupport,
        source: impl Into<String>,
    ) -> Result<Self, WeatherLeakageError> {
        let source = source.into();
        if !nonnegative(c)
            || !n.is_finite()
            || !(0.5..=1.0).contains(&n)
            || !nonnegative(coefficients.stack)
            || !nonnegative(coefficients.wind)
            || !nonnegative(coefficients.shelter)
            || !positive(support.max_temperature_difference_k)
            || !positive(support.max_local_wind_m_s)
            || source.trim().is_empty()
        {
            return Err(WeatherLeakageError::InvalidCard);
        }
        Ok(Self {
            c,
            n,
            coefficients,
            support,
            source,
            fit: None,
        })
    }

    /// Retain the original shared blower-door regression, without refitting.
    /// The supplied stack/wind coefficients must apply to the measured n.
    /// The fit and coefficient calibration must apply to the requested outdoor
    /// volume basis. This method does not correct standard-to-actual volume,
    /// air density or viscosity as weather changes.
    /// Regression error bars are retained; they are not weather-model error bars.
    pub fn from_fit(
        fit: PowerLawFit,
        coefficients: Aim2Coefficients,
        support: WeatherSupport,
        source: impl Into<String>,
    ) -> Result<Self, WeatherLeakageError> {
        let mut card = Self::new(fit.c, fit.n, coefficients, support, source)?;
        card.fit = Some(fit);
        Ok(card)
    }

    /// Use the published low-rise residential tables at nominal n = 0.67.
    pub fn residential(
        c: f64,
        height: HouseHeight,
        foundation: Foundation,
        flue: bool,
        shelter: Shelter,
        support: WeatherSupport,
    ) -> Result<Self, WeatherLeakageError> {
        Self::new(
            c,
            0.67,
            Aim2Coefficients::residential(height, foundation, flue, shelter),
            support,
            RESIDENTIAL_SOURCE,
        )
    }

    /// Original coefficient in m^3/(s Pa^n).
    #[must_use]
    pub const fn flow_coefficient(&self) -> f64 {
        self.c
    }
    /// Original pressure exponent.
    #[must_use]
    pub const fn pressure_exponent(&self) -> f64 {
        self.n
    }
    /// Admitted stack, wind and shelter coefficients.
    #[must_use]
    pub const fn coefficients(&self) -> Aim2Coefficients {
        self.coefficients
    }
    /// Declared calibration support.
    #[must_use]
    pub const fn support(&self) -> WeatherSupport {
        self.support
    }
    /// Authored bibliographic or calibration record identity.
    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }
    /// Original measured regression when the card was made from one.
    #[must_use]
    pub fn measurement_fit(&self) -> Option<&PowerLawFit> {
        self.fit.as_ref()
    }

    /// Evaluate nonnegative outdoor infiltration, on the outdoor volume basis.
    /// A schedule fraction is a scalar multiplier, not a pressure or opening law.
    pub fn evaluate(&self, weather: Weather) -> Result<InfiltrationFlow, WeatherLeakageError> {
        if !positive(weather.indoor_temperature_k)
            || !positive(weather.outdoor_temperature_k)
            || !nonnegative(weather.local_wind_m_s)
            || !weather.schedule_fraction.is_finite()
            || !(0.0..=1.0).contains(&weather.schedule_fraction)
        {
            return Err(WeatherLeakageError::InvalidInput);
        }
        let dt = (weather.indoor_temperature_k - weather.outdoor_temperature_k).abs();
        if dt > self.support.max_temperature_difference_k
            || weather.local_wind_m_s > self.support.max_local_wind_m_s
        {
            return Err(WeatherLeakageError::OutsideWeatherSupport);
        }
        let scale = self.c * weather.schedule_fraction;
        if self.c == 0.0 || weather.schedule_fraction == 0.0 {
            return Ok(InfiltrationFlow {
                volume_m3_s: 0.0,
                stack_only_m3_s: 0.0,
                wind_only_m3_s: 0.0,
            });
        }
        if scale == 0.0 {
            return Err(WeatherLeakageError::Unrepresentable);
        }
        let stack = term(scale, self.coefficients.stack, dt, self.n);
        let wind = term(
            scale,
            self.coefficients.wind,
            self.coefficients.shelter * weather.local_wind_m_s,
            2.0 * self.n,
        );
        let hi = stack.max(wind);
        let lo = stack.min(wind);
        let volume = if hi == 0.0 {
            0.0
        } else {
            hi * det::sqrt(1.0 + (lo / hi) * (lo / hi))
        };
        if !nonnegative(stack) || !nonnegative(wind) || !nonnegative(volume) {
            return Err(WeatherLeakageError::Unrepresentable);
        }
        Ok(InfiltrationFlow {
            volume_m3_s: volume,
            stack_only_m3_s: stack,
            wind_only_m3_s: wind,
        })
    }
}

/// Conditions at the building; meteorological wind is converted separately.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weather {
    /// Zone air dry-bulb temperature [K].
    pub indoor_temperature_k: f64,
    /// Local outdoor dry-bulb temperature [K].
    pub outdoor_temperature_k: f64,
    /// Unsheltered local wind at the declared building height [m/s].
    pub local_wind_m_s: f64,
    /// Multiplicative schedule fraction in [0, 1].
    pub schedule_fraction: f64,
}

/// Empirical infiltration and the two isolated driving contributions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InfiltrationFlow {
    /// Outdoor volume entering the zone [m^3/s].
    pub volume_m3_s: f64,
    /// Infiltration if wind were zero, including the schedule [m^3/s].
    pub stack_only_m3_s: f64,
    /// Infiltration if temperatures were equal, including the schedule [m^3/s].
    pub wind_only_m3_s: f64,
}

/// Equal incoming/outgoing mass rates for a caller choosing a balanced zone.
/// This does not determine pressure, moisture or enthalpy; use actual donor
/// properties in the existing transport owner for those quantities.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BalancedExchange {
    /// Incoming outdoor volume [m^3/s].
    pub incoming_volume_m3_s: f64,
    /// Outgoing indoor volume [m^3/s], generally different from incoming volume.
    pub outgoing_volume_m3_s: f64,
    /// Magnitude of both incoming and outgoing mass flow [kg/s].
    pub mass_kg_s: f64,
}

impl InfiltrationFlow {
    /// Convert outdoor volume with the outdoor density and conserve total mass.
    pub fn balanced_exchange(
        &self,
        outdoor_density_kg_m3: f64,
        indoor_density_kg_m3: f64,
    ) -> Result<BalancedExchange, WeatherLeakageError> {
        if !nonnegative(self.volume_m3_s)
            || !positive(outdoor_density_kg_m3)
            || !positive(indoor_density_kg_m3)
        {
            return Err(WeatherLeakageError::InvalidInput);
        }
        let mass = self.volume_m3_s * outdoor_density_kg_m3;
        let outgoing = mass / indoor_density_kg_m3;
        if !nonnegative(mass)
            || !nonnegative(outgoing)
            || (self.volume_m3_s > 0.0 && (mass == 0.0 || outgoing == 0.0))
        {
            return Err(WeatherLeakageError::Unrepresentable);
        }
        Ok(BalancedExchange {
            incoming_volume_m3_s: self.volume_m3_s,
            outgoing_volume_m3_s: outgoing,
            mass_kg_s: mass,
        })
    }
}

/// Terrain profile coefficients from the ASHRAE/EnergyPlus local-wind model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Terrain {
    /// Flat open country: exponent 0.14, boundary layer 270 m.
    OpenCountry,
    /// Rough wooded country: exponent 0.22, boundary layer 370 m.
    WoodedCountry,
    /// Towns and cities: exponent 0.33, boundary layer 460 m.
    TownOrCity,
    /// Ocean exposure: exponent 0.10, boundary layer 210 m.
    Ocean,
    /// Urban, industrial or forest: exponent 0.22, boundary layer 370 m.
    UrbanIndustrialForest,
}
impl Terrain {
    /// Power-law exponent and boundary-layer height [m].
    #[must_use]
    pub const fn coefficients(self) -> (f64, f64) {
        match self {
            Self::OpenCountry => (0.14, 270.0),
            Self::WoodedCountry | Self::UrbanIndustrialForest => (0.22, 370.0),
            Self::TownOrCity => (0.33, 460.0),
            Self::Ocean => (0.10, 210.0),
        }
    }
}

/// Convert an unsheltered station wind to an unsheltered local building wind.
/// Shelter is subsequently applied exactly once by Aim2Card::evaluate.
pub fn local_wind_speed(
    station_wind_m_s: f64,
    station_height_m: f64,
    station_terrain: Terrain,
    local_height_m: f64,
    local_terrain: Terrain,
) -> Result<f64, WeatherLeakageError> {
    if !nonnegative(station_wind_m_s) || !positive(station_height_m) || !nonnegative(local_height_m)
    {
        return Err(WeatherLeakageError::InvalidInput);
    }
    let (am, dm) = station_terrain.coefficients();
    let (a, d) = local_terrain.coefficients();
    if station_height_m > dm || local_height_m > d {
        return Err(WeatherLeakageError::OutsideWindProfile);
    }
    if station_wind_m_s == 0.0 || local_height_m == 0.0 {
        return Ok(0.0);
    }
    if station_height_m == local_height_m && station_terrain == local_terrain {
        return Ok(station_wind_m_s);
    }
    let result = station_wind_m_s
        * det::exp(am * det::ln(dm / station_height_m) + a * det::ln(local_height_m / d));
    if !positive(result) {
        return Err(WeatherLeakageError::Unrepresentable);
    }
    Ok(result)
}

fn term(scale: f64, factor: f64, value: f64, exponent: f64) -> f64 {
    if factor == 0.0 || value == 0.0 {
        return 0.0;
    }
    det::exp(det::ln(scale) + det::ln(factor) + exponent * det::ln(value))
}
fn nonnegative(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}
fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}
