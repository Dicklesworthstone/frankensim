//! Handbook ideal-gas psychrometrics on a kilogram-of-dry-air basis.
//!
//! The saturation equations are Hyland–Wexler as given in ASHRAE Handbook—
//! Fundamentals (2017), chapter 1, equations 5 and 6. The ice and liquid
//! equations meet at the water triple point. Enthalpy uses 0 °C dry air and
//! liquid water as its references; the model has unit enhancement factor.
//!
//! Use [`state`] to admit dry-bulb temperature and a second measurement, or an
//! enthalpy/humidity-ratio pair. [`MoistAirState::dew_point`] and [`wet_bulb`]
//! invert the same saturation curve. A dry state has zero water content and
//! no finite dew point. Positive vapor pressures below the correlation's cold
//! endpoint give an explicit domain error when a dew point is requested.

use core::fmt;
use fs_math::det;

mod mix;
pub use mix::{MixResult, mix};

/// Select the thermodynamic formulation for every state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Ideal mixture and handbook saturation over ice and water.
    IdealGasHw,
    /// Real-gas RP-1485 model, reserved for UP-30.
    Rp1485,
}

/// Input pair, in the indicated order. Temperatures are K, h is J/kg dry air,
/// W is kg vapor/kg dry air and Phi is a fraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spec {
    /// Dry bulb and humidity ratio.
    TW,
    /// Dry bulb and relative humidity.
    TPhi,
    /// Dry bulb and wet bulb.
    TTwb,
    /// Dry bulb and dew or frost point.
    TTdp,
    /// Dry bulb and specific enthalpy.
    TH,
    /// Specific enthalpy and humidity ratio.
    HW,
    /// Humidity ratio and dew point. Refused as dependent at fixed pressure.
    WTdp,
    /// Specific enthalpy and wet bulb. Refused as ill-conditioned.
    HTwb,
}

/// A failed model selection, physical admission or inverse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PsyError {
    /// Real-gas RP-1485 mode is not yet available (reserved for UP-30).
    Rp1485Unavailable,
    /// Two moist-air states were built with different formulations.
    ModeMismatch,
    /// Isobaric mixing received inlet states at different pressures.
    PressureMismatch,
    /// Dry-air mass flows were non-finite, negative, or both zero.
    InvalidMassFlow,
    /// An input coordinate or derived thermodynamic quantity was not finite.
    NonFinite,
    /// A coordinate lies outside the physical or handbook correlation domain.
    OutsideDomain,
    /// Vapor content exceeds saturation at the given dry-bulb temperature.
    Supersaturated,
    /// Humidity ratio and dew point are dependent at fixed pressure.
    DependentPair,
    /// Enthalpy and wet bulb are ill-conditioned, or mixing could not close energy.
    IllConditionedPair,
}
impl fmt::Display for PsyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::Rp1485Unavailable => "RP-1485 moist-air model requires UP-30",
            Self::ModeMismatch => "moist-air states use different formulations",
            Self::PressureMismatch => "isobaric mixing requires equal pressures",
            Self::InvalidMassFlow => "dry-air mass flows must be finite, nonnegative and have positive total",
            Self::NonFinite => "psychrometric input or result is not finite",
            Self::OutsideDomain => "state is outside the physical or handbook correlation domain",
            Self::Supersaturated => "vapor content exceeds saturation at this dry-bulb temperature",
            Self::DependentPair => "humidity ratio and dew point both determine vapor pressure",
            Self::IllConditionedPair => "enthalpy and wet bulb do not robustly determine a state",
        };
        f.write_str(message)
    }
}
impl std::error::Error for PsyError {}

const MIN_T_K: f64 = 173.15;
const MAX_T_K: f64 = 473.15;
const TRIPLE_POINT_K: f64 = 273.16;
/// Liquid/ice phase boundary used by the handbook condensate reference [K].
pub const FREEZING_K: f64 = 273.15;
const MOLAR_MASS_RATIO: f64 = 0.621945;
const R_DRY_AIR: f64 = 287.042;
const CP_DRY: f64 = 1006.0;
const CP_VAPOR: f64 = 1860.0;
const HANDBOOK_FUSION_J_KG: f64 = 329_000.0;
const H_VAPOR_ZERO_C: f64 = 2_501_000.0;

/// A single gas-phase state with all extensive properties per kg of dry air.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct MoistAirState {
    /// Thermodynamic formulation used to construct this state.
    pub mode: Mode,
    /// Total barometric pressure [Pa].
    pub pressure_pa: f64,
    /// Dry-bulb temperature [K].
    pub temperature_k: f64,
    /// Humidity ratio [kg water vapor / kg dry air].
    pub humidity_ratio: f64,
    /// Relative humidity fraction in `[0, 1]`.
    pub relative_humidity: f64,
    /// Specific enthalpy on the 0 °C dry-air/liquid-water datum [J / kg dry air].
    pub enthalpy_j_per_kg_dry_air: f64,
    /// Specific volume per unit dry air [m³ / kg dry air].
    pub specific_volume_m3_per_kg_dry_air: f64,
    /// Water-vapor partial pressure [Pa].
    pub vapor_pressure_pa: f64,
}

fn admit_mode(mode: Mode) -> Result<(), PsyError> {
    match mode {
        Mode::IdealGasHw => Ok(()),
        Mode::Rp1485 => Err(PsyError::Rp1485Unavailable),
    }
}

/// Saturation vapor pressure [Pa] on the handbook ice or liquid branch, 173.15–473.15 K.
pub fn saturation_pressure(t_k: f64) -> Result<f64, PsyError> {
    if !t_k.is_finite() {
        return Err(PsyError::NonFinite);
    }
    if !(MIN_T_K..=MAX_T_K).contains(&t_k) {
        return Err(PsyError::OutsideDomain);
    }
    let t = t_k;
    let log_p = if t <= TRIPLE_POINT_K {
        -5674.5359 / t + 6.3925247
            + t * (-0.009677843 + t * (6.2215701e-7 + t * (2.0747825e-9 - t * 9.484024e-13)))
            + 4.1635019 * det::ln(t)
    } else {
        -5800.2206 / t + 1.3914993
            + t * (-0.048640239 + t * (4.1764768e-5 - t * 1.4452093e-8))
            + 6.5459673 * det::ln(t)
    };
    Ok(det::exp(log_p))
}

fn humidity_ratio(p: f64, pv: f64) -> Result<f64, PsyError> {
    if !p.is_finite() || !pv.is_finite() {
        return Err(PsyError::NonFinite);
    }
    if p <= 0.0 || pv < 0.0 || pv >= p {
        return Err(PsyError::OutsideDomain);
    }
    Ok(MOLAR_MASS_RATIO * (pv / (p - pv)))
}

fn enthalpy(t_k: f64, w: f64) -> f64 {
    let t_c = t_k - FREEZING_K;
    CP_DRY * t_c + w * (H_VAPOR_ZERO_C + CP_VAPOR * t_c)
}

// Enthalpy of the condensate feeding a liquid or ice wick, on the same reference.
// The wet-bulb energy balance is h(T,W) + (Ws-W) h_cond = h(Twb,Ws).
fn wick_h(t_k: f64) -> f64 {
    let t = t_k - FREEZING_K;
    if t >= 0.0 { 4186.0 * t } else { -HANDBOOK_FUSION_J_KG + 2100.0 * t }
}

/// Caloric evaluation of the same handbook gas mixture used by [state].
///
/// This struct is not an admitted moist-air state. Its pressure-independent
/// caloric relation also supplies intermediate, possibly supersaturated trial
/// iterates to transport solvers. Final phase admission remains [state].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GasCaloricProperties {
    /// Specific enthalpy on the handbook 0 °C datum [J / kg dry air].
    pub enthalpy_j_per_kg_dry_air: f64,
    /// Constant-`W` isobaric heat capacity [J / (kg dry air · K)].
    pub heat_capacity_j_per_kg_dry_air_k: f64,
}

/// Evaluate handbook gas enthalpy and Cp without imposing phase equilibrium.
/// This reuses the canonical coefficients and enthalpy datum; it does not
/// provide an alternative saturation or moist-air formulation.
pub fn gas_caloric_properties(
    mode: Mode,
    temperature_k: f64,
    humidity_ratio: f64,
) -> Result<GasCaloricProperties, PsyError> {
    admit_mode(mode)?;
    if !temperature_k.is_finite() || !humidity_ratio.is_finite() {
        return Err(PsyError::NonFinite);
    }
    if !(MIN_T_K..=MAX_T_K).contains(&temperature_k) || humidity_ratio < 0.0 {
        return Err(PsyError::OutsideDomain);
    }
    let h = enthalpy(temperature_k, humidity_ratio);
    let cp = CP_DRY + CP_VAPOR * humidity_ratio;
    if !h.is_finite() || !cp.is_finite() {
        return Err(PsyError::NonFinite);
    }
    Ok(GasCaloricProperties {
        enthalpy_j_per_kg_dry_air: h,
        heat_capacity_j_per_kg_dry_air_k: cp,
    })
}

/// Invert only the canonical gas caloric relation [K], for numerical trial
/// iterates. Use [state] with [Spec::HW] to admit a physical gas state.
pub fn gas_caloric_temperature(
    mode: Mode,
    h_j_per_kg_dry_air: f64,
    humidity_ratio: f64,
) -> Result<f64, PsyError> {
    admit_mode(mode)?;
    let (h, w) = (h_j_per_kg_dry_air, humidity_ratio);
    if !h.is_finite() || !w.is_finite() {
        return Err(PsyError::NonFinite);
    }
    if w < 0.0 {
        return Err(PsyError::OutsideDomain);
    }
    let cp = CP_DRY + CP_VAPOR * w;
    let t = FREEZING_K + (h - w * H_VAPOR_ZERO_C) / cp;
    let error = 8.0 * f64::EPSILON * (FREEZING_K + h.abs() / cp + H_VAPOR_ZERO_C * (w / cp));
    if !t.is_finite() || !cp.is_finite() || !error.is_finite() {
        return Err(PsyError::NonFinite);
    }
    if t < MIN_T_K - error || t > MAX_T_K + error {
        return Err(PsyError::OutsideDomain);
    }
    Ok(t.clamp(MIN_T_K, MAX_T_K))
}

/// Condensate enthalpy [J/kg water] on the same handbook reference as [state].
/// Above freezing this is liquid water; below freezing it is the ice-wick
/// closure used by [wet_bulb] and [mix]. Its effective 329 kJ/kg ice intercept
/// reproduces the handbook psychrometric equations, rather than an IF97/ice
/// material model.
pub fn condensate_enthalpy(mode: Mode, temperature_k: f64) -> Result<f64, PsyError> {
    admit_mode(mode)?;
    if !temperature_k.is_finite() {
        return Err(PsyError::NonFinite);
    }
    if !(MIN_T_K..=MAX_T_K).contains(&temperature_k) {
        return Err(PsyError::OutsideDomain);
    }
    Ok(wick_h(temperature_k))
}

fn from_wet_bulb(p: f64, dry: f64, wet: f64, ps_wet: f64) -> Result<f64, PsyError> {
    if wet > dry {
        return Err(PsyError::OutsideDomain);
    }
    let ws = humidity_ratio(p, ps_wet)?;
    if wet == dry {
        return Ok(ws);
    }
    let hw = wick_h(wet);
    let wet_latent = H_VAPOR_ZERO_C + CP_VAPOR * (wet - FREEZING_K) - hw;
    let dry_latent = H_VAPOR_ZERO_C + CP_VAPOR * (dry - FREEZING_K) - hw;
    Ok((wet_latent * ws - CP_DRY * (dry - wet)) / dry_latent)
}

// Subtracting the vapor reference enthalpy can lose a few ulps of temperature
// near saturation. Adjust only inside the (h,W) inverse's roundoff bound, so
// the returned (T,W) also passes direct admission in wet-bulb and mixing calls.
fn temperature_from_hw(p: f64, h: f64, w: f64) -> Result<f64, PsyError> {
    if w < 0.0 {
        return Err(PsyError::OutsideDomain);
    }
    let cp = CP_DRY + CP_VAPOR * w;
    let mut t = FREEZING_K + (h - w * H_VAPOR_ZERO_C) / cp;
    let error = 8.0 * f64::EPSILON
        * (FREEZING_K + h.abs() / cp + H_VAPOR_ZERO_C * (w / cp));
    if !t.is_finite() || !error.is_finite() || t < MIN_T_K - error || t > MAX_T_K + error {
        return Err(PsyError::OutsideDomain);
    }
    t = t.clamp(MIN_T_K, MAX_T_K);
    let ps = saturation_pressure(t)?;
    if ps >= p || w <= humidity_ratio(p, ps)? {
        return Ok(t);
    }
    let (mut lo, mut hi) = (t, (t + error).min(MAX_T_K));
    let ps_hi = saturation_pressure(hi)?;
    if ps_hi < p && w > humidity_ratio(p, ps_hi)? {
        return Err(PsyError::Supersaturated);
    }
    for _ in 0..64 {
        let mid = lo.midpoint(hi);
        if mid == lo || mid == hi {
            break;
        }
        let ps_mid = saturation_pressure(mid)?;
        if ps_mid >= p || humidity_ratio(p, ps_mid)? >= w {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Ok(hi)
}

/// Resolve one independent input pair. Supersaturated gas, dependent pairs
/// and the pending real-gas mode return a typed error.
pub fn state(mode: Mode, p_pa: f64, a: f64, b: f64, spec: Spec) -> Result<MoistAirState, PsyError> {
    admit_mode(mode)?;
    if ![p_pa, a, b].iter().all(|v| v.is_finite()) {
        return Err(PsyError::NonFinite);
    }
    if p_pa <= 0.0 {
        return Err(PsyError::OutsideDomain);
    }
    let t = match spec {
        Spec::HW => temperature_from_hw(p_pa, a, b)?,
        Spec::WTdp => return Err(PsyError::DependentPair),
        Spec::HTwb => return Err(PsyError::IllConditionedPair),
        _ => a,
    };
    let ps = saturation_pressure(t)?;
    let w = match spec {
        Spec::TW | Spec::HW => b,
        Spec::TPhi => {
            if !(0.0..=1.0).contains(&b) {
                return Err(if b > 1.0 { PsyError::Supersaturated } else { PsyError::OutsideDomain });
            }
            humidity_ratio(p_pa, b * ps)?
        }
        Spec::TTdp => {
            if b > a {
                return Err(PsyError::Supersaturated);
            }
            humidity_ratio(p_pa, saturation_pressure(b)?)?
        }
        Spec::TTwb => from_wet_bulb(p_pa, a, b, saturation_pressure(b)?)?,
        Spec::TH => {
            let inferred = (b - enthalpy(t, 0.0)) / (H_VAPOR_ZERO_C + CP_VAPOR * (t - FREEZING_K));
            if ps < p_pa {
                let ws = humidity_ratio(p_pa, ps)?;
                let saturated_h = enthalpy(t, ws);
                if b > saturated_h {
                    return Err(PsyError::Supersaturated);
                }
                if b == saturated_h { ws } else { inferred.min(ws) }
            } else { inferred }
        },
        Spec::WTdp => return Err(PsyError::DependentPair),
        Spec::HTwb => return Err(PsyError::IllConditionedPair),
    };
    if !w.is_finite() || w < 0.0 {
        return Err(PsyError::OutsideDomain);
    }
    let saturated = if ps < p_pa {
        let ws = humidity_ratio(p_pa, ps)?;
        if w > ws { return Err(PsyError::Supersaturated); }
        w == ws
    } else { false };
    let pv = p_pa * (w / (MOLAR_MASS_RATIO + w));
    let h = enthalpy(t, w);
    let v = (R_DRY_AIR * t / p_pa) * (1.0 + w / MOLAR_MASS_RATIO);
    if !h.is_finite() || !v.is_finite() || v <= 0.0 || pv >= p_pa {
        return Err(PsyError::OutsideDomain);
    }
    Ok(MoistAirState {
        mode,
        pressure_pa: p_pa,
        temperature_k: t,
        humidity_ratio: w,
        relative_humidity: if saturated { 1.0 } else { (pv / ps).min(1.0) },
        enthalpy_j_per_kg_dry_air: h,
        specific_volume_m3_per_kg_dry_air: v,
        vapor_pressure_pa: pv,
    })
}

impl MoistAirState {
    /// Constant-W heat capacity [J/(kg dry air K)] of an admitted state.
    pub fn heat_capacity_j_per_kg_dry_air_k(&self) -> Result<f64, PsyError> {
        let admitted = state(
            self.mode,
            self.pressure_pa,
            self.temperature_k,
            self.humidity_ratio,
            Spec::TW,
        )?;
        Ok(gas_caloric_properties(
            admitted.mode,
            admitted.temperature_k,
            admitted.humidity_ratio,
        )?
        .heat_capacity_j_per_kg_dry_air_k)
    }

    /// Dew/frost point [K]. Completely dry air has no finite dew point.
    /// A positive vapor pressure below the handbook range refuses extrapolation.
    /// Re-admits from primary `(mode, pressure_pa, temperature_k, humidity_ratio)`
    /// so mutated public fields cannot bypass domain checks.
    pub fn dew_point(&self) -> Result<Option<f64>, PsyError> {
        let admitted = state(
            self.mode,
            self.pressure_pa,
            self.temperature_k,
            self.humidity_ratio,
            Spec::TW,
        )?;
        admitted.dew_point_admitted()
    }

    fn dew_point_admitted(&self) -> Result<Option<f64>, PsyError> {
        if self.humidity_ratio == 0.0 { return Ok(None); }
        let (mut lo, mut hi) = (MIN_T_K, self.temperature_k);
        if self.relative_humidity == 1.0 { return Ok(Some(hi)); }
        // Test the correlation endpoint in the same humidity coordinate that
        // state() admitted. Converting W back to vapor pressure can round a
        // measured dew point at the cold endpoint just below that endpoint.
        let min_w = humidity_ratio(self.pressure_pa, saturation_pressure(lo)?)?;
        if self.humidity_ratio < min_w {
            return Err(PsyError::OutsideDomain);
        }
        if self.humidity_ratio == min_w {
            return Ok(Some(lo));
        }
        for _ in 0..64 {
            let mid = lo.midpoint(hi);
            if mid == lo || mid == hi { break; }
            if saturation_pressure(mid)? < self.vapor_pressure_pa { lo = mid; } else { hi = mid; }
        }
        Ok(Some(lo.midpoint(hi)))
    }

    /// Thermodynamic wet bulb [K] for this state.
    pub fn wet_bulb(&self) -> Result<f64, PsyError> {
        wet_bulb(self.mode, self.pressure_pa, self.temperature_k, self.humidity_ratio)
    }
}

/// Solve the handbook adiabatic saturation balance, including the ice-wick
/// branch below freezing. The dew point brackets the inverse when available.
pub fn wet_bulb(mode: Mode, p_pa: f64, t_k: f64, w: f64) -> Result<f64, PsyError> {
    let air = state(mode, p_pa, t_k, w, Spec::TW)?;
    if air.relative_humidity == 1.0 { return Ok(t_k); }
    let mut lo = match air.dew_point_admitted() {
        Ok(Some(t)) => t,
        Ok(None) | Err(PsyError::OutsideDomain) => MIN_T_K,
        Err(e) => return Err(e),
    };
    if from_wet_bulb(p_pa, t_k, MIN_T_K, saturation_pressure(MIN_T_K)?)? > w {
        return Err(PsyError::OutsideDomain);
    }
    let mut hi = t_k;
    for _ in 0..64 {
        let mid = lo.midpoint(hi);
        if mid == lo || mid == hi { break; }
        let ps_mid = saturation_pressure(mid)?;
        if ps_mid >= p_pa || from_wet_bulb(p_pa, t_k, mid, ps_mid)? > w {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Ok(hi)
}

/// Standard-atmosphere pressure [Pa] in the troposphere, for elevation in metres.
/// Returns NaN outside the supported -5000 to 11000 m interval.
#[must_use]
pub fn pressure_at_altitude(z_m: f64) -> f64 {
    if !(-5000.0..=11000.0).contains(&z_m) { return f64::NAN; }
    101325.0 * det::pow(1.0 - 2.25577e-5 * z_m, 5.2559)
}

#[cfg(test)]
mod tests;
