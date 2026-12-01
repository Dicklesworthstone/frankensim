//! Estimate envelope and duct leakage from signed pressure/volume-flow measurements.
//!
//! The empirical law is Q = C sign(dp) |dp|^n, with pressure in Pa and volume
//! flow in m^3/s. See NIST TN 1887r1, section "Powerlaw Flow Elements".
//! Measurements must already use a common air-state reference and corrected
//! pressure differences. Regression treats pressure as exact and minimizes
//! squared residuals in log(volume flow). Reported standard errors assume
//! independent, equal-variance errors on that logarithmic scale.

use core::fmt;
use fs_math::det;

/// Sourced single-zone infiltration driven by temperature and weather.
pub mod weather;

mod power_law;
pub use power_law::{PowerLaw, PowerLawError, PowerLawFlow};

/// An invalid measurement set or an unrepresentable regression result.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LeakageFitError {
    /// At least three observations are needed to estimate residual variance.
    TooFewPoints,
    /// Pressure or flow is zero, non-finite, or has the wrong direction.
    InvalidPoint {
        /// Position of the rejected observation in the input.
        index: usize,
    },
    /// The observations do not span distinct pressure magnitudes.
    NoPressureSpan,
    /// The fitted exponent is outside the physical crack/orifice range.
    ExponentOutOfRange {
        /// Estimated exponent before physical admission.
        exponent: f64,
    },
    /// A regression, prediction or uncertainty cannot be represented.
    NonFinite,
}

impl fmt::Display for LeakageFitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooFewPoints => f.write_str("leakage regression requires at least three points"),
            Self::InvalidPoint { index } => write!(f, "leakage observation {index} must have finite nonzero pressure and flow in the same direction"),
            Self::NoPressureSpan => f.write_str("leakage observations must span distinct pressure magnitudes"),
            Self::ExponentOutOfRange { exponent } => write!(f, "fitted leakage exponent {exponent} is outside [0.5, 1]"),
            Self::NonFinite => f.write_str("leakage regression or prediction is unrepresentable"),
        }
    }
}

impl std::error::Error for LeakageFitError {}

/// Fitted nominal volume-flow law and one-standard-deviation parameter errors.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct PowerLawFit {
    /// Flow coefficient in m^3/(s Pa^n), using pressure values in Pa.
    pub c: f64,
    /// Pressure exponent in [0.5, 1].
    pub n: f64,
    /// Delta-method standard error of C.
    pub se_c: f64,
    /// Standard error of the pressure exponent.
    pub se_n: f64,
    /// Smallest and largest measured absolute pressure differences in Pa.
    pub pressure_range_pa: [f64; 2],
    /// Number of observations, including repeats.
    pub sample_count: usize,
    /// Estimated residual standard deviation on log(volume flow), with N-2 degrees of freedom.
    pub residual_log_standard_deviation: f64,
    mean_log_pressure: f64,
}

impl PowerLawFit {
    /// Evaluate the fitted unregularized volume-flow law.
    ///
    /// The sign follows the declared pressure difference. Predictions outside
    /// [`Self::pressure_range_pa`] extrapolate the empirical relation.
    pub fn flow_at_pressure(&self, dp_pa: f64) -> Result<f64, LeakageFitError> {
        if !dp_pa.is_finite() || !self.c.is_finite() || self.c <= 0.0
            || !self.n.is_finite() || !(0.5..=1.0).contains(&self.n)
        {
            return Err(LeakageFitError::NonFinite);
        }
        if dp_pa == 0.0 {
            return Ok(dp_pa);
        }
        let magnitude = det::exp(det::ln(self.c) + self.n * det::ln(dp_pa.abs()));
        if !magnitude.is_finite() || magnitude == 0.0 {
            return Err(LeakageFitError::NonFinite);
        }
        Ok(magnitude.copysign(dp_pa))
    }

    /// Standard error of the fitted mean log-flow at a nonzero pressure.
    ///
    /// Includes the covariance between the fitted coefficient and exponent.
    /// This is the uncertainty of the fitted mean, excluding the scatter of a
    /// new observation. A multiplicative one-sigma interval is exp(log Q ± se).
    pub fn mean_log_flow_standard_error(&self, dp_pa: f64) -> Result<f64, LeakageFitError> {
        if !dp_pa.is_finite() || dp_pa == 0.0 {
            return Err(LeakageFitError::NonFinite);
        }
        let dx = det::ln(dp_pa.abs()) - self.mean_log_pressure;
        let intercept = self.residual_log_standard_deviation
            / det::sqrt(self.sample_count as f64);
        let slope = dx * self.se_n;
        let error = det::sqrt(intercept * intercept + slope * slope);
        if error.is_finite() {
            Ok(error)
        } else {
            Err(LeakageFitError::NonFinite)
        }
    }
}

/// Fit corrected (pressure Pa, volume flow m^3/s) measurements to one signed
/// power law. Pressurization and depressurization may be supplied together
/// when they represent the same physical law. Every flow must follow its
/// pressure direction. Repeated pressure levels contribute independent rows.
///
/// The output describes the measured air state. Density, viscosity and
/// environmental corrections are supplied by the caller before fitting.
pub fn fit_power_law(points: &[(f64, f64)]) -> Result<PowerLawFit, LeakageFitError> {
    if points.len() < 3 {
        return Err(LeakageFitError::TooFewPoints);
    }
    let mut xs = Vec::with_capacity(points.len());
    let mut ys = Vec::with_capacity(points.len());
    let mut bounds = [f64::INFINITY, 0.0_f64];
    for (index, &(pressure, flow)) in points.iter().enumerate() {
        if !pressure.is_finite() || !flow.is_finite() || pressure == 0.0 || flow == 0.0
            || pressure.is_sign_negative() != flow.is_sign_negative()
        {
            return Err(LeakageFitError::InvalidPoint { index });
        }
        let pressure = pressure.abs();
        bounds[0] = bounds[0].min(pressure);
        bounds[1] = bounds[1].max(pressure);
        xs.push(det::ln(pressure));
        ys.push(det::ln(flow.abs()));
    }
    if bounds[0] == bounds[1] {
        return Err(LeakageFitError::NoPressureSpan);
    }
    let count = points.len() as f64;
    let x_mean = sum(xs.iter().copied()) / count;
    let y_mean = sum(ys.iter().copied()) / count;
    let xx = sum(xs.iter().map(|x| (x - x_mean) * (x - x_mean)));
    let xy = sum(xs.iter().zip(&ys).map(|(x, y)| (x - x_mean) * (y - y_mean)));
    if xx <= 0.0 {
        return Err(LeakageFitError::NoPressureSpan);
    }
    let raw_n = xy / xx;
    // Exact endpoint laws can land a few ulps beyond their physical interval
    // after logarithms and regression. This allowance is only roundoff-sized.
    let tolerance = 32.0 * f64::EPSILON;
    if !(0.5 - tolerance..=1.0 + tolerance).contains(&raw_n) {
        return Err(LeakageFitError::ExponentOutOfRange { exponent: raw_n });
    }
    let n = raw_n.clamp(0.5, 1.0);
    let c = det::exp((-n).mul_add(x_mean, y_mean));
    let ss = sum(xs.iter().zip(&ys).map(|(x, y)| {
        let residual = (-n).mul_add(x - x_mean, y - y_mean);
        residual * residual
    }));
    let sigma = det::sqrt(ss / (count - 2.0));
    let se_n = sigma / det::sqrt(xx);
    let se_c = c * sigma * det::sqrt(1.0 / count + x_mean * x_mean / xx);
    if c <= 0.0 || ![c, n, sigma, se_c, se_n].iter().all(|v| v.is_finite()) {
        return Err(LeakageFitError::NonFinite);
    }
    Ok(PowerLawFit {
        c,
        n,
        se_c,
        se_n,
        pressure_range_pa: bounds,
        sample_count: points.len(),
        residual_log_standard_deviation: sigma,
        mean_log_pressure: x_mean,
    })
}

fn sum(values: impl Iterator<Item = f64>) -> f64 {
    let (mut total, mut correction) = (0.0_f64, 0.0_f64);
    for value in values {
        let next = total + value;
        correction += if total.abs() >= value.abs() {
            (total - next) + value
        } else {
            (value - next) + total
        };
        total = next;
    }
    total + correction
}
