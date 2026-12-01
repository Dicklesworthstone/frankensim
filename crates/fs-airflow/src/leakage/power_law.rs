//! Signed envelope-leakage law with an explicitly bounded C1 regularization.
//!
//! Outside the caller's pressure interval, `Q = C sign(dp) |dp|^n`.
//! Inside it, `Q = C eps^n x (a + b x^2)`, where `x = dp/eps`,
//! `a = (3-n)/2` and `b = (n-1)/2`. Value and first derivative match
//! at both endpoints. For `0.5 <= n <= 1`, the derivative is positive
//! everywhere, including zero, so the inverse is unique. The regularization
//! is a numerical declaration, not a measured laminar-transition model.
//!
//! All rates are volume rates at the flow's origin. A consumer transporting
//! mass must multiply by that donor's density, switching donors on reversal.
//! Coefficient provenance, measured pressure range and uncertainty belong to
//! the calling model; this scalar law makes no empirical-validation claim.

use fs_math::det;

/// Invalid parameters, unrepresentable arithmetic, or an unresolved inverse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PowerLawError {
    /// A nonfinite input or a value outside the declared physical domain.
    InvalidInput(&'static str),
    /// A required positive finite result overflowed or underflowed.
    NonFinite(&'static str),
    /// The bounded inverse solve did not meet its normalized residual gate.
    InverseDidNotConverge,
}

impl core::fmt::Display for PowerLawError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(formatter, "airflow power law: {self:?}")
    }
}
impl std::error::Error for PowerLawError {}

/// Signed volume flow and its analytic derivative with respect to pressure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PowerLawFlow {
    /// Volume flow at the actual donor, positive in the declared direction [m³/s].
    pub q_m3_s: f64,
    /// Strictly positive differential conductance [m³/(s Pa)].
    pub dq_ddp_m3_s_pa: f64,
}

/// Validated passive crack law. The coefficient's units depend on `n`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PowerLaw {
    c: f64,
    n: f64,
    dp_reg_pa: f64,
    q_reg_m3_s: f64,
    conductance_scale: f64,
}

impl PowerLaw {
    /// Bind `C > 0` [m³/(s Pa^n)], `0.5 <= n <= 1`, and a positive
    /// regularization half-width [Pa]. A sealed path is omitted or explicitly
    /// closed by its owning network; a zero coefficient is not a tiny leak.
    pub fn new(c: f64, n: f64, dp_reg_pa: f64) -> Result<Self, PowerLawError> {
        if !positive(c) || !n.is_finite() || !(0.5..=1.0).contains(&n) || !positive(dp_reg_pa) {
            return Err(PowerLawError::InvalidInput(
                "finite C > 0, n in [0.5,1], and dp_reg_pa > 0 required",
            ));
        }
        let q_reg_m3_s = require_positive(c * power(dp_reg_pa, n), "regularization flow")?;
        let conductance_scale =
            require_positive(q_reg_m3_s / dp_reg_pa, "regularization conductance")?;
        require_positive(
            conductance_scale * (1.5 - 0.5 * n),
            "zero-pressure conductance",
        )?;
        Ok(Self {
            c,
            n,
            dp_reg_pa,
            q_reg_m3_s,
            conductance_scale,
        })
    }

    /// Original coefficient in m³/(s Pa^n).
    pub const fn c(self) -> f64 { self.c }
    /// Original pressure exponent.
    pub const fn n(self) -> f64 { self.n }
    /// Half-width of the only interval in which the power law is regularized [Pa].
    pub const fn dp_reg_pa(self) -> f64 { self.dp_reg_pa }

    /// Evaluate the signed law and its analytic tangent.
    ///
    /// The result is exactly odd under pressure reversal. At `n=1`, every
    /// pressure uses the original linear law; at `n=0.5`, pressures outside
    /// the regularization use the original square-root orifice law.
    pub fn evaluate(self, dp_pa: f64) -> Result<PowerLawFlow, PowerLawError> {
        if !dp_pa.is_finite() {
            return Err(PowerLawError::InvalidInput("finite pressure difference required"));
        }
        if self.n == 1.0 {
            let q = self.c * dp_pa;
            if !q.is_finite() || (q == 0.0 && dp_pa != 0.0) {
                return Err(PowerLawError::NonFinite("linear leakage flow"));
            }
            return Ok(PowerLawFlow { q_m3_s: q, dq_ddp_m3_s_pa: self.c });
        }
        if dp_pa == 0.0 {
            return Ok(PowerLawFlow {
                q_m3_s: dp_pa,
                dq_ddp_m3_s_pa: self.conductance_scale * (1.5 - 0.5 * self.n),
            });
        }
        let magnitude = dp_pa.abs();
        let (q, tangent) = if magnitude < self.dp_reg_pa {
            let x = magnitude / self.dp_reg_pa;
            let a = 1.5 - 0.5 * self.n;
            let bx2 = (0.5 * self.n - 0.5) * x * x;
            (
                magnitude * (self.conductance_scale * (a + bx2)),
                self.conductance_scale * (a + 3.0 * bx2),
            )
        } else {
            let q = self.c * power(magnitude, self.n);
            (q, (q / magnitude) * self.n)
        };
        Ok(PowerLawFlow {
            q_m3_s: require_positive(q, "leakage flow")?.copysign(dp_pa),
            dq_ddp_m3_s_pa: require_positive(tangent, "leakage conductance")?,
        })
    }

    /// Invert the same regularized law, retaining the sign of volume flow.
    ///
    /// The exterior inverse is analytic. Inside the regularization, a bounded
    /// Newton solve operates on a dimensionless ratio in [0.8,1], rather than
    /// a pressure bracket that would lose arbitrarily small nonzero flows.
    pub fn pressure_drop_pa(self, q_m3_s: f64) -> Result<f64, PowerLawError> {
        if !q_m3_s.is_finite() {
            return Err(PowerLawError::InvalidInput("finite volume flow required"));
        }
        if q_m3_s == 0.0 {
            return Ok(q_m3_s);
        }
        let q = q_m3_s.abs();
        let pressure = if self.n == 1.0 {
            q / self.c
        } else if q >= self.q_reg_m3_s {
            let ratio = require_positive(q / self.c, "inverse leakage flow ratio")?;
            if self.n == 0.5 {
                ratio * ratio
            } else {
                det::pow(ratio, 1.0 / self.n)
            }
        } else {
            let y = q / self.q_reg_m3_s;
            let a = 1.5 - 0.5 * self.n;
            let by2 = (0.5 * self.n - 0.5) * y * y;
            let mut ratio = 1.0 / a;
            for _ in 0..12 {
                let bx2 = by2 * ratio * ratio;
                let residual = ratio * (a + bx2) - 1.0;
                if residual.abs() <= 4.0 * f64::EPSILON {
                    break;
                }
                ratio -= residual / (a + 3.0 * bx2);
            }
            let residual = ratio * (a + by2 * ratio * ratio) - 1.0;
            if !ratio.is_finite() || residual.abs() > 8.0 * f64::EPSILON {
                return Err(PowerLawError::InverseDidNotConverge);
            }
            (q / self.conductance_scale) * ratio
        };
        Ok(require_positive(pressure, "inverse leakage pressure")?.copysign(q_m3_s))
    }

    /// Secant pressure/flow resistance [Pa s/m³], using the finite tangent
    /// limit at zero. This is the same law used by transient passive drag.
    pub fn secant_resistance_pa_s_m3(self, q_m3_s: f64) -> Result<f64, PowerLawError> {
        let resistance = if q_m3_s == 0.0 {
            1.0 / self.evaluate(0.0)?.dq_ddp_m3_s_pa
        } else {
            self.pressure_drop_pa(q_m3_s)? / q_m3_s
        };
        require_positive(resistance, "leakage secant resistance")
    }
}

fn power(pressure: f64, n: f64) -> f64 {
    if n == 1.0 { pressure } else if n == 0.5 { det::sqrt(pressure) } else { det::pow(pressure, n) }
}
fn positive(x: f64) -> bool { x.is_finite() && x > 0.0 }
fn require_positive(x: f64, stage: &'static str) -> Result<f64, PowerLawError> {
    if positive(x) { Ok(x) } else { Err(PowerLawError::NonFinite(stage)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f64, expected: f64, relative: f64) {
        assert!((actual - expected).abs() <= relative * expected.abs().max(1e-300),
            "actual={actual:e}, expected={expected:e}");
    }

    #[test]
    fn g1_linear_and_orifice_limits_use_the_original_laws() {
        for p in [0.0, 1e-15, 0.125, 0.5, 1.0, 4.0, 50.0, 1e12] {
            let linear = PowerLaw::new(0.25, 1.0, 0.5).unwrap();
            for sign in [-1.0, 1.0] {
                let q = linear.evaluate(sign * p).unwrap();
                assert_eq!(q.q_m3_s, 0.25 * sign * p);
                assert_eq!(q.dq_ddp_m3_s_pa, 0.25);
                assert_eq!(linear.pressure_drop_pa(q.q_m3_s).unwrap(), sign * p);
            }
        }
        let orifice = PowerLaw::new(0.25, 0.5, 0.125).unwrap();
        for p in [0.125, 0.5, 1.0, 4.0, 50.0, 1e12] {
            for sign in [-1.0, 1.0] {
                close(orifice.evaluate(sign * p).unwrap().q_m3_s,
                    sign * 0.25 * p.sqrt(), 2e-15);
            }
        }
    }

    #[test]
    fn g0_c1_tangent_at_zero_and_both_regularization_boundaries() {
        for n in [0.5, 0.65, 0.9, 1.0] {
            let law = PowerLaw::new(0.031, n, 0.125).unwrap();
            let zero = law.evaluate(0.0).unwrap();
            assert_eq!(zero.q_m3_s, 0.0);
            assert!(zero.dq_ddp_m3_s_pa.is_finite() && zero.dq_ddp_m3_s_pa > 0.0);
            for p in [-0.125, 0.0, 0.125] {
                let h = 1e-8;
                let left = law.evaluate(p-h).unwrap();
                let right = law.evaluate(p+h).unwrap();
                let center = law.evaluate(p).unwrap();
                close((right.q_m3_s-left.q_m3_s)/(2.0*h),
                    center.dq_ddp_m3_s_pa, 1e-7);
                close(left.dq_ddp_m3_s_pa, right.dq_ddp_m3_s_pa, 3e-7);
            }
        }
    }

    #[test]
    fn g0_signed_monotone_roundtrips_and_analytic_tangents() {
        for n in [0.5, 0.51, 0.65, 0.9, 1.0] {
            let law = PowerLaw::new(0.017, n, 0.1).unwrap();
            let mut previous = 0.0;
            for k in -240..=120 {
                let p = 10_f64.powf(k as f64 / 12.0);
                let pos = law.evaluate(p).unwrap();
                let neg = law.evaluate(-p).unwrap();
                assert_eq!(neg.q_m3_s, -pos.q_m3_s);
                assert_eq!(neg.dq_ddp_m3_s_pa, pos.dq_ddp_m3_s_pa);
                assert!(pos.q_m3_s > previous);
                previous = pos.q_m3_s;
                close(law.pressure_drop_pa(pos.q_m3_s).unwrap(), p, 2e-13);
                close(law.pressure_drop_pa(neg.q_m3_s).unwrap(), -p, 2e-13);
                let h = p * 1e-5;
                // At the C1 join the central difference has O(h) truncation.
                // The separate boundary test checks that limit explicitly.
                if (p - law.dp_reg_pa()).abs() > h {
                    let derivative = (law.evaluate(p+h).unwrap().q_m3_s
                        - law.evaluate(p-h).unwrap().q_m3_s)/(2.0*h);
                    close(derivative, pos.dq_ddp_m3_s_pa, 2e-9);
                }
                close(law.secant_resistance_pa_s_m3(pos.q_m3_s).unwrap(),
                    p/pos.q_m3_s, 2e-13);
            }
        }
    }

    #[test]
    fn g0_small_flows_survive_normalized_ratio_underflow() {
        let law = PowerLaw::new(1.0, 0.5, 1e200).unwrap();
        let p = 1e-100;
        let flow = law.evaluate(p).unwrap();
        assert!(flow.q_m3_s > 0.0);
        close(law.pressure_drop_pa(flow.q_m3_s).unwrap(), p, 2e-15);
        let law = PowerLaw::new(1.0, 0.5, 1.0).unwrap();
        assert!(law.evaluate(f64::MIN_POSITIVE).unwrap().q_m3_s > 0.0);
        close(law.secant_resistance_pa_s_m3(0.0).unwrap(), 0.8, 1e-15);
    }

    #[test]
    fn g4_invalid_parameters_and_nonrepresentable_results_refuse() {
        for (c,n,eps) in [
            (0.0,0.65,0.1), (-1.0,0.65,0.1), (f64::NAN,0.65,0.1),
            (f64::INFINITY,0.65,0.1), (1.0,0.49,0.1), (1.0,1.01,0.1),
            (1.0,f64::NAN,0.1), (1.0,0.65,0.0), (1.0,0.65,-0.1),
            (1.0,0.65,f64::INFINITY), (1e300,1.0,1e300),
            (1e-300,1.0,1e-300),
        ] {
            assert!(PowerLaw::new(c,n,eps).is_err());
        }
        let law = PowerLaw::new(1.0,0.65,0.1).unwrap();
        for input in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(law.evaluate(input).is_err());
            assert!(law.pressure_drop_pa(input).is_err());
            assert!(law.secant_resistance_pa_s_m3(input).is_err());
        }
        assert!(PowerLaw::new(1e200,0.5,1.0).unwrap().evaluate(1e300).is_err());
        assert!(PowerLaw::new(1e-200,0.5,1.0).unwrap().evaluate(1e-200).is_err());
        assert!(PowerLaw::new(1.0,0.5,1.0).unwrap().pressure_drop_pa(1e200).is_err());
    }
}
