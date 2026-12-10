//! Exact analytical integration of the 2nd-order linear spring-damper ODE
//! `x'' + b * x' + k * x = 0` (MuJoCo `mju_springDamper`, extended with exact
//! analytical velocity `v(t)` and equilibrium-target shift).
//!
//! Uses deterministic [`crate::det`] elementary functions (`exp`, `sin`, `cos`,
//! `sqrt`) with zero `.mul_add` / FMA, `#![forbid(unsafe_code)]`, zero heap
//! allocations, scale-invariant discriminant regime selection (`det_tol =
//! MIN_VAL * max(b^2, 4|k|)`), and cancellation-free larger-root Vieta
//! evaluation (`r_1 * r_2 = k`) in the overdamped branch.

#![forbid(unsafe_code)]

use crate::det;
use core::fmt;

const MIN_VAL: f64 = 1.0e-15;

/// Damping regime selected by the scale-invariant discriminant test
/// `det = b^2 - 4*k`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpringDamperRegime {
    /// Two distinct real characteristic roots (`b^2 - 4*k > det_tol`).
    Overdamped,
    /// Repeated real root (`|b^2 - 4*k| <= det_tol`, includes free motion `k = b = 0`).
    CriticallyDamped,
    /// Complex conjugate roots (`b^2 - 4*k < -det_tol`, damped harmonic oscillation).
    Underdamped,
}

/// Analytical state `(pos, vel)` at time `t` from [`spring_damper_step`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpringDamperState {
    /// Position `x(t)`.
    pub pos: f64,
    /// Velocity `x'(t)`.
    pub vel: f64,
    /// Characteristic damping regime used.
    pub regime: SpringDamperRegime,
}

/// Refusal returned when inputs or the analytical evaluation are non-finite.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpringDamperError {
    /// One or more scalar inputs (`pos0`, `vel0`, `k`, `b`, `t`, or `target`) were non-finite.
    NonFiniteInput {
        /// Name of the non-finite parameter.
        field: &'static str,
    },
    /// Intermediate exponential/trigonometric evaluation overflowed finite `f64` range.
    Overflow,
    /// Invalid `solref` conversion parameter (`timeconst_s <= 0` or `dampratio < 0`).
    InvalidSolRef {
        /// Short machine-stable reason.
        reason: &'static str,
    },
}

impl fmt::Display for SpringDamperError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteInput { field } => {
                write!(f, "non-finite spring-damper input '{field}'")
            }
            Self::Overflow => write!(f, "spring-damper analytical solution overflowed finite f64"),
            Self::InvalidSolRef { reason } => write!(f, "invalid solref parameter: {reason}"),
        }
    }
}

impl std::error::Error for SpringDamperError {}

/// Convert MuJoCo standard spring-damper parameterization `(timeconst_s, dampratio)`
/// into `(stiffness_k, damping_b)` for the unit-mass ODE `x'' + b*x' + k*x = 0`:
///
/// ```text
/// b = 2 / timeconst_s
/// k = 1 / (timeconst_s * dampratio)^2   (or k = 0 when dampratio == 0)
/// ```
///
/// Wait: note MuJoCo's exact convention `b = 2 / (dmax * timeconst)` with `dmax = 1`
/// gives `omega_n = 1 / (timeconst * dampratio)` and `2 * zeta * omega_n = 2 / timeconst`
/// so damping ratio `zeta = dampratio` when `k = 1 / (tc * dr)^2` and `b = 2 / tc`!
pub fn stiffness_damping_from_solref(
    timeconst_s: f64,
    dampratio: f64,
) -> Result<(f64, f64), SpringDamperError> {
    if !(timeconst_s.is_finite() && timeconst_s > 0.0) {
        return Err(SpringDamperError::InvalidSolRef {
            reason: "timeconst_s must be finite and > 0",
        });
    }
    if !(dampratio.is_finite() && dampratio > 0.0) {
        return Err(SpringDamperError::InvalidSolRef {
            reason: "dampratio must be finite and > 0",
        });
    }
    let b = 2.0 / timeconst_s;
    let denom = timeconst_s * dampratio;
    let k = 1.0 / (denom * denom);
    if !(b.is_finite() && k.is_finite()) {
        return Err(SpringDamperError::Overflow);
    }
    Ok((k, b))
}

/// Analytically integrate `x'' + b * x' + k * x = 0` from `(pos0, vel0)` over
/// duration `t`, returning exact `(pos(t), vel(t))` and the selected regime.
///
/// Matches MuJoCo's `mju_springDamper` position formula bit-for-bit in structure
/// while also emitting exact analytical velocity `vel(t)` and using cross-ISA
/// deterministic [`crate::det`] functions.
pub fn spring_damper_step(
    pos0: f64,
    vel0: f64,
    k: f64,
    b: f64,
    t: f64,
) -> Result<SpringDamperState, SpringDamperError> {
    if !pos0.is_finite() {
        return Err(SpringDamperError::NonFiniteInput { field: "pos0" });
    }
    if !vel0.is_finite() {
        return Err(SpringDamperError::NonFiniteInput { field: "vel0" });
    }
    if !k.is_finite() {
        return Err(SpringDamperError::NonFiniteInput { field: "k" });
    }
    if !b.is_finite() {
        return Err(SpringDamperError::NonFiniteInput { field: "b" });
    }
    if !t.is_finite() {
        return Err(SpringDamperError::NonFiniteInput { field: "t" });
    }

    let b2 = b * b;
    let four_k = 4.0 * k;
    let disc = b2 - four_k;
    let disc_tol = MIN_VAL * b2.max(four_k.abs());

    let (pos, vel, regime) = if disc > disc_tol {
        // Overdamped: x(t) = c1*exp(r1*t) + c2*exp(r2*t), r_{1,2} = (-b +- sqrt(disc)) / 2.
        let w = 0.5 * det::sqrt(disc);
        let (r1, r2) = if b >= 0.0 {
            let r_big = -0.5 * b - w;
            (k / r_big, r_big)
        } else {
            let r_big = -0.5 * b + w;
            (r_big, k / r_big)
        };
        let dr = r2 - r1;
        let c1 = (pos0 * r2 - vel0) / dr;
        let c2 = (vel0 - pos0 * r1) / dr;
        let e1 = det::exp(r1 * t);
        let e2 = det::exp(r2 * t);
        (
            c1 * e1 + c2 * e2,
            c1 * r1 * e1 + c2 * r2 * e2,
            SpringDamperRegime::Overdamped,
        )
    } else if disc >= -disc_tol {
        // Critically damped (and free motion k = b = 0):
        // x(t) = exp(-b*t/2) * (c1 + c2*t)
        // v(t) = exp(-b*t/2) * (vel0 - (b/2) * c2 * t)
        let half_b = 0.5 * b;
        let c1 = pos0;
        let c2 = vel0 + half_b * c1;
        let e = det::exp(-half_b * t);
        (
            e * (c1 + c2 * t),
            e * (vel0 - half_b * c2 * t),
            SpringDamperRegime::CriticallyDamped,
        )
    } else {
        // Underdamped:
        // x(t) = exp(-b*t/2) * (c1*cos(w*t) + c2*sin(w*t))
        // v(t) = exp(-b*t/2) * (vel0*cos(w*t) - (w*c1 + (b/2)*c2)*sin(w*t))
        let half_b = 0.5 * b;
        let w = 0.5 * det::sqrt(-disc);
        let c1 = pos0;
        let c2 = (vel0 + half_b * c1) / w;
        let e = det::exp(-half_b * t);
        let wt = w * t;
        let c = det::cos(wt);
        let s = det::sin(wt);
        (
            e * (c1 * c + c2 * s),
            e * (vel0 * c - (w * c1 + half_b * c2) * s),
            SpringDamperRegime::Underdamped,
        )
    };

    if !(pos.is_finite() && vel.is_finite()) {
        return Err(SpringDamperError::Overflow);
    }
    Ok(SpringDamperState { pos, vel, regime })
}

/// Analytically integrate `x'' + b * x' + k * (x - target_pos) = 0` over
/// duration `t`, shifting coordinates around the static equilibrium `target_pos`.
pub fn spring_damper_step_toward(
    pos0: f64,
    vel0: f64,
    target_pos: f64,
    k: f64,
    b: f64,
    t: f64,
) -> Result<SpringDamperState, SpringDamperError> {
    if !target_pos.is_finite() {
        return Err(SpringDamperError::NonFiniteInput {
            field: "target_pos",
        });
    }
    let mut s = spring_damper_step(pos0 - target_pos, vel0, k, b, t)?;
    s.pos += target_pos;
    if !s.pos.is_finite() {
        return Err(SpringDamperError::Overflow);
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytical_spring_damper_satisfies_ode_semigroup_and_energy_across_all_regimes() {
        // Test overdamped, critically damped, underdamped, undamped harmonic, and free particle.
        let cases = [
            (25.0, 14.0, SpringDamperRegime::Overdamped), // disc = 196 - 100 = 96 > 0
            (16.0, 8.0, SpringDamperRegime::CriticallyDamped), // disc = 64 - 64 = 0
            (100.0, 4.0, SpringDamperRegime::Underdamped), // disc = 16 - 400 = -384 < 0
            (36.0, 0.0, SpringDamperRegime::Underdamped),  // undamped harmonic
            (0.0, 0.0, SpringDamperRegime::CriticallyDamped), // free particle
            (1.0e-12, 2.0e-6, SpringDamperRegime::CriticallyDamped), // tiny time-unit scale
        ];

        let pos0 = 1.25_f64;
        let vel0 = -0.8_f64;
        let t1 = 0.35_f64;
        let t2 = 0.25_f64;
        let h = 1.0e-6_f64;

        for (k, b, expected_regime) in cases {
            // 1. Exact initial conditions at t = 0.
            let s0 = spring_damper_step(pos0, vel0, k, b, 0.0).unwrap();
            assert_eq!(s0.regime, expected_regime);
            assert!((s0.pos - pos0).abs() < 1e-14);
            assert!((s0.vel - vel0).abs() < 1e-14);

            // 2. Exact semigroup property: step(t1) followed by step(t2) == step(t1 + t2)!
            let s1 = spring_damper_step(pos0, vel0, k, b, t1).unwrap();
            let s12 = spring_damper_step(s1.pos, s1.vel, k, b, t2).unwrap();
            let s_tot = spring_damper_step(pos0, vel0, k, b, t1 + t2).unwrap();
            assert!(
                (s12.pos - s_tot.pos).abs() < 1e-12 * (1.0 + s_tot.pos.abs()),
                "semigroup pos mismatch for (k={k}, b={b}): {} vs {}",
                s12.pos,
                s_tot.pos
            );
            assert!(
                (s12.vel - s_tot.vel).abs() < 1e-12 * (1.0 + s_tot.vel.abs()),
                "semigroup vel mismatch for (k={k}, b={b}): {} vs {}",
                s12.vel,
                s_tot.vel
            );

            // 3. Verify x'(t) == vel(t) and x''(t) + b*x'(t) + k*x(t) == 0 via central FD!
            let sp = spring_damper_step(pos0, vel0, k, b, t1 + h).unwrap();
            let sm = spring_damper_step(pos0, vel0, k, b, t1 - h).unwrap();
            let fd_vel = (sp.pos - sm.pos) / (2.0 * h);
            let fd_acc = (sp.vel - sm.vel) / (2.0 * h);
            assert!(
                (s1.vel - fd_vel).abs() < 1e-7 * (1.0 + s1.vel.abs()),
                "vel FD mismatch for (k={k}, b={b}): {} vs {fd_vel}",
                s1.vel
            );
            let ode_res = fd_acc + b * s1.vel + k * s1.pos;
            assert!(
                ode_res.abs() < 1e-6 * (1.0 + (k * s1.pos).abs() + (b * s1.vel).abs()),
                "ODE residual too large for (k={k}, b={b}): {ode_res}"
            );
        }

        // 4. Undamped harmonic oscillator exact energy conservation over 100 periods.
        let k_harm = 36.0;
        let e0 = 0.5 * vel0 * vel0 + 0.5 * k_harm * pos0 * pos0;
        let s_late = spring_damper_step(pos0, vel0, k_harm, 0.0, 104.719755).unwrap();
        let e_late = 0.5 * s_late.vel * s_late.vel + 0.5 * k_harm * s_late.pos * s_late.pos;
        assert!((e_late - e0).abs() < 1e-11 * e0);

        // 5. Equilibrium target shift and solref conversion.
        let (k_sr, b_sr) = stiffness_damping_from_solref(0.02, 1.0).unwrap();
        assert!((b_sr - 100.0).abs() < 1e-12);
        assert!((k_sr - 2500.0).abs() < 1e-12);
        let settled = spring_damper_step_toward(0.0, 0.0, 3.5, k_sr, b_sr, 1.0).unwrap();
        assert_eq!(settled.regime, SpringDamperRegime::CriticallyDamped);
        assert!((settled.pos - 3.5).abs() < 1e-12);
        assert!(settled.vel.abs() < 1e-12);

        // 6. Fail-closed on non-finite input.
        assert!(matches!(
            spring_damper_step(f64::NAN, 0.0, 1.0, 1.0, 0.1),
            Err(SpringDamperError::NonFiniteInput { field: "pos0" })
        ));
    }
}
