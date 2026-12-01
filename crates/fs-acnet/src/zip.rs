//! The ZIP load law (B-W1-ACNET-04A).
//!
//! With `V = V_a - V_b`, `u = |V| / v_ref` and the shares of
//! `S0 = P0 + j Q0` split into `S_Z`, `S_I` and `S_P` (`S_Z + S_I + S_P = S0`
//! when each triple sums to 1), the load absorbs
//! `S(V) = S_Z u^2 + S_I u + S_P`, so the current into terminal `a` is
//!
//! ```text
//! I(V) = conj(S_Z) V / v_ref^2 + conj(S_I) V / (v_ref m) + conj(S_P) V / m^2,
//! m = max(|V|, v_min)
//! ```
//!
//! The constant-current term has magnitude `|S_I| / v_ref` and lags the
//! terminal voltage by `arg S_I`, whatever the voltage angle: it is never a
//! fixed phasor. Below `v_min` the floored `m` turns the current and power
//! terms into the constant admittances they have at `v_min`, so `I` is
//! continuous and defined at 0 V. That extension exists only for the
//! iteration; [`ZipLaw::below_minimum`] lets the caller refuse an
//! equilibrium that uses it.

use fs_math::c64::C64;

use crate::AcNetError;

/// Largest `|sum - 1|` of a share triple.
const SHARE_SUM_TOL: f64 = 1e-9;

/// One ZIP load's law, validated.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ZipLaw {
    /// `conj(S_Z) / v_ref^2`.
    y_z: C64,
    /// `conj(S_I) / v_ref`.
    c_i: C64,
    /// `conj(S_P)`.
    c_p: C64,
    v_min: f64,
    /// `conj(S0) / v_ref^2`: the admittance stamped into the iteration matrix.
    y_ref: C64,
    /// A constant-current or constant-power share is nonzero.
    floored: bool,
}

fn finite(v: C64) -> bool {
    v.re.is_finite() && v.im.is_finite()
}

impl ZipLaw {
    /// Validate one ZIP load.
    pub(crate) fn new(
        id: &str,
        v_ref_v: f64,
        s_ref_va: C64,
        zip_p: [f64; 3],
        zip_q: [f64; 3],
        v_min_v: f64,
    ) -> Result<Self, AcNetError> {
        let bad = |reason| AcNetError::BadZipLoad {
            element: id.to_string(),
            reason,
        };
        if !finite(s_ref_va) {
            return Err(AcNetError::NonFinite {
                element: id.to_string(),
                field: "s_ref_va",
            });
        }
        if !(v_ref_v.is_finite() && v_ref_v > 0.0) {
            return Err(bad("v_ref_v must be finite and positive"));
        }
        if !(v_min_v.is_finite() && v_min_v > 0.0 && v_min_v < v_ref_v) {
            return Err(bad("v_min_v must be finite, positive and below v_ref_v"));
        }
        for (shares, what) in [
            (zip_p, "zip_p shares must be finite and sum to 1"),
            (zip_q, "zip_q shares must be finite and sum to 1"),
        ] {
            if !shares.iter().all(|s| s.is_finite())
                || (shares.iter().sum::<f64>() - 1.0).abs() > SHARE_SUM_TOL
            {
                return Err(bad(what));
            }
        }
        let part = |k: usize| C64::new(s_ref_va.re * zip_p[k], s_ref_va.im * zip_q[k]);
        let (s_z, s_i, s_p) = (part(0), part(1), part(2));
        let v_ref_sq = v_ref_v * v_ref_v;
        Ok(Self {
            y_z: s_z.conj().scale(1.0 / v_ref_sq),
            c_i: s_i.conj().scale(1.0 / v_ref_v),
            c_p: s_p.conj(),
            v_min: v_min_v,
            y_ref: s_ref_va.conj().scale(1.0 / v_ref_sq),
            floored: s_i != C64::ZERO || s_p != C64::ZERO,
        })
    }

    /// The admittance stamped into the iteration matrix.
    pub(crate) fn y_ref(&self) -> C64 {
        self.y_ref
    }

    /// The law at `v` with the magnitude `m` in the current and power terms.
    fn at(&self, v: C64, m: f64) -> C64 {
        self.y_z * v + self.c_i * v.scale(1.0 / m) + self.c_p * v.scale(1.0 / (m * m))
    }

    /// The current into terminal `a` at `v = V_a - V_b`, floored at `v_min`
    /// (the fixed-point iteration's law).
    pub(crate) fn current(&self, v: C64) -> C64 {
        self.at(v, v.abs().max(self.v_min))
    }

    /// The current of the law itself, unfloored (Newton's law). Equal to
    /// [`ZipLaw::current`] bitwise at or above `v_min`. `None` at 0 V when
    /// a floored share is nonzero, where the law is undefined.
    pub(crate) fn exact_current(&self, v: C64) -> Option<C64> {
        let m = v.abs();
        if m == 0.0 {
            return (!self.floored).then_some(C64::ZERO);
        }
        Some(self.at(v, m))
    }

    /// The derivative of [`ZipLaw::exact_current`]: `dI = a dV + b conj(dV)`
    /// as `(a, b)`. The law is real-linear, not complex-analytic: the
    /// constant-current term `k V / |V|` gives `a = k / (2|V|)` and
    /// `b = -k V^2 / (2|V|^3)`, and the constant-power term `c / conj(V)`
    /// gives `b = -c / conj(V)^2`. `None` where the law is undefined.
    pub(crate) fn derivative(&self, v: C64) -> Option<(C64, C64)> {
        let m = v.abs();
        if m == 0.0 {
            return (!self.floored).then_some((self.y_z, C64::ZERO));
        }
        let vc = v.conj();
        let a = self.y_z + self.c_i.scale(0.5 / m);
        let b = -(self.c_i * v * v).scale(0.5 / (m * m * m)) - self.c_p / (vc * vc);
        Some((a, b))
    }

    /// `Some(|v|)` when `v` is below the minimum and a floored share is
    /// nonzero: the law does not hold there.
    pub(crate) fn below_minimum(&self, v: C64) -> Option<f64> {
        let magnitude = v.abs();
        (self.floored && magnitude < self.v_min).then_some(magnitude)
    }

    /// The declared minimum, in volts.
    pub(crate) fn v_min(&self) -> f64 {
        self.v_min
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn law(zip: [f64; 3]) -> ZipLaw {
        ZipLaw::new("l", 120.0, C64::new(900.0, 400.0), zip, zip, 60.0).expect("valid")
    }

    #[test]
    fn each_share_absorbs_its_power_law() {
        // At |V| = 96 V (u = 0.8), at an arbitrary angle.
        let v = C64::new(96.0 * 0.6, -96.0 * 0.8);
        let s0 = C64::new(900.0, 400.0);
        for (zip, factor) in [([1.0, 0.0, 0.0], 0.64), ([0.0, 1.0, 0.0], 0.8)] {
            let i = law(zip).current(v);
            let s = v * i.conj();
            let want = s0.scale(factor);
            assert!((s - want).abs() <= 1e-12 * want.abs(), "{zip:?}: {s:?}");
        }
        let s = v * law([0.0, 0.0, 1.0]).current(v).conj();
        assert!((s - s0).abs() <= 1e-12 * s0.abs(), "{s:?}");
    }

    #[test]
    fn constant_current_follows_the_voltage_angle() {
        let l = law([0.0, 1.0, 0.0]);
        let a = l.current(C64::new(100.0, 0.0));
        let b = l.current(C64::new(0.0, 100.0));
        // Rotating V by +90 degrees rotates I by +90 degrees: b = j a.
        assert!((b - C64::new(-a.im, a.re)).abs() <= 1e-12 * a.abs());
        assert!((a.abs() - C64::new(900.0, 400.0).abs() / 120.0).abs() <= 1e-12 * a.abs());
    }

    #[test]
    fn below_the_minimum_is_the_constant_admittance_at_it() {
        let l = law([0.0, 0.0, 1.0]);
        let at = l.current(C64::new(60.0, 0.0));
        let below = l.current(C64::new(30.0, 0.0));
        assert!((below - at.scale(0.5)).abs() <= 1e-12 * at.abs());
        assert_eq!(l.current(C64::ZERO), C64::ZERO);
        assert_eq!(l.below_minimum(C64::new(30.0, 0.0)), Some(30.0));
        assert_eq!(l.below_minimum(C64::new(60.0, 0.0)), None);
        assert_eq!(law([1.0, 0.0, 0.0]).below_minimum(C64::ZERO), None);
    }

    #[test]
    fn derivative_matches_central_differences() {
        let l = ZipLaw::new(
            "l",
            120.0,
            C64::new(900.0, 400.0),
            [0.3, 0.3, 0.4],
            [0.5, 0.2, 0.3],
            60.0,
        )
        .expect("valid");
        let v = C64::new(83.0, -21.0);
        let (a, b) = l.derivative(v).expect("defined");
        let h = 1e-5;
        let exact = |w: C64| l.exact_current(w).expect("defined");
        for d in [
            C64::new(h, 0.0),
            C64::new(0.0, h),
            C64::new(0.6 * h, -0.8 * h),
        ] {
            let fd = (exact(v + d) - exact(v - d)).scale(0.5);
            let lin = a * d + b * d.conj();
            assert!(
                (fd - lin).abs() <= 1e-7 * lin.abs(),
                "{d:?}: {fd:?} vs {lin:?}"
            );
        }
        assert_eq!(l.exact_current(v), Some(l.current(v)));
        assert_eq!(l.exact_current(C64::ZERO), None);
        assert_eq!(
            law([1.0, 0.0, 0.0]).exact_current(C64::ZERO),
            Some(C64::ZERO)
        );
    }

    #[test]
    fn invalid_models_are_refused() {
        let s = C64::new(1.0, 0.0);
        let z = [1.0, 0.0, 0.0];
        for (v_ref, v_min, p, q) in [
            (0.0, 0.5, z, z),
            (120.0, 0.0, z, z),
            (120.0, 120.0, z, z),
            (120.0, 60.0, [0.5, 0.0, 0.0], z),
            (120.0, 60.0, z, [f64::NAN, 1.0, 0.0]),
        ] {
            assert!(matches!(
                ZipLaw::new("l", v_ref, s, p, q, v_min),
                Err(AcNetError::BadZipLoad { .. })
            ));
        }
        assert!(matches!(
            ZipLaw::new("l", 120.0, C64::new(f64::INFINITY, 0.0), z, z, 60.0),
            Err(AcNetError::NonFinite { .. })
        ));
    }
}
