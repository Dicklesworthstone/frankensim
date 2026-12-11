//! Non-FMA deterministic elementary functions (`+`, `-`, `*`, `/`, `sqrt` only).
//!
//! Built exclusively from plain IEEE-754 arithmetic with **zero `.mul_add` / FMA**
//! calls so every function is bit-identical across x86-64, aarch64, and `wasm32`
//! without triggering libm software Dekker/Veltkamp `fma` emulation on targets
//! that lack a hardware `f64.fma` instruction (notably WebAssembly, where
//! software `fma` in transcendental Horner loops measured 31.8% of total
//! multi-robot stepping time in `kitchen_world_wasm`).
//!
//! The strict-core functions in [`super`] (`STRICT_CORE_GOLDEN_HASH`) remain
//! untouched; callers that want cross-ISA deterministic transcendentals without
//! WASM software-FMA overhead (such as Lie-group kinematics in `fs-ga`) route
//! through this module.

#![forbid(unsafe_code)]

use super::{LN2_HI, LN2_LO, LOG2_E, TRIG_DOMAIN, scale_by_2k};

/// `exp(x)`, cross-ISA bit-deterministic without FMA.
#[must_use]
#[inline]
pub fn exp(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x > 709.782_712_893_384 {
        return f64::INFINITY;
    }
    if x < -745.133_219_101_941_1 {
        return 0.0;
    }
    let k = (x * LOG2_E).round();
    // LN2_HI has >= 20 trailing zero mantissa bits, so k * LN2_HI is exact for |k| <= 1075.
    let r = (x - k * LN2_HI) - k * LN2_LO;
    scale_by_2k(expm1_core(r) + 1.0, k as i64)
}

/// `exp(x) - 1`, accurate near zero, cross-ISA bit-deterministic without FMA.
#[must_use]
#[inline]
pub fn expm1(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x > 709.782_712_893_384 {
        return f64::INFINITY;
    }
    if x < -37.0 {
        return -1.0;
    }
    if x.abs() < 0.5 * std::f64::consts::LN_2 {
        return expm1_core(x);
    }
    exp(x) - 1.0
}

/// Natural logarithm `ln(x)`, cross-ISA bit-deterministic without FMA.
#[must_use]
#[inline]
pub fn ln(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    let (x, sub_k) = if x < f64::MIN_POSITIVE {
        (x * 9_007_199_254_740_992.0, -53i64)
    } else {
        (x, 0)
    };
    let bits = x.to_bits();
    let mut k = i64::try_from((bits >> 52) & 0x7FF).unwrap_or(0) - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if m > std::f64::consts::SQRT_2 {
        m *= 0.5;
        k += 1;
    }
    let k = k + sub_k;
    let s = (m - 1.0) / (m + 1.0);
    let z = s * s;
    let poly = 1.0
        + z * (1.0 / 3.0
            + z * (1.0 / 5.0
                + z * (1.0 / 7.0
                    + z * (1.0 / 9.0
                        + z * (1.0 / 11.0
                            + z * (1.0 / 13.0
                                + z * (1.0 / 15.0 + z * (1.0 / 17.0 + z * (1.0 / 19.0)))))))));
    let kf = k as f64;
    (kf * LN2_HI + (2.0 * s) * poly) + kf * LN2_LO
}

/// `sin(x)`, cross-ISA bit-deterministic without FMA.
#[must_use]
#[inline]
pub fn sin(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() {
        return f64::NAN;
    }
    let (r, quadrant) = if x.abs() > TRIG_DOMAIN {
        crate::payne::reduce_pio2_large(x)
    } else {
        reduce_pio2(x)
    };
    match quadrant {
        0 => sin_core(r),
        1 => cos_core(r),
        2 => -sin_core(r),
        _ => -cos_core(r),
    }
}

/// `cos(x)`, cross-ISA bit-deterministic without FMA.
#[must_use]
#[inline]
pub fn cos(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() {
        return f64::NAN;
    }
    let (r, quadrant) = if x.abs() > TRIG_DOMAIN {
        crate::payne::reduce_pio2_large(x)
    } else {
        reduce_pio2(x)
    };
    match quadrant {
        0 => cos_core(r),
        1 => -sin_core(r),
        2 => -cos_core(r),
        _ => sin_core(r),
    }
}

/// `(sin(x), cos(x))` with one shared range reduction, cross-ISA bit-deterministic
/// without FMA. Each returned component is bit-identical to [`sin`] and [`cos`].
#[must_use]
#[inline]
pub fn sin_cos(x: f64) -> (f64, f64) {
    if x.is_nan() || x.is_infinite() {
        return (f64::NAN, f64::NAN);
    }
    let (r, quadrant) = if x.abs() > TRIG_DOMAIN {
        crate::payne::reduce_pio2_large(x)
    } else {
        reduce_pio2(x)
    };
    let s = sin_core(r);
    let c = cos_core(r);
    match quadrant {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// `tan(x)`, cross-ISA bit-deterministic without FMA.
#[must_use]
#[inline]
pub fn tan(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() {
        return f64::NAN;
    }
    let (r, quadrant) = if x.abs() > TRIG_DOMAIN {
        crate::payne::reduce_pio2_large(x)
    } else {
        reduce_pio2(x)
    };
    let s = sin_core(r);
    let c = cos_core(r);
    if quadrant & 1 == 0 { s / c } else { -(c / s) }
}

/// `tanh(x)`, cross-ISA bit-deterministic without FMA. Odd bitwise by construction.
#[must_use]
#[inline]
pub fn tanh(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let a = x.abs();
    let mag = if a > 20.0 {
        1.0
    } else {
        let t = expm1(2.0 * a);
        t / (t + 2.0)
    };
    if x.is_sign_negative() { -mag } else { mag }
}

/// `sqrt(x)` — IEEE-754 correctly rounded hardware instruction (0 ULP).
#[must_use]
#[inline]
pub fn sqrt(x: f64) -> f64 {
    x.sqrt()
}

/// Overflow/underflow-safe `sqrt(x^2 + y^2)`, cross-ISA bit-deterministic without FMA.
#[must_use]
#[inline]
pub fn hypot(x: f64, y: f64) -> f64 {
    if x.is_infinite() || y.is_infinite() {
        return f64::INFINITY;
    }
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    let (a, b) = (x.abs(), y.abs());
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    if hi == 0.0 {
        return 0.0;
    }
    let r = lo / hi;
    hi * (r * r + 1.0).sqrt()
}

const PI_2_HI: f64 = std::f64::consts::FRAC_PI_2;
const PI_2_LO: f64 = 6.123_233_995_736_766e-17;
const PI_6_HI: f64 = std::f64::consts::FRAC_PI_6;
const PI_6_LO: f64 = -1.643_486_876_741_777e-17;
const TAN_PI_12: f64 = 0.267_949_192_431_123_05;
const SQRT_3: f64 = 1.732_050_807_568_877_2;
const SQRT_3_LO: f64 = 1.020_508_405_819_248_3e-16;

/// `atan(x)`, cross-ISA bit-deterministic without FMA. Odd bitwise by construction.
#[must_use]
#[inline]
pub fn atan(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let sign = if x.is_sign_negative() { -1.0 } else { 1.0 };
    let a = x.abs();
    if a.is_infinite() {
        return sign * (PI_2_HI + PI_2_LO);
    }
    let (invert, t0) = if a > 1.0 { (true, 1.0 / a) } else { (false, a) };
    let (rotated, t) = if t0 > TAN_PI_12 {
        let num = (SQRT_3 * t0 - 1.0) + SQRT_3_LO * t0;
        (true, num / (SQRT_3 + t0))
    } else {
        (false, t0)
    };
    let base = atan_core(t);
    let mut v = if rotated {
        (PI_6_HI + base) + PI_6_LO
    } else {
        base
    };
    if invert {
        v = (PI_2_HI - v) + PI_2_LO;
    }
    sign * v
}

/// `atan2(y, x)`, cross-ISA bit-deterministic without FMA.
#[must_use]
#[inline]
pub fn atan2(y: f64, x: f64) -> f64 {
    const PI_HI: f64 = std::f64::consts::PI;
    const PI_LO: f64 = 1.224_646_799_147_353_2e-16;
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    let sign = if y.is_sign_negative() { -1.0 } else { 1.0 };
    let ay = y.abs();
    if ay == 0.0 {
        return if x.is_sign_negative() {
            sign * (PI_HI + PI_LO)
        } else {
            sign * 0.0
        };
    }
    if x == 0.0 {
        return sign * (PI_2_HI + PI_2_LO);
    }
    if x.is_infinite() {
        return match (x > 0.0, ay.is_infinite()) {
            (true, true) => sign * (PI_2_HI / 2.0 + PI_2_LO / 2.0),
            (true, false) => sign * 0.0,
            (false, true) => sign * (3.0 * (PI_2_HI / 2.0) + 3.0 * (PI_2_LO / 2.0)),
            (false, false) => sign * (PI_HI + PI_LO),
        };
    }
    if ay.is_infinite() {
        return sign * (PI_2_HI + PI_2_LO);
    }
    let base = atan(ay / x.abs());
    if x > 0.0 {
        sign * base
    } else {
        sign * ((PI_HI - base) + PI_LO)
    }
}

/// `asin(x)`, cross-ISA bit-deterministic without FMA.
#[must_use]
#[inline]
pub fn asin(x: f64) -> f64 {
    if x.is_nan() || x.abs() > 1.0 {
        return f64::NAN;
    }
    atan2(x, ((1.0 - x) * (1.0 + x)).sqrt())
}

/// `acos(x)`, cross-ISA bit-deterministic without FMA.
#[must_use]
#[inline]
pub fn acos(x: f64) -> f64 {
    if x.is_nan() || x.abs() > 1.0 {
        return f64::NAN;
    }
    atan2(((1.0 - x) * (1.0 + x)).sqrt(), x)
}

#[inline(always)]
fn expm1_core(r: f64) -> f64 {
    const C: [f64; 12] = [
        1.0 / 2.0,
        1.0 / 6.0,
        1.0 / 24.0,
        1.0 / 120.0,
        1.0 / 720.0,
        1.0 / 5_040.0,
        1.0 / 40_320.0,
        1.0 / 362_880.0,
        1.0 / 3_628_800.0,
        1.0 / 39_916_800.0,
        1.0 / 479_001_600.0,
        1.0 / 6_227_020_800.0,
    ];
    let mut p = C[11];
    for &c in C[..11].iter().rev() {
        p = p * r + c;
    }
    r + (r * r) * p
}

#[inline(always)]
fn sin_core(r: f64) -> f64 {
    if r == 0.0 {
        return r;
    }
    let z = r * r;
    let p = 1.0 / 6.0
        + z * (-1.0 / 120.0
            + z * (1.0 / 5_040.0
                + z * (-1.0 / 362_880.0
                    + z * (1.0 / 39_916_800.0
                        + z * (-1.0 / 6_227_020_800.0
                            + z * (1.0 / 1_307_674_368_000.0
                                - z * (1.0 / 355_687_428_096_000.0)))))));
    r - (z * r) * p
}

#[inline(always)]
fn cos_core(r: f64) -> f64 {
    let z = r * r;
    let q = -1.0 / 720.0
        + z * (1.0 / 40_320.0
            + z * (-1.0 / 3_628_800.0
                + z * (1.0 / 479_001_600.0
                    + z * (-1.0 / 87_178_291_200.0 + z * (1.0 / 20_922_789_888_000.0)))));
    let tail = 1.0 / 24.0 + z * q;
    (1.0 - 0.5 * z) + (z * z) * tail
}

#[inline(always)]
fn reduce_pio2(x: f64) -> (f64, u8) {
    if x.abs() < std::f64::consts::FRAC_PI_4 {
        return (x, 0);
    }
    // Exact 33-bit splits: j * PIO2_{HI,MID,LO} are exact IEEE products for |j| <= 2^20.
    const PIO2_HI: f64 = f64::from_bits(0x3FF9_21FB_5440_0000);
    const PIO2_MID: f64 = f64::from_bits(0x3DD0_B461_1A60_0000);
    const PIO2_LO: f64 = f64::from_bits(0x3BA3_198A_2E00_0000);
    const PIO2_LO2: f64 = 8.478_427_660_368_9e-32;
    const TWO_OVER_PI: f64 = std::f64::consts::FRAC_2_PI;
    let j = (x * TWO_OVER_PI).round();
    let r = (((x - j * PIO2_HI) - j * PIO2_MID) - j * PIO2_LO) - j * PIO2_LO2;
    let q = ((j as i64) & 3) as u8;
    (r, q)
}

#[inline(always)]
fn atan_core(t: f64) -> f64 {
    let z = t * t;
    let mut p = -1.0 / 31.0;
    const COEFFS: [f64; 14] = [
        29.0, 27.0, 25.0, 23.0, 21.0, 19.0, 17.0, 15.0, 13.0, 11.0, 9.0, 7.0, 5.0, 3.0,
    ];
    let mut sign = 1.0;
    for &d in &COEFFS {
        p = z * p + sign / d;
        sign = -sign;
    }
    t * (z * p + 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ulp_distance(a: f64, b: f64) -> u64 {
        if a.is_nan() && b.is_nan() {
            return 0;
        }
        if a == b {
            return 0;
        }
        let ia = a.to_bits() as i64;
        let ib = b.to_bits() as i64;
        let sa = if ia < 0 { i64::MIN - ia } else { ia };
        let sb = if ib < 0 { i64::MIN - ib } else { ib };
        sa.abs_diff(sb)
    }

    #[test]
    fn no_fma_sin_cos_matches_strict_within_two_ulps_and_is_componentwise_identical() {
        let mut max_ulp_sin = 0u64;
        let mut max_ulp_cos = 0u64;
        for i in -2000..=2000 {
            let x = f64::from(i) * 0.017_319_41;
            let (s, c) = sin_cos(x);
            assert_eq!(s.to_bits(), sin(x).to_bits());
            assert_eq!(c.to_bits(), cos(x).to_bits());
            // Bitwise symmetry
            assert_eq!(sin(-x).to_bits(), (-s).to_bits());
            assert_eq!(cos(-x).to_bits(), c.to_bits());
            max_ulp_sin = max_ulp_sin.max(ulp_distance(s, super::super::sin(x)));
            max_ulp_cos = max_ulp_cos.max(ulp_distance(c, super::super::cos(x)));
        }
        assert!(max_ulp_sin <= 2, "max_ulp_sin={max_ulp_sin}");
        assert!(max_ulp_cos <= 2, "max_ulp_cos={max_ulp_cos}");
    }

    #[test]
    fn no_fma_atan2_exp_ln_hypot_stay_within_strict_budgets() {
        for i in -400..=400 {
            let x = f64::from(i) * 0.051_23;
            let y = f64::from(i) * 0.037_89 + 0.125;
            assert!(ulp_distance(atan(x), super::super::atan(x)) <= 3);
            assert!(ulp_distance(atan2(y, x), super::super::atan2(y, x)) <= 3);
            assert!(ulp_distance(hypot(x, y), super::super::hypot(x, y)) <= 2);
            if x.abs() < 20.0 {
                assert!(ulp_distance(exp(x), super::super::exp(x)) <= 2);
                assert!(ulp_distance(expm1(x), super::super::expm1(x)) <= 2);
                assert!(ulp_distance(tanh(x), super::super::tanh(x)) <= 3);
            }
            if x > 0.0 {
                assert!(ulp_distance(ln(x), super::super::ln(x)) <= 2);
            }
        }
        // IEEE edge cases
        assert!(sin(f64::NAN).is_nan());
        assert!(sin(f64::INFINITY).is_nan());
        assert_eq!(hypot(f64::INFINITY, f64::NAN), f64::INFINITY);
        assert!(hypot(f64::NAN, 0.0).is_nan());
        assert_eq!(atan2(0.0, -1.0).to_bits(), std::f64::consts::PI.to_bits());
        assert_eq!(atan2(-0.0, -1.0).to_bits(), (-std::f64::consts::PI).to_bits());
    }
}
