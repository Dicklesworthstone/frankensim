//! Integer-order cylindrical harmonics for bounded disk and duct bases.
//! Compiled directly by the independent fs-vkplate workspace and the
//! fs-bem table producers so they use identical normalization and arithmetic.

// Bound both the Miller descent and the root scan. This is a work limit,
// not an accuracy claim for high orders.
const MAX_ARGUMENT: f64 = 1024.0;

/// `J_m(x)` for `x >= 0` by Miller's backward recurrence, normalized with
/// `1 = J_0 + 2 sum J_2k`. The table regime is x below about 60. This is
/// a local basis evaluator, not the certified free-argument piston J₁.
pub fn bessel_j(order: usize, x: f64) -> f64 {
    if !(0.0..=MAX_ARGUMENT).contains(&x) || order as f64 > MAX_ARGUMENT {
        return f64::NAN;
    }
    if x == 0.0 {
        return if order == 0 { 1.0 } else { 0.0 };
    }
    if x < 1e-48 {
        // Avoid overflowing a recurrence step before rescaling. The next
        // series term is at most x²/4 relative to the leading term.
        return (1..=order).fold(1.0, |v, m| v * (0.5 * x / m as f64));
    }
    let span = order.max(x as usize);
    let top = 2 * ((span + 24 + (40.0 * span as f64).sqrt() as usize) / 2);
    let (mut above, mut at) = (0.0, 1.0);
    let mut even = if top % 2 == 0 { at } else { 0.0 };
    let mut value = if order == top { at } else { 0.0 };
    for k in (1..=top).rev() {
        let below = 2.0 * k as f64 / x * at - above;
        above = at;
        at = below;
        let index = k - 1;
        if index == order {
            value = at;
        }
        if index >= 2 && index % 2 == 0 {
            even += at;
        }
        if at.abs() > 1e250 {
            at *= 1e-250;
            above *= 1e-250;
            even *= 1e-250;
            value *= 1e-250;
        }
    }
    value / (at + 2.0 * even)
}

/// The `index`-th positive zero of `J_order`, by bracketing and bisection
/// to adjacent floating-point values. Positive roots are indexed from one.
pub fn bessel_zero(order: usize, index: usize) -> f64 {
    if index == 0 || order as f64 >= MAX_ARGUMENT || index as f64 > MAX_ARGUMENT {
        return f64::NAN;
    }
    let mut found = 0;
    let (mut x, step) = (order as f64 + 0.5, 0.05);
    let mut previous = bessel_j(order, x);
    loop {
        let next = x + step;
        if next > MAX_ARGUMENT {
            return f64::NAN;
        }
        let value = bessel_j(order, next);
        if previous == 0.0 || previous.signum() != value.signum() {
            found += 1;
            if found == index {
                let (mut lo, mut hi) = (x, next);
                let lo_sign = previous.signum();
                for _ in 0..200 {
                    let mid = 0.5 * (lo + hi);
                    if mid <= lo || mid >= hi {
                        break;
                    }
                    if bessel_j(order, mid).signum() == lo_sign {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                return 0.5 * (lo + hi);
            }
        }
        x = next;
        previous = value;
    }
}

/// One Dirichlet eigenfunction `J_m(j r) cos(m theta)` (or `sin`) on the
/// unit disk, scaled so its mean square over the disk is one.
#[derive(Clone, Debug, PartialEq)]
pub struct ModeShape {
    pub m: usize,
    pub n: usize,
    pub zero: f64,
    scale: f64,
}

impl ModeShape {
    pub fn new(m: usize, n: usize) -> ModeShape {
        let zero = bessel_zero(m, n);
        // integral_0^1 J_m(j r)^2 r dr = J_{m+1}(j)^2 / 2. The angular
        // mean square of cos(m theta) is 1/2 for m >= 1 (1 for m = 0).
        let angular = if m == 0 { 1.0 } else { 2.0_f64.sqrt() };
        let scale = angular / bessel_j(m.saturating_add(1), zero).abs();
        ModeShape { m, n, zero, scale }
    }

    /// Value at (x, y) in disk radii. Outside the support and on the
    /// rim it vanishes. The axisymmetric family has no sine parity.
    pub fn value(&self, x: f64, y: f64, sine: bool) -> f64 {
        if !self.zero.is_finite() || self.m as f64 > MAX_ARGUMENT {
            return f64::NAN;
        }
        let r2 = x * x + y * y;
        if r2 >= 1.0 || (self.m == 0 && sine) {
            return 0.0;
        }
        if r2 == 0.0 {
            return if self.m == 0 { self.scale } else { 0.0 };
        }
        let r = r2.sqrt();
        // cos(m theta) + i sin(m theta) = ((x + i y) / r)^m.
        let (c, s) = (x / r, y / r);
        let (mut re, mut im) = (1.0, 0.0);
        for _ in 0..self.m {
            (re, im) = (re * c - im * s, re * s + im * c);
        }
        self.scale * bessel_j(self.m, self.zero * r) * if sine { im } else { re }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circular_waveguide_cutoffs_and_parity() {
        assert!(bessel_zero(0, 0).is_nan());
        assert!(bessel_zero(usize::MAX, 1).is_nan());
        assert!(bessel_j(0, f64::MAX).is_nan());
        assert_eq!(bessel_j(1, 1e-150), 0.5e-150);
        let axial = ModeShape::new(0, 1);
        assert!((axial.zero - 2.404_825_557_695_773).abs() < 1e-14);
        let transverse = ModeShape::new(1, 1);
        assert!((transverse.zero - 3.831_705_970_207_512_5).abs() < 1e-14);
        assert_eq!(
            transverse.value(0.5, 0.0, false),
            transverse.value(0.0, 0.5, true)
        );
        assert_eq!(axial.value(1.0, 0.0, false), 0.0);
    }
}
