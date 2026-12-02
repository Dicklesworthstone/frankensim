//! Deterministic scalar Gauss–Legendre quadrature on the reference interval.

use crate::det;

/// Legendre polynomial L_n(x) and its derivative, by the three-term
/// recurrence (numerically stable on [-1, 1]).
#[must_use]
pub fn legendre(n: usize, x: f64) -> (f64, f64) {
    if n == 0 {
        return (1.0, 0.0);
    }
    let (mut pm1, mut p) = (1.0f64, x);
    for k in 1..n {
        let kf = k as f64;
        let next = ((2.0 * kf + 1.0) * x * p - kf * pm1) / (kf + 1.0);
        pm1 = p;
        p = next;
    }
    // L'_n from the standard identity (guarded at |x| = 1 where the
    // denominator vanishes; endpoint derivative is n(n+1)/2 · (±1)ⁿ⁺¹).
    let denom = x.mul_add(-x, 1.0);
    let dp = if denom.abs() < 1e-14 {
        let nf = n as f64;
        let sign = if x > 0.0 || (n + 1).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        sign * nf * (nf + 1.0) / 2.0
    } else {
        (n as f64) * x.mul_add(p, -pm1) / -denom
    };
    (p, dp)
}

/// Gauss–Legendre nodes and weights on [-1, 1]: `n` points integrate
/// polynomials of degree ≤ 2n−1 exactly. Chebyshev starting guesses +
/// 25 Newton steps (converged far past f64 by then; FIXED count keeps
/// the bit pattern independent of convergence-test vagaries).
#[must_use]
pub fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    assert!(n >= 1, "quadrature needs at least one point");
    let mut nodes = vec![0.0f64; n];
    let mut weights = vec![0.0f64; n];
    for i in 0..n {
        // Chebyshev-angle initial guess for root i (descending order).
        let theta = std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5);
        let mut x = det::cos(theta);
        for _ in 0..25 {
            let (p, dp) = legendre(n, x);
            x -= p / dp;
        }
        let (_, dp) = legendre(n, x);
        nodes[i] = x;
        weights[i] = 2.0 / (x.mul_add(-x, 1.0) * dp * dp);
    }
    // Ascending order (Newton from descending guesses gives descending
    // roots); fixed deterministic reorder.
    nodes.reverse();
    weights.reverse();
    (nodes, weights)
}
