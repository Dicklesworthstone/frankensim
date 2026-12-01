//! Anderson acceleration of a fixed-point map `x -> G(x)` on complex
//! vectors (type II, Walker and Ni 2011).
//!
//! The map of the current-injection iteration is not complex-analytic (a
//! constant-power current conjugates the voltage), so the mixing
//! coefficients are real: the least-squares problem lives in `R^(2n)`.
//! With depth `m`, the last `m` differences of `f = G(x) - x` and of `G(x)`
//! give
//!
//! ```text
//! gamma = argmin || f_k - dF gamma ||_2,   x_(k+1) = G(x_k) - dG gamma
//! ```
//!
//! solved by modified Gram-Schmidt. A column that is numerically dependent
//! on the ones before it is dropped (its coefficient is zero), and a
//! non-finite step falls back to the plain step `G(x_k)`.

use std::collections::VecDeque;

use fs_math::c64::C64;

/// A column whose norm after orthogonalization falls below this fraction of
/// its norm before it is treated as dependent.
const DEPENDENT_REL: f64 = 1e-10;

/// The history of one Anderson-accelerated iteration.
#[derive(Debug)]
pub(crate) struct Anderson {
    depth: usize,
    /// Differences of `f`, oldest first.
    df: VecDeque<Vec<C64>>,
    /// Differences of `G(x)`, oldest first.
    dg: VecDeque<Vec<C64>>,
    /// The previous `(G(x), f)`.
    previous: Option<(Vec<C64>, Vec<C64>)>,
}

fn dot(a: &[C64], b: &[C64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.re * y.re + x.im * y.im)
        .sum()
}

impl Anderson {
    pub(crate) fn new(depth: usize) -> Self {
        Self {
            depth,
            df: VecDeque::with_capacity(depth),
            dg: VecDeque::with_capacity(depth),
            previous: None,
        }
    }

    /// The next iterate from `g = G(x)` and `f = g - x`.
    pub(crate) fn next(&mut self, g: &[C64], f: &[C64]) -> Vec<C64> {
        if self.depth == 0 {
            return g.to_vec();
        }
        if let Some((g_prev, f_prev)) = self.previous.take() {
            if self.df.len() == self.depth {
                self.df.pop_front();
                self.dg.pop_front();
            }
            self.df
                .push_back(f.iter().zip(&f_prev).map(|(&a, &b)| a - b).collect());
            self.dg
                .push_back(g.iter().zip(&g_prev).map(|(&a, &b)| a - b).collect());
        }
        self.previous = Some((g.to_vec(), f.to_vec()));
        let gamma = self.coefficients(f);
        let mut x = g.to_vec();
        for (c, dg) in gamma.iter().zip(&self.dg) {
            if *c != 0.0 {
                for (xi, &d) in x.iter_mut().zip(dg) {
                    *xi = *xi - d.scale(*c);
                }
            }
        }
        if x.iter().all(|v| v.re.is_finite() && v.im.is_finite()) {
            x
        } else {
            g.to_vec()
        }
    }

    /// Real least-squares coefficients of `f` on the `df` columns.
    fn coefficients(&self, f: &[C64]) -> Vec<f64> {
        let m = self.df.len();
        let mut q: Vec<Vec<C64>> = Vec::with_capacity(m);
        // r[j] holds column j's coefficients on q[0..=j]; None if dropped.
        let mut r: Vec<Option<Vec<f64>>> = Vec::with_capacity(m);
        let mut kept: Vec<usize> = Vec::with_capacity(m);
        for column in &self.df {
            let original = dot(column, column).sqrt();
            let mut v = column.clone();
            let mut coeffs = Vec::with_capacity(q.len() + 1);
            for qi in &q {
                let c = dot(qi, &v);
                for (vk, &qk) in v.iter_mut().zip(qi) {
                    *vk = *vk - qk.scale(c);
                }
                coeffs.push(c);
            }
            let norm = dot(&v, &v).sqrt();
            if original > 0.0 && norm > DEPENDENT_REL * original {
                for vk in &mut v {
                    *vk = vk.scale(1.0 / norm);
                }
                coeffs.push(norm);
                q.push(v);
                kept.push(r.len());
                r.push(Some(coeffs));
            } else {
                r.push(None);
            }
        }
        // Back substitution R gamma_kept = Q^T f over the kept columns.
        let rhs: Vec<f64> = q.iter().map(|qi| dot(qi, f)).collect();
        let k = kept.len();
        let mut solved = vec![0.0; k];
        for i in (0..k).rev() {
            let mut s = rhs[i];
            for (j, sj) in solved.iter().enumerate().skip(i + 1) {
                let rj = r[kept[j]].as_ref().map_or(0.0, |c| c[i]);
                s -= rj * sj;
            }
            let diag = r[kept[i]].as_ref().map_or(1.0, |c| c[i]);
            solved[i] = s / diag;
        }
        let mut gamma = vec![0.0; m];
        for (i, &column) in kept.iter().enumerate() {
            gamma[column] = solved[i];
        }
        gamma
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A contractive affine map `G(x) = A x + b` on `C^2`, real-linear
    /// (it conjugates), with fixed point `x*`.
    fn affine(x: &[C64]) -> Vec<C64> {
        vec![
            x[0].scale(0.5) + x[1].conj().scale(0.3) + C64::new(1.0, -2.0),
            x[0].conj().scale(-0.4) + x[1].scale(0.6) + C64::new(0.5, 0.25),
        ]
    }

    fn run(depth: usize) -> (usize, Vec<C64>) {
        let mut acc = Anderson::new(depth);
        let mut x = vec![C64::ZERO; 2];
        for k in 1..=500 {
            let g = affine(&x);
            let f: Vec<C64> = g.iter().zip(&x).map(|(&a, &b)| a - b).collect();
            if f.iter().map(|v| v.abs()).fold(0.0, f64::max) <= 1e-13 {
                return (k, x);
            }
            x = acc.next(&g, &f);
        }
        (usize::MAX, x)
    }

    #[test]
    fn acceleration_reaches_the_same_fixed_point_faster() {
        let (plain_k, plain) = run(0);
        let (acc_k, acc) = run(4);
        assert!(
            plain_k < usize::MAX && acc_k < plain_k,
            "{plain_k} vs {acc_k}"
        );
        // A real-linear map on R^4 is solved exactly once the history spans
        // it, so depth 4 needs at most a handful of steps.
        assert!(acc_k <= 8, "{acc_k}");
        for (a, b) in plain.iter().zip(&acc) {
            assert!((*a - *b).abs() <= 1e-12, "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn dependent_columns_are_dropped_not_divided_by() {
        let mut acc = Anderson::new(3);
        let g = vec![C64::new(1.0, 0.0)];
        let f = vec![C64::new(0.5, 0.0)];
        let _ = acc.next(&g, &f);
        // The same (g, f) again: a zero difference column.
        let x = acc.next(&g, &f);
        assert_eq!(x, g);
    }
}
