//! Small dense symmetric kernels for mechanical systems with changing loads.
//!
//! Why this exists: the offline reference uses `crate::eigh_gen_dense` for
//! every small pencil, and so does this crate at construction. Inside the
//! browser, however, that routine (and everything built on `f64::mul_add`)
//! runs on a software fused multiply-add: measured 1.79 ms per 25x25 pencil
//! in wasm against 0.085 ms natively, and a voice-set change needs four of
//! them. The routines below use plain multiply/add only. They compute the
//! SAME mathematical objects (generalized symmetric eigen-decomposition, SPD
//! inverse, matrix exponential of a small symmetric matrix); the native
//! validation compares the resulting motion against the reference engine.
//!
//! Row-major `n x n` slices throughout.

/// Lower Cholesky factor `L` of a symmetric positive definite matrix.
pub fn cholesky(a: &[f64], n: usize) -> Result<Vec<f64>, String> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return Err("matrix is not positive definite".into());
                }
                l[i * n + i] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Ok(l)
}

/// Inverse of a symmetric positive definite matrix through its Cholesky factor.
pub fn spd_inverse(a: &[f64], n: usize, what: &str) -> Result<Vec<f64>, String> {
    let l = cholesky(a, n).map_err(|_| format!("{what} is not positive definite"))?;
    // W = L^-1 (lower), then A^-1 = W^T W.
    let mut w = vec![0.0; n * n];
    for j in 0..n {
        w[j * n + j] = 1.0 / l[j * n + j];
        for i in j + 1..n {
            let mut sum = 0.0;
            for k in j..i {
                sum -= l[i * n + k] * w[k * n + j];
            }
            w[i * n + j] = sum / l[i * n + i];
        }
    }
    let mut inverse = vec![0.0; n * n];
    for i in 0..n {
        for j in i..n {
            let mut sum = 0.0;
            for k in j..n {
                sum += w[k * n + i] * w[k * n + j];
            }
            inverse[i * n + j] = sum;
            inverse[j * n + i] = sum;
        }
    }
    if inverse.iter().any(|x| !x.is_finite()) {
        return Err(format!("{what} inverse overflow"));
    }
    Ok(inverse)
}

#[derive(Clone, Copy, PartialEq)]
enum Convergence {
    LocalPivot,
    OffDiagonalNorm,
}

// Keep the off-diagonal Frobenius test in the same order for reproducible
// projections. Report overflow instead of accepting infinity <= infinity.
fn diagonalized(a: &[f64], n: usize) -> Result<bool, String> {
    let mut off = 0.;
    let mut diag = 0.;
    for (i, row) in a.chunks_exact(n).enumerate() {
        for (j, &value) in row.iter().enumerate() {
            if i == j {
                diag += value * value;
            } else {
                off += value * value;
            }
        }
    }
    if !off.is_finite() || !diag.is_finite() {
        return Err("unresolved stiffness norm".into());
    }
    Ok(off <= 1e-28 * diag.max(1e-300))
}

/// Cyclic Jacobi eigen-decomposition of a symmetric matrix (destroyed).
/// Returns eigenvalues (unsorted) and the eigenvector matrix (row-major: row `p` is eigenvector `p`).
fn jacobi(
    a: &mut [f64],
    n: usize,
    convergence: Convergence,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let mut vt = vec![0.0; n * n];
    for i in 0..n {
        vt[i * n + i] = 1.0;
    }
    let local = convergence == Convergence::LocalPivot;
    let limit = if local { 60 } else { 100 };
    for sweep in 0..=limit {
        if !local && diagonalized(a, n)? {
            return Ok(((0..n).map(|i| a[i * n + i]).collect(), vt));
        }
        if sweep == limit {
            break;
        }
        let mut rotated = false;
        for p in 0..n.saturating_sub(1) {
            for q in p + 1..n {
                let apq = a[p * n + q];
                let (app, aqq) = (a[p * n + p], a[q * n + q]);
                let negligible = if local {
                    apq == 0.0 || apq.abs() <= 1.0e-17 * (app.abs() + aqq.abs())
                } else {
                    apq.abs() < 1e-300
                };
                if negligible {
                    continue;
                }
                rotated = true;
                let theta = (aqq - app) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                if local {
                    a[p * n + q] = 0.0;
                    a[q * n + p] = 0.0;
                }
                let (head, tail) = vt.split_at_mut(q * n);
                let vp = &mut head[p * n..(p + 1) * n];
                let vq = &mut tail[..n];
                for (vkp, vkq) in vp.iter_mut().zip(vq.iter_mut()) {
                    let (old_p, old_q) = (*vkp, *vkq);
                    *vkp = c * old_p - s * old_q;
                    *vkq = s * old_p + c * old_q;
                }
            }
        }
        if local && !rotated {
            let values = (0..n).map(|i| a[i * n + i]).collect();
            return Ok((values, vt));
        }
    }
    Err("symmetric eigen-solve did not converge".into())
}

/// A mass-normalized eigenvector in the coordinates of the original modes.
#[derive(Clone, Debug)]
pub struct SpringMode {
    /// Squared angular frequency, in 1/s².
    pub omega2: f64,
    /// Signed modal participation. A common sign change has no physical effect.
    pub shape: Vec<f64>,
    /// Computed Euclidean norm of Kφ − ω²φ, in 1/s². A diagnostic in f64.
    pub residual: f64,
}

/// Add the potential `k (pᵀq)² / 2` to mass-normalized coordinates.
/// The extension may be a length (a tie between two carriages), rotation
/// (shafts joined by a coupler), or volume (compression in a tank).
/// Supply free angular frequencies in rad/s, extension per generalized
/// coordinate, and stiffness in joules per squared extension. A free
/// translation can enter with zero frequency. Results are in ascending order.
///
/// # Errors
/// Refuses invalid input, unrepresentable work or a failed diagonalization.
pub fn shared_spring(
    omega: &[f64],
    participation: &[f64],
    stiffness: f64,
) -> Result<Vec<SpringMode>, String> {
    let n = omega.len();
    if n == 0
        || participation.len() != n
        || !stiffness.is_finite()
        || stiffness < 0.
        || !omega.iter().all(|&w| w.is_finite() && w >= 0.)
        || !participation.iter().all(|x| x.is_finite())
    {
        return Err("invalid collective spring or free spectrum".into());
    }
    let work = fs_la::eigen::admit_jacobi_eigh(n).map_err(|e| e.to_string())?;
    let mut k = vec![0.; work.matrix_entries()];
    for (i, row) in k.chunks_exact_mut(n).enumerate() {
        for (entry, &p) in row.iter_mut().zip(participation) {
            *entry = stiffness * participation[i] * p;
        }
        row[i] += omega[i] * omega[i];
    }
    let (values, vectors) = jacobi(&mut k, n, Convergence::OffDiagonalNorm)?;
    let mut modes = Vec::with_capacity(n);
    for (omega2, shape) in values.into_iter().zip(vectors.chunks_exact(n)) {
        let extension: f64 = participation.iter().zip(shape).map(|(p, v)| p * v).sum();
        let mut residual = 0.0_f64;
        for i in 0..n {
            let r = (omega[i] * omega[i] - omega2) * shape[i]
                + stiffness * participation[i] * extension;
            residual = residual.hypot(r);
        }
        if !residual.is_finite() || omega2 < -residual {
            return Err("unresolved collective spring eigenpair".into());
        }
        modes.push(SpringMode {
            omega2,
            shape: shape.to_vec(),
            residual,
        });
    }
    modes.sort_by(|a, b| a.omega2.total_cmp(&b.omega2));
    Ok(modes)
}

/// Generalized symmetric-definite eigenproblem `K x = lambda M x`.
/// Returns ascending `lambda` and `phi[i*n+j]` = component `i` of mode `j`,
/// mass-normalized: `Phi^T M Phi = I`.
pub fn eigh_gen(k: &[f64], m: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
    let l = cholesky(m, n).map_err(|_| "mass matrix is not positive definite".to_string())?;
    // X = L^-1 K, then C = X L^-T = (L^-1 X^T)^T.
    let mut x = vec![0.0; n * n];
    for col in 0..n {
        for i in 0..n {
            let mut sum = k[i * n + col];
            for j in 0..i {
                sum -= l[i * n + j] * x[j * n + col];
            }
            x[i * n + col] = sum / l[i * n + i];
        }
    }
    let mut c = vec![0.0; n * n];
    for row in 0..n {
        // Solve L y = (row `row` of X)^T; y is row `row` of C.
        for i in 0..n {
            let mut sum = x[row * n + i];
            for j in 0..i {
                sum -= l[i * n + j] * c[row * n + j];
            }
            c[row * n + i] = sum / l[i * n + i];
        }
    }
    for i in 0..n {
        for j in i + 1..n {
            let mean = 0.5 * (c[i * n + j] + c[j * n + i]);
            c[i * n + j] = mean;
            c[j * n + i] = mean;
        }
    }
    let (values, yt) = jacobi(&mut c, n, Convergence::LocalPivot)?;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|a, b| values[*a].total_cmp(&values[*b]));
    let mut phi = vec![0.0; n * n];
    let mut lambda = vec![0.0; n];
    for (j, &source) in order.iter().enumerate() {
        lambda[j] = values[source];
        let y_row = &yt[source * n..(source + 1) * n];
        // Back-substitute L^T phi = y.
        for i in (0..n).rev() {
            let mut sum = y_row[i];
            for kk in i + 1..n {
                sum -= l[kk * n + i] * phi[kk * n + j];
            }
            phi[i * n + j] = sum / l[i * n + i];
        }
    }
    if lambda.iter().chain(&phi).any(|v| !v.is_finite()) {
        return Err("generalized eigen-solve overflow".into());
    }
    Ok((lambda, phi))
}

/// `exp(-X)` of a small symmetric matrix by its Taylor series. Refuses a
/// matrix whose norm is too large for the declared term budget.
pub fn exp_neg_small(x: &[f64], n: usize) -> Result<Vec<f64>, String> {
    let norm = (0..n)
        .map(|i| x[i * n..(i + 1) * n].iter().map(|v| v.abs()).sum::<f64>())
        .fold(0.0_f64, f64::max);
    if !norm.is_finite() || norm > 0.25 {
        return Err("matrix norm is too large for the series exponential".into());
    }
    let mut result = vec![0.0; n * n];
    for i in 0..n {
        result[i * n + i] = 1.0;
    }
    let mut term = result.clone();
    let mut next = vec![0.0; n * n];
    for order in 1..=24 {
        let inv_order = -1.0 / order as f64;
        // Both `term` and `x` are symmetric: (term * (-X) / order)[i, j]
        // uses two contiguous rows `term[i, ..]` and `x[j, ..]` for j >= i.
        for i in 0..n {
            let row_i = &term[i * n..(i + 1) * n];
            for j in i..n {
                let row_j = &x[j * n..(j + 1) * n];
                let mut sum = 0.0;
                for (&tik, &xjk) in row_i.iter().zip(row_j) {
                    sum += tik * xjk;
                }
                let val = sum * inv_order;
                next[i * n + j] = val;
                next[j * n + i] = val;
            }
        }
        std::mem::swap(&mut term, &mut next);
        let size = term.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        for (r, t) in result.iter_mut().zip(&term) {
            *r += t;
        }
        if size < 1.0e-19 {
            break;
        }
    }
    for i in 0..n {
        for j in i + 1..n {
            let mean = 0.5 * (result[i * n + j] + result[j * n + i]);
            result[i * n + j] = mean;
            result[j * n + i] = mean;
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_two_carriages_keep_free_translation_and_gain_relative_stiffness() {
        // 1 kg, 2 kg and a 6 N/m tie. The nonzero rate squared is
        // k(1/m1 + 1/m2). The rigid mode has equal physical displacement.
        let modes = shared_spring(&[0., 0.], &[1., -1. / 2.0_f64.sqrt()], 6.).unwrap();
        assert!(modes[0].omega2.abs() < 1e-14);
        assert!((modes[1].omega2 - 9.).abs() < 1e-14);
        assert!((modes[0].shape[0] - modes[0].shape[1] / 2.0_f64.sqrt()).abs() < 1e-14);
        for mode in modes {
            assert!(mode.residual < 1e-14);
            assert!((mode.shape.iter().map(|v| v * v).sum::<f64>() - 1.).abs() < 1e-14);
        }
    }

    #[test]
    fn g3_extension_units_do_not_change_the_supported_modes() {
        let rate = [10., 16., 19.];
        let a = shared_spring(&rate, &[0.2, -0.3, 0.1], 2000.).unwrap();
        let b = shared_spring(&rate, &[200., -300., 100.], 0.002).unwrap();
        for (x, y) in a.iter().zip(b) {
            assert!((x.omega2 - y.omega2).abs() < 1e-11);
            assert!(x.residual < 1e-11 && y.residual < 1e-11);
        }
        assert!(shared_spring(&rate, &[1.; 3], -1.).is_err());
        assert!(shared_spring(&rate, &[1.; 2], 1.).is_err());
        assert!(shared_spring(&rate, &[f64::MAX; 3], 1.).is_err());
    }
}
