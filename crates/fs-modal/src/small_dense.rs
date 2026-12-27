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
//! Row-major `n x n` slices throughout. Inner loops run along rows: a board of
//! 512 coordinates is rebuilt at every onset, and loops down its columns took
//! most of a render's time. Each element still sees the same operations in the
//! same order as the textbook triple loop, so the layout does not change a bit.

use fs_la::eigen::householder_eigh;
use std::ops::{Add, AddAssign, Mul};

/// Rows of the inner factor kept in cache at a time.
const BLOCK: usize = 32;

/// `out += w[0] rows[0] + w[1] rows[1] + ..`, one row after the other.
/// `rows` starts at the first wanted element; successive rows are `n` apart.
fn add_rows(out: &mut [f64], weights: impl ExactSizeIterator<Item = f64>, rows: &[f64], n: usize) {
    let len = out.len();
    let count = weights.len();
    let mut weights = weights;
    let mut at = 0;
    while at + 4 <= count {
        let w: [f64; 4] = std::array::from_fn(|_| weights.next().unwrap_or(0.0));
        let [a, b, c, d] = std::array::from_fn(|q| &rows[(at + q) * n..][..len]);
        for ((((o, a), b), c), d) in out.iter_mut().zip(a).zip(b).zip(c).zip(d) {
            *o = (((*o + w[0] * a) + w[1] * b) + w[2] * c) + w[3] * d;
        }
        at += 4;
    }
    for w in weights {
        for (o, a) in out.iter_mut().zip(&rows[at * n..][..len]) {
            *o += w * a;
        }
        at += 1;
    }
}

/// `out += sum_i weights[i] rows[i]`, for contiguous rows as long as `out`,
/// one row after the other.
pub fn weighted_rows(weights: &[f64], rows: &[f64], out: &mut [f64]) {
    let n = out.len();
    add_rows(out, weights.iter().copied(), rows, n);
}

/// A real number in one of the two storage widths.
trait Real: Copy + Default + AddAssign + Add<Output = Self> + Mul<Output = Self> {}
impl Real for f32 {}
impl Real for f64 {}

/// `(s0 + s1) + (s2 + s3) + ..` of a power of two lanes.
#[inline]
fn lane_sum<T: Real, const L: usize>(mut s: [T; L]) -> T {
    let mut width = L;
    while width > 1 {
        width /= 2;
        for i in 0..width {
            s[i] = s[2 * i] + s[2 * i + 1];
        }
    }
    s[0]
}

/// `out = A x` for a symmetric `A`, reading its upper triangle only: half the
/// memory traffic of the full product, which is what bounds it once `A` has
/// left the near cache. The sums are grouped differently from a row by row
/// product, so the two agree to rounding and not bit for bit.
pub fn symmetric_product(a: &[f64], x: &[f64], out: &mut [f64]) {
    half_product::<f64, 4>(a, x, out);
}

/// `symmetric_product` in single precision: a quarter of the full product's
/// memory traffic. For a matrix that is itself a small correction, such as
/// the part `1 - exp(-X)` that a step of damping takes away: the rounding is
/// then relative to the correction and not to the motion.
pub fn symmetric_product_single(a: &[f32], x: &[f32], out: &mut [f32]) {
    half_product::<f32, 8>(a, x, out);
}

/// `out[b][i] = a[i] . x[b]` in single precision, for one or more vectors of
/// `n` numbers and results that are recorded or drawn, never fed back into a
/// motion. A large matrix passes through the cache once for the whole block.
pub fn product_single(a: &[f32], n: usize, x: &[f32], out: &mut [f32]) {
    let m = a.len() / n;
    for (quad, rows) in a.chunks(4 * n).enumerate() {
        for (x, out) in x.chunks_exact(n).zip(out.chunks_exact_mut(m)) {
            let out = &mut out[4 * quad..];
            if rows.len() == 4 * n {
                out[..4].copy_from_slice(&dots::<4>(
                    std::array::from_fn(|i| &rows[i * n..(i + 1) * n]),
                    x,
                ));
            } else {
                for (row, y) in rows.chunks_exact(n).zip(out) {
                    [*y] = dots([row], x);
                }
            }
        }
    }
}

/// The products of `R` rows with one vector, in one sweep of it.
#[inline]
fn dots<const R: usize>(rows: [&[f32]; R], x: &[f32]) -> [f32; R] {
    const L: usize = 16;
    let rows = rows.map(|row| row.as_chunks::<L>());
    let (x_lanes, x_tail) = x.as_chunks::<L>();
    let mut sums = [[0.0_f32; L]; R];
    for (j, v) in x_lanes.iter().enumerate() {
        for (sum, (lanes, _)) in sums.iter_mut().zip(&rows) {
            let c = &lanes[j];
            for l in 0..L {
                sum[l] += c[l] * v[l];
            }
        }
    }
    std::array::from_fn(|i| {
        lane_sum(sums[i])
            + rows[i]
                .1
                .iter()
                .zip(x_tail)
                .map(|(c, v)| c * v)
                .sum::<f32>()
    })
}

fn half_product<T: Real, const L: usize>(a: &[T], x: &[T], out: &mut [T]) {
    let n = x.len();
    out.fill(T::default());
    for i in (0..n).step_by(4) {
        let to = (i + 4).min(n);
        for p in i..to {
            for q in i..to {
                out[p] += a[p.min(q) * n + p.max(q)] * x[q];
            }
        }
        if to == n {
            break;
        }
        let weights: [T; 4] = std::array::from_fn(|q| x[i + q]);
        let rows: [_; 4] =
            std::array::from_fn(|q| a[(i + q) * n + to..(i + q + 1) * n].as_chunks::<L>());
        let (x_lanes, x_tail) = x[to..].as_chunks::<L>();
        let (head, right) = out.split_at_mut(to);
        let (out_lanes, out_tail) = right.as_chunks_mut::<L>();
        let mut sums = [[T::default(); L]; 4];
        for (j, (o, v)) in out_lanes.iter_mut().zip(x_lanes).enumerate() {
            let mut kept = *o;
            for ((sum, (lanes, _)), w) in sums.iter_mut().zip(&rows).zip(&weights) {
                let c = &lanes[j];
                for l in 0..L {
                    sum[l] += c[l] * v[l];
                    kept[l] += c[l] * *w;
                }
            }
            *o = kept;
        }
        for (((sum, (_, tail)), w), y) in sums
            .into_iter()
            .zip(&rows)
            .zip(&weights)
            .zip(&mut head[i..])
        {
            let mut total = lane_sum(sum);
            for ((c, v), o) in tail.iter().zip(x_tail).zip(out_tail.iter_mut()) {
                total += *c * *v;
                *o += *c * *w;
            }
            *y += total;
        }
    }
}

fn transposed(a: &[f64], n: usize) -> Vec<f64> {
    let mut t = vec![0.0; n * n];
    for (i, row) in a.chunks_exact(n).enumerate() {
        for (j, &x) in row.iter().enumerate() {
            t[j * n + i] = x;
        }
    }
    t
}

/// `A B`.
#[must_use]
pub fn product(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for from in (0..n).step_by(BLOCK) {
        let to = (from + BLOCK).min(n);
        for (row, weights) in out.chunks_exact_mut(n).zip(a.chunks_exact(n)) {
            add_rows(row, weights[from..to].iter().copied(), &b[from * n..], n);
        }
    }
    out
}

/// `A^T B` where the result is known to be symmetric, as for `B = C A` with a
/// symmetric `C`: the upper triangle is summed and mirrored.
#[must_use]
pub fn symmetric_congruence(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for from in (0..n).step_by(BLOCK) {
        let to = (from + BLOCK).min(n);
        for i in 0..n {
            add_rows(
                &mut out[i * n + i..(i + 1) * n],
                (from..to).map(|k| a[k * n + i]),
                &b[from * n + i..],
                n,
            );
        }
    }
    mirror(&mut out, n);
    out
}

/// Copy the upper triangle into the lower one.
fn mirror(a: &mut [f64], n: usize) {
    for i in 0..n {
        for j in i + 1..n {
            a[j * n + i] = a[i * n + j];
        }
    }
}

/// `L^-1 B` for a lower triangular `L`.
fn lower_solve(l: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut x = b.to_vec();
    for i in 0..n {
        let (above, rest) = x.split_at_mut(i * n);
        let row = &mut rest[..n];
        add_rows(row, l[i * n..i * n + i].iter().map(|v| -v), above, n);
        for v in row {
            *v /= l[i * n + i];
        }
    }
    x
}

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
    for i in 0..n {
        let (above, rest) = w.split_at_mut(i * n);
        for (k, lik) in l[i * n..i * n + i].iter().enumerate() {
            for (x, y) in rest[..=k].iter_mut().zip(&above[k * n..]) {
                *x -= lik * y;
            }
        }
        for x in &mut rest[..i] {
            *x /= l[i * n + i];
        }
        rest[i] = 1.0 / l[i * n + i];
    }
    let mut inverse = vec![0.0; n * n];
    for (k, row) in w.chunks_exact(n).enumerate() {
        for (i, wki) in row[..=k].iter().enumerate() {
            for (x, y) in inverse[i * n + i..=i * n + k].iter_mut().zip(&row[i..=k]) {
                *x += wki * y;
            }
        }
    }
    mirror(&mut inverse, n);
    if inverse.iter().any(|x| !x.is_finite()) {
        return Err(format!("{what} inverse overflow"));
    }
    Ok(inverse)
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
fn jacobi(a: &mut [f64], n: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
    let mut vt = vec![0.0; n * n];
    for i in 0..n {
        vt[i * n + i] = 1.0;
    }
    let limit = 100;
    for sweep in 0..=limit {
        if diagonalized(a, n)? {
            return Ok(((0..n).map(|i| a[i * n + i]).collect(), vt));
        }
        if sweep == limit {
            break;
        }
        for p in 0..n.saturating_sub(1) {
            for q in p + 1..n {
                let apq = a[p * n + q];
                let (app, aqq) = (a[p * n + p], a[q * n + q]);
                if apq.abs() < 1e-300 {
                    continue;
                }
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
    let (values, vectors) = jacobi(&mut k, n)?;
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
    let x = transposed(&lower_solve(&l, k, n), n);
    let mut c = transposed(&lower_solve(&l, &x, n), n);
    for i in 0..n {
        for j in i + 1..n {
            let mean = 0.5 * (c[i * n + j] + c[j * n + i]);
            c[i * n + j] = mean;
            c[j * n + i] = mean;
        }
    }
    // Householder and QL, not Jacobi: 0.08 s against 3.7 s at n = 512, with
    // the smaller residual. Eigenvectors are columns, eigenvalues ascend.
    let (lambda, mut phi) = householder_eigh(&c, n);
    // Back-substitute L^T phi = y, all modes at once.
    for i in (0..n).rev() {
        let (head, below) = phi.split_at_mut((i + 1) * n);
        let row = &mut head[i * n..];
        add_rows(row, (i + 1..n).map(|k| -l[k * n + i]), below, n);
        for v in row {
            *v /= l[i * n + i];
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
        // Both `term` and `x` are symmetric, and so is their product (each is
        // a power of the same matrix): sum its upper triangle and mirror it.
        next.fill(0.0);
        for from in (0..n).step_by(BLOCK) {
            let to = (from + BLOCK).min(n);
            for i in 0..n {
                add_rows(
                    &mut next[i * n + i..(i + 1) * n],
                    term[i * n + from..i * n + to].iter().copied(),
                    &x[from * n + i..],
                    n,
                );
            }
        }
        for v in &mut next {
            *v *= inv_order;
        }
        mirror(&mut next, n);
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

    /// A fixed scattered matrix; symmetric on request.
    fn scattered(n: usize, symmetric: bool) -> Vec<f64> {
        (0..n * n)
            .map(|at| {
                let (i, j) = if symmetric {
                    ((at / n).min(at % n), (at / n).max(at % n))
                } else {
                    (at / n, at % n)
                };
                ((i * 7919 + j * 104_729 + i * j) % 2003) as f64 / 2003.0 - 0.45
            })
            .collect()
    }

    #[test]
    fn g1_a_train_of_wagons_between_buffers_has_its_textbook_modes() {
        // n equal wagons joined by equal springs and tied to both walls:
        // lambda_j = 4 (k/m) sin^2(j pi / 2(n+1)), shapes sin(i j pi / (n+1)).
        // Large enough that the work arrays leave the near cache.
        let (n, m, k) = (257_usize, 2.5_f64, 40.0_f64);
        let mut mass = vec![0.0; n * n];
        let mut stiffness = vec![0.0; n * n];
        for i in 0..n {
            mass[i * n + i] = m;
            stiffness[i * n + i] = 2.0 * k;
            if i + 1 < n {
                stiffness[i * n + i + 1] = -k;
                stiffness[(i + 1) * n + i] = -k;
            }
        }
        let step = std::f64::consts::PI / (n + 1) as f64;
        let textbook = |j: usize| 4.0 * k / m * (0.5 * step * j as f64).sin().powi(2);
        let (lambda, phi) = eigh_gen(&stiffness, &mass, n).unwrap();
        for j in 0..n {
            assert!(
                (lambda[j] - textbook(j + 1)).abs() < 1e-12 * 4.0 * k / m,
                "mode {j}: {}",
                lambda[j]
            );
            let scale = (2.0 / (m * (n + 1) as f64)).sqrt() * phi[j].signum();
            for i in 0..n {
                let shape = scale * (step * ((i + 1) * (j + 1)) as f64).sin();
                assert!(
                    (phi[i * n + j] - shape).abs() < 1e-9,
                    "wagon {i} in mode {j}"
                );
            }
        }
        // Take away nine tenths of the mass that moves in the lowest mode. That
        // mode alone rises tenfold and lands between the third and the fourth.
        for i in 0..n {
            for j in 0..n {
                mass[i * n + j] -= 0.9 * m * 2.0 / (n + 1) as f64
                    * (step * (i + 1) as f64).sin()
                    * (step * (j + 1) as f64).sin();
            }
        }
        let (lambda, phi) = eigh_gen(&stiffness, &mass, n).unwrap();
        for (l, expected) in
            lambda
                .iter()
                .zip([textbook(2), textbook(3), 10.0 * textbook(1), textbook(4)])
        {
            assert!((l / expected - 1.0).abs() < 1e-9, "{l} against {expected}");
        }
        let unit = symmetric_congruence(&phi, &product(&mass, &phi, n), n);
        let diagonal = symmetric_congruence(&phi, &product(&stiffness, &phi, n), n);
        for i in 0..n {
            for j in 0..n {
                let (one, l) = if i == j { (1.0, lambda[i]) } else { (0.0, 0.0) };
                assert!((unit[i * n + j] - one).abs() < 1e-12);
                assert!((diagonal[i * n + j] - l).abs() < 1e-12 * lambda[n - 1]);
            }
        }
    }

    #[test]
    fn g0_row_products_equal_the_plain_sums_bit_for_bit() {
        for n in [1_usize, 3, 4, 31, 33, 70] {
            let (a, b) = (scattered(n, false), scattered(n, true));
            let plain: Vec<f64> = (0..n * n)
                .map(|at| (0..n).fold(0.0, |s, k| s + a[at / n * n + k] * b[k * n + at % n]))
                .collect();
            assert_eq!(product(&a, &b, n), plain);
            let forward = product(&b, &a, n);
            let congruence = symmetric_congruence(&a, &forward, n);
            for i in 0..n {
                for j in i..n {
                    let sum = (0..n).fold(0.0, |s, k| s + a[k * n + i] * forward[k * n + j]);
                    assert_eq!(congruence[i * n + j], sum);
                    assert_eq!(congruence[j * n + i], sum);
                }
            }
            let mut rows = vec![0.25; n];
            weighted_rows(&a[..n], &b, &mut rows);
            for (j, x) in rows.iter().enumerate() {
                assert_eq!(*x, (0..n).fold(0.25, |s, k| s + a[k] * b[k * n + j]));
            }
        }
    }

    #[test]
    fn g1_half_storage_product_reads_the_upper_triangle_only() {
        for n in [1_usize, 4, 5, 8, 30, 67, 256] {
            let mut a = scattered(n, true);
            let x: Vec<f64> = (0..n).map(|i| (0.37 * i as f64).sin()).collect();
            let full: Vec<f64> = a
                .chunks_exact(n)
                .map(|row| row.iter().zip(&x).map(|(c, v)| c * v).sum())
                .collect();
            for i in 0..n {
                a[i * n..i * n + i].fill(f64::NAN);
            }
            let mut half = vec![f64::NAN; n];
            symmetric_product(&a, &x, &mut half);
            for (h, f) in half.iter().zip(&full) {
                assert!(
                    (h - f).abs() < 1e-15 * (4 * n) as f64,
                    "{h} against {f} at n = {n}"
                );
            }
            let single: Vec<f32> = a.iter().map(|v| *v as f32).collect();
            let x: Vec<f32> = x.iter().map(|v| *v as f32).collect();
            let mut half = vec![f32::NAN; n];
            symmetric_product_single(&single, &x, &mut half);
            for (h, f) in half.iter().zip(&full) {
                assert!(
                    (f64::from(*h) - f).abs() < 1e-7 * (4 * n) as f64,
                    "{h} against {f} at n = {n}"
                );
            }
        }
    }

    #[test]
    fn g1_single_row_products_keep_seven_digits() {
        let single = |v: &[f64]| v.iter().map(|v| *v as f32).collect::<Vec<_>>();
        for n in [1_usize, 7, 8, 16, 24, 30, 67, 256] {
            for (rows, block) in [(1_usize, 1_usize), (3, 2), (4, 5), (9, 3)] {
                let a: Vec<f64> = scattered(n.max(rows), false)[..rows * n].to_vec();
                let x: Vec<f64> = (0..n * block).map(|i| (0.37 * i as f64).sin()).collect();
                let mut out = vec![f32::NAN; rows * block];
                product_single(&single(&a), n, &single(&x), &mut out);
                for (x, out) in x.chunks_exact(n).zip(out.chunks_exact(rows)) {
                    for (row, o) in a.chunks_exact(n).zip(out) {
                        let sum: f64 = row.iter().zip(x).map(|(c, v)| c * v).sum();
                        assert!(
                            (sum - f64::from(*o)).abs() < 1e-7 * (4 * n) as f64,
                            "{o} against {sum}, {rows} rows of {n}"
                        );
                    }
                }
            }
        }
    }

    /// Railway wagons whose buffers are viscous: over many steps, taking away
    /// the single-precision part `1 - exp(-X)` follows the exact decay, and
    /// the common speed of the free train is not damped.
    #[test]
    fn g1_decay_through_its_small_part_follows_the_exact_flow() {
        let n = 24;
        let mut x = vec![0.0; n * n];
        for i in 1..n {
            let rate = 1e-3 * (1.0 + 0.1 * i as f64);
            for (p, q, sign) in [
                (i, i, 1.0),
                (i - 1, i - 1, 1.0),
                (i, i - 1, -1.0),
                (i - 1, i, -1.0),
            ] {
                x[p * n + q] += sign * rate;
            }
        }
        let flow = exp_neg_small(&x, n).unwrap();
        let taken: Vec<f32> = (0..n * n)
            .map(|at| (f64::from(u8::from(at / n == at % n)) - flow[at]) as f32)
            .collect();
        let start: Vec<f64> = (0..n).map(|i| 1.0 + (1.3 * i as f64).sin()).collect();
        let (mut exact, mut kept) = (start.clone(), start.clone());
        let mut change = vec![0.0; n];
        for _ in 0..20_000 {
            exact = flow
                .chunks_exact(n)
                .map(|row| row.iter().zip(&exact).map(|(a, b)| a * b).sum())
                .collect();
            let speed: Vec<f32> = kept.iter().map(|v| *v as f32).collect();
            symmetric_product_single(&taken, &speed, &mut change);
            for (v, d) in kept.iter_mut().zip(&change) {
                *v -= f64::from(*d);
            }
        }
        let mean = start.iter().sum::<f64>() / n as f64;
        for (k, e) in kept.iter().zip(&exact) {
            assert!((k - e).abs() < 2e-5, "{k} against {e}");
        }
        assert!((kept.iter().sum::<f64>() / n as f64 - mean).abs() < 2e-5);
    }

    #[test]
    fn g1_series_exponential_matches_the_spectral_one() {
        let n = 45;
        let mut x = scattered(n, true);
        for v in &mut x {
            *v *= 0.2 / n as f64;
        }
        let one: Vec<f64> = (0..n * n)
            .map(|at| if at / n == at % n { 1.0 } else { 0.0 })
            .collect();
        let (lambda, phi) = eigh_gen(&x, &one, n).unwrap();
        let series = exp_neg_small(&x, n).unwrap();
        let inverse = spd_inverse(&series, n, "decay").unwrap();
        for i in 0..n {
            for j in 0..n {
                let modal = |sign: f64| {
                    (0..n)
                        .map(|m| phi[i * n + m] * (sign * lambda[m]).exp() * phi[j * n + m])
                        .sum::<f64>()
                };
                assert!((series[i * n + j] - modal(-1.0)).abs() < 1e-14);
                assert!((inverse[i * n + j] - modal(1.0)).abs() < 1e-14);
            }
        }
    }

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
