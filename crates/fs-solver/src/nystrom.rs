//! Deterministic Randomized Nystrom SPD preconditioner
//! (Frangella, Tropp & Udell, *SIAM J. Matrix Anal. Appl.* 44 (2023), 718–752).
//!
//! For an SPD matrix-free linear operator `A` of size `n x n`, a deterministic
//! Rademacher sketch `Omega in R^{n x l}` (`l <= MAX_NYSTROM_RANK`) requires
//! only `l` matrix-vector products `Y = A Omega` and `O(n l)` memory (checked
//! upfront against an explicit byte budget) to form an unconditionally SPD
//! low-rank spectral preconditioner:
//!
//! ```text
//! P^{-1} v = v + sum_{i=0}^{r-1} ((lambda_min + mu) / (lambda_i + mu) - 1) (u_i^T v) u_i
//! ```
//!
//! Every retained mode `u_i` has preconditioner eigenvalue `(lambda_min + mu) /
//! (lambda_i + mu) in (0, 1]`, and the orthogonal complement has eigenvalue `1`,
//! so `P^{-1}` is strictly SPD by construction for any `mu > 0` and plugs
//! directly into [`crate::krylov::CgState`] and [`crate::krylov::PminresState`]
//! via [`fs_sparse::precond::Precond`].

#![forbid(unsafe_code)]

use crate::op::LinearOp;
use crate::op::parallel::{dot, norm2};
use fs_sparse::precond::Precond;

/// Hard cap on sketch rank `l` to keep setup cost `O(l)` matvecs and dense
/// eigensolves tiny (`<= 32 x 32`).
pub const MAX_NYSTROM_RANK: usize = 32;

/// Default memory ceiling for Nystrom preconditioner factors (64 MiB).
pub const DEFAULT_NYSTROM_MAX_BYTES: usize = 64 * 1024 * 1024;

/// Typed refusal surface for [`NystromPrecond`] construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NystromError {
    /// Operator dimension must be at least 1.
    EmptyOperator,
    /// Sketch rank must lie in `1..=MAX_NYSTROM_RANK`.
    InvalidRank {
        /// Requested sketch rank.
        requested: usize,
    },
    /// Ridge regularization `mu` must be finite and strictly positive.
    InvalidRidge,
    /// Estimated factor and workspace bytes exceed `max_bytes`.
    MemoryBudgetExceeded {
        /// Required bytes for sketch + factor storage.
        required_bytes: usize,
        /// Caller-declared byte ceiling.
        max_bytes: usize,
    },
    /// Operator produced a nonfinite value during sketching.
    NonFiniteOperatorAction,
    /// Cooperative cancellation was requested during sketching.
    Cancelled,
}

impl core::fmt::Display for NystromError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "randomized Nystrom preconditioner: {self:?}")
    }
}

impl std::error::Error for NystromError {}

/// Explicit configuration and budgets for [`NystromPrecond`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NystromConfig {
    /// Target sketch rank `l` (`1..=MAX_NYSTROM_RANK`; automatically clamped to `n`).
    pub sketch_rank: usize,
    /// Regularization ridge `mu > 0` controlling spectral floor.
    pub ridge: f64,
    /// Deterministic seed driving SplitMix64 Rademacher sketch generation.
    pub seed: u64,
    /// Explicit memory ceiling [bytes] checked before any `O(n l)` allocation.
    pub max_bytes: usize,
}

impl Default for NystromConfig {
    fn default() -> Self {
        Self {
            sketch_rank: 16,
            ridge: 1.0e-2,
            seed: 0x4E59_5354_524F_4D31,
            max_bytes: DEFAULT_NYSTROM_MAX_BYTES,
        }
    }
}

/// Telemetry recorded when building a [`NystromPrecond`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NystromSetupReport {
    /// Operator dimension `n`.
    pub dim: usize,
    /// Effective sketch rank `l = min(config.sketch_rank, n)`.
    pub sketch_rank: usize,
    /// Retained numerically positive Nystrom modes `r <= l`.
    pub retained_rank: usize,
    /// Largest estimated Nystrom eigenvalue (`0.0` if `retained_rank == 0`).
    pub lambda_max_est: f64,
    /// Smallest retained Nystrom eigenvalue (`0.0` if `retained_rank < sketch_rank`).
    pub lambda_floor_est: f64,
    /// Matvecs spent in setup (`== sketch_rank`).
    pub setup_matvecs: usize,
    /// Total bytes retained in the preconditioner basis.
    pub retained_bytes: usize,
}

/// Deterministic Randomized Nystrom SPD preconditioner implementing [`Precond`].
#[derive(Debug, Clone)]
pub struct NystromPrecond {
    dim: usize,
    ridge: f64,
    lambda_floor: f64,
    /// Orthonormal Nystrom eigenvectors `u_0, ..., u_{r-1}`, each of length `dim`.
    basis: Vec<Vec<f64>>,
    /// Corresponding non-negative Nystrom eigenvalues `lambda_0 >= ... >= lambda_{r-1} >= 0`.
    eigenvalues: Vec<f64>,
    /// Precomputed modal weights `(lambda_floor + mu) / (lambda_i + mu) - 1.0`.
    modal_deltas: Vec<f64>,
    setup: NystromSetupReport,
}

impl NystromPrecond {
    /// Build a deterministic Randomized Nystrom preconditioner for an SPD
    /// [`LinearOp`] `a`.
    ///
    /// # Errors
    /// Returns [`NystromError`] on invalid rank/ridge, memory budget
    /// exceedance, or nonfinite operator outputs.
    pub fn build<A: LinearOp>(a: &A, config: NystromConfig) -> Result<Self, NystromError> {
        Self::build_controlled(a, config, || core::ops::ControlFlow::Continue(()))
    }

    /// Build a deterministic Randomized Nystrom preconditioner while polling a
    /// cooperative callback after each sketch operator application.
    ///
    /// `on_matvec` is invoked exactly once per `a.apply` call so callers can
    /// account for setup work live and abort cooperatively before launching any
    /// Krylov solves.
    ///
    /// # Errors
    /// Returns [`NystromError`] on invalid rank/ridge, memory budget
    /// exceedance, nonfinite operator outputs, or [`NystromError::Cancelled`].
    pub fn build_controlled<A: LinearOp>(
        a: &A,
        config: NystromConfig,
        mut on_matvec: impl FnMut() -> core::ops::ControlFlow<()>,
    ) -> Result<Self, NystromError> {
        let n = a.n();
        if n == 0 {
            return Err(NystromError::EmptyOperator);
        }
        if config.sketch_rank == 0 || config.sketch_rank > MAX_NYSTROM_RANK {
            return Err(NystromError::InvalidRank {
                requested: config.sketch_rank,
            });
        }
        if !config.ridge.is_finite() || config.ridge <= 0.0 {
            return Err(NystromError::InvalidRidge);
        }
        let l = config.sketch_rank.min(n);
        // Workspace holds Omega (n x l), Y (n x l), and Z/Q (n x l): 3 * n * l * 8 bytes.
        let required_bytes = n
            .checked_mul(l)
            .and_then(|nl| nl.checked_mul(3 * core::mem::size_of::<f64>()))
            .ok_or(NystromError::MemoryBudgetExceeded {
                required_bytes: usize::MAX,
                max_bytes: config.max_bytes,
            })?;
        if required_bytes > config.max_bytes {
            return Err(NystromError::MemoryBudgetExceeded {
                required_bytes,
                max_bytes: config.max_bytes,
            });
        }

        // 1. Deterministic orthonormalized Rademacher sketch Omega (n x l).
        let mut omega = generate_orthonormal_rademacher(n, l, config.seed);
        let eff_l = omega.len();
        if eff_l == 0 {
            return Ok(Self::identity_fallback(n, config.ridge, l));
        }

        // 2. Apply Y = A * Omega via matrix-free LinearOp::apply.
        let mut y_cols: Vec<Vec<f64>> = Vec::with_capacity(eff_l);
        let mut y_frob_sq = 0.0_f64;
        for col in &omega {
            let mut y = vec![0.0_f64; n];
            a.apply(col, &mut y);
            if y.iter().any(|v| !v.is_finite()) {
                return Err(NystromError::NonFiniteOperatorAction);
            }
            if on_matvec().is_break() {
                return Err(NystromError::Cancelled);
            }
            let yn = norm2(&y);
            y_frob_sq += yn * yn;
            y_cols.push(y);
        }
        let y_frob = fs_math::det::sqrt(y_frob_sq);
        if y_frob <= 1.0e-30 {
            return Ok(Self::identity_fallback(n, config.ridge, eff_l));
        }

        // 3. Stabilizing shift nu = sqrt(n) * eps * ||Y||_F, Y_nu = Y + nu * Omega.
        let nu = fs_math::det::sqrt(n as f64) * f64::EPSILON * y_frob;
        for (y, o) in y_cols.iter_mut().zip(&omega) {
            for (yi, &oi) in y.iter_mut().zip(o) {
                *yi += nu * oi;
            }
        }

        // 4. Symmetric core B = 0.5 * (Omega^T Y_nu + Y_nu^T Omega) (eff_l x eff_l).
        let mut b_mat = vec![0.0_f64; eff_l * eff_l];
        for i in 0..eff_l {
            for j in i..eff_l {
                let v = 0.5 * (dot(&omega[i], &y_cols[j]) + dot(&omega[j], &y_cols[i]));
                b_mat[i * eff_l + j] = v;
                b_mat[j * eff_l + i] = v;
            }
        }
        // Drop omega memory as soon as B is formed.
        omega.clear();
        omega.shrink_to_fit();

        // 5. Eigendecompose B = Q_b Sigma Q_b^T via pure-Rust symmetric Jacobi.
        let (sigma, q_b) = symmetric_jacobi_eigen(&b_mat, eff_l, 64);
        let sigma_max = sigma
            .iter()
            .copied()
            .fold(0.0_f64, f64::max);
        if sigma_max <= 1.0e-30 {
            return Ok(Self::identity_fallback(n, config.ridge, eff_l));
        }
        let sigma_cut = 1.0e-12 * sigma_max;
        let kept_b: Vec<usize> = (0..eff_l)
            .filter(|&k| sigma[k] > sigma_cut)
            .collect();
        if kept_b.is_empty() {
            return Ok(Self::identity_fallback(n, config.ridge, eff_l));
        }

        // 6. Form Z = Y_nu * Q_b[:, kept] * Sigma[kept]^{-1/2} (n x r_b).
        let r_b = kept_b.len();
        let mut z_cols: Vec<Vec<f64>> = Vec::with_capacity(r_b);
        for &k in &kept_b {
            let inv_sqrt = 1.0 / fs_math::det::sqrt(sigma[k]);
            let mut z = vec![0.0_f64; n];
            for j in 0..eff_l {
                let coeff = q_b[j * eff_l + k] * inv_sqrt;
                if coeff != 0.0 {
                    for (zi, &yji) in z.iter_mut().zip(&y_cols[j]) {
                        *zi += coeff * yji;
                    }
                }
            }
            z_cols.push(z);
        }
        y_cols.clear();
        y_cols.shrink_to_fit();

        // 7. Thin QR of Z = Q_z R_z via twice-orthogonalized MGS.
        let (q_z, r_z) = thin_mgs2_qr(&z_cols, 1.0e-13);
        let r = q_z.len();
        if r == 0 {
            return Ok(Self::identity_fallback(n, config.ridge, eff_l));
        }

        // 8. Form symmetric r x r Gram matrix G = R_z R_z^T (since R_z is r x r_b)
        //    so Z Z^T = Q_z (R_z R_z^T) Q_z^T, then eigendecompose G = V Lambda_z V^T.
        let mut g_mat = vec![0.0_f64; r * r];
        for i in 0..r {
            for j in i..r {
                let mut sum = 0.0_f64;
                for col in 0..r_b {
                    sum += r_z[i * r_b + col] * r_z[j * r_b + col];
                }
                g_mat[i * r + j] = sum;
                g_mat[j * r + i] = sum;
            }
        }
        let (lam_z, v_mat) = symmetric_jacobi_eigen(&g_mat, r, 64);

        // Sort eigenpairs descending by eigenvalue (deterministic tie-break by index).
        let mut order: Vec<usize> = (0..r).collect();
        order.sort_by(|&i, &j| lam_z[j].total_cmp(&lam_z[i]).then_with(|| i.cmp(&j)));

        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(r);
        let mut eigenvalues: Vec<f64> = Vec::with_capacity(r);
        for &idx in &order {
            let lam = (lam_z[idx] - nu).max(0.0);
            let mut u = vec![0.0_f64; n];
            for row in 0..r {
                let coeff = v_mat[row * r + idx];
                if coeff != 0.0 {
                    for (ui, &qri) in u.iter_mut().zip(&q_z[row]) {
                        *ui += coeff * qri;
                    }
                }
            }
            let un = norm2(&u);
            if un > 1.0e-14 {
                let inv = 1.0 / un;
                for ui in &mut u {
                    *ui *= inv;
                }
                basis.push(u);
                eigenvalues.push(lam);
            }
        }

        let retained_rank = eigenvalues.len();
        let lambda_max_est = eigenvalues.first().copied().unwrap_or(0.0);
        let lambda_floor = if retained_rank == eff_l {
            eigenvalues.last().copied().unwrap_or(0.0)
        } else {
            0.0
        };
        let modal_deltas: Vec<f64> = eigenvalues
            .iter()
            .map(|&lam| (lambda_floor + config.ridge) / (lam + config.ridge) - 1.0)
            .collect();
        let retained_bytes = retained_rank
            .saturating_mul(n)
            .saturating_mul(core::mem::size_of::<f64>());

        Ok(Self {
            dim: n,
            ridge: config.ridge,
            lambda_floor,
            basis,
            eigenvalues,
            modal_deltas,
            setup: NystromSetupReport {
                dim: n,
                sketch_rank: eff_l,
                retained_rank,
                lambda_max_est,
                lambda_floor_est: lambda_floor,
                setup_matvecs: eff_l,
                retained_bytes,
            },
        })
    }

    fn identity_fallback(dim: usize, ridge: f64, sketch_rank: usize) -> Self {
        Self {
            dim,
            ridge,
            lambda_floor: 0.0,
            basis: Vec::new(),
            eigenvalues: Vec::new(),
            modal_deltas: Vec::new(),
            setup: NystromSetupReport {
                dim,
                sketch_rank,
                retained_rank: 0,
                lambda_max_est: 0.0,
                lambda_floor_est: 0.0,
                setup_matvecs: sketch_rank,
                retained_bytes: 0,
            },
        }
    }

    /// Setup telemetry (retained rank, spectral estimates, matvec count, bytes).
    #[must_use]
    pub fn setup_report(&self) -> NystromSetupReport {
        self.setup
    }

    /// Estimated Nystrom eigenvalues in descending order.
    #[must_use]
    pub fn eigenvalues(&self) -> &[f64] {
        &self.eigenvalues
    }

    /// Ridge regularization parameter `mu`.
    #[must_use]
    pub fn ridge(&self) -> f64 {
        self.ridge
    }

    /// Spectral floor `lambda_floor`.
    #[must_use]
    pub fn lambda_floor(&self) -> f64 {
        self.lambda_floor
    }
}

impl Precond for NystromPrecond {
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        assert_eq!(r.len(), self.dim, "NystromPrecond input length mismatch");
        assert_eq!(z.len(), self.dim, "NystromPrecond output length mismatch");
        z.copy_from_slice(r);
        for (u, &delta) in self.basis.iter().zip(&self.modal_deltas) {
            let coeff = delta * dot(u, r);
            if coeff != 0.0 {
                for (zi, &ui) in z.iter_mut().zip(u) {
                    *zi += coeff * ui;
                }
            }
        }
    }
}

/// Deterministic SplitMix64 generator (no external RNG dependency).
#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn generate_orthonormal_rademacher(n: usize, l: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut state = seed;
    let inv_sqrt_n = 1.0 / fs_math::det::sqrt(n as f64);
    let mut raw: Vec<Vec<f64>> = Vec::with_capacity(l);
    for _ in 0..l {
        let mut col = Vec::with_capacity(n);
        for _ in 0..n {
            let bit = splitmix64(&mut state) & 1;
            col.push(if bit == 0 { inv_sqrt_n } else { -inv_sqrt_n });
        }
        raw.push(col);
    }
    let (q, _) = thin_mgs2_qr(&raw, 1.0e-13);
    q
}

/// Twice-orthogonalized Modified Gram-Schmidt thin QR of column vectors `cols`.
/// Returns `(Q_cols, R_row_major)` where `R` has shape `r x m` (`r <= m`).
pub(crate) fn thin_mgs2_qr(cols: &[Vec<f64>], drop_rel_tol: f64) -> (Vec<Vec<f64>>, Vec<f64>) {
    let m = cols.len();
    if m == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut q_cols: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut r_entries: Vec<Vec<f64>> = Vec::new();

    for (j, orig) in cols.iter().enumerate() {
        let orig_norm = norm2(orig);
        if orig_norm <= 1.0e-15 || !orig_norm.is_finite() {
            continue;
        }
        let mut v = orig.clone();
        let cur_r = q_cols.len();
        let mut proj = vec![0.0_f64; cur_r];
        for _pass in 0..2 {
            for (i, qi) in q_cols.iter().enumerate() {
                let d = dot(qi, &v);
                proj[i] += d;
                for (vk, &qik) in v.iter_mut().zip(qi) {
                    *vk -= d * qik;
                }
            }
        }
        for i in 0..cur_r {
            r_entries[i][j] = proj[i];
        }
        let vn = norm2(&v);
        if vn.is_finite() && vn > drop_rel_tol * orig_norm && vn > 1.0e-15 {
            let inv = 1.0 / vn;
            for vk in &mut v {
                *vk *= inv;
            }
            q_cols.push(v);
            let mut new_row = vec![0.0_f64; m];
            new_row[j] = vn;
            r_entries.push(new_row);
        }
    }

    let r = q_cols.len();
    let mut r_flat = vec![0.0_f64; r * m];
    for i in 0..r {
        for j in 0..m {
            r_flat[i * m + j] = r_entries[i][j];
        }
    }
    (q_cols, r_flat)
}

/// Deterministic cyclic Jacobi eigensolver for small symmetric dense matrices
/// `a` (`k x k`, row-major). Returns `(eigenvalues, eigenvectors_row_major)`
/// where column `j` of `eigenvectors` is the unit eigenvector for
/// `eigenvalues[j]`.
pub(crate) fn symmetric_jacobi_eigen(
    a: &[f64],
    k: usize,
    max_sweeps: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut d = a.to_vec();
    let mut v = vec![0.0_f64; k * k];
    for i in 0..k {
        v[i * k + i] = 1.0;
    }
    if k <= 1 {
        let evals = if k == 1 { vec![d[0]] } else { Vec::new() };
        return (evals, v);
    }

    for _sweep in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..k {
            for q in (p + 1)..k {
                max_off = max_off.max(d[p * k + q].abs());
            }
        }
        let scale = (0..k)
            .map(|i| d[i * k + i].abs())
            .fold(1.0_f64, f64::max);
        if max_off <= 1.0e-14 * scale {
            break;
        }

        for p in 0..k {
            for q in (p + 1)..k {
                let apq = d[p * k + q];
                if apq.abs() <= 1.0e-15 * scale {
                    continue;
                }
                let app = d[p * k + p];
                let aqq = d[q * k + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + fs_math::det::sqrt(1.0 + tau * tau))
                } else {
                    -1.0 / (-tau + fs_math::det::sqrt(1.0 + tau * tau))
                };
                let c = 1.0 / fs_math::det::sqrt(1.0 + t * t);
                let s = t * c;

                d[p * k + p] = app - t * apq;
                d[q * k + q] = aqq + t * apq;
                d[p * k + q] = 0.0;
                d[q * k + p] = 0.0;

                for r in 0..k {
                    if r != p && r != q {
                        let arp = d[r * k + p];
                        let arq = d[r * k + q];
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        d[r * k + p] = nrp;
                        d[p * k + r] = nrp;
                        d[r * k + q] = nrq;
                        d[q * k + r] = nrq;
                    }
                }
                for r in 0..k {
                    let vrp = v[r * k + p];
                    let vrq = v[r * k + q];
                    v[r * k + p] = c * vrp - s * vrq;
                    v[r * k + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let evals = (0..k).map(|i| d[i * k + i]).collect();
    (evals, v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::krylov::CgState;
    use fs_sparse::precond::IdentityPrecond;

    /// Synthetic ill-conditioned SPD operator with 8 strong stiff/penalty modes
    /// (eigenvalues 1e4..8e4) plus a smooth 1-D discrete Laplacian bulk (~O(1)).
    struct SpikedLaplacianOp {
        n: usize,
        spikes: Vec<(Vec<f64>, f64)>,
    }

    impl SpikedLaplacianOp {
        fn new(n: usize, num_spikes: usize) -> Self {
            let mut spikes = Vec::with_capacity(num_spikes);
            for s in 0..num_spikes {
                let mut u = vec![0.0_f64; n];
                for (i, ui) in u.iter_mut().enumerate() {
                    let angle = core::f64::consts::PI * ((s + 1) as f64) * ((i + 1) as f64)
                        / ((n + 1) as f64);
                    *ui = angle.sin();
                }
                let un = norm2(&u);
                for ui in &mut u {
                    *ui /= un;
                }
                let weight = 1.0e4 * ((s + 1) as f64);
                spikes.push((u, weight));
            }
            Self { n, spikes }
        }
    }

    impl LinearOp for SpikedLaplacianOp {
        fn n(&self) -> usize {
            self.n
        }
        fn apply(&self, x: &[f64], y: &mut [f64]) {
            for i in 0..self.n {
                let left = if i > 0 { x[i - 1] } else { 0.0 };
                let right = if i + 1 < self.n { x[i + 1] } else { 0.0 };
                y[i] = 2.05 * x[i] - 0.5 * left - 0.5 * right;
            }
            for (u, w) in &self.spikes {
                let c = *w * dot(u, x);
                for (yi, &ui) in y.iter_mut().zip(u) {
                    *yi += c * ui;
                }
            }
        }
        fn apply_transpose(&self, x: &[f64], y: &mut [f64]) {
            // Symmetric SPD operator.
            self.apply(x, y);
        }
    }

    #[test]
    fn nystrom_precond_dramatically_accelerates_pcg_and_matches_true_solution() {
        let n = 200;
        let op = SpikedLaplacianOp::new(n, 16);
        let x_true: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin() + 0.5).collect();
        let mut b = vec![0.0_f64; n];
        op.apply(&x_true, &mut b);

        // Baseline unpreconditioned CG.
        let mut cg_plain = CgState::new(&op, &IdentityPrecond, &b);
        let rep_plain = cg_plain.run(&op, &IdentityPrecond, 1.0e-10, 400);
        assert!(rep_plain.converged, "plain CG did not converge: {rep_plain:?}");

        // Nystrom-preconditioned CG (rank 24, ridge 1.0).
        let nys = NystromPrecond::build(
            &op,
            NystromConfig {
                sketch_rank: 24,
                ridge: 1.0,
                seed: 42,
                max_bytes: DEFAULT_NYSTROM_MAX_BYTES,
            },
        )
        .unwrap();
        assert!(nys.setup_report().retained_rank >= 16);
        assert!(nys.setup_report().lambda_max_est > 1.0e5);

        let mut cg_nys = CgState::new(&op, &nys, &b);
        let rep_nys = cg_nys.run(&op, &nys, 1.0e-10, 400);
        assert!(rep_nys.converged, "Nystrom PCG did not converge: {rep_nys:?}");

        // True Euclidean residual parity.
        let mut ax = vec![0.0_f64; n];
        op.apply(&cg_nys.x, &mut ax);
        let diff: Vec<f64> = b.iter().zip(&ax).map(|(bi, ai)| bi - ai).collect();
        let true_rel = norm2(&diff) / norm2(&b);
        assert!(true_rel < 1.0e-9, "true residual too large: {true_rel:.3e}");

        // Huge iteration drop: spiked modes deflated in setup!
        assert!(
            rep_nys.iters * 3 <= rep_plain.iters,
            "expected >=3x CG iteration drop: nystrom={} vs plain={}",
            rep_nys.iters,
            rep_plain.iters
        );
    }

    #[test]
    fn nystrom_precond_is_strictly_spd_and_refuses_bad_budgets() {
        let op = SpikedLaplacianOp::new(32, 3);
        assert_eq!(
            NystromPrecond::build(
                &op,
                NystromConfig {
                    sketch_rank: 0,
                    ..NystromConfig::default()
                }
            )
            .unwrap_err(),
            NystromError::InvalidRank { requested: 0 }
        );
        assert_eq!(
            NystromPrecond::build(
                &op,
                NystromConfig {
                    ridge: 0.0,
                    ..NystromConfig::default()
                }
            )
            .unwrap_err(),
            NystromError::InvalidRidge
        );
        assert!(matches!(
            NystromPrecond::build(
                &op,
                NystromConfig {
                    max_bytes: 16,
                    ..NystromConfig::default()
                }
            ),
            Err(NystromError::MemoryBudgetExceeded { .. })
        ));

        let nys = NystromPrecond::build(&op, NystromConfig::default()).unwrap();
        let mut z = vec![0.0_f64; 32];
        for k in 0..8 {
            let v: Vec<f64> = (0..32)
                .map(|i| (((i + 1) * (k + 3)) as f64).cos())
                .collect();
            nys.apply(&v, &mut z);
            let vz = dot(&v, &z);
            assert!(vz > 0.0, "Nystrom preconditioner must be strictly SPD, got {vz}");
        }
    }

    #[test]
    fn nystrom_build_controlled_cancels_after_exact_matvec_count() {
        let op = SpikedLaplacianOp::new(32, 3);
        let mut seen = 0usize;
        let err = NystromPrecond::build_controlled(
            &op,
            NystromConfig {
                sketch_rank: 12,
                ..NystromConfig::default()
            },
            || {
                seen += 1;
                if seen >= 3 {
                    core::ops::ControlFlow::Break(())
                } else {
                    core::ops::ControlFlow::Continue(())
                }
            },
        )
        .unwrap_err();
        assert_eq!(err, NystromError::Cancelled);
        assert_eq!(seen, 3);
    }
}
