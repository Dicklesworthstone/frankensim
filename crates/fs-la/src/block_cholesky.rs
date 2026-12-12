//! Sparse-tile reverse block Cholesky and augmented-border fused factorize+solve
//! kernels (Dec-2026 MJWarp `block_cholesky.py` CPU reference & Spark GPU contract,
//! Round-3 `O6` / `4c5d2d3` / `90ac26d`).
//!
//! ## Algorithms
//! 1. **64-bit bitmask sparse-tile reverse block Cholesky**
//!    ([`sparse_tile_reverse_cholesky_solve_f64`], [`sparse_tile_reverse_cholesky_solve_f32`]):
//!    factors symmetric positive-definite `A = R * R^T` in `B × B` tile coordinates
//!    (`tk = ntiles - 1` down to `0`), skipping zero tiles via 64-bit `row_mask` /
//!    `col_mask` bit-iteration (`trailing_zeros()`, `m &= m - 1`) and skipping pure
//!    diagonal decoupled tiles (`tile_is_diag`) in `O(B)`. Eliminates leaves before
//!    roots so kinematic-tree Hessians incur zero cross-branch fill-in.
//! 2. **Augmented-border fused Cholesky factorize+solve**
//!    ([`augmented_cholesky_factorize_solve_f64`], [`augmented_cholesky_factorize_solve_f32`]):
//!    factors `A = U^T U` while folding the right-hand side `b` as the trailing
//!    augmented column of the upper-triangular pass, producing `y = U^{-T} b` during
//!    factorization with zero separate forward-substitution pass, followed by backward
//!    substitution `U x = y` and optional fused Newton decrement `(x^T b, ||x||^2)`.
//!
//! ## Determinism & `f32` hygiene (`90ac26d`)
//! - `#![forbid(unsafe_code)]`, strictly FMA-off (`(a * b) + c`), zero `HashMap`.
//! - `f32` kernels keep every inner-loop multiply, subtract, divide, and square root
//!   strictly in `f32` with zero accidental `f64` promotion, matching Spark GPU `f32`
//!   numeric behavior.

#![forbid(unsafe_code)]

use core::fmt;

/// Default minimum diagonal pivot for `f64` block Cholesky kernels.
pub const DEFAULT_BLOCK_MIN_DIAG_F64: f64 = 1.0e-15;

/// Default minimum diagonal pivot for `f32` block Cholesky kernels.
pub const DEFAULT_BLOCK_MIN_DIAG_F32: f32 = 1.0e-12;

/// Typed error returned by sparse-tile and augmented-border block Cholesky kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockCholeskyError {
    /// Dimension, block size, or buffer length did not match contract.
    InvalidDimension {
        /// Machine-stable explanation.
        reason: &'static str,
    },
    /// Input matrix or vector contained `NaN` or infinity.
    NonFiniteInput {
        /// Parameter name.
        field: &'static str,
    },
    /// Diagonal pivot fell below `min_diag` or turned non-positive/non-finite.
    NotPositiveDefinite {
        /// Global row/column index of the failing pivot.
        pivot_index: usize,
    },
}

impl fmt::Display for BlockCholeskyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimension { reason } => write!(f, "block Cholesky invalid dimension: {reason}"),
            Self::NonFiniteInput { field } => write!(f, "block Cholesky non-finite input in `{field}`"),
            Self::NotPositiveDefinite { pivot_index } => {
                write!(f, "block Cholesky non-SPD pivot at index {pivot_index}")
            }
        }
    }
}

impl std::error::Error for BlockCholeskyError {}

/// Execution statistics emitted by sparse-tile reverse block Cholesky kernels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockCholeskyStats {
    /// Total tile count along each matrix dimension (`ceil(n / block_size)`).
    pub ntiles: usize,
    /// Tile edge size `B`.
    pub block_size: usize,
    /// Number of diagonal tiles skipped via `tile_is_diag` fast `O(B)` scaling.
    pub skipped_diag_tiles: usize,
    /// Number of nonzero off-diagonal upper tiles in the reverse-chordal closure.
    pub active_upper_tiles: usize,
    /// Total `B×B×B` tile GEMM/SYRK operations executed during reverse factorization.
    pub tile_gemm_ops_executed: usize,
    /// Equivalent dense tile GEMM/SYRK operations (`ntiles * (ntiles - 1) * (ntiles + 1) / 6`).
    pub dense_tile_gemm_ops: usize,
}

/// 64-bit bitmask symbolic tile sparsity descriptor for reverse block Cholesky
/// (`A = R * R^T`, `R` block-upper-triangular).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SparseTileMask {
    /// Original unpadded matrix dimension `n`.
    pub dim: usize,
    /// Tile edge size `B >= 1`.
    pub block_size: usize,
    /// Number of tiles `ntiles = ceil(dim / block_size)`.
    pub ntiles: usize,
    /// Number of 64-bit bitmask words per tile row/column (`ceil(ntiles / 64)`).
    pub nwords: usize,
    /// For each tile `ti`, bit `tj` (`tj > ti`) is set iff `R_{ti, tj}` is nonzero.
    /// Layout: `row_mask[ti * nwords + w]`.
    pub row_mask: Vec<u64>,
    /// For each tile `tk`, bit `ti` (`ti < tk`) is set iff `R_{ti, tk}` is nonzero.
    /// Layout: `col_mask[tk * nwords + w]`.
    pub col_mask: Vec<u64>,
    /// `true` iff tile `tk` has no off-diagonal tile couplings and its diagonal `B×B`
    /// block is strictly diagonal (solved in `O(B)` without Cholesky).
    pub tile_is_diag: Vec<bool>,
}

impl SparseTileMask {
    /// Build a reverse-chordal-closed tile sparsity mask from a symmetric `n × n`
    /// row-major `f64` matrix `a` with tile edge size `block_size`.
    ///
    /// # Errors
    /// Returns [`BlockCholeskyError::InvalidDimension`] if `block_size == 0` or `a.len() != n * n`.
    pub fn from_dense_f64(
        a: &[f64],
        n: usize,
        block_size: usize,
    ) -> Result<Self, BlockCholeskyError> {
        if block_size == 0 {
            return Err(BlockCholeskyError::InvalidDimension {
                reason: "block_size must be >= 1",
            });
        }
        let nn = n
            .checked_mul(n)
            .ok_or(BlockCholeskyError::InvalidDimension {
                reason: "n * n overflow",
            })?;
        if a.len() != nn {
            return Err(BlockCholeskyError::InvalidDimension {
                reason: "matrix length must equal n * n",
            });
        }
        Self::build_from_pred(n, block_size, |r, c| a[r * n + c] != 0.0)
    }

    /// Build a reverse-chordal-closed tile sparsity mask from a symmetric `n × n`
    /// row-major `f32` matrix `a` with tile edge size `block_size`.
    ///
    /// # Errors
    /// Returns [`BlockCholeskyError::InvalidDimension`] if `block_size == 0` or `a.len() != n * n`.
    pub fn from_dense_f32(
        a: &[f32],
        n: usize,
        block_size: usize,
    ) -> Result<Self, BlockCholeskyError> {
        if block_size == 0 {
            return Err(BlockCholeskyError::InvalidDimension {
                reason: "block_size must be >= 1",
            });
        }
        let nn = n
            .checked_mul(n)
            .ok_or(BlockCholeskyError::InvalidDimension {
                reason: "n * n overflow",
            })?;
        if a.len() != nn {
            return Err(BlockCholeskyError::InvalidDimension {
                reason: "matrix length must equal n * n",
            });
        }
        Self::build_from_pred(n, block_size, |r, c| a[r * n + c] != 0.0_f32)
    }

    fn build_from_pred<F>(n: usize, block_size: usize, is_nz: F) -> Result<Self, BlockCholeskyError>
    where
        F: Fn(usize, usize) -> bool,
    {
        let ntiles = if n == 0 { 0 } else { n.div_ceil(block_size) };
        let nwords = if ntiles == 0 { 0 } else { ntiles.div_ceil(64) };
        let mut row_mask = vec![0_u64; ntiles * nwords];
        let mut col_mask = vec![0_u64; ntiles * nwords];
        let mut diag_block_is_diag = vec![true; ntiles];

        for r in 0..n {
            let tr = r / block_size;
            for c in 0..n {
                if !is_nz(r, c) {
                    continue;
                }
                let tc = c / block_size;
                if tr < tc {
                    row_mask[tr * nwords + (tc >> 6)] |= 1_u64 << (tc & 63);
                    col_mask[tc * nwords + (tr >> 6)] |= 1_u64 << (tr & 63);
                } else if tr == tc && r != c {
                    diag_block_is_diag[tr] = false;
                }
            }
        }

        // Reverse symbolic closure (tk = ntiles - 1 down to 0):
        // every pair ti < tj both in col_mask[tk] induces fill-in tile (ti, tj).
        let mut col_tiles = Vec::new();
        for tk in (0..ntiles).rev() {
            col_tiles.clear();
            for w in 0..nwords {
                let mut m = col_mask[tk * nwords + w];
                while m != 0 {
                    let ti = (w << 6) + (m.trailing_zeros() as usize);
                    col_tiles.push(ti);
                    m &= m - 1;
                }
            }
            for idx_a in 0..col_tiles.len() {
                let ti = col_tiles[idx_a];
                for &tj in &col_tiles[(idx_a + 1)..] {
                    // col_tiles is strictly ascending, so ti < tj.
                    row_mask[ti * nwords + (tj >> 6)] |= 1_u64 << (tj & 63);
                    col_mask[tj * nwords + (ti >> 6)] |= 1_u64 << (ti & 63);
                }
            }
        }

        let mut tile_is_diag = vec![false; ntiles];
        for tk in 0..ntiles {
            if !diag_block_is_diag[tk] {
                continue;
            }
            let row_empty = (0..nwords).all(|w| row_mask[tk * nwords + w] == 0);
            let col_empty = (0..nwords).all(|w| col_mask[tk * nwords + w] == 0);
            tile_is_diag[tk] = row_empty && col_empty;
        }

        Ok(Self {
            dim: n,
            block_size,
            ntiles,
            nwords,
            row_mask,
            col_mask,
            tile_is_diag,
        })
    }

    /// Count active upper off-diagonal tiles in the reverse-chordal closure.
    #[must_use]
    pub fn active_upper_tiles(&self) -> usize {
        self.row_mask.iter().map(|w| w.count_ones() as usize).sum()
    }
}

// ============================================================================
// Internal FMA-off tile microkernels (f64 and strict-f32)
// ============================================================================

/// In-place upper Cholesky factorization `U^T * U = A` on a `b × b` tile.
/// Stores `U` in the upper triangle (`r <= c`), zeros strictly lower entries.
fn cholesky_upper_tile_f64(
    u: &mut [f64],
    b: usize,
    global_offset: usize,
    min_diag: f64,
) -> Result<(), BlockCholeskyError> {
    for k in 0..b {
        let mut diag = u[k * b + k];
        for p in 0..k {
            let v = u[p * b + k];
            diag -= v * v;
        }
        if !(diag.is_finite() && diag > min_diag) {
            return Err(BlockCholeskyError::NotPositiveDefinite {
                pivot_index: global_offset + k,
            });
        }
        let r = diag.sqrt();
        u[k * b + k] = r;
        let inv_r = 1.0 / r;
        for c in (k + 1)..b {
            let mut s = u[k * b + c];
            for p in 0..k {
                s -= u[p * b + k] * u[p * b + c];
            }
            u[k * b + c] = s * inv_r;
        }
        for r_lo in (k + 1)..b {
            u[r_lo * b + k] = 0.0;
        }
    }
    Ok(())
}

/// Solve `U^T * y = rhs` in place for upper-triangular `b × b` `U` and vector `rhs[..b]`.
fn solve_ut_vec_f64(u: &[f64], b: usize, rhs: &mut [f64]) {
    for r in 0..b {
        let mut s = rhs[r];
        for p in 0..r {
            s -= u[p * b + r] * rhs[p];
        }
        rhs[r] = s / u[r * b + r];
    }
}

/// Solve `U * x = y` in place for upper-triangular `b × b` `U` and vector `y[..b]`.
fn solve_u_vec_f64(u: &[f64], b: usize, y: &mut [f64]) {
    for r in (0..b).rev() {
        let mut s = y[r];
        for c in (r + 1)..b {
            s -= u[r * b + c] * y[c];
        }
        y[r] = s / u[r * b + r];
    }
}

/// Solve `X * U = B` in place (i.e. `U^T * X^T = B^T`) for `b × b` `B` and upper `U`.
fn solve_right_upper_tile_f64(u: &[f64], b: usize, x: &mut [f64]) {
    for r in 0..b {
        let row_off = r * b;
        for c in 0..b {
            let mut s = x[row_off + c];
            for p in 0..c {
                s -= x[row_off + p] * u[p * b + c];
            }
            x[row_off + c] = s / u[c * b + c];
        }
    }
}

/// Solve `U^T * X = B` in place for `b × b` `B` and upper `U`.
fn solve_left_ut_tile_f64(u: &[f64], b: usize, x: &mut [f64]) {
    for r in 0..b {
        let diag_inv = 1.0 / u[r * b + r];
        for c in 0..b {
            let mut s = x[r * b + c];
            for p in 0..r {
                s -= u[p * b + r] * x[p * b + c];
            }
            x[r * b + c] = s * diag_inv;
        }
    }
}

/// Strict `f32` in-place upper Cholesky `U^T * U = A` (`90ac26d` zero `f64` promotion).
fn cholesky_upper_tile_f32(
    u: &mut [f32],
    b: usize,
    global_offset: usize,
    min_diag: f32,
) -> Result<(), BlockCholeskyError> {
    for k in 0..b {
        let mut diag = u[k * b + k];
        for p in 0..k {
            let v = u[p * b + k];
            diag -= v * v;
        }
        if !(diag.is_finite() && diag > min_diag) {
            return Err(BlockCholeskyError::NotPositiveDefinite {
                pivot_index: global_offset + k,
            });
        }
        let r = diag.sqrt();
        u[k * b + k] = r;
        let inv_r = 1.0_f32 / r;
        for c in (k + 1)..b {
            let mut s = u[k * b + c];
            for p in 0..k {
                s -= u[p * b + k] * u[p * b + c];
            }
            u[k * b + c] = s * inv_r;
        }
        for r_lo in (k + 1)..b {
            u[r_lo * b + k] = 0.0_f32;
        }
    }
    Ok(())
}

fn solve_ut_vec_f32(u: &[f32], b: usize, rhs: &mut [f32]) {
    for r in 0..b {
        let mut s = rhs[r];
        for p in 0..r {
            s -= u[p * b + r] * rhs[p];
        }
        rhs[r] = s / u[r * b + r];
    }
}

fn solve_u_vec_f32(u: &[f32], b: usize, y: &mut [f32]) {
    for r in (0..b).rev() {
        let mut s = y[r];
        for c in (r + 1)..b {
            s -= u[r * b + c] * y[c];
        }
        y[r] = s / u[r * b + r];
    }
}

fn solve_right_upper_tile_f32(u: &[f32], b: usize, x: &mut [f32]) {
    for r in 0..b {
        let row_off = r * b;
        for c in 0..b {
            let mut s = x[row_off + c];
            for p in 0..c {
                s -= x[row_off + p] * u[p * b + c];
            }
            x[row_off + c] = s / u[c * b + c];
        }
    }
}

fn solve_left_ut_tile_f32(u: &[f32], b: usize, x: &mut [f32]) {
    for r in 0..b {
        let diag_inv = 1.0_f32 / u[r * b + r];
        for c in 0..b {
            let mut s = x[r * b + c];
            for p in 0..r {
                s -= u[p * b + r] * x[p * b + c];
            }
            x[r * b + c] = s * diag_inv;
        }
    }
}

// ============================================================================
// 1. 64-bit bitmask sparse-tile reverse block Cholesky (`f64` & strict-`f32`)
// ============================================================================

/// Factor symmetric SPD `a` (`n × n`, row-major) and solve `a * x = rhs` via
/// 64-bit bitmask sparse-tile reverse block Cholesky (`A = R * R^T`, skipping
/// zero tiles via `trailing_zeros` and pure diagonal tiles via `tile_is_diag`,
/// matching MJWarp `block_cholesky.py:329-496`).
///
/// # Errors
/// Returns [`BlockCholeskyError`] on dimension mismatch, non-finite inputs, or
/// non-SPD diagonal pivots.
pub fn sparse_tile_reverse_cholesky_solve_f64(
    a: &[f64],
    rhs: &[f64],
    mask: &SparseTileMask,
    min_diag: f64,
    x_out: &mut [f64],
) -> Result<BlockCholeskyStats, BlockCholeskyError> {
    let n = mask.dim;
    let b = mask.block_size;
    let ntiles = mask.ntiles;
    let nwords = mask.nwords;
    if a.len() != n * n || rhs.len() != n || x_out.len() != n {
        return Err(BlockCholeskyError::InvalidDimension {
            reason: "a, rhs, or x_out length mismatch with SparseTileMask::dim",
        });
    }
    if a.iter().any(|v| !v.is_finite()) {
        return Err(BlockCholeskyError::NonFiniteInput { field: "a" });
    }
    if rhs.iter().any(|v| !v.is_finite()) {
        return Err(BlockCholeskyError::NonFiniteInput { field: "rhs" });
    }
    if n == 0 {
        return Ok(BlockCholeskyStats {
            ntiles: 0,
            block_size: b,
            ..Default::default()
        });
    }

    let padded = ntiles * b;
    // Pad A with identity on [n..padded) and RHS with 0.0 so all tiles have exact size B×B.
    let mut u_buf = vec![0.0_f64; padded * padded];
    let mut y = vec![0.0_f64; padded];
    y[..n].copy_from_slice(rhs);

    let tile_size = b * b;
    let mut a_kk = vec![0.0_f64; tile_size];
    let mut a_ik = vec![0.0_f64; tile_size];
    let mut skipped_diag_tiles = 0_usize;
    let mut tile_gemm_ops_executed = 0_usize;

    let load_a_tile = |dst: &mut [f64], r0: usize, c0: usize| {
        for r in 0..b {
            let gr = r0 + r;
            for c in 0..b {
                let gc = c0 + c;
                dst[r * b + c] = if gr < n && gc < n {
                    a[gr * n + gc]
                } else if gr == gc {
                    1.0
                } else {
                    0.0
                };
            }
        }
    };

    // Reverse elimination: tk = ntiles - 1 down to 0, simultaneously computing y = R^{-1} b.
    for tk in (0..ntiles).rev() {
        let k = tk * b;
        if mask.tile_is_diag[tk] {
            skipped_diag_tiles += 1;
            for r in 0..b {
                let gr = k + r;
                let diag = if gr < n { a[gr * n + gr] } else { 1.0 };
                if !(diag.is_finite() && diag > min_diag) {
                    return Err(BlockCholeskyError::NotPositiveDefinite { pivot_index: gr });
                }
                y[gr] /= diag;
            }
            continue;
        }

        load_a_tile(&mut a_kk, k, k);
        for w in 0..nwords {
            let mut m = mask.row_mask[tk * nwords + w];
            while m != 0 {
                let tj = (w << 6) + (m.trailing_zeros() as usize);
                m &= m - 1;
                let j = tj * b;
                // A_kk -= R_{k,j} * R_{k,j}^T
                for r in 0..b {
                    for c in 0..b {
                        let mut s = a_kk[r * b + c];
                        for p in 0..b {
                            s -= u_buf[(k + r) * padded + (j + p)]
                                * u_buf[(k + c) * padded + (j + p)];
                        }
                        a_kk[r * b + c] = s;
                    }
                }
                // y_k -= R_{k,j} * y_j
                for r in 0..b {
                    let mut s = y[k + r];
                    for p in 0..b {
                        s -= u_buf[(k + r) * padded + (j + p)] * y[j + p];
                    }
                    y[k + r] = s;
                }
                tile_gemm_ops_executed += 1;
            }
        }

        cholesky_upper_tile_f64(&mut a_kk, b, k, min_diag)?;
        for r in 0..b {
            for c in 0..b {
                u_buf[(k + r) * padded + (k + c)] = a_kk[r * b + c];
            }
        }
        solve_ut_vec_f64(&a_kk, b, &mut y[k..(k + b)]);

        for w_i in 0..nwords {
            let mut cm = mask.col_mask[tk * nwords + w_i];
            while cm != 0 {
                let ti = (w_i << 6) + (cm.trailing_zeros() as usize);
                cm &= cm - 1;
                let i = ti * b;
                load_a_tile(&mut a_ik, i, k);
                for w_j in 0..nwords {
                    let mut m_ik = mask.row_mask[tk * nwords + w_j] & mask.row_mask[ti * nwords + w_j];
                    while m_ik != 0 {
                        let tj = (w_j << 6) + (m_ik.trailing_zeros() as usize);
                        m_ik &= m_ik - 1;
                        let j = tj * b;
                        // A_ik -= R_{i,j} * R_{k,j}^T
                        for r in 0..b {
                            for c in 0..b {
                                let mut s = a_ik[r * b + c];
                                for p in 0..b {
                                    s -= u_buf[(i + r) * padded + (j + p)]
                                        * u_buf[(k + c) * padded + (j + p)];
                                }
                                a_ik[r * b + c] = s;
                            }
                        }
                        tile_gemm_ops_executed += 1;
                    }
                }
                // R_{i,k} = S_{i,k} * U_{k,k}^{-1}
                solve_right_upper_tile_f64(&a_kk, b, &mut a_ik);
                for r in 0..b {
                    for c in 0..b {
                        u_buf[(i + r) * padded + (k + c)] = a_ik[r * b + c];
                    }
                }
            }
        }
    }

    // Second substitution: ti = 0..ntiles, solve R^T x = y.
    for ti in 0..ntiles {
        if mask.tile_is_diag[ti] {
            continue;
        }
        let i = ti * b;
        for w in 0..nwords {
            let mut cm = mask.col_mask[ti * nwords + w];
            while cm != 0 {
                let tk = (w << 6) + (cm.trailing_zeros() as usize);
                cm &= cm - 1;
                let k = tk * b;
                // y_i -= R_{k,i}^T * x_k
                for r in 0..b {
                    let mut s = y[i + r];
                    for p in 0..b {
                        s -= u_buf[(k + p) * padded + (i + r)] * y[k + p];
                    }
                    y[i + r] = s;
                }
            }
        }
        for r in 0..b {
            for c in 0..b {
                a_kk[r * b + c] = u_buf[(i + r) * padded + (i + c)];
            }
        }
        solve_u_vec_f64(&a_kk, b, &mut y[i..(i + b)]);
    }

    x_out.copy_from_slice(&y[..n]);
    let dense_tile_gemm_ops = ntiles
        .saturating_mul(ntiles.saturating_sub(1))
        .saturating_mul(ntiles + 1)
        / 6;
    Ok(BlockCholeskyStats {
        ntiles,
        block_size: b,
        skipped_diag_tiles,
        active_upper_tiles: mask.active_upper_tiles(),
        tile_gemm_ops_executed,
        dense_tile_gemm_ops,
    })
}

/// Strict `f32` sibling of [`sparse_tile_reverse_cholesky_solve_f64`] (`90ac26d`
/// zero-`f64`-promotion hygiene for Spark GPU / `batch-cpu f32` parity).
///
/// # Errors
/// Returns [`BlockCholeskyError`] on dimension mismatch, non-finite inputs, or
/// non-SPD diagonal pivots.
pub fn sparse_tile_reverse_cholesky_solve_f32(
    a: &[f32],
    rhs: &[f32],
    mask: &SparseTileMask,
    min_diag: f32,
    x_out: &mut [f32],
) -> Result<BlockCholeskyStats, BlockCholeskyError> {
    let n = mask.dim;
    let b = mask.block_size;
    let ntiles = mask.ntiles;
    let nwords = mask.nwords;
    if a.len() != n * n || rhs.len() != n || x_out.len() != n {
        return Err(BlockCholeskyError::InvalidDimension {
            reason: "a, rhs, or x_out length mismatch with SparseTileMask::dim",
        });
    }
    if a.iter().any(|v| !v.is_finite()) {
        return Err(BlockCholeskyError::NonFiniteInput { field: "a" });
    }
    if rhs.iter().any(|v| !v.is_finite()) {
        return Err(BlockCholeskyError::NonFiniteInput { field: "rhs" });
    }
    if n == 0 {
        return Ok(BlockCholeskyStats {
            ntiles: 0,
            block_size: b,
            ..Default::default()
        });
    }

    let padded = ntiles * b;
    let mut u_buf = vec![0.0_f32; padded * padded];
    let mut y = vec![0.0_f32; padded];
    y[..n].copy_from_slice(rhs);

    let tile_size = b * b;
    let mut a_kk = vec![0.0_f32; tile_size];
    let mut a_ik = vec![0.0_f32; tile_size];
    let mut skipped_diag_tiles = 0_usize;
    let mut tile_gemm_ops_executed = 0_usize;

    let load_a_tile = |dst: &mut [f32], r0: usize, c0: usize| {
        for r in 0..b {
            let gr = r0 + r;
            for c in 0..b {
                let gc = c0 + c;
                dst[r * b + c] = if gr < n && gc < n {
                    a[gr * n + gc]
                } else if gr == gc {
                    1.0_f32
                } else {
                    0.0_f32
                };
            }
        }
    };

    for tk in (0..ntiles).rev() {
        let k = tk * b;
        if mask.tile_is_diag[tk] {
            skipped_diag_tiles += 1;
            for r in 0..b {
                let gr = k + r;
                let diag = if gr < n { a[gr * n + gr] } else { 1.0_f32 };
                if !(diag.is_finite() && diag > min_diag) {
                    return Err(BlockCholeskyError::NotPositiveDefinite { pivot_index: gr });
                }
                y[gr] /= diag;
            }
            continue;
        }

        load_a_tile(&mut a_kk, k, k);
        for w in 0..nwords {
            let mut m = mask.row_mask[tk * nwords + w];
            while m != 0 {
                let tj = (w << 6) + (m.trailing_zeros() as usize);
                m &= m - 1;
                let j = tj * b;
                for r in 0..b {
                    for c in 0..b {
                        let mut s = a_kk[r * b + c];
                        for p in 0..b {
                            s -= u_buf[(k + r) * padded + (j + p)]
                                * u_buf[(k + c) * padded + (j + p)];
                        }
                        a_kk[r * b + c] = s;
                    }
                }
                for r in 0..b {
                    let mut s = y[k + r];
                    for p in 0..b {
                        s -= u_buf[(k + r) * padded + (j + p)] * y[j + p];
                    }
                    y[k + r] = s;
                }
                tile_gemm_ops_executed += 1;
            }
        }

        cholesky_upper_tile_f32(&mut a_kk, b, k, min_diag)?;
        for r in 0..b {
            for c in 0..b {
                u_buf[(k + r) * padded + (k + c)] = a_kk[r * b + c];
            }
        }
        solve_ut_vec_f32(&a_kk, b, &mut y[k..(k + b)]);

        for w_i in 0..nwords {
            let mut cm = mask.col_mask[tk * nwords + w_i];
            while cm != 0 {
                let ti = (w_i << 6) + (cm.trailing_zeros() as usize);
                cm &= cm - 1;
                let i = ti * b;
                load_a_tile(&mut a_ik, i, k);
                for w_j in 0..nwords {
                    let mut m_ik = mask.row_mask[tk * nwords + w_j] & mask.row_mask[ti * nwords + w_j];
                    while m_ik != 0 {
                        let tj = (w_j << 6) + (m_ik.trailing_zeros() as usize);
                        m_ik &= m_ik - 1;
                        let j = tj * b;
                        for r in 0..b {
                            for c in 0..b {
                                let mut s = a_ik[r * b + c];
                                for p in 0..b {
                                    s -= u_buf[(i + r) * padded + (j + p)]
                                        * u_buf[(k + c) * padded + (j + p)];
                                }
                                a_ik[r * b + c] = s;
                            }
                        }
                        tile_gemm_ops_executed += 1;
                    }
                }
                solve_right_upper_tile_f32(&a_kk, b, &mut a_ik);
                for r in 0..b {
                    for c in 0..b {
                        u_buf[(i + r) * padded + (k + c)] = a_ik[r * b + c];
                    }
                }
            }
        }
    }

    for ti in 0..ntiles {
        if mask.tile_is_diag[ti] {
            continue;
        }
        let i = ti * b;
        for w in 0..nwords {
            let mut cm = mask.col_mask[ti * nwords + w];
            while cm != 0 {
                let tk = (w << 6) + (cm.trailing_zeros() as usize);
                cm &= cm - 1;
                let k = tk * b;
                for r in 0..b {
                    let mut s = y[i + r];
                    for p in 0..b {
                        s -= u_buf[(k + p) * padded + (i + r)] * y[k + p];
                    }
                    y[i + r] = s;
                }
            }
        }
        for r in 0..b {
            for c in 0..b {
                a_kk[r * b + c] = u_buf[(i + r) * padded + (i + c)];
            }
        }
        solve_u_vec_f32(&a_kk, b, &mut y[i..(i + b)]);
    }

    x_out.copy_from_slice(&y[..n]);
    let dense_tile_gemm_ops = ntiles
        .saturating_mul(ntiles.saturating_sub(1))
        .saturating_mul(ntiles + 1)
        / 6;
    Ok(BlockCholeskyStats {
        ntiles,
        block_size: b,
        skipped_diag_tiles,
        active_upper_tiles: mask.active_upper_tiles(),
        tile_gemm_ops_executed,
        dense_tile_gemm_ops,
    })
}

// ============================================================================
// 2. Augmented-border fused Cholesky factorize + solve (`f64` & strict-`f32`)
// ============================================================================

/// Outcome of an augmented-border fused block Cholesky factorize+solve.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AugmentedSolveReceipt {
    /// Fused bilinear form `x^T * rhs` (equals `2 * newton_decrement / scale` for `H x = grad`).
    pub x_dot_rhs: f64,
    /// Squared Euclidean norm `||x||_2^2`.
    pub x_norm_sq: f64,
}

/// Fused block Cholesky factorize + forward-border solve + backward solve (`f64`),
/// mirroring MJWarp `block_cholesky.py:125-216`.
///
/// Factors symmetric SPD `a = U^T * U` into `u_out` (`n × n`, upper triangle) while
/// folding `rhs` as the augmented trailing border column during the factorization
/// sweep so `y = U^{-T} rhs` is produced without a separate forward-substitution pass,
/// then runs backward substitution `U * x_out = y` and returns `(x^T rhs, ||x||^2)`.
///
/// # Errors
/// Returns [`BlockCholeskyError`] on invalid dimensions, non-finite inputs, or non-SPD pivots.
pub fn augmented_cholesky_factorize_solve_f64(
    a: &[f64],
    rhs: &[f64],
    n: usize,
    block_size: usize,
    min_diag: f64,
    u_out: &mut [f64],
    x_out: &mut [f64],
) -> Result<AugmentedSolveReceipt, BlockCholeskyError> {
    if block_size == 0 {
        return Err(BlockCholeskyError::InvalidDimension {
            reason: "block_size must be >= 1",
        });
    }
    let nn = n
        .checked_mul(n)
        .ok_or(BlockCholeskyError::InvalidDimension {
            reason: "n * n overflow",
        })?;
    if a.len() != nn || u_out.len() != nn || rhs.len() != n || x_out.len() != n {
        return Err(BlockCholeskyError::InvalidDimension {
            reason: "a, u_out, rhs, or x_out length mismatch",
        });
    }
    if a.iter().any(|v| !v.is_finite()) {
        return Err(BlockCholeskyError::NonFiniteInput { field: "a" });
    }
    if rhs.iter().any(|v| !v.is_finite()) {
        return Err(BlockCholeskyError::NonFiniteInput { field: "rhs" });
    }
    u_out.fill(0.0);
    if n == 0 {
        return Ok(AugmentedSolveReceipt::default());
    }

    let ntiles = n.div_ceil(block_size);
    let padded = ntiles * block_size;
    let b = block_size;
    let mut u_pad = vec![0.0_f64; padded * padded];
    // Augmented border column initialized to `rhs` (padded with 0.0) and transformed in-place
    // into `y = U^{-T} rhs` during the exact same factorization loop!
    let mut y = vec![0.0_f64; padded];
    y[..n].copy_from_slice(rhs);

    let mut a_kk = vec![0.0_f64; b * b];
    let mut a_ki = vec![0.0_f64; b * b];

    for tk in 0..ntiles {
        let k = tk * b;
        // Load diagonal tile A_{kk} (padded with identity beyond n).
        for r in 0..b {
            let gr = k + r;
            for c in 0..b {
                let gc = k + c;
                a_kk[r * b + c] = if gr < n && gc < n {
                    a[gr * n + gc]
                } else if gr == gc {
                    1.0
                } else {
                    0.0
                };
            }
        }
        // Fused Schur update of diagonal tile AND augmented border slice y[k..k+b].
        for tj in 0..tk {
            let j = tj * b;
            for r in 0..b {
                for c in 0..b {
                    let mut s = a_kk[r * b + c];
                    for p in 0..b {
                        s -= u_pad[(j + p) * padded + (k + r)]
                            * u_pad[(j + p) * padded + (k + c)];
                    }
                    a_kk[r * b + c] = s;
                }
                let mut sy = y[k + r];
                for p in 0..b {
                    sy -= u_pad[(j + p) * padded + (k + r)] * y[j + p];
                }
                y[k + r] = sy;
            }
        }
        cholesky_upper_tile_f64(&mut a_kk, b, k, min_diag)?;
        for r in 0..b {
            for c in 0..b {
                u_pad[(k + r) * padded + (k + c)] = a_kk[r * b + c];
            }
        }
        // Solve augmented border column for tile k right after factoring A_{kk}.
        solve_ut_vec_f64(&a_kk, b, &mut y[k..(k + b)]);

        // Off-diagonal upper panel tiles U_{k, i} for i > k.
        for ti in (tk + 1)..ntiles {
            let i = ti * b;
            for r in 0..b {
                let gr = k + r;
                for c in 0..b {
                    let gc = i + c;
                    a_ki[r * b + c] = if gr < n && gc < n { a[gr * n + gc] } else { 0.0 };
                }
            }
            for tj in 0..tk {
                let j = tj * b;
                for r in 0..b {
                    for c in 0..b {
                        let mut s = a_ki[r * b + c];
                        for p in 0..b {
                            s -= u_pad[(j + p) * padded + (k + r)]
                                * u_pad[(j + p) * padded + (i + c)];
                        }
                        a_ki[r * b + c] = s;
                    }
                }
            }
            solve_left_ut_tile_f64(&a_kk, b, &mut a_ki);
            for r in 0..b {
                for c in 0..b {
                    u_pad[(k + r) * padded + (i + c)] = a_ki[r * b + c];
                }
            }
        }
    }

    // Backward substitution only: U * x = y (forward pass already completed on augmented border!).
    for ti in (0..ntiles).rev() {
        let i = ti * b;
        for tj in (ti + 1)..ntiles {
            let j = tj * b;
            for r in 0..b {
                let mut s = y[i + r];
                for c in 0..b {
                    s -= u_pad[(i + r) * padded + (j + c)] * y[j + c];
                }
                y[i + r] = s;
            }
        }
        for r in 0..b {
            for c in 0..b {
                a_kk[r * b + c] = u_pad[(i + r) * padded + (i + c)];
            }
        }
        solve_u_vec_f64(&a_kk, b, &mut y[i..(i + b)]);
    }

    for r in 0..n {
        for c in r..n {
            u_out[r * n + c] = u_pad[r * padded + c];
        }
    }
    x_out.copy_from_slice(&y[..n]);

    let mut x_dot_rhs = 0.0_f64;
    let mut x_norm_sq = 0.0_f64;
    for (&xi, &bi) in x_out.iter().zip(rhs.iter()) {
        x_dot_rhs += xi * bi;
        x_norm_sq += xi * xi;
    }
    Ok(AugmentedSolveReceipt {
        x_dot_rhs,
        x_norm_sq,
    })
}

/// Strict `f32` sibling of [`augmented_cholesky_factorize_solve_f64`] (`90ac26d`
/// zero-`f64`-promotion hygiene inside factorization and solve loops).
///
/// # Errors
/// Returns [`BlockCholeskyError`] on invalid dimensions, non-finite inputs, or non-SPD pivots.
pub fn augmented_cholesky_factorize_solve_f32(
    a: &[f32],
    rhs: &[f32],
    n: usize,
    block_size: usize,
    min_diag: f32,
    u_out: &mut [f32],
    x_out: &mut [f32],
) -> Result<(f32, f32), BlockCholeskyError> {
    if block_size == 0 {
        return Err(BlockCholeskyError::InvalidDimension {
            reason: "block_size must be >= 1",
        });
    }
    let nn = n
        .checked_mul(n)
        .ok_or(BlockCholeskyError::InvalidDimension {
            reason: "n * n overflow",
        })?;
    if a.len() != nn || u_out.len() != nn || rhs.len() != n || x_out.len() != n {
        return Err(BlockCholeskyError::InvalidDimension {
            reason: "a, u_out, rhs, or x_out length mismatch",
        });
    }
    if a.iter().any(|v| !v.is_finite()) {
        return Err(BlockCholeskyError::NonFiniteInput { field: "a" });
    }
    if rhs.iter().any(|v| !v.is_finite()) {
        return Err(BlockCholeskyError::NonFiniteInput { field: "rhs" });
    }
    u_out.fill(0.0_f32);
    if n == 0 {
        return Ok((0.0_f32, 0.0_f32));
    }

    let ntiles = n.div_ceil(block_size);
    let padded = ntiles * block_size;
    let b = block_size;
    let mut u_pad = vec![0.0_f32; padded * padded];
    let mut y = vec![0.0_f32; padded];
    y[..n].copy_from_slice(rhs);

    let mut a_kk = vec![0.0_f32; b * b];
    let mut a_ki = vec![0.0_f32; b * b];

    for tk in 0..ntiles {
        let k = tk * b;
        for r in 0..b {
            let gr = k + r;
            for c in 0..b {
                let gc = k + c;
                a_kk[r * b + c] = if gr < n && gc < n {
                    a[gr * n + gc]
                } else if gr == gc {
                    1.0_f32
                } else {
                    0.0_f32
                };
            }
        }
        for tj in 0..tk {
            let j = tj * b;
            for r in 0..b {
                for c in 0..b {
                    let mut s = a_kk[r * b + c];
                    for p in 0..b {
                        s -= u_pad[(j + p) * padded + (k + r)]
                            * u_pad[(j + p) * padded + (k + c)];
                    }
                    a_kk[r * b + c] = s;
                }
                let mut sy = y[k + r];
                for p in 0..b {
                    sy -= u_pad[(j + p) * padded + (k + r)] * y[j + p];
                }
                y[k + r] = sy;
            }
        }
        cholesky_upper_tile_f32(&mut a_kk, b, k, min_diag)?;
        for r in 0..b {
            for c in 0..b {
                u_pad[(k + r) * padded + (k + c)] = a_kk[r * b + c];
            }
        }
        solve_ut_vec_f32(&a_kk, b, &mut y[k..(k + b)]);

        for ti in (tk + 1)..ntiles {
            let i = ti * b;
            for r in 0..b {
                let gr = k + r;
                for c in 0..b {
                    let gc = i + c;
                    a_ki[r * b + c] = if gr < n && gc < n { a[gr * n + gc] } else { 0.0_f32 };
                }
            }
            for tj in 0..tk {
                let j = tj * b;
                for r in 0..b {
                    for c in 0..b {
                        let mut s = a_ki[r * b + c];
                        for p in 0..b {
                            s -= u_pad[(j + p) * padded + (k + r)]
                                * u_pad[(j + p) * padded + (i + c)];
                        }
                        a_ki[r * b + c] = s;
                    }
                }
            }
            solve_left_ut_tile_f32(&a_kk, b, &mut a_ki);
            for r in 0..b {
                for c in 0..b {
                    u_pad[(k + r) * padded + (i + c)] = a_ki[r * b + c];
                }
            }
        }
    }

    for ti in (0..ntiles).rev() {
        let i = ti * b;
        for tj in (ti + 1)..ntiles {
            let j = tj * b;
            for r in 0..b {
                let mut s = y[i + r];
                for c in 0..b {
                    s -= u_pad[(i + r) * padded + (j + c)] * y[j + c];
                }
                y[i + r] = s;
            }
        }
        for r in 0..b {
            for c in 0..b {
                a_kk[r * b + c] = u_pad[(i + r) * padded + (i + c)];
            }
        }
        solve_u_vec_f32(&a_kk, b, &mut y[i..(i + b)]);
    }

    for r in 0..n {
        for c in r..n {
            u_out[r * n + c] = u_pad[r * padded + c];
        }
    }
    x_out.copy_from_slice(&y[..n]);

    let mut x_dot_rhs = 0.0_f32;
    let mut x_norm_sq = 0.0_f32;
    for (&xi, &bi) in x_out.iter().zip(rhs.iter()) {
        x_dot_rhs += xi * bi;
        x_norm_sq += xi * xi;
    }
    Ok((x_dot_rhs, x_norm_sq))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chol_update::{DEFAULT_MIN_DIAG_F64, chol_factor_dense_f64, chol_solve_dense_f64};

    #[test]
    fn sparse_tile_reverse_cholesky_tree_hessian_achieves_3x_flop_reduction_and_1e13_accuracy() {
        // 48-DoF multi-branch kinematic-tree Hessian:
        // root tile 0 (0..4) coupled to 5 disjoint 8-DoF limb chains, plus 1 pure-diagonal
        // decoupled prop tile (44..48). Reverse elimination eliminates limbs -> root with
        // ZERO cross-limb fill-in!
        let n = 48_usize;
        let mut a = vec![0.0_f64; n * n];
        for i in 0..n {
            a[i * n + i] = 10.0 + 0.15 * (i as f64);
        }
        // Root block dense couplings (0..4).
        for r in 0..4 {
            for c in 0..r {
                let v = 0.25 * ((r + c) as f64 + 1.0);
                a[r * n + c] = v;
                a[c * n + r] = v;
            }
        }
        // 5 independent 8-DoF limb chains rooted at 0..4 (dofs 4..44).
        for limb in 0..5 {
            let base = 4 + limb * 8;
            // Couple first joint of limb to root.
            let root_dof = limb % 4;
            a[base * n + root_dof] = 0.4;
            a[root_dof * n + base] = 0.4;
            for k in 0..7 {
                let i = base + k;
                let j = base + k + 1;
                let v = -0.35 + 0.02 * (k as f64);
                a[i * n + j] = v;
                a[j * n + i] = v;
            }
        }
        // Last tile 44..48 is strictly diagonal and decoupled -> tile_is_diag == true!
        let rhs: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.73 - 4.1).sin() * 3.0).collect();

        let mask = SparseTileMask::from_dense_f64(&a, n, 4).expect("mask");
        assert!(mask.tile_is_diag[11], "decoupled diagonal tile 11 must be skipped");
        let mut x_tile = vec![0.0_f64; n];
        let stats = sparse_tile_reverse_cholesky_solve_f64(
            &a,
            &rhs,
            &mask,
            DEFAULT_BLOCK_MIN_DIAG_F64,
            &mut x_tile,
        )
        .expect("sparse tile reverse chol");

        assert_eq!(stats.skipped_diag_tiles, 1);
        assert!(
            stats.tile_gemm_ops_executed * 3 <= stats.dense_tile_gemm_ops,
            "expected >= 3x tile flop reduction: executed={} dense={}",
            stats.tile_gemm_ops_executed,
            stats.dense_tile_gemm_ops
        );

        // Compare against dense L L^T reference.
        let mut l_dense = vec![0.0_f64; n * n];
        let rank = chol_factor_dense_f64(&a, n, DEFAULT_MIN_DIAG_F64, &mut l_dense).expect("dense");
        assert_eq!(rank, n);
        let mut x_ref = rhs.clone();
        chol_solve_dense_f64(&l_dense, n, &mut x_ref).expect("dense solve");

        let max_err = x_tile
            .iter()
            .zip(x_ref.iter())
            .map(|(u, v)| (u - v).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err <= 1.0e-13,
            "sparse-tile reverse Cholesky max error {max_err:e} > 1e-13"
        );

        // Strict f32 sibling parity check (zero f64 promotion).
        let a_f32: Vec<f32> = a.iter().map(|&v| v as f32).collect();
        let rhs_f32: Vec<f32> = rhs.iter().map(|&v| v as f32).collect();
        let mask_f32 = SparseTileMask::from_dense_f32(&a_f32, n, 4).expect("mask f32");
        let mut x_f32 = vec![0.0_f32; n];
        let stats_f32 = sparse_tile_reverse_cholesky_solve_f32(
            &a_f32,
            &rhs_f32,
            &mask_f32,
            DEFAULT_BLOCK_MIN_DIAG_F32,
            &mut x_f32,
        )
        .expect("f32 sparse tile chol");
        assert_eq!(stats_f32.tile_gemm_ops_executed, stats.tile_gemm_ops_executed);
        let max_err_f32 = x_f32
            .iter()
            .zip(x_ref.iter())
            .map(|(&u, &v)| ((u as f64) - v).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err_f32 <= 1.0e-5,
            "strict-f32 sparse-tile Cholesky max error {max_err_f32:e} > 1e-5"
        );
    }

    #[test]
    fn augmented_border_fused_factorize_solve_matches_dense_f64_and_f32() {
        for &n in &[1_usize, 3, 7, 13, 19] {
            let mut a = vec![0.0_f64; n * n];
            for r in 0..n {
                for c in 0..=r {
                    let v = if r == c {
                        8.0 + 0.5 * (r as f64)
                    } else {
                        0.18 / ((r - c) as f64 + 1.0) * if (r + c) % 2 == 0 { 1.0 } else { -1.0 }
                    };
                    a[r * n + c] = v;
                    a[c * n + r] = v;
                }
            }
            let rhs: Vec<f64> = (0..n).map(|i| (i as f64) * 0.45 - 2.1).collect();

            let mut u_out = vec![0.0_f64; n * n];
            let mut x_aug = vec![0.0_f64; n];
            let rec = augmented_cholesky_factorize_solve_f64(
                &a,
                &rhs,
                n,
                4,
                DEFAULT_BLOCK_MIN_DIAG_F64,
                &mut u_out,
                &mut x_aug,
            )
            .expect("augmented f64");

            let mut l_dense = vec![0.0_f64; n * n];
            chol_factor_dense_f64(&a, n, DEFAULT_MIN_DIAG_F64, &mut l_dense).expect("dense");
            let mut x_ref = rhs.clone();
            chol_solve_dense_f64(&l_dense, n, &mut x_ref).expect("dense solve");

            for i in 0..n {
                assert!(
                    (x_aug[i] - x_ref[i]).abs() <= 1.0e-13,
                    "n={n} x[{i}] aug={} ref={}",
                    x_aug[i],
                    x_ref[i]
                );
            }
            // Verify U^T * U == A to 1e-13.
            for r in 0..n {
                for c in 0..n {
                    let mut utu = 0.0;
                    for p in 0..=r.min(c) {
                        utu += u_out[p * n + r] * u_out[p * n + c];
                    }
                    assert!(
                        (utu - a[r * n + c]).abs() <= 1.0e-12,
                        "n={n} (U^T U)[{r},{c}]={utu} != {}",
                        a[r * n + c]
                    );
                }
            }
            let ref_dot: f64 = x_ref.iter().zip(rhs.iter()).map(|(x, b)| x * b).sum();
            assert!((rec.x_dot_rhs - ref_dot).abs() <= 1.0e-12);

            // Strict f32 check.
            let a32: Vec<f32> = a.iter().map(|&v| v as f32).collect();
            let rhs32: Vec<f32> = rhs.iter().map(|&v| v as f32).collect();
            let mut u32 = vec![0.0_f32; n * n];
            let mut x32 = vec![0.0_f32; n];
            let (dot32, _) = augmented_cholesky_factorize_solve_f32(
                &a32,
                &rhs32,
                n,
                4,
                DEFAULT_BLOCK_MIN_DIAG_F32,
                &mut u32,
                &mut x32,
            )
            .expect("augmented f32");
            for i in 0..n {
                assert!(((x32[i] as f64) - x_ref[i]).abs() <= 1.0e-5);
            }
            assert!(((dot32 as f64) - ref_dot).abs() <= 1.0e-4);
        }
    }
}
