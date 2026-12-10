//! Band-plus-dense-border symmetric positive-definite Cholesky factorization.
//!
//! Stores the lower triangle of an `ntotal × ntotal` symmetric matrix whose
//! first `nsparse = ntotal - ndense` rows have lower bandwidth `nband`
//! (including the diagonal) and whose trailing `ndense` rows form a dense
//! border (e.g., kinematic chains, 1D rods, or time-stepped MPC blocks coupled
//! by global loop-closure or root constraints).
//!
//! Layout matches MuJoCo's `mju_cholFactorBand` / `mju_cholSolveBand` packed
//! representation:
//! - Sparse rows `i in 0..nsparse`: row `i` occupies `mat[i*nband .. (i+1)*nband]`,
//!   with diagonal `(i, i)` at `(i + 1) * nband - 1` and subdiagonal entry
//!   `(i, j)` (`i - nband < j <= i`) at `(i + 1) * nband - 1 - (i - j)`.
//! - Dense border rows `i in nsparse..ntotal`: row `i` occupies
//!   `mat[nsparse*nband + (i - nsparse)*ntotal ..][0..=i]`, with column `j <= i`
//!   at offset `j` within that row.
//!
//! All arithmetic uses pure IEEE-754 scalar operations (no fused multiply-add)
//! for deterministic cross-ISA reproduction, zero unsafe code, and zero heap
//! allocations in the slice-based factorization, solve, and matvec paths.

#![forbid(unsafe_code)]

use core::fmt;

/// Default minimum squared Cholesky pivot threshold (matches MuJoCo `mjMINVAL`).
pub const DEFAULT_MIN_PIVOT: f64 = 1.0e-15;

/// Errors returned by band-plus-dense-border matrix validation, factorization,
/// and solves.
#[derive(Debug, Clone, PartialEq)]
pub enum BandCholError {
    /// Invalid `(ntotal, nband, ndense)` shape (e.g. `ndense > ntotal`, or
    /// `nband == 0` when `ndense < ntotal`).
    InvalidLayout {
        /// Matrix order.
        ntotal: usize,
        /// Lower bandwidth of the sparse leading block (diagonal inclusive).
        nband: usize,
        /// Number of trailing dense border rows.
        ndense: usize,
    },
    /// Packed or dense storage size overflowed `usize`.
    StorageOverflow,
    /// A caller-supplied slice did not match the expected length.
    BufferLengthMismatch {
        /// Human-readable role of the mismatched slice.
        label: &'static str,
        /// Expected element count.
        expected: usize,
        /// Actual element count provided.
        actual: usize,
    },
    /// A non-finite (`NaN` or `±Inf`) entry was encountered.
    NonFinite {
        /// Role of the buffer containing the non-finite entry.
        label: &'static str,
        /// Flat index where the non-finite value occurred.
        index: usize,
    },
    /// Regularization parameters `diag_add`, `diag_mul`, or `min_pivot` were invalid.
    InvalidParameters {
        /// Additive diagonal shift.
        diag_add: f64,
        /// Multiplicative diagonal shift.
        diag_mul: f64,
        /// Minimum squared pivot threshold.
        min_pivot: f64,
    },
    /// Matrix failed positive-definiteness during factorization (`L_jj^2 < min_pivot`).
    NotPositiveDefinite {
        /// Row/column index of the failing pivot.
        pivot_index: usize,
        /// Computed squared pivot value `A_jj - sum_{k<j} L_jk^2`.
        pivot_value: f64,
    },
    /// Triangular factor had a non-positive or non-finite diagonal during solve.
    InvalidFactorDiagonal {
        /// Row/column index of the invalid diagonal entry.
        index: usize,
        /// Value found on the diagonal.
        value: f64,
    },
    /// Coordinates `(row, col)` lie outside the active lower band-border pattern.
    OutsidePattern {
        /// Row index.
        row: usize,
        /// Column index.
        col: usize,
    },
    /// Strict dense-to-band conversion found a nonzero entry outside the band.
    OutsideBandNonZero {
        /// Row index.
        row: usize,
        /// Column index.
        col: usize,
        /// Off-band entry value.
        value: f64,
    },
}

impl fmt::Display for BandCholError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLayout {
                ntotal,
                nband,
                ndense,
            } => write!(
                f,
                "invalid band-border layout: ntotal={ntotal}, nband={nband}, ndense={ndense}"
            ),
            Self::StorageOverflow => write!(f, "band-border storage size overflowed usize"),
            Self::BufferLengthMismatch {
                label,
                expected,
                actual,
            } => write!(
                f,
                "band-border buffer '{label}' length mismatch: expected {expected}, got {actual}"
            ),
            Self::NonFinite { label, index } => {
                write!(f, "non-finite value in '{label}' at index {index}")
            }
            Self::InvalidParameters {
                diag_add,
                diag_mul,
                min_pivot,
            } => write!(
                f,
                "invalid band Cholesky parameters: diag_add={diag_add}, diag_mul={diag_mul}, min_pivot={min_pivot}"
            ),
            Self::NotPositiveDefinite {
                pivot_index,
                pivot_value,
            } => write!(
                f,
                "band-border matrix is not positive definite at pivot {pivot_index} (value={pivot_value})"
            ),
            Self::InvalidFactorDiagonal { index, value } => write!(
                f,
                "invalid Cholesky factor diagonal at index {index} (value={value})"
            ),
            Self::OutsidePattern { row, col } => {
                write!(f, "entry ({row}, {col}) lies outside the band-border lower pattern")
            }
            Self::OutsideBandNonZero { row, col, value } => write!(
                f,
                "dense matrix has nonzero entry {value} at ({row}, {col}) outside band-border pattern"
            ),
        }
    }
}

impl std::error::Error for BandCholError {}

/// Validated shape descriptor for a packed lower-triangular band-plus-border matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BandLayout {
    ntotal: usize,
    nband: usize,
    ndense: usize,
    nsparse: usize,
    storage_len: usize,
}

impl BandLayout {
    /// Validate and construct a band-plus-dense-border matrix layout.
    ///
    /// - `ntotal`: total matrix dimension `n`.
    /// - `nband`: lower bandwidth of the leading `nsparse = ntotal - ndense` rows,
    ///   including the diagonal (`nband = 1` is diagonal, `nband = 2` is tridiagonal).
    ///   Must be `>= 1` whenever `nsparse > 0`.
    /// - `ndense`: number of trailing dense border rows (`0 <= ndense <= ntotal`).
    pub fn new(ntotal: usize, nband: usize, ndense: usize) -> Result<Self, BandCholError> {
        if ndense > ntotal {
            return Err(BandCholError::InvalidLayout {
                ntotal,
                nband,
                ndense,
            });
        }
        let nsparse = ntotal - ndense;
        if nsparse > 0 && nband == 0 {
            return Err(BandCholError::InvalidLayout {
                ntotal,
                nband,
                ndense,
            });
        }
        let sparse_len = nsparse
            .checked_mul(nband)
            .ok_or(BandCholError::StorageOverflow)?;
        let dense_len = ndense
            .checked_mul(ntotal)
            .ok_or(BandCholError::StorageOverflow)?;
        let storage_len = sparse_len
            .checked_add(dense_len)
            .ok_or(BandCholError::StorageOverflow)?;
        Ok(Self {
            ntotal,
            nband,
            ndense,
            nsparse,
            storage_len,
        })
    }

    /// Total dimension `ntotal`.
    #[inline]
    pub const fn ntotal(self) -> usize {
        self.ntotal
    }

    /// Lower bandwidth `nband` of the sparse leading rows (diagonal inclusive).
    #[inline]
    pub const fn nband(self) -> usize {
        self.nband
    }

    /// Number of trailing dense border rows `ndense`.
    #[inline]
    pub const fn ndense(self) -> usize {
        self.ndense
    }

    /// Number of leading banded rows `nsparse = ntotal - ndense`.
    #[inline]
    pub const fn nsparse(self) -> usize {
        self.nsparse
    }

    /// Required length of the packed `mat` slice: `nsparse * nband + ndense * ntotal`.
    #[inline]
    pub const fn storage_len(self) -> usize {
        self.storage_len
    }

    /// Flat index of diagonal entry `(i, i)` in the packed representation
    /// (matches MuJoCo `mju_bandDiag`).
    #[inline]
    pub const fn diag_index(self, i: usize) -> Option<usize> {
        if i >= self.ntotal {
            return None;
        }
        if i < self.nsparse {
            Some(i * self.nband + (self.nband - 1))
        } else {
            Some(self.nsparse * self.nband + (i - self.nsparse) * self.ntotal + i)
        }
    }

    /// Flat index of lower-triangle entry `(row, col)` (`col <= row`), or `None`
    /// if `(row, col)` is out of bounds, in the strict upper triangle, or outside
    /// the sparse band.
    #[inline]
    pub const fn lower_index(self, row: usize, col: usize) -> Option<usize> {
        if row >= self.ntotal || col > row {
            return None;
        }
        if row < self.nsparse {
            let dist = row - col;
            if dist >= self.nband {
                return None;
            }
            Some(row * self.nband + (self.nband - 1) - dist)
        } else {
            Some(self.nsparse * self.nband + (row - self.nsparse) * self.ntotal + col)
        }
    }
}

/// Pure IEEE-754 deterministic dot product (no FMA).
#[inline]
fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut sum = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

/// Pure IEEE-754 deterministic `dst[k] += scale * src[k]` (no FMA).
#[inline]
fn axpy_slice(dst: &mut [f64], src: &[f64], scale: f64) {
    debug_assert_eq!(dst.len(), src.len());
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += scale * s;
    }
}

/// Validate that every active entry of a packed band-border lower triangle is finite.
fn validate_active_finite(layout: BandLayout, mat: &[f64]) -> Result<(), BandCholError> {
    if mat.len() != layout.storage_len {
        return Err(BandCholError::BufferLengthMismatch {
            label: "mat",
            expected: layout.storage_len,
            actual: mat.len(),
        });
    }
    for i in 0..layout.nsparse {
        let width = (i + 1).min(layout.nband);
        let start = (i + 1) * layout.nband - width;
        for idx in start..(start + width) {
            if !mat[idx].is_finite() {
                return Err(BandCholError::NonFinite {
                    label: "mat",
                    index: idx,
                });
            }
        }
    }
    let dense_base = layout.nsparse * layout.nband;
    for i in layout.nsparse..layout.ntotal {
        let row_start = dense_base + (i - layout.nsparse) * layout.ntotal;
        for idx in row_start..=(row_start + i) {
            if !mat[idx].is_finite() {
                return Err(BandCholError::NonFinite {
                    label: "mat",
                    index: idx,
                });
            }
        }
    }
    Ok(())
}

/// In-place Cholesky factorization `A + diag_add * I + diag_mul * diag(A) = L * L^T`
/// for a packed band-plus-dense-border SPD matrix (MuJoCo `mju_cholFactorBand`).
///
/// Overwrites the active lower-triangle entries of `mat` with the lower-triangular
/// Cholesky factor `L` and returns the minimum diagonal entry of `L` (`0.0` when
/// `ntotal == 0`).
///
/// Fails closed if any active entry is non-finite or if any pivot satisfies
/// `L_jj^2 < min_pivot`.
pub fn chol_factor_band_in_place(
    layout: BandLayout,
    mat: &mut [f64],
    diag_add: f64,
    diag_mul: f64,
    min_pivot: f64,
) -> Result<f64, BandCholError> {
    if !diag_add.is_finite()
        || !diag_mul.is_finite()
        || !min_pivot.is_finite()
        || min_pivot <= 0.0
    {
        return Err(BandCholError::InvalidParameters {
            diag_add,
            diag_mul,
            min_pivot,
        });
    }
    validate_active_finite(layout, mat)?;
    if layout.ntotal == 0 {
        return Ok(0.0);
    }

    let ntotal = layout.ntotal;
    let nband = layout.nband;
    let nsparse = layout.nsparse;
    let dense_base = nsparse * nband;
    let mut min_diag = f64::INFINITY;

    // 1. Leading sparse band columns (sparse-sparse and sparse-dense updates).
    for j in 0..nsparse {
        let width_jj = j.min(nband - 1);
        let height = (nsparse - j - 1).min(nband - 1);
        let adr_jj = (j + 1) * nband - 1;

        let left_jj = if width_jj > 0 {
            let slice = &mat[(adr_jj - width_jj)..adr_jj];
            dot_slice(slice, slice)
        } else {
            0.0
        };

        let orig_diag = mat[adr_jj];
        let reg_diag = if diag_add == 0.0 && diag_mul == 0.0 {
            orig_diag
        } else {
            orig_diag + diag_add + diag_mul * orig_diag
        };
        let ljj_sq = reg_diag - left_jj;
        if !(ljj_sq >= min_pivot) || !ljj_sq.is_finite() {
            return Err(BandCholError::NotPositiveDefinite {
                pivot_index: j,
                pivot_value: ljj_sq,
            });
        }

        let ljj = ljj_sq.sqrt();
        let inv_ljj = 1.0 / ljj;
        if ljj < min_diag {
            min_diag = ljj;
        }

        // Subdiagonal entries in the sparse band: rows i = j+1 ..= j+height.
        let mut adr_ij = adr_jj + nband - 1;
        for i in (j + 1)..=(j + height) {
            let width_ij = j.min(nband - 1 - (i - j));
            let left_ij = if width_ij > 0 {
                let row_j = &mat[(adr_jj - width_ij)..adr_jj];
                let row_i = &mat[(adr_ij - width_ij)..adr_ij];
                dot_slice(row_j, row_i)
            } else {
                0.0
            };
            mat[adr_ij] = inv_ljj * (mat[adr_ij] - left_ij);
            adr_ij += nband - 1;
        }

        // Subdiagonal entries in the dense border: rows i = nsparse .. ntotal.
        let mut adr_dense = dense_base + j;
        for _i in nsparse..ntotal {
            let left_ij = if width_jj > 0 {
                let row_j = &mat[(adr_jj - width_jj)..adr_jj];
                let row_i = &mat[(adr_dense - width_jj)..adr_dense];
                dot_slice(row_j, row_i)
            } else {
                0.0
            };
            mat[adr_dense] = inv_ljj * (mat[adr_dense] - left_ij);
            adr_dense += ntotal;
        }

        mat[adr_jj] = ljj;
    }

    // 2. Trailing dense border columns.
    for j in nsparse..ntotal {
        let adr_jj = dense_base + (j - nsparse) * ntotal + j;
        let left_jj = if j > 0 {
            let row_j = &mat[(adr_jj - j)..adr_jj];
            dot_slice(row_j, row_j)
        } else {
            0.0
        };

        let orig_diag = mat[adr_jj];
        let reg_diag = if diag_add == 0.0 && diag_mul == 0.0 {
            orig_diag
        } else {
            orig_diag + diag_add + diag_mul * orig_diag
        };
        let ljj_sq = reg_diag - left_jj;
        if !(ljj_sq >= min_pivot) || !ljj_sq.is_finite() {
            return Err(BandCholError::NotPositiveDefinite {
                pivot_index: j,
                pivot_value: ljj_sq,
            });
        }

        let ljj = ljj_sq.sqrt();
        let inv_ljj = 1.0 / ljj;
        if ljj < min_diag {
            min_diag = ljj;
        }

        let mut adr_ij = adr_jj + ntotal;
        for _i in (j + 1)..ntotal {
            let left_ij = if j > 0 {
                let row_j = &mat[(adr_jj - j)..adr_jj];
                let row_i = &mat[(adr_ij - j)..adr_ij];
                dot_slice(row_j, row_i)
            } else {
                0.0
            };
            mat[adr_ij] = inv_ljj * (mat[adr_ij] - left_ij);
            adr_ij += ntotal;
        }

        mat[adr_jj] = ljj;
    }

    Ok(min_diag)
}

/// Forward substitution: solve `L * y = b` in place given a packed band-border
/// lower-triangular Cholesky factor `L`.
pub fn chol_solve_lower_in_place(
    layout: BandLayout,
    l_mat: &[f64],
    rhs_and_out: &mut [f64],
) -> Result<(), BandCholError> {
    if l_mat.len() != layout.storage_len {
        return Err(BandCholError::BufferLengthMismatch {
            label: "l_mat",
            expected: layout.storage_len,
            actual: l_mat.len(),
        });
    }
    if rhs_and_out.len() != layout.ntotal {
        return Err(BandCholError::BufferLengthMismatch {
            label: "rhs_and_out",
            expected: layout.ntotal,
            actual: rhs_and_out.len(),
        });
    }
    if layout.ntotal == 0 {
        return Ok(());
    }

    let ntotal = layout.ntotal;
    let nband = layout.nband;
    let nsparse = layout.nsparse;

    // Sparse rows.
    for i in 0..nsparse {
        let adr_ii = (i + 1) * nband - 1;
        let width = i.min(nband - 1);
        if width > 0 {
            let dot = dot_slice(
                &l_mat[(adr_ii - width)..adr_ii],
                &rhs_and_out[(i - width)..i],
            );
            rhs_and_out[i] -= dot;
        }
        let diag = l_mat[adr_ii];
        if !(diag > 0.0 && diag.is_finite()) {
            return Err(BandCholError::InvalidFactorDiagonal {
                index: i,
                value: diag,
            });
        }
        rhs_and_out[i] /= diag;
    }

    // Dense border rows.
    let dense_base = nsparse * nband;
    for i in nsparse..ntotal {
        let row_i = dense_base + (i - nsparse) * ntotal;
        if i > 0 {
            let dot = dot_slice(&l_mat[row_i..(row_i + i)], &rhs_and_out[0..i]);
            rhs_and_out[i] -= dot;
        }
        let diag = l_mat[row_i + i];
        if !(diag > 0.0 && diag.is_finite()) {
            return Err(BandCholError::InvalidFactorDiagonal {
                index: i,
                value: diag,
            });
        }
        rhs_and_out[i] /= diag;
    }

    Ok(())
}

/// Backward substitution: solve `L^T * x = y` in place given a packed band-border
/// lower-triangular Cholesky factor `L`.
pub fn chol_solve_upper_in_place(
    layout: BandLayout,
    l_mat: &[f64],
    rhs_and_out: &mut [f64],
) -> Result<(), BandCholError> {
    if l_mat.len() != layout.storage_len {
        return Err(BandCholError::BufferLengthMismatch {
            label: "l_mat",
            expected: layout.storage_len,
            actual: l_mat.len(),
        });
    }
    if rhs_and_out.len() != layout.ntotal {
        return Err(BandCholError::BufferLengthMismatch {
            label: "rhs_and_out",
            expected: layout.ntotal,
            actual: rhs_and_out.len(),
        });
    }
    if layout.ntotal == 0 {
        return Ok(());
    }

    let ntotal = layout.ntotal;
    let nband = layout.nband;
    let nsparse = layout.nsparse;
    let dense_base = nsparse * nband;

    // Dense border rows in reverse.
    for i in (nsparse..ntotal).rev() {
        let row_i = dense_base + (i - nsparse) * ntotal;
        let diag = l_mat[row_i + i];
        if !(diag > 0.0 && diag.is_finite()) {
            return Err(BandCholError::InvalidFactorDiagonal {
                index: i,
                value: diag,
            });
        }
        let xi = rhs_and_out[i] / diag;
        rhs_and_out[i] = xi;
        if i > 0 && xi != 0.0 {
            axpy_slice(&mut rhs_and_out[0..i], &l_mat[row_i..(row_i + i)], -xi);
        }
    }

    // Sparse band rows in reverse.
    for i in (0..nsparse).rev() {
        let adr_ii = (i + 1) * nband - 1;
        let diag = l_mat[adr_ii];
        if !(diag > 0.0 && diag.is_finite()) {
            return Err(BandCholError::InvalidFactorDiagonal {
                index: i,
                value: diag,
            });
        }
        let xi = rhs_and_out[i] / diag;
        rhs_and_out[i] = xi;
        let width = i.min(nband - 1);
        if width > 0 && xi != 0.0 {
            axpy_slice(
                &mut rhs_and_out[(i - width)..i],
                &l_mat[(adr_ii - width)..adr_ii],
                -xi,
            );
        }
    }

    Ok(())
}

/// Solve `(L * L^T) * x = b` in place (MuJoCo `mju_cholSolveBand`).
pub fn chol_solve_band_in_place(
    layout: BandLayout,
    l_mat: &[f64],
    rhs_and_out: &mut [f64],
) -> Result<(), BandCholError> {
    chol_solve_lower_in_place(layout, l_mat, rhs_and_out)?;
    chol_solve_upper_in_place(layout, l_mat, rhs_and_out)
}

/// Solve `(L * L^T) * x = rhs` into `out` without modifying `rhs`.
pub fn chol_solve_band_into(
    layout: BandLayout,
    l_mat: &[f64],
    rhs: &[f64],
    out: &mut [f64],
) -> Result<(), BandCholError> {
    if rhs.len() != layout.ntotal {
        return Err(BandCholError::BufferLengthMismatch {
            label: "rhs",
            expected: layout.ntotal,
            actual: rhs.len(),
        });
    }
    if out.len() != layout.ntotal {
        return Err(BandCholError::BufferLengthMismatch {
            label: "out",
            expected: layout.ntotal,
            actual: out.len(),
        });
    }
    out.copy_from_slice(rhs);
    chol_solve_band_in_place(layout, l_mat, out)
}

/// Expand a packed band-plus-border lower triangle into a row-major `ntotal × ntotal`
/// dense matrix (MuJoCo `mju_band2Dense`).
///
/// When `symmetric` is `true`, the lower triangle is mirrored to the strict upper
/// triangle; when `false`, the strict upper triangle is zeroed (suitable for
/// expanding a Cholesky factor `L`).
pub fn band_to_dense_into(
    layout: BandLayout,
    mat: &[f64],
    symmetric: bool,
    dense_out: &mut [f64],
) -> Result<(), BandCholError> {
    let dense_len = layout
        .ntotal
        .checked_mul(layout.ntotal)
        .ok_or(BandCholError::StorageOverflow)?;
    if mat.len() != layout.storage_len {
        return Err(BandCholError::BufferLengthMismatch {
            label: "mat",
            expected: layout.storage_len,
            actual: mat.len(),
        });
    }
    if dense_out.len() != dense_len {
        return Err(BandCholError::BufferLengthMismatch {
            label: "dense_out",
            expected: dense_len,
            actual: dense_out.len(),
        });
    }

    dense_out.fill(0.0);
    let ntotal = layout.ntotal;
    let nband = layout.nband;
    let nsparse = layout.nsparse;

    for i in 0..nsparse {
        let width = i.min(nband - 1);
        let count = width + 1;
        let src_start = (i + 1) * nband - count;
        let dst_start = i * ntotal + (i - width);
        dense_out[dst_start..(dst_start + count)]
            .copy_from_slice(&mat[src_start..(src_start + count)]);
    }

    let dense_base = nsparse * nband;
    for i in nsparse..ntotal {
        let src_start = dense_base + (i - nsparse) * ntotal;
        let dst_start = i * ntotal;
        let count = i + 1;
        dense_out[dst_start..(dst_start + count)]
            .copy_from_slice(&mat[src_start..(src_start + count)]);
    }

    if symmetric {
        for i in 0..ntotal {
            for j in (i + 1)..ntotal {
                dense_out[i * ntotal + j] = dense_out[j * ntotal + i];
            }
        }
    }

    Ok(())
}

/// Pack the active lower-triangle entries of a row-major `ntotal × ntotal` dense
/// matrix into band-plus-border storage (MuJoCo `mju_dense2Band`).
///
/// Unused padding entries in `band_out` are explicitly zeroed for determinism.
pub fn dense_to_band_into(
    layout: BandLayout,
    dense: &[f64],
    band_out: &mut [f64],
) -> Result<(), BandCholError> {
    let dense_len = layout
        .ntotal
        .checked_mul(layout.ntotal)
        .ok_or(BandCholError::StorageOverflow)?;
    if dense.len() != dense_len {
        return Err(BandCholError::BufferLengthMismatch {
            label: "dense",
            expected: dense_len,
            actual: dense.len(),
        });
    }
    if band_out.len() != layout.storage_len {
        return Err(BandCholError::BufferLengthMismatch {
            label: "band_out",
            expected: layout.storage_len,
            actual: band_out.len(),
        });
    }

    band_out.fill(0.0);
    let ntotal = layout.ntotal;
    let nband = layout.nband;
    let nsparse = layout.nsparse;

    for i in 0..nsparse {
        let width = i.min(nband - 1);
        let count = width + 1;
        let dst_start = (i + 1) * nband - count;
        let src_start = i * ntotal + (i - width);
        band_out[dst_start..(dst_start + count)]
            .copy_from_slice(&dense[src_start..(src_start + count)]);
    }

    let dense_base = nsparse * nband;
    for i in nsparse..ntotal {
        let dst_start = dense_base + (i - nsparse) * ntotal;
        let src_start = i * ntotal;
        let count = i + 1;
        band_out[dst_start..(dst_start + count)]
            .copy_from_slice(&dense[src_start..(src_start + count)]);
    }

    Ok(())
}

/// Like [`dense_to_band_into`], but fails closed with
/// [`BandCholError::OutsideBandNonZero`] if any lower-triangle entry outside the
/// declared sparse band exceeds `tol` in absolute value (or is non-finite).
pub fn dense_to_band_checked_into(
    layout: BandLayout,
    dense: &[f64],
    tol: f64,
    band_out: &mut [f64],
) -> Result<(), BandCholError> {
    let dense_len = layout
        .ntotal
        .checked_mul(layout.ntotal)
        .ok_or(BandCholError::StorageOverflow)?;
    if dense.len() != dense_len {
        return Err(BandCholError::BufferLengthMismatch {
            label: "dense",
            expected: dense_len,
            actual: dense.len(),
        });
    }
    for i in 0..layout.nsparse {
        let width = i.min(layout.nband - 1);
        let band_col_start = i - width;
        for j in 0..band_col_start {
            let v = dense[i * layout.ntotal + j];
            if !v.is_finite() || v.abs() > tol {
                return Err(BandCholError::OutsideBandNonZero {
                    row: i,
                    col: j,
                    value: v,
                });
            }
        }
    }
    dense_to_band_into(layout, dense, band_out)
}

/// Multiply a packed band-plus-border matrix by `nvec` contiguous vectors of
/// length `ntotal` (MuJoCo `mju_bandMulMatVec`).
///
/// When `symmetric` is `true`, computes `A * v` for the full symmetric matrix
/// reconstructed from its lower triangle; when `false`, computes `L * v` using
/// only the lower triangle.
pub fn band_mul_mat_vec_into(
    layout: BandLayout,
    mat: &[f64],
    vecs: &[f64],
    nvec: usize,
    symmetric: bool,
    out: &mut [f64],
) -> Result<(), BandCholError> {
    let expected_vec_len = layout
        .ntotal
        .checked_mul(nvec)
        .ok_or(BandCholError::StorageOverflow)?;
    if mat.len() != layout.storage_len {
        return Err(BandCholError::BufferLengthMismatch {
            label: "mat",
            expected: layout.storage_len,
            actual: mat.len(),
        });
    }
    if vecs.len() != expected_vec_len {
        return Err(BandCholError::BufferLengthMismatch {
            label: "vecs",
            expected: expected_vec_len,
            actual: vecs.len(),
        });
    }
    if out.len() != expected_vec_len {
        return Err(BandCholError::BufferLengthMismatch {
            label: "out",
            expected: expected_vec_len,
            actual: out.len(),
        });
    }
    if layout.ntotal == 0 || nvec == 0 {
        return Ok(());
    }

    let ntotal = layout.ntotal;
    let nband = layout.nband;
    let nsparse = layout.nsparse;
    let dense_base = nsparse * nband;

    for v in 0..nvec {
        let vec_v = &vecs[(v * ntotal)..((v + 1) * ntotal)];
        let res_v = &mut out[(v * ntotal)..((v + 1) * ntotal)];

        // Leading sparse band rows.
        for i in 0..nsparse {
            let width = (i + 1).min(nband);
            let adr = (i + 1) * nband - width;
            let offset = i + 1 - width;
            res_v[i] = dot_slice(&mat[adr..(adr + width)], &vec_v[offset..(offset + width)]);
            if symmetric && width > 1 {
                axpy_slice(
                    &mut res_v[offset..(offset + width - 1)],
                    &mat[adr..(adr + width - 1)],
                    vec_v[i],
                );
            }
        }

        // Trailing dense border rows.
        for i in nsparse..ntotal {
            let adr = dense_base + (i - nsparse) * ntotal;
            res_v[i] = dot_slice(&mat[adr..(adr + i + 1)], &vec_v[0..(i + 1)]);
            if symmetric && i > 0 {
                axpy_slice(&mut res_v[0..i], &mat[adr..(adr + i)], vec_v[i]);
            }
        }
    }

    Ok(())
}

/// Owning packed band-plus-dense-border lower-triangular matrix wrapper.
#[derive(Debug, Clone, PartialEq)]
pub struct BandMatrix {
    layout: BandLayout,
    data: Vec<f64>,
}

impl BandMatrix {
    /// Allocate a zero-initialized band-plus-border matrix for `layout`.
    pub fn zeros(layout: BandLayout) -> Self {
        Self {
            layout,
            data: vec![0.0; layout.storage_len],
        }
    }

    /// Pack a row-major dense matrix into a new [`BandMatrix`].
    pub fn from_dense(layout: BandLayout, dense: &[f64]) -> Result<Self, BandCholError> {
        let mut mat = Self::zeros(layout);
        dense_to_band_into(layout, dense, &mut mat.data)?;
        Ok(mat)
    }

    /// Matrix layout descriptor.
    #[inline]
    pub const fn layout(&self) -> BandLayout {
        self.layout
    }

    /// Read-only access to the packed storage buffer.
    #[inline]
    pub fn data(&self) -> &[f64] {
        &self.data
    }

    /// Mutable access to the packed storage buffer.
    #[inline]
    pub fn data_mut(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Reset all stored entries to zero without reallocating.
    #[inline]
    pub fn clear(&mut self) {
        self.data.fill(0.0);
    }

    /// Read lower-triangle entry `(row, col)` (`col <= row`), or `None` if outside
    /// the band-border pattern.
    #[inline]
    pub fn get_lower(&self, row: usize, col: usize) -> Option<f64> {
        self.layout.lower_index(row, col).map(|idx| self.data[idx])
    }

    /// Read symmetric entry `(row, col)` (returning `0.0` for in-bounds entries
    /// outside the sparse band).
    #[inline]
    pub fn get_symmetric(&self, row: usize, col: usize) -> Option<f64> {
        if row >= self.layout.ntotal || col >= self.layout.ntotal {
            return None;
        }
        let (r, c) = if row >= col { (row, col) } else { (col, row) };
        Some(self.get_lower(r, c).unwrap_or(0.0))
    }

    /// Set lower-triangle entry `(row, col)` (`col <= row`).
    #[inline]
    pub fn set_lower(&mut self, row: usize, col: usize, value: f64) -> Result<(), BandCholError> {
        let idx = self
            .layout
            .lower_index(row, col)
            .ok_or(BandCholError::OutsidePattern { row, col })?;
        self.data[idx] = value;
        Ok(())
    }

    /// Accumulate `delta` into lower-triangle entry `(row, col)` (`col <= row`).
    #[inline]
    pub fn add_lower(&mut self, row: usize, col: usize, delta: f64) -> Result<(), BandCholError> {
        let idx = self
            .layout
            .lower_index(row, col)
            .ok_or(BandCholError::OutsidePattern { row, col })?;
        self.data[idx] += delta;
        Ok(())
    }

    /// Factor `self` in place into `L` such that `A + diag_add*I + diag_mul*diag(A) = L * L^T`.
    pub fn factor_cholesky_in_place(
        &mut self,
        diag_add: f64,
        diag_mul: f64,
        min_pivot: f64,
    ) -> Result<f64, BandCholError> {
        chol_factor_band_in_place(self.layout, &mut self.data, diag_add, diag_mul, min_pivot)
    }

    /// Solve `(L * L^T) * x = b` in place assuming `self` has been factored.
    pub fn solve_in_place(&self, rhs_and_out: &mut [f64]) -> Result<(), BandCholError> {
        chol_solve_band_in_place(self.layout, &self.data, rhs_and_out)
    }

    /// Solve `(L * L^T) * x = rhs` into `out` assuming `self` has been factored.
    pub fn solve_into(&self, rhs: &[f64], out: &mut [f64]) -> Result<(), BandCholError> {
        chol_solve_band_into(self.layout, &self.data, rhs, out)
    }

    /// Expand `self` into a row-major `ntotal × ntotal` dense matrix.
    pub fn to_dense(&self, symmetric: bool) -> Result<Vec<f64>, BandCholError> {
        let n2 = self
            .layout
            .ntotal
            .checked_mul(self.layout.ntotal)
            .ok_or(BandCholError::StorageOverflow)?;
        let mut dense = vec![0.0; n2];
        band_to_dense_into(self.layout, &self.data, symmetric, &mut dense)?;
        Ok(dense)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a deterministic SPD band-plus-border dense matrix `A = B * B^T + shift * I`
    /// where `B` is lower-triangular with the exact same band-border sparsity pattern,
    /// OR directly assemble a diagonally dominant symmetric band-border matrix.
    fn make_spd_band_border_dense(ntotal: usize, nband: usize, ndense: usize) -> Vec<f64> {
        let nsparse = ntotal - ndense;
        let mut a = vec![0.0; ntotal * ntotal];

        // Deterministic off-diagonal entries inside the lower band + dense border.
        let mut state: u64 = 0x5EED_BAAD_1234_5678 ^ ((ntotal as u64) << 16) ^ (nband as u64);
        let mut next_signed = || -> f64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let bits = ((state >> 11) as f64) / ((1_u64 << 53) as f64);
            2.0 * bits - 1.0
        };

        for i in 0..ntotal {
            let j_start = if i < nsparse {
                i.saturating_sub(nband - 1)
            } else {
                0
            };
            for j in j_start..i {
                let val = 0.25 * next_signed();
                a[i * ntotal + j] = val;
                a[j * ntotal + i] = val;
            }
        }

        // Strict diagonal dominance guarantees SPD.
        for i in 0..ntotal {
            let mut row_abs = 0.0;
            for j in 0..ntotal {
                if i != j {
                    row_abs += a[i * ntotal + j].abs();
                }
            }
            a[i * ntotal + i] = row_abs + 2.5 + 0.1 * (i as f64);
        }
        a
    }

    #[test]
    fn band_border_cholesky_factor_solve_and_matvec_match_dense_across_regimes() {
        // Test pure diagonal (nband=1), tridiagonal + border, wide band + border,
        // pure band (ndense=0), pure dense (ndense=ntotal), and nband > nsparse.
        let configs = [
            (1, 1, 0),
            (6, 1, 0),
            (8, 2, 0),
            (10, 3, 2),
            (14, 4, 4),
            (12, 5, 3),
            (7, 0, 7),
            (6, 5, 2), // nband > nsparse (= 4)
        ];

        for &(ntotal, nband, ndense) in &configs {
            let layout = BandLayout::new(ntotal, nband, ndense).expect("valid layout");
            let dense_a = make_spd_band_border_dense(ntotal, nband.max(1), ndense);

            let mut packed = vec![0.0; layout.storage_len()];
            dense_to_band_checked_into(layout, &dense_a, 0.0, &mut packed)
                .expect("dense matrix matches band-border sparsity");

            // Round-trip band -> dense reproduces A exactly.
            let mut dense_rt = vec![0.0; ntotal * ntotal];
            band_to_dense_into(layout, &packed, true, &mut dense_rt).expect("band_to_dense");
            for (k, (&orig, &rt)) in dense_a.iter().zip(dense_rt.iter()).enumerate() {
                assert!(
                    (orig - rt).abs() == 0.0,
                    "config ({ntotal},{nband},{ndense}) roundtrip mismatch at {k}: {orig} vs {rt}"
                );
            }

            // Multi-vector symmetric matvec matches dense A * V to machine epsilon.
            let nvec = 3;
            let vecs: Vec<f64> = (0..(ntotal * nvec))
                .map(|k| ((k as f64) * 0.37 - 1.1).sin())
                .collect();
            let mut band_av = vec![0.0; ntotal * nvec];
            band_mul_mat_vec_into(layout, &packed, &vecs, nvec, true, &mut band_av)
                .expect("symmetric matvec");

            for v in 0..nvec {
                for i in 0..ntotal {
                    let mut dense_sum = 0.0;
                    for j in 0..ntotal {
                        dense_sum += dense_a[i * ntotal + j] * vecs[v * ntotal + j];
                    }
                    let diff = (band_av[v * ntotal + i] - dense_sum).abs();
                    assert!(
                        diff < 1e-13,
                        "config ({ntotal},{nband},{ndense}) sym matvec err={diff}"
                    );
                }
            }

            // Factor A + diag_add*I + diag_mul*diag(A) = L * L^T.
            let diag_add = 0.125;
            let diag_mul = 0.05;
            let mut factor = packed.clone();
            let min_diag = chol_factor_band_in_place(
                layout,
                &mut factor,
                diag_add,
                diag_mul,
                DEFAULT_MIN_PIVOT,
            )
            .expect("SPD factorization succeeds");
            assert!(min_diag > 0.0 && min_diag.is_finite());

            // Verify L * L^T == A_reg exactly.
            let mut dense_l = vec![0.0; ntotal * ntotal];
            band_to_dense_into(layout, &factor, false, &mut dense_l).expect("expand L");
            for i in 0..ntotal {
                for j in 0..ntotal {
                    let mut llt = 0.0;
                    for k in 0..ntotal {
                        llt += dense_l[i * ntotal + k] * dense_l[j * ntotal + k];
                    }
                    let expected = if i == j {
                        let d = dense_a[i * ntotal + i];
                        d + diag_add + diag_mul * d
                    } else {
                        dense_a[i * ntotal + j]
                    };
                    let err = (llt - expected).abs();
                    assert!(
                        err < 1e-12,
                        "config ({ntotal},{nband},{ndense}) L*L^T mismatch at ({i},{j}): err={err}"
                    );
                }
            }

            // Verify lower-triangular matvec L * x agrees with dense_l * x.
            let x_true: Vec<f64> = (0..ntotal)
                .map(|i| 1.0 + 0.25 * (i as f64) * if i % 2 == 0 { 1.0 } else { -1.0 })
                .collect();
            let mut lx_band = vec![0.0; ntotal];
            band_mul_mat_vec_into(layout, &factor, &x_true, 1, false, &mut lx_band)
                .expect("lower matvec");
            for i in 0..ntotal {
                let mut lx_dense = 0.0;
                for j in 0..=i {
                    lx_dense += dense_l[i * ntotal + j] * x_true[j];
                }
                assert!((lx_band[i] - lx_dense).abs() < 1e-13);
            }

            // Build RHS b = A_reg * x_true and solve (L * L^T) * x = b.
            let mut rhs = vec![0.0; ntotal];
            for i in 0..ntotal {
                let mut s = 0.0;
                for j in 0..ntotal {
                    let aij = if i == j {
                        let d = dense_a[i * ntotal + i];
                        d + diag_add + diag_mul * d
                    } else {
                        dense_a[i * ntotal + j]
                    };
                    s += aij * x_true[j];
                }
                rhs[i] = s;
            }
            let mut x_sol = vec![0.0; ntotal];
            chol_solve_band_into(layout, &factor, &rhs, &mut x_sol).expect("band solve");
            for i in 0..ntotal {
                let err = (x_sol[i] - x_true[i]).abs();
                assert!(
                    err < 1e-12,
                    "config ({ntotal},{nband},{ndense}) solve mismatch at {i}: err={err}"
                );
            }

            // Verify chol_solve_lower_in_place solves L * y = L * x_true -> y == x_true.
            let mut y = lx_band.clone();
            chol_solve_lower_in_place(layout, &factor, &mut y).expect("lower solve");
            for i in 0..ntotal {
                assert!((y[i] - x_true[i]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn band_border_cholesky_handles_edge_cases_and_fails_closed() {
        // Empty 0x0 matrix is a clean no-op.
        let empty = BandLayout::new(0, 0, 0).expect("empty layout");
        let mut buf: Vec<f64> = Vec::new();
        assert_eq!(
            chol_factor_band_in_place(empty, &mut buf, 0.0, 0.0, DEFAULT_MIN_PIVOT).unwrap(),
            0.0
        );
        let mut rhs: Vec<f64> = Vec::new();
        chol_solve_band_in_place(empty, &buf, &mut rhs).unwrap();

        // Invalid layout rejection.
        assert!(matches!(
            BandLayout::new(4, 2, 5),
            Err(BandCholError::InvalidLayout { .. })
        ));
        assert!(matches!(
            BandLayout::new(4, 0, 2),
            Err(BandCholError::InvalidLayout { .. })
        ));

        // Indefinite matrix fails closed at the exact failing pivot.
        let layout = BandLayout::new(5, 2, 1).expect("5x5 tridiag+border");
        let mut m = BandMatrix::zeros(layout);
        for i in 0..5 {
            m.set_lower(i, i, 2.0).unwrap();
        }
        m.set_lower(2, 1, 2.5).unwrap(); // 2*2 - 2.5^2 < 0 at pivot 2!
        let err = m
            .factor_cholesky_in_place(0.0, 0.0, DEFAULT_MIN_PIVOT)
            .unwrap_err();
        assert!(matches!(
            err,
            BandCholError::NotPositiveDefinite { pivot_index: 2, .. }
        ));

        // Non-finite off-diagonal fails closed before factorizing.
        let mut m_nan = BandMatrix::zeros(layout);
        for i in 0..5 {
            m_nan.set_lower(i, i, 4.0).unwrap();
        }
        m_nan.set_lower(4, 0, f64::NAN).unwrap();
        assert!(matches!(
            m_nan.factor_cholesky_in_place(0.0, 0.0, DEFAULT_MIN_PIVOT),
            Err(BandCholError::NonFinite { .. })
        ));

        // Strict dense-to-band rejects nonzero outside declared band.
        let mut dense = vec![0.0; 25];
        for i in 0..5 {
            dense[i * 5 + i] = 3.0;
        }
        dense[3 * 5 + 0] = 0.5; // row 3 is sparse (nsparse=4), col 0 has dist 3 >= nband=2.
        let mut packed = vec![0.0; layout.storage_len()];
        assert!(matches!(
            dense_to_band_checked_into(layout, &dense, 1e-12, &mut packed),
            Err(BandCholError::OutsideBandNonZero { row: 3, col: 0, .. })
        ));
    }
}
