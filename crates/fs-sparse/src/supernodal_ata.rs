//! Split Count / Symbolic / Numeric supernodal sparse `Aᵀ D A` and `A D Aᵀ`
//! products (MuJoCo `mju_sqrMatTDSparse*` pattern, J4).
//!
//! # Why Supernodes?
//!
//! In multibody robotics and contact mechanics:
//! - In `A D Aᵀ` (e.g. sparse Delassus `J D Jᵀ + diag(R)`), the 3, 4, or 6 rows
//!   of a single contact (`Slide3`, `Spin4`, `Roll6`) share identical active-DoF
//!   column patterns.
//! - In `Aᵀ D A` (e.g. Gauss–Newton `Jᵀ W J` or articulated normal equations),
//!   the 3 or 6 DoFs of a `Ball` or `Free` joint share identical incident rows.
//!
//! Consecutive output rows whose input sparsity patterns match are grouped into
//! supernodes of width `1..=MAX_SUPER` (`MAX_SUPER = 8`). The count pass and
//! symbolic pattern-union/sort execute **once per supernode** instead of once
//! per row, and the numeric pass accumulates all `s` rows of a supernode in a
//! cache-local `s`-wide tile with **zero heap allocations** on repeated calls.
//!
//! # Determinism & Bitwise Symmetry
//!
//! - `#![forbid(unsafe_code)]`, zero `.mul_add`, zero `HashMap`/`HashSet`.
//! - Every `(i, j)` product accumulates `d_k * (a_ik * a_jk)` in strictly
//!   ascending inner index `k` order. Because IEEE-754 multiplication is
//!   commutative (`a_ik * a_jk == a_jk * a_ik` bit-for-bit) and the shared
//!   inner indices `k` are visited in identical ascending order for `(i, j)`
//!   and `(j, i)`, the resulting matrix is **bitwise symmetric** and **bitwise
//!   identical** across all supernode widths `1..=MAX_SUPER`.

#![forbid(unsafe_code)]

use core::fmt;

use crate::Csr;

/// Maximum number of consecutive identical-pattern rows fused into one supernode.
pub const MAX_SUPER: usize = 8;

/// Typed fail-closed errors for supernodal sparse normal products.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SupernodalAtaError {
    /// Input or output slice length did not match the analyzed pattern.
    LengthMismatch {
        /// Diagnostic field name.
        field: &'static str,
        /// Expected length.
        expected: usize,
        /// Supplied length.
        actual: usize,
    },
    /// A non-finite (`NaN` or `±inf`) value was supplied.
    NonFinite {
        /// Diagnostic field name.
        field: &'static str,
        /// Offending element index.
        index: usize,
    },
    /// A non-zero diagonal shift targeted a row without a diagonal slot in the pattern.
    MissingDiagonalSlot {
        /// Row index lacking `(row, row)` in the analyzed sparsity pattern.
        row: usize,
    },
}

impl fmt::Display for SupernodalAtaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch {
                field,
                expected,
                actual,
            } => write!(
                f,
                "supernodal sparse product length mismatch for {field}: expected {expected}, got {actual}"
            ),
            Self::NonFinite { field, index } => write!(
                f,
                "supernodal sparse product non-finite entry in {field}[{index}]"
            ),
            Self::MissingDiagonalSlot { row } => write!(
                f,
                "supernodal sparse product diagonal shift requested for row {row}, \
                 but pattern was analyzed without diagonal slot ({row}, {row})"
            ),
        }
    }
}

impl std::error::Error for SupernodalAtaError {}

/// Orientation of the supernodal product relative to the caller's source CSR `A`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProductOrientation {
    /// Computes `H = Aᵀ D A` (`ncols × ncols`, inner dimension `nrows`).
    Ata,
    /// Computes `H = A D Aᵀ` (`nrows × nrows`, inner dimension `ncols`).
    Aat,
}

/// One fused supernode of consecutive output rows sharing an identical input pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SupernodeSpan {
    /// First output row index in this supernode.
    pub row_start: usize,
    /// Number of consecutive output rows in this supernode (`1..=MAX_SUPER`).
    pub width: usize,
}

/// Reusable symbolic analysis for `H = Aᵀ D A` or `H = A D Aᵀ`.
///
/// Built once per sparsity pattern via [`Self::analyze_ata`] or
/// [`Self::analyze_aat`]; subsequent numeric evaluations via [`Self::numeric_into`]
/// perform zero heap allocations when reusing a [`SupernodalAtaWorkspace`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SupernodalAtaPattern {
    orientation: ProductOrientation,
    /// Output matrix dimension (`n` for `Aᵀ D A`, `m` for `A D Aᵀ`).
    out_dim: usize,
    /// Inner contracted dimension (`m` for `Aᵀ D A`, `n` for `A D Aᵀ`).
    inner_dim: usize,
    /// Expected number of nonzeros in the caller's source CSR value array `a.vals()`.
    input_nnz: usize,
    /// Canonical CSR row pointer of `B` (`out_dim × inner_dim`), where `H = B D Bᵀ`.
    b_row_ptr: Vec<usize>,
    /// Canonical CSR column indices of `B`.
    b_col_idx: Vec<usize>,
    /// Optional permutation mapping each entry of `B` back to `a.vals()` (`Some` for `Ata`, `None` for `Aat`).
    b_src_idx: Option<Vec<usize>>,
    /// Canonical CSR row pointer of `Bᵀ` (`inner_dim × out_dim`).
    bt_row_ptr: Vec<usize>,
    /// Canonical CSR column indices of `Bᵀ`.
    bt_col_idx: Vec<usize>,
    /// Permutation mapping each entry of `Bᵀ` back to `a.vals()`.
    bt_src_idx: Vec<usize>,
    /// Supernode partition covering `0..out_dim`.
    supernodes: Vec<SupernodeSpan>,
    /// Canonical strictly-ascending CSR row pointer of output `H` (`out_dim + 1`).
    out_row_ptr: Vec<usize>,
    /// Canonical strictly-ascending CSR column indices of output `H` (`out_nnz`).
    out_col_idx: Vec<usize>,
    /// Cached index in `out_col_idx` of diagonal entry `(r, r)` if present.
    diag_pos: Vec<Option<usize>>,
    /// Maximum number of nonzeros in any single output row of `H`.
    max_row_nnz: usize,
    /// Maximum supernode width actually present (`0` if `out_dim == 0`).
    max_super_width: usize,
}

/// Reusable zero-allocation scratch workspace for [`SupernodalAtaPattern::numeric_into`].
#[derive(Debug, Clone, Default)]
pub struct SupernodalAtaWorkspace {
    /// Gathered values of `B` when `orientation == Ata` (empty for `Aat`).
    b_vals: Vec<f64>,
    /// Gathered values of `Bᵀ` (contiguous cache-friendly reads in the inner loop).
    bt_vals: Vec<f64>,
    /// Column-to-local-slot lookup table of length `out_dim` (`usize::MAX` when unmapped).
    col_to_local: Vec<usize>,
    /// Dense supernode tile accumulator of length `max_row_nnz * max_super_width`.
    tile_acc: Vec<f64>,
    /// Per-inner-step row coefficients `b_row[r]` for the active supernode.
    row_coeffs: [f64; MAX_SUPER],
}

impl SupernodalAtaWorkspace {
    /// Allocate workspace buffers sized for `pattern` so all subsequent
    /// [`SupernodalAtaPattern::numeric_into`] calls perform zero heap allocations.
    #[must_use]
    pub fn for_pattern(pattern: &SupernodalAtaPattern) -> Self {
        let mut ws = Self::default();
        ws.ensure_capacity(pattern);
        ws
    }

    /// Grow scratch buffers if needed so `pattern` fits without reallocation on hot calls.
    pub fn ensure_capacity(&mut self, pattern: &SupernodalAtaPattern) {
        let need_b = if pattern.b_src_idx.is_some() {
            pattern.input_nnz
        } else {
            0
        };
        if self.b_vals.len() < need_b {
            self.b_vals.resize(need_b, 0.0);
        }
        if self.bt_vals.len() < pattern.input_nnz {
            self.bt_vals.resize(pattern.input_nnz, 0.0);
        }
        if self.col_to_local.len() < pattern.out_dim {
            self.col_to_local.resize(pattern.out_dim, usize::MAX);
        }
        let need_tile = pattern.max_row_nnz.saturating_mul(pattern.max_super_width);
        if self.tile_acc.len() < need_tile {
            self.tile_acc.resize(need_tile, 0.0);
        }
    }

    /// Snapshot of current scratch capacities for allocation-hygiene verification.
    #[must_use]
    pub fn capacities(&self) -> (usize, usize, usize, usize) {
        (
            self.b_vals.capacity(),
            self.bt_vals.capacity(),
            self.col_to_local.capacity(),
            self.tile_acc.capacity(),
        )
    }
}

impl SupernodalAtaPattern {
    /// Analyze the sparsity pattern of `H = Aᵀ D A` (`ncols × ncols`).
    ///
    /// When `include_diag_slots` is `true`, every diagonal entry `(i, i)` is
    /// guaranteed to exist in the output pattern so a subsequent diagonal shift
    /// `+ diag(R)` can be added in-place without changing sparsity.
    #[must_use]
    pub fn analyze_ata(a: &Csr, include_diag_slots: bool) -> Self {
        let m = a.nrows();
        let n = a.ncols();
        let nnz = a.nnz();

        // B = Aᵀ (n × m), Bᵀ = A (m × n).
        let (b_row_ptr, b_col_idx, b_src_idx) = transpose_pattern(a);
        let mut bt_row_ptr = Vec::with_capacity(m + 1);
        let mut bt_col_idx = Vec::with_capacity(nnz);
        bt_row_ptr.push(0);
        for r in 0..m {
            let cols = a.row(r).0;
            bt_col_idx.extend_from_slice(cols);
            bt_row_ptr.push(bt_col_idx.len());
        }
        let bt_src_idx: Vec<usize> = (0..nnz).collect();

        Self::analyze_from_b_and_bt(
            ProductOrientation::Ata,
            n,
            m,
            nnz,
            b_row_ptr,
            b_col_idx,
            Some(b_src_idx),
            bt_row_ptr,
            bt_col_idx,
            bt_src_idx,
            include_diag_slots,
        )
    }

    /// Analyze the sparsity pattern of `H = A D Aᵀ` (`nrows × nrows`), e.g.
    /// sparse Delassus `J D Jᵀ + diag(R)`.
    ///
    /// Consecutive rows of `A` with identical column patterns (such as the
    /// `3`, `4`, or `6` rows of a contact) are fused into supernodes up to
    /// [`MAX_SUPER`].
    #[must_use]
    pub fn analyze_aat(a: &Csr, include_diag_slots: bool) -> Self {
        let m = a.nrows();
        let n = a.ncols();
        let nnz = a.nnz();

        // B = A (m × n), Bᵀ = Aᵀ (n × m).
        let mut b_row_ptr = Vec::with_capacity(m + 1);
        let mut b_col_idx = Vec::with_capacity(nnz);
        b_row_ptr.push(0);
        for r in 0..m {
            let cols = a.row(r).0;
            b_col_idx.extend_from_slice(cols);
            b_row_ptr.push(b_col_idx.len());
        }
        let (bt_row_ptr, bt_col_idx, bt_src_idx) = transpose_pattern(a);

        Self::analyze_from_b_and_bt(
            ProductOrientation::Aat,
            m,
            n,
            nnz,
            b_row_ptr,
            b_col_idx,
            None,
            bt_row_ptr,
            bt_col_idx,
            bt_src_idx,
            include_diag_slots,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn analyze_from_b_and_bt(
        orientation: ProductOrientation,
        out_dim: usize,
        inner_dim: usize,
        input_nnz: usize,
        b_row_ptr: Vec<usize>,
        b_col_idx: Vec<usize>,
        b_src_idx: Option<Vec<usize>>,
        bt_row_ptr: Vec<usize>,
        bt_col_idx: Vec<usize>,
        bt_src_idx: Vec<usize>,
        include_diag_slots: bool,
    ) -> Self {
        // 1. Detect consecutive identical-pattern supernodes (capped at MAX_SUPER).
        let mut supernodes: Vec<SupernodeSpan> = Vec::new();
        let mut r = 0usize;
        let mut max_super_width = 0usize;
        while r < out_dim {
            let rep_cols = &b_col_idx[b_row_ptr[r]..b_row_ptr[r + 1]];
            let mut width = 1usize;
            while width < MAX_SUPER && r + width < out_dim {
                let next_cols = &b_col_idx[b_row_ptr[r + width]..b_row_ptr[r + width + 1]];
                if next_cols == rep_cols {
                    width += 1;
                } else {
                    break;
                }
            }
            if width > max_super_width {
                max_super_width = width;
            }
            supernodes.push(SupernodeSpan {
                row_start: r,
                width,
            });
            r += width;
        }

        // 2. Count pass: compute per-row nnz once per supernode.
        let mut marker = vec![usize::MAX; out_dim];
        let mut out_row_ptr = vec![0usize; out_dim + 1];
        let mut max_row_nnz = 0usize;
        for (sn_id, sn) in supernodes.iter().enumerate() {
            let rep_cols = &b_col_idx[b_row_ptr[sn.row_start]..b_row_ptr[sn.row_start + 1]];
            let mut base_cnt = 0usize;
            for &k in rep_cols {
                let col_rows = &bt_col_idx[bt_row_ptr[k]..bt_row_ptr[k + 1]];
                for &j in col_rows {
                    if marker[j] != sn_id {
                        marker[j] = sn_id;
                        base_cnt += 1;
                    }
                }
            }
            for offset in 0..sn.width {
                let row = sn.row_start + offset;
                let extra_diag = usize::from(include_diag_slots && marker[row] != sn_id);
                let row_cnt = base_cnt + extra_diag;
                out_row_ptr[row + 1] = row_cnt;
                if row_cnt > max_row_nnz {
                    max_row_nnz = row_cnt;
                }
            }
        }
        for i in 0..out_dim {
            out_row_ptr[i + 1] += out_row_ptr[i];
        }
        let out_nnz = out_row_ptr[out_dim];

        // 3. Symbolic pass: compute sorted column union once per supernode, then replicate.
        marker.fill(usize::MAX);
        let mut out_col_idx = vec![0usize; out_nnz];
        let mut diag_pos = vec![None; out_dim];
        let mut union_cols: Vec<usize> = Vec::with_capacity(max_row_nnz);
        for (sn_id, sn) in supernodes.iter().enumerate() {
            union_cols.clear();
            let rep_cols = &b_col_idx[b_row_ptr[sn.row_start]..b_row_ptr[sn.row_start + 1]];
            for &k in rep_cols {
                let col_rows = &bt_col_idx[bt_row_ptr[k]..bt_row_ptr[k + 1]];
                for &j in col_rows {
                    if marker[j] != sn_id {
                        marker[j] = sn_id;
                        union_cols.push(j);
                    }
                }
            }
            union_cols.sort_unstable();

            for offset in 0..sn.width {
                let row = sn.row_start + offset;
                let dst_start = out_row_ptr[row];
                let dst_end = out_row_ptr[row + 1];
                let dst = &mut out_col_idx[dst_start..dst_end];
                if include_diag_slots && marker[row] != sn_id {
                    // Insert `row` into sorted `union_cols` without mutating `union_cols`.
                    let ins = union_cols.partition_point(|&c| c < row);
                    dst[..ins].copy_from_slice(&union_cols[..ins]);
                    dst[ins] = row;
                    dst[ins + 1..].copy_from_slice(&union_cols[ins..]);
                    diag_pos[row] = Some(dst_start + ins);
                } else {
                    dst.copy_from_slice(&union_cols);
                    if let Ok(local) = union_cols.binary_search(&row) {
                        diag_pos[row] = Some(dst_start + local);
                    }
                }
            }
        }

        Self {
            orientation,
            out_dim,
            inner_dim,
            input_nnz,
            b_row_ptr,
            b_col_idx,
            b_src_idx,
            bt_row_ptr,
            bt_col_idx,
            bt_src_idx,
            supernodes,
            out_row_ptr,
            out_col_idx,
            diag_pos,
            max_row_nnz,
            max_super_width,
        }
    }

    /// Product orientation (`Ata` or `Aat`).
    #[must_use]
    pub const fn orientation(&self) -> ProductOrientation {
        self.orientation
    }

    /// Dimension `N` of the symmetric `N × N` output matrix `H`.
    #[must_use]
    pub const fn out_dim(&self) -> usize {
        self.out_dim
    }

    /// Inner contracted dimension of the product.
    #[must_use]
    pub const fn inner_dim(&self) -> usize {
        self.inner_dim
    }

    /// Expected nonzero count of the source CSR value array `a`.
    #[must_use]
    pub const fn input_nnz(&self) -> usize {
        self.input_nnz
    }

    /// Number of stored nonzeros in the output symmetric CSR matrix `H`.
    #[must_use]
    pub fn out_nnz(&self) -> usize {
        self.out_col_idx.len()
    }

    /// Output CSR row pointer slice (`out_dim + 1`).
    #[must_use]
    pub fn out_row_ptr(&self) -> &[usize] {
        &self.out_row_ptr
    }

    /// Output CSR strictly-ascending column index slice (`out_nnz`).
    #[must_use]
    pub fn out_col_idx(&self) -> &[usize] {
        &self.out_col_idx
    }

    /// Detected supernode partition covering `0..out_dim`.
    #[must_use]
    pub fn supernodes(&self) -> &[SupernodeSpan] {
        &self.supernodes
    }

    /// Index of diagonal slot `(row, row)` inside `out_col_idx` / `out_vals`, if present.
    #[must_use]
    pub fn diag_slot(&self, row: usize) -> Option<usize> {
        self.diag_pos.get(row).copied().flatten()
    }

    /// Evaluate the numeric values of `H = Aᵀ D A (+ diag_shift)` or
    /// `H = A D Aᵀ (+ diag_shift)` into `out_vals`.
    ///
    /// Performs **zero heap allocations** when `ws` was sized with
    /// [`SupernodalAtaWorkspace::for_pattern`] or [`SupernodalAtaWorkspace::ensure_capacity`].
    ///
    /// # Errors
    /// Fails closed on slice length mismatch, non-finite entries, or a non-zero
    /// `diag_shift[r]` targeting a row lacking a diagonal slot in the pattern.
    pub fn numeric_into(
        &self,
        a_vals: &[f64],
        diag: Option<&[f64]>,
        diag_shift: Option<&[f64]>,
        ws: &mut SupernodalAtaWorkspace,
        out_vals: &mut [f64],
    ) -> Result<(), SupernodalAtaError> {
        if a_vals.len() != self.input_nnz {
            return Err(SupernodalAtaError::LengthMismatch {
                field: "a_vals",
                expected: self.input_nnz,
                actual: a_vals.len(),
            });
        }
        if out_vals.len() != self.out_col_idx.len() {
            return Err(SupernodalAtaError::LengthMismatch {
                field: "out_vals",
                expected: self.out_col_idx.len(),
                actual: out_vals.len(),
            });
        }
        for (i, &v) in a_vals.iter().enumerate() {
            if !v.is_finite() {
                return Err(SupernodalAtaError::NonFinite {
                    field: "a_vals",
                    index: i,
                });
            }
        }
        if let Some(d) = diag {
            if d.len() != self.inner_dim {
                return Err(SupernodalAtaError::LengthMismatch {
                    field: "diag",
                    expected: self.inner_dim,
                    actual: d.len(),
                });
            }
            for (i, &v) in d.iter().enumerate() {
                if !v.is_finite() {
                    return Err(SupernodalAtaError::NonFinite {
                        field: "diag",
                        index: i,
                    });
                }
            }
        }
        if let Some(shift) = diag_shift {
            if shift.len() != self.out_dim {
                return Err(SupernodalAtaError::LengthMismatch {
                    field: "diag_shift",
                    expected: self.out_dim,
                    actual: shift.len(),
                });
            }
            for (i, &v) in shift.iter().enumerate() {
                if !v.is_finite() {
                    return Err(SupernodalAtaError::NonFinite {
                        field: "diag_shift",
                        index: i,
                    });
                }
                if v != 0.0 && self.diag_pos[i].is_none() {
                    return Err(SupernodalAtaError::MissingDiagonalSlot { row: i });
                }
            }
        }

        ws.ensure_capacity(self);

        // Linear-pass value gathers so inner supernodal loop has sequential reads.
        let b_vals_slice: &[f64] = match &self.b_src_idx {
            Some(src_idx) => {
                for (dst, &src) in ws.b_vals[..self.input_nnz].iter_mut().zip(src_idx.iter()) {
                    *dst = a_vals[src];
                }
                &ws.b_vals[..self.input_nnz]
            }
            None => a_vals,
        };
        for (dst, &src) in ws.bt_vals[..self.input_nnz]
            .iter_mut()
            .zip(self.bt_src_idx.iter())
        {
            *dst = a_vals[src];
        }

        // Supernodal numeric accumulation: H[i, j] = sum_k d_k * (B[i, k] * B[j, k]).
        for sn in &self.supernodes {
            let s = sn.width;
            let r0 = sn.row_start;
            let rep_b_start = self.b_row_ptr[r0];
            let rep_b_end = self.b_row_ptr[r0 + 1];
            let rep_b_len = rep_b_end - rep_b_start;
            let rep_b_cols = &self.b_col_idx[rep_b_start..rep_b_end];

            // Note: all rows in `sn` share the exact same base off-diagonal union;
            // if `include_diag_slots` inserted a synthetic diagonal on a zero row,
            // `rep_b_len == 0` so the inner loop below is skipped cleanly.
            if rep_b_len == 0 {
                for offset in 0..s {
                    let row = r0 + offset;
                    let start = self.out_row_ptr[row];
                    let end = self.out_row_ptr[row + 1];
                    out_vals[start..end].fill(0.0);
                }
                continue;
            }

            // Every non-empty row in `sn` has identical `out_col_idx` (because `row`
            // itself appears in `bt_col_idx` for every `k` in `rep_b_cols`, so every
            // diagonal in `sn` is already part of the symbolic union).
            let out_start0 = self.out_row_ptr[r0];
            let out_end0 = self.out_row_ptr[r0 + 1];
            let row_cnt = out_end0 - out_start0;
            let out_cols0 = &self.out_col_idx[out_start0..out_end0];

            for (local, &col) in out_cols0.iter().enumerate() {
                ws.col_to_local[col] = local;
            }
            ws.tile_acc[..row_cnt * s].fill(0.0);

            for t in 0..rep_b_len {
                let k = rep_b_cols[t];
                for offset in 0..s {
                    let row_b_start = self.b_row_ptr[r0 + offset];
                    ws.row_coeffs[offset] = b_vals_slice[row_b_start + t];
                }
                let bt_start = self.bt_row_ptr[k];
                let bt_end = self.bt_row_ptr[k + 1];
                let bt_cols = &self.bt_col_idx[bt_start..bt_end];
                let bt_vs = &ws.bt_vals[bt_start..bt_end];

                match diag {
                    Some(d) => {
                        let dk = d[k];
                        if dk == 0.0 {
                            continue;
                        }
                        for (&j, &bjk) in bt_cols.iter().zip(bt_vs.iter()) {
                            let local = ws.col_to_local[j];
                            let base = local * s;
                            for offset in 0..s {
                                // `dk * (b_ik * b_jk)` guarantees bitwise symmetry H[i,j] == H[j,i].
                                let prod = ws.row_coeffs[offset] * bjk;
                                ws.tile_acc[base + offset] += dk * prod;
                            }
                        }
                    }
                    None => {
                        for (&j, &bjk) in bt_cols.iter().zip(bt_vs.iter()) {
                            let local = ws.col_to_local[j];
                            let base = local * s;
                            for offset in 0..s {
                                ws.tile_acc[base + offset] += ws.row_coeffs[offset] * bjk;
                            }
                        }
                    }
                }
            }

            // Scatter tile back to canonical row-major CSR output slots.
            for offset in 0..s {
                let row = r0 + offset;
                let dst = &mut out_vals[self.out_row_ptr[row]..self.out_row_ptr[row + 1]];
                for local in 0..row_cnt {
                    dst[local] = ws.tile_acc[local * s + offset];
                }
            }

            // Clean up lookup slots in O(row_cnt).
            for &col in out_cols0 {
                ws.col_to_local[col] = usize::MAX;
            }
        }

        // Apply optional diagonal shift `+ diag(R)` in-place.
        if let Some(shift) = diag_shift {
            for (row, &sval) in shift.iter().enumerate() {
                if sval != 0.0
                    && let Some(slot) = self.diag_pos[row]
                {
                    out_vals[slot] += sval;
                }
            }
        }

        Ok(())
    }

    /// Convenience wrapper that allocates `out_vals`, evaluates `numeric_into`,
    /// and returns a canonical [`Csr`] matrix.
    ///
    /// # Errors
    /// Propagates validation errors from [`Self::numeric_into`].
    pub fn evaluate_csr(
        &self,
        a: &Csr,
        diag: Option<&[f64]>,
        diag_shift: Option<&[f64]>,
        ws: &mut SupernodalAtaWorkspace,
    ) -> Result<Csr, SupernodalAtaError> {
        let a_vals = collect_csr_vals(a);
        let mut out_vals = vec![0.0_f64; self.out_col_idx.len()];
        self.numeric_into(&a_vals, diag, diag_shift, ws, &mut out_vals)?;
        Ok(Csr::from_parts(
            self.out_dim,
            self.out_dim,
            self.out_row_ptr.clone(),
            self.out_col_idx.clone(),
            out_vals,
        ))
    }

    /// Wrap an already-computed `out_vals` buffer into a canonical [`Csr`].
    ///
    /// # Errors
    /// Fails closed if `out_vals.len() != self.out_nnz()`.
    pub fn into_csr_with_values(&self, out_vals: Vec<f64>) -> Result<Csr, SupernodalAtaError> {
        if out_vals.len() != self.out_col_idx.len() {
            return Err(SupernodalAtaError::LengthMismatch {
                field: "out_vals",
                expected: self.out_col_idx.len(),
                actual: out_vals.len(),
            });
        }
        Ok(Csr::from_parts(
            self.out_dim,
            self.out_dim,
            self.out_row_ptr.clone(),
            self.out_col_idx.clone(),
            out_vals,
        ))
    }
}

/// Flatten a canonical [`Csr`]'s row values into a contiguous slice matching its
/// canonical row-major nonzero ordering (for callers holding `&Csr`).
#[must_use]
pub fn collect_csr_vals(a: &Csr) -> Vec<f64> {
    let mut vals = Vec::with_capacity(a.nnz());
    for r in 0..a.nrows() {
        vals.extend_from_slice(a.row(r).1);
    }
    vals
}

/// Build the pattern transpose of `a` (`ncols × nrows`) along with the source
/// index permutation mapping each transposed slot back to `a`'s flat value order.
fn transpose_pattern(a: &Csr) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let nr = a.nrows();
    let nc = a.ncols();
    let nnz = a.nnz();
    let mut row_ptr = vec![0usize; nc + 1];
    for r in 0..nr {
        for &c in a.row(r).0 {
            row_ptr[c + 1] += 1;
        }
    }
    for c in 0..nc {
        row_ptr[c + 1] += row_ptr[c];
    }
    let mut col_idx = vec![0usize; nnz];
    let mut src_idx = vec![0usize; nnz];
    let mut cursor = row_ptr.clone();
    let mut flat = 0usize;
    for r in 0..nr {
        for &c in a.row(r).0 {
            let slot = cursor[c];
            col_idx[slot] = r;
            src_idx[slot] = flat;
            cursor[c] = slot + 1;
            flat += 1;
        }
    }
    (row_ptr, col_idx, src_idx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Coo;

    fn dense_ata(a: &Csr, diag: Option<&[f64]>, shift: Option<&[f64]>) -> Vec<f64> {
        let m = a.nrows();
        let n = a.ncols();
        let mut dense_a = vec![0.0_f64; m * n];
        for r in 0..m {
            let (cols, vals) = a.row(r);
            for (&c, &v) in cols.iter().zip(vals.iter()) {
                dense_a[r * n + c] = v;
            }
        }
        let mut h = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut acc = 0.0_f64;
                for k in 0..m {
                    let aik = dense_a[k * n + i];
                    let ajk = dense_a[k * n + j];
                    if aik != 0.0 && ajk != 0.0 {
                        let prod = aik * ajk;
                        acc += match diag {
                            Some(d) => d[k] * prod,
                            None => prod,
                        };
                    }
                }
                h[i * n + j] = acc;
            }
        }
        if let Some(s) = shift {
            for i in 0..n {
                h[i * n + i] += s[i];
            }
        }
        h
    }

    fn dense_aat(a: &Csr, diag: Option<&[f64]>, shift: Option<&[f64]>) -> Vec<f64> {
        let m = a.nrows();
        let n = a.ncols();
        let mut dense_a = vec![0.0_f64; m * n];
        for r in 0..m {
            let (cols, vals) = a.row(r);
            for (&c, &v) in cols.iter().zip(vals.iter()) {
                dense_a[r * n + c] = v;
            }
        }
        let mut h = vec![0.0_f64; m * m];
        for i in 0..m {
            for j in 0..m {
                let mut acc = 0.0_f64;
                for k in 0..n {
                    let aik = dense_a[i * n + k];
                    let ajk = dense_a[j * n + k];
                    if aik != 0.0 && ajk != 0.0 {
                        let prod = aik * ajk;
                        acc += match diag {
                            Some(d) => d[k] * prod,
                            None => prod,
                        };
                    }
                }
                h[i * m + j] = acc;
            }
        }
        if let Some(s) = shift {
            for i in 0..m {
                h[i * m + i] += s[i];
            }
        }
        h
    }

    fn csr_to_dense(c: &Csr) -> Vec<f64> {
        let mut out = vec![0.0_f64; c.nrows() * c.ncols()];
        for r in 0..c.nrows() {
            let (cols, vals) = c.row(r);
            for (&col, &v) in cols.iter().zip(vals.iter()) {
                out[r * c.ncols() + col] = v;
            }
        }
        out
    }

    #[test]
    fn supernodal_aat_contact_jacobian_fuses_6dof_supernodes_and_is_bitwise_symmetric() {
        // Mimic a robotics contact Jacobian J (20 rows × 18 DOFs):
        // - Contact 0 (rows 0..6, Roll6): touches body A DOFs 0..6 and body B DOFs 6..12 -> 1 supernode of width 6!
        // - Contact 1 (rows 6..9, Slide3): touches body B DOFs 6..12 -> 1 supernode of width 3!
        // - Contact 2 (rows 9..19, 10 identical rows > MAX_SUPER=8): splits into 8 + 2!
        // - Row 19: empty row (tests `include_diag_slots = true` with synthetic diagonal shift).
        let mut coo = Coo::new(20, 18);
        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut next_val = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let frac = ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            2.0 * frac - 1.0
        };

        for r in 0..6 {
            for c in 0..12 {
                coo.push(r, c, next_val());
            }
        }
        for r in 6..9 {
            for c in 6..12 {
                coo.push(r, c, next_val());
            }
        }
        for r in 9..19 {
            for c in [2usize, 7, 13, 14, 15, 16, 17] {
                coo.push(r, c, next_val());
            }
        }
        let j_csr = coo.assemble();

        let pat = SupernodalAtaPattern::analyze_aat(&j_csr, true);
        let widths: Vec<usize> = pat.supernodes().iter().map(|s| s.width).collect();
        assert_eq!(widths, vec![6, 3, 8, 2, 1]);

        let diag: Vec<f64> = (0..18).map(|k| 0.5 + 0.1 * (k as f64)).collect();
        let shift: Vec<f64> = (0..20).map(|r| 1e-3 * ((r + 1) as f64)).collect();

        let mut ws = SupernodalAtaWorkspace::for_pattern(&pat);
        let caps_before = ws.capacities();

        let j_vals = collect_csr_vals(&j_csr);
        let mut out_vals = vec![0.0_f64; pat.out_nnz()];
        pat.numeric_into(&j_vals, Some(&diag), Some(&shift), &mut ws, &mut out_vals)
            .expect("numeric Aat");
        // Zero workspace reallocations on warm numeric solve.
        assert_eq!(ws.capacities(), caps_before);

        let h_csr = pat.into_csr_with_values(out_vals).expect("wrap csr");
        let h_dense = csr_to_dense(&h_csr);
        let ref_dense = dense_aat(&j_csr, Some(&diag), Some(&shift));

        // Bitwise equality against exact reference AND bitwise symmetry H[i,j] == H[j,i].
        for i in 0..20 {
            for j in 0..20 {
                assert_eq!(
                    h_dense[i * 20 + j].to_bits(),
                    ref_dense[i * 20 + j].to_bits(),
                    "mismatch at ({i},{j}): got {} vs {}",
                    h_dense[i * 20 + j],
                    ref_dense[i * 20 + j]
                );
                assert_eq!(
                    h_dense[i * 20 + j].to_bits(),
                    h_dense[j * 20 + i].to_bits(),
                    "symmetry broken at ({i},{j})"
                );
            }
        }
        // Empty row 19 still got its synthetic diagonal shift R[19].
        assert_eq!(h_dense[19 * 20 + 19].to_bits(), shift[19].to_bits());
    }

    #[test]
    fn supernodal_ata_matches_dense_and_refuses_invalid_inputs() {
        // Construct A (10 × 12) where columns 0..6 share rows {0,1,4,7},
        // columns 6..9 share rows {2,4,8}, column 9 is empty, columns 10..12 share {1,5,9}.
        let mut coo = Coo::new(10, 12);
        let mut v = 0.25_f64;
        for c in 0..6 {
            for r in [0usize, 1, 4, 7] {
                coo.push(r, c, v);
                v = -0.91 * v + 0.37;
            }
        }
        for c in 6..9 {
            for r in [2usize, 4, 8] {
                coo.push(r, c, v);
                v = -0.83 * v + 0.19;
            }
        }
        for c in 10..12 {
            for r in [1usize, 5, 9] {
                coo.push(r, c, v);
                v = -0.77 * v + 0.41;
            }
        }
        let a_csr = coo.assemble();

        // Test without synthetic diagonal slots first.
        let pat_no_diag = SupernodalAtaPattern::analyze_ata(&a_csr, false);
        let widths: Vec<usize> = pat_no_diag.supernodes().iter().map(|s| s.width).collect();
        assert_eq!(widths, vec![6, 3, 1, 2]);
        assert!(pat_no_diag.diag_slot(9).is_none());

        let mut ws = SupernodalAtaWorkspace::for_pattern(&pat_no_diag);
        let h_no_d = pat_no_diag
            .evaluate_csr(&a_csr, None, None, &mut ws)
            .expect("ata without D");
        let ref_no_d = dense_ata(&a_csr, None, None);
        let got_no_d = csr_to_dense(&h_no_d);
        for (idx, (&g, &r)) in got_no_d.iter().zip(ref_no_d.iter()).enumerate() {
            assert_eq!(g.to_bits(), r.to_bits(), "ata no-diag mismatch at {idx}");
        }

        // Requesting non-zero shift on empty column 9 without diag slots must fail closed.
        let mut bad_shift = vec![0.0_f64; 12];
        bad_shift[9] = 1.0;
        let err = pat_no_diag
            .evaluate_csr(&a_csr, None, Some(&bad_shift), &mut ws)
            .expect_err("must refuse missing diag slot");
        assert_eq!(err, SupernodalAtaError::MissingDiagonalSlot { row: 9 });

        // With `include_diag_slots = true` and weighted D + shift, matches dense bitwise!
        let pat_diag = SupernodalAtaPattern::analyze_ata(&a_csr, true);
        let diag: Vec<f64> = (0..10).map(|i| 1.0 + 0.25 * (i as f64)).collect();
        let shift: Vec<f64> = (0..12).map(|i| 0.05 * ((i + 1) as f64)).collect();
        let h_weighted = pat_diag
            .evaluate_csr(&a_csr, Some(&diag), Some(&shift), &mut ws)
            .expect("ata with D and shift");
        let got_w = csr_to_dense(&h_weighted);
        let ref_w = dense_ata(&a_csr, Some(&diag), Some(&shift));
        for (idx, (&g, &r)) in got_w.iter().zip(ref_w.iter()).enumerate() {
            assert_eq!(g.to_bits(), r.to_bits(), "ata weighted mismatch at {idx}");
        }

        // Non-finite inputs fail closed.
        let mut bad_vals = collect_csr_vals(&a_csr);
        bad_vals[0] = f64::NAN;
        let mut out = vec![0.0_f64; pat_diag.out_nnz()];
        assert!(matches!(
            pat_diag.numeric_into(&bad_vals, None, None, &mut ws, &mut out),
            Err(SupernodalAtaError::NonFinite {
                field: "a_vals",
                index: 0
            })
        ));
    }
}
