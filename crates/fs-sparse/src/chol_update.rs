//! Sparse reverse-order rank-1 Cholesky update and downdate (`L^T * L +/- x * x^T`)
//! in a fixed chordal CSR sparsity pattern.
//!
//! Mirrors MuJoCo 4.1.1's sparse primal Hessian factorization layout
//! (`engine_util_solve.c:mju_cholFactorSparse`, `mju_cholSolveSparse`,
//! `mju_cholUpdateSparse` and `engine_solver.c:4682-4692, 5320-5322, 5363-5492`,
//! bead `frankensim-mujoco-robotics-k6d9k.30`):
//! - Lower-triangular factor `L` stored in canonical CSR (`col_idx` strictly
//!   ascending per row, with the diagonal entry `L[r, r]` always stored last in
//!   row `r`), satisfying `A = L^T * L = sum_{r=0}^{n-1} L_{r,:}^T * L_{r,:}`.
//! - Backpass rank-1 update (`+ x * x^T`) via orthogonal Givens rotations and
//!   rank-1 downdate (`- x * x^T`) via Bojanczyk–Brent–van Dooren–de Hoog mixed
//!   hyperbolic rotations, touching only the reverse elimination-tree path.
//! - Cumulative downdate cancellation guard (`MAX_DOWNDATE = 32` for `f64`,
//!   `MAX_DOWNDATE_F32 = 8` for `f32`) forcing clean refactorization on cap or
//!   non-positive pivot.
//! - Exact reverse-etree `path_cost` and `L_flops = sum rownnz(r)^2` driving both
//!   the quadratic refactorization gate `10 * U_quad > L_flops` and the sparse
//!   cone-folding gate `cost_L + 10 * U_cone > L_flops + 2 * S`.
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`), zero `.mul_add` / FMA, zero
//! `HashMap`/`HashSet`/`RefCell`, using only IEEE-754 correctly rounded `f64::sqrt`.

#![forbid(unsafe_code)]

use core::fmt;

use crate::Csr;

/// Default maximum accumulated rank-1 downdates before forcing clean
/// refactorization in `f64` (MuJoCo `PRIMAL_MAX_DOWNDATE = 32`).
pub const MAX_DOWNDATE: usize = 32;

/// Explicit `f64` alias for [`MAX_DOWNDATE`].
pub const MAX_DOWNDATE_F64: usize = MAX_DOWNDATE;

/// Single-precision downdate cancellation cap matching `fs-la` and MuJoCo `mjUSESINGLE`.
pub const MAX_DOWNDATE_F32: usize = 8;

/// Default minimum admissible diagonal pivot squared (MuJoCo `mjMINVAL`).
pub const DEFAULT_MIN_DIAG: f64 = 1.0e-15;

/// Flop-model multiplier comparing incremental rank-1 updates against full
/// sparse Cholesky refactorization (`10 * U_quad > L_flops`).
pub const FLOP_GATE_MULTIPLIER: u64 = 10;

/// Outer-product multiplier in the sparse cone-folding gate
/// (`cost_L + 10 * U_cone > L_flops + 2 * S`).
pub const CONE_OUTER_MULTIPLIER: u64 = 2;

/// Sign of a symmetric sparse rank-1 modification `A_new = A +/- x * x^T`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SparseUpdateKind {
    /// Positive rank-1 update (`A + x * x^T`).
    Update,
    /// Negative rank-1 downdate (`A - x * x^T`).
    Downdate,
}

/// Reason [`SparseIncrementalCholesky`] performed a full sparse refactorization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SparseRefactorReason {
    /// Cumulative downdates reached `max_downdates` (`32` by default).
    DowndateCap,
    /// A diagonal pivot fell below `min_diag` (or turned non-finite).
    NonPositivePivot,
    /// Batch flop heuristic `10 * U_quad > L_flops` preferred a single refactorization.
    FlopGate {
        /// Sum of reverse-etree path update costs `U_quad`.
        u_quad: u64,
        /// Full sparse reverse-Cholesky flop estimate `sum rownnz(r)^2`.
        l_flops: u64,
    },
}

/// Outcome returned by a managed sparse rank-1 update or batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SparseUpdateOutcome {
    /// Applied incrementally in the fixed sparsity pattern without refactorizing.
    Incremental {
        /// Number of rank-1 modifications applied.
        applied: usize,
        /// Number of downdates applied in this step/batch.
        downdates: usize,
    },
    /// Performed a full reverse Cholesky refactorization on the fixed pattern.
    Refactorized(SparseRefactorReason),
}

/// Typed validation and numerical error for sparse reverse Cholesky updates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparseCholUpdateError {
    /// Input matrix was not square.
    NonSquare {
        /// Row count.
        nrows: usize,
        /// Column count.
        ncols: usize,
    },
    /// CSR `row_ptr` or `col_idx` violated canonical reverse-Cholesky invariants.
    InvalidPattern {
        /// Short machine-stable reason string.
        reason: &'static str,
    },
    /// A supplied lower-triangle value buffer did not match `pattern.nnz()`.
    InvalidValueLength {
        /// Expected `nnz`.
        expected: usize,
        /// Actual slice length.
        actual: usize,
    },
    /// A dense vector or scratch buffer had the wrong length.
    InvalidVectorLength {
        /// Expected minimum/exact length `n`.
        expected: usize,
        /// Actual slice length.
        actual: usize,
    },
    /// Sparse vector indices were unsorted, duplicated, out of bounds, or
    /// disagreed with `x_val.len()`.
    InvalidSparseVector {
        /// Short machine-stable reason string.
        reason: &'static str,
    },
    /// Operation required a lower-triangle entry `(row, col)` absent from the
    /// fixed sparsity pattern.
    PatternFillIn {
        /// Zero-based row (`row >= col`).
        row: usize,
        /// Zero-based column (`col <= row`).
        col: usize,
    },
    /// `min_diag` must be finite and strictly positive.
    InvalidMinDiag,
    /// `max_downdates` must be at least 1.
    InvalidMaxDowndates,
    /// Input contained NaN or infinity.
    NonFiniteInput,
    /// Diagonal pivot fell below `min_diag` (or turned non-finite) at `index`.
    NotSpd {
        /// Zero-based diagonal index.
        index: usize,
    },
}

impl fmt::Display for SparseCholUpdateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonSquare { nrows, ncols } => {
                write!(f, "expected square matrix, got {nrows}x{ncols}")
            }
            Self::InvalidPattern { reason } => {
                write!(f, "invalid reverse Cholesky sparsity pattern: {reason}")
            }
            Self::InvalidValueLength { expected, actual } => {
                write!(
                    f,
                    "sparse factor value length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::InvalidVectorLength { expected, actual } => {
                write!(
                    f,
                    "vector length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::InvalidSparseVector { reason } => {
                write!(f, "invalid sparse update vector: {reason}")
            }
            Self::PatternFillIn { row, col } => {
                write!(
                    f,
                    "entry ({row}, {col}) requires fill-in outside fixed sparsity pattern"
                )
            }
            Self::InvalidMinDiag => f.write_str("min_diag must be finite and strictly positive"),
            Self::InvalidMaxDowndates => f.write_str("max_downdates must be at least 1"),
            Self::NonFiniteInput => f.write_str("non-finite floating-point entry in input"),
            Self::NotSpd { index } => {
                write!(
                    f,
                    "sparse matrix is not positive definite at diagonal index {index}"
                )
            }
        }
    }
}

impl core::error::Error for SparseCholUpdateError {}

// ---------------------------------------------------------------------------
// Flop-model gates (MuJoCo engine_solver.c:5321, 5405)
// ---------------------------------------------------------------------------

/// Sparse quadratic refactorization gate: returns `true` when `10 * u_quad > l_flops`.
#[must_use]
pub const fn should_refactor_sparse(u_quad: u64, l_flops: u64) -> bool {
    u_quad.saturating_mul(FLOP_GATE_MULTIPLIER) > l_flops
}

/// Sparse elliptic cone-folding gate (`HessianConeFoldFaster`, `engine_solver.c:5321`):
/// returns `true` when `cost_l + 10 * u_cone > l_flops + 2 * s_outer`.
#[must_use]
pub const fn should_fold_cones_sparse(
    cost_l: u64,
    u_cone: u64,
    l_flops: u64,
    s_outer: u64,
) -> bool {
    let update_cost = cost_l.saturating_add(u_cone.saturating_mul(FLOP_GATE_MULTIPLIER));
    let fold_cost = l_flops.saturating_add(s_outer.saturating_mul(CONE_OUTER_MULTIPLIER));
    update_cost > fold_cost
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

#[inline]
fn hypot_f64(a: f64, b: f64) -> f64 {
    let aa = a.abs();
    let bb = b.abs();
    if aa == 0.0 {
        return bb;
    }
    if bb == 0.0 {
        return aa;
    }
    if aa >= bb {
        let t = bb / aa;
        aa * (1.0 + t * t).sqrt()
    } else {
        let t = aa / bb;
        bb * (1.0 + t * t).sqrt()
    }
}

fn insert_sorted_unique(vec: &mut Vec<usize>, val: usize) {
    if let Err(pos) = vec.binary_search(&val) {
        vec.insert(pos, val);
    }
}

fn merge_sorted_unique_prefix(dst: &mut Vec<usize>, src: &[usize]) {
    if src.is_empty() {
        return;
    }
    let mut merged = Vec::with_capacity(dst.len() + src.len());
    let (mut i, mut j) = (0_usize, 0_usize);
    while i < dst.len() && j < src.len() {
        let a = dst[i];
        let b = src[j];
        if a < b {
            merged.push(a);
            i += 1;
        } else if b < a {
            merged.push(b);
            j += 1;
        } else {
            merged.push(a);
            i += 1;
            j += 1;
        }
    }
    merged.extend_from_slice(&dst[i..]);
    merged.extend_from_slice(&src[j..]);
    *dst = merged;
}

fn build_pattern_from_rows(rows: Vec<Vec<usize>>) -> ReverseCholeskyPattern {
    let n = rows.len();
    let total_nnz: usize = rows.iter().map(Vec::len).sum();
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::with_capacity(total_nnz);
    row_ptr.push(0);
    for row in rows {
        col_idx.extend_from_slice(&row);
        row_ptr.push(col_idx.len());
    }
    let (parent, path_cost, l_flops) = compute_etree_and_costs(n, &row_ptr, &col_idx);
    ReverseCholeskyPattern {
        n,
        row_ptr,
        col_idx,
        parent,
        path_cost,
        l_flops,
    }
}

fn compute_etree_and_costs(
    n: usize,
    row_ptr: &[usize],
    col_idx: &[usize],
) -> (Vec<Option<usize>>, Vec<u64>, u64) {
    let mut parent = vec![None; n];
    let mut path_cost = vec![0_u64; n];
    let mut l_flops = 0_u64;
    for r in 0..n {
        let start = row_ptr[r];
        let end = row_ptr[r + 1];
        let nnz = end - start;
        let nnz_u64 = nnz as u64;
        let p = (nnz >= 2).then(|| col_idx[end - 2]);
        parent[r] = p;
        path_cost[r] = nnz_u64.saturating_add(p.map_or(0, |par| path_cost[par]));
        l_flops = l_flops.saturating_add(nnz_u64.saturating_mul(nnz_u64));
    }
    (parent, path_cost, l_flops)
}

fn close_reverse_chordal(rows: &mut [Vec<usize>]) {
    let n = rows.len();
    for r in (0..n).rev() {
        let len = rows[r].len();
        if len >= 2 {
            // Reverse elimination-tree parent is the largest off-diagonal column c < r.
            // Merging L[r, 0..len-2] into row[parent] propagates all lower fill-in by induction.
            let p = rows[r][len - 2];
            if len >= 3 {
                let prefix = rows[r][..(len - 2)].to_vec();
                merge_sorted_unique_prefix(&mut rows[p], &prefix);
            }
        }
    }
}

fn validate_sparse_vec(
    n: usize,
    x_ind: &[usize],
    x_val: &[f64],
) -> Result<(), SparseCholUpdateError> {
    if x_ind.len() != x_val.len() {
        return Err(SparseCholUpdateError::InvalidSparseVector {
            reason: "x_ind and x_val length mismatch",
        });
    }
    for (pos, &idx) in x_ind.iter().enumerate() {
        if idx >= n {
            return Err(SparseCholUpdateError::InvalidSparseVector {
                reason: "index out of bounds",
            });
        }
        if pos > 0 && idx <= x_ind[pos - 1] {
            return Err(SparseCholUpdateError::InvalidSparseVector {
                reason: "indices must be strictly ascending without duplicates",
            });
        }
    }
    if x_val.iter().any(|v| !v.is_finite()) {
        return Err(SparseCholUpdateError::NonFiniteInput);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// ReverseCholeskyPattern
// ---------------------------------------------------------------------------

/// Fixed chordal lower-triangular CSR sparsity pattern for reverse Cholesky
/// `A = L^T * L` and incremental rank-1 updates/downdates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReverseCholeskyPattern {
    n: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    parent: Vec<Option<usize>>,
    path_cost: Vec<u64>,
    l_flops: u64,
}

impl ReverseCholeskyPattern {
    /// Compute the exact filled chordal reverse-Cholesky pattern of the
    /// symmetrized sparsity structure of a square [`Csr`] matrix.
    pub fn symbolic_from_csr(a: &Csr) -> Result<Self, SparseCholUpdateError> {
        if a.nrows() != a.ncols() {
            return Err(SparseCholUpdateError::NonSquare {
                nrows: a.nrows(),
                ncols: a.ncols(),
            });
        }
        Self::symbolic_from_cliques(a.nrows(), Some(a), &[])
    }

    /// Compute the exact filled chordal reverse-Cholesky pattern covering an
    /// optional base square [`Csr`] matrix (`M + S`) plus the symmetric outer
    /// products of every constraint support clique (`J_i^T * J_i`).
    pub fn symbolic_from_cliques(
        n: usize,
        base: Option<&Csr>,
        cliques: &[&[usize]],
    ) -> Result<Self, SparseCholUpdateError> {
        let mut rows: Vec<Vec<usize>> = (0..n).map(|r| vec![r]).collect();
        if let Some(mat) = base {
            if mat.nrows() != n || mat.ncols() != n {
                return Err(SparseCholUpdateError::NonSquare {
                    nrows: mat.nrows(),
                    ncols: mat.ncols(),
                });
            }
            for r in 0..n {
                let (cols, _) = mat.row(r);
                for &c in cols {
                    let (hi, lo) = if r >= c { (r, c) } else { (c, r) };
                    insert_sorted_unique(&mut rows[hi], lo);
                }
            }
        }
        for clique in cliques {
            for &idx in *clique {
                if idx >= n {
                    return Err(SparseCholUpdateError::InvalidSparseVector {
                        reason: "clique index out of bounds",
                    });
                }
            }
            for (i, &a) in clique.iter().enumerate() {
                for &b in &clique[..i] {
                    if a != b {
                        let (hi, lo) = if a > b { (a, b) } else { (b, a) };
                        insert_sorted_unique(&mut rows[hi], lo);
                    }
                }
            }
        }
        close_reverse_chordal(&mut rows);
        Ok(build_pattern_from_rows(rows))
    }

    /// Construct from explicit lower-triangular CSR parts, validating canonical
    /// ordering, trailing diagonals, and reverse chordality.
    pub fn from_parts(
        n: usize,
        row_ptr: Vec<usize>,
        col_idx: Vec<usize>,
    ) -> Result<Self, SparseCholUpdateError> {
        if row_ptr.len() != n + 1 {
            return Err(SparseCholUpdateError::InvalidPattern {
                reason: "row_ptr length must equal n + 1",
            });
        }
        if row_ptr[0] != 0 || row_ptr[n] != col_idx.len() {
            return Err(SparseCholUpdateError::InvalidPattern {
                reason: "row_ptr endpoints mismatch col_idx length",
            });
        }
        for r in 0..n {
            let st = row_ptr[r];
            let en = row_ptr[r + 1];
            if st >= en {
                return Err(SparseCholUpdateError::InvalidPattern {
                    reason: "every row must contain its diagonal entry",
                });
            }
            let slice = &col_idx[st..en];
            for w in slice.windows(2) {
                if w[0] >= w[1] {
                    return Err(SparseCholUpdateError::InvalidPattern {
                        reason: "row columns must be strictly ascending",
                    });
                }
            }
            if slice[slice.len() - 1] != r {
                return Err(SparseCholUpdateError::InvalidPattern {
                    reason: "last entry of each row must equal the row index (diagonal)",
                });
            }
        }
        // Verify reverse chordality: for every row r with off-diagonal columns and parent p,
        // every column c < p in row r must also appear in row p.
        for r in 0..n {
            let st = row_ptr[r];
            let en = row_ptr[r + 1];
            if en - st >= 3 {
                let p = col_idx[en - 2];
                let p_cols = &col_idx[row_ptr[p]..row_ptr[p + 1]];
                let mut pos = 0_usize;
                for &c in &col_idx[st..(en - 2)] {
                    while pos < p_cols.len() && p_cols[pos] < c {
                        pos += 1;
                    }
                    if pos >= p_cols.len() || p_cols[pos] != c {
                        return Err(SparseCholUpdateError::InvalidPattern {
                            reason: "pattern is not chordal under reverse elimination",
                        });
                    }
                }
            }
        }
        let (parent, path_cost, l_flops) = compute_etree_and_costs(n, &row_ptr, &col_idx);
        Ok(Self {
            n,
            row_ptr,
            col_idx,
            parent,
            path_cost,
            l_flops,
        })
    }

    /// Matrix dimension `n`.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.n
    }

    /// Total number of stored lower-triangular entries (including all `n` diagonals).
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.col_idx.len()
    }

    /// CSR row pointer array of length `n + 1`.
    #[must_use]
    pub fn row_ptr(&self) -> &[usize] {
        &self.row_ptr
    }

    /// CSR column index array of length `nnz`.
    #[must_use]
    pub fn col_idx(&self) -> &[usize] {
        &self.col_idx
    }

    /// Reverse elimination-tree parent per row (`largest c < r` in `L[r, :]`).
    #[must_use]
    pub fn parent(&self) -> &[Option<usize>] {
        &self.parent
    }

    /// Reverse elimination-tree path cost `path_cost[r]` per row.
    #[must_use]
    pub fn path_cost(&self) -> &[u64] {
        &self.path_cost
    }

    /// Full reverse Cholesky flop estimate `sum_{r=0}^{n-1} rownnz(r)^2`.
    #[must_use]
    pub const fn l_flops(&self) -> u64 {
        self.l_flops
    }

    /// Column indices stored in lower-triangular row `r` (ends at `r`).
    #[must_use]
    pub fn row_cols(&self, r: usize) -> &[usize] {
        &self.col_idx[self.row_ptr[r]..self.row_ptr[r + 1]]
    }

    /// Estimated flop cost of a rank-1 update with strictly ascending indices `x_ind`
    /// (`path_cost[last]`, matching MuJoCo `engine_solver.c:5121`).
    #[must_use]
    pub fn row_update_cost(&self, x_ind: &[usize]) -> u64 {
        x_ind
            .last()
            .and_then(|&last| self.path_cost.get(last).copied())
            .unwrap_or(0)
    }

    /// Verify that `x_ind` forms a clique inside this chordal pattern so that
    /// `L^T * L +/- x * x^T` produces zero fill-in outside the fixed pattern.
    pub fn supports_clique(&self, x_ind: &[usize]) -> Result<(), SparseCholUpdateError> {
        for (b_pos, &row) in x_ind.iter().enumerate() {
            if row >= self.n {
                return Err(SparseCholUpdateError::InvalidSparseVector {
                    reason: "index out of bounds",
                });
            }
            if b_pos > 0 && row <= x_ind[b_pos - 1] {
                return Err(SparseCholUpdateError::InvalidSparseVector {
                    reason: "indices must be strictly ascending without duplicates",
                });
            }
            let r_cols = self.row_cols(row);
            let mut pos = 0_usize;
            for &col in &x_ind[..b_pos] {
                while pos < r_cols.len() && r_cols[pos] < col {
                    pos += 1;
                }
                if pos >= r_cols.len() || r_cols[pos] != col {
                    return Err(SparseCholUpdateError::PatternFillIn { row, col });
                }
            }
        }
        Ok(())
    }

    /// Zero `out` and scatter the lower triangle (`col <= row`) of `a` into `out`.
    pub fn scatter_lower_csr(&self, a: &Csr, out: &mut [f64]) -> Result<(), SparseCholUpdateError> {
        if a.nrows() != self.n || a.ncols() != self.n {
            return Err(SparseCholUpdateError::NonSquare {
                nrows: a.nrows(),
                ncols: a.ncols(),
            });
        }
        if out.len() != self.nnz() {
            return Err(SparseCholUpdateError::InvalidValueLength {
                expected: self.nnz(),
                actual: out.len(),
            });
        }
        out.fill(0.0);
        for r in 0..self.n {
            let (cols, vals) = a.row(r);
            let dst_start = self.row_ptr[r];
            let dst_cols = &self.col_idx[dst_start..self.row_ptr[r + 1]];
            let mut pos = 0_usize;
            for (&c, &v) in cols.iter().zip(vals.iter()) {
                if c > r {
                    continue;
                }
                if !v.is_finite() {
                    return Err(SparseCholUpdateError::NonFiniteInput);
                }
                while pos < dst_cols.len() && dst_cols[pos] < c {
                    pos += 1;
                }
                if pos >= dst_cols.len() || dst_cols[pos] != c {
                    return Err(SparseCholUpdateError::PatternFillIn { row: r, col: c });
                }
                out[dst_start + pos] += v;
            }
        }
        Ok(())
    }

    /// Accumulate `scale * x * x^T` (lower triangle) into `h_vals` on this fixed pattern.
    pub fn add_outer_lower(
        &self,
        h_vals: &mut [f64],
        x_ind: &[usize],
        x_val: &[f64],
        scale: f64,
    ) -> Result<(), SparseCholUpdateError> {
        if h_vals.len() != self.nnz() {
            return Err(SparseCholUpdateError::InvalidValueLength {
                expected: self.nnz(),
                actual: h_vals.len(),
            });
        }
        if !scale.is_finite() {
            return Err(SparseCholUpdateError::NonFiniteInput);
        }
        validate_sparse_vec(self.n, x_ind, x_val)?;
        self.supports_clique(x_ind)?;
        for (a_pos, (&row, &xa)) in x_ind.iter().zip(x_val.iter()).enumerate() {
            if xa == 0.0 {
                continue;
            }
            let s = scale * xa;
            let st = self.row_ptr[row];
            let r_cols = &self.col_idx[st..self.row_ptr[row + 1]];
            let mut pos = 0_usize;
            for (&col, &xb) in x_ind[..=a_pos].iter().zip(x_val[..=a_pos].iter()) {
                while r_cols[pos] < col {
                    pos += 1;
                }
                h_vals[st + pos] += s * xb;
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Low-level sparse reverse Cholesky kernels
// ---------------------------------------------------------------------------

fn factor_reverse_inner(
    pattern: &ReverseCholeskyPattern,
    h_vals: &[f64],
    min_diag: f64,
    l_out: &mut [f64],
) -> (usize, Option<usize>) {
    let n = pattern.n;
    l_out.copy_from_slice(h_vals);
    let mut rank = n;
    let mut first_bad = None;
    let min_pivot = min_diag.sqrt();
    for r in (0..n).rev() {
        let st = pattern.row_ptr[r];
        let en = pattern.row_ptr[r + 1];
        let off = en - st - 1;
        let diag = l_out[en - 1];
        if !(diag >= min_diag && diag.is_finite()) {
            rank -= 1;
            if first_bad.is_none() {
                first_bad = Some(r);
            }
            l_out[en - 1] = min_pivot;
            l_out[st..(st + off)].fill(0.0);
            continue;
        }
        let piv = diag.sqrt();
        l_out[en - 1] = piv;
        let inv = 1.0 / piv;
        for slot in &mut l_out[st..(st + off)] {
            *slot *= inv;
        }
        for i in 0..off {
            let lrc = l_out[st + i];
            if lrc == 0.0 {
                continue;
            }
            let c = pattern.col_idx[st + i];
            let cst = pattern.row_ptr[c];
            let mut pos = cst;
            for k in 0..=i {
                let target = pattern.col_idx[st + k];
                while pattern.col_idx[pos] < target {
                    pos += 1;
                }
                let lrk = l_out[st + k];
                l_out[pos] -= lrc * lrk;
            }
        }
    }
    (rank, first_bad)
}

/// Factor a symmetric lower-triangular matrix on `pattern` into reverse-order
/// Cholesky `A = L^T * L`. Returns the numerical rank (`== n` when strictly SPD).
pub fn chol_factor_sparse_reverse(
    pattern: &ReverseCholeskyPattern,
    h_vals: &[f64],
    min_diag: f64,
    l_out: &mut [f64],
) -> Result<usize, SparseCholUpdateError> {
    if h_vals.len() != pattern.nnz() {
        return Err(SparseCholUpdateError::InvalidValueLength {
            expected: pattern.nnz(),
            actual: h_vals.len(),
        });
    }
    if l_out.len() != pattern.nnz() {
        return Err(SparseCholUpdateError::InvalidValueLength {
            expected: pattern.nnz(),
            actual: l_out.len(),
        });
    }
    if !(min_diag.is_finite() && min_diag > 0.0) {
        return Err(SparseCholUpdateError::InvalidMinDiag);
    }
    if h_vals.iter().any(|v| !v.is_finite()) {
        return Err(SparseCholUpdateError::NonFiniteInput);
    }
    let (rank, _) = factor_reverse_inner(pattern, h_vals, min_diag, l_out);
    Ok(rank)
}

/// Solve `L^T * L * x = rhs` in place using the reverse-order lower-triangular
/// CSR factor `l_vals` (back substitution on `L^T`, then forward substitution on `L`).
pub fn chol_solve_sparse_reverse(
    pattern: &ReverseCholeskyPattern,
    l_vals: &[f64],
    rhs: &mut [f64],
) -> Result<(), SparseCholUpdateError> {
    if l_vals.len() != pattern.nnz() {
        return Err(SparseCholUpdateError::InvalidValueLength {
            expected: pattern.nnz(),
            actual: l_vals.len(),
        });
    }
    if rhs.len() != pattern.n {
        return Err(SparseCholUpdateError::InvalidVectorLength {
            expected: pattern.n,
            actual: rhs.len(),
        });
    }
    for i in 0..pattern.n {
        let diag = l_vals[pattern.row_ptr[i + 1] - 1];
        if !(diag.is_finite() && diag > 0.0) {
            return Err(SparseCholUpdateError::NotSpd { index: i });
        }
    }
    // Step 1: back substitution rhs <- L^{-T} rhs.
    for i in (0..pattern.n).rev() {
        let val = rhs[i];
        if val != 0.0 {
            let st = pattern.row_ptr[i];
            let en = pattern.row_ptr[i + 1];
            let tmp = val / l_vals[en - 1];
            rhs[i] = tmp;
            for k in st..(en - 1) {
                rhs[pattern.col_idx[k]] -= l_vals[k] * tmp;
            }
        }
    }
    // Step 2: forward substitution rhs <- L^{-1} rhs.
    for i in 0..pattern.n {
        let st = pattern.row_ptr[i];
        let en = pattern.row_ptr[i + 1];
        let mut s = rhs[i];
        for k in st..(en - 1) {
            s -= l_vals[k] * rhs[pattern.col_idx[k]];
        }
        rhs[i] = s / l_vals[en - 1];
    }
    Ok(())
}

/// Apply an in-place sparse reverse-order Cholesky rank-1 update or downdate
/// `L^T * L +/- x * x^T` without changing `pattern`.
///
/// Requires `x_ind` to be strictly ascending and to form a clique in `pattern`
/// (verified upfront; returns [`SparseCholUpdateError::PatternFillIn`] on
/// unsupported entries). Only `scratch[min_row..=max_row]` is touched.
/// Returns the numerical rank (`== n` when every visited pivot stayed `>= min_diag`).
pub fn chol_update_sparse_reverse(
    pattern: &ReverseCholeskyPattern,
    l_vals: &mut [f64],
    x_ind: &[usize],
    x_val: &[f64],
    kind: SparseUpdateKind,
    min_diag: f64,
    scratch: &mut [f64],
) -> Result<usize, SparseCholUpdateError> {
    if l_vals.len() != pattern.nnz() {
        return Err(SparseCholUpdateError::InvalidValueLength {
            expected: pattern.nnz(),
            actual: l_vals.len(),
        });
    }
    if scratch.len() < pattern.n {
        return Err(SparseCholUpdateError::InvalidVectorLength {
            expected: pattern.n,
            actual: scratch.len(),
        });
    }
    if !(min_diag.is_finite() && min_diag > 0.0) {
        return Err(SparseCholUpdateError::InvalidMinDiag);
    }
    validate_sparse_vec(pattern.n, x_ind, x_val)?;
    if x_ind.is_empty() {
        return Ok(pattern.n);
    }
    pattern.supports_clique(x_ind)?;
    chol_update_sparse_reverse_unchecked(pattern, l_vals, x_ind, x_val, kind, min_diag, scratch)
}

fn chol_update_sparse_reverse_unchecked(
    pattern: &ReverseCholeskyPattern,
    l_vals: &mut [f64],
    x_ind: &[usize],
    x_val: &[f64],
    kind: SparseUpdateKind,
    min_diag: f64,
    scratch: &mut [f64],
) -> Result<usize, SparseCholUpdateError> {
    let start = x_ind[x_ind.len() - 1];
    let mut min_row = x_ind[0];
    scratch[min_row..=start].fill(0.0);
    for (&idx, &val) in x_ind.iter().zip(x_val.iter()) {
        scratch[idx] = val;
    }

    let min_pivot = min_diag.sqrt();
    let mut rank = pattern.n;
    let mut row = start;
    loop {
        let x_row = scratch[row];
        scratch[row] = 0.0;
        if x_row != 0.0 {
            let st = pattern.row_ptr[row];
            let en = pattern.row_ptr[row + 1];
            let off = en - st - 1;
            let diag = l_vals[en - 1];
            if !(diag.is_finite() && diag > 0.0) {
                return Err(SparseCholUpdateError::NotSpd { index: row });
            }
            if off > 0 {
                let col0 = pattern.col_idx[st];
                if col0 < min_row {
                    scratch[col0..min_row].fill(0.0);
                    min_row = col0;
                }
            }
            let deficient = apply_reverse_row_rotation(
                &pattern.col_idx[st..(st + off)],
                &mut l_vals[st..en],
                scratch,
                x_row,
                kind,
                min_diag,
                min_pivot,
            );
            if deficient {
                rank -= 1;
            }
        }
        if row == min_row {
            break;
        }
        row -= 1;
    }
    Ok(rank)
}

fn apply_reverse_row_rotation(
    off_cols: &[usize],
    row_vals: &mut [f64],
    scratch: &mut [f64],
    x_row: f64,
    kind: SparseUpdateKind,
    min_diag: f64,
    min_pivot: f64,
) -> bool {
    let off = off_cols.len();
    let diag = row_vals[off];
    let mut deficient = false;
    match kind {
        SparseUpdateKind::Update => {
            let r_raw = hypot_f64(diag, x_row);
            let r = if r_raw.is_finite() && r_raw >= min_pivot {
                r_raw
            } else {
                deficient = true;
                min_pivot
            };
            row_vals[off] = r;
            if off == 0 {
                return deficient;
            }
            let c = diag / r;
            let s = x_row / r;
            let col0 = off_cols[0];
            if off == off_cols[off - 1] - col0 + 1 {
                let d_slice = &mut scratch[col0..(col0 + off)];
                for (mv_slot, dj_slot) in row_vals[..off].iter_mut().zip(d_slice.iter_mut()) {
                    let mv = *mv_slot;
                    let dj = *dj_slot;
                    *mv_slot = c * mv + s * dj;
                    *dj_slot = -s * mv + c * dj;
                }
            } else {
                for (&j, mv_slot) in off_cols.iter().zip(row_vals[..off].iter_mut()) {
                    let mv = *mv_slot;
                    let dj = scratch[j];
                    *mv_slot = c * mv + s * dj;
                    scratch[j] = -s * mv + c * dj;
                }
            }
        }
        SparseUpdateKind::Downdate => {
            let ax = x_row.abs();
            let tmp_raw = (diag - ax) * (diag + ax);
            let tmp = if tmp_raw.is_finite() && tmp_raw >= min_diag {
                tmp_raw
            } else {
                deficient = true;
                min_diag
            };
            let r = tmp.sqrt();
            row_vals[off] = r;
            if off == 0 {
                return deficient;
            }
            let c0 = r / diag;
            let s0 = x_row / diag;
            let inv_c0 = 1.0 / c0;
            let col0 = off_cols[0];
            if off == off_cols[off - 1] - col0 + 1 {
                let d_slice = &mut scratch[col0..(col0 + off)];
                for (mv_slot, dj_slot) in row_vals[..off].iter_mut().zip(d_slice.iter_mut()) {
                    let mv = *mv_slot;
                    let dj = *dj_slot;
                    let m = (mv - s0 * dj) * inv_c0;
                    *mv_slot = m;
                    *dj_slot = c0 * dj - s0 * m;
                }
            } else {
                for (&j, mv_slot) in off_cols.iter().zip(row_vals[..off].iter_mut()) {
                    let mv = *mv_slot;
                    let dj = scratch[j];
                    let m = (mv - s0 * dj) * inv_c0;
                    *mv_slot = m;
                    scratch[j] = c0 * dj - s0 * m;
                }
            }
        }
    }
    deficient
}

/// Reconstruct the full symmetric dense matrix `A = L^T * L` (`n x n` row-major).
pub fn reconstruct_ltl_dense(
    pattern: &ReverseCholeskyPattern,
    l_vals: &[f64],
) -> Result<Vec<f64>, SparseCholUpdateError> {
    if l_vals.len() != pattern.nnz() {
        return Err(SparseCholUpdateError::InvalidValueLength {
            expected: pattern.nnz(),
            actual: l_vals.len(),
        });
    }
    let n = pattern.n;
    let mut out = vec![0.0_f64; n * n];
    for r in 0..n {
        let st = pattern.row_ptr[r];
        let en = pattern.row_ptr[r + 1];
        for a in st..en {
            let ca = pattern.col_idx[a];
            let va = l_vals[a];
            for b in st..en {
                let cb = pattern.col_idx[b];
                out[ca * n + cb] += va * l_vals[b];
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Managed SparseIncrementalCholesky tracker
// ---------------------------------------------------------------------------

/// One sparse rank-1 modification descriptor `(indices, values, kind)`.
pub type SparseRank1Op<'a> = (&'a [usize], &'a [f64], SparseUpdateKind);

/// Stateful sparse reverse-order Cholesky factorization tracker (`A = L^T * L`)
/// over a fixed chordal CSR pattern, enforcing the `MAX_DOWNDATE = 32`
/// cancellation guard and `10 * U_quad > L_flops` batch refactorization gate.
#[derive(Clone, Debug)]
pub struct SparseIncrementalCholesky {
    pattern: ReverseCholeskyPattern,
    h_vals: Vec<f64>,
    l_vals: Vec<f64>,
    scratch: Vec<f64>,
    downdate_count: usize,
    max_downdates: usize,
    min_diag: f64,
    h_dirty: bool,
    refactor_count: usize,
    update_count: usize,
}

impl SparseIncrementalCholesky {
    /// Symbolically and numerically factor a square SPD [`Csr`] matrix with
    /// default `MAX_DOWNDATE = 32` and `DEFAULT_MIN_DIAG = 1e-15`.
    pub fn from_csr(a: &Csr) -> Result<Self, SparseCholUpdateError> {
        let pattern = ReverseCholeskyPattern::symbolic_from_csr(a)?;
        let mut h_vals = vec![0.0_f64; pattern.nnz()];
        pattern.scatter_lower_csr(a, &mut h_vals)?;
        Self::from_pattern_and_lower(pattern, h_vals, MAX_DOWNDATE, DEFAULT_MIN_DIAG)
    }

    /// Factor explicit lower-triangular values `h_vals` on a precomputed
    /// chordal [`ReverseCholeskyPattern`].
    pub fn from_pattern_and_lower(
        pattern: ReverseCholeskyPattern,
        h_vals: Vec<f64>,
        max_downdates: usize,
        min_diag: f64,
    ) -> Result<Self, SparseCholUpdateError> {
        if h_vals.len() != pattern.nnz() {
            return Err(SparseCholUpdateError::InvalidValueLength {
                expected: pattern.nnz(),
                actual: h_vals.len(),
            });
        }
        if max_downdates == 0 {
            return Err(SparseCholUpdateError::InvalidMaxDowndates);
        }
        if !(min_diag.is_finite() && min_diag > 0.0) {
            return Err(SparseCholUpdateError::InvalidMinDiag);
        }
        if h_vals.iter().any(|v| !v.is_finite()) {
            return Err(SparseCholUpdateError::NonFiniteInput);
        }
        let mut l_vals = vec![0.0_f64; pattern.nnz()];
        let (rank, first_bad) = factor_reverse_inner(&pattern, &h_vals, min_diag, &mut l_vals);
        if rank < pattern.n {
            return Err(SparseCholUpdateError::NotSpd {
                index: first_bad.unwrap_or(0),
            });
        }
        let n = pattern.n;
        Ok(Self {
            pattern,
            h_vals,
            l_vals,
            scratch: vec![0.0_f64; n],
            downdate_count: 0,
            max_downdates,
            min_diag,
            h_dirty: false,
            refactor_count: 0,
            update_count: 0,
        })
    }

    /// Matrix dimension `n`.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.pattern.n
    }

    /// Fixed chordal CSR sparsity pattern.
    #[must_use]
    pub const fn pattern(&self) -> &ReverseCholeskyPattern {
        &self.pattern
    }

    /// Current lower-triangular reverse factor values `L` (`A = L^T * L`).
    #[must_use]
    pub fn l_values(&self) -> &[f64] {
        &self.l_vals
    }

    /// Current maintained lower-triangular matrix values `H`.
    #[must_use]
    pub fn h_values(&self) -> &[f64] {
        &self.h_vals
    }

    /// Accumulated downdates since the last clean refactorization.
    #[must_use]
    pub const fn downdate_count(&self) -> usize {
        self.downdate_count
    }

    /// Configured downdate cap (`32` by default).
    #[must_use]
    pub const fn max_downdates(&self) -> usize {
        self.max_downdates
    }

    /// Total refactorizations executed since construction.
    #[must_use]
    pub const fn refactor_count(&self) -> usize {
        self.refactor_count
    }

    /// Total rank-1 update/downdate operations applied since construction.
    #[must_use]
    pub const fn update_count(&self) -> usize {
        self.update_count
    }

    /// Whether `H` has received at least one downdate since its last clean rebuild.
    #[must_use]
    pub const fn is_matrix_dirty(&self) -> bool {
        self.h_dirty
    }

    /// Full sparse reverse-Cholesky flop estimate `sum rownnz(r)^2`.
    #[must_use]
    pub const fn l_flops(&self) -> u64 {
        self.pattern.l_flops
    }

    /// Reset `H` from fresh lower-triangle values and refactorize `L`.
    pub fn reset_from_lower(&mut self, h_vals: &[f64]) -> Result<(), SparseCholUpdateError> {
        if h_vals.len() != self.pattern.nnz() {
            return Err(SparseCholUpdateError::InvalidValueLength {
                expected: self.pattern.nnz(),
                actual: h_vals.len(),
            });
        }
        if h_vals.iter().any(|v| !v.is_finite()) {
            return Err(SparseCholUpdateError::NonFiniteInput);
        }
        let mut candidate_l = vec![0.0_f64; self.l_vals.len()];
        let (rank, first_bad) =
            factor_reverse_inner(&self.pattern, h_vals, self.min_diag, &mut candidate_l);
        if rank < self.pattern.n {
            return Err(SparseCholUpdateError::NotSpd {
                index: first_bad.unwrap_or(0),
            });
        }
        self.h_vals.copy_from_slice(h_vals);
        self.l_vals.copy_from_slice(&candidate_l);
        self.downdate_count = 0;
        self.h_dirty = false;
        self.refactor_count += 1;
        Ok(())
    }

    /// Refactorize `L` in place from the maintained `H` buffer.
    pub fn refactor_from_h(&mut self) -> Result<(), SparseCholUpdateError> {
        let (rank, first_bad) =
            factor_reverse_inner(&self.pattern, &self.h_vals, self.min_diag, &mut self.l_vals);
        if rank < self.pattern.n {
            return Err(SparseCholUpdateError::NotSpd {
                index: first_bad.unwrap_or(0),
            });
        }
        self.downdate_count = 0;
        self.refactor_count += 1;
        Ok(())
    }

    /// Apply one sparse rank-1 update or downdate, automatically refactorizing
    /// from `H` at downdate `max_downdates` (`#32` by default) or on pivot loss.
    pub fn apply_rank1(
        &mut self,
        x_ind: &[usize],
        x_val: &[f64],
        kind: SparseUpdateKind,
    ) -> Result<SparseUpdateOutcome, SparseCholUpdateError> {
        validate_sparse_vec(self.pattern.n, x_ind, x_val)?;
        if x_ind.is_empty() {
            return Ok(SparseUpdateOutcome::Incremental {
                applied: 0,
                downdates: 0,
            });
        }
        self.pattern.supports_clique(x_ind)?;
        let scale = match kind {
            SparseUpdateKind::Update => 1.0,
            SparseUpdateKind::Downdate => -1.0,
        };
        self.pattern
            .add_outer_lower(&mut self.h_vals, x_ind, x_val, scale)?;
        if kind == SparseUpdateKind::Downdate {
            self.h_dirty = true;
            if self.downdate_count + 1 >= self.max_downdates {
                self.update_count += 1;
                self.refactor_from_h()?;
                return Ok(SparseUpdateOutcome::Refactorized(
                    SparseRefactorReason::DowndateCap,
                ));
            }
        }
        let rank = chol_update_sparse_reverse_unchecked(
            &self.pattern,
            &mut self.l_vals,
            x_ind,
            x_val,
            kind,
            self.min_diag,
            &mut self.scratch,
        )?;
        self.update_count += 1;
        if rank < self.pattern.n {
            self.refactor_from_h()?;
            return Ok(SparseUpdateOutcome::Refactorized(
                SparseRefactorReason::NonPositivePivot,
            ));
        }
        let downdates = usize::from(kind == SparseUpdateKind::Downdate);
        self.downdate_count += downdates;
        Ok(SparseUpdateOutcome::Incremental {
            applied: 1,
            downdates,
        })
    }

    /// Apply one sparse rank-1 update or downdate, calling `rebuild_h` to build
    /// a drift-free lower triangle on `DowndateCap` or `NonPositivePivot`.
    pub fn apply_rank1_with_rebuild<F>(
        &mut self,
        x_ind: &[usize],
        x_val: &[f64],
        kind: SparseUpdateKind,
        rebuild_h: F,
    ) -> Result<SparseUpdateOutcome, SparseCholUpdateError>
    where
        F: FnOnce(&ReverseCholeskyPattern, &mut [f64]),
    {
        validate_sparse_vec(self.pattern.n, x_ind, x_val)?;
        if x_ind.is_empty() {
            return Ok(SparseUpdateOutcome::Incremental {
                applied: 0,
                downdates: 0,
            });
        }
        self.pattern.supports_clique(x_ind)?;
        if kind == SparseUpdateKind::Downdate && self.downdate_count + 1 >= self.max_downdates {
            self.update_count += 1;
            self.rebuild_and_factor(rebuild_h)?;
            return Ok(SparseUpdateOutcome::Refactorized(
                SparseRefactorReason::DowndateCap,
            ));
        }
        let scale = match kind {
            SparseUpdateKind::Update => 1.0,
            SparseUpdateKind::Downdate => -1.0,
        };
        self.pattern
            .add_outer_lower(&mut self.h_vals, x_ind, x_val, scale)?;
        if kind == SparseUpdateKind::Downdate {
            self.h_dirty = true;
        }
        let rank = chol_update_sparse_reverse_unchecked(
            &self.pattern,
            &mut self.l_vals,
            x_ind,
            x_val,
            kind,
            self.min_diag,
            &mut self.scratch,
        )?;
        self.update_count += 1;
        if rank < self.pattern.n {
            self.rebuild_and_factor(rebuild_h)?;
            return Ok(SparseUpdateOutcome::Refactorized(
                SparseRefactorReason::NonPositivePivot,
            ));
        }
        let downdates = usize::from(kind == SparseUpdateKind::Downdate);
        self.downdate_count += downdates;
        Ok(SparseUpdateOutcome::Incremental {
            applied: 1,
            downdates,
        })
    }

    /// Apply a batch of sparse rank-1 updates/downdates with both the
    /// `max_downdates` cancellation guard and the `10 * U_quad > L_flops` gate.
    pub fn apply_batch(
        &mut self,
        ops: &[SparseRank1Op<'_>],
    ) -> Result<SparseUpdateOutcome, SparseCholUpdateError> {
        let (u_quad, ndowndate_step) = self.validate_batch(ops)?;
        if ops.is_empty() {
            return Ok(SparseUpdateOutcome::Incremental {
                applied: 0,
                downdates: 0,
            });
        }
        for &(x_ind, x_val, kind) in ops {
            if !x_ind.is_empty() {
                let scale = match kind {
                    SparseUpdateKind::Update => 1.0,
                    SparseUpdateKind::Downdate => -1.0,
                };
                self.pattern
                    .add_outer_lower(&mut self.h_vals, x_ind, x_val, scale)?;
            }
        }
        if ndowndate_step > 0 {
            self.h_dirty = true;
        }
        self.update_count += ops.len();
        if ndowndate_step > 0 && self.downdate_count + ndowndate_step >= self.max_downdates {
            self.refactor_from_h()?;
            return Ok(SparseUpdateOutcome::Refactorized(
                SparseRefactorReason::DowndateCap,
            ));
        }
        if should_refactor_sparse(u_quad, self.pattern.l_flops) {
            let (rank, first_bad) =
                factor_reverse_inner(&self.pattern, &self.h_vals, self.min_diag, &mut self.l_vals);
            if rank < self.pattern.n {
                return Err(SparseCholUpdateError::NotSpd {
                    index: first_bad.unwrap_or(0),
                });
            }
            self.downdate_count += ndowndate_step;
            self.refactor_count += 1;
            return Ok(SparseUpdateOutcome::Refactorized(
                SparseRefactorReason::FlopGate {
                    u_quad,
                    l_flops: self.pattern.l_flops,
                },
            ));
        }
        for &(x_ind, x_val, kind) in ops {
            if x_ind.is_empty() {
                continue;
            }
            let rank = chol_update_sparse_reverse_unchecked(
                &self.pattern,
                &mut self.l_vals,
                x_ind,
                x_val,
                kind,
                self.min_diag,
                &mut self.scratch,
            )?;
            if rank < self.pattern.n {
                self.refactor_from_h()?;
                return Ok(SparseUpdateOutcome::Refactorized(
                    SparseRefactorReason::NonPositivePivot,
                ));
            }
        }
        self.downdate_count += ndowndate_step;
        Ok(SparseUpdateOutcome::Incremental {
            applied: ops.len(),
            downdates: ndowndate_step,
        })
    }

    /// Apply a batch of sparse rank-1 updates/downdates, calling `rebuild_h`
    /// whenever `DowndateCap` triggers or a dirty `H` loses rank.
    pub fn apply_batch_with_rebuild<F>(
        &mut self,
        ops: &[SparseRank1Op<'_>],
        rebuild_h: F,
    ) -> Result<SparseUpdateOutcome, SparseCholUpdateError>
    where
        F: FnOnce(&ReverseCholeskyPattern, &mut [f64]),
    {
        let (u_quad, ndowndate_step) = self.validate_batch(ops)?;
        if ops.is_empty() {
            return Ok(SparseUpdateOutcome::Incremental {
                applied: 0,
                downdates: 0,
            });
        }
        self.update_count += ops.len();
        if ndowndate_step > 0 && self.downdate_count + ndowndate_step >= self.max_downdates {
            self.rebuild_and_factor(rebuild_h)?;
            return Ok(SparseUpdateOutcome::Refactorized(
                SparseRefactorReason::DowndateCap,
            ));
        }
        for &(x_ind, x_val, kind) in ops {
            if !x_ind.is_empty() {
                let scale = match kind {
                    SparseUpdateKind::Update => 1.0,
                    SparseUpdateKind::Downdate => -1.0,
                };
                self.pattern
                    .add_outer_lower(&mut self.h_vals, x_ind, x_val, scale)?;
            }
        }
        if ndowndate_step > 0 {
            self.h_dirty = true;
        }
        if should_refactor_sparse(u_quad, self.pattern.l_flops) {
            let (rank, first_bad) =
                factor_reverse_inner(&self.pattern, &self.h_vals, self.min_diag, &mut self.l_vals);
            if rank < self.pattern.n {
                if self.h_dirty {
                    self.rebuild_and_factor(rebuild_h)?;
                    return Ok(SparseUpdateOutcome::Refactorized(
                        SparseRefactorReason::NonPositivePivot,
                    ));
                }
                return Err(SparseCholUpdateError::NotSpd {
                    index: first_bad.unwrap_or(0),
                });
            }
            self.downdate_count += ndowndate_step;
            self.refactor_count += 1;
            return Ok(SparseUpdateOutcome::Refactorized(
                SparseRefactorReason::FlopGate {
                    u_quad,
                    l_flops: self.pattern.l_flops,
                },
            ));
        }
        for &(x_ind, x_val, kind) in ops {
            if x_ind.is_empty() {
                continue;
            }
            let rank = chol_update_sparse_reverse_unchecked(
                &self.pattern,
                &mut self.l_vals,
                x_ind,
                x_val,
                kind,
                self.min_diag,
                &mut self.scratch,
            )?;
            if rank < self.pattern.n {
                self.rebuild_and_factor(rebuild_h)?;
                return Ok(SparseUpdateOutcome::Refactorized(
                    SparseRefactorReason::NonPositivePivot,
                ));
            }
        }
        self.downdate_count += ndowndate_step;
        Ok(SparseUpdateOutcome::Incremental {
            applied: ops.len(),
            downdates: ndowndate_step,
        })
    }

    /// Solve `A * x = rhs` in place using `A = L^T * L`.
    pub fn solve(&self, rhs: &mut [f64]) -> Result<(), SparseCholUpdateError> {
        chol_solve_sparse_reverse(&self.pattern, &self.l_vals, rhs)
    }

    /// Reconstruct the dense symmetric matrix `L^T * L` (`n x n` row-major).
    #[must_use]
    pub fn reconstruct_dense(&self) -> Vec<f64> {
        reconstruct_ltl_dense(&self.pattern, &self.l_vals)
            .expect("internal pattern/value length invariant")
    }

    /// Expand the sparse lower-triangular factor `L` into an `n x n` row-major vector.
    #[must_use]
    pub fn to_dense_factor(&self) -> Vec<f64> {
        let n = self.pattern.n;
        let mut out = vec![0.0_f64; n * n];
        for r in 0..n {
            for k in self.pattern.row_ptr[r]..self.pattern.row_ptr[r + 1] {
                out[r * n + self.pattern.col_idx[k]] = self.l_vals[k];
            }
        }
        out
    }

    fn validate_batch(
        &self,
        ops: &[SparseRank1Op<'_>],
    ) -> Result<(u64, usize), SparseCholUpdateError> {
        let mut u_quad = 0_u64;
        let mut ndowndate_step = 0_usize;
        for &(x_ind, x_val, kind) in ops {
            validate_sparse_vec(self.pattern.n, x_ind, x_val)?;
            if !x_ind.is_empty() {
                self.pattern.supports_clique(x_ind)?;
                if kind == SparseUpdateKind::Downdate {
                    ndowndate_step += 1;
                }
                u_quad = u_quad.saturating_add(self.pattern.row_update_cost(x_ind));
            }
        }
        Ok((u_quad, ndowndate_step))
    }

    fn rebuild_and_factor<F>(&mut self, rebuild_h: F) -> Result<(), SparseCholUpdateError>
    where
        F: FnOnce(&ReverseCholeskyPattern, &mut [f64]),
    {
        rebuild_h(&self.pattern, &mut self.h_vals);
        if self.h_vals.iter().any(|v| !v.is_finite()) {
            return Err(SparseCholUpdateError::NonFiniteInput);
        }
        let (rank, first_bad) =
            factor_reverse_inner(&self.pattern, &self.h_vals, self.min_diag, &mut self.l_vals);
        if rank < self.pattern.n {
            return Err(SparseCholUpdateError::NotSpd {
                index: first_bad.unwrap_or(0),
            });
        }
        self.downdate_count = 0;
        self.h_dirty = false;
        self.refactor_count += 1;
        Ok(())
    }
}
