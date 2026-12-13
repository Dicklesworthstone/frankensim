//! Hybrid rigid-tree block Cholesky + 3×3 deformable vertex-block Cholesky
//! preconditioner and Preconditioned Conjugate Gradient driver (H2).
//!
//! Inspired by MuJoCo 4.1.1+ hybrid metric preconditioning (`EFF_TREE_BLK_MAX = 36`,
//! `EFF_TREE_BLK_CAP = 16384` in `engine_metric.c`):
//! - Articulated rigid kinematic trees (`n_t <= max_rigid_block_dofs`, default `36`)
//!   carry strong dense off-diagonal CRBA inertia couplings along each chain, so
//!   their diagonal blocks are factored once via exact dense lower-triangular
//!   Cholesky `L_t L_t^T`.
//! - Deformable continuum vertices (`3`-DoF blocks `[x, y, z]`) are factored via
//!   packed `3 × 3` symmetric Cholesky (`6` scalars per vertex) without forming
//!   a dense `N × N` matrix.
//! - Any remaining uncovered scalar DOFs (or oversized rigid trees exceeding
//!   the block cap) use exact positive diagonal reciprocals `1 / A_ii`.
//!
//! The standalone inverse uses the SPD diagonal blocks. For mixed rigid and
//! vertex partitions PCG also sweeps vertex-to-earlier-block couplings in
//! both directions to preserve symmetry and positive definiteness.
//!
//! # Safety & Determinism
//! - `#![forbid(unsafe_code)]`, zero `.mul_add` / FMA, zero `HashMap`/`HashSet`.
//! - Uses `fs_math::det::sqrt` for cross-ISA bit-reproducible Cholesky pivots.

#![forbid(unsafe_code)]

use core::fmt;
use core::ops::Range;

use crate::precond::eisenstat_sgs::RawCsrView;
use fs_math::det;
use fs_sparse::Csr;
use fs_sparse::precond::Precond;

/// Default maximum DOF size of a single dense rigid-tree Cholesky block
/// (matching MuJoCo `EFF_TREE_BLK_MAX = 36`).
pub const DEFAULT_MAX_RIGID_BLOCK_DOFS: usize = 36;

/// Default total packed Cholesky entry budget across all rigid-tree blocks
/// (matching MuJoCo `EFF_TREE_BLK_CAP = 16384`).
pub const DEFAULT_RIGID_BLOCK_ENTRY_CAP: usize = 16_384;

/// Default Cholesky pivot floor relative to block diagonal scale.
pub const DEFAULT_PIVOT_FLOOR: f64 = 1.0e-12;

/// Typed refusal errors for [`HybridRigidBlockPrecond`] and [`pcg_hybrid_rigid_block`].
#[derive(Clone, Debug, PartialEq)]
pub enum HybridPrecondError {
    /// Matrix is not square (`nrows != ncols`).
    NotSquare {
        /// Row count.
        nrows: usize,
        /// Column count.
        ncols: usize,
    },
    /// CSR structural invariant violated.
    InvalidCsr(&'static str),
    /// Non-finite value in CSR matrix, RHS, or initial iterate.
    NonFinite {
        /// Diagnostic field name.
        field: &'static str,
        /// Offending index.
        index: usize,
    },
    /// Invalid rigid/deformable DOF partition (out-of-range, empty, or overlapping).
    InvalidPartition {
        /// Diagnostic reason.
        reason: &'static str,
    },
    /// Invalid solver or preconditioner configuration parameter.
    InvalidParameter {
        /// Diagnostic field name.
        field: &'static str,
        /// Offending value.
        value: f64,
    },
    /// Diagonal block failed SPD Cholesky factorization (non-positive pivot).
    NotPositiveDefinite {
        /// First global DOF index of the failing block.
        dof: usize,
        /// Observed pivot value.
        pivot: f64,
    },
    /// Input or output slice length mismatch.
    LengthMismatch {
        /// Diagnostic field name.
        field: &'static str,
        /// Required length.
        expected: usize,
        /// Supplied length.
        actual: usize,
    },
    /// PCG encountered an unrepresentable norm or a failed positivity check.
    Breakdown {
        /// Iteration at which breakdown occurred.
        iteration: usize,
        /// Reason string.
        reason: &'static str,
    },
}

impl fmt::Display for HybridPrecondError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotSquare { nrows, ncols } => {
                write!(
                    f,
                    "hybrid preconditioner requires square matrix, got {nrows}x{ncols}"
                )
            }
            Self::InvalidCsr(msg) => write!(f, "invalid CSR structure: {msg}"),
            Self::NonFinite { field, index } => {
                write!(f, "non-finite value in {field}[{index}]")
            }
            Self::InvalidPartition { reason } => {
                write!(f, "invalid hybrid DOF partition: {reason}")
            }
            Self::InvalidParameter { field, value } => {
                write!(f, "invalid hybrid preconditioner parameter {field}={value}")
            }
            Self::NotPositiveDefinite { dof, pivot } => {
                write!(f, "block at dof {dof} is not SPD (pivot={pivot})")
            }
            Self::LengthMismatch {
                field,
                expected,
                actual,
            } => write!(f, "{field}: expected length {expected}, got {actual}"),
            Self::Breakdown { iteration, reason } => {
                write!(f, "hybrid PCG breakdown at iteration {iteration}: {reason}")
            }
        }
    }
}

impl std::error::Error for HybridPrecondError {}

/// Configuration for [`HybridRigidBlockPrecond`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridPrecondConfig {
    /// Maximum DOF count per dense rigid-tree Cholesky block (`default 36`).
    /// Trees exceeding this limit fall back cleanly to diagonal preconditioning.
    pub max_rigid_block_dofs: usize,
    /// Cumulative packed lower-triangle scalar budget across all rigid blocks (`default 16384`).
    pub rigid_block_entry_cap: usize,
    /// Absolute pivot floor `pivot > pivot_floor` for SPD Cholesky (`default 1e-12`).
    pub pivot_floor: f64,
    /// When `true`, any rigid or 3×3 block that fails Cholesky falls back to
    /// diagonal scaling (`1 / A_ii`) instead of refusing; `false` fails closed.
    pub allow_diagonal_fallback: bool,
}

impl Default for HybridPrecondConfig {
    fn default() -> Self {
        Self {
            max_rigid_block_dofs: DEFAULT_MAX_RIGID_BLOCK_DOFS,
            rigid_block_entry_cap: DEFAULT_RIGID_BLOCK_ENTRY_CAP,
            pivot_floor: DEFAULT_PIVOT_FLOOR,
            allow_diagonal_fallback: false,
        }
    }
}

/// Disjoint partition of global DOFs `0..n` into rigid articulated tree blocks
/// and 3-DoF deformable vertex triples. Any remaining DOFs use diagonal scaling.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DofPartition {
    /// Contiguous DOF ranges `[start..end)` for rigid articulated trees.
    pub rigid_blocks: Vec<Range<usize>>,
    /// Starting DOF index `d` for each 3-DoF deformable vertex block `d..d+3`.
    pub deformable_triples: Vec<usize>,
}

/// Diagnostic summary emitted when constructing [`HybridRigidBlockPrecond`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HybridPrecondReceipt {
    /// Matrix dimension `n`.
    pub dim: usize,
    /// Number of rigid-tree blocks factored with dense Cholesky.
    pub rigid_blocks_factored: usize,
    /// Number of 3×3 deformable vertex blocks factored with Cholesky.
    pub deformable_triples_factored: usize,
    /// Number of scalar DOFs handled via diagonal reciprocals (uncovered + fallbacks).
    pub diagonal_dofs: usize,
    /// Number of rigid blocks skipped due to size/budget cap or fallback.
    pub rigid_fallbacks: usize,
    /// Packed `f64` entries stored in rigid lower-triangular factors.
    pub rigid_factor_entries: usize,
}

#[derive(Clone, Debug)]
struct RigidFactorBlock {
    start: usize,
    size: usize,
    /// Packed row-major lower-triangular Cholesky entries: row `i` starts at `i*(i+1)/2`.
    offset: usize,
}

#[derive(Clone, Copy, Debug)]
struct VertexTripleFactor {
    start: usize,
    /// Packed Cholesky entries `[l00, l10, l11, l20, l21, l22]`.
    chol: [f64; 6],
}

impl VertexTripleFactor {
    #[inline]
    fn solve_in_place(self, z: &mut [f64], inverse: Option<&[f64]>) {
        let s = self.start;
        let l = self.chol;
        let scale = |x: f64, axis: usize, diagonal: usize| match inverse {
            Some(inv) => x * inv[s + axis],
            None => x / l[diagonal],
        };
        let y0 = scale(z[s], 0, 0);
        let y1 = scale(z[s + 1] - l[1] * y0, 1, 2);
        let y2 = scale(z[s + 2] - l[3] * y0 - l[4] * y1, 2, 5);
        let z2 = scale(y2, 2, 5);
        let z1 = scale(y1 - l[4] * z2, 1, 2);
        z[s] = scale(y0 - l[1] * z1 - l[3] * z2, 0, 0);
        z[s + 1] = z1;
        z[s + 2] = z2;
    }
}

/// Hybrid rigid-tree block Cholesky + 3×3 deformable vertex-block Cholesky
/// + diagonal preconditioner over `n` DOFs.
#[derive(Clone, Debug)]
pub struct HybridRigidBlockPrecond {
    dim: usize,
    rigid_blocks: Vec<RigidFactorBlock>,
    rigid_chol_data: Vec<f64>,
    vertex_triples: Vec<VertexTripleFactor>,
    /// One reciprocal per DOF for mixed PCG sweeps only.
    sweep_pivots: Vec<f64>,
    diag_dofs: Vec<(usize, f64)>,
    receipt: HybridPrecondReceipt,
}

#[derive(Clone, Copy)]
enum CsrSource<'a> {
    Csr(&'a Csr),
    Raw(RawCsrView<'a>),
}

impl<'a> CsrSource<'a> {
    #[inline]
    fn nrows(self) -> usize {
        match self {
            Self::Csr(m) => m.nrows(),
            Self::Raw(v) => v.nrows,
        }
    }

    #[inline]
    fn ncols(self) -> usize {
        match self {
            Self::Csr(m) => m.ncols(),
            Self::Raw(v) => v.ncols,
        }
    }

    #[inline]
    fn row(self, r: usize) -> (&'a [usize], &'a [f64]) {
        match self {
            Self::Csr(m) => m.row(r),
            Self::Raw(v) => {
                let s = v.row_ptr[r];
                let e = v.row_ptr[r + 1];
                (&v.col_idx[s..e], &v.values[s..e])
            }
        }
    }

    #[inline]
    fn get(self, r: usize, c: usize) -> f64 {
        match self {
            Self::Csr(m) => m.get(r, c),
            Self::Raw(v) => csr_get(v, r, c),
        }
    }
}

impl HybridRigidBlockPrecond {
    /// Build from an owned [`fs_sparse::Csr`] matrix.
    ///
    /// # Errors
    /// Refuses malformed CSR, invalid partition, or non-SPD blocks (when
    /// `config.allow_diagonal_fallback == false`).
    pub fn from_csr(
        csr: &Csr,
        partition: &DofPartition,
        config: HybridPrecondConfig,
    ) -> Result<Self, HybridPrecondError> {
        Self::from_source(CsrSource::Csr(csr), partition, config)
    }

    /// Build directly from a borrowed [`RawCsrView`].
    ///
    /// # Errors
    /// Refuses malformed CSR, invalid partition, or non-SPD blocks (when
    /// `config.allow_diagonal_fallback == false`).
    pub fn from_raw_csr(
        csr: RawCsrView<'_>,
        partition: &DofPartition,
        config: HybridPrecondConfig,
    ) -> Result<Self, HybridPrecondError> {
        validate_raw_csr(csr)?;
        Self::from_source(CsrSource::Raw(csr), partition, config)
    }

    fn from_source(
        csr: CsrSource<'_>,
        partition: &DofPartition,
        config: HybridPrecondConfig,
    ) -> Result<Self, HybridPrecondError> {
        if csr.nrows() != csr.ncols() {
            return Err(HybridPrecondError::NotSquare {
                nrows: csr.nrows(),
                ncols: csr.ncols(),
            });
        }
        if !config.pivot_floor.is_finite() || config.pivot_floor <= 0.0 {
            return Err(HybridPrecondError::InvalidParameter {
                field: "pivot_floor",
                value: config.pivot_floor,
            });
        }
        let n = csr.nrows();
        let mut claimed = vec![false; n];

        for r in &partition.rigid_blocks {
            if r.start >= r.end || r.end > n {
                return Err(HybridPrecondError::InvalidPartition {
                    reason: "rigid block range is empty or out of bounds",
                });
            }
            for d in r.clone() {
                if claimed[d] {
                    return Err(HybridPrecondError::InvalidPartition {
                        reason: "overlapping DOF in rigid_blocks",
                    });
                }
                claimed[d] = true;
            }
        }
        for &start in &partition.deformable_triples {
            if start.checked_add(3).is_none_or(|end| end > n) {
                return Err(HybridPrecondError::InvalidPartition {
                    reason: "deformable 3-DoF triple out of bounds",
                });
            }
            for d in start..start + 3 {
                if claimed[d] {
                    return Err(HybridPrecondError::InvalidPartition {
                        reason: "overlapping DOF between rigid_blocks and deformable_triples",
                    });
                }
                claimed[d] = true;
            }
        }

        let mut rigid_blocks = Vec::with_capacity(partition.rigid_blocks.len());
        let mut rigid_chol_data = Vec::new();
        let mut vertex_triples = Vec::with_capacity(partition.deformable_triples.len());
        let mut diag_dofs: Vec<(usize, f64)> = Vec::new();
        let mut rigid_fallbacks = 0usize;

        // Scratch dense lower-triangle buffer reused across rigid blocks.
        let mut blk_buf: Vec<f64> = Vec::new();
        let mut used_entries = 0usize;

        for range in &partition.rigid_blocks {
            let sz = range.end - range.start;
            let packed_len = sz * (sz + 1) / 2;
            let fits_budget = sz <= config.max_rigid_block_dofs
                && used_entries.saturating_add(packed_len) <= config.rigid_block_entry_cap;
            if !fits_budget {
                rigid_fallbacks += 1;
                push_diagonal_range(csr, range.clone(), config.pivot_floor, &mut diag_dofs)?;
                continue;
            }

            blk_buf.clear();
            blk_buf.resize(packed_len, 0.0);
            extract_sym_lower_block(csr, range.start, sz, &mut blk_buf);

            match cholesky_packed_lower_in_place(sz, &mut blk_buf, config.pivot_floor) {
                Ok(()) => {
                    let offset = rigid_chol_data.len();
                    rigid_chol_data.extend_from_slice(&blk_buf);
                    rigid_blocks.push(RigidFactorBlock {
                        start: range.start,
                        size: sz,
                        offset,
                    });
                    used_entries += packed_len;
                }
                Err((local_dof, pivot)) => {
                    if config.allow_diagonal_fallback {
                        rigid_fallbacks += 1;
                        push_diagonal_range(
                            csr,
                            range.clone(),
                            config.pivot_floor,
                            &mut diag_dofs,
                        )?;
                    } else {
                        return Err(HybridPrecondError::NotPositiveDefinite {
                            dof: range.start + local_dof,
                            pivot,
                        });
                    }
                }
            }
        }

        for &start in &partition.deformable_triples {
            let mut l = [0.0_f64; 6];
            extract_sym_lower_block(csr, start, 3, &mut l);
            match cholesky_packed_lower_in_place(3, &mut l, config.pivot_floor) {
                Ok(()) => vertex_triples.push(VertexTripleFactor { start, chol: l }),
                Err((local_dof, pivot)) => {
                    if config.allow_diagonal_fallback {
                        push_diagonal_range(
                            csr,
                            start..start + 3,
                            config.pivot_floor,
                            &mut diag_dofs,
                        )?;
                    } else {
                        return Err(HybridPrecondError::NotPositiveDefinite {
                            dof: start + local_dof,
                            pivot,
                        });
                    }
                }
            }
        }

        for (d, &is_claimed) in claimed.iter().enumerate() {
            if !is_claimed {
                push_diagonal_range(csr, d..d + 1, config.pivot_floor, &mut diag_dofs)?;
            }
        }

        // Only mixed systems need to propagate the rigid response through
        // the vertex graph. Keep the original pivots and rounding for the
        // standalone inverse and for purely deformable contact trajectories.
        let mut sweep_pivots = Vec::new();
        if !rigid_blocks.is_empty() && !vertex_triples.is_empty() {
            vertex_triples.sort_unstable_by_key(|v| v.start);
            sweep_pivots.resize(n, 0.0);
            for blk in &rigid_blocks {
                for i in 0..blk.size {
                    let d = blk.offset + i * (i + 1) / 2 + i;
                    sweep_pivots[blk.start + i] = rigid_chol_data[d].recip();
                }
            }
            for vt in &vertex_triples {
                sweep_pivots[vt.start..vt.start + 3].copy_from_slice(&[
                    vt.chol[0].recip(),
                    vt.chol[2].recip(),
                    vt.chol[5].recip(),
                ]);
            }
        }
        let receipt = HybridPrecondReceipt {
            dim: n,
            rigid_blocks_factored: rigid_blocks.len(),
            deformable_triples_factored: vertex_triples.len(),
            diagonal_dofs: diag_dofs.len(),
            rigid_fallbacks,
            rigid_factor_entries: rigid_chol_data.len(),
        };

        Ok(Self {
            dim: n,
            rigid_blocks,
            rigid_chol_data,
            vertex_triples,
            sweep_pivots,
            diag_dofs,
            receipt,
        })
    }

    /// Dimension `n` of the preconditioned system.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Construction receipt summarizing factored blocks, fallbacks, and storage.
    #[must_use]
    pub const fn receipt(&self) -> HybridPrecondReceipt {
        self.receipt
    }

    /// Apply `z = M^{-1} r` with zero heap allocations.
    ///
    /// # Errors
    /// Refuses slice length mismatches against [`Self::dim`].
    pub fn apply_checked(&self, r: &[f64], z: &mut [f64]) -> Result<(), HybridPrecondError> {
        if r.len() != self.dim {
            return Err(HybridPrecondError::LengthMismatch {
                field: "hybrid_precond.r",
                expected: self.dim,
                actual: r.len(),
            });
        }
        if z.len() != self.dim {
            return Err(HybridPrecondError::LengthMismatch {
                field: "hybrid_precond.z",
                expected: self.dim,
                actual: z.len(),
            });
        }

        self.apply_blocks(r, z);
        Ok(())
    }

    fn apply_blocks(&self, r: &[f64], z: &mut [f64]) {
        z.copy_from_slice(r);
        self.solve_nonvertices(z, None);
        for vt in &self.vertex_triples {
            vt.solve_in_place(z, None);
        }
    }

    fn solve_nonvertices(&self, z: &mut [f64], inverse: Option<&[f64]>) {
        for blk in &self.rigid_blocks {
            let s = blk.start;
            let sz = blk.size;
            let l = &self.rigid_chol_data[blk.offset..blk.offset + sz * (sz + 1) / 2];
            cholesky_solve_packed_lower(sz, l, &mut z[s..s + sz], inverse.map(|v| &v[s..s + sz]));
        }
        for &(d, inv_diag) in &self.diag_dofs {
            z[d] *= inv_diag;
        }
    }

    // D is the original block diagonal. L contains only vertex rows coupling
    // to earlier blocks. M = (D + L) D^-1 (D + L)^T is SPD, even when some
    // blocks use diagonal fallback. Reuse the dead A*p buffer for y.
    fn apply_for_pcg(&self, csr: RawCsrView<'_>, ws: &mut HybridPcgWorkspace) {
        let z = &mut ws.z;
        if self.sweep_pivots.is_empty() {
            self.apply_blocks(&ws.r, z);
            return;
        }
        let inverse = Some(self.sweep_pivots.as_slice());
        z.copy_from_slice(&ws.r);
        // (D + L)y = r. Keep D*y = r - L*y in z for the transpose solve.
        let y = &mut ws.ap;
        y.copy_from_slice(&ws.r);
        self.solve_nonvertices(y, inverse);
        for vt in &self.vertex_triples {
            for i in vt.start..vt.start + 3 {
                for k in csr.row_ptr[i]..csr.row_ptr[i + 1] {
                    let j = csr.col_idx[k];
                    if j >= vt.start {
                        break;
                    }
                    z[i] -= csr.values[k] * y[j];
                }
                y[i] = z[i];
            }
            vt.solve_in_place(y, inverse);
        }
        // (D + L^T)z = D*y. Scatter the very same entries in reverse block
        // order. No transpose storage or assumption about the upper triangle.
        for vt in self.vertex_triples.iter().rev() {
            vt.solve_in_place(z, inverse);
            for i in vt.start..vt.start + 3 {
                for k in csr.row_ptr[i]..csr.row_ptr[i + 1] {
                    let j = csr.col_idx[k];
                    if j >= vt.start {
                        break;
                    }
                    z[j] -= csr.values[k] * z[i];
                }
            }
        }
        self.solve_nonvertices(z, inverse);
    }
}

impl Precond for HybridRigidBlockPrecond {
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        if self.apply_checked(r, z).is_err() {
            z.fill(f64::NAN);
        }
    }
}

/// Reusable `O(n)` vector workspace for [`pcg_hybrid_rigid_block`].
#[derive(Clone, Debug, Default)]
pub struct HybridPcgWorkspace {
    r: Vec<f64>,
    z: Vec<f64>,
    p: Vec<f64>,
    ap: Vec<f64>,
}

impl HybridPcgWorkspace {
    /// Allocate workspace sized for dimension `n`.
    #[must_use]
    pub fn with_len(n: usize) -> Self {
        Self {
            r: vec![0.0; n],
            z: vec![0.0; n],
            p: vec![0.0; n],
            ap: vec![0.0; n],
        }
    }

    fn ensure_len(&mut self, n: usize) {
        if self.r.len() != n {
            self.r.resize(n, 0.0);
            self.z.resize(n, 0.0);
            self.p.resize(n, 0.0);
            self.ap.resize(n, 0.0);
        }
    }
}

/// Convergence receipt returned by [`pcg_hybrid_rigid_block`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridPcgReport {
    /// Whether relative residual reached `<= tol` within `max_iters`.
    pub converged: bool,
    /// Number of PCG iterations executed.
    pub iterations: usize,
    /// Explicitly recomputed final Euclidean residual `||b - A x||_2`.
    pub residual_norm: f64,
    /// Final relative residual `||b - A x||_2 / max(||b||_2, 1e-30)`.
    pub relative_residual: f64,
}

/// Solve SPD linear system `A x = b` with [`HybridRigidBlockPrecond`] using
/// standard preconditioned Conjugate Gradient and zero warm heap allocations.
///
/// Mixed rigid and deformable systems use symmetric block Gauss-Seidel
/// sweeps on vertex couplings to earlier DOFs. Other partitions use the
/// standalone block action unchanged.
///
/// Convergence is certified against the true recomputed residual `||b - A x||_2`.
///
/// # Errors
/// Refuses dimension mismatches, invalid tolerance, non-finite inputs, or
/// Krylov indefiniteness breakdown.
pub fn pcg_hybrid_rigid_block(
    csr: RawCsrView<'_>,
    precond: &HybridRigidBlockPrecond,
    b: &[f64],
    x: &mut [f64],
    tol: f64,
    max_iters: usize,
    ws: &mut HybridPcgWorkspace,
) -> Result<HybridPcgReport, HybridPrecondError> {
    validate_raw_csr(csr)?;
    let n = csr.nrows;
    if precond.dim() != n {
        return Err(HybridPrecondError::LengthMismatch {
            field: "pcg.precond",
            expected: n,
            actual: precond.dim(),
        });
    }
    if b.len() != n {
        return Err(HybridPrecondError::LengthMismatch {
            field: "pcg.b",
            expected: n,
            actual: b.len(),
        });
    }
    if x.len() != n {
        return Err(HybridPrecondError::LengthMismatch {
            field: "pcg.x",
            expected: n,
            actual: x.len(),
        });
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(HybridPrecondError::InvalidParameter {
            field: "tol",
            value: tol,
        });
    }
    for (i, &bi) in b.iter().enumerate() {
        if !bi.is_finite() {
            return Err(HybridPrecondError::NonFinite {
                field: "pcg.b",
                index: i,
            });
        }
    }
    for (i, &xi) in x.iter().enumerate() {
        if !xi.is_finite() {
            return Err(HybridPrecondError::NonFinite {
                field: "pcg.x",
                index: i,
            });
        }
    }

    ws.ensure_len(n);
    let b_norm = l2_norm(b);
    if !b_norm.is_finite() {
        return Err(HybridPrecondError::Breakdown {
            iteration: 0,
            reason: "right-hand side norm is not representable",
        });
    }
    let denom = b_norm.max(1.0e-30);

    // r = b - A x
    csr_matvec(csr, x, &mut ws.ap);
    for i in 0..n {
        ws.r[i] = b[i] - ws.ap[i];
    }
    let mut r_norm = l2_norm(&ws.r);
    if r_norm / denom <= tol {
        return Ok(HybridPcgReport {
            converged: true,
            iterations: 0,
            residual_norm: r_norm,
            relative_residual: r_norm / denom,
        });
    }

    precond.apply_for_pcg(csr, ws);
    ws.p.copy_from_slice(&ws.z);
    let mut rz = dot(&ws.r, &ws.z);
    if !rz.is_finite() || rz <= 0.0 {
        return Err(HybridPrecondError::Breakdown {
            iteration: 0,
            reason: "preconditioner inner product r^T z <= 0",
        });
    }

    let mut iters = 0usize;
    for k in 0..max_iters {
        iters = k + 1;
        csr_matvec(csr, &ws.p, &mut ws.ap);
        let pap = dot(&ws.p, &ws.ap);
        if !pap.is_finite() || pap <= 0.0 {
            return Err(HybridPrecondError::Breakdown {
                iteration: iters,
                reason: "matrix inner product p^T A p <= 0 (not SPD)",
            });
        }
        let alpha = rz / pap;
        for i in 0..n {
            x[i] += alpha * ws.p[i];
            ws.r[i] -= alpha * ws.ap[i];
        }
        r_norm = l2_norm(&ws.r);
        if r_norm / denom <= tol {
            // Recompute exact residual to eliminate drifted recurrence error.
            csr_matvec(csr, x, &mut ws.ap);
            for i in 0..n {
                ws.r[i] = b[i] - ws.ap[i];
            }
            let true_r = l2_norm(&ws.r);
            if true_r / denom <= tol {
                return Ok(HybridPcgReport {
                    converged: true,
                    iterations: iters,
                    residual_norm: true_r,
                    relative_residual: true_r / denom,
                });
            }
        }

        precond.apply_for_pcg(csr, ws);
        let rz_next = dot(&ws.r, &ws.z);
        if !rz_next.is_finite() || rz_next <= 0.0 {
            return Err(HybridPrecondError::Breakdown {
                iteration: iters,
                reason: "preconditioner inner product r^T z <= 0",
            });
        }
        let beta = rz_next / rz;
        for i in 0..n {
            ws.p[i] = ws.z[i] + beta * ws.p[i];
        }
        rz = rz_next;
    }

    csr_matvec(csr, x, &mut ws.ap);
    for i in 0..n {
        ws.r[i] = b[i] - ws.ap[i];
    }
    let true_r = l2_norm(&ws.r);
    Ok(HybridPcgReport {
        converged: true_r / denom <= tol,
        iterations: iters,
        residual_norm: true_r,
        relative_residual: true_r / denom,
    })
}

fn validate_raw_csr(csr: RawCsrView<'_>) -> Result<(), HybridPrecondError> {
    if csr.nrows != csr.ncols {
        return Err(HybridPrecondError::NotSquare {
            nrows: csr.nrows,
            ncols: csr.ncols,
        });
    }
    if csr.nrows.checked_add(1) != Some(csr.row_ptr.len()) {
        return Err(HybridPrecondError::InvalidCsr(
            "row_ptr length must equal nrows + 1",
        ));
    }
    if csr.col_idx.len() != csr.values.len() {
        return Err(HybridPrecondError::InvalidCsr(
            "col_idx and values length mismatch",
        ));
    }
    if csr.row_ptr[0] != 0 || csr.row_ptr[csr.nrows] != csr.col_idx.len() {
        return Err(HybridPrecondError::InvalidCsr(
            "row_ptr endpoints must be 0 and nnz",
        ));
    }
    for r in 0..csr.nrows {
        let s = csr.row_ptr[r];
        let e = csr.row_ptr[r + 1];
        if e < s || e > csr.col_idx.len() {
            return Err(HybridPrecondError::InvalidCsr("invalid row_ptr range"));
        }
        let mut prev: Option<usize> = None;
        for idx in s..e {
            let c = csr.col_idx[idx];
            if c >= csr.ncols {
                return Err(HybridPrecondError::InvalidCsr("col_idx out of bounds"));
            }
            if let Some(p) = prev
                && c <= p
            {
                return Err(HybridPrecondError::InvalidCsr(
                    "col_idx not strictly ascending within row",
                ));
            }
            prev = Some(c);
            if !csr.values[idx].is_finite() {
                return Err(HybridPrecondError::NonFinite {
                    field: "csr.values",
                    index: idx,
                });
            }
        }
    }
    Ok(())
}

#[inline]
fn csr_get(csr: RawCsrView<'_>, r: usize, c: usize) -> f64 {
    let s = csr.row_ptr[r];
    let e = csr.row_ptr[r + 1];
    match csr.col_idx[s..e].binary_search(&c) {
        Ok(pos) => csr.values[s + pos],
        Err(_) => 0.0,
    }
}

fn csr_matvec(csr: RawCsrView<'_>, x: &[f64], y: &mut [f64]) {
    for r in 0..csr.nrows {
        let s = csr.row_ptr[r];
        let e = csr.row_ptr[r + 1];
        let mut acc = 0.0;
        for idx in s..e {
            acc += csr.values[idx] * x[csr.col_idx[idx]];
        }
        y[r] = acc;
    }
}

fn push_diagonal_range(
    csr: CsrSource<'_>,
    range: Range<usize>,
    pivot_floor: f64,
    diag_dofs: &mut Vec<(usize, f64)>,
) -> Result<(), HybridPrecondError> {
    for d in range {
        let a_dd = csr.get(d, d);
        if !a_dd.is_finite() || a_dd <= pivot_floor {
            return Err(HybridPrecondError::NotPositiveDefinite {
                dof: d,
                pivot: a_dd,
            });
        }
        diag_dofs.push((d, 1.0 / a_dd));
    }
    Ok(())
}

fn extract_sym_lower_block(csr: CsrSource<'_>, start: usize, size: usize, out: &mut [f64]) {
    for i in 0..size {
        let row_off = i * (i + 1) / 2;
        let gi = start + i;
        let (cols, vals) = csr.row(gi);
        for (&c, &v) in cols.iter().zip(vals.iter()) {
            if c >= start && c <= gi {
                let j = c - start;
                if i == j {
                    out[row_off + j] = v;
                } else {
                    let upper = csr.get(start + j, gi);
                    out[row_off + j] = 0.5 * (v + upper);
                }
            }
        }
    }
}

fn cholesky_packed_lower_in_place(
    n: usize,
    l: &mut [f64],
    pivot_floor: f64,
) -> Result<(), (usize, f64)> {
    for i in 0..n {
        let ri = i * (i + 1) / 2;
        for j in 0..=i {
            let rj = j * (j + 1) / 2;
            let mut sum = l[ri + j];
            for k in 0..j {
                sum -= l[ri + k] * l[rj + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= pivot_floor {
                    return Err((i, sum));
                }
                l[ri + i] = det::sqrt(sum);
            } else {
                l[ri + j] = sum / l[rj + j];
            }
        }
    }
    Ok(())
}

fn cholesky_solve_packed_lower(n: usize, l: &[f64], x: &mut [f64], inverse: Option<&[f64]>) {
    // Forward solve L y = b
    for i in 0..n {
        let ri = i * (i + 1) / 2;
        let mut sum = x[i];
        for j in 0..i {
            sum -= l[ri + j] * x[j];
        }
        x[i] = match inverse {
            Some(inv) => sum * inv[i],
            None => sum / l[ri + i],
        };
    }
    // Backward solve Lᵀ x = y. For sweeps, scatter along contiguous packed
    // rows. Otherwise retain the original ascending reduction order.
    for i in (0..n).rev() {
        let ri = i * (i + 1) / 2;
        if let Some(inv) = inverse {
            x[i] *= inv[i];
            let xi = x[i];
            for (xj, &lij) in x[..i].iter_mut().zip(&l[ri..ri + i]) {
                *xj -= lij * xi;
            }
        } else {
            let mut sum = x[i];
            for j in (i + 1)..n {
                sum -= l[j * (j + 1) / 2 + i] * x[j];
            }
            x[i] = sum / l[ri + i];
        }
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        s += x * y;
    }
    s
}

#[inline]
fn l2_norm(v: &[f64]) -> f64 {
    let squared = dot(v, v);
    if squared.is_normal() {
        det::sqrt(squared)
    } else {
        // Even when the norm fits, its square can overflow or underflow.
        // Keep the normal reduction order and rescale only at the extremes.
        crate::norm2(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense_to_csr(dense: &[Vec<f64>]) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
        let n = dense.len();
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);
        for row in dense {
            for (c, &v) in row.iter().enumerate() {
                if v != 0.0 {
                    col_idx.push(c);
                    values.push(v);
                }
            }
            row_ptr.push(col_idx.len());
        }
        (row_ptr, col_idx, values)
    }

    #[test]
    fn decoupled_multi_tree_rigid_and_deformable_converges_in_one_iteration() {
        // 2 articulated rigid trees (7 DoF + 12 DoF) + 4 deformable 3-DoF vertices + 2 scalars = 33 DoFs.
        let n = 33;
        let mut dense = vec![vec![0.0; n]; n];

        // Fill strongly coupled SPD rigid tree 0 (0..7) and tree 1 (7..19).
        for (start, sz) in [(0usize, 7usize), (7usize, 12usize)] {
            for i in 0..sz {
                for j in 0..sz {
                    let dist = (i as f64 - j as f64).abs();
                    let val = if i == j {
                        10.0 + (i as f64) * 3.0
                    } else {
                        2.5 / (1.0 + dist)
                    };
                    dense[start + i][start + j] = val;
                }
            }
        }
        // Fill coupled 3x3 SPD blocks for 4 deformable vertices (19..31).
        for v in 0..4 {
            let s = 19 + 3 * v;
            dense[s][s] = 8.0 + v as f64;
            dense[s + 1][s + 1] = 6.0 + v as f64;
            dense[s + 2][s + 2] = 7.0 + v as f64;
            dense[s][s + 1] = 1.4;
            dense[s + 1][s] = 1.4;
            dense[s][s + 2] = -0.9;
            dense[s + 2][s] = -0.9;
            dense[s + 1][s + 2] = 0.7;
            dense[s + 2][s + 1] = 0.7;
        }
        // 2 scalar DOFs (31, 32).
        dense[31][31] = 4.5;
        dense[32][32] = 12.0;

        let (rp, ci, vals) = dense_to_csr(&dense);
        let view = RawCsrView::new(n, n, &rp, &ci, &vals);
        let part = DofPartition {
            rigid_blocks: vec![0..7, 7..19],
            deformable_triples: vec![19, 22, 25, 28],
        };
        let pre =
            HybridRigidBlockPrecond::from_raw_csr(view, &part, HybridPrecondConfig::default())
                .expect("valid hybrid precond");
        assert_eq!(pre.receipt().rigid_blocks_factored, 2);
        assert_eq!(pre.receipt().deformable_triples_factored, 4);
        assert_eq!(pre.receipt().diagonal_dofs, 2);

        let b: Vec<f64> = (0..n)
            .map(|i| ((i as f64) * 0.73).sin() * 5.0 + 1.0)
            .collect();
        let mut x = vec![0.0; n];
        let mut ws = HybridPcgWorkspace::with_len(n);
        let rep = pcg_hybrid_rigid_block(view, &pre, &b, &mut x, 1.0e-12, 50, &mut ws)
            .expect("pcg solve");
        assert!(rep.converged);
        assert_eq!(
            rep.iterations, 1,
            "decoupled rigid + 3x3 blocks must converge in exactly 1 PCG iteration"
        );
        assert!(rep.relative_residual < 1.0e-12);
    }

    #[test]
    fn coupled_stiff_arm_and_soft_body_outperforms_diagonal_jacobi_by_wide_margin() {
        // 12-DoF strongly coupled articulated arm (condition ~1e3) coupled via contact springs
        // to 10 deformable 3-DoF vertices (30 DoFs) in a 1D chain -> total 42 DoFs.
        let n = 42;
        let mut dense = vec![vec![0.0; n]; n];

        // Rigid articulated arm mass + stiffness block (0..12): Hilbert-like strong off-diagonals.
        for i in 0..12 {
            for j in 0..12 {
                let d = (i as f64 - j as f64).abs();
                let base = 40.0 / (1.0 + 0.35 * d);
                dense[i][j] = if i == j { base + 0.25 } else { base };
            }
        }
        // Deformable vertex 3x3 blocks (12..42) + inter-vertex spring couplings.
        for v in 0..10 {
            let s = 12 + 3 * v;
            dense[s][s] += 25.0;
            dense[s + 1][s + 1] += 22.0;
            dense[s + 2][s + 2] += 28.0;
            dense[s][s + 1] += 6.0;
            dense[s + 1][s] += 6.0;
            dense[s + 1][s + 2] += -5.0;
            dense[s + 2][s + 1] += -5.0;
            if v + 1 < 10 {
                let s2 = 12 + 3 * (v + 1);
                for a in 0..3 {
                    let k = 2.0;
                    dense[s + a][s + a] += k;
                    dense[s2 + a][s2 + a] += k;
                    dense[s + a][s2 + a] -= k;
                    dense[s2 + a][s + a] -= k;
                }
            }
        }
        // Contact coupling between arm end-effector DOFs (9..12) and soft fingertip vertex 0 (12..15).
        for a in 0..3 {
            let kc = 3.0;
            dense[9 + a][9 + a] += kc;
            dense[12 + a][12 + a] += kc;
            dense[9 + a][12 + a] -= kc;
            dense[12 + a][9 + a] -= kc;
        }

        let (rp, ci, vals) = dense_to_csr(&dense);
        let view = RawCsrView::new(n, n, &rp, &ci, &vals);
        let b: Vec<f64> = (0..n).map(|i| ((i as f64) * 1.13).cos() * 4.0).collect();

        // Hybrid preconditioner (12x12 rigid block + 10x 3x3 deformable blocks).
        let part_hyb = DofPartition {
            rigid_blocks: vec![0..12],
            deformable_triples: (0..10).map(|v| 12 + 3 * v).collect(),
        };
        let pre_hyb =
            HybridRigidBlockPrecond::from_raw_csr(view, &part_hyb, HybridPrecondConfig::default())
                .expect("hybrid pre");
        let mut x_hyb = vec![0.0; n];
        let mut ws = HybridPcgWorkspace::with_len(n);
        let rep_hyb = pcg_hybrid_rigid_block(view, &pre_hyb, &b, &mut x_hyb, 1.0e-10, 200, &mut ws)
            .expect("hybrid pcg");

        // Pure diagonal Jacobi preconditioner (empty partition).
        let pre_jac = HybridRigidBlockPrecond::from_raw_csr(
            view,
            &DofPartition::default(),
            HybridPrecondConfig::default(),
        )
        .expect("jacobi pre");
        let mut x_jac = vec![0.0; n];
        let rep_jac = pcg_hybrid_rigid_block(view, &pre_jac, &b, &mut x_jac, 1.0e-10, 400, &mut ws)
            .expect("jacobi pcg");

        assert!(rep_hyb.converged && rep_jac.converged);
        eprintln!("hybrid {rep_hyb:?}, Jacobi {rep_jac:?}");
        assert!(
            rep_hyb.iterations * 3 <= rep_jac.iterations,
            "hybrid iters ({}) should be <= 1/3 of Jacobi iters ({})",
            rep_hyb.iterations,
            rep_jac.iterations
        );
        for i in 0..n {
            assert!((x_hyb[i] - x_jac[i]).abs() < 1.0e-8);
        }
    }

    #[test]
    fn overflowed_squares_cannot_certify_an_unsolved_component() {
        let view = RawCsrView::new(2, 2, &[0, 1, 2], &[0, 1], &[1.0, 1.0]);
        let pre = HybridRigidBlockPrecond::from_raw_csr(
            view,
            &DofPartition::default(),
            HybridPrecondConfig::default(),
        )
        .expect("identity");
        let mut ws = HybridPcgWorkspace::with_len(2);
        let b = [1.5e154, 1.2e154];
        let mut x = [b[0], 0.0];
        let report = pcg_hybrid_rigid_block(view, &pre, &b, &mut x, 1e-10, 2, &mut ws)
            .expect("representable norm");
        assert!(report.converged);
        assert_eq!(report.iterations, 1);
        assert_eq!(x, b);
        assert_eq!(l2_norm(&[1e-200]), 1e-200);
        assert!(matches!(
            pcg_hybrid_rigid_block(view, &pre, &[f64::MAX; 2], &mut x, 1e-10, 2, &mut ws),
            Err(HybridPrecondError::Breakdown { iteration: 0, .. })
        ));
    }

    #[test]
    fn vertex_sweeps_are_symmetric_with_unsorted_triples_and_scalar_coupling() {
        let mut dense = vec![vec![0.0; 9]; 9];
        for (i, row) in dense.iter_mut().enumerate() {
            row[i] = 4.0;
        }
        for (i, j) in [(0, 1), (1, 3), (2, 4), (3, 6), (4, 5), (5, 7), (6, 8)] {
            dense[i][j] = -1.0;
            dense[j][i] = -1.0;
        }
        let (rp, ci, vals) = dense_to_csr(&dense);
        let view = RawCsrView::new(9, 9, &rp, &ci, &vals);
        let part = DofPartition {
            rigid_blocks: vec![0..2],
            deformable_triples: vec![6, 3],
        };
        let pre =
            HybridRigidBlockPrecond::from_raw_csr(view, &part, HybridPrecondConfig::default())
                .expect("mixed partition");
        let mut ws = HybridPcgWorkspace::with_len(9);
        let x = [0.0, 1.0, -2.0, 0.5, 0.9, -1.0, 0.0, 0.0, 3.0];
        let y = [2.0, 0.0, 0.0, -0.5, 0.0, 1.0, -1.0, 0.0, 1.0];
        let mut apply = |r: &[f64]| {
            ws.r.copy_from_slice(r);
            ws.ap.fill(f64::NAN);
            pre.apply_for_pcg(view, &mut ws);
            ws.z.clone()
        };
        let mx = apply(&x);
        let my = apply(&y);
        assert!(dot(&x, &mx) > 0.0 && dot(&y, &my) > 0.0);
        assert!((dot(&x, &my) - dot(&y, &mx)).abs() < 1e-14);

        // A unit load on the rigid block reaches the last vertex only via
        // the first vertex. The standalone block inverse stays local.
        let mut unit = [0.0; 9];
        unit[1] = 1.0;
        assert!(apply(&unit)[6] > 0.0);
        let mut local = [0.0; 9];
        pre.apply_checked(&unit, &mut local).expect("block inverse");
        assert_eq!(local[2..], [0.0; 7]);

        // Pure flex contact uses the original arithmetic. Even one-ulp
        // changes here can alter a later stick/slip branch in a drop.
        let flex = HybridRigidBlockPrecond::from_raw_csr(
            view,
            &DofPartition {
                rigid_blocks: Vec::new(),
                deformable_triples: vec![0, 3, 6],
            },
            HybridPrecondConfig::default(),
        )
        .expect("pure deformable");
        ws.r.copy_from_slice(&x);
        flex.apply_checked(&x, &mut local).expect("local flex");
        flex.apply_for_pcg(view, &mut ws);
        for (&actual, expected) in ws.z.iter().zip(local) {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn symmetry_spd_property_and_fail_closed_partition_validation() {
        let dense = vec![
            vec![5.0, 1.2, -0.4],
            vec![1.2, 4.0, 0.8],
            vec![-0.4, 0.8, 6.0],
        ];
        let (rp, ci, vals) = dense_to_csr(&dense);
        let view = RawCsrView::new(3, 3, &rp, &ci, &vals);
        let pre = HybridRigidBlockPrecond::from_raw_csr(
            view,
            &DofPartition {
                rigid_blocks: vec![0..3],
                deformable_triples: vec![],
            },
            HybridPrecondConfig::default(),
        )
        .expect("spd");

        let x = [1.5, -2.0, 0.7];
        let y = [-0.4, 1.1, 3.2];
        let mut mx = [0.0; 3];
        let mut my = [0.0; 3];
        pre.apply_checked(&x, &mut mx).expect("mx");
        pre.apply_checked(&y, &mut my).expect("my");
        assert!(dot(&x, &mx) > 0.0);
        assert!((dot(&x, &my) - dot(&y, &mx)).abs() < 1.0e-14);

        // Overlapping partition must fail closed.
        let bad = HybridRigidBlockPrecond::from_raw_csr(
            view,
            &DofPartition {
                rigid_blocks: vec![0..2, 1..3],
                deformable_triples: vec![],
            },
            HybridPrecondConfig::default(),
        );
        assert!(matches!(
            bad,
            Err(HybridPrecondError::InvalidPartition { .. })
        ));

        let overflow = DofPartition {
            deformable_triples: vec![usize::MAX],
            ..DofPartition::default()
        };
        assert!(matches!(
            HybridRigidBlockPrecond::from_raw_csr(view, &overflow, HybridPrecondConfig::default()),
            Err(HybridPrecondError::InvalidPartition { .. })
        ));
        let bad_ptr = RawCsrView::new(3, 3, &[0, 10, 6, 9], &ci, &vals);
        assert!(matches!(
            validate_raw_csr(bad_ptr),
            Err(HybridPrecondError::InvalidCsr(_))
        ));
    }
}
