//! Generic pure-Rust quadtree Hierarchical Matrix (H-matrix) elliptic inverse
//! compressor (`G_H ≈ A^{-1}`) via pivoted ACA+, one-sided Jacobi SVD
//! recompression, zero-allocation hot-path apply, and iterative refinement.
//!
//! By the Bebendorf–Hackbusch theorem, the inverse `G = A^{-1}` of a uniformly
//! elliptic or biharmonic differential operator has exponentially decaying
//! singular values on spatially well-separated off-diagonal blocks — even for
//! arbitrarily varying coefficients (e.g. radially profiled cymbal thickness
//! `t(r)`) and multiply-connected domains (annuli / holes).
//!
//! # Key properties
//! - **Pure safe Rust** (`#![forbid(unsafe_code)]`), deterministic SplitMix64
//!   probing, zero `.powi` calls, zero external dependencies.
//! - **Symmetry exploitation**: when `symmetric = true` (SPD operators), only
//!   upper-triangle blocks (`row_cluster <= col_cluster`) are compressed and
//!   stored; hot-path apply evaluates both `G_{XY} b_Y` and `G_{XY}^T b_X` in
//!   contiguous unit-stride loops.
//! - **One-sided Jacobi SVD recompression**: recompresses ACA+ factors directly
//!   without forming `S^T S`, preserving full `f64` singular-value accuracy
//!   down to `1e-14`.
//! - **Zero-allocation hot path**: [`HMatrixInverse::apply_with_workspace`] and
//!   [`HMatrixInverse::solve_refined`] reuse caller-owned [`HMatrixWorkspace`]
//!   scratch with zero heap allocations per solve.
//! - **Honest refusals**: enforces explicit memory, rank, and oracle-solve
//!   budgets ([`HMatrixBuildBudget`]) and returns typed [`HMatrixError`] if a
//!   non-low-rank (e.g. oscillatory) block cannot be compressed within budget.

#![forbid(unsafe_code)]

use crate::nystrom::thin_mgs2_qr;
use crate::op::LinearOp;
use crate::op::parallel::{dot, norm2};
use fs_sparse::precond::Precond;

/// Hard upper cap on compressed block rank to keep SVD recompression tiny
/// (`<= 72 x 72`) and hot-path stack/workspace bounded.
pub const MAX_HMATRIX_BLOCK_RANK: usize = 64;

/// Default memory ceiling for an H-matrix inverse representation (32 MiB).
pub const DEFAULT_HMATRIX_MAX_BYTES: usize = 32 * 1024 * 1024;

/// Default upper bound on oracle solves during offline H-matrix construction.
pub const DEFAULT_HMATRIX_MAX_ORACLE_SOLVES: usize = 200_000;

/// Explicit build-time configuration and resource budgets for [`HMatrixInverse`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HMatrixBuildBudget {
    /// Spatial admissibility constant `eta > 0`: a pair of distinct clusters
    /// `(X, Y)` is admissible when `min(diam(X), diam(Y)) <= eta * dist(X, Y)`.
    pub eta: f64,
    /// Relative Frobenius compression tolerance `eps in (0, 1)`.
    pub eps: f64,
    /// Maximum DOF count in a cluster tree leaf (`>= 4`).
    pub leaf_size: usize,
    /// Minimum cluster size eligible for low-rank compression (`>= 4`).
    pub min_lr_size: usize,
    /// Hard cap on retained rank per admissible block (`1..=MAX_HMATRIX_BLOCK_RANK`).
    pub max_rank: usize,
    /// Hard byte ceiling on retained H-matrix storage.
    pub max_bytes: usize,
    /// Hard ceiling on exact inverse oracle invocations during construction.
    pub max_oracle_solves: usize,
    /// Deterministic seed driving SplitMix64 ACA+ reference-row probes.
    pub seed: u64,
    /// When `true`, blocks that cannot reach `eps` within `max_rank` are
    /// demoted to dense if `max_bytes` permits; when `false` (default),
    /// construction fails closed with [`HMatrixError::RankCapExceeded`].
    pub allow_dense_demotion: bool,
}

impl Default for HMatrixBuildBudget {
    fn default() -> Self {
        Self {
            eta: 1.8,
            eps: 1.0e-10,
            leaf_size: 24,
            min_lr_size: 8,
            max_rank: 48,
            max_bytes: DEFAULT_HMATRIX_MAX_BYTES,
            max_oracle_solves: DEFAULT_HMATRIX_MAX_ORACLE_SOLVES,
            seed: 0x484D_4154_5249_5831,
            allow_dense_demotion: false,
        }
    }
}

/// Typed refusal surface for [`HMatrixInverse`] construction and refinement.
#[derive(Debug, Clone, PartialEq)]
pub enum HMatrixError {
    /// Coordinate slice is empty.
    EmptySystem,
    /// A coordinate contained `NaN` or infinity.
    NonFiniteCoordinate {
        /// Original DOF index carrying the nonfinite coordinate.
        dof: usize,
    },
    /// Invalid admissibility, tolerance, leaf size, or rank configuration.
    InvalidBudget(&'static str),
    /// Retained H-matrix storage would exceed `budget.max_bytes`.
    BudgetExceeded {
        /// Bytes required so far plus the next block.
        required_bytes: usize,
        /// Caller-declared byte ceiling.
        max_bytes: usize,
    },
    /// Exact inverse oracle invocations exceeded `budget.max_oracle_solves`.
    OracleSolveBudgetExceeded {
        /// Solves performed so far.
        used_solves: usize,
        /// Caller-declared oracle solve ceiling.
        max_oracle_solves: usize,
    },
    /// An admissible block failed to compress to `eps` within `max_rank`
    /// (for example, an oscillatory or random full-rank kernel).
    RankCapExceeded {
        /// Row cluster index range `(start, len)` in permuted order.
        row_range: (usize, usize),
        /// Column cluster index range `(start, len)` in permuted order.
        col_range: (usize, usize),
        /// Configured rank cap.
        max_rank: usize,
        /// Estimated relative block residual at the cap.
        residual: f64,
    },
    /// Inverse oracle returned a vector with wrong length or nonfinite entry.
    OracleFailure(&'static str),
    /// Input, output, or workspace slice dimension did not match `dof_count`.
    DimensionMismatch {
        /// Expected DOF dimension.
        expected: usize,
        /// Actual supplied dimension.
        actual: usize,
    },
}

impl core::fmt::Display for HMatrixError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "H-matrix inverse compressor: {self:?}")
    }
}

impl std::error::Error for HMatrixError {}

/// Compiled telemetry and verification certificate emitted on H-matrix build.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HMatrixCertificate {
    /// Total DOF dimension `N`.
    pub dof_count: usize,
    /// Number of stored dense near-field leaf blocks.
    pub dense_blocks: usize,
    /// Number of stored low-rank admissible blocks.
    pub low_rank_blocks: usize,
    /// Maximum retained rank across all low-rank blocks.
    pub max_block_rank: usize,
    /// Mean retained rank across all low-rank blocks (`0.0` if none).
    pub mean_block_rank: f64,
    /// `total_bytes as f64 / dense_equiv_bytes as f64`.
    pub compression_ratio: f64,
    /// Total bytes retained by dense + low-rank numeric payloads and metadata.
    pub total_bytes: usize,
    /// Dense `N x N` `f64` inverse footprint (`N * N * 8` bytes).
    pub dense_equiv_bytes: usize,
    /// Max measured relative error `||G_H b - G b||_2 / ||G b||_2` on
    /// deterministic build-time verification probes.
    pub probe_relative_error: f64,
    /// Total exact inverse oracle solves spent during offline construction.
    pub build_oracle_solves: usize,
}

/// Telemetry returned by [`HMatrixInverse::solve_refined`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RefinedSolveReport {
    /// Relative residual `||b - A x||_2 / ||b||_2` before refinement (after raw `G_H b`).
    pub initial_relative_residual: f64,
    /// Relative residual `||b - A x||_2 / ||b||_2` after refinement.
    pub final_relative_residual: f64,
    /// Number of refinement sweeps actually executed.
    pub refinement_steps: usize,
    /// Whether `final_relative_residual <= target_tol`.
    pub converged: bool,
}

/// Reusable scratch buffers guaranteeing zero heap allocations during
/// [`HMatrixInverse::apply_with_workspace`] and [`HMatrixInverse::solve_refined`].
#[derive(Debug, Clone)]
pub struct HMatrixWorkspace {
    b_perm: Vec<f64>,
    x_perm: Vec<f64>,
    rank_buf: Vec<f64>,
    residual: Vec<f64>,
    corr: Vec<f64>,
}

impl HMatrixWorkspace {
    /// Allocate workspace sized for `dof_count` DOFs and `max_block_rank`.
    #[must_use]
    pub fn new(dof_count: usize, max_block_rank: usize) -> Self {
        Self {
            b_perm: vec![0.0; dof_count],
            x_perm: vec![0.0; dof_count],
            rank_buf: vec![0.0; max_block_rank.max(1)],
            residual: vec![0.0; dof_count],
            corr: vec![0.0; dof_count],
        }
    }

    /// Expected DOF dimension of this workspace.
    #[must_use]
    pub fn dof_count(&self) -> usize {
        self.b_perm.len()
    }
}

#[derive(Debug, Clone)]
struct ClusterNode {
    start: usize,
    len: usize,
    min: [f64; 3],
    max: [f64; 3],
    diam: f64,
    left: Option<usize>,
    right: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DenseBlockKind {
    /// Full `row_len x col_len` row-major block (general or non-mirrored).
    Full,
    /// Strictly upper-triangle off-diagonal block of a symmetric operator;
    /// stored row-major (`row_len x col_len`) and its transpose `(col, row)`
    /// is applied during matvec without duplicating storage.
    SymmetricOffDiag,
    /// Diagonal block (`row_len == col_len`) of a symmetric operator; stored
    /// as packed row-major upper triangle (`m * (m + 1) / 2` entries), halving
    /// diagonal leaf storage with zero approximation loss.
    SymmetricDiag,
}

#[derive(Debug, Clone, Copy)]
struct DenseBlockMeta {
    row_start: u32,
    row_len: u32,
    col_start: u32,
    col_len: u32,
    offset: u32,
    kind: DenseBlockKind,
}

#[derive(Debug, Clone, Copy)]
struct LowRankBlockMeta {
    row_start: u32,
    row_len: u32,
    col_start: u32,
    col_len: u32,
    rank: u32,
    u_offset: u32,
    v_offset: u32,
    symmetric_mirror: bool,
}

#[derive(Debug, Clone, Copy)]
enum BlockSpec {
    Dense {
        row_cluster: usize,
        col_cluster: usize,
        symmetric_mirror: bool,
    },
    LowRank {
        row_cluster: usize,
        col_cluster: usize,
        symmetric_mirror: bool,
    },
}

/// Compiled pure-Rust Hierarchical Matrix approximation `G_H ≈ A^{-1}`.
#[derive(Debug, Clone)]
pub struct HMatrixInverse {
    dof_count: usize,
    symmetric: bool,
    /// `perm[p]` = original DOF index stored at permuted slot `p`.
    perm: Vec<u32>,
    /// Flat row-major payload of all dense near-field blocks.
    dense_data: Vec<f64>,
    dense_blocks: Vec<DenseBlockMeta>,
    /// Flat column-major payload of all low-rank `U` factors (`rank` columns of `row_len`).
    lr_u: Vec<f64>,
    /// Flat column-major payload of all low-rank `V` factors (`rank` columns of `col_len`).
    lr_v: Vec<f64>,
    lr_blocks: Vec<LowRankBlockMeta>,
    certificate: HMatrixCertificate,
}

impl HMatrixInverse {
    /// Build a symmetric H-matrix inverse `G_H ≈ A^{-1}` exploiting
    /// `G_{YX} = G_{XY}^T` (halving storage and offline oracle solves).
    ///
    /// `apply_inv` maps an input RHS slice `rhs` (`len == coords.len()`) into
    /// `out` (`len == coords.len()`) such that `A * out = rhs`.
    ///
    /// # Errors
    /// Returns [`HMatrixError`] if coordinates or budget are invalid, an oracle
    /// solve fails or exceeds budget, storage exceeds `budget.max_bytes`, or an
    /// admissible block fails to compress within `budget.max_rank`.
    pub fn build_symmetric<F>(
        coords: &[[f64; 3]],
        budget: HMatrixBuildBudget,
        mut apply_inv: F,
    ) -> Result<(Self, HMatrixCertificate), HMatrixError>
    where
        F: FnMut(&[f64], &mut [f64]) -> Result<(), &'static str>,
    {
        Self::build_impl(coords, true, budget, &mut apply_inv, None)
    }

    /// Build a general (possibly nonsymmetric) H-matrix inverse `G_H ≈ A^{-1}`.
    ///
    /// `apply_inv` solves `A x = b` (yielding columns of `G = A^{-1}`);
    /// `apply_inv_transpose` solves `A^T y = b` (yielding rows of `G = A^{-1}`).
    ///
    /// # Errors
    /// Returns [`HMatrixError`] on invalid inputs, budget exhaustion, oracle
    /// refusal, or rank-cap exceedance.
    pub fn build_general<F, Ft>(
        coords: &[[f64; 3]],
        budget: HMatrixBuildBudget,
        mut apply_inv: F,
        mut apply_inv_transpose: Ft,
    ) -> Result<(Self, HMatrixCertificate), HMatrixError>
    where
        F: FnMut(&[f64], &mut [f64]) -> Result<(), &'static str>,
        Ft: FnMut(&[f64], &mut [f64]) -> Result<(), &'static str>,
    {
        Self::build_impl(
            coords,
            false,
            budget,
            &mut apply_inv,
            Some(&mut apply_inv_transpose),
        )
    }

    #[allow(clippy::too_many_lines)]
    fn build_impl(
        coords: &[[f64; 3]],
        symmetric: bool,
        budget: HMatrixBuildBudget,
        apply_inv: &mut dyn FnMut(&[f64], &mut [f64]) -> Result<(), &'static str>,
        mut apply_inv_t: Option<&mut dyn FnMut(&[f64], &mut [f64]) -> Result<(), &'static str>>,
    ) -> Result<(Self, HMatrixCertificate), HMatrixError> {
        let n = coords.len();
        if n == 0 {
            return Err(HMatrixError::EmptySystem);
        }
        if u32::try_from(n).is_err() {
            return Err(HMatrixError::InvalidBudget("dof_count exceeds u32::MAX"));
        }
        validate_budget(budget)?;
        for (dof, c) in coords.iter().enumerate() {
            if !c[0].is_finite() || !c[1].is_finite() || !c[2].is_finite() {
                return Err(HMatrixError::NonFiniteCoordinate { dof });
            }
        }

        // 1. Build deterministic spatial bisection cluster tree.
        let mut perm: Vec<usize> = (0..n).collect();
        let mut clusters: Vec<ClusterNode> = Vec::new();
        let root = build_cluster_tree(coords, &mut perm, 0, n, budget.leaf_size, &mut clusters);

        // 2. Partition block cluster tree by spatial admissibility.
        let mut specs: Vec<BlockSpec> = Vec::new();
        partition_block_tree(
            &clusters,
            root,
            root,
            symmetric,
            budget.eta,
            budget.min_lr_size,
            &mut specs,
        );

        let mut dense_specs: Vec<(usize, usize, bool)> = Vec::new();
        let mut lr_specs: Vec<(usize, usize, bool)> = Vec::new();
        for spec in specs {
            match spec {
                BlockSpec::Dense {
                    row_cluster,
                    col_cluster,
                    symmetric_mirror,
                } => dense_specs.push((row_cluster, col_cluster, symmetric_mirror)),
                BlockSpec::LowRank {
                    row_cluster,
                    col_cluster,
                    symmetric_mirror,
                } => lr_specs.push((row_cluster, col_cluster, symmetric_mirror)),
            }
        }

        let base_overhead_bytes = n
            .saturating_mul(core::mem::size_of::<u32>())
            .saturating_add(
                dense_specs
                    .len()
                    .saturating_mul(core::mem::size_of::<DenseBlockMeta>()),
            );
        let mut running_bytes = base_overhead_bytes;

        // Pre-allocate flat dense buffer and check byte budget upfront.
        let mut dense_blocks: Vec<DenseBlockMeta> = Vec::with_capacity(dense_specs.len());
        let mut dense_total_elems: usize = 0;
        for &(rc, cc, mirror) in &dense_specs {
            let r = &clusters[rc];
            let c = &clusters[cc];
            let kind = if symmetric && rc == cc {
                DenseBlockKind::SymmetricDiag
            } else if mirror {
                DenseBlockKind::SymmetricOffDiag
            } else {
                DenseBlockKind::Full
            };
            let block_elems = if kind == DenseBlockKind::SymmetricDiag {
                r.len
                    .checked_mul(r.len.saturating_add(1))
                    .map(|v| v / 2)
                    .ok_or(HMatrixError::BudgetExceeded {
                        required_bytes: usize::MAX,
                        max_bytes: budget.max_bytes,
                    })?
            } else {
                r.len.checked_mul(c.len).ok_or(HMatrixError::BudgetExceeded {
                    required_bytes: usize::MAX,
                    max_bytes: budget.max_bytes,
                })?
            };
            let block_bytes = block_elems
                .checked_mul(core::mem::size_of::<f64>())
                .ok_or(HMatrixError::BudgetExceeded {
                    required_bytes: usize::MAX,
                    max_bytes: budget.max_bytes,
                })?;
            let next_bytes = running_bytes
                .checked_add(block_bytes)
                .ok_or(HMatrixError::BudgetExceeded {
                    required_bytes: usize::MAX,
                    max_bytes: budget.max_bytes,
                })?;
            if next_bytes > budget.max_bytes {
                return Err(HMatrixError::BudgetExceeded {
                    required_bytes: next_bytes,
                    max_bytes: budget.max_bytes,
                });
            }
            running_bytes = next_bytes;
            let offset_u32 = u32::try_from(dense_total_elems).map_err(|_| {
                HMatrixError::BudgetExceeded {
                    required_bytes: usize::MAX,
                    max_bytes: budget.max_bytes,
                }
            })?;
            dense_blocks.push(DenseBlockMeta {
                row_start: r.start as u32,
                row_len: r.len as u32,
                col_start: c.start as u32,
                col_len: c.len as u32,
                offset: offset_u32,
                kind,
            });
            dense_total_elems = dense_total_elems
                .checked_add(block_elems)
                .ok_or(HMatrixError::BudgetExceeded {
                    required_bytes: usize::MAX,
                    max_bytes: budget.max_bytes,
                })?;
        }
        let mut dense_data = vec![0.0_f64; dense_total_elems];

        // Track bounded column/row caches to avoid redundant oracle solves while
        // keeping transient build memory small.
        let max_cache_cols = {
            let col_bytes = n.saturating_mul(core::mem::size_of::<f64>()).max(1);
            (budget.max_bytes / 4 / col_bytes).clamp(4, 512).min(n)
        };
        let mut col_cache = ColumnRingCache::new(max_cache_cols);
        let mut row_cache = ColumnRingCache::new(if symmetric { 0 } else { max_cache_cols });
        let mut oracle_solves: usize = 0;
        let mut rhs_buf = vec![0.0_f64; n];
        let mut col_buf = vec![0.0_f64; n];

        // 3. Phase A: Fill ALL dense blocks by streaming each column DOF once!
        //    Group dense block indices by column start..end.
        let mut dense_by_col: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (bi, meta) in dense_blocks.iter().enumerate() {
            let col_start = meta.col_start as usize;
            let col_len = meta.col_len as usize;
            for col_p in col_start..(col_start + col_len) {
                dense_by_col[col_p].push(bi);
            }
        }
        for (col_p, touching_blocks) in dense_by_col.iter().enumerate() {
            if touching_blocks.is_empty() {
                continue;
            }
            let orig_col = perm[col_p];
            solve_unit_column(
                orig_col,
                &mut rhs_buf,
                &mut col_buf,
                apply_inv,
                &mut oracle_solves,
                budget.max_oracle_solves,
            )?;
            for &bi in touching_blocks {
                let meta = dense_blocks[bi];
                let row_start = meta.row_start as usize;
                let row_len = meta.row_len as usize;
                let col_start = meta.col_start as usize;
                let col_len = meta.col_len as usize;
                let local_c = col_p - col_start;
                let base = meta.offset as usize;
                if meta.kind == DenseBlockKind::SymmetricDiag {
                    for local_r in 0..=local_c {
                        let orig_row = perm[row_start + local_r];
                        let tri_idx =
                            local_r * (2 * row_len - local_r + 1) / 2 + (local_c - local_r);
                        dense_data[base + tri_idx] = col_buf[orig_row];
                    }
                } else {
                    for local_r in 0..row_len {
                        let orig_row = perm[row_start + local_r];
                        dense_data[base + local_r * col_len + local_c] = col_buf[orig_row];
                    }
                }
            }
            // Seed the bounded cache with a subset of columns to accelerate Phase B.
            if col_cache.len() < col_cache.capacity() {
                col_cache.insert(orig_col, col_buf.clone());
            }
        }

        // 4. Phase B: Compress admissible blocks via pivoted ACA+ + one-sided Jacobi SVD.
        let mut lr_u: Vec<f64> = Vec::new();
        let mut lr_v: Vec<f64> = Vec::new();
        let mut lr_blocks: Vec<LowRankBlockMeta> = Vec::with_capacity(lr_specs.len());
        let mut max_block_rank: usize = 0;
        let mut rank_sum: usize = 0;
        let mut rng_state = budget.seed ^ 0xA5A5_5A5A_1234_5678;

        for &(rc, cc, mirror) in &lr_specs {
            let r_node = &clusters[rc];
            let c_node = &clusters[cc];
            let row_slice = &perm[r_node.start..r_node.start + r_node.len];
            let col_slice = &perm[c_node.start..c_node.start + c_node.len];

            let aca_res = compress_block_aca_plus_svd(
                row_slice,
                col_slice,
                symmetric,
                budget,
                &mut rng_state,
                &mut rhs_buf,
                &mut col_cache,
                &mut row_cache,
                apply_inv,
                &mut apply_inv_t,
                &mut oracle_solves,
            );

            match aca_res {
                Ok(CompressedBlock {
                    u_cols,
                    v_cols,
                    rank,
                }) => {
                    // If dense is actually smaller than U+V, store dense instead!
                    let lr_elems = rank.saturating_mul(r_node.len + c_node.len);
                    let dense_elems = r_node.len.saturating_mul(c_node.len);
                    if rank > 0 && lr_elems >= dense_elems {
                        let block_bytes = dense_elems
                            .saturating_mul(core::mem::size_of::<f64>())
                            .saturating_add(core::mem::size_of::<DenseBlockMeta>());
                        let next_bytes = running_bytes.saturating_add(block_bytes);
                        if next_bytes > budget.max_bytes {
                            return Err(HMatrixError::BudgetExceeded {
                                required_bytes: next_bytes,
                                max_bytes: budget.max_bytes,
                            });
                        }
                        running_bytes = next_bytes;
                        let offset = dense_data.len();
                        dense_data.resize(offset + dense_elems, 0.0);
                        for k in 0..rank {
                            for i in 0..r_node.len {
                                let uik = u_cols[k][i];
                                if uik != 0.0 {
                                    let row_base = offset + i * c_node.len;
                                    for j in 0..c_node.len {
                                        dense_data[row_base + j] += uik * v_cols[k][j];
                                    }
                                }
                            }
                        }
                        let offset_u32 = u32::try_from(offset).map_err(|_| {
                            HMatrixError::BudgetExceeded {
                                required_bytes: usize::MAX,
                                max_bytes: budget.max_bytes,
                            }
                        })?;
                        dense_blocks.push(DenseBlockMeta {
                            row_start: r_node.start as u32,
                            row_len: r_node.len as u32,
                            col_start: c_node.start as u32,
                            col_len: c_node.len as u32,
                            offset: offset_u32,
                            kind: if mirror {
                                DenseBlockKind::SymmetricOffDiag
                            } else {
                                DenseBlockKind::Full
                            },
                        });
                    } else {
                        let block_bytes = lr_elems
                            .saturating_mul(core::mem::size_of::<f64>())
                            .saturating_add(core::mem::size_of::<LowRankBlockMeta>());
                        let next_bytes = running_bytes.saturating_add(block_bytes);
                        if next_bytes > budget.max_bytes {
                            return Err(HMatrixError::BudgetExceeded {
                                required_bytes: next_bytes,
                                max_bytes: budget.max_bytes,
                            });
                        }
                        running_bytes = next_bytes;
                        let u_offset = u32::try_from(lr_u.len()).map_err(|_| {
                            HMatrixError::BudgetExceeded {
                                required_bytes: usize::MAX,
                                max_bytes: budget.max_bytes,
                            }
                        })?;
                        let v_offset = u32::try_from(lr_v.len()).map_err(|_| {
                            HMatrixError::BudgetExceeded {
                                required_bytes: usize::MAX,
                                max_bytes: budget.max_bytes,
                            }
                        })?;
                        for col in &u_cols {
                            lr_u.extend_from_slice(col);
                        }
                        for col in &v_cols {
                            lr_v.extend_from_slice(col);
                        }
                        lr_blocks.push(LowRankBlockMeta {
                            row_start: r_node.start as u32,
                            row_len: r_node.len as u32,
                            col_start: c_node.start as u32,
                            col_len: c_node.len as u32,
                            rank: rank as u32,
                            u_offset,
                            v_offset,
                            symmetric_mirror: mirror,
                        });
                        max_block_rank = max_block_rank.max(rank);
                        rank_sum = rank_sum.saturating_add(rank);
                    }
                }
                Err(HMatrixError::RankCapExceeded {
                    row_range,
                    col_range,
                    max_rank,
                    residual,
                }) if budget.allow_dense_demotion => {
                    let dense_elems = r_node.len.saturating_mul(c_node.len);
                    let block_bytes = dense_elems
                        .saturating_mul(core::mem::size_of::<f64>())
                        .saturating_add(core::mem::size_of::<DenseBlockMeta>());
                    let next_bytes = running_bytes.saturating_add(block_bytes);
                    if next_bytes > budget.max_bytes {
                        let _ = (row_range, col_range, max_rank, residual);
                        return Err(HMatrixError::BudgetExceeded {
                            required_bytes: next_bytes,
                            max_bytes: budget.max_bytes,
                        });
                    }
                    running_bytes = next_bytes;
                    let offset = dense_data.len();
                    dense_data.resize(offset + dense_elems, 0.0);
                    for (local_c, &orig_c) in col_slice.iter().enumerate() {
                        let full_col = fetch_column(
                            orig_c,
                            &mut rhs_buf,
                            &mut col_cache,
                            apply_inv,
                            &mut oracle_solves,
                            budget.max_oracle_solves,
                        )?;
                        for (local_r, &orig_r) in row_slice.iter().enumerate() {
                            dense_data[offset + local_r * c_node.len + local_c] = full_col[orig_r];
                        }
                    }
                    let offset_u32 = u32::try_from(offset).map_err(|_| {
                        HMatrixError::BudgetExceeded {
                            required_bytes: usize::MAX,
                            max_bytes: budget.max_bytes,
                        }
                    })?;
                    dense_blocks.push(DenseBlockMeta {
                        row_start: r_node.start as u32,
                        row_len: r_node.len as u32,
                        col_start: c_node.start as u32,
                        col_len: c_node.len as u32,
                        offset: offset_u32,
                        kind: if mirror {
                            DenseBlockKind::SymmetricOffDiag
                        } else {
                            DenseBlockKind::Full
                        },
                    });
                }
                Err(err) => return Err(err),
            }
        }

        let dense_equiv_bytes = n
            .saturating_mul(n)
            .saturating_mul(core::mem::size_of::<f64>());
        let total_bytes = perm
            .len()
            .saturating_mul(core::mem::size_of::<u32>())
            .saturating_add(
                dense_data
                    .len()
                    .saturating_mul(core::mem::size_of::<f64>()),
            )
            .saturating_add(
                dense_blocks
                    .len()
                    .saturating_mul(core::mem::size_of::<DenseBlockMeta>()),
            )
            .saturating_add(lr_u.len().saturating_mul(core::mem::size_of::<f64>()))
            .saturating_add(lr_v.len().saturating_mul(core::mem::size_of::<f64>()))
            .saturating_add(
                lr_blocks
                    .len()
                    .saturating_mul(core::mem::size_of::<LowRankBlockMeta>()),
            );
        if total_bytes > budget.max_bytes {
            return Err(HMatrixError::BudgetExceeded {
                required_bytes: total_bytes,
                max_bytes: budget.max_bytes,
            });
        }

        let mean_block_rank = if lr_blocks.is_empty() {
            0.0
        } else {
            rank_sum as f64 / lr_blocks.len() as f64
        };
        let compression_ratio = if dense_equiv_bytes == 0 {
            0.0
        } else {
            total_bytes as f64 / dense_equiv_bytes as f64
        };

        let perm_u32: Vec<u32> = perm.into_iter().map(|i| i as u32).collect();
        let mut hmat = Self {
            dof_count: n,
            symmetric,
            perm: perm_u32,
            dense_data,
            dense_blocks,
            lr_u,
            lr_v,
            lr_blocks,
            certificate: HMatrixCertificate {
                dof_count: n,
                dense_blocks: 0,
                low_rank_blocks: 0,
                max_block_rank,
                mean_block_rank,
                compression_ratio,
                total_bytes,
                dense_equiv_bytes,
                probe_relative_error: 0.0,
                build_oracle_solves: oracle_solves,
            },
        };

        // 5. Honest build-time verification probes (smooth + Rademacher).
        let mut ws = hmat.new_workspace();
        let mut probe_err = 0.0_f64;
        let mut probe_exact = vec![0.0_f64; n];
        let mut probe_approx = vec![0.0_f64; n];
        let mut probe_rhs = vec![0.0_f64; n];

        let mut probes_run = 0usize;
        if oracle_solves + 2 <= budget.max_oracle_solves {
            // Probe 0: smooth spatial load
            for (i, c) in coords.iter().enumerate() {
                probe_rhs[i] = 1.0 + 0.5 * c[0] - 0.25 * c[1] + 0.125 * c[2];
            }
            apply_inv(&probe_rhs, &mut probe_exact).map_err(HMatrixError::OracleFailure)?;
            oracle_solves += 1;
            if probe_exact.iter().any(|v| !v.is_finite()) {
                return Err(HMatrixError::OracleFailure(
                    "oracle returned nonfinite value on verification probe",
                ));
            }
            hmat.apply_with_workspace(&probe_rhs, &mut probe_approx, &mut ws)?;
            probe_err = probe_err.max(rel_diff_l2(&probe_approx, &probe_exact));
            probes_run += 1;

            // Probe 1: deterministic SplitMix64 Rademacher load
            let mut pstate = budget.seed ^ 0x5052_4F42_455F_3031;
            for v in &mut probe_rhs {
                *v = if (splitmix64(&mut pstate) & 1) == 0 {
                    1.0
                } else {
                    -1.0
                };
            }
            apply_inv(&probe_rhs, &mut probe_exact).map_err(HMatrixError::OracleFailure)?;
            oracle_solves += 1;
            if probe_exact.iter().any(|v| !v.is_finite()) {
                return Err(HMatrixError::OracleFailure(
                    "oracle returned nonfinite value on Rademacher probe",
                ));
            }
            hmat.apply_with_workspace(&probe_rhs, &mut probe_approx, &mut ws)?;
            probe_err = probe_err.max(rel_diff_l2(&probe_approx, &probe_exact));
            probes_run += 1;
        }
        if probes_run == 0 {
            // Fall back to zero-extra-solve check over cached unit columns.
            for (orig_col, exact_col) in col_cache.iter().take(2) {
                probe_rhs.fill(0.0);
                probe_rhs[orig_col] = 1.0;
                hmat.apply_with_workspace(&probe_rhs, &mut probe_approx, &mut ws)?;
                probe_err = probe_err.max(rel_diff_l2(&probe_approx, exact_col));
            }
        }

        let cert = HMatrixCertificate {
            dof_count: n,
            dense_blocks: hmat.dense_blocks.len(),
            low_rank_blocks: hmat.lr_blocks.len(),
            max_block_rank,
            mean_block_rank,
            compression_ratio,
            total_bytes,
            dense_equiv_bytes,
            probe_relative_error: probe_err,
            build_oracle_solves: oracle_solves,
        };
        hmat.certificate = cert;
        Ok((hmat, cert))
    }

    /// Allocate a reusable [`HMatrixWorkspace`] for zero-allocation hot solves.
    #[must_use]
    pub fn new_workspace(&self) -> HMatrixWorkspace {
        HMatrixWorkspace::new(self.dof_count, self.certificate.max_block_rank)
    }

    /// Compiled build certificate and memory/rank telemetry.
    #[must_use]
    pub fn certificate(&self) -> HMatrixCertificate {
        self.certificate
    }

    /// Total DOF dimension `N`.
    #[must_use]
    pub fn dof_count(&self) -> usize {
        self.dof_count
    }

    /// Whether the operator was compressed using symmetric upper-triangle storage.
    #[must_use]
    pub fn is_symmetric(&self) -> bool {
        self.symmetric
    }

    /// Evaluate `x = G_H * b` with ZERO heap allocations using pre-allocated `ws`.
    ///
    /// # Errors
    /// Returns [`HMatrixError::DimensionMismatch`] if `b`, `x`, or `ws` do not
    /// match [`Self::dof_count`].
    pub fn apply_with_workspace(
        &self,
        b: &[f64],
        x: &mut [f64],
        ws: &mut HMatrixWorkspace,
    ) -> Result<(), HMatrixError> {
        let n = self.dof_count;
        if b.len() != n {
            return Err(HMatrixError::DimensionMismatch {
                expected: n,
                actual: b.len(),
            });
        }
        if x.len() != n {
            return Err(HMatrixError::DimensionMismatch {
                expected: n,
                actual: x.len(),
            });
        }
        if ws.b_perm.len() != n || ws.x_perm.len() != n {
            return Err(HMatrixError::DimensionMismatch {
                expected: n,
                actual: ws.b_perm.len(),
            });
        }
        if ws.rank_buf.len() < self.certificate.max_block_rank {
            return Err(HMatrixError::DimensionMismatch {
                expected: self.certificate.max_block_rank,
                actual: ws.rank_buf.len(),
            });
        }

        self.apply_raw_slices(b, x, &mut ws.b_perm, &mut ws.x_perm, &mut ws.rank_buf);
        Ok(())
    }

    /// Solve `A x = b` via `x_0 = G_H b` followed by up to `max_refine_steps`
    /// zero-allocation iterative refinement sweeps `r = b - A x; x += G_H r`
    /// until `||b - A x||_2 / ||b||_2 <= target_tol`.
    ///
    /// # Errors
    /// Returns [`HMatrixError::DimensionMismatch`] on mismatched slice/operator sizes.
    pub fn solve_refined<A: LinearOp>(
        &self,
        op_a: &A,
        b: &[f64],
        x: &mut [f64],
        ws: &mut HMatrixWorkspace,
        max_refine_steps: usize,
        target_tol: f64,
    ) -> Result<RefinedSolveReport, HMatrixError> {
        let n = self.dof_count;
        if op_a.n() != n {
            return Err(HMatrixError::DimensionMismatch {
                expected: n,
                actual: op_a.n(),
            });
        }
        if ws.residual.len() != n || ws.corr.len() != n {
            return Err(HMatrixError::DimensionMismatch {
                expected: n,
                actual: ws.residual.len(),
            });
        }
        let b_norm = norm2(b);
        if b_norm == 0.0 {
            x.fill(0.0);
            return Ok(RefinedSolveReport {
                initial_relative_residual: 0.0,
                final_relative_residual: 0.0,
                refinement_steps: 0,
                converged: true,
            });
        }

        self.apply_with_workspace(b, x, ws)?;

        // Compute initial residual r = b - A x into ws.residual.
        op_a.apply(x, &mut ws.residual);
        for (ri, &bi) in ws.residual.iter_mut().zip(b) {
            *ri = bi - *ri;
        }
        let initial_rel = norm2(&ws.residual) / b_norm;
        let mut current_rel = initial_rel;
        let mut steps = 0usize;

        while steps < max_refine_steps && current_rel > target_tol {
            // Apply G_H to ws.residual into ws.corr (disjoint borrows of ws fields).
            self.apply_raw_slices(
                &ws.residual,
                &mut ws.corr,
                &mut ws.b_perm,
                &mut ws.x_perm,
                &mut ws.rank_buf,
            );
            for (xi, &ci) in x.iter_mut().zip(&ws.corr) {
                *xi += ci;
            }
            steps += 1;
            op_a.apply(x, &mut ws.residual);
            for (ri, &bi) in ws.residual.iter_mut().zip(b) {
                *ri = bi - *ri;
            }
            current_rel = norm2(&ws.residual) / b_norm;
        }

        Ok(RefinedSolveReport {
            initial_relative_residual: initial_rel,
            final_relative_residual: current_rel,
            refinement_steps: steps,
            converged: current_rel.is_finite() && current_rel <= target_tol,
        })
    }

    fn apply_raw_slices(
        &self,
        b: &[f64],
        x: &mut [f64],
        b_perm: &mut [f64],
        x_perm: &mut [f64],
        rank_buf: &mut [f64],
    ) {
        for (p, &orig) in self.perm.iter().enumerate() {
            b_perm[p] = b[orig as usize];
        }
        x_perm.fill(0.0);

        for blk in &self.dense_blocks {
            let row_start = blk.row_start as usize;
            let row_len = blk.row_len as usize;
            let col_start = blk.col_start as usize;
            let col_len = blk.col_len as usize;
            let base = blk.offset as usize;
            match blk.kind {
                DenseBlockKind::SymmetricDiag => {
                    let b_blk = &b_perm[row_start..row_start + row_len];
                    let x_blk = &mut x_perm[row_start..row_start + row_len];
                    let mut cursor = base;
                    for r in 0..row_len {
                        let br = b_blk[r];
                        let mut acc = self.dense_data[cursor] * br;
                        cursor += 1;
                        for c in (r + 1)..row_len {
                            let a = self.dense_data[cursor];
                            cursor += 1;
                            acc += a * b_blk[c];
                            x_blk[c] += a * br;
                        }
                        x_blk[r] += acc;
                    }
                }
                DenseBlockKind::Full | DenseBlockKind::SymmetricOffDiag => {
                    let b_col = &b_perm[col_start..col_start + col_len];
                    let x_row = &mut x_perm[row_start..row_start + row_len];
                    let data = &self.dense_data[base..base + row_len * col_len];
                    for r in 0..row_len {
                        let row_slice = &data[r * col_len..(r + 1) * col_len];
                        let mut acc = 0.0_f64;
                        for (&a, &bv) in row_slice.iter().zip(b_col) {
                            acc += a * bv;
                        }
                        x_row[r] += acc;
                    }
                    if blk.kind == DenseBlockKind::SymmetricOffDiag {
                        let b_row = &b_perm[row_start..row_start + row_len];
                        let x_col = &mut x_perm[col_start..col_start + col_len];
                        for r in 0..row_len {
                            let br = b_row[r];
                            if br != 0.0 {
                                let row_slice = &data[r * col_len..(r + 1) * col_len];
                                for (xc, &a) in x_col.iter_mut().zip(row_slice) {
                                    *xc += a * br;
                                }
                            }
                        }
                    }
                }
            }
        }

        for blk in &self.lr_blocks {
            let rank = blk.rank as usize;
            if rank == 0 {
                continue;
            }
            let row_start = blk.row_start as usize;
            let row_len = blk.row_len as usize;
            let col_start = blk.col_start as usize;
            let col_len = blk.col_len as usize;
            let u_base = blk.u_offset as usize;
            let v_base = blk.v_offset as usize;
            let b_col = &b_perm[col_start..col_start + col_len];
            let t = &mut rank_buf[..rank];
            for (k, tk) in t.iter_mut().enumerate() {
                let v_col = &self.lr_v[v_base + k * col_len..v_base + (k + 1) * col_len];
                let mut acc = 0.0_f64;
                for (&vj, &bj) in v_col.iter().zip(b_col) {
                    acc += vj * bj;
                }
                *tk = acc;
            }
            let x_row = &mut x_perm[row_start..row_start + row_len];
            for (k, &tk) in t.iter().enumerate() {
                if tk != 0.0 {
                    let u_col = &self.lr_u[u_base + k * row_len..u_base + (k + 1) * row_len];
                    for (xr, &ui) in x_row.iter_mut().zip(u_col) {
                        *xr += tk * ui;
                    }
                }
            }
            if blk.symmetric_mirror {
                let b_row = &b_perm[row_start..row_start + row_len];
                for (k, tk) in t.iter_mut().enumerate() {
                    let u_col = &self.lr_u[u_base + k * row_len..u_base + (k + 1) * row_len];
                    let mut acc = 0.0_f64;
                    for (&ui, &bi) in u_col.iter().zip(b_row) {
                        acc += ui * bi;
                    }
                    *tk = acc;
                }
                let x_col = &mut x_perm[col_start..col_start + col_len];
                for (k, &tk) in t.iter().enumerate() {
                    if tk != 0.0 {
                        let v_col = &self.lr_v[v_base + k * col_len..v_base + (k + 1) * col_len];
                        for (xc, &vj) in x_col.iter_mut().zip(v_col) {
                            *xc += tk * vj;
                        }
                    }
                }
            }
        }

        for (p, &orig) in self.perm.iter().enumerate() {
            x[orig as usize] = x_perm[p];
        }
    }
}

impl Precond for HMatrixInverse {
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        assert_eq!(r.len(), self.dof_count, "HMatrixInverse input length mismatch");
        assert_eq!(z.len(), self.dof_count, "HMatrixInverse output length mismatch");
        let mut b_perm = vec![0.0_f64; self.dof_count];
        let mut x_perm = vec![0.0_f64; self.dof_count];
        let mut rank_buf = [0.0_f64; MAX_HMATRIX_BLOCK_RANK];
        self.apply_raw_slices(r, z, &mut b_perm, &mut x_perm, &mut rank_buf);
    }
}

// ---------------------------------------------------------------------------
// Cluster tree & admissibility partition
// ---------------------------------------------------------------------------

fn validate_budget(budget: HMatrixBuildBudget) -> Result<(), HMatrixError> {
    if !budget.eta.is_finite() || budget.eta <= 0.0 {
        return Err(HMatrixError::InvalidBudget("eta must be finite and > 0"));
    }
    if !budget.eps.is_finite() || budget.eps <= 0.0 || budget.eps >= 1.0 {
        return Err(HMatrixError::InvalidBudget("eps must lie in (0, 1)"));
    }
    if budget.leaf_size < 4 {
        return Err(HMatrixError::InvalidBudget("leaf_size must be >= 4"));
    }
    if budget.min_lr_size < 4 {
        return Err(HMatrixError::InvalidBudget("min_lr_size must be >= 4"));
    }
    if budget.max_rank == 0 || budget.max_rank > MAX_HMATRIX_BLOCK_RANK {
        return Err(HMatrixError::InvalidBudget(
            "max_rank must lie in 1..=MAX_HMATRIX_BLOCK_RANK",
        ));
    }
    if budget.max_bytes == 0 {
        return Err(HMatrixError::InvalidBudget("max_bytes must be > 0"));
    }
    if budget.max_oracle_solves == 0 {
        return Err(HMatrixError::InvalidBudget("max_oracle_solves must be > 0"));
    }
    Ok(())
}

fn build_cluster_tree(
    coords: &[[f64; 3]],
    perm: &mut [usize],
    start: usize,
    len: usize,
    leaf_size: usize,
    out: &mut Vec<ClusterNode>,
) -> usize {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for &idx in &perm[start..start + len] {
        let p = coords[idx];
        for axis in 0..3 {
            if p[axis] < min[axis] {
                min[axis] = p[axis];
            }
            if p[axis] > max[axis] {
                max[axis] = p[axis];
            }
        }
    }
    let dx = max[0] - min[0];
    let dy = max[1] - min[1];
    let dz = max[2] - min[2];
    let diam = fs_math::det::sqrt(dx * dx + dy * dy + dz * dz);

    let node_id = out.len();
    out.push(ClusterNode {
        start,
        len,
        min,
        max,
        diam,
        left: None,
        right: None,
    });

    if len <= leaf_size {
        return node_id;
    }

    // Longest bounding-box axis with deterministic tie-break (0 -> 1 -> 2).
    let extents = [dx, dy, dz];
    let mut axis = 0usize;
    if extents[1] > extents[axis] {
        axis = 1;
    }
    if extents[2] > extents[axis] {
        axis = 2;
    }

    // Sort slice deterministically by coordinate on chosen axis, breaking ties by DOF index.
    let slice = &mut perm[start..start + len];
    slice.sort_by(|&a, &b| {
        coords[a][axis]
            .total_cmp(&coords[b][axis])
            .then_with(|| a.cmp(&b))
    });

    // Split at geometric midpoint; fall back to balanced median if skewed/degenerate.
    let mid_coord = 0.5 * (min[axis] + max[axis]);
    let mut split = slice.partition_point(|&idx| coords[idx][axis] <= mid_coord);
    let min_side = (len / 10).max(1);
    if split < min_side || len - split < min_side {
        split = len / 2;
    }

    let left = build_cluster_tree(coords, perm, start, split, leaf_size, out);
    let right = build_cluster_tree(coords, perm, start + split, len - split, leaf_size, out);
    out[node_id].left = Some(left);
    out[node_id].right = Some(right);
    node_id
}

fn box_distance(a: &ClusterNode, b: &ClusterNode) -> f64 {
    let mut sq = 0.0_f64;
    for axis in 0..3 {
        let gap = if a.max[axis] < b.min[axis] {
            b.min[axis] - a.max[axis]
        } else if b.max[axis] < a.min[axis] {
            a.min[axis] - b.max[axis]
        } else {
            0.0
        };
        sq += gap * gap;
    }
    fs_math::det::sqrt(sq)
}

fn partition_block_tree(
    clusters: &[ClusterNode],
    rc: usize,
    cc: usize,
    symmetric: bool,
    eta: f64,
    min_lr_size: usize,
    out: &mut Vec<BlockSpec>,
) {
    let r = &clusters[rc];
    let c = &clusters[cc];
    // For symmetric operators, skip strictly lower-triangle blocks; upper
    // triangle blocks carry `symmetric_mirror = true` when `rc != cc`.
    if symmetric && r.start > c.start {
        return;
    }
    let mirror = symmetric && rc != cc;

    if rc != cc && r.len.min(c.len) >= min_lr_size {
        let dist = box_distance(r, c);
        if dist > 0.0 && r.diam.min(c.diam) <= eta * dist {
            out.push(BlockSpec::LowRank {
                row_cluster: rc,
                col_cluster: cc,
                symmetric_mirror: mirror,
            });
            return;
        }
    }

    match (r.left, r.right, c.left, c.right) {
        (Some(rl), Some(rr), Some(cl), Some(cr)) => {
            if rc == cc {
                partition_block_tree(clusters, rl, rl, symmetric, eta, min_lr_size, out);
                partition_block_tree(clusters, rl, rr, symmetric, eta, min_lr_size, out);
                if !symmetric {
                    partition_block_tree(clusters, rr, rl, symmetric, eta, min_lr_size, out);
                }
                partition_block_tree(clusters, rr, rr, symmetric, eta, min_lr_size, out);
            } else {
                partition_block_tree(clusters, rl, cl, symmetric, eta, min_lr_size, out);
                partition_block_tree(clusters, rl, cr, symmetric, eta, min_lr_size, out);
                partition_block_tree(clusters, rr, cl, symmetric, eta, min_lr_size, out);
                partition_block_tree(clusters, rr, cr, symmetric, eta, min_lr_size, out);
            }
        }
        (Some(rl), Some(rr), None, None) if r.len > c.len && r.diam > c.diam => {
            partition_block_tree(clusters, rl, cc, symmetric, eta, min_lr_size, out);
            partition_block_tree(clusters, rr, cc, symmetric, eta, min_lr_size, out);
        }
        (None, None, Some(cl), Some(cr)) if c.len > r.len && c.diam > r.diam => {
            partition_block_tree(clusters, rc, cl, symmetric, eta, min_lr_size, out);
            partition_block_tree(clusters, rc, cr, symmetric, eta, min_lr_size, out);
        }
        _ => {
            out.push(BlockSpec::Dense {
                row_cluster: rc,
                col_cluster: cc,
                symmetric_mirror: mirror,
            });
        }
    }
}

// ---------------------------------------------------------------------------
// Bounded oracle cache & Pivoted ACA+ + One-Sided Jacobi SVD recompression
// ---------------------------------------------------------------------------

struct ColumnRingCache {
    cap: usize,
    next_evict: usize,
    entries: Vec<(usize, Vec<f64>)>,
}

impl ColumnRingCache {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            next_evict: 0,
            entries: Vec::with_capacity(cap),
        }
    }

    fn capacity(&self) -> usize {
        self.cap
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn insert(&mut self, key: usize, val: Vec<f64>) -> &[f64] {
        if self.cap == 0 {
            if self.entries.is_empty() {
                self.entries.push((key, val));
            } else {
                self.entries[0] = (key, val);
            }
            return self.entries[0].1.as_slice();
        }
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            self.entries[pos].1 = val;
            return self.entries[pos].1.as_slice();
        }
        if self.entries.len() < self.cap {
            self.entries.push((key, val));
            return self.entries.last().expect("just pushed").1.as_slice();
        }
        let slot = self.next_evict % self.cap;
        self.next_evict = (slot + 1) % self.cap;
        self.entries[slot] = (key, val);
        self.entries[slot].1.as_slice()
    }

    fn iter(&self) -> impl Iterator<Item = (usize, &[f64])> {
        self.entries.iter().map(|(k, v)| (*k, v.as_slice()))
    }
}

fn solve_unit_column(
    orig_col: usize,
    rhs_buf: &mut [f64],
    out_buf: &mut [f64],
    oracle: &mut dyn FnMut(&[f64], &mut [f64]) -> Result<(), &'static str>,
    oracle_solves: &mut usize,
    max_oracle_solves: usize,
) -> Result<(), HMatrixError> {
    if *oracle_solves >= max_oracle_solves {
        return Err(HMatrixError::OracleSolveBudgetExceeded {
            used_solves: *oracle_solves,
            max_oracle_solves,
        });
    }
    rhs_buf.fill(0.0);
    rhs_buf[orig_col] = 1.0;
    oracle(rhs_buf, out_buf).map_err(HMatrixError::OracleFailure)?;
    *oracle_solves += 1;
    if out_buf.iter().any(|v| !v.is_finite()) {
        return Err(HMatrixError::OracleFailure(
            "oracle produced nonfinite entry",
        ));
    }
    Ok(())
}

fn fetch_column<'a>(
    orig_col: usize,
    rhs_buf: &mut [f64],
    cache: &'a mut ColumnRingCache,
    oracle: &mut dyn FnMut(&[f64], &mut [f64]) -> Result<(), &'static str>,
    oracle_solves: &mut usize,
    max_oracle_solves: usize,
) -> Result<&'a [f64], HMatrixError> {
    if let Some(pos) = cache.entries.iter().position(|(k, _)| *k == orig_col) {
        return Ok(cache.entries[pos].1.as_slice());
    }
    let mut out = vec![0.0_f64; rhs_buf.len()];
    solve_unit_column(
        orig_col,
        rhs_buf,
        &mut out,
        oracle,
        oracle_solves,
        max_oracle_solves,
    )?;
    Ok(cache.insert(orig_col, out))
}

struct CompressedBlock {
    u_cols: Vec<Vec<f64>>,
    v_cols: Vec<Vec<f64>>,
    rank: usize,
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn compress_block_aca_plus_svd(
    row_slice: &[usize],
    col_slice: &[usize],
    symmetric: bool,
    budget: HMatrixBuildBudget,
    rng_state: &mut u64,
    rhs_buf: &mut [f64],
    col_cache: &mut ColumnRingCache,
    row_cache: &mut ColumnRingCache,
    apply_inv: &mut dyn FnMut(&[f64], &mut [f64]) -> Result<(), &'static str>,
    apply_inv_t: &mut Option<&mut dyn FnMut(&[f64], &mut [f64]) -> Result<(), &'static str>>,
    oracle_solves: &mut usize,
) -> Result<CompressedBlock, HMatrixError> {
    let m = row_slice.len();
    let p = col_slice.len();
    let max_possible = m.min(p);
    // Allow slight ACA oversampling before exact SVD recompression so near-cap
    // blocks still succeed when true numerical rank <= budget.max_rank.
    let aca_limit = (budget.max_rank + 8).min(max_possible);
    // Split the block error budget across ACA+ (<= 0.10 * eps) and optimal
    // Eckart-Young SVD recompression (<= 0.90 * eps) so the combined
    // triangle-inequality block error stays within `budget.eps` while giving
    // SVD the dominant share for minimal rank.
    let eps_aca = (0.10 * budget.eps).max(1.0e-14);
    let eps_svd = (0.90 * budget.eps).max(1.0e-14);

    let mut u_aca: Vec<Vec<f64>> = Vec::new();
    let mut v_aca: Vec<Vec<f64>> = Vec::new();
    let mut used_rows = vec![false; m];
    let mut used_cols = vec![false; p];
    let mut frob_sq = 0.0_f64;

    // Reborrow the transpose oracle only for a row lookup. The next block
    // must be able to use the same stateful callback.
    let mut extract_row_residual =
        |local_r: usize,
         u_cur: &[Vec<f64>],
         v_cur: &[Vec<f64>],
         rhs_buf: &mut [f64],
         col_cache: &mut ColumnRingCache,
         row_cache: &mut ColumnRingCache,
         apply_inv: &mut dyn FnMut(&[f64], &mut [f64]) -> Result<(), &'static str>,
         oracle_solves: &mut usize|
         -> Result<Vec<f64>, HMatrixError> {
        let orig_r = row_slice[local_r];
        let full = if symmetric {
            fetch_column(
                orig_r,
                rhs_buf,
                col_cache,
                apply_inv,
                oracle_solves,
                budget.max_oracle_solves,
            )?
        } else {
            let oracle_t = apply_inv_t
                .as_deref_mut()
                .ok_or(HMatrixError::OracleFailure("missing transpose oracle"))?;
            fetch_column(
                orig_r,
                rhs_buf,
                row_cache,
                oracle_t,
                oracle_solves,
                budget.max_oracle_solves,
            )?
        };
        let mut res = Vec::with_capacity(p);
        for &orig_c in col_slice {
            res.push(full[orig_c]);
        }
        for (uk, vk) in u_cur.iter().zip(v_cur) {
            let u_val = uk[local_r];
            if u_val != 0.0 {
                for (rj, &vj) in res.iter_mut().zip(vk) {
                    *rj -= u_val * vj;
                }
            }
        }
        Ok(res)
    };

    let extract_col_residual = |local_c: usize,
                                u_cur: &[Vec<f64>],
                                v_cur: &[Vec<f64>],
                                rhs_buf: &mut [f64],
                                col_cache: &mut ColumnRingCache,
                                apply_inv: &mut dyn FnMut(&[f64], &mut [f64]) -> Result<(), &'static str>,
                                oracle_solves: &mut usize|
     -> Result<Vec<f64>, HMatrixError> {
        let orig_c = col_slice[local_c];
        let full = fetch_column(
            orig_c,
            rhs_buf,
            col_cache,
            apply_inv,
            oracle_solves,
            budget.max_oracle_solves,
        )?;
        let mut res = Vec::with_capacity(m);
        for &orig_r in row_slice {
            res.push(full[orig_r]);
        }
        for (uk, vk) in u_cur.iter().zip(v_cur) {
            let v_val = vk[local_c];
            if v_val != 0.0 {
                for (ri, &ui) in res.iter_mut().zip(uk) {
                    *ri -= ui * v_val;
                }
            }
        }
        Ok(res)
    };

    // Build deterministic SplitMix64 reference probe candidate lists to guard
    // against zero first rows/columns and decoupled subblocks.
    let probe_rows = build_probe_order(m, rng_state);
    let probe_cols = build_probe_order(p, rng_state);
    let mut ref_row_cursor = 0usize;
    let mut ref_col_cursor = 0usize;
    let mut consecutive_small = 0usize;
    let mut converged = false;
    let mut last_rel_step = 1.0_f64;

    for _step in 0..aca_limit {
        // Pick an active unused reference row and column via SplitMix64 probes,
        // scanning up to 6 candidates if the first candidate residual is zero.
        let mut chosen_row: Option<(usize, Vec<f64>, usize, f64)> = None;
        let mut scanned_rows = 0usize;
        let row_scan_limit = if u_aca.is_empty() { 8.min(m) } else { 4.min(m) };
        while scanned_rows < row_scan_limit {
            let Some(cand_r) = next_unused(&probe_rows, &used_rows, &mut ref_row_cursor) else {
                break;
            };
            scanned_rows += 1;
            let row_vec = extract_row_residual(
                cand_r,
                &u_aca,
                &v_aca,
                rhs_buf,
                col_cache,
                row_cache,
                apply_inv,
                oracle_solves,
            )?;
            if let Some((best_c, best_abs)) = argmax_unused(&row_vec, &used_cols) {
                if chosen_row.as_ref().is_none_or(|cur| best_abs > cur.3) {
                    chosen_row = Some((cand_r, row_vec, best_c, best_abs));
                }
                if best_abs > 1.0e-14 * fs_math::det::sqrt(frob_sq).max(1.0e-30) {
                    break;
                }
            }
        }

        let mut chosen_col: Option<(usize, Vec<f64>, usize, f64)> = None;
        let mut scanned_cols = 0usize;
        let col_scan_limit = if u_aca.is_empty() { 8.min(p) } else { 4.min(p) };
        while scanned_cols < col_scan_limit {
            let Some(cand_c) = next_unused(&probe_cols, &used_cols, &mut ref_col_cursor) else {
                break;
            };
            scanned_cols += 1;
            let col_vec = extract_col_residual(
                cand_c,
                &u_aca,
                &v_aca,
                rhs_buf,
                col_cache,
                apply_inv,
                oracle_solves,
            )?;
            if let Some((best_r, best_abs)) = argmax_unused(&col_vec, &used_rows) {
                if chosen_col.as_ref().is_none_or(|cur| best_abs > cur.3) {
                    chosen_col = Some((cand_c, col_vec, best_r, best_abs));
                }
                if best_abs > 1.0e-14 * fs_math::det::sqrt(frob_sq).max(1.0e-30) {
                    break;
                }
            }
        }

        let r_max = chosen_row.as_ref().map_or(0.0, |x| x.3);
        let c_max = chosen_col.as_ref().map_or(0.0, |x| x.3);
        let pivot_floor = 1.0e-15 * fs_math::det::sqrt(frob_sq).max(1.0e-30);
        if r_max.max(c_max) <= pivot_floor {
            converged = true;
            last_rel_step = 0.0;
            break;
        }

        // Complete the cross around the winning reference pivot.
        let (piv_r, piv_c, mut u_vec, mut v_vec) = if r_max >= c_max {
            let (cand_r, row_vec, best_c, _) = chosen_row.expect("r_max > 0");
            let col_vec = extract_col_residual(
                best_c,
                &u_aca,
                &v_aca,
                rhs_buf,
                col_cache,
                apply_inv,
                oracle_solves,
            )?;
            // If another row in column best_c has strictly larger magnitude, pivot there!
            let (best_r, best_r_abs) =
                argmax_unused(&col_vec, &used_rows).unwrap_or((cand_r, col_vec[cand_r].abs()));
            if best_r != cand_r && best_r_abs > 1.0001 * col_vec[cand_r].abs() {
                let row2 = extract_row_residual(
                    best_r,
                    &u_aca,
                    &v_aca,
                    rhs_buf,
                    col_cache,
                    row_cache,
                    apply_inv,
                    oracle_solves,
                )?;
                (best_r, best_c, col_vec, row2)
            } else {
                (cand_r, best_c, col_vec, row_vec)
            }
        } else {
            let (cand_c, col_vec, best_r, _) = chosen_col.expect("c_max > 0");
            let row_vec = extract_row_residual(
                best_r,
                &u_aca,
                &v_aca,
                rhs_buf,
                col_cache,
                row_cache,
                apply_inv,
                oracle_solves,
            )?;
            let (best_c, best_c_abs) =
                argmax_unused(&row_vec, &used_cols).unwrap_or((cand_c, row_vec[cand_c].abs()));
            if best_c != cand_c && best_c_abs > 1.0001 * row_vec[cand_c].abs() {
                let col2 = extract_col_residual(
                    best_c,
                    &u_aca,
                    &v_aca,
                    rhs_buf,
                    col_cache,
                    apply_inv,
                    oracle_solves,
                )?;
                (best_r, best_c, col2, row_vec)
            } else {
                (best_r, cand_c, col_vec, row_vec)
            }
        };

        let delta = u_vec[piv_r];
        if delta.abs() <= pivot_floor {
            used_rows[piv_r] = true;
            used_cols[piv_c] = true;
            continue;
        }
        let inv_delta = 1.0 / delta;
        for vj in &mut v_vec {
            *vj *= inv_delta;
        }
        // Keep exact symmetry on u_vec[piv_r] * v_vec[piv_c] = delta (avoiding drift).
        u_vec[piv_r] = delta;

        used_rows[piv_r] = true;
        used_cols[piv_c] = true;

        let u_norm = norm2(&u_vec);
        let v_norm = norm2(&v_vec);
        let step_norm = u_norm * v_norm;

        let mut cross = 0.0_f64;
        for (ut, vt) in u_aca.iter().zip(&v_aca) {
            cross += dot(ut, &u_vec) * dot(vt, &v_vec);
        }
        frob_sq = (frob_sq + step_norm * step_norm + 2.0 * cross).max(0.0);
        let frob = fs_math::det::sqrt(frob_sq);

        u_aca.push(u_vec);
        v_aca.push(v_vec);

        if frob > 0.0 {
            last_rel_step = step_norm / frob;
            if last_rel_step <= eps_aca {
                consecutive_small += 1;
                if consecutive_small >= 2 || u_aca.len() == max_possible {
                    converged = true;
                    break;
                }
            } else {
                consecutive_small = 0;
            }
        }
    }

    if u_aca.is_empty() {
        return Ok(CompressedBlock {
            u_cols: Vec::new(),
            v_cols: Vec::new(),
            rank: 0,
        });
    }

    // Recompress (U_aca, V_aca) via thin QR + one-sided Jacobi SVD.
    let (u_comp, v_comp, tail_rel) = recompress_uv_svd(&u_aca, &v_aca, eps_svd, budget.max_rank);
    let rank = u_comp.len();

    // Verify honestly that we did not exceed the rank cap on a non-low-rank block.
    if (!converged && rank >= budget.max_rank && last_rel_step > budget.eps)
        || (tail_rel > budget.eps * 2.0 && rank >= budget.max_rank)
    {
        return Err(HMatrixError::RankCapExceeded {
            row_range: (row_slice[0], m),
            col_range: (col_slice[0], p),
            max_rank: budget.max_rank,
            residual: last_rel_step.max(tail_rel),
        });
    }

    Ok(CompressedBlock {
        u_cols: u_comp,
        v_cols: v_comp,
        rank,
    })
}

/// Recompress `U * V^T` via thin MGS2 QR + one-sided Hestenes–Jacobi SVD
/// (no `S^T S` squaring), returning `(U_new, V_new, truncated_tail_rel_frob)`.
fn recompress_uv_svd(
    u_cols: &[Vec<f64>],
    v_cols: &[Vec<f64>],
    eps: f64,
    max_rank: usize,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>, f64) {
    let k = u_cols.len();
    if k == 0 {
        return (Vec::new(), Vec::new(), 0.0);
    }
    let m = u_cols[0].len();
    let p = v_cols[0].len();

    let (q_u, r_u) = thin_mgs2_qr(u_cols, 1.0e-14);
    let (q_v, r_v) = thin_mgs2_qr(v_cols, 1.0e-14);
    let ru = q_u.len();
    let rv = q_v.len();
    if ru == 0 || rv == 0 {
        return (Vec::new(), Vec::new(), 0.0);
    }

    // Form core matrix S = R_u * R_v^T of shape (ru x rv).
    let mut s_mat = vec![0.0_f64; ru * rv];
    for i in 0..ru {
        for j in 0..rv {
            let mut sum = 0.0_f64;
            for t in 0..k {
                sum += r_u[i * k + t] * r_v[j * k + t];
            }
            s_mat[i * rv + j] = sum;
        }
    }

    // One-sided Jacobi SVD directly on S (works when rows >= cols; transpose if ru < rv).
    let (sigmas, u_s, v_s) = small_svd_one_sided_jacobi(&s_mat, ru, rv);
    let total_sq: f64 = sigmas.iter().map(|&s| s * s).sum();
    if total_sq <= 1.0e-60 {
        return (Vec::new(), Vec::new(), 0.0);
    }
    let tol_sq = eps * eps * total_sq;

    // Find minimal rank r <= max_rank whose Frobenius tail <= eps * ||S||_F.
    let mut tail_sq = 0.0_f64;
    let mut keep = sigmas.len();
    while keep > 0 {
        let s = sigmas[keep - 1];
        if tail_sq + s * s <= tol_sq {
            tail_sq += s * s;
            keep -= 1;
        } else {
            break;
        }
    }
    if keep > max_rank {
        for &s in &sigmas[max_rank..keep] {
            tail_sq += s * s;
        }
        keep = max_rank;
    }
    let tail_rel = fs_math::det::sqrt(tail_sq / total_sq);

    // Map back: U_new[:, t] = sigma_t * Q_u * U_s[:, t], V_new[:, t] = Q_v * V_s[:, t].
    let mut u_out: Vec<Vec<f64>> = Vec::with_capacity(keep);
    let mut v_out: Vec<Vec<f64>> = Vec::with_capacity(keep);
    for t in 0..keep {
        let sig = sigmas[t];
        let mut u_vec = vec![0.0_f64; m];
        for i in 0..ru {
            let coeff = sig * u_s[t][i];
            if coeff != 0.0 {
                for (dst, &q) in u_vec.iter_mut().zip(&q_u[i]) {
                    *dst += coeff * q;
                }
            }
        }
        let mut v_vec = vec![0.0_f64; p];
        for j in 0..rv {
            let coeff = v_s[t][j];
            if coeff != 0.0 {
                for (dst, &q) in v_vec.iter_mut().zip(&q_v[j]) {
                    *dst += coeff * q;
                }
            }
        }
        u_out.push(u_vec);
        v_out.push(v_vec);
    }
    (u_out, v_out, tail_rel)
}

/// Pure-Rust one-sided Hestenes–Jacobi SVD of a small `rows x cols` row-major
/// matrix `a`, without squaring the condition number (`A^T A`).
///
/// Returns `(sigmas_desc, left_vecs, right_vecs)` where each `left_vecs[t]` has
/// length `rows` and each `right_vecs[t]` has length `cols`.
fn small_svd_one_sided_jacobi(
    a: &[f64],
    rows: usize,
    cols: usize,
) -> (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>) {
    if rows < cols {
        // Compute SVD of A^T (cols x rows), then swap U and V.
        let mut at = vec![0.0_f64; cols * rows];
        for i in 0..rows {
            for j in 0..cols {
                at[j * rows + i] = a[i * cols + j];
            }
        }
        let (sig, u_t, v_t) = small_svd_one_sided_jacobi(&at, cols, rows);
        return (sig, v_t, u_t);
    }

    // Store columns of B (initialized to A) and V (initialized to I_cols).
    let mut b_cols: Vec<Vec<f64>> = (0..cols)
        .map(|j| (0..rows).map(|i| a[i * cols + j]).collect())
        .collect();
    let mut v_cols: Vec<Vec<f64>> = (0..cols)
        .map(|j| {
            let mut e = vec![0.0_f64; cols];
            e[j] = 1.0;
            e
        })
        .collect();

    let max_sweeps = 40usize;
    for _sweep in 0..max_sweeps {
        let mut max_cos = 0.0_f64;
        for p in 0..cols {
            for q in (p + 1)..cols {
                let mut app = 0.0_f64;
                let mut aqq = 0.0_f64;
                let mut apq = 0.0_f64;
                for i in 0..rows {
                    let bp = b_cols[p][i];
                    let bq = b_cols[q][i];
                    app += bp * bp;
                    aqq += bq * bq;
                    apq += bp * bq;
                }
                let denom = fs_math::det::sqrt(app * aqq);
                if denom <= 1.0e-300 {
                    continue;
                }
                let cos_angle = apq.abs() / denom;
                if cos_angle > max_cos {
                    max_cos = cos_angle;
                }
                if cos_angle <= 1.0e-15 {
                    continue;
                }
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + fs_math::det::sqrt(1.0 + tau * tau))
                } else {
                    -1.0 / (-tau + fs_math::det::sqrt(1.0 + tau * tau))
                };
                let c = 1.0 / fs_math::det::sqrt(1.0 + t * t);
                let s = t * c;

                for i in 0..rows {
                    let bp = b_cols[p][i];
                    let bq = b_cols[q][i];
                    b_cols[p][i] = c * bp - s * bq;
                    b_cols[q][i] = s * bp + c * bq;
                }
                for i in 0..cols {
                    let vp = v_cols[p][i];
                    let vq = v_cols[q][i];
                    v_cols[p][i] = c * vp - s * vq;
                    v_cols[q][i] = s * vp + c * vq;
                }
            }
        }
        if max_cos <= 1.0e-14 {
            break;
        }
    }

    let mut pairs: Vec<(f64, usize)> = (0..cols).map(|j| (norm2(&b_cols[j]), j)).collect();
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut sigmas = Vec::with_capacity(cols);
    let mut u_out = Vec::with_capacity(cols);
    let mut v_out = Vec::with_capacity(cols);
    for (sig, j) in pairs {
        if sig <= 1.0e-300 {
            continue;
        }
        let inv = 1.0 / sig;
        let u_vec: Vec<f64> = b_cols[j].iter().map(|&v| v * inv).collect();
        sigmas.push(sig);
        u_out.push(u_vec);
        v_out.push(v_cols[j].clone());
    }
    (sigmas, u_out, v_out)
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn build_probe_order(len: usize, rng_state: &mut u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..len).collect();
    for i in (1..len).rev() {
        let j = (splitmix64(rng_state) as usize) % (i + 1);
        order.swap(i, j);
    }
    order
}

fn next_unused(order: &[usize], used: &[bool], cursor: &mut usize) -> Option<usize> {
    let n = order.len();
    for _ in 0..n {
        let idx = order[*cursor % n];
        *cursor = (*cursor + 1) % n;
        if !used[idx] {
            return Some(idx);
        }
    }
    None
}

fn argmax_unused(vec: &[f64], used: &[bool]) -> Option<(usize, f64)> {
    let mut best: Option<(usize, f64)> = None;
    for (i, (&v, &is_used)) in vec.iter().zip(used).enumerate() {
        if is_used {
            continue;
        }
        let av = v.abs();
        if best.is_none_or(|(_, cur)| av > cur) {
            best = Some((i, av));
        }
    }
    best
}

fn rel_diff_l2(approx: &[f64], exact: &[f64]) -> f64 {
    let denom = norm2(exact);
    if denom == 0.0 {
        return norm2(approx);
    }
    let mut diff_sq = 0.0_f64;
    for (&a, &e) in approx.iter().zip(exact) {
        let d = a - e;
        diff_sq += d * d;
    }
    fs_math::det::sqrt(diff_sq) / denom
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gcro_dr::{GcroDrConfig, GcroDrState, RecycledSubspace};
    use crate::krylov::CgState;

    /// Minimal pure-Rust banded SPD Cholesky solver for testing 1D/2D elliptic
    /// and variable-coefficient biharmonic operators without external crates.
    struct TestBand {
        n: usize,
        b: usize,
        l: Vec<f64>,
    }

    impl TestBand {
        fn factor_csr(rows: &[Vec<(usize, f64)>]) -> Self {
            let n = rows.len();
            let mut b = 0usize;
            for (i, r) in rows.iter().enumerate() {
                for &(j, _) in r {
                    b = b.max(i.abs_diff(j));
                }
            }
            let w = b + 1;
            let mut l = vec![0.0_f64; n * w];
            for (i, r) in rows.iter().enumerate() {
                for &(j, v) in r {
                    if j <= i && i - j <= b {
                        l[i * w + (j + b - i)] += v;
                    }
                }
            }
            for i in 0..n {
                for j in i.saturating_sub(b)..=i {
                    let mut s = l[i * w + (j + b - i)];
                    let k0 = i.saturating_sub(b).max(j.saturating_sub(b));
                    for k in k0..j {
                        s -= l[i * w + (k + b - i)] * l[j * w + (k + b - j)];
                    }
                    if i == j {
                        assert!(s > 0.0, "test band matrix not SPD at row {i}: {s}");
                        l[i * w + b] = fs_math::det::sqrt(s);
                    } else {
                        l[i * w + (j + b - i)] = s / l[j * w + b];
                    }
                }
            }
            Self { n, b, l }
        }

        fn solve(&self, rhs: &[f64], out: &mut [f64]) {
            let (n, b, w) = (self.n, self.b, self.b + 1);
            out.copy_from_slice(rhs);
            for i in 0..n {
                let lo = i.saturating_sub(b);
                let mut s = out[i];
                for j in lo..i {
                    s -= self.l[i * w + (j + b - i)] * out[j];
                }
                out[i] = s / self.l[i * w + b];
            }
            for i in (0..n).rev() {
                let xi = out[i] / self.l[i * w + b];
                out[i] = xi;
                let lo = i.saturating_sub(b);
                for j in lo..i {
                    out[j] -= self.l[i * w + (j + b - i)] * xi;
                }
            }
        }
    }

    struct VecCsrOp {
        rows: Vec<Vec<(usize, f64)>>,
    }

    impl LinearOp for VecCsrOp {
        fn n(&self) -> usize {
            self.rows.len()
        }

        fn apply(&self, x: &[f64], y: &mut [f64]) {
            for (yi, row) in y.iter_mut().zip(&self.rows) {
                let mut acc = 0.0_f64;
                for &(j, v) in row {
                    acc += v * x[j];
                }
                *yi = acc;
            }
        }

        fn apply_transpose(&self, x: &[f64], y: &mut [f64]) {
            // Test matrices in this module are symmetric SPD.
            self.apply(x, y);
        }
    }

    /// Assemble 2D variable-coefficient discrete Laplacian `-div(c(x,y) grad u)`
    /// on an `m x m` grid with homogeneous Dirichlet BCs.
    fn assemble_2d_laplacian(m: usize) -> (Vec<[f64; 3]>, Vec<Vec<(usize, f64)>>) {
        let n = m * m;
        let h = 1.0 / (m + 1) as f64;
        let mut coords = Vec::with_capacity(n);
        let mut rows = vec![Vec::new(); n];
        for iy in 0..m {
            for ix in 0..m {
                let x = (ix + 1) as f64 * h;
                let y = (iy + 1) as f64 * h;
                coords.push([x, y, 0.0]);
                let id = iy * m + ix;
                let coeff = 1.0 + 1.5 * (x - 0.5) * (x - 0.5) + 0.5 * y;
                let mut diag = 4.0 * coeff;
                for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = ix as isize + dx;
                    let ny = iy as isize + dy;
                    if nx >= 0 && nx < m as isize && ny >= 0 && ny < m as isize {
                        let nid = (ny as usize) * m + (nx as usize);
                        let nx_c = (nx + 1) as f64 * h;
                        let ny_c = (ny + 1) as f64 * h;
                        let c2 = 1.0 + 1.5 * (nx_c - 0.5) * (nx_c - 0.5) + 0.5 * ny_c;
                        let w = 0.5 * (coeff + c2);
                        rows[id].push((nid, -w));
                        diag += w - coeff;
                    }
                }
                rows[id].push((id, diag));
            }
        }
        (coords, rows)
    }

    /// Assemble 2D variable-thickness biharmonic operator `L^T diag(1 / t(r)) L`
    /// mimicking a radially profiled cymbal (`3:1` thickness variation).
    fn assemble_variable_biharmonic(m: usize) -> (Vec<[f64; 3]>, Vec<Vec<(usize, f64)>>) {
        let n = m * m;
        let h = 1.0 / (m + 1) as f64;
        let mut coords = Vec::with_capacity(n);
        for iy in 0..m {
            for ix in 0..m {
                coords.push([(ix + 1) as f64 * h, (iy + 1) as f64 * h, 0.0]);
            }
        }
        // Build discrete Laplacian L rows on interior grid.
        let mut lap: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        let mut inv_t = vec![0.0_f64; n];
        for iy in 0..m {
            for ix in 0..m {
                let id = iy * m + ix;
                let dx = coords[id][0] - 0.5;
                let dy = coords[id][1] - 0.5;
                let r = fs_math::det::sqrt(dx * dx + dy * dy);
                // 3:1 radial thickness profile t(r) in [0.5, 1.5].
                let thick = 1.5 - 2.0 * r.min(0.5);
                inv_t[id] = 1.0 / thick;
                lap[id].push((id, 4.0));
                for (ox, oy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = ix as isize + ox;
                    let ny = iy as isize + oy;
                    if nx >= 0 && nx < m as isize && ny >= 0 && ny < m as isize {
                        lap[id].push(((ny as usize) * m + (nx as usize), -1.0));
                    }
                }
            }
        }
        // Assemble A = L^T diag(inv_t) L + 1e-6 I (strictly SPD, bandwidth <= 2m).
        let mut maps = vec![std::collections::BTreeMap::<usize, f64>::new(); n];
        for (p, row) in lap.iter().enumerate() {
            let w = inv_t[p];
            for &(i, vi) in row {
                for &(j, vj) in row {
                    *maps[i].entry(j).or_insert(0.0) += w * vi * vj;
                }
            }
        }
        for (i, map) in maps.iter_mut().enumerate() {
            *map.entry(i).or_insert(0.0) += 1.0e-6;
        }
        let rows: Vec<Vec<(usize, f64)>> = maps
            .into_iter()
            .map(|m_row| m_row.into_iter().collect())
            .collect();
        (coords, rows)
    }

    #[test]
    fn hmatrix_1d_and_2d_laplacian_accuracy() {
        let (coords, rows) = assemble_2d_laplacian(24); // N = 576
        let band = TestBand::factor_csr(&rows);
        let op = VecCsrOp { rows };
        let budget = HMatrixBuildBudget {
            eta: 1.8,
            eps: 2.0e-10,
            leaf_size: 16,
            min_lr_size: 8,
            max_rank: 32,
            max_bytes: 4 * 1024 * 1024,
            ..HMatrixBuildBudget::default()
        };
        let (hmat, cert) = HMatrixInverse::build_symmetric(&coords, budget, |rhs, out| {
            band.solve(rhs, out);
            Ok(())
        })
        .expect("2D Laplacian H-matrix build must succeed");

        assert!(cert.low_rank_blocks > 0);
        assert!(
            cert.compression_ratio < 0.35,
            "expected compression < 0.35 on N=576, got {}",
            cert.compression_ratio
        );
        assert!(
            cert.probe_relative_error < 1.0e-10,
            "probe error {} too large",
            cert.probe_relative_error
        );

        let n = coords.len();
        let rhs: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin() + 0.5).collect();
        let mut x_h = vec![0.0; n];
        let mut x_exact = vec![0.0; n];
        let mut ws = hmat.new_workspace();
        band.solve(&rhs, &mut x_exact);
        let rep = hmat
            .solve_refined(&op, &rhs, &mut x_h, &mut ws, 1, 1.0e-13)
            .expect("refined solve");
        assert!(rep.initial_relative_residual < 1.0e-8);
        assert!(rep.final_relative_residual < 1.0e-13);
        assert!(rel_diff_l2(&x_h, &x_exact) < 1.0e-13);
    }

    #[test]
    fn hmatrix_variable_coeff_biharmonic_accuracy() {
        let (coords, rows) = assemble_variable_biharmonic(32); // N = 1024, 3:1 thickness profile
        let band = TestBand::factor_csr(&rows);
        let op = VecCsrOp { rows };
        let budget = HMatrixBuildBudget {
            eta: 1.8,
            eps: 1.0e-10,
            leaf_size: 16,
            min_lr_size: 8,
            max_rank: 48,
            max_bytes: 8 * 1024 * 1024,
            ..HMatrixBuildBudget::default()
        };
        let (hmat, cert) = HMatrixInverse::build_symmetric(&coords, budget, |rhs, out| {
            band.solve(rhs, out);
            Ok(())
        })
        .expect("variable-thickness biharmonic H-matrix build must succeed");

        assert!(
            cert.compression_ratio <= 0.32,
            "expected <=32% dense storage on N=1024 biharmonic, got {:.4}",
            cert.compression_ratio
        );

        let n = coords.len();
        let mut ws = hmat.new_workspace();
        let mut x_raw = vec![0.0; n];
        let mut x_ref = vec![0.0; n];
        let mut r_check = vec![0.0; n];

        let mut st = 0x1234_5678_9ABC_DEF0u64;
        let rough: Vec<f64> = (0..n)
            .map(|_| if (splitmix64(&mut st) & 1) == 0 { 1.0 } else { -1.0 })
            .collect();
        let mut impulse = vec![0.0; n];
        impulse[n / 2 + 7] = 1.0;
        let cases: [(&str, Vec<f64>); 4] = [
            ("constant", vec![1.0; n]),
            (
                "smooth",
                coords
                    .iter()
                    .map(|c| (3.0 * c[0]).sin() * (2.0 * c[1]).cos())
                    .collect(),
            ),
            ("rough", rough),
            ("impulse", impulse),
        ];

        let mut x_exact = vec![0.0; n];
        let mut x_corr = vec![0.0; n];
        for (label, rhs) in cases {
            band.solve(&rhs, &mut x_exact);
            op.apply(&x_exact, &mut r_check);
            for (rc, &bi) in r_check.iter_mut().zip(&rhs) {
                *rc = bi - *rc;
            }
            let band_res = norm2(&r_check) / norm2(&rhs);
            // Refine the direct Cholesky reference once so the reference oracle
            // does not carry ~1e-12 O(kappa * eps_mach) forward drift on the
            // ill-conditioned biharmonic operator when grading `solve_refined`.
            band.solve(&r_check, &mut x_corr);
            for (xe, &dc) in x_exact.iter_mut().zip(&x_corr) {
                *xe += dc;
            }

            hmat.apply_with_workspace(&rhs, &mut x_raw, &mut ws)
                .expect("raw apply");
            let raw_sol_err = rel_diff_l2(&x_raw, &x_exact);
            assert!(
                raw_sol_err <= 1.0e-10,
                "case {label}: raw solution rel diff {raw_sol_err:.3e} > 1e-10"
            );

            let rep = hmat
                .solve_refined(&op, &rhs, &mut x_ref, &mut ws, 2, 1.0e-13)
                .expect("refined solve");
            let ref_sol_err = rel_diff_l2(&x_ref, &x_exact);
            assert!(
                ref_sol_err <= 1.0e-12,
                "case {label}: refined solution rel diff {ref_sol_err:.3e} > 1e-12"
            );
            let res_gate = 1.0e-11_f64.max(10.0 * band_res);
            assert!(
                rep.final_relative_residual <= res_gate,
                "case {label}: refined residual {:.3e} > gate {res_gate:.3e} (band_res={band_res:.3e})",
                rep.final_relative_residual
            );
        }

        // Bit-identical determinism across repeated builds with the same seed.
        let (hmat2, cert2) = HMatrixInverse::build_symmetric(&coords, budget, |rhs, out| {
            band.solve(rhs, out);
            Ok(())
        })
        .expect("second deterministic build");
        assert_eq!(cert.total_bytes, cert2.total_bytes);
        let mut x1 = vec![0.0; n];
        let mut x2 = vec![0.0; n];
        let rhs_det: Vec<f64> = (0..n).map(|i| (i as f64 + 1.0).recip()).collect();
        hmat.apply_with_workspace(&rhs_det, &mut x1, &mut ws)
            .expect("det1");
        hmat2
            .apply_with_workspace(&rhs_det, &mut x2, &mut ws)
            .expect("det2");
        for (a, b) in x1.iter().zip(&x2) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn hmatrix_zero_pivot_aca_probe_guard() {
        // Construct a symmetric inverse matrix G directly where off-diagonal
        // blocks have identically zero first 3 rows/columns, plus an active
        // rank-3 subblock hidden in the interior. Standard naive ACA starting
        // at row 0 would stop immediately with 0 rank; SplitMix64 ACA+ probes
        // must recover the full rank-3 subblock to machine precision!
        let n = 64usize;
        let coords: Vec<[f64; 3]> = (0..n).map(|i| [i as f64, 0.0, 0.0]).collect();
        let mut g = vec![0.0_f64; n * n];
        for i in 0..n {
            g[i * n + i] = 10.0;
        }
        // Inject hidden rank-3 off-diagonal coupling between cluster [0..16] and [48..64]
        // leaving local rows 0..3 and local cols 0..3 identically zero!
        for r in 0..3 {
            for i in 4..16 {
                for j in 52..64 {
                    let u = ((i * (r + 1)) as f64 * 0.37).sin();
                    let v = ((j * (r + 2)) as f64 * 0.29).cos();
                    let val = 0.2 * u * v;
                    g[i * n + j] += val;
                    g[j * n + i] += val;
                }
            }
        }
        let budget = HMatrixBuildBudget {
            eta: 0.8,
            eps: 1.0e-12,
            leaf_size: 16,
            min_lr_size: 8,
            max_rank: 16,
            max_bytes: 1024 * 1024,
            ..HMatrixBuildBudget::default()
        };
        let (hmat, cert) = HMatrixInverse::build_symmetric(&coords, budget, |rhs, out| {
            for i in 0..n {
                let mut acc = 0.0;
                for j in 0..n {
                    acc += g[i * n + j] * rhs[j];
                }
                out[i] = acc;
            }
            Ok(())
        })
        .expect("zero-pivot adversarial block must compress cleanly");

        assert!(
            cert.probe_relative_error < 1.0e-11,
            "ACA+ probe missed hidden subblock: err = {:.3e}",
            cert.probe_relative_error
        );
        let rhs: Vec<f64> = (0..n).map(|i| if i >= 52 { 1.0 } else { 0.0 }).collect();
        let mut x_exact = vec![0.0; n];
        for i in 0..n {
            for j in 0..n {
                x_exact[i] += g[i * n + j] * rhs[j];
            }
        }
        let mut x_h = vec![0.0; n];
        let mut ws = hmat.new_workspace();
        hmat.apply_with_workspace(&rhs, &mut x_h, &mut ws)
            .expect("apply");
        assert!(
            rel_diff_l2(&x_h, &x_exact) < 1.0e-11,
            "zero-pivot hidden block error {:.3e}",
            rel_diff_l2(&x_h, &x_exact)
        );
    }

    #[test]
    fn hmatrix_budget_and_non_lowrank_refusal() {
        // Dense random full-rank symmetric matrix cannot be compressed to rank <= 4.
        let n = 64usize;
        let coords: Vec<[f64; 3]> = (0..n).map(|i| [i as f64, 0.0, 0.0]).collect();
        let mut g = vec![0.0_f64; n * n];
        let mut st = 0xDEAD_BEEF_CAFE_BABEu64;
        for i in 0..n {
            g[i * n + i] = 20.0;
            for j in (i + 1)..n {
                let v = ((splitmix64(&mut st) >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
                g[i * n + j] = v;
                g[j * n + i] = v;
            }
        }

        // 1. Strict rank-cap refusal on non-low-rank random matrix.
        let rank_budget = HMatrixBuildBudget {
            eta: 0.8,
            eps: 1.0e-10,
            leaf_size: 16,
            min_lr_size: 8,
            max_rank: 4,
            max_bytes: 1024 * 1024,
            allow_dense_demotion: false,
            ..HMatrixBuildBudget::default()
        };
        let err = HMatrixInverse::build_symmetric(&coords, rank_budget, |rhs, out| {
            for i in 0..n {
                let mut acc = 0.0;
                for j in 0..n {
                    acc += g[i * n + j] * rhs[j];
                }
                out[i] = acc;
            }
            Ok(())
        })
        .expect_err("random full-rank matrix must refuse RankCapExceeded");
        assert!(
            matches!(err, HMatrixError::RankCapExceeded { .. }),
            "expected RankCapExceeded, got {err:?}"
        );

        // 2. Strict byte-budget refusal.
        let tiny_budget = HMatrixBuildBudget {
            max_bytes: 256,
            ..rank_budget
        };
        let err_mem = HMatrixInverse::build_symmetric(&coords, tiny_budget, |rhs, out| {
            out.copy_from_slice(rhs);
            Ok(())
        })
        .expect_err("tiny max_bytes must refuse BudgetExceeded");
        assert!(
            matches!(err_mem, HMatrixError::BudgetExceeded { .. }),
            "expected BudgetExceeded, got {err_mem:?}"
        );
    }

    #[test]
    fn hmatrix_precond_with_gcro_dr_and_cg() {
        let (coords, rows) = assemble_2d_laplacian(16); // N = 256
        let band = TestBand::factor_csr(&rows);
        let op = VecCsrOp { rows };
        let budget = HMatrixBuildBudget {
            eta: 0.8,
            eps: 1.0e-6, // Moderate preconditioner accuracy
            leaf_size: 16,
            min_lr_size: 8,
            max_rank: 24,
            max_bytes: 2 * 1024 * 1024,
            ..HMatrixBuildBudget::default()
        };
        let (hmat, _) = HMatrixInverse::build_symmetric(&coords, budget, |rhs, out| {
            band.solve(rhs, out);
            Ok(())
        })
        .expect("precond H-matrix build");

        let n = coords.len();
        let rhs: Vec<f64> = (0..n).map(|i| 1.0 + ((i as f64) * 0.21).cos()).collect();
        let mut cg = CgState::new(&op, &hmat, &rhs);
        let report = cg.run(&op, &hmat, 1.0e-12, 50);
        assert!(report.converged, "PCG with HMatrixInverse failed");
        assert!(
            report.iters <= 3,
            "expected <= 3 PCG iterations with eps=1e-6 H-matrix precond, got {}",
            report.iters
        );

        // Verify composition with Wave 1 GCRO-DR on right-preconditioned operator A * G_H.
        struct RightPrecondOp<'a> {
            a: &'a VecCsrOp,
            m: &'a HMatrixInverse,
        }
        impl LinearOp for RightPrecondOp<'_> {
            fn n(&self) -> usize {
                self.a.n()
            }
            fn apply(&self, x: &[f64], y: &mut [f64]) {
                let mut z = vec![0.0; x.len()];
                self.m.apply(x, &mut z);
                self.a.apply(&z, y);
            }
            fn apply_transpose(&self, x: &[f64], y: &mut [f64]) {
                let mut z = vec![0.0; x.len()];
                self.a.apply_transpose(x, &mut z);
                self.m.apply(&z, y);
            }
        }
        let rp = RightPrecondOp { a: &op, m: &hmat };
        let gcro_cfg = GcroDrConfig {
            restart: 8,
            recycle_dim: 4,
            ..GcroDrConfig::default()
        };
        let mut subspace = RecycledSubspace::new(n);
        let mut gcro = GcroDrState::new(&rhs, gcro_cfg).expect("GCRO-DR init");
        let rep = gcro
            .run(&rp, &rhs, &mut subspace, 1.0e-12, 4, false)
            .expect("GCRO-DR solve");
        assert!(rep.converged);
        assert!(
            rep.iters <= 3,
            "expected <= 3 GCRO-DR iterations with H-matrix right precond, got {}",
            rep.iters
        );
    }

    #[test]
    fn hmatrix_elliptic_scaling_e2e() {
        // Scaling sweep across N = 256, 576, 1024, 1600 on 2D variable-thickness biharmonic grids.
        let mut ratios = Vec::new();
        for m in [16usize, 24, 32, 40] {
            let (coords, rows) = assemble_variable_biharmonic(m);
            let n = coords.len();
            let band = TestBand::factor_csr(&rows);
            let op = VecCsrOp { rows };
            let budget = HMatrixBuildBudget {
                eta: 1.8,
                eps: 1.0e-10,
                leaf_size: 16,
                min_lr_size: 8,
                max_rank: 48,
                max_bytes: 16 * 1024 * 1024,
                ..HMatrixBuildBudget::default()
            };
            let (hmat, cert) = HMatrixInverse::build_symmetric(&coords, budget, |rhs, out| {
                band.solve(rhs, out);
                Ok(())
            })
            .expect("biharmonic scaling build");

            // Smooth clamped plate mode vanishing with zero slope on the
            // boundary so `rhs = A x_true` has physical O(1) conditioning
            // (unlike a nonzero-boundary function which creates O(m^3.5)
            // boundary spikes under the homogeneous clamped biharmonic stencil).
            let pi = core::f64::consts::PI;
            let x_true: Vec<f64> = coords
                .iter()
                .map(|c| {
                    let sx = (pi * c[0]).sin();
                    let sy = (pi * c[1]).sin();
                    let env = sx * sx * sy * sy;
                    env * (1.0 + 0.4 * (2.0 * pi * c[0]).sin() * (2.0 * pi * c[1]).cos())
                })
                .collect();
            let mut rhs = vec![0.0; n];
            op.apply(&x_true, &mut rhs);
            let mut x_band = vec![0.0; n];
            band.solve(&rhs, &mut x_band);
            let mut ax_band = vec![0.0; n];
            op.apply(&x_band, &mut ax_band);
            let band_res = {
                let mut r2 = 0.0;
                for (&ai, &bi) in ax_band.iter().zip(&rhs) {
                    let d = bi - ai;
                    r2 += d * d;
                }
                fs_math::det::sqrt(r2) / norm2(&rhs).max(f64::MIN_POSITIVE)
            };
            let mut x_raw = vec![0.0; n];
            let mut x = vec![0.0; n];
            let mut ws = hmat.new_workspace();
            hmat.apply_with_workspace(&rhs, &mut x_raw, &mut ws)
                .expect("raw apply");
            let raw_sol_err = rel_diff_l2(&x_raw, &x_true);
            let rep = hmat
                .solve_refined(&op, &rhs, &mut x, &mut ws, 2, 1.0e-12)
                .expect("refined solve");
            let ref_sol_err = rel_diff_l2(&x, &x_true);
            eprintln!(
                "hmatrix_scaling: n={n} dense_bytes={} hmat_bytes={} compression_ratio={:.4} max_rank={} mean_rank={:.2} raw_sol_err={:.3e} ref_sol_err={:.3e} band_res={:.3e} refined_res={:.3e} oracle_solves={}",
                cert.dense_equiv_bytes,
                cert.total_bytes,
                cert.compression_ratio,
                cert.max_block_rank,
                cert.mean_block_rank,
                raw_sol_err,
                ref_sol_err,
                band_res,
                rep.final_relative_residual,
                cert.build_oracle_solves
            );
            assert!(
                raw_sol_err <= 1.0e-9,
                "n={n}: raw solution rel err {raw_sol_err:.3e} > 1e-9"
            );
            assert!(
                ref_sol_err <= 1.0e-11,
                "n={n}: refined solution rel err {ref_sol_err:.3e} > 1e-11"
            );
            let res_gate = 1.0e-11_f64.max(10.0 * band_res);
            assert!(
                rep.final_relative_residual <= res_gate,
                "n={n}: refined residual {:.3e} > gate {res_gate:.3e} (band_res={band_res:.3e})",
                rep.final_relative_residual
            );
            ratios.push((n, cert.compression_ratio));
        }
        // Compression ratio must strictly improve with grid size and reach <= 0.25 by N=1600.
        assert!(ratios[2].1 <= 0.32, "N=1024 ratio {:.4} > 0.32", ratios[2].1);
        assert!(ratios[3].1 <= 0.25, "N=1600 ratio {:.4} > 0.25", ratios[3].1);
        assert!(
            ratios[3].1 < ratios[2].1 && ratios[2].1 < ratios[1].1 && ratios[1].1 < ratios[0].1,
            "ratios did not strictly shrink with N: {ratios:?}"
        );
    }
}
