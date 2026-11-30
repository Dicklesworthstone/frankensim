//! Planned parallel execution for sparse linear operators and Krylov inner
//! products (`frankensim-rc-1109-root-3gc12.15.2`).
//!
//! Two principles govern everything here:
//! - **Deterministic by default:** [`ExecMode::Deterministic`] uses fixed-width
//!   64-element reduction chunks folded in ascending chunk order and nnz-balanced
//!   row/chunk shards whose per-row `mul_add` accumulation is untouched. Every
//!   [`dot`], [`norm2`], [`CsrOp`], [`CompactCsrOp`], and [`SellOp`] result is
//!   bit-identical across worker counts on the same ISA.
//! - **Explicit fast mode and zero serial overhead:** callers opt into
//!   multi-worker execution or [`ExecMode::Fast`] via [`with_solver_workers`]
//!   / [`with_solver_exec`]; the default plan is single-worker deterministic,
//!   and serial [`dot`]/[`norm2`] perform zero heap allocations.

use core::cell::Cell;

use fs_exec::ExecMode;
use fs_sparse::{Csr, CsrCompact, Sell, SellError, ops};

use crate::op::{LinearOp, OperatorApplyError};

/// Default minimum stored nonzeros before sparse operators dispatch parallel
/// sharded SpMV. Below this floor, serial SpMV avoids thread launch overhead.
pub const DEFAULT_PARALLEL_SPMV_MIN_NNZ: usize = 32_768;

/// Default minimum vector length before [`dot`] and [`norm2`] dispatch parallel
/// chunk reductions. Below this floor, serial zero-allocation chunked loops run.
pub const DEFAULT_PARALLEL_DOT_MIN_LEN: usize = 16_384;

/// Default SELL-C-sigma chunk height for [`SellOp::symmetric_default`] and
/// [`SellOp::general_default`].
pub const DEFAULT_SELL_C: usize = 8;

/// Default SELL-C-sigma sorting window for [`SellOp::symmetric_default`] and
/// [`SellOp::general_default`].
pub const DEFAULT_SELL_SIGMA: usize = 64;

/// Execution plan for thread-scoped solver linear algebra.
///
/// Records both the worker budget and whether reductions stay in
/// [`ExecMode::Deterministic`] (fixed 64-element chunk fold, bitwise invariant
/// across worker counts) or opt into [`ExecMode::Fast`] (per-worker scalar
/// partial sums, explicitly recorded in the plan).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SolverExecPlan {
    /// Requested worker threads (normalized to at least 1).
    pub workers: usize,
    /// Reduction determinism mode recorded in the plan.
    pub mode: ExecMode,
    /// Minimum stored nonzeros required to engage sharded parallel SpMV.
    pub spmv_min_nnz: usize,
    /// Minimum vector length required to engage parallel inner-product chunks.
    pub dot_min_len: usize,
}

impl Default for SolverExecPlan {
    fn default() -> Self {
        Self::serial()
    }
}

impl SolverExecPlan {
    /// Single-worker deterministic plan (the crate default).
    #[must_use]
    pub const fn serial() -> Self {
        Self {
            workers: 1,
            mode: ExecMode::Deterministic,
            spmv_min_nnz: DEFAULT_PARALLEL_SPMV_MIN_NNZ,
            dot_min_len: DEFAULT_PARALLEL_DOT_MIN_LEN,
        }
    }

    /// Multi-worker deterministic plan: bitwise identical to [`Self::serial`]
    /// at every worker count.
    #[must_use]
    pub const fn deterministic(workers: usize) -> Self {
        Self {
            workers: if workers == 0 { 1 } else { workers },
            mode: ExecMode::Deterministic,
            spmv_min_nnz: DEFAULT_PARALLEL_SPMV_MIN_NNZ,
            dot_min_len: DEFAULT_PARALLEL_DOT_MIN_LEN,
        }
    }

    /// Multi-worker fast plan: allows worker-partitioned inner-product
    /// reassociation and records [`ExecMode::Fast`] on the plan.
    #[must_use]
    pub const fn fast(workers: usize) -> Self {
        Self {
            workers: if workers == 0 { 1 } else { workers },
            mode: ExecMode::Fast,
            spmv_min_nnz: DEFAULT_PARALLEL_SPMV_MIN_NNZ,
            dot_min_len: DEFAULT_PARALLEL_DOT_MIN_LEN,
        }
    }

    /// Override the dispatch size floors (useful for deterministic parity tests
    /// on moderate problem sizes or tuned host sweeps).
    #[must_use]
    pub const fn with_thresholds(mut self, spmv_min_nnz: usize, dot_min_len: usize) -> Self {
        self.spmv_min_nnz = spmv_min_nnz;
        self.dot_min_len = dot_min_len;
        self
    }

    const fn normalized(mut self) -> Self {
        if self.workers == 0 {
            self.workers = 1;
        }
        self
    }
}

std::thread_local! {
    static SOLVER_EXEC_PLAN: Cell<SolverExecPlan> = const { Cell::new(SolverExecPlan::serial()) };
}

/// Run `f` with `workers` (at least 1) threads in [`ExecMode::Deterministic`]
/// for sparse operator applies and Krylov inner products on this thread,
/// restoring the previous plan on return or unwind.
pub fn with_solver_workers<R>(workers: usize, f: impl FnOnce() -> R) -> R {
    with_solver_exec(SolverExecPlan::deterministic(workers), f)
}

/// Run `f` with an explicit [`SolverExecPlan`] on this thread, restoring the
/// previous plan on return or unwind.
pub fn with_solver_exec<R>(plan: SolverExecPlan, f: impl FnOnce() -> R) -> R {
    struct Restore(SolverExecPlan);
    impl Drop for Restore {
        fn drop(&mut self) {
            SOLVER_EXEC_PLAN.with(|slot| slot.set(self.0));
        }
    }
    let normalized = plan.normalized();
    let _restore = Restore(SOLVER_EXEC_PLAN.with(|slot| slot.replace(normalized)));
    f()
}

/// Active [`SolverExecPlan`] on the current thread (defaults to serial
/// deterministic).
#[must_use]
pub fn solver_exec_plan() -> SolverExecPlan {
    SOLVER_EXEC_PLAN.with(Cell::get)
}

/// Active worker count on the current thread.
#[must_use]
pub fn solver_workers() -> usize {
    solver_exec_plan().workers
}

/// Active [`ExecMode`] on the current thread.
#[must_use]
pub fn solver_exec_mode() -> ExecMode {
    solver_exec_plan().mode
}

fn bounded_workers(requested: usize, work_units: usize) -> usize {
    let host = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    requested.max(1).min(work_units.max(1)).min(host)
}

/// Allocation-free (in serial) / parallel deterministic inner product obeying
/// the current thread's [`SolverExecPlan`].
///
/// In [`ExecMode::Deterministic`], results are bit-identical to
/// [`crate::dot`] at every worker count.
///
/// # Panics
/// Panics if `a.len() != b.len()`.
#[must_use]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    dot_with_plan(a, b, solver_exec_plan())
}

/// Inner product under an explicit [`SolverExecPlan`].
///
/// # Panics
/// Panics if `a.len() != b.len()`.
#[must_use]
pub fn dot_with_plan(a: &[f64], b: &[f64], plan: SolverExecPlan) -> f64 {
    assert_eq!(a.len(), b.len(), "dot length mismatch");
    let plan = plan.normalized();
    let n = a.len();
    let chunk = fs_tilelang::REDUCTION_CHUNK;
    if plan.workers <= 1 || n < plan.dot_min_len || n <= chunk {
        return dot_deterministic_serial(a, b);
    }
    let n_chunks = n.div_ceil(chunk);
    let workers = bounded_workers(plan.workers, n_chunks);
    if workers <= 1 {
        return dot_deterministic_serial(a, b);
    }

    match plan.mode {
        ExecMode::Deterministic => {
            let mut partials = vec![0.0_f64; n_chunks];
            let chunks_per_worker = n_chunks.div_ceil(workers);
            std::thread::scope(|scope| {
                let mut rest = partials.as_mut_slice();
                let mut chunk_lo = 0_usize;
                while chunk_lo < n_chunks {
                    let chunk_hi = chunk_lo.saturating_add(chunks_per_worker).min(n_chunks);
                    let (mine, tail) = rest.split_at_mut(chunk_hi - chunk_lo);
                    rest = tail;
                    let start_chunk = chunk_lo;
                    scope.spawn(move || {
                        for (offset, slot) in mine.iter_mut().enumerate() {
                            let elem_lo = (start_chunk + offset) * chunk;
                            let elem_hi = (elem_lo + chunk).min(n);
                            let mut partial = 0.0_f64;
                            for (&x, &y) in a[elem_lo..elem_hi].iter().zip(&b[elem_lo..elem_hi]) {
                                partial += x * y;
                            }
                            *slot = partial;
                        }
                    });
                    chunk_lo = chunk_hi;
                }
            });
            let mut total = 0.0_f64;
            for &partial in &partials {
                total += partial;
            }
            total
        }
        ExecMode::Fast => {
            let mut worker_totals = vec![0.0_f64; workers];
            let elems_per_worker = n.div_ceil(workers);
            std::thread::scope(|scope| {
                let mut rest = worker_totals.as_mut_slice();
                let mut lo = 0_usize;
                while lo < n && !rest.is_empty() {
                    let hi = lo.saturating_add(elems_per_worker).min(n);
                    let (slot, tail) = rest.split_at_mut(1);
                    rest = tail;
                    scope.spawn(move || {
                        let mut acc = 0.0_f64;
                        for (&x, &y) in a[lo..hi].iter().zip(&b[lo..hi]) {
                            acc += x * y;
                        }
                        slot[0] = acc;
                    });
                    lo = hi;
                }
            });
            let mut total = 0.0_f64;
            for &partial in &worker_totals {
                total += partial;
            }
            total
        }
    }
}

fn dot_deterministic_serial(a: &[f64], b: &[f64]) -> f64 {
    let chunk = fs_tilelang::REDUCTION_CHUNK;
    let mut total = 0.0_f64;
    for (ca, cb) in a.chunks(chunk).zip(b.chunks(chunk)) {
        let mut partial = 0.0_f64;
        for (&x, &y) in ca.iter().zip(cb) {
            partial += x * y;
        }
        total += partial;
    }
    total
}

/// Overflow/underflow-safe Euclidean 2-norm obeying the current thread's
/// [`SolverExecPlan`].
///
/// In [`ExecMode::Deterministic`], results are bit-identical to
/// [`crate::norm2`] at every worker count, including empty, subnormal,
/// extreme-exponent, infinite, and `NaN` inputs.
#[must_use]
pub fn norm2(a: &[f64]) -> f64 {
    norm2_with_plan(a, solver_exec_plan())
}

/// Euclidean 2-norm under an explicit [`SolverExecPlan`].
#[must_use]
pub fn norm2_with_plan(a: &[f64], plan: SolverExecPlan) -> f64 {
    let plan = plan.normalized();
    let n = a.len();
    let chunk = fs_tilelang::REDUCTION_CHUNK;
    if plan.workers <= 1 || n < plan.dot_min_len || n <= chunk {
        return norm2_deterministic_serial(a);
    }
    let n_chunks = n.div_ceil(chunk);
    let workers = bounded_workers(plan.workers, n_chunks);
    if workers <= 1 {
        return norm2_deterministic_serial(a);
    }

    // Pass 1: exact NaN-propagating maximum magnitude (associative/commutative
    // on nonnegative finite/infinite IEEE values).
    let mut max_results = vec![(false, 0.0_f64); workers];
    let elems_per_worker = n.div_ceil(workers);
    std::thread::scope(|scope| {
        let mut rest = max_results.as_mut_slice();
        let mut lo = 0_usize;
        while lo < n && !rest.is_empty() {
            let hi = lo.saturating_add(elems_per_worker).min(n);
            let (slot, tail) = rest.split_at_mut(1);
            rest = tail;
            scope.spawn(move || {
                let mut local_max = 0.0_f64;
                for &value in &a[lo..hi] {
                    if value.is_nan() {
                        slot[0] = (true, f64::NAN);
                        return;
                    }
                    local_max = local_max.max(value.abs());
                }
                slot[0] = (false, local_max);
            });
            lo = hi;
        }
    });
    let mut maximum = 0.0_f64;
    for &(has_nan, local_max) in &max_results {
        if has_nan {
            return f64::NAN;
        }
        maximum = maximum.max(local_max);
    }
    if maximum == 0.0 || maximum.is_infinite() {
        return maximum;
    }

    let scale = f64::from_bits(maximum.to_bits() & (0x7ff_u64 << 52)).max(f64::MIN_POSITIVE);
    let inverse_scale = scale.recip();

    // Pass 2: scaled squared-norm reduction.
    let total = match plan.mode {
        ExecMode::Deterministic => {
            let mut partials = vec![0.0_f64; n_chunks];
            let chunks_per_worker = n_chunks.div_ceil(workers);
            std::thread::scope(|scope| {
                let mut rest = partials.as_mut_slice();
                let mut chunk_lo = 0_usize;
                while chunk_lo < n_chunks {
                    let chunk_hi = chunk_lo.saturating_add(chunks_per_worker).min(n_chunks);
                    let (mine, tail) = rest.split_at_mut(chunk_hi - chunk_lo);
                    rest = tail;
                    let start_chunk = chunk_lo;
                    scope.spawn(move || {
                        for (offset, slot) in mine.iter_mut().enumerate() {
                            let elem_lo = (start_chunk + offset) * chunk;
                            let elem_hi = (elem_lo + chunk).min(n);
                            let mut partial = 0.0_f64;
                            for &value in &a[elem_lo..elem_hi] {
                                let normalized = value * inverse_scale;
                                partial += normalized * normalized;
                            }
                            *slot = partial;
                        }
                    });
                    chunk_lo = chunk_hi;
                }
            });
            let mut total = 0.0_f64;
            for &partial in &partials {
                total += partial;
            }
            total
        }
        ExecMode::Fast => {
            let mut worker_totals = vec![0.0_f64; workers];
            std::thread::scope(|scope| {
                let mut rest = worker_totals.as_mut_slice();
                let mut lo = 0_usize;
                while lo < n && !rest.is_empty() {
                    let hi = lo.saturating_add(elems_per_worker).min(n);
                    let (slot, tail) = rest.split_at_mut(1);
                    rest = tail;
                    scope.spawn(move || {
                        let mut acc = 0.0_f64;
                        for &value in &a[lo..hi] {
                            let normalized = value * inverse_scale;
                            acc += normalized * normalized;
                        }
                        slot[0] = acc;
                    });
                    lo = hi;
                }
            });
            let mut total = 0.0_f64;
            for &partial in &worker_totals {
                total += partial;
            }
            total
        }
    };
    scale * fs_math::det::sqrt(total)
}

fn norm2_deterministic_serial(a: &[f64]) -> f64 {
    let mut maximum = 0.0_f64;
    for &value in a {
        if value.is_nan() {
            return f64::NAN;
        }
        maximum = maximum.max(value.abs());
    }
    if maximum == 0.0 || maximum.is_infinite() {
        return maximum;
    }
    let scale = f64::from_bits(maximum.to_bits() & (0x7ff_u64 << 52)).max(f64::MIN_POSITIVE);
    let inverse_scale = scale.recip();
    let mut total = 0.0_f64;
    for chunk in a.chunks(fs_tilelang::REDUCTION_CHUNK) {
        let mut partial = 0.0_f64;
        for &value in chunk {
            let normalized = value * inverse_scale;
            partial += normalized * normalized;
        }
        total += partial;
    }
    scale * fs_math::det::sqrt(total)
}

pub(crate) fn apply_csr_planned(matrix: &Csr, x: &[f64], y: &mut [f64]) {
    let plan = solver_exec_plan();
    if plan.workers > 1 && matrix.nnz() >= plan.spmv_min_nnz {
        matrix.spmv_sharded(x, y, plan.workers);
    } else {
        matrix.spmv(x, y);
    }
}

/// Compact `u32`-index CSR operator adapter using sharded parallel SpMV when
/// the active [`SolverExecPlan`] requests multiple workers.
///
/// Every action is bit-identical to [`crate::CsrOp`] at every worker count
/// (ascending-column `mul_add` per row).
#[derive(Debug, Clone)]
pub struct CompactCsrOp {
    a: CsrCompact,
    at: Option<CsrCompact>,
}

impl CompactCsrOp {
    /// Wrap a symmetric matrix in compact `u32`-column storage (`transpose = self`).
    ///
    /// # Panics
    /// Panics if `a.ncols() > u32::MAX as usize`.
    #[must_use]
    pub fn symmetric(a: &Csr) -> Self {
        Self {
            a: CsrCompact::from_csr(a),
            at: None,
        }
    }

    /// Wrap a general matrix in compact storage (materializing its transpose once).
    ///
    /// # Panics
    /// Panics if `a.nrows()` or `a.ncols()` exceeds `u32::MAX as usize`.
    #[must_use]
    pub fn general(a: &Csr) -> Self {
        let at = ops::transpose(a);
        Self {
            a: CsrCompact::from_csr(a),
            at: Some(CsrCompact::from_csr(&at)),
        }
    }

    /// Rebuild internal compact arrays with per-shard first-touch placement for
    /// `workers` threads. Bitwise contents are unchanged.
    #[must_use]
    pub fn numa_localized(&self, workers: usize) -> Self {
        Self {
            a: self.a.numa_localized(workers),
            at: self.at.as_ref().map(|t| t.numa_localized(workers)),
        }
    }

    /// Access the wrapped compact matrix.
    #[must_use]
    pub fn matrix(&self) -> &CsrCompact {
        &self.a
    }

    fn apply_compact(matrix: &CsrCompact, x: &[f64], y: &mut [f64]) {
        let plan = solver_exec_plan();
        if plan.workers > 1 && matrix.nnz() >= plan.spmv_min_nnz {
            matrix.spmv_sharded(x, y, plan.workers);
        } else {
            matrix.spmv(x, y);
        }
    }
}

impl LinearOp for CompactCsrOp {
    fn n(&self) -> usize {
        self.a.nrows()
    }

    fn apply(&self, x: &[f64], y: &mut [f64]) {
        Self::apply_compact(&self.a, x, y);
    }

    fn apply_transpose(&self, x: &[f64], y: &mut [f64]) {
        match &self.at {
            Some(at) => Self::apply_compact(at, x, y),
            // Symmetric constructor asserts A == A^T.
            None => Self::apply_compact(&self.a, x, y),
        }
    }

    fn apply_controlled(
        &self,
        x: &[f64],
        y: &mut [f64],
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<(), OperatorApplyError> {
        self.a
            .spmv_with_checkpoint(x, y, || if cancelled() { Err(()) } else { Ok(()) })
            .map_err(OperatorApplyError::from)
    }

    fn apply_transpose_controlled(
        &self,
        x: &[f64],
        y: &mut [f64],
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<(), OperatorApplyError> {
        self.at
            .as_ref()
            .unwrap_or(&self.a)
            .spmv_with_checkpoint(x, y, || if cancelled() { Err(()) } else { Ok(()) })
            .map_err(OperatorApplyError::from)
    }

    fn apply_abs(&self, x: &[f64], y: &mut [f64]) -> Option<usize> {
        Some(self.a.spmv_abs(x, y))
    }
}

/// SELL-C-sigma operator adapter — the solver consumer for
/// [`Sell::spmv_chunked`] and [`Sell::spmv_chunked_sharded`].
///
/// Every action is bit-identical to [`crate::CsrOp`] at every worker count
/// (per-lane k-ascending `mul_add` from `+0.0`, padding never read).
#[derive(Debug, Clone)]
pub struct SellOp {
    a: Sell,
    at: Option<Sell>,
    nnz: usize,
}

impl SellOp {
    /// Wrap a symmetric matrix in SELL-C-sigma storage (`transpose = self`).
    ///
    /// # Errors
    /// Propagates [`SellError`] if `(c, sigma)` is invalid or unrepresentable.
    pub fn symmetric(a: &Csr, c: usize, sigma: usize) -> Result<Self, SellError> {
        Ok(Self {
            a: Sell::from_csr(a, c, sigma)?,
            at: None,
            nnz: a.nnz(),
        })
    }

    /// Wrap a symmetric matrix with the default `(C = 8, sigma = 64)` geometry.
    ///
    /// # Errors
    /// Propagates [`SellError`] if the geometry is unrepresentable.
    pub fn symmetric_default(a: &Csr) -> Result<Self, SellError> {
        Self::symmetric(a, DEFAULT_SELL_C, DEFAULT_SELL_SIGMA)
    }

    /// Wrap a general matrix in SELL-C-sigma storage, materializing its
    /// transpose once.
    ///
    /// # Errors
    /// Propagates [`SellError`] if `(c, sigma)` is invalid or unrepresentable.
    pub fn general(a: &Csr, c: usize, sigma: usize) -> Result<Self, SellError> {
        let at = ops::transpose(a);
        Ok(Self {
            a: Sell::from_csr(a, c, sigma)?,
            at: Some(Sell::from_csr(&at, c, sigma)?),
            nnz: a.nnz(),
        })
    }

    /// Wrap a general matrix with the default `(C = 8, sigma = 64)` geometry.
    ///
    /// # Errors
    /// Propagates [`SellError`] if the geometry is unrepresentable.
    pub fn general_default(a: &Csr) -> Result<Self, SellError> {
        Self::general(a, DEFAULT_SELL_C, DEFAULT_SELL_SIGMA)
    }

    /// Access the wrapped SELL matrix.
    #[must_use]
    pub fn matrix(&self) -> &Sell {
        &self.a
    }

    fn apply_sell(&self, matrix: &Sell, x: &[f64], y: &mut [f64]) {
        let plan = solver_exec_plan();
        if plan.workers > 1 && self.nnz >= plan.spmv_min_nnz {
            matrix.spmv_chunked_sharded(x, y, plan.workers);
        } else {
            matrix.spmv_chunked(x, y);
        }
    }
}

impl LinearOp for SellOp {
    fn n(&self) -> usize {
        self.a.nrows()
    }

    fn apply(&self, x: &[f64], y: &mut [f64]) {
        self.apply_sell(&self.a, x, y);
    }

    fn apply_transpose(&self, x: &[f64], y: &mut [f64]) {
        match &self.at {
            Some(at) => self.apply_sell(at, x, y),
            // Symmetric constructor asserts A == A^T.
            None => self.apply_sell(&self.a, x, y),
        }
    }

    fn apply_controlled(
        &self,
        x: &[f64],
        y: &mut [f64],
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<(), OperatorApplyError> {
        self.a
            .spmv_with_checkpoint(x, y, || if cancelled() { Err(()) } else { Ok(()) })
            .map_err(OperatorApplyError::from)
    }

    fn apply_transpose_controlled(
        &self,
        x: &[f64],
        y: &mut [f64],
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<(), OperatorApplyError> {
        self.at
            .as_ref()
            .unwrap_or(&self.a)
            .spmv_with_checkpoint(x, y, || if cancelled() { Err(()) } else { Ok(()) })
            .map_err(OperatorApplyError::from)
    }

    fn apply_abs(&self, x: &[f64], y: &mut [f64]) -> Option<usize> {
        Some(self.a.spmv_abs(x, y))
    }
}
