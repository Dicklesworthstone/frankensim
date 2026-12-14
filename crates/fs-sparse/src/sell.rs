//! SELL-C-σ — sliced ELL with row sorting (plan §6.2): rows are grouped into
//! chunks of C, and within a sorting window of σ rows, sorted by descending
//! length so chunk widths hug the real work. The layout is column-of-chunk
//! major (lane-fastest), which is exactly what a C-wide SIMD kernel wants on
//! both NEON and AVX-512.
//!
//! v1 determinism decision: per-row lengths are STORED and the scalar kernel
//! iterates each lane to its true length — pad slots exist physically (for
//! the future SIMD lane) but are never read, so SpMV is bit-identical to CSR
//! by construction instead of "identical modulo signed-zero pad accidents".
//! The SIMD kernel (perf follow-up bead) must preserve this equality or
//! justify a golden-hash bump.

use crate::Csr;
use crate::checked_assembly::{BuildContext, array_bytes, reserve_vec, stable_sort_indices};
use crate::{SparseBuildError, SparseBuildLimits};

/// Structured refusal from [`Sell::from_csr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SellError {
    /// A SELL chunk must contain at least one lane.
    InvalidChunkHeight {
        /// The refused chunk height.
        chunk_height: usize,
    },
    /// The requested layout cannot be represented by `usize` storage offsets.
    GeometryOverflow {
        /// Layout operation whose result was not representable.
        operation: &'static str,
        /// Left operand of the checked operation.
        lhs: usize,
        /// Right operand of the checked operation.
        rhs: usize,
    },
}

impl std::fmt::Display for SellError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SellError::InvalidChunkHeight { chunk_height } => {
                write!(
                    f,
                    "SELL chunk height must be at least 1, got {chunk_height}"
                )
            }
            SellError::GeometryOverflow {
                operation,
                lhs,
                rhs,
            } => write!(
                f,
                "SELL geometry overflow while {operation}: operands {lhs} and {rhs}"
            ),
        }
    }
}

impl std::error::Error for SellError {}

fn checked_geometry_add(
    operation: &'static str,
    lhs: usize,
    rhs: usize,
) -> Result<usize, SellError> {
    lhs.checked_add(rhs).ok_or(SellError::GeometryOverflow {
        operation,
        lhs,
        rhs,
    })
}

fn checked_geometry_mul(
    operation: &'static str,
    lhs: usize,
    rhs: usize,
) -> Result<usize, SellError> {
    lhs.checked_mul(rhs).ok_or(SellError::GeometryOverflow {
        operation,
        lhs,
        rhs,
    })
}

fn bounded_worker_count(requested: usize, useful_chunks: usize) -> usize {
    let host_parallelism = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    requested
        .max(1)
        .min(useful_chunks.max(1))
        .min(host_parallelism)
}

/// Sliced ELL with sorting window. Row `perm[r]`'s data lives in lane
/// `r % C` of chunk `r / C` (r is the SORTED position; `perm` maps sorted
/// position → original row).
#[derive(Debug, Clone, PartialEq)]
pub struct Sell {
    c: usize,
    sigma: usize,
    nrows: usize,
    ncols: usize,
    /// Sorted position → original row index.
    perm: Vec<usize>,
    /// Per sorted-position true row length.
    row_len: Vec<usize>,
    /// Chunk start offsets into `col_idx`/`vals` (len = nchunks + 1).
    chunk_ptr: Vec<usize>,
    /// Lane-fastest storage: entry k of lane l in chunk ch lives at
    /// `chunk_ptr[ch] + k * C + l`. Pad slots hold (0, 0.0) and are inert.
    col_idx: Vec<usize>,
    vals: Vec<f64>,
}

impl Sell {
    /// Convert from canonical CSR. `c` is the chunk height (≥ 1); `sigma`
    /// the sorting window in rows, rounded up to a multiple of `c`
    /// internally. Sorting is STABLE by descending length, so equal-length
    /// rows keep matrix order — the permutation is a pure function of the
    /// structure (deterministic).
    ///
    /// # Errors
    ///
    /// Returns [`SellError::InvalidChunkHeight`] when `c == 0`, or
    /// [`SellError::GeometryOverflow`] when the rounded sorting window or
    /// lane-fastest storage geometry cannot be represented by `usize`.
    pub fn from_csr(a: &Csr, c: usize, sigma: usize) -> Result<Sell, SellError> {
        if c == 0 {
            return Err(SellError::InvalidChunkHeight { chunk_height: c });
        }
        let sigma_chunks = sigma.max(c).div_ceil(c);
        let sigma = checked_geometry_mul("rounding sigma to chunk height", sigma_chunks, c)?;
        let nrows = a.nrows();
        let mut perm: Vec<usize> = (0..nrows).collect();
        for window in perm.chunks_mut(sigma) {
            window.sort_by_key(|&r| std::cmp::Reverse(a.row(r).0.len()));
        }
        let nchunks = nrows.div_ceil(c);
        let row_len: Vec<usize> = perm.iter().map(|&r| a.row(r).0.len()).collect();
        let chunk_ptr_len = checked_geometry_add("sizing the chunk pointer table", nchunks, 1)?;
        let mut chunk_ptr = vec![0usize; chunk_ptr_len];
        for ch in 0..nchunks {
            let row0 = checked_geometry_mul("locating a chunk row start", ch, c)?;
            let next_chunk = checked_geometry_add("locating the next chunk", ch, 1)?;
            let row1 = checked_geometry_mul("locating a chunk row end", next_chunk, c)?.min(nrows);
            let width = (row0..row1).map(|p| row_len[p]).max().unwrap_or(0);
            let chunk_slots = checked_geometry_mul("sizing a chunk", width, c)?;
            chunk_ptr[next_chunk] =
                checked_geometry_add("accumulating chunk storage", chunk_ptr[ch], chunk_slots)?;
        }
        let total = chunk_ptr[nchunks];
        let mut col_idx = vec![0usize; total];
        let mut vals = vec![0.0f64; total];
        for (pos, &orig) in perm.iter().enumerate() {
            let (ch, lane) = (pos / c, pos % c);
            let (cols, values) = a.row(orig);
            for (k, (&cc, &vv)) in cols.iter().zip(values).enumerate() {
                let stride = checked_geometry_mul("locating a SELL slot", k, c)?;
                let slot = checked_geometry_add("offsetting a SELL slot", chunk_ptr[ch], stride)?;
                let slot = checked_geometry_add("selecting a SELL lane", slot, lane)?;
                col_idx[slot] = cc;
                vals[slot] = vv;
            }
        }
        Ok(Sell {
            c,
            sigma,
            nrows,
            ncols: a.ncols(),
            perm,
            row_len,
            chunk_ptr,
            col_idx,
            vals,
        })
    }

    /// Convert canonical CSR with checked storage and bounded cooperative work.
    ///
    /// The layout and stable equal-length row order match [`Self::from_csr`].
    /// Sorting uses caller-budgeted scratch, and checkpoints also cover empty
    /// rows, initialization, padding, and entry copies. The limits cover new
    /// vector payloads (including sort scratch) and a conservative work bound;
    /// the borrowed CSR and allocator overhead are excluded. Output allocation
    /// is admitted after the exact padded layout is known. No partially built
    /// matrix is returned on refusal or an unwinding checkpoint panic.
    ///
    /// Allocation itself is not interruptible. A final checkpoint precedes
    /// returning the complete matrix. This is local construction atomicity,
    /// not an executor invocation or a wall-clock cancellation guarantee.
    ///
    /// # Errors
    /// Refuses invalid chunk geometry, overflow, work/memory limits, allocation
    /// failure, or the caller's unchanged checkpoint error.
    pub fn from_csr_with_checkpoint<E>(
        a: &Csr,
        c: usize,
        sigma: usize,
        limits: SparseBuildLimits,
        checkpoint: impl FnMut() -> Result<(), E>,
    ) -> Result<Self, SparseBuildError<E>> {
        if c == 0 {
            return Err(SparseBuildError::InvalidGeometry(
                "SELL chunk height must be positive",
            ));
        }
        let overflow = || SparseBuildError::DimensionOverflow;
        let sigma = sigma
            .max(c)
            .div_ceil(c)
            .checked_mul(c)
            .ok_or_else(overflow)?;
        let nrows = a.nrows();
        let nchunks = nrows.div_ceil(c);
        let pointer_len = nchunks.checked_add(1).ok_or_else(overflow)?;
        let scratch_len = nrows.min(sigma);
        let metadata_len = nrows
            .checked_mul(2)
            .and_then(|n| n.checked_add(scratch_len))
            .and_then(|n| n.checked_add(pointer_len))
            .ok_or_else(overflow)?;
        let metadata_bytes = array_bytes::<usize, E>(metadata_len)?;
        // Each merge level moves each index once, with at most one final copy
        // back. Twice the level count is a conservative bound for every window.
        let levels = if scratch_len <= 1 {
            0
        } else {
            usize::BITS as usize - (scratch_len - 1).leading_zeros() as usize
        };
        let per_row_work = levels
            .checked_mul(2)
            .and_then(|v| v.checked_add(5))
            .ok_or_else(overflow)?;
        let metadata_work = nrows
            .checked_mul(per_row_work)
            .and_then(|v| v.checked_add(scratch_len))
            .and_then(|v| v.checked_add(pointer_len))
            .ok_or_else(overflow)?;
        let mut context = BuildContext::new(limits, checkpoint);
        context.check_memory(metadata_bytes)?;
        context.check_work(metadata_work)?;
        context.checkpoint()?;
        let mut perm = reserve_vec::<usize, E>(nrows)?;
        let mut scratch = reserve_vec::<usize, E>(scratch_len)?;
        let mut row_len = reserve_vec::<usize, E>(nrows)?;
        let mut chunk_ptr = reserve_vec::<usize, E>(pointer_len)?;
        for row in 0..nrows {
            context.work(1)?;
            perm.push(row);
        }
        for _ in 0..scratch_len {
            context.work(1)?;
            scratch.push(0);
        }
        for window in perm.chunks_mut(sigma) {
            let len = window.len();
            stable_sort_indices(
                window,
                &mut scratch[..len],
                |left, right| a.row(right).0.len().cmp(&a.row(left).0.len()),
                &mut context,
            )?;
        }
        for &row in &perm {
            context.work(1)?;
            row_len.push(a.row(row).0.len());
        }
        context.work(1)?;
        chunk_ptr.push(0usize);
        for lengths in row_len.chunks(c) {
            let mut width = 0;
            for &len in lengths {
                context.work(1)?;
                width = width.max(len);
            }
            let slots = width.checked_mul(c).ok_or_else(overflow)?;
            let next = chunk_ptr
                .last()
                .unwrap()
                .checked_add(slots)
                .ok_or_else(overflow)?;
            context.work(1)?;
            chunk_ptr.push(next);
        }
        let total = *chunk_ptr.last().unwrap();
        let payload_bytes = array_bytes::<usize, E>(total)?
            .checked_add(array_bytes::<f64, E>(total)?)
            .and_then(|bytes| bytes.checked_add(metadata_bytes))
            .ok_or_else(overflow)?;
        let work = metadata_work
            .checked_add(total)
            .and_then(|work| work.checked_add(a.nnz()))
            .ok_or_else(overflow)?;
        context.check_memory(payload_bytes)?;
        context.check_work(work)?;
        context.checkpoint()?;
        let mut col_idx = reserve_vec::<usize, E>(total)?;
        let mut vals = reserve_vec::<f64, E>(total)?;
        for _ in 0..total {
            context.work(1)?;
            col_idx.push(0);
            vals.push(0.0);
        }
        for (pos, &orig) in perm.iter().enumerate() {
            context.work(1)?;
            let (ch, lane) = (pos / c, pos % c);
            let (cols, values) = a.row(orig);
            for (k, (&column, &value)) in cols.iter().zip(values).enumerate() {
                context.work(1)?;
                // Layout admission above bounds every stride and offset by
                // total; padding remains untouched and never enters arithmetic.
                let slot = chunk_ptr[ch] + k * c + lane;
                col_idx[slot] = column;
                vals[slot] = value;
            }
        }
        context.checkpoint()?;
        Ok(Self {
            c,
            sigma,
            nrows,
            ncols: a.ncols(),
            perm,
            row_len,
            chunk_ptr,
            col_idx,
            vals,
        })
    }

    /// Exact (bitwise-lossless) expansion back to CSR: true row lengths are
    /// stored, so stored zeros and all values survive unchanged.
    #[must_use]
    pub fn to_csr(&self) -> Csr {
        self.to_csr_with_checkpoint(SparseBuildLimits::UNLIMITED, || {
            Ok::<(), std::convert::Infallible>(())
        })
        .expect("SELL expansion requires representable, available CSR storage")
    }

    /// Expand to canonical CSR using flat, fallible output buffers.
    ///
    /// No per-row allocations or padding traversal are needed. Original row
    /// order, explicit zeros, and all value bits are retained. Checkpoints
    /// cover row scans, output initialization, and copies, with the same limit
    /// and publication semantics as [`Self::from_csr_with_checkpoint`].
    ///
    /// # Errors
    /// Refuses overflow, work/memory limits, allocation failure, or the caller's
    /// unchanged checkpoint error, leaving the source matrix unchanged.
    pub fn to_csr_with_checkpoint<E>(
        &self,
        limits: SparseBuildLimits,
        checkpoint: impl FnMut() -> Result<(), E>,
    ) -> Result<Csr, SparseBuildError<E>> {
        let overflow = || SparseBuildError::DimensionOverflow;
        let pointer_len = self.nrows.checked_add(1).ok_or_else(overflow)?;
        let mut context = BuildContext::new(limits, checkpoint);
        context.check_work(self.nrows)?;
        context.checkpoint()?;
        let mut nnz = 0usize;
        for &len in &self.row_len {
            context.work(1)?;
            nnz = nnz.checked_add(len).ok_or_else(overflow)?;
        }
        let values_bytes = array_bytes::<f64, E>(nnz)?;
        let bytes = array_bytes::<usize, E>(pointer_len)?
            .checked_add(array_bytes::<usize, E>(nnz)?)
            .and_then(|bytes| bytes.checked_add(values_bytes))
            .ok_or_else(overflow)?;
        let work = self
            .nrows
            .checked_mul(5)
            .and_then(|work| work.checked_add(1))
            .and_then(|work| {
                nnz.checked_mul(2)
                    .and_then(|entries| work.checked_add(entries))
            })
            .ok_or_else(overflow)?;
        context.check_memory(bytes)?;
        context.check_work(work)?;
        context.checkpoint()?;
        let mut row_ptr = reserve_vec::<usize, E>(pointer_len)?;
        let mut col_idx = reserve_vec::<usize, E>(nnz)?;
        let mut vals = reserve_vec::<f64, E>(nnz)?;
        for _ in 0..pointer_len {
            context.work(1)?;
            row_ptr.push(0usize);
        }
        for (pos, &orig) in self.perm.iter().enumerate() {
            context.work(1)?;
            row_ptr[orig + 1] = self.row_len[pos];
        }
        for row in 0..self.nrows {
            context.work(1)?;
            row_ptr[row + 1] += row_ptr[row];
        }
        for _ in 0..nnz {
            context.work(1)?;
            col_idx.push(0);
            vals.push(0.0);
        }
        for (pos, &orig) in self.perm.iter().enumerate() {
            context.work(1)?;
            let base = self.chunk_ptr[pos / self.c] + pos % self.c;
            for k in 0..self.row_len[pos] {
                context.work(1)?;
                let slot = base + k * self.c;
                col_idx[row_ptr[orig] + k] = self.col_idx[slot];
                vals[row_ptr[orig] + k] = self.vals[slot];
            }
        }
        context.checkpoint()?;
        // SELL came from canonical CSR; permutation changes only row layout,
        // so its true entries already establish CSR's ascending-column law.
        Ok(Csr {
            nrows: self.nrows,
            ncols: self.ncols,
            row_ptr,
            col_idx,
            vals,
        })
    }

    /// Rows.
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Columns.
    #[must_use]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Compute `y = A x` with bounded checkpoints and staged publication.
    /// True row lengths exclude padding from arithmetic; the original row
    /// permutation and ascending-column FMA sequence remain unchanged.
    /// See [`Csr::spmv_with_checkpoint`] for allocation/publication semantics.
    pub fn spmv_with_checkpoint<E>(
        &self,
        x: &[f64],
        y: &mut [f64],
        checkpoint: impl FnMut() -> Result<(), E>,
    ) -> Result<(), crate::SparseApplyError<E>> {
        self.spmm_with_checkpoint(x, 1, y, checkpoint)
    }

    /// Row-major `Y = A X`, with cancellation inside wide slices and RHS
    /// tiles. No CSR conversion occurs. A refusal leaves all of `y` unchanged;
    /// successful entries follow the same arithmetic as [`Self::spmm`].
    /// See [`Csr::spmv_with_checkpoint`] for the local atomicity boundary.
    pub fn spmm_with_checkpoint<E>(
        &self,
        x: &[f64],
        nrhs: usize,
        y: &mut [f64],
        checkpoint: impl FnMut() -> Result<(), E>,
    ) -> Result<(), crate::SparseApplyError<E>> {
        crate::checked_apply::apply(
            self.nrows,
            self.ncols,
            x.len(),
            nrhs,
            y,
            checkpoint,
            |out, poll| crate::fma::sell_checkpointed_dispatch(self, x, nrhs, out, poll),
        )
    }

    #[allow(clippy::inline_always)] // inherit the registered FMA capsule
    #[inline(always)]
    pub(crate) fn spmm_checkpointed_body<E, F: FnMut() -> Result<(), E>>(
        &self,
        x: &[f64],
        nrhs: usize,
        y: &mut [f64],
        poll: &mut crate::checked_apply::WorkPoll<F>,
    ) -> Result<(), E> {
        const WIDTH: usize = 8;
        for first in (0..nrhs).step_by(WIDTH) {
            let width = WIDTH.min(nrhs - first);
            for (position, &row) in self.perm.iter().enumerate() {
                poll.work()?;
                let mut sums = [0.0; WIDTH];
                let start = self.chunk_ptr[position / self.c] + position % self.c;
                for k in 0..self.row_len[position] {
                    poll.work()?;
                    let slot = start + k * self.c;
                    let offset = self.col_idx[slot] * nrhs + first;
                    let value = self.vals[slot];
                    for (sum, &rhs) in sums[..width].iter_mut().zip(&x[offset..offset + width]) {
                        poll.work()?;
                        *sum = value.mul_add(rhs, *sum);
                    }
                }
                let offset = row * nrhs + first;
                for (out, &sum) in y[offset..offset + width].iter_mut().zip(&sums[..width]) {
                    poll.work()?;
                    *out = sum;
                }
            }
        }
        Ok(())
    }

    /// Physical slots including padding (the quantity the perf bead's
    /// padding-overhead metric is computed from).
    #[must_use]
    pub fn physical_slots(&self) -> usize {
        self.vals.len()
    }

    /// Chunk height C.
    #[must_use]
    pub fn chunk_height(&self) -> usize {
        self.c
    }

    /// Sorting window σ (as rounded internally).
    #[must_use]
    pub fn sorting_window(&self) -> usize {
        self.sigma
    }

    /// Entrywise absolute-term action `y[r] = sum_j |a_{rj}| |x_j|`, skipping
    /// pad slots via stored logical row lengths and returning the longest row.
    pub fn spmv_abs(&self, x: &[f64], y: &mut [f64]) -> usize {
        assert_eq!(x.len(), self.ncols, "spmv_abs: x length");
        assert_eq!(y.len(), self.nrows, "spmv_abs: y length");
        let c = self.c;
        let mut longest = 0_usize;
        for srow in 0..self.nrows {
            let ch = srow / c;
            let lane = srow % c;
            let base = self.chunk_ptr[ch];
            let len = self.row_len[srow];
            let mut sum = 0.0_f64;
            for k in 0..len {
                let slot = base + k * c + lane;
                sum = self.vals[slot]
                    .abs()
                    .mul_add(x[self.col_idx[slot]].abs(), sum);
            }
            y[self.perm[srow]] = sum;
            longest = longest.max(len);
        }
        longest
    }

    /// y = A·x, bit-identical to CSR SpMV: each lane accumulates its row's
    /// entries in ascending-column order with fused mul_add, iterating to the
    /// TRUE row length (pads never read).
    pub fn spmv(&self, x: &[f64], y: &mut [f64]) {
        assert_eq!(
            x.len(),
            self.ncols,
            "spmv: x length must equal ncols {}",
            self.ncols
        );
        assert_eq!(
            y.len(),
            self.nrows,
            "spmv: y length must equal nrows {}",
            self.nrows
        );
        crate::fma::sell_spmv_dispatch(self, x, y);
    }

    /// Y = A·X for row-major X (ncols × nrhs) and Y (nrows × nrhs).
    /// Reads the true row lengths directly from SELL storage, never padding;
    /// sorted rows are scattered back to their original positions. Each
    /// right-hand side follows CSR's ascending-column FMA accumulation.
    /// Uses eight stack accumulators and the existing runtime FMA dispatch.
    pub fn spmm_blocked(&self, x: &[f64], nrhs: usize, y: &mut [f64]) {
        let x_len = self.ncols.checked_mul(nrhs).expect("spmm: X size overflow");
        let y_len = self.nrows.checked_mul(nrhs).expect("spmm: Y size overflow");
        assert_eq!(x.len(), x_len, "spmm: X is ncols x nrhs");
        assert_eq!(y.len(), y_len, "spmm: Y is nrows x nrhs");
        crate::fma::sell_spmm_blocked_dispatch(self, x, nrhs, y);
    }

    /// RHS-tiled SELL body, inlined into the existing FMA capsule.
    #[allow(clippy::inline_always)] // required to inherit the target-feature FMA capsule
    #[inline(always)]
    pub(crate) fn spmm_blocked_body(&self, x: &[f64], nrhs: usize, y: &mut [f64]) {
        if nrhs == 0 || self.nrows == 0 {
            return;
        }
        const NB: usize = 8;
        let mut acc = [0.0f64; NB];
        for j0 in (0..nrhs).step_by(NB) {
            let width = NB.min(nrhs - j0);
            for (pos, &orig) in self.perm.iter().enumerate() {
                let (ch, lane) = (pos / self.c, pos % self.c);
                acc[..width].fill(0.0);
                for k in 0..self.row_len[pos] {
                    let slot = self.chunk_ptr[ch] + k * self.c + lane;
                    let x_offset = self.col_idx[slot] * nrhs + j0;
                    for (a, &v) in acc[..width].iter_mut().zip(&x[x_offset..x_offset + width]) {
                        *a = self.vals[slot].mul_add(v, *a);
                    }
                }
                let dst = orig * nrhs + j0;
                y[dst..dst + width].copy_from_slice(&acc[..width]);
            }
        }
    }

    /// Y = A * X for row-major X (ncols * nrhs) and Y (nrows * nrhs).
    ///
    /// Traverses SELL storage directly and writes rows in original matrix order.
    /// Each RHS follows [`Self::spmv`]'s ascending-column FMA sequence; neither
    /// ragged lanes nor row padding read X. No conversion or scratch allocation
    /// is performed. Shape/overflow errors panic before changing Y. Zero RHS
    /// count requires empty buffers; empty rows produce positive zero.
    pub fn spmm(&self, x: &[f64], nrhs: usize, y: &mut [f64]) {
        let x_len = self
            .ncols
            .checked_mul(nrhs)
            .expect("spmm: RHS dimensions ncols*nrhs overflow usize");
        let y_len = self
            .nrows
            .checked_mul(nrhs)
            .expect("spmm: output dimensions nrows*nrhs overflow usize");
        assert_eq!(x.len(), x_len, "spmm: X must be ncols*nrhs");
        assert_eq!(y.len(), y_len, "spmm: Y must be nrows*nrhs");
        if nrhs == 0 {
            return;
        }
        crate::fma::sell_spmm_dispatch(self, x, nrhs, y);
    }

    /// Direct batched SELL body, inlined into the existing FMA capsule.
    #[allow(clippy::inline_always)] // required to inherit the target-feature FMA capsule
    #[inline(always)]
    pub(crate) fn spmm_body(&self, x: &[f64], nrhs: usize, y: &mut [f64]) {
        for (pos, &original_row) in self.perm.iter().enumerate() {
            let (chunk, lane) = (pos / self.c, pos % self.c);
            let out = &mut y[original_row * nrhs..][..nrhs];
            out.fill(0.0);
            for entry in 0..self.row_len[pos] {
                let index = self.chunk_ptr[chunk] + entry * self.c + lane;
                let value = self.vals[index];
                let xrow = &x[self.col_idx[index] * nrhs..][..nrhs];
                for (output, &input) in out.iter_mut().zip(xrow) {
                    *output = value.mul_add(input, *output);
                }
            }
        }
    }

    /// The spmv loop body — recompiled by the x86 FMA-codegen capsule
    /// (bead nabk); MUST stay `inline(always)`.
    #[allow(clippy::inline_always)] // required to inherit the target-feature FMA capsule
    #[inline(always)]
    pub(crate) fn spmv_body(&self, x: &[f64], y: &mut [f64]) {
        for (pos, &orig) in self.perm.iter().enumerate() {
            let (ch, lane) = (pos / self.c, pos % self.c);
            let mut acc = 0.0f64;
            for k in 0..self.row_len[pos] {
                let idx = self.chunk_ptr[ch] + k * self.c + lane;
                acc = self.vals[idx].mul_add(x[self.col_idx[idx]], acc);
            }
            y[orig] = acc;
        }
    }
}

impl Sell {
    /// CHUNK-MAJOR SpMV (bead wsbf segment 2): processes each chunk's
    /// C lanes together — per k, the C (col, val) entries are
    /// CONTIGUOUS (lane-fastest storage), so the inner loop is the
    /// SIMD shape fs-tilelang's lane width names, and the C
    /// independent accumulator chains break the per-row FMA latency
    /// bound the roofline lane measured on the CSR kernels.
    ///
    /// DETERMINISM: per-lane accumulation is k-ascending `mul_add`
    /// from +0.0 — the same order as [`Sell::spmv`] — and each lane
    /// stops at its stored logical row length. Physical pad slots are
    /// never read, including after an accumulation has produced −0.0.
    /// Bitwise equality with the row-major kernel is GATED in
    /// conformance.
    pub fn spmv_chunked(&self, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), self.ncols, "spmv: x length");
        assert_eq!(y.len(), self.nrows, "spmv: y length");
        crate::fma::sell_spmv_chunked_dispatch(self, x, y);
    }

    /// The chunk-major loop body — recompiled by the x86 FMA-codegen
    /// capsule (bead nabk); MUST stay `inline(always)`.
    #[allow(clippy::inline_always)] // required to inherit the target-feature FMA capsule
    #[inline(always)]
    pub(crate) fn spmv_chunked_body(&self, x: &[f64], y: &mut [f64]) {
        let c = self.c;
        let nchunks = self.chunk_ptr.len() - 1;
        if nchunks == 0 {
            return;
        }
        let mut acc = vec![0.0f64; c.min(self.nrows)];
        for ch in 0..nchunks {
            let base = self.chunk_ptr[ch];
            let kmax = (self.chunk_ptr[ch + 1] - base) / c;
            let row0 = ch.saturating_mul(c).min(self.nrows);
            let live = self.nrows.saturating_sub(row0).min(c);
            acc.fill(0.0);
            for k in 0..kmax {
                let off = base + k * c;
                let cols = &self.col_idx[off..off + c];
                let vals = &self.vals[off..off + c];
                for l in 0..live {
                    if k < self.row_len[row0 + l] {
                        acc[l] = vals[l].mul_add(x[cols[l]], acc[l]);
                    }
                }
            }
            for (l, &a) in acc.iter().enumerate().take(live) {
                y[self.perm[row0 + l]] = a;
            }
        }
    }

    /// The per-shard chunk-range body (staging pairs) — recompiled by
    /// the x86 FMA-codegen capsule (bead nabk); MUST stay
    /// `inline(always)`.
    #[allow(clippy::inline_always)] // required to inherit the target-feature FMA capsule
    #[inline(always)]
    pub(crate) fn shard_body(&self, x: &[f64], lo: usize, hi: usize) -> Vec<(usize, f64)> {
        if lo >= hi {
            return Vec::new();
        }
        let c = self.c;
        let row_lo = lo.saturating_mul(c).min(self.nrows);
        let row_hi = hi.saturating_mul(c).min(self.nrows);
        let mut out = Vec::with_capacity(row_hi - row_lo);
        let mut acc = vec![0.0f64; self.nrows.saturating_sub(row_lo).min(c)];
        for ch in lo..hi {
            let base = self.chunk_ptr[ch];
            let kmax = (self.chunk_ptr[ch + 1] - base) / c;
            let row0 = ch.saturating_mul(c).min(self.nrows);
            let live = self.nrows.saturating_sub(row0).min(c);
            acc.fill(0.0);
            for k in 0..kmax {
                let off = base + k * c;
                let cols = &self.col_idx[off..off + c];
                let vals = &self.vals[off..off + c];
                for l in 0..live {
                    if k < self.row_len[row0 + l] {
                        acc[l] = vals[l].mul_add(x[cols[l]], acc[l]);
                    }
                }
            }
            for (l, &a) in acc.iter().enumerate().take(live) {
                out.push((self.perm[row0 + l], a));
            }
        }
        out
    }

    /// Sharded chunk-major SpMV: disjoint chunk ranges on scoped
    /// threads; each thread writes only its own rows (perm within a
    /// chunk is thread-exclusive). Bitwise equal to [`Self::spmv_chunked`]
    /// at every thread count.
    pub fn spmv_chunked_sharded(&self, x: &[f64], y: &mut [f64], threads: usize) {
        assert_eq!(x.len(), self.ncols, "spmv: x length");
        assert_eq!(y.len(), self.nrows, "spmv: y length");
        let nchunks = self.chunk_ptr.len() - 1;
        if nchunks == 0 {
            return;
        }
        let t = bounded_worker_count(threads, nchunks);
        if t <= 1 {
            self.spmv_chunked(x, y);
            return;
        }
        let per = nchunks.div_ceil(t);
        // Each thread owns disjoint ROWS (chunks partition sorted rows;
        // perm is a bijection), so unsynchronized writes through a raw
        // pointer wrapper would be needed... instead: write into a
        // per-thread staging of (orig_row, value) pairs and apply
        // serially — the apply order is chunk-ascending, deterministic.
        let mut stages: Vec<Vec<(usize, f64)>> = Vec::with_capacity(t);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(t);
            let mut lo = 0usize;
            while lo < nchunks {
                let hi = lo.saturating_add(per).min(nchunks);
                handles.push(scope.spawn(move || {
                    // Closures are separate codegen units: target_feature
                    // does NOT propagate in, so the shard body dispatches
                    // HERE (one detection per shard — bead nabk).
                    crate::fma::sell_shard_dispatch(self, x, lo, hi)
                }));
                lo = hi;
            }
            for h in handles {
                stages.push(h.join().expect("chunk worker"));
            }
        });
        for stage in stages {
            for (r, v) in stage {
                y[r] = v;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{laplacian_2d, random_coo};

    fn value_bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    fn assert_csr_bits(left: &Csr, right: &Csr) {
        assert_eq!((left.nrows(), left.ncols()), (right.nrows(), right.ncols()));
        assert_eq!(left.row_ptr(), right.row_ptr());
        assert_eq!(left.col_idx(), right.col_idx());
        assert_eq!(value_bits(left.values()), value_bits(right.values()));
    }

    #[test]
    fn checked_conversion_preserves_layout_ties_and_ieee_bits() {
        let source = Csr::from_parts(
            9,
            usize::MAX,
            vec![0, 3, 3, 4, 4, 7, 7, 8, 9, 9],
            vec![0, 7, usize::MAX - 1, 3, 1, 5, 8, 9, 2],
            vec![
                -0.0,
                0.0,
                f64::from_bits(0x7ff8_0000_0000_0123),
                f64::INFINITY,
                1.0,
                -f64::from_bits(1),
                f64::NEG_INFINITY,
                4.0,
                -3.0,
            ],
        );
        for c in [1, 2, 4, 16] {
            for sigma in [c, 3 * c] {
                let reference = Sell::from_csr(&source, c, sigma).unwrap();
                let checked = Sell::from_csr_with_checkpoint(
                    &source,
                    c,
                    sigma,
                    SparseBuildLimits::UNLIMITED,
                    || Ok::<_, ()>(()),
                )
                .unwrap();
                assert_eq!(checked.perm, reference.perm);
                assert_eq!(checked.row_len, reference.row_len);
                assert_eq!(checked.chunk_ptr, reference.chunk_ptr);
                assert_eq!(checked.col_idx, reference.col_idx);
                assert_eq!(value_bits(&checked.vals), value_bits(&reference.vals));
                let roundtrip = checked
                    .to_csr_with_checkpoint(SparseBuildLimits::UNLIMITED, || Ok::<_, ()>(()))
                    .unwrap();
                assert_csr_bits(&source, &roundtrip);
                assert_csr_bits(&source, &checked.to_csr());
            }
        }
        // Rows of equal length retain original order, independently of the
        // ordinary converter used for the broader layout comparison above.
        let sorted =
            Sell::from_csr_with_checkpoint(&source, 1, 9, SparseBuildLimits::UNLIMITED, || {
                Ok::<_, ()>(())
            })
            .unwrap();
        assert_eq!(sorted.perm, [0, 4, 2, 6, 7, 1, 3, 5, 8]);
    }

    #[test]
    fn round_trip_is_bitwise_lossless() {
        for (n, c, sigma) in [(50usize, 4usize, 16usize), (64, 8, 8), (7, 4, 32)] {
            let a = random_coo(n, n, 5, 0x5E11 + n as u64).assemble();
            let s = Sell::from_csr(&a, c, sigma).expect("test SELL geometry is representable");
            let back = s.to_csr();
            assert_eq!(a.nnz(), back.nnz());
            for r in 0..n {
                let (c1, v1) = a.row(r);
                let (c2, v2) = back.row(r);
                assert_eq!(c1, c2, "row {r} pattern changed (C={c}, sigma={sigma})");
                assert!(v1.iter().zip(v2).all(|(x, y)| x.to_bits() == y.to_bits()));
            }
        }
    }

    #[test]
    fn checked_conversion_refuses_geometry_and_padded_limits() {
        let source = Csr::identity(1);
        let no_callback = || -> Result<(), ()> { panic!("geometry must refuse first") };
        assert!(matches!(
            Sell::from_csr_with_checkpoint(
                &source,
                0,
                1,
                SparseBuildLimits::UNLIMITED,
                no_callback,
            ),
            Err(SparseBuildError::InvalidGeometry(_))
        ));
        assert!(matches!(
            Sell::from_csr_with_checkpoint(
                &source,
                2,
                usize::MAX,
                SparseBuildLimits::UNLIMITED,
                no_callback,
            ),
            Err(SparseBuildError::DimensionOverflow)
        ));
        assert!(matches!(
            Sell::from_csr_with_checkpoint(
                &source,
                1,
                1,
                SparseBuildLimits {
                    max_work: 0,
                    max_bytes: usize::MAX
                },
                no_callback,
            ),
            Err(SparseBuildError::WorkBudget { .. })
        ));
        // A single entry does not authorize millions of padded output slots.
        let limits = SparseBuildLimits {
            max_work: usize::MAX,
            max_bytes: 1024,
        };
        assert!(matches!(
            Sell::from_csr_with_checkpoint(&source, 1_000_000, 1, limits, || Ok::<_, ()>(()),),
            Err(SparseBuildError::MemoryBudget { .. })
        ));
        assert!(matches!(
            Sell::from_csr_with_checkpoint(
                &source,
                usize::MAX,
                1,
                SparseBuildLimits::UNLIMITED,
                || Ok::<_, ()>(()),
            ),
            Err(SparseBuildError::DimensionOverflow)
        ));
        let one = Sell::from_csr(&source, 4, 8).unwrap();
        let bytes = 3 * size_of::<usize>() + size_of::<f64>();
        let exact = SparseBuildLimits {
            max_work: 8,
            max_bytes: bytes,
        };
        assert_csr_bits(
            &source,
            &one.to_csr_with_checkpoint(exact, || Ok::<_, ()>(()))
                .unwrap(),
        );
        for limits in [
            SparseBuildLimits {
                max_bytes: bytes - 1,
                ..exact
            },
            SparseBuildLimits {
                max_work: 7,
                ..exact
            },
        ] {
            assert!(
                one.to_csr_with_checkpoint(limits, || Ok::<_, ()>(()))
                    .is_err()
            );
        }
        let empty = Csr::identity(0);
        let huge_lanes = Sell::from_csr_with_checkpoint(
            &empty,
            usize::MAX,
            usize::MAX,
            SparseBuildLimits::UNLIMITED,
            || Ok::<_, ()>(()),
        )
        .unwrap();
        assert_eq!(huge_lanes.physical_slots(), 0);
        assert_csr_bits(&empty, &huge_lanes.to_csr());
    }

    #[test]
    fn checked_conversions_interrupt_every_checkpoint() {
        let source = random_coo(129, 200, 3, 0x4352).assemble();
        let before = source.clone();
        let mut calls = 0;
        let sell =
            Sell::from_csr_with_checkpoint(&source, 8, 128, SparseBuildLimits::UNLIMITED, || {
                calls += 1;
                Ok::<_, usize>(())
            })
            .unwrap();
        assert!(calls > 10, "sorting and padded copies must poll internally");
        for stop in 1..=calls {
            let mut reached = 0;
            let result = Sell::from_csr_with_checkpoint(
                &source,
                8,
                128,
                SparseBuildLimits::UNLIMITED,
                || {
                    reached += 1;
                    if reached == stop { Err(stop) } else { Ok(()) }
                },
            );
            assert_eq!(result.unwrap_err(), SparseBuildError::Interrupted(stop));
            assert_csr_bits(&source, &before);
        }
        let original_sell = sell.clone();
        calls = 0;
        sell.to_csr_with_checkpoint(SparseBuildLimits::UNLIMITED, || {
            calls += 1;
            Ok::<_, usize>(())
        })
        .unwrap();
        for stop in 1..=calls {
            let mut reached = 0;
            let result = sell.to_csr_with_checkpoint(SparseBuildLimits::UNLIMITED, || {
                reached += 1;
                if reached == stop { Err(stop) } else { Ok(()) }
            });
            assert_eq!(result.unwrap_err(), SparseBuildError::Interrupted(stop));
            assert_eq!(sell, original_sell);
        }
    }

    #[test]
    fn checked_conversion_polls_padding_empty_rows_and_unwinds_atomically() {
        let source = Csr::identity(1);
        let mut calls = 0;
        Sell::from_csr_with_checkpoint(&source, 4096, 4096, SparseBuildLimits::UNLIMITED, || {
            calls += 1;
            Ok::<_, ()>(())
        })
        .unwrap();
        assert!(calls >= 4096 / crate::BUILD_CHECKPOINT_WORK);
        let empty = Csr::from_parts(2048, usize::MAX, vec![0; 2049], vec![], vec![]);
        calls = 0;
        let empty_sell =
            Sell::from_csr_with_checkpoint(&empty, 8, 128, SparseBuildLimits::UNLIMITED, || {
                calls += 1;
                Ok::<_, ()>(())
            })
            .unwrap();
        assert!(calls >= 2048 / crate::BUILD_CHECKPOINT_WORK);
        calls = 0;
        empty_sell
            .to_csr_with_checkpoint(SparseBuildLimits::UNLIMITED, || {
                calls += 1;
                Ok::<_, ()>(())
            })
            .unwrap();
        assert!(calls >= 2048 / crate::BUILD_CHECKPOINT_WORK);
        let original = empty_sell.clone();
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut calls = 0;
            empty_sell.to_csr_with_checkpoint(SparseBuildLimits::UNLIMITED, || {
                calls += 1;
                assert!(calls != 4, "injected checkpoint panic");
                Ok::<_, ()>(())
            })
        }));
        assert!(panicked.is_err());
        assert_eq!(empty_sell, original);
    }

    #[test]
    fn spmv_bitwise_equals_csr() {
        let mut seed = 31u64;
        let mut lcg = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / (1u64 << 53) as f64 - 0.5
        };
        // Mixed shapes including a ragged final chunk and heavy row-length
        // skew (dense row + empty rows) to stress the permutation.
        for (n, c, sigma) in [(81usize, 4usize, 16usize), (64, 8, 64), (33, 16, 16)] {
            let mut coo = random_coo(n, n, 4, 0xACE + n as u64);
            for col in 0..n {
                coo.push(n / 2, col, 0.25); // dense row
            }
            let a = coo.assemble();
            let s = Sell::from_csr(&a, c, sigma).expect("test SELL geometry is representable");
            let x: Vec<f64> = (0..n).map(|_| lcg()).collect();
            let (mut y1, mut y2) = (vec![0.0; n], vec![0.0; n]);
            a.spmv(&x, &mut y1);
            s.spmv(&x, &mut y2);
            for r in 0..n {
                assert_eq!(
                    y1[r].to_bits(),
                    y2[r].to_bits(),
                    "SELL(C={c},sigma={sigma}) diverged from CSR at row {r}"
                );
            }
        }
        println!(
            "{{\"suite\":\"fs-sparse\",\"case\":\"sell-bitwise\",\"verdict\":\"pass\",\"detail\":\"SELL spmv == CSR spmv bitwise, 3 configs incl ragged+skewed\"}}"
        );
    }

    #[test]
    fn spmm_matches_csr_bitwise_with_sorting_and_padding() {
        for (n, c, sigma, nrhs) in [
            (81usize, 4usize, 16usize, 1usize),
            (64, 8, 64, 7),
            (33, 16, 16, 13),
            (7, 4, 32, 0),
        ] {
            let mut coo = random_coo(n, n, 4, 0x5E11 + n as u64);
            for col in 0..n {
                coo.push(n / 2, col, 0.25);
            }
            let a = coo.assemble();
            let s = Sell::from_csr(&a, c, sigma).expect("valid SELL geometry");
            let x: Vec<f64> = (0..n * nrhs).map(|k| (k as f64 * 0.013).cos()).collect();
            let (mut expected, mut actual) = (vec![0.0; n * nrhs], vec![0.0; n * nrhs]);
            a.spmm_blocked(&x, nrhs, &mut expected);
            s.spmm_blocked(&x, nrhs, &mut actual);
            assert!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "SELL C={c} sigma={sigma} nrhs={nrhs} must agree bitwise with CSR"
            );
        }
    }

    #[test]
    fn g5_spmm_matches_csr_and_portable_after_sorting() {
        let mut coo = crate::Coo::new(7, 9);
        coo.push(0, 7, 2.0);
        coo.push(2, 4, 3.0);
        coo.push(6, 0, -1.0);
        for col in 0..9 {
            coo.push(3, col, col as f64 * 0.125 - 0.5);
        }
        let a = coo.assemble();
        for (c, sigma) in [(1, 7), (4, 8), (16, 32)] {
            let s = Sell::from_csr(&a, c, sigma).unwrap();
            for nrhs in [0usize, 1, 2, 5, 17] {
                let x: Vec<f64> = (0..a.ncols() * nrhs)
                    .map(|i| (i % 19) as f64 * 0.125 - 1.0)
                    .collect();
                let mut expected = vec![0.0; a.nrows() * nrhs];
                let mut actual = vec![f64::NAN; expected.len()];
                let mut portable = actual.clone();
                let mut blocked = actual.clone();
                let mut blocked_portable = actual.clone();
                a.spmm(&x, nrhs, &mut expected);
                s.spmm(&x, nrhs, &mut actual);
                s.spmm_body(&x, nrhs, &mut portable);
                s.spmm_blocked(&x, nrhs, &mut blocked);
                s.spmm_blocked_body(&x, nrhs, &mut blocked_portable);
                for output in [&actual, &portable, &blocked, &blocked_portable] {
                    for (got, want) in output.iter().zip(&expected) {
                        assert_eq!(got.to_bits(), want.to_bits(), "SELL C={c}, RHS {nrhs}");
                    }
                }
            }
        }
    }

    #[test]
    fn g0_spmm_does_not_evaluate_padding() {
        let a = Csr::from_parts(
            3,
            4,
            vec![0, 1, 1, 3],
            vec![0, 0, 3],
            vec![-f64::from_bits(1), 0.0, 2.0],
        );
        let s = Sell::from_csr(&a, 4, 8).unwrap();
        let x = [
            0.25,
            1.0,
            f64::INFINITY,
            f64::NAN,
            f64::NAN,
            f64::NEG_INFINITY,
            2.0,
            -3.0,
        ];
        let mut expected = [0.0; 6];
        let mut actual = [f64::NAN; 6];
        a.spmm(&x, 2, &mut expected);
        s.spmm(&x, 2, &mut actual);
        assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
        assert_eq!(actual[0].to_bits(), (-0.0f64).to_bits());
        actual.fill(f64::NAN);
        s.spmm_blocked(&x, 2, &mut actual);
        assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
    }

    #[test]
    fn g0_spmm_handles_zero_axes() {
        let empty_columns = Csr::from_parts(3, 0, vec![0; 4], vec![], vec![]);
        let mut y = [f64::NAN; 9];
        Sell::from_csr(&empty_columns, 4, 8)
            .unwrap()
            .spmm(&[], 3, &mut y);
        assert!(y.iter().all(|v| v.to_bits() == 0));
        y.fill(f64::NAN);
        Sell::from_csr(&empty_columns, 4, 8)
            .unwrap()
            .spmm_blocked(&[], 3, &mut y);
        assert!(y.iter().all(|v| v.to_bits() == 0));
        let empty_rows = Csr::from_parts(0, 6, vec![0], vec![], vec![]);
        Sell::from_csr(&empty_rows, 4, 8)
            .unwrap()
            .spmm(&[f64::NAN; 18], 3, &mut []);
        Sell::from_csr(&empty_rows, 4, 8)
            .unwrap()
            .spmm_blocked(&[f64::NAN; 18], 3, &mut []);
        let empty = Sell::from_csr(&Csr::identity(0), 4, 8).unwrap();
        empty.spmm(&[], usize::MAX, &mut []);
        empty.spmm_blocked(&[], usize::MAX, &mut []);
        empty.spmm_blocked_body(&[], usize::MAX, &mut []);
    }

    #[test]
    fn g0_spmm_shape_refusals_leave_output_unchanged() {
        let s = Sell::from_csr(&Csr::identity(2), 4, 8).unwrap();
        for (x_len, nrhs, y_len) in [(3, 2, 4), (4, 2, 3), (0, usize::MAX, 4), (0, 0, 1)] {
            let x = vec![1.0; x_len];
            let mut y = vec![42.0; y_len];
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                s.spmm(&x, nrhs, &mut y);
            }));
            assert!(result.is_err());
            assert_eq!(y, vec![42.0; y_len]);
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                s.spmm_blocked(&x, nrhs, &mut y);
            }));
            assert!(result.is_err());
            assert_eq!(y, vec![42.0; y_len]);
        }
        let zero_columns = Csr::from_parts(2, 0, vec![0; 3], vec![], vec![]);
        let s = Sell::from_csr(&zero_columns, 4, 8).unwrap();
        let mut y = [42.0];
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            s.spmm(&[], usize::MAX, &mut y);
        }));
        assert!(
            result.is_err(),
            "output dimension overflow must be rejected"
        );
        assert_eq!(y, [42.0]);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            s.spmm_blocked(&[], usize::MAX, &mut y);
        }));
        assert!(
            result.is_err(),
            "blocked output dimension overflow must be rejected"
        );
        assert_eq!(y, [42.0]);
    }

    #[test]
    fn sorting_reduces_padding_on_skewed_rows() {
        // The reason sigma exists: with one dense row per window, sorting
        // within the window bounds the wide chunk count.
        let n = 64;
        let mut coo = random_coo(n, n, 2, 7);
        for col in 0..n {
            coo.push(0, col, 1.0);
        }
        let a = coo.assemble();
        let unsorted = Sell::from_csr(&a, 8, 8).expect("test SELL geometry is representable"); // sigma == C → no sorting effect
        let sorted = Sell::from_csr(&a, 8, 64).expect("test SELL geometry is representable");
        assert!(
            sorted.physical_slots() <= unsorted.physical_slots(),
            "sorting must not increase padding: {} vs {}",
            sorted.physical_slots(),
            unsorted.physical_slots()
        );
        // Laplacian is near-uniform: padding overhead should be tiny.
        let lap = laplacian_2d(16);
        let s = Sell::from_csr(&lap, 8, 64).expect("test SELL geometry is representable");
        let overhead = s.physical_slots() as f64 / lap.nnz() as f64;
        assert!(
            overhead < 1.35,
            "Laplacian SELL overhead {overhead} unexpectedly high"
        );
    }
}
