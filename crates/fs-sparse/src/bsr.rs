//! Block CSR — FEM vector-valued unknowns make dense r×c micro-blocks;
//! BSR stores them contiguously so the future SIMD lane gets
//! batched-small-dense-adjacent work (plan §6.2).
//!
//! Bitwise note: BSR visits stored entries in ascending global column
//! order, using the same fused accumulation as CSR. An occupancy mask
//! distinguishes padding from explicitly stored zeros: evaluating padding
//! would read unrelated NaNs/infinities and can change a negative zero
//! produced by underflow. Padding never participates in arithmetic.

use crate::checked_assembly::{BuildContext, array_bytes, reserve_vec, stable_sort_indices};
use crate::{Csr, SparseBuildError, SparseBuildLimits};

/// Block compressed sparse row with fixed r×c blocks (row-major within a
/// block). Block columns are strictly ascending within each block row.
#[derive(Debug, Clone, PartialEq)]
pub struct Bsr {
    br: usize,
    bc: usize,
    nrows: usize,
    ncols: usize,
    brow_ptr: Vec<usize>,
    bcol_idx: Vec<usize>,
    blocks: Vec<f64>,
    /// True only for entries present in the source CSR, including +/-0.0.
    stored: Vec<bool>,
}

impl Bsr {
    /// Convert from canonical CSR. Panics (structured) unless dimensions are
    /// divisible by the block shape — padding a matrix is a MODELING decision
    /// the caller must make explicitly, not something a format conversion
    /// invents. Construction shares the bounded builder's linear compaction
    /// for single-row blocks and stable merges for larger block rows.
    #[must_use]
    pub fn from_csr(a: &Csr, br: usize, bc: usize) -> Bsr {
        assert!(br >= 1 && bc >= 1, "block shape must be at least 1x1");
        assert!(
            a.nrows().is_multiple_of(br) && a.ncols().is_multiple_of(bc),
            "matrix {}x{} not divisible by block {}x{}",
            a.nrows(),
            a.ncols(),
            br,
            bc
        );
        br.checked_mul(bc).expect("bsr: block area overflows usize");
        match Self::from_csr_with_checkpoint(a, br, bc, SparseBuildLimits::UNLIMITED, || {
            Ok::<_, std::convert::Infallible>(())
        }) {
            Ok(result) => result,
            Err(SparseBuildError::DimensionOverflow) => {
                panic!("bsr: block storage overflows usize")
            }
            Err(error) => panic!("bsr: {error}"),
        }
    }

    /// Convert canonical CSR with bounded checkpoints and explicit build limits.
    ///
    /// Values and occupancy are copied without arithmetic, preserving explicit
    /// signed zeros and NaN payloads. Block columns are sorted with a bounded
    /// merge, avoiding both quadratic insertion and scratch indexed by `ncols`.
    /// Single-row blocks are already ordered by canonical CSR, so they need
    /// only linear compaction and no sorting scratch. Trivial block rows also
    /// skip sorting.
    /// Scratch is at most the nonzero count of one block row; the retained
    /// block-column capacity is at most the source nonzero count. Limits cover
    /// that requested vector payload and padded blocks, not allocator overhead.
    ///
    /// Shape, representability and conservative work/byte requirements are
    /// checked before their allocations, including merge passes and the maximum
    /// block-search depth. Visited work is also charged during construction.
    /// Interruption or an unwinding callback panic leaves `a` unchanged;
    /// only a completed matrix is returned. Allocation/deallocation latency is
    /// not bounded by the cooperative checkpoints.
    pub fn from_csr_with_checkpoint<E>(
        a: &Csr,
        br: usize,
        bc: usize,
        limits: SparseBuildLimits,
        checkpoint: impl FnMut() -> Result<(), E>,
    ) -> Result<Self, SparseBuildError<E>> {
        if br == 0 || bc == 0 {
            return Err(SparseBuildError::InvalidGeometry(
                "block shape must be at least 1x1",
            ));
        }
        if !a.nrows().is_multiple_of(br) || !a.ncols().is_multiple_of(bc) {
            return Err(SparseBuildError::InvalidGeometry(
                "matrix dimensions must be divisible by the block shape",
            ));
        }
        let block_area = br
            .checked_mul(bc)
            .ok_or(SparseBuildError::DimensionOverflow)?;
        let nbrows = a.nrows() / br;
        let ptr_len = nbrows
            .checked_add(1)
            .ok_or(SparseBuildError::DimensionOverflow)?;
        let base_bytes = array_bytes::<usize, E>(ptr_len)?
            .checked_add(array_bytes::<usize, E>(a.nnz())?)
            .ok_or(SparseBuildError::DimensionOverflow)?;
        let initial_work = ptr_len
            .checked_add(a.nnz())
            .and_then(|n| n.checked_add(nbrows))
            .ok_or(SparseBuildError::DimensionOverflow)?;
        let mut ctx = BuildContext::new(limits, checkpoint);
        ctx.check_memory(base_bytes)?;
        ctx.check_work(initial_work)?;
        ctx.checkpoint()?;

        let mut max_row_entries = 0;
        let mut sorting_work = 0usize;
        for rb in 0..nbrows {
            ctx.work(1)?;
            let count = a.row_ptr[(rb + 1) * br] - a.row_ptr[rb * br];
            if br > 1 && count > 1 {
                max_row_entries = max_row_entries.max(count);
                // One full copy per merge pass, plus a final copy for odd
                // parity when the last pass leaves the result in scratch.
                let passes = (usize::BITS - (count - 1).leading_zeros()) as usize;
                sorting_work = sorting_work
                    .checked_add(
                        count
                            .checked_mul(passes + passes % 2)
                            .ok_or(SparseBuildError::DimensionOverflow)?,
                    )
                    .ok_or(SparseBuildError::DimensionOverflow)?;
            }
        }
        let sorting_bytes = base_bytes
            .checked_add(array_bytes::<usize, E>(max_row_entries)?)
            .ok_or(SparseBuildError::DimensionOverflow)?;
        ctx.check_memory(sorting_bytes)?;
        let sorting_total_work = ctx
            .work_used()
            .checked_add(ptr_len)
            .and_then(|n| n.checked_add(a.nnz().checked_mul(2)?))
            .and_then(|n| n.checked_add(max_row_entries))
            .and_then(|n| n.checked_add(nbrows))
            .and_then(|n| n.checked_add(sorting_work))
            .ok_or(SparseBuildError::DimensionOverflow)?;
        ctx.check_work(sorting_total_work)?;
        let mut brow_ptr = reserve_vec::<usize, E>(ptr_len)?;
        let mut bcol_idx = reserve_vec::<usize, E>(a.nnz())?;
        let mut scratch = reserve_vec::<usize, E>(max_row_entries)?;
        for _ in 0..ptr_len {
            ctx.work(1)?;
            brow_ptr.push(0);
        }
        for &column in &a.col_idx {
            ctx.work(1)?;
            bcol_idx.push(column / bc);
        }
        for _ in 0..max_row_entries {
            ctx.work(1)?;
            scratch.push(0);
        }

        let mut count = 0;
        let mut search_work = 0usize;
        for rb in 0..nbrows {
            ctx.work(1)?;
            let start = a.row_ptr[rb * br];
            let end = a.row_ptr[(rb + 1) * br];
            if br > 1 && end - start > 1 {
                stable_sort_indices(
                    &mut bcol_idx[start..end],
                    &mut scratch[..end - start],
                    |a, b| a.cmp(&b),
                    &mut ctx,
                )?;
            }
            let mut previous = None;
            for read in start..end {
                ctx.work(1)?;
                let column = bcol_idx[read];
                if previous != Some(column) {
                    // Every preceding row was compacted, so count <= read.
                    // No write can overwrite an unread sorted block column.
                    bcol_idx[count] = column;
                    count += 1;
                    previous = Some(column);
                }
            }
            brow_ptr[rb + 1] = count;
            let row_blocks = count - brow_ptr[rb];
            // Lower-bound search over k entries visits at most
            // floor(log2(k)) + 1 entries (zero for an empty block row).
            let search_depth = (usize::BITS - row_blocks.leading_zeros()) as usize;
            search_work = search_work
                .checked_add(
                    (end - start)
                        .checked_mul(search_depth)
                        .ok_or(SparseBuildError::DimensionOverflow)?,
                )
                .ok_or(SparseBuildError::DimensionOverflow)?;
        }
        bcol_idx.truncate(count);
        drop(scratch);

        let slots = count
            .checked_mul(block_area)
            .ok_or(SparseBuildError::DimensionOverflow)?;
        let block_bytes = array_bytes::<f64, E>(slots)?;
        let occupancy_bytes = array_bytes::<bool, E>(slots)?;
        let output_bytes = base_bytes
            .checked_add(block_bytes)
            .and_then(|n| n.checked_add(occupancy_bytes))
            .ok_or(SparseBuildError::DimensionOverflow)?;
        ctx.check_memory(output_bytes)?;
        let remaining_work = slots
            .checked_mul(2)
            .and_then(|n| n.checked_add(a.nrows()))
            .and_then(|n| n.checked_add(a.nnz().checked_mul(3)?))
            .and_then(|n| n.checked_add(search_work))
            .and_then(|n| n.checked_add(ctx.work_used()))
            .ok_or(SparseBuildError::DimensionOverflow)?;
        ctx.check_work(remaining_work)?;
        let mut blocks = reserve_vec::<f64, E>(slots)?;
        let mut stored = reserve_vec::<bool, E>(slots)?;
        for _ in 0..slots {
            ctx.work(2)?;
            blocks.push(0.0);
            stored.push(false);
        }
        for row in 0..a.nrows() {
            ctx.work(1)?;
            let rb = row / br;
            let local_row = row % br;
            let (columns, values) = a.row(row);
            for (&column, &value) in columns.iter().zip(values) {
                ctx.work(1)?;
                let cb = column / bc;
                let mut lo = brow_ptr[rb];
                let mut hi = brow_ptr[rb + 1];
                while lo < hi {
                    ctx.work(1)?;
                    let mid = lo + (hi - lo) / 2;
                    if bcol_idx[mid] < cb {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                debug_assert!(lo < brow_ptr[rb + 1] && bcol_idx[lo] == cb);
                let index = lo * block_area + local_row * bc + column % bc;
                ctx.work(2)?;
                blocks[index] = value;
                stored[index] = true;
            }
        }
        ctx.checkpoint()?;
        Ok(Self {
            br,
            bc,
            nrows: a.nrows(),
            ncols: a.ncols(),
            brow_ptr,
            bcol_idx,
            blocks,
            stored,
        })
    }

    /// Expand back to CSR, preserving the original pattern and value bits,
    /// including explicit signed zeros and non-finite values. Only padding
    /// introduced by blocking is dropped; occupancy is not inferred from value.
    #[must_use]
    pub fn to_csr(&self) -> Csr {
        let mut row_ptr = vec![0usize; self.nrows + 1];
        let mut col_idx = Vec::new();
        let mut vals = Vec::new();
        for rb in 0..self.brow_ptr.len() - 1 {
            for i in 0..self.br {
                let r = rb * self.br + i;
                for slot in self.brow_ptr[rb]..self.brow_ptr[rb + 1] {
                    let cb = self.bcol_idx[slot];
                    for j in 0..self.bc {
                        let index = slot * self.br * self.bc + i * self.bc + j;
                        if self.stored[index] {
                            col_idx.push(cb * self.bc + j);
                            vals.push(self.blocks[index]);
                        }
                    }
                }
                row_ptr[r + 1] = col_idx.len();
            }
        }
        Csr::from_parts(self.nrows, self.ncols, row_ptr, col_idx, vals)
    }

    /// Expand to canonical CSR with bounded checkpoints, including padding.
    ///
    /// Occupancy, not value, determines the preserved pattern. All value bits
    /// survive unchanged. Counted output storage is reserved fallibly before
    /// construction, and a refusal never exposes a partial matrix or changes
    /// this BSR. Limits and allocation latency have the same local scope as
    /// [`Self::from_csr_with_checkpoint`].
    pub fn to_csr_with_checkpoint<E>(
        &self,
        limits: SparseBuildLimits,
        checkpoint: impl FnMut() -> Result<(), E>,
    ) -> Result<Csr, SparseBuildError<E>> {
        let ptr_len = self
            .nrows
            .checked_add(1)
            .ok_or(SparseBuildError::DimensionOverflow)?;
        let ptr_bytes = array_bytes::<usize, E>(ptr_len)?;
        let mut ctx = BuildContext::new(limits, checkpoint);
        ctx.check_memory(ptr_bytes)?;
        ctx.check_work(self.stored.len())?;
        ctx.checkpoint()?;
        let mut nnz = 0;
        for &present in &self.stored {
            ctx.work(1)?;
            nnz += usize::from(present);
        }
        let col_bytes = array_bytes::<usize, E>(nnz)?;
        let val_bytes = array_bytes::<f64, E>(nnz)?;
        let output_bytes = ptr_bytes
            .checked_add(col_bytes)
            .and_then(|n| n.checked_add(val_bytes))
            .ok_or(SparseBuildError::DimensionOverflow)?;
        ctx.check_memory(output_bytes)?;
        let block_rows = self.brow_ptr.len() - 1;
        let remaining_work = ptr_len
            .checked_add(block_rows)
            .and_then(|n| n.checked_add(self.nrows))
            .and_then(|n| n.checked_add(self.nblocks().checked_mul(self.br)?))
            .and_then(|n| n.checked_add(self.stored.len()))
            .and_then(|n| n.checked_add(nnz.checked_mul(2)?))
            .and_then(|n| n.checked_add(ctx.work_used()))
            .ok_or(SparseBuildError::DimensionOverflow)?;
        ctx.check_work(remaining_work)?;
        let mut row_ptr = reserve_vec::<usize, E>(ptr_len)?;
        let mut col_idx = reserve_vec::<usize, E>(nnz)?;
        let mut vals = reserve_vec::<f64, E>(nnz)?;
        for _ in 0..ptr_len {
            ctx.work(1)?;
            row_ptr.push(0);
        }
        let block_area = self.br * self.bc;
        for rb in 0..block_rows {
            ctx.work(1)?;
            for i in 0..self.br {
                ctx.work(1)?;
                let row = rb * self.br + i;
                for slot in self.brow_ptr[rb]..self.brow_ptr[rb + 1] {
                    ctx.work(1)?;
                    let column = self.bcol_idx[slot] * self.bc;
                    let base = slot * block_area + i * self.bc;
                    for j in 0..self.bc {
                        ctx.work(1)?;
                        if self.stored[base + j] {
                            ctx.work(2)?;
                            col_idx.push(column + j);
                            vals.push(self.blocks[base + j]);
                        }
                    }
                }
                row_ptr[row + 1] = col_idx.len();
            }
        }
        ctx.checkpoint()?;
        // Ascending blocks and local columns reproduce canonical scalar rows.
        Ok(Csr {
            nrows: self.nrows,
            ncols: self.ncols,
            row_ptr,
            col_idx,
            vals,
        })
    }

    /// Rows (scalar).
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Columns (scalar).
    #[must_use]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Stored blocks.
    #[must_use]
    pub fn nblocks(&self) -> usize {
        self.bcol_idx.len()
    }

    /// y = A·x, bit-identical to CSR SpMV (ascending-column accumulation with
    /// fused mul_add; padding is skipped before reading x).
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
        crate::fma::bsr_spmv_dispatch(self, x, y);
    }

    /// Compute `y = A x` with bounded checkpoints and staged publication.
    /// Padding is visited for cancellation but never reads `x`. Successful
    /// values are bit-identical to [`Self::spmv`]. See
    /// [`Csr::spmv_with_checkpoint`] for allocation and publication semantics.
    pub fn spmv_with_checkpoint<E>(
        &self,
        x: &[f64],
        y: &mut [f64],
        checkpoint: impl FnMut() -> Result<(), E>,
    ) -> Result<(), crate::SparseApplyError<E>> {
        self.spmm_with_checkpoint(x, 1, y, checkpoint)
    }

    /// Row-major `Y = A X`, with bounded checkpoints inside blocks and RHS
    /// tiles, including padding. Refusal leaves the whole destination intact.
    /// Arithmetic matches [`Self::spmm`]; no CSR conversion is performed.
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
            |out, poll| crate::fma::bsr_checkpointed_dispatch(self, x, nrhs, out, poll),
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
            for rb in 0..self.brow_ptr.len() - 1 {
                poll.work()?;
                for i in 0..self.br {
                    poll.work()?;
                    let mut sums = [0.0; WIDTH];
                    for slot in self.brow_ptr[rb]..self.brow_ptr[rb + 1] {
                        poll.work()?;
                        let column = self.bcol_idx[slot] * self.bc;
                        let base = slot * self.br * self.bc + i * self.bc;
                        for j in 0..self.bc {
                            poll.work()?;
                            if !self.stored[base + j] {
                                continue;
                            }
                            let value = self.blocks[base + j];
                            let offset = (column + j) * nrhs + first;
                            for (sum, &rhs) in
                                sums[..width].iter_mut().zip(&x[offset..offset + width])
                            {
                                poll.work()?;
                                *sum = value.mul_add(rhs, *sum);
                            }
                        }
                    }
                    let offset = (rb * self.br + i) * nrhs + first;
                    for (out, &sum) in y[offset..offset + width].iter_mut().zip(&sums[..width]) {
                        poll.work()?;
                        *out = sum;
                    }
                }
            }
        }
        Ok(())
    }

    /// Y = A·X for row-major X (ncols × nrhs) and Y (nrows × nrhs).
    /// Traverses stored blocks directly, retaining scalar ascending-column
    /// accumulation and bitwise agreement with CSR's blocked SpMM. Padding
    /// is skipped before reading X. Uses eight stack accumulators and the
    /// same runtime FMA dispatch as the unblocked kernel.
    pub fn spmm_blocked(&self, x: &[f64], nrhs: usize, y: &mut [f64]) {
        let x_len = self.ncols.checked_mul(nrhs).expect("spmm: X size overflow");
        let y_len = self.nrows.checked_mul(nrhs).expect("spmm: Y size overflow");
        assert_eq!(x.len(), x_len, "spmm: X is ncols x nrhs");
        assert_eq!(y.len(), y_len, "spmm: Y is nrows x nrhs");
        crate::fma::bsr_spmm_blocked_dispatch(self, x, nrhs, y);
    }

    /// RHS-tiled block-row body, inlined into the existing FMA capsule.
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
            for rb in 0..self.brow_ptr.len() - 1 {
                for i in 0..self.br {
                    acc[..width].fill(0.0);
                    for slot in self.brow_ptr[rb]..self.brow_ptr[rb + 1] {
                        let cb = self.bcol_idx[slot];
                        let base = slot * self.br * self.bc + i * self.bc;
                        let block_row = &self.blocks[base..][..self.bc];
                        for (k, &value) in block_row.iter().enumerate() {
                            if !self.stored[base + k] {
                                continue;
                            }
                            let col_offset = (cb * self.bc + k) * nrhs + j0;
                            for (a, &v) in acc[..width]
                                .iter_mut()
                                .zip(&x[col_offset..col_offset + width])
                            {
                                *a = value.mul_add(v, *a);
                            }
                        }
                    }
                    let dst = (rb * self.br + i) * nrhs + j0;
                    y[dst..dst + width].copy_from_slice(&acc[..width]);
                }
            }
        }
    }

    /// Y = A * X for row-major X (ncols * nrhs) and Y (nrows * nrhs).
    ///
    /// Uses the block storage directly without conversion or scratch allocation.
    /// Each RHS follows the same stored-column FMA sequence as [`Self::spmv`].
    /// Explicit zeros participate; padding never reads X. Shape/overflow
    /// errors panic before changing Y. Zero RHS count is admitted with empty
    /// buffers, and empty rows overwrite their output with positive zero.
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
        crate::fma::bsr_spmm_dispatch(self, x, nrhs, y);
    }

    /// Direct batched block-row body, inlined into the existing FMA capsule.
    #[allow(clippy::inline_always)] // required to inherit the target-feature FMA capsule
    #[inline(always)]
    pub(crate) fn spmm_body(&self, x: &[f64], nrhs: usize, y: &mut [f64]) {
        for rb in 0..self.brow_ptr.len() - 1 {
            for i in 0..self.br {
                let row = rb * self.br + i;
                let out = &mut y[row * nrhs..][..nrhs];
                out.fill(0.0);
                for slot in self.brow_ptr[rb]..self.brow_ptr[rb + 1] {
                    let column0 = self.bcol_idx[slot] * self.bc;
                    let base = slot * self.br * self.bc + i * self.bc;
                    for j in 0..self.bc {
                        if self.stored[base + j] {
                            let value = self.blocks[base + j];
                            let xrow = &x[(column0 + j) * nrhs..][..nrhs];
                            for (output, &input) in out.iter_mut().zip(xrow) {
                                *output = value.mul_add(input, *output);
                            }
                        }
                    }
                }
            }
        }
    }

    /// The spmv loop body, extracted so the x86 FMA-codegen capsule can
    /// recompile it under `target_feature` (bead nabk). MUST stay
    /// `inline(always)`: a non-inlined call keeps baseline codegen and
    /// the per-element libm `fma()` call.
    #[allow(clippy::inline_always)] // required to inherit the target-feature FMA capsule
    #[inline(always)]
    pub(crate) fn spmv_body(&self, x: &[f64], y: &mut [f64]) {
        for rb in 0..self.brow_ptr.len() - 1 {
            for i in 0..self.br {
                let mut acc = 0.0f64;
                for slot in self.brow_ptr[rb]..self.brow_ptr[rb + 1] {
                    let cb = self.bcol_idx[slot];
                    let base = slot * self.br * self.bc + i * self.bc;
                    let block_row = &self.blocks[base..][..self.bc];
                    for (j, &v) in block_row.iter().enumerate() {
                        if self.stored[base + j] {
                            acc = v.mul_add(x[cb * self.bc + j], acc);
                        }
                    }
                }
                y[rb * self.br + i] = acc;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{laplacian_2d, random_coo};

    fn assert_csr_value_bits(actual: &Csr, expected: &Csr) {
        assert_eq!(
            (actual.nrows, actual.ncols),
            (expected.nrows, expected.ncols)
        );
        assert_eq!(actual.row_ptr, expected.row_ptr);
        assert_eq!(actual.col_idx, expected.col_idx);
        assert_eq!(
            actual.vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected
                .vals
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
    }

    fn assert_bsr_value_bits(actual: &Bsr, expected: &Bsr) {
        assert_eq!(
            (actual.nrows, actual.ncols, actual.br, actual.bc),
            (expected.nrows, expected.ncols, expected.br, expected.bc)
        );
        assert_eq!(actual.brow_ptr, expected.brow_ptr);
        assert_eq!(actual.bcol_idx, expected.bcol_idx);
        assert_eq!(actual.stored, expected.stored);
        assert_eq!(
            actual
                .blocks
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected
                .blocks
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn checked_conversion_preserves_layout_occupancy_and_value_bits() {
        let special = Csr::from_parts(
            4,
            6,
            vec![0, 2, 2, 4, 5],
            vec![0, 5, 1, 4, 3],
            vec![
                -0.0,
                f64::from_bits(0x7ff8_0000_0000_0042),
                f64::INFINITY,
                0.0,
                -2.0,
            ],
        );
        for (a, shapes) in [
            (special, vec![(1, 1), (1, 3), (2, 2), (2, 3), (4, 6)]),
            (
                random_coo(12, 18, 7, 0xB5_4A).assemble(),
                vec![(2, 3), (3, 2), (4, 6)],
            ),
        ] {
            for (br, bc) in shapes {
                let expected = Bsr::from_csr(&a, br, bc);
                let actual =
                    Bsr::from_csr_with_checkpoint(&a, br, bc, SparseBuildLimits::UNLIMITED, || {
                        Ok::<_, ()>(())
                    })
                    .unwrap();
                assert_bsr_value_bits(&actual, &expected);
                let back = actual
                    .to_csr_with_checkpoint(SparseBuildLimits::UNLIMITED, || Ok::<_, ()>(()))
                    .unwrap();
                assert_csr_value_bits(&back, &a);
                assert_csr_value_bits(&back, &expected.to_csr());
            }
        }
    }

    #[test]
    fn checked_conversion_admits_empty_and_extremely_wide_sparse_matrices() {
        for a in [
            Csr::from_parts(0, usize::MAX, vec![0], vec![], vec![]),
            Csr::from_parts(3, 0, vec![0; 4], vec![], vec![]),
            Csr::from_parts(
                2,
                usize::MAX,
                vec![0, 1, 2],
                vec![usize::MAX - 1, 0],
                vec![-0.0, 2.0],
            ),
        ] {
            let limits = SparseBuildLimits {
                max_work: 128,
                max_bytes: 256,
            };
            let b = Bsr::from_csr_with_checkpoint(&a, 1, 1, limits, || Ok::<_, ()>(())).unwrap();
            let back = b
                .to_csr_with_checkpoint(limits, || Ok::<_, ()>(()))
                .unwrap();
            assert_csr_value_bits(&back, &a);
        }
    }

    #[test]
    fn checked_conversion_rejects_geometry_and_padding_budgets() {
        let a = Csr::identity(4);
        for (br, bc) in [(0, 1), (1, 0), (3, 2), (2, 3)] {
            let result = Bsr::from_csr_with_checkpoint(
                &a,
                br,
                bc,
                SparseBuildLimits::UNLIMITED,
                || -> Result<(), ()> { panic!("invalid shape must precede callbacks") },
            );
            assert!(matches!(result, Err(SparseBuildError::InvalidGeometry(_))));
        }
        let empty = Csr::from_parts(0, 2, vec![0], vec![], vec![]);
        assert!(matches!(
            Bsr::from_csr_with_checkpoint(
                &empty,
                usize::MAX,
                2,
                SparseBuildLimits::UNLIMITED,
                || -> Result<(), ()> { panic!("overflow must precede callbacks") },
            ),
            Err(SparseBuildError::DimensionOverflow)
        ));
        let impossible_padding =
            Csr::from_parts(1, usize::MAX, vec![0, 1], vec![usize::MAX - 1], vec![1.0]);
        assert!(matches!(
            Bsr::from_csr_with_checkpoint(
                &impossible_padding,
                1,
                usize::MAX,
                SparseBuildLimits::UNLIMITED,
                || Ok::<_, ()>(()),
            ),
            Err(SparseBuildError::DimensionOverflow)
        ));
        let padded = Csr::from_parts(1, 4096, vec![0, 1], vec![0], vec![-0.0]);
        let required_bytes = 3 * std::mem::size_of::<usize>() + 4096 * 9;
        let low_memory = SparseBuildLimits {
            max_work: usize::MAX,
            max_bytes: required_bytes - 1,
        };
        assert!(matches!(
            Bsr::from_csr_with_checkpoint(&padded, 1, 4096, low_memory, || Ok::<_, ()>(())),
            Err(SparseBuildError::MemoryBudget { required, limit })
                if required == required_bytes && limit == required_bytes - 1
        ));
        let low_work = SparseBuildLimits {
            max_work: 1024,
            max_bytes: usize::MAX,
        };
        assert!(matches!(
            Bsr::from_csr_with_checkpoint(&padded, 1, 4096, low_work, || Ok::<_, ()>(())),
            Err(SparseBuildError::WorkBudget { required, limit: 1024 }) if required >= 8192
        ));
        let exact_memory = SparseBuildLimits {
            max_work: usize::MAX,
            max_bytes: required_bytes,
        };
        let b = Bsr::from_csr_with_checkpoint(&padded, 1, 4096, exact_memory, || Ok::<_, ()>(()))
            .unwrap();
        let csr_bytes = 3 * std::mem::size_of::<usize>() + std::mem::size_of::<f64>();
        assert!(matches!(
            b.to_csr_with_checkpoint(
                SparseBuildLimits { max_work: usize::MAX, max_bytes: csr_bytes - 1 },
                || Ok::<_, ()>(()),
            ),
            Err(SparseBuildError::MemoryBudget { required, .. }) if required == csr_bytes
        ));
        assert!(matches!(
            b.to_csr_with_checkpoint(low_work, || Ok::<_, ()>(())),
            Err(SparseBuildError::WorkBudget { .. })
        ));
    }

    #[test]
    fn checked_conversion_admits_sorting_and_search_work_before_allocation() {
        // The second scalar row introduces an earlier block column, requiring
        // a merge rather than the single-row compaction fast path.
        let a = Csr::from_parts(2, 8, vec![0, 2, 3], vec![3, 7, 0], vec![2.0, 3.0, 1.0]);
        // The merge, copies and compaction cost 19 work units. Twelve padded
        // entries, two scalar rows and three two-comparison searches bring the
        // complete upper bound to 60. Both refusals happen at admission.
        for (limit, required) in [(18, 19), (59, 60)] {
            let mut calls = 0;
            let result = Bsr::from_csr_with_checkpoint(
                &a,
                2,
                2,
                SparseBuildLimits {
                    max_work: limit,
                    max_bytes: usize::MAX,
                },
                || {
                    calls += 1;
                    Ok::<_, ()>(())
                },
            );
            assert_eq!(
                result.unwrap_err(),
                SparseBuildError::WorkBudget { required, limit }
            );
            assert_eq!(calls, 1);
        }
        let b = Bsr::from_csr_with_checkpoint(
            &a,
            2,
            2,
            SparseBuildLimits {
                max_work: 60,
                max_bytes: usize::MAX,
            },
            || Ok::<_, ()>(()),
        )
        .expect("the admitted sort and search bound covers all visited work");
        // This layout is specified independently of either constructor: the
        // default API and the checked API now share their implementation.
        let expected = Bsr {
            br: 2,
            bc: 2,
            nrows: 2,
            ncols: 8,
            brow_ptr: vec![0, 3],
            bcol_idx: vec![0, 1, 3],
            blocks: vec![0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0],
            stored: vec![
                false, false, true, false, false, true, false, false, false, true, false, false,
            ],
        };
        assert_bsr_value_bits(&b, &expected);
        assert_bsr_value_bits(&Bsr::from_csr(&a, 2, 2), &expected);
        assert_csr_value_bits(&b.to_csr(), &a);
    }

    #[test]
    fn checked_conversion_compacts_canonical_single_rows_without_sorting() {
        let a = Csr::from_parts(1, 8, vec![0, 3], vec![0, 3, 7], vec![1.0, 2.0, 3.0]);
        // Canonical column order needs ten discovery work units and 38 in
        // total. Reintroducing merge passes or their scratch would exceed
        // this bound even though the result's layout is unchanged.
        for (limit, required) in [(9, 10), (37, 38)] {
            let result = Bsr::from_csr_with_checkpoint(
                &a,
                1,
                2,
                SparseBuildLimits {
                    max_work: limit,
                    max_bytes: usize::MAX,
                },
                || Ok::<_, ()>(()),
            );
            assert_eq!(
                result.unwrap_err(),
                SparseBuildError::WorkBudget { required, limit }
            );
        }
        let b = Bsr::from_csr_with_checkpoint(
            &a,
            1,
            2,
            SparseBuildLimits {
                max_work: 38,
                max_bytes: 5 * std::mem::size_of::<usize>() + 6 * 9,
            },
            || Ok::<_, ()>(()),
        )
        .expect("ordered block columns require no sorting scratch or passes");
        assert_eq!(b.brow_ptr, [0, 3]);
        assert_eq!(b.bcol_idx, [0, 1, 3]);
        assert_eq!(b.blocks, [1.0, 0.0, 0.0, 2.0, 0.0, 3.0]);
        assert_eq!(b.stored, [true, false, false, true, false, true]);
        assert_csr_value_bits(&b.to_csr(), &a);
    }

    #[test]
    fn checked_conversion_interrupts_every_checkpoint_without_mutating_sources() {
        let a = random_coo(4, 1024, 41, 0xB5_A701).assemble();
        let original = a.clone();
        let mut forward_calls = 0;
        let b = Bsr::from_csr_with_checkpoint(&a, 2, 512, SparseBuildLimits::UNLIMITED, || {
            forward_calls += 1;
            Ok::<_, usize>(())
        })
        .unwrap();
        assert!(
            forward_calls > b.blocks.len() / crate::BUILD_CHECKPOINT_WORK,
            "padding initialization must poll even for sparse block contents"
        );
        for stop in 1..=forward_calls {
            let mut calls = 0;
            let result =
                Bsr::from_csr_with_checkpoint(&a, 2, 512, SparseBuildLimits::UNLIMITED, || {
                    calls += 1;
                    if calls == stop { Err(stop) } else { Ok(()) }
                });
            assert_eq!(result.unwrap_err(), SparseBuildError::Interrupted(stop));
            assert_csr_value_bits(&a, &original);
        }
        let original_bsr = b.clone();
        let mut reverse_calls = 0;
        let back = b
            .to_csr_with_checkpoint(SparseBuildLimits::UNLIMITED, || {
                reverse_calls += 1;
                Ok::<_, usize>(())
            })
            .unwrap();
        assert_csr_value_bits(&back, &a);
        assert!(
            reverse_calls > b.blocks.len() / crate::BUILD_CHECKPOINT_WORK,
            "both occupancy and expansion scans must poll through padding"
        );
        for stop in 1..=reverse_calls {
            let mut calls = 0;
            let result = b.to_csr_with_checkpoint(SparseBuildLimits::UNLIMITED, || {
                calls += 1;
                if calls == stop { Err(stop) } else { Ok(()) }
            });
            assert_eq!(result.unwrap_err(), SparseBuildError::Interrupted(stop));
            assert_bsr_value_bits(&b, &original_bsr);
        }
        let mut calls = 0;
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = Bsr::from_csr_with_checkpoint(&a, 2, 512, SparseBuildLimits::UNLIMITED, || {
                calls += 1;
                assert!(calls != forward_calls / 2, "unwinding forward checkpoint");
                Ok::<_, ()>(())
            });
        }));
        assert!(panic.is_err());
        assert_csr_value_bits(&a, &original);
        let mut calls = 0;
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = b.to_csr_with_checkpoint(SparseBuildLimits::UNLIMITED, || {
                calls += 1;
                assert!(calls != reverse_calls / 2, "unwinding reverse checkpoint");
                Ok::<_, ()>(())
            });
        }));
        assert!(panic.is_err());
        assert_bsr_value_bits(&b, &original_bsr);
    }

    #[test]
    fn round_trip_dense_bitwise_and_structural() {
        // Semantically lossless: dense expansion identical (bitwise).
        let a = laplacian_2d(8); // 64x64, 2x2-blockable
        let b = Bsr::from_csr(&a, 2, 2);
        let back = b.to_csr();
        let (da, db) = (a.to_dense(), back.to_dense());
        assert!(
            da.iter().zip(&db).all(|(x, y)| x.to_bits() == y.to_bits()),
            "dense expansion changed through BSR"
        );
        // Structurally lossless when the pattern is block-aligned: a random
        // block-diagonal matrix reproduces the exact CSR.
        let mut coo = crate::Coo::new(12, 12);
        for blk in 0..4 {
            for i in 0..3 {
                for j in 0..3 {
                    coo.push(
                        blk * 3 + i,
                        blk * 3 + j,
                        f64::from(u32::try_from(blk * 9 + i * 3 + j).unwrap()) + 1.0,
                    );
                }
            }
        }
        let c = coo.assemble();
        let rt = Bsr::from_csr(&c, 3, 3).to_csr();
        assert_eq!(c.nnz(), rt.nnz());
        for r in 0..12 {
            let (c1, v1) = c.row(r);
            let (c2, v2) = rt.row(r);
            assert_eq!(c1, c2);
            assert!(v1.iter().zip(v2).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    #[test]
    fn spmv_bitwise_equals_csr() {
        let mut seed = 21u64;
        let mut lcg = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / (1u64 << 53) as f64 - 0.5
        };
        for (n, br, bc) in [(64usize, 2usize, 2usize), (64, 4, 4), (60, 3, 5)] {
            let a = if br == bc && n == 64 {
                laplacian_2d(8)
            } else {
                random_coo(n, n, 7, 0xB5 + n as u64).assemble()
            };
            let b = Bsr::from_csr(&a, br, bc);
            let x: Vec<f64> = (0..a.ncols()).map(|_| lcg()).collect();
            let (mut y1, mut y2) = (vec![0.0; a.nrows()], vec![0.0; a.nrows()]);
            a.spmv(&x, &mut y1);
            b.spmv(&x, &mut y2);
            for r in 0..a.nrows() {
                assert_eq!(
                    y1[r].to_bits(),
                    y2[r].to_bits(),
                    "BSR({br}x{bc}) diverged from CSR at row {r}"
                );
            }
        }
        println!(
            "{{\"suite\":\"fs-sparse\",\"case\":\"bsr-bitwise\",\"verdict\":\"pass\",\"detail\":\"BSR spmv == CSR spmv bitwise, 3 block shapes\"}}"
        );
    }

    #[test]
    fn spmm_matches_csr_bitwise() {
        for (n, br, bc, nrhs) in [
            (60usize, 3usize, 5usize, 1usize),
            (60, 4, 3, 7),
            (64, 2, 2, 13),
            (64, 4, 4, 0),
        ] {
            let a = random_coo(n, n, 7, 0xB57 + n as u64).assemble();
            let b = Bsr::from_csr(&a, br, bc);
            let x: Vec<f64> = (0..n * nrhs).map(|k| (k as f64 * 0.013).sin()).collect();
            let (mut expected, mut actual) = (vec![0.0; n * nrhs], vec![0.0; n * nrhs]);
            a.spmm_blocked(&x, nrhs, &mut expected);
            b.spmm_blocked(&x, nrhs, &mut actual);
            assert!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "BSR {br}x{bc} nrhs={nrhs} must agree bitwise with CSR"
            );
        }
    }

    #[test]
    fn g0_padding_does_not_read_unrelated_nonfinite_rhs() {
        let a = Csr::from_parts(
            4,
            6,
            vec![0, 1, 1, 2, 3],
            vec![1, 4, 5],
            vec![2.0, -3.0, 4.0],
        );
        let b = Bsr::from_csr(&a, 2, 3);
        let x = [f64::NAN, 3.0, f64::INFINITY, f64::NEG_INFINITY, 2.0, 1.0];
        let mut expected = [0.0; 4];
        let mut actual = [f64::NAN; 4];
        a.spmv(&x, &mut expected);
        b.spmv(&x, &mut actual);
        assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
        assert_eq!(actual, [6.0, 0.0, -6.0, 4.0]);
    }

    #[test]
    fn g0_padding_preserves_negative_zero_from_underflow() {
        let a = Csr::from_parts(1, 2, vec![0, 1], vec![0], vec![-f64::from_bits(1)]);
        let b = Bsr::from_csr(&a, 1, 2);
        let mut expected = [1.0];
        let mut actual = [1.0];
        a.spmv(&[0.25, 1.0], &mut expected);
        b.spmv(&[0.25, 1.0], &mut actual);
        assert_eq!(expected[0].to_bits(), (-0.0f64).to_bits());
        assert_eq!(actual[0].to_bits(), expected[0].to_bits());
    }

    #[test]
    fn g0_round_trip_preserves_explicit_zeros_and_nonfinite_payloads() {
        let a = Csr::from_parts(
            2,
            4,
            vec![0, 2, 4],
            vec![0, 3, 1, 2],
            vec![
                -0.0,
                f64::from_bits(0x7ff8_0000_0000_0042),
                0.0,
                f64::INFINITY,
            ],
        );
        let back = Bsr::from_csr(&a, 2, 2).to_csr();
        assert_eq!(back.nnz(), a.nnz());
        for row in 0..a.nrows() {
            let (expected_cols, expected_vals) = a.row(row);
            let (actual_cols, actual_vals) = back.row(row);
            assert_eq!(actual_cols, expected_cols);
            for (actual, expected) in actual_vals.iter().zip(expected_vals) {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    }

    #[test]
    fn g0_explicit_zero_still_participates_in_arithmetic() {
        let a = Csr::from_parts(2, 2, vec![0, 1, 1], vec![1], vec![0.0]);
        let b = Bsr::from_csr(&a, 2, 2);
        let mut y = [1.0; 2];
        b.spmv(&[1.0, f64::INFINITY], &mut y);
        assert!(y[0].is_nan(), "stored 0 * infinity must not be skipped");
        assert_eq!(y[1].to_bits(), 0.0f64.to_bits(), "empty row is +0.0");
    }

    #[test]
    fn g5_spmm_matches_csr_and_portable_body() {
        let a = random_coo(12, 18, 5, 0xB5_5A).assemble();
        for (br, bc) in [(1, 1), (2, 3), (3, 2), (4, 6)] {
            let b = Bsr::from_csr(&a, br, bc);
            for nrhs in [0usize, 1, 3, 9, 17] {
                let x: Vec<f64> = (0..a.ncols() * nrhs)
                    .map(|i| (i % 23) as f64 * 0.125 - 1.0)
                    .collect();
                let mut expected = vec![0.0; a.nrows() * nrhs];
                let mut actual = vec![f64::NAN; expected.len()];
                let mut portable = actual.clone();
                let mut blocked = actual.clone();
                let mut blocked_portable = actual.clone();
                a.spmm(&x, nrhs, &mut expected);
                b.spmm(&x, nrhs, &mut actual);
                b.spmm_body(&x, nrhs, &mut portable);
                b.spmm_blocked(&x, nrhs, &mut blocked);
                b.spmm_blocked_body(&x, nrhs, &mut blocked_portable);
                for output in [&actual, &portable, &blocked, &blocked_portable] {
                    for (got, want) in output.iter().zip(&expected) {
                        assert_eq!(got.to_bits(), want.to_bits(), "BSR {br}x{bc}, RHS {nrhs}");
                    }
                }
            }
        }
    }

    #[test]
    fn g0_spmm_skips_padding_but_not_stored_zeros() {
        let a = Csr::from_parts(
            2,
            4,
            vec![0, 1, 2],
            vec![0, 3],
            vec![-f64::from_bits(1), 2.0],
        );
        let b = Bsr::from_csr(&a, 2, 2);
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
        let mut expected = [0.0; 4];
        let mut actual = [f64::NAN; 4];
        a.spmm(&x, 2, &mut expected);
        b.spmm(&x, 2, &mut actual);
        assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
        assert_eq!(actual[0].to_bits(), (-0.0f64).to_bits());
        actual.fill(f64::NAN);
        b.spmm_blocked(&x, 2, &mut actual);
        assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));

        let zeros = Csr::from_parts(2, 2, vec![0, 1, 1], vec![0], vec![0.0]);
        Bsr::from_csr(&zeros, 2, 2).spmm(&[f64::INFINITY, 2.0, f64::NAN, f64::NAN], 2, &mut actual);
        assert!(actual[0].is_nan());
        assert_eq!(
            actual[1..].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            vec![0; 3]
        );
        Bsr::from_csr(&zeros, 2, 2).spmm_blocked(
            &[f64::INFINITY, 2.0, f64::NAN, f64::NAN],
            2,
            &mut actual,
        );
        assert!(actual[0].is_nan());
        assert!(actual[1..].iter().all(|v| v.to_bits() == 0));
    }

    #[test]
    fn g0_spmm_handles_zero_axes() {
        let empty_columns = Csr::from_parts(3, 0, vec![0; 4], vec![], vec![]);
        let mut y = [f64::NAN; 9];
        Bsr::from_csr(&empty_columns, 3, 1).spmm(&[], 3, &mut y);
        assert!(y.iter().all(|v| v.to_bits() == 0));
        y.fill(f64::NAN);
        Bsr::from_csr(&empty_columns, 3, 1).spmm_blocked(&[], 3, &mut y);
        assert!(y.iter().all(|v| v.to_bits() == 0));
        let empty_rows = Csr::from_parts(0, 6, vec![0], vec![], vec![]);
        Bsr::from_csr(&empty_rows, 2, 3).spmm(&[f64::NAN; 18], 3, &mut []);
        Bsr::from_csr(&empty_rows, 2, 3).spmm_blocked(&[f64::NAN; 18], 3, &mut []);
        let empty = Bsr::from_csr(&Csr::identity(0), 1, 1);
        empty.spmm(&[], usize::MAX, &mut []);
        empty.spmm_blocked(&[], usize::MAX, &mut []);
        empty.spmm_blocked_body(&[], usize::MAX, &mut []);
    }

    #[test]
    fn g0_spmm_shape_refusals_leave_output_unchanged() {
        let b = Bsr::from_csr(&Csr::identity(2), 1, 1);
        for (x_len, nrhs, y_len) in [(3, 2, 4), (4, 2, 3), (0, usize::MAX, 4), (0, 0, 1)] {
            let x = vec![1.0; x_len];
            let mut y = vec![42.0; y_len];
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                b.spmm(&x, nrhs, &mut y);
            }));
            assert!(result.is_err());
            assert_eq!(y, vec![42.0; y_len]);
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                b.spmm_blocked(&x, nrhs, &mut y);
            }));
            assert!(result.is_err());
            assert_eq!(y, vec![42.0; y_len]);
        }
        let zero_columns = Csr::from_parts(2, 0, vec![0; 3], vec![], vec![]);
        let b = Bsr::from_csr(&zero_columns, 1, 1);
        let mut y = [42.0];
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            b.spmm(&[], usize::MAX, &mut y);
        }));
        assert!(
            result.is_err(),
            "output dimension overflow must be rejected"
        );
        assert_eq!(y, [42.0]);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            b.spmm_blocked(&[], usize::MAX, &mut y);
        }));
        assert!(
            result.is_err(),
            "blocked output dimension overflow must be rejected"
        );
        assert_eq!(y, [42.0]);
    }

    #[test]
    fn rejects_indivisible_dimensions() {
        let a = laplacian_2d(3); // 9x9
        let r = std::panic::catch_unwind(|| Bsr::from_csr(&a, 2, 2));
        assert!(r.is_err(), "9x9 with 2x2 blocks must be refused");
    }
}
