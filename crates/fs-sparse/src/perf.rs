//! fs-sparse perf lane (bead wsbf, segment 1): compact-index CSR,
//! sharded parallel SpMV, and tiled parallel assembly — every kernel
//! BITWISE-equal to its serial/wide twin by construction, so the perf
//! program never trades away the determinism contract.
//!
//! - [`CsrCompact`]: u32 column indices halve the per-nnz index
//!   traffic that bounds CSR SpMV (the values stream is irreducible;
//!   the index stream is not). `row_ptr` stays `usize` — nnz may
//!   exceed u32 at production scale. Accumulation order is IDENTICAL
//!   to [`Csr::spmv`] (ascending-column `mul_add` from +0.0), so
//!   equality is bitwise, gated in conformance.
//! - [`CsrCompact::spmv_sharded`]: disjoint contiguous row ranges
//!   balanced by nnz prefix, scoped threads, each thread owning its
//!   `y` slice via `split_at_mut` (write-side first-touch for NUMA).
//!   Per-row accumulation is untouched, so the result is bitwise equal
//!   to the serial kernel at EVERY requested thread count; requests are
//!   capped by nonempty rows and host parallel capacity. The bead's
//!   item-2 determinism constraint holds by construction, no golden bump.
//! - [`Coo::assemble_parallel`]: row-range tiles bucketed in one
//!   serial pass (preserving GLOBAL insertion order within each tile),
//!   per-tile stable sort + accumulation on scoped threads, tiles
//!   concatenated in order. Rows never span tiles, so every (row, col)
//!   duplicate chain accumulates in exactly the serial order — bitwise
//!   equal to [`Coo::assemble`] for ANY thread count (the G5
//!   criterion, gated).

use crate::{Coo, Csr};

struct TileOut {
    row_counts: Vec<usize>,
    col_idx: Vec<usize>,
    vals: Vec<f64>,
    row_lo: usize,
}

fn bounded_worker_count(requested: usize, useful_rows: usize) -> usize {
    let host_parallelism = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    requested
        .max(1)
        .min(useful_rows.max(1))
        .min(host_parallelism)
}

fn band_worker_ranges(num_bands: usize, nrows: usize) -> Vec<std::ops::Range<usize>> {
    let workers = bounded_worker_count(num_bands, nrows);
    let per_worker = num_bands / workers;
    let extra = num_bands % workers;
    let mut start = 0;
    (0..workers)
        .map(|worker| {
            // Quotient/remainder partitioning never multiplies band counts,
            // and each endpoint is bounded by num_bands even at usize::MAX.
            let end = start + per_worker + usize::from(worker < extra);
            let range = start..end;
            start = end;
            range
        })
        .collect()
}

/// CSR with compact u32 column indices (the SpMV bandwidth diet).
#[derive(Debug, Clone, PartialEq)]
pub struct CsrCompact {
    nrows: usize,
    ncols: usize,
    nonempty_rows: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<u32>,
    vals: Vec<f64>,
}

impl CsrCompact {
    /// Convert from canonical CSR. Panics (structured) when `ncols`
    /// exceeds the u32 index space — the caller keeps the wide format
    /// there; silently truncating an index would be corruption.
    #[must_use]
    pub fn from_csr(a: &Csr) -> CsrCompact {
        assert!(
            u32::try_from(a.ncols()).is_ok(),
            "compact CSR needs ncols <= u32::MAX, got {}",
            a.ncols()
        );
        let mut row_ptr = Vec::with_capacity(a.nrows() + 1);
        let mut col_idx = Vec::with_capacity(a.nnz());
        let mut vals = Vec::with_capacity(a.nnz());
        let mut nonempty_rows = 0usize;
        row_ptr.push(0usize);
        for r in 0..a.nrows() {
            let (cols, v) = a.row(r);
            nonempty_rows += usize::from(!cols.is_empty());
            for &c in cols {
                col_idx.push(u32::try_from(c).expect("checked ncols bound"));
            }
            vals.extend_from_slice(v);
            row_ptr.push(col_idx.len());
        }
        CsrCompact {
            nrows: a.nrows(),
            ncols: a.ncols(),
            nonempty_rows,
            row_ptr,
            col_idx,
            vals,
        }
    }

    /// Row count.
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Column count.
    #[must_use]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Stored nonzeros.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.vals.len()
    }

    /// Entrywise absolute-term action `y[r] = sum_j |a_{rj}| |x_j|`, returning
    /// the longest stored row length (for Higham rounding-error bounds).
    pub fn spmv_abs(&self, x: &[f64], y: &mut [f64]) -> usize {
        assert_eq!(x.len(), self.ncols, "spmv_abs: x length");
        assert_eq!(y.len(), self.nrows, "spmv_abs: y length");
        let mut longest = 0_usize;
        for (r, out) in y.iter_mut().enumerate() {
            let lo = self.row_ptr[r];
            let hi = self.row_ptr[r + 1];
            let mut sum = 0.0_f64;
            for (&c, &v) in self.col_idx[lo..hi].iter().zip(&self.vals[lo..hi]) {
                sum = v.abs().mul_add(x[c as usize].abs(), sum);
            }
            *out = sum;
            longest = longest.max(hi - lo);
        }
        longest
    }

    /// Serial SpMV — the same ascending-column `mul_add` accumulation
    /// from +0.0 as [`Csr::spmv`]; bitwise equality is gated.
    pub fn spmv(&self, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), self.ncols, "spmv: x length");
        assert_eq!(y.len(), self.nrows, "spmv: y length");
        crate::fma::compact_spmv_dispatch(self, x, y);
    }

    /// Compact-index `y = A x` with checkpoints inside wide rows and staged
    /// publication. Uses the original compact storage and FMA dispatch, with
    /// bit-identical results to [`Self::spmv`]. See
    /// [`Csr::spmv_with_checkpoint`] for allocation/publication semantics.
    pub fn spmv_with_checkpoint<E>(
        &self,
        x: &[f64],
        y: &mut [f64],
        checkpoint: impl FnMut() -> Result<(), E>,
    ) -> Result<(), crate::SparseApplyError<E>> {
        self.spmm_with_checkpoint(x, 1, y, checkpoint)
    }

    /// Compact-index row-major `Y = A X` with bounded checkpoints, eight-RHS
    /// tiles and all-or-nothing output. The per-column FMA sequence is the
    /// same as applying [`Self::spmv`] to that column. No conversion occurs.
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
            |out, poll| crate::fma::compact_checkpointed_dispatch(self, x, nrhs, out, poll),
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
            for row in 0..self.nrows {
                poll.work()?;
                let mut sums = [0.0; WIDTH];
                let lo = self.row_ptr[row];
                let hi = self.row_ptr[row + 1];
                for (&column, &value) in self.col_idx[lo..hi].iter().zip(&self.vals[lo..hi]) {
                    poll.work()?;
                    let offset = column as usize * nrhs + first;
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

    /// The serial loop body — recompiled by the x86 FMA-codegen capsule
    /// (bead nabk); MUST stay `inline(always)`.
    #[allow(clippy::inline_always)] // required to inherit the target-feature FMA capsule
    #[inline(always)]
    pub(crate) fn spmv_body(&self, x: &[f64], y: &mut [f64]) {
        for (r, out) in y.iter_mut().enumerate() {
            let lo = self.row_ptr[r];
            let hi = self.row_ptr[r + 1];
            let mut acc = 0.0f64;
            // Slice windows: checked-free iteration (indexed loops were
            // MEASURED slower than the wide kernel from bounds checks).
            for (&c, &v) in self.col_idx[lo..hi].iter().zip(&self.vals[lo..hi]) {
                acc = v.mul_add(x[c as usize], acc);
            }
            *out = acc;
        }
    }

    /// The per-shard row-range body — recompiled by the x86 FMA-codegen
    /// capsule (bead nabk); MUST stay `inline(always)`.
    #[allow(clippy::inline_always)] // required to inherit the target-feature FMA capsule
    #[inline(always)]
    pub(crate) fn shard_body(&self, x: &[f64], lo: usize, hi: usize, mine: &mut [f64]) {
        for r in lo..hi {
            let a = self.row_ptr[r];
            let b = self.row_ptr[r + 1];
            let mut acc = 0.0f64;
            for (&c, &v) in self.col_idx[a..b].iter().zip(&self.vals[a..b]) {
                acc = v.mul_add(x[c as usize], acc);
            }
            mine[r - lo] = acc;
        }
    }

    /// nnz-balanced contiguous row shards for `threads` workers.
    #[must_use]
    pub fn shard_bounds(&self, threads: usize) -> Vec<usize> {
        // Empty rows do not justify independent workers, and more workers than
        // the host can run only amplify allocation and spawn overhead. The
        // count is fixed at construction, so this hot path does not rescan
        // every row pointer merely to rediscover it.
        let t = bounded_worker_count(threads, self.nonempty_rows);
        let total = self.nnz();
        let mut bounds = Vec::with_capacity(t + 1);
        bounds.push(0usize);
        for target in 1..t {
            let threshold = (target as u128) * (total as u128);
            // Preserve the former scan's tie rule: select the FIRST row
            // whose cumulative nnz reaches this target. `row_ptr` is
            // monotone, including across empty rows, so this is O(log nrows)
            // instead of a full cumulative scan per SpMV invocation.
            let boundary = self.row_ptr[1..]
                .partition_point(|&filled| (filled as u128) * (t as u128) < threshold)
                + 1;
            bounds.push(boundary);
        }
        bounds.push(self.nrows);
        bounds
    }

    /// Rebuild the compact arrays with PER-SHARD FIRST-TOUCH: each
    /// shard's slice of `col_idx`/`vals` is copied by the thread that
    /// will stream it in [`Self::spmv_sharded`], so pages land on the
    /// owning NUMA node (the bead's "first-touch on TR" item —
    /// serially-built arrays throttled a 64-core Threadripper to one
    /// node's controllers, MEASURED). Contents are bitwise identical;
    /// only page placement changes.
    #[must_use]
    pub fn numa_localized(&self, threads: usize) -> CsrCompact {
        let bounds = self.shard_bounds(threads);
        let mut col_idx = vec![0u32; self.col_idx.len()];
        let mut vals = vec![0.0f64; self.vals.len()];
        std::thread::scope(|scope| {
            let mut rest_c = col_idx.as_mut_slice();
            let mut rest_v = vals.as_mut_slice();
            let mut off = 0usize;
            for w in bounds.windows(2) {
                let (lo, hi) = (self.row_ptr[w[0]], self.row_ptr[w[1]]);
                let take = hi - off;
                if take == 0 {
                    continue;
                }
                let (mc, tc) = rest_c.split_at_mut(take);
                let (mv, tv) = rest_v.split_at_mut(take);
                rest_c = tc;
                rest_v = tv;
                let src_c = &self.col_idx[lo..hi];
                let src_v = &self.vals[lo..hi];
                off = hi;
                scope.spawn(move || {
                    mc.copy_from_slice(src_c);
                    mv.copy_from_slice(src_v);
                });
            }
        });
        CsrCompact {
            nrows: self.nrows,
            ncols: self.ncols,
            nonempty_rows: self.nonempty_rows,
            row_ptr: self.row_ptr.clone(),
            col_idx,
            vals,
        }
    }

    /// Sharded parallel SpMV: bitwise equal to [`Self::spmv`] at every
    /// thread count (disjoint row ranges; per-row order untouched).
    pub fn spmv_sharded(&self, x: &[f64], y: &mut [f64], threads: usize) {
        assert_eq!(x.len(), self.ncols, "spmv: x length");
        assert_eq!(y.len(), self.nrows, "spmv: y length");
        if threads <= 1 || self.nonempty_rows <= 1 {
            self.spmv(x, y);
            return;
        }
        let bounds = self.shard_bounds(threads);
        if bounds.len() <= 2 {
            self.spmv(x, y);
            return;
        }
        std::thread::scope(|scope| {
            let mut rest = y;
            let mut offset = 0usize;
            for w in bounds.windows(2) {
                let (lo, hi) = (w[0], w[1]);
                let (mine, tail) = rest.split_at_mut(hi - offset);
                rest = tail;
                offset = hi;
                if lo == hi {
                    continue;
                }
                scope.spawn(move || {
                    // Closures are separate codegen units: target_feature
                    // does NOT propagate in — dispatch per shard (nabk).
                    crate::fma::compact_shard_dispatch(self, x, lo, hi, mine);
                });
            }
        });
    }
}

impl Csr {
    /// Per-shard row-range body for [`Self::spmv_sharded`], recompiled by the
    /// x86 FMA-codegen capsule; MUST stay `inline(always)`.
    #[allow(clippy::inline_always)] // required to inherit the target-feature FMA capsule
    #[inline(always)]
    pub(crate) fn shard_body(&self, x: &[f64], lo: usize, hi: usize, mine: &mut [f64]) {
        for r in lo..hi {
            let (cols, vals) = self.row(r);
            let mut acc = 0.0f64;
            for (&c, &v) in cols.iter().zip(vals) {
                acc = v.mul_add(x[c], acc);
            }
            mine[r - lo] = acc;
        }
    }

    /// nnz-balanced contiguous row shards for `threads` workers.
    #[must_use]
    pub fn shard_bounds(&self, threads: usize) -> Vec<usize> {
        let nonempty_rows = self
            .row_ptr
            .windows(2)
            .filter(|window| window[0] != window[1])
            .count();
        let t = bounded_worker_count(threads, nonempty_rows);
        let total = self.nnz();
        let mut bounds = Vec::with_capacity(t + 1);
        bounds.push(0usize);
        for target in 1..t {
            let threshold = (target as u128) * (total as u128);
            let boundary = self.row_ptr[1..]
                .partition_point(|&filled| (filled as u128) * (t as u128) < threshold)
                + 1;
            bounds.push(boundary);
        }
        bounds.push(self.nrows);
        bounds
    }

    /// Sharded parallel SpMV on canonical CSR: bitwise equal to [`Self::spmv`]
    /// at every thread count (disjoint contiguous row slices via
    /// `split_at_mut`, ascending-column `mul_add` untouched).
    pub fn spmv_sharded(&self, x: &[f64], y: &mut [f64], threads: usize) {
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
        let total = self.nnz();
        if threads <= 1 || self.nrows <= 1 || total == 0 {
            self.spmv(x, y);
            return;
        }
        let t = bounded_worker_count(threads, self.nrows.min(total));
        if t <= 1 {
            self.spmv(x, y);
            return;
        }
        // Compute nnz-balanced row shard boundaries in O(t log nrows) on the
        // stack (zero heap allocation and no full O(nrows) row_ptr scan).
        let mut stack_bounds = [0usize; 65];
        let mut heap_bounds;
        let bounds: &mut [usize] = if t <= 64 {
            &mut stack_bounds[..=t]
        } else {
            heap_bounds = vec![0usize; t + 1];
            &mut heap_bounds[..=t]
        };
        bounds[0] = 0;
        for target in 1..t {
            let threshold = (target as u128) * (total as u128);
            bounds[target] = self.row_ptr[1..]
                .partition_point(|&filled| (filled as u128) * (t as u128) < threshold)
                + 1;
        }
        bounds[t] = self.nrows;

        std::thread::scope(|scope| {
            let mut rest = y;
            let mut offset = 0usize;
            for w in bounds.windows(2) {
                let (lo, hi) = (w[0], w[1]);
                let (mine, tail) = rest.split_at_mut(hi - offset);
                rest = tail;
                offset = hi;
                if lo == hi {
                    continue;
                }
                scope.spawn(move || {
                    crate::fma::csr_shard_dispatch(self, x, lo, hi, mine);
                });
            }
        });
    }
}

/// One tile's pre-banded structure-of-arrays triplets for a single contiguous
/// row band `[row_lo..row_hi)`, ready for zero-copy parallel CSR assembly via
/// [`assemble_banded_tiles`].
#[derive(Debug, Clone, Default)]
pub struct TripletBand {
    /// Global row indices belonging to this band's contiguous `[row_lo..row_hi)`.
    pub rows: Vec<usize>,
    /// Global column indices (`< ncols`).
    pub cols: Vec<usize>,
    /// Triplet values in element insertion order.
    pub vals: Vec<f64>,
}

impl TripletBand {
    /// Empty band buffer pre-sized for `capacity` triplets.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            rows: Vec::with_capacity(capacity),
            cols: Vec::with_capacity(capacity),
            vals: Vec::with_capacity(capacity),
        }
    }

    /// Push one triplet into this band.
    #[inline]
    pub fn push(&mut self, row: usize, col: usize, val: f64) {
        self.rows.push(row);
        self.cols.push(col);
        self.vals.push(val);
    }
}

/// Assemble a canonical [`Csr`] directly from per-tile row-banded triplet
/// buffers in parallel, with zero flat-COO copy and linear-time per-band
/// row bucketing.
///
/// `band_bounds` must have length `num_bands + 1`, start at `0`, end at
/// `nrows`, and be nondecreasing. Every tile `t` in `tiles` supplies one
/// [`TripletBand`] slice of length `num_bands` whose `b`-th entry holds all
/// triplets emitted by tile `t` for rows in `band_bounds[b]..band_bounds[b+1]`
/// in ascending insertion order.
///
/// Because tiles are scanned in ascending tile index order and each row's
/// entries are stably sorted by column, duplicate `(row, col)` entries
/// accumulate in the exact global insertion sequence — bit-identical to
/// [`Coo::assemble`] for any `num_bands`.
/// Bands are assigned to at most the host's available parallelism and the
/// number of rows; a single worker executes directly on the calling thread.
///
/// # Panics
/// Panics if `band_bounds` is malformed or any triplet index is out of range.
#[must_use]
pub fn assemble_banded_tiles(
    nrows: usize,
    ncols: usize,
    band_bounds: &[usize],
    tiles: &[&[TripletBand]],
) -> Csr {
    assert!(
        band_bounds.len() >= 2
            && band_bounds[0] == 0
            && *band_bounds.last().expect("checked len") == nrows,
        "assemble_banded_tiles: invalid band_bounds"
    );
    assert!(
        band_bounds.windows(2).all(|pair| pair[0] <= pair[1]),
        "assemble_banded_tiles: band_bounds must be nondecreasing"
    );
    let num_bands = band_bounds.len() - 1;
    for tile in tiles {
        assert_eq!(
            tile.len(),
            num_bands,
            "assemble_banded_tiles: tile band count mismatch"
        );
    }

    let worker_ranges = band_worker_ranges(num_bands, nrows);
    let assemble_range = |range: std::ops::Range<usize>| {
        range
            .map(|b| assemble_one_band(band_bounds[b], band_bounds[b + 1], ncols, tiles, b))
            .collect::<Vec<_>>()
    };
    let outs: Vec<TileOut> = if worker_ranges.len() == 1 {
        assemble_range(0..num_bands)
    } else {
        std::thread::scope(|scope| {
            let assemble_range = &assemble_range;
            let mut handles = Vec::with_capacity(worker_ranges.len());
            for range in worker_ranges {
                handles.push(scope.spawn(move || assemble_range(range)));
            }
            let mut results = Vec::with_capacity(num_bands);
            // Joining contiguous ranges in order preserves global row order.
            for handle in handles {
                results.extend(handle.join().expect("band assembly worker"));
            }
            results
        })
    };

    let total_nnz: usize = outs.iter().map(|o| o.vals.len()).sum();
    let mut row_ptr = vec![0usize; nrows + 1];
    let mut col_idx = Vec::with_capacity(total_nnz);
    let mut vals = Vec::with_capacity(total_nnz);
    for out in outs {
        for (dr, &cnt) in out.row_counts.iter().enumerate() {
            row_ptr[out.row_lo + dr + 1] = cnt;
        }
        col_idx.extend_from_slice(&out.col_idx);
        vals.extend_from_slice(&out.vals);
    }
    for r in 0..nrows {
        row_ptr[r + 1] += row_ptr[r];
    }
    Csr::from_parts(nrows, ncols, row_ptr, col_idx, vals)
}

fn assemble_one_band(
    row_lo: usize,
    row_hi: usize,
    ncols: usize,
    tiles: &[&[TripletBand]],
    band: usize,
) -> TileOut {
    let local_rows = row_hi.saturating_sub(row_lo);
    let mut row_offsets = vec![0usize; local_rows + 1];
    let mut total_staged = 0usize;
    for tile in tiles {
        let tb = &tile[band];
        assert_eq!(tb.rows.len(), tb.cols.len(), "band rows/cols mismatch");
        assert_eq!(tb.rows.len(), tb.vals.len(), "band rows/vals mismatch");
        total_staged += tb.rows.len();
        for &r in &tb.rows {
            assert!(
                r >= row_lo && r < row_hi,
                "band {band}: row {r} outside [{row_lo}..{row_hi})"
            );
            row_offsets[r - row_lo + 1] += 1;
        }
    }
    for r in 0..local_rows {
        row_offsets[r + 1] += row_offsets[r];
    }
    if total_staged == 0 {
        return TileOut {
            row_counts: vec![0usize; local_rows],
            col_idx: Vec::new(),
            vals: Vec::new(),
            row_lo,
        };
    }

    // Scatter (col, val) into per-row contiguous buckets in exact ascending
    // tile + insertion order (linear O(staged + local_rows)).
    let mut write_pos = row_offsets[..local_rows].to_vec();
    let mut bucket_entries = vec![(0usize, 0.0f64); total_staged];
    for tile in tiles {
        let tb = &tile[band];
        for ((&r, &c), &v) in tb.rows.iter().zip(&tb.cols).zip(&tb.vals) {
            assert!(c < ncols, "band {band}: col {c} outside ncols {ncols}");
            let dst = write_pos[r - row_lo];
            write_pos[r - row_lo] = dst + 1;
            bucket_entries[dst] = (c, v);
        }
    }

    let mut row_counts = vec![0usize; local_rows];
    let mut col_idx = Vec::with_capacity(total_staged / 2 + local_rows);
    let mut vals = Vec::with_capacity(total_staged / 2 + local_rows);
    for local_r in 0..local_rows {
        let lo = row_offsets[local_r];
        let hi = row_offsets[local_r + 1];
        if lo == hi {
            continue;
        }
        let slice = &mut bucket_entries[lo..hi];
        // Stable sort by column inside this L1-resident row bucket preserves
        // global insertion order for duplicate (row, col) entries.
        slice.sort_by_key(|&(c, _)| c);
        let mut count = 0usize;
        let mut i = 0usize;
        while i < slice.len() {
            let col = slice[i].0;
            let mut acc = slice[i].1;
            i += 1;
            while i < slice.len() && slice[i].0 == col {
                acc += slice[i].1;
                i += 1;
            }
            col_idx.push(col);
            vals.push(acc);
            count += 1;
        }
        row_counts[local_r] = count;
    }

    TileOut {
        row_counts,
        col_idx,
        vals,
        row_lo,
    }
}

impl Coo {
    /// Append pre-validated structure-of-arrays triplet buffers in order.
    ///
    /// Preserves the exact insertion sequence of calling [`Coo::push`] for
    /// each `(rows[i], cols[i], vals[i])`, with one upfront capacity reserve
    /// for tiled assemblers.
    ///
    /// # Panics
    /// Panics if slice lengths differ or any `(row, col)` lies outside the
    /// declared dimensions.
    pub fn extend_soa(&mut self, rows: &[usize], cols: &[usize], vals: &[f64]) {
        assert_eq!(
            rows.len(),
            cols.len(),
            "coo extend_soa: rows/cols length mismatch"
        );
        assert_eq!(
            rows.len(),
            vals.len(),
            "coo extend_soa: rows/vals length mismatch"
        );
        for (&row, &col) in rows.iter().zip(cols) {
            assert!(
                row < self.nrows && col < self.ncols,
                "coo extend_soa ({row},{col}) outside {}x{}",
                self.nrows,
                self.ncols
            );
        }
        self.rows.reserve(rows.len());
        self.cols.reserve(cols.len());
        self.vals.reserve(vals.len());
        self.rows.extend_from_slice(rows);
        self.cols.extend_from_slice(cols);
        self.vals.extend_from_slice(vals);
    }

    /// Tiled PARALLEL assembly, bitwise equal to [`Coo::assemble`] for
    /// any requested `threads` (capped by nonempty rows and host parallel
    /// capacity; rows never span tiles; each duplicate chain accumulates
    /// in the global insertion order the serial path uses).
    #[must_use]
    pub fn assemble_parallel(&self, threads: usize) -> Csr {
        if threads <= 1 || self.vals.is_empty() || self.nrows <= 1 {
            return self.assemble();
        }
        let nrows = self.nrows;
        // Row-range tiles balanced by STAGED triplet count.
        let mut per_row = vec![0usize; nrows + 1];
        for &r in &self.rows {
            per_row[r + 1] += 1;
        }
        for r in 0..nrows {
            per_row[r + 1] += per_row[r];
        }
        let useful_rows = per_row
            .windows(2)
            .filter(|window| window[0] != window[1])
            .count();
        let t = bounded_worker_count(threads, useful_rows);
        if t <= 1 {
            return self.assemble();
        }
        let total = self.vals.len();
        let mut tile_of_row = vec![0usize; nrows];
        {
            let mut tile = 0usize;
            for (r, slot) in tile_of_row.iter_mut().enumerate() {
                while tile + 1 < t
                    && (per_row[r + 1] as u128) * (t as u128)
                        > ((tile + 1) as u128) * (total as u128)
                {
                    tile += 1;
                }
                *slot = tile;
            }
        }
        // One serial bucketing pass: global order preserved per tile.
        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); t];
        for (i, &r) in self.rows.iter().enumerate() {
            buckets[tile_of_row[r]].push(i);
        }
        let mut outs: Vec<Option<TileOut>> = Vec::new();
        for _ in 0..t {
            outs.push(None);
        }
        // Per-tile contiguous row ranges (tile_of_row is monotone).
        let ranges: Vec<(usize, usize)> = (0..t)
            .map(|tile| {
                let lo = tile_of_row.iter().position(|&x| x == tile);
                match lo {
                    Some(lo) => {
                        let hi = tile_of_row
                            .iter()
                            .rposition(|&x| x == tile)
                            .map_or(lo, |p| p + 1);
                        (lo, hi)
                    }
                    None => (0, 0),
                }
            })
            .collect();
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (tile, idxs) in buckets.iter().enumerate() {
                if idxs.is_empty() {
                    continue;
                }
                let (row_lo, row_hi) = ranges[tile];
                handles.push((
                    tile,
                    scope.spawn(move || assemble_tile(self, idxs, row_lo, row_hi)),
                ));
            }
            for (tile, h) in handles {
                outs[tile] = Some(h.join().expect("tile worker"));
            }
        });
        // Concatenate tiles in order (rows are contiguous and disjoint).
        let mut row_ptr = vec![0usize; nrows + 1];
        let mut col_idx = Vec::new();
        let mut vals = Vec::new();
        for out in outs.into_iter().flatten() {
            for (dr, &cnt) in out.row_counts.iter().enumerate() {
                row_ptr[out.row_lo + dr + 1] = cnt;
            }
            col_idx.extend_from_slice(&out.col_idx);
            vals.extend_from_slice(&out.vals);
        }
        for r in 0..nrows {
            row_ptr[r + 1] += row_ptr[r];
        }
        Csr::from_parts(nrows, self.ncols, row_ptr, col_idx, vals)
    }
}

fn assemble_tile(coo: &Coo, idxs: &[usize], row_lo: usize, row_hi: usize) -> TileOut {
    let local_rows = row_hi.saturating_sub(row_lo);
    let mut row_offsets = vec![0usize; local_rows + 1];
    for &idx in idxs {
        row_offsets[coo.rows[idx] - row_lo + 1] += 1;
    }
    for r in 0..local_rows {
        row_offsets[r + 1] += row_offsets[r];
    }
    let mut write_pos = row_offsets[..local_rows].to_vec();
    let mut bucket_entries = vec![(0usize, 0.0f64); idxs.len()];
    for &idx in idxs {
        let local_r = coo.rows[idx] - row_lo;
        let dst = write_pos[local_r];
        write_pos[local_r] = dst + 1;
        bucket_entries[dst] = (coo.cols[idx], coo.vals[idx]);
    }
    let mut row_counts = vec![0usize; local_rows];
    let mut col_idx = Vec::with_capacity(idxs.len() / 2 + local_rows);
    let mut vals = Vec::with_capacity(idxs.len() / 2 + local_rows);
    for local_r in 0..local_rows {
        let lo = row_offsets[local_r];
        let hi = row_offsets[local_r + 1];
        if lo == hi {
            continue;
        }
        let slice = &mut bucket_entries[lo..hi];
        slice.sort_by_key(|&(c, _)| c);
        let mut count = 0usize;
        let mut i = 0usize;
        while i < slice.len() {
            let c = slice[i].0;
            let mut acc = slice[i].1;
            i += 1;
            while i < slice.len() && slice[i].0 == c {
                acc += slice[i].1;
                i += 1;
            }
            col_idx.push(c);
            vals.push(acc);
            count += 1;
        }
        row_counts[local_r] = count;
    }
    TileOut {
        row_counts,
        col_idx,
        vals,
        row_lo,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn band_workers_are_bounded_for_extreme_partition_counts() {
        let host = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        for num_bands in [1, 5, usize::MAX] {
            for nrows in [0, 1, 3, 7] {
                let ranges = band_worker_ranges(num_bands, nrows);
                assert_eq!(ranges.len(), num_bands.min(nrows.max(1)).min(host));
                assert_eq!(ranges[0].start, 0);
                assert_eq!(ranges.last().unwrap().end, num_bands);
                assert!(ranges.iter().all(|range| range.start < range.end));
                assert!(ranges.windows(2).all(|pair| pair[0].end == pair[1].start));
                let shortest = ranges.iter().map(|range| range.len()).min().unwrap();
                let longest = ranges.iter().map(|range| range.len()).max().unwrap();
                assert!(longest - shortest <= 1);
            }
        }
    }

    #[test]
    fn banded_workers_preserve_empty_bands_and_duplicate_sum_bits() {
        // Seven bands include leading, internal and trailing empty bands.
        // The duplicate chain changes value if tile insertion order changes.
        let bounds = [0, 0, 1, 1, 3, 3, 4, 4];
        let mut first = vec![TripletBand::default(); 7];
        let mut second = vec![TripletBand::default(); 7];
        let mut third = vec![TripletBand::default(); 7];
        first[1].push(0, 4, 1e16);
        first[1].push(0, 1, -0.0);
        first[1].push(0, 4, 1.0);
        first[3].push(2, 5, 2.0);
        first[3].push(2, 2, 7.0);
        second[1].push(0, 4, -1e16);
        second[1].push(0, 1, -0.0);
        second[3].push(2, 2, -7.0);
        third[1].push(0, 4, 3.0);
        third[3].push(2, 5, 3.0);
        third[5].push(3, 0, -0.0);
        let tiles = [first.as_slice(), second.as_slice(), third.as_slice()];
        let actual = assemble_banded_tiles(4, 6, &bounds, &tiles);
        assert_eq!(actual.row_ptr(), &[0, 2, 2, 4, 5]);
        assert_eq!(actual.col_idx(), &[1, 4, 2, 5, 0]);
        let expected = [-0.0_f64, 3.0, 0.0, 5.0, -0.0];
        assert_eq!(
            actual
                .values()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected.map(f64::to_bits),
        );
        let checked = crate::assemble_banded_tiles_with_checkpoint(
            4,
            6,
            &bounds,
            &tiles,
            crate::SparseBuildLimits::UNLIMITED,
            || Ok::<(), std::convert::Infallible>(()),
        )
        .unwrap();
        assert_eq!(checked.row_ptr(), actual.row_ptr());
        assert_eq!(checked.col_idx(), actual.col_idx());
        assert_eq!(
            checked
                .values()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected.map(f64::to_bits),
        );

        let empty = assemble_banded_tiles(0, 6, &[0, 0, 0, 0], &[]);
        assert_eq!((empty.nrows(), empty.ncols()), (0, 6));
        assert_eq!(empty.row_ptr(), &[0]);
        assert_eq!(empty.nnz(), 0);
    }

    #[test]
    fn compact_shard_bounds_preserve_empty_rows_and_exact_thresholds() {
        // Leading, interior, and trailing empty rows surround an exact first
        // two-way threshold (four of eight stored entries in row 2).
        let mut coo = Coo::new(10, 8);
        for col in 0..4 {
            coo.push(2, col, 1.0);
        }
        coo.push(4, 4, 1.0);
        for col in 0..3 {
            coo.push(7, col, 1.0);
        }
        let compact = CsrCompact::from_csr(&coo.assemble());
        assert_eq!(compact.nonempty_rows, 3);

        let host_capped = bounded_worker_count(usize::MAX, compact.nonempty_rows);
        assert_eq!(
            compact.shard_bounds(usize::MAX),
            match host_capped {
                1 => vec![0, 10],
                2 => vec![0, 3, 10],
                3 => vec![0, 3, 8, 10],
                _ => unreachable!("three nonempty rows cap the worker count"),
            }
        );
        if bounded_worker_count(2, compact.nonempty_rows) == 2 {
            assert_eq!(compact.shard_bounds(2), vec![0, 3, 10]);
        }

        let localized = compact.numa_localized(1);
        assert_eq!(localized.nonempty_rows, compact.nonempty_rows);
        assert_eq!(
            localized.shard_bounds(usize::MAX),
            compact.shard_bounds(usize::MAX)
        );
    }

    #[test]
    fn csr_spmv_sharded_and_extend_soa_match_serial_bitwise() {
        let mut coo_push = Coo::new(64, 64);
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for r in 0..64 {
            if r % 9 == 0 {
                continue; // keep empty rows interleaved with populated rows
            }
            for offset in [-3isize, -1, 0, 1, 4] {
                let c = (r as isize + offset).rem_euclid(64) as usize;
                let v = ((r * 7 + c * 13) % 29) as f64 - 14.5;
                coo_push.push(r, c, v);
                rows.push(r);
                cols.push(c);
                vals.push(v);
            }
        }
        let mut coo_soa = Coo::new(64, 64);
        coo_soa.extend_soa(&rows, &cols, &vals);
        let serial = coo_push.assemble();
        assert_eq!(coo_soa.assemble(), serial);
        for threads in [1, 2, 4, 8] {
            assert_eq!(coo_soa.assemble_parallel(threads), serial);
        }

        // Banded zero-copy parallel assembly matches serial Coo::assemble bitwise.
        for num_bands in [1usize, 2, 4, 8] {
            let bounds: Vec<usize> = (0..=num_bands)
                .map(|b| (b * 64).div_ceil(num_bands))
                .collect();
            let mut tile_a = vec![TripletBand::default(); num_bands];
            let mut tile_b = vec![TripletBand::default(); num_bands];
            let mid = rows.len() / 2;
            for i in 0..rows.len() {
                let b = (rows[i] * num_bands) / 64;
                if i < mid {
                    tile_a[b].push(rows[i], cols[i], vals[i]);
                } else {
                    tile_b[b].push(rows[i], cols[i], vals[i]);
                }
            }
            let banded =
                assemble_banded_tiles(64, 64, &bounds, &[tile_a.as_slice(), tile_b.as_slice()]);
            assert_eq!(
                banded, serial,
                "assemble_banded_tiles({num_bands}) diverged"
            );
        }

        let x: Vec<f64> = (0..64).map(|i| (i as f64 * 0.37).sin()).collect();
        let mut y_serial = vec![0.0; 64];
        serial.spmv(&x, &mut y_serial);
        let serial_bits: Vec<u64> = y_serial.iter().map(|v| v.to_bits()).collect();
        for threads in [1, 2, 4, 8] {
            let mut y_par = vec![0.0; 64];
            serial.spmv_sharded(&x, &mut y_par, threads);
            let par_bits: Vec<u64> = y_par.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                par_bits, serial_bits,
                "Csr::spmv_sharded({threads}) diverged"
            );
        }

        let compact = CsrCompact::from_csr(&serial);
        let mut abs_compact = vec![0.0; 64];
        let longest = compact.spmv_abs(&x, &mut abs_compact);
        assert_eq!(longest, 5);
        for (r, &got) in abs_compact.iter().enumerate() {
            let (cs, vs) = serial.row(r);
            let mut want = 0.0_f64;
            for (&c, &v) in cs.iter().zip(vs) {
                want = v.abs().mul_add(x[c].abs(), want);
            }
            assert_eq!(got.to_bits(), want.to_bits());
        }
    }
}
