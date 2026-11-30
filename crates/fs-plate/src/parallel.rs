//! Tiled parallel shell assembly over `fs_exec::TilePool`
//! (`frankensim-rc-1109-root-3gc12.15.2`).
//!
//! Fixed facet tile size (`SHELL_TILE`) partitions CST/DKT flat-facet shells
//! and MITC curved shells independently of worker count. Tile outputs arrive
//! in exact ascending facet order, emit into lazy per-band [`TripletBand`]
//! buffers finalized via [`fs_sparse::assemble_banded_tiles`], and fold lumped
//! inertia / drilling fans in exact serial order — producing bit-identical
//! stiffness, mass, and error diagnostics across all worker counts.

use core::cell::Cell;
use std::sync::OnceLock;

use fs_exec::{ExecMode, PoolConfig, TilePool};
use fs_sparse::TripletBand;

/// Fixed facet count per executor tile (independent of worker count).
pub const SHELL_TILE: usize = 256;

thread_local! {
    static ASSEMBLY_WORKERS: Cell<usize> = const { Cell::new(1) };
}

/// Active thread-local worker count for tiled `fs-plate` shell assembly.
///
/// Defaults to `1` (exact serial path, zero thread-pool overhead).
#[must_use]
pub fn assembly_workers() -> usize {
    ASSEMBLY_WORKERS.with(Cell::get)
}

struct WorkerGuard {
    prev: usize,
}

impl Drop for WorkerGuard {
    fn drop(&mut self) {
        ASSEMBLY_WORKERS.with(|slot| slot.set(self.prev));
    }
}

/// Execute `f` with `workers` parallel assembly workers enabled on this thread.
///
/// Restores the previous worker count even if `f` unwinds. Worker counts below
/// `1` are clamped to `1`.
pub fn with_assembly_workers<R>(workers: usize, f: impl FnOnce() -> R) -> R {
    let clamped = workers.max(1);
    let prev = ASSEMBLY_WORKERS.with(|slot| slot.replace(clamped));
    let _guard = WorkerGuard { prev };
    f()
}

pub(crate) fn cached_host_pool(workers: usize) -> TilePool {
    static BASE_CONFIG: OnceLock<PoolConfig> = OnceLock::new();
    let mut cfg = BASE_CONFIG
        .get_or_init(|| {
            let mut base = PoolConfig::for_host(1, 0);
            base.mode = ExecMode::Deterministic;
            base
        })
        .clone();
    cfg.workers = workers.max(1);
    cfg.quantum_weights = vec![1; cfg.workers];
    TilePool::new(cfg)
}

#[inline]
pub(crate) fn band_bounds(nrows: usize, num_bands: usize) -> Vec<usize> {
    let nb = num_bands.max(1).min(nrows.max(1));
    let mut bounds = Vec::with_capacity(nb + 1);
    for b in 0..=nb {
        bounds.push((b * nrows) / nb);
    }
    bounds
}

#[inline]
pub(crate) fn band_of_row(row: usize, nrows: usize, num_bands: usize) -> usize {
    let b = ((row + 1) * num_bands - 1) / nrows;
    b.min(num_bands - 1)
}

#[inline]
pub(crate) fn push_banded(
    bands: &mut [TripletBand],
    row: usize,
    col: usize,
    val: f64,
    nrows: usize,
    num_bands: usize,
    init_cap: usize,
) {
    let band = band_of_row(row, nrows, num_bands);
    let tb = &mut bands[band];
    if tb.rows.is_empty() && init_cap > 0 {
        tb.rows.reserve(init_cap);
        tb.cols.reserve(init_cap);
        tb.vals.reserve(init_cap);
    }
    tb.push(row, col, val);
}
