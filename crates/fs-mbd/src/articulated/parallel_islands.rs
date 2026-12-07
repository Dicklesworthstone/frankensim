//! Deterministic per-island parallel constraint-solve dispatcher
//! (bead `frankensim-mujoco-robotics-k6d9k.33`, inspired by MuJoCo 4.1.0
//! `engine_forward.c:1251-1273`).
//!
//! ## Determinism & safety guarantees
//! - Strictly safe Rust (`#![forbid(unsafe_code)]`).
//! - When `nisland <= 1` or `effective_threads == 1`, executes on the inline
//!   sequential fast path with zero thread spawning.
//! - When `nisland >= 2 && effective_threads >= 2`, dispatches 1 independent
//!   task per island over `std::thread::scope` writing into disjoint
//!   pre-allocated per-island output buffers.
//! - After all worker threads join at the barrier, scatters disjoint island
//!   DOFs and constraint forces back into global arrays in canonical ascending
//!   island order `0..nisland-1` -> **100% bit-identical across `1..=8`
//!   threads**.
//! - Polls cancellation (`Cx::checkpoint` / `CancelGate::is_requested`) before
//!   every island task and reports the lowest failing `island` index on error.

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use fs_exec::Cx;

use super::islands::IslandWorkspace;

/// Hard worker-thread ceiling honoring repository resource policy (RULE 1.1).
pub const MAX_ISLAND_THREADS: usize = 8;

/// Configuration for [`dispatch_islands_parallel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParallelIslandConfig {
    /// Requested worker threads (clamped to `1..=MAX_ISLAND_THREADS`).
    pub num_threads: usize,
}

impl Default for ParallelIslandConfig {
    fn default() -> Self {
        Self { num_threads: 1 }
    }
}

impl ParallelIslandConfig {
    /// Construct a configuration requesting `num_threads` workers.
    #[must_use]
    pub const fn with_threads(num_threads: usize) -> Self {
        Self { num_threads }
    }

    /// Effective thread count in `1..=MAX_ISLAND_THREADS`.
    #[inline]
    #[must_use]
    pub fn effective_threads(self) -> usize {
        self.num_threads.clamp(1, MAX_ISLAND_THREADS)
    }
}

/// Read-only view of one discovered constraint island passed to the per-island solver.
#[derive(Debug, Clone, Copy)]
pub struct IslandTaskView<'a> {
    /// Zero-based canonical island index (`0..nisland`).
    pub island: usize,
    /// Kinematic trees owned by this island (ascending order).
    pub trees: &'a [usize],
    /// Global velocity DOF indices owned by this island (ascending order).
    pub dofs: &'a [usize],
    /// Global constraint row (`efc`) indices owned by this island (ascending order).
    pub efc_rows: &'a [usize],
}

/// Reusable per-island disjoint output storage avoiding per-step reallocations.
#[derive(Debug, Default)]
pub struct ParallelIslandScratch {
    per_island_dof: Vec<Vec<f64>>,
    per_island_efc: Vec<Vec<f64>>,
}

impl ParallelIslandScratch {
    /// Construct empty reusable scratch.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn prepare(&mut self, islands: &IslandWorkspace) {
        let n = islands.nisland();
        if self.per_island_dof.len() < n {
            self.per_island_dof.resize_with(n, Vec::new);
        }
        if self.per_island_efc.len() < n {
            self.per_island_efc.resize_with(n, Vec::new);
        }
        for k in 0..n {
            let nv = islands.island_dofs(k).len();
            let ne = islands.island_efc_indices(k).len();
            self.per_island_dof[k].clear();
            self.per_island_dof[k].resize(nv, 0.0);
            self.per_island_efc[k].clear();
            self.per_island_efc[k].resize(ne, 0.0);
        }
    }
}

/// Summary receipt returned by [`dispatch_islands_parallel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParallelIslandReport {
    /// Number of discovered constraint islands dispatched.
    pub island_count: usize,
    /// Number of worker threads actually used (`1` for sequential fast path).
    pub threads_used: usize,
    /// Total island DOFs scattered back to `global_dof_out`.
    pub scattered_dofs: usize,
    /// Total island constraint rows scattered back to `global_efc_out`.
    pub scattered_efc: usize,
}

/// Failure returned by [`dispatch_islands_parallel`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParallelIslandError<E> {
    /// Global output buffer length did not match `islands.total_dofs()` or
    /// `islands.total_efc()`.
    BufferLengthMismatch {
        /// Which global buffer mismatched (`"dof"` or `"efc"`).
        buffer: &'static str,
        /// Expected length from [`IslandWorkspace`].
        expected: usize,
        /// Observed slice length.
        actual: usize,
    },
    /// Cancellation requested via `Cx::checkpoint` / `CancelGate`.
    Cancelled,
    /// One or more islands returned an error; always reports the lowest failing
    /// canonical `island` index for thread-count determinism.
    IslandFailed {
        /// Lowest failing island index.
        island: usize,
        /// Solver error returned by `solve_island`.
        error: E,
    },
}

impl<E: fmt::Debug> fmt::Display for ParallelIslandError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BufferLengthMismatch {
                buffer,
                expected,
                actual,
            } => write!(
                f,
                "parallel island `{buffer}` buffer length {actual} != expected {expected}"
            ),
            Self::Cancelled => write!(f, "parallel island dispatch cancelled"),
            Self::IslandFailed { island, error } => {
                write!(f, "island {island} solve failed: {error:?}")
            }
        }
    }
}

impl<E: fmt::Debug> std::error::Error for ParallelIslandError<E> {}

/// Dispatch one independent solve task per constraint island in `islands`,
/// then scatter disjoint island DOFs (`qacc` / `qfrc_constraint`) and
/// constraint forces (`efc_force`) back into `global_dof_out` and
/// `global_efc_out` in canonical ascending island order `0..nisland-1`.
///
/// Unconstrained DOFs and unassigned constraint rows in `global_dof_out` /
/// `global_efc_out` are preserved verbatim.
///
/// - When `islands.nisland() <= 1` or `config.effective_threads() == 1`, runs
///   inline on the caller's thread with zero thread spawning.
/// - For `nisland == 1` with identity DOF and EFC mappings, the single island's
///   solver writes straight through with zero gather/scatter index indirection.
///
/// # Errors
/// Returns [`ParallelIslandError`] on buffer length mismatch, cancellation, or
/// per-island solver failure (always reporting the lowest failing island index).
#[allow(clippy::too_many_arguments)]
pub fn dispatch_islands_parallel<E, F>(
    islands: &IslandWorkspace,
    config: ParallelIslandConfig,
    scratch: &mut ParallelIslandScratch,
    cx: &Cx<'_>,
    global_dof_out: &mut [f64],
    global_efc_out: &mut [f64],
    solve_island: F,
) -> Result<ParallelIslandReport, ParallelIslandError<E>>
where
    E: Send,
    F: Fn(IslandTaskView<'_>, &mut [f64], &mut [f64]) -> Result<(), E> + Sync,
{
    if global_dof_out.len() != islands.total_dofs() {
        return Err(ParallelIslandError::BufferLengthMismatch {
            buffer: "dof",
            expected: islands.total_dofs(),
            actual: global_dof_out.len(),
        });
    }
    if global_efc_out.len() != islands.total_efc() {
        return Err(ParallelIslandError::BufferLengthMismatch {
            buffer: "efc",
            expected: islands.total_efc(),
            actual: global_efc_out.len(),
        });
    }
    cx.checkpoint()
        .map_err(|_| ParallelIslandError::Cancelled)?;

    let nisland = islands.nisland();
    if nisland == 0 {
        return Ok(ParallelIslandReport {
            island_count: 0,
            threads_used: 1,
            scattered_dofs: 0,
            scattered_efc: 0,
        });
    }

    // Zero-copy inline fast path for single-island identity mapping.
    if nisland == 1 && islands.can_alias_dof() && islands.can_alias_efc() {
        let view = IslandTaskView {
            island: 0,
            trees: islands.island_trees(0),
            dofs: islands.island_dofs(0),
            efc_rows: islands.island_efc_indices(0),
        };
        solve_island(view, global_dof_out, global_efc_out)
            .map_err(|error| ParallelIslandError::IslandFailed { island: 0, error })?;
        return Ok(ParallelIslandReport {
            island_count: 1,
            threads_used: 1,
            scattered_dofs: view.dofs.len(),
            scattered_efc: view.efc_rows.len(),
        });
    }

    scratch.prepare(islands);
    let requested = config.effective_threads();
    let threads_used = if nisland <= 1 || requested <= 1 {
        1
    } else {
        requested.min(nisland)
    };

    if threads_used == 1 {
        for island in 0..nisland {
            cx.checkpoint()
                .map_err(|_| ParallelIslandError::Cancelled)?;
            let view = IslandTaskView {
                island,
                trees: islands.island_trees(island),
                dofs: islands.island_dofs(island),
                efc_rows: islands.island_efc_indices(island),
            };
            solve_island(
                view,
                &mut scratch.per_island_dof[island],
                &mut scratch.per_island_efc[island],
            )
            .map_err(|error| ParallelIslandError::IslandFailed { island, error })?;
        }
    } else {
        let gate = cx.cancel_gate();
        let mut tasks = VecDeque::with_capacity(nisland);
        for (island, (dof_buf, efc_buf)) in scratch.per_island_dof[..nisland]
            .iter_mut()
            .zip(scratch.per_island_efc[..nisland].iter_mut())
            .enumerate()
        {
            tasks.push_back((island, dof_buf.as_mut_slice(), efc_buf.as_mut_slice()));
        }
        let queue = Mutex::new(tasks);
        let cancelled = AtomicBool::new(false);
        let first_err: Mutex<Option<(usize, E)>> = Mutex::new(None);
        let solver_ref = &solve_island;

        std::thread::scope(|scope| {
            for _ in 0..threads_used {
                let q = &queue;
                let cflag = &cancelled;
                let eref = &first_err;
                scope.spawn(move || {
                    loop {
                        if gate.is_requested() {
                            cflag.store(true, Ordering::Release);
                            break;
                        }
                        if cflag.load(Ordering::Acquire) {
                            break;
                        }
                        let next = {
                            let mut g = q.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                            g.pop_front()
                        };
                        let Some((island, dof_buf, efc_buf)) = next else {
                            break;
                        };
                        let view = IslandTaskView {
                            island,
                            trees: islands.island_trees(island),
                            dofs: islands.island_dofs(island),
                            efc_rows: islands.island_efc_indices(island),
                        };
                        if let Err(err) = solver_ref(view, dof_buf, efc_buf) {
                            let mut g = eref
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            if g.as_ref().is_none_or(|(prev, _)| island < *prev) {
                                *g = Some((island, err));
                            }
                            break;
                        }
                    }
                });
            }
        });

        if cancelled.load(Ordering::Acquire) || gate.is_requested() {
            return Err(ParallelIslandError::Cancelled);
        }
        if let Some((island, error)) = first_err
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            return Err(ParallelIslandError::IslandFailed { island, error });
        }
    }

    // Deterministic scatter back to global DOF and EFC buffers in canonical island order.
    let mut scattered_dofs = 0usize;
    let mut scattered_efc = 0usize;
    for island in 0..nisland {
        let dofs = islands.island_dofs(island);
        let dof_vals = &scratch.per_island_dof[island];
        for (&g_dof, &val) in dofs.iter().zip(dof_vals) {
            global_dof_out[g_dof] = val;
        }
        scattered_dofs += dofs.len();

        let rows = islands.island_efc_indices(island);
        let efc_vals = &scratch.per_island_efc[island];
        for (&g_row, &val) in rows.iter().zip(efc_vals) {
            global_efc_out[g_row] = val;
        }
        scattered_efc += rows.len();
    }

    Ok(ParallelIslandReport {
        island_count: nisland,
        threads_used,
        scattered_dofs,
        scattered_efc,
    })
}
