//! Unified `#![forbid(unsafe_code)]` persistent work-stealing thread pool with
//! caller-as-worker execution, selective participant wake, spin-before-park,
//! and anti-oversubscription nesting protection (MuJoCo `batch.cc` + `engine_thread.cc`).
//!
//! Design properties:
//! - **Hard cap `<= 8` threads** ([`MAX_HYBRID_WORK_THREADS`]), matching
//!   `AGENTS.md` RULE 1.1 by construction.
//! - **Caller participates as worker `p - 1`**: spawns `threads - 1` persistent
//!   OS threads once (zero threads on `wasm32` or when `threads == 1`), waking
//!   only `p - 1` background workers when `items < threads`.
//! - **Cache-padded circular work-stealing**: each participant gets an initial
//!   contiguous slice of `0..len` in a [`CachePadded`] atomic cursor and steals
//!   from `(me + 1 + k) % p` with a read-before-RMW fast skip so skewed
//!   active/sleeping workloads balance automatically without a global mutex queue.
//! - **Zero nested oversubscription**: a thread-local dispatch flag
//!   ([`in_hybrid_work_pool`] / [`enter_hybrid_work_pool_scope`]) forces nested
//!   intra-step parallel regions (e.g., narrowphase or islands inside a batch
//!   worker) to run serially in-place instead of spawning `N × M` threads.
//! - **Bit-identical across thread counts**: each item `i in 0..len` is claimed
//!   atomically at most once and callers commit into slot-indexed buffers.

#![forbid(unsafe_code)]

use crate::crew::Crew;
use core::cell::Cell;
use core::marker::PhantomData;
use fs_alloc::CachePadded;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;

/// Hard upper bound on threads per [`HybridWorkPool`] (RULE 1.1: `<= 8` cores).
pub const MAX_HYBRID_WORK_THREADS: usize = 8;

/// Default spin-before-park duration in microseconds (MuJoCo `mju_threadPool`).
pub const DEFAULT_HYBRID_SPIN_US: u64 = 50;

thread_local! {
    static DISPATCH_DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// Returns `true` when the current thread is executing inside a [`HybridWorkPool`]
/// or batch worker dispatch, so nested parallel kernels degrade cleanly to
/// deterministic serial execution instead of oversubscribing cores.
#[inline]
#[must_use]
pub fn in_hybrid_work_pool() -> bool {
    DISPATCH_DEPTH.get() != 0
}

/// RAII guard marking the current thread as inside a parallel worker dispatch.
///
/// Batch executors with custom worker loops should hold this guard across each
/// dispatched task so inner `RoboticsWorld` narrowphase/island pools do not
/// oversubscribe CPU cores.
///
/// A scope must end on the thread that entered it.
/// ```compile_fail
/// let scope = fs_exec::enter_hybrid_work_pool_scope();
/// std::thread::spawn(move || drop(scope));
/// ```
pub struct HybridPoolDispatchGuard {
    // Drop updates thread-local state. Moving a guard would strand the owner.
    _thread_bound: PhantomData<Rc<()>>,
}

impl Drop for HybridPoolDispatchGuard {
    #[inline]
    fn drop(&mut self) {
        DISPATCH_DEPTH.set(DISPATCH_DEPTH.get() - 1);
    }
}

/// Enter a parallel-worker dispatch scope on the current thread.
#[inline]
#[must_use]
pub fn enter_hybrid_work_pool_scope() -> HybridPoolDispatchGuard {
    DISPATCH_DEPTH.set(
        DISPATCH_DEPTH
            .get()
            .checked_add(1)
            .expect("dispatch depth overflow"),
    );
    HybridPoolDispatchGuard {
        _thread_bound: PhantomData,
    }
}

/// Cache-line-isolated work-stealing cursor for one participant.
#[derive(Debug)]
struct WorkerCursor {
    next: AtomicUsize,
    end: AtomicUsize,
}

impl WorkerCursor {
    #[inline]
    fn new(start: usize, end: usize) -> Self {
        Self {
            next: AtomicUsize::new(start),
            end: AtomicUsize::new(end),
        }
    }

    /// Claim the next index from this cursor using a read-before-RMW fast skip.
    #[inline]
    fn claim(&self) -> Option<usize> {
        let end = self.end.load(Ordering::Relaxed);
        if self.next.load(Ordering::Acquire) >= end {
            return None;
        }
        let idx = self.next.fetch_add(1, Ordering::AcqRel);
        (idx < end).then_some(idx)
    }
}

/// Persistent hybrid work-stealing thread pool (`n - 1` background workers + caller).
pub struct HybridWorkPool {
    threads: usize,
    crew: Option<Arc<Crew<()>>>,
    dispatch_lock: Mutex<()>,
    handles: Vec<JoinHandle<()>>,
}

impl core::fmt::Debug for HybridWorkPool {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HybridWorkPool")
            .field("threads", &self.threads)
            .field("background_workers", &self.handles.len())
            .finish()
    }
}

impl HybridWorkPool {
    /// Create a persistent hybrid pool of `threads.clamp(1, MAX_HYBRID_WORK_THREADS)`
    /// total participants (`threads - 1` background workers + the calling thread).
    ///
    /// On `wasm32` targets or when `threads <= 1`, spawns zero OS threads and
    /// executes all dispatches serially on the caller.
    #[must_use]
    pub fn new(threads: usize) -> Self {
        Self::with_spin_us(threads, DEFAULT_HYBRID_SPIN_US)
    }

    /// Create a persistent hybrid pool with an explicit spin-before-park budget `[µs]`.
    #[must_use]
    pub fn with_spin_us(threads: usize, spin_us: u64) -> Self {
        #[cfg(target_arch = "wasm32")]
        let effective = {
            let _ = (threads, spin_us);
            1usize
        };
        #[cfg(not(target_arch = "wasm32"))]
        let effective = threads.clamp(1, MAX_HYBRID_WORK_THREADS);

        if effective <= 1 {
            return Self {
                threads: 1,
                crew: None,
                dispatch_lock: Mutex::new(()),
                handles: Vec::new(),
            };
        }

        let bg = effective - 1;
        let crew = Arc::new(Crew::<()>::new(bg));
        // Own workers as soon as they start. If a later spawn panics, Drop
        // wakes and joins the workers already parked on this crew.
        let mut pool = Self {
            threads: effective,
            crew: Some(Arc::clone(&crew)),
            dispatch_lock: Mutex::new(()),
            handles: Vec::with_capacity(bg),
        };
        for w in 0..bg {
            let crew_ref = Arc::clone(&crew);
            let handle = std::thread::Builder::new()
                .name(format!("fs-hybrid-{w}"))
                .spawn(move || {
                    let _guard = enter_hybrid_work_pool_scope();
                    crew_ref.park_loop_spin(w, None, spin_us);
                })
                .expect("spawn fs-exec hybrid pool worker");
            pool.handles.push(handle);
        }
        pool
    }

    /// Total participant capacity (background workers + caller, `1..=8`).
    #[inline]
    #[must_use]
    pub const fn threads(&self) -> usize {
        self.threads
    }

    /// Number of persistent background OS threads owned by this pool (`threads - 1`).
    #[inline]
    #[must_use]
    pub fn background_workers(&self) -> usize {
        self.handles.len()
    }

    /// Execute `f(participant_id, participants)` across `participants` threads
    /// (`<= requested_threads.min(self.threads)`), using `participants - 1`
    /// persistent background workers plus the calling thread as `participants - 1`.
    ///
    /// Automatically degrades to serial `(0, 1)` when `requested_threads <= 1`,
    /// `self.threads <= 1`, or the calling thread is already inside a pool dispatch.
    /// Returns the actual number of participating threads (`>= 1`).
    pub fn dispatch_participants<F>(&self, requested_threads: usize, f: F) -> usize
    where
        F: Fn(usize, usize) + Sync,
    {
        let participants = if in_hybrid_work_pool() {
            1
        } else {
            requested_threads.clamp(1, self.threads)
        };
        if participants <= 1 {
            let _guard = enter_hybrid_work_pool_scope();
            f(0, 1);
            return 1;
        }
        let Some(ref crew) = self.crew else {
            let _guard = enter_hybrid_work_pool_scope();
            f(0, 1);
            return 1;
        };

        // Serialize concurrent top-level callers sharing one pool; if already held
        // by another thread, fall back cleanly to waiting briefly for the dispatch
        // lock (never overlaps `Crew::dispatch_with_caller`).
        let _lock = self
            .dispatch_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let bg_active = participants - 1;
        let caller_slot = bg_active;
        let worker_panic = crew.dispatch_with_caller(
            bg_active,
            &|slot, _cpu| {
                f(slot, participants);
            },
            || {
                let _guard = enter_hybrid_work_pool_scope();
                f(caller_slot, participants);
            },
        );
        if let Some((slot, msg)) = worker_panic {
            panic!("HybridWorkPool worker {slot} panicked: {msg}");
        }
        participants
    }

    /// Execute `f(participant_id, item_index)` for every `item_index in 0..len`
    /// using cache-padded circular work-stealing across up to `requested_threads`
    /// participants. Returns the actual number of participating threads (`>= 1`).
    pub fn for_each_steal<F>(&self, requested_threads: usize, len: usize, f: F) -> usize
    where
        F: Fn(usize, usize) + Sync,
    {
        if len == 0 {
            return 1;
        }
        let target = requested_threads.clamp(1, self.threads).min(len);
        if target <= 1 || in_hybrid_work_pool() || self.crew.is_none() {
            let _guard = enter_hybrid_work_pool_scope();
            for i in 0..len {
                f(0, i);
            }
            return 1;
        }

        let base = len / target;
        let rem = len % target;
        let mut cursors: Vec<CachePadded<WorkerCursor>> = Vec::with_capacity(target);
        let mut start = 0usize;
        for w in 0..target {
            let count = base + usize::from(w < rem);
            let end = start + count;
            cursors.push(CachePadded::new(WorkerCursor::new(start, end)));
            start = end;
        }

        self.dispatch_participants(target, |me, p| {
            // Drain own contiguous slice first (maximizing cache locality).
            while let Some(idx) = cursors[me].get().claim() {
                f(me, idx);
            }
            // Steal circularly from peers once own slice is exhausted.
            for offset in 1..p {
                let victim = (me + offset) % p;
                while let Some(idx) = cursors[victim].get().claim() {
                    f(me, idx);
                }
            }
        })
    }
}

impl Drop for HybridWorkPool {
    fn drop(&mut self) {
        if let Some(ref crew) = self.crew {
            crew.shutdown();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Process-wide lazily initialized persistent [`HybridWorkPool`] capped at
/// [`MAX_HYBRID_WORK_THREADS`] (`8`), avoiding per-step `std::thread::scope`
/// thread spawns for free-standing parallel kernels (`parallel_islands`,
/// `parallel_narrowphase`, `tactile`, `RoboticsWorld`).
///
/// Never spawns any background threads until a caller requests `threads > 1`
/// outside an active pool dispatch on a non-`wasm32` target.
#[must_use]
pub fn shared_hybrid_pool() -> &'static HybridWorkPool {
    static SHARED: OnceLock<HybridWorkPool> = OnceLock::new();
    SHARED.get_or_init(|| HybridWorkPool::new(MAX_HYBRID_WORK_THREADS))
}

/// Convenience helper for free-standing parallel kernels: runs `f(participant_id, i)`
/// over `0..len` on [`shared_hybrid_pool`] when `requested_threads > 1 && len > 1`
/// and not nested inside an outer pool dispatch; otherwise executes serially in-place
/// without initializing any background threads.
pub fn parallel_for_steal<F>(requested_threads: usize, len: usize, f: F) -> usize
where
    F: Fn(usize, usize) + Sync,
{
    if len == 0 {
        return 1;
    }
    let eff = requested_threads.clamp(1, MAX_HYBRID_WORK_THREADS).min(len);
    if eff <= 1 || in_hybrid_work_pool() || cfg!(target_arch = "wasm32") {
        let _guard = enter_hybrid_work_pool_scope();
        for i in 0..len {
            f(0, i);
        }
        return 1;
    }
    shared_hybrid_pool().for_each_steal(eff, len, f)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn overlapping_dispatch_scopes_can_end_in_either_order() {
        let first = enter_hybrid_work_pool_scope();
        let second = enter_hybrid_work_pool_scope();
        drop(first);
        assert!(in_hybrid_work_pool());
        drop(second);
        assert!(!in_hybrid_work_pool());
    }

    #[test]
    fn same_pool_reentry_stays_serial_and_recovers_after_dispatch_panic() {
        let pool = HybridWorkPool::new(3);
        for failing_slot in [0, 2] {
            // The dispatch contract drains and revokes the borrowed job before
            // unwinding. Exercise reuse of this very pool after both failures.
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                pool.dispatch_participants(3, |slot, _| {
                    if slot == failing_slot {
                        panic!("dispatch failure in slot {slot}");
                    }
                });
            }));
            assert!(result.is_err());
            assert!(!in_hybrid_work_pool());
            let calls = AtomicUsize::new(0);
            let used = pool.dispatch_participants(3, |_, _| {
                pool.dispatch_participants(3, |slot, participants| {
                    assert_eq!((slot, participants), (0, 1));
                    calls.fetch_add(1, Ordering::Relaxed);
                });
            });
            assert_eq!(used, 3);
            assert_eq!(calls.load(Ordering::Relaxed), 3);
            assert!(!in_hybrid_work_pool());
        }
    }

    #[test]
    fn hybrid_work_pool_matches_serial_0_ulp_across_thread_counts() {
        let n = 513usize;
        let mut ref_out = vec![0.0_f64; n];
        for (i, slot) in ref_out.iter_mut().enumerate() {
            let x = (i as f64 + 1.0) * 0.137;
            *slot = (x * x + 1.0).sqrt() / (x + 2.0);
        }

        let pool = HybridWorkPool::new(4);
        assert_eq!(pool.threads(), 4);
        assert_eq!(pool.background_workers(), 3);

        for req in [1usize, 2, 3, 4] {
            let out: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
            let used = pool.for_each_steal(req, n, |_w, i| {
                let x = (i as f64 + 1.0) * 0.137;
                let v = (x * x + 1.0).sqrt() / (x + 2.0);
                out[i].store(v.to_bits(), Ordering::Relaxed);
            });
            assert_eq!(used, req);
            for i in 0..n {
                assert_eq!(out[i].load(Ordering::Relaxed), ref_out[i].to_bits());
            }
        }
    }

    #[test]
    fn work_stealing_balances_heavily_skewed_items_across_workers() {
        let pool = HybridWorkPool::new(4);
        let n = 64usize;
        let handled_by: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(usize::MAX)).collect();
        let visits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();

        pool.for_each_steal(4, n, |w, i| {
            // Make only the first 16 items heavy (all originally in worker 0's slice!)
            // so workers 1..3 finish their empty slices immediately and steal from worker 0.
            if i < 16 {
                let mut acc = i as u64;
                for k in 0..20_000u64 {
                    acc = acc.wrapping_mul(6364136223846793005).wrapping_add(k);
                }
                core::hint::black_box(acc);
            }
            handled_by[i].store(w, Ordering::Relaxed);
            visits[i].fetch_add(1, Ordering::Relaxed);
        });

        for i in 0..n {
            assert_eq!(
                visits[i].load(Ordering::Relaxed),
                1,
                "every item must execute exactly once"
            );
        }
        let stolen = (0..16)
            .filter(|&i| handled_by[i].load(Ordering::Relaxed) != 0)
            .count();
        assert!(
            stolen > 0,
            "idle peers must steal heavy items from worker 0's skewed slice"
        );
    }

    #[test]
    fn nested_dispatch_degrades_to_serial_without_oversubscription() {
        let outer = HybridWorkPool::new(4);
        let inner = HybridWorkPool::new(4);
        let nested_threads_seen = AtomicUsize::new(0);
        let nested_items_done = AtomicUsize::new(0);

        assert!(!in_hybrid_work_pool());
        outer.for_each_steal(4, 8, |_w, _outer_i| {
            assert!(in_hybrid_work_pool());
            let used = inner.for_each_steal(4, 12, |inner_w, _inner_i| {
                assert_eq!(inner_w, 0, "nested pool must run serially on caller slot 0");
                nested_items_done.fetch_add(1, Ordering::Relaxed);
            });
            nested_threads_seen.fetch_max(used, Ordering::Relaxed);
        });
        assert!(!in_hybrid_work_pool());
        assert_eq!(nested_threads_seen.load(Ordering::Relaxed), 1);
        assert_eq!(nested_items_done.load(Ordering::Relaxed), 8 * 12);
    }
}
