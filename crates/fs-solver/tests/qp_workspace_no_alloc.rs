//! Dense QP solves allocate nothing once the caller-owned workspace exists
//! (bead k6d9k.42): cold and warm solves of strictly convex (with equality and
//! soft rows), PSD-singular and linear programs, measured by a counting global
//! allocator scoped to this thread.
#![allow(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_solver::qp::{QpProblem, QpStart, QpStatus, QpWorkspace, solve_qp};

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

struct CountingAllocator;

fn record() {
    if TRACKING.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
    }
}

// SAFETY: each operation delegates directly to System with unchanged arguments.
// Const-initialized thread-local counters allocate nothing and leave allocation
// behavior unchanged. Other test/harness threads do not affect the measurement.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record();
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record();
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record();
        unsafe { System.realloc(ptr, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn tracked<R>(f: impl FnOnce() -> R) -> (R, usize) {
    ALLOCATIONS.with(|count| count.set(0));
    TRACKING.with(|flag| flag.set(true));
    let out = f();
    TRACKING.with(|flag| flag.set(false));
    (out, ALLOCATIONS.with(Cell::get))
}

/// Deterministic pseudo-random values in [-1, 1) (no allocation, no RNG state).
fn wave(i: usize, salt: usize) -> f64 {
    let k = (i * 7919 + salt * 104_729) % 2003;
    k as f64 / 1001.5 - 1.0
}

struct Data {
    n: usize,
    m: usize,
    h: Vec<f64>,
    g: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    a: Vec<f64>,
    alower: Vec<f64>,
    aupper: Vec<f64>,
    threshold: Vec<f64>,
    compliance: Vec<f64>,
}

impl Data {
    /// `rank = n`: strictly convex; `rank < n`: singular; `rank = 0`: linear.
    fn new(n: usize, m: usize, rank: usize, salt: usize) -> Self {
        let b: Vec<f64> = (0..n * rank).map(|i| wave(i, salt)).collect();
        let mut h = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let s: f64 = (0..rank).map(|k| b[i * rank + k] * b[j * rank + k]).sum();
                h[i * n + j] = s;
                h[j * n + i] = s;
            }
            if rank == n {
                h[i * n + i] += 0.5;
            }
        }
        let x: Vec<f64> = (0..n).map(|i| 0.5 * wave(i, salt + 1)).collect();
        let g = (0..n).map(|i| 3.0 * wave(i, salt + 2)).collect();
        let lower = x.iter().map(|v| v - 0.6).collect();
        let upper = x.iter().map(|v| v + 0.7).collect();
        let a: Vec<f64> = (0..m * n).map(|i| wave(i, salt + 3)).collect();
        let mut alower = vec![f64::NEG_INFINITY; m];
        let mut aupper = vec![f64::INFINITY; m];
        let mut threshold = vec![0.0; n + m];
        let mut compliance = vec![0.0; n + m];
        for j in 0..m {
            let val: f64 = a[j * n..(j + 1) * n]
                .iter()
                .zip(&x)
                .map(|(p, q)| p * q)
                .sum();
            if j == 0 {
                alower[j] = val;
                aupper[j] = val;
            } else {
                alower[j] = val - 0.3;
                aupper[j] = val + 0.2;
            }
            if j % 3 == 2 {
                threshold[n + j] = 0.1;
                compliance[n + j] = 0.5;
            }
        }
        Self {
            n,
            m,
            h,
            g,
            lower,
            upper,
            a,
            alower,
            aupper,
            threshold,
            compliance,
        }
    }

    fn problem(&self) -> QpProblem<'_> {
        QpProblem::new(&self.h, &self.g)
            .bounds(Some(&self.lower), Some(&self.upper))
            .constraints(&self.a, Some(&self.alower), Some(&self.aupper))
            .soft(Some(&self.threshold), &self.compliance)
    }
}

#[test]
fn qp_cold_and_warm_solves_allocate_nothing_after_workspace_creation() {
    let (n, m) = (12, 20);
    let problems = [
        Data::new(n, m, n, 11),
        Data::new(n, m, 4, 23),
        Data::new(n, m, 0, 37),
    ];
    let mut workspace = QpWorkspace::new(n, m).expect("workspace");
    let pool = ArenaPool::new(ArenaConfig::default());
    let gate = CancelGate::new_clock_free();
    let key = StreamKey {
        seed: 42,
        kernel_id: 42,
        tile: 0,
        iteration: 0,
    };
    pool.scope(|arena| {
        let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
        for data in &problems {
            assert_eq!((data.n, data.m), (n, m));
            let problem = data.problem();
            for start in [QpStart::Cold, QpStart::Warm, QpStart::Warm] {
                let (summary, allocations) = tracked(|| {
                    let report =
                        solve_qp(&problem, &mut workspace, start, &cx).expect("well-formed");
                    (
                        report.status,
                        report.iterations,
                        report.active_set_changes,
                        report.residuals.max(),
                    )
                });
                let (status, iterations, changes, residual) = summary;
                assert_eq!(allocations, 0, "{start:?} solve allocated");
                assert_eq!(status, QpStatus::Optimal, "{start:?}");
                assert!(residual <= 1e-10, "{start:?}: residual {residual}");
                if start == QpStart::Warm {
                    assert!(
                        iterations <= 1 && changes == 0,
                        "{start:?}: {iterations} passes"
                    );
                }
            }
        }
    });
}
