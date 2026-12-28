//! Dense complex LU at matrix dimensions 500, 1,000, 2,000 and 4,000
//! (FE B-W1-ACNET-08, plan §6.3.5 and §17.6).
//!
//! `the_blocked_factor_is_the_row_by_row_one` is an ordinary test. The
//! timings are ignored by default and mean something only when optimized:
//!
//! ```text
//! cargo test --release -p fs-acnet --test dense_bench -- --ignored --nocapture
//! ```
//!
//! One JSONL line per configuration: every run's seconds, their median, the
//! rate at 8/3 n^3 real operations, the solve and the condition estimate, the
//! backward error, and the process's peak resident memory so far. Five runs
//! support a median and no percentile. Times taken on a shared worker are
//! recorded and gate nothing; what the test asserts is the arithmetic.

use fs_la::eigen_complex::{
    LuComplex, LuComplexError, lu_complex_blocked_with_cancel, lu_complex_with_cancel,
};
use fs_math::c64::C64;
use std::fmt::Write as _;
use std::time::Instant;

const DIMENSIONS: [usize; 4] = [500, 1_000, 2_000, 4_000];
/// The largest reservation most of the shared build workers can grant; RULE 1.1 allows eight.
const MAX_WORKERS: usize = 4;
const RUNS: usize = 5;
/// The row-by-row elimination is timed up to here: it is what the solver ran
/// before, and larger sizes would spend the hour on it.
const ROW_BY_ROW_MAX: usize = 2_000;

/// A seeded sequence in [-1, 1) (SplitMix64).
struct Seeded(u64);

impl Seeded {
    #[allow(clippy::cast_precision_loss)] // 53 bits are exact
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
    }
}

/// A full complex symmetric matrix with the shape of a nodal admittance
/// matrix: random branches between every pair of nodes and one to earth.
/// No entry is zero, so no elimination step is skipped.
fn nodal(n: usize, seed: u64) -> Vec<C64> {
    let mut draw = Seeded(seed);
    let mut a = vec![C64::ZERO; n * n];
    for i in 0..n {
        for j in i + 1..n {
            let y = C64::new(1.0 + 0.5 * draw.next(), -2.0 + draw.next());
            a[i * n + j] = -y;
            a[j * n + i] = -y;
            a[i * n + i] = a[i * n + i] + y;
            a[j * n + j] = a[j * n + j] + y;
        }
        a[i * n + i] = a[i * n + i] + C64::new(3.0 + draw.next(), -1.0);
    }
    a
}

fn injection(n: usize, seed: u64) -> Vec<C64> {
    let mut draw = Seeded(seed);
    (0..n).map(|_| C64::new(draw.next(), draw.next())).collect()
}

fn largest(values: impl Iterator<Item = f64>) -> f64 {
    values.fold(0.0, f64::max)
}

/// `max |b - A x| / (|A| |x| + |b|)` in max norms.
fn backward_error(a: &[C64], x: &[C64], b: &[C64]) -> f64 {
    let n = b.len();
    let rows = || a.chunks_exact(n);
    let residual = rows().zip(b).map(|(row, &b)| {
        let ax = row.iter().zip(x);
        (ax.fold(C64::ZERO, |s, (&a, &x)| s + a * x) - b).abs()
    });
    let norm = largest(rows().map(|row| row.iter().map(|z| z.abs()).sum()));
    let size = |v: &[C64]| largest(v.iter().map(|z| z.abs()));
    largest(residual) / (norm * size(x) + size(b))
}

/// Peak resident set of this process [KiB], where the kernel reports it.
fn peak_rss_kib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    line.split_whitespace().nth(1)?.parse().ok()
}

type Factoring = fn(&[C64], usize, usize) -> Result<LuComplex, LuComplexError>;

fn row_by_row(a: &[C64], n: usize, _: usize) -> Result<LuComplex, LuComplexError> {
    lu_complex_with_cancel(a, n, || false)
}

fn blocked(a: &[C64], n: usize, workers: usize) -> Result<LuComplex, LuComplexError> {
    lu_complex_blocked_with_cancel(a, n, workers, || false)
}

fn same_bits(x: &[C64], y: &[C64]) -> bool {
    let bits = |z: &C64| (z.re.to_bits(), z.im.to_bits());
    x.len() == y.len() && x.iter().map(bits).eq(y.iter().map(bits))
}

#[test]
fn the_blocked_factor_is_the_row_by_row_one() {
    // Around the block size of 64, and past two blocks.
    for n in [1, 63, 64, 65, 150] {
        let a = nodal(n, 11);
        let b = injection(n, 12);
        let solve = |lu: &LuComplex| {
            let mut x = b.clone();
            lu.solve(&mut x);
            x
        };
        let reference = solve(&row_by_row(&a, n, 1).expect("nonsingular"));
        for workers in [1, 3] {
            let x = solve(&blocked(&a, n, workers).expect("nonsingular"));
            assert!(same_bits(&x, &reference), "n {n}, {workers} workers");
        }
        // Planted: one entry changed by a billionth is seen.
        let mut other = a.clone();
        other[0] = other[0].scale(1.0 + 1e-9);
        let x = solve(&blocked(&other, n, 1).expect("nonsingular"));
        assert!(!same_bits(&x, &reference), "n {n}: a changed matrix");
        assert!(backward_error(&a, &reference, &b) < 1e-14);
    }
}

#[test]
#[ignore = "a benchmark: run it with --release"]
fn dense_factor_timings() {
    let available = std::thread::available_parallelism().map_or(1, usize::from);
    let shared = available.min(MAX_WORKERS);
    let routes: [(&str, Factoring, usize); 3] = [
        ("row_by_row", row_by_row, 1),
        ("blocked", blocked, 1),
        ("blocked", blocked, shared),
    ];
    for n in DIMENSIONS {
        let a = nodal(n, 500);
        let b = injection(n, 501);
        let mut reference: Option<Vec<C64>> = None;
        for (route, factor, workers) in routes {
            if route == "row_by_row" && n > ROW_BY_ROW_MAX {
                continue;
            }
            let mut seconds = Vec::new();
            let mut kept = None;
            for _ in 0..RUNS {
                let clock = Instant::now();
                let lu = factor(&a, n, workers).expect("nonsingular");
                seconds.push(clock.elapsed().as_secs_f64());
                kept = Some(lu);
            }
            let lu = kept.expect("at least one run");
            let clock = Instant::now();
            let mut x = b.clone();
            lu.solve(&mut x);
            let solve_s = clock.elapsed().as_secs_f64();
            let clock = Instant::now();
            let condition = lu.condition_1(&a, || false).expect("not cancelled");
            let condition_s = clock.elapsed().as_secs_f64();
            let error = backward_error(&a, &x, &b);
            report(&Timing {
                n,
                route,
                workers,
                available,
                seconds: &seconds,
                solve_s,
                condition_s,
                condition,
                error,
            });
            assert!(error < 1e-14, "n {n}, {route}: backward error {error:e}");
            let first = reference.get_or_insert_with(|| x.clone());
            assert!(same_bits(&x, first), "n {n}, {route}, {workers} workers");
        }
    }
}

struct Timing<'a> {
    n: usize,
    route: &'a str,
    workers: usize,
    available: usize,
    seconds: &'a [f64],
    solve_s: f64,
    condition_s: f64,
    condition: f64,
    error: f64,
}

#[allow(clippy::cast_precision_loss)] // dimensions are small integers
fn report(t: &Timing<'_>) {
    let mut sorted = t.seconds.to_vec();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2];
    let gflops = 8.0 / 3.0 * (t.n as f64).powi(3) / median / 1e9;
    let mut runs = String::new();
    for s in t.seconds {
        let _ = write!(runs, "{}{s:.6}", if runs.is_empty() { "" } else { "," });
    }
    let rss = peak_rss_kib().map_or_else(|| "null".to_string(), |k| k.to_string());
    println!(
        "{{\"suite\":\"fs-acnet/dense_bench\",\"n\":{},\"route\":\"{}\",\"workers\":{},\"cpus\":{},\
         \"optimized\":{},\"factor_s\":[{runs}],\"median_s\":{median:.6},\"gflops\":{gflops:.3},\
         \"solve_s\":{:.6},\"condition_s\":{:.6},\"condition_1\":{:e},\"backward_error\":{:e},\
         \"peak_rss_kib\":{rss}}}",
        t.n,
        t.route,
        t.workers,
        t.available,
        !cfg!(debug_assertions),
        t.solve_s,
        t.condition_s,
        t.condition,
        t.error,
    );
}
