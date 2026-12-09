//! Oracle tests for the dense dual active-set QP (bead k6d9k.42).
//!
//! Known solutions come from MuJoCo's own `QPTest` suite (engine_util_solve_test.cc
//! at the reference checkout) and from closed-form soft-constraint algebra; the
//! battery certifies the KKT conditions independently of the solver internals.

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode};

use super::ConstraintActivity::{AtLower, AtUpper, Inactive, YieldingLower, YieldingUpper};
use super::{
    ConstraintActivity, QpError, QpOptions, QpProblem, QpResiduals, QpStart, QpStatus, QpWorkspace,
    solve_qp, solve_qp_configured,
};

/// A malformation applied to a well-formed problem.
type Mutation = Box<dyn Fn(&mut Owned)>;

const KKT_TOL: f64 = 1e-10;

fn exec_key() -> fs_exec::StreamKey {
    fs_exec::StreamKey {
        seed: 42,
        kernel_id: 42,
        tile: 0,
        iteration: 0,
    }
}

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let pool = ArenaPool::new(ArenaConfig::default());
    let gate = CancelGate::new_clock_free();
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            exec_key(),
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

/// Owned problem data; absent bounds are infinite.
#[derive(Clone, Debug)]
struct Owned {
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

impl Owned {
    fn new(n: usize, m: usize) -> Self {
        Self {
            n,
            m,
            h: vec![0.0; n * n],
            g: vec![0.0; n],
            lower: vec![f64::NEG_INFINITY; n],
            upper: vec![f64::INFINITY; n],
            a: vec![0.0; m * n],
            alower: vec![f64::NEG_INFINITY; m],
            aupper: vec![f64::INFINITY; m],
            threshold: vec![0.0; n + m],
            compliance: vec![0.0; n + m],
        }
    }

    fn identity_hessian(mut self) -> Self {
        for i in 0..self.n {
            self.h[i * self.n + i] = 1.0;
        }
        self
    }

    fn problem(&self) -> QpProblem<'_> {
        QpProblem::new(&self.h, &self.g)
            .bounds(Some(&self.lower), Some(&self.upper))
            .constraints(&self.a, Some(&self.alower), Some(&self.aupper))
            .soft(Some(&self.threshold), &self.compliance)
    }

    fn value(&self, c: usize, x: &[f64]) -> f64 {
        if c < self.n {
            x[c]
        } else {
            let row = &self.a[(c - self.n) * self.n..(c - self.n + 1) * self.n];
            row.iter().zip(x).map(|(a, b)| a * b).sum()
        }
    }

    fn bounds(&self, c: usize) -> (f64, f64) {
        if c < self.n {
            (self.lower[c], self.upper[c])
        } else {
            (self.alower[c - self.n], self.aupper[c - self.n])
        }
    }

    /// Objective including the soft penalty of the actual violations.
    fn objective(&self, x: &[f64]) -> f64 {
        let n = self.n;
        let mut f = 0.0;
        for i in 0..n {
            f += self.g[i] * x[i];
            for j in 0..n {
                f += 0.5 * x[i] * self.h[i * n + j] * x[j];
            }
        }
        for c in 0..n + self.m {
            if self.compliance[c] > 0.0 {
                let (lo, hi) = self.bounds(c);
                let v = self.value(c, x);
                let s = (v - hi).max(lo - v).max(0.0);
                f += self.threshold[c] * s + s * s / (2.0 * self.compliance[c]);
            }
        }
        f
    }
}

/// Owned copy of a report.
#[derive(Clone, Debug)]
struct Solved {
    status: QpStatus,
    iterations: usize,
    changes: usize,
    rounds: usize,
    active_count: usize,
    objective: f64,
    residuals: QpResiduals,
    x: Vec<f64>,
    dual: Vec<f64>,
    slack: Vec<f64>,
    active: Vec<ConstraintActivity>,
}

fn solve_in(q: &Owned, ws: &mut QpWorkspace, start: QpStart) -> Solved {
    with_cx(|cx| {
        let report = solve_qp(&q.problem(), ws, start, cx).expect("well-formed problem");
        Solved {
            status: report.status,
            iterations: report.iterations,
            changes: report.active_set_changes,
            rounds: report.proximal_rounds,
            active_count: report.active_count,
            objective: report.objective,
            residuals: report.residuals,
            x: report.solution.to_vec(),
            dual: report.multipliers.to_vec(),
            slack: report.slack.to_vec(),
            active: report.active_set.as_slice().to_vec(),
        }
    })
}

fn solve(q: &Owned) -> Solved {
    let mut ws = QpWorkspace::new(q.n, q.m).expect("workspace");
    solve_in(q, &mut ws, QpStart::Cold)
}

fn refusal(q: &Owned) -> QpError {
    let mut ws = QpWorkspace::new(q.n, q.m).expect("workspace");
    with_cx(|cx| {
        solve_qp(&q.problem(), &mut ws, QpStart::Cold, cx)
            .map(|r| r.status)
            .expect_err("malformed problem must be refused")
    })
}

fn assert_near(actual: &[f64], expected: &[f64], tol: f64, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tol * (1.0 + e.abs()),
            "{what}[{i}]: {a} vs {e} (tol {tol})"
        );
    }
}

fn assert_certified(s: &Solved, what: &str) {
    assert_eq!(s.status, QpStatus::Optimal, "{what}: status");
    assert!(
        s.residuals.max() <= KKT_TOL,
        "{what}: residuals {:?} exceed {KKT_TOL}",
        s.residuals
    );
}

struct Rng(fs_rand::Stream);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(
            fs_rand::StreamKey {
                seed,
                kernel: 0x51_42,
                tile: 0,
            }
            .stream(),
        )
    }

    fn normal(&mut self) -> f64 {
        self.0.next_normal()
    }

    fn uniform(&mut self) -> f64 {
        self.0.next_f64()
    }

    fn below(&mut self, n: usize) -> usize {
        self.0.next_below(n as u64) as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    StrictlyConvex,
    Singular,
    Linear,
}

/// Exactly symmetric `B*B'` (`B` is `n x r`, row-major), plus `shift*I`.
fn gram(b: &[f64], n: usize, r: usize, shift: f64) -> Vec<f64> {
    let mut h = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = 0.0;
            for k in 0..r {
                s += b[i * r + k] * b[j * r + k];
            }
            h[i * n + j] = s;
            h[j * n + i] = s;
        }
        h[i * n + i] += shift;
    }
    h
}

/// A random QP with a known feasible point (MuJoCo `RandomQP`, extended to
/// PSD-singular and linear objectives, whose boxes keep them bounded).
fn random_qp(kind: Kind, n: usize, m: usize, neq: usize, seed: u64) -> (Owned, Vec<f64>) {
    let mut rng = Rng::new(seed);
    let mut q = Owned::new(n, m);
    match kind {
        Kind::StrictlyConvex => {
            let b: Vec<f64> = (0..n * n).map(|_| rng.normal()).collect();
            q.h = gram(&b, n, n, 0.1);
        }
        Kind::Singular => {
            let r = rng.below(n);
            let b: Vec<f64> = (0..n * r).map(|_| rng.normal()).collect();
            q.h = gram(&b, n, r, 0.0);
        }
        Kind::Linear => {}
    }
    for v in &mut q.g {
        *v = 3.0 * rng.normal();
    }
    let x: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
    for (i, &xi) in x.iter().enumerate() {
        if kind == Kind::StrictlyConvex {
            if rng.uniform() < 0.5 {
                q.lower[i] = xi - rng.uniform();
            }
            if rng.uniform() < 0.5 {
                q.upper[i] = xi + rng.uniform();
            }
        } else {
            q.lower[i] = xi - 0.05 - rng.uniform();
            q.upper[i] = xi + 0.05 + rng.uniform();
        }
    }
    for j in 0..m {
        for i in 0..n {
            q.a[j * n + i] = rng.normal();
        }
        let val: f64 = q.a[j * n..(j + 1) * n]
            .iter()
            .zip(&x)
            .map(|(a, b)| a * b)
            .sum();
        if j < neq {
            q.alower[j] = val;
            q.aupper[j] = val;
        } else {
            if rng.uniform() < 0.75 {
                q.alower[j] = val - rng.uniform();
            }
            if rng.uniform() < 0.75 {
                q.aupper[j] = val + rng.uniform();
            }
        }
    }
    (q, x)
}

#[test]
fn qp_known_solution_matches_reference() {
    // min 0.5*|x|^2 - x0 - x1  s.t.  x0 + x1 <= 1,  x0 - x1 = 0.2
    let mut q = Owned::new(2, 2).identity_hessian();
    q.g = vec![-1.0, -1.0];
    q.a = vec![1.0, 1.0, 1.0, -1.0];
    q.aupper = vec![1.0, 0.2];
    q.alower = vec![f64::NEG_INFINITY, 0.2];
    let s = solve(&q);
    assert_certified(&s, "known");
    assert_eq!(s.active_count, 2);
    assert_near(&s.x, &[0.6, 0.4], 1e-15, "x");
    assert_near(&s.dual, &[0.0, 0.0, 0.5, -0.1], 1e-15, "dual");
    assert_eq!(s.active, vec![Inactive, Inactive, AtUpper, AtLower]);
    assert!((s.objective - (0.5 * (0.36 + 0.16) - 1.0)).abs() < 1e-15);
}

#[test]
fn qp_goldfarb_idnani_and_equality_reference_problems() {
    // Goldfarb and Idnani (1983): min 0.5*|x|^2 - 5*x1 with three inequalities.
    let mut q = Owned::new(3, 3).identity_hessian();
    q.g = vec![0.0, -5.0, 0.0];
    q.a = vec![-4.0, -3.0, 0.0, 2.0, 1.0, 0.0, 0.0, -2.0, 1.0];
    q.alower = vec![-8.0, 2.0, 0.0];
    let s = solve(&q);
    assert_certified(&s, "goldfarb-idnani");
    assert_eq!(s.active_count, 2);
    assert_near(&s.x, &[10.0 / 21.0, 22.0 / 21.0, 44.0 / 21.0], 1e-14, "x");
    assert_near(
        &s.dual,
        &[0.0, 0.0, 0.0, 0.0, -5.0 / 21.0, -44.0 / 21.0],
        1e-14,
        "dual",
    );

    // Three equalities, two variables with identical columns (qpsolvers).
    let mut q = Owned::new(5, 3).identity_hessian();
    q.g = vec![
        -0.73727161,
        -0.75526241,
        -0.04741426,
        0.11260887,
        0.11260887,
    ];
    q.a = vec![
        3.6, -3.4, -3.8, 1.6, 1.6, 0.0, -1.9, -1.7, -4.0, -4.0, -9.72, -8.67, 0.0, 0.0, 0.0,
    ];
    q.alower = vec![1.02, 0.03, 0.081];
    q.aupper = q.alower.clone();
    let s = solve(&q);
    assert_certified(&s, "equalities");
    assert_eq!(s.active_count, 3);
    assert_near(
        &s.x,
        &[0.07313507, -0.09133482, -0.08677699, 0.03638213, 0.03638213],
        1e-7,
        "x",
    );

    // Bounds, an equality, an inequality and an infinite bound.
    let mut q = Owned::new(3, 3);
    let root = [1.0, 2.0, 0.0, -8.0, 3.0, 2.0, 0.0, 1.0, 1.0];
    for i in 0..3 {
        for j in 0..3 {
            q.h[i * 3 + j] = (0..3).map(|k| root[k * 3 + i] * root[k * 3 + j]).sum();
        }
    }
    q.g = vec![-13.0, 15.0, 7.0];
    q.lower = vec![-0.5, -0.4, -0.5];
    q.upper = vec![1.0, 1.0, 1.0];
    q.a = vec![4.0, 2.0, 0.0, -1.0, 2.0, -1.0, 1.0, 1.0, 1.0];
    q.alower = vec![f64::NEG_INFINITY, f64::NEG_INFINITY, 1.0];
    q.aupper = vec![f64::INFINITY, -2.0, 1.0];
    let s = solve(&q);
    assert_certified(&s, "mixed");
    assert_near(&s.x, &[0.4, -0.4, 1.0], 1e-13, "x");
}

/// G0 KKT certification battery: 500 random strictly convex, PSD-singular and
/// `H = 0` instances, `n` in 1..=64 and `m` in 0..=128, each certified to
/// `1e-10` in primal, dual and complementarity residual by the independent
/// recomputation, and never worse than the known feasible point.
#[test]
fn qp_kkt_battery_500_instances_certify_residuals() {
    let extremes = [(1, 0), (1, 128), (64, 0), (64, 128), (2, 128), (64, 1)];
    let mut failures = Vec::new();
    let mut worst = [0.0_f64; 3];
    let mut seen_n = [false; 65];
    let mut max_m = 0;
    let mut min_m = usize::MAX;
    let mut active_total = 0;
    for case in 0..500_u64 {
        let kind = [Kind::StrictlyConvex, Kind::Singular, Kind::Linear][(case % 3) as usize];
        let mut rng = Rng::new(10_000 + case);
        let (n, m) = if (case as usize) < 3 * extremes.len() {
            extremes[case as usize / 3]
        } else {
            (1 + rng.below(64), rng.below(129))
        };
        let neq = rng.below(m.min(n / 2) + 1);
        let (q, feasible) = random_qp(kind, n, m, neq, case);
        seen_n[n] = true;
        max_m = max_m.max(m);
        min_m = min_m.min(m);
        let s = solve(&q);
        active_total += s.active_count;
        let k = kind as usize;
        worst[k] = worst[k].max(s.residuals.max());
        let reference = q.objective(&feasible);
        let ok = s.status == QpStatus::Optimal
            && s.residuals.primal <= KKT_TOL
            && s.residuals.dual <= KKT_TOL
            && s.residuals.complementarity <= KKT_TOL
            && s.objective <= reference + 1e-9 * (1.0 + reference.abs());
        if !ok {
            failures.push(format!(
                "case {case} {kind:?} n={n} m={m} neq={neq}: {:?} {:?} it={} rounds={} f={} ref={}",
                s.status, s.residuals, s.iterations, s.rounds, s.objective, reference
            ));
        }
    }
    eprintln!(
        "qp battery worst residual: strictly convex {:.3e}, singular {:.3e}, linear {:.3e}",
        worst[0], worst[1], worst[2]
    );
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
    assert!(seen_n[1] && seen_n[64], "battery spans n = 1..64");
    assert_eq!((min_m, max_m), (0, 128), "battery spans m = 0..128");
    assert!(
        active_total > 500,
        "constraints are active across the battery"
    );
}

#[test]
fn qp_soft_row_battery_certifies_every_kind_and_restarts_in_one_pass() {
    // Soft rows on all three kinds. In a linear program the yielding rows are
    // the only curvature; once a proximal round changes no working-set member
    // the iteration contracts at prox/(prox + curvature), and without the
    // shrinking LP weight such problems ended at the proximal round limit
    // with a dual residual of 4e-9.
    let mut failures = Vec::new();
    let mut worst = [0.0_f64; 3];
    let mut yielding = [0_usize; 3];
    let mut max_rounds = [0_usize; 3];
    for case in 0..150_u64 {
        let kind = [Kind::StrictlyConvex, Kind::Singular, Kind::Linear][(case % 3) as usize];
        let mut rng = Rng::new(30_000 + case);
        let (n, m) = (1 + rng.below(64), 1 + rng.below(128));
        let neq = rng.below(m.min(n / 2) + 1);
        let (mut q, feasible) = random_qp(kind, n, m, neq, 60_000 + case);
        for c in n..n + m {
            if rng.uniform() < 0.6 {
                q.threshold[c] = 0.5 * rng.uniform();
                q.compliance[c] = 0.01 + rng.uniform();
            }
        }
        let mut ws = QpWorkspace::new(n, m).expect("workspace");
        let cold = solve_in(&q, &mut ws, QpStart::Cold);
        let warm = solve_in(&q, &mut ws, QpStart::Warm);
        let k = kind as usize;
        worst[k] = worst[k].max(cold.residuals.max()).max(warm.residuals.max());
        yielding[k] += cold.active.iter().filter(|a| a.is_yielding()).count();
        max_rounds[k] = max_rounds[k].max(cold.rounds);
        let reference = q.objective(&feasible);
        let ok = cold.status == QpStatus::Optimal
            && cold.residuals.max() <= KKT_TOL
            && cold.objective <= reference + 1e-9 * (1.0 + reference.abs())
            && warm.status == QpStatus::Optimal
            && warm.residuals.max() <= KKT_TOL
            && warm.iterations <= 1
            && warm.changes == 0
            && cold.rounds < super::PROXITER / 2;
        if !ok {
            failures.push(format!(
                "case {case} {kind:?} n={n} m={m} neq={neq}: cold {:?} {:?} rounds={} f={} \
                 ref={reference}; warm {:?} {:?} it={} changes={}",
                cold.status,
                cold.residuals,
                cold.rounds,
                cold.objective,
                warm.status,
                warm.residuals,
                warm.iterations,
                warm.changes
            ));
        }
    }
    eprintln!(
        "qp soft battery worst residual: strictly convex {:.3e}, singular {:.3e}, linear {:.3e}; \
         max rounds {max_rounds:?}",
        worst[0], worst[1], worst[2]
    );
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
    assert!(
        yielding.iter().all(|&y| y > 50),
        "soft rows yield in every kind: {yielding:?}"
    );
}

#[test]
fn qp_conflicting_hard_pair_is_primal_infeasible() {
    // x >= 2 and x <= 1 as hard rows.
    let mut q = Owned::new(1, 2);
    q.h = vec![1.0];
    q.g = vec![-1.5];
    q.a = vec![1.0, 1.0];
    q.alower = vec![2.0, f64::NEG_INFINITY];
    q.aupper = vec![f64::INFINITY, 1.0];
    let s = solve(&q);
    assert_eq!(s.status, QpStatus::PrimalInfeasible);

    // The same pair as the linear objective 0.3*x is infeasible as well.
    q.h = vec![0.0];
    q.g = vec![0.3];
    assert_eq!(solve(&q).status, QpStatus::PrimalInfeasible);
}

#[test]
fn qp_conflicting_soft_pair_yields_with_analytic_slack() {
    // x >= 2 (threshold 0.2, compliance 1) and x <= 1 (threshold 0.5,
    // compliance 3) are both violated at the optimum. Stationarity
    //   x - 1.5 - (0.2 + (2 - x)/1) + (0.5 + (x - 1)/3) = 0
    // gives x = 53/35, slacks 17/35 and 18/35, multipliers -24/35 and 47/70.
    let mut q = Owned::new(1, 2);
    q.h = vec![1.0];
    q.g = vec![-1.5];
    q.a = vec![1.0, 1.0];
    q.alower = vec![2.0, f64::NEG_INFINITY];
    q.aupper = vec![f64::INFINITY, 1.0];
    q.threshold = vec![0.0, 0.2, 0.5];
    q.compliance = vec![0.0, 1.0, 3.0];
    let s = solve(&q);
    assert_certified(&s, "soft pair");
    assert_near(&s.x, &[53.0 / 35.0], 1e-15, "x");
    assert_near(&s.slack, &[0.0, 17.0 / 35.0, 18.0 / 35.0], 1e-15, "slack");
    assert_near(&s.dual, &[0.0, -24.0 / 35.0, 47.0 / 70.0], 1e-15, "dual");
    assert_eq!(
        s.slack[0].to_bits(),
        0.0_f64.to_bits(),
        "hard slack is exactly zero"
    );
    assert_eq!(s.active, vec![Inactive, YieldingLower, YieldingUpper]);
    let s0 = 17.0 / 35.0;
    let s1 = 18.0 / 35.0;
    let x = 53.0 / 35.0;
    let expected = 0.5 * x * x - 1.5 * x + 0.2 * s0 + s0 * s0 / 2.0 + 0.5 * s1 + s1 * s1 / 6.0;
    assert!((s.objective - expected).abs() < 1e-14);

    // Linear objective 0.3*x (H = 0, the LP path): 0.3 - (0.2 + 2 - x) +
    // (0.5 + (x - 1)/3) = 0 gives x = 1.3, slacks 0.7 and 0.3.
    q.h = vec![0.0];
    q.g = vec![0.3];
    let s = solve(&q);
    assert_certified(&s, "soft pair LP");
    assert_near(&s.x, &[1.3], 1e-12, "x");
    assert_near(&s.slack, &[0.0, 0.7, 0.3], 1e-12, "slack");
    assert_near(&s.dual, &[0.0, -0.9, 0.6], 1e-12, "dual");
}

#[test]
fn qp_soft_constraint_below_threshold_is_exact_with_zero_slack() {
    // min 0.5*|x|^2 - x0 - x1  s.t.  x0 + x1 <= 1: the hard multiplier is 0.5.
    let mut hard = Owned::new(2, 1).identity_hessian();
    hard.g = vec![-1.0, -1.0];
    hard.a = vec![1.0, 1.0];
    hard.aupper = vec![1.0];
    let h = solve(&hard);
    assert_certified(&h, "hard");
    assert_near(&h.dual, &[0.0, 0.0, 0.5], 1e-15, "hard dual");

    // Soft with a threshold above the hard multiplier: the constraint holds
    // exactly, its slack is exactly zero and the solution is bit-identical.
    let mut soft = hard.clone();
    soft.threshold = vec![0.0, 0.0, 5.0];
    soft.compliance = vec![0.0, 0.0, 1.0];
    let s = solve(&soft);
    assert_certified(&s, "soft holds");
    assert!(s.slack.iter().all(|v| v.to_bits() == 0.0_f64.to_bits()));
    assert_eq!(s.active[2], ConstraintActivity::AtUpper);
    for (a, b) in s.x.iter().zip(&h.x) {
        assert_eq!(a.to_bits(), b.to_bits(), "exact hard recovery");
    }

    // Threshold below the hard multiplier: yields. Stationarity gives
    // x0 = x1 = 1 - lam, the violation is s = 2*(1 - lam) - 1 = 1 - 2*lam, and
    // the yield law lam = w + s/k (w = 0.2, k = 1) gives lam = (1 + w)/3 = 0.4,
    // s = k*(lam - w) = 0.2.
    soft.threshold[2] = 0.2;
    let s = solve(&soft);
    assert_certified(&s, "soft yields");
    let lam = (1.0 + 0.2) / 3.0;
    assert_near(&s.dual, &[0.0, 0.0, lam], 1e-15, "dual");
    assert_near(&s.slack, &[0.0, 0.0, lam - 0.2], 1e-15, "slack");
    assert_near(&s.x, &[1.0 - lam, 1.0 - lam], 1e-15, "x");
    assert_eq!(s.active[2], ConstraintActivity::YieldingUpper);
}

#[test]
fn qp_soft_threshold_law_reference_values() {
    // MuJoCo SoftKnownSolution: min 0.5*x^2 - x s.t. x <= 0 needs multiplier 1.
    let mut q = Owned::new(1, 0);
    q.h = vec![1.0];
    q.g = vec![-1.0];
    q.upper = vec![0.0];
    q.threshold = vec![2.0];
    q.compliance = vec![1.0];
    let s = solve(&q);
    assert_certified(&s, "holds");
    assert_near(&s.x, &[0.0], 1e-15, "x");
    assert_near(&s.dual, &[1.0], 1e-15, "dual");
    assert_eq!(s.slack[0].to_bits(), 0.0_f64.to_bits());
    assert_eq!(s.active, vec![ConstraintActivity::AtUpper]);

    // Threshold 0.5, compliance 3: dual = (1 + 3*0.5)/(1 + 3).
    q.threshold = vec![0.5];
    q.compliance = vec![3.0];
    let s = solve(&q);
    assert_certified(&s, "yields");
    assert_near(&s.dual, &[2.5 / 4.0], 1e-15, "dual");
    assert_near(&s.x, &[3.0 * (2.5 / 4.0 - 0.5)], 1e-15, "x");
    assert_near(&s.slack, &[3.0 * (2.5 / 4.0 - 0.5)], 1e-15, "slack");
    assert_eq!(s.active, vec![ConstraintActivity::YieldingUpper]);

    // No threshold: quadratic penalty, dual = 1/(1 + 3).
    q.threshold = vec![0.0];
    let s = solve(&q);
    assert_certified(&s, "penalty");
    assert_near(&s.dual, &[0.25], 1e-15, "dual");
    assert_near(&s.x, &[0.75], 1e-15, "x");
}

#[test]
fn qp_soft_dependent_duplicates_share_the_multiplier() {
    // MuJoCo SoftDependent: min 0.5*x^2 - x s.t. x = 0 three times, soft.
    for threshold in [0.2, 0.4, 2.0] {
        let mut q = Owned::new(1, 3);
        q.h = vec![1.0];
        q.g = vec![-1.0];
        q.a = vec![1.0, 1.0, 1.0];
        q.alower = vec![0.0; 3];
        q.aupper = vec![0.0; 3];
        q.threshold = vec![0.0, threshold, threshold, threshold];
        q.compliance = vec![0.0, 0.5, 0.5, 0.5];
        let s = solve(&q);
        assert_certified(&s, "soft dependent");
        assert_eq!(s.active_count, if threshold < 2.0 { 3 } else { 1 });
        if 3.0 * threshold > 1.0 {
            assert!(s.x[0].abs() < 1e-14, "thresholds hold: {}", s.x[0]);
        } else {
            assert_near(&s.x, &[0.4 / 7.0], 1e-14, "x");
            assert_eq!(s.active.iter().filter(|a| a.is_yielding()).count(), 3);
        }
    }
}

#[test]
fn qp_warm_restart_from_optimal_active_set_takes_one_pass() {
    let mut tested = [0_usize; 3];
    for case in 0..60_u64 {
        let kind = [Kind::StrictlyConvex, Kind::Singular, Kind::Linear][(case % 3) as usize];
        let mut rng = Rng::new(77_000 + case);
        let n = 2 + rng.below(23);
        let m = rng.below(3 * n);
        let neq = rng.below(m.min(n / 2) + 1);
        let (mut q, _) = random_qp(kind, n, m, neq, 500 + case);
        if case % 2 == 1 {
            // Soft rows with thresholds and compliances, some yielding.
            for c in n..n + m {
                q.threshold[c] = 0.5 * rng.uniform();
                q.compliance[c] = 0.1 + rng.uniform();
            }
        }
        let mut ws = QpWorkspace::new(n, m).expect("workspace");
        let cold = solve_in(&q, &mut ws, QpStart::Cold);
        assert_certified(&cold, "cold");
        let warm = solve_in(&q, &mut ws, QpStart::Warm);
        assert_certified(&warm, "warm");
        assert!(
            warm.iterations <= 1 && warm.changes == 0,
            "case {case} {kind:?}: warm restart took {} passes, {} changes",
            warm.iterations,
            warm.changes
        );
        assert_eq!(warm.active, cold.active, "case {case}: active set");
        let scale = 1.0 + cold.x.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        for (a, b) in warm.x.iter().zip(&cold.x) {
            assert!((a - b).abs() <= 1e-12 * scale, "case {case}: {a} vs {b}");
        }
        // A second restart reproduces the first (bitwise when H > 0, where the
        // proximal center plays no role).
        let again = solve_in(&q, &mut ws, QpStart::Warm);
        assert!(again.iterations <= 1 && again.changes == 0);
        for (a, b) in again.x.iter().zip(&warm.x) {
            if kind == Kind::StrictlyConvex {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "case {case}: deterministic restart"
                );
            } else {
                assert!((a - b).abs() <= 1e-12 * scale);
            }
        }
        tested[kind as usize] += 1;
    }
    assert_eq!(tested, [20, 20, 20]);
}

#[test]
fn qp_warm_start_from_arbitrary_masks_matches_cold_solution() {
    // MuJoCo Warmstart: from all-upper and all-lower masks the solution is
    // the cold one.
    for seed in 0..10 {
        let (q, _) = random_qp(Kind::StrictlyConvex, 10, 30, 3, 900 + seed);
        let cold = solve(&q);
        assert_certified(&cold, "cold");
        for mask in [ConstraintActivity::AtUpper, ConstraintActivity::AtLower] {
            let mut ws = QpWorkspace::new(10, 30).expect("workspace");
            ws.active_set_mut().as_mut_slice().fill(mask);
            let warm = solve_in(&q, &mut ws, QpStart::Warm);
            assert_certified(&warm, "masked warm start");
            assert_eq!(warm.active_count, cold.active_count);
            assert_near(&warm.x, &cold.x, 1e-12, "x");
        }
    }
}

#[test]
fn qp_linear_programs_reference_solutions() {
    // min x0 - 2*x1 + 0.5*x2  s.t.  -1 <= x <= 1
    let mut q = Owned::new(3, 0);
    q.g = vec![1.0, -2.0, 0.5];
    q.lower = vec![-1.0; 3];
    q.upper = vec![1.0; 3];
    let s = solve(&q);
    assert_certified(&s, "box LP");
    assert_eq!(s.active_count, 3);
    assert_near(&s.x, &[-1.0, 1.0, -1.0], 5e-15, "x");
    assert_near(&s.dual, &[-1.0, 2.0, -0.5], 5e-15, "dual");
    assert_eq!(s.active, vec![AtLower, AtUpper, AtLower]);

    // min -x0 - x1  s.t.  x >= 0,  x0 + 2*x1 <= 4,  3*x0 + x1 <= 6
    let mut q = Owned::new(2, 2);
    q.g = vec![-1.0, -1.0];
    q.lower = vec![0.0, 0.0];
    q.a = vec![1.0, 2.0, 3.0, 1.0];
    q.aupper = vec![4.0, 6.0];
    let s = solve(&q);
    assert_certified(&s, "polytope LP");
    assert_near(&s.x, &[1.6, 1.2], 5e-15, "x");
    assert_near(&s.dual, &[0.0, 0.0, 0.4, 0.2], 5e-15, "dual");

    // min x0 + 2*x1  s.t.  0 <= x <= 2,  x0 + x1 = 1
    let mut q = Owned::new(2, 1);
    q.g = vec![1.0, 2.0];
    q.lower = vec![0.0, 0.0];
    q.upper = vec![2.0, 2.0];
    q.a = vec![1.0, 1.0];
    q.alower = vec![1.0];
    q.aupper = vec![1.0];
    let s = solve(&q);
    assert_certified(&s, "equality LP");
    assert_near(&s.x, &[1.0, 0.0], 5e-15, "x");
    assert_near(&s.dual, &[0.0, -1.0, -1.0], 5e-15, "dual");

    // A long face along which the objective decreases slowly.
    let mut q = Owned::new(2, 1);
    q.g = vec![0.0, -1.0];
    q.lower = vec![0.0, f64::NEG_INFINITY];
    q.upper = vec![1000.0, f64::INFINITY];
    q.a = vec![-0.001, 1.0];
    q.aupper = vec![0.0];
    let s = solve(&q);
    assert_certified(&s, "long face");
    assert_near(&s.x, &[1000.0, 1.0], 1e-11, "x");
}

#[test]
fn qp_unbounded_objectives_are_dual_infeasible() {
    // x0 decreases freely.
    let mut q = Owned::new(2, 0);
    q.g = vec![1.0, 0.0];
    q.upper = vec![1.0, 1.0];
    assert_eq!(solve(&q).status, QpStatus::DualInfeasible);

    // A ray of the feasible cone x0 >= x1 >= 0.
    let mut q = Owned::new(2, 1);
    q.g = vec![-1.0, 0.5];
    q.lower = vec![0.0, 0.0];
    q.a = vec![1.0, -1.0];
    q.alower = vec![0.0];
    assert_eq!(solve(&q).status, QpStatus::DualInfeasible);

    // A bound on x0 makes it bounded; so does a soft bound
    // (min -x0 + (x0 - 3)^2/2 for x0 > 3).
    q.upper = vec![3.0, f64::INFINITY];
    let s = solve(&q);
    assert_certified(&s, "bounded");
    assert_near(&s.x, &[3.0, 0.0], 5e-15, "x");
    q.compliance[0] = 1.0;
    let s = solve(&q);
    assert_certified(&s, "soft bounded");
    assert_near(&s.x, &[4.0, 0.0], 2e-10, "x");
    assert_near(&s.slack, &[1.0, 0.0, 0.0], 2e-10, "slack");

    // Unbounded along the null space of a singular H.
    let mut q = Owned::new(3, 0);
    q.h = vec![1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    q.g = vec![-1.0, -1.0, 1.0];
    assert_eq!(solve(&q).status, QpStatus::DualInfeasible);
}

#[test]
fn qp_singular_hessian_reference_solutions() {
    // min 0.5*(x0 + x1 - 1)^2 + x2  s.t.  -1 <= x <= 1,  x0 - x1 = 0.5
    let mut q = Owned::new(3, 1);
    q.h = vec![1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    q.g = vec![-1.0, -1.0, 1.0];
    q.lower = vec![-1.0; 3];
    q.upper = vec![1.0; 3];
    q.a = vec![1.0, -1.0, 0.0];
    q.alower = vec![0.5];
    q.aupper = vec![0.5];
    let s = solve(&q);
    assert_certified(&s, "singular");
    assert!(s.rounds > 0, "a singular Hessian iterates proximal rounds");
    assert_near(&s.x, &[0.75, 0.25, -1.0], 1e-11, "x");
    assert_near(&s.dual, &[0.0, 0.0, -1.0, 0.0], 1e-13, "dual");

    // g in the range of H: bounded by curvature alone.
    let mut q = Owned::new(3, 0);
    q.h = vec![1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    q.g = vec![-1.0, -1.0, 0.0];
    let s = solve(&q);
    assert_certified(&s, "range");
    assert!((s.x[0] + s.x[1] - 1.0).abs() < 3e-12);

    // Curvature that is negative within rounding error is not indefinite.
    let mut q = Owned::new(2, 0);
    q.h = vec![1.0, 0.0, 0.0, -f64::EPSILON / 10.0];
    q.g = vec![-0.5, 0.0];
    q.lower = vec![-1.0, -1.0];
    q.upper = vec![1.0, 1.0];
    let s = solve(&q);
    assert_eq!(s.status, QpStatus::Optimal);
    assert!((s.x[0] - 0.5).abs() < 1e-9);
}

#[test]
fn qp_degenerate_dependent_and_nearly_parallel_constraints() {
    // Three constraints meet at (1, 1), one repeated (MuJoCo Degenerate).
    let mut q = Owned::new(2, 4).identity_hessian();
    q.g = vec![-2.0, -2.0];
    q.a = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    q.aupper = vec![1.0, 1.0, 2.0, 2.0];
    let s = solve(&q);
    assert_certified(&s, "degenerate");
    assert_near(&s.x, &[1.0, 1.0], 1e-12, "x");

    // The working set fills, then mostly empties (MuJoCo FullWorkingSet).
    let n = 20;
    let mut q = Owned::new(n, 1).identity_hessian();
    for i in 0..n {
        q.lower[i] = 1.0;
        q.a[i] = (if i % 2 == 1 { -1.0 } else { 1.0 }) + 1e-6 * (i as f64).sin();
    }
    q.alower = vec![1.01];
    let s = solve(&q);
    assert_certified(&s, "full working set");
    assert_eq!(s.active[n], ConstraintActivity::AtLower);

    // Nearly parallel rows are not reported infeasible (MuJoCo NearlyParallel).
    let mut rng = Rng::new(3);
    for eps in [1e-3, 1e-6, 1e-9, 1e-12] {
        for _ in 0..10 {
            let n = 4;
            let mut q = Owned::new(n, 3).identity_hessian();
            for i in 0..n {
                q.a[i] = rng.normal();
                q.a[n + i] = q.a[i] + eps * rng.normal();
                q.a[2 * n + i] = rng.normal();
                q.g[i] = -10.0 * q.a[i];
            }
            q.aupper = vec![1.0; 3];
            let s = solve(&q);
            assert_certified(&s, "nearly parallel");
        }
    }

    // Inconsistent inequalities and equalities are infeasible (MuJoCo Failure).
    let mut q = Owned::new(2, 2).identity_hessian();
    q.a = vec![1.0, 1.0, 2.0, 2.0];
    q.alower = vec![f64::NEG_INFINITY, 2.0];
    q.aupper = vec![0.0, f64::INFINITY];
    assert_eq!(solve(&q).status, QpStatus::PrimalInfeasible);
    q.alower = vec![0.0, 2.0];
    q.aupper = vec![0.0, 2.0];
    assert_eq!(solve(&q).status, QpStatus::PrimalInfeasible);

    // A hard zero row whose bounds exclude zero is infeasible.
    let mut q = Owned::new(2, 1).identity_hessian();
    q.alower = vec![1.0];
    assert_eq!(solve(&q).status, QpStatus::PrimalInfeasible);
}

#[test]
fn qp_equal_violations_and_ratios_resolve_to_the_smallest_index() {
    // Two identical rows are violated equally at the unconstrained minimum:
    // the first maximum in index order (row 0) is added and carries the whole
    // multiplier; its duplicate is dependent and stays inactive.
    let mut q = Owned::new(2, 3).identity_hessian();
    q.g = vec![-1.0, -1.0];
    q.a = vec![0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    q.aupper = vec![f64::INFINITY, 1.0, 1.0];
    let s = solve(&q);
    assert_certified(&s, "duplicates");
    assert_near(&s.dual, &[0.0, 0.0, 0.0, 0.5, 0.0], 1e-15, "dual");
    assert_eq!(s.active[3], ConstraintActivity::AtUpper);
    assert_eq!(s.active[4], ConstraintActivity::Inactive);

    // Equal ratio in the active-set step: two soft bounds warm-started rigid
    // exceed their thresholds at the same step fraction (w0/a0 = w1/a1); the
    // smaller index transitions first, then the second, and the result is
    // the analytic yield of both.
    let mut q = Owned::new(2, 0).identity_hessian();
    q.g = vec![-2.0, -4.0];
    q.upper = vec![0.0, 0.0];
    q.threshold = vec![0.5, 1.0];
    q.compliance = vec![1.0, 1.0];
    let mut ws = QpWorkspace::new(2, 0).expect("workspace");
    ws.active_set_mut()
        .as_mut_slice()
        .copy_from_slice(&[ConstraintActivity::AtUpper, ConstraintActivity::AtUpper]);
    let s = solve_in(&q, &mut ws, QpStart::Warm);
    assert_certified(&s, "equal ratio");
    // Both yield: x_i = -g_i - lam_i and lam_i = w_i + x_i/k_i (k_i = 1), so
    // x_i = (|g_i| - w_i)/2 = slack_i.
    assert_near(&s.x, &[0.75, 1.5], 1e-15, "x");
    assert_near(&s.slack, &[0.75, 1.5], 1e-15, "slack");
    assert_eq!(s.changes, 2, "one transition per tied constraint");
}

#[test]
fn qp_solves_are_bitwise_deterministic() {
    for (kind, seed) in [
        (Kind::StrictlyConvex, 1_u64),
        (Kind::Singular, 2),
        (Kind::Linear, 3),
    ] {
        let (mut q, _) = random_qp(kind, 16, 40, 4, seed);
        for c in 16..56 {
            if c % 3 == 0 {
                q.threshold[c] = 0.25;
                q.compliance[c] = 0.5;
            }
        }
        let a = solve(&q);
        let b = solve(&q);
        assert_certified(&a, "determinism");
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&a.x), bits(&b.x));
        assert_eq!(bits(&a.dual), bits(&b.dual));
        assert_eq!(bits(&a.slack), bits(&b.slack));
        assert_eq!(a.active, b.active);
        assert_eq!(a.iterations, b.iterations);
        assert_eq!(a.residuals.max().to_bits(), b.residuals.max().to_bits());
    }
}

#[test]
fn qp_refuses_indefinite_hessians_and_leaves_outputs_untouched() {
    let mut q = Owned::new(2, 0).identity_hessian();
    q.g = vec![-1.0, 2.0];
    let mut ws = QpWorkspace::new(2, 0).expect("workspace");
    let first = solve_in(&q, &mut ws, QpStart::Cold);
    assert_certified(&first, "definite");

    for h in [
        vec![1.0, 0.0, 0.0, -1.0],
        vec![0.0, 1.0, 1.0, 0.0],
        vec![-1.0, 0.0, 0.0, -2.0],
    ] {
        let mut bad = q.clone();
        bad.h = h;
        let err = with_cx(|cx| {
            solve_qp(&bad.problem(), &mut ws, QpStart::Cold, cx)
                .map(|r| r.status)
                .expect_err("indefinite")
        });
        assert_eq!(err, QpError::IndefiniteHessian);
        assert_eq!(ws.solution(), first.x.as_slice(), "outputs untouched");
        assert_eq!(ws.multipliers(), first.dual.as_slice());
    }
}

#[test]
fn qp_refuses_crossed_bounds_on_hard_and_soft_constraints() {
    let mut q = Owned::new(2, 1).identity_hessian();
    q.lower = vec![1.0, 0.0];
    q.upper = vec![0.0, 1.0];
    assert_eq!(
        refusal(&q),
        QpError::CrossedBounds {
            constraint: 0,
            lower: 1.0,
            upper: 0.0
        }
    );

    let mut q = Owned::new(2, 1).identity_hessian();
    q.a = vec![1.0, 1.0];
    q.alower = vec![3.0];
    q.aupper = vec![2.0];
    assert!(matches!(
        refusal(&q),
        QpError::CrossedBounds { constraint: 2, .. }
    ));
    q.compliance[2] = 1.0;
    assert!(matches!(
        refusal(&q),
        QpError::CrossedBounds { constraint: 2, .. }
    ));

    // Bounds beyond the absent threshold on the wrong side.
    let mut q = Owned::new(1, 0).identity_hessian();
    q.lower = vec![f64::INFINITY];
    assert!(matches!(
        refusal(&q),
        QpError::InvalidBound { constraint: 0, .. }
    ));
    let mut q = Owned::new(1, 0).identity_hessian();
    q.upper = vec![-2e10];
    assert!(matches!(
        refusal(&q),
        QpError::InvalidBound { constraint: 0, .. }
    ));
}

#[test]
#[allow(clippy::too_many_lines)]
fn qp_refuses_non_finite_and_malformed_inputs() {
    let base = {
        let mut q = Owned::new(2, 1).identity_hessian();
        q.a = vec![1.0, -1.0];
        q.aupper = vec![1.0];
        q
    };
    let cases: Vec<(Mutation, QpError)> = vec![
        (
            Box::new(|q: &mut Owned| q.h[1] = f64::NAN),
            QpError::NonFinite {
                field: "hessian",
                index: 1,
            },
        ),
        (
            Box::new(|q: &mut Owned| q.g[0] = f64::INFINITY),
            QpError::NonFinite {
                field: "linear",
                index: 0,
            },
        ),
        (
            Box::new(|q: &mut Owned| q.a[1] = f64::NEG_INFINITY),
            QpError::NonFinite {
                field: "rows",
                index: 1,
            },
        ),
        (
            Box::new(|q: &mut Owned| q.upper[1] = f64::NAN),
            QpError::NonFinite {
                field: "upper",
                index: 1,
            },
        ),
        (
            Box::new(|q: &mut Owned| q.alower[0] = f64::NAN),
            QpError::NonFinite {
                field: "row_lower",
                index: 0,
            },
        ),
        (
            Box::new(|q: &mut Owned| q.threshold[2] = f64::NAN),
            QpError::NonFinite {
                field: "threshold",
                index: 2,
            },
        ),
        (
            Box::new(|q: &mut Owned| q.compliance[1] = f64::INFINITY),
            QpError::NonFinite {
                field: "compliance",
                index: 1,
            },
        ),
        (
            Box::new(|q: &mut Owned| q.h[1] = 0.5),
            QpError::AsymmetricHessian { row: 1, column: 0 },
        ),
        (
            Box::new(|q: &mut Owned| q.threshold[2] = 0.3),
            QpError::InvalidSoftness {
                constraint: 2,
                threshold: 0.3,
                compliance: 0.0,
            },
        ),
        (
            Box::new(|q: &mut Owned| q.compliance[0] = -1.0),
            QpError::InvalidSoftness {
                constraint: 0,
                threshold: 0.0,
                compliance: -1.0,
            },
        ),
        (
            Box::new(|q: &mut Owned| q.h.push(0.0)),
            QpError::Shape {
                field: "hessian",
                expected: 4,
                found: 5,
            },
        ),
        (
            Box::new(|q: &mut Owned| q.alower.push(0.0)),
            QpError::Shape {
                field: "row_lower",
                expected: 1,
                found: 2,
            },
        ),
    ];
    for (i, (mutate, expected)) in cases.iter().enumerate() {
        let mut q = base.clone();
        mutate(&mut q);
        assert_eq!(refusal(&q), *expected, "case {i}");
    }

    // Workspace and problem shapes.
    assert_eq!(QpWorkspace::new(0, 3).err(), Some(QpError::NoVariables));
    assert!(matches!(
        QpWorkspace::new(usize::MAX, 1),
        Err(QpError::TooLarge { .. })
    ));
    let mut ws = QpWorkspace::new(3, 1).expect("workspace");
    let err = with_cx(|cx| {
        solve_qp(&base.problem(), &mut ws, QpStart::Cold, cx)
            .map(|r| r.status)
            .expect_err("workspace mismatch")
    });
    assert_eq!(
        err,
        QpError::WorkspaceShape {
            variables: 2,
            workspace_variables: 3,
            workspace_rows: 1
        }
    );
    let mut ws = QpWorkspace::new(2, 2).expect("workspace");
    let err = with_cx(|cx| {
        solve_qp(&base.problem(), &mut ws, QpStart::Cold, cx)
            .map(|r| r.status)
            .expect_err("row count mismatch")
    });
    assert_eq!(
        err,
        QpError::Shape {
            field: "rows",
            expected: 4,
            found: 2
        }
    );
    let empty = QpProblem::new(&[], &[]);
    let mut ws = QpWorkspace::new(1, 0).expect("workspace");
    let err = with_cx(|cx| {
        solve_qp(&empty, &mut ws, QpStart::Cold, cx)
            .map(|r| r.status)
            .expect_err("no variables")
    });
    assert_eq!(err, QpError::NoVariables);
}

#[test]
fn qp_cancellation_is_reported_before_any_active_set_pass() {
    let (q, _) = random_qp(Kind::StrictlyConvex, 12, 30, 2, 5);
    let mut ws = QpWorkspace::new(12, 30).expect("workspace");
    let pool = ArenaPool::new(ArenaConfig::default());
    let gate = CancelGate::new_clock_free();
    gate.request();
    let (status, iterations, changes) = pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            exec_key(),
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        let report = solve_qp(&q.problem(), &mut ws, QpStart::Cold, &cx).expect("well-formed");
        (report.status, report.iterations, report.active_set_changes)
    });
    assert_eq!(status, QpStatus::Cancelled);
    assert_eq!((iterations, changes), (0, 0));

    // The same workspace then solves normally under a live context.
    let s = solve_in(&q, &mut ws, QpStart::Cold);
    assert_certified(&s, "after cancellation");
    assert!(s.iterations > 1);
}

#[test]
fn qp_absent_bounds_follow_the_reference_threshold() {
    // +/-1e10 and beyond are absent: the problem is unconstrained.
    let mut q = Owned::new(2, 1).identity_hessian();
    q.g = vec![-3.0, 4.0];
    q.lower = vec![-1e10, -1e12];
    q.upper = vec![1e10, f64::INFINITY];
    q.a = vec![1.0, 1.0];
    q.alower = vec![-5e10];
    let s = solve(&q);
    assert_certified(&s, "absent");
    assert_eq!(s.active_count, 0);
    assert_near(&s.x, &[3.0, -4.0], 1e-15, "x");
}

#[test]
fn qp_options_default_mujoco_prox_and_validation() {
    assert_eq!(QpOptions::default(), QpOptions::conservative());
    assert_eq!(QpOptions::default().proximal_weight, 1e-4);
    assert_eq!(QpOptions::mujoco_reference().proximal_weight, 1e-6);

    // Rank-deficient PSD Hessian: min 0.5*(x0 + x1)^2 - (x0 + x1) - 0.1*x1 s.t. 0 <= x <= 2.
    let mut q = Owned::new(2, 0);
    q.h = vec![1.0, 1.0, 1.0, 1.0];
    q.g = vec![-1.0, -1.1];
    q.lower = vec![0.0, 0.0];
    q.upper = vec![2.0, 2.0];
    let mut ws = QpWorkspace::new(2, 0).expect("workspace");
    let pool = ArenaPool::new(ArenaConfig::default());
    let gate = CancelGate::new_clock_free();
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            exec_key(),
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        let r_ref = solve_qp_configured(
            &q.problem(),
            &mut ws,
            QpStart::Cold,
            QpOptions::mujoco_reference(),
            &cx,
        )
        .expect("ref solve");
        assert!(r_ref.is_optimal());
        assert_near(r_ref.solution, &[0.0, 1.1], 1e-10, "psd mujoco_reference");

        let r_cons = solve_qp_configured(
            &q.problem(),
            &mut ws,
            QpStart::Cold,
            QpOptions::conservative(),
            &cx,
        )
        .expect("conservative solve");
        assert!(r_cons.is_optimal());
        assert_near(r_cons.solution, &[0.0, 1.1], 1e-10, "psd conservative");

        let bad = QpOptions {
            proximal_weight: 0.0,
            ..QpOptions::default()
        };
        assert!(matches!(
            solve_qp_configured(&q.problem(), &mut ws, QpStart::Cold, bad, &cx),
            Err(QpError::InvalidOptions {
                field: "proximal_weight",
                ..
            })
        ));
    });
}
