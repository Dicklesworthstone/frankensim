//! Fallible matrix-free linear operator and restarted GMRES carrying `Result`
//! and cooperative [`fs_exec::Cx`] cancellation end-to-end.
//!
//! Unlike [`crate::LinearOp`], whose callbacks are infallible and forced
//! callers to encode component refusals as `NaN` plus side `RefCell`/`Cell`
//! latches, [`FallibleLinearOp`] carries the owner's concrete error `E`
//! directly across both forward and transpose actions.
//!
//! Just like [`crate::LinearOp::apply_transpose`], [`FallibleLinearOp::apply_transpose`]
//! has no default implementation so a nonsymmetric operator can never silently
//! run an adjoint solve with the forward operator.

#![forbid(unsafe_code)]

use core::convert::Infallible;
use core::fmt;

use fs_exec::Cx;

use crate::krylov::{ResidualClaim, SolveReport, StallDiagnosis};
use crate::{LinearOp, dot, norm2};

/// Fallible square linear operator with a required explicit transpose action
/// and cooperative [`Cx`] cancellation.
pub trait FallibleLinearOp {
    /// Owner refusal type carried verbatim without `NaN` encoding.
    type Error;

    /// Operator dimension (square `n x n`).
    fn n(&self) -> usize;

    /// Overwrite `y` with `A * x`.
    ///
    /// # Errors
    /// Propagates any owner, domain, or cancellation refusal directly.
    fn apply(&self, x: &[f64], y: &mut [f64], cx: &Cx<'_>) -> Result<(), Self::Error>;

    /// Overwrite `y` with `A^T * x`. Required: there is no silent default.
    ///
    /// An operator that omits `apply_transpose` does not compile:
    ///
    /// ```compile_fail
    /// use fs_exec::Cx;
    /// use fs_solver::FallibleLinearOp;
    /// struct Shift;
    /// impl FallibleLinearOp for Shift {
    ///     type Error = core::convert::Infallible;
    ///     fn n(&self) -> usize { 2 }
    ///     fn apply(&self, x: &[f64], y: &mut [f64], _cx: &Cx<'_>) -> Result<(), Self::Error> {
    ///         y[0] = x[1];
    ///         y[1] = 0.0;
    ///         Ok(())
    ///     }
    /// }
    /// ```
    ///
    /// # Errors
    /// Propagates any owner, domain, or cancellation refusal directly.
    fn apply_transpose(&self, x: &[f64], y: &mut [f64], cx: &Cx<'_>) -> Result<(), Self::Error>;
}

/// Blanket adapter presenting any infallible [`LinearOp`] as a
/// [`FallibleLinearOp`] whose error type is [`Infallible`].
#[derive(Debug, Clone, Copy)]
pub struct InfallibleLinearOp<A>(pub A);

impl<A> InfallibleLinearOp<A> {
    /// Wrap an infallible operator.
    #[must_use]
    pub const fn new(inner: A) -> Self {
        Self(inner)
    }

    /// Borrow the wrapped operator.
    #[must_use]
    pub const fn inner(&self) -> &A {
        &self.0
    }

    /// Unwrap the inner operator.
    #[must_use]
    pub fn into_inner(self) -> A {
        self.0
    }
}

impl<A: LinearOp> FallibleLinearOp for InfallibleLinearOp<A> {
    type Error = Infallible;

    fn n(&self) -> usize {
        self.0.n()
    }

    fn apply(&self, x: &[f64], y: &mut [f64], _cx: &Cx<'_>) -> Result<(), Self::Error> {
        self.0.apply(x, y);
        Ok(())
    }

    fn apply_transpose(&self, x: &[f64], y: &mut [f64], _cx: &Cx<'_>) -> Result<(), Self::Error> {
        self.0.apply_transpose(x, y);
        Ok(())
    }
}

/// Structured refusal returned by [`solve_fallible_gmres`].
#[derive(Debug)]
pub enum FallibleGmresError<E> {
    /// Invalid solver parameters (`restart == 0`, non-positive/non-finite `tol`,
    /// or `max_cycles == 0`).
    InvalidConfig(&'static str),
    /// Right-hand side length did not match `op.n()`.
    Dimension {
        /// Dimension declared by the operator.
        operator: usize,
        /// Length of the supplied right-hand side.
        rhs: usize,
    },
    /// Cooperative cancellation was requested through `Cx`.
    Cancelled,
    /// The operator returned a concrete owner refusal (never `NaN`-encoded).
    Operator(E),
    /// A right-hand side entry was non-finite.
    NonFiniteRhs {
        /// First non-finite index.
        index: usize,
        /// IEEE-754 bit pattern.
        bits: u64,
    },
    /// The operator returned non-finite values despite `Ok(())`.
    NonFiniteOperator {
        /// Stage where non-finiteness was observed.
        stage: &'static str,
    },
}

impl<E: fmt::Display> fmt::Display for FallibleGmresError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid fallible GMRES configuration: {msg}"),
            Self::Dimension { operator, rhs } => {
                write!(
                    f,
                    "dimension mismatch: operator has {operator}, rhs has {rhs}"
                )
            }
            Self::Cancelled => f.write_str("fallible GMRES cancelled"),
            Self::Operator(err) => write!(f, "linear operator refused: {err}"),
            Self::NonFiniteRhs { index, bits } => {
                write!(f, "non-finite rhs at index {index} (bits {bits:#018x})")
            }
            Self::NonFiniteOperator { stage } => {
                write!(f, "non-finite operator output during {stage}")
            }
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for FallibleGmresError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Operator(err) => Some(err),
            _ => None,
        }
    }
}

/// Completed fallible restarted-GMRES solve (converged or diagnosed stall).
#[derive(Debug, Clone)]
pub struct FallibleGmresSolution {
    /// Final solution iterate.
    pub x: Vec<f64>,
    /// Iteration count, true Euclidean relative residual, and stall diagnosis.
    pub report: SolveReport,
}

fn check_cancel<E>(cx: &Cx<'_>) -> Result<(), FallibleGmresError<E>> {
    cx.checkpoint().map_err(|_| FallibleGmresError::Cancelled)
}

fn apply_checked<A: FallibleLinearOp>(
    op: &A,
    transposed: bool,
    x: &[f64],
    y: &mut [f64],
    stage: &'static str,
    cx: &Cx<'_>,
) -> Result<(), FallibleGmresError<A::Error>> {
    check_cancel(cx)?;
    let res = if transposed {
        op.apply_transpose(x, y, cx)
    } else {
        op.apply(x, y, cx)
    };
    res.map_err(FallibleGmresError::Operator)?;
    check_cancel(cx)?;
    if !y.iter().all(|v| v.is_finite()) {
        return Err(FallibleGmresError::NonFiniteOperator { stage });
    }
    Ok(())
}

/// Deterministic restarted GMRES directly over [`FallibleLinearOp`] with
/// cooperative [`Cx`] cancellation and verbatim owner-error propagation.
///
/// Uses the crate's fixed-shape deterministic reductions (`crate::dot`,
/// `crate::norm2`, `fs_math::det::hypot`) and recomputes the true Euclidean
/// residual at the end of every restart cycle.
///
/// # Errors
/// Returns [`FallibleGmresError::Operator`] with the operator's exact refusal
/// (never encoded as `NaN`), [`FallibleGmresError::Cancelled`] on cooperative
/// cancellation, or a structured configuration/dimension/finiteness refusal.
#[allow(clippy::too_many_lines)]
pub fn solve_fallible_gmres<A: FallibleLinearOp>(
    op: &A,
    rhs: &[f64],
    restart: usize,
    tol: f64,
    max_cycles: usize,
    transposed: bool,
    cx: &Cx<'_>,
) -> Result<FallibleGmresSolution, FallibleGmresError<A::Error>> {
    check_cancel(cx)?;
    if restart == 0 {
        return Err(FallibleGmresError::InvalidConfig(
            "restart must be positive",
        ));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(FallibleGmresError::InvalidConfig(
            "tolerance must be finite and positive",
        ));
    }
    if max_cycles == 0 {
        return Err(FallibleGmresError::InvalidConfig(
            "max_cycles must be positive",
        ));
    }
    let n = op.n();
    if rhs.len() != n {
        return Err(FallibleGmresError::Dimension {
            operator: n,
            rhs: rhs.len(),
        });
    }
    for (index, &val) in rhs.iter().enumerate() {
        if !val.is_finite() {
            return Err(FallibleGmresError::NonFiniteRhs {
                index,
                bits: val.to_bits(),
            });
        }
    }

    let mut x = vec![0.0_f64; n];
    let bnorm = norm2(rhs);
    if !bnorm.is_finite() {
        return Err(FallibleGmresError::NonFiniteRhs {
            index: 0,
            bits: rhs.first().copied().map_or(0, f64::to_bits),
        });
    }
    if n == 0 || bnorm == 0.0 {
        return Ok(FallibleGmresSolution {
            x,
            report: SolveReport::from_claim(0, ResidualClaim::TrueEuclidean(0.0), tol, vec![0.0]),
        });
    }

    let m = restart.min(n).max(1);
    let mut scratch = vec![0.0_f64; n];
    let mut history = vec![1.0_f64];
    let mut iters = 0_usize;
    let mut rel = 1.0_f64;
    let mut broken = false;

    for _ in 0..max_cycles {
        check_cancel(cx)?;
        apply_checked(op, transposed, &x, &mut scratch, "cycle_residual", cx)?;
        let mut r: Vec<f64> = rhs.iter().zip(&scratch).map(|(bi, ai)| bi - ai).collect();
        let beta = norm2(&r);
        if !beta.is_finite() {
            return Err(FallibleGmresError::NonFiniteOperator {
                stage: "cycle_residual_norm",
            });
        }
        rel = beta / bnorm;
        if rel < tol {
            break;
        }
        for ri in &mut r {
            *ri /= beta;
        }

        let mut basis: Vec<Vec<f64>> = vec![r];
        let mut h = vec![0.0_f64; (m + 1) * m];
        let mut cs = vec![0.0_f64; m];
        let mut sn = vec![0.0_f64; m];
        let mut g = vec![0.0_f64; m + 1];
        g[0] = beta;
        let mut cols = 0_usize;

        for j in 0..m {
            check_cancel(cx)?;
            let mut w = vec![0.0_f64; n];
            apply_checked(op, transposed, &basis[j], &mut w, "arnoldi_apply", cx)?;
            for (i, vi) in basis.iter().enumerate() {
                let hij = dot(vi, &w);
                h[i * m + j] = hij;
                for (wk, vk) in w.iter_mut().zip(vi) {
                    *wk = hij.mul_add(-vk, *wk);
                }
            }
            let hj1 = norm2(&w);
            h[(j + 1) * m + j] = hj1;
            for i in 0..j {
                let t = cs[i].mul_add(h[i * m + j], sn[i] * h[(i + 1) * m + j]);
                h[(i + 1) * m + j] = (-sn[i]).mul_add(h[i * m + j], cs[i] * h[(i + 1) * m + j]);
                h[i * m + j] = t;
            }
            let denom = fs_math::det::hypot(h[j * m + j], hj1);
            if !denom.is_finite() || denom == 0.0 {
                broken = true;
                break;
            }
            cs[j] = h[j * m + j] / denom;
            sn[j] = hj1 / denom;
            h[j * m + j] = denom;
            h[(j + 1) * m + j] = 0.0;
            g[j + 1] = -sn[j] * g[j];
            g[j] *= cs[j];
            cols = j + 1;
            iters += 1;
            if hj1 == 0.0 || (g[j + 1].abs() / bnorm) < tol {
                break;
            }
            for wk in &mut w {
                *wk /= hj1;
            }
            basis.push(w);
        }

        if cols > 0 && !broken {
            let mut y = vec![0.0_f64; cols];
            for i in (0..cols).rev() {
                let mut acc = g[i];
                for j in (i + 1)..cols {
                    acc = h[i * m + j].mul_add(-y[j], acc);
                }
                let diag = h[i * m + i];
                if !diag.is_finite() || diag == 0.0 {
                    broken = true;
                    break;
                }
                y[i] = acc / diag;
            }
            if !broken {
                for (yj, bj) in y.iter().zip(&basis) {
                    for (xi, bji) in x.iter_mut().zip(bj) {
                        *xi = yj.mul_add(*bji, *xi);
                    }
                }
            }
        }

        apply_checked(op, transposed, &x, &mut scratch, "cycle_end_residual", cx)?;
        let diff: Vec<f64> = rhs.iter().zip(&scratch).map(|(bi, ai)| bi - ai).collect();
        let rtrue = norm2(&diff);
        if !rtrue.is_finite() {
            return Err(FallibleGmresError::NonFiniteOperator {
                stage: "cycle_end_residual_norm",
            });
        }
        rel = rtrue / bnorm;
        history.push(rel);
        if rel < tol || broken {
            break;
        }
    }

    let report = if broken {
        SolveReport::from_claim_with_diagnosis(
            iters,
            ResidualClaim::TrueEuclidean(rel),
            tol,
            history,
            StallDiagnosis::Breakdown,
        )
    } else {
        SolveReport::from_claim(iters, ResidualClaim::TrueEuclidean(rel), tol, history)
    };
    Ok(FallibleGmresSolution { x, report })
}

#[cfg(test)]
mod tests {
    use core::cell::Cell;

    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_exec::{Budget, CancelGate, ExecMode, StreamKey};

    use super::*;
    use crate::GmresState;

    struct Nonsymmetric3x3([[f64; 3]; 3]);

    impl LinearOp for Nonsymmetric3x3 {
        fn n(&self) -> usize {
            3
        }

        fn apply(&self, x: &[f64], y: &mut [f64]) {
            for r in 0..3 {
                y[r] = self.0[r][0] * x[0] + self.0[r][1] * x[1] + self.0[r][2] * x[2];
            }
        }

        fn apply_transpose(&self, x: &[f64], y: &mut [f64]) {
            for c in 0..3 {
                y[c] = self.0[0][c] * x[0] + self.0[1][c] * x[1] + self.0[2][c] * x[2];
            }
        }
    }

    fn key() -> StreamKey {
        StreamKey {
            seed: 104,
            kernel_id: 104,
            tile: 0,
            iteration: 0,
        }
    }

    #[test]
    fn infallible_adapter_matches_gmres_primal_and_transposed() {
        let mat = Nonsymmetric3x3([[4.0, 1.5, -0.5], [-0.8, 3.2, 0.7], [0.4, -1.1, 5.0]]);
        let rhs = [1.0, -2.5, 3.25];
        let pool = ArenaPool::new(ArenaConfig::default());
        let gate = CancelGate::new_clock_free();

        for transposed in [false, true] {
            let mut legacy = GmresState::new(&rhs, 3);
            let legacy_rep = legacy.run(&mat, &rhs, 1.0e-12, 5, transposed);
            assert!(legacy_rep.converged);

            let sol = pool.scope(|a| {
                let cx = Cx::new(&gate, a, key(), Budget::INFINITE, ExecMode::Deterministic);
                solve_fallible_gmres(
                    &InfallibleLinearOp(&mat),
                    &rhs,
                    3,
                    1.0e-12,
                    5,
                    transposed,
                    &cx,
                )
                .expect("fallible gmres converges")
            });
            assert!(sol.report.converged);
            for (a, b) in sol.x.iter().zip(&legacy.x) {
                assert!(
                    (a - b).abs() < 1.0e-13,
                    "transposed={transposed}: fallible={a} legacy={b}"
                );
            }
        }
    }

    #[test]
    fn mid_gmres_operator_refusal_propagates_verbatim_and_cx_cancels() {
        #[derive(Debug, PartialEq, Eq)]
        struct DomainRefusal(&'static str);

        struct FailingOp {
            fail_on: usize,
            calls: Cell<usize>,
        }

        impl FallibleLinearOp for FailingOp {
            type Error = DomainRefusal;
            fn n(&self) -> usize {
                3
            }
            fn apply(&self, x: &[f64], y: &mut [f64], _cx: &Cx<'_>) -> Result<(), Self::Error> {
                let c = self.calls.get();
                self.calls.set(c + 1);
                if c == self.fail_on {
                    return Err(DomainRefusal("negative stiffness"));
                }
                y[0] = 3.0 * x[0] + x[1];
                y[1] = -x[0] + 4.0 * x[1] + 0.5 * x[2];
                y[2] = 0.2 * x[1] + 5.0 * x[2];
                Ok(())
            }
            fn apply_transpose(
                &self,
                x: &[f64],
                y: &mut [f64],
                _cx: &Cx<'_>,
            ) -> Result<(), Self::Error> {
                let c = self.calls.get();
                self.calls.set(c + 1);
                if c == self.fail_on {
                    return Err(DomainRefusal("transpose unavailable"));
                }
                y[0] = 3.0 * x[0] - x[1];
                y[1] = x[0] + 4.0 * x[1] + 0.2 * x[2];
                y[2] = 0.5 * x[1] + 5.0 * x[2];
                Ok(())
            }
        }

        let pool = ArenaPool::new(ArenaConfig::default());
        let gate = CancelGate::new_clock_free();
        let op = FailingOp {
            fail_on: 2,
            calls: Cell::new(0),
        };
        let err = pool.scope(|a| {
            let cx = Cx::new(&gate, a, key(), Budget::INFINITE, ExecMode::Deterministic);
            solve_fallible_gmres(&op, &[1.0, 2.0, 3.0], 3, 1.0e-12, 5, false, &cx)
                .expect_err("must refuse mid-GMRES")
        });
        assert!(matches!(
            err,
            FallibleGmresError::Operator(DomainRefusal("negative stiffness"))
        ));

        let op_t = FailingOp {
            fail_on: 2,
            calls: Cell::new(0),
        };
        let err_t = pool.scope(|a| {
            let cx = Cx::new(&gate, a, key(), Budget::INFINITE, ExecMode::Deterministic);
            solve_fallible_gmres(&op_t, &[1.0, 2.0, 3.0], 3, 1.0e-12, 5, true, &cx)
                .expect_err("must refuse mid-GMRES transpose")
        });
        assert!(matches!(
            err_t,
            FallibleGmresError::Operator(DomainRefusal("transpose unavailable"))
        ));

        // Mid-solve Cx cancellation must surface FallibleGmresError::Cancelled.
        struct CancellingOp<'g> {
            gate: &'g CancelGate,
            cancel_on: usize,
            calls: Cell<usize>,
        }
        impl FallibleLinearOp for CancellingOp<'_> {
            type Error = Infallible;
            fn n(&self) -> usize {
                3
            }
            fn apply(&self, x: &[f64], y: &mut [f64], _cx: &Cx<'_>) -> Result<(), Self::Error> {
                let c = self.calls.get();
                self.calls.set(c + 1);
                if c == self.cancel_on {
                    self.gate.request();
                }
                y.copy_from_slice(x);
                Ok(())
            }
            fn apply_transpose(
                &self,
                x: &[f64],
                y: &mut [f64],
                cx: &Cx<'_>,
            ) -> Result<(), Self::Error> {
                // Identity operator is symmetric.
                self.apply(x, y, cx)
            }
        }
        let gate_c = CancelGate::new_clock_free();
        let op_c = CancellingOp {
            gate: &gate_c,
            cancel_on: 1,
            calls: Cell::new(0),
        };
        let err_c = pool.scope(|a| {
            let cx = Cx::new(&gate_c, a, key(), Budget::INFINITE, ExecMode::Deterministic);
            solve_fallible_gmres(&op_c, &[1.0, 2.0, 3.0], 3, 1.0e-12, 5, false, &cx)
                .expect_err("must cancel mid-GMRES")
        });
        assert!(matches!(err_c, FallibleGmresError::Cancelled));
    }

    #[test]
    fn rhs_norm_overflow_is_refused_without_nan() {
        let pool = ArenaPool::new(ArenaConfig::default());
        let gate = CancelGate::new_clock_free();
        let op = InfallibleLinearOp(Nonsymmetric3x3([
            [4.0, 1.5, -0.5],
            [-0.8, 3.2, 0.7],
            [0.4, -1.1, 5.0],
        ]));
        let huge = [1.5e308, 1.5e308, 1.5e308];
        let err = pool.scope(|a| {
            let cx = Cx::new(&gate, a, key(), Budget::INFINITE, ExecMode::Deterministic);
            solve_fallible_gmres(&op, &huge, 3, 1.0e-12, 2, false, &cx)
                .expect_err("finite rhs with overflowing 2-norm must refuse")
        });
        assert!(matches!(err, FallibleGmresError::NonFiniteRhs { index: 0, .. }));
    }
}
