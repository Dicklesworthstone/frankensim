//! Right-preconditioned BiCGStab (van der Vorst 1992) with fs-sparse ILU(0).
//!
//! The recurrence residual only proposes convergence; acceptance requires the
//! recomputed true residual `||b - A x|| / ||b||` to meet the tolerance, or
//! its rounding floor once progress has ended (below). A recurrence/true
//! mismatch restarts the method from the true residual, and the shared
//! iteration budget bounds the total work. All reductions are sequential in
//! index order, so the iterate is deterministic.
//!
//! A tolerance can lie below what the arithmetic resolves. Evaluating
//! `b - A x` in floating point is uncertain by about `eps * (|b| + |A| |x|)`
//! in each row; the 2-norm of that bound, relative to `||b||`, is the rounding
//! floor. A true residual that misses the tolerance but lies within that floor
//! is accepted instead of refused once the solve has stalled there or its
//! budget has ended, and the outcome reports the attained relative residual,
//! which exceeds the tolerance.
//!
//! Stalled means that [`FLOOR_STALL_ITERATIONS`] iterations have not halved the
//! true residual. Touching the floor is not enough: solves that touch it often
//! meet their tolerance some iterations later.

use fs_exec::CancelGate;
use fs_sparse::Csr;
use fs_sparse::precond::{Ilu0, Precond, ilu0};

use super::{ChtError, poll};

/// Iterations without halving the true residual after which a solve inside its
/// rounding floor stops. The solves measured to meet their tolerance from
/// inside the floor did so within 164 iterations, with one exception whose
/// iterate then moved by 9e-16 of its size (`CONTRACT.md`).
const FLOOR_STALL_ITERATIONS: usize = 200;

/// Outcome of one accepted solve. `relative_residual` is the recomputed true
/// value; it exceeds the tolerance only for a solve accepted at its rounding
/// floor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct KrylovOutcome {
    pub iterations: usize,
    pub relative_residual: f64,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0f64;
    for (x, y) in a.iter().zip(b) {
        s = x.mul_add(*y, s);
    }
    s
}

fn norm(a: &[f64]) -> f64 {
    fs_math::det::sqrt(dot(a, a))
}

fn residual(a: &Csr, b: &[f64], x: &[f64], r: &mut [f64]) {
    a.spmv(x, r);
    for (ri, bi) in r.iter_mut().zip(b) {
        *ri = bi - *ri;
    }
}

/// Residual and right-hand-side L2 norms using the same SpMV and reduction as
/// the solve, for callers with explicit absolute and relative accuracy budgets.
pub(crate) fn residual_norms(a: &Csr, b: &[f64], x: &[f64]) -> (f64, f64) {
    let mut r = vec![0.0; b.len()];
    residual(a, b, x, &mut r);
    (norm(&r), norm(b))
}

/// Relative size of the rounding uncertainty in evaluating `b - A x` at this
/// `x`: `eps * || |b| + |A| |x| ||_2 / ||b||_2` with `eps = f64::EPSILON`,
/// accumulated row by row in index order. Zero (so never an allowance) if
/// that magnitude overflows.
fn residual_floor(a: &Csr, b: &[f64], x: &[f64], b_norm: f64) -> f64 {
    let mut sum = 0.0f64;
    for (i, bi) in b.iter().enumerate() {
        let (columns, values) = a.row(i);
        let magnitude = columns
            .iter()
            .zip(values)
            .fold(bi.abs(), |s, (&c, v)| v.abs().mul_add(x[c].abs(), s));
        let scaled = magnitude / b_norm;
        sum = scaled.mul_add(scaled, sum);
    }
    let floor = f64::EPSILON * fs_math::det::sqrt(sum);
    if floor.is_finite() { floor } else { 0.0 }
}

/// A finite recomputed true relative residual within the rounding floor at
/// this `x`.
fn within_floor(a: &Csr, b: &[f64], x: &[f64], rel: f64, b_norm: f64) -> bool {
    rel.is_finite() && rel <= residual_floor(a, b, x, b_norm)
}

/// Solve `A x = b` from the supplied initial `x`.
#[allow(clippy::too_many_lines)] // one textbook iteration with explicit restarts
pub(crate) fn bicgstab_ilu0(
    system: &'static str,
    a: &Csr,
    b: &[f64],
    x: &mut [f64],
    tolerance: f64,
    max_iterations: usize,
    gate: &CancelGate,
) -> Result<KrylovOutcome, ChtError> {
    bicgstab_ilu0_prepared(system, a, b, x, tolerance, max_iterations, gate, || {
        ilu0(a).map_err(|e| ChtError::PreconditionerBreakdown { system, row: e.row })
    })
}

/// Reusable BiCGStab working vectors so repeated solves on a cached matrix and
/// ILU(0) factor perform zero heap allocations.
#[derive(Debug, Clone, Default)]
pub(crate) struct BiCgStabScratch {
    r: Vec<f64>,
    r_tilde: Vec<f64>,
    p: Vec<f64>,
    v: Vec<f64>,
    p_hat: Vec<f64>,
    s_hat: Vec<f64>,
    t: Vec<f64>,
}

impl BiCgStabScratch {
    pub(crate) fn with_len(n: usize) -> Self {
        Self {
            r: vec![0.0; n],
            r_tilde: vec![0.0; n],
            p: vec![0.0; n],
            v: vec![0.0; n],
            p_hat: vec![0.0; n],
            s_hat: vec![0.0; n],
            t: vec![0.0; n],
        }
    }

    fn ensure_len(&mut self, n: usize) {
        for v in [
            &mut self.r,
            &mut self.r_tilde,
            &mut self.p,
            &mut self.v,
            &mut self.p_hat,
            &mut self.s_hat,
            &mut self.t,
        ] {
            if v.len() != n {
                v.resize(n, 0.0);
            }
        }
    }
}

/// Bit-identical BiCGStab iteration reusing a caller-owned `BiCgStabScratch`
/// and precomputed `Ilu0` factor (zero allocations per solve).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn bicgstab_ilu0_with_factor_into(
    system: &'static str,
    a: &Csr,
    b: &[f64],
    x: &mut [f64],
    tolerance: f64,
    max_iterations: usize,
    gate: &CancelGate,
    m: &Ilu0,
    scratch: &mut BiCgStabScratch,
) -> Result<KrylovOutcome, ChtError> {
    let n = b.len();
    debug_assert_eq!(a.nrows(), n);
    let b_norm = norm(b);
    if b_norm == 0.0 {
        x.fill(0.0);
        return Ok(KrylovOutcome {
            iterations: 0,
            relative_residual: 0.0,
        });
    }
    scratch.ensure_len(n);
    let BiCgStabScratch {
        r,
        r_tilde,
        p,
        v,
        p_hat,
        s_hat,
        t,
    } = scratch;
    residual(a, b, x, r);
    let mut rel = norm(r) / b_norm;
    let mut iterations = 0usize;
    // The last recomputed residual that halved the one before it, and when.
    let (mut halved, mut halved_at) = (f64::INFINITY, 0usize);
    'restart: while rel > tolerance && iterations < max_iterations {
        if rel <= 0.5 * halved {
            (halved, halved_at) = (rel, iterations);
        } else if iterations - halved_at >= FLOOR_STALL_ITERATIONS
            && within_floor(a, b, x, rel, b_norm)
        {
            break;
        }
        r_tilde.copy_from_slice(r);
        let (mut rho, mut alpha, mut omega) = (1.0f64, 1.0f64, 1.0f64);
        p.fill(0.0);
        v.fill(0.0);
        while iterations < max_iterations {
            poll(gate)?;
            iterations += 1;
            let rho_next = dot(r_tilde, r);
            if rho_next == 0.0 || !rho_next.is_finite() {
                residual(a, b, x, r);
                rel = norm(r) / b_norm;
                continue 'restart;
            }
            let beta = (rho_next / rho) * (alpha / omega);
            rho = rho_next;
            for i in 0..n {
                p[i] = beta.mul_add(omega.mul_add(-v[i], p[i]), r[i]);
            }
            m.apply(p, p_hat);
            a.spmv(p_hat, v);
            let denom = dot(r_tilde, v);
            if denom == 0.0 || !denom.is_finite() {
                residual(a, b, x, r);
                rel = norm(r) / b_norm;
                continue 'restart;
            }
            alpha = rho / denom;
            for i in 0..n {
                r[i] = (-alpha).mul_add(v[i], r[i]);
            }
            if norm(r) / b_norm <= tolerance {
                for i in 0..n {
                    x[i] = alpha.mul_add(p_hat[i], x[i]);
                }
                residual(a, b, x, r);
                rel = norm(r) / b_norm;
                continue 'restart;
            }
            m.apply(r, s_hat);
            a.spmv(s_hat, t);
            let tt = dot(t, t);
            if tt == 0.0 || !tt.is_finite() {
                for i in 0..n {
                    x[i] = alpha.mul_add(p_hat[i], x[i]);
                }
                residual(a, b, x, r);
                rel = norm(r) / b_norm;
                continue 'restart;
            }
            omega = dot(t, r) / tt;
            for i in 0..n {
                x[i] = omega.mul_add(s_hat[i], alpha.mul_add(p_hat[i], x[i]));
                r[i] = (-omega).mul_add(t[i], r[i]);
            }
            let estimate = norm(r) / b_norm;
            if !estimate.is_finite() {
                return Err(ChtError::SolverNotConverged {
                    system,
                    iterations,
                    relative_residual: estimate,
                    tolerance,
                });
            }
            if estimate <= tolerance || omega == 0.0 {
                residual(a, b, x, r);
                rel = norm(r) / b_norm;
                continue 'restart;
            }
        }
        residual(a, b, x, r);
        rel = norm(r) / b_norm;
    }
    if rel <= tolerance || within_floor(a, b, x, rel, b_norm) {
        Ok(KrylovOutcome {
            iterations,
            relative_residual: rel,
        })
    } else {
        Err(ChtError::SolverNotConverged {
            system,
            iterations,
            relative_residual: rel,
            tolerance,
        })
    }
}

/// The same native iteration with an owned or borrowed original ILU(0) factor.
/// The constructor is called only after the original zero-RHS early return.
/// A borrowed factor must belong to this exact, unchanged matrix.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn bicgstab_ilu0_prepared<P: std::borrow::Borrow<Ilu0>>(
    system: &'static str,
    a: &Csr,
    b: &[f64],
    x: &mut [f64],
    tolerance: f64,
    max_iterations: usize,
    gate: &CancelGate,
    factor: impl FnOnce() -> Result<P, ChtError>,
) -> Result<KrylovOutcome, ChtError> {
    let n = b.len();
    debug_assert_eq!(a.nrows(), n);
    let b_norm = norm(b);
    if b_norm == 0.0 {
        x.fill(0.0);
        return Ok(KrylovOutcome {
            iterations: 0,
            relative_residual: 0.0,
        });
    }
    let factor = factor()?;
    let mut scratch = BiCgStabScratch::with_len(n);
    bicgstab_ilu0_with_factor_into(
        system,
        a,
        b,
        x,
        tolerance,
        max_iterations,
        gate,
        factor.borrow(),
        &mut scratch,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_sparse::Coo;

    /// Five-point diffusion with an upwind drift on an `m x m` grid (a
    /// nonsymmetric M-matrix that ILU(0) does not factor exactly) and a
    /// smooth load.
    fn drift_grid(m: usize) -> (Csr, Vec<f64>) {
        let n = m * m;
        let mut coo = Coo::new(n, n);
        for j in 0..m {
            for i in 0..m {
                let row = j * m + i;
                coo.push(row, row, 4.5);
                if i > 0 {
                    coo.push(row, row - 1, -1.5);
                }
                if i + 1 < m {
                    coo.push(row, row + 1, -1.0);
                }
                if j > 0 {
                    coo.push(row, row - m, -1.0);
                }
                if j + 1 < m {
                    coo.push(row, row + m, -1.0);
                }
            }
        }
        let b = (0..n).map(|k| 0.01f64.mul_add(k as f64, 1.0)).collect();
        (coo.assemble(), b)
    }

    #[test]
    fn a_spent_budget_at_the_rounding_floor_accepts_the_attained_residual() {
        let (a, b) = drift_grid(8);
        let gate = CancelGate::new_clock_free();
        let mut ordinary = vec![0.0; b.len()];
        let met = bicgstab_ilu0("test", &a, &b, &mut ordinary, 1e-10, 200, &gate).unwrap();
        assert!(met.relative_residual <= 1e-10, "{met:?}");
        assert!(met.iterations < 200, "{met:?}");
        // No f64 residual here resolves 1e-30, so the solve spends its budget;
        // with its residual above 1e-30, this Ok can only come from the floor.
        let mut x = vec![0.0; b.len()];
        let floor_met = bicgstab_ilu0("test", &a, &b, &mut x, 1e-30, 200, &gate).unwrap();
        let floor = residual_floor(&a, &b, &x, norm(&b));
        assert_eq!(floor_met.iterations, 200, "{floor_met:?}");
        assert!(floor_met.relative_residual > 1e-30, "{floor_met:?}");
        assert!(
            floor_met.relative_residual <= floor,
            "{floor_met:?} floor {floor:e}"
        );
        assert!(floor < 1e-12, "floor {floor:e}");
        let scale = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let error = x
            .iter()
            .zip(&ordinary)
            .fold(0.0f64, |m, (t, o)| m.max((t - o).abs()));
        assert!(error <= 1e-8 * scale, "{error:e} of {scale:e}");
    }

    #[test]
    fn a_solve_stalled_at_the_rounding_floor_does_not_spend_its_budget() {
        let (a, b) = drift_grid(24);
        let gate = CancelGate::new_clock_free();
        let mut ordinary = vec![0.0; b.len()];
        let met = bicgstab_ilu0("test", &a, &b, &mut ordinary, 1e-10, 50_000, &gate).unwrap();
        let mut x = vec![0.0; b.len()];
        let stalled = bicgstab_ilu0("test", &a, &b, &mut x, 1e-30, 50_000, &gate).unwrap();
        assert!(
            stalled.iterations < met.iterations + 2 * FLOOR_STALL_ITERATIONS,
            "{stalled:?} after {met:?}"
        );
        assert!(
            stalled.relative_residual > 1e-30
                && stalled.relative_residual <= residual_floor(&a, &b, &x, norm(&b)),
            "{stalled:?}"
        );
        // Above the floor the budget still decides, and the solve is refused.
        let mut x = vec![0.0; b.len()];
        let refused = bicgstab_ilu0("test", &a, &b, &mut x, 1e-30, 3, &gate);
        assert!(
            matches!(
                refused,
                Err(ChtError::SolverNotConverged { iterations: 3, .. })
            ),
            "{refused:?}"
        );
    }

    #[test]
    fn the_rounding_floor_accepts_neither_an_unconverged_nor_a_nonfinite_iterate() {
        let (a, b) = drift_grid(8);
        let gate = CancelGate::new_clock_free();
        let mut x = vec![0.0; b.len()];
        let refused = bicgstab_ilu0("test", &a, &b, &mut x, 1e-30, 1, &gate);
        assert!(
            matches!(
                refused,
                Err(ChtError::SolverNotConverged { iterations: 1, relative_residual, .. })
                    if relative_residual > 1e-6
            ),
            "{refused:?}"
        );
        let mut x = vec![f64::NAN; b.len()];
        let refused = bicgstab_ilu0("test", &a, &b, &mut x, 1e-30, 200, &gate);
        assert!(
            matches!(
                refused,
                Err(ChtError::SolverNotConverged { iterations: 0, relative_residual, .. })
                    if relative_residual.is_nan()
            ),
            "{refused:?}"
        );
    }
}
