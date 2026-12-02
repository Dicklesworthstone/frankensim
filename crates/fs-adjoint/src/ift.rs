//! Matrix-free IFT adjoints: for R(u; p) = 0 solved to tolerance,
//! dJ/dp = ∂J/∂p − (∂R/∂p)ᵀ·λ with (∂R/∂u)ᵀ·λ = ∂J/∂u — ONE
//! transposed solve through fs-solver, never a differentiated Krylov
//! iteration (fs-ad's IFT contract, upgraded from its dense v1 to the
//! matrix-free stack). Includes the density-parameterized Poisson
//! problem (the SIMP volumetric chain rule) as the canonical
//! parameterized-operator fixture: K(ρ) = Σ_t ρ_t·K_t with exact
//! per-cell derivative contributions.

/// Checked mesh-based scalar goals with bounded primal and adjoint solves.
pub mod goal;

use core::fmt;

use fs_exec::Cx;
use fs_feec::ElementGeometry;
use fs_rep_mesh::TetComplex;
use fs_solver::{FallibleGmresError, FallibleLinearOp, GmresState, LinearOp, solve_fallible_gmres};

/// Evidence attached to a matrix-free IFT gradient.
#[derive(Debug, Clone)]
pub struct AdjointReport {
    /// Adjoint-solve iterations.
    pub iters: usize,
    /// Adjoint relative residual achieved.
    pub adjoint_residual: f64,
    /// Whether the adjoint solve converged.
    pub converged: bool,
}

/// dJ/dp at a solution of R(u; p) = 0, matrix-free.
///
/// - `jacobian`: ∂R/∂u at (u*, p) as an adjoint-equipped operator;
/// - `djdu`: ∂J/∂u (the adjoint right-hand side);
/// - `djdp`: ∂J/∂p (the explicit part; empty slice for none);
/// - `drdp_t`: λ ↦ (∂R/∂p)ᵀ·λ (the parameter-space pullback).
///
/// Returns (gradient, report). The adjoint system is solved with
/// transposed GMRES sharing the operator's infrastructure.
///
/// Every returned component is the TOTAL derivative or the call fails:
/// the explicit part and the pullback must have the same length. They
/// used to be combined with `zip`, which truncates to the shorter, so a
/// masked or sliced parameter-space pullback returned a vector of the
/// expected length whose tail silently carried only ∂J/∂p with the
/// adjoint term missing — and `AdjointReport::converged` still said
/// true.
///
/// # Panics
/// If `djdu` does not have the Jacobian's dimension, or the pullback
/// length differs from a non-empty `djdp` (the crate's error model:
/// impossible internal dimension failures are assertions).
pub fn ift_gradient_matfree<A: LinearOp>(
    jacobian: &A,
    djdu: &[f64],
    djdp: &[f64],
    drdp_t: &dyn Fn(&[f64]) -> Vec<f64>,
    tol: f64,
    max_cycles: usize,
) -> (Vec<f64>, AdjointReport) {
    assert_eq!(
        djdu.len(),
        jacobian.n(),
        "adjoint right-hand side length must match the Jacobian dimension"
    );
    let mut st = GmresState::new(djdu, 30);
    let rep = st.run(jacobian, djdu, tol, max_cycles, true);
    let pullback = drdp_t(&st.x);
    let mut g = if djdp.is_empty() {
        vec![0.0f64; pullback.len()]
    } else {
        assert_eq!(
            djdp.len(),
            pullback.len(),
            "parameter-space pullback length must match ∂J/∂p: a shorter pullback would leave \
             the tail of the gradient uncorrected, a longer one would drop its own tail"
        );
        djdp.to_vec()
    };
    for (gi, pi) in g.iter_mut().zip(&pullback) {
        *gi -= pi;
    }
    (
        g,
        AdjointReport {
            iters: rep.iters,
            adjoint_residual: rep.rel_residual,
            converged: rep.converged,
        },
    )
}

/// Failure returned by [`ift_gradient_matfree_fallible`].
#[derive(Debug)]
pub enum FallibleAdjointError<E> {
    /// Adjoint linear solve refused, cancelled, or hit operator/domain error.
    Gmres(FallibleGmresError<E>),
    /// Right-hand side or pullback length did not match the problem dimension.
    DimensionMismatch {
        /// Which vector mismatched (`"djdu"` or `"pullback"`).
        what: &'static str,
        /// Expected length.
        expected: usize,
        /// Supplied length.
        actual: usize,
    },
}

impl<E: fmt::Display> fmt::Display for FallibleAdjointError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gmres(err) => write!(f, "fallible IFT adjoint solve failed: {err}"),
            Self::DimensionMismatch {
                what,
                expected,
                actual,
            } => write!(
                f,
                "fallible IFT adjoint {what} length mismatch: expected {expected}, got {actual}"
            ),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for FallibleAdjointError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Gmres(err) => Some(err),
            Self::DimensionMismatch { .. } => None,
        }
    }
}

/// Result of [`ift_gradient_matfree_fallible`], returning the total gradient,
/// solved adjoint multiplier `lambda`, and adjoint GMRES evidence.
#[derive(Debug, Clone)]
pub struct FallibleAdjointSolution {
    /// Total parameter gradient `dJ/dp = djdp - (dR/dp)^T lambda`.
    pub gradient: Vec<f64>,
    /// Solved adjoint multiplier `(dR/du)^T lambda = djdu`.
    pub lambda: Vec<f64>,
    /// Transposed GMRES convergence evidence.
    pub report: AdjointReport,
}

/// Fallible matrix-free IFT adjoint carrying `Result` and cooperative [`Cx`]
/// cancellation end-to-end without `RefCell` latches or `NaN` refusal encoding.
///
/// # Errors
/// Propagates [`FallibleGmresError::Operator`] verbatim for owner refusals,
/// [`FallibleGmresError::Cancelled`] on cooperative cancellation, or
/// [`FallibleAdjointError::DimensionMismatch`] on mismatched slice lengths.
pub fn ift_gradient_matfree_fallible<A: FallibleLinearOp>(
    jacobian: &A,
    djdu: &[f64],
    djdp: &[f64],
    drdp_t: &dyn Fn(&[f64]) -> Vec<f64>,
    tol: f64,
    max_cycles: usize,
    cx: &Cx<'_>,
) -> Result<FallibleAdjointSolution, FallibleAdjointError<A::Error>> {
    let n = jacobian.n();
    if djdu.len() != n {
        return Err(FallibleAdjointError::DimensionMismatch {
            what: "djdu",
            expected: n,
            actual: djdu.len(),
        });
    }
    let restart = n.clamp(1, 30);
    let sol = solve_fallible_gmres(jacobian, djdu, restart, tol, max_cycles, true, cx)
        .map_err(FallibleAdjointError::Gmres)?;
    let pullback = drdp_t(&sol.x);
    let mut gradient = if djdp.is_empty() {
        vec![0.0_f64; pullback.len()]
    } else {
        if djdp.len() != pullback.len() {
            return Err(FallibleAdjointError::DimensionMismatch {
                what: "pullback",
                expected: djdp.len(),
                actual: pullback.len(),
            });
        }
        djdp.to_vec()
    };
    for (gi, pi) in gradient.iter_mut().zip(&pullback) {
        *gi -= pi;
    }
    Ok(FallibleAdjointSolution {
        gradient,
        lambda: sol.x,
        report: AdjointReport {
            iters: sol.report.iters,
            adjoint_residual: sol.report.rel_residual,
            converged: sol.report.converged,
        },
    })
}

/// Density-parameterized Poisson on a tet complex (the SIMP chain-rule
/// fixture, and a real operator family): K(ρ)·u = b with
/// K(ρ) = Σ_t ρ_t·|V_t|·G_t (G_t the P1 gradient Gram — the exact
/// per-cell stiffness), homogeneous Dirichlet on the unit-cube
/// boundary. Every derivative below is EXACT (the assembly is linear
/// in ρ).
pub struct DensityPoisson<'c> {
    complex: &'c TetComplex,
    geo: ElementGeometry,
    interior: Vec<usize>,
    slot: Vec<usize>,
    /// Current densities (one per tet, > 0).
    pub rho: Vec<f64>,
}

impl<'c> DensityPoisson<'c> {
    /// Build for a complex with unit-cube positions.
    #[must_use]
    pub fn new(complex: &'c TetComplex, positions: &[[f64; 3]], rho: Vec<f64>) -> Self {
        assert_eq!(rho.len(), complex.tets.len(), "one density per tet");
        let geo = fs_feec::element_geometry(complex, positions);
        let interior: Vec<usize> = (0..positions.len())
            .filter(|&v| !fs_feec::on_unit_cube_boundary(positions[v]))
            .collect();
        let mut slot = vec![usize::MAX; positions.len()];
        for (i, &v) in interior.iter().enumerate() {
            slot[v] = i;
        }
        DensityPoisson {
            complex,
            geo,
            interior,
            slot,
            rho,
        }
    }

    /// Interior dof count.
    #[must_use]
    pub fn n(&self) -> usize {
        self.interior.len()
    }

    /// y = K(ρ)·x on interior dofs (matrix-free per-cell apply).
    fn apply_k(&self, rho: &[f64], x: &[f64], y: &mut [f64]) {
        y.fill(0.0);
        for (t, tet) in self.complex.tets.iter().enumerate() {
            let w = rho[t] * self.geo.vol_signed[t].abs();
            let gram = &self.geo.gram[t];
            for (a, &va) in tet.iter().enumerate() {
                let ia = self.slot[va as usize];
                if ia == usize::MAX {
                    continue;
                }
                let mut acc = 0.0f64;
                for (bb, &vb) in tet.iter().enumerate() {
                    let ib = self.slot[vb as usize];
                    if ib != usize::MAX {
                        acc = gram[a][bb].mul_add(x[ib], acc);
                    }
                }
                y[ia] = (w * acc).mul_add(1.0, y[ia]);
            }
        }
    }

    /// Apply K(density)·x for an ARBITRARY (possibly signed) density
    /// vector — the operator family is linear in ρ, so this is the
    /// directional operator K(v) the second-order adjoints need.
    #[must_use]
    pub fn apply_density(&self, density: &[f64], x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0f64; self.n()];
        self.apply_k(density, x, &mut y);
        y
    }

    /// Per-cell chain rule: out[t] = λᵀ·K_t·u (the exact
    /// ∂(K(ρ)u)/∂ρ_t pullback — the SIMP volumetric derivative).
    #[must_use]
    pub fn density_pullback(&self, lambda: &[f64], u: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0f64; self.complex.tets.len()];
        for (t, tet) in self.complex.tets.iter().enumerate() {
            let w = self.geo.vol_signed[t].abs();
            let gram = &self.geo.gram[t];
            let mut acc = 0.0f64;
            for (a, &va) in tet.iter().enumerate() {
                let ia = self.slot[va as usize];
                if ia == usize::MAX {
                    continue;
                }
                for (bb, &vb) in tet.iter().enumerate() {
                    let ib = self.slot[vb as usize];
                    if ib != usize::MAX {
                        acc += lambda[ia] * gram[a][bb] * u[ib];
                    }
                }
            }
            out[t] = w * acc;
        }
        out
    }
}

/// The K(ρ) operator view (symmetric — its transpose is itself).
pub struct DensityOp<'a, 'c> {
    problem: &'a DensityPoisson<'c>,
}

impl<'a, 'c> DensityOp<'a, 'c> {
    /// Borrow the operator at the problem's current densities.
    #[must_use]
    pub fn new(problem: &'a DensityPoisson<'c>) -> Self {
        DensityOp { problem }
    }
}

impl LinearOp for DensityOp<'_, '_> {
    fn n(&self) -> usize {
        self.problem.n()
    }

    fn apply(&self, x: &[f64], y: &mut [f64]) {
        self.problem.apply_k(&self.problem.rho, x, y);
    }

    // K(ρ) is symmetric (see the type's doc).
    fn apply_transpose(&self, x: &[f64], y: &mut [f64]) {
        self.apply(x, y);
    }
}

#[cfg(test)]
mod tests {
    use core::cell::Cell;

    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
    use fs_solver::{FallibleGmresError, FallibleLinearOp, InfallibleLinearOp, LinearOp};

    use super::*;

    struct SmallNonsym;

    impl LinearOp for SmallNonsym {
        fn n(&self) -> usize {
            2
        }
        fn apply(&self, x: &[f64], y: &mut [f64]) {
            y[0] = 3.0 * x[0] + 1.0 * x[1];
            y[1] = -2.0 * x[0] + 4.0 * x[1];
        }
        fn apply_transpose(&self, x: &[f64], y: &mut [f64]) {
            y[0] = 3.0 * x[0] - 2.0 * x[1];
            y[1] = 1.0 * x[0] + 4.0 * x[1];
        }
    }

    #[test]
    fn fallible_ift_matches_legacy_and_propagates_refusal_and_cancellation() {
        let pool = ArenaPool::new(ArenaConfig::default());
        let gate = CancelGate::new_clock_free();
        let key = StreamKey {
            seed: 104,
            kernel_id: 204,
            tile: 0,
            iteration: 0,
        };
        let djdu = [1.5, -0.5];
        let djdp = [0.25, -1.0];
        let drdp_t = |lam: &[f64]| vec![2.0 * lam[0], -3.0 * lam[1]];

        let (legacy_g, legacy_rep) =
            ift_gradient_matfree(&SmallNonsym, &djdu, &djdp, &drdp_t, 1.0e-12, 4);
        assert!(legacy_rep.converged);

        let sol = pool.scope(|a| {
            let cx = Cx::new(&gate, a, key, Budget::INFINITE, ExecMode::Deterministic);
            ift_gradient_matfree_fallible(
                &InfallibleLinearOp(SmallNonsym),
                &djdu,
                &djdp,
                &drdp_t,
                1.0e-12,
                4,
                &cx,
            )
            .expect("fallible IFT converges")
        });
        assert!(sol.report.converged);
        assert_eq!(sol.lambda.len(), 2);
        for (a, b) in sol.gradient.iter().zip(&legacy_g) {
            assert!((a - b).abs() < 1.0e-12);
        }

        // Mid-transpose owner refusal propagates verbatim (never NaN).
        #[derive(Debug, PartialEq, Eq)]
        struct AdjointOwnerRefusal(u32);
        struct FailingTranspose(Cell<usize>);
        impl FallibleLinearOp for FailingTranspose {
            type Error = AdjointOwnerRefusal;
            fn n(&self) -> usize {
                2
            }
            fn apply(&self, x: &[f64], y: &mut [f64], _cx: &Cx<'_>) -> Result<(), Self::Error> {
                SmallNonsym.apply(x, y);
                Ok(())
            }
            fn apply_transpose(
                &self,
                x: &[f64],
                y: &mut [f64],
                _cx: &Cx<'_>,
            ) -> Result<(), Self::Error> {
                let c = self.0.get();
                self.0.set(c + 1);
                if c == 1 {
                    return Err(AdjointOwnerRefusal(17));
                }
                SmallNonsym.apply_transpose(x, y);
                Ok(())
            }
        }
        let err = pool.scope(|a| {
            let cx = Cx::new(&gate, a, key, Budget::INFINITE, ExecMode::Deterministic);
            ift_gradient_matfree_fallible(
                &FailingTranspose(Cell::new(0)),
                &djdu,
                &djdp,
                &drdp_t,
                1.0e-12,
                4,
                &cx,
            )
            .expect_err("must propagate owner refusal")
        });
        assert!(matches!(
            err,
            FallibleAdjointError::Gmres(FallibleGmresError::Operator(AdjointOwnerRefusal(17)))
        ));

        gate.request();
        let err_c = pool.scope(|a| {
            let cx = Cx::new(&gate, a, key, Budget::INFINITE, ExecMode::Deterministic);
            ift_gradient_matfree_fallible(
                &InfallibleLinearOp(SmallNonsym),
                &djdu,
                &djdp,
                &drdp_t,
                1.0e-12,
                4,
                &cx,
            )
            .expect_err("cancelled Cx must abort")
        });
        assert!(matches!(
            err_c,
            FallibleAdjointError::Gmres(FallibleGmresError::Cancelled)
        ));
    }
}
