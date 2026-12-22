//! Cooperatively interruptible solves of the canonical elasticity operator.
//!
//! Assembly, boundary conditions, Jacobi scaling and the true-Euclidean
//! correction and full material-strain gates are the existing CutFEM mathematics.
//! Only scheduling changes:
//! the caller can stop between bounded batches of CG iterations. An interruption
//! never returns a field masquerading as a converged solution. Assembly and one
//! matrix/vector operation are not preemptible; this is a work bound, not a
//! wall-clock latency guarantee.

use std::collections::BTreeMap;
use std::ops::ControlFlow;

use crate::elastic::{
    CutElasticityOperator, solve_cg_to_true_euclidean_gate_controlled,
};
use crate::{CutFemError, NodeKey};
use fs_solver::krylov::ResidualClaim;

/// Converged coefficients and nodal field from a controlled elasticity solve.
///
/// Construction is private: only an explicitly recomputed Euclidean residual
/// below the requested tolerance (or stalled / budget-exhausted inside the
/// `b - A x` floating-point rounding floor) and the original material's
/// elastic-strain domain admit this value. An attached eigenstrain also
/// enforces its separate total-strain budget. Interrupted or genuinely
/// unconverged solves cannot construct one.
#[derive(Debug, Clone)]
pub struct ControlledElasticitySolution {
    coefficients: Vec<f64>,
    nodal: BTreeMap<NodeKey, [f64; 2]>,
    compliance: f64,
    iters: usize,
    residual_claim: ResidualClaim,
}

impl ControlledElasticitySolution {
    /// Displacement coefficients in the canonical operator's terminal order.
    #[must_use]
    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients
    }

    /// Reconstructed nodal displacements, including hanging-node constraints.
    #[must_use]
    pub fn nodal(&self) -> &BTreeMap<NodeKey, [f64; 2]> {
        &self.nodal
    }

    /// The admitted operator's assembled-load functional, `b^T x`.
    #[must_use]
    pub const fn compliance(&self) -> f64 {
        self.compliance
    }

    /// Aggregate CG iterations across all residual-correction passes.
    #[must_use]
    pub const fn iters(&self) -> usize {
        self.iters
    }

    /// Explicitly recomputed Euclidean residual provenance, never a recurrence.
    #[must_use]
    pub const fn residual_claim(&self) -> ResidualClaim {
        self.residual_claim
    }
}

impl CutElasticityOperator {
    /// Solve the admitted operator with caller-controlled interruption.
    ///
    /// `poll_iters` is a strictly positive bound on additional CG iterations
    /// between calls to `control`. The callback receives the cumulative count
    /// across all correction passes. `Break(reason)` returns that exact reason
    /// without publishing a solution; `Continue(())` permits more work. Checks
    /// also bracket setup, explicit residual verification, and publication,
    /// and poll every cell during final material-strain admission.
    /// A callback must not mutate the operator or problem through side channels.
    ///
    /// An always-continuing callback follows the same arithmetic and correction
    /// order as the ordinary elasticity solve, independent of batch size. The
    /// global `max_iters` budget never resets at a batch or correction boundary.
    /// CG currently copies its diagnostic history at each batch boundary, so
    /// larger batches reduce that overhead at the cost of coarser interruption.
    ///
    /// # Errors
    /// Refuses invalid controls, numerical failure, exhaustion before the
    /// *true* Euclidean residual meets `tol` (or its `b - A x` rounding floor),
    /// or a physical tensor-strain domain exit, including relaxed thickness
    /// strain in plane stress and the cut-cell extension. Cancellation is
    /// `Ok(Break(_))`, distinct from a failed PDE solve. When accepted at the
    /// rounding floor, [`ControlledElasticitySolution::residual_claim`] reports
    /// the actual recomputed Euclidean residual reached. This method does not
    /// assemble a mesh or promise interruption inside assembly, a sparse apply,
    /// or a reduction.
    pub fn solve_controlled<B>(
        &self,
        tol: f64,
        max_iters: usize,
        poll_iters: usize,
        mut control: impl FnMut(usize) -> ControlFlow<B>,
    ) -> Result<ControlFlow<B, ControlledElasticitySolution>, CutFemError> {
        if !(tol.is_finite() && tol > 0.0) || max_iters == 0 || poll_iters == 0 {
            return Err(CutFemError::InvalidElasticityInput {
                what: "controlled solve requires a finite positive tolerance and positive total/poll iteration budgets".into(),
            });
        }
        let (coefficients, iters, residual_claim) = match solve_cg_to_true_euclidean_gate_controlled(
            self,
            tol,
            max_iters,
            poll_iters,
            &mut control,
        )? {
            ControlFlow::Continue(solved) => solved,
            ControlFlow::Break(reason) => return Ok(ControlFlow::Break(reason)),
        };
        if let ControlFlow::Break(reason) =
            self.admit_retained_strain_domain(&coefficients, || control(iters))?
        {
            return Ok(ControlFlow::Break(reason));
        }
        let compliance = self.algebraic_compliance(&coefficients)?;
        let nodal = self.nodal_values(&coefficients);
        if let ControlFlow::Break(reason) = control(iters) {
            return Ok(ControlFlow::Break(reason));
        }
        Ok(ControlFlow::Continue(ControlledElasticitySolution {
            coefficients,
            nodal,
            compliance,
            iters,
            residual_claim,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CutElasticity, CutStabilizationScaling, HalfPlane, Quadtree};
    use fs_material::IsotropicElastic;

    fn fixture(run: impl FnOnce(&CutElasticity<'_>)) {
        let grid = Quadtree::uniform(3);
        let sdf = HalfPlane { normal: [1.0, 0.0], offset: 2.0 };
        let material = IsotropicElastic::new(1.0, 0.3, 1.0).expect("material");
        let clamp = |x: f64, _: f64| x < 1e-9;
        run(&CutElasticity {
            grid: &grid,
            sdf: &sdf,
            material: &material,
            nitsche_beta: 20.0,
            ghost_gamma: 0.5,
            stabilization_scaling: CutStabilizationScaling::LongitudinalModulus,
            quad_depth: 2,
            clamp: Some(&clamp),
            boundary_traction: None,
            traction_free_interface: true,
            solver_tol: 1e-10,
            solver_max_iters: 2_000,
        });
    }

    #[test]
    fn batch_sizes_reproduce_the_canonical_solve_bits() {
        fixture(|solver| {
            // Keep this arithmetic/scheduling comparison within the physical
            // small-strain material domain instead of loading E=1 beyond it.
            let body = |_: f64, _: f64| [0.0, -0.001];
            let zero = |_: f64, _: f64| [0.0, 0.0];
            let reference = solver.solve(&body, &zero).expect("canonical solve");
            let operator = solver.assemble(&body, &zero).expect("canonical assembly");
            for batch in [1, 7, 64, usize::MAX] {
                let ControlFlow::Continue(solution) = operator.solve_controlled(
                    solver.solver_tol, solver.solver_max_iters, batch,
                    |_| ControlFlow::<()>::Continue(()),
                ).expect("controlled solve") else { panic!("unexpected interruption") };
                assert_eq!(
                    solution.coefficients().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    reference.coefficients().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
                assert_eq!(solution.nodal(), reference.nodal());
                assert_eq!(solution.compliance().to_bits(), reference.compliance().to_bits());
                assert_eq!(solution.iters(), reference.iters);
                assert_eq!(solution.residual_claim(), reference.residual_claim());
            }
        });
    }

    #[test]
    fn interruption_inside_cg_returns_the_reason_not_a_solution() {
        fixture(|solver| {
            let operator = solver.assemble(&|_, _| [0.0, -1.0], &|_, _| [0.0, 0.0])
                .expect("assembly");
            let outcome = operator.solve_controlled(1e-10, 2_000, 2, |iters| {
                if iters >= 4 { ControlFlow::Break(("wall-budget", iters)) }
                else { ControlFlow::Continue(()) }
            }).expect("interrupted, not a PDE failure");
            assert!(matches!(outcome, ControlFlow::Break(("wall-budget", 4))));
            assert!(matches!(
                operator.solve_controlled(1e-10, 2_000, 2, |_| ControlFlow::Break("cancelled")),
                Ok(ControlFlow::Break("cancelled"))
            ));
        });
    }

    #[test]
    fn total_iteration_budget_does_not_reset_at_poll_boundaries() {
        fixture(|solver| {
            let operator = solver.assemble(&|_, _| [0.0, -1.0], &|_, _| [0.0, 0.0])
                .expect("assembly");
            let result = operator.solve_controlled(1e-14, 3, 1, |_| ControlFlow::<()>::Continue(()));
            assert!(matches!(result, Err(CutFemError::SolveNotConverged { iters: 3, .. })));
        });
    }

    #[test]
    fn controls_are_admitted_before_polling_and_zero_load_needs_no_cg() {
        fixture(|solver| {
            let operator = solver.assemble(&|_, _| [0.0, 0.0], &|_, _| [0.0, 0.0])
                .expect("assembly");
            for (tol, total, batch) in [(f64::NAN, 2, 1), (0.0, 2, 1), (1e-10, 0, 1), (1e-10, 2, 0)] {
                let result = operator.solve_controlled(tol, total, batch, |_| -> ControlFlow<()> {
                    panic!("invalid controls must not start work")
                });
                assert!(matches!(result, Err(CutFemError::InvalidElasticityInput { .. })));
            }
            let ControlFlow::Continue(solution) = operator.solve_controlled(
                1e-10, 2, 1, |_| ControlFlow::<()>::Continue(()),
            ).expect("zero-load solve") else { panic!("unexpected interruption") };
            assert_eq!(solution.iters(), 0);
            assert_eq!(solution.compliance(), 0.0);
            assert_eq!(solution.residual_claim().euclidean(), Some(0.0));
        });
    }

    #[test]
    fn stalled_rounding_floor_accepts_attained_residual_without_spending_budget() {
        use crate::elastic::{FLOOR_STALL_ITERATIONS, residual_floor};
        use crate::fem::recomputed_euclidean_residual_claim;

        fixture(|base| {
            let body = |_: f64, _: f64| [0.0, -0.001];
            let zero = |_: f64, _: f64| [0.0, 0.0];
            let ordinary = base.solve(&body, &zero).expect("ordinary solve");
            assert!(ordinary.rel_residual < base.solver_tol);

            let tight = CutElasticity {
                solver_tol: 1e-30,
                solver_max_iters: 60_000,
                ..*base
            };
            let canonical = tight.solve(&body, &zero).expect("floor-stalled canonical solve");
            let operator = tight.assemble(&body, &zero).expect("assembly");
            let floor = residual_floor(operator.matrix(), operator.rhs(), canonical.coefficients());
            let recomputed = recomputed_euclidean_residual_claim(
                &operator,
                canonical.coefficients(),
                operator.rhs(),
            );
            assert!(
                canonical.iters < ordinary.iters + 4 * FLOOR_STALL_ITERATIONS,
                "stalled solve must stop instead of spending budget: {} vs ordinary {}",
                canonical.iters,
                ordinary.iters
            );
            assert!(canonical.rel_residual > 1e-30, "floor must exceed 1e-30: {:e}", canonical.rel_residual);
            assert!(
                canonical.rel_residual <= floor,
                "attained residual {:e} must lie within floor {:e}",
                canonical.rel_residual,
                floor
            );
            assert_eq!(canonical.residual_claim(), recomputed);

            let scale = canonical
                .coefficients()
                .iter()
                .fold(0.0f64, |m, v| m.max(v.abs()));
            let diff = canonical
                .coefficients()
                .iter()
                .zip(ordinary.coefficients())
                .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
            assert!(diff <= 1e-8 * scale, "diff {diff:e} of scale {scale:e}");

            for batch in [1, 7, 64, usize::MAX] {
                let ControlFlow::Continue(controlled) = operator
                    .solve_controlled(1e-30, 60_000, batch, |_| ControlFlow::<()>::Continue(()))
                    .expect("controlled floor-stalled solve")
                else {
                    panic!("unexpected interruption");
                };
                assert_eq!(
                    controlled.coefficients().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    canonical.coefficients().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
                assert_eq!(controlled.compliance().to_bits(), canonical.compliance().to_bits());
                assert_eq!(controlled.iters(), canonical.iters);
                assert_eq!(controlled.residual_claim(), canonical.residual_claim());
            }
        });
    }

    #[test]
    fn spent_budget_at_rounding_floor_accepts_and_above_floor_refuses() {
        use crate::elastic::{FLOOR_STALL_ITERATIONS, residual_floor, within_residual_floor};

        fixture(|base| {
            let body = |_: f64, _: f64| [0.0, -0.001];
            let zero = |_: f64, _: f64| [0.0, 0.0];
            let ordinary = base.solve(&body, &zero).expect("ordinary solve");
            let operator = base.assemble(&body, &zero).expect("assembly");
            // Budget large enough to reach the floor, smaller than the stall window.
            let tight_budget = ordinary.iters + 20;
            assert!(tight_budget < ordinary.iters + FLOOR_STALL_ITERATIONS);
            let tight = CutElasticity {
                solver_tol: 1e-30,
                solver_max_iters: tight_budget,
                ..*base
            };
            let canonical = tight.solve(&body, &zero).expect("spent budget inside floor accepts");
            let floor = residual_floor(operator.matrix(), operator.rhs(), canonical.coefficients());
            assert_eq!(canonical.iters, tight_budget);
            assert!(canonical.rel_residual > 1e-30);
            assert!(canonical.rel_residual <= floor, "{:e} > {:e}", canonical.rel_residual, floor);

            // Genuine non-convergence above the rounding floor is still refused.
            let unconverged = CutElasticity {
                solver_tol: 1e-30,
                solver_max_iters: 3,
                ..*base
            };
            assert!(matches!(
                unconverged.solve(&body, &zero),
                Err(CutFemError::SolveNotConverged { iters: 3, rel_residual })
                    if rel_residual.is_finite() && rel_residual > 1e-4
            ));
            assert!(matches!(
                operator.solve_controlled(1e-30, 3, 2, |_| ControlFlow::<()>::Continue(())),
                Err(CutFemError::SolveNotConverged { iters: 3, rel_residual })
                    if rel_residual.is_finite() && rel_residual > 1e-4
            ));

            // Non-finite residuals, non-finite iterates, and zero-RHS never receive a floor allowance.
            let nan_x = vec![f64::NAN; operator.dof_count()];
            assert!(!within_residual_floor(operator.matrix(), operator.rhs(), &nan_x, 0.0));
            assert!(!within_residual_floor(operator.matrix(), operator.rhs(), canonical.coefficients(), f64::NAN));
            assert!(!within_residual_floor(operator.matrix(), operator.rhs(), canonical.coefficients(), f64::INFINITY));
            let zero_rhs = vec![0.0; operator.dof_count()];
            assert_eq!(residual_floor(operator.matrix(), &zero_rhs, canonical.coefficients()), 0.0);
        });
    }
}
