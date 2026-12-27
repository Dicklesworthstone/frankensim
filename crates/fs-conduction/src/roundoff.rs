//! A-priori roundoff bound for one nodal temperature of a steady solve.
//!
//! The computed field `T` solves a floating-point version of `A(T) T = b`:
//! assembly rounds every entry of `A` and `b`, and the residual gate is
//! itself evaluated in floating point. Each assembled row is a sum of at
//! most `k` rounded products, so the discrete equations the solver actually
//! satisfied differ from the exact ones by a row perturbation bounded
//! componentwise by `γ_k (|b| + |A||T|)` (Higham, *Accuracy and Stability
//! of Numerical Algorithms*, §3.1, `γ_k = k u / (1 − k u)`).
//!
//! That perturbation reaches the nodal QoI `T_v` through the adjoint
//! `λ = A⁻ᵀ e_v`, so `|δT_v| ≤ γ_k Σ_i |λ_i| (|b_i| + (|A||T|)_i)`.
//!
//! `k` counts the row's non-zeros plus a per-element operation allowance for
//! every tetrahedron or conducting coating triangle contributing to the row.
//! The bound uses the ASSEMBLED magnitudes. Contributions that cancel inside one entry
//! are not tracked individually, so this is an Estimated componentwise
//! bound, not an interval certificate. The solver's own stopping error is a
//! separate term (solver-algebraic) and is not included here.

use fs_exec::Cx;
use fs_solver::{CgState, CsrOp, norm2};

use crate::adjoint::RobinGradient;
use crate::assemble::{
    AssembledSystem, DofMap, assemble_operator_scaled_with_interfaces, reduce_matrix_and_lift,
};
use crate::{
    ConductionError, ConductionProblem, LinearConfig, ScalarField, ThermalBc, ThermalInterfaces,
};

/// Floating-point operations allowed per tetrahedron or coating contribution to one
/// assembled entry (gradients, the 3×3 tensor product, the volume scale and
/// the Robin/source quadrature), generously rounded up.
pub const OPERATIONS_PER_ELEMENT_CONTRIBUTION: usize = 64;

/// The bound and the evidence that produced it.
#[derive(Debug, Clone, PartialEq)]
pub struct NodalRoundoffBound {
    /// Bound on the nodal temperature's roundoff error, K. Zero on a
    /// prescribed (Dirichlet) vertex, whose value is declared data.
    pub half_width_k: f64,
    /// `γ_k` used for every row.
    pub gamma: f64,
    /// The largest per-row operation count `k`.
    pub operations: usize,
    /// Recomputed relative residual of the adjoint solve.
    pub adjoint_relative_residual: f64,
    /// Conjugate-gradient iterations of the adjoint solve.
    pub adjoint_iterations: usize,
}

/// Bound the roundoff error of `temperature[vertex]` for the exact problem
/// (boundary, materials, contacts) that produced `temperature`.
///
/// # Errors
/// A mis-sized field or out-of-range vertex, assembly refusals (including a
/// temperature outside a material's sampled span), an adjoint solve that
/// misses `linear.tolerance`, non-finite arithmetic, or cancellation.
pub fn nodal_roundoff_bound(
    cx: &Cx<'_>,
    problem: ConductionProblem<'_>,
    interfaces: Option<&ThermalInterfaces>,
    temperature: &[f64],
    vertex: usize,
    linear: LinearConfig,
) -> Result<NodalRoundoffBound, ConductionError> {
    let n = problem.mesh.vertex_count();
    if temperature.len() != n {
        return Err(ConductionError::FieldLength {
            field: "roundoff temperature",
            expected: n,
            found: temperature.len(),
        });
    }
    if vertex >= n {
        return Err(ConductionError::FieldLength {
            field: "roundoff QoI vertex",
            expected: n,
            found: vertex,
        });
    }
    let system = assemble_operator_scaled_with_interfaces(
        cx,
        problem.mesh,
        problem.boundary,
        problem.material,
        problem.source,
        temperature,
        None,
        interfaces,
        problem.element_materials,
    )?;
    let dofs = DofMap::new(problem.boundary, n)?;
    let operations = row_operations(cx, problem, &system, &dofs)?;
    let gamma = rounding_unit(operations)?;
    let Some(slot) = dofs.slot_of(vertex) else {
        return Ok(NodalRoundoffBound {
            half_width_k: 0.0,
            gamma,
            operations,
            adjoint_relative_residual: 0.0,
            adjoint_iterations: 0,
        });
    };
    let (matrix, _) = reduce_matrix_and_lift(&system.operator, &dofs);
    let mut rhs = vec![0.0; dofs.n()];
    rhs[slot] = 1.0;
    let op = CsrOp::symmetric(matrix.clone());
    let pre = crate::solve::spd_preconditioner(&matrix);
    let mut state = CgState::new(&op, &pre, &rhs);
    while state.rel_residual() >= linear.tolerance && state.iters < linear.max_iterations {
        cx.checkpoint().map_err(|_| ConductionError::Cancelled {
            stage: "roundoff-adjoint",
            at: state.iters,
        })?;
        let before = state.iters;
        let batch = (linear.max_iterations - before).min(16);
        state.run(&op, &pre, linear.tolerance, batch);
        if state.iters == before {
            break;
        }
    }
    let mut applied = vec![0.0; rhs.len()];
    matrix.spmv(&state.x, &mut applied);
    let defect: Vec<f64> = applied.iter().zip(&rhs).map(|(a, b)| a - b).collect();
    let adjoint_relative_residual = norm2(&defect);
    if !adjoint_relative_residual.is_finite() || adjoint_relative_residual >= linear.tolerance {
        return Err(ConductionError::Config {
            parameter: "roundoff adjoint",
            what: format!(
                "adjoint residual {adjoint_relative_residual:e} missed tolerance {:e} after {} iterations",
                linear.tolerance, state.iters
            ),
        });
    }
    let half_width_k = gamma * row_spread(cx, &system, &dofs, temperature, |i, _| state.x[i])?;
    if !half_width_k.is_finite() {
        return Err(ConductionError::Config {
            parameter: "roundoff bound",
            what: "the componentwise bound is not finite".to_string(),
        });
    }
    Ok(NodalRoundoffBound {
        half_width_k,
        gamma,
        operations,
        adjoint_relative_residual,
        adjoint_iterations: state.iters,
    })
}

/// `γ_k = k u / (1 − k u)` for `operations` rounded operations.
///
/// # Errors
/// A count so large that `γ_k` has no value.
pub fn rounding_unit(operations: usize) -> Result<f64, ConductionError> {
    #[allow(clippy::cast_precision_loss)] // operation counts are far below 2^53
    let ku = operations as f64 * (f64::EPSILON / 2.0);
    if !(ku < 0.5) {
        return Err(ConductionError::Config {
            parameter: "roundoff operations",
            what: format!("k*u = {ku} leaves gamma_k undefined"),
        });
    }
    Ok(ku / (1.0 - ku))
}

/// The largest operation count behind one free row of the assembled system.
fn row_operations(
    cx: &Cx<'_>,
    problem: ConductionProblem<'_>,
    system: &AssembledSystem,
    dofs: &DofMap,
) -> Result<usize, ConductionError> {
    let mut elements_at = vec![0usize; problem.mesh.vertex_count()];
    for tet in &problem.mesh.complex().tets {
        for &v in tet {
            elements_at[v as usize] += 1;
        }
    }
    for (index, surface) in problem
        .boundary
        .surface_heat_conduction()
        .iter()
        .enumerate()
    {
        if index % crate::assemble::ASSEMBLY_TILE == 0 {
            cx.checkpoint().map_err(|_| ConductionError::Cancelled {
                stage: "roundoff-coatings",
                at: index,
            })?;
        }
        for &v in &problem.mesh.boundary()[surface.boundary_face()].vertices {
            elements_at[v as usize] += 1;
        }
    }
    let mut operations = 0usize;
    for &v in dofs.free() {
        let row = system.operator.row(v).0.len()
            + OPERATIONS_PER_ELEMENT_CONTRIBUTION * elements_at[v].max(1);
        operations = operations.max(row);
    }
    Ok(operations)
}

/// `Σ_i |λ_i| (|b_i| + (|A||T|)_i)` over the free rows. `adjoint` gets the
/// free index and the vertex of a row.
fn row_spread(
    cx: &Cx<'_>,
    system: &AssembledSystem,
    dofs: &DofMap,
    temperature: &[f64],
    adjoint: impl Fn(usize, usize) -> f64,
) -> Result<f64, ConductionError> {
    let mut spread = 0.0_f64;
    for (i, &v) in dofs.free().iter().enumerate() {
        if i % 4096 == 0 {
            cx.checkpoint().map_err(|_| ConductionError::Cancelled {
                stage: "roundoff-rows",
                at: i,
            })?;
        }
        let (columns, values) = system.operator.row(v);
        let magnitude = columns
            .iter()
            .zip(values)
            .fold(system.load[v].abs(), |sum, (&c, &a)| {
                a.abs().mul_add(temperature[c].abs(), sum)
            });
        spread = adjoint(i, v).abs().mul_add(magnitude, spread);
    }
    Ok(spread)
}

/// The same bound where a film coefficient follows the temperature it cools,
/// as in natural convection or linearized radiation.
///
/// The discrete equations are then `A(h(T)) T = b(h(T))`. A row defect moves
/// the goal through the COMPLETE derivative of that system, so the caller
/// passes the pullback of its goal, with the feedback in it
/// ([`crate::adjoint::RobinResponse::pullback_mean_htc`] and its relatives).
/// The adjoint of the final `A` alone is not that derivative.
///
/// `coefficient_error` is the relative rounding error of the coefficients and
/// reference temperatures that were computed from the field. It adds
/// `coefficient_error · Σ_faces h (area/3) Σ_i |λ_i| (max|T| + 2|T_ref|)`,
/// the largest defect it can put into the rows of the uniform Robin faces.
///
/// Like [`nodal_roundoff_bound`], this is an Estimated bound from assembled
/// magnitudes. The distance to the fixed point is a separate term.
///
/// # Errors
/// Mis-sized or non-finite inputs, assembly refusals, or cancellation.
pub fn feedback_roundoff_bound(
    cx: &Cx<'_>,
    problem: ConductionProblem<'_>,
    interfaces: Option<&ThermalInterfaces>,
    temperature: &[f64],
    goal: &RobinGradient,
    coefficient_error: f64,
) -> Result<NodalRoundoffBound, ConductionError> {
    let n = problem.mesh.vertex_count();
    for (field, found) in [
        ("roundoff temperature", temperature.len()),
        ("roundoff goal pullback", goal.nodal_load.len()),
    ] {
        if found != n {
            return Err(ConductionError::FieldLength {
                field,
                expected: n,
                found,
            });
        }
    }
    if !(coefficient_error >= 0.0 && coefficient_error.is_finite()) {
        return Err(ConductionError::Config {
            parameter: "roundoff coefficient error",
            what: format!("{coefficient_error} is not a relative error"),
        });
    }
    let system = assemble_operator_scaled_with_interfaces(
        cx,
        problem.mesh,
        problem.boundary,
        problem.material,
        problem.source,
        temperature,
        None,
        interfaces,
        problem.element_materials,
    )?;
    let dofs = DofMap::new(problem.boundary, n)?;
    let operations = row_operations(cx, problem, &system, &dofs)?;
    let gamma = rounding_unit(operations)?;
    let rows = row_spread(cx, &system, &dofs, temperature, |_, v| goal.nodal_load[v])?;
    let mut films = 0.0_f64;
    for (slot, face) in problem.mesh.boundary().iter().enumerate() {
        if slot % 4096 == 0 {
            cx.checkpoint().map_err(|_| ConductionError::Cancelled {
                stage: "roundoff-films",
                at: slot,
            })?;
        }
        let Some(ThermalBc::Robin {
            htc: ScalarField::Uniform(h),
            t_ref: ScalarField::Uniform(reference),
        }) = problem.boundary.condition_for(slot)
        else {
            continue;
        };
        let corners = face.vertices.map(|v| v as usize);
        let hottest = corners
            .iter()
            .fold(0.0_f64, |most, &v| most.max(temperature[v].abs()));
        let adjoint: f64 = corners.iter().map(|&v| goal.nodal_load[v].abs()).sum();
        films += h.abs() * (face.area / 3.0) * adjoint * (hottest + 2.0 * reference.abs());
    }
    let half_width_k = gamma * rows + coefficient_error * films;
    if !half_width_k.is_finite() {
        return Err(ConductionError::Config {
            parameter: "roundoff bound",
            what: "the componentwise bound is not finite".to_string(),
        });
    }
    Ok(NodalRoundoffBound {
        half_width_k,
        gamma,
        operations,
        adjoint_relative_residual: goal.relative_residual,
        adjoint_iterations: goal.iterations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{box_grid, on_box_face};
    use crate::{
        ConductionMesh, ConductivityModel, ScalarField, SolveConfig, ThermalBc,
        ThermalBoundaryBuilder,
    };
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_exec::{Budget, CancelGate, ExecMode, StreamKey};
    use fs_rep_mesh::TetComplex;

    fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
        ArenaPool::new(ArenaConfig::default()).scope(|arena| {
            f(&Cx::new(
                &CancelGate::new(),
                arena,
                StreamKey { seed: 7, kernel_id: 907, tile: 0, iteration: 0 },
                Budget::INFINITE,
                ExecMode::Deterministic,
            ))
        })
    }

    fn solve_hottest(cx: &Cx<'_>, reverse: bool) -> (f64, NodalRoundoffBound) {
        let (complex, positions) = box_grid([6, 4, 4], [0.06, 0.04, 0.04]);
        let mut tets = complex.tets.clone();
        if reverse {
            tets.reverse();
        }
        let complex = TetComplex::from_tets(complex.vertex_count, tets);
        let mesh = ConductionMesh::new(complex, positions).unwrap();
        let material = ConductivityModel::isotropic_declared(167.0).unwrap();
        let source = ScalarField::Uniform(2.0e6);
        let boundary = ThermalBoundaryBuilder::new(&mesh)
            .region("sink", |f| on_box_face(f.centroid[0], 0.0), ThermalBc::robin(900.0, 300.0).unwrap())
            .unwrap()
            .adiabatic_remainder()
            .finish()
            .unwrap();
        let mut config = SolveConfig::default();
        config.linear.tolerance = 1e-13;
        config.stop.residual_rtol = 1e-12;
        let problem = ConductionProblem {
            mesh: &mesh,
            boundary: &boundary,
            material: &material,
            element_materials: None,
            source: &source,
        };
        let solution = crate::solve::solve(cx, problem, config.clone()).unwrap();
        let (vertex, &peak) = solution
            .temperature
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        let bound =
            nodal_roundoff_bound(cx, problem, None, &solution.temperature, vertex, config.linear)
                .unwrap();
        (peak, bound)
    }

    #[test]
    fn bound_is_tiny_positive_and_covers_an_assembly_order_change() {
        with_cx(|cx| {
            let (forward, bound) = solve_hottest(cx, false);
            let (reversed, reversed_bound) = solve_hottest(cx, true);
            assert!(bound.half_width_k > 0.0 && bound.half_width_k < 1e-6 * forward, "{bound:?}");
            // Reversing the element order changes every summation order in
            // assembly; the peak moves only by rounding, which each run's bound
            // must cover (the two runs' errors add at most).
            let moved = (forward - reversed).abs();
            assert!(
                moved <= bound.half_width_k + reversed_bound.half_width_k,
                "order change moved the peak by {moved:e} K, bounds {:e} + {:e}",
                bound.half_width_k,
                reversed_bound.half_width_k
            );
            println!(
                "{{\"peak_k\":{forward},\"order_shift_k\":{moved:e},\"bound_k\":{:e},\"gamma\":{:e},\"k\":{}}}",
                bound.half_width_k, bound.gamma, bound.operations
            );
        });
    }

    const STILL: f64 = 293.0;

    /// A metal block that loses its heat through 16 cm² in still air:
    /// `h = 8.5 ΔT^¼`, `ΔT` that face's mean temperature above 293 K. Solve
    /// and law repeat until h rests. Returns the peak, the face's mean, h,
    /// three bounds (h frozen, h following, and the latter with a
    /// coefficient error of one) and whether bad inputs were refused.
    fn still_air(cx: &Cx<'_>, reverse: bool) -> (f64, f64, f64, [NodalRoundoffBound; 3], bool) {
        let (complex, positions) = box_grid([6, 4, 4], [0.06, 0.04, 0.04]);
        let mut tets = complex.tets.clone();
        if reverse {
            tets.reverse();
        }
        let complex = TetComplex::from_tets(complex.vertex_count, tets);
        let mesh = ConductionMesh::new(complex, positions).unwrap();
        let material = ConductivityModel::isotropic_declared(167.0).unwrap();
        let source = ScalarField::Uniform(1.0e4);
        let mut config = SolveConfig::default();
        config.linear.tolerance = 1e-10;
        config.stop.residual_rtol = 1e-10;
        let on_sink = |x: f64| on_box_face(x, 0.0);
        let mut h = 20.0_f64;
        for _ in 0..80 {
            let boundary = ThermalBoundaryBuilder::new(&mesh)
                .region("sink", |f| on_sink(f.centroid[0]), ThermalBc::robin(h, STILL).unwrap())
                .unwrap()
                .adiabatic_remainder()
                .finish()
                .unwrap();
            let problem = ConductionProblem {
                mesh: &mesh,
                boundary: &boundary,
                material: &material,
                element_materials: None,
                source: &source,
            };
            let field = crate::solve::solve(cx, problem, config.clone()).unwrap().temperature;
            let (mut area, mut integral) = (0.0, 0.0);
            for face in mesh.boundary().iter().filter(|f| on_sink(f.centroid[0])) {
                area += face.area;
                for &v in &face.vertices {
                    integral += face.area / 3.0 * field[v as usize];
                }
            }
            let mean = integral / area;
            let next = 8.5 * (mean - STILL).sqrt().sqrt();
            if (next - h).abs() > 1e-9 * h {
                h = next;
                continue;
            }
            let (vertex, &peak) =
                field.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
            let n = mesh.vertex_count();
            let mut goal = vec![0.0; n];
            goal[vertex] = 1.0;
            let linear = LinearConfig { tolerance: 1e-9, ..config.linear };
            let pullback = |slope: f64| {
                crate::adjoint::RobinResponse::pullback_mean_htc(
                    cx,
                    problem,
                    None,
                    linear,
                    &field,
                    &["sink"],
                    &[slope],
                    &goal,
                    2 * n,
                )
                .unwrap()
            };
            let bound = |goal: &RobinGradient, error: f64| {
                feedback_roundoff_bound(cx, problem, None, &field, goal, error)
            };
            let follows = pullback(0.25 * h / (mean - STILL));
            let mut short = follows.clone();
            short.nodal_load.pop();
            let refused = bound(&short, 0.0).is_err()
                && bound(&follows, -1.0).is_err()
                && bound(&follows, f64::NAN).is_err();
            let bounds = [
                bound(&pullback(0.0), 0.0).unwrap(),
                bound(&follows, 0.0).unwrap(),
                bound(&follows, 1.0).unwrap(),
            ];
            return (peak, mean, h, bounds, refused);
        }
        panic!("the coefficient did not come to rest");
    }

    #[test]
    fn a_coefficient_that_follows_the_wall_gives_part_of_every_error_back() {
        with_cx(|cx| {
            let (peak, mean, h, [frozen, follows, with_law], refused) = still_air(cx, false);
            // All the heat, 1e4 W/m³ x 96 cm³, leaves through 16 cm²: Q = 8.5 A ΔT^(5/4).
            let rise = (1.0e4 * 9.6e-5 / (8.5 * 1.6e-3_f64)).powf(0.8);
            assert!(((mean - STILL) / rise - 1.0).abs() < 1e-7, "{mean} K, by hand {rise} K above");
            // The block is nearly isothermal (Biot number 0.007), so a watt that rounding
            // adds warms it by 1/(h A) at a fixed h and by 1/(1 + 1/4) of that when h follows.
            let share = follows.half_width_k / frozen.half_width_k;
            assert!((share * 1.25 - 1.0).abs() < 0.02, "share {share}");
            assert!(follows.half_width_k > 0.0 && follows.half_width_k < 1e-3, "{follows:?}");
            // A coefficient wrong by a share e moves the block by at most
            // e h A (T + 2 T_ref) x 1/(h A (1 + 1/4)).
            let law = with_law.half_width_k - follows.half_width_k;
            assert!((law * 1.25 / (mean + 2.0 * STILL) - 1.0).abs() < 0.02, "{law} K at h = {h}");
            assert!(refused, "a short pullback and an error that is none must be refused");
            // Another order of all sums moves the converged peak by less than the bounds.
            let (other, _, _, [_, reversed, _], _) = still_air(cx, true);
            assert!(
                (peak - other).abs() <= follows.half_width_k + reversed.half_width_k,
                "{:e} K against {:e} + {:e}",
                (peak - other).abs(),
                follows.half_width_k,
                reversed.half_width_k
            );
        });
    }

    #[test]
    fn a_prescribed_vertex_has_no_roundoff_and_bad_inputs_refuse() {
        with_cx(|cx| {
            let (complex, positions) = box_grid([2, 2, 2], [0.02, 0.02, 0.02]);
            let mesh = ConductionMesh::new(complex, positions).unwrap();
            let material = ConductivityModel::isotropic_declared(10.0).unwrap();
            let source = ScalarField::Uniform(1.0e5);
            let boundary = ThermalBoundaryBuilder::new(&mesh)
                .region("cold", |f| on_box_face(f.centroid[0], 0.0), ThermalBc::dirichlet(300.0).unwrap())
                .unwrap()
                .adiabatic_remainder()
                .finish()
                .unwrap();
            let problem = ConductionProblem {
                mesh: &mesh,
                boundary: &boundary,
                material: &material,
                element_materials: None,
                source: &source,
            };
            let config = SolveConfig::default();
            let solution = crate::solve::solve(cx, problem, config.clone()).unwrap();
            let fixed = (0..mesh.vertex_count())
                .find(|&v| mesh.positions()[v][0] == 0.0)
                .unwrap();
            let bound =
                nodal_roundoff_bound(cx, problem, None, &solution.temperature, fixed, config.linear)
                    .unwrap();
            assert_eq!(bound.half_width_k, 0.0);
            assert!(
                nodal_roundoff_bound(cx, problem, None, &solution.temperature[1..], 0, config.linear)
                    .is_err()
            );
            assert!(
                nodal_roundoff_bound(
                    cx,
                    problem,
                    None,
                    &solution.temperature,
                    mesh.vertex_count(),
                    config.linear
                )
                .is_err()
            );
        });
    }
}
