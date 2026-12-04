//! Nonsymmetric material Jacobian for the existing Robin response API.
//! The residual, K'(T) assembly, preconditioner and Krylov algorithm all come
//! from the production conduction/solver stack; no second nonlinear model.

use std::sync::OnceLock;

use fs_solver::{FgmresState, LinearOp};
use fs_sparse::{Csr, ops};

use super::{
    ChosenPrecond, ConductionError, ConductionProblem, Cx, DofMap, LinearConfig, ThermalInterfaces,
    checked, failed, invalid, poll, true_residual,
};
use crate::assemble::{assemble_jacobian_with_optional_interfaces, reduce_matrix_and_lift};

mod mean_feedback;
pub use mean_feedback::MeanFluxFeedback;
mod contact;
mod enclosure;
mod material_controls;
mod mean_feedback_goal;
mod prescribed;

pub(super) struct TangentSystem {
    transpose: Csr,
    pub(super) smooth: bool,
    forward_precond: OnceLock<ChosenPrecond>,
    transpose_precond: OnceLock<ChosenPrecond>,
}

impl TangentSystem {
    pub(super) fn new(transpose: Csr, smooth: bool) -> Self {
        Self {
            transpose,
            smooth,
            forward_precond: OnceLock::new(),
            transpose_precond: OnceLock::new(),
        }
    }
}

pub(crate) fn material_is_smooth(
    cx: &Cx<'_>,
    problem: ConductionProblem<'_>,
    temperature: &[f64],
) -> Result<bool, ConductionError> {
    let mut smooth = true;
    for (slot, sheet) in problem.boundary.surface_heat_conduction().iter().enumerate() {
        poll(cx, slot)?;
        smooth &= sheet.is_smooth(problem.mesh, temperature)?;
    }
    for element in 0..problem.mesh.element_count() {
        poll(cx, element)?;
        let model = match problem.element_materials {
            Some(assigned) => assigned.model_for(element)?,
            None => problem.material,
        };
        let nodal = problem.mesh.complex().tets[element].map(|v| temperature[v as usize]);
        smooth &= model.p1_is_smooth(nodal)?;
    }
    Ok(smooth)
}

pub(super) fn prepare(
    cx: &Cx<'_>,
    problem: ConductionProblem<'_>,
    interfaces: Option<&ThermalInterfaces>,
    temperature: &[f64],
    dofs: &DofMap,
) -> Result<(Csr, TangentSystem), ConductionError> {
    let smooth = material_is_smooth(cx, problem, temperature)?;
    let full = assemble_jacobian_with_optional_interfaces(
        cx,
        problem.mesh,
        problem.boundary,
        problem.material,
        temperature,
        interfaces,
        problem.element_materials,
    )?;
    // Prescribed temperatures have zero perturbation: discard the PRIMAL lift.
    let (jacobian, _) = reduce_matrix_and_lift(&full, dofs);
    poll(cx, 0)?;
    let transpose = ops::transpose(&jacobian);
    poll(cx, 0)?;
    Ok((jacobian, TangentSystem::new(transpose, smooth)))
}

impl super::RobinResponse {
    /// Bind mean-Robin law values evaluated at the retained field, then take
    /// its complete adjoint. A row is `[h, reference, dh/dmean, dreference/dmean]`
    /// in W/(m^2 K), K, W/(m^2 K^2), and K/K, respectively, in region order.
    ///
    /// Outer fixed-point producers often retain coefficients evaluated at the
    /// preceding driving temperature. Checking only that frozen system would
    /// not check convergence of the nonlinear law. This method rebinds the
    /// selected uniform Robin values WITHOUT changing the partition, prescribed
    /// nodes, material/contact laws or retained field. The full constitutive
    /// primal residual must then pass `linear.tolerance`, even for a zero goal.
    /// No new primal solve, tolerance relaxation, or frozen fallback occurs.
    /// The caller owns the values/slopes and their physical validity. All
    /// other guarantees and limitations are those of `pullback_mean_robin`.
    #[allow(clippy::too_many_arguments)]
    pub fn pullback_mean_robin_at(
        cx: &Cx<'_>,
        problem: ConductionProblem<'_>,
        interfaces: Option<&ThermalInterfaces>,
        linear: LinearConfig,
        temperature: &[f64],
        regions: &[&str],
        points: &[[f64; 4]],
        nodal_weights: &[f64],
        max_feedback_entries: usize,
    ) -> Result<super::RobinGradient, ConductionError> {
        poll(cx, 0)?;
        let n = problem.mesh.vertex_count();
        if regions.len() != points.len()
            || regions.len() > 64
            || n.checked_mul(2)
                .and_then(|v| v.checked_mul(regions.len()))
                .is_none_or(|v| v > max_feedback_entries)
        {
            return Err(invalid(
                "mean-Robin law points must match at most 64 regions within the factor-entry budget",
            ));
        }
        let mut rows = Vec::with_capacity(points.len());
        let mut slopes = Vec::with_capacity(points.len());
        let mut reference_slopes = Vec::with_capacity(points.len());
        for (&name, point) in regions.iter().zip(points) {
            poll(cx, rows.len())?;
            super::vector(cx, point, 4)?;
            let region = problem
                .boundary
                .region_names()
                .iter()
                .position(|v| v == name)
                .ok_or_else(|| invalid("unknown mean-Robin law region"))?;
            rows.push((region, point[0], point[1]));
            slopes.push(point[2]);
            reference_slopes.push(point[3]);
        }
        let boundary = problem.boundary.with_uniform_robin_replacements(&rows)?;
        poll(cx, 0)?;
        let rebound = ConductionProblem {
            boundary: &boundary,
            ..problem
        };
        Self::pullback_mean_robin(
            cx,
            rebound,
            interfaces,
            linear,
            temperature,
            regions,
            &slopes,
            &reference_slopes,
            nodal_weights,
            max_feedback_entries,
        )
    }

    /// Crate-private constructor for the actual backward-Euler producer. The
    /// supplied matrix is its reduced C/dt + J(T), already including contact.
    /// External callers cannot attach a fabricated public StepSolution here.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn for_endpoint(
        cx: &Cx<'_>,
        problem: ConductionProblem<'_>,
        primal: &crate::transient::backward_euler::StepSolution,
        matrix: Csr,
        dofs: DofMap,
        linear: LinearConfig,
        regions: &[&str],
    ) -> Result<Self, ConductionError> {
        super::admit_linear(linear)?;
        super::vector(cx, &primal.temperature, problem.mesh.vertex_count())?;
        let ports = super::bind_ports(cx, problem, regions)?;
        let nonlinear = if super::temperature_dependent(cx, problem)? {
            if linear.restart == 0 {
                return Err(invalid(
                    "transient tangent requires a positive FGMRES restart",
                ));
            }
            Some(TangentSystem::new(
                ops::transpose(&matrix),
                material_is_smooth(cx, problem, &primal.temperature)?,
            ))
        } else {
            None
        };
        poll(cx, 0)?;
        Ok(Self {
            temperature: primal.temperature.clone(),
            robin_fluxes: primal.robin_fluxes.clone(),
            matrix,
            dofs,
            ports,
            linear,
            nonlinear,
            preconditioner: OnceLock::new(),
        })
    }
}

/// Borrow both orientations, avoiding a matrix/transpose clone per derivative.
struct Oriented<'a> {
    forward: &'a Csr,
    reverse: &'a Csr,
}
impl LinearOp for Oriented<'_> {
    fn n(&self) -> usize {
        self.forward.nrows()
    }
    fn apply(&self, x: &[f64], y: &mut [f64]) {
        self.forward.spmv(x, y);
    }
    fn apply_transpose(&self, x: &[f64], y: &mut [f64]) {
        self.reverse.spmv(x, y);
    }
}

impl TangentSystem {
    pub(super) fn solve(
        &self,
        cx: &Cx<'_>,
        jacobian: &Csr,
        dofs: &DofMap,
        config: LinearConfig,
        full_rhs: &[f64],
        transposed: bool,
    ) -> Result<(Vec<f64>, f64, usize), ConductionError> {
        poll(cx, 0)?;
        if !self.smooth {
            return Err(invalid(
                "material tangent lies at a slope discontinuity or sampled validity endpoint; no unique two-sided derivative is returned",
            ));
        }
        if config.restart == 0 || config.max_iterations == 0 {
            return Err(invalid(
                "positive nonlinear tangent restart and Krylov iteration budget required",
            ));
        }
        let rhs = dofs.gather(full_rhs);
        let scale = rhs.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if scale == 0.0 {
            return Ok((vec![0.0; full_rhs.len()], 0.0, 0));
        }
        let normalized: Vec<f64> = rhs.iter().map(|v| v / scale).collect();
        let operator = if transposed {
            Oriented {
                forward: &self.transpose,
                reverse: jacobian,
            }
        } else {
            Oriented {
                forward: jacobian,
                reverse: &self.transpose,
            }
        };
        let preconditioner = if transposed {
            self.transpose_precond
                .get_or_init(|| crate::solve::spd_preconditioner(&self.transpose))
        } else {
            self.forward_precond
                .get_or_init(|| crate::solve::spd_preconditioner(jacobian))
        };
        // At most 64 Arnoldi columns between checkpoint boundaries. This is
        // a ceiling on the caller's restart, not a silent larger work budget.
        let restart = config.restart.min(dofs.n()).min(64);
        let mut state = FgmresState::new(&normalized, restart);
        while state.rel_residual() >= config.tolerance && state.iters < config.max_iterations {
            poll(cx, state.iters)?;
            let before = state.iters;
            // FGMRES retains only the iterate across cycles; shortening the
            // final cycle enforces the exact INNER-iteration budget.
            state.restart = restart.min(config.max_iterations - before);
            state.run(&operator, preconditioner, &normalized, config.tolerance, 1);
            if state.iters == before {
                break;
            }
        }
        poll(cx, state.iters)?;
        let residual = true_residual(operator.forward, &state.x, &normalized)?;
        if residual >= config.tolerance {
            return Err(failed(state.iters, residual, config));
        }
        let mut full = vec![0.0; full_rhs.len()];
        for (index, &vertex) in dofs.free().iter().enumerate() {
            poll(cx, index)?;
            full[vertex] = checked(state.x[index] * scale)?;
        }
        Ok((full, residual, state.iters))
    }
}

#[cfg(test)]
mod tests;
