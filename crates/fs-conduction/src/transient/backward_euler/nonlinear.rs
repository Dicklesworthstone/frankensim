//! Nonlinear backward Euler with immutable physical history.
//!
//! Solve F(T) = C(T - T_old) + dt (A(T)T - b) = 0. The tangent is
//! C + dt J_steady(T), including the existing element K'(T) contribution.
//! Newton trials never update T_old, and every merit evaluation reassembles
//! the actual constitutive law. A small update is NOT a convergence test.

use super::*;
use crate::assemble::{AssembledSystem, assemble_jacobian_with_optional_interfaces};
use crate::solve::LineSearch;
use fs_solver::{FgmresState, LinearOp};
use crate::PointwiseAmbientRadiation;
use super::pointwise::RadiativeDirection;
use crate::interface::temperature::{TemperatureContactEvaluation, TemperatureContacts};

/// Explicit nonlinear work, stopping and globalization policy for one endpoint.
/// Heat capacity remains temperature independent. The ordinary endpoint keeps
/// its supplied contact operator fixed; the source-backed contact entry point
/// includes the original temperature-dependent contact law in the same solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NonlinearStepConfig {
    /// Maximum accepted Newton updates, not a convergence condition.
    pub max_iterations: usize,
    /// Relative tolerance against the INITIAL free transient residual norm.
    /// The scale is fixed during this solve; it is not the absolute-temperature
    /// load C*T_old, which could conceal a poor temperature correction.
    pub residual_rtol: f64,
    /// Absolute Euclidean free-residual floor in joules.
    pub residual_atol_j: f64,
    /// Armijo policy on the actual transient residual. Invalid material-range
    /// trials consume this same budget instead of extrapolating the curve.
    pub line_search: LineSearch,
}

impl Default for NonlinearStepConfig {
    fn default() -> Self {
        Self {
            max_iterations: 32,
            residual_rtol: 1.0e-10,
            residual_atol_j: 1.0e-10,
            line_search: LineSearch::default(),
        }
    }
}

impl NonlinearStepConfig {
    /// Admit the policy before allocation or assembly.
    ///
    /// # Errors
    /// Refuses zero update budget, non-finite/negative tolerances, relative
    /// tolerance outside (0,1), or invalid Armijo/shrink factors.
    pub fn validate(&self) -> Result<(), ConductionError> {
        if self.max_iterations == 0
            || !(self.residual_rtol.is_finite() && self.residual_rtol > 0.0 && self.residual_rtol < 1.0)
            || !(self.residual_atol_j.is_finite() && self.residual_atol_j >= 0.0)
            || !(self.line_search.armijo_c.is_finite()
                && self.line_search.armijo_c > 0.0 && self.line_search.armijo_c < 1.0)
            || !(self.line_search.shrink.is_finite()
                && self.line_search.shrink > 0.0 && self.line_search.shrink < 1.0)
        {
            return Err(invalid("nonlinear endpoint requires a positive Newton budget, rtol in (0,1), nonnegative joule tolerance and Armijo/shrink in (0,1)"));
        }
        Ok(())
    }
}

/// A residual- AND energy-admitted endpoint with its nonlinear solve evidence.
#[derive(Debug, Clone)]
pub struct NonlinearStepSolution {
    /// Same endpoint, flux and discrete-energy vocabulary as the linear step.
    /// Its Krylov count is the sum over all Newton corrections; its relative
    /// residual is the worst recomputed INNER linear-solve relative residual.
    pub step: StepSolution,
    /// Accepted Newton updates (zero if the initial state already passed).
    pub nonlinear_iterations: usize,
    /// Rejected Newton trials, including material-range refusals.
    pub backtracks: usize,
    /// Initial free residual norm, joules. With prescribed endpoint data,
    /// the predictor has old FREE temperatures and NEW fixed temperatures;
    /// physical history in the capacity term remains the full old field.
    pub initial_residual_j: f64,
    /// Recomputed norm of F(T_new) on the published field, joules.
    pub residual_j: f64,
    /// Fixed atol + rtol * initial_residual_j gate, joules. `residual_j`
    /// exceeds it only when the last line search was rejected with the field
    /// already at the resolution of its stored temperatures
    /// ([`super::EndpointEvaluation::residual_rounding_j`]).
    pub threshold_j: f64,
}

/// A nonlinear backward-Euler endpoint whose source-backed contact law was
/// evaluated and differentiated at every accepted Newton field.
#[derive(Debug)]
pub struct ContactNonlinearStepSolution {
    /// Original nonlinear endpoint evidence and physical thermal state.
    pub step: NonlinearStepSolution,
    /// Contact source states at the exact accepted endpoint.
    pub contacts: TemperatureContactEvaluation,
}

pub(super) struct Evaluation {
    pub(super) system: AssembledSystem,
    pub(super) residual: Vec<f64>,
    pub(super) norm: f64,
}

impl BackwardEuler<'_> {
    /// Advance one nonlinear endpoint from immutable old temperatures.
    ///
    /// Uses the same mesh, lumped capacity, heterogeneous material laws,
    /// boundaries and contact operators as `advance`. The NEW endpoint's k(T)
    /// is evaluated on every trial; conductivity is never frozen at T_old.
    /// Prescribed temperatures must already equal history. Constant models are
    /// also admitted, making the linear path an independent comparison seam.
    ///
    /// `config.linear.max_iterations` is a TOTAL inner-iteration cap across
    /// all Newton corrections of this endpoint. Restarts are capped at 64 and
    /// shortened for the remaining budget. Cancellation is checked at Newton,
    /// line-search and Krylov-cycle boundaries, as well as in assembly.
    ///
    /// # Errors
    /// Invalid data, sampled-material extrapolation, exhausted Newton/Krylov or
    /// line-search budgets, non-finite arithmetic, failed joule balance, or
    /// cancellation return no new physical state. The caller's history is never
    /// modified, even after several accepted internal Newton trials.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_nonlinear(
        &self, cx: &Cx<'_>, problem: ConductionProblem<'_>,
        interfaces: Option<&ThermalInterfaces>, old: &[f64], dt_s: f64,
        config: StepConfig, nonlinear: NonlinearStepConfig,
    ) -> Result<NonlinearStepSolution, ConductionError> {
        self.advance_nonlinear_with_boundary(cx, problem, interfaces, old, dt_s,
            config, nonlinear, false, None)
    }

    /// Advance k(T) conduction with explicitly prescribed ENDPOINT temperatures.
    ///
    /// The full `old` field remains immutable physical history. New Dirichlet
    /// values come from `problem.boundary` and are installed in the predictor
    /// before the first constitutive/residual evaluation. Newton and line-search
    /// trials change only free nodes, so conductivity always sees the actual
    /// endpoint field, including its new boundary data.
    ///
    /// Storage and prescribed reaction include the boundary-node temperature
    /// changes. As with [`Self::advance_prescribed`], the caller supplies the
    /// time grid and endpoint data; no continuous profile or instantaneous heat
    /// impulse is inferred. Capacity and contact resistance remain independent
    /// of temperature. Existing residual, energy and total-work gates apply.
    ///
    /// # Errors
    /// The refusals from [`Self::advance_nonlinear`], except that changed fixed
    /// temperatures are explicitly admitted. An out-of-range predictor refuses
    /// rather than extrapolating its material law. Failure returns no new field.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_nonlinear_prescribed(
        &self, cx: &Cx<'_>, problem: ConductionProblem<'_>,
        interfaces: Option<&ThermalInterfaces>, old: &[f64], dt_s: f64,
        config: StepConfig, nonlinear: NonlinearStepConfig,
    ) -> Result<NonlinearStepSolution, ConductionError> {
        self.advance_nonlinear_with_boundary(cx, problem, interfaces, old, dt_s,
            config, nonlinear, true, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn advance_nonlinear_with_boundary(
        &self, cx: &Cx<'_>, problem: ConductionProblem<'_>,
        interfaces: Option<&ThermalInterfaces>, old: &[f64], dt_s: f64,
        config: StepConfig, nonlinear: NonlinearStepConfig, prescribed: bool,
        pointwise: Option<&PointwiseAmbientRadiation<'_>>,
    ) -> Result<NonlinearStepSolution, ConductionError> {
        poll(cx, 0)?;
        nonlinear.validate()?;
        if config.linear.restart == 0 {
            return Err(invalid("nonlinear endpoint requires a positive FGMRES restart"));
        }
        let dofs = if prescribed {
            self.admit_endpoint_step(cx, problem, old, dt_s, config)?
        } else {
            self.admit_step(cx, problem, old, dt_s, config)?
        };
        if pointwise.is_some_and(|radiation| !radiation.matches(problem.mesh, problem.boundary)) {
            return Err(invalid("pointwise radiation must retain the exact capacity mesh and physical boundary"));
        }
        let mut temperature = old.to_vec();
        if prescribed {
            for (slot, &vertex) in dofs.fixed().iter().enumerate() {
                if slot % 512 == 0 { poll(cx, slot)?; }
                temperature[vertex] = dofs.prescribed()[vertex];
            }
        }
        let mut ev = self.evaluate_nonlinear_endpoint(cx, problem, interfaces, old,
            &temperature, dt_s, &dofs, pointwise)?;
        let initial_residual_j = ev.norm;
        let threshold_j = finite(nonlinear.residual_atol_j + nonlinear.residual_rtol * initial_residual_j)?;
        let mut updates = 0;
        let mut work = 0;
        let mut backtracks = 0_usize;
        let mut worst_linear_residual = 0.0_f64;
        let mut at_rounding = false;
        loop {
            poll(cx, updates)?;
            if ev.norm <= threshold_j || at_rounding {
                let residual_j = ev.norm;
                let radiation = pointwise.map(|owner| owner.load_and_report(cx, &temperature)).transpose()?;
                let step = self.finish_step_with_external_heat(cx, problem, interfaces, old, dt_s, config,
                    &dofs, &ev.system, temperature, worst_linear_residual, work,
                    radiation.as_ref().map(|(load, report)| (load.as_slice(), report.outward_heat_w)))?;
                return Ok(NonlinearStepSolution { step, nonlinear_iterations: updates,
                    backtracks, initial_residual_j, residual_j, threshold_j });
            }
            if updates == nonlinear.max_iterations {
                return Err(ConductionError::NotConverged {
                    iterations: updates, residual: ev.norm, threshold: threshold_j,
                });
            }
            if work == config.linear.max_iterations {
                return Err(ConductionError::LinearSolveFailed {
                    iteration: updates, krylov_iterations: work,
                    true_relative_residual: 1.0, tolerance: config.linear.tolerance,
                });
            }
            let jacobian = assemble_jacobian_with_optional_interfaces(cx, &self.mesh,
                problem.boundary, problem.material, &temperature, interfaces, problem.element_materials)?;
            let full = axpy_csr(&self.capacity, 1.0, &jacobian, dt_s);
            // Newton increments on fixed nodes are ZERO: no absolute lift.
            let (matrix, _) = reduce_matrix_and_lift(&full, &dofs);
            // Precondition with the SPD Picard block, not with a nonsymmetric
            // K'(T) Jacobian masquerading as an SPD operator.
            let picard = axpy_csr(&self.capacity, 1.0, &ev.system.operator, dt_s);
            let (picard, _) = reduce_matrix_and_lift(&picard, &dofs);
            let rhs: Vec<_> = ev.residual.iter().map(|&r| -r).collect();
            let remaining = LinearConfig {
                max_iterations: config.linear.max_iterations - work, ..config.linear
            };
            let radiation = pointwise.map(|owner| owner.assemble(cx, &temperature)).transpose()?;
            let (direction, relative, iters) = solve_direction(cx, &matrix, &picard, &rhs, remaining, updates,
                radiation.as_ref().map(|radiation| (radiation, &dofs, dt_s)))?;
            work += iters;
            worst_linear_residual = worst_linear_residual.max(relative);
            let mut alpha = 1.0;
            let mut rejected = 0;
            loop {
                poll(cx, updates)?;
                let mut trial = temperature.clone();
                for (index, &vertex) in dofs.free().iter().enumerate() {
                    if index % 512 == 0 { poll(cx, index)?; }
                    trial[vertex] = temperature[vertex] + alpha * direction[index];
                }
                let candidate = if trial.iter().all(|t| t.is_finite()
                    && (pointwise.is_none() || *t > 0.0)) {
                    match self.evaluate_nonlinear_endpoint(cx, problem, interfaces, old,
                        &trial, dt_s, &dofs, pointwise) {
                        Ok(candidate) => Some(candidate),
                        Err(ConductionError::OutsideTemperatureSpan { .. }) => None,
                        Err(ConductionError::MaterialQuery { ref property, .. })
                            if pointwise.is_some() && property == crate::SURFACE_EMISSIVITY_PROPERTY => None,
                        Err(error) => return Err(error),
                    }
                } else { None };
                if let Some(candidate) = candidate {
                    let sufficient = (1.0 - nonlinear.line_search.armijo_c * alpha) * ev.norm;
                    if candidate.norm <= threshold_j || candidate.norm <= sufficient {
                        temperature = trial;
                        ev = candidate;
                        break;
                    }
                }
                if rejected == nonlinear.line_search.max_backtracks {
                    // No trial reduced the residual. When it is already what
                    // storing the temperatures in kelvin costs, no step can:
                    // the field goes to the unchanged energy gate.
                    at_rounding = ev.norm
                        <= self.endpoint_rounding_j(&ev.system, old, &temperature, dt_s, &dofs)?;
                    if at_rounding {
                        break;
                    }
                    return Err(ConductionError::LineSearchFailed {
                        iteration: updates,
                        backtracks: rejected,
                        smallest_step: alpha,
                        residual: ev.norm,
                        threshold: threshold_j,
                    });
                }
                rejected += 1;
                backtracks = backtracks.checked_add(1)
                    .ok_or_else(|| invalid("nonlinear backtrack count overflow"))?;
                alpha *= nonlinear.line_search.shrink;
            }
            if !at_rounding {
                updates += 1;
            }
        }
    }

    /// Advance one prescribed endpoint with source-backed contact feedback
    /// inside the same Newton solve as storage and nonlinear bulk conductivity.
    ///
    /// Every residual trial freshly evaluates the pinned contact law at the
    /// trial temperature. The tangent adds only dK_contact/dT*T to the ordinary
    /// bulk-plus-frozen-contact Jacobian, so the physical contact block is
    /// counted exactly once. Source-domain trial misses backtrack through the
    /// existing Armijo policy; no claim switching or extrapolation is allowed.
    /// Continuous source curves use their original primal tangent at knots and
    /// inward domain endpoints. Surface laws retain their unique-gradient
    /// requirement; accepted-endpoint derivatives and adjoints still require
    /// the separate strict two-sided contact linearization.
    ///
    /// The accepted endpoint is returned only after the original nonlinear
    /// residual and energy gates pass, with one exception for the residual
    /// gate: a final line search rejected with its smallest trial equal to the
    /// field bit for bit, or with the residual within the rounding limit of the
    /// stored temperatures. No Newton step then resolves a lower residual, so
    /// that field goes to the unchanged energy gate, and its `residual_j` stays
    /// above `threshold_j` in the report. Every other stall refuses. Callers
    /// keep their own physical gates. Geometry, pressure and all nonthermal
    /// source coordinates remain fixed for the step.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn advance_nonlinear_prescribed_with_temperature_contacts(
        &self,
        cx: &Cx<'_>,
        problem: ConductionProblem<'_>,
        contacts: &TemperatureContacts<'_, '_>,
        old: &[f64],
        dt_s: f64,
        config: StepConfig,
        nonlinear: NonlinearStepConfig,
        max_face_pairs: usize,
    ) -> Result<ContactNonlinearStepSolution, ConductionError> {
        poll(cx, 0)?;
        contacts.check_mesh(problem.mesh)?;
        nonlinear.validate()?;
        if max_face_pairs == 0 || config.linear.restart == 0 {
            return Err(invalid("temperature-contact Newton requires positive face and FGMRES restart budgets"));
        }
        let dofs = self.admit_endpoint_step(cx, problem, old, dt_s, config)?;
        let mut temperature = old.to_vec();
        for (slot, &vertex) in dofs.fixed().iter().enumerate() {
            if slot % 512 == 0 { poll(cx, slot)?; }
            temperature[vertex] = dofs.prescribed()[vertex];
        }
        let mut applied = contacts.evaluate(cx, problem.boundary, &temperature)?;
        let mut ev = self.evaluate_endpoint(
            cx, problem, Some(applied.frozen_interfaces()), old, &temperature, dt_s, &dofs,
        )?;
        let initial_residual_j = ev.norm;
        let threshold_j = finite(
            nonlinear.residual_atol_j + nonlinear.residual_rtol * initial_residual_j,
        )?;
        let mut updates = 0usize;
        let mut work = 0usize;
        let mut backtracks = 0usize;
        let mut worst_linear_residual = 0.0_f64;
        let mut at_resolution = false;
        loop {
            poll(cx, updates)?;
            if ev.norm <= threshold_j || at_resolution {
                let residual_j = ev.norm;
                let step = self.finish_step(
                    cx, problem, Some(applied.frozen_interfaces()), old, dt_s, config,
                    &dofs, &ev.system, temperature, worst_linear_residual, work,
                )?;
                return Ok(ContactNonlinearStepSolution {
                    step: NonlinearStepSolution {
                        step,
                        nonlinear_iterations: updates,
                        backtracks,
                        initial_residual_j,
                        residual_j,
                        threshold_j,
                    },
                    contacts: applied,
                });
            }
            if updates == nonlinear.max_iterations {
                return Err(ConductionError::NotConverged {
                    iterations: updates, residual: ev.norm, threshold: threshold_j,
                });
            }
            if work == config.linear.max_iterations {
                return Err(ConductionError::LinearSolveFailed {
                    iteration: updates, krylov_iterations: work,
                    true_relative_residual: 1.0, tolerance: config.linear.tolerance,
                });
            }

            let contact = contacts.linearize_temperature_for_newton(
                cx, problem.boundary, &temperature, max_face_pairs,
            )?;
            let bulk = assemble_jacobian_with_optional_interfaces(
                cx, &self.mesh, problem.boundary, problem.material, &temperature,
                Some(contact.physical_contacts().frozen_interfaces()),
                problem.element_materials,
            )?;
            // bulk already contains K_contact. feedback is only dK_contact/dT*T.
            let complete = axpy_csr(&bulk, 1.0, contact.feedback(), 1.0);
            let full = axpy_csr(&self.capacity, 1.0, &complete, dt_s);
            let (matrix, _) = reduce_matrix_and_lift(&full, &dofs);
            let picard = axpy_csr(&self.capacity, 1.0, &ev.system.operator, dt_s);
            let (picard, _) = reduce_matrix_and_lift(&picard, &dofs);
            let rhs: Vec<_> = ev.residual.iter().map(|&r| -r).collect();
            let remaining = LinearConfig {
                max_iterations: config.linear.max_iterations - work, ..config.linear
            };
            let (direction, relative, iters) =
                solve_direction(cx, &matrix, &picard, &rhs, remaining, updates, None)?;
            work += iters;
            worst_linear_residual = worst_linear_residual.max(relative);

            let mut alpha = 1.0;
            let mut rejected = 0usize;
            loop {
                poll(cx, updates)?;
                let mut trial = temperature.clone();
                for (index, &vertex) in dofs.free().iter().enumerate() {
                    if index % 512 == 0 { poll(cx, index)?; }
                    trial[vertex] = temperature[vertex] + alpha * direction[index];
                }
                let candidate = if trial.iter().all(|t| t.is_finite() && *t > 0.0) {
                    let mut source_domain = false;
                    let contact_trial = match contacts.evaluate_with_query_refusal(
                        cx, problem.boundary, &trial, &mut |error| {
                            source_domain = matches!(
                                error,
                                fs_matdb::MatDbError::NoClaimInDomain { .. }
                                    | fs_matdb::MatDbError::PinnedClaimOutOfDomain { .. }
                                    | fs_matdb::MatDbError::OutsideKnotSpan { .. }
                                    | fs_matdb::MatDbError::OutsideSurfaceSupport { .. }
                            );
                        },
                    ) {
                        Ok(value) => Some(value),
                        Err(_) if source_domain => None,
                        Err(error) => return Err(error),
                    };
                    match contact_trial {
                        Some(contact_trial) => match self.evaluate_endpoint(
                            cx, problem, Some(contact_trial.frozen_interfaces()), old,
                            &trial, dt_s, &dofs,
                        ) {
                            Ok(candidate) => Some((candidate, contact_trial)),
                            Err(ConductionError::OutsideTemperatureSpan { .. }) => None,
                            Err(error) => return Err(error),
                        },
                        None => None,
                    }
                } else {
                    None
                };
                if let Some((candidate, contact_trial)) = candidate {
                    let sufficient =
                        (1.0 - nonlinear.line_search.armijo_c * alpha) * ev.norm;
                    if candidate.norm <= threshold_j || candidate.norm <= sufficient {
                        temperature = trial;
                        ev = candidate;
                        applied = contact_trial;
                        break;
                    }
                }
                if rejected == nonlinear.line_search.max_backtracks {
                    // The line search evaluates its smallest trial last. When
                    // that trial is the field to the bit, the Newton step moves
                    // no free temperature: the field is at its floating-point
                    // resolution along the Newton direction, where a target
                    // below the residual's rounding floor cannot be met. So is
                    // a field whose residual is already what storing it in
                    // kelvin costs, though a last bit may still flip. Either
                    // field goes to the unchanged energy gate in finish_step.
                    at_resolution =
                        dofs.free().iter().all(|&vertex| {
                            trial[vertex].to_bits() == temperature[vertex].to_bits()
                        }) || ev.norm
                            <= self.endpoint_rounding_j(
                                &ev.system,
                                old,
                                &temperature,
                                dt_s,
                                &dofs,
                            )?;
                    if at_resolution {
                        break;
                    }
                    return Err(ConductionError::LineSearchFailed {
                        iteration: updates,
                        backtracks: rejected,
                        smallest_step: alpha,
                        residual: ev.norm,
                        threshold: threshold_j,
                    });
                }
                rejected += 1;
                backtracks = backtracks.checked_add(1)
                    .ok_or_else(|| invalid("nonlinear contact backtrack count overflow"))?;
                alpha *= nonlinear.line_search.shrink;
            }
            if !at_resolution {
                updates += 1;
            }
        }
    }

    /// The smallest free residual norm, in J, that stored temperatures can be
    /// held to. Each row costs `eps * sum |C| |T|` to store `T` in kelvin and
    /// `gamma * sum |C| |T - T_old|` to evaluate the storage change, plus `dt`
    /// times the heat row's own limit. Radiation adds rounding not counted here.
    pub(super) fn endpoint_rounding_j(
        &self,
        system: &AssembledSystem,
        old: &[f64],
        temperature: &[f64],
        dt: f64,
        dofs: &DofMap,
    ) -> Result<f64, ConductionError> {
        let rows: Vec<f64> = dofs
            .free()
            .iter()
            .map(|&vertex| {
                let (columns, entries) = self.capacity.row(vertex);
                let (mut stored, mut changed) = (0.0_f64, 0.0_f64);
                for (&column, &entry) in columns.iter().zip(entries) {
                    stored += entry.abs() * temperature[column].abs();
                    changed += entry.abs() * (temperature[column] - old[column]).abs();
                }
                let terms = (columns.len() as f64 + 3.0) * f64::EPSILON;
                f64::EPSILON * stored
                    + terms / (1.0 - terms) * changed
                    + dt * system.heat_row_rounding(vertex, temperature)
            })
            .collect();
        finite(norm2(&rows))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn evaluate_endpoint(
        &self, cx: &Cx<'_>, problem: ConductionProblem<'_>,
        interfaces: Option<&ThermalInterfaces>, old: &[f64], temperature: &[f64],
        dt: f64, dofs: &DofMap,
    ) -> Result<Evaluation, ConductionError> {
        poll(cx, 0)?;
        self.validate_capacity_temperature(cx, temperature)?;
        let system = assemble_operator_scaled_with_interfaces(cx, &self.mesh, problem.boundary,
            problem.material, problem.source, temperature, None, interfaces, problem.element_materials)?;
        let delta = temperature.iter().zip(old).map(|(t, old)| finite(t - old))
            .collect::<Result<Vec<_>, _>>()?;
        let mut storage = vec![0.0; temperature.len()];
        self.capacity.spmv(&delta, &mut storage);
        poll(cx, 0)?;
        let residual = dofs.free().iter().map(|&v|
            finite(storage[v] + dt * finite(system.heat_residual_row(v, temperature))?))
            .collect::<Result<Vec<_>, _>>()?;
        poll(cx, 0)?;
        let norm = finite(norm2(&residual))?;
        Ok(Evaluation { system, residual, norm })
    }
}

fn solve_direction(
    cx: &Cx<'_>, matrix: &Csr, picard: &Csr, rhs: &[f64],
    config: LinearConfig, iteration: usize,
    radiation: Option<(&crate::PointwiseRadiationAssembly, &DofMap, f64)>,
) -> Result<(Vec<f64>, f64, usize), ConductionError> {
    poll(cx, iteration)?;
    let mut scale = 0.0_f64;
    for &v in rhs {
        scale = scale.max(finite(v)?.abs());
    }
    if scale == 0.0 { return Ok((vec![0.0; rhs.len()], 0.0, 0)); }
    let normalized: Vec<_> = rhs.iter().map(|v| v / scale).collect();
    let op = RadiativeDirection::new(cx, CsrOp::general(matrix.clone()), radiation);
    let pre = spd_preconditioner(picard);
    let restart = config.restart.min(rhs.len()).min(64);
    let mut state = FgmresState::new(&normalized, restart);
    while state.rel_residual() >= config.tolerance && state.iters < config.max_iterations {
        poll(cx, state.iters)?;
        let before = state.iters;
        state.restart = restart.min(config.max_iterations - before);
        state.run(&op, &pre, &normalized, config.tolerance, 1);
        op.check()?;
        if state.iters == before { break; }
    }
    poll(cx, state.iters)?;
    let mut applied = vec![0.0; rhs.len()];
    op.apply(&state.x, &mut applied);
    op.check()?;
    let residual = normalized.iter().zip(applied).map(|(b, a)| finite(b - a))
        .collect::<Result<Vec<_>, _>>()?;
    let relative = finite(norm2(&residual) / norm2(&normalized))?;
    if relative >= config.tolerance {
        return Err(ConductionError::LinearSolveFailed { iteration,
            krylov_iterations: state.iters, true_relative_residual: relative,
            tolerance: config.tolerance });
    }
    let direction = state.x.iter().map(|v| finite(v * scale)).collect::<Result<_, _>>()?;
    Ok((direction, relative, state.iters))
}

#[cfg(feature = "component")]
pub(crate) struct NonlinearPattern {
    n: usize,
    pub(crate) indptr: Vec<usize>,
    pub(crate) indices: Vec<usize>,
    tet_slots: Vec<[[usize; 4]; 4]>,
    diag_slots: Vec<usize>,
    cap_slots: Vec<(usize, f64)>,
}

#[cfg(feature = "component")]
impl NonlinearPattern {
    pub(crate) fn build(mesh: &ConductionMesh, capacity: &Csr) -> Result<Self, ConductionError> {
        ThermalInterfaces::require_no_undeclared(mesh)?;
        let n = mesh.vertex_count();
        let tets = &mesh.complex().tets;
        let mut rows: Vec<Vec<usize>> = (0..n).map(|v| vec![v]).collect();
        for &tet in tets {
            for &va in &tet {
                let row = &mut rows[va as usize];
                for &vb in &tet {
                    row.push(vb as usize);
                }
            }
        }
        for r in 0..capacity.nrows() {
            let (cols, _) = capacity.row(r);
            rows[r].extend_from_slice(cols);
        }
        let mut indptr = Vec::with_capacity(n + 1);
        indptr.push(0);
        let mut indices = Vec::new();
        let mut diag_slots = vec![usize::MAX; n];
        for (r, row) in rows.iter_mut().enumerate() {
            row.sort_unstable();
            row.dedup();
            let base = indices.len();
            for (offset, &col) in row.iter().enumerate() {
                if col == r {
                    diag_slots[r] = base + offset;
                }
                indices.push(col);
            }
            indptr.push(indices.len());
        }
        let find_slot = |row: usize, col: usize| -> usize {
            let start = indptr[row];
            let end = indptr[row + 1];
            start
                + indices[start..end]
                    .binary_search(&col)
                    .expect("pattern contains every tet and capacity entry")
        };
        let mut tet_slots = Vec::with_capacity(tets.len());
        for &tet in tets {
            let mut slots = [[0usize; 4]; 4];
            for a in 0..4 {
                for b in 0..4 {
                    slots[a][b] = find_slot(tet[a] as usize, tet[b] as usize);
                }
            }
            tet_slots.push(slots);
        }
        let mut cap_slots = Vec::new();
        for r in 0..capacity.nrows() {
            let (cols, vals) = capacity.row(r);
            for (&col, &val) in cols.iter().zip(vals) {
                cap_slots.push((find_slot(r, col), val));
            }
        }
        Ok(Self {
            n,
            indptr,
            indices,
            tet_slots,
            diag_slots,
            cap_slots,
        })
    }
}

#[cfg(feature = "component")]
#[derive(Default)]
pub(crate) struct NonlinearScratch {
    temperature: Vec<f64>,
    trial: Vec<f64>,
    delta: Vec<f64>,
    storage: Vec<f64>,
    k_values: Vec<f64>,
    cand_k_values: Vec<f64>,
    j_values: Vec<f64>,
    full_values: Vec<f64>,
    picard_values: Vec<f64>,
    residual: Vec<f64>,
    cand_residual: Vec<f64>,
    rhs: Vec<f64>,
    direction: Vec<f64>,
    ilu_values: Vec<f64>,
    ilu_pos: Vec<usize>,
    jacobi_inv: Vec<f64>,
    fgmres_x: Vec<f64>,
    fgmres_applied: Vec<f64>,
    fgmres_res: Vec<f64>,
    fgmres_norm_rhs: Vec<f64>,
    fgmres_basis: Vec<f64>,
    fgmres_z_basis: Vec<f64>,
    fgmres_z: Vec<f64>,
    fgmres_w: Vec<f64>,
    fgmres_h: Vec<f64>,
    fgmres_cs: Vec<f64>,
    fgmres_sn: Vec<f64>,
    fgmres_g: Vec<f64>,
    fgmres_coeffs: Vec<f64>,
    cached_k_z_bits: Vec<u64>,
    cached_j_dt_bits: Option<u64>,
    cached_j_z_bits: Vec<u64>,
    cached_primal_dt_bits: Option<u64>,
    cached_primal_old_bits: Vec<u64>,
    cached_primal_inputs_bits: Vec<u64>,
    cached_primal_temp: Vec<f64>,
}

#[cfg(feature = "component")]
pub(crate) struct FastNonlinearStepSummary {
    pub(crate) stored_energy_change_j: f64,
    pub(crate) energy_residual_j: f64,
    pub(crate) relative_residual: f64,
    pub(crate) krylov_iterations: usize,
    pub(crate) generated_j_per_k: f64,
}

#[cfg(feature = "component")]
impl NonlinearScratch {
    fn ensure_sizes(&mut self, n: usize, nnz: usize, restart: usize) {
        for v in [
            &mut self.temperature,
            &mut self.trial,
            &mut self.delta,
            &mut self.storage,
            &mut self.residual,
            &mut self.cand_residual,
            &mut self.rhs,
            &mut self.direction,
            &mut self.jacobi_inv,
            &mut self.fgmres_x,
            &mut self.fgmres_applied,
            &mut self.fgmres_res,
            &mut self.fgmres_norm_rhs,
            &mut self.fgmres_z,
            &mut self.fgmres_w,
        ] {
            v.resize(n, 0.0);
        }
        for v in [
            &mut self.k_values,
            &mut self.cand_k_values,
            &mut self.j_values,
            &mut self.full_values,
            &mut self.picard_values,
            &mut self.ilu_values,
        ] {
            v.resize(nnz, 0.0);
        }
        self.ilu_pos.resize(n, usize::MAX);
        self.fgmres_basis.resize((restart + 1) * n, 0.0);
        self.fgmres_z_basis.resize(restart * n, 0.0);
        self.fgmres_h.resize((restart + 1) * restart, 0.0);
        self.fgmres_cs.resize(restart, 0.0);
        self.fgmres_sn.resize(restart, 0.0);
        self.fgmres_g.resize(restart + 1, 0.0);
        self.fgmres_coeffs.resize(restart, 0.0);
    }
}

#[cfg(feature = "component")]
fn csr_spmv_raw(indptr: &[usize], indices: &[usize], values: &[f64], x: &[f64], y: &mut [f64]) {
    let n = indptr.len() - 1;
    for row in 0..n {
        let start = indptr[row];
        let end = indptr[row + 1];
        let mut acc = 0.0_f64;
        for p in start..end {
            acc = values[p].mul_add(x[indices[p]], acc);
        }
        y[row] = acc;
    }
}

#[cfg(feature = "component")]
fn factor_ilu0_in_place(
    pattern: &NonlinearPattern,
    picard_values: &[f64],
    ilu_values: &mut [f64],
    ilu_pos: &mut [usize],
    jacobi_inv: &mut [f64],
) -> bool {
    let n = pattern.n;
    ilu_values.copy_from_slice(picard_values);
    ilu_pos.fill(usize::MAX);
    let mut ok = true;
    'outer: for i in 0..n {
        let start = pattern.indptr[i];
        let end = pattern.indptr[i + 1];
        for p in start..end {
            if !ilu_values[p].is_finite() {
                ok = false;
                break 'outer;
            }
            ilu_pos[pattern.indices[p]] = p;
        }
        for p in start..end {
            let k = pattern.indices[p];
            if k >= i {
                break;
            }
            let dk = pattern.diag_slots[k];
            let piv = ilu_values[dk];
            if piv == 0.0 || !piv.is_finite() {
                ok = false;
                break 'outer;
            }
            let multiplier = ilu_values[p] / piv;
            if !multiplier.is_finite() {
                ok = false;
                break 'outer;
            }
            ilu_values[p] = multiplier;
            for q in dk + 1..pattern.indptr[k + 1] {
                let target = ilu_pos[pattern.indices[q]];
                if target >= start && target < end {
                    let updated = (-multiplier).mul_add(ilu_values[q], ilu_values[target]);
                    if !updated.is_finite() {
                        ok = false;
                        break 'outer;
                    }
                    ilu_values[target] = updated;
                }
            }
        }
        let di = pattern.diag_slots[i];
        if ilu_values[di] == 0.0 || !ilu_values[di].is_finite() {
            ok = false;
            break 'outer;
        }
    }
    if !ok {
        for i in 0..n {
            let d = picard_values[pattern.diag_slots[i]];
            jacobi_inv[i] = if d != 0.0 && d.is_finite() { 1.0 / d } else { 1.0 };
        }
    }
    ok
}

#[cfg(feature = "component")]
fn apply_precond_in_place(
    pattern: &NonlinearPattern,
    use_ilu: bool,
    ilu_values: &[f64],
    jacobi_inv: &[f64],
    r: &[f64],
    out: &mut [f64],
) {
    let n = pattern.n;
    if !use_ilu {
        for i in 0..n {
            out[i] = jacobi_inv[i] * r[i];
        }
        return;
    }
    out.copy_from_slice(r);
    for i in 0..n {
        let mut value = out[i];
        let start = pattern.indptr[i];
        let end = pattern.indptr[i + 1];
        for p in start..end {
            let col = pattern.indices[p];
            if col >= i {
                break;
            }
            value = (-ilu_values[p]).mul_add(out[col], value);
        }
        out[i] = value;
    }
    for i in (0..n).rev() {
        let mut value = out[i];
        let start = pattern.indptr[i];
        let end = pattern.indptr[i + 1];
        let mut diag = 1.0;
        for p in start..end {
            let col = pattern.indices[p];
            if col < i {
                continue;
            }
            if col == i {
                diag = ilu_values[p];
            } else {
                value = (-ilu_values[p]).mul_add(out[col], value);
            }
        }
        out[i] = value / diag;
    }
}

#[cfg(feature = "component")]
fn solve_direction_in_place(
    cx: &Cx<'_>,
    pattern: &NonlinearPattern,
    scratch: &mut NonlinearScratch,
    config: LinearConfig,
    iteration: usize,
) -> Result<(f64, usize), ConductionError> {
    poll(cx, iteration)?;
    let n = pattern.n;
    let mut scale = 0.0_f64;
    for &v in &scratch.rhs {
        scale = scale.max(finite(v)?.abs());
    }
    if scale == 0.0 {
        scratch.direction.fill(0.0);
        return Ok((0.0, 0));
    }
    for i in 0..n {
        scratch.fgmres_norm_rhs[i] = scratch.rhs[i] / scale;
    }
    let bnorm = norm2(&scratch.fgmres_norm_rhs);
    let bnorm_denom = if bnorm == 0.0 { 1.0 } else { bnorm };
    let use_ilu = factor_ilu0_in_place(
        pattern,
        &scratch.picard_values,
        &mut scratch.ilu_values,
        &mut scratch.ilu_pos,
        &mut scratch.jacobi_inv,
    );
    let restart_cap = config.restart.min(n).min(64);
    scratch.fgmres_x.fill(0.0);
    let mut iters = 0usize;
    let mut rel = if scratch.fgmres_norm_rhs.iter().all(|&v| v == 0.0) {
        0.0
    } else {
        1.0
    };

    while rel >= config.tolerance && iters < config.max_iterations {
        poll(cx, iters)?;
        let before = iters;
        let m = restart_cap.min(config.max_iterations - before);
        csr_spmv_raw(
            &pattern.indptr,
            &pattern.indices,
            &scratch.full_values,
            &scratch.fgmres_x,
            &mut scratch.fgmres_applied,
        );
        for i in 0..n {
            scratch.fgmres_res[i] = scratch.fgmres_norm_rhs[i] - scratch.fgmres_applied[i];
        }
        let beta = norm2(&scratch.fgmres_res);
        rel = beta / bnorm_denom;
        if rel < config.tolerance || !beta.is_finite() || beta == 0.0 {
            break;
        }
        for i in 0..n {
            scratch.fgmres_basis[i] = scratch.fgmres_res[i] / beta;
        }
        scratch.fgmres_h[..(m + 1) * m].fill(0.0);
        scratch.fgmres_cs[..m].fill(0.0);
        scratch.fgmres_sn[..m].fill(0.0);
        scratch.fgmres_g[..=m].fill(0.0);
        scratch.fgmres_g[0] = beta;
        let mut columns = 0usize;
        let mut broken = false;
        for column in 0..m {
            poll(cx, iters)?;
            apply_precond_in_place(
                pattern,
                use_ilu,
                &scratch.ilu_values,
                &scratch.jacobi_inv,
                &scratch.fgmres_basis[column * n..(column + 1) * n],
                &mut scratch.fgmres_z,
            );
            if scratch.fgmres_z.iter().any(|v| !v.is_finite()) {
                broken = true;
                break;
            }
            csr_spmv_raw(
                &pattern.indptr,
                &pattern.indices,
                &scratch.full_values,
                &scratch.fgmres_z,
                &mut scratch.fgmres_w,
            );
            for row in 0..=column {
                let basis_row = &scratch.fgmres_basis[row * n..(row + 1) * n];
                let mut coeff = 0.0_f64;
                for i in 0..n {
                    coeff = basis_row[i].mul_add(scratch.fgmres_w[i], coeff);
                }
                scratch.fgmres_h[row * m + column] = coeff;
                for i in 0..n {
                    scratch.fgmres_w[i] = coeff.mul_add(-basis_row[i], scratch.fgmres_w[i]);
                }
            }
            let next_norm = norm2(&scratch.fgmres_w);
            scratch.fgmres_h[(column + 1) * m + column] = next_norm;
            for row in 0..column {
                let upper = scratch.fgmres_h[row * m + column];
                let lower = scratch.fgmres_h[(row + 1) * m + column];
                let c = scratch.fgmres_cs[row];
                let s = scratch.fgmres_sn[row];
                scratch.fgmres_h[row * m + column] = c.mul_add(upper, s * lower);
                scratch.fgmres_h[(row + 1) * m + column] = (-s).mul_add(upper, c * lower);
            }
            let diagonal = scratch.fgmres_h[column * m + column];
            let denominator = fs_math::det::hypot(diagonal, next_norm);
            if !denominator.is_finite() || denominator == 0.0 {
                broken = true;
                break;
            }
            let c = diagonal / denominator;
            let s = next_norm / denominator;
            scratch.fgmres_cs[column] = c;
            scratch.fgmres_sn[column] = s;
            scratch.fgmres_h[column * m + column] = denominator;
            scratch.fgmres_h[(column + 1) * m + column] = 0.0;
            scratch.fgmres_g[column + 1] = -s * scratch.fgmres_g[column];
            scratch.fgmres_g[column] *= c;
            scratch.fgmres_z_basis[column * n..(column + 1) * n]
                .copy_from_slice(&scratch.fgmres_z);
            columns = column + 1;
            iters += 1;
            if next_norm == 0.0 || scratch.fgmres_g[column + 1].abs() / bnorm_denom < config.tolerance
            {
                break;
            }
            let next_col = &mut scratch.fgmres_basis[(column + 1) * n..(column + 2) * n];
            for i in 0..n {
                next_col[i] = scratch.fgmres_w[i] / next_norm;
            }
        }
        if broken || columns == 0 {
            break;
        }
        for row in (0..columns).rev() {
            let mut value = scratch.fgmres_g[row];
            for column in (row + 1)..columns {
                value = scratch.fgmres_h[row * m + column]
                    .mul_add(-scratch.fgmres_coeffs[column], value);
            }
            let diagonal = scratch.fgmres_h[row * m + row];
            if !diagonal.is_finite() || diagonal == 0.0 {
                broken = true;
                break;
            }
            scratch.fgmres_coeffs[row] = value / diagonal;
        }
        if broken {
            break;
        }
        for col in 0..columns {
            let coeff = scratch.fgmres_coeffs[col];
            let z_col = &scratch.fgmres_z_basis[col * n..(col + 1) * n];
            for i in 0..n {
                scratch.fgmres_x[i] = coeff.mul_add(z_col[i], scratch.fgmres_x[i]);
            }
        }
        csr_spmv_raw(
            &pattern.indptr,
            &pattern.indices,
            &scratch.full_values,
            &scratch.fgmres_x,
            &mut scratch.fgmres_applied,
        );
        for i in 0..n {
            scratch.fgmres_res[i] = scratch.fgmres_norm_rhs[i] - scratch.fgmres_applied[i];
        }
        rel = norm2(&scratch.fgmres_res) / bnorm_denom;
        if iters == before {
            break;
        }
    }
    poll(cx, iters)?;
    csr_spmv_raw(
        &pattern.indptr,
        &pattern.indices,
        &scratch.full_values,
        &scratch.fgmres_x,
        &mut scratch.fgmres_applied,
    );
    for i in 0..n {
        scratch.fgmres_res[i] = finite(scratch.fgmres_norm_rhs[i] - scratch.fgmres_applied[i])?;
    }
    let relative = finite(norm2(&scratch.fgmres_res) / norm2(&scratch.fgmres_norm_rhs))?;
    if relative >= config.tolerance {
        return Err(ConductionError::LinearSolveFailed {
            iteration,
            krylov_iterations: iters,
            true_relative_residual: relative,
            tolerance: config.tolerance,
        });
    }
    for i in 0..n {
        scratch.direction[i] = finite(scratch.fgmres_x[i] * scale)?;
    }
    Ok((relative, iters))
}

#[cfg(feature = "component")]
impl BackwardEuler<'_> {
    /// Allocation-free warm-step twin of [`Self::advance_nonlinear`] for pure-Neumann,
    /// zero-source, unsheeted component bodies with pre-assembled port loads.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn advance_nonlinear_pure_neumann_into(
        &self,
        cx: &Cx<'_>,
        problem: ConductionProblem<'_>,
        pattern: &NonlinearPattern,
        old: &[f64],
        load: &[f64],
        neumann_out_w: f64,
        dt_s: f64,
        config: StepConfig,
        nonlinear: NonlinearStepConfig,
        scratch: &mut NonlinearScratch,
        out_temperature: &mut Vec<f64>,
    ) -> Result<FastNonlinearStepSummary, ConductionError> {
        use crate::assemble::{
            ASSEMBLY_TILE, checked_element_conductivity, conductivity_model, element_gradient,
            element_stiffness, element_weak_load,
        };
        use crate::transient::enthalpy::entropy::body_generation_pattern_j_k;

        poll(cx, 0)?;
        nonlinear.validate()?;
        if config.linear.restart == 0 {
            return Err(invalid(
                "nonlinear endpoint requires a positive FGMRES restart",
            ));
        }
        if !std::ptr::eq(
            std::ptr::from_ref::<ConductionMesh>(&self.mesh),
            std::ptr::from_ref(problem.mesh),
        ) {
            return Err(invalid(
                "capacity and spatial problem must use the same mesh",
            ));
        }
        if !(dt_s.is_finite()
            && dt_s > 0.0
            && config.energy_tolerance_j.is_finite()
            && config.energy_tolerance_j > 0.0
            && config.linear.tolerance.is_finite()
            && config.linear.tolerance > 0.0
            && config.linear.tolerance < 1.0
            && config.linear.max_iterations > 0)
        {
            return Err(invalid(
                "positive finite step, energy tolerance and Krylov budget required",
            ));
        }
        let n = self.mesh.vertex_count();
        if old.len() != n {
            return Err(ConductionError::FieldLength {
                field: "previous temperature",
                expected: n,
                found: old.len(),
            });
        }
        for (i, &t) in old.iter().enumerate() {
            if i % 512 == 0 {
                poll(cx, i)?;
            }
            finite(t)?;
        }
        self.validate_capacity_temperature(cx, old)?;
        if let Some(materials) = problem.element_materials {
            materials.validate_for(&self.mesh)?;
        }

        let restart_cap = config.linear.restart.min(n).min(64);
        scratch.ensure_sizes(n, pattern.indices.len(), restart_cap);
        scratch.temperature.copy_from_slice(old);

        let eval_into = |temperature: &[f64],
                         k_values: &mut [f64],
                         delta: &mut [f64],
                         storage: &mut [f64],
                         residual: &mut [f64]|
         -> Result<f64, ConductionError> {
            poll(cx, 0)?;
            self.validate_capacity_temperature(cx, temperature)?;
            k_values.fill(0.0);
            let ne = self.mesh.element_count();
            let mut start = 0usize;
            while start < ne {
                cx.checkpoint().map_err(|_| ConductionError::Cancelled {
                    stage: "assemble-elements",
                    at: start,
                })?;
                let end = (start + ASSEMBLY_TILE).min(ne);
                for e in start..end {
                    let model = conductivity_model(problem.material, problem.element_materials, e)?;
                    let k = checked_element_conductivity(
                        Some(cx),
                        &self.mesh,
                        e,
                        model,
                        temperature,
                        false,
                    )?
                    .tensor;
                    let ke = element_stiffness(&self.mesh, e, &k);
                    let slots = &pattern.tet_slots[e];
                    for a in 0..4 {
                        for b in 0..4 {
                            k_values[slots[a][b]] += ke[a][b];
                        }
                    }
                }
                start = end;
            }
            let t_ref = temperature.first().copied().unwrap_or(0.0);
            crate::require_finite("assembly temperature reference", t_ref)?;
            for i in 0..n {
                delta[i] = finite(temperature[i] - old[i])?;
            }
            self.capacity.spmv(delta, storage);
            poll(cx, 0)?;
            for v in 0..n {
                let row_start = pattern.indptr[v];
                let row_end = pattern.indptr[v + 1];
                let mut transport = 0.0_f64;
                for p in row_start..row_end {
                    transport += k_values[p] * (temperature[pattern.indices[p]] - t_ref);
                }
                let heat_res = transport - load[v];
                residual[v] = finite(storage[v] + dt_s * finite(heat_res)?)?;
            }
            poll(cx, 0)?;
            finite(norm2(residual))
        };

        scratch.cached_k_z_bits.clear();
        scratch.cached_j_dt_bits = None;
        scratch.cached_j_z_bits.clear();
        let mut ev_norm = eval_into(
            &scratch.temperature,
            &mut scratch.k_values,
            &mut scratch.delta,
            &mut scratch.storage,
            &mut scratch.residual,
        )?;
        let initial_residual_j = ev_norm;
        let threshold_j =
            finite(nonlinear.residual_atol_j + nonlinear.residual_rtol * initial_residual_j)?;
        let mut updates = 0usize;
        let mut work = 0usize;
        let mut worst_linear_residual = 0.0_f64;

        loop {
            poll(cx, updates)?;
            if ev_norm <= threshold_j {
                crate::transient::validate_material_temperature(
                    cx,
                    problem,
                    self,
                    &scratch.temperature,
                )?;
                for i in 0..n {
                    scratch.delta[i] = scratch.temperature[i] - old[i];
                }
                self.capacity.spmv(&scratch.delta, &mut scratch.storage);
                poll(cx, 0)?;
                let stored_energy_change_j = sum(scratch.storage.iter().copied())?;
                let net = finite(-neumann_out_w)?;
                let energy_residual_j = finite(stored_energy_change_j - dt_s * net)?;
                if energy_residual_j.abs() > config.energy_tolerance_j {
                    return Err(invalid(&format!(
                        "transient energy residual {energy_residual_j} J exceeds {} J",
                        config.energy_tolerance_j
                    )));
                }
                let generated_j_per_k = body_generation_pattern_j_k(
                    cx,
                    &pattern.indptr,
                    &pattern.indices,
                    &scratch.k_values,
                    &scratch.temperature,
                    dt_s,
                )?;
                poll(cx, work)?;
                out_temperature.clear();
                out_temperature.extend_from_slice(&scratch.temperature);
                return Ok(FastNonlinearStepSummary {
                    stored_energy_change_j,
                    energy_residual_j,
                    relative_residual: worst_linear_residual,
                    krylov_iterations: work,
                    generated_j_per_k,
                });
            }
            if updates == nonlinear.max_iterations {
                return Err(ConductionError::NotConverged {
                    iterations: updates,
                    residual: ev_norm,
                    threshold: threshold_j,
                });
            }
            if work == config.linear.max_iterations {
                return Err(ConductionError::LinearSolveFailed {
                    iteration: updates,
                    krylov_iterations: work,
                    true_relative_residual: 1.0,
                    tolerance: config.linear.tolerance,
                });
            }
            // Assemble Jacobian J(T) into scratch.j_values.
            scratch.j_values.fill(0.0);
            let ne = self.mesh.element_count();
            let mut start = 0usize;
            while start < ne {
                cx.checkpoint().map_err(|_| ConductionError::Cancelled {
                    stage: "assemble-jacobian",
                    at: start,
                })?;
                let end = (start + ASSEMBLY_TILE).min(ne);
                for e in start..end {
                    let model = conductivity_model(problem.material, problem.element_materials, e)?;
                    let moments = checked_element_conductivity(
                        Some(cx),
                        &self.mesh,
                        e,
                        model,
                        &scratch.temperature,
                        true,
                    )?;
                    let ke = element_stiffness(&self.mesh, e, &moments.tensor);
                    let slots = &pattern.tet_slots[e];
                    for a in 0..4 {
                        for b in 0..4 {
                            scratch.j_values[slots[a][b]] += ke[a][b];
                        }
                    }
                    if moments.derivatives == [[[0.0; 3]; 3]; 4] {
                        continue;
                    }
                    let grad_t = element_gradient(&self.mesh, e, &scratch.temperature);
                    let mut kpg = [[0.0f64; 3]; 4];
                    for (column, kp) in kpg.iter_mut().zip(moments.derivatives) {
                        for (i, value) in column.iter_mut().enumerate() {
                            *value = kp[i][0].mul_add(
                                grad_t[0],
                                kp[i][1].mul_add(grad_t[1], kp[i][2] * grad_t[2]),
                            );
                        }
                    }
                    for c in 0..4 {
                        let column = element_weak_load(&self.mesh, e, kpg[c]);
                        for a in 0..4 {
                            scratch.j_values[slots[a][c]] += column[a];
                        }
                    }
                }
                start = end;
            }
            for p in 0..pattern.indices.len() {
                scratch.full_values[p] = dt_s * scratch.j_values[p];
                scratch.picard_values[p] = dt_s * scratch.k_values[p];
            }
            for &(slot, cap) in &pattern.cap_slots {
                scratch.full_values[slot] = cap + scratch.full_values[slot];
                scratch.picard_values[slot] = cap + scratch.picard_values[slot];
            }
            for i in 0..n {
                scratch.rhs[i] = -scratch.residual[i];
            }
            let remaining = LinearConfig {
                max_iterations: config.linear.max_iterations - work,
                ..config.linear
            };
            let (relative, iters) =
                solve_direction_in_place(cx, pattern, scratch, remaining, updates)?;
            work += iters;
            worst_linear_residual = worst_linear_residual.max(relative);

            let mut alpha = 1.0_f64;
            let mut rejected = 0usize;
            loop {
                poll(cx, updates)?;
                for i in 0..n {
                    if i % 512 == 0 {
                        poll(cx, i)?;
                    }
                    scratch.trial[i] = scratch.temperature[i] + alpha * scratch.direction[i];
                }
                let candidate = if scratch.trial.iter().all(|t| t.is_finite()) {
                    match eval_into(
                        &scratch.trial,
                        &mut scratch.cand_k_values,
                        &mut scratch.delta,
                        &mut scratch.storage,
                        &mut scratch.cand_residual,
                    ) {
                        Ok(norm) => Some(norm),
                        Err(ConductionError::OutsideTemperatureSpan { .. }) => None,
                        Err(error) => return Err(error),
                    }
                } else {
                    None
                };
                if let Some(cand_norm) = candidate {
                    let sufficient = (1.0 - nonlinear.line_search.armijo_c * alpha) * ev_norm;
                    if cand_norm <= threshold_j || cand_norm <= sufficient {
                        core::mem::swap(&mut scratch.temperature, &mut scratch.trial);
                        core::mem::swap(&mut scratch.k_values, &mut scratch.cand_k_values);
                        core::mem::swap(&mut scratch.residual, &mut scratch.cand_residual);
                        ev_norm = cand_norm;
                        break;
                    }
                }
                if rejected == nonlinear.line_search.max_backtracks {
                    return Err(ConductionError::LineSearchFailed {
                        iteration: updates,
                        backtracks: rejected,
                        smallest_step: alpha,
                        residual: ev_norm,
                        threshold: threshold_j,
                    });
                }
                rejected += 1;
                alpha *= nonlinear.line_search.shrink;
            }
            updates += 1;
        }
    }

    /// Allocation-free pure-Neumann nonlinear stage residual `C (z - old) + dt (K(z)(z - z_ref) - load)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_residual_nonlinear_pattern_into(
        &self,
        cx: &Cx<'_>,
        problem: ConductionProblem<'_>,
        pattern: &NonlinearPattern,
        old: &[f64],
        z: &[f64],
        dt_s: f64,
        config: StepConfig,
        load: &[f64],
        scratch: &mut NonlinearScratch,
        out_r: &mut [f64],
    ) -> Result<(), ConductionError> {
        use crate::assemble::{
            ASSEMBLY_TILE, checked_element_conductivity, conductivity_model, element_stiffness,
        };
        let n = self.mesh.vertex_count();
        if out_r.len() != n {
            return Err(invalid("a residual needs one entry per vertex"));
        }
        self.admit_pure_neumann_stage(cx, problem, old, z, dt_s, config)?;
        self.validate_capacity_temperature(cx, z)?;

        scratch.cached_k_z_bits.clear();
        scratch.k_values.resize(pattern.indices.len(), 0.0);
        scratch.k_values.fill(0.0);
        let ne = self.mesh.element_count();
        let mut start = 0usize;
        while start < ne {
            cx.checkpoint().map_err(|_| ConductionError::Cancelled {
                stage: "assemble-elements",
                at: start,
            })?;
            let end = (start + ASSEMBLY_TILE).min(ne);
            for e in start..end {
                let model = conductivity_model(problem.material, problem.element_materials, e)?;
                let k = checked_element_conductivity(Some(cx), &self.mesh, e, model, z, false)?
                    .tensor;
                let ke = element_stiffness(&self.mesh, e, &k);
                let slots = &pattern.tet_slots[e];
                for a in 0..4 {
                    for b in 0..4 {
                        scratch.k_values[slots[a][b]] += ke[a][b];
                    }
                }
            }
            start = end;
        }
        scratch.cached_k_z_bits.clear();
        scratch
            .cached_k_z_bits
            .extend(z.iter().map(|v| v.to_bits()));

        let t_ref = z.first().copied().unwrap_or(0.0);
        crate::require_finite("assembly temperature reference", t_ref)?;
        scratch.delta.clear();
        scratch
            .delta
            .reserve(n.saturating_sub(scratch.delta.capacity()));
        for (&t, &o) in z.iter().zip(old) {
            scratch.delta.push(finite(t - o)?);
        }
        scratch.storage.resize(n, 0.0);
        self.capacity.spmv(&scratch.delta, &mut scratch.storage);
        poll(cx, 0)?;
        for (v, out) in out_r.iter_mut().enumerate() {
            let row_start = pattern.indptr[v];
            let row_end = pattern.indptr[v + 1];
            let mut transport = 0.0_f64;
            for p in row_start..row_end {
                transport += scratch.k_values[p] * (z[pattern.indices[p]] - t_ref);
            }
            let heat_row = finite(transport - load[v])?;
            *out = finite(scratch.storage[v] + dt_s * heat_row)?;
        }
        poll(cx, 0)?;
        Ok(())
    }

    /// Allocation-free pure-Neumann nonlinear stage Jacobian matvec `(C + dt J(z)) v`
    /// or `(C + dt J(z))^T v`, caching `(dt_s, z)` in `scratch` across Krylov iterations.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_jacobian_apply_nonlinear_pattern_into(
        &self,
        cx: &Cx<'_>,
        problem: ConductionProblem<'_>,
        pattern: &NonlinearPattern,
        z: &[f64],
        dt_s: f64,
        transpose: bool,
        v: &[f64],
        out: &mut [f64],
        scratch: &mut NonlinearScratch,
    ) -> Result<(), ConductionError> {
        use crate::assemble::{
            ASSEMBLY_TILE, checked_element_conductivity, conductivity_model, element_gradient,
            element_stiffness, element_weak_load,
        };
        let n = self.mesh.vertex_count();
        if z.len() != n || v.len() != n || out.len() != n {
            return Err(invalid(
                "a stage direction and its product need one entry per vertex",
            ));
        }
        if !dt_s.is_finite() {
            return Err(invalid("stage Jacobian requires a finite step"));
        }
        poll(cx, 0)?;
        let dt_bits = dt_s.to_bits();
        let hit = scratch.cached_j_dt_bits == Some(dt_bits)
            && scratch.cached_j_z_bits.len() == n
            && scratch
                .cached_j_z_bits
                .iter()
                .zip(z)
                .all(|(&saved, value)| saved == value.to_bits());
        if !hit {
            if let Some(materials) = problem.element_materials {
                materials.validate_for(&self.mesh)?;
            }
            scratch.cached_j_dt_bits = None;
            scratch.cached_j_z_bits.clear();
            scratch.j_values.resize(pattern.indices.len(), 0.0);
            scratch.j_values.fill(0.0);
            let ne = self.mesh.element_count();
            let mut start = 0usize;
            while start < ne {
                cx.checkpoint().map_err(|_| ConductionError::Cancelled {
                    stage: "assemble-jacobian",
                    at: start,
                })?;
                let end = (start + ASSEMBLY_TILE).min(ne);
                for e in start..end {
                    let model = conductivity_model(problem.material, problem.element_materials, e)?;
                    let moments =
                        checked_element_conductivity(Some(cx), &self.mesh, e, model, z, true)?;
                    let ke = element_stiffness(&self.mesh, e, &moments.tensor);
                    let slots = &pattern.tet_slots[e];
                    for a in 0..4 {
                        for b in 0..4 {
                            scratch.j_values[slots[a][b]] += ke[a][b];
                        }
                    }
                    if moments.derivatives == [[[0.0; 3]; 3]; 4] {
                        continue;
                    }
                    let grad_t = element_gradient(&self.mesh, e, z);
                    let mut kpg = [[0.0f64; 3]; 4];
                    for (column, kp) in kpg.iter_mut().zip(moments.derivatives) {
                        for (i, value) in column.iter_mut().enumerate() {
                            *value = kp[i][0].mul_add(
                                grad_t[0],
                                kp[i][1].mul_add(grad_t[1], kp[i][2] * grad_t[2]),
                            );
                        }
                    }
                    for c in 0..4 {
                        let column = element_weak_load(&self.mesh, e, kpg[c]);
                        for a in 0..4 {
                            scratch.j_values[slots[a][c]] += column[a];
                        }
                    }
                }
                start = end;
            }
            scratch.full_values.resize(pattern.indices.len(), 0.0);
            for p in 0..pattern.indices.len() {
                scratch.full_values[p] = dt_s * scratch.j_values[p];
            }
            for &(slot, cap) in &pattern.cap_slots {
                scratch.full_values[slot] = cap + scratch.full_values[slot];
            }
            scratch.cached_j_dt_bits = Some(dt_bits);
            scratch.cached_j_z_bits.clear();
            scratch
                .cached_j_z_bits
                .extend(z.iter().map(|val| val.to_bits()));
        }
        if !transpose {
            csr_spmv_raw(
                &pattern.indptr,
                &pattern.indices,
                &scratch.full_values,
                v,
                out,
            );
        } else {
            out.fill(0.0);
            for row in 0..n {
                let start = pattern.indptr[row];
                let end = pattern.indptr[row + 1];
                let vr = v[row];
                for p in start..end {
                    out[pattern.indices[p]] = scratch.full_values[p].mul_add(vr, out[pattern.indices[p]]);
                }
            }
        }
        for (i, &val) in out.iter().enumerate() {
            if i % 512 == 0 {
                poll(cx, i)?;
            }
            finite(val)?;
        }
        poll(cx, n)?;
        Ok(())
    }

    /// Allocation-free pure-Neumann nonlinear entropy generation at accepted endpoint `z`,
    /// reusing `scratch.k_values` when `z` matches the last residual evaluation.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_entropy_nonlinear_pattern_into(
        &self,
        cx: &Cx<'_>,
        problem: ConductionProblem<'_>,
        pattern: &NonlinearPattern,
        z: &[f64],
        dt_s: f64,
        scratch: &mut NonlinearScratch,
    ) -> Result<f64, ConductionError> {
        use crate::assemble::{
            ASSEMBLY_TILE, checked_element_conductivity, conductivity_model, element_stiffness,
        };
        use crate::transient::enthalpy::entropy::body_generation_pattern_j_k;

        let n = self.mesh.vertex_count();
        let hit = scratch.cached_k_z_bits.len() == n
            && scratch
                .cached_k_z_bits
                .iter()
                .zip(z)
                .all(|(&saved, value)| saved == value.to_bits());
        if !hit {
            scratch.cached_k_z_bits.clear();
            scratch.k_values.resize(pattern.indices.len(), 0.0);
            scratch.k_values.fill(0.0);
            let ne = self.mesh.element_count();
            let mut start = 0usize;
            while start < ne {
                cx.checkpoint().map_err(|_| ConductionError::Cancelled {
                    stage: "assemble-elements",
                    at: start,
                })?;
                let end = (start + ASSEMBLY_TILE).min(ne);
                for e in start..end {
                    let model = conductivity_model(problem.material, problem.element_materials, e)?;
                    let k =
                        checked_element_conductivity(Some(cx), &self.mesh, e, model, z, false)?
                            .tensor;
                    let ke = element_stiffness(&self.mesh, e, &k);
                    let slots = &pattern.tet_slots[e];
                    for a in 0..4 {
                        for b in 0..4 {
                            scratch.k_values[slots[a][b]] += ke[a][b];
                        }
                    }
                }
                start = end;
            }
            scratch.cached_k_z_bits.clear();
            scratch
                .cached_k_z_bits
                .extend(z.iter().map(|val| val.to_bits()));
        }
        body_generation_pattern_j_k(
            cx,
            &pattern.indptr,
            &pattern.indices,
            &scratch.k_values,
            z,
            dt_s,
        )
    }

    /// Allocation-free pure-Neumann nonlinear JVP solving `(C/dt + J(T_new)) dT = d_load`
    /// at the converged endpoint for `(old, dt_s, inputs)`. Returns `Ok(false)` when a
    /// material kink/endpoint is hit so the caller falls back verbatim to `response_for`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn jvp_nonlinear_pure_neumann_into(
        &self,
        cx: &Cx<'_>,
        problem: ConductionProblem<'_>,
        pattern: &NonlinearPattern,
        old: &[f64],
        inputs: &[f64],
        load: &[f64],
        neumann_out_w: f64,
        d_load: &[f64],
        dt_s: f64,
        config: StepConfig,
        nonlinear: NonlinearStepConfig,
        scratch: &mut NonlinearScratch,
        out_d_temperature: &mut Vec<f64>,
    ) -> Result<bool, ConductionError> {
        use crate::assemble::{
            ASSEMBLY_TILE, checked_element_conductivity, conductivity_model, element_gradient,
            element_stiffness, element_weak_load,
        };
        poll(cx, 0)?;
        let n = self.mesh.vertex_count();
        let inv_dt = finite(1.0 / dt_s)?;
        let dt_bits = dt_s.to_bits();
        let primal_hit = scratch.cached_primal_dt_bits == Some(dt_bits)
            && scratch.cached_primal_temp.len() == n
            && scratch.cached_primal_old_bits.len() == old.len()
            && scratch.cached_primal_inputs_bits.len() == inputs.len()
            && scratch
                .cached_primal_old_bits
                .iter()
                .zip(old)
                .all(|(&s, v)| s == v.to_bits())
            && scratch
                .cached_primal_inputs_bits
                .iter()
                .zip(inputs)
                .all(|(&s, v)| s == v.to_bits());
        if !primal_hit {
            scratch.cached_primal_dt_bits = None;
            scratch.cached_primal_old_bits.clear();
            scratch.cached_primal_inputs_bits.clear();
            let mut tmp = core::mem::take(&mut scratch.cached_primal_temp);
            let res = self.advance_nonlinear_pure_neumann_into(
                cx,
                problem,
                pattern,
                old,
                load,
                neumann_out_w,
                dt_s,
                config,
                nonlinear,
                scratch,
                &mut tmp,
            );
            scratch.cached_primal_temp = tmp;
            res?;
            scratch.cached_primal_dt_bits = Some(dt_bits);
            scratch.cached_primal_old_bits.clear();
            scratch
                .cached_primal_old_bits
                .extend(old.iter().map(|v| v.to_bits()));
            scratch.cached_primal_inputs_bits.clear();
            scratch
                .cached_primal_inputs_bits
                .extend(inputs.iter().map(|v| v.to_bits()));
        }
        // Check smoothness before taking the fast path so kink/endpoint refusals stay verbatim.
        let ne = self.mesh.element_count();
        for e in 0..ne {
            if e % ASSEMBLY_TILE == 0 {
                poll(cx, e)?;
            }
            let model = conductivity_model(problem.material, problem.element_materials, e)?;
            let nodal = self.mesh.complex().tets[e]
                .map(|v| scratch.cached_primal_temp[v as usize]);
            if !model.p1_is_smooth(nodal)? {
                return Ok(false);
            }
        }
        let restart_cap = config.linear.restart.min(n).min(64);
        // Invalidate cached stage matrices before overwriting k_values/j_values/full_values.
        scratch.cached_j_dt_bits = None;
        scratch.cached_j_z_bits.clear();
        scratch.cached_k_z_bits.clear();
        scratch.ensure_sizes(n, pattern.indices.len(), restart_cap);
        scratch.j_values.fill(0.0);
        scratch.k_values.fill(0.0);
        let mut start = 0usize;
        while start < ne {
            cx.checkpoint().map_err(|_| ConductionError::Cancelled {
                stage: "assemble-jacobian",
                at: start,
            })?;
            let end = (start + ASSEMBLY_TILE).min(ne);
            for e in start..end {
                let model = conductivity_model(problem.material, problem.element_materials, e)?;
                let moments = checked_element_conductivity(
                    Some(cx),
                    &self.mesh,
                    e,
                    model,
                    &scratch.cached_primal_temp,
                    true,
                )?;
                let ke = element_stiffness(&self.mesh, e, &moments.tensor);
                let slots = &pattern.tet_slots[e];
                for a in 0..4 {
                    for b in 0..4 {
                        scratch.k_values[slots[a][b]] += ke[a][b];
                        scratch.j_values[slots[a][b]] += ke[a][b];
                    }
                }
                if moments.derivatives == [[[0.0; 3]; 3]; 4] {
                    continue;
                }
                let grad_t = element_gradient(&self.mesh, e, &scratch.cached_primal_temp);
                let mut kpg = [[0.0f64; 3]; 4];
                for (column, kp) in kpg.iter_mut().zip(moments.derivatives) {
                    for (i, value) in column.iter_mut().enumerate() {
                        *value = kp[i][0].mul_add(
                            grad_t[0],
                            kp[i][1].mul_add(grad_t[1], kp[i][2] * grad_t[2]),
                        );
                    }
                }
                for c in 0..4 {
                    let column = element_weak_load(&self.mesh, e, kpg[c]);
                    for a in 0..4 {
                        scratch.j_values[slots[a][c]] += column[a];
                    }
                }
            }
            start = end;
        }
        for p in 0..pattern.indices.len() {
            scratch.full_values[p] = scratch.j_values[p];
            scratch.picard_values[p] = scratch.k_values[p];
        }
        for &(slot, cap) in &pattern.cap_slots {
            scratch.full_values[slot] = inv_dt * cap + scratch.full_values[slot];
            scratch.picard_values[slot] = inv_dt * cap + scratch.picard_values[slot];
        }
        scratch.rhs.copy_from_slice(d_load);
        solve_direction_in_place(cx, pattern, scratch, config.linear, 0)?;
        out_d_temperature.clear();
        out_d_temperature.extend_from_slice(&scratch.direction);
        Ok(true)
    }
}
