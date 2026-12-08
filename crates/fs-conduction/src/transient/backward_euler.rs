//! Immutable-history backward-Euler steps for partitioned thermal coupling.
//!
//! [`BackwardEuler::advance`] solves a linear correction from the SAME old
//! field. [`BackwardEuler::advance_nonlinear`] solves the endpoint k(T) law
//! with Newton/FGMRES. A caller may iterate Robin references without advancing
//! physical time repeatedly. Only its accepted field becomes the next history.
//!
//! Both paths share exact P1 capacity, steady assembly, contact operators,
//! boundary integrals and discrete energy accounting. Heat capacity and contact
//! resistance are temperature independent. [`StepLinearization`] adds discrete
//! endpoint/history derivatives; fluid storage is not introduced.
//!
//! [`BackwardEuler::advance_prescribed`] explicitly admits endpoint Dirichlet
//! data that differ from history. The boundary correction is lifted through
//! the transient operator, and boundary-node storage enters the reaction heat.
//! The original `advance` entry point still requires constant prescribed data.

mod surface_capacity;
pub use surface_capacity::{ArealHeatCapacity, SurfaceHeatCapacity};

mod nonlinear;
#[cfg(feature = "component")]
pub(crate) use nonlinear::{FastNonlinearStepSummary, NonlinearPattern, NonlinearScratch};
pub use nonlinear::{NonlinearStepConfig, NonlinearStepSolution};
mod adjoint;
pub use adjoint::StepLinearization;
mod radiation;
pub use radiation::RadiationStepSolution;
mod pointwise;
pub use pointwise::{PointwiseRadiationEndpointEvaluation, PointwiseRadiationStepSolution};
mod endpoint;
pub use endpoint::EndpointEvaluation;
pub(crate) mod enclosure;
pub use enclosure::{EnclosureEndpointEvaluation, EnclosureStepSolution};

use std::ops::Deref;
#[cfg(feature = "component")]
use std::sync::Arc;

use fs_exec::Cx;
use fs_solver::{CheckedCgConfig, CheckedCgError, CsrOp, checked_cg, norm2};
use fs_sparse::Csr;

use crate::assemble::{AssembledSystem, assemble_operator_scaled_with_interfaces, reduce_matrix_and_lift, DofMap};
use crate::solve::{SymmetricCsrRef, energy_balance, spd_preconditioner};
use crate::{ConductionError, ConductionMesh, ConductionProblem, InterfaceFlux, LinearConfig,
    RobinFlux, ThermalInterfaces};
use super::{assemble_capacitance, assemble_capacitance_from, assemble_nodal_capacitance, axpy_csr, MaterialHeatCapacity,
    VolumetricHeatCapacity};
use crate::material::TemperatureSpan;

/// Work and absolute discrete energy-closure budgets for one solid step.
#[derive(Debug, Clone, Copy)]
pub struct StepConfig {
    /// Krylov tolerance/budget. For the nonlinear entry point the iteration
    /// cap covers ALL Newton corrections, not each correction separately.
    /// The linear path permits at most two residual-defect repairs within
    /// this same iteration cap; neither the tolerance nor the energy gate widens.
    pub linear: LinearConfig,
    /// Maximum absolute storage-minus-net-input mismatch in joules.
    pub energy_tolerance_j: f64,
}

/// Accepted backward-Euler solid response; no steady-state closure is implied.
#[derive(Debug, Clone)]
pub struct StepSolution {
    /// Published full nodal temperature at the end of the step, kelvin.
    pub temperature: Vec<f64>,
    /// Endpoint external Robin exchanges; suitable for existing air coupling.
    pub robin_fluxes: Vec<RobinFlux>,
    /// Endpoint internal contact exchanges, never counted as external power.
    pub contact_fluxes: Vec<InterfaceFlux>,
    /// Endpoint volumetric generation integrated with the production source rule.
    pub source_w: f64,
    /// Endpoint outward Neumann heat, watts.
    pub neumann_out_w: f64,
    /// Endpoint outward Robin heat, watts.
    pub robin_out_w: f64,
    /// Prescribed-temperature reaction, including boundary-node capacity.
    /// For changing prescribed data, this is the backward-Euler discrete
    /// reaction over the step, not an instantaneous boundary-jump impulse.
    pub dirichlet_in_w: f64,
    /// `1^T C (T_new - T_old)` of the actually published temperatures, joules.
    pub stored_energy_change_j: f64,
    /// Storage minus dt times net external input, joules; checked independently.
    pub energy_residual_j: f64,
    /// Recomputed relative residual of the returned physical correction for
    /// the linear path, or the worst normalized inner residual over nonlinear
    /// Newton corrections. The linear gate includes correction rescaling.
    /// Final absolute-temperature rounding is checked by the separate energy gate.
    /// A retained-endpoint linearization performs no primal Krylov solve and
    /// records zero here; its actual absolute physical residual is independently
    /// checked before the response is bound.
    pub relative_residual: f64,
    /// Total Krylov iterations for this solid response.
    pub krylov_iterations: usize,
}

#[derive(Debug)]
enum MeshRef<'m> {
    Borrowed(&'m ConductionMesh),
    #[cfg(feature = "component")]
    Owned(Arc<ConductionMesh>),
}

impl Deref for MeshRef<'_> {
    type Target = ConductionMesh;

    fn deref(&self) -> &ConductionMesh {
        match self {
            Self::Borrowed(mesh) => mesh,
            #[cfg(feature = "component")]
            Self::Owned(mesh) => mesh,
        }
    }
}

/// Capacity bound to one exact mesh. Reused across time steps and coupling trials.
/// History is supplied by immutable borrow on each call, never modified in place.
#[derive(Debug)]
pub struct BackwardEuler<'m> {
    mesh: MeshRef<'m>,
    capacity: Csr,
    // Original bulk storage retained on the first nonzero coating addition.
    // Never recover it by subtracting a large coating from the combined matrix.
    // Absent/all-zero coatings keep the original matrix and allocate no copy.
    volume_capacity: Option<Csr>,
    material_capacities: Vec<MaterialHeatCapacity>,
    // Intersection of every incident material's interval. A shared vertex must
    // be supported by all of its cells, not just their mean temperature.
    capacity_temperature_spans: Option<Vec<TemperatureSpan>>,
}

impl<'m> BackwardEuler<'m> {
    /// Prepare one uniform, explicitly declared volumetric heat capacity.
    pub fn uniform(cx: &Cx<'_>, mesh: &'m ConductionMesh, capacity: VolumetricHeatCapacity)
        -> Result<Self, ConductionError>
    {
        poll(cx, 0)?;
        let capacity = assemble_capacitance(cx, mesh, capacity)?;
        poll(cx, 0)?;
        Ok(Self { mesh: MeshRef::Borrowed(mesh), capacity, volume_capacity: None,
            material_capacities: Vec::new(), capacity_temperature_spans: None })
    }

    /// Prepare one uniform volumetric heat capacity holding a shared owned mesh.
    #[cfg(feature = "component")]
    pub(crate) fn uniform_owned(
        cx: &Cx<'_>,
        mesh: Arc<ConductionMesh>,
        capacity: VolumetricHeatCapacity,
    ) -> Result<BackwardEuler<'static>, ConductionError> {
        poll(cx, 0)?;
        let capacity = assemble_capacitance(cx, &mesh, capacity)?;
        poll(cx, 0)?;
        Ok(BackwardEuler {
            mesh: MeshRef::Owned(mesh),
            capacity,
            volume_capacity: None,
            material_capacities: Vec::new(),
            capacity_temperature_spans: None,
        })
    }

    /// Prepare one declared volumetric heat capacity per tetrahedron, in mesh order.
    pub fn per_element(cx: &Cx<'_>, mesh: &'m ConductionMesh, capacities: &[VolumetricHeatCapacity])
        -> Result<Self, ConductionError>
    {
        poll(cx, 0)?;
        if capacities.len() != mesh.element_count() {
            return Err(ConductionError::FieldLength { field: "element heat capacity",
                expected: mesh.element_count(), found: capacities.len() });
        }
        let capacity = assemble_capacitance_from(cx, mesh, |e| capacities[e].value_j_per_m3_k())?;
        poll(cx, 0)?;
        Ok(Self { mesh: MeshRef::Borrowed(mesh), capacity, volume_capacity: None,
            material_capacities: Vec::new(), capacity_temperature_spans: None })
    }

    /// Prepare a frozen P1 volumetric heat-capacity field in vertex order.
    /// Exact row moments preserve density-temperature correlation on the
    /// supplied reference mesh; storage is assembled once and reused unchanged.
    /// See [`super::assemble_nodal_capacitance`] for the physical assumptions.
    pub fn nodal(cx: &Cx<'_>, mesh: &'m ConductionMesh, capacities: &[VolumetricHeatCapacity])
        -> Result<Self, ConductionError>
    {
        poll(cx, 0)?;
        let capacity = assemble_nodal_capacitance(cx, mesh, capacities)?;
        poll(cx, 0)?;
        Ok(Self { mesh: MeshRef::Borrowed(mesh), capacity, volume_capacity: None,
            material_capacities: Vec::new(), capacity_temperature_spans: None })
    }

    /// Prepare a stationary composite in local thermal equilibrium from
    /// positive source densities/Cp and P1 constituent volume fractions.
    /// Storage is `sum(phi_i * rho_i * Cp_i)` per reference volume, integrated
    /// by the existing exact nodal assembler once. No mixture conductivity,
    /// current-density update, expansion or heat of mixing is inferred.
    ///
    /// Fractions sum to one within floating-point roundoff, without clipping
    /// or renormalization. A constituent present at any corner constrains the
    /// temperature of the entire tet; an absent constituent imposes no domain.
    /// Original source bundles and these support intersections are retained for
    /// every step, including nonlinear/radiative endpoints and boundary histories.
    pub fn material_volume_fractions(
        cx: &Cx<'_>, mesh: &'m ConductionMesh,
        constituents: &[super::MaterialHeatCapacityVolumeFraction<'_>],
    ) -> Result<Self, ConductionError> {
        let prepared = super::capacity::mixture::prepare(cx, mesh, constituents)?;
        let mut storage = Self::nodal(cx, mesh, &prepared.capacities)?;
        for (index, constituent) in constituents.iter().enumerate() {
            if index % 512 == 0 { poll(cx, index)?; }
            storage.material_capacities.push(constituent.source.clone());
        }
        storage.capacity_temperature_spans = Some(prepared.spans);
        poll(cx, mesh.vertex_count())?;
        Ok(storage)
    }

    /// Bind source-derived constant heat storage uniformly without discarding
    /// the material card, selected density/Cp claims or temperature domain.
    pub fn uniform_material(cx: &Cx<'_>, mesh: &'m ConductionMesh, source: &MaterialHeatCapacity)
        -> Result<Self, ConductionError>
    {
        poll(cx, 0)?;
        Self::material_assigned(cx, mesh, std::slice::from_ref(source), &vec![0; mesh.element_count()])
    }

    /// Assign retained material capacities by source index to the original
    /// tetrahedra. Every source must be used, every tet must be assigned, and
    /// shared vertices must have a nonempty common source-temperature interval.
    /// Both history and every returned endpoint obey those intervals, including
    /// prescribed nodes and nonlinear/radiative/coupled endpoint evaluations.
    pub fn material_assigned(
        cx: &Cx<'_>, mesh: &'m ConductionMesh, sources: &[MaterialHeatCapacity],
        of_element: &[usize],
    ) -> Result<Self, ConductionError> {
        poll(cx, 0)?;
        if sources.is_empty() || of_element.len() != mesh.element_count() {
            return Err(invalid("nonempty material capacities and one assignment per tetrahedron required"));
        }
        let mut spans = vec![TemperatureSpan::Unbounded; mesh.vertex_count()];
        let mut used = vec![false; sources.len()];
        for (element, (&index, tet)) in of_element.iter().zip(&mesh.complex().tets).enumerate() {
            if element % 512 == 0 { poll(cx, element)?; }
            let source = sources.get(index)
                .ok_or_else(|| invalid("heat-capacity source index is outside the source table"))?;
            used[index] = true;
            for &vertex in tet {
                let span = spans[vertex as usize].intersect(source.temperature_span());
                if matches!(span, TemperatureSpan::Sampled { low, high } if low > high) {
                    return Err(invalid("incident heat-capacity sources have disjoint temperature support"));
                }
                spans[vertex as usize] = span;
            }
        }
        if used.contains(&false) {
            return Err(invalid("heat-capacity source table contains an unused material"));
        }
        let capacity = assemble_capacitance_from(cx, mesh,
            |element| sources[of_element[element]].value_j_per_m3_k())?;
        poll(cx, 0)?;
        Ok(Self { mesh: MeshRef::Borrowed(mesh), capacity, volume_capacity: None,
            material_capacities: sources.to_vec(),
            capacity_temperature_spans: Some(spans) })
    }

    // Theta and duty-cycle owners share this prepared P1 storage and source admission.
    pub(crate) fn capacitance(&self) -> &Csr { &self.capacity }

    // The mesh this storage was assembled on; the heat-port body checks it.
    #[cfg(feature = "component")]
    pub(crate) fn mesh(&self) -> &ConductionMesh { &self.mesh }

    // Whether the capacitance matrix is all of this storage: no bulk matrix
    // is retained under a coating and no capacity came from a material
    // source, whose temperature spans refuse a step outside them. Only then
    // can the heat-port body bind the storage into a snapshot's identity.
    #[cfg(feature = "component")]
    pub(crate) fn is_plain(&self) -> bool {
        self.volume_capacity.is_none()
            && self.material_capacities.is_empty()
            && self.capacity_temperature_spans.is_none()
    }

    /// Retained volume and surface density/Cp source bundles.
    /// Empty when all storage is explicitly declared.
    #[must_use]
    pub fn material_capacities(&self) -> &[MaterialHeatCapacity] { &self.material_capacities }

    pub(crate) fn validate_capacity_temperature(&self, cx: &Cx<'_>, temperature: &[f64])
        -> Result<(), ConductionError>
    {
        if let Some(spans) = &self.capacity_temperature_spans {
            if temperature.len() != spans.len() {
                return Err(invalid("capacity temperature field has the wrong vertex count"));
            }
            for (vertex, (&span, &value)) in spans.iter().zip(temperature).enumerate() {
                if vertex % 512 == 0 { poll(cx, vertex)?; }
                span.check(value)?;
            }
        }
        Ok(())
    }

    /// Evaluate one constant-conductivity endpoint from immutable history.
    ///
    /// Existing Dirichlet values must already match history: an instantaneous
    /// prescribed-temperature jump is not silently assigned an energy impulse.
    /// Pure-Neumann transient problems are allowed because capacity anchors them.
    /// Invalid fields, nonlinear materials, nonconvergence and failed energy
    /// closure return no new state. Use [`Self::advance_nonlinear`] with an
    /// explicit policy for k(T). Constant matching-face contact is supported.
    pub fn advance(&self, cx: &Cx<'_>, problem: ConductionProblem<'_>,
        interfaces: Option<&ThermalInterfaces>, old: &[f64], dt_s: f64, config: StepConfig)
        -> Result<StepSolution, ConductionError>
    {
        let dofs = self.admit_step(cx, problem, old, dt_s, config)?;
        self.advance_admitted(cx, problem, interfaces, old, dt_s, config, dofs)
    }

    /// Advance linear conduction with explicitly prescribed ENDPOINT temperatures.
    ///
    /// `old` is the full physical field at the start of the step, including
    /// its old prescribed values. `problem.boundary` supplies Dirichlet values
    /// at the end of the step. This permits heating/cooling boundary histories
    /// without overwriting history or applying the absolute Dirichlet lift twice.
    /// The caller chooses the time grid and supplies each endpoint; no continuous
    /// boundary profile, substep extrema or instantaneous heat impulse is inferred.
    ///
    /// Both free and prescribed nodes contribute to `stored_energy_change_j`.
    /// The prescribed reaction includes their capacity change divided by `dt_s`,
    /// so the returned field must still pass the unchanged discrete-energy gate.
    /// Use [`Self::advance`] when prescribed values must remain constant.
    ///
    /// # Errors
    /// The same input, material, cancellation, Krylov and energy refusals as
    /// `advance`, except that a finite prescribed-temperature change is admitted.
    /// No new field is returned on failure and `old` is never modified.
    pub fn advance_prescribed(&self, cx: &Cx<'_>, problem: ConductionProblem<'_>,
        interfaces: Option<&ThermalInterfaces>, old: &[f64], dt_s: f64, config: StepConfig)
        -> Result<StepSolution, ConductionError>
    {
        let dofs = self.admit_endpoint_step(cx, problem, old, dt_s, config)?;
        self.advance_admitted(cx, problem, interfaces, old, dt_s, config, dofs)
    }

    #[allow(clippy::too_many_arguments)]
    fn advance_admitted(&self, cx: &Cx<'_>, problem: ConductionProblem<'_>,
        interfaces: Option<&ThermalInterfaces>, old: &[f64], dt_s: f64,
        config: StepConfig, dofs: DofMap) -> Result<StepSolution, ConductionError>
    {
        if problem.boundary.has_temperature_dependent_surface_conduction() {
            return Err(invalid("linear backward Euler requires temperature-independent sheet conductivity; use advance_nonlinear"));
        }
        for e in 0..self.mesh.element_count() {
            if e % 512 == 0 { poll(cx, e)?; }
            let model = match problem.element_materials {
                Some(materials) => materials.model_for(e)?, None => problem.material,
            };
            if model.is_temperature_dependent() {
                return Err(invalid("linear backward Euler requires temperature-independent conductivity; use advance_nonlinear with an explicit nonlinear policy"));
            }
        }
        let system = assemble_operator_scaled_with_interfaces(cx, &self.mesh, problem.boundary,
            problem.material, problem.source, old, None, interfaces, problem.element_materials)?;
        let lhs = axpy_csr(&self.capacity, 1.0, &system.operator, dt_s);
        // The unknown is a CORRECTION. Only g_new - T_old is prescribed;
        // the reduction's absolute-temperature lift is not this right-hand side.
        let (matrix, _) = reduce_matrix_and_lift(&lhs, &dofs);
        let mut temperature = old.to_vec();
        let mut changed = false;
        for (slot, &v) in dofs.fixed().iter().enumerate() {
            if slot % 512 == 0 { poll(cx, slot)?; }
            let value = dofs.prescribed()[v];
            changed |= value != old[v];
            // Publish the supplied endpoint exactly, not old + a rounded delta.
            temperature[v] = value;
        }
        let lift = if changed {
            let mut prescribed_delta = vec![0.0; self.mesh.vertex_count()];
            for (slot, &v) in dofs.fixed().iter().enumerate() {
                if slot % 512 == 0 { poll(cx, slot)?; }
                prescribed_delta[v] = finite(dofs.prescribed()[v] - old[v])?;
            }
            // (C + dt K)_ff delta_f = dt (b - K T_old)_f
            //                           - (C + dt K)_fc (g_new - T_old)_c.
            let mut lift = vec![0.0; self.mesh.vertex_count()];
            lhs.spmv(&prescribed_delta, &mut lift);
            poll(cx, 0)?;
            Some(lift)
        } else {
            // Do not add two full nodal buffers to the unchanged default path.
            None
        };
        let rhs: Vec<f64> = dofs.free().iter().map(|&v|
            finite(-dt_s * system.heat_residual_row(v, old)
                - lift.as_ref().map_or(0.0, |lift| lift[v])))
            .collect::<Result<_, _>>()?;
        poll(cx, 0)?;
        let (correction, relative_residual, krylov_iterations) = solve(cx, &matrix, &rhs, config.linear)?;
        for (slot, &v) in dofs.free().iter().enumerate() {
            if slot % 512 == 0 { poll(cx, slot)?; }
            temperature[v] = finite(old[v] + correction[slot])?;
        }
        self.finish_step(cx, problem, interfaces, old, dt_s, config, &dofs,
            &system, temperature, relative_residual, krylov_iterations)
    }

    fn admit_step(&self, cx: &Cx<'_>, problem: ConductionProblem<'_>,
        old: &[f64], dt_s: f64, config: StepConfig) -> Result<DofMap, ConductionError>
    {
        let dofs = self.admit_endpoint_step(cx, problem, old, dt_s, config)?;
        for (slot, &v) in dofs.fixed().iter().enumerate() {
            if slot % 512 == 0 { poll(cx, slot)?; }
            if old[v] != dofs.prescribed()[v] {
                return Err(invalid("history must match constant Dirichlet values; use advance_prescribed for explicit endpoint boundary data"));
            }
        }
        Ok(dofs)
    }

    fn admit_endpoint_step(&self, cx: &Cx<'_>, problem: ConductionProblem<'_>,
        old: &[f64], dt_s: f64, config: StepConfig) -> Result<DofMap, ConductionError>
    {
        poll(cx, 0)?;
        if !std::ptr::eq(
            std::ptr::from_ref::<ConductionMesh>(&self.mesh),
            std::ptr::from_ref(problem.mesh),
        ) {
            return Err(invalid("capacity and spatial problem must use the same mesh"));
        }
        if !(dt_s.is_finite() && dt_s > 0.0 && config.energy_tolerance_j.is_finite()
            && config.energy_tolerance_j > 0.0 && config.linear.tolerance.is_finite()
            && config.linear.tolerance > 0.0 && config.linear.tolerance < 1.0
            && config.linear.max_iterations > 0)
        { return Err(invalid("positive finite step, energy tolerance and Krylov budget required")); }
        let n = self.mesh.vertex_count();
        if old.len() != n {
            return Err(ConductionError::FieldLength { field: "previous temperature", expected: n, found: old.len() });
        }
        for (i, &t) in old.iter().enumerate() { if i % 512 == 0 { poll(cx, i)?; } finite(t)?; }
        self.validate_capacity_temperature(cx, old)?;
        if let Some(materials) = problem.element_materials { materials.validate_for(&self.mesh)?; }
        DofMap::new_allow_fully_prescribed(problem.boundary, n)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_step(&self, cx: &Cx<'_>, problem: ConductionProblem<'_>,
        interfaces: Option<&ThermalInterfaces>, old: &[f64], dt_s: f64, config: StepConfig,
        dofs: &DofMap, system: &AssembledSystem, temperature: Vec<f64>,
        relative_residual: f64, krylov_iterations: usize) -> Result<StepSolution, ConductionError>
    {
        self.finish_step_with_external_heat(cx, problem, interfaces, old, dt_s, config,
            dofs, system, temperature, relative_residual, krylov_iterations, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_step_with_external_heat(&self, cx: &Cx<'_>, problem: ConductionProblem<'_>,
        interfaces: Option<&ThermalInterfaces>, old: &[f64], dt_s: f64, config: StepConfig,
        dofs: &DofMap, system: &AssembledSystem, temperature: Vec<f64>,
        relative_residual: f64, krylov_iterations: usize,
        radiation: Option<(&[f64], f64)>) -> Result<StepSolution, ConductionError>
    {
        super::validate_material_temperature(cx, problem, self, &temperature)?;
        // Account using the rounded temperature field that the caller actually
        // receives, not an unpublished high-accuracy correction vector.
        let delta: Vec<f64> = temperature.iter().zip(old).map(|(a,b)| a-b).collect();
        let mut applied = vec![0.0; temperature.len()];
        self.capacity.spmv(&delta, &mut applied);
        poll(cx, 0)?;
        let stored_energy_change_j = sum(applied.iter().copied())?;
        let (energy, robin_fluxes) = energy_balance(&self.mesh, problem.boundary, problem.source,
            system, dofs, &temperature);
        let mut dirichlet_in_w = finite(energy.dirichlet_in_w
            + sum(dofs.fixed().iter().map(|&v| applied[v]))? / dt_s)?;
        if let Some((load, _)) = radiation {
            dirichlet_in_w = finite(dirichlet_in_w
                + sum(dofs.fixed().iter().map(|&v| load[v]))?)?;
        }
        let mut net = finite(energy.source_w + dirichlet_in_w - energy.neumann_out_w
            - energy.robin_out_w)?;
        if let Some((_, heat)) = radiation { net = finite(net - heat)?; }
        let energy_residual_j = finite(stored_energy_change_j - dt_s * net)?;
        if energy_residual_j.abs() > config.energy_tolerance_j {
            return Err(invalid(&format!("transient energy residual {energy_residual_j} J exceeds {} J", config.energy_tolerance_j)));
        }
        let contact_fluxes = match interfaces {
            Some(interfaces) => interfaces.fluxes(&temperature)?, None => Vec::new(),
        };
        poll(cx, krylov_iterations)?;
        Ok(StepSolution { temperature, robin_fluxes, contact_fluxes,
            source_w: energy.source_w, neumann_out_w: energy.neumann_out_w,
            robin_out_w: energy.robin_out_w, dirichlet_in_w, stored_energy_change_j,
            energy_residual_j, relative_residual, krylov_iterations })
    }
}

fn solve(cx: &Cx<'_>, matrix: &Csr, rhs: &[f64], config: LinearConfig)
    -> Result<(Vec<f64>, f64, usize), ConductionError>
{
    poll(cx, 0)?;
    if rhs.iter().all(|&v| v == 0.0) { return Ok((vec![0.0; rhs.len()], 0.0, 0)); }
    let op = SymmetricCsrRef(matrix);
    let pre = spd_preconditioner(matrix);
    // A recursive CG stop can miss the recomputed gate by roundoff even
    // with work left (the 319.6 K transient-fan sizing regression). Repair
    // that actual defect, rather than accepting it or weakening the tolerance.
    // The driver scales internally, then checks the RETURNED correction in
    // this original system. Checking only an intermediate normalized vector
    // would miss rounding introduced by its final physical rescaling.
    let checked = checked_cg(&op, &pre, rhs, CheckedCgConfig {
        tolerance: config.tolerance,
        max_iterations: config.max_iterations,
        max_corrections: 2,
    }, |iterations| poll(cx, iterations)).map_err(|error| match error {
        CheckedCgError::Interrupted(reason) => reason,
        CheckedCgError::InvalidInput(what) => invalid(what),
    })?;
    let relative = finite(checked.report.rel_residual)?;
    let iterations = checked.report.iters;
    if !checked.report.converged_euclidean() {
        return Err(ConductionError::LinearSolveFailed { iteration: 0, krylov_iterations: iterations,
            true_relative_residual: relative, tolerance: config.tolerance });
    }
    poll(cx, iterations)?;
    Ok((checked.x, relative, iterations))
}
fn sum(values: impl IntoIterator<Item=f64>) -> Result<f64, ConductionError> {
    values.into_iter().try_fold(0.0, |s,v| finite(s+v))
}
fn finite(value: f64) -> Result<f64, ConductionError> {
    if value.is_finite() { Ok(value) } else {
        Err(ConductionError::NonFinite { field: "backward Euler", bits: value.to_bits() })
    }
}
fn invalid(what: &str) -> ConductionError {
    ConductionError::Config { parameter: "backward Euler", what: what.to_string() }
}
fn poll(cx: &Cx<'_>, at: usize) -> Result<(), ConductionError> {
    cx.checkpoint().map_err(|_| ConductionError::Cancelled { stage: "backward-euler-coupling", at })
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod prescribed_tests;
