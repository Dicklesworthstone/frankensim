//! Discrete adjoints of the accepted reference-mass enthalpy balance.
//!
//! For E_i(h)=m_i*h+Cfilm_i*T_i(h) plus original nonlinear film integrals and
//! `R=E(h)-E(h_old)+dt*(A(T(h),f(h))*T(h)-b(q))`, solve
//! `J_h^T lambda=h_bar`, then return `E'(h_old)*lambda` for history and
//! `dt*M_source^T*lambda` for nodal volumetric source density. Here
//! the spatial `J_h` already includes temperature-column scaling and any
//! declared phase-conductivity chain rule. The shared bounded FGMRES solver
//! sees its explicit transpose action and a checked diagonal preconditioner.
//! Pointwise reflection retains its full nonsymmetric action and uses the
//! positive local emission contribution in that preconditioner.
//! Radiation and declared Robin state laws can retain rank-one feedback terms;
//! these participate in both actions, Jacobi and all history/source pullbacks.
//!
//! Geometry, reference masses, chart, interfaces and time step are frozen.
//! The base pullback fixes conductivity and boundary data; separate contractions
//! explicitly select full effective conductivity scales or, via `robin_response`,
//! convective references and coefficients. Source derivatives describe the P1
//! nodal source field, including a uniform source represented by equal nodal
//! values. No derivative of solver iterations, phase-law parameters, individual
//! tensor entries or table knots, moving geometry or chart selection is inferred.
//! Chart corners and validity endpoints refuse classical two-sided derivatives; a latent
//! plateau interior has exactly zero temperature sensitivity.
//! Active film history likewise needs a classical temperature derivative;
//! endpoint and old-state storage slopes are evaluated independently.
//! Prescribed rows instead impose `m_i*(h_i-h_i(T_bath))=0`. Their transport,
//! source and history derivatives vanish, while the bath-temperature pullback
//! is `m_i*lambda_i/(dT/dh)_i`. Free rows retain the full coupling to fixed
//! columns; dropping those columns would lose the bath's physical influence.

use std::{cell::RefCell, fmt};

use fs_exec::Cx;
use fs_solver::{
    FgmresState, FlexiblePreconditioner, LinearOp, NewtonKrylovState, SolverRunProgress, norm2,
};
use fs_sparse::{Coo, Csr};

/// Convection-only response of the checked total-enthalpy endpoint.
pub mod robin;
/// Accepted-state adjoints of spatially resolved radiation.
pub mod pointwise;
/// Original-source derivatives of state-dependent ambient emissivity.
pub mod material;
pub mod material_enclosure;
/// Two-stage SDIRK2 pullbacks on the same original physical tangents.
pub mod sdirk;
pub use robin::{EnthalpyRobinGradient, EnthalpyRobinResponse};
mod conductivity;

use super::pointwise::{PointwiseBoundary, PointwiseBoundaryAssembly};
use super::{
    EnthalpyBackwardEuler, EnthalpyError, EnthalpyStepConfig, EnthalpyStepSolution, MeshStore,
    StepContext, poll,
};
use crate::{
    ConductionError, ConductionMesh, ConductionProblem, LinearConfig, ThermalInterfaces,
    assemble::ASSEMBLY_TILE,
};

/// A refused derivative publishes no partial gradient or accepted replacement.
#[derive(Debug, Clone, PartialEq)]
pub enum EnthalpyAdjointError {
    /// Shape, solve budget, or diagonal admission failed.
    InvalidInput(&'static str),
    /// Primal chart, spatial assembly, energy, or cancellation refusal.
    Enthalpy(EnthalpyError),
    /// The supplied endpoint fails the recomputed original Newton target.
    PrimalResidual {
        /// Actual Euclidean residual norm, J.
        residual_j: f64,
        /// Original absolute/relative Newton target, J.
        tolerance_j: f64,
    },
    /// Adjacent chart segments have different temperature slopes or different
    /// fraction slopes used by an active phase-conductivity law.
    ChartKink {
        /// Vertex on the ambiguous branch boundary.
        vertex: usize,
        /// Specific enthalpy at that boundary, J/kg.
        specific_enthalpy_j_kg: f64,
    },
    /// A finite chart endpoint has no two-sided constitutive neighborhood.
    ChartEndpoint {
        /// Vertex at the edge of the declared chart.
        vertex: usize,
        /// Specific enthalpy at the chart endpoint, J/kg.
        specific_enthalpy_j_kg: f64,
    },
    /// An active sensible film has no two-sided temperature neighborhood.
    /// An interior latent plateau remains admissible because its T is fixed.
    FilmStorageEndpoint {
        /// Host vertex at its film's original support edge.
        vertex: usize,
        /// Absolute film temperature, K.
        temperature_k: f64,
    },
    /// A sampled conductivity law has a slope corner or validity endpoint.
    MaterialKink,
    /// The bounded transpose solve failed its independently recomputed gate.
    NotConverged {
        /// Actual inner Krylov columns.
        iterations: usize,
        /// True Euclidean relative residual.
        relative_residual: f64,
        /// Caller-requested relative tolerance.
        tolerance: f64,
    },
    /// A finite input produced an unrepresentable derivative quantity.
    NonFiniteArithmetic,
}

impl fmt::Display for EnthalpyAdjointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(reason) => write!(f, "enthalpy adjoint input: {reason}"),
            Self::Enthalpy(error) => error.fmt(f),
            Self::PrimalResidual {
                residual_j,
                tolerance_j,
            } => write!(
                f,
                "enthalpy endpoint residual {residual_j} J exceeds {tolerance_j} J"
            ),
            Self::ChartKink {
                vertex,
                specific_enthalpy_j_kg,
            } => write!(
                f,
                "enthalpy derivative at vertex {vertex}, h={specific_enthalpy_j_kg}, crosses a chart slope corner"
            ),
            Self::ChartEndpoint {
                vertex,
                specific_enthalpy_j_kg,
            } => write!(
                f,
                "enthalpy derivative at vertex {vertex}, h={specific_enthalpy_j_kg}, lies at a chart validity endpoint"
            ),
            Self::FilmStorageEndpoint { vertex, temperature_k } => write!(
                f, "enthalpy film at vertex {vertex}: {temperature_k} K is a storage support endpoint"
            ),
            Self::MaterialKink => {
                write!(f, "conductivity derivative has no unique two-sided slope")
            }
            Self::NotConverged {
                iterations,
                relative_residual,
                tolerance,
            } => write!(
                f,
                "enthalpy adjoint stopped after {iterations} columns: residual {relative_residual}, tolerance {tolerance}"
            ),
            Self::NonFiniteArithmetic => {
                write!(f, "enthalpy derivative arithmetic is not representable")
            }
        }
    }
}

impl std::error::Error for EnthalpyAdjointError {}

impl From<EnthalpyError> for EnthalpyAdjointError {
    fn from(error: EnthalpyError) -> Self {
        Self::Enthalpy(error)
    }
}

impl From<ConductionError> for EnthalpyAdjointError {
    fn from(error: ConductionError) -> Self {
        Self::Enthalpy(error.into())
    }
}

/// Pullbacks of a scalar endpoint objective, plus the actual transpose solve.
#[derive(Debug, Clone, PartialEq)]
pub struct EnthalpyStepGradient {
    /// Derivative with respect to each previous nodal specific enthalpy.
    pub previous_specific_enthalpy: Vec<f64>,
    /// Derivative with respect to each P1 nodal source density [W/m3].
    /// Sum these entries for a spatially uniform source-amplitude derivative.
    pub source_density: Vec<f64>,
    /// Derivative per kelvin of independently prescribed nodal temperatures,
    /// in mesh vertex order; zero at free nodes. Sum each distinct prescribed
    /// vertex once for a uniform bath control. A shared vertex is one control,
    /// not independently variable copies for adjacent boundary declarations.
    pub prescribed_temperature: Vec<f64>,
    /// Multiplier of the physical residual in joules, `J_h^T lambda=h_bar`.
    pub adjoint: Vec<f64>,
    /// Independently recomputed true Euclidean relative transpose residual.
    pub relative_residual: f64,
    /// Actual inner Krylov columns, excluding the primal solve.
    pub iterations: usize,
}

/// An accepted, rechecked endpoint with an owned sparse physical tangent and
/// optional retained radiation and declared mean-convection feedback factors.
/// The immutable mesh is borrowed or shared with an owned solver; step-local
/// source/boundary fields may be dropped. A caller can retain a bounded vector
/// for a small full-storage reverse sweep without retaining Newton/Krylov iterations.
#[derive(Debug)]
pub struct EnthalpyStepLinearization<'m> {
    primal: EnthalpyStepSolution,
    mesh: MeshStore<'m>,
    tangent: Csr,
    slopes: Vec<f64>,
    masses: Vec<f64>,
    // Physical E'(h) differs between endpoint and history when a sensible
    // film crosses a host caloric branch. Prescribed constraint rows still
    // use the original reference mass as their purely algebraic scale.
    storage_diagonal: Vec<f64>,
    previous_storage_diagonal: Vec<f64>,
    prescribed: Vec<bool>,
    inverse_diagonal: Vec<f64>,
    dt: f64,
    // Physical radiation binders and the typed Robin-law attachment own these.
    // They are in residual-joule/enthalpy coordinates, after chart scaling.
    feedback: Vec<EnthalpyFeedback>,
    // One typed attachment also owns the physical convective-heat seed chain.
    robin_feedback: Option<robin::RobinStateFeedback>,
    // Retained by the checked producer. Radiation restores its ORIGINAL
    // convection boundary after preparing the complete physical tangent.
    convection_boundary: crate::ThermalBoundary,
    // Four local K_eff*T loads per element, at this accepted constitutive state.
    // Sources, Robin rows and contact conductances are excluded.
    conductive_loads: Vec<[f64; 4]>,
    // Full spatial radiation tangent at the accepted physical temperature.
    pointwise_radiation: Option<PointwiseBoundaryAssembly>,
}

#[derive(Debug)]
struct EnthalpyFeedback {
    left: Vec<f64>,
    right: Vec<f64>,
}

// Borrow the already-admitted physical tangent. Both the BE endpoint owner
// and genuine RK-stage owners use these exact actions and bounded transpose
// solve; an RK stage never needs a fabricated BE primal receipt.
#[derive(Clone, Copy)]
struct EnthalpyTangent<'a, 'm> {
    mesh: &'m ConductionMesh,
    tangent: &'a Csr,
    slopes: &'a [f64],
    masses: &'a [f64],
    storage_diagonal: &'a [f64],
    previous_storage_diagonal: &'a [f64],
    prescribed: &'a [bool],
    inverse_diagonal: &'a [f64],
    dt: f64,
    feedback: &'a [EnthalpyFeedback],
    pointwise_radiation: Option<&'a PointwiseBoundaryAssembly>,
}

impl<'m> EnthalpyBackwardEuler<'m, '_> {
    /// Solve the primal and bind its implicit derivatives. The accepted state
    /// is rechecked with the same residual/energy gates as `linearize_accepted`.
    #[allow(clippy::too_many_arguments)]
    pub fn linearize_step(
        &self,
        cx: &Cx<'_>,
        problem: ConductionProblem<'_>,
        interfaces: Option<&ThermalInterfaces>,
        old_h: &[f64],
        dt_s: f64,
        config: EnthalpyStepConfig,
    ) -> Result<EnthalpyStepLinearization<'m>, EnthalpyAdjointError> {
        let accepted = self.advance(cx, problem, interfaces, old_h, dt_s, config)?;
        self.linearize_accepted(cx, problem, interfaces, old_h, dt_s, config, accepted)
    }

    /// Recompute the physical residual, energy balance and chart fields before
    /// attaching a tangent to a supplied endpoint. Public solution fields and
    /// convergence flags are not trusted as acceptance evidence. The original
    /// Newton target is reconstructed from the residual at `old_h`; all shared
    /// Newton controls are admitted by the shared constructor, without running
    /// another Newton iteration. Returned telemetry retains the supplied
    /// iteration history, with its endpoint residual/convergence recomputed.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn linearize_accepted(
        &self,
        cx: &Cx<'_>,
        problem: ConductionProblem<'_>,
        interfaces: Option<&ThermalInterfaces>,
        old_h: &[f64],
        dt_s: f64,
        config: EnthalpyStepConfig,
        accepted: EnthalpyStepSolution,
    ) -> Result<EnthalpyStepLinearization<'m>, EnthalpyAdjointError> {
        self.linearize_accepted_with_target(
            cx, problem, interfaces, old_h, dt_s, config, accepted, None,
        )
    }

    // The radiative binder supplies the original complete nonlinear initial
    // residual target, not a target derived from a frozen endpoint secant.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn linearize_accepted_with_target(
        &self,
        cx: &Cx<'_>,
        problem: ConductionProblem<'_>,
        interfaces: Option<&ThermalInterfaces>,
        old_h: &[f64],
        dt_s: f64,
        config: EnthalpyStepConfig,
        accepted: EnthalpyStepSolution,
        physical_target: Option<f64>,
    ) -> Result<EnthalpyStepLinearization<'m>, EnthalpyAdjointError> {
        poll(cx, 0)?;
        if accepted.pointwise_radiation.is_some() || accepted.pointwise_enclosure_radiation.is_some() {
            return Err(EnthalpyAdjointError::InvalidInput(
                "the base adjoint does not own the pointwise radiation boundary tangent",
            ));
        }
        self.linearize_accepted_model_with_target(
            cx, problem, interfaces, old_h, dt_s, config, accepted, physical_target, None, None,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn linearize_accepted_model_with_target(
        &self,
        cx: &Cx<'_>,
        problem: ConductionProblem<'_>,
        interfaces: Option<&ThermalInterfaces>,
        old_h: &[f64],
        dt_s: f64,
        config: EnthalpyStepConfig,
        accepted: EnthalpyStepSolution,
        physical_target: Option<f64>,
        pointwise_radiation: Option<PointwiseBoundary<'_>>,
        material_radiation_entries: Option<usize>,
    ) -> Result<EnthalpyStepLinearization<'m>, EnthalpyAdjointError> {
        poll(cx, 0)?;
        let n = self.masses.len();
        if !std::ptr::eq(self.mesh(), problem.mesh)
            || old_h.len() != n
            || accepted.specific_enthalpy_j_kg.len() != n
        {
            return Err(EnthalpyAdjointError::InvalidInput(
                "history, endpoint and reference mass must match the exact mesh",
            ));
        }
        self.admit_step(cx, problem, old_h, dt_s, config)?;
        let context = StepContext {
            storage: self,
            cx,
            problem,
            interfaces,
            old: old_h,
            dt: dt_s,
            pointwise_radiation,
        };
        let mut stage = context.stage(&accepted.specific_enthalpy_j_kg)?;
        if let (Some(PointwiseBoundary::MaterialAmbient(owner)),
            Some(PointwiseBoundaryAssembly::Ambient(assembly))) = (pointwise_radiation, &mut stage.radiation)
        {
            if accepted.pointwise_radiation.as_ref() != Some(&assembly.report) {
                return Err(EnthalpyAdjointError::InvalidInput(
                    "material radiation source receipts differ from the accepted endpoint",
                ));
            }
            owner.bind_adjoint(cx, &accepted.specific_enthalpy_j_kg, assembly,
                material_radiation_entries.ok_or(EnthalpyAdjointError::InvalidInput(
                    "material radiation adjoint requires its explicit original-source entry allowance",
                ))?)?;
        }
        if let (Some(PointwiseBoundary::MaterialEnclosure(owner)),
            Some(PointwiseBoundaryAssembly::MaterialEnclosure(assembly))) = (pointwise_radiation, &mut stage.radiation)
        {
            if accepted.pointwise_enclosure_radiation.as_ref() != Some(&assembly.report) {
                return Err(EnthalpyAdjointError::InvalidInput(
                    "material enclosure source receipts differ from the accepted endpoint",
                ));
            }
            owner.bind_adjoint(cx, &accepted.specific_enthalpy_j_kg, assembly,
                material_radiation_entries.ok_or(EnthalpyAdjointError::InvalidInput(
                    "material enclosure adjoint requires its explicit original-source entry allowance",
                ))?)?;
        }
        if let Some(radiation) = &stage.radiation {
            radiation.admit_adjoint(cx)?;
        }
        let initial = NewtonKrylovState::new(&stage, context.initial_values()?, config.newton)
            .map_err(|error| stage.take_failure().unwrap_or(EnthalpyError::Newton(error)))?;
        let tolerance_j = finite(physical_target.unwrap_or_else(|| {
            config.newton.absolute_tolerance.max(
                config.newton.relative_tolerance * initial.residual_norm().max(f64::MIN_POSITIVE),
            )
        }))?;
        if tolerance_j < 0.0 {
            return Err(EnthalpyAdjointError::InvalidInput(
                "negative physical residual target",
            ));
        }
        drop(initial);
        let mut residual = vec![0.0; n];
        context.residual(&accepted.specific_enthalpy_j_kg, &mut residual)?;
        let residual_j = finite(norm2(&residual))?;
        if residual_j > tolerance_j {
            return Err(EnthalpyAdjointError::PrimalResidual {
                residual_j,
                tolerance_j,
            });
        }
        let mut report = accepted.newton;
        report.residual_norm = residual_j;
        report.converged = true;
        report.diagnosis = None;
        let primal = context.finish(
            accepted.specific_enthalpy_j_kg,
            report,
            config.energy_tolerance_j,
        )?;
        check_chart(cx, self, &primal.specific_enthalpy_j_kg)?;
        let previous_storage_diagonal = storage_history_derivatives(cx, self, old_h)?;
        if !crate::adjoint::robin::nonlinear::material_is_smooth(cx, problem, &primal.temperature)?
        {
            return Err(EnthalpyAdjointError::MaterialKink);
        }
        let conductive_loads = {
            let phase_scales = context.phase_scales(&primal.specific_enthalpy_j_kg)?;
            conductivity::element_loads(cx, problem, &primal.temperature, phase_scales.as_ref())?
        };
        let mut prescribed = vec![false; n];
        for &(vertex, _) in problem.boundary.dirichlet() {
            prescribed[vertex] = true;
        }
        let mut inverse_diagonal = Vec::with_capacity(n);
        for row in 0..n {
            if row % ASSEMBLY_TILE == 0 {
                poll(cx, row)?;
            }
            let diagonal = if prescribed[row] {
                self.masses[row]
            } else {
                let radiation_diagonal = stage.radiation.as_ref()
                    .map_or(0.0, |radiation| radiation.preconditioner_diagonal(row));
                finite(stage.storage_diagonal[row] + dt_s * finite(
                    stage.tangent.get(row, row) + radiation_diagonal * stage.slope[row],
                )?)?
            };
            if diagonal == 0.0 {
                return Err(EnthalpyAdjointError::InvalidInput(
                    "nonzero exact enthalpy Jacobian diagonal required for Jacobi",
                ));
            }
            inverse_diagonal.push(finite(1.0 / diagonal)?);
        }
        poll(cx, n)?;
        Ok(EnthalpyStepLinearization {
            primal,
            mesh: self.mesh.clone(),
            tangent: stage.tangent,
            slopes: stage.slope,
            masses: self.masses.clone(),
            storage_diagonal: stage.storage_diagonal,
            previous_storage_diagonal,
            prescribed,
            inverse_diagonal,
            dt: dt_s,
            feedback: Vec::new(),
            robin_feedback: None,
            convection_boundary: problem.boundary.clone(),
            conductive_loads,
            pointwise_radiation: stage.radiation,
        })
    }
}

impl EnthalpyStepLinearization<'_> {
    pub(super) fn is_prescribed(&self, vertex: usize) -> bool {
        self.prescribed[vertex]
    }

    pub(super) fn retain_convection_boundary(&mut self, boundary: &crate::ThermalBoundary) {
        self.convection_boundary = boundary.clone();
    }

    /// Attach one physical boundary feedback term. Entry admission is owned by
    /// the radiative binder; no external caller may modify the checked tangent.
    pub(super) fn add_radiation_feedback(
        &mut self,
        cx: &Cx<'_>,
        mut left: Vec<f64>,
        right: Vec<f64>,
    ) -> Result<(), EnthalpyAdjointError> {
        let n = self.masses.len();
        vector(cx, &left, n)?;
        vector(cx, &right, n)?;
        for i in 0..n {
            if i % ASSEMBLY_TILE == 0 {
                poll(cx, i)?;
            }
            if self.prescribed[i] {
                left[i] = 0.0;
            }
            let diagonal = finite(1.0 / self.inverse_diagonal[i] + left[i] * right[i])?;
            if diagonal == 0.0 {
                return Err(EnthalpyAdjointError::InvalidInput(
                    "nonzero radiative enthalpy Jacobian diagonal required for Jacobi",
                ));
            }
            self.inverse_diagonal[i] = finite(1.0 / diagonal)?;
        }
        self.feedback.push(EnthalpyFeedback { left, right });
        poll(cx, n)?;
        Ok(())
    }

    pub(crate) fn with_contact_temperature_feedback(
        mut self,
        cx: &Cx<'_>,
        contact: &crate::interface::temperature::tangent::ContactTemperatureLinearization,
    ) -> Result<Self, EnthalpyAdjointError> {
        let n = self.masses.len();
        if contact.temperature().len() != n
            || contact.feedback().nrows() != n
            || contact.feedback().ncols() != n
        {
            return Err(EnthalpyAdjointError::InvalidInput(
                "contact feedback and enthalpy endpoint shapes differ",
            ));
        }
        for (vertex, (&actual, &expected)) in contact.temperature().iter()
            .zip(&self.primal.temperature).enumerate()
        {
            if vertex % ASSEMBLY_TILE == 0 { poll(cx, vertex)?; }
            if actual.to_bits() != expected.to_bits() {
                return Err(EnthalpyAdjointError::InvalidInput(
                    "contact feedback was bound at a different physical temperature",
                ));
            }
        }
        if let Some(h) = contact.specific_enthalpy_j_kg() {
            if h.len() != self.primal.specific_enthalpy_j_kg.len()
                || h.iter().zip(&self.primal.specific_enthalpy_j_kg)
                    .any(|(actual, expected)| actual.to_bits() != expected.to_bits()) {
                return Err(EnthalpyAdjointError::InvalidInput(
                    "contact phase feedback was bound at a different physical enthalpy",
                ));
            }
        }
        if contact.phase_feedback().is_some_and(|matrix| matrix.nrows() != n || matrix.ncols() != n) {
            return Err(EnthalpyAdjointError::InvalidInput("contact phase feedback and enthalpy endpoint shapes differ"));
        }
        let mut coo = Coo::new(n, n);
        for row in 0..n {
            if row % ASSEMBLY_TILE == 0 { poll(cx, row)?; }
            let (columns, entries) = self.tangent.row(row);
            for (&column, &entry) in columns.iter().zip(entries) {
                coo.push(row, column, entry);
            }
            let (columns, entries) = contact.feedback().row(row);
            for (&column, &entry) in columns.iter().zip(entries) {
                coo.push(row, column, finite(entry * self.slopes[column])?);
            }
            if let Some(phase) = contact.phase_feedback() {
                let (columns, entries) = phase.row(row);
                for (&column, &entry) in columns.iter().zip(entries) { coo.push(row, column, entry); }
            }
        }
        self.tangent = coo.assemble();
        for row in 0..n {
            if row % ASSEMBLY_TILE == 0 { poll(cx, row)?; }
            let mut diagonal = if self.prescribed[row] {
                self.masses[row]
            } else {
                let radiation_diagonal = self.pointwise_radiation.as_ref()
                    .map_or(0.0, |radiation| radiation.preconditioner_diagonal(row));
                finite(self.storage_diagonal[row] + self.dt * finite(
                    self.tangent.get(row, row) + radiation_diagonal * self.slopes[row],
                )?)?
            };
            for update in &self.feedback {
                diagonal = finite(diagonal + update.left[row] * update.right[row])?;
            }
            if diagonal == 0.0 {
                return Err(EnthalpyAdjointError::InvalidInput(
                    "nonzero contact-coupled enthalpy Jacobian diagonal required for Jacobi",
                ));
            }
            self.inverse_diagonal[row] = finite(1.0 / diagonal)?;
        }
        poll(cx, n)?;
        Ok(self)
    }

    /// Contract frozen pointwise radiation controls with outward-load weights.
    /// For a solved endpoint gradient, negate `nodal_load_pullback` before
    /// calling: outward radiation enters the residual with a positive sign.
    /// Geometry, view factors and the local temperature field are fixed here;
    /// their temperature feedback already participates in the thermal transpose.
    pub fn pointwise_parameter_pullback(
        &self,
        cx: &Cx<'_>,
        outward_load_weights: &[f64],
    ) -> Result<crate::radiation::pointwise::PointwiseRadiationParameterGradient, EnthalpyAdjointError> {
        vector(cx, outward_load_weights, self.masses.len())?;
        let radiation = self.pointwise_radiation.as_ref().ok_or(
            EnthalpyAdjointError::InvalidInput("endpoint has no retained pointwise radiation tangent"),
        )?;
        Ok(radiation.parameter_pullback(cx, outward_load_weights)?)
    }

    /// Physically rechecked endpoint and independently integrated energy audit.
    #[must_use]
    pub const fn primal(&self) -> &EnthalpyStepSolution {
        &self.primal
    }

    /// Convert a nodal temperature cotangent to a specific-enthalpy cotangent.
    /// Add any direct enthalpy objective/carry cotangent before `pullback`.
    pub fn temperature_pullback(
        &self,
        cx: &Cx<'_>,
        seed: &[f64],
    ) -> Result<Vec<f64>, EnthalpyAdjointError> {
        vector(cx, seed, self.masses.len())?;
        let mut result = Vec::with_capacity(seed.len());
        for (vertex, (&bar, &slope)) in seed.iter().zip(&self.slopes).enumerate() {
            if vertex % ASSEMBLY_TILE == 0 {
                poll(cx, vertex)?;
            }
            result.push(finite(bar * slope)?);
        }
        poll(cx, seed.len())?;
        Ok(result)
    }

    /// Contract an assembled nodal load [W] with the same full residual dual.
    /// Prescribed constraint rows contain no external load; their multiplier
    /// belongs to the bath-temperature control and must not enter heat, source,
    /// contact or radiation parameter contractions.
    pub fn nodal_load_pullback(
        &self,
        cx: &Cx<'_>,
        full_joule_multiplier: &[f64],
    ) -> Result<Vec<f64>, EnthalpyAdjointError> {
        vector(cx, full_joule_multiplier, self.masses.len())?;
        let mut load = Vec::with_capacity(self.masses.len());
        for (vertex, &lambda) in full_joule_multiplier.iter().enumerate() {
            if vertex % ASSEMBLY_TILE == 0 { poll(cx, vertex)?; }
            load.push(if self.prescribed[vertex] { 0.0 } else { finite(self.dt * lambda)? });
        }
        poll(cx, load.len())?;
        Ok(load)
    }

    /// Apply the exact endpoint Jacobian in residual-joule coordinates.
    pub fn apply_jacobian(
        &self,
        cx: &Cx<'_>,
        direction: &[f64],
    ) -> Result<Vec<f64>, EnthalpyAdjointError> {
        self.operator().action(cx, direction, false)
    }

    /// Apply its sparse/feedback transpose, including the correct slope side.
    pub fn apply_jacobian_transpose(
        &self,
        cx: &Cx<'_>,
        direction: &[f64],
    ) -> Result<Vec<f64>, EnthalpyAdjointError> {
        self.operator().action(cx, direction, true)
    }

    /// Solve the implicit discrete transpose and return history/source VJPs.
    /// `max_iterations` caps inner Krylov columns, not restart cycles. The
    /// shared physical operator checks its independently recomputed residual
    /// and polls cancellation before publishing any gradient.
    pub fn pullback(
        &self, cx: &Cx<'_>, seed: &[f64], config: LinearConfig,
    ) -> Result<EnthalpyStepGradient, EnthalpyAdjointError> {
        self.operator().pullback(cx, seed, config)
    }

    fn operator(&self) -> EnthalpyTangent<'_, '_> {
        EnthalpyTangent {
            mesh: &self.mesh, tangent: &self.tangent, slopes: &self.slopes,
            masses: &self.masses, prescribed: &self.prescribed,
            storage_diagonal: &self.storage_diagonal,
            previous_storage_diagonal: &self.previous_storage_diagonal,
            inverse_diagonal: &self.inverse_diagonal, dt: self.dt,
            feedback: &self.feedback, pointwise_radiation: self.pointwise_radiation.as_ref(),
        }
    }
}

impl EnthalpyTangent<'_, '_> {
    fn action(
        &self,
        cx: &Cx<'_>,
        direction: &[f64],
        transpose: bool,
    ) -> Result<Vec<f64>, EnthalpyAdjointError> {
        vector(cx, direction, self.masses.len())?;
        let mut output = vec![0.0; direction.len()];
        self.action_into(cx, direction, &mut output, transpose)?;
        Ok(output)
    }

    fn action_into(
        &self,
        cx: &Cx<'_>,
        x: &[f64],
        y: &mut [f64],
        transpose: bool,
    ) -> Result<(), EnthalpyAdjointError> {
        y.fill(0.0);
        for (row, &x_row) in x.iter().enumerate() {
            if row % ASSEMBLY_TILE == 0 {
                poll(cx, row)?;
            }
            if self.prescribed[row] {
                continue;
            }
            let (columns, entries) = self.tangent.row(row);
            if transpose {
                for (&column, &entry) in columns.iter().zip(entries) {
                    y[column] = finite((entry * x_row).mul_add(self.dt, y[column]))?;
                }
            } else {
                let mut sum = 0.0;
                for (&column, &entry) in columns.iter().zip(entries) {
                    sum = finite(entry.mul_add(x[column], sum))?;
                }
                y[row] = finite(self.dt * sum)?;
            }
        }
        if let Some(radiation) = &self.pointwise_radiation {
            if transpose {
                radiation.add_scaled_tangent_transpose(
                    cx, x, Some(&self.slopes), self.dt,
                    |row| !self.prescribed[row], y,
                )?;
            } else {
                radiation.add_scaled_tangent(
                    cx, x, Some(&self.slopes), self.dt,
                    |row| !self.prescribed[row], y,
                )?;
            }
        }
        for (row, value) in y.iter_mut().enumerate() {
            if row % ASSEMBLY_TILE == 0 {
                poll(cx, row)?;
            }
            let storage = if self.prescribed[row] {
                self.masses[row]
            } else {
                self.storage_diagonal[row]
            };
            *value = finite(storage.mul_add(x[row], *value))?;
        }
        for update in self.feedback {
            let (left, right) = if transpose {
                (&update.right, &update.left)
            } else {
                (&update.left, &update.right)
            };
            let mut contraction = 0.0;
            for (i, (&weight, &value)) in right.iter().zip(x).enumerate() {
                if i % ASSEMBLY_TILE == 0 {
                    poll(cx, i)?;
                }
                contraction = finite(weight.mul_add(value, contraction))?;
            }
            for (i, (value, &weight)) in y.iter_mut().zip(left).enumerate() {
                if i % ASSEMBLY_TILE == 0 {
                    poll(cx, i)?;
                }
                *value = finite(weight.mul_add(contraction, *value))?;
            }
        }
        poll(cx, x.len())?;
        Ok(())
    }

    /// Solve the implicit discrete transpose and return history/source VJPs.
    /// `max_iterations` is an exact inner-column cap here, not a cycle count.
    /// Restart is capped by dimension and remaining work. Checked basis and
    /// Hessenberg arithmetic precedes any Krylov allocation. Cancellation is
    /// polled inside both sparse actions and Jacobi, and between cycles.
    #[allow(clippy::too_many_lines)]
    pub fn pullback(
        &self,
        cx: &Cx<'_>,
        seed: &[f64],
        config: LinearConfig,
    ) -> Result<EnthalpyStepGradient, EnthalpyAdjointError> {
        let n = self.masses.len();
        vector(cx, seed, n)?;
        admit_linear(n, config)?;
        let scale = seed.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        let normalized: Vec<f64> = if scale == 0.0 {
            vec![0.0; n]
        } else {
            seed.iter().map(|x| x / scale).collect()
        };
        let failure = RefCell::new(None);
        let operator = Transpose {
            linearization: *self,
            cx,
            failure: &failure,
        };
        let restart = config.restart.min(n).min(config.max_iterations);
        let mut state = FgmresState::new(&normalized, restart);
        if scale != 0.0 {
            while state.rel_residual() >= config.tolerance && state.iters < config.max_iterations {
                poll(cx, state.iters)?;
                let before = state.iters;
                state.restart = restart.min(config.max_iterations - before);
                let progress = state.run_cancellable(
                    &operator,
                    &operator,
                    &normalized,
                    config.tolerance,
                    1,
                    cx,
                );
                match progress.progress {
                    SolverRunProgress::Complete => {}
                    SolverRunProgress::Paused => {
                        return Err(ConductionError::Cancelled {
                            stage: "spatial-enthalpy-adjoint",
                            at: state.iters,
                        }
                        .into());
                    }
                    SolverRunProgress::CallbackPanicked(callback) => {
                        return Err(EnthalpyError::SolverCallbackPanicked(callback).into());
                    }
                    SolverRunProgress::OperatorFailed(error) => {
                        return Err(EnthalpyError::SolverOperatorFailed(error).into());
                    }
                    SolverRunProgress::DimensionMismatch { .. } => {
                        return Err(EnthalpyAdjointError::InvalidInput(
                            "enthalpy transpose dimension changed",
                        ));
                    }
                }
                if let Some(error) = failure.take() {
                    return Err(error);
                }
                if state.iters == before {
                    break;
                }
            }
        }
        poll(cx, state.iters)?;
        let mut residual = self.action(cx, &state.x, true)?;
        for (value, &rhs) in residual.iter_mut().zip(&normalized) {
            *value = finite(rhs - *value)?;
        }
        let relative_residual =
            finite(norm2(&residual) / norm2(&normalized).max(f64::MIN_POSITIVE))?;
        if relative_residual >= config.tolerance {
            return Err(EnthalpyAdjointError::NotConverged {
                iterations: state.iters,
                relative_residual,
                tolerance: config.tolerance,
            });
        }
        let mut previous_specific_enthalpy = Vec::with_capacity(n);
        let mut prescribed_temperature = vec![0.0; n];
        for (row, value) in state.x.iter_mut().enumerate() {
            if row % ASSEMBLY_TILE == 0 {
                poll(cx, row)?;
            }
            *value = finite(*value * scale)?;
            if self.prescribed[row] {
                prescribed_temperature[row] =
                    finite(finite(self.masses[row] * *value)? / self.slopes[row])?;
                previous_specific_enthalpy.push(0.0);
            } else {
                previous_specific_enthalpy.push(
                    finite(self.previous_storage_diagonal[row] * *value)?,
                );
            }
        }
        let mut source_density = vec![0.0; n];
        for element in 0..self.mesh.element_count() {
            if element % ASSEMBLY_TILE == 0 {
                poll(cx, element)?;
            }
            let tet = self.mesh.complex().tets[element].map(|vertex| vertex as usize);
            let volume = self.mesh.element_volume(element);
            // Same consistent P1 source mass as the existing source assembler;
            // storage masses are lumped, but the source derivative is not.
            for (b, &vertex) in tet.iter().enumerate() {
                let mut value = 0.0;
                for (a, &row) in tet.iter().enumerate() {
                    if self.prescribed[row] { continue; }
                    let mass = if a == b { volume / 10.0 } else { volume / 20.0 };
                    value = finite(mass.mul_add(state.x[row], value))?;
                }
                source_density[vertex] = finite(self.dt.mul_add(value, source_density[vertex]))?;
            }
        }
        poll(cx, n)?;
        Ok(EnthalpyStepGradient {
            previous_specific_enthalpy,
            source_density,
            prescribed_temperature,
            adjoint: state.x,
            relative_residual,
            iterations: state.iters,
        })
    }
}

struct Transpose<'a, 'm, 'cx> {
    linearization: EnthalpyTangent<'a, 'm>,
    cx: &'a Cx<'cx>,
    failure: &'a RefCell<Option<EnthalpyAdjointError>>,
}

impl Transpose<'_, '_, '_> {
    fn retain(&self, result: Result<(), EnthalpyAdjointError>, output: &mut [f64]) {
        if let Err(error) = result {
            if self.failure.borrow().is_none() {
                *self.failure.borrow_mut() = Some(error);
            }
            output.fill(f64::NAN);
        }
    }
}

impl LinearOp for Transpose<'_, '_, '_> {
    fn n(&self) -> usize {
        self.linearization.masses.len()
    }
    fn apply(&self, x: &[f64], y: &mut [f64]) {
        self.retain(self.linearization.action_into(self.cx, x, y, true), y);
    }
    fn apply_transpose(&self, x: &[f64], y: &mut [f64]) {
        self.retain(self.linearization.action_into(self.cx, x, y, false), y);
    }
}

impl FlexiblePreconditioner for Transpose<'_, '_, '_> {
    fn apply(&self, _iteration: usize, residual: &[f64], output: &mut [f64]) {
        let result = (|| {
            for (row, value) in output.iter_mut().enumerate() {
                if row % ASSEMBLY_TILE == 0 {
                    poll(self.cx, row)?;
                }
                *value = finite(residual[row] * self.linearization.inverse_diagonal[row])?;
            }
            Ok(())
        })();
        self.retain(result, output);
    }
}

// Only active films make the old-state storage derivative depend on T(h).
// Its temperature kink/domain tests are independent of old conductivity or
// phase-fraction kinks, which do not enter the history storage term.
#[allow(clippy::float_cmp)]
fn storage_history_derivatives(
    cx: &Cx<'_>,
    storage: &EnthalpyBackwardEuler<'_, '_>,
    h: &[f64],
) -> Result<Vec<f64>, EnthalpyAdjointError> {
    if h.len() != storage.masses.len() {
        return Err(EnthalpyAdjointError::InvalidInput(
            "history storage derivatives require the original nodal shape",
        ));
    }
    let mut derivatives = storage.masses.clone();
    for (vertex, &value) in h.iter().enumerate() {
        if vertex % ASSEMBLY_TILE == 0 { poll(cx, vertex)?; }
        if !storage.has_film_storage(vertex) { continue; }
        let curve = storage.curve_for_vertex(vertex);
        let slope = |h| curve.temperature_derivative_at_specific_enthalpy(h)
            .map_err(|source| EnthalpyError::Phase { vertex, source });
        let derivative = slope(value)?;
        let knots = curve.knots();
        if let Ok(index) = knots.binary_search_by(|knot|
            knot.specific_enthalpy_j_kg.partial_cmp(&value).expect("finite admitted chart state"))
        {
            if index == 0 || index + 1 == knots.len() {
                return Err(EnthalpyAdjointError::ChartEndpoint {
                    vertex, specific_enthalpy_j_kg: value,
                });
            }
            let left_derivative = if let Some([_, cp]) = curve.sensible_heat_capacities_on_interval(index - 1) {
                1.0 / cp
            } else {
                slope(knots[index - 1].specific_enthalpy_j_kg)?
            };
            if left_derivative != derivative {
                return Err(EnthalpyAdjointError::ChartKink {
                    vertex, specific_enthalpy_j_kg: value,
                });
            }
        }
        let temperature = curve.values_at_specific_enthalpy(value)
            .map_err(|source| EnthalpyError::Phase { vertex, source })?.temperature_k;
        check_film_endpoint(storage, vertex, temperature, derivative)?;
        derivatives[vertex] = storage.storage_derivative(vertex, temperature, derivative)?;
    }
    poll(cx, h.len())?;
    Ok(derivatives)
}

// Exact segment equality is intentional: a tolerance would silently admit a
// genuine corner and claim a classical derivative for a nonsmooth chart.
#[allow(clippy::float_cmp)]
fn check_chart(
    cx: &Cx<'_>,
    storage: &EnthalpyBackwardEuler<'_, '_>,
    h: &[f64],
) -> Result<(), EnthalpyAdjointError> {
    if let Some(source) = storage.sourced_phase.as_ref() {
        source.admit_adjoint(cx, storage.mesh(), h)?;
    }
    for (vertex, &value) in h.iter().enumerate() {
        if vertex % ASSEMBLY_TILE == 0 {
            poll(cx, vertex)?;
        }
        let curve = storage.curve_for_vertex(vertex);
        if let Some(source) = storage.sourced_melting.as_ref() {
            if source.conductivity_kink_at(value, vertex)? {
                return Err(EnthalpyAdjointError::MaterialKink);
            }
        }
        let knots = curve.knots();
        if let Ok(index) = knots.binary_search_by(|knot| {
            knot.specific_enthalpy_j_kg
                .partial_cmp(&value)
                .expect("finite admitted chart state")
        }) {
            if index == 0 || index + 1 == knots.len() {
                return Err(EnthalpyAdjointError::ChartEndpoint {
                    vertex,
                    specific_enthalpy_j_kg: value,
                });
            }
            let slope = |h| {
                curve
                    .temperature_derivative_at_specific_enthalpy(h)
                    .map_err(|source| EnthalpyError::Phase { vertex, source })
            };
            let left_derivative = if let Some([_, cp]) = curve.sensible_heat_capacities_on_interval(index - 1) {
                1.0 / cp
            } else {
                slope(knots[index - 1].specific_enthalpy_j_kg)?
            };
            let temperature_kink = left_derivative != slope(value)?;
            let mut fraction_kink = false;
            if storage
                .phase_conductivity
                .as_ref()
                .is_some_and(|policy| policy.variable_vertices[vertex])
            {
                let fraction_slope = |h| {
                    curve
                        .liquid_mass_fraction_derivative_at_specific_enthalpy(h)
                        .map_err(|source| EnthalpyError::Phase { vertex, source })
                };
                fraction_kink = fraction_slope(knots[index - 1].specific_enthalpy_j_kg)?
                    != fraction_slope(value)?;
            }
            if temperature_kink || fraction_kink {
                return Err(EnthalpyAdjointError::ChartKink {
                    vertex,
                    specific_enthalpy_j_kg: value,
                });
            }
        }
        if storage.has_film_storage(vertex) {
            let temperature = curve.values_at_specific_enthalpy(value)
                .map_err(|source| EnthalpyError::Phase { vertex, source })?.temperature_k;
            let slope = curve.temperature_derivative_at_specific_enthalpy(value)
                .map_err(|source| EnthalpyError::Phase { vertex, source })?;
            check_film_endpoint(storage, vertex, temperature, slope)?;
        }
    }
    Ok(())
}

fn check_film_endpoint(
    storage: &EnthalpyBackwardEuler<'_, '_>, vertex: usize, temperature: f64, slope: f64,
) -> Result<(), EnthalpyAdjointError> {
    if slope > 0.0 && storage.film_temperature_endpoint(vertex, temperature) {
        Err(EnthalpyAdjointError::FilmStorageEndpoint { vertex, temperature_k: temperature })
    } else {
        Ok(())
    }
}

fn vector(cx: &Cx<'_>, values: &[f64], n: usize) -> Result<(), EnthalpyAdjointError> {
    poll(cx, 0)?;
    if values.len() != n {
        return Err(EnthalpyAdjointError::InvalidInput(
            "nodal vector length mismatch",
        ));
    }
    for (index, &value) in values.iter().enumerate() {
        if index % ASSEMBLY_TILE == 0 {
            poll(cx, index)?;
        }
        finite(value)?;
    }
    Ok(())
}

fn admit_linear(n: usize, config: LinearConfig) -> Result<(), EnthalpyAdjointError> {
    if config.restart == 0
        || config.max_iterations == 0
        || !config.tolerance.is_finite()
        || config.tolerance <= 0.0
        || config.tolerance >= 1.0
    {
        return Err(EnthalpyAdjointError::InvalidInput(
            "positive restart/inner-column budgets and tolerance in (0,1) required",
        ));
    }
    let r = config.restart;
    r.checked_add(1)
        .and_then(|v| v.checked_mul(r))
        .and_then(|h| {
            n.checked_mul(r.checked_mul(2)?.checked_add(16)?)?
                .checked_add(h)
        })
        .and_then(|v| v.checked_add(r.checked_mul(8)?))
        .and_then(|v| v.checked_add(config.max_iterations))
        .and_then(|v| v.checked_mul(std::mem::size_of::<f64>()))
        .filter(|&bytes| isize::try_from(bytes).is_ok())
        .ok_or(EnthalpyAdjointError::InvalidInput(
            "adjoint workspace size overflow",
        ))?;
    Ok(())
}

fn finite(value: f64) -> Result<f64, EnthalpyAdjointError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(EnthalpyAdjointError::NonFiniteArithmetic)
    }
}
