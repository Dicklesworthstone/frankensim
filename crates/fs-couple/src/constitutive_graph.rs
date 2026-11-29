//! Close material-law feedback outside the local constitutive DAG.
//!
//! Equations are data: dimensionally checked linear balances of native graph
//! inputs and outputs. Constitutive nonlinearity and memory remain in the law
//! nodes. The shared Newton--Krylov owner handles iteration; exact chain-rule
//! actions use the SAME committed history as every trial. Nothing publishes
//! history until the caller accepts the returned candidate. Balance equations
//! do not establish passivity, conservation or calibration of arbitrary laws.

/// Original material equations coupled to finite enthalpy and heat transport.
pub mod enthalpy;

/// The same material equations coupled to native spatial nodal enthalpy.
pub mod spatial;

use core::num::NonZeroUsize;
use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_material::graph::{ConstitutiveGraph, GraphError, GraphOutput};
use fs_ports::StableId;
use fs_ports::component::{
    Class, Component, PortLayout, PortSpec, PortTangent, Proposal, Receipt, StageResidual,
};
use fs_qty::Dims;
use fs_solver::{
    FgmresState, LinearOp, NewtonError, NewtonKrylovConfig, NewtonKrylovState, NewtonReport,
    NonlinearProblem, OperatorApplyError, SolverRunProgress,
};
use fs_sparse::precond::IdentityPrecond;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};

/// A named input or output, in the graph's original node/port vocabulary.
pub type PortKey = (String, String);

/// A normalized solver coordinate `x` means `input = scale_si * x`.
#[derive(Debug, Clone)]
pub struct MaterialUnknown {
    /// Original unconnected graph input to solve.
    pub input: PortKey,
    /// Required SI base dimensions of that input.
    pub dims: Dims,
    /// Positive physical input value represented by one normalized coordinate.
    pub scale_si: f64,
}

/// An equation term can close an external feedback edge without putting a
/// cycle inside the graph. Coefficients are dimensionless; differing physical
/// dimensions need a real conversion/geometry law node, not a numeric trick.
#[derive(Debug, Clone)]
pub enum MaterialValue {
    /// Original external input, either fixed or solved.
    Input(PortKey),
    /// Native node output evaluated from the same committed history.
    Output(PortKey),
}

/// `sum(coefficient * value) = target_si`, normalized by `scale_si`.
#[derive(Debug, Clone)]
pub struct MaterialEquation {
    /// Dimensionless coefficients multiplying original physical values.
    pub terms: Vec<(f64, MaterialValue)>,
    /// Common SI dimensions of every term and the target.
    pub dims: Dims,
    /// Prescribed physical right-hand side in those SI dimensions.
    pub target_si: f64,
    /// Positive physical residual corresponding to one normalized residual.
    pub scale_si: f64,
}

/// Explicit size, evaluation and nonlinear work limits for one proposal.
#[derive(Debug, Clone, Copy)]
pub struct MaterialGraphSolve {
    /// Maximum number of independent external inputs and balance equations.
    pub maximum_unknowns: usize,
    /// Maximum total terms across all equations.
    pub maximum_terms: usize,
    /// Value and Jacobian calls, including the independent final admission.
    pub maximum_evaluations: usize,
    /// Maximum Newton iterations in the native nonlinear solver.
    pub maximum_iterations: usize,
    /// Every final equation must satisfy this dimensionless absolute tolerance,
    /// even when Newton's relative criterion alone would accept it.
    pub equation_tolerance: f64,
    /// Existing Newton, linear-solve and globalization controls on scaled values.
    pub newton: NewtonKrylovConfig,
}

/// Refusals preserve the original law or solver failure and accepted history.
#[derive(Debug)]
pub enum MaterialGraphError {
    /// Invalid dimensions, bindings, scales, controls or numerical values.
    Invalid(&'static str),
    /// Original graph/source/history refusal, without a replacement law.
    Graph(GraphError),
    /// Native nonlinear solver configuration or arithmetic refusal.
    Newton(NewtonError),
    /// Native solver exhausted its convergence path; no history was accepted.
    NotConverged(NewtonReport),
    /// Fresh physical equations failed the independent normalized endpoint gate.
    EquationResidual {
        /// Largest absolute normalized equation defect.
        maximum: f64,
        /// Caller-supplied absolute normalized acceptance limit.
        tolerance: f64,
    },
    /// Native solver stopped before completing its admitted iteration work.
    Interrupted(SolverRunProgress),
    /// A value/Jacobian/final-admission call exceeded the evaluation allowance.
    EvaluationBudget,
    /// Shared execution context cancelled before a candidate was returned.
    Cancelled,
}
impl core::fmt::Display for MaterialGraphError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "constitutive material solve: {self:?}")
    }
}
impl std::error::Error for MaterialGraphError {}
impl From<GraphError> for MaterialGraphError {
    fn from(error: GraphError) -> Self {
        match error {
            GraphError::Cancelled => Self::Cancelled,
            other => Self::Graph(other),
        }
    }
}

/// A complete accepted numerical proposal, with original law state and outputs.
#[derive(Debug)]
pub struct MaterialGraphCandidate {
    /// Normalized solution, in the original unknown order.
    pub coordinates: Vec<f64>,
    /// Complete physical fixed and solved boundary inputs in SI units.
    pub external: BTreeMap<PortKey, f64>,
    /// Original node outputs and proposed aggregate history, accepted together.
    pub graph: GraphOutput,
    /// Largest fresh normalized equation residual; not a model-error bound.
    pub maximum_scaled_residual: f64,
    /// Report from the original Newton--Krylov owner.
    pub nonlinear: NewtonReport,
    /// Total value/Jacobian calls, including final physical admission.
    pub evaluations: usize,
}

/// Public residual/Jacobian adapter. All callbacks are pure with respect to
/// physical history; a source refusal latches and cannot become convergence.
/// Use `solve` to check the original failure before interpreting a solver
/// report, or check `take_failure` after directly using `NonlinearProblem`.
pub struct MaterialGraphResidual<'a, 'scope> {
    cx: &'a Cx<'scope>,
    graph: &'a ConstitutiveGraph,
    version: u64,
    state: &'a [f64],
    fixed: BTreeMap<PortKey, f64>,
    unknowns: Vec<MaterialUnknown>,
    equations: Vec<MaterialEquation>,
    controls: MaterialGraphSolve,
    evaluations: Cell<usize>,
    failed: Cell<bool>,
    failure: RefCell<Option<MaterialGraphError>>,
}

impl<'a, 'scope> MaterialGraphResidual<'a, 'scope> {
    /// Admit a square, dimensionally consistent feedback block over the original
    /// graph and committed state schema. An empty block admits prescribed-input
    /// material evolution: the native solver still evaluates the complete graph
    /// and the final source/history proposal, with zero nonlinear iterations.
    /// Fixed values and unknowns may name only external inputs; constitutive
    /// history remains borrowed and unchanged.
    pub fn new(
        cx: &'a Cx<'scope>,
        graph: &'a ConstitutiveGraph,
        version: u64,
        state: &'a [f64],
        fixed: BTreeMap<PortKey, f64>,
        unknowns: Vec<MaterialUnknown>,
        equations: Vec<MaterialEquation>,
        controls: MaterialGraphSolve,
    ) -> Result<Self, MaterialGraphError> {
        cx.checkpoint().map_err(|_| MaterialGraphError::Cancelled)?;
        controls
            .newton
            .validate()
            .map_err(MaterialGraphError::Newton)?;
        if unknowns.len() != equations.len()
            || unknowns.len() > controls.maximum_unknowns
            || controls.maximum_evaluations == 0
            || controls.maximum_iterations == 0
            || !positive(controls.equation_tolerance)
        {
            return Err(MaterialGraphError::Invalid(
                "square system and positive finite work/tolerance controls required",
            ));
        }
        graph.state_schema().decode(version, state)?;
        let mut keys = BTreeSet::new();
        for unknown in &unknowns {
            if !positive(unknown.scale_si)
                || !keys.insert(unknown.input.clone())
                || fixed.contains_key(&unknown.input)
                || graph.external_input_dims(&unknown.input.0, &unknown.input.1)
                    != Some(unknown.dims)
            {
                return Err(MaterialGraphError::Invalid(
                    "unknown must be a unique, dimensioned, unfixed external input with a positive scale",
                ));
            }
        }
        for ((node, port), value) in &fixed {
            if !value.is_finite() || graph.external_input_dims(node, port).is_none() {
                return Err(MaterialGraphError::Invalid(
                    "fixed values must name finite external graph inputs",
                ));
            }
        }
        let mut terms = 0usize;
        for equation in &equations {
            terms = terms
                .checked_add(equation.terms.len())
                .ok_or(MaterialGraphError::Invalid("equation term budget overflow"))?;
            if terms > controls.maximum_terms
                || equation.terms.is_empty()
                || !positive(equation.scale_si)
                || !equation.target_si.is_finite()
            {
                return Err(MaterialGraphError::Invalid(
                    "equation terms, scale, target or budget invalid",
                ));
            }
            for (coefficient, value) in &equation.terms {
                let dims = match value {
                    MaterialValue::Input((node, port)) => graph.external_input_dims(node, port),
                    MaterialValue::Output((node, port)) => graph.output_dims(node, port),
                };
                if !coefficient.is_finite() || *coefficient == 0.0 || dims != Some(equation.dims) {
                    return Err(MaterialGraphError::Invalid(
                        "equation term dimensions or coefficient invalid",
                    ));
                }
            }
        }
        Ok(Self {
            cx,
            graph,
            version,
            state,
            fixed,
            unknowns,
            equations,
            controls,
            evaluations: Cell::new(0),
            failed: Cell::new(false),
            failure: RefCell::new(None),
        })
    }

    /// Whether a solver callback has permanently refused this proposal.
    pub fn has_failed(&self) -> bool {
        self.failed.get()
    }
    /// Consumed value/Jacobian evaluations, including unsuccessful proposals.
    /// A containing physical solve can bound all nested work with this count.
    pub fn evaluations(&self) -> usize {
        self.evaluations.get()
    }
    /// Taking the first error does not clear the permanent failure latch.
    pub fn take_failure(&self) -> Option<MaterialGraphError> {
        self.failure.borrow_mut().take()
    }

    fn external(
        &self,
        x: &[f64],
        direction: bool,
    ) -> Result<BTreeMap<PortKey, f64>, MaterialGraphError> {
        if x.len() != self.unknowns.len() {
            return Err(MaterialGraphError::Invalid("coordinate dimension mismatch"));
        }
        let mut external = if direction {
            BTreeMap::new()
        } else {
            self.fixed.clone()
        };
        for (unknown, value) in self.unknowns.iter().zip(x) {
            let value = unknown.scale_si * value;
            if !value.is_finite() {
                return Err(MaterialGraphError::Invalid("nonfinite scaled input"));
            }
            external.insert(unknown.input.clone(), value);
        }
        Ok(external)
    }

    fn equations(
        &self,
        external: &BTreeMap<PortKey, f64>,
        outputs: &BTreeMap<PortKey, f64>,
        direction: bool,
    ) -> Result<Vec<f64>, MaterialGraphError> {
        self.equations
            .iter()
            .map(|equation| {
                let mut sum = if direction { 0.0 } else { -equation.target_si };
                for (coefficient, value) in &equation.terms {
                    let value = match value {
                        MaterialValue::Input(key) if direction => {
                            external.get(key).copied().unwrap_or(0.0)
                        }
                        MaterialValue::Input(key) => *external
                            .get(key)
                            .ok_or(MaterialGraphError::Invalid("unfed equation input"))?,
                        MaterialValue::Output(key) => *outputs
                            .get(key)
                            .ok_or(MaterialGraphError::Invalid("missing equation output"))?,
                    };
                    sum += coefficient * value;
                }
                let value = sum / equation.scale_si;
                if !value.is_finite() {
                    return Err(MaterialGraphError::Invalid(
                        "unrepresentable equation residual",
                    ));
                }
                Ok(value)
            })
            .collect()
    }

    fn begin(&self) -> Result<(), MaterialGraphError> {
        self.cx
            .checkpoint()
            .map_err(|_| MaterialGraphError::Cancelled)?;
        if self.failed.get() {
            return Err(MaterialGraphError::Invalid(
                "material solve previously refused",
            ));
        }
        if self.evaluations.get() >= self.controls.maximum_evaluations {
            return Err(MaterialGraphError::EvaluationBudget);
        }
        self.evaluations.set(self.evaluations.get() + 1);
        Ok(())
    }

    fn values(
        &self,
        x: &[f64],
    ) -> Result<(BTreeMap<PortKey, f64>, GraphOutput, Vec<f64>), MaterialGraphError> {
        self.begin()?;
        let external = self.external(x, false)?;
        let value = self
            .graph
            .execute_cancellable(self.version, self.state, &external, || {
                self.cx.checkpoint().is_err()
            })?;
        let residual = self.equations(&external, &value.outputs, false)?;
        Ok((external, value, residual))
    }

    fn publish(&self, result: Result<Vec<f64>, MaterialGraphError>, output: &mut [f64]) {
        output.fill(f64::NAN);
        let result = if output.len() == self.dimension() {
            result
        } else {
            Err(MaterialGraphError::Invalid(
                "solver output dimension mismatch",
            ))
        };
        match result {
            Ok(value) => output.copy_from_slice(&value),
            Err(error) => {
                if !self.failed.replace(true) {
                    *self.failure.borrow_mut() = Some(error);
                }
            }
        }
    }

    /// Solve and independently admit the final physical residual. Neither
    /// failure nor any number of Newton/Jacobian probes advances law memory.
    pub fn solve(
        &self,
        initial_coordinates: Vec<f64>,
    ) -> Result<MaterialGraphCandidate, MaterialGraphError> {
        let constructed = NewtonKrylovState::new(self, initial_coordinates, self.controls.newton);
        if let Some(error) = self.take_failure() {
            return Err(error);
        }
        let mut solver = constructed.map_err(MaterialGraphError::Newton)?;
        let run = solver.run_controlled(self, self.controls.maximum_iterations, &mut || {
            self.has_failed() || self.cx.checkpoint().is_err()
        });
        if let Some(error) = self.take_failure() {
            return Err(error);
        }
        self.cx
            .checkpoint()
            .map_err(|_| MaterialGraphError::Cancelled)?;
        if run.progress != SolverRunProgress::Complete {
            return Err(MaterialGraphError::Interrupted(run.progress));
        }
        if !run.report.converged {
            return Err(MaterialGraphError::NotConverged(run.report));
        }
        let (external, graph, residual) = self.values(&solver.x)?;
        let maximum = residual.into_iter().map(f64::abs).fold(0.0, f64::max);
        if maximum > self.controls.equation_tolerance {
            return Err(MaterialGraphError::EquationResidual {
                maximum,
                tolerance: self.controls.equation_tolerance,
            });
        }
        self.cx
            .checkpoint()
            .map_err(|_| MaterialGraphError::Cancelled)?;
        Ok(MaterialGraphCandidate {
            coordinates: solver.x,
            external,
            graph,
            maximum_scaled_residual: maximum,
            nonlinear: run.report,
            evaluations: self.evaluations.get(),
        })
    }
    /// Exact transposed Jacobian action `output = (d residual / d x)^T cotangent`
    /// evaluated at normalized coordinates `x` using reverse-mode propagation
    /// through the graph's per-node consistent tangents. Uses the same failure
    /// latching and evaluation budget as [`NonlinearProblem::jacobian_apply`].
    pub fn jacobian_transpose_apply(&self, x: &[f64], cotangent: &[f64], output: &mut [f64]) {
        let result = (|| {
            self.begin()?;
            let external = self.external(x, false)?;
            if cotangent.len() != self.equations.len() {
                return Err(MaterialGraphError::Invalid("cotangent dimension mismatch"));
            }
            if cotangent.iter().any(|value| !value.is_finite()) {
                return Err(MaterialGraphError::Invalid("nonfinite equation cotangent"));
            }
            let (direct_in, bar_out) = accumulate_equation_cotangents(&self.equations, cotangent)?;
            let adjoint =
                self.graph
                    .adjoint(self.version, self.state, &external, &bar_out, || {
                        self.cx.checkpoint().is_err()
                    })?;
            collect_unknown_cotangents(&self.unknowns, &direct_in, &adjoint.input_cotangent)
        })();
        self.publish(result, output);
    }
}

impl NonlinearProblem for MaterialGraphResidual<'_, '_> {
    fn dimension(&self) -> usize {
        self.unknowns.len()
    }
    fn residual(&self, x: &[f64], output: &mut [f64]) {
        self.publish(self.values(x).map(|(_, _, residual)| residual), output);
    }
    fn jacobian_apply(&self, x: &[f64], direction: &[f64], output: &mut [f64]) {
        let result = (|| {
            self.begin()?;
            let external = self.external(x, false)?;
            let direction = self.external(direction, true)?;
            let value =
                self.graph
                    .linearize(self.version, self.state, &external, &direction, || {
                        self.cx.checkpoint().is_err()
                    })?;
            self.equations(&direction, &value.output_direction, true)
        })();
        self.publish(result, output);
    }
}

fn accumulate_equation_cotangents(
    equations: &[MaterialEquation],
    cotangent: &[f64],
) -> Result<(BTreeMap<PortKey, f64>, BTreeMap<PortKey, f64>), MaterialGraphError> {
    let mut direct_in: BTreeMap<PortKey, f64> = BTreeMap::new();
    let mut bar_out: BTreeMap<PortKey, f64> = BTreeMap::new();
    for (equation, &bar_r) in equations.iter().zip(cotangent) {
        if bar_r == 0.0 {
            continue;
        }
        let weight = bar_r / equation.scale_si;
        if !weight.is_finite() {
            return Err(MaterialGraphError::Invalid(
                "unrepresentable equation cotangent weight",
            ));
        }
        for (coefficient, value) in &equation.terms {
            let contribution = coefficient * weight;
            if !contribution.is_finite() {
                return Err(MaterialGraphError::Invalid(
                    "unrepresentable equation cotangent term",
                ));
            }
            match value {
                MaterialValue::Input(key) => {
                    let slot = direct_in.entry(key.clone()).or_insert(0.0);
                    *slot += contribution;
                    if !slot.is_finite() {
                        return Err(MaterialGraphError::Invalid(
                            "unrepresentable input cotangent sum",
                        ));
                    }
                }
                MaterialValue::Output(key) => {
                    let slot = bar_out.entry(key.clone()).or_insert(0.0);
                    *slot += contribution;
                    if !slot.is_finite() {
                        return Err(MaterialGraphError::Invalid(
                            "unrepresentable output cotangent sum",
                        ));
                    }
                }
            }
        }
    }
    Ok((direct_in, bar_out))
}

fn collect_unknown_cotangents(
    unknowns: &[MaterialUnknown],
    direct_in: &BTreeMap<PortKey, f64>,
    graph_in: &BTreeMap<PortKey, f64>,
) -> Result<Vec<f64>, MaterialGraphError> {
    unknowns
        .iter()
        .map(|unknown| {
            let direct = direct_in.get(&unknown.input).copied().unwrap_or(0.0);
            let propagated = graph_in.get(&unknown.input).copied().unwrap_or(0.0);
            let value = unknown.scale_si * (direct + propagated);
            if !value.is_finite() {
                return Err(MaterialGraphError::Invalid(
                    "unrepresentable unknown cotangent",
                ));
            }
            Ok(value)
        })
        .collect()
}

/// Binding from one typed Component signal input port to an unconnected
/// external input of a [`ConstitutiveGraph`].
#[derive(Debug, Clone)]
pub struct ConstitutiveInputPort {
    /// Component port identifier.
    pub id: StableId,
    /// Unconnected external graph input `(node, port)` driven by this port.
    pub target: PortKey,
    /// Required SI dimensions (verified against the graph at admission).
    pub dims: Dims,
}

/// Binding from a [`ConstitutiveGraph`] value (an external/solved input or a
/// node output) to one typed Component signal output port.
#[derive(Debug, Clone)]
pub struct ConstitutiveOutputPort {
    /// Component port identifier.
    pub id: StableId,
    /// Graph input or node output published on this port.
    pub source: MaterialValue,
    /// Required SI dimensions (verified against the graph at admission).
    pub dims: Dims,
}

/// Executable [`Component`], [`PortTangent`], and [`StageResidual`] adapter
/// over a [`ConstitutiveGraph`] and its optional closed algebraic feedback
/// equations.
///
/// Internal law history is owned by the system as `State = Vec<f64>` matching
/// `graph.state_schema()`. External signals enter through typed
/// [`ConstitutiveInputPort`] bindings and leave through typed
/// [`ConstitutiveOutputPort`] bindings; internal feedback equations close
/// `unknowns` via the shared Newton--Krylov solver in `propose` and expose the
/// exact stage residual, JVP, and reverse-mode VJP (via
/// [`ConstitutiveGraph::adjoint`]) through [`StageResidual`]. [`PortTangent`]
/// differentiates along the implicit feedback manifold via the Implicit
/// Function Theorem using matrix-free FGMRES solves on the exact forward and
/// transposed graph tangents.
pub struct ConstitutiveGraphComponent {
    graph: ConstitutiveGraph,
    state_version: u64,
    state_len: usize,
    fixed: BTreeMap<PortKey, f64>,
    input_ports: Vec<ConstitutiveInputPort>,
    output_ports: Vec<ConstitutiveOutputPort>,
    ports: Vec<PortSpec>,
    unknowns: Vec<MaterialUnknown>,
    equations: Vec<MaterialEquation>,
    initial_coordinates: Vec<f64>,
    controls: MaterialGraphSolve,
}

impl ConstitutiveGraphComponent {
    /// Admit a [`ConstitutiveGraph`] with typed signal ports and optional
    /// square algebraic feedback equations onto the [`Component`] contract.
    ///
    /// # Errors
    /// Refuses mismatched dimensions, duplicate or overlapping port/fixed/
    /// unknown bindings, invalid equations or budgets, nonfinite constants, or
    /// invalid port layouts.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        graph: ConstitutiveGraph,
        fixed: BTreeMap<PortKey, f64>,
        input_ports: Vec<ConstitutiveInputPort>,
        output_ports: Vec<ConstitutiveOutputPort>,
        unknowns: Vec<MaterialUnknown>,
        equations: Vec<MaterialEquation>,
        initial_coordinates: Vec<f64>,
        controls: MaterialGraphSolve,
    ) -> Result<Self, MaterialGraphError> {
        controls
            .newton
            .validate()
            .map_err(MaterialGraphError::Newton)?;
        if unknowns.len() != equations.len()
            || unknowns.len() > controls.maximum_unknowns
            || initial_coordinates.len() != unknowns.len()
            || initial_coordinates.iter().any(|value| !value.is_finite())
            || controls.maximum_evaluations == 0
            || controls.maximum_iterations == 0
            || !positive(controls.equation_tolerance)
        {
            return Err(MaterialGraphError::Invalid(
                "square feedback block, finite initial coordinates, and positive work/tolerance controls required",
            ));
        }

        let mut assigned_inputs = BTreeSet::new();
        for ((node, port), &value) in &fixed {
            if !value.is_finite() || graph.external_input_dims(node, port).is_none() {
                return Err(MaterialGraphError::Invalid(
                    "fixed values must name finite external graph inputs",
                ));
            }
            assigned_inputs.insert((node.clone(), port.clone()));
        }

        let mut ports = Vec::with_capacity(input_ports.len() + output_ports.len());
        for binding in &input_ports {
            if graph.external_input_dims(&binding.target.0, &binding.target.1) != Some(binding.dims)
                || !assigned_inputs.insert(binding.target.clone())
            {
                return Err(MaterialGraphError::Invalid(
                    "input port must bind a unique, dimensioned external graph input",
                ));
            }
            ports.push(PortSpec::signal_in_with_dims(
                binding.id.clone(),
                NonZeroUsize::MIN,
                binding.dims,
            ));
        }

        for unknown in &unknowns {
            if !positive(unknown.scale_si)
                || graph.external_input_dims(&unknown.input.0, &unknown.input.1)
                    != Some(unknown.dims)
                || !assigned_inputs.insert(unknown.input.clone())
            {
                return Err(MaterialGraphError::Invalid(
                    "unknown must bind a unique, dimensioned, unfixed external graph input with positive scale",
                ));
            }
        }

        for binding in &output_ports {
            let dims = match &binding.source {
                MaterialValue::Input((node, port)) => graph.external_input_dims(node, port),
                MaterialValue::Output((node, port)) => graph.output_dims(node, port),
            };
            if dims != Some(binding.dims) {
                return Err(MaterialGraphError::Invalid(
                    "output port must bind a declared graph value with matching dimensions",
                ));
            }
            ports.push(PortSpec::signal_out_with_dims(
                binding.id.clone(),
                NonZeroUsize::MIN,
                binding.dims,
            ));
        }

        PortLayout::new(&ports)
            .map_err(|_| MaterialGraphError::Invalid("duplicate or invalid component port spec"))?;

        let mut terms = 0usize;
        for equation in &equations {
            terms = terms
                .checked_add(equation.terms.len())
                .ok_or(MaterialGraphError::Invalid("equation term budget overflow"))?;
            if terms > controls.maximum_terms
                || equation.terms.is_empty()
                || !positive(equation.scale_si)
                || !equation.target_si.is_finite()
            {
                return Err(MaterialGraphError::Invalid(
                    "equation terms, scale, target or budget invalid",
                ));
            }
            for (coefficient, value) in &equation.terms {
                let dims = match value {
                    MaterialValue::Input((node, port)) => graph.external_input_dims(node, port),
                    MaterialValue::Output((node, port)) => graph.output_dims(node, port),
                };
                if !coefficient.is_finite() || *coefficient == 0.0 || dims != Some(equation.dims) {
                    return Err(MaterialGraphError::Invalid(
                        "equation term dimensions or coefficient invalid",
                    ));
                }
            }
        }

        let schema = graph.state_schema();
        let state_version = schema.version();
        let state_len = schema.total_slots();

        Ok(Self {
            graph,
            state_version,
            state_len,
            fixed,
            input_ports,
            output_ports,
            ports,
            unknowns,
            equations,
            initial_coordinates,
            controls,
        })
    }

    /// Borrow the underlying [`ConstitutiveGraph`].
    #[must_use]
    pub fn graph(&self) -> &ConstitutiveGraph {
        &self.graph
    }

    /// Solve the internal feedback equations for the converged stage unknowns
    /// `z` at `(old, dt_s, inputs)` using the exact same Newton--Krylov call as
    /// [`Component::propose`].
    ///
    /// # Errors
    /// Returns any validation, graph, solver, or cancellation refusal.
    pub fn solve_stage(
        &self,
        old: &[f64],
        dt_s: f64,
        inputs: &[f64],
        cx: &Cx<'_>,
    ) -> Result<Vec<f64>, MaterialGraphError> {
        self.validate_step(old, dt_s, inputs)?;
        let candidate = self.solve_internal(old, inputs, cx)?;
        Ok(candidate.coordinates)
    }

    fn validate_state(&self, state: &[f64]) -> Result<(), MaterialGraphError> {
        if state.len() != self.state_len {
            return Err(MaterialGraphError::Invalid(
                "constitutive component state length mismatch",
            ));
        }
        if state.iter().any(|value| !value.is_finite()) {
            return Err(MaterialGraphError::Invalid(
                "constitutive component state must be finite",
            ));
        }
        self.graph
            .state_schema()
            .decode(self.state_version, state)?;
        Ok(())
    }

    fn validate_step(
        &self,
        old: &[f64],
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<(), MaterialGraphError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(MaterialGraphError::Invalid(
                "positive finite step duration required",
            ));
        }
        if inputs.len() != self.input_ports.len() || inputs.iter().any(|value| !value.is_finite()) {
            return Err(MaterialGraphError::Invalid(
                "complete finite component inputs required",
            ));
        }
        self.validate_state(old)
    }

    fn merged_fixed(&self, inputs: &[f64]) -> BTreeMap<PortKey, f64> {
        let mut map = self.fixed.clone();
        for (binding, &value) in self.input_ports.iter().zip(inputs) {
            map.insert(binding.target.clone(), value);
        }
        map
    }

    fn external_from_stage(
        &self,
        inputs: &[f64],
        z: &[f64],
    ) -> Result<BTreeMap<PortKey, f64>, MaterialGraphError> {
        if z.len() != self.unknowns.len() {
            return Err(MaterialGraphError::Invalid("stage unknown dimension mismatch"));
        }
        let mut external = self.merged_fixed(inputs);
        for (unknown, &coord) in self.unknowns.iter().zip(z) {
            let value = unknown.scale_si * coord;
            if !value.is_finite() {
                return Err(MaterialGraphError::Invalid("nonfinite scaled unknown"));
            }
            external.insert(unknown.input.clone(), value);
        }
        Ok(external)
    }

    fn direction_from_inputs(
        &self,
        d_inputs: &[f64],
    ) -> Result<BTreeMap<PortKey, f64>, MaterialGraphError> {
        if d_inputs.len() != self.input_ports.len()
            || d_inputs.iter().any(|value| !value.is_finite())
        {
            return Err(MaterialGraphError::Invalid(
                "complete finite input direction required",
            ));
        }
        let mut direction = BTreeMap::new();
        for (binding, &value) in self.input_ports.iter().zip(d_inputs) {
            direction.insert(binding.target.clone(), value);
        }
        Ok(direction)
    }

    fn direction_from_stage(
        &self,
        dz: &[f64],
    ) -> Result<BTreeMap<PortKey, f64>, MaterialGraphError> {
        if dz.len() != self.unknowns.len() {
            return Err(MaterialGraphError::Invalid("stage direction dimension mismatch"));
        }
        let mut direction = BTreeMap::new();
        for (unknown, &coord) in self.unknowns.iter().zip(dz) {
            let value = unknown.scale_si * coord;
            if !value.is_finite() {
                return Err(MaterialGraphError::Invalid("nonfinite scaled stage direction"));
            }
            direction.insert(unknown.input.clone(), value);
        }
        Ok(direction)
    }

    fn eval_equations(
        &self,
        external: &BTreeMap<PortKey, f64>,
        outputs: &BTreeMap<PortKey, f64>,
        direction: bool,
    ) -> Result<Vec<f64>, MaterialGraphError> {
        self.equations
            .iter()
            .map(|equation| {
                let mut sum = if direction { 0.0 } else { -equation.target_si };
                for (coefficient, value) in &equation.terms {
                    let term = match value {
                        MaterialValue::Input(key) if direction => {
                            external.get(key).copied().unwrap_or(0.0)
                        }
                        MaterialValue::Input(key) => *external
                            .get(key)
                            .ok_or(MaterialGraphError::Invalid("unfed equation input"))?,
                        MaterialValue::Output(key) => *outputs
                            .get(key)
                            .ok_or(MaterialGraphError::Invalid("missing equation output"))?,
                    };
                    sum += coefficient * term;
                }
                let scaled = sum / equation.scale_si;
                if !scaled.is_finite() {
                    return Err(MaterialGraphError::Invalid(
                        "unrepresentable equation residual",
                    ));
                }
                Ok(scaled)
            })
            .collect()
    }

    fn extract_outputs(
        &self,
        external: &BTreeMap<PortKey, f64>,
        graph_outputs: &BTreeMap<PortKey, f64>,
        direction: bool,
    ) -> Result<Vec<f64>, MaterialGraphError> {
        self.output_ports
            .iter()
            .map(|binding| {
                let value = match &binding.source {
                    MaterialValue::Input(key) if direction => {
                        external.get(key).copied().unwrap_or(0.0)
                    }
                    MaterialValue::Input(key) => *external
                        .get(key)
                        .ok_or(MaterialGraphError::Invalid("missing bound input output"))?,
                    MaterialValue::Output(key) => *graph_outputs
                        .get(key)
                        .ok_or(MaterialGraphError::Invalid("missing bound node output"))?,
                };
                if !value.is_finite() {
                    return Err(MaterialGraphError::Invalid("nonfinite component output"));
                }
                Ok(value)
            })
            .collect()
    }

    fn solve_internal(
        &self,
        old: &[f64],
        inputs: &[f64],
        cx: &Cx<'_>,
    ) -> Result<MaterialGraphCandidate, MaterialGraphError> {
        let residual = MaterialGraphResidual::new(
            cx,
            &self.graph,
            self.state_version,
            old,
            self.merged_fixed(inputs),
            self.unknowns.clone(),
            self.equations.clone(),
            self.controls,
        )?;
        residual.solve(self.initial_coordinates.clone())
    }

    fn accumulate_output_cotangents(
        &self,
        bar_outputs: &[f64],
        direct_in: &mut BTreeMap<PortKey, f64>,
        bar_out: &mut BTreeMap<PortKey, f64>,
    ) -> Result<(), MaterialGraphError> {
        if bar_outputs.len() != self.output_ports.len()
            || bar_outputs.iter().any(|value| !value.is_finite())
        {
            return Err(MaterialGraphError::Invalid(
                "complete finite output cotangent required",
            ));
        }
        for (binding, &bar_y) in self.output_ports.iter().zip(bar_outputs) {
            if bar_y == 0.0 {
                continue;
            }
            match &binding.source {
                MaterialValue::Input(key) => {
                    let slot = direct_in.entry(key.clone()).or_insert(0.0);
                    *slot += bar_y;
                    if !slot.is_finite() {
                        return Err(MaterialGraphError::Invalid(
                            "unrepresentable output input cotangent",
                        ));
                    }
                }
                MaterialValue::Output(key) => {
                    let slot = bar_out.entry(key.clone()).or_insert(0.0);
                    *slot += bar_y;
                    if !slot.is_finite() {
                        return Err(MaterialGraphError::Invalid(
                            "unrepresentable output cotangent",
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    fn solve_stage_linear(
        &self,
        old: &[f64],
        external: &BTreeMap<PortKey, f64>,
        rhs: &[f64],
        transpose: bool,
        cx: &Cx<'_>,
    ) -> Result<Vec<f64>, MaterialGraphError> {
        let n = self.unknowns.len();
        if rhs.len() != n || rhs.iter().any(|value| !value.is_finite()) {
            return Err(MaterialGraphError::Invalid("finite linear RHS required"));
        }
        if rhs.iter().all(|&value| value == 0.0) {
            return Ok(vec![0.0; n]);
        }
        let op = StageJacobianOp {
            cx,
            component: self,
            old,
            external,
            transpose,
            failed: Cell::new(false),
            failure: RefCell::new(None),
        };
        let restart = n.clamp(1, 32);
        let max_cycles = 8;
        let target_tol = 4.0 * f64::EPSILON;
        let admit_tol = self.controls.equation_tolerance.max(1.0e-11);
        let mut solver = FgmresState::new(rhs, restart);
        let run = solver.run_cancellable(&op, &IdentityPrecond, rhs, target_tol, max_cycles, cx);
        if let Some(error) = op.failure.borrow_mut().take() {
            return Err(error);
        }
        cx.checkpoint().map_err(|_| MaterialGraphError::Cancelled)?;
        if run.progress != SolverRunProgress::Complete {
            return Err(MaterialGraphError::Interrupted(run.progress));
        }
        if !run.report.rel_residual.is_finite() || run.report.rel_residual > admit_tol {
            return Err(MaterialGraphError::EquationResidual {
                maximum: run.report.rel_residual,
                tolerance: admit_tol,
            });
        }
        if solver.x.iter().any(|value| !value.is_finite()) {
            return Err(MaterialGraphError::Invalid("nonfinite IFT linear solution"));
        }
        Ok(solver.x)
    }
}

struct StageJacobianOp<'a, 'scope> {
    cx: &'a Cx<'scope>,
    component: &'a ConstitutiveGraphComponent,
    old: &'a [f64],
    external: &'a BTreeMap<PortKey, f64>,
    transpose: bool,
    failed: Cell<bool>,
    failure: RefCell<Option<MaterialGraphError>>,
}

impl StageJacobianOp<'_, '_> {
    fn apply_dir(&self, v: &[f64], out: &mut [f64], transposed: bool) {
        out.fill(f64::NAN);
        let result = (|| -> Result<Vec<f64>, MaterialGraphError> {
            self.cx
                .checkpoint()
                .map_err(|_| MaterialGraphError::Cancelled)?;
            if self.failed.get() {
                return Err(MaterialGraphError::Invalid(
                    "stage linear operator previously refused",
                ));
            }
            if transposed {
                if v.len() != self.component.equations.len()
                    || v.iter().any(|value| !value.is_finite())
                {
                    return Err(MaterialGraphError::Invalid("invalid transposed linear input"));
                }
                let (direct_in, bar_out) =
                    accumulate_equation_cotangents(&self.component.equations, v)?;
                let adj = self.component.graph.adjoint(
                    self.component.state_version,
                    self.old,
                    self.external,
                    &bar_out,
                    || self.cx.checkpoint().is_err(),
                )?;
                collect_unknown_cotangents(&self.component.unknowns, &direct_in, &adj.input_cotangent)
            } else {
                let direction = self.component.direction_from_stage(v)?;
                let lin = self.component.graph.linearize(
                    self.component.state_version,
                    self.old,
                    self.external,
                    &direction,
                    || self.cx.checkpoint().is_err(),
                )?;
                self.component
                    .eval_equations(&direction, &lin.output_direction, true)
            }
        })();
        match result {
            Ok(values) if values.len() == out.len() => out.copy_from_slice(&values),
            Ok(_) => {
                if !self.failed.replace(true) {
                    *self.failure.borrow_mut() = Some(MaterialGraphError::Invalid(
                        "stage linear operator output dimension mismatch",
                    ));
                }
            }
            Err(error) => {
                if !self.failed.replace(true) {
                    *self.failure.borrow_mut() = Some(error);
                }
            }
        }
    }
}

impl LinearOp for StageJacobianOp<'_, '_> {
    fn n(&self) -> usize {
        self.component.unknowns.len()
    }

    fn apply(&self, x: &[f64], y: &mut [f64]) {
        self.apply_dir(x, y, self.transpose);
    }

    fn apply_transpose(&self, x: &[f64], y: &mut [f64]) {
        self.apply_dir(x, y, !self.transpose);
    }

    fn apply_controlled(
        &self,
        x: &[f64],
        y: &mut [f64],
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<(), OperatorApplyError> {
        if cancelled() {
            return Err(OperatorApplyError::Interrupted);
        }
        self.apply(x, y);
        if cancelled() {
            return Err(OperatorApplyError::Interrupted);
        }
        Ok(())
    }

    fn apply_transpose_controlled(
        &self,
        x: &[f64],
        y: &mut [f64],
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<(), OperatorApplyError> {
        if cancelled() {
            return Err(OperatorApplyError::Interrupted);
        }
        self.apply_transpose(x, y);
        if cancelled() {
            return Err(OperatorApplyError::Interrupted);
        }
        Ok(())
    }
}

impl Component for ConstitutiveGraphComponent {
    type State = Vec<f64>;
    type Error = MaterialGraphError;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &Vec<f64>) -> Result<f64, MaterialGraphError> {
        self.validate_state(state)?;
        Ok(0.0)
    }

    fn propose(
        &self,
        old: &Vec<f64>,
        dt_s: f64,
        inputs: &[f64],
        new: &mut Vec<f64>,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, MaterialGraphError> {
        cx.checkpoint().map_err(|_| MaterialGraphError::Cancelled)?;
        self.validate_step(old, dt_s, inputs)?;
        if outputs.len() != self.output_ports.len() {
            return Err(MaterialGraphError::Invalid(
                "component output buffer length mismatch",
            ));
        }
        let candidate = self.solve_internal(old, inputs, cx)?;
        let out_values = self.extract_outputs(&candidate.external, &candidate.graph.outputs, false)?;
        cx.checkpoint().map_err(|_| MaterialGraphError::Cancelled)?;
        new.clone_from(&candidate.graph.next_state);
        outputs.copy_from_slice(&out_values);
        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: 0.0,
            energy_tolerance_j: 0.0,
            residual: candidate.maximum_scaled_residual,
            tolerance: self.controls.equation_tolerance,
        }))
    }

    fn admit(
        &self,
        old: &Vec<f64>,
        new: &Vec<f64>,
        _receipt: &Receipt,
    ) -> Result<(), MaterialGraphError> {
        self.validate_state(old)?;
        self.validate_state(new)
    }

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-couple::constitutive_graph::ConstitutiveGraphComponent",
        state_family: "constitutive-graph-history",
        schema_grammar: "aggregate state schema version, slot count, then each f64 slot's bits",
        codec_grammar: "state_version u64, slot count u64, then slot IEEE-754 bits",
        codec_version: 1,
    });

    fn encode_state(&self, state: &Vec<f64>, words: &mut Vec<u64>) -> bool {
        if self.validate_state(state).is_err() {
            return false;
        }
        words.push(self.state_version);
        words.push(state.len() as u64);
        words.extend(state.iter().map(|slot| slot.to_bits()));
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Vec<f64>> {
        let (&version, rest) = words.split_first()?;
        let (&count, slots) = rest.split_first()?;
        if version != self.state_version || count != slots.len() as u64 {
            return None;
        }
        let state: Vec<f64> = slots.iter().map(|&bits| f64::from_bits(bits)).collect();
        self.validate_state(&state).ok()?;
        Some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        let fold_str = |words: &mut Vec<u64>, s: &str| {
            words.push(s.len() as u64);
            for chunk in s.as_bytes().chunks(8) {
                let mut buf = [0u8; 8];
                buf[..chunk.len()].copy_from_slice(chunk);
                words.push(u64::from_le_bytes(buf));
            }
        };
        let fold_dims = |words: &mut Vec<u64>, dims: Dims| {
            let mut packed = [0u8; 8];
            for (slot, &exp) in packed.iter_mut().zip(&dims.0) {
                *slot = exp as u8;
            }
            words.push(u64::from_le_bytes(packed));
        };
        words.extend([
            u64::from_le_bytes(*b"cgcompv1"),
            self.state_version,
            self.state_len as u64,
            self.fixed.len() as u64,
            self.input_ports.len() as u64,
            self.output_ports.len() as u64,
            self.unknowns.len() as u64,
            self.equations.len() as u64,
            self.controls.equation_tolerance.to_bits(),
        ]);
        for ((node, port), &value) in &self.fixed {
            fold_str(words, node);
            fold_str(words, port);
            words.push(value.to_bits());
        }
        for port in &self.input_ports {
            fold_str(words, port.id.as_str());
            fold_str(words, &port.target.0);
            fold_str(words, &port.target.1);
            fold_dims(words, port.dims);
        }
        for port in &self.output_ports {
            fold_str(words, port.id.as_str());
            match &port.source {
                MaterialValue::Input((node, p)) => {
                    words.push(0);
                    fold_str(words, node);
                    fold_str(words, p);
                }
                MaterialValue::Output((node, p)) => {
                    words.push(1);
                    fold_str(words, node);
                    fold_str(words, p);
                }
            }
            fold_dims(words, port.dims);
        }
        for unknown in &self.unknowns {
            fold_str(words, &unknown.input.0);
            fold_str(words, &unknown.input.1);
            fold_dims(words, unknown.dims);
            words.push(unknown.scale_si.to_bits());
        }
        for equation in &self.equations {
            fold_dims(words, equation.dims);
            words.push(equation.target_si.to_bits());
            words.push(equation.scale_si.to_bits());
            words.push(equation.terms.len() as u64);
            for (coeff, value) in &equation.terms {
                words.push(coeff.to_bits());
                match value {
                    MaterialValue::Input((node, p)) => {
                        words.push(0);
                        fold_str(words, node);
                        fold_str(words, p);
                    }
                    MaterialValue::Output((node, p)) => {
                        words.push(1);
                        fold_str(words, node);
                        fold_str(words, p);
                    }
                }
            }
        }
        for &coord in &self.initial_coordinates {
            words.push(coord.to_bits());
        }
    }
}

impl PortTangent for ConstitutiveGraphComponent {
    fn jvp(
        &self,
        old: &Vec<f64>,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), MaterialGraphError> {
        cx.checkpoint().map_err(|_| MaterialGraphError::Cancelled)?;
        self.validate_step(old, dt_s, inputs)?;
        if d_outputs.len() != self.output_ports.len() {
            return Err(MaterialGraphError::Invalid(
                "component JVP output buffer length mismatch",
            ));
        }
        let candidate = self.solve_internal(old, inputs, cx)?;
        let mut direction = self.direction_from_inputs(d_inputs)?;
        if !self.unknowns.is_empty() {
            let lin_u = self.graph.linearize(
                self.state_version,
                old,
                &candidate.external,
                &direction,
                || cx.checkpoint().is_err(),
            )?;
            let r_u = self.eval_equations(&direction, &lin_u.output_direction, true)?;
            let neg_r_u: Vec<f64> = r_u.into_iter().map(|value| -value).collect();
            let dz = self.solve_stage_linear(old, &candidate.external, &neg_r_u, false, cx)?;
            for (unknown, &coord) in self.unknowns.iter().zip(&dz) {
                let scaled = unknown.scale_si * coord;
                if !scaled.is_finite() {
                    return Err(MaterialGraphError::Invalid("nonfinite IFT unknown tangent"));
                }
                direction.insert(unknown.input.clone(), scaled);
            }
        }
        let lin_total = self.graph.linearize(
            self.state_version,
            old,
            &candidate.external,
            &direction,
            || cx.checkpoint().is_err(),
        )?;
        let values = self.extract_outputs(&direction, &lin_total.output_direction, true)?;
        cx.checkpoint().map_err(|_| MaterialGraphError::Cancelled)?;
        d_outputs.copy_from_slice(&values);
        Ok(())
    }

    fn vjp(
        &self,
        old: &Vec<f64>,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), MaterialGraphError> {
        cx.checkpoint().map_err(|_| MaterialGraphError::Cancelled)?;
        self.validate_step(old, dt_s, inputs)?;
        if bar_inputs.len() != self.input_ports.len() {
            return Err(MaterialGraphError::Invalid(
                "component VJP input buffer length mismatch",
            ));
        }
        let candidate = self.solve_internal(old, inputs, cx)?;
        let mut direct_in: BTreeMap<PortKey, f64> = BTreeMap::new();
        let mut bar_out: BTreeMap<PortKey, f64> = BTreeMap::new();
        self.accumulate_output_cotangents(bar_outputs, &mut direct_in, &mut bar_out)?;

        if !self.unknowns.is_empty() {
            let adj_y = self.graph.adjoint(
                self.state_version,
                old,
                &candidate.external,
                &bar_out,
                || cx.checkpoint().is_err(),
            )?;
            let bar_z_direct =
                collect_unknown_cotangents(&self.unknowns, &direct_in, &adj_y.input_cotangent)?;
            let neg_bar_z: Vec<f64> = bar_z_direct.into_iter().map(|value| -value).collect();
            let lambda = self.solve_stage_linear(old, &candidate.external, &neg_bar_z, true, cx)?;
            let (eq_in, eq_out) = accumulate_equation_cotangents(&self.equations, &lambda)?;
            for (key, value) in eq_in {
                let slot = direct_in.entry(key).or_insert(0.0);
                *slot += value;
                if !slot.is_finite() {
                    return Err(MaterialGraphError::Invalid(
                        "unrepresentable combined input cotangent",
                    ));
                }
            }
            for (key, value) in eq_out {
                let slot = bar_out.entry(key).or_insert(0.0);
                *slot += value;
                if !slot.is_finite() {
                    return Err(MaterialGraphError::Invalid(
                        "unrepresentable combined output cotangent",
                    ));
                }
            }
        }

        let adj_total = self.graph.adjoint(
            self.state_version,
            old,
            &candidate.external,
            &bar_out,
            || cx.checkpoint().is_err(),
        )?;
        let mut result = Vec::with_capacity(self.input_ports.len());
        for binding in &self.input_ports {
            let direct = direct_in.get(&binding.target).copied().unwrap_or(0.0);
            let propagated = adj_total
                .input_cotangent
                .get(&binding.target)
                .copied()
                .unwrap_or(0.0);
            let total = direct + propagated;
            if !total.is_finite() {
                return Err(MaterialGraphError::Invalid("nonfinite port VJP entry"));
            }
            result.push(total);
        }
        cx.checkpoint().map_err(|_| MaterialGraphError::Cancelled)?;
        bar_inputs.copy_from_slice(&result);
        Ok(())
    }
}

impl StageResidual for ConstitutiveGraphComponent {
    fn unknowns(&self) -> usize {
        self.unknowns.len()
    }

    fn initial_guess(
        &self,
        old: &Vec<f64>,
        dt_s: f64,
        inputs: &[f64],
        z: &mut [f64],
    ) -> Result<(), MaterialGraphError> {
        self.validate_step(old, dt_s, inputs)?;
        if z.len() != self.unknowns.len() {
            return Err(MaterialGraphError::Invalid(
                "initial_guess buffer length mismatch",
            ));
        }
        z.copy_from_slice(&self.initial_coordinates);
        Ok(())
    }

    fn residual(
        &self,
        old: &Vec<f64>,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        r: &mut [f64],
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), MaterialGraphError> {
        cx.checkpoint().map_err(|_| MaterialGraphError::Cancelled)?;
        self.validate_step(old, dt_s, inputs)?;
        if r.len() != self.unknowns.len() || outputs.len() != self.output_ports.len() {
            return Err(MaterialGraphError::Invalid(
                "stage residual output buffer length mismatch",
            ));
        }
        let external = self.external_from_stage(inputs, z)?;
        let value =
            self.graph
                .execute_cancellable(self.state_version, old, &external, || {
                    cx.checkpoint().is_err()
                })?;
        let res = self.eval_equations(&external, &value.outputs, false)?;
        let out = self.extract_outputs(&external, &value.outputs, false)?;
        cx.checkpoint().map_err(|_| MaterialGraphError::Cancelled)?;
        r.copy_from_slice(&res);
        outputs.copy_from_slice(&out);
        Ok(())
    }

    fn jvp_z(
        &self,
        old: &Vec<f64>,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        dz: &[f64],
        dr: &mut [f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), MaterialGraphError> {
        cx.checkpoint().map_err(|_| MaterialGraphError::Cancelled)?;
        self.validate_step(old, dt_s, inputs)?;
        if dr.len() != self.unknowns.len() || d_outputs.len() != self.output_ports.len() {
            return Err(MaterialGraphError::Invalid(
                "stage jvp_z output buffer length mismatch",
            ));
        }
        let external = self.external_from_stage(inputs, z)?;
        let direction = self.direction_from_stage(dz)?;
        let lin = self.graph.linearize(
            self.state_version,
            old,
            &external,
            &direction,
            || cx.checkpoint().is_err(),
        )?;
        let res_dir = self.eval_equations(&direction, &lin.output_direction, true)?;
        let out_dir = self.extract_outputs(&direction, &lin.output_direction, true)?;
        cx.checkpoint().map_err(|_| MaterialGraphError::Cancelled)?;
        dr.copy_from_slice(&res_dir);
        d_outputs.copy_from_slice(&out_dir);
        Ok(())
    }

    fn vjp_z(
        &self,
        old: &Vec<f64>,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        bar_r: &[f64],
        bar_outputs: &[f64],
        bar_z: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), MaterialGraphError> {
        cx.checkpoint().map_err(|_| MaterialGraphError::Cancelled)?;
        self.validate_step(old, dt_s, inputs)?;
        if bar_r.len() != self.equations.len()
            || bar_z.len() != self.unknowns.len()
            || bar_r.iter().any(|value| !value.is_finite())
        {
            return Err(MaterialGraphError::Invalid(
                "stage vjp_z buffer length or finiteness invalid",
            ));
        }
        let external = self.external_from_stage(inputs, z)?;
        let (mut direct_in, mut bar_out) =
            accumulate_equation_cotangents(&self.equations, bar_r)?;
        self.accumulate_output_cotangents(bar_outputs, &mut direct_in, &mut bar_out)?;
        let adj = self.graph.adjoint(
            self.state_version,
            old,
            &external,
            &bar_out,
            || cx.checkpoint().is_err(),
        )?;
        let result = collect_unknown_cotangents(&self.unknowns, &direct_in, &adj.input_cotangent)?;
        cx.checkpoint().map_err(|_| MaterialGraphError::Cancelled)?;
        bar_z.copy_from_slice(&result);
        Ok(())
    }

    fn accept(
        &self,
        old: &Vec<f64>,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        new: &mut Vec<f64>,
        _cx: &Cx<'_>,
    ) -> Result<Receipt, MaterialGraphError> {
        self.validate_step(old, dt_s, inputs)?;
        let external = self.external_from_stage(inputs, z)?;
        let value = self.graph.execute(self.state_version, old, &external)?;
        let res = self.eval_equations(&external, &value.outputs, false)?;
        let maximum = res.into_iter().map(f64::abs).fold(0.0, f64::max);
        if maximum > self.controls.equation_tolerance {
            return Err(MaterialGraphError::EquationResidual {
                maximum,
                tolerance: self.controls.equation_tolerance,
            });
        }
        new.clone_from(&value.next_state);
        Ok(Receipt {
            stored_change_j: 0.0,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: 0.0,
            energy_tolerance_j: 0.0,
            residual: maximum,
            tolerance: self.controls.equation_tolerance,
        })
    }
}

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}
